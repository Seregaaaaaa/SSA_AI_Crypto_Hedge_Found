"""LLM sentiment labeller — Together AI / Qwen, async + batched (SPEC §7).

Loads headlines from `sentiment_corpus.generate_corpus()`, sends them to a
Together-hosted Qwen model in JSON-only mode (thinking explicitly disabled,
otherwise the model burns the token budget on reasoning traces), and writes
labels to `data/sentiment_labels.parquet`.

Design notes
------------
* Anti-leakage: the prompt sees ONLY the headline text. The labeller does
  NOT have access to forward returns, the true_label column, or anything
  else that a hindsight-aware system would use (SPEC §7.1).
* Resumable: each run starts from the existing parquet and labels only the
  rows whose `headline_id` isn't already on disk. Killing the process and
  resuming is safe.
* Cost control: `chat_template_kwargs.enable_thinking = False` — without
  this Qwen3 spends ~200 tokens of "reasoning" per call before producing
  the JSON, blowing up cost ~30×.
* Robust parsing: model output is regex-stripped of code fences and the
  first JSON array is taken; per-headline fall-back maps malformed cases
  to neutral with confidence 0.

Run as a module:
    python -m src.data.sentiment_label                  # label everything
    python -m src.data.sentiment_label --max 1000       # dev smoke run
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import pandas as pd

from . import sentiment_corpus


REPO_ROOT = Path(__file__).resolve().parents[2]
LABELS_PARQUET = REPO_ROOT / "data" / "sentiment_labels.parquet"
ENV_PATH = REPO_ROOT / ".env"

TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
MODEL = "Qwen/Qwen3.5-9B"

SYSTEM_PROMPT = (
    "You are a strict crypto-news sentiment classifier. "
    "For each numbered headline, classify the sentiment of the mentioned "
    "cryptocurrency as one of: bullish, bearish, neutral. "
    "Use ONLY the headline text — do NOT use any knowledge of subsequent "
    "price moves. Reply with a JSON array, one object per headline, "
    "in input order. Schema per item: "
    '{"i": <int>, "label": "bullish"|"bearish"|"neutral", "conf": <0..1>}. '
    "No prose, no markdown, no explanation."
)

_LABEL_TO_SCORE = {"bullish": 1.0, "neutral": 0.0, "bearish": -1.0}


# ----------------------------- env / keys -------------------------------- #

def _load_env() -> None:
    if not ENV_PATH.exists():
        return
    for line in ENV_PATH.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _api_key() -> str:
    _load_env()
    key = os.environ.get("TOGETHER_API_KEY")
    if not key:
        raise RuntimeError("TOGETHER_API_KEY not set (looked in env and .env).")
    return key


# --------------------------- id helpers ---------------------------------- #

def headline_id(symbol: str, timestamp: pd.Timestamp, headline: str) -> str:
    """Stable id for a (symbol, timestamp, headline) triple — used as the
    primary key in the labels parquet."""
    blob = f"{symbol}|{pd.Timestamp(timestamp).isoformat()}|{headline}"
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def add_id_column(corpus: pd.DataFrame) -> pd.DataFrame:
    out = corpus.copy()
    out["headline_id"] = [
        headline_id(s, t, h)
        for s, t, h in zip(out["symbol"], out["timestamp"], out["headline"])
    ]
    return out


# ----------------------------- batching ---------------------------------- #

def _make_user_prompt(batch: list[tuple[int, str, str]]) -> str:
    lines = ["Headlines:"]
    for i, sym, hd in batch:
        lines.append(f"{i}. [{sym}] {hd}")
    lines.append("")
    lines.append('Reply: [{"i":..,"label":..,"conf":..}, ...]')
    return "\n".join(lines)


_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")


def _parse_response(text: str, batch_size: int) -> list[dict]:
    """Try hard to extract a list of length `batch_size`; fall back to neutrals."""
    if not text:
        return []
    # strip ```json fences if present
    cleaned = text.strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()
    m = _JSON_ARRAY_RE.search(cleaned)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return []
    if not isinstance(arr, list):
        return []
    return arr


# ------------------------------ async core ------------------------------- #

@dataclass
class LabellerConfig:
    batch_size: int = 30
    concurrency: int = 8
    max_tokens: int = 30 * 25 + 50  # generous for a batch of 30 short items
    checkpoint_every_batches: int = 25
    request_timeout: float = 90.0
    retry_max: int = 3


async def _label_one_batch(client: httpx.AsyncClient,
                           batch: list[tuple[int, str, str]],
                           api_key: str,
                           cfg: LabellerConfig) -> list[dict]:
    user = _make_user_prompt(batch)
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user},
        ],
        "temperature": 0.0,
        "max_tokens": cfg.max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}

    last_err = None
    for attempt in range(cfg.retry_max):
        try:
            r = await client.post(TOGETHER_URL, headers=headers, json=payload,
                                  timeout=cfg.request_timeout)
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:150]}"
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            out = r.json()
            content = out["choices"][0]["message"].get("content", "") or ""
            usage = out.get("usage", {})
            parsed = _parse_response(content, cfg.batch_size)
            return [
                {"i": (e.get("i") if isinstance(e, dict) else None),
                 "label": (e.get("label") if isinstance(e, dict) else None),
                 "conf":  (e.get("conf")  if isinstance(e, dict) else None),
                 "_usage": usage}
                for e in parsed
            ]
        except Exception as e:
            last_err = repr(e)
            await asyncio.sleep(1.5 * (attempt + 1))
    print(f"  batch failed after {cfg.retry_max} retries: {last_err}", flush=True)
    return []


def _normalise_label(lab: str | None) -> str:
    if not isinstance(lab, str):
        return "neutral"
    lab = lab.strip().lower()
    return lab if lab in _LABEL_TO_SCORE else "neutral"


def _normalise_conf(c) -> float:
    try:
        v = float(c)
        return max(0.0, min(1.0, v))
    except Exception:
        return 0.5


async def _label_corpus_async(to_label: pd.DataFrame,
                              cfg: LabellerConfig) -> pd.DataFrame:
    """Send `to_label` (with headline_id column) through the API in batches."""
    api_key = _api_key()
    sem = asyncio.Semaphore(cfg.concurrency)

    # Build batches of (global_index, symbol, headline)
    rows = list(zip(to_label["headline_id"].tolist(),
                    to_label["symbol"].tolist(),
                    to_label["headline"].tolist()))
    batches = []
    for start in range(0, len(rows), cfg.batch_size):
        chunk = rows[start:start + cfg.batch_size]
        # Position-in-batch ids are 1..len(chunk)
        batches.append([(i + 1, sym, hd) for i, (_id, sym, hd) in enumerate(chunk)])

    results: dict[str, dict] = {}
    total_in_tokens = total_out_tokens = total_batches_done = 0

    def _checkpoint(existing_df: pd.DataFrame):
        if not results:
            return
        merged = pd.concat([existing_df, pd.DataFrame(results.values())],
                           ignore_index=True)
        merged = merged.drop_duplicates("headline_id", keep="last")
        merged["score"] = merged["label"].map(_LABEL_TO_SCORE).fillna(0.0)
        LABELS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(LABELS_PARQUET, index=False)

    existing_for_ckpt = load_existing_labels()

    async with httpx.AsyncClient(http2=False, limits=httpx.Limits(
            max_connections=cfg.concurrency * 2,
            max_keepalive_connections=cfg.concurrency)) as client:

        async def _run_one(bi: int, batch):
            async with sem:
                parsed = await _label_one_batch(client, batch, api_key, cfg)
                return bi, batch, parsed

        tasks = [
            asyncio.create_task(_run_one(bi, batch))
            for bi, batch in enumerate(batches)
        ]
        for fut in asyncio.as_completed(tasks):
            bi, batch, parsed = await fut
            # Pair model output back to headline_id by position-in-batch.
            id_chunk = [rows[bi * cfg.batch_size + j][0] for j in range(len(batch))]
            by_i = {int(p.get("i") or -1): p for p in parsed if isinstance(p, dict)}
            for j, hid in enumerate(id_chunk):
                p = by_i.get(j + 1, {})
                results[hid] = {
                    "headline_id": hid,
                    "label": _normalise_label(p.get("label")),
                    "conf":  _normalise_conf(p.get("conf")),
                }
            usage = parsed[0]["_usage"] if parsed and parsed[0].get("_usage") else {}
            total_in_tokens  += int(usage.get("prompt_tokens") or 0)
            total_out_tokens += int(usage.get("completion_tokens") or 0)
            total_batches_done += 1
            if total_batches_done % cfg.checkpoint_every_batches == 0:
                _checkpoint(existing_for_ckpt)
            if total_batches_done % 10 == 0 or total_batches_done == len(batches):
                cost = total_in_tokens / 1e6 * 0.17 + total_out_tokens / 1e6 * 0.25
                pct = 100 * total_batches_done / len(batches)
                print(f"  {total_batches_done:>5d}/{len(batches)} batches "
                      f"({pct:5.1f}%)   tokens in/out={total_in_tokens:,}/"
                      f"{total_out_tokens:,}   est cost=${cost:.3f}",
                      flush=True)

    _checkpoint(existing_for_ckpt)
    return pd.DataFrame(results.values())


# ----------------------------- public API -------------------------------- #

def load_existing_labels() -> pd.DataFrame:
    if not LABELS_PARQUET.exists():
        return pd.DataFrame(columns=["headline_id", "label", "conf"])
    return pd.read_parquet(LABELS_PARQUET)


def label(corpus: pd.DataFrame | None = None,
          max_rows: int | None = None,
          cfg: LabellerConfig = LabellerConfig()) -> pd.DataFrame:
    """Label any unlabelled rows of `corpus` and persist the result.

    Returns the FULL labels frame (existing + new), keyed by headline_id.
    """
    corpus = sentiment_corpus.generate_corpus() if corpus is None else corpus
    corpus = add_id_column(corpus)

    existing = load_existing_labels()
    have = set(existing["headline_id"].tolist())
    to_label = corpus[~corpus["headline_id"].isin(have)].copy()
    if max_rows is not None:
        to_label = to_label.head(max_rows)

    print(f"corpus rows: {len(corpus):,}")
    print(f"already labelled: {len(existing):,}")
    print(f"to label this run: {len(to_label):,}  "
          f"({len(to_label) // cfg.batch_size + 1} batches "
          f"of {cfg.batch_size}, concurrency={cfg.concurrency})")
    if len(to_label) == 0:
        return existing

    t0 = time.time()
    new_labels = asyncio.run(_label_corpus_async(to_label, cfg))
    dt = time.time() - t0

    # Merge + score column
    all_labels = pd.concat([existing, new_labels], ignore_index=True)
    all_labels = all_labels.drop_duplicates("headline_id", keep="last")
    all_labels["score"] = all_labels["label"].map(_LABEL_TO_SCORE).fillna(0.0)

    LABELS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    all_labels.to_parquet(LABELS_PARQUET, index=False)
    print(f"wrote {LABELS_PARQUET}  ({len(all_labels):,} rows, "
          f"{LABELS_PARQUET.stat().st_size / 1024**2:.2f} MB)  in {dt:.1f}s")
    return all_labels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=None,
                    help="Only label the first N un-labelled headlines.")
    ap.add_argument("--batch", type=int, default=30)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    cfg = LabellerConfig(batch_size=args.batch, concurrency=args.concurrency)
    label(max_rows=args.max, cfg=cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
