"""MockSentimentAgent — offline LLM-labelled news sentiment (SPEC §7, §7.1).

Reads `data/sentiment_labels.parquet` (produced by `src.data.sentiment_label`)
and assembles a per-(date, symbol) sentiment score that can be blended into
the Aggregator alongside the QuantAgent's ranking predictions.

Anti-leakage (SPEC §7.1) is enforced in TWO places:
  1. The labels carry an intraday `timestamp` from the corpus generator.
     At a daily decision close[t], we only use headlines whose timestamp
     is strictly < t. Implemented with merge_asof(direction="backward",
     allow_exact_matches=False) effectively + an extra .shift(1) on the
     daily aggregate so a same-day headline only enters the next bar.
  2. The labels themselves were produced from headline TEXT only — the
     LLM never saw forward returns (see `sentiment_label.py`).

The agent emits one AgentOutput per rebalance timestamp; per-symbol scores
are the confidence-weighted EWMA of the daily sentiment over the past
`half_life * 5` days, with stale-news decay.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import sentiment_corpus
from ..data.sentiment_label import LABELS_PARQUET, add_id_column
from .contract import AgentOutput


@dataclass
class SentimentSpec:
    half_life_days: float = 14.0      # EWMA decay; older news fades
    min_obs: int = 1                  # below this we emit NaN for that symbol
    lag_bars: int = 1                 # extra defensive lag (SPEC §7.1 shift(1))


def _load_joined_corpus() -> pd.DataFrame:
    """Re-generate the corpus and inner-join with the labels parquet.

    The corpus generator is deterministic, so the (timestamp, symbol, headline)
    triples reproduce exactly; we don't store them again."""
    if not LABELS_PARQUET.exists():
        raise FileNotFoundError(
            f"{LABELS_PARQUET} not found. Run `python -m src.data.sentiment_label`."
        )
    labels = pd.read_parquet(LABELS_PARQUET)
    corpus = add_id_column(sentiment_corpus.generate_corpus())
    joined = corpus.merge(labels, on="headline_id", how="inner")
    return joined[["timestamp", "symbol", "score", "conf"]].sort_values("timestamp")


def _build_daily_score_panel(joined: pd.DataFrame,
                             dates: pd.DatetimeIndex,
                             symbols: pd.Index,
                             spec: SentimentSpec) -> pd.DataFrame:
    """[date x symbol] EWMA daily sentiment score, lagged for anti-leakage."""
    j = joined.copy()
    # Bucket each headline to the daily bar AFTER its intraday timestamp.
    # E.g. a 2021-01-15 14:32 headline contributes to the 2021-01-16 bar
    # (close[2021-01-16] reflects "data <= 2021-01-15 night").
    j["bar"] = j["timestamp"].dt.normalize() + pd.Timedelta(days=1)
    # Confidence-weighted daily mean per (bar, symbol)
    j["weighted"] = j["score"] * j["conf"]
    daily = (j.groupby(["bar", "symbol"])
              .agg(weighted_sum=("weighted", "sum"),
                   conf_sum=("conf", "sum"))
              .reset_index())
    daily["daily_score"] = daily["weighted_sum"] / daily["conf_sum"].replace(0, np.nan)
    wide = (daily.pivot(index="bar", columns="symbol", values="daily_score")
                  .reindex(index=dates, columns=symbols))
    # EWMA across time per symbol; pandas treats NaN as missing observations.
    span = max(2.0, 2 * spec.half_life_days)
    smoothed = wide.ewm(span=span, adjust=False, ignore_na=True).mean()
    # Extra defensive lag (SPEC §7.1)
    if spec.lag_bars > 0:
        smoothed = smoothed.shift(spec.lag_bars)
    return smoothed


class MockSentimentAgent:
    name = "MockSentimentAgent"

    def __init__(self, spec: SentimentSpec = SentimentSpec()):
        self.spec = spec
        self._wide_cache: pd.DataFrame | None = None

    def build_wide_scores(self, dates: pd.DatetimeIndex,
                          symbols: pd.Index) -> pd.DataFrame:
        """Materialize [date x symbol] sentiment scores; cached on the agent."""
        joined = _load_joined_corpus()
        # Restrict to symbols we actually trade -- silently drop unknown ones.
        joined = joined[joined["symbol"].isin(set(symbols))]
        self._wide_cache = _build_daily_score_panel(
            joined, pd.DatetimeIndex(dates), pd.Index(symbols), self.spec,
        )
        return self._wide_cache

    def emit_at(self, t: pd.Timestamp) -> AgentOutput:
        if self._wide_cache is None:
            raise RuntimeError("Call build_wide_scores(...) first.")
        if t not in self._wide_cache.index:
            return AgentOutput(scores={}, confidence=0.0,
                               timestamp=t, agent_name=self.name)
        row = self._wide_cache.loc[t].dropna()
        scores = {sym: float(v) for sym, v in row.items()}
        # Confidence: fraction of symbols with non-NaN sentiment today.
        conf = float(row.shape[0] / max(1, self._wide_cache.shape[1]))
        return AgentOutput(scores=scores, confidence=min(1.0, conf),
                           timestamp=t, agent_name=self.name)
