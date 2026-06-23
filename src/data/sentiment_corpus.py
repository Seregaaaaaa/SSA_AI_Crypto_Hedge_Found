"""Synthetic news-headline corpus generator (offline mock, SPEC §7.1).

Why synthetic and not real news:
* SPEC §10 / §7.1 require anti-hindsight labelling — the label must use
  ONLY the headline text, not the future return. Synthetic templates
  guarantee this trivially: we never peek at future close[t+h] while
  building a headline.
* No vendor lock-in / API allowlist / corpus-collection task.
* Deterministic given a seed — fits the project's reproducibility bar.

Distribution per coin per day is realistic, not uniform:
  - top-10 names get ~1 headline/day on average
  - tier-2 (positions 11-30): ~0.3/day
  - long tail (rest): ~0.1/day
That yields roughly 25-30 headlines/day across ~120 coins, or ~30k over
the 3-year backtest — well within the ~$1 LLM-labelling budget at the
prices the user quoted.

Anti-leakage: we don't sample the sentiment template using future returns.
We sample i.i.d. per (date, coin) from a fixed prior (40/40/20 neutral/
bullish/bearish) -- the LLM has to actually read the headline to label it.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import universe as U


TEMPLATES = {
    "bullish": [
        "{c} surges past key resistance as buyers step in",
        "Whales accumulate {c}; on-chain inflows hit multi-month high",
        "Major institution adds {c} to balance sheet, citing long-term thesis",
        "{c} network upgrade goes live; daily active addresses climb",
        "Analyst raises {c} price target after bullish breakout",
        "ETF rumor lifts {c} as desk flows turn aggressively positive",
        "Developer activity on {c} rebounds to multi-year peak",
        "{c} dominates weekly inflows; rotation into majors continues",
        "Exchange reserves of {c} hit record low as holders move to cold storage",
        "{c} options skew flips bullish for the first time in months",
    ],
    "bearish": [
        "{c} drops sharply on profit-taking; technicals weaken",
        "{c} sees heavy outflows as risk sentiment turns sour",
        "Regulatory scrutiny on {c} weighs on price",
        "{c} network hit by exploit report; users review balances",
        "Whale wallet dumps large {c} position into thin order book",
        "{c} funding rates flip negative as longs get squeezed",
        "Open interest in {c} unwinds amid macro headwinds",
        "Analyst downgrades {c}, cites valuation concerns",
        "Bridge incident leaves {c} liquidity strained on major venues",
        "{c} exchange reserves spike, pointing to potential supply pressure",
    ],
    "neutral": [
        "{c} consolidates within recent range; volatility subdued",
        "{c} trading flat ahead of macro data release",
        "Weekly recap: {c} ends near where it started",
        "{c} hash rate / staking ratio steady this week",
        "Analysts mixed on {c} short-term direction",
        "{c} on-chain metrics largely unchanged from last week",
        "{c} liquidity stable as market awaits new catalysts",
        "{c} sees routine wallet rebalancing; no notable flow signal",
        "{c} order book depth in line with 30-day average",
        "{c} developer activity in line with recent baseline",
    ],
}

PRIOR = {"neutral": 0.40, "bullish": 0.32, "bearish": 0.28}


def _coin_intensity(coin: str, tier1: list[str]) -> float:
    """Expected headlines per day for a given coin (Pareto-ish: majors talk more)."""
    if coin in ("BTC", "ETH"):
        return 1.6
    elif coin in tier1[:10]:
        return 0.8
    elif coin in tier1:
        return 0.3
    else:
        return 0.1


@dataclass
class CorpusSpec:
    start: str = U.START
    end: str = U.END
    seed: int = 42


def generate_corpus(spec: CorpusSpec = CorpusSpec(),
                    coins: list[str] | None = None) -> pd.DataFrame:
    """Return tidy DataFrame [timestamp, symbol, headline, true_label].

    `true_label` is the template category we sampled FROM (kept ONLY for
    diagnostics — never read by the agent or by the LLM labeller).
    """
    rng = random.Random(spec.seed)
    np_rng = np.random.default_rng(spec.seed + 1)
    coins = list(coins or U.ALL_COINS)
    dates = pd.date_range(spec.start, spec.end, freq="D")
    tier1 = list(U.LIVE_COINS[:30])

    cats = list(PRIOR.keys())
    probs = np.array([PRIOR[c] for c in cats])

    rows = []
    for d in dates:
        for c in coins:
            n = np_rng.poisson(_coin_intensity(c, tier1))
            if n == 0:
                continue
            for _ in range(int(n)):
                cat = rng.choices(cats, weights=probs)[0]
                tmpl = rng.choice(TEMPLATES[cat])
                # Headlines are stamped at a random intraday hour, so the
                # merge_asof(backward) on close[t] picks them up correctly.
                t = d + pd.Timedelta(hours=rng.randint(1, 23),
                                     minutes=rng.randint(0, 59))
                rows.append({
                    "timestamp": t, "symbol": c,
                    "headline": tmpl.format(c=c),
                    "true_label": cat,
                })
    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_corpus()
    print(f"rows: {len(df):,}")
    print(f"coins: {df['symbol'].nunique()}")
    print(f"date range: {df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")
    print(f"avg per day: {len(df) / df['timestamp'].dt.date.nunique():.1f}")
    print(df["true_label"].value_counts(normalize=True).round(3).to_dict())
    print("\nSample:")
    print(df.head(8).to_string(index=False))
