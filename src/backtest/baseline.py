"""Level 1 — SMA crossover baseline on a single asset (BTC).

The point of this level is NOT to demonstrate an edge: SMA-crossover on daily
BTC is well-known to be a weak rule. It exists to (1) prove the vectorized
engine works end-to-end on a familiar strategy, (2) establish the visual
language (equity curve + metrics) reused at every later level, and (3) sit at
one end of the narrative arc "threshold rule -> learned signal -> agent"
(SPEC §0, BUILD §Level 1).

Convention: decision on close[t] from data <= t, executed t+1 (engine handles
the t+1 application via target_weights row at t).
"""
from __future__ import annotations

import pandas as pd


def sma_crossover_weights(close: pd.Series, fast: int = 20, slow: int = 50,
                          long_only: bool = True) -> pd.Series:
    """Return a 0/1 long-flat weight series for a single-asset SMA rule.

    Decision rule: weight = 1 when fast SMA > slow SMA (computed on data up to
    and including close[t]), else 0. By construction the weight at time t uses
    only information available at close[t]; the engine then applies it from
    t+1, so there is no look-ahead.
    """
    if not long_only:
        raise NotImplementedError("MVP is long-only (SPEC §5).")
    fast_sma = close.rolling(fast, min_periods=fast).mean()
    slow_sma = close.rolling(slow, min_periods=slow).mean()
    w = (fast_sma > slow_sma).astype(float)
    # Drop the warm-up region: no decision until both SMAs are defined.
    w[slow_sma.isna()] = 0.0
    return w.rename("weight")


def buy_and_hold_weights(close: pd.Series) -> pd.Series:
    """100% long from the first valid bar — reference benchmark."""
    w = pd.Series(0.0, index=close.index, name="weight")
    first = close.first_valid_index()
    if first is not None:
        w.loc[first:] = 1.0
    return w


def to_wide_weights(weight: pd.Series, symbol: str,
                    columns: pd.Index) -> pd.DataFrame:
    """Embed a per-asset weight series into the wide [date x symbol] frame
    expected by the engine. Other columns are 0 (parked in cash by convention)."""
    wide = pd.DataFrame(0.0, index=weight.index, columns=columns)
    if symbol not in columns:
        raise KeyError(f"{symbol!r} not in universe columns")
    wide[symbol] = weight.values
    return wide
