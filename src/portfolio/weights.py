"""Portfolio construction primitives (SPEC §5).

Pipeline (left-to-right):

    scores[t]  --top-k-->  basket
    basket     --inverse_vol / equal_weight / MV-->  raw weights
    raw        --cap_per_name(MAX_WEIGHT)-->         capped weights
    capped     --normalize_with_cash(<=1)-->         deliverable weights

All ops are PURE per-date — no information leaks across dates. Vol estimates
must use returns up to and including t (callers are responsible for slicing).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.universe import MAX_WEIGHT, TOP_K_PCT


def top_k_select(scores: pd.Series, k: int) -> pd.Index:
    """Return the index of the top-k (highest) scores. Ignores NaN."""
    return scores.dropna().sort_values(ascending=False).head(k).index


def k_from_universe(n_tradeable: int, pct: float = TOP_K_PCT,
                    minimum: int = 1) -> int:
    """SPEC §5: top ~20% of the live universe, with sensible floor."""
    return max(minimum, int(np.ceil(pct * n_tradeable)))


def inverse_vol_weights(returns_panel: pd.DataFrame, basket: pd.Index,
                        lookback: int = 30) -> pd.Series:
    """Inverse-volatility weights within a basket, normalized to sum to 1.

    returns_panel : [date x symbol] DAILY returns up to and including t.
    The last `lookback` rows are used (no peeking past t).
    """
    sub = returns_panel[basket].iloc[-lookback:]
    vol = sub.std(ddof=1)
    inv = 1.0 / vol.replace(0.0, np.nan)
    inv = inv.dropna()
    if len(inv) == 0:
        return pd.Series(dtype=float)
    return (inv / inv.sum()).rename("w")


def equal_weights(basket: pd.Index) -> pd.Series:
    if len(basket) == 0:
        return pd.Series(dtype=float)
    return pd.Series(1.0 / len(basket), index=basket, name="w")


def cap_per_name(weights: pd.Series, cap: float = MAX_WEIGHT) -> pd.Series:
    """Iteratively cap weights at `cap` and re-normalize survivors so the
    basket still sums to its pre-cap total (typically 1)."""
    w = weights.copy().astype(float)
    target_sum = w.sum()
    if target_sum <= 0:
        return w
    for _ in range(10):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over
        room = w[under].sum()
        if room <= 0:
            # nowhere to push the excess -> let it go to cash (caller may rescale)
            break
        w[under] += excess * (w[under] / room)
    return w


def normalize_with_cash(basket_weights: pd.Series,
                        all_symbols: pd.Index,
                        max_gross: float = 1.0) -> pd.Series:
    """Embed basket weights into the full symbol space; the remainder is cash.

    If Σ basket > max_gross we scale the basket down (no leverage allowed).
    """
    s = basket_weights.sum()
    if s > max_gross > 0:
        basket_weights = basket_weights * (max_gross / s)
    w = pd.Series(0.0, index=all_symbols, name="w")
    w.loc[basket_weights.index] = basket_weights.values
    return w


def build_weights_from_scores(scores: pd.Series,
                              returns_panel: pd.DataFrame,
                              all_symbols: pd.Index,
                              tradeable_mask: pd.Series,
                              k: int | None = None,
                              method: str = "inv_vol",
                              cap: float = MAX_WEIGHT) -> pd.Series:
    """End-to-end: filter tradeable -> top-k -> intra-basket weights -> cap+cash.

    `scores`         : per-symbol score at this rebalance (higher = better).
    `returns_panel`  : daily returns up to and including the decision date.
    `tradeable_mask` : True/False per symbol at the decision date.
    """
    eligible = scores[tradeable_mask.reindex(scores.index).fillna(False)].dropna()
    if len(eligible) == 0:
        return pd.Series(0.0, index=all_symbols, name="w")

    if k is None:
        k = k_from_universe(len(eligible))
    basket = top_k_select(eligible, k)

    if method == "inv_vol":
        bw = inverse_vol_weights(returns_panel, basket)
    elif method == "equal":
        bw = equal_weights(basket)
    else:
        raise ValueError(f"Unknown weighting method: {method!r}")

    bw = cap_per_name(bw, cap=cap)
    return normalize_with_cash(bw, all_symbols)
