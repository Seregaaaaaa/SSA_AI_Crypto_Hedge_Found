"""Markowitz comparison for the Level 3 bait-and-switch (BUILD §Level 3).

We compare three constructions on the SAME basket (chosen by the ranking model):

  naive_mv          : sample-covariance, long-only MVO (no shorts).
  ledoit_wolf_mv    : shrinkage covariance -> MVO. The honest middle ground.
  robust_inv_vol    : ignore the covariance entirely, weight 1/vol.

The point is to make visible -- on OOS -- that naive MV concentrates / blows
up with sample-cov noise; LW is the FAIR baseline (we don't beat a strawman);
inverse-vol survives because it doesn't pretend to know off-diagonals it can't
estimate. SPEC §5: inverse-vol is the production weighter; Markowitz appears
as a comparison artifact, not a candidate strategy.

All functions return a long-only weight Series summing to 1 across the basket
(or to <1 if no feasible long-only solution -- caller pushes the slack to cash).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def _min_var_long_only(cov: np.ndarray) -> np.ndarray:
    """Solve min  w' Σ w  s.t.  Σw = 1, w >= 0."""
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(0.0, 1.0)] * n
    res = minimize(lambda w: float(w @ cov @ w), w0,
                   method="SLSQP", bounds=bounds, constraints=cons,
                   options={"ftol": 1e-9, "maxiter": 200})
    if not res.success:
        return w0
    w = np.clip(res.x, 0.0, None)
    s = w.sum()
    return w / s if s > 0 else w0


def naive_mv(returns_panel: pd.DataFrame, basket: pd.Index,
             lookback: int = 60) -> pd.Series:
    """Long-only min-variance from the SAMPLE covariance."""
    sub = returns_panel[basket].iloc[-lookback:].dropna(axis=1)
    if sub.shape[1] < 2:
        return pd.Series(1.0 / max(len(basket), 1), index=basket)
    cov = sub.cov().values
    w = _min_var_long_only(cov)
    return pd.Series(w, index=sub.columns).reindex(basket).fillna(0.0)


def ledoit_wolf_mv(returns_panel: pd.DataFrame, basket: pd.Index,
                   lookback: int = 60) -> pd.Series:
    """Long-only min-variance from the Ledoit-Wolf shrunk covariance."""
    sub = returns_panel[basket].iloc[-lookback:].dropna(axis=1)
    if sub.shape[1] < 2:
        return pd.Series(1.0 / max(len(basket), 1), index=basket)
    lw = LedoitWolf().fit(sub.values)
    cov = lw.covariance_
    w = _min_var_long_only(cov)
    return pd.Series(w, index=sub.columns).reindex(basket).fillna(0.0)


def robust_inv_vol(returns_panel: pd.DataFrame, basket: pd.Index,
                   lookback: int = 30) -> pd.Series:
    """Inverse-volatility (ignores off-diagonals -> robust to noisy cov)."""
    sub = returns_panel[basket].iloc[-lookback:]
    vol = sub.std(ddof=1)
    inv = 1.0 / vol.replace(0.0, np.nan)
    inv = inv.dropna()
    if len(inv) == 0:
        return pd.Series(dtype=float)
    return (inv / inv.sum()).reindex(basket).fillna(0.0)


def concentration_hhi(weights: pd.Series) -> float:
    """Herfindahl index -- 1/n for equal weight, 1 for a singleton.

    The bait-and-switch story: naive MV's HHI typically blows up with noisy
    covariance. Tracking this per-fold makes the deterioration visible.
    """
    w = weights.dropna().values
    if len(w) == 0:
        return float("nan")
    return float((w ** 2).sum())
