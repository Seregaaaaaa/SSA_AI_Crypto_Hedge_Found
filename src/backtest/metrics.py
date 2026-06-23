"""Performance metrics (SPEC §6.3).

All metrics are computed on NET daily portfolio returns. Sharpe uses sqrt(365)
because crypto trades 24/7 (SPEC §6.3). rf = 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.universe import ANNUALIZATION


_EPS = 1e-12  # tolerance for "zero vol" guard (SPEC §11: don't compare == 0)


def roi(returns: pd.Series) -> float:
    """Total return over the path (compounded)."""
    r = returns.dropna()
    if len(r) == 0:
        return 0.0
    return float((1.0 + r).prod() - 1.0)


def ann_vol(returns: pd.Series) -> float:
    r = returns.dropna()
    sd = r.std(ddof=1)
    return float(sd * np.sqrt(ANNUALIZATION)) if len(r) > 1 else 0.0


def sharpe(returns: pd.Series) -> float:
    """Annualized Sharpe (rf=0). Guard against zero-vol with tolerance."""
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    sd = r.std(ddof=1)
    if sd <= _EPS:
        return 0.0
    return float(r.mean() / sd * np.sqrt(ANNUALIZATION))


def sortino(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    downside = r[r < 0]
    if len(downside) < 2:
        return 0.0
    dd = downside.std(ddof=1)
    if dd <= _EPS:
        return 0.0
    return float(r.mean() / dd * np.sqrt(ANNUALIZATION))


def max_drawdown(returns: pd.Series) -> float:
    """Maximum drawdown of the equity curve (returned as a negative number)."""
    r = returns.dropna()
    if len(r) == 0:
        return 0.0
    eq = (1.0 + r).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1.0
    return float(dd.min())


def calmar(returns: pd.Series) -> float:
    """ROI / |maxDD|. Annualized via geometric mean. SPEC §6.3."""
    mdd = max_drawdown(returns)
    if abs(mdd) <= _EPS:
        return 0.0
    n = len(returns.dropna())
    if n == 0:
        return 0.0
    # If wealth went to zero or below, geometric annualization is undefined --
    # the position is dead, Calmar collapses to a sentinel.
    growth = 1.0 + roi(returns)
    if growth <= 0:
        return float("nan")
    ann_roi = growth ** (ANNUALIZATION / n) - 1.0
    return float(ann_roi / abs(mdd))


def realized_beta(portfolio_ret: pd.Series, market_ret: pd.Series) -> float:
    """OLS beta of portfolio to market (BTC) returns."""
    df = pd.concat([portfolio_ret, market_ret], axis=1).dropna()
    if len(df) < 3:
        return float("nan")
    cov = df.cov().iloc[0, 1]
    var = df.iloc[:, 1].var(ddof=1)
    return float(cov / var) if var > _EPS else float("nan")


def turnover_per_rebalance(turnover: pd.Series) -> float:
    """Average L1 turnover at rebalance events (zeros excluded)."""
    t = turnover.dropna()
    nz = t[t > _EPS]
    return float(nz.mean()) if len(nz) > 0 else 0.0


def summary(returns: pd.Series, *,
            market_ret: pd.Series | None = None,
            exposure: pd.Series | None = None,
            turnover: pd.Series | None = None) -> dict:
    """One-stop dict with all SPEC §6.3 metrics."""
    out = {
        "ROI":      roi(returns),
        "AnnVol":   ann_vol(returns),
        "Sharpe":   sharpe(returns),
        "Sortino":  sortino(returns),
        "MaxDD":    max_drawdown(returns),
        "Calmar":   calmar(returns),
    }
    if market_ret is not None:
        out["BetaBTC"] = realized_beta(returns, market_ret)
    if exposure is not None:
        out["AvgExposure"] = float(exposure.mean())
    if turnover is not None:
        out["AvgTurnover"] = turnover_per_rebalance(turnover)
    return out
