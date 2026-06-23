"""Vectorized backtest engine (SPEC §6).

Design notes
------------
* Per-bar return accrual is fully vectorized across assets (matrix algebra), per
  the SPEC mandate to avoid scalar per-bar loops on wide universes.
* The only loop is over REBALANCE EVENTS (~156 for weekly/3y), not over all bars.
  This is required to track weight DRIFT between rebalances so that turnover (and
  therefore cost) is computed against the actually-held drifted weights, not the
  stale target. Charging cost on target-only changes would UNDERSTATE turnover --
  the dangerous (results-flattering) direction -- so we do it correctly.
* Liquidity mask: an asset with volume==0 or NaN price gets zero weight; the freed
  weight becomes CASH (we do not renormalize survivors up). This is how dead coins
  (LUNA/FTT) are forced out of the book at delisting.
* Cash earns 0. Weights need not sum to 1 (the remainder is the cash buffer).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series          # net daily portfolio returns
    gross_returns: pd.Series    # before costs
    equity: pd.Series           # cumulative net equity (starts at 1.0)
    costs: pd.Series            # daily cost drag
    turnover: pd.Series         # L1 turnover at each rebalance (0 between)
    weights: pd.DataFrame       # effective (masked) target weights actually used
    exposure: pd.Series         # gross invested fraction (1 - cash)


def _liquidity_mask(weights: pd.DataFrame, close: pd.DataFrame,
                    volume: pd.DataFrame) -> pd.DataFrame:
    """Zero out weights where the asset is untradeable; freed weight -> cash."""
    tradeable = (volume.fillna(0) > 0) & close.notna()
    return weights.where(tradeable, 0.0)


def run_backtest(
    target_weights: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    fee_rate: float = 0.001,
) -> BacktestResult:
    """Run a vectorized backtest.

    Parameters
    ----------
    target_weights : [date x symbol]
        Desired weights decided at close[t], to be HELD from t+1 onward until the
        next date at which target_weights changes (i.e. forward-filled cadence).
        Decisions are executed next bar: row t affects returns from t -> t+1.
    close, volume : [date x symbol]
        Aligned wide price / volume frames (use loader.price_volume).
    fee_rate : float
        Proportional cost per unit turnover (SPEC §6.2).
    """
    close = close.sort_index()
    volume = volume.reindex_like(close)
    target_weights = target_weights.reindex_like(close).fillna(0.0)

    # Mask untradeable names (dead coins after delisting, gaps).
    w_target = _liquidity_mask(target_weights, close, volume)

    # Asset simple returns; missing -> 0 so a dead name contributes nothing.
    # Replace inf (from a 0 -> value jump in cleaned-but-still-noisy data) with
    # 0 as a second line of defense; otherwise 0_weight * inf = NaN and would
    # poison every subsequent bar.
    asset_ret = close.pct_change(fill_method=None).replace(
        [np.inf, -np.inf], 0.0).fillna(0.0)

    dates = close.index
    symbols = close.columns
    n = len(dates)

    # Identify rebalance dates = rows where target weights changed vs previous row.
    changed = (w_target.diff().abs().sum(axis=1) > 1e-12)
    changed.iloc[0] = True  # first allocation is a rebalance
    rebal_idx = np.where(changed.values)[0]

    held = np.zeros(len(symbols))      # currently-held (drifted) weights
    daily_gross = np.zeros(n)
    daily_cost = np.zeros(n)
    turnover = np.zeros(n)
    eff_weights = np.zeros((n, len(symbols)))

    rebal_set = set(rebal_idx.tolist())
    tgt = w_target.values
    rets = asset_ret.values

    # Loop over BARS for accounting only; all asset-wise ops are vectorized.
    # (n ~ 1095; the operation per step is a vector dot/abs over symbols.)
    for t in range(n):
        if t in rebal_set:
            new_target = tgt[t]
            turnover[t] = np.abs(new_target - held).sum()
            daily_cost[t] = turnover[t] * fee_rate
            held = new_target.copy()
        eff_weights[t] = held
        if t + 1 < n:
            r = rets[t + 1]
            cash = 1.0 - held.sum()                 # cash fraction (earns 0)
            asset_val = held * (1.0 + r)            # grown asset values
            total = asset_val.sum() + cash          # new portfolio value (prev=1)
            daily_gross[t + 1] = total - 1.0        # portfolio return incl. cash
            # renormalize to fractions of the NEW portfolio value (drift):
            held = asset_val / total if total > 0 else asset_val * 0.0

    gross = pd.Series(daily_gross, index=dates, name="gross")
    cost = pd.Series(daily_cost, index=dates, name="cost")
    net = (gross - cost).rename("net")
    equity = (1.0 + net).cumprod().rename("equity")
    eff = pd.DataFrame(eff_weights, index=dates, columns=symbols)
    exposure = eff.clip(lower=0).sum(axis=1).rename("exposure")

    return BacktestResult(
        returns=net, gross_returns=gross, equity=equity, costs=cost,
        turnover=pd.Series(turnover, index=dates, name="turnover"),
        weights=eff, exposure=exposure,
    )
