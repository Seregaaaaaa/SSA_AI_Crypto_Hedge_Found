"""Risk-layer post-processors (SPEC §5, §0.3).

These transform a *rebalance-only* target-weight matrix (NaN sentinels between
rebalances) into a new rebalance-only matrix with the same rebalance grid.
The caller ffill-s the result before handing it to the engine.

* `est_realized_vol_btc` — proxy for portfolio vol at the decision date using
  BTC realized vol. Honest because BTC dominates beta in long-only crypto, and
  because using realized PORTFOLIO vol would require knowing the future
  composition. Estimator: 30d EWMA of |daily log return|, annualized x sqrt(365).

* `apply_vol_targeting` — scales the per-rebal basket by min(target/vol, cap),
  with a no-action deadband on the SCALE so we don't churn through fees on
  small wiggles. SPEC §0.3 trade-off is explicit: this trades ROI in calm
  bull-runs for stability in stress.

* `apply_deadband` — at the BASKET level: skip a rebal if the L1 distance from
  the last *kept* target is below `band`. Independent from the vol-targeting
  scale deadband.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.universe import ANNUALIZATION, MAX_LEVERAGE, TARGET_VOL


def est_realized_vol_btc(btc_close: pd.Series, span: int = 30) -> pd.Series:
    """Annualized realized vol of BTC via EWMA |log-return|.

    EWMA on |r| (not r^2) is robust to fat tails on crypto and tracks regime
    breaks faster than 30d sample std without becoming whipsaw-prone.
    """
    r = np.log(btc_close / btc_close.shift(1))
    ewma = r.abs().ewm(span=span, adjust=False).mean()
    return (ewma * np.sqrt(ANNUALIZATION)).rename("est_vol_btc")


def apply_vol_targeting(
    W_rebal_only: pd.DataFrame,
    est_vol: pd.Series,
    target_vol: float | pd.Series = TARGET_VOL,
    max_leverage: float = MAX_LEVERAGE,
    deadband: float = 0.10,
) -> tuple[pd.DataFrame, pd.Series]:
    """Multiply each rebalance row by min(target/vol, cap), with deadband.

    `target_vol` may be a scalar (Level 4) or a Series indexed by date
    (Level 5: regime-gated target, lower in stress regime).

    Returns (W_scaled_rebal_only, scale_per_rebal).
    """
    out = W_rebal_only.copy()
    scales = pd.Series(np.nan, index=W_rebal_only.index, name="scale")
    last_scale = None
    rebal_rows = out.index[out.notna().any(axis=1)]
    is_series = isinstance(target_vol, pd.Series)
    for t in rebal_rows:
        sigma = est_vol.get(t, np.nan)
        tv = float(target_vol.get(t, TARGET_VOL)) if is_series else float(target_vol)
        if pd.isna(sigma) or sigma <= 0:
            scale = 1.0
        else:
            scale = min(tv / float(sigma), float(max_leverage))
        if last_scale is not None and abs(scale - last_scale) < deadband:
            scale = last_scale
        out.loc[t] = out.loc[t] * scale
        scales.loc[t] = scale
        last_scale = scale
    return out, scales


def apply_deadband(W_rebal_only: pd.DataFrame, band: float = 0.10) -> pd.DataFrame:
    """Skip rebalances whose L1 distance from the LAST KEPT row is < band.

    Skipped rows are set to NaN so a subsequent ffill carries the previous
    decision forward instead. Reduces turnover at the cost of slower adaptation.
    """
    out = W_rebal_only.copy()
    rebal_rows = out.index[out.notna().any(axis=1)]
    last_kept = None
    for t in rebal_rows:
        new = out.loc[t].fillna(0.0)
        if last_kept is None:
            last_kept = new
            continue
        l1 = (new - last_kept).abs().sum()
        if l1 < band:
            out.loc[t] = np.nan  # skip; ffill will carry last_kept forward
        else:
            last_kept = new
    return out
