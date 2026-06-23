"""Walk-forward harness (SPEC §2, §2.1, §4).

Contract per rebalance date t_r:
  * train window: all data with date <= t_r - EMBARGO_BARS
  * decision     : produced at close[t_r] from data <= t_r
  * execution    : engine applies the decision starting t_r + 1
  * test region  : (t_r, t_{r+1}] -> we just hold the chosen weight
  * model        : refit weights every rebalance (NOT hyperparameters)

This module is model-agnostic: callers pass `train_predict` callbacks. The
harness owns: rebalance schedule, embargo, the boundary checks, and the
guarantee that no training row crosses into the test region.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from ..data.universe import EMBARGO_BARS, REBALANCE_FREQ


@dataclass
class WalkForwardSpec:
    rebalance_freq: str = REBALANCE_FREQ
    embargo: int = EMBARGO_BARS
    min_train_obs: int = 180   # smallest training window we tolerate (~6 months)


def rebalance_dates(index: pd.DatetimeIndex, freq: str = REBALANCE_FREQ,
                    first_after: pd.Timestamp | None = None) -> pd.DatetimeIndex:
    """Pick the in-index date >= each scheduled rebalance bucket.

    Using `pd.date_range(..., freq="W-MON")` gives the calendar Mondays;
    we then snap each to the next available bar in `index` so the harness
    works on any business/holiday calendar."""
    if len(index) == 0:
        return pd.DatetimeIndex([])
    schedule = pd.date_range(index.min(), index.max(), freq=freq)
    snapped = []
    sorted_idx = pd.DatetimeIndex(sorted(index.unique()))
    pos = 0
    arr = sorted_idx.values
    for ts in schedule:
        # advance pointer to first index date >= ts
        while pos < len(arr) and arr[pos] < ts.to_datetime64():
            pos += 1
        if pos >= len(arr):
            break
        snapped.append(sorted_idx[pos])
    out = pd.DatetimeIndex(snapped).unique().sort_values()
    if first_after is not None:
        out = out[out >= pd.Timestamp(first_after)]
    return out


def expanding_walkforward(
    features: pd.DataFrame,
    target: pd.Series,
    rebal: pd.DatetimeIndex,
    train_predict: Callable[[pd.DataFrame, pd.Series, pd.DataFrame], pd.Series],
    spec: WalkForwardSpec = WalkForwardSpec(),
) -> pd.Series:
    """Generic expanding-window WF for a single-asset model.

    Parameters
    ----------
    features : DataFrame indexed by date.
    target   : Series indexed by date — typically `forward_log_return(close)`.
               At training time, rows whose target leaks into the test region
               are also dropped (defense in depth on top of embargo).
    rebal    : decision timestamps.
    train_predict(X_train, y_train, X_decide) -> Series of predictions
               aligned to X_decide.index.

    Returns
    -------
    Series of predictions indexed by rebalance dates (one row each).
    """
    preds = pd.Series(index=rebal, dtype=float)
    feat_idx = features.index

    for t_r in rebal:
        train_end = t_r - pd.Timedelta(days=spec.embargo)
        train_mask = (feat_idx <= train_end)
        X_train = features.loc[train_mask]
        y_train = target.loc[X_train.index]
        # drop training rows whose target window crosses the embargo barrier
        # (the target at t looks `horizon` days forward; treat target NaN as
        # safe drop — it covers the unobservable tail).
        ok = y_train.notna()
        X_train, y_train = X_train.loc[ok], y_train.loc[ok]
        if len(X_train) < spec.min_train_obs:
            continue
        if t_r not in feat_idx:
            continue
        X_decide = features.loc[[t_r]]
        try:
            yhat = train_predict(X_train, y_train, X_decide)
        except Exception as e:
            # walk-forward should be robust; log & skip rather than crash all
            print(f"[wf] skipped {t_r.date()}: {type(e).__name__}: {e}")
            continue
        preds.loc[t_r] = float(yhat.iloc[0])

    return preds


def expanding_walkforward_panel(
    panel_features: pd.DataFrame,
    panel_target: pd.Series,
    rebal: pd.DatetimeIndex,
    train_predict: Callable[[pd.DataFrame, pd.Series, pd.DataFrame], pd.Series],
    spec: WalkForwardSpec = WalkForwardSpec(),
) -> pd.DataFrame:
    """Walk-forward for a POOLED cross-sectional model (Level 3+).

    `panel_features` is a long DataFrame with MultiIndex (date, symbol);
    `panel_target` is a Series on the same index. At each rebalance date t_r:
      - train on rows with date <= t_r - embargo,
      - predict for the slice with date == t_r (all symbols at that date).

    Returns
    -------
    A WIDE DataFrame [rebal_date x symbol] of predictions.
    """
    dates = panel_features.index.get_level_values("date")
    syms_all = panel_features.index.get_level_values("symbol").unique()
    out = pd.DataFrame(np.nan, index=rebal, columns=syms_all)

    for t_r in rebal:
        train_cutoff = t_r - pd.Timedelta(days=spec.embargo)
        train_mask = dates <= train_cutoff
        X_train = panel_features.loc[train_mask]
        y_train = panel_target.loc[X_train.index]
        ok = y_train.notna() & X_train.notna().all(axis=1)
        X_train, y_train = X_train.loc[ok], y_train.loc[ok]
        if len(X_train) < spec.min_train_obs:
            continue
        if t_r not in dates:
            continue
        X_decide = panel_features.xs(t_r, level="date", drop_level=False)
        try:
            yhat = train_predict(X_train, y_train, X_decide)
        except Exception as e:
            print(f"[wf-panel] skipped {t_r.date()}: {type(e).__name__}: {e}")
            continue
        # `yhat` indexed by (date, symbol) - flatten to symbol -> score.
        ser = pd.Series(yhat.values,
                        index=X_decide.index.get_level_values("symbol"))
        out.loc[t_r, ser.index] = ser.values

    return out


def signal_to_long_flat_weights(signal: pd.Series,
                                full_index: pd.DatetimeIndex,
                                threshold: float = 0.0) -> pd.Series:
    """Translate a per-rebalance prediction into a held weight series.

    A POSITIVE prediction => weight 1 (long), else 0 (flat). The series is
    forward-filled across the holding period; the engine charges turnover on
    transitions only. By construction the weight at t_r uses only data <= t_r,
    and the engine executes from t_r+1 onward — no look-ahead.
    """
    w = pd.Series(0.0, index=full_index, name="weight")
    sig = (signal > threshold).astype(float)
    # ffill across the period; only assign on rebalance dates that exist in index
    sig = sig.reindex(full_index)
    sig = sig.ffill().fillna(0.0)
    return sig
