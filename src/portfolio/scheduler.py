"""Rebalance scheduler — turns a per-date score table into a target-weight
DataFrame that the engine can consume.

This is the piece that ties together: ranking output (scores_wide), the
weighting choice (inverse-vol / equal / Markowitz), the per-coin cap, the
liquidity mask at each decision date, and the holding rule (carry weight
forward until the next rebalance). It's a pure deterministic transform
on top of the model output -- no learning, no leakage.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import markowitz as mw
from . import weights as pw


WEIGHTER = {
    "inv_vol":   lambda rp, basket: pw.inverse_vol_weights(rp, basket),
    "equal":     lambda rp, basket: pw.equal_weights(basket),
    "naive_mv":  lambda rp, basket: mw.naive_mv(rp, basket),
    "lw_mv":     lambda rp, basket: mw.ledoit_wolf_mv(rp, basket),
    "robust_iv": lambda rp, basket: mw.robust_inv_vol(rp, basket),
}


def build_target_weights(
    scores_wide: pd.DataFrame,
    close_panel: pd.DataFrame,
    volume_panel: pd.DataFrame,
    full_columns: pd.Index,
    method: str = "inv_vol",
    k_fn: Callable[[int], int] | None = None,
    cap: float | None = None,
    max_gross: float = 1.0,
    return_rebal_only: bool = False,
) -> tuple[pd.DataFrame, list[float]]:
    """Materialize a [date x symbol] weight schedule the engine can run.

    Per rebalance date t (rows of `scores_wide`):
      1. mask to tradeable coins at t,
      2. take top-k by score,
      3. compute intra-basket weights with `method`,
      4. cap per-name, embed into the full symbol space with a cash buffer.

    Rows BETWEEN rebalances inherit by ffill (we hold). The first rebalance
    with non-empty scores is the start of the strategy; everything before
    that stays in cash.
    """
    if method not in WEIGHTER:
        raise ValueError(f"Unknown method {method!r}. Allowed: {list(WEIGHTER)}")
    weighter = WEIGHTER[method]
    cap_value = cap if cap is not None else pw.MAX_WEIGHT
    k_fn = k_fn or (lambda n: pw.k_from_universe(n))

    asset_ret = close_panel.pct_change(fill_method=None).fillna(0.0)
    tradeable = (volume_panel.fillna(0) > 0) & close_panel.notna()

    # NaN sentinel: only rows we explicitly write get a value; ffill the rest.
    W = pd.DataFrame(np.nan, index=close_panel.index, columns=full_columns)
    hhi_log: list[float] = []

    for t in scores_wide.index:
        row = scores_wide.loc[t]
        if row.isna().all():
            continue
        if t not in tradeable.index:
            continue
        t_mask = tradeable.loc[t]
        # restrict scores to tradeable names available in the score columns
        eligible = row[t_mask.reindex(row.index).fillna(False)].dropna()
        if len(eligible) == 0:
            W.loc[t] = 0.0
            continue

        k = k_fn(len(eligible))
        basket = pw.top_k_select(eligible, k)
        rp = asset_ret.loc[:t]
        bw = weighter(rp, basket)
        if bw is None or len(bw) == 0:
            W.loc[t] = 0.0
            continue
        bw = pw.cap_per_name(bw, cap=cap_value)
        W.loc[t] = pw.normalize_with_cash(bw, full_columns, max_gross=max_gross)
        hhi_log.append(mw.concentration_hhi(bw))

    W_rebal = W.copy()           # NaN sentinel preserved -> Level 4 post-processors
    W_ffilled = W.ffill().fillna(0.0)
    if return_rebal_only:
        return W_rebal, hhi_log
    return W_ffilled, hhi_log


def ffill_to_full(W_rebal_only: pd.DataFrame) -> pd.DataFrame:
    """Public companion to materialize the engine-ready W after post-processing."""
    return W_rebal_only.ffill().fillna(0.0)
