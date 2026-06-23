"""Supervisor — deterministic kill-switch with right-of-veto (SPEC §5.1, §7).

The supervisor sits ABOVE the signal layer. It reads the strategy's equity
trajectory and, when the drawdown breaches a ladder threshold, sets gross
exposure to zero (all cash) for the remainder of the cooldown window.

Two-pass operationally: caller first runs the engine on the base weights to
obtain a "preview" equity curve, hands it to `kill_switch_mask`, and re-runs
the engine with the masked weights. Inconsistency vs the strict closed-loop
formulation is small and bounded: the SPEC says deterministic detection
ladder, NOT closed-loop optimisation. This keeps the artifact simple and
auditable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class KillSwitchLadder:
    """Drawdown thresholds and the cooldown for each rung."""
    levels: tuple[tuple[float, int], ...] = (
        (-0.10, 7),    # mild:   -10%  -> 1 week in cash
        (-0.15, 14),   # bad:    -15%  -> 2 weeks
        (-0.20, 30),   # severe: -20%  -> 1 month
    )


class Supervisor:
    name = "Supervisor"

    def __init__(self, ladder: KillSwitchLadder = KillSwitchLadder(),
                 peak_window: int | None = 90):
        """`peak_window` = trailing horizon for the running peak (None = all-time).

        Multi-year backtests with deep regime drawdowns (crypto 2022) make an
        all-time cummax a one-way trap: once -50% from a 2021 peak, every
        rung is permanently breached and the strategy stays in cash through
        the recovery. A rolling 3-month peak ties the kill-switch to RECENT
        risk, which is what a deterministic ops stop is actually measuring.
        """
        self.ladder = ladder
        self.peak_window = peak_window

    def kill_switch_mask(self, equity: pd.Series) -> pd.Series:
        """Return a boolean Series indexed like equity: True = stay in cash today.

        At each bar, compute drawdown from the trailing peak (rolling or
        all-time, per `peak_window`). Find the most severe rung whose
        threshold is breached, mark the next `cooldown` bars as cash. A
        deeper breach during cooldown extends it.
        """
        eq = equity.dropna()
        if self.peak_window is None:
            peak = eq.cummax()
        else:
            peak = eq.rolling(self.peak_window, min_periods=1).max()
        dd = eq / peak - 1.0
        mask = pd.Series(False, index=eq.index)
        cooldown_until_idx = -1
        idx = list(eq.index)
        for i, t in enumerate(idx):
            d = dd.iloc[i]
            # check rungs from most severe to least
            for threshold, cooldown in sorted(self.ladder.levels, key=lambda x: x[0]):
                if d <= threshold:
                    cooldown_until_idx = max(cooldown_until_idx, i + cooldown)
                    break
            if i <= cooldown_until_idx:
                mask.iloc[i] = True
        return mask.reindex(equity.index, fill_value=False)


def apply_kill_switch(W_full: pd.DataFrame, equity_preview: pd.Series,
                      sup: Supervisor | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Zero out ALL weights on the days the kill-switch is firing.

    Returns (W_masked, mask). The mask is the bool Series of "in cash" days.
    """
    sup = sup or Supervisor()
    mask = sup.kill_switch_mask(equity_preview)
    W2 = W_full.copy()
    W2.loc[mask] = 0.0
    return W2, mask
