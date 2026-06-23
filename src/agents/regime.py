"""RegimeAgent — calm/stress classifier driven by realized vol (SPEC §7).

Single decision rule: "stress" when BTC realized vol exceeds the historical
expanding `threshold_percentile` (default 70th). This is the cheapest possible
regime detector that is still grounded in data, and it satisfies SPEC §7.2
(interaction is REAL: stress lowers target_vol / raises cash floor — the
function changes, not the input weighting).

The classifier uses EXPANDING percentile (not rolling), so by t we only know
the percentile of vol observed up to and including t -- no peek-ahead.
"""
from __future__ import annotations

import pandas as pd

from .contract import RegimeOutput


class RegimeAgent:
    name = "RegimeAgent"

    def __init__(self, threshold_percentile: float = 0.70, min_history: int = 90):
        self.q = float(threshold_percentile)
        self.min_history = int(min_history)

    def classify_series(self, est_vol: pd.Series) -> pd.Series:
        """For each date, return 'calm' or 'stress' based on expanding percentile."""
        v = est_vol.dropna()
        # expanding quantile -- shift(1) to make today's threshold use yesterday's
        # history (defense in depth on top of "vol at t uses returns <= t").
        thr = v.expanding(min_periods=self.min_history).quantile(self.q).shift(1)
        states = pd.Series("calm", index=v.index, name="regime")
        states[v > thr] = "stress"
        return states

    def at(self, est_vol: pd.Series, t: pd.Timestamp) -> RegimeOutput:
        s = self.classify_series(est_vol)
        state = s.get(t, "calm")
        return RegimeOutput(
            state=state, realized_vol=float(est_vol.get(t, 0.0)),
            timestamp=t, agent_name=self.name,
        )
