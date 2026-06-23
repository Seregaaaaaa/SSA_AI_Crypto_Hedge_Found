"""Aggregator — combines signal-layer agents into a single score per symbol.

In the MVP the signal layer is one agent (QuantAgent), so the aggregator is a
typed pass-through. The structural value is real: the day a sentiment agent
ships, the rest of the system does not learn that fact (interface is fixed).

SPEC §7.2 requires *two* interactions independent of sentiment:
  1. RegimeAgent  -> sizing (gating)  — handled in the driver via gated
     target_vol (calm vs stress).
  2. Supervisor   -> signal (veto)    — handled by `agents.supervisor`.

The aggregator stays at the *selection* layer (who to hold) and does not
re-implement either of those. Keeping the layers separate is the point.
"""
from __future__ import annotations

import pandas as pd

from .contract import AgentOutput


class Aggregator:
    name = "Aggregator"

    def __init__(self, agents=None):
        self.agents = list(agents or [])

    def combine(self, outputs: list[AgentOutput]) -> AgentOutput:
        """MVP rule: if a sentiment agent is present, blend with confidence-
        weighted mean; otherwise pass through the (single) quant agent.

        This is the place to add a future scoring blend without touching
        anything downstream.
        """
        if not outputs:
            raise ValueError("Aggregator.combine: empty input.")
        if len(outputs) == 1:
            return outputs[0]
        # Normalize each agent's scores within itself to a common scale, then
        # average weighted by confidence.
        all_syms = sorted({s for o in outputs for s in o.scores})
        accum = {s: 0.0 for s in all_syms}
        wsum = 0.0
        for o in outputs:
            if not o.scores:
                continue
            vals = pd.Series(o.scores)
            v = (vals - vals.mean()) / (vals.std(ddof=0) or 1.0)
            for s in all_syms:
                accum[s] += float(o.confidence) * float(v.get(s, 0.0))
            wsum += float(o.confidence)
        if wsum > 0:
            for s in accum:
                accum[s] /= wsum
        return AgentOutput(scores=accum, confidence=min(1.0, wsum),
                           timestamp=outputs[0].timestamp,
                           agent_name="Aggregator")


def regime_gated_vol_target(state: str, base: float = 0.50,
                            stress_factor: float = 0.5) -> float:
    """Concrete SPEC §7.2 interaction: regime state changes the *function*
    (vol-target value), not just a slot in a weighted sum."""
    return base * (stress_factor if state == "stress" else 1.0)
