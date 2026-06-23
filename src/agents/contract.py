"""Typed agent I/O contract (SPEC §7).

Every agent — quant, regime, sentiment, supervisor — emits an `AgentOutput`.
Pydantic gives us a hard interface that the Aggregator can rely on without
sprawling `if isinstance` chains. This is the structural answer to the
"modularity / interaction" requirement of the task.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class AgentOutput(BaseModel):
    """A single agent's verdict for one decision timestamp.

    `scores` may be ranks, predicted returns, or any monotone quantity used
    by the Aggregator to compare assets cross-sectionally. The Aggregator
    treats higher = better, so signed signals must be pre-aligned.
    """
    model_config = {"arbitrary_types_allowed": True}

    scores: dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    timestamp: pd.Timestamp
    agent_name: str

    @field_validator("timestamp", mode="before")
    @classmethod
    def _to_ts(cls, v):
        return pd.Timestamp(v)


class RegimeOutput(BaseModel):
    """RegimeAgent verdict (SPEC §7, §7.2). Drives sizing, not selection."""
    state: Literal["calm", "stress"]
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    realized_vol: float
    timestamp: pd.Timestamp
    agent_name: str = "RegimeAgent"

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("timestamp", mode="before")
    @classmethod
    def _to_ts(cls, v):
        return pd.Timestamp(v)
