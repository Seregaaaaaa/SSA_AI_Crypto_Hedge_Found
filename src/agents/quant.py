"""QuantAgent — LightGBM ranking wrapper (SPEC §7, §3.4).

Thin wrapper around LightGBM that (a) enforces the frozen hyperparameters
(no grid-search, ever — SPEC §3.4), and (b) emits an AgentOutput so the
Aggregator does not care that there is a tree-based model inside.

Single-asset mode (Level 2): regress forward-7d log-return on the per-asset
feature block, predict for the latest row. The Aggregator on a one-asset
universe is a degenerate identity; the typed contract still holds.

Panel mode (Level 3+): pooled cross-sectional regression on the cross-sec-
normalized panel, predicting the demeaned forward return. Predictions are
ranked WITHIN date to select the top-k.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

# LightGBM 4.x sklearn shim emits a spurious "no feature names" warning even
# when both fit and predict are given numpy arrays. Cosmetic; silence it once.
warnings.filterwarnings(
    "ignore",
    message=".*does not have valid feature names.*",
    category=UserWarning,
)

from ..data.universe import LGBM_PARAMS
from .contract import AgentOutput


class QuantAgent:
    name = "QuantAgent"

    def __init__(self, params: dict | None = None):
        self.params = dict(LGBM_PARAMS if params is None else params)
        self.model: lgb.LGBMRegressor | None = None
        self.feature_names_: list[str] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "QuantAgent":
        """Fit on a clean (X, y); caller is responsible for the train slice
        and embargo (walk-forward harness handles both)."""
        m = X.notna().all(axis=1) & y.notna()
        X_, y_ = X.loc[m], y.loc[m]
        if len(X_) < 50:
            raise ValueError(f"QuantAgent.fit: only {len(X_)} clean rows.")
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X_.values, y_.values)
        self.feature_names_ = list(X_.columns)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise RuntimeError("QuantAgent.predict before fit.")
        # tolerate NaN rows by predicting NaN for them, not crashing
        out = pd.Series(np.nan, index=X.index, name="pred")
        m = X.notna().all(axis=1)
        if m.any():
            out.loc[m] = self.model.predict(X.loc[m, self.feature_names_].values)
        return out

    # --- agent-contract surface --------------------------------------------
    def emit(self, scores_by_symbol: dict[str, float],
             timestamp: pd.Timestamp,
             confidence: float = 1.0) -> AgentOutput:
        return AgentOutput(scores=scores_by_symbol, confidence=confidence,
                           timestamp=timestamp, agent_name=self.name)
