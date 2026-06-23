"""ARIMA comparator (Level 2 — intentionally weak baseline).

BUILD §Level 2: ARIMA on BTC daily returns, as the "econometric" foil to the
LightGBM agent. The point is honest comparison, not a competitive ARIMA — a
well-tuned ARIMA on daily crypto returns is essentially a constant predictor
because returns are close to white noise. We pick a small fixed (p,d,q),
fit only on the training slice each fold, and predict the next 7-day sum.

If statsmodels fails on a degenerate window we fall back to the historical
mean of training returns (still a legitimate "ARIMA(0,0,0) with drift" model).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from statsmodels.tsa.arima.model import ARIMA


class ArimaAgent:
    name = "ArimaAgent"
    ORDER = (2, 0, 1)  # small, fixed (SPEC §2.1 spirit: no per-fold tuning)

    def __init__(self, order: tuple[int, int, int] = ORDER, horizon: int = 7):
        self.order = order
        self.horizon = horizon
        self._fitted_mean: float = 0.0
        self._fitted: bool = False
        self._model_result = None

    def fit(self, returns: pd.Series) -> "ArimaAgent":
        r = returns.dropna()
        if len(r) < 60:
            raise ValueError(f"ArimaAgent.fit: only {len(r)} returns.")
        self._fitted_mean = float(r.mean())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._model_result = ARIMA(r.values, order=self.order).fit()
        except Exception:
            self._model_result = None  # fall back to mean-only
        self._fitted = True
        return self

    def predict_forward_sum(self) -> float:
        """Predict the sum of the next `horizon` daily returns."""
        if not self._fitted:
            raise RuntimeError("ArimaAgent.predict before fit.")
        if self._model_result is None:
            return self._fitted_mean * self.horizon
        try:
            fc = self._model_result.forecast(steps=self.horizon)
            return float(np.asarray(fc).sum())
        except Exception:
            return self._fitted_mean * self.horizon
