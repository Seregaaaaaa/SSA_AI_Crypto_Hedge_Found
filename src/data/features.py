"""Feature engineering (SPEC §3.1, §3.2).

Everything is computed on close[t] from data <= t. The engine applies any
weight derived from these features one bar later (t+1), so as long as we never
compute a feature using close[t+1+] we are leakage-free.

All features are stationary by construction (returns / ratios / RSI / MACD /
rolling z-scores), not raw price levels (SPEC §3.1). Cross-sectional rescaling
to per-date z-scores (SPEC §3.2) is applied by `cross_sectional_zscore` —
needed from Level 3 on; harmless on a single asset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .universe import TARGET_HORIZON_DAYS


FEATURE_WINDOWS = (1, 3, 7, 14, 30)   # log-return horizons
VOL_SPANS = (14, 30)                  # EWMA spans
RSI_PERIOD = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
BETA_WINDOW = 60                      # rolling regression window for beta
MAX_FEATURE_WINDOW = max(MACD_SLOW, BETA_WINDOW)  # informs embargo lower bound


# ----------------------------- atomic features -----------------------------

def _log_return(close: pd.Series, n: int) -> pd.Series:
    return np.log(close / close.shift(n))


def _rsi(close: pd.Series, n: int = RSI_PERIOD) -> pd.Series:
    """Classic Wilder RSI, normalized to [-1, 1] for stability with trees."""
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    # Wilder's smoothing == EWMA with alpha=1/n
    avg_up = up.ewm(alpha=1.0 / n, adjust=False).mean()
    avg_dn = down.ewm(alpha=1.0 / n, adjust=False).mean()
    rs = avg_up / avg_dn.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return ((rsi - 50.0) / 50.0).rename("rsi_norm")


def _macd(close: pd.Series) -> pd.DataFrame:
    """MACD line and signal, normalized by close (so it scales across regimes)."""
    ema_fast = close.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = close.ewm(span=MACD_SLOW, adjust=False).mean()
    macd_line = (ema_fast - ema_slow) / close
    signal = macd_line.ewm(span=MACD_SIGNAL, adjust=False).mean()
    return pd.DataFrame({"macd": macd_line, "macd_signal": signal,
                         "macd_hist": macd_line - signal})


def _ewma_vol(returns: pd.Series, span: int) -> pd.Series:
    return returns.ewm(span=span, adjust=False).std()


def _rolling_beta(coin_ret: pd.Series, btc_ret: pd.Series,
                  window: int = BETA_WINDOW) -> pd.Series:
    """OLS beta of coin returns on BTC returns over a rolling window."""
    cov = coin_ret.rolling(window).cov(btc_ret)
    var = btc_ret.rolling(window).var()
    return (cov / var.replace(0.0, np.nan)).rename("beta_btc")


# ----------------------------- per-asset block ------------------------------

def build_asset_features(close: pd.Series, volume: pd.Series,
                         btc_ret: pd.Series | None = None) -> pd.DataFrame:
    """Compute the SPEC §3.1 feature block for a single asset.

    `btc_ret` is required to compute the beta-to-BTC feature for an alt; pass
    None for BTC itself (the beta feature is then omitted — beta-to-self = 1).
    """
    ret_1d = np.log(close / close.shift(1))
    feats = {f"logret_{n}d": _log_return(close, n) for n in FEATURE_WINDOWS}
    for s in VOL_SPANS:
        feats[f"ewma_vol_{s}"] = _ewma_vol(ret_1d, s)
    feats["vol_pct_chg"] = volume.pct_change(fill_method=None)
    feats["vol_z_30"] = ((volume - volume.rolling(30).mean())
                        / volume.rolling(30).std())
    feats["rsi_norm"] = _rsi(close)
    macd_df = _macd(close)
    for col in macd_df.columns:
        feats[col] = macd_df[col]
    feats["mom_30_14"] = (_log_return(close, 30) - _log_return(close, 14))

    if btc_ret is not None:
        feats["beta_btc"] = _rolling_beta(ret_1d, btc_ret)

    df = pd.DataFrame(feats)
    return df.replace([np.inf, -np.inf], np.nan)


# --------------------------- panel-level builders ---------------------------

def build_panel_features(close: pd.DataFrame, volume: pd.DataFrame,
                         btc_symbol: str = "BTC") -> pd.DataFrame:
    """Per-coin features stacked into a long DataFrame.

    Returns a MultiIndex-rowed frame with index [date, symbol].
    """
    btc_ret = np.log(close[btc_symbol] / close[btc_symbol].shift(1))
    blocks = []
    for sym in close.columns:
        block = build_asset_features(
            close[sym], volume[sym],
            btc_ret=(None if sym == btc_symbol else btc_ret),
        )
        block["symbol"] = sym
        blocks.append(block)
    long = pd.concat(blocks)
    long.index.name = "date"
    long = long.set_index("symbol", append=True).sort_index()
    # MultiIndex order is (date, symbol).
    return long


def cross_sectional_zscore(panel_features: pd.DataFrame) -> pd.DataFrame:
    """Z-score every feature WITHIN each date (SPEC §3.2).

    Per the SPEC, this "looks across coins on the same date" -> no temporal
    leakage. The transform is applied to the whole panel (train+test) safely.
    """
    def _z(g: pd.DataFrame) -> pd.DataFrame:
        mu, sd = g.mean(), g.std(ddof=0)
        return (g - mu) / sd.replace(0.0, np.nan)
    # `date` is the outer level after swaplevel above; group on it.
    return panel_features.groupby(level="date", group_keys=False).apply(_z)


# --------------------------------- target -----------------------------------

def forward_log_return(close: pd.Series | pd.DataFrame,
                       horizon: int = TARGET_HORIZON_DAYS) -> pd.Series | pd.DataFrame:
    """y_t = log(close[t+h] / close[t]).  USE ONLY FOR TRAINING/EVAL, not for
    decisions: by definition this looks h bars into the future at time t."""
    return np.log(close.shift(-horizon) / close)


def cross_sectional_demean(target_wide: pd.DataFrame) -> pd.DataFrame:
    """Subtract the cross-sectional mean per date (SPEC §3.3, Level 3+).

    On a single column this collapses to zero — caller is responsible for
    NOT applying it on a single-asset run (BUILD warns explicitly).
    """
    return target_wide.sub(target_wide.mean(axis=1), axis=0)
