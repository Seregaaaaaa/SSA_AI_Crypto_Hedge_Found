"""Synthetic OHLCV generator.

WHY THIS EXISTS
---------------
The development sandbox cannot reach exchange / Yahoo / Kaggle endpoints (network
allowlist). To prove the *entire* pipeline runs end-to-end and to validate the
backtest engine and leakage guards on controlled data, we generate a realistic
synthetic universe with the SAME schema as the real-data path (`download.py`).

This is NOT a shortcut around real backtesting: the real-data loader is the
canonical path (run `download.py` on a machine with internet, or enable the hosts
in network settings). Synthetic data is a labelled fallback + test fixture.

WHAT MAKES IT REALISTIC (so it exercises every code path)
---------------------------------------------------------
* BTC is a market factor with REGIME SWITCHING: bull 2021 -> bear 2022 -> recovery
  2023, each with its own drift and volatility.
* Fat tails: Student-t innovations (not Gaussian).
* Volatility clustering: EWMA-driven conditional volatility.
* Each coin: r_i = alpha_i + beta_i * r_btc + idio_i  (a one-factor model), so the
  beta feature and the "alts are BTC with leverage" trap have real structure.
* Dead coins (LUNA, FTT) collapse on their real historical dates, decay to ~0,
  volume goes to 0, then the series ends (delisting) -> the liquidity mask must
  handle them.

Deterministic given a seed (SPEC §9 reproducibility).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import universe as U


def _regime_params(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Daily BTC drift (mu) and base volatility (sigma) per date, by regime.

    Bull 2021: positive drift, moderate vol.
    Bear 2022: negative drift, high vol.
    Recovery 2023: mild positive drift, lower vol.
    """
    mu = np.empty(len(dates))
    sig = np.empty(len(dates))
    for i, d in enumerate(dates):
        if d.year == 2021:
            mu[i], sig[i] = 0.0022, 0.035      # bull
        elif d.year == 2022:
            mu[i], sig[i] = -0.0018, 0.050     # bear (LUNA, FTX)
        else:
            mu[i], sig[i] = 0.0010, 0.030      # recovery
    return mu, sig


def _fat_tailed_vol_clustered(
    n: int, base_sig: np.ndarray, rng: np.random.Generator, df_t: float = 5.0
) -> np.ndarray:
    """Return innovations with Student-t fat tails and EWMA vol clustering."""
    raw = rng.standard_t(df_t, size=n) / np.sqrt(df_t / (df_t - 2))  # unit variance
    # EWMA conditional vol: sigma_t^2 = (1-l)*shock_{t-1}^2 + l*sigma_{t-1}^2
    lam = 0.94
    cond = np.empty(n)
    cond[0] = base_sig[0]
    for t in range(1, n):
        prev_shock = (raw[t - 1] * cond[t - 1]) ** 2
        cond[t] = np.sqrt((1 - lam) * prev_shock + lam * cond[t - 1] ** 2)
        cond[t] = 0.5 * cond[t] + 0.5 * base_sig[t]  # anchor to regime base
    return raw * cond


def _close_to_ohlcv(
    close: np.ndarray, rng: np.random.Generator, dollar_vol_scale: float
) -> pd.DataFrame:
    """Derive plausible O/H/L and volume from a close series."""
    n = len(close)
    ret = np.diff(np.log(close), prepend=np.log(close[0]))
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1]  # open = previous close (daily crypto convention)
    intraday = np.abs(ret) + rng.uniform(0.005, 0.02, n)
    high = np.maximum(open_, close) * (1 + intraday * rng.uniform(0.2, 0.8, n))
    low = np.minimum(open_, close) * (1 - intraday * rng.uniform(0.2, 0.8, n))
    # Volume correlates with |return|; lognormal noise. Scale ~ market cap proxy.
    vol = dollar_vol_scale * np.exp(rng.normal(0, 0.4, n)) * (1 + 8 * np.abs(ret))
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": vol})


def generate(seed: int = 42) -> pd.DataFrame:
    """Generate a tidy long-format OHLCV panel for the full universe.

    Returns columns: [date, symbol, open, high, low, close, volume].
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(U.START, U.END, freq="D")  # crypto trades 24/7
    n = len(dates)

    mu, base_sig = _regime_params(dates)

    # --- Market factor: BTC ---------------------------------------------------
    btc_innov = _fat_tailed_vol_clustered(n, base_sig, rng)
    btc_ret = mu + btc_innov
    btc_close = 29000 * np.exp(np.cumsum(btc_ret))  # start ~$29k (Jan 2021)

    frames = []

    # Liquidity scale per coin (rough market-cap proxy for dollar volume)
    liq_scale = {c: s for c, s in zip(
        U.ALL_COINS,
        rng.uniform(0.3, 1.0, len(U.ALL_COINS)))}
    liq_scale["BTC"] = 3.0
    liq_scale["ETH"] = 2.0

    for coin in U.ALL_COINS:
        beta = U.SYNTH_BETAS[coin]
        if coin == "BTC":
            close = btc_close
        else:
            # idiosyncratic component: own fat-tailed, vol-clustered noise
            idio_sig = base_sig * rng.uniform(0.6, 1.3)
            idio = _fat_tailed_vol_clustered(n, idio_sig, rng) * 0.7
            alpha = rng.normal(0, 0.0004, n)  # tiny idiosyncratic drift
            ret = alpha + beta * btc_ret + idio
            start_price = rng.uniform(0.3, 120)
            close = start_price * np.exp(np.cumsum(ret))

        df = _close_to_ohlcv(close, rng, liq_scale[coin] * 1e9)
        df.insert(0, "symbol", coin)
        df.insert(0, "date", dates)

        # --- Dead-coin collapse + delisting -----------------------------------
        if coin in U.DEAD_COINS:
            cdate = U.DEAD_COINS[coin]
            mask_after = df["date"] >= cdate
            # crash to ~0 over 5 days then flatline near zero
            days_since = (df["date"] - cdate).dt.days.clip(lower=0)
            decay = np.exp(-days_since / 1.5)  # ~99% gone in a few days
            collapse_factor = np.where(mask_after, np.maximum(decay, 1e-4), 1.0)
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col] * collapse_factor
            # volume spikes during collapse then dies
            spike = np.where((days_since >= 0) & (days_since <= 3), 6.0, 1.0)
            df["volume"] = df["volume"] * spike
            # delisting: 10 days after collapse, series ends (rows dropped)
            delist = cdate + pd.Timedelta(days=10)
            df = df[df["date"] <= delist].copy()
            # final days: volume -> 0 (untradeable)
            dead_tail = df["date"] >= (cdate + pd.Timedelta(days=4))
            df.loc[dead_tail, "volume"] = 0.0

        frames.append(df)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
    # guard: prices strictly positive
    for col in ["open", "high", "low", "close"]:
        panel[col] = panel[col].clip(lower=1e-6)
    return panel


if __name__ == "__main__":
    p = generate()
    print("rows:", len(p), "| symbols:", p["symbol"].nunique())
    print("date range:", p["date"].min().date(), "->", p["date"].max().date())
    print(p.groupby("symbol")["date"].agg(["min", "max", "count"]).loc[
        ["BTC", "ETH", "SOL", "LUNA", "FTT"]])
