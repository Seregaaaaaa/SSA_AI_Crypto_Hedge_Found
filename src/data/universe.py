"""Universe + global constants (SPEC §1, §2, §3, §5, §6).

This module is the single source of truth for the project's frozen parameters.
Every other module imports from here; nothing reads magic numbers from elsewhere.
"""
from __future__ import annotations

import pandas as pd

# --- Period (SPEC §2) -------------------------------------------------------
START = "2021-01-01"
END = "2023-12-31"

# Walk-forward train+test ends here; validation = 2023-Q2; holdout = 2023-H2.
WF_END = "2023-03-31"
VAL_START = "2023-04-01"
VAL_END = "2023-06-30"
HOLDOUT_START = "2023-07-01"
HOLDOUT_END = "2023-12-31"

# --- Backtest knobs (SPEC §2, §5, §6) ---------------------------------------
ANNUALIZATION = 365         # crypto trades 24/7; Sharpe uses sqrt(365), not 252.
EMBARGO_BARS = 30           # between train and {test, validation, holdout}.
TARGET_HORIZON_DAYS = 7     # forward-7d log-return target.
REBALANCE_FREQ = "W-MON"    # weekly Monday rebalance.

FEE_RATE = 0.001            # 10 bps on turnover (SPEC §6.2). Slippage omitted.
TARGET_VOL = 0.50           # annualized vol target (SPEC §5).
MAX_LEVERAGE = 1.0          # long-only.
MAX_WEIGHT = 0.35           # per-coin cap (SPEC §5).
BETA_LIMIT = 1.5            # soft portfolio beta cap (SPEC §5).
TOP_K_PCT = 0.20            # top-20% of live universe by signal.

# --- LightGBM fixed hyperparameters (SPEC §3.4; grid-search forbidden) ------
LGBM_PARAMS: dict = {
    "objective": "regression",
    "num_leaves": 31,
    "max_depth": 4,
    "n_estimators": 200,
    "learning_rate": 0.04,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": 1,
}

# --- Universe (SPEC §1, "at least 100" per the task brief) ------------------
# Curated ~100 today-liquid coins for the L5 real run. Tier-1 are the names
# that always had clean Yahoo history over 2021-2023; tier-2 widen the net so
# the L5 universe satisfies the "≥100" requirement on real data. Some tier-2
# tickers may be missing on Yahoo for parts of the window -- the loader's
# liquidity mask and the downloader's `missing` report handle those gracefully
# (the survivors define the real-data universe; PIT remains out of MVP scope).
_TIER1 = [
    "BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "DOT",
    "MATIC", "LINK", "ATOM", "LTC", "BCH", "UNI", "AAVE", "XLM",
    "ALGO", "FIL", "TRX", "ETC", "NEAR", "SAND", "MANA", "AXS",
    "EOS", "CRV", "SUSHI", "COMP", "MKR",
]
_TIER2 = [
    # majors / large alts
    "SHIB", "ICP", "VET", "FTM", "HBAR", "GRT", "AAVE", "EGLD",
    "THETA", "XTZ", "FLOW", "KAVA", "NEO", "MIOTA", "RUNE", "INJ",
    # DeFi / governance
    "1INCH", "BAL", "BAND", "BAT", "CHZ", "ENJ", "GALA", "GMT",
    "KNC", "LRC", "MASK", "OCEAN", "OMG", "REN", "RNDR",
    "STORJ", "YFI", "ZIL", "ZRX", "ANKR", "CELR",
    # mid-cap classics
    "DASH", "ZEC", "WAVES", "ONT", "ICX", "QTUM", "DGB", "RVN",
    "SC", "DCR", "GAS",
    # tokens / Web3 / gaming / metaverse
    "BLZ", "POWR", "REP", "NMR", "RLC", "MTL", "GLM", "OXT", "REQ",
    "FET", "API3", "FORTH", "FXS", "LPT", "ZEN",
    # ecosystem & infra
    "ALCX", "ANT", "BNT", "CTSI", "CVC", "DODO", "ELON",
    "FARM", "INV", "KEEP", "KP3R", "MLN", "MTA", "OGN",
    "PERP", "QKC", "QNT", "RAD", "RSR", "TRB", "TWT",
    # Layer-2 / newer (partial 2021-2023 history is fine; loader masks gaps)
    "OP", "ARB", "APT", "PEPE", "BLUR", "TIA",
]
# Dedup preserving order:
_seen = set()
LIVE_COINS: list[str] = []
for _c in _TIER1 + _TIER2:
    if _c not in _seen:
        _seen.add(_c)
        LIVE_COINS.append(_c)

# Dead-coin demo (SPEC §1, §5.1). Dates = onset of collapse.
DEAD_COINS: dict[str, pd.Timestamp] = {
    "LUNA": pd.Timestamp("2022-05-09"),
    "FTT":  pd.Timestamp("2022-11-08"),
}

ALL_COINS: list[str] = LIVE_COINS + list(DEAD_COINS.keys())

# Per-coin beta to BTC, used ONLY by the synthetic generator to give the
# one-factor structure realistic teeth. Real-data path never reads this.
# Auto-fills any coin we didn't hand-curate, so SYNTH_BETAS stays in sync
# with ALL_COINS as the universe grows.
_HARDCODED_BETAS: dict[str, float] = {
    "BTC": 1.0,
    "ETH": 1.10,  "SOL": 1.45,  "BNB": 0.90,  "XRP": 0.85,  "ADA": 1.20,
    "DOGE": 1.30, "AVAX": 1.50, "DOT": 1.25,  "MATIC": 1.35, "LINK": 1.15,
    "ATOM": 1.25, "LTC": 0.95,  "BCH": 0.90,  "UNI": 1.30,  "AAVE": 1.40,
    "XLM": 1.00,  "ALGO": 1.20, "FIL": 1.35,  "TRX": 0.80,  "ETC": 1.05,
    "NEAR": 1.50, "SAND": 1.55, "MANA": 1.55, "AXS": 1.60,  "EOS": 1.05,
    "CRV": 1.40,  "SUSHI": 1.50, "COMP": 1.30, "MKR": 1.20,
    "LUNA": 1.55, "FTT":  1.30,
}

def _gen_synth_betas(coins: list[str]) -> dict[str, float]:
    """Deterministic beta fill-in for coins outside the hand-curated set."""
    import random
    rng = random.Random(42)
    out = dict(_HARDCODED_BETAS)
    out.setdefault("BTC", 1.0)
    for c in coins:
        if c not in out:
            out[c] = round(rng.uniform(0.8, 1.6), 2)
    return out

SYNTH_BETAS: dict[str, float] = _gen_synth_betas(ALL_COINS)

# Sanity: every coin has a beta.
assert set(SYNTH_BETAS.keys()) >= set(ALL_COINS), \
    f"SYNTH_BETAS missing coins: {set(ALL_COINS) - set(SYNTH_BETAS.keys())}"
