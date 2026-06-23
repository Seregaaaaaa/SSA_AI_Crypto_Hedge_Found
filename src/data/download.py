"""Real-data downloader (SPEC §10 canonical path).

Pulls daily OHLCV from Yahoo Finance for the universe declared in `universe.py`
and writes a long-format parquet to `data/prices.parquet`. The loader picks it
up automatically and switches the source banner from SYNTHETIC -> REAL.

Why Yahoo:
* no API key, no payment, no allowlist trouble;
* daily granularity is what the SPEC asks for;
* covers BTC/ETH/most majors back to 2017;
* delisted coins (LUNA, FTT) return what was traded — exactly what we want
  for the dead-coin demo: data that ends when the coin died.

Caveats (honest):
* Some smaller alts have ticker collisions / no Yahoo mapping; we skip those
  and report the gap rather than silently substituting.
* "LUNA-USD" on Yahoo is Terra Classic (LUNC) post-rebrand; for pre-collapse
  Terra LUNA we try the original ticker series and accept what comes back.
* Yahoo data is "today-survivor" by ticker registry; full PIT universe is out
  of MVP scope (SPEC §1) — survivorship caveat stays in the README.

Run with:
    python -m src.data.download
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from . import universe as U


# Map our internal coin symbol -> Yahoo Finance ticker. Adjust here if Yahoo
# changes a mapping; keep this table close to LIVE_COINS / DEAD_COINS.
YF_TICKER: dict[str, str] = {
    # --- Tier-1: 30 well-tested names with clean 2021-2023 history ---------
    "BTC":   "BTC-USD",   "ETH":   "ETH-USD",   "SOL":   "SOL-USD",
    "BNB":   "BNB-USD",   "XRP":   "XRP-USD",   "ADA":   "ADA-USD",
    "DOGE":  "DOGE-USD",  "AVAX":  "AVAX-USD",  "DOT":   "DOT-USD",
    "MATIC": "MATIC-USD", "LINK":  "LINK-USD",  "ATOM":  "ATOM-USD",
    "LTC":   "LTC-USD",   "BCH":   "BCH-USD",   "UNI":   "UNI7083-USD",
    "AAVE":  "AAVE-USD",  "XLM":   "XLM-USD",   "ALGO":  "ALGO-USD",
    "FIL":   "FIL-USD",   "TRX":   "TRX-USD",   "ETC":   "ETC-USD",
    "NEAR":  "NEAR-USD",  "SAND":  "SAND-USD",  "MANA":  "MANA-USD",
    "AXS":   "AXS-USD",   "EOS":   "EOS-USD",   "CRV":   "CRV-USD",
    "SUSHI": "SUSHI-USD", "COMP":  "COMP-USD",  "MKR":   "MKR-USD",

    # --- Tier-2: extend toward "at least 100" per the task brief -----------
    # majors / large alts
    "SHIB":  "SHIB-USD",  "ICP":   "ICP-USD",   "VET":   "VET-USD",
    "FTM":   "FTM-USD",   "HBAR":  "HBAR-USD",  "GRT":   "GRT-USD",
    "EGLD":  "EGLD-USD",  "THETA": "THETA-USD", "XTZ":   "XTZ-USD",
    "FLOW":  "FLOW-USD",  "KAVA":  "KAVA-USD",  "NEO":   "NEO-USD",
    "MIOTA": "MIOTA-USD", "RUNE":  "RUNE-USD",  "INJ":   "INJ-USD",

    # DeFi / governance
    "1INCH": "1INCH-USD", "BAL":   "BAL-USD",   "BAND":  "BAND-USD",
    "BAT":   "BAT-USD",   "CHZ":   "CHZ-USD",   "ENJ":   "ENJ-USD",
    "GALA":  "GALA-USD",  "GMT":   "GMT-USD",   "KNC":   "KNC-USD",
    "LRC":   "LRC-USD",   "MASK":  "MASK-USD",  "OCEAN": "OCEAN-USD",
    "OMG":   "OMG-USD",   "REN":   "REN-USD",   "RNDR":  "RNDR-USD",
    "STORJ": "STORJ-USD", "YFI":   "YFI-USD",   "ZIL":   "ZIL-USD",
    "ZRX":   "ZRX-USD",   "ANKR":  "ANKR-USD",  "CELR":  "CELR-USD",

    # mid-cap classics
    "DASH":  "DASH-USD",  "ZEC":   "ZEC-USD",   "WAVES": "WAVES-USD",
    "ONT":   "ONT-USD",   "ICX":   "ICX-USD",   "QTUM":  "QTUM-USD",
    "DGB":   "DGB-USD",   "RVN":   "RVN-USD",   "SC":    "SC-USD",
    "DCR":   "DCR-USD",   "GAS":   "GAS-USD",

    # tokens / Web3 / gaming / metaverse
    "BLZ":   "BLZ-USD",   "POWR":  "POWR-USD",  "REP":   "REP-USD",
    "NMR":   "NMR-USD",   "RLC":   "RLC-USD",   "MTL":   "MTL-USD",
    "GLM":   "GLM-USD",   "OXT":   "OXT-USD",   "REQ":   "REQ-USD",
    "FET":   "FET-USD",   "API3":  "API3-USD",  "FORTH": "FORTH-USD",
    "FXS":   "FXS-USD",   "LPT":   "LPT-USD",   "ZEN":   "ZEN-USD",

    # ecosystem & infra
    "ALCX":  "ALCX-USD",  "ANT":   "ANT-USD",   "BNT":   "BNT-USD",
    "CTSI":  "CTSI-USD",  "CVC":   "CVC-USD",   "DODO":  "DODO-USD",
    "ELON":  "ELON-USD",  "FARM":  "FARM-USD",  "INV":   "INV-USD",
    "KEEP":  "KEEP-USD",  "KP3R":  "KP3R-USD",  "MLN":   "MLN-USD",
    "MTA":   "MTA-USD",   "OGN":   "OGN-USD",   "PERP":  "PERP-USD",
    "QKC":   "QKC-USD",   "QNT":   "QNT-USD",   "RAD":   "RAD-USD",
    "RSR":   "RSR-USD",   "TRB":   "TRB-USD",   "TWT":   "TWT-USD",

    # Layer-2 / late launches (partial coverage is fine; mask handles gaps)
    "OP":    "OP-USD",    "ARB":   "ARB11841-USD",
    "APT":   "APT21794-USD", "PEPE": "PEPE24478-USD",
    "BLUR":  "BLUR-USD",  "TIA":   "TIA22861-USD",

    # Dead coins. LUNA on Yahoo is Terra Classic (post-rebrand) -- pre-collapse
    # data is what we get; the engine's liquidity mask handles the tail.
    "LUNA":  "LUNA-USD",  "FTT":   "FTT-USD",
}


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PARQUET = REPO_ROOT / "data" / "prices.parquet"


def _fetch_one(symbol: str, yf_ticker: str,
               start: str, end: str, retries: int = 4) -> pd.DataFrame | None:
    """One ticker -> long DataFrame [date, symbol, OHLCV] or None on failure.

    Retries on both exceptions AND empty results -- yfinance under rate-limit
    silently returns an empty frame rather than raising, and that mode looked
    like a permanent miss in earlier versions of this loop.
    """
    last_err = None
    for attempt in range(retries):
        try:
            df = yf.download(yf_ticker, start=start, end=end,
                             progress=False, auto_adjust=False, threads=False)
            if df is None or df.empty:
                last_err = "empty"
                time.sleep(1.5 + 0.5 * attempt)  # backoff on suspected rate-limit
                continue
            # yfinance returns a MultiIndex column header (Price level x Ticker).
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.reset_index().rename(columns={
                "Date": "date", "Open": "open", "High": "high",
                "Low": "low", "Close": "close", "Volume": "volume",
            })
            keep = ["date", "open", "high", "low", "close", "volume"]
            df = df[keep].copy()
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
            df["symbol"] = symbol
            df = df[["date", "symbol"] + keep[1:]]
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            return df.dropna(subset=["close"])
        except Exception as e:
            if attempt + 1 == retries:
                print(f"  [{symbol}] failed after {retries} tries: {e}")
                return None
            time.sleep(1.0)
    return None


def download_all(start: str = U.START, end: str = U.END,
                 verbose: bool = True) -> pd.DataFrame:
    """Pull every mapped symbol; return one long-format panel."""
    # yfinance `end` is exclusive -- add a day so we keep the last bar.
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frames, missing = [], []
    for sym in U.ALL_COINS:
        yt = YF_TICKER.get(sym)
        if yt is None:
            missing.append(sym)
            continue
        df = _fetch_one(sym, yt, start, end_exclusive)
        if df is None or df.empty:
            missing.append(sym)
            if verbose:
                print(f"  [{sym:6s}] no data")
            time.sleep(0.3)  # be polite to yfinance
            continue
        if verbose:
            d0, d1 = df["date"].min().date(), df["date"].max().date()
            print(f"  [{sym:6s}] {len(df):4d} bars   {d0} -> {d1}")
        frames.append(df)
        time.sleep(0.3)

    if not frames:
        raise RuntimeError("yfinance returned nothing for any symbol.")
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)

    print()
    print(f"Total symbols pulled : {panel['symbol'].nunique()}")
    print(f"Total rows           : {len(panel):,}")
    print(f"Date range           : {panel['date'].min().date()} -> {panel['date'].max().date()}")
    if missing:
        print(f"Missing ({len(missing)}): {missing}")
    return panel


def main() -> int:
    print(f"Downloading {len(YF_TICKER)} symbols from {U.START} .. {U.END} (yfinance)...")
    panel = download_all()
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT_PARQUET, index=False)
    size_mb = OUT_PARQUET.stat().st_size / 1024**2
    print(f"\nwrote {OUT_PARQUET}  ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
