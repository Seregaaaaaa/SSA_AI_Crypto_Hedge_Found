"""Source-agnostic data loader (SPEC §10).

Priority:
  1. Real-data parquet at data/prices.parquet  -> source = "REAL"
  2. Synthetic generator (deterministic seed)  -> source = "SYNTHETIC"

The synthetic path is the SANDBOX FALLBACK. It validates the pipeline; it is
NOT a result (SPEC §10). Every notebook section reads `source` and prints a
banner; performance claims are gated to source == "REAL".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import synthetic
from . import universe as U


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
PRICES_PARQUET = DATA_DIR / "prices.parquet"

SYNTHETIC_BANNER = "SYNTHETIC — pipeline validation only (no performance claims)"
REAL_BANNER = "REAL — exchange/Kaggle OHLCV via data/prices.parquet"


@dataclass
class PriceData:
    panel: pd.DataFrame      # tidy long: [date, symbol, open, high, low, close, volume]
    close: pd.DataFrame      # wide [date x symbol]
    volume: pd.DataFrame     # wide [date x symbol]
    source: str              # "REAL" or "SYNTHETIC"
    banner: str

    def __repr__(self) -> str:
        return (f"PriceData(source={self.source!r}, "
                f"symbols={self.close.shape[1]}, "
                f"dates={self.close.shape[0]}, "
                f"range={self.close.index.min().date()}..{self.close.index.max().date()})")


def _to_wide(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    wide = panel.pivot(index="date", columns="symbol", values=col)
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def load(force_synthetic: bool = False, seed: int = 42) -> PriceData:
    """Load OHLCV; prefer real parquet, fall back to synthetic.

    Real-data schema expected: long format with columns
        date (datetime), symbol (str), open, high, low, close, volume (floats).
    Anything else (e.g. wide CSV) — convert before saving.
    """
    if not force_synthetic and PRICES_PARQUET.exists():
        panel = pd.read_parquet(PRICES_PARQUET)
        panel["date"] = pd.to_datetime(panel["date"])
        source, banner = "REAL", REAL_BANNER
    else:
        panel = synthetic.generate(seed=seed)
        source, banner = "SYNTHETIC", SYNTHETIC_BANNER

    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
    # Defensive cleaning: zero or negative prices are bad-data artifacts
    # (e.g. a Yahoo blip on a thinly-traded coin's launch day). Treating them
    # as missing prevents `pct_change` from producing inf / NaN downstream and
    # lets the engine's liquidity mask zero the weight at that bar.
    bad = (panel["close"] <= 0)
    if bad.any():
        n_bad = int(bad.sum())
        panel.loc[bad, ["open", "high", "low", "close", "volume"]] = float("nan")
        print(f"[loader] cleaned {n_bad} rows with close<=0 (treated as missing)")

    close = _to_wide(panel, "close")
    volume = _to_wide(panel, "volume")
    return PriceData(panel=panel, close=close, volume=volume,
                     source=source, banner=banner)


def price_volume(panel_or_data) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (close, volume) wide frames from either a panel or PriceData."""
    if isinstance(panel_or_data, PriceData):
        return panel_or_data.close, panel_or_data.volume
    panel = panel_or_data
    return _to_wide(panel, "close"), _to_wide(panel, "volume")


def slice_dates(df: pd.DataFrame, start: str | pd.Timestamp,
                end: str | pd.Timestamp) -> pd.DataFrame:
    """Inclusive date slice on a DatetimeIndex frame."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    return df.loc[(df.index >= start) & (df.index <= end)]


def print_banner(data: PriceData) -> None:
    """Print the data-source banner — every notebook section MUST call this."""
    rule = "=" * 72
    print(rule)
    print(f"DATA SOURCE: {data.source}")
    print(data.banner)
    print(f"Symbols: {data.close.shape[1]} | "
          f"Date range: {data.close.index.min().date()} -> "
          f"{data.close.index.max().date()} | "
          f"Bars: {data.close.shape[0]}")
    print(rule)
