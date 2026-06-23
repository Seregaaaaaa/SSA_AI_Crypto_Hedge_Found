# AI Crypto Hedge Fund — MVP

Concept + technical implementation of an AI-agent driven cryptocurrency
hedge-fund system. Educational project; **not** investment advice and not
production-ready.

> **Honest framing.** The MVP is a **long-only cross-sectional alpha tilt**, not
> market-neutral. The full L/S beta-neutral version (with funding cost and an
> RL execution layer) lives in the concept deck as the natural extension. All
> labels in code and reports follow this distinction.

---

## Repository layout

```
.
├── docs/                 — task brief, concept paper, frozen spec
│   ├── task.pdf          — original assignment
│   ├── CONCEPT.md        — Part 1 conceptual write-up (4 sections, rationale)
│   └── SPEC.md           — frozen MVP parameters (single source of truth)
├── src/
│   ├── data/             — universe, loader, downloader, features, synthetic
│   ├── backtest/         — engine, metrics, walk-forward, significance, baseline
│   ├── portfolio/        — weights, Markowitz comparison, scheduler, risk layer
│   ├── agents/           — quant (LGBM), regime, supervisor, aggregator, sentiment
│   └── models/           — ARIMA comparator
├── notebooks/
│   └── Main_Report.ipynb — single self-contained run of Levels 1–5 (PDF requirement)
├── scripts/
│   ├── build_main_report.py — regenerates Main_Report.ipynb from cell list
│   └── checks.py         — reproducibility & no-leakage smoke checks
├── data/
│   ├── prices.parquet            — daily OHLCV, 120 coins, 2021-01-01 .. 2023-12-31
│   └── sentiment_labels.parquet  — optional LLM-labelled headline sentiment
├── pyproject.toml        — uv / pip install
├── LICENSE               — MIT
└── README.md             — you are here
```

---

## Part 2 — five-level implementation (PDF §Part 2)

| Level | What it covers (PDF) | Where |
|---|---|---|
| **L1** | Baseline strategy on a single coin (SMA crossover on BTC) | `src/backtest/baseline.py` |
| **L2** | Econometric + ML + AI agent on BTC, with significance tests | `src/agents/quant.py`, `src/models/arima.py`, `src/backtest/walkforward.py` |
| **L3** | Static portfolio management on 5–7 coins, Markowitz comparison | `src/portfolio/{weights,markowitz,scheduler}.py` |
| **L4** | Dynamic rebalancing (vol-targeting + deadband, validation-picked) | `src/portfolio/risk.py` |
| **L5** | ≥100-pair universe with regime gating + deterministic kill-switch | `src/agents/{regime,supervisor,aggregator}.py` |

Every level is end-to-end reproducible inside
`notebooks/Main_Report.ipynb`. Each section prints the data-source banner
(`REAL` vs `SYNTHETIC`) — only `REAL` runs produce performance claims; the
synthetic fallback validates pipeline mechanics.

---

## Quick start

```bash
# 1. environment
uv venv && source .venv/bin/activate
uv pip install -e .
# or: python -m venv .venv && source .venv/bin/activate && pip install -e .

# 2. reproducibility checks (~10s, 5 assertions)
python scripts/checks.py

# 3. full notebook (FAST=True ≈ 5–10 min)
jupyter lab notebooks/Main_Report.ipynb        # interactive
# or headless:
jupyter nbconvert --to notebook --execute --inplace notebooks/Main_Report.ipynb
```

If you change the cell list, regenerate the notebook from source:

```bash
python scripts/build_main_report.py
```

### Optional: refresh raw data from Yahoo Finance

`data/prices.parquet` is shipped in the repo (PDF: *"all necessary data must
be included"*). To re-pull or extend the universe:

```bash
python -m src.data.download   # writes data/prices.parquet
```

Edit `src/data/download.py:YF_TICKER` and `src/data/universe.py:LIVE_COINS`
to add tickers.

---

## Reproducibility checks (`scripts/checks.py`)

The PDF asks for reproducible *backtests*, not a unit-test suite. Five
asserts cover the silent failure modes that matter:

1. **No look-ahead.** Shifting the signal one bar forward must not improve
   the strategy → confirms decision[t] uses only data ≤ t.
2. **Dead-coin handling.** After delisting, weight on a dead coin (LUNA) is
   forced to zero by the engine's liquidity mask.
3. **Sane weights.** Σweights ∈ [0, 1] (cash buffer), no NaN.
4. **Sharpe formula.** Hand-computed Sharpe on a tiny example matches
   `metrics.sharpe`.
5. **Determinism.** Two runs with the same seed produce byte-identical
   returns.

---

## Data

Daily OHLCV for **120 coins** over **2021-01-01 .. 2023-12-31** (~5 MB
parquet), sourced from Yahoo Finance. Includes **LUNA + FTT** with their
real collapse trajectories — used for the dead-coin demo in L5.

Honest caveats:
- **Survivorship.** Yahoo's ticker registry is "today-survivor"; full
  point-in-time universe is out of MVP scope (declared in `docs/SPEC.md`).
- **Synthetic fallback.** If `data/prices.parquet` is missing, the loader
  generates a deterministic synthetic panel with the same schema. Every
  notebook section prints a banner — synthetic runs are pipeline validation,
  *not* a performance claim.

---

## Significance, not just point estimates

A single backtest is one path; a single Sharpe is a point estimate of a
random variable. `src/backtest/significance.py` provides:

- **Block bootstrap CI** on Sharpe (preserves autocorrelation).
- **Permutation test** on cross-sectional rank-IC (breaks the
  signal ↔ return link under the null).
- **Random top-k baseline** (does the model beat random selection on the
  same universe?).
- **Deflated Sharpe** (Bailey & López de Prado) — corrects for the number
  of configurations tried.

Anti-p-hacking discipline is enforced operationally: holdout (2023-H2)
is touched once, hyperparameters are frozen in `docs/SPEC.md`, and the
L4 winner is selected on validation (2023-Q2) before holdout evaluation.

---

## What is *not* in scope (deliberately)

The PDF lists these under "Project Future" — they are intentionally absent
from the MVP:

- Live exchange API trading
- Telegram bot interface
- Real-time sentiment from a news provider

A `MockSentimentAgent` exists as a structural demonstration of the
multi-agent Aggregator contract (uses an offline LLM-labelled synthetic
headline corpus). It is **not** the source of the reported results.

---

## Concept material

See `docs/CONCEPT.md` and `docs/SPEC.md` for:

- the four sections required by Part 1 (Hedge Fund Model, Risk Management,
  Portfolio Management, System Architecture);
- justification of each design choice (why long-only MVP, why
  inverse-vol over Markowitz, why a deterministic kill-switch sits
  above the AI signal layer);
- frozen MVP parameters (the contract the code is bound to).

---

## License

MIT — see [LICENSE](LICENSE).
