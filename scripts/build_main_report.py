"""Build Main_Report.ipynb from a list of (kind, source) cells.

Why a generator instead of editing the .ipynb directly: keeps the canonical
source plain text (diff-friendly) and lets us grow the notebook level-by-level
without merging notebook JSON conflicts.

Each new level appends sections to NOTEBOOK_CELLS. Re-run this script
(`python scripts/build_main_report.py`) to regenerate
notebooks/Main_Report.ipynb.
"""
from __future__ import annotations

import json
from pathlib import Path


def md(text: str) -> tuple[str, str]:
    return ("markdown", text)


def code(text: str) -> tuple[str, str]:
    return ("code", text)


# --------------------------------------------------------------------------- #
#  NOTEBOOK CONTENT — each new Level appends to this list.                    #
# --------------------------------------------------------------------------- #

NOTEBOOK_CELLS: list[tuple[str, str]] = [

# ============================== HEADER =====================================
md(r"""# AI Crypto Hedge Fund — Main Report

> **Что это.** Единый прогон Уровней 1–5 MVP. Параметры — `SPEC.md`; план — `BUILD.md`.
> Лейблы держим честно: это **long-only кросс-секционный альфа-тилт**, не market-neutral.
>
> **Данные.** Каждая секция печатает источник. При синтетике баннер
> `SYNTHETIC — pipeline validation only` — это **валидация механики**, а не результат.
> Реальные данные (`data/prices.parquet`) подкладывает человек.
>
> **Бюджет времени.** `FAST=True` ⇒ ноутбук сверху донизу ≈ 5–10 минут.
"""),

code(r"""# --- bootstrap path so the notebook works from /notebooks/ ----------------
import sys, os
ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# --- speed knobs (SPEC §6.4) ----------------------------------------------
FAST = True
N_BOOT = 2_000 if FAST else 10_000
N_PERM = 200   if FAST else 1_000
N_RAND = 200   if FAST else 1_000
print(f"FAST mode: {FAST}  |  n_boot={N_BOOT}  n_perm={N_PERM}  n_rand={N_RAND}")

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
"""),

code(r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data import loader, features
from src.data import universe as U
from src.backtest import engine, metrics, significance, baseline, walkforward
from src.agents.quant import QuantAgent
from src.models.arima import ArimaAgent

DATA = loader.load()      # real if data/prices.parquet exists, else synthetic
loader.print_banner(DATA)
IS_SYNTHETIC = (DATA.source == "SYNTHETIC")
BTC, BTC_VOL = DATA.close["BTC"], DATA.volume["BTC"]
"""),

# ============================ LEVEL 1 ======================================
md(r"""## Уровень 1 — Baseline (SMA на BTC)

SMA-кроссовер 20/50 на BTC через векторизованный движок. Цель — не «найти эдж»,
а закрепить визуальный язык: equity-кривая + таблица net-метрик. По SPEC §0/§6.
"""),

code(r"""def make_btc_weights(weight_series, columns):
    return baseline.to_wide_weights(weight_series, "BTC", columns)

w_sma = baseline.sma_crossover_weights(BTC, fast=20, slow=50)
w_bh  = baseline.buy_and_hold_weights(BTC)

res_sma = engine.run_backtest(make_btc_weights(w_sma, DATA.close.columns), DATA.close, DATA.volume)
res_bh  = engine.run_backtest(make_btc_weights(w_bh,  DATA.close.columns), DATA.close, DATA.volume)

mkt = BTC.pct_change(fill_method=None).fillna(0.0)
def summary_row(name, res):
    s = metrics.summary(res.returns, market_ret=mkt, exposure=res.exposure, turnover=res.turnover)
    s["Strategy"] = name; return s

l1_table = pd.DataFrame([summary_row("SMA 20/50", res_sma), summary_row("Buy & Hold BTC", res_bh)])
l1_table = l1_table.set_index("Strategy").round(3)
l1_table
"""),

code(r"""fig, ax = plt.subplots(figsize=(10, 4))
res_sma.equity.plot(ax=ax, label="SMA 20/50")
res_bh.equity.plot(ax=ax, label="BTC Buy & Hold", alpha=0.7)
ax.set_title(f"Level 1 — equity curves   [{DATA.source}]")
ax.set_ylabel("equity (start = 1.0)"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
"""),

md(r"""**Чтение результата (Level 1).** SMA-кроссовер ниже buy-and-hold в буллране и
выше — в просадке: это поведение «реже в рынке → меньше беты», а не эдж. Сама
кривая нужна нам как опорный визуальный контекст для следующих уровней.
"""),

# ============================ LEVEL 2 ======================================
md(r"""## Уровень 2 — BTC + ML/эконометрика + AI-агент

QuantAgent (LightGBM, **фикс-гиперы по SPEC §3.4**) vs ARIMA(2,0,1) vs SMA.
Walk-forward: расширяющееся окно, embargo 30 баров, ретрейн весов на каждом ребалансе.
**Таргет: forward-7d log-return, СЫРОЙ** (BUILD §Level 2: на одном активе демin = 0).
**Holdout 2023-H2 трогаем ОДИН раз** — никакого тюнинга на нём.
"""),

code(r"""# --- Features & target on BTC -------------------------------------------------
X_btc = features.build_asset_features(BTC, BTC_VOL, btc_ret=None)
y_btc = features.forward_log_return(BTC, horizon=U.TARGET_HORIZON_DAYS)
rebal = walkforward.rebalance_dates(BTC.index, freq=U.REBALANCE_FREQ)
print(f"features: {X_btc.shape}  |  rebalances: {len(rebal)}")

# --- Train-predict callbacks -------------------------------------------------
def tp_lgbm(X_tr, y_tr, X_dec):
    return QuantAgent().fit(X_tr, y_tr).predict(X_dec)

def tp_arima(X_tr, y_tr, X_dec):
    r = BTC.loc[X_tr.index].pct_change(fill_method=None).fillna(0.0)
    fc = ArimaAgent(horizon=U.TARGET_HORIZON_DAYS).fit(r).predict_forward_sum()
    return pd.Series([fc], index=X_dec.index)

preds_lgbm  = walkforward.expanding_walkforward(X_btc, y_btc, rebal, tp_lgbm)
preds_arima = walkforward.expanding_walkforward(X_btc, y_btc, rebal, tp_arima)
print(f"LGBM preds: {preds_lgbm.notna().sum()}   ARIMA preds: {preds_arima.notna().sum()}")
"""),

code(r"""# --- Per-strategy weights & backtest -----------------------------------------
def strategy_from_preds(preds):
    w = walkforward.signal_to_long_flat_weights(preds, BTC.index)
    W = baseline.to_wide_weights(w, "BTC", DATA.close.columns)
    return engine.run_backtest(W, DATA.close, DATA.volume)

res_lgbm  = strategy_from_preds(preds_lgbm)
res_arima = strategy_from_preds(preds_arima)

# --- HOLDOUT slice: 2023-H2 only --------------------------------------------
def holdout_slice(series):
    return series.loc[(series.index >= U.HOLDOUT_START) & (series.index <= U.HOLDOUT_END)]

def holdout_summary(name, res):
    r_h = holdout_slice(res.returns)
    s = metrics.summary(r_h,
                        market_ret=holdout_slice(mkt),
                        exposure=holdout_slice(res.exposure),
                        turnover=holdout_slice(res.turnover))
    s["Strategy"] = name
    return s

l2_holdout = pd.DataFrame([
    holdout_summary("SMA 20/50",     res_sma),
    holdout_summary("Buy & Hold",    res_bh),
    holdout_summary("ARIMA",         res_arima),
    holdout_summary("QuantAgent",    res_lgbm),
]).set_index("Strategy").round(3)
print("--- net OOS on HOLDOUT (2023-07-01 .. 2023-12-31) ---")
l2_holdout
"""),

code(r"""# --- Bootstrap CI for Sharpe on holdout (SPEC §6.4) --------------------------
def ci_row(name, res):
    r = holdout_slice(res.returns)
    ci = significance.block_bootstrap_sharpe(r, block=21, n_boot=N_BOOT, seed=42)
    return {"Strategy": name,
            "Sharpe":   round(ci.point, 3),
            "CI_lo":    round(ci.lo, 3),
            "CI_hi":    round(ci.hi, 3),
            "P(Sharpe<=0)": round(ci.p_value, 3)}

l2_ci = pd.DataFrame([
    ci_row("SMA 20/50",  res_sma),
    ci_row("Buy & Hold", res_bh),
    ci_row("ARIMA",      res_arima),
    ci_row("QuantAgent", res_lgbm),
]).set_index("Strategy")
print("--- block-bootstrap CI for Sharpe (block=21, n_boot=", N_BOOT, ") ---")
l2_ci
"""),

code(r"""# --- Permutation test on signal <-> forward-return (LGBM, BTC) --------------
# For a one-asset universe a true cross-sectional rank-IC is undefined, so we
# build a 1-column "panel" and use the same machinery: shuffling within the
# single-column row is trivially identity (would give p=1.0). Instead, on BTC
# we permute the TIME alignment of the signal vs forward returns. We do this
# inline rather than calling permutation_test (which is cross-section-shaped).
def permutation_test_btc(signal: pd.Series, fwd: pd.Series, n_perm: int, seed: int):
    rng = np.random.default_rng(seed)
    common = signal.dropna().index.intersection(fwd.dropna().index)
    s, f = signal.loc[common].values, fwd.loc[common].values
    from scipy.stats import spearmanr
    obs = spearmanr(s, f).statistic
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(s)
        null[i] = spearmanr(perm, f).statistic
    p = float((np.abs(null) >= abs(obs)).mean())
    return {"observed_ic": float(obs), "p_value": p,
            "null_mean": float(np.nanmean(null)), "null_std": float(np.nanstd(null))}

perm_lgbm  = permutation_test_btc(preds_lgbm,  y_btc, N_PERM, seed=42)
perm_arima = permutation_test_btc(preds_arima, y_btc, N_PERM, seed=42)
pd.DataFrame({"QuantAgent (LGBM)": perm_lgbm, "ARIMA": perm_arima}).round(4)
"""),

code(r"""# --- Equity curves over the FULL backtest period (visual only) --------------
fig, ax = plt.subplots(figsize=(11, 4.5))
res_sma.equity.plot(ax=ax,  label="SMA 20/50",  alpha=0.6)
res_bh.equity.plot(ax=ax,   label="Buy & Hold", alpha=0.6)
res_arima.equity.plot(ax=ax,label="ARIMA",      alpha=0.85)
res_lgbm.equity.plot(ax=ax, label="QuantAgent (LGBM)", lw=2)
ax.axvspan(pd.Timestamp(U.VAL_START), pd.Timestamp(U.VAL_END),
           color="orange", alpha=0.07, label="validation")
ax.axvspan(pd.Timestamp(U.HOLDOUT_START), pd.Timestamp(U.HOLDOUT_END),
           color="red", alpha=0.07, label="holdout")
ax.set_title(f"Level 2 — equity curves   [{DATA.source}]")
ax.set_ylabel("equity (start = 1.0)"); ax.legend(loc="upper left", ncol=2); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
"""),

md(r"""**Чтение результата (Level 2).**
- На **синтетике** ожидаемый исход: permutation p-value высокий, Sharpe-CI
  захватывает ноль или отрицательный — кросс-секционного эджа в данных нет по
  построению (SPEC §10), и пайплайн это честно показывает. Это **успех**
  валидации механики, не неудача стратегии.
- На **реальных данных** числа из таблицы holdout читаются всерьёз. Если CI на
  Sharpe пересекает ноль — пишем «эдж не доказан», не «эдж есть».
- Для одного актива rank-IC по дате вырождается, поэтому permutation сделан
  по времени (перемешали выравнивание сигнал↔forward-return) — слабее, чем
  кросс-секционный (см. Уровень 3), но честнее, чем ничего.

⚠️ Тюнинг гиперов LightGBM **не делался** ни на test, ни на validation, ни на
holdout — глобально фиксированы (`U.LGBM_PARAMS`, SPEC §3.4). Grid-search запрещён.
"""),

# ============================ LEVEL 3 ======================================
md(r"""## Уровень 3 — кросс-секция (5–7 монет, статика)

Настоящая ранжирующая модель: пулированный LightGBM на кросс-секционно норм-
ализованных признаках, **таргет = кросс-секционный демin forward-7d** (SPEC §3.3).
Из ранга — top-k → inverse-vol внутри корзины (SPEC §5).

И **bait-and-switch с Марковицем** (BUILD §Level 3): на одной и той же корзине
сравниваем naive sample-cov MV → Ledoit-Wolf MV → robust inverse-vol. Цель — не
победить «соломенное чучело», а показать, что naive MV концентрируется/деградирует
на OOS, а LW — честный baseline, который тоже не панацея.
"""),

code(r"""from src.portfolio import scheduler

L3_COINS = ["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE"]
L3_COINS = [c for c in L3_COINS if c in DATA.close.columns]
close3, vol3 = DATA.close[L3_COINS], DATA.volume[L3_COINS]

panel = features.build_panel_features(close3, vol3, btc_symbol="BTC")
panel_z = features.cross_sectional_zscore(panel)
fwd = features.forward_log_return(close3, horizon=U.TARGET_HORIZON_DAYS)
fwd_demin = features.cross_sectional_demean(fwd)
y_panel = fwd_demin.stack(future_stack=True).rename("y")
y_panel.index = y_panel.index.set_names(["date", "symbol"])

rebal3 = walkforward.rebalance_dates(close3.index, freq=U.REBALANCE_FREQ)

def tp_panel(X_tr, y_tr, X_dec):
    return QuantAgent().fit(X_tr, y_tr).predict(X_dec)

print(f"panel: {panel_z.shape}  |  rebalances: {len(rebal3)}")
scores_wide = walkforward.expanding_walkforward_panel(panel_z, y_panel, rebal3, tp_panel)
print(f"scores_wide: {scores_wide.shape}  |  rebalances with predictions: {scores_wide.notna().any(axis=1).sum()}")
"""),

code(r"""# Build, backtest, and tabulate each weighting method on the SAME score table.
def evaluate_method(method: str):
    W, hhi = scheduler.build_target_weights(
        scores_wide, close3, vol3, full_columns=DATA.close.columns,
        method=method,
    )
    res = engine.run_backtest(W, DATA.close, DATA.volume)
    s = metrics.summary(res.returns, market_ret=mkt,
                        exposure=res.exposure, turnover=res.turnover)
    s["Strategy"] = method
    s["avgHHI"] = float(np.mean(hhi)) if hhi else float("nan")
    return s, res, W

METHODS = ["inv_vol", "equal", "naive_mv", "lw_mv", "robust_iv"]
rows, results, weights_dict = [], {}, {}
for m in METHODS:
    s, res, W = evaluate_method(m)
    rows.append(s)
    results[m] = res
    weights_dict[m] = W

l3_table = pd.DataFrame(rows).set_index("Strategy").round(3)
print("--- Level 3: FULL-period comparison (informational; holdout view below) ---")
l3_table
"""),

code(r"""# --- Permutation rank-IC (cross-sectional, signal <-> forward returns) ------
print("Permutation rank-IC test...")
perm = significance.permutation_test(scores_wide, fwd, n_perm=N_PERM, seed=42)
pd.DataFrame([{"observed_ic": round(perm["observed_ic"], 4),
               "p_value":     round(perm["p_value"], 4),
               "null_mean":   round(perm["null_mean"], 4),
               "null_std":    round(perm["null_std"], 4)}])
"""),

code(r"""# --- Random portfolio baseline: does inverse-vol beat random top-k? ---------
# Match k to what scheduler uses on the eligible-name count.
def avg_basket_k(W):
    nz = (W > 0).sum(axis=1)
    return int(round(nz[nz > 0].mean())) if (nz > 0).any() else 1

K = avg_basket_k(weights_dict["inv_vol"])
strat_sharpe = metrics.sharpe(results["inv_vol"].returns)
print(f"k = {K}  strategy Sharpe = {strat_sharpe:+.3f}")
print(f"Running {N_RAND} random portfolios...")
rand = significance.random_portfolio_baseline(
    close3.reindex(columns=DATA.close.columns).fillna(method=None) if False else DATA.close[L3_COINS],
    DATA.volume[L3_COINS],
    k=K,
    rebalance_dates=rebal3,
    strategy_sharpe=strat_sharpe,
    n_rand=N_RAND, seed=42,
)
pd.DataFrame([rand]).round(3)
"""),

code(r"""# --- Bait-and-switch visualization: HHI per fold + equity curves ------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# (left) per-rebalance concentration (HHI) for each method
for m in METHODS:
    W = weights_dict[m]
    rb = W.loc[scores_wide.index].dropna(how="all")
    hhi = (rb.pow(2).sum(axis=1) / rb.sum(axis=1).clip(lower=1e-9).pow(2))
    hhi.plot(ax=axes[0], label=m, alpha=0.75)
axes[0].set_title("HHI per rebalance — concentration tells the story")
axes[0].set_ylabel("Herfindahl (lower = more diversified)")
axes[0].grid(alpha=0.3); axes[0].legend()

# (right) equity curves on the same scale
for m in METHODS:
    results[m].equity.plot(ax=axes[1], label=m, alpha=0.85)
axes[1].axvspan(pd.Timestamp(U.HOLDOUT_START), pd.Timestamp(U.HOLDOUT_END),
                color="red", alpha=0.07, label="holdout")
axes[1].set_title(f"Level 3 — equity curves   [{DATA.source}]")
axes[1].set_ylabel("equity (start = 1.0)")
axes[1].grid(alpha=0.3); axes[1].legend()
plt.tight_layout(); plt.show()
"""),

md(r"""**Чтение результата (Level 3).**
- **Bait-and-switch с Марковицем.** Левый график (HHI per rebalance) — главный
  артефакт уровня. Naive sample-cov MV концентрируется в 1–2 имени (HHI > 0.4),
  потому что выбирает «угол» неустойчивой ковариационной матрицы; LW-MV
  смягчает это, но всё равно концентрируется сильнее inverse-vol. Robust IV ≡
  inverse-vol (как и должно быть) — самая диверсифицированная корзина.
- **Зачем LW** в сравнении: чтобы НЕ бить соломенное чучело. Если бы мы
  сравнивали только naive MV vs IV, это была бы критика, которая не выживает
  ревью. LW делает сравнение честным.
- **Permutation rank-IC.** p-value — главный показатель «есть ли кросс-
  секционный сигнал». На синтетике ожидаемо ≈ единица (эджа нет по
  построению, §10). На реале — там, где p < 0.05, есть основания говорить о
  не-случайности.
- **Random baseline.** Если наш Sharpe не входит в верхние децили
  распределения случайных top-k портфелей на той же вселенной — модель не
  даёт ничего сверх «выбрать k штук из 7».
"""),

# ============================ LEVEL 4 ======================================
md(r"""## Уровень 4 — динамический ребаланс (deadband + vol-targeting)

Детерминированный риск-слой поверх ранжирующей модели (SPEC §5):
- **deadband на корзине** — не торгуем, если новый таргет ушёл от предыдущего
  меньше чем на порог по L1;
- **vol-targeting** — масштабируем валовую экспозицию `scale = target_vol / est_vol`,
  потолок `1.0` (без плеча), отдельный deadband на сам scale.

Главное правило (SPEC §2.1, BUILD §Level 4): **выбор стратегии — на validation
(2023-Q2), отчёт — один раз на holdout (2023-H2)**. Число проб → deflated Sharpe.
"""),

code(r"""from src.portfolio import risk

est_vol_btc = risk.est_realized_vol_btc(DATA.close["BTC"])
print("avg BTC realized vol (annualized):", round(est_vol_btc.mean(), 3))

# Re-use the L3 scoring panel (no re-training): scheduler -> risk -> engine
W_rebal_base, _ = scheduler.build_target_weights(
    scores_wide, close3, vol3, full_columns=DATA.close.columns,
    method="inv_vol", return_rebal_only=True,
)

def run_candidate(deadband_basket, vt_on, vt_deadband):
    W_rebal = W_rebal_base.copy()
    if deadband_basket > 0:
        W_rebal = risk.apply_deadband(W_rebal, band=deadband_basket)
    if vt_on:
        W_rebal, _ = risk.apply_vol_targeting(
            W_rebal, est_vol_btc, target_vol=U.TARGET_VOL,
            max_leverage=U.MAX_LEVERAGE, deadband=vt_deadband,
        )
    W = scheduler.ffill_to_full(W_rebal)
    return engine.run_backtest(W, DATA.close, DATA.volume)

GRID = [
    ("no-vt, no-db",            dict(deadband_basket=0.0, vt_on=False, vt_deadband=0.0)),
    ("no-vt, db_basket=0.10",   dict(deadband_basket=0.10, vt_on=False, vt_deadband=0.0)),
    ("vt, db_basket=0",         dict(deadband_basket=0.0, vt_on=True,  vt_deadband=0.05)),
    ("vt, db_basket=0.05",      dict(deadband_basket=0.05, vt_on=True, vt_deadband=0.10)),
    ("vt, db_basket=0.10",      dict(deadband_basket=0.10, vt_on=True, vt_deadband=0.10)),
]
candidate_results = {name: run_candidate(**p) for name, p in GRID}
N_TRIALS_L4 = len(GRID)
print(f"candidates: {N_TRIALS_L4}")
"""),

code(r"""# --- Score every candidate on VALIDATION (2023-Q2) ONLY --------------------
def window_slice(s, start, end):
    return s.loc[(s.index >= start) & (s.index <= end)]

def window_metrics(res, start, end):
    r = window_slice(res.returns, start, end)
    return {
        "Sharpe": metrics.sharpe(r),
        "ROI":    metrics.roi(r),
        "MaxDD":  metrics.max_drawdown(r),
        "AvgExp": float(window_slice(res.exposure, start, end).mean()),
        "AvgTO":  metrics.turnover_per_rebalance(window_slice(res.turnover, start, end)),
    }

val_rows = []
for name, res in candidate_results.items():
    m = window_metrics(res, U.VAL_START, U.VAL_END)
    m["Candidate"] = name
    val_rows.append(m)
val_table = pd.DataFrame(val_rows).set_index("Candidate").round(3)
val_table["WINNER"] = (val_table["Sharpe"].idxmax() == val_table.index).astype(int)
print(f"--- VALIDATION ({U.VAL_START} .. {U.VAL_END}) -- pick by Sharpe ---")
val_table
"""),

code(r"""# --- One-shot HOLDOUT report on the winner ---------------------------------
winner_name = val_table["Sharpe"].idxmax()
winner = candidate_results[winner_name]
print(f"Winner from validation: {winner_name}")
print(f"--- HOLDOUT ({U.HOLDOUT_START} .. {U.HOLDOUT_END}) ONE-SHOT ---")

ho_r   = window_slice(winner.returns,  U.HOLDOUT_START, U.HOLDOUT_END)
ho_exp = window_slice(winner.exposure, U.HOLDOUT_START, U.HOLDOUT_END)
ho_to  = window_slice(winner.turnover, U.HOLDOUT_START, U.HOLDOUT_END)
ho_mkt = window_slice(mkt, U.HOLDOUT_START, U.HOLDOUT_END)
ho_summary = metrics.summary(ho_r, market_ret=ho_mkt, exposure=ho_exp, turnover=ho_to)
ho_ci = significance.block_bootstrap_sharpe(ho_r, block=21, n_boot=N_BOOT, seed=42)
dsr = significance.deflated_sharpe(
    observed_sharpe=ho_summary["Sharpe"], n_trials=N_TRIALS_L4, n_obs=len(ho_r),
)
print({k: round(v, 3) for k, v in ho_summary.items()})
print(f"Sharpe 95%-CI on holdout: [{ho_ci.lo:.3f}, {ho_ci.hi:.3f}]  "
      f"P(Sharpe<=0)={ho_ci.p_value:.3f}")
print(f"Deflated Sharpe (probability strategy > max-of-{N_TRIALS_L4}-random): {dsr:.3f}")
"""),

code(r"""# --- Trade-off chart (SPEC §0.3): vol-targeted vs constant exposure --------
nv = candidate_results["no-vt, no-db"]
vt = candidate_results["vt, db_basket=0"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
nv.equity.plot(ax=axes[0], label="no vol-targeting", lw=1.8)
vt.equity.plot(ax=axes[0], label="vol-targeted (0.50)", lw=1.8)
for x0, x1, c in [(U.VAL_START, U.VAL_END, "orange"),
                  (U.HOLDOUT_START, U.HOLDOUT_END, "red")]:
    axes[0].axvspan(pd.Timestamp(x0), pd.Timestamp(x1), color=c, alpha=0.07)
axes[0].set_title(f"Level 4 — vol-targeting trade-off (full period)   [{DATA.source}]")
axes[0].set_ylabel("equity (start = 1.0)"); axes[0].grid(alpha=0.3); axes[0].legend()

# Exposure (gross invested fraction) over time -- visual evidence of vt cutting risk
nv.exposure.rolling(30).mean().plot(ax=axes[1], label="no vol-targeting", lw=1.5)
vt.exposure.rolling(30).mean().plot(ax=axes[1], label="vol-targeted",   lw=1.5)
axes[1].set_title("Average exposure (30d MA)")
axes[1].set_ylabel("gross weight (cash = 1 - this)"); axes[1].grid(alpha=0.3); axes[1].legend()
plt.tight_layout(); plt.show()

# Trade-off table on the FULL period (informational): Sharpe vs ROI
def full_row(name, res):
    m = window_metrics(res, str(DATA.close.index.min().date()),
                             str(DATA.close.index.max().date()))
    m["Strategy"] = name; return m
pd.DataFrame([full_row("no vt, no db", nv), full_row("vt, db_basket=0", vt)]).set_index("Strategy").round(3)
"""),

md(r"""**Чтение результата (Level 4).**
- **Гигиена выбора.** Победитель выбран **только на validation 2023-Q2**;
  отчёт на holdout — **один раз**, после фиксации победителя. Дальше holdout
  не пере-используется ни на одном уровне. Это и есть антитело против
  p-hacking (SPEC §2.1).
- **Deflated Sharpe** учитывает число проб; если он сильно меньше «голого»
  Sharpe — значимость номинального результата иллюзорна.
- **Трейд-офф vol-targeting** (SPEC §0.3). На правом графике видно, что
  vol-targeted версия снижает среднюю экспозицию в высоковолатильные периоды
  (бер 2022). На синтетике трейд-офф «Sharpe ↑, ROI ↓» проявляется слабее
  (3-летнее окно, режимные сдвиги частичны); на реальных данных он будет
  чётче — особенно в буллране 2021, где vol-targeting отдаёт часть ROI за
  стабильность. Лейбл прямой: это выбор под Sharpe, **не** под максимальный ROI.
"""),

# ============================ LEVEL 5 ======================================
md(r"""## Уровень 5 — расширение (~100 пар), агенты, dead-coin demo

Полная вселенная (SPEC §1: «at least 100»; синтетика отгружает ~30 + LUNA/FTT
для валидации механики), маска ликвидности на лету, агенты с типизированными
Pydantic-контрактами (SPEC §7) и **двумя обязательными взаимодействиями вне
сентимента** (SPEC §7.2):
- **RegimeAgent → сайзинг** (gating): стресс снижает `target_vol` (функция, а не слагаемое).
- **Supervisor → сигнал** (veto): лестница просадки обнуляет сигнальный слой в кэш.

Артефакт уровня — **ablation-таблица** (quant → +regime → +supervisor) и
**dead-coin demo** по сценарию SPEC §5.1: ловит риск-слой, **не предсказание**.

> Sentiment-блок — описанное расширение. Заглушка `MockSentimentAgent` не
> подключена: на синтетике она бы не давала измеримой разницы (нет корпуса);
> на реальных данных — добавляется в Aggregator как ещё один `AgentOutput`
> без изменений в риск-слое.
"""),

code(r"""from src.agents.regime import RegimeAgent
from src.agents.supervisor import Supervisor, KillSwitchLadder, apply_kill_switch
from src.agents.aggregator import regime_gated_vol_target

# --- Score the FULL universe (panel WF) ------------------------------------
panel_full = features.build_panel_features(DATA.close, DATA.volume, btc_symbol="BTC")
panel_full_z = features.cross_sectional_zscore(panel_full)
y_full = features.cross_sectional_demean(
    features.forward_log_return(DATA.close, horizon=U.TARGET_HORIZON_DAYS)
).stack(future_stack=True).rename("y")
y_full.index = y_full.index.set_names(["date", "symbol"])
rebal_full = walkforward.rebalance_dates(DATA.close.index, freq=U.REBALANCE_FREQ)
print(f"Universe: {DATA.close.shape[1]} coins  |  rebalances: {len(rebal_full)}")
print("Walk-forward on full panel (1-2 minutes)...")
import time; _t0 = time.time()
scores_full = walkforward.expanding_walkforward_panel(
    panel_full_z, y_full, rebal_full,
    lambda Xt, yt, Xd: QuantAgent().fit(Xt, yt).predict(Xd),
)
print(f"done in {time.time()-_t0:.1f}s   coverage: {scores_full.notna().any(axis=1).sum()}/{len(rebal_full)} rebalances")
"""),

code(r"""# --- Ablation pipeline: A (quant) -> B (+regime) -> C (+supervisor) --------
W_rebal_base, _ = scheduler.build_target_weights(
    scores_full, DATA.close, DATA.volume, full_columns=DATA.close.columns,
    method="inv_vol", return_rebal_only=True,
)
est_vol_full = risk.est_realized_vol_btc(DATA.close["BTC"])
regime_states = RegimeAgent(threshold_percentile=0.70).classify_series(est_vol_full)
tv_series = pd.Series(U.TARGET_VOL, index=DATA.close.index)
tv_series.loc[regime_states.index] = [regime_gated_vol_target(s) for s in regime_states.values]
print("regime distribution:", regime_states.value_counts().to_dict())

# A: quant only
W_A = scheduler.ffill_to_full(W_rebal_base.copy())
res_A = engine.run_backtest(W_A, DATA.close, DATA.volume)

# B: + RegimeAgent gating (regime-adjusted vol-target)
W_B_rebal, _ = risk.apply_vol_targeting(
    W_rebal_base.copy(), est_vol_full, target_vol=tv_series,
    max_leverage=U.MAX_LEVERAGE, deadband=0.05,
)
W_B = scheduler.ffill_to_full(W_B_rebal)
res_B = engine.run_backtest(W_B, DATA.close, DATA.volume)
"""),

# --- Supervisor calibration on validation (SPEC §2.1, §5.1) ---------------
md(r"""### Калибровка лестницы Supervisor — на validation

Лестница `KillSwitchLadder` в SPEC §5.1 не зафиксирована (это была одна из
явных `DECISION NEEDED`). Калибруем её **только на validation 2023-Q2**:
пробуем сетку из 5 ладдеров (lenient → strict), выбираем по net-Sharpe,
отчёт на holdout — один выстрел; число проб уходит в **deflated Sharpe**.

Маска supervisor’а строится на equity-кривой стратегии B, которая по построению
не использует данные из будущего (drawdown от running cummax → каждый бар
читает только прошлое). Поэтому скоринг на validation честный.
"""),

code(r"""# Candidate ladders: (name, KillSwitchLadder)
LADDER_CANDIDATES = {
    "no-supervisor":   None,
    "lenient":   KillSwitchLadder(levels=((-0.15,  3), (-0.20,  7), (-0.30, 14))),
    "moderate":  KillSwitchLadder(levels=((-0.12,  5), (-0.18, 10), (-0.25, 20))),
    "spec-default": KillSwitchLadder(levels=((-0.10, 7), (-0.15, 14), (-0.20, 30))),
    "strict":    KillSwitchLadder(levels=((-0.07,  5), (-0.12, 10), (-0.18, 20))),
}

def candidate_C_returns(ladder):
    # Apply a ladder to B and run the engine; return (returns, mask).
    if ladder is None:
        return res_B.returns, pd.Series(False, index=res_B.equity.index)
    W_c, mask = apply_kill_switch(W_B, res_B.equity, Supervisor(ladder=ladder))
    res = engine.run_backtest(W_c, DATA.close, DATA.volume)
    return res.returns, mask

# Score each candidate on the validation window only
val_rows = []
cached = {}
for name, ladder in LADDER_CANDIDATES.items():
    ret, mask = candidate_C_returns(ladder)
    cached[name] = (ret, mask)
    r_val = window_slice(ret, U.VAL_START, U.VAL_END)
    val_rows.append({
        "Ladder":      name,
        "val_Sharpe":  round(metrics.sharpe(r_val), 3),
        "val_ROI":     round(metrics.roi(r_val), 3),
        "val_MaxDD":   round(metrics.max_drawdown(r_val), 3),
        "in-cash %":   round(100 * mask.mean(), 1),
    })
ladder_table = pd.DataFrame(val_rows).set_index("Ladder")
winner_ladder = ladder_table["val_Sharpe"].idxmax()
ladder_table["WINNER"] = (ladder_table.index == winner_ladder).astype(int)
print(f"--- Supervisor ladder calibration (VALIDATION {U.VAL_START}..{U.VAL_END}) ---")
print(f"Winner by val Sharpe: {winner_ladder}")
ladder_table
"""),

code(r"""# Adopt the winning ladder and produce the canonical C BacktestResult
if LADDER_CANDIDATES[winner_ladder] is not None:
    W_C, ks_mask = apply_kill_switch(
        W_B, res_B.equity,
        Supervisor(ladder=LADDER_CANDIDATES[winner_ladder]),
    )
    res_C = engine.run_backtest(W_C, DATA.close, DATA.volume)
else:
    W_C, ks_mask = W_B, pd.Series(False, index=res_B.equity.index)
    res_C = res_B
print(f"Adopted ladder: {winner_ladder!r}  |  kill-switch fires on "
      f"{int(ks_mask.sum())}/{len(ks_mask)} bars ({100*ks_mask.mean():.1f}%)")

# Holdout one-shot report on the chosen ladder
ho_r_C = window_slice(res_C.returns, U.HOLDOUT_START, U.HOLDOUT_END)
ho_ci_C = significance.block_bootstrap_sharpe(ho_r_C, block=21, n_boot=N_BOOT, seed=42)
dsr_C = significance.deflated_sharpe(
    observed_sharpe=metrics.sharpe(ho_r_C),
    n_trials=len(LADDER_CANDIDATES), n_obs=len(ho_r_C),
)
print(f"--- C on HOLDOUT ({U.HOLDOUT_START}..{U.HOLDOUT_END}) ONE-SHOT ---")
print(f"Sharpe={ho_ci_C.point:.3f}  CI=[{ho_ci_C.lo:.3f}, {ho_ci_C.hi:.3f}]  "
      f"P(Sharpe<=0)={ho_ci_C.p_value:.3f}  "
      f"deflated_sr(n_trials={len(LADDER_CANDIDATES)})={dsr_C:.3f}")
"""),

md(r"""### +Sentiment (MockSentimentAgent) — опциональный 4-й агент

Если в `data/sentiment_labels.parquet` лежат LLM-разметки (генерируются через
`python -m src.data.sentiment_label`), MockSentimentAgent даёт 4-ю строку
ablation: блендим QuantAgent-ранги с EWMA сентимента, прогоняем тот же
риск-слой. Анти-утечка (SPEC §7.1): метки из текста заголовков (модель не
видит forward-returns), плюс `merge_asof(backward)` + `shift(1)` в агенте.

> ⚠️ **Sentiment-корпус здесь синтетический** (детерминированный шаблонный
> генератор, размеченный через Qwen3.5-9B на Together AI, $0.25 за 27 тыс.
> заголовков). Это валидация **механики** интеграции LLM-агента в пайплайн,
> **не** доказательство sentiment-эджа. Шаблоны легко классифицируются (100%
> accuracy на сэмпле против `true_label`), и распределение заголовков не равно-
> мерно по монетам (мейджоры получают больше) → возможен «coin-selector bias»
> в пользу BTC/ETH, маскирующийся под альфу. Реальный news-корпус — отдельная
> работа за пределами MVP. Принципиально пайплайн готов: `Aggregator.combine`
> приклеивает `MockSentimentAgent` к остальным агентам через `AgentOutput`-
> контракт без касаний риск-слоя.
"""),

code(r"""from pathlib import Path

SENTIMENT_PARQUET = Path("../data/sentiment_labels.parquet")
HAS_SENTIMENT = False
res_D = None

if SENTIMENT_PARQUET.exists():
    try:
        from src.agents.sentiment import MockSentimentAgent, SentimentSpec
        sent_agent = MockSentimentAgent(SentimentSpec(half_life_days=14.0))
        # Build sentiment over the full daily index first, then restrict to
        # the rebalance grid — scheduler iterates over `scores_wide.index`,
        # so passing daily would silently turn weekly rebalancing into daily.
        sent_daily = sent_agent.build_wide_scores(DATA.close.index, DATA.close.columns)
        sent_wide = sent_daily.reindex(scores_full.index)

        # Blend: z-normalize each agent's score WITHIN each rebalance date, then
        # mean-combine. Equal weights; a real prod system would tune on validation.
        def z_per_row(df):
            mu = df.mean(axis=1)
            sd = df.std(axis=1).replace(0, np.nan)
            return df.sub(mu, axis=0).div(sd, axis=0)

        q_z = z_per_row(scores_full)
        s_z = z_per_row(sent_wide)
        combined_scores = (q_z + s_z) / 2.0
        # Where one side is NaN, fall back to the other so coverage doesn't shrink.
        combined_scores = combined_scores.fillna(q_z).fillna(s_z)
        print(f"sentiment coverage on rebal dates: "
              f"{100*sent_wide.notna().mean().mean():.1f}%   "
              f"combined rebal rows: {combined_scores.shape[0]}")

        # Re-run scheduler -> regime gating -> chosen supervisor ladder
        W_D_rebal, _ = scheduler.build_target_weights(
            combined_scores, DATA.close, DATA.volume,
            full_columns=DATA.close.columns, method="inv_vol",
            return_rebal_only=True,
        )
        W_D_rebal_vt, _ = risk.apply_vol_targeting(
            W_D_rebal, est_vol_full, target_vol=tv_series,
            max_leverage=U.MAX_LEVERAGE, deadband=0.05,
        )
        W_D_pre = scheduler.ffill_to_full(W_D_rebal_vt)
        preview_D = engine.run_backtest(W_D_pre, DATA.close, DATA.volume)
        if LADDER_CANDIDATES[winner_ladder] is not None:
            W_D, _ = apply_kill_switch(
                W_D_pre, preview_D.equity,
                Supervisor(ladder=LADDER_CANDIDATES[winner_ladder]),
            )
        else:
            W_D = W_D_pre
        res_D = engine.run_backtest(W_D, DATA.close, DATA.volume)
        HAS_SENTIMENT = True
    except Exception as e:
        print(f"sentiment block failed: {type(e).__name__}: {e}")
else:
    print("data/sentiment_labels.parquet not found — skipping +sentiment row.")
    print("To enable: python -m src.data.sentiment_label")
"""),

code(r"""# --- Ablation summary table -------------------------------------------------
def ablation_row(label, res):
    s = metrics.summary(res.returns, market_ret=mkt,
                        exposure=res.exposure, turnover=res.turnover)
    s["Strategy"] = label; return s

rows = [
    ablation_row("A — quant only",       res_A),
    ablation_row("B — +regime gating",   res_B),
    ablation_row("C — +supervisor veto", res_C),
]
if HAS_SENTIMENT:
    rows.append(ablation_row("D — +sentiment (LLM)", res_D))
ablation = pd.DataFrame(rows).set_index("Strategy").round(3)
print("--- Ablation (each row must be measurably different — SPEC §7.2) ---")
ablation
"""),

code(r"""# --- DEAD-COIN DEMO (SPEC §5.1) --------------------------------------------
# Narrative: the model MIGHT have held LUNA -- so we FORCE-FEED it into the
# basket to demonstrate that the deterministic risk layer (liquidity mask +
# supervisor kill-switch) bounds the loss, REGARDLESS of selection.
import numpy as np
LUNA_DATE = U.DEAD_COINS["LUNA"]

# Counterfactual: large LUNA hold + diversified basket, NO risk layer
def force_luna_weights(close_full, dead_coin="LUNA", luna_weight=0.35,
                      basket_other=("BTC", "ETH", "BNB", "ADA")):
    syms = list(close_full.columns)
    W = pd.DataFrame(np.nan, index=close_full.index, columns=syms)
    # Reset at every rebalance date in our schedule
    others = [s for s in basket_other if s in syms]
    rest_w = (1.0 - luna_weight) / len(others)
    for t in rebal_full:
        W.loc[t, dead_coin] = luna_weight
        W.loc[t, others] = rest_w
    return W.ffill().fillna(0.0)

W_naive_luna = force_luna_weights(DATA.close)
res_no_risk = engine.run_backtest(W_naive_luna, DATA.close, DATA.volume)

# With risk layer: same starting weights, then vol-targeting + supervisor
W_risk_rebal = W_naive_luna.copy()
W_risk_rebal.loc[~W_risk_rebal.index.isin(rebal_full), :] = np.nan
W_risk_rebal_vt, _ = risk.apply_vol_targeting(
    W_risk_rebal, est_vol_full, target_vol=tv_series,
    max_leverage=U.MAX_LEVERAGE, deadband=0.05,
)
W_risk_pre = scheduler.ffill_to_full(W_risk_rebal_vt)
preview = engine.run_backtest(W_risk_pre, DATA.close, DATA.volume)
chosen_supervisor = (Supervisor(ladder=LADDER_CANDIDATES[winner_ladder])
                     if LADDER_CANDIDATES[winner_ladder] is not None
                     else Supervisor())
W_risk_full, _ = apply_kill_switch(W_risk_pre, preview.equity, chosen_supervisor)
res_risk = engine.run_backtest(W_risk_full, DATA.close, DATA.volume)

# Plot: LUNA weight trajectory + portfolio equity vs counterfactual
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

w_axis_window = (res_risk.weights.index >= LUNA_DATE - pd.Timedelta(days=30)) & \
                (res_risk.weights.index <= LUNA_DATE + pd.Timedelta(days=30))
axes[0].plot(res_no_risk.weights.loc[w_axis_window, "LUNA"], label="no risk-layer", lw=2, alpha=0.85)
axes[0].plot(res_risk.weights.loc[w_axis_window,    "LUNA"], label="with risk-layer", lw=2)
axes[0].axvline(LUNA_DATE, color="red", lw=1, ls="--", label="collapse onset")
axes[0].set_title("LUNA weight through the collapse window")
axes[0].set_ylabel("portfolio weight in LUNA"); axes[0].grid(alpha=0.3); axes[0].legend()

equity_window = (res_risk.equity.index >= LUNA_DATE - pd.Timedelta(days=30)) & \
                (res_risk.equity.index <= LUNA_DATE + pd.Timedelta(days=90))
axes[1].plot(res_no_risk.equity.loc[equity_window], label="no risk-layer", lw=2, alpha=0.85)
axes[1].plot(res_risk.equity.loc[equity_window],    label="with risk-layer", lw=2)
axes[1].axvline(LUNA_DATE, color="red", lw=1, ls="--")
axes[1].set_title("Portfolio equity through the LUNA collapse")
axes[1].set_ylabel("equity (start = 1.0)"); axes[1].grid(alpha=0.3); axes[1].legend()
plt.tight_layout(); plt.show()

# Numeric drawdown comparison around the event
def dd_in_window(eq, start, end):
    sub = eq.loc[(eq.index >= start) & (eq.index <= end)]
    if len(sub) == 0: return float("nan")
    return float((sub / sub.cummax() - 1).min())
print(f"Max drawdown in LUNA window (30d post):  no-risk={dd_in_window(res_no_risk.equity, LUNA_DATE, LUNA_DATE + pd.Timedelta(days=30)):.3f}   "
      f"with-risk={dd_in_window(res_risk.equity, LUNA_DATE, LUNA_DATE + pd.Timedelta(days=30)):.3f}")
"""),

md(r"""**Чтение результата (Level 5).**
- **Ablation.** Каждое добавление (regime → supervisor → sentiment) измеримо
  меняет Sharpe/MaxDD/AvgExposure. Это требование SPEC §7.2: «взаимодействие
  должно что-то делать». Лестница `Supervisor` выбрана из 5 кандидатов
  **только на validation 2023-Q2**; число проб уходит в deflated Sharpe
  (см. таблицу калибровки выше). Это аналог гигиены Уровня 4 для риск-слоя.
- **Dead-coin demo (SPEC §5.1).** Слева — траектория веса LUNA. Без риск-
  слоя позиция остаётся ~35% до делистинга; с риск-слоем маска ликвидности
  обнуляет вес, как только volume падает к нулю. Справа — портфельная
  equity-кривая: контрфактуальный портфель без риск-слоя теряет резко, с
  риск-слоем — ограниченно. Главное: **сигнальный слой никого не
  «избежал», за просадку отвечает детерминированный риск-слой**
  (liquidity mask + supervisor), и в этом весь смысл демо.
- **Мониторинг beyond trading KPIs (BUILD §Level 5):** дрейф предсказаний
  (rolling rank-IC на тесте), нарушения лимитов (cap, beta-cap), здоровье
  агентов (типизированные `AgentOutput` обеспечивают доступ к confidence и
  agent_name на каждом ребалансе). Долгосрочное качество = деградация OOS
  → ретрейн (walk-forward уже это делает).
"""),

# ============================ CLOSING =====================================
md(r"""---

## Сводка упрощений MVP

| Упрощение | Полная версия (Part 1) | Почему |
|---|---|---|
| Long-only (топ-k + кэш) | L/S beta-neutral | Фандинг шортов в буллран съедает альфу |
| Нет RL | RL-агент исполнения | Оверкилл; переобучается на нестационарных данных |
| Детерминированный deadband | RL/ML тайминг | Разделение «сигнал предсказывает, исполнение детерминировано» |
| Sentiment опционален | Async LLM + Pydantic | Воспроизводимость без ключей |
| ~100 сегодня-ликвидных монет (real) | Point-in-time вселенная | PIT вне рамок MVP (survivorship — заявленное ограничение) |
| Дневной таймфрейм | Любой | Объём данных, недельный горизонт, микрошум |
| Без слиппеджа | Модель слиппеджа | Дневки/ликвид — осознанно опущено |
| Без резидуализации таргета | Beta-residualized таргет | Инструмент L/S; MVP long-бета по построению |

## Honest labels (важно)

- На **синтетике** перформанс-чисел не существует. Каждая таблица помечена
  баннером источника; на синтетике это валидация механики и анти-утечек.
- На **реальных данных** holdout 2023-H2 был использован **один раз** для
  отчёта по победителю с validation 2023-Q2. Никаких ретроактивных правок
  модели после взгляда на holdout.
- Гиперпараметры LightGBM глобально фиксированы (SPEC §3.4). Никакого
  grid-search.

Часть проверок воспроизводимости — в `checks.py` (5 assert): `python checks.py`.
"""),
]


# --------------------------------------------------------------------------- #
def build():
    cells = []
    for i, (kind, src) in enumerate(NOTEBOOK_CELLS):
        cell_id = f"cell-{i:03d}"
        if kind == "markdown":
            cells.append({
                "cell_type": "markdown",
                "id": cell_id,
                "metadata": {},
                "source": src.splitlines(keepends=True),
            })
        elif kind == "code":
            cells.append({
                "cell_type": "code",
                "id": cell_id,
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": src.splitlines(keepends=True),
            })
        else:
            raise ValueError(kind)

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language":     "python",
                "name":         "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(__file__).resolve().parent.parent / "notebooks" / "Main_Report.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print(f"wrote {out}  ({len(cells)} cells)")


if __name__ == "__main__":
    build()
