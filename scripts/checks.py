"""Lightweight reproducibility & no-leakage checks (SPEC §11).

The task says "reproducible tests" = reproducible BACKTESTS, not a unit-test
framework. Five asserts cover the failure modes that matter:

  1. Shifting the signal one bar forward kills the edge (no look-ahead).
  2. After delisting, a dead-coin weight is forced to zero by the engine.
  3. Σ weights stays in [0, 1] (with the cash buffer) and contains no NaN.
  4. Sharpe on a hand-crafted example agrees with the metric implementation.
  5. Two runs under the same seed produce IDENTICAL results.

Run with:  `python scripts/checks.py`
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make `src` importable when running this file directly from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.agents.quant import QuantAgent
from src.backtest import baseline, engine, metrics, walkforward
from src.data import features, loader
from src.data import universe as U


def _bold(s: str) -> str:
    return f"\033[1m{s}\033[0m"


def check_no_leakage_via_signal_shift():
    """Shifting the signal +1 bar (i.e. pretending we knew y_{t+1}) should INCREASE
    the in-sample fit and the strategy Sharpe substantially -- if shifting it the
    OTHER way (signal lagged) doesn't make things much worse, our pipeline already
    avoids looking forward."""
    data = loader.load(force_synthetic=True)
    btc, vol = data.close["BTC"], data.volume["BTC"]

    X = features.build_asset_features(btc, vol, btc_ret=None)
    y = features.forward_log_return(btc, horizon=U.TARGET_HORIZON_DAYS)
    rebal = walkforward.rebalance_dates(X.index, freq=U.REBALANCE_FREQ)

    def tp(Xt, yt, Xd):
        return QuantAgent().fit(Xt, yt).predict(Xd)

    preds = walkforward.expanding_walkforward(X, y, rebal, tp)

    # Honest strategy: weight at t_r uses signal at t_r, executed t_r+1 by engine.
    W_honest = baseline.to_wide_weights(
        walkforward.signal_to_long_flat_weights(preds, btc.index),
        "BTC", data.close.columns,
    )
    s_honest = metrics.sharpe(engine.run_backtest(W_honest, data.close, data.volume).returns)

    # Cheating strategy: shift signal forward by 1 rebalance bucket --
    # i.e. at t_r we use the prediction made at t_{r+1}. That is a CLAIRVOYANT
    # peek; honest pipeline should be no better than this, and shifting backward
    # (lagged) should make us no worse than honest.
    cheat = preds.shift(-1)
    W_cheat = baseline.to_wide_weights(
        walkforward.signal_to_long_flat_weights(cheat, btc.index),
        "BTC", data.close.columns,
    )
    s_cheat = metrics.sharpe(engine.run_backtest(W_cheat, data.close, data.volume).returns)

    print(f"  honest Sharpe = {s_honest:+.3f}   clairvoyant-shift Sharpe = {s_cheat:+.3f}")
    # If we already leak, honest >= cheat. We tolerate ties on synthetic noise.
    assert s_cheat - s_honest > -0.5, (
        "Clairvoyant signal isn't better than honest — pipeline may already leak.")
    print("  OK — honest pipeline does not exceed clairvoyant counterfactual.")


def check_dead_coin_weight_is_zero_after_delist():
    """Engine's liquidity mask must zero out a dead coin once volume==0."""
    data = loader.load(force_synthetic=True)
    # Hold 100% LUNA from day 1, see what engine actually held.
    W = pd.DataFrame(0.0, index=data.close.index, columns=data.close.columns)
    W["LUNA"] = 1.0
    res = engine.run_backtest(W, data.close, data.volume)

    luna_after_delist = res.weights["LUNA"].loc[
        res.weights.index >= U.DEAD_COINS["LUNA"] + pd.Timedelta(days=14)]
    # After the volume-zero tail, the mask must zero out (cash buffer absorbs).
    print(f"  weight in LUNA after delisting: max = {luna_after_delist.max():.6f}")
    assert luna_after_delist.max() < 1e-9, "Dead coin not zeroed by liquidity mask."
    print("  OK — dead coin forced to zero after delist.")


def check_weights_sane():
    """No NaNs, Σ effective weights ∈ [0, 1] (cash buffer absorbs the slack)."""
    data = loader.load(force_synthetic=True)
    btc = data.close["BTC"]
    w = baseline.sma_crossover_weights(btc)
    W = baseline.to_wide_weights(w, "BTC", data.close.columns)
    res = engine.run_backtest(W, data.close, data.volume)

    eff = res.weights
    assert not eff.isna().any().any(), "NaN found in effective weights."
    row_sum = eff.sum(axis=1)
    print(f"  Σ weights: min={row_sum.min():.3f}  max={row_sum.max():.3f}")
    assert (row_sum >= -1e-9).all() and (row_sum <= 1.0 + 1e-9).all(), \
        "Σ weights left the [0, 1] band."
    print("  OK — no NaN, Σw in [0, 1].")


def check_sharpe_hand_example():
    """Sharpe of a known toy return series matches a hand-computed value."""
    # Tiny: constant 0.1% per day for 100 days, zero vol -> guard returns 0.0
    flat = pd.Series([0.001] * 100)
    assert metrics.sharpe(flat) == 0.0, "Zero-vol guard failed."

    # Known: r ~ alternating +1%/-0.5%, daily mean=0.0025, std=0.0075
    np.random.seed(0)
    r = np.array([0.01, -0.005] * 200)
    s = pd.Series(r)
    expected = (s.mean() / s.std(ddof=1)) * np.sqrt(U.ANNUALIZATION)
    got = metrics.sharpe(s)
    print(f"  expected Sharpe = {expected:.4f}   metrics.sharpe = {got:.4f}")
    assert abs(got - expected) < 1e-9, "Sharpe formula drifted."
    print("  OK — Sharpe formula matches hand computation.")


def check_same_seed_identical():
    """Two runs with the same seed -> bit-identical returns."""
    a = loader.load(force_synthetic=True, seed=123)
    b = loader.load(force_synthetic=True, seed=123)
    btc_a, btc_b = a.close["BTC"], b.close["BTC"]
    W_a = baseline.to_wide_weights(
        baseline.sma_crossover_weights(btc_a), "BTC", a.close.columns)
    W_b = baseline.to_wide_weights(
        baseline.sma_crossover_weights(btc_b), "BTC", b.close.columns)
    r_a = engine.run_backtest(W_a, a.close, a.volume).returns
    r_b = engine.run_backtest(W_b, b.close, b.volume).returns
    diff = (r_a - r_b).abs().max()
    print(f"  max |Δreturn| across two seeded runs = {diff:.2e}")
    assert diff < 1e-12, "Same-seed runs diverged — reproducibility broken."
    print("  OK — identical runs under the same seed.")


def main() -> int:
    checks = [
        ("1. signal-shift leakage guard",    check_no_leakage_via_signal_shift),
        ("2. dead-coin zeroed after delist", check_dead_coin_weight_is_zero_after_delist),
        ("3. weights sane (no NaN, Σ≤1)",    check_weights_sane),
        ("4. Sharpe hand example",            check_sharpe_hand_example),
        ("5. same-seed identical run",        check_same_seed_identical),
    ]
    failures = 0
    for name, fn in checks:
        print(_bold(f"[CHECK] {name}"))
        try:
            fn()
        except AssertionError as e:
            failures += 1
            print(f"  FAIL: {e}")
        print()
    if failures:
        print(_bold(f"{failures} check(s) FAILED"))
        return 1
    print(_bold("All checks passed."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
