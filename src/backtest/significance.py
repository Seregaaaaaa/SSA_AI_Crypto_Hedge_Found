"""Statistical significance of backtest results (SPEC §6.4).

A single backtest is ONE path -> a single Sharpe is a point estimate of a random
variable. This module is the project's main differentiator: it asks whether the
edge is real or luck. All tests are cheap on top of the vectorized engine.

Tools
-----
* block_bootstrap_sharpe : CI on Sharpe preserving autocorrelation (block resample)
* permutation_test       : break signal<->return link; edge should vanish
* random_portfolio_baseline : does the model beat random top-k selection?
* deflated_sharpe        : haircut for number of configurations tried (p-hacking)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..data.universe import ANNUALIZATION
from . import metrics


@dataclass
class BootstrapCI:
    point: float
    lo: float
    hi: float
    p_value: float  # P(Sharpe <= 0) under the bootstrap distribution


def block_bootstrap_sharpe(returns: pd.Series, block: int = 21,
                           n_boot: int = 10_000, seed: int = 42,
                           ci: float = 0.95) -> BootstrapCI:
    """Block-bootstrap CI for annualized Sharpe.

    Resamples contiguous blocks (length ~3 weeks) to preserve autocorrelation,
    which IID resampling would destroy and thereby understate the CI.
    """
    rng = np.random.default_rng(seed)
    r = returns.dropna().values
    n = len(r)
    point = metrics.sharpe(returns)
    if n < 5:
        return BootstrapCI(point=point, lo=float("nan"),
                           hi=float("nan"), p_value=float("nan"))
    if n < block * 2:
        block = max(1, n // 4)
    n_blocks = max(1, int(np.ceil(n / block)))
    starts_max = max(1, n - block + 1)

    boot = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, starts_max, size=n_blocks)
        sample = np.concatenate([r[s:s + block] for s in starts])[:n]
        sd = sample.std(ddof=1)
        boot[b] = sample.mean() / sd * np.sqrt(ANNUALIZATION) if sd > 0 else 0.0

    alpha = (1 - ci) / 2
    lo, hi = np.quantile(boot, [alpha, 1 - alpha])
    p_value = float((boot <= 0).mean())  # fraction of resamples with Sharpe <= 0
    return BootstrapCI(point=point, lo=float(lo), hi=float(hi), p_value=p_value)


def permutation_test(signal: pd.DataFrame, forward_returns: pd.DataFrame,
                     n_perm: int = 1000, seed: int = 42) -> dict:
    """Permutation test on the signal<->forward-return relationship.

    Statistic: mean cross-sectional rank-IC (Spearman) between signal and forward
    return, averaged over dates. Under the null we shuffle the symbol labels of
    the signal WITHIN each date, destroying any real relationship while preserving
    the marginal distributions. p = fraction of permutations with |IC| >= observed.
    """
    rng = np.random.default_rng(seed)
    common = signal.index.intersection(forward_returns.index)
    sig = signal.loc[common]
    fwd = forward_returns.loc[common]

    def mean_ic(s: pd.DataFrame) -> float:
        ics = []
        for dt in s.index:
            a, b = s.loc[dt], fwd.loc[dt]
            m = a.notna() & b.notna()
            if m.sum() >= 3:
                ic, _ = stats.spearmanr(a[m], b[m])
                if not np.isnan(ic):
                    ics.append(ic)
        return float(np.mean(ics)) if ics else 0.0

    observed = mean_ic(sig)
    null = np.empty(n_perm)
    sig_vals = sig.values
    for p in range(n_perm):
        permuted = sig.copy()
        permuted.values[:] = np.apply_along_axis(rng.permutation, 1, sig_vals)
        null[p] = mean_ic(permuted)

    p_value = float((np.abs(null) >= abs(observed)).mean())
    return {"observed_ic": observed, "p_value": p_value,
            "null_mean": float(null.mean()), "null_std": float(null.std())}


def random_portfolio_baseline(close: pd.DataFrame, volume: pd.DataFrame,
                              k: int, rebalance_dates: pd.DatetimeIndex,
                              strategy_sharpe: float, n_rand: int = 1000,
                              seed: int = 42) -> dict:
    """Compare the strategy Sharpe to random top-k portfolios on the same universe.

    Builds `n_rand` portfolios that pick k random tradeable names at each rebalance
    (equal-weight), runs them through the same engine, and reports the percentile
    of the strategy's Sharpe in that distribution.
    """
    from . import engine  # local import to avoid cycle

    rng = np.random.default_rng(seed)
    tradeable = (volume.fillna(0) > 0) & close.notna()
    symbols = list(close.columns)
    sharpes = np.empty(n_rand)

    for i in range(n_rand):
        w = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        for dt in rebalance_dates:
            if dt not in tradeable.index:
                continue
            avail = [s for s in symbols if tradeable.loc[dt, s]]
            if len(avail) >= k:
                pick = rng.choice(avail, size=k, replace=False)
                w.loc[dt, pick] = 1.0 / k
        w = w.replace(0.0, np.nan).ffill().fillna(0.0)
        res = engine.run_backtest(w, close, volume)
        sharpes[i] = metrics.sharpe(res.returns)

    pct = float((sharpes < strategy_sharpe).mean())
    return {"strategy_sharpe": strategy_sharpe, "random_mean": float(sharpes.mean()),
            "random_std": float(sharpes.std()), "percentile": pct,
            "random_p95": float(np.quantile(sharpes, 0.95))}


def deflated_sharpe(observed_sharpe: float, n_trials: int, n_obs: int,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado).

    Probability that the observed (annualized) Sharpe exceeds what you'd expect as
    the MAX of `n_trials` independent random strategies. Corrects for selection
    bias from trying many configurations. Returns a probability in [0, 1]; higher
    is better. Inputs use the per-period (daily) Sharpe internally.
    """
    sr = observed_sharpe / np.sqrt(ANNUALIZATION)  # de-annualize
    # Expected max Sharpe of n_trials random strategies (approx, via EVT).
    e_max = (1 - np.euler_gamma) * stats.norm.ppf(1 - 1.0 / n_trials) + \
        np.euler_gamma * stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
    sr0 = e_max / np.sqrt(n_obs)  # benchmark Sharpe threshold
    num = (sr - sr0) * np.sqrt(n_obs - 1)
    den = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(num / den)) if den > 0 else np.nan
