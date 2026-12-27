"""
BW-MULTIASSET-PRISM: Institutional Endowment Portfolio, CVaR-95 & Conformal Tail-Risk Metrics.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

# Four canonical 21st-century endowment & pension market regimes
ENDOWMENT_REGIMES: Dict[str, Tuple[str, str]] = {
    "gfc_2008": ("2007-10", "2009-02"),
    "covid_2020": ("2020-02", "2020-04"),
    "stock_bond_crash_2022": ("2022-01", "2022-10"),
    "recovery_2023_25": ("2023-01", "2025-12"),
}


def compute_endowment_series(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    tc_bps: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Long-only drifted-weight monthly portfolio accounting (uninvested weight 1 - sum(w) sits in cash = 0 excess).
    weights[t] is chosen strictly using information <= t-1 and earns excess_ret[t].
    """
    T, N = excess_ret.shape
    net = np.zeros(T, dtype=np.float64)
    to = np.zeros(T, dtype=np.float64)
    w_prev_drift = np.zeros(N, dtype=np.float64)

    for t in range(T):
        w_t = weights[t]
        turn_t = float(np.sum(np.abs(w_t - w_prev_drift)))
        gross_t = float(np.dot(w_t, excess_ret[t]))
        cost_t = (tc_bps / 10000.0) * turn_t
        net[t] = gross_t - cost_t
        to[t] = turn_t

        denom = max(1.0 + gross_t, 0.25)
        w_prev_drift = w_t * (1.0 + excess_ret[t]) / denom

    return net, to


def jobson_korkie_memmel_test(r_a: np.ndarray, r_b: np.ndarray) -> Tuple[float, float]:
    """Two-sided Jobson-Korkie (1981) / Memmel (2003) asymptotic test for equal Sharpe ratios."""
    T = len(r_a)
    mu_a, mu_b = float(np.mean(r_a)), float(np.mean(r_b))
    sd_a = max(float(np.std(r_a, ddof=1)), 1e-12)
    sd_b = max(float(np.std(r_b, ddof=1)), 1e-12)
    sr_a, sr_b = mu_a / sd_a, mu_b / sd_b
    rho = float(np.clip(np.corrcoef(r_a, r_b)[0, 1], -0.9999, 0.9999))
    theta = (1.0 / T) * (2.0 * (1.0 - rho) + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2)))
    if theta <= 1e-18:
        return 0.0, 1.0
    z = (sr_a - sr_b) / float(np.sqrt(theta))
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return float(z), p


def evaluate_endowment_portfolio(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    dates: List[str],
    ref_net10: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Full institutional endowment metrics: Net SR10/25, Sortino, Calmar, MaxDD, CVaR-95, CER, Crises, JK p."""
    r0, _ = compute_endowment_series(weights, excess_ret, tc_bps=0.0)
    r10, to = compute_endowment_series(weights, excess_ret, tc_bps=10.0)
    r25, _ = compute_endowment_series(weights, excess_ret, tc_bps=25.0)

    def _sr(r: np.ndarray) -> float:
        sd = float(np.std(r, ddof=1))
        return float(np.sqrt(12.0) * np.mean(r) / sd) if sd > 1e-12 else 0.0

    ann_ret = float(12.0 * np.mean(r10))
    ann_vol = float(np.sqrt(12.0) * np.std(r10, ddof=1))
    down = np.minimum(r10, 0.0)
    down_dev = float(np.sqrt(12.0 * np.mean(down ** 2)))
    sortino = ann_ret / down_dev if down_dev > 1e-12 else 0.0
    cer = float(ann_ret - 0.5 * 3.0 * (ann_vol ** 2))

    # Monthly 95% Expected Shortfall (CVaR-95: mean of worst 5% monthly excess returns)
    q05 = float(np.quantile(r10, 0.05))
    cvar95 = float(np.mean(r10[r10 <= q05]))

    wealth = np.cumprod(1.0 + r10)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    dd = wealth / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    regimes_out: Dict[str, Dict[str, float]] = {}
    for rname, (d0, d1) in ENDOWMENT_REGIMES.items():
        idx = [i for i, d in enumerate(dates) if d0 <= d <= d1]
        if idx:
            sub = r10[idx]
            cw = np.cumprod(1.0 + sub)
            cp = np.maximum.accumulate(np.concatenate([[1.0], cw]))[1:]
            regimes_out[rname] = {
                "cum_ret_pct": round(100.0 * float(cw[-1] - 1.0), 2),
                "max_dd_pct": round(100.0 * float(np.min(cw / cp - 1.0)), 2),
            }

    if ref_net10 is not None:
        jk_z, jk_p = jobson_korkie_memmel_test(ref_net10, r10)
    else:
        jk_z, jk_p = 0.0, 1.0

    gross_lev = np.sum(np.abs(weights), axis=1)
    min_w = float(np.min(weights))
    return {
        "gross_sharpe": _sr(r0),
        "net_sharpe_10bp": _sr(r10),
        "net_sharpe_25bp": _sr(r25),
        "sortino_10bp": float(sortino),
        "ann_ret_10bp_pct": 100.0 * ann_ret,
        "ann_vol_10bp_pct": 100.0 * ann_vol,
        "cer_10bp_pct": 100.0 * cer,
        "cvar95_monthly_pct": 100.0 * cvar95,
        "max_dd_10bp_pct": 100.0 * max_dd,
        "calmar_10bp": float(calmar),
        "final_wealth_10bp": float(wealth[-1]),
        "ann_turnover_pct": 100.0 * float(12.0 * np.mean(to)),
        "mean_gross_lev": float(np.mean(gross_lev)),
        "max_gross_lev": float(np.max(gross_lev)),
        "min_weight": min_w,
        "jk_z_vs_prism": jk_z,
        "jk_p_vs_prism": jk_p,
        "regimes": regimes_out,
    }


def evaluate_tail_corridors(
    y_true_pct: np.ndarray,
    lo_pct: np.ndarray,
    hi_pct: np.ndarray,
    alpha: float,
) -> Dict[str, float]:
    """Empirical two-sided coverage, coverage error, lower-tail breach rate, mean width (pp), and Winkler score (pp)."""
    inside = (y_true_pct >= lo_pct) & (y_true_pct <= hi_pct)
    lo_breach = y_true_pct < lo_pct
    width = np.maximum(hi_pct - lo_pct, 0.0)
    below = np.maximum(lo_pct - y_true_pct, 0.0)
    above = np.maximum(y_true_pct - hi_pct, 0.0)
    winkler = width + (2.0 / alpha) * (below + above)

    cov_pct = 100.0 * float(np.mean(inside))
    nom_pct = 100.0 * (1.0 - alpha)
    return {
        "nominal_pct": nom_pct,
        "coverage_pct": cov_pct,
        "coverage_err_pp": abs(cov_pct - nom_pct),
        "lower_tail_breach_pct": 100.0 * float(np.mean(lo_breach)),
        "winkler_pp": float(np.mean(winkler)),
        "mean_width_pp": float(np.mean(width)),
    }
