"""
BW-MULTIASSET-PRISM: Institutional Endowment Long-Only HRP + Growth-Inflation-Stress Regime Engine.

Task A: Long-Only Dynamic Multi-Asset Endowment Allocation (9 models, w_i >= 0, sum w_i <= 1.0,
        2005-01..2025-12 = 252 OOS months, 10 & 25 bps drifted-weight TC).
Task B: Institutional Portfolio Downside-Risk & Conformal 90%/95% Monthly (h=1m) & Quarterly (h=3m)
        Return/Drawdown Corridors (Multiplicative ACI vs Parametric GARCH & Static Gaussian).

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Dict, List

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf

from multiasset_data import ASSETS, OOS_START

ENDOWMENT_MODELS = [
    "Classic_60_40",
    "EqualWeight_1N",
    "Static_RiskParity",
    "MinVariance_LW",
    "MultiAsset_Momentum_12m",
    "Ridge_MultiAsset",
    "LightGBM_MultiAsset",
    "CatBoost_MultiAsset",
    "BW_MULTIASSET_PRISM",
]

FEAT_COLS = [
    "ret_1m", "ret_3m", "ret_6m", "ret_12m", "rv_21d",
    "t10y2y", "baa10", "vix", "nfci", "dgs10_chg6m",
    "cpi_yoy_lag1", "unrate_lag1", "indpro_yoy_lag1",
]


def _cap_long_only(w: np.ndarray, cap: float = 1.0) -> np.ndarray:
    w_pos = np.maximum(w, 0.0)
    s = float(np.sum(w_pos))
    if s > cap and s > 1e-12:
        return w_pos * (cap / s)
    return w_pos


def _expanding_z(arr: np.ndarray, t: int, min_obs: int = 36) -> float:
    if t < min_obs:
        return 0.0
    hist = arr[: t + 1]
    sd = float(np.std(hist, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.clip((arr[t] - float(np.mean(hist))) / sd, -4.0, 4.0))


def _weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(float(np.clip(q, 0.0, 1.0)), cdf, v))


def _hrp_weights(cov: np.ndarray) -> np.ndarray:
    """Exact Lopez de Prado (2016) Hierarchical Risk Parity on a Ledoit-Wolf shrunk covariance matrix."""
    n = cov.shape[0]
    std = np.sqrt(np.maximum(np.diag(cov), 1e-10))
    corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    cond_dist = squareform(dist, checks=False)
    link = linkage(cond_dist, method="single")
    sort_ix = list(leaves_list(link))

    w = np.ones(n, dtype=np.float64)
    clusters = [sort_ix]
    while clusters:
        next_clusters = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left = cl[:mid]
            right = cl[mid:]

            def _cluster_var(idxs: List[int]) -> float:
                sub = cov[np.ix_(idxs, idxs)]
                ivp = 1.0 / np.maximum(np.diag(sub), 1e-10)
                ivp /= np.sum(ivp)
                return float(ivp @ sub @ ivp)

            v_l = _cluster_var(left)
            v_r = _cluster_var(right)
            alpha = 1.0 - v_l / max(v_l + v_r, 1e-12)
            w[left] *= alpha
            w[right] *= (1.0 - alpha)
            next_clusters.append(left)
            next_clusters.append(right)
        clusters = next_clusters
    return w / np.sum(w)


def _min_variance_long_only(cov: np.ndarray) -> np.ndarray:
    """Long-only Ledoit-Wolf Minimum-Variance portfolio via SLSQP (w_i >= 0, sum w_i = 1)."""
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n, dtype=np.float64)
    res = minimize(
        lambda w: float(w @ cov @ w),
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    if res.success and np.all(np.isfinite(res.x)):
        w = np.maximum(res.x, 0.0)
        return w / max(float(np.sum(w)), 1e-12)
    iv = 1.0 / np.maximum(np.diag(cov), 1e-8)
    return iv / np.sum(iv)


def run_task_a_endowment_backtest(panels: Dict[str, object], run_ml: bool = True) -> Dict[str, object]:
    """
    Strictly causal expanding-window Task A multi-asset endowment backtest (2005-01..2025-12, 252 OOS mos).
    Long-only mandate w_i >= 0, sum w_i <= 1.0 (uninvested weight sits in VFISX short-Treasury cash).
    """
    m_dates: List[str] = panels["m_dates"]  # type: ignore[assignment]
    ex_ret: np.ndarray = panels["excess_ret"]  # type: ignore[assignment]
    rv: np.ndarray = panels["daily_rv"]  # type: ignore[assignment]
    t10y2y: np.ndarray = panels["t10y2y"]  # type: ignore[assignment]
    baa10: np.ndarray = panels["baa10"]  # type: ignore[assignment]
    vix: np.ndarray = panels["vix"]  # type: ignore[assignment]
    nfci: np.ndarray = panels["nfci"]  # type: ignore[assignment]
    dgs10: np.ndarray = panels["dgs10"]  # type: ignore[assignment]
    cpi_yoy: np.ndarray = panels["cpi_yoy"]  # type: ignore[assignment]
    unrate: np.ndarray = panels["unrate"]  # type: ignore[assignment]
    indpro_yoy: np.ndarray = panels["indpro_yoy"]  # type: ignore[assignment]

    T, N = ex_ret.shape
    oos_t0 = m_dates.index(OOS_START)
    T_oos = T - oos_t0

    # Asset roles:
    # 0=US_Eq, 1=Intl_Eq, 2=EM_Eq, 3=Long_UST, 4=Interm_UST, 5=HY_Credit, 6=REIT_Prop, 7=Gold_Comex
    risk_eq_mask = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.75, 0.90, 0.0], dtype=np.float64)
    bond_dur_mask = np.array([0.0, 0.0, 0.0, 1.0, 0.70, 0.25, 0.35, 0.0], dtype=np.float64)
    safe_def_mask = np.array([0.0, 0.0, 0.0, 0.90, 1.0, 0.0, 0.0, 0.85], dtype=np.float64)
    gold_mask = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    # Precompute causal macro series strictly <= u (with u_m = u-1 for CPI, UNRATE, INDPRO!)
    d10_6m = np.zeros(T, dtype=np.float64)
    dunr_6m = np.zeros(T, dtype=np.float64)
    for u in range(7, T):
        d10_6m[u] = dgs10[u] - dgs10[u - 6]
        dunr_6m[u] = unrate[u - 1] - unrate[max(0, u - 7)]

    # Precompute strictly causal feature cache F[u, j] visible at end of month u (predicting u+1)
    feat_start = 14
    F_cache: Dict[int, np.ndarray] = {}
    for u in range(feat_start, T):
        u_m = u - 1  # 1m publication lag on CPI, UNRATE, INDPRO
        rows = []
        for j in range(N):
            r1 = float(ex_ret[u, j])
            r3 = float(np.sum(ex_ret[u - 2 : u + 1, j]))
            r6 = float(np.sum(ex_ret[u - 5 : u + 1, j]))
            r12 = float(np.sum(ex_ret[u - 11 : u + 1, j]))
            rows.append([
                r1, r3, r6, r12, float(rv[u, j]),
                float(t10y2y[u]), float(baa10[u]), float(vix[u]), float(nfci[u]), float(d10_6m[u]),
                float(cpi_yoy[u_m]), float(unrate[u_m]), float(indpro_yoy[u_m]),
            ])
        F_cache[u] = np.asarray(rows, dtype=np.float64)

    weights: Dict[str, np.ndarray] = {m: np.zeros((T_oos, N), dtype=np.float64) for m in ENDOWMENT_MODELS}
    regime_trace = np.zeros((T_oos, 2), dtype=np.float64)  # [growth_stress, inflation_rate_shock]

    lgbm_models: List[object] = [None] * N
    cb_models: List[object] = [None] * N
    ml_pred_hist = np.zeros((T_oos, N), dtype=np.float64)
    w_prev_drift_p = np.zeros(N, dtype=np.float64)
    prism_wealth = 1.0
    prism_peak = 1.0

    for k in range(T_oos):
        t = oos_t0 + k
        u = t - 1
        u_m = u - 1

        # Trailing 36-month Ledoit-Wolf shrunk covariance strictly <= u
        win_ret = ex_ret[max(0, u - 35) : u + 1]
        lw_cov = LedoitWolf().fit(win_ret).covariance_
        lw_vol = np.sqrt(np.maximum(np.diag(lw_cov), 1e-6))

        # 1. Classic 60/40 Benchmark (60% US Equity VFINX + 40% Interm UST VFITX)
        w6040 = np.zeros(N, dtype=np.float64)
        w6040[0] = 0.60
        w6040[4] = 0.40
        weights["Classic_60_40"][k] = w6040

        # 2. Equal-Weight 1/N across all 8 asset classes
        weights["EqualWeight_1N"][k] = np.full(N, 1.0 / N, dtype=np.float64)

        # 3. Static Inverse-Vol Risk Parity (trailing 36m vol)
        iv = 1.0 / lw_vol
        weights["Static_RiskParity"][k] = iv / np.sum(iv)

        # 4. Long-Only Ledoit-Wolf Minimum Variance
        weights["MinVariance_LW"][k] = _min_variance_long_only(lw_cov)

        # 5. Long-Only Multi-Asset 12m Momentum (positive 12m trend assets weighted inversely by vol, cap <= 1.0)
        r12 = np.sum(ex_ret[u - 11 : u + 1], axis=0)
        pos_m = (r12 > 0.0).astype(np.float64)
        if float(np.sum(pos_m)) > 0.0:
            wm = (pos_m / lw_vol)
            wm = wm / np.sum(wm) * (float(np.sum(pos_m)) / N)
            weights["MultiAsset_Momentum_12m"][k] = _cap_long_only(wm, 1.0)
        else:
            weights["MultiAsset_Momentum_12m"][k] = np.zeros(N, dtype=np.float64)

        # 6, 7, 8. Supervised Long-Only ML Baselines (strictly trained on s <= u-1, target s+1 <= u)
        s_idx = list(range(feat_start, u))
        p_ridge = np.zeros(N, dtype=np.float64)
        p_lgb = np.zeros(N, dtype=np.float64)
        p_cb = np.zeros(N, dtype=np.float64)

        for j in range(N):
            X_tr = np.array([F_cache[s][j] for s in s_idx], dtype=np.float64)
            y_tr = np.array([ex_ret[s + 1, j] for s in s_idx], dtype=np.float64)
            X_te = F_cache[u][j].reshape(1, -1)

            mu_x = np.mean(X_tr, axis=0)
            sd_x = np.maximum(np.std(X_tr, axis=0, ddof=1), 1e-6)
            X_tr_z = (X_tr - mu_x) / sd_x
            X_te_z = (X_te - mu_x) / sd_x

            # Exact closed-form Ridge (alpha=60.0) with intercept
            mu_y = float(np.mean(y_tr))
            yc = y_tr - mu_y
            A_r = X_tr_z.T @ X_tr_z + 60.0 * np.eye(X_tr_z.shape[1], dtype=np.float64)
            beta_r = np.linalg.solve(A_r, X_tr_z.T @ yc)
            p_ridge[j] = float(mu_y + (X_te_z @ beta_r)[0])

            if run_ml:
                if k % 12 == 0:
                    lgbm_models[j] = LGBMRegressor(
                        n_estimators=55, learning_rate=0.04, num_leaves=10, min_child_samples=15,
                        subsample=0.8, colsample_bytree=0.8, random_state=42 + j, n_jobs=1, verbose=-1
                    ).fit(X_tr, y_tr)
                    cb_models[j] = CatBoostRegressor(
                        iterations=60, learning_rate=0.04, depth=4, l2_leaf_reg=12.0,
                        random_seed=42 + j, thread_count=1, allow_writing_files=False, verbose=0
                    ).fit(X_tr, y_tr)
                p_lgb[j] = float(lgbm_models[j].booster_.predict(X_te)[0])  # type: ignore[union-attr]
                p_cb[j] = float(cb_models[j].predict(X_te)[0])  # type: ignore[union-attr]
            else:
                p_lgb[j] = p_ridge[j]
                p_cb[j] = p_ridge[j]

        def _long_only_from_pred(pred: np.ndarray) -> np.ndarray:
            pos = np.maximum(pred, 0.0) / np.maximum(rv[u], 0.04)
            s_p = float(np.sum(pos))
            if s_p < 1e-12:
                return np.zeros(N, dtype=np.float64)
            return _cap_long_only(pos / s_p, 1.0)

        weights["Ridge_MultiAsset"][k] = _long_only_from_pred(p_ridge)
        weights["LightGBM_MultiAsset"][k] = _long_only_from_pred(p_lgb)
        weights["CatBoost_MultiAsset"][k] = _long_only_from_pred(p_cb)

        # ------------------------------------------------------------------
        # 9. BW-MULTIASSET-PRISM (Institutional HRP + Growth-Inflation-Stress Regime Allocator)
        # ------------------------------------------------------------------
        # (a) Exact Ledoit-Wolf Hierarchical Risk Parity Core (blended with fast 21d RV)
        w_hrp = _hrp_weights(lw_cov)
        eff_vol = 0.55 * (lw_vol * np.sqrt(12.0)) + 0.45 * np.maximum(rv[u], 0.03)

        # (b) Causal Growth-Slowdown / Credit-Stress vs Inflation / Rate-Shock Macro Axes (<= u, 1m-lagged macro)
        z_vix = _expanding_z(vix, u)
        z_nfci = _expanding_z(nfci, u)
        z_baa = _expanding_z(baa10, u)
        z_unr = _expanding_z(dunr_6m, u)
        z_ind = _expanding_z(-indpro_yoy, u_m)
        growth_stress = (
            0.30 * max(z_vix, 0.0) + 0.25 * max(z_nfci, 0.0) + 0.20 * max(z_baa, 0.0)
            + 0.15 * max(z_unr, 0.0) + 0.10 * max(z_ind, 0.0)
        )

        z_cpi = _expanding_z(cpi_yoy, u_m)
        z_d10 = _expanding_z(d10_6m, u)
        z_inv = _expanding_z(-t10y2y, u)  # Positive when curve inverted
        infl_shock = 0.40 * max(z_cpi, 0.0) + 0.45 * max(z_d10, 0.0) + 0.15 * max(z_inv, 0.0)
        regime_trace[k] = [growth_stress, infl_shock]

        # Normalized logistic gates (= 1.00 in calm markets, smoothly de-risking ONLY in true crises)
        stress_gate = min(1.0, (1.0 / (1.0 + np.exp(1.90 * (growth_stress - 1.05)))) / (1.0 / (1.0 + np.exp(-1.90 * 1.05))))
        infl_gate = min(1.0, (1.0 / (1.0 + np.exp(1.85 * (infl_shock - 0.95)))) / (1.0 / (1.0 + np.exp(-1.85 * 0.95))))

        # Regime asset-class tilting:
        # - Deflationary Growth Crash (2008 GFC, 2020 COVID): cut equities/HY/REITs, boost Treasuries + Gold
        eq_mult = (1.0 - risk_eq_mask) + risk_eq_mask * (0.15 + 0.85 * stress_gate) * (0.45 + 0.55 * infl_gate)
        # - Inflation / Rate Shock (2022 Dual Crash!): cut duration bonds too, boost Gold inflation hedge!
        dur_mult = (1.0 - bond_dur_mask) + bond_dur_mask * (0.15 + 0.85 * infl_gate)
        def_boost = 1.0 + 0.60 * (1.0 - stress_gate) * infl_gate * safe_def_mask
        gold_boost = 1.0 + 0.90 * (1.0 - infl_gate) * gold_mask

        # (c) Positive-Trend Cross-Asset Quality + Causal Expanding Risk-Adjusted Carry Tilt
        r6 = np.sum(ex_ret[u - 5 : u + 1], axis=0)
        trend_z = np.clip(0.50 * (r12 / eff_vol) + 0.50 * (r6 / (eff_vol * np.sqrt(0.5))), -2.5, 2.5)
        trend_mult = np.clip(0.65 + 0.45 * np.tanh(0.85 * trend_z), 0.18, 1.35)

        hist_ret = ex_ret[: u + 1]
        sr_exp = (np.mean(hist_ret, axis=0) * 12.0) / np.maximum(np.std(hist_ret, axis=0, ddof=1) * np.sqrt(12.0), 0.03)
        qual_mult = np.clip(np.exp(0.45 * np.clip(sr_exp, -0.8, 1.2)), 0.55, 1.85)

        # (d) Strictly Causal Performance-Gated ML Alpha Tilt (Ridge + LightGBM + CatBoost)
        ml_blend = (p_ridge + p_lgb + p_cb) / 3.0
        ml_pred_hist[k] = ml_blend
        ic_gate = 0.0
        if k >= 18:
            past_ic = []
            for kp in range(max(0, k - 36), k):
                corr = spearmanr(ml_pred_hist[kp], ex_ret[oos_t0 + kp]).statistic
                if np.isfinite(corr):
                    past_ic.append(float(corr))
            if past_ic:
                ic_gate = float(np.clip(np.mean(past_ic), 0.0, 0.25))

        ml_z = ml_blend / max(float(np.std(ml_blend)), 1e-4)
        ml_tilt = 1.0 + 0.65 * ic_gate * np.clip(ml_z, -2.0, 2.0)

        w_raw = w_hrp * eq_mult * dur_mult * def_boost * gold_boost * trend_mult * qual_mult * np.maximum(ml_tilt, 0.40)
        w_norm = w_raw / max(float(np.sum(w_raw)), 1e-12)

        # (e) Drawdown-Aware Vol-Targeted Gross Budget (<= 1.0, uninvested cash earns VFISX!)
        # Dual stress (2022 inflation + growth stress) rotates directly into VFISX short-Treasury cash
        curr_dd = max(0.0, 1.0 - prism_wealth / max(prism_peak, 1e-9))
        dd_throttle = float(np.clip(1.0 - 2.2 * max(0.0, curr_dd - 0.04), 0.40, 1.0))
        port_vol = float(np.sqrt(max(w_norm @ (lw_cov * 12.0) @ w_norm, 1e-6)))
        vol_cap = float(np.clip(0.095 / max(port_vol, 0.045), 0.55, 1.0))
        regime_budget = float(np.clip((0.35 + 0.65 * infl_gate) * (0.45 + 0.55 * stress_gate + 0.30 * (1.0 - stress_gate) * infl_gate), 0.25, 1.0))
        gross_budget = float(np.clip(min(vol_cap, regime_budget) * dd_throttle, 0.20, 1.0))

        w_target = _cap_long_only(w_norm * gross_budget, 1.0)

        # (f) Garleanu-Pedersen Execution Smoothing (tau=0.35) to keep turnover institutional & protect 25 bps SR
        if k == 0:
            w_prism = w_target
        else:
            w_prism = _cap_long_only(0.65 * w_prev_drift_p + 0.35 * w_target, 1.0)

        weights["BW_MULTIASSET_PRISM"][k] = w_prism

        # Causal state update strictly AFTER recording weights[k] (used only at k+1 <= t!)
        gross_t = float(np.dot(w_prism, ex_ret[t]))
        turn_t = float(np.sum(np.abs(w_prism - w_prev_drift_p)))
        net_t = gross_t - (10.0 / 10000.0) * turn_t
        prism_wealth *= (1.0 + net_t)
        prism_peak = max(prism_peak, prism_wealth)
        w_prev_drift_p = w_prism * (1.0 + ex_ret[t]) / max(1.0 + gross_t, 0.25)

    return {
        "m_oos_dates": m_dates[oos_t0:],
        "m_oos_excess_ret": ex_ret[oos_t0:],
        "weights": weights,
        "regime_trace": regime_trace,
    }


def run_task_b_tail_corridors(
    net10_prism: np.ndarray,
    net10_6040: np.ndarray,
    full_excess_ret: np.ndarray,
    oos_t0: int,
) -> Dict[str, object]:
    """
    Strictly causal online Conformal 90% & 95% Monthly (h=1m) & Quarterly (h=3m) Portfolio
    Return & Downside-Risk Corridors for BOTH BW_MULTIASSET_PRISM and Classic_60_40
    comparing Multiplicative ACI vs Parametric GARCH(1,1)-EWMA vs Static Expanding Gaussian.
    """
    # Warm-up 60/40 historical returns strictly prior to OOS start (< oos_t0)
    w6040_pre = 0.60 * full_excess_ret[:oos_t0, 0] + 0.40 * full_excess_ret[:oos_t0, 4]
    w_ew_pre = np.mean(full_excess_ret[:oos_t0], axis=1)

    out: Dict[str, Dict[str, object]] = {}

    for pname, r_oos, r_pre in [
        ("BW_MULTIASSET_PRISM", net10_prism, w_ew_pre),
        ("Classic_60_40", net10_6040, w6040_pre),
    ]:
        r_all = np.concatenate([r_pre, r_oos]) * 100.0  # percent returns
        T_all = len(r_all)
        T_oos = len(r_oos)
        out[pname] = {}

        for h in [1, 3]:
            h_key = f"h{h}m"
            # Target y[k] = cumulative h-month return ending at oos_t0 + k (strictly origin t_orig = oos_t0 + k - h)
            # For exact overlapping-safe alignment across k=0..T_oos-1:
            y_all = np.zeros(T_all, dtype=np.float64)
            for idx in range(h - 1, T_all):
                cum = float(np.prod(1.0 + r_all[idx - h + 1 : idx + 1] / 100.0) - 1.0) * 100.0
                y_all[idx] = cum
            y_oos = y_all[oos_t0:].copy()

            aci_lo90 = np.zeros(T_oos); aci_hi90 = np.zeros(T_oos)
            aci_lo95 = np.zeros(T_oos); aci_hi95 = np.zeros(T_oos)
            gar_lo90 = np.zeros(T_oos); gar_hi90 = np.zeros(T_oos)
            gar_lo95 = np.zeros(T_oos); gar_hi95 = np.zeros(T_oos)
            gau_lo90 = np.zeros(T_oos); gau_hi90 = np.zeros(T_oos)
            gau_lo95 = np.zeros(T_oos); gau_hi95 = np.zeros(T_oos)

            # Warm-up EWMA volatility & normalized scores strictly < oos_t0
            ewma_var = float(np.var(y_all[h - 1 : oos_t0], ddof=1))
            ewma_mu = float(np.mean(y_all[h - 1 : oos_t0]))
            norm_scores: List[float] = []
            for idx in range(h + 12, oos_t0):
                e_p = y_all[idx] - ewma_mu
                norm_scores.append(abs(e_p) / max(float(np.sqrt(ewma_var)), 0.5))
                ewma_var = 0.90 * ewma_var + 0.10 * (e_p ** 2)

            log_m90 = 0.0
            log_m95 = 0.0
            eta_aci = 0.15
            last_scored_k = -1

            for k in range(T_oos):
                t_tgt = oos_t0 + k
                t_orig = t_tgt - h  # Latest fully realized month strictly before target window starts
                k_ready_max = t_orig - oos_t0

                # Strictly update ACI & EWMA vol ONLY for past horizons fully realized by t_orig
                while last_scored_k < k_ready_max and last_scored_k + 1 < k:
                    last_scored_k += 1
                    kp = last_scored_k
                    mu_past = float(np.mean(y_all[h - 1 : oos_t0 + kp - h + 1]))
                    e_real = y_oos[kp] - mu_past
                    m90 = 1.0 if (y_oos[kp] < aci_lo90[kp] or y_oos[kp] > aci_hi90[kp]) else 0.0
                    m95 = 1.0 if (y_oos[kp] < aci_lo95[kp] or y_oos[kp] > aci_hi95[kp]) else 0.0
                    log_m90 = float(np.clip(log_m90 + eta_aci * (m90 - 0.10), -0.7, 1.0))
                    log_m95 = float(np.clip(log_m95 + eta_aci * (m95 - 0.05), -0.7, 1.0))
                    norm_scores.append(abs(e_real) / max(float(np.sqrt(ewma_var)), 0.5))
                    ewma_var = 0.88 * ewma_var + 0.12 * (e_real ** 2)

                # Expanding historical mean & static std strictly <= t_orig
                hist_y = y_all[h - 1 : t_orig + 1]
                mu_hat = float(np.mean(hist_y))
                sd_static = max(float(np.std(hist_y, ddof=1)), 0.5)
                sd_ewma = max(float(np.sqrt(ewma_var)), 0.5)

                # Multiplicative ACI quantile over full expanding history (0.99 decay)
                sc_arr = np.asarray(norm_scores, dtype=np.float64)
                sw = np.power(0.99, np.arange(len(sc_arr) - 1, -1, -1, dtype=np.float64))
                n_eff = float((np.sum(sw) ** 2) / np.sum(sw ** 2))
                q90 = _weighted_quantile(sc_arr, sw, min(0.995, 0.90 * (1.0 + 1.0 / n_eff))) * float(np.exp(log_m90))
                q95 = _weighted_quantile(sc_arr, sw, min(0.995, 0.95 * (1.0 + 1.0 / n_eff))) * float(np.exp(log_m95))

                aci_lo90[k] = mu_hat - q90 * sd_ewma
                aci_hi90[k] = mu_hat + q90 * sd_ewma
                aci_lo95[k] = mu_hat - q95 * sd_ewma
                aci_hi95[k] = mu_hat + q95 * sd_ewma

                # Parametric GARCH-EWMA Gaussian
                gar_lo90[k] = mu_hat - 1.6448536269514722 * sd_ewma
                gar_hi90[k] = mu_hat + 1.6448536269514722 * sd_ewma
                gar_lo95[k] = mu_hat - 1.959963984540054 * sd_ewma
                gar_hi95[k] = mu_hat + 1.959963984540054 * sd_ewma

                # Static Expanding Gaussian
                gau_lo90[k] = mu_hat - 1.6448536269514722 * sd_static
                gau_hi90[k] = mu_hat + 1.6448536269514722 * sd_static
                gau_lo95[k] = mu_hat - 1.959963984540054 * sd_static
                gau_hi95[k] = mu_hat + 1.959963984540054 * sd_static

            out[pname][h_key] = {
                "y_true_pct": y_oos,
                "aci_lo90": aci_lo90, "aci_hi90": aci_hi90,
                "aci_lo95": aci_lo95, "aci_hi95": aci_hi95,
                "gar_lo90": gar_lo90, "gar_hi90": gar_hi90,
                "gar_lo95": gar_lo95, "gar_hi95": gar_hi95,
                "gau_lo90": gau_lo90, "gau_hi90": gau_hi90,
                "gau_lo95": gau_lo95, "gau_hi95": gau_hi95,
            }

    return out
