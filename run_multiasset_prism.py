"""
BW-MULTIASSET-PRISM: Main Benchmark Runner & Dual-Task Hostile Future-Corruption Audit.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import json
import pathlib
import time
from typing import Dict, List

import numpy as np

from multiasset_data import (
    ASSETS,
    OOS_START,
    SAMPLE_END,
    SAMPLE_START,
    load_multiasset_panels,
)
from multiasset_metrics import (
    compute_endowment_series,
    evaluate_endowment_portfolio,
    evaluate_tail_corridors,
)
from multiasset_prism_engine import (
    ENDOWMENT_MODELS,
    run_task_a_endowment_backtest,
    run_task_b_tail_corridors,
)

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def run_hostile_corruption_audit(
    panels: Dict[str, object],
    base_a: Dict[str, object],
    base_b: Dict[str, object],
    cutoff: str = "2015-01",
) -> Dict[str, object]:
    """Corrupt ALL asset returns, vols, and macro series >= cutoff and verify 0.000000e+00 pre-cutoff drift."""
    m_dates: List[str] = panels["m_dates"]  # type: ignore[assignment]
    oos_t0 = m_dates.index(OOS_START)
    c_idx = m_dates.index(cutoff)
    pre_oos = base_a["m_oos_dates"].index(cutoff)

    corrupted = copy.deepcopy(panels)
    rng = np.random.default_rng(20261227)
    corrupted["excess_ret"][c_idx:] = rng.uniform(-0.60, 1.50, size=corrupted["excess_ret"][c_idx:].shape)
    corrupted["daily_rv"][c_idx:] = rng.uniform(0.50, 3.00, size=corrupted["daily_rv"][c_idx:].shape)
    for k in ["t10y2y", "baa10", "vix", "nfci", "dgs10", "dgs2", "tb3", "cpi_yoy", "unrate", "indpro_yoy"]:
        corrupted[k][c_idx:] += 25.0

    ca = run_task_a_endowment_backtest(corrupted, run_ml=True)
    m_ex_c = ca["m_oos_excess_ret"]
    p10_c, _ = compute_endowment_series(ca["weights"]["BW_MULTIASSET_PRISM"], m_ex_c, tc_bps=10.0)
    b60_c, _ = compute_endowment_series(ca["weights"]["Classic_60_40"], m_ex_c, tc_bps=10.0)
    cb = run_task_b_tail_corridors(p10_c, b60_c, corrupted["excess_ret"], oos_t0)

    max_a = 0.0
    for m in ENDOWMENT_MODELS:
        d = float(np.max(np.abs(base_a["weights"][m][:pre_oos] - ca["weights"][m][:pre_oos])))
        max_a = max(max_a, d)

    max_b = 0.0
    for pname in ["BW_MULTIASSET_PRISM", "Classic_60_40"]:
        for hk in ["h1m", "h3m"]:
            for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95", "gar_lo90", "gau_lo90"]:
                d = float(np.max(np.abs(base_b[pname][hk][bk][:pre_oos] - cb[pname][hk][bk][:pre_oos])))
                max_b = max(max_b, d)

    tot = max(max_a, max_b)
    return {
        "cutoff": cutoff,
        "n_pre_oos": pre_oos,
        "max_task_a_drift": max_a,
        "max_task_b_drift": max_b,
        "max_total_drift": tot,
        "pass": bool(tot == 0.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    panels = load_multiasset_panels()
    oos_t0 = panels["m_dates"].index(OOS_START)
    res_a = run_task_a_endowment_backtest(panels, run_ml=True)

    m_oos_dates = res_a["m_oos_dates"]
    m_oos_ex = res_a["m_oos_excess_ret"]
    prism_net10, _ = compute_endowment_series(res_a["weights"]["BW_MULTIASSET_PRISM"], m_oos_ex, tc_bps=10.0)

    task_a_res: Dict[str, Dict[str, object]] = {}
    net10_dict: Dict[str, np.ndarray] = {}
    net25_dict: Dict[str, np.ndarray] = {}
    for m in ENDOWMENT_MODELS:
        w = res_a["weights"][m]
        r10, _ = compute_endowment_series(w, m_oos_ex, tc_bps=10.0)
        r25, _ = compute_endowment_series(w, m_oos_ex, tc_bps=25.0)
        net10_dict[m] = r10
        net25_dict[m] = r25
        ref = None if m == "BW_MULTIASSET_PRISM" else prism_net10
        task_a_res[m] = evaluate_endowment_portfolio(w, m_oos_ex, m_oos_dates, ref_net10=ref)

    res_b = run_task_b_tail_corridors(net10_dict["BW_MULTIASSET_PRISM"], net10_dict["Classic_60_40"], panels["excess_ret"], oos_t0)
    task_b_res: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for pname in ["BW_MULTIASSET_PRISM", "Classic_60_40"]:
        task_b_res[pname] = {}
        for hk in ["h1m", "h3m"]:
            hb = res_b[pname][hk]
            yt = hb["y_true_pct"]
            task_b_res[pname][hk] = {
                "aci_90": evaluate_tail_corridors(yt, hb["aci_lo90"], hb["aci_hi90"], 0.10),
                "garch_90": evaluate_tail_corridors(yt, hb["gar_lo90"], hb["gar_hi90"], 0.10),
                "gauss_90": evaluate_tail_corridors(yt, hb["gau_lo90"], hb["gau_hi90"], 0.10),
                "aci_95": evaluate_tail_corridors(yt, hb["aci_lo95"], hb["aci_hi95"], 0.05),
                "garch_95": evaluate_tail_corridors(yt, hb["gar_lo95"], hb["gar_hi95"], 0.05),
                "gauss_95": evaluate_tail_corridors(yt, hb["gau_lo95"], hb["gau_hi95"], 0.05),
            }

    audit_2015 = run_hostile_corruption_audit(panels, res_a, res_b, cutoff="2015-01")
    elapsed = time.perf_counter() - t0

    summary = {
        "benchmark_name": "BW-MULTIASSET-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "license": "CC-BY-4.0",
        "data_files_hashed": 19,
        "assets": ASSETS,
        "sample_window": f"{SAMPLE_START}..{SAMPLE_END}",
        "oos_window": f"{OOS_START}..{SAMPLE_END}",
        "n_oos_months": len(m_oos_dates),
        "asset_diagnostics": panels["asset_diagnostics"],
        "task_a_endowment_results": task_a_res,
        "task_b_tail_corridors": task_b_res,
        "hostile_audit_2015": audit_2015,
        "runtime_sec": round(elapsed, 2),
    }

    (RESULTS_DIR / "bw_multiasset_prism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    npz_payload = {
        "m_oos_dates": np.array(m_oos_dates),
        "assets": np.array(ASSETS),
        "m_oos_excess_ret": m_oos_ex,
        "regime_trace": res_a["regime_trace"],
    }
    for m in ENDOWMENT_MODELS:
        npz_payload[f"W_{m}"] = res_a["weights"][m]
        npz_payload[f"net10_{m}"] = net10_dict[m]
        npz_payload[f"net25_{m}"] = net25_dict[m]
    for pname in ["BW_MULTIASSET_PRISM", "Classic_60_40"]:
        tag = "prism" if pname == "BW_MULTIASSET_PRISM" else "c6040"
        for hk in ["h1m", "h3m"]:
            hb = res_b[pname][hk]
            npz_payload[f"{tag}_{hk}_y_true"] = hb["y_true_pct"]
            for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95",
                       "gar_lo90", "gar_hi90", "gar_lo95", "gar_hi95",
                       "gau_lo90", "gau_hi90", "gau_lo95", "gau_hi95"]:
                npz_payload[f"{tag}_{hk}_{bk}"] = hb[bk]

    np.savez_compressed(RESULTS_DIR / "multiasset_oos.npz", **npz_payload)

    print(f"\n[BW-MULTIASSET-PRISM] Completed in {elapsed:.1f}s")
    print(f"Hostile Audit (>=2015-01): max_drift={audit_2015['max_total_drift']:.6e} PASS={audit_2015['pass']}\n")
    print("=== TASK A: Long-Only Institutional Endowment Allocation (2005-2025, 252 OOS mos) ===")
    print(f"{'Model (w_i>=0,sum<=1)':23s} | {'SR10':>6s} | {'SR25':>6s} | {'Sort':>5s} | {'MaxDD':>7s} | {'Calm':>5s} | {'CVaR5':>6s} | {'TO/yr':>6s} | {'08GFC':>6s} | {'20Cov':>6s} | {'22S&B':>6s} | {'23-25':>6s} | {'JK p':>7s}")
    print("-" * 133)
    for m in sorted(ENDOWMENT_MODELS, key=lambda x: task_a_res[x]["net_sharpe_10bp"], reverse=True):
        r = task_a_res[m]
        rg = r["regimes"]
        print(
            f"{m:23s} | {r['net_sharpe_10bp']:+6.3f} | {r['net_sharpe_25bp']:+6.3f} | {r['sortino_10bp']:+5.2f} | "
            f"{r['max_dd_10bp_pct']:+6.1f}% | {r['calmar_10bp']:5.2f} | {r['cvar95_monthly_pct']:+5.2f}% | {r['ann_turnover_pct']:5.0f}% | "
            f"{rg['gfc_2008']['cum_ret_pct']:+5.1f}% | {rg['covid_2020']['cum_ret_pct']:+5.1f}% | "
            f"{rg['stock_bond_crash_2022']['cum_ret_pct']:+5.1f}% | {rg['recovery_2023_25']['cum_ret_pct']:+5.1f}% | {r['jk_p_vs_prism']:7.4f}"
        )

    print("\n=== TASK B: Conformal Institutional Downside-Risk Corridors (90% & 95%, pp) ===")
    for pname in ["BW_MULTIASSET_PRISM", "Classic_60_40"]:
        for hk in ["h1m", "h3m"]:
            for lvl in ["90", "95"]:
                ca = task_b_res[pname][hk][f"aci_{lvl}"]
                cg = task_b_res[pname][hk][f"garch_{lvl}"]
                cs = task_b_res[pname][hk][f"gauss_{lvl}"]
                print(
                    f"  {pname[:14]:14s} {hk} {lvl}%: ACI Cov={ca['coverage_pct']:5.2f}% (lo={ca['lower_tail_breach_pct']:4.2f}%) W={ca['winkler_pp']:5.2f} "
                    f"| GARCH Cov={cg['coverage_pct']:5.2f}% W={cg['winkler_pp']:5.2f} "
                    f"| Gauss Cov={cs['coverage_pct']:5.2f}% W={cs['winkler_pp']:5.2f}"
                )


if __name__ == "__main__":
    main()
