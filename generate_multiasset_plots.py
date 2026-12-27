"""
BW-MULTIASSET-PRISM: 300-DPI 4-Panel Institutional Endowment & Downside-Risk Dashboard.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def main() -> None:
    summary = json.loads((RESULTS_DIR / "bw_multiasset_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "multiasset_oos.npz", allow_pickle=False)

    dates = [str(d) for d in npz["m_oos_dates"]]
    x = np.arange(len(dates))
    task_a = summary["task_a_endowment_results"]
    task_b = summary["task_b_tail_corridors"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.4, 10.6), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: 21-Year Institutional Endowment Wealth (Net 10 bps)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    plot_models = [
        ("BW_MULTIASSET_PRISM", "BW-MULTIASSET-PRISM", "#0B3C5D", 2.6, "-"),
        ("Classic_60_40", "Classic 60/40", "#C0392B", 1.9, "-"),
        ("Static_RiskParity", "Static Risk Parity", "#16A085", 1.7, "--"),
        ("MinVariance_LW", "Min-Variance (LW)", "#8E44AD", 1.6, "-."),
        ("EqualWeight_1N", "Equal-Weight (1/N)", "#7F8C8D", 1.5, ":"),
        ("CatBoost_MultiAsset", "CatBoost Multi-Asset", "#D68910", 1.5, "--"),
    ]

    max_w = 1.0
    for mkey, label, col, lw, ls in plot_models:
        w = np.cumprod(1.0 + npz[f"net10_{mkey}"])
        max_w = max(max_w, float(np.max(w)))
        sr = task_a[mkey]["net_sharpe_10bp"]
        dd = task_a[mkey]["max_dd_10bp_pct"]
        ax.plot(x, w, label=f"{label} (SR {sr:+.2f}, DD {dd:+.1f}%)", color=col, linewidth=lw, linestyle=ls, zorder=4 if mkey == "BW_MULTIASSET_PRISM" else 3)

    # Shaded institutional crisis regimes
    crisis_spans = [
        ("2007-10", "2009-02", "2008 GFC"),
        ("2020-02", "2020-04", "2020"),
        ("2022-01", "2022-10", "2022 S&B"),
    ]
    for d0, d1, lbl in crisis_spans:
        i0 = dates.index(d0)
        i1 = dates.index(d1)
        ax.axvspan(i0, i1, color="#FDEBD0", alpha=0.55, zorder=1)
        ax.text(0.5 * (i0 + i1), 0.60, lbl, ha="center", va="bottom", fontsize=8.0, color="#935116", fontweight="bold")

    tick_years = ["2005-01", "2008-01", "2011-01", "2014-01", "2017-01", "2020-01", "2023-01", "2025-12"]
    tick_pos = [dates.index(t) for t in tick_years]
    tick_lbl = [t[:4] for t in tick_years]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl)
    ax.set_ylim(0.55, max_w * 1.18)
    ax.set_ylabel("Cumulative Excess Wealth ($1.00 Start)")
    ax.set_title("A. 21-Year Institutional Endowment Excess Wealth (Net 10 bps, Long-Only)")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.9, framealpha=0.94, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel B: Task A Net Sharpe (10/25 bps) & MaxDD Across All 9 Models
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ordered = sorted(task_a.keys(), key=lambda m: task_a[m]["net_sharpe_10bp"], reverse=False)
    y_pos = np.arange(len(ordered))
    sr10 = [task_a[m]["net_sharpe_10bp"] for m in ordered]
    sr25 = [task_a[m]["net_sharpe_25bp"] for m in ordered]
    h_bar = 0.36

    c10 = ["#0B3C5D" if m == "BW_MULTIASSET_PRISM" else "#5DADE2" for m in ordered]
    c25 = ["#1B4F72" if m == "BW_MULTIASSET_PRISM" else "#AED6F1" for m in ordered]

    ax.barh(y_pos + h_bar / 2.0, sr10, height=h_bar, color=c10, label="Net Sharpe (10 bps)")
    ax.barh(y_pos - h_bar / 2.0, sr25, height=h_bar, color=c25, label="Net Sharpe (25 bps)")

    max_sr = max(max(sr10), 0.5)
    min_sr = min(min(sr25), 0.0)
    x_lo = min(-0.05, min_sr - 0.12)
    x_hi = max_sr * 1.56
    ax.set_xlim(x_lo, x_hi)
    ax.axvline(0.0, color="#64748B", linewidth=0.9)

    short_names = {
        "BW_MULTIASSET_PRISM": "BW-MULTIASSET-PRISM",
        "Classic_60_40": "Classic 60/40",
        "EqualWeight_1N": "Equal-Weight (1/N)",
        "Static_RiskParity": "Static Risk Parity",
        "MinVariance_LW": "Min-Variance (LW)",
        "MultiAsset_Momentum_12m": "Momentum 12m",
        "Ridge_MultiAsset": "Ridge Multi-Asset",
        "LightGBM_MultiAsset": "LightGBM Multi-Asset",
        "CatBoost_MultiAsset": "CatBoost Multi-Asset",
    }
    ax.set_yticks(y_pos)
    ax.set_yticklabels([short_names[m] for m in ordered], fontsize=8.8)
    for tick_t, m in zip(ax.get_yticklabels(), ordered):
        if m == "BW_MULTIASSET_PRISM":
            tick_t.set_fontweight("bold")
            tick_t.set_color("#0B3C5D")

    for i, m in enumerate(ordered):
        r = task_a[m]
        txt_x = max(r["net_sharpe_10bp"], r["net_sharpe_25bp"], 0.0) + 0.018
        ax.text(
            txt_x,
            y_pos[i],
            f"SR10 {r['net_sharpe_10bp']:+.3f} | DD {r['max_dd_10bp_pct']:+.1f}% | Cal {r['calmar_10bp']:.2f}",
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if m == "BW_MULTIASSET_PRISM" else "normal",
            color="#0B3C5D" if m == "BW_MULTIASSET_PRISM" else "#334155",
        )

    ax.set_xlabel("Annualized Net Excess Sharpe Ratio (252 OOS Months)")
    ax.set_title("B. Task A: All 9 Long-Only Models (Net SR10/SR25, MaxDD & Calmar)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.7)
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.94, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel C: 4 Canonical Institutional Regimes Comparison
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    reg_keys = ["gfc_2008", "covid_2020", "stock_bond_crash_2022", "recovery_2023_25"]
    reg_labels = ["2008 GFC\n(Oct 07-Feb 09)", "2020 COVID\n(Feb-Apr 20)", "2022 Dual Crash\n(Jan-Oct 22)", "2023-25\nRecovery"]
    comp_models = [
        ("BW_MULTIASSET_PRISM", "BW-MULTIASSET-PRISM", "#0B3C5D"),
        ("Classic_60_40", "Classic 60/40", "#C0392B"),
        ("EqualWeight_1N", "Equal-Weight (1/N)", "#7F8C8D"),
    ]
    rx = np.arange(len(reg_keys))
    bw = 0.25

    all_vals = []
    for k, (mkey, lbl, col) in enumerate(comp_models):
        vals = [task_a[mkey]["regimes"][rk]["cum_ret_pct"] for rk in reg_keys]
        all_vals.extend(vals)
        offs = rx + (k - 1) * bw
        bars = ax.bar(offs, vals, width=bw * 0.92, color=col, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            pad = 0.8 if v >= 0 else -0.9
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + pad,
                f"{v:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.6,
                fontweight="bold" if mkey == "BW_MULTIASSET_PRISM" else "normal",
                color=col,
            )

    y_min_c = min(min(all_vals) - 9.0, -38.0)
    y_max_c = max(max(all_vals) + 12.0, 48.0)
    ax.set_ylim(y_min_c, y_max_c)
    ax.axhline(0.0, color="#334155", linewidth=1.0)
    ax.set_xticks(rx)
    ax.set_xticklabels(reg_labels, fontsize=8.8)
    ax.set_ylabel("Cumulative Net Excess Return (%)")
    ax.set_title("C. Institutional Crisis Resilience vs Recovery (4 Market Regimes)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.7)
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.94, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel D: Task B Monthly Return & 90%/95% Multiplicative ACI Corridors
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    yt = npz["prism_h1m_y_true"]
    aci_lo90 = npz["prism_h1m_aci_lo90"]
    aci_hi90 = npz["prism_h1m_aci_hi90"]
    aci_lo95 = npz["prism_h1m_aci_lo95"]
    aci_hi95 = npz["prism_h1m_aci_hi95"]
    gau_lo90 = npz["prism_h1m_gau_lo90"]
    gau_hi90 = npz["prism_h1m_gau_hi90"]

    ax.fill_between(x, aci_lo95, aci_hi95, color="#AED6F1", alpha=0.35, label="ACI 95% Corridor", zorder=1)
    ax.fill_between(x, aci_lo90, aci_hi90, color="#2E86C1", alpha=0.35, label="ACI 90% Corridor", zorder=2)
    ax.plot(x, gau_lo90, color="#C0392B", linestyle="--", linewidth=1.1, alpha=0.85, label="Static Gauss 90%", zorder=3)
    ax.plot(x, gau_hi90, color="#C0392B", linestyle="--", linewidth=1.1, alpha=0.85, zorder=3)
    ax.plot(x, yt, color="#0B3C5D", linewidth=1.05, label="Realized Monthly Excess Return", zorder=4)

    breach = (yt < aci_lo95) | (yt > aci_hi95)
    if np.any(breach):
        ax.scatter(x[breach], yt[breach], color="#B03A2E", s=18, zorder=5, label="Outside 95% ACI")

    p_h1_90 = task_b["BW_MULTIASSET_PRISM"]["h1m"]["aci_90"]
    p_h1_95 = task_b["BW_MULTIASSET_PRISM"]["h1m"]["aci_95"]
    p_h3_90 = task_b["BW_MULTIASSET_PRISM"]["h3m"]["aci_90"]
    p_h3_95 = task_b["BW_MULTIASSET_PRISM"]["h3m"]["aci_95"]
    c_h1_90 = task_b["Classic_60_40"]["h1m"]["aci_90"]
    c_h1_95 = task_b["Classic_60_40"]["h1m"]["aci_95"]

    box_txt = (
        f"PRISM h=1m ACI: 90%={p_h1_90['coverage_pct']:.2f}% (W={p_h1_90['winkler_pp']:.2f}), "
        f"95%={p_h1_95['coverage_pct']:.2f}% (W={p_h1_95['winkler_pp']:.2f})\n"
        f"PRISM h=3m ACI: 90%={p_h3_90['coverage_pct']:.2f}% (W={p_h3_90['winkler_pp']:.2f}), "
        f"95%={p_h3_95['coverage_pct']:.2f}% (W={p_h3_95['winkler_pp']:.2f})\n"
        f"60/40 h=1m ACI: 90%={c_h1_90['coverage_pct']:.2f}% (W={c_h1_90['winkler_pp']:.2f}), "
        f"95%={c_h1_95['coverage_pct']:.2f}% (W={c_h1_95['winkler_pp']:.2f})"
    )
    y_abs = max(float(np.max(np.abs(aci_hi95))), float(np.max(np.abs(aci_lo95))), float(np.max(np.abs(yt))), 6.0)
    ax.set_ylim(-y_abs * 1.48, y_abs * 1.38)
    ax.text(
        0.02,
        0.03,
        box_txt,
        transform=ax.transAxes,
        fontsize=7.6,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.95),
    )

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl)
    ax.set_ylabel("Monthly Net Excess Return (pp)")
    ax.set_title("D. Task B: Multiplicative ACI Downside-Risk Corridors (BW-MULTIASSET-PRISM)")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.94, edgecolor="#CBD5E1")

    fig.suptitle(
        "BW-MULTIASSET-PRISM: Regime-Adaptive Institutional Endowment Allocation & Conformal Tail-Risk Benchmark (2005-2025)\n"
        "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd) | 19 Official FRED & Institutional Fund Files | Zero-Leakage Audit = 0.000000e+00",
        fontsize=12.4,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out_path = RESULTS_DIR / "bw_multiasset_prism_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[BW-MULTIASSET-PRISM] Saved 300-DPI dashboard -> {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
