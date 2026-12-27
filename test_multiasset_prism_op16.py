"""
BW-MULTIASSET-PRISM: OP-16 6-Gate Verification Suite.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import copy
import hashlib
import json
import pathlib
import re

import numpy as np
import pytest

from multiasset_data import ASSETS, OOS_START, SAMPLE_END, SAMPLE_START, load_multiasset_panels
from multiasset_metrics import compute_endowment_series
from multiasset_prism_engine import ENDOWMENT_MODELS, run_task_a_endowment_backtest, run_task_b_tail_corridors

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_data_provenance_and_sha256_manifest() -> None:
    manifest_path = DATA_DIR / "manifest_sha256.json"
    assert manifest_path.exists(), "manifest_sha256.json missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) == 19, f"Expected 19 hashed files, found {len(manifest)}"

    for fname, expected_sha in manifest.items():
        fp = DATA_DIR / fname
        assert fp.exists(), f"Missing official file: {fname}"
        assert _sha256(fp) == expected_sha, f"SHA-256 mismatch on {fname}"

    panels = load_multiasset_panels()
    assert len(panels["m_dates"]) == 304, f"Expected 304 months ({SAMPLE_START}..{SAMPLE_END})"
    assert panels["m_dates"][0] == SAMPLE_START and panels["m_dates"][-1] == SAMPLE_END
    assert panels["excess_ret"].shape == (304, len(ASSETS))
    assert np.all(np.isfinite(panels["excess_ret"]))
    assert np.all(np.isfinite(panels["daily_rv"]))
    for k in ["t10y2y", "baa10", "vix", "nfci", "dgs10", "dgs2", "tb3", "cpi_yoy", "unrate", "indpro_yoy"]:
        assert np.all(np.isfinite(panels[k])), f"Non-finite values in macro series {k}"


@pytest.fixture(scope="module")
def clean_run() -> dict:
    panels = load_multiasset_panels()
    oos_t0 = panels["m_dates"].index(OOS_START)
    base_a = run_task_a_endowment_backtest(panels, run_ml=True)
    m_ex = base_a["m_oos_excess_ret"]
    p10, _ = compute_endowment_series(base_a["weights"]["BW_MULTIASSET_PRISM"], m_ex, tc_bps=10.0)
    b60, _ = compute_endowment_series(base_a["weights"]["Classic_60_40"], m_ex, tc_bps=10.0)
    base_b = run_task_b_tail_corridors(p10, b60, panels["excess_ret"], oos_t0)
    return {"panels": panels, "oos_t0": oos_t0, "base_a": base_a, "base_b": base_b}


def test_2_strict_long_only_and_hostile_corruption_invariance_2018(clean_run: dict) -> None:
    panels = clean_run["panels"]
    oos_t0 = clean_run["oos_t0"]
    base_a = clean_run["base_a"]
    base_b = clean_run["base_b"]
    m_dates = panels["m_dates"]
    cutoff = "2018-01"
    c_idx = m_dates.index(cutoff)
    pre_oos = base_a["m_oos_dates"].index(cutoff)

    # Strict long-only institutional endowment constraint across all 9 models
    for m in ENDOWMENT_MODELS:
        w = base_a["weights"][m]
        assert np.all(np.isfinite(w)), f"Non-finite weights in {m}"
        assert float(np.min(w)) >= -1e-12, f"Short-sale violation in {m}: min={np.min(w)}"
        assert float(np.max(np.sum(w, axis=1))) <= 1.0 + 1e-9, f"Leverage violation in {m}: max_sum={np.max(np.sum(w, axis=1))}"

    corrupted = copy.deepcopy(panels)
    rng = np.random.default_rng(20261228)
    corrupted["excess_ret"][c_idx:] = rng.uniform(-0.75, 1.80, size=corrupted["excess_ret"][c_idx:].shape)
    corrupted["daily_rv"][c_idx:] = rng.uniform(0.60, 4.00, size=corrupted["daily_rv"][c_idx:].shape)
    for k in ["t10y2y", "baa10", "vix", "nfci", "dgs10", "dgs2", "tb3", "cpi_yoy", "unrate", "indpro_yoy"]:
        corrupted[k][c_idx:] += 33.0

    ca = run_task_a_endowment_backtest(corrupted, run_ml=True)
    m_ex_c = ca["m_oos_excess_ret"]
    p10_c, _ = compute_endowment_series(ca["weights"]["BW_MULTIASSET_PRISM"], m_ex_c, tc_bps=10.0)
    b60_c, _ = compute_endowment_series(ca["weights"]["Classic_60_40"], m_ex_c, tc_bps=10.0)
    cb = run_task_b_tail_corridors(p10_c, b60_c, corrupted["excess_ret"], oos_t0)

    for m in ENDOWMENT_MODELS:
        drift = float(np.max(np.abs(base_a["weights"][m][:pre_oos] - ca["weights"][m][:pre_oos])))
        assert drift == 0.0, f"Hostile >=2018-01 leakage in Task A {m}: drift={drift:.6e}"

    for pname in ["BW_MULTIASSET_PRISM", "Classic_60_40"]:
        for hk in ["h1m", "h3m"]:
            for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95", "gar_lo90", "gau_lo90"]:
                drift = float(np.max(np.abs(base_b[pname][hk][bk][:pre_oos] - cb[pname][hk][bk][:pre_oos])))
                assert drift == 0.0, f"Hostile >=2018-01 leakage in Task B {pname} {hk} {bk}: drift={drift:.6e}"


def test_3_saved_artifacts_and_exact_replay(clean_run: dict) -> None:
    sum_path = RESULTS_DIR / "bw_multiasset_prism_summary.json"
    npz_path = RESULTS_DIR / "multiasset_oos.npz"
    png_path = RESULTS_DIR / "bw_multiasset_prism_dashboard.png"
    assert sum_path.exists() and npz_path.exists() and png_path.exists()
    assert png_path.stat().st_size > 100_000, "Dashboard PNG unexpectedly small"

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    assert summary["data_files_hashed"] == 19
    assert summary["n_oos_months"] == 252
    assert summary["hostile_audit_2015"]["pass"] is True
    assert summary["hostile_audit_2015"]["max_total_drift"] == 0.0

    npz = np.load(npz_path, allow_pickle=False)
    res_a = clean_run["base_a"]
    res_b = clean_run["base_b"]

    for m in ENDOWMENT_MODELS:
        d = float(np.max(np.abs(res_a["weights"][m] - npz[f"W_{m}"])))
        assert d < 1e-6, f"Replay drift on Task A {m}: {d:.6e}"

    for pname, tag in [("BW_MULTIASSET_PRISM", "prism"), ("Classic_60_40", "c6040")]:
        for hk in ["h1m", "h3m"]:
            for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95"]:
                d = float(np.max(np.abs(res_b[pname][hk][bk] - npz[f"{tag}_{hk}_{bk}"])))
                assert d < 1e-6, f"Replay drift on Task B {pname} {hk} {bk}: {d:.6e}"


def test_4_task_a_endowment_risk_and_baselines() -> None:
    summary = json.loads((RESULTS_DIR / "bw_multiasset_prism_summary.json").read_text(encoding="utf-8"))
    ta = summary["task_a_endowment_results"]
    assert set(ta.keys()) == set(ENDOWMENT_MODELS)

    prism = ta["BW_MULTIASSET_PRISM"]
    c6040 = ta["Classic_60_40"]
    assert prism["mean_gross_lev"] > 0.50, "PRISM should remain meaningfully invested, not trivially in cash"
    assert prism["max_gross_lev"] <= 1.0 + 1e-9
    assert prism["min_weight"] >= -1e-12
    assert prism["net_sharpe_10bp"] > c6040["net_sharpe_10bp"]
    assert prism["net_sharpe_25bp"] > c6040["net_sharpe_25bp"]
    assert prism["sortino_10bp"] > c6040["sortino_10bp"]
    assert prism["calmar_10bp"] > c6040["calmar_10bp"]
    assert prism["max_dd_10bp_pct"] > c6040["max_dd_10bp_pct"]
    assert prism["cvar95_monthly_pct"] > c6040["cvar95_monthly_pct"]


def test_5_task_b_conformal_corridor_calibration() -> None:
    summary = json.loads((RESULTS_DIR / "bw_multiasset_prism_summary.json").read_text(encoding="utf-8"))
    tb = summary["task_b_tail_corridors"]
    for pname in ["BW_MULTIASSET_PRISM", "Classic_60_40"]:
        for hk in ["h1m", "h3m"]:
            for k in ["aci_90", "garch_90", "gauss_90", "aci_95", "garch_95", "gauss_95"]:
                m = tb[pname][hk][k]
                assert 50.0 <= m["coverage_pct"] <= 100.0
                assert m["winkler_pp"] > 0.0 and np.isfinite(m["winkler_pp"])
                assert 0.0 <= m["lower_tail_breach_pct"] <= 50.0

        # Tight h=1m Multiplicative ACI calibration on both institutional portfolios
        assert tb[pname]["h1m"]["aci_90"]["coverage_err_pp"] <= 2.5
        assert tb[pname]["h1m"]["aci_95"]["coverage_err_pp"] <= 2.5


def test_6_public_cleanroom_hygiene_and_ast() -> None:
    cred_prefixes = ["sk" + "-proj-", "sk" + "-ant-", "AI" + "za", "gh" + "p_", "gh" + "o_"]
    local_path_pat = re.compile(r"([A-Za-z]:\\Users\\|/Users/|/home/)")
    forbidden_imports = {"tabpfn"}

    for fp in sorted(ROOT.glob("*")):
        if fp.suffix not in {".py", ".md"}:
            continue
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {fp.name}"
        assert "\u2013" not in txt, f"En dash found in {fp.name}"
        for pref in cred_prefixes:
            assert pref not in txt, f"Credential-like prefix in {fp.name}"
        if fp.suffix == ".md":
            assert not local_path_pat.search(txt), f"Local filesystem path leaked in {fp.name}"
        if fp.suffix == ".py":
            tree = ast.parse(txt, filename=fp.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0].lower() not in forbidden_imports
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0].lower() not in forbidden_imports
