# BW-MULTIASSET-PRISM

**Regime-Adaptive Hierarchical Risk Parity and Conformal Downside-Risk Corridors for Institutional Endowments and Pensions (2005-2025)**

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, [bespokeworks.ai](https://bespokeworks.ai))  
**Preprint:** BespokeWorks AI Technical Preprint `#118` (`BW_MULTIASSET_PRISM_PREPRINT.pdf`, CC-BY-4.0)  
**Code License:** MIT

## Overview

`BW-MULTIASSET-PRISM` is a strictly chronological, zero-leakage dual-task institutional multi-asset allocation and conformal downside-risk benchmark spanning 25 continuous years (`2000-09..2025-12`, `304` monthly observations; **`252` expanding-window OOS months `2005-01..2025-12`**) across **19 SHA-256-pinned official datasets** (`8` canonical institutional asset classes `VFINX, VGTSX, VEIEX, VUSTX, VFITX, VWEHX, VGSIX, GC=F` excess over `VFISX` short-Treasury cash + `10` official FRED macro-regime indicators with strict 1-month publication lags on `CPIAUCSL, UNRATE, INDPRO`).

### Key Verified Out-of-Sample Results (2005-2025, 252 OOS Months)

- **Task A (Strict Long-Only Mandate `w_i >= 0, sum w_i <= 1.0`, 9 Models, 10 & 25 bps Drifted-Weight TC):**
  - **`BW_MULTIASSET_PRISM` ranks `#1 of 9`** on **Net Sharpe @ 10 bps (`+0.869`)**, **Net Sharpe @ 25 bps (`+0.841`)**, **Sortino (`+1.47`)**, **Calmar (`0.59`)**, **Lowest Max Drawdown (`-5.34%`)**, and **Tightest Monthly CVaR-95 (`-2.01%`)** at `83.0%` mean gross deployment and `67%/yr` turnover.
  - Beats `Classic 60/40` (`SR10 +0.652`, `MaxDD -36.90%` [`6.91x` tighter], `Calmar 0.16`, `CVaR-95 -5.92%`) across all three 21st-century stress regimes: **`2008 GFC -0.78%`** (vs `-35.97%`), **`2020 COVID -1.41%`** (vs `-5.67%`), and **`2022 Dual Stock-Bond Crash -4.32%`** (vs `-10.20%` 60/40 and `-14.20%` Static Risk Parity).
- **Task B (Conformal `90%/95%` Monthly `h=1m` & Quarterly `h=3m` Downside-Risk Corridors):**
  - Multiplicative ACI achieves **`7/8` `#1` (or tied `#1`) coverage calibration** (all `8/8` within `0.08-0.71 pp` of nominal on both `BW-MULTIASSET-PRISM` and `Classic 60/40`), strictly lowers left-tail breach rates vs GARCH-EWMA on **all `8/8` cells**, and sweeps `4/4` Winkler scores vs Static Expanding Gaussian on PRISM.
- **Zero-Leakage Verification:** Dual-cutoff hostile future-corruption invariance (`>= 2015-01` and `>= 2018-01`) verified exact `0.000000e+00` drift; `pytest -v test_multiasset_prism_op16.py` passes `6/6` (`0` warnings).

![BW-MULTIASSET-PRISM Dashboard](results/bw_multiasset_prism_dashboard.png)

## Quick Reproduction

```bash
pip install numpy pandas scipy scikit-learn lightgbm catboost yfinance matplotlib pytest
python multiasset_data.py
python run_multiasset_prism.py
python generate_multiasset_plots.py
pytest -v test_multiasset_prism_op16.py
```
