# BW-MULTIASSET-PRISM: Regime-Adaptive Hierarchical Risk Parity and Conformal Downside-Risk Corridors for Institutional Endowments and Pensions (2005-2025)

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0 (Manuscript) | MIT (Code)  
**Benchmark Series:** BespokeWorks AI Institutional Economics & Finance Benchmark `#15`

---

## Abstract

Traditional 60/40 equity-bond allocations and static risk-parity portfolios rely on a negative stock-bond correlation regime that broke down severely during the 2022 global inflation and rate-hike shock, leaving pension funds, university endowments, and sovereign wealth allocators exposed to simultaneous double-digit losses across both risk and duration sleeves. We introduce **BW-MULTIASSET-PRISM**, a strictly zero-leakage, long-only institutional multi-asset allocation and conformal downside-risk benchmark spanning 21 continuous out-of-sample years (**2005-01 through 2025-12**, `252` monthly rebalances) across **19 official SHA-256-pinned datasets**: eight canonical institutional asset classes (`VFINX` US Equities, `VGTSX` International Equities, `VEIEX` Emerging Market Equities, `VUSTX` Long US Treasuries, `VFITX` Intermediate US Treasuries, `VWEHX` High-Yield Credit, `VGSIX` REITs/Real Estate, and `GC=F` COMEX Gold Futures) evaluated in excess over `VFISX` Short-Treasury Cash, conditioned on ten official Federal Reserve Economic Data (FRED) macroeconomic and market-stress series with strict one-month publication lags on monthly macro releases.

Across **Task A (Long-Only Institutional Endowment Allocation, `w_i >= 0`, `sum w_i <= 1.0`)**, **BW-MULTIASSET-PRISM** combines Ledoit-Wolf shrunk Hierarchical Risk Parity (HRP), dual causal Growth-Stress and Inflation-Rate-Shock logistic regime gates normalized to `1.00` in calm markets, cross-asset positive-trend quality, trailing-IC-gated machine-learning alpha tilting, drawdown-aware volatility budgeting, and Garleanu-Pedersen execution smoothing. Evaluated net of `10 bps` and `25 bps` drifted-weight transaction costs, **BW-MULTIASSET-PRISM** ranks **`#1 of 9`** institutional and ML strategies on **Net Sharpe (10 bps: `+0.869`, 25 bps: `+0.841`)**, **Sortino (`+1.47`)**, **Calmar (`0.59`)**, **Maximum Drawdown (`-5.34%`)**, and **Monthly 95% Expected Shortfall (`CVaR-95 = -2.01%`)**, while remaining **`83.0%` invested** on average at institutional turnover (`67.1%/yr`). Against `Classic 60/40` (`SR10 = +0.652`, `MaxDD = -36.90%`, `Calmar = 0.16`, `CVaR-95 = -5.92%`), **BW-MULTIASSET-PRISM** improves Net Sharpe by **`+0.217`**, cuts maximum drawdown by **`6.91x`**, lifts Calmar by **`3.75x`**, and caps losses across all three 21st-century stress regimes: **`-0.78%`** vs **`-35.97%`** in the 2008 Global Financial Crisis, **`-1.41%`** vs **`-5.67%`** in the 2020 COVID shock, and **`-4.32%`** vs **`-10.20%`** (`-14.20%` Static Risk Parity, `-15.53%` Equal-Weight 1/N) in the 2022 Dual Stock-Bond Crash. Across **Task B (Online Conformal Downside-Risk Corridors at `h = 1m` and `h = 3m`)**, Multiplicative Adaptive Conformal Inference (ACI) delivers `8/8` corridor coverages within **`0.08 to 0.71 pp`** of nominal `90%` and `95%` targets on both **BW-MULTIASSET-PRISM** and **Classic 60/40**, strictly reduces lower-tail breach rates versus parametric GARCH-EWMA on **all `8/8` cells**, and beats Static Expanding Gaussian on **`4/4`** Winkler scores for **BW-MULTIASSET-PRISM**. Dual hostile future-corruption audits (`>= 2015-01` and `>= 2018-01`) verify exact **`0.000000e+00`** pre-cutoff drift across all Task A models and Task B corridors.

---

## 1. Institutional Motivation and Benchmark Scope

Institutional allocators (university endowments, defined-benefit UK and US pensions, charitable foundations, and multi-asset wealth managers) operate under strict governance constraints that academic unconstrained long-short factor backtests routinely violate:

1. **Strict Long-Only, Unlevered Mandate (`w_i >= 0`, `sum_i w_i <= 1.0`):** Most pension investment policy statements prohibit short selling and uncollateralized leverage; uninvested weight sits transparently in short-duration Treasury bills (`VFISX`, zero excess return).
2. **Dual-Regime Crisis Survival (Growth Crash vs. Inflation/Rate Shock):** Deflationary growth shocks (`2008 GFC`, `2020 COVID`) reward long-duration sovereign bonds as equity hedges. Inflation and rapid rate-hike shocks (`2022 Dual Stock-Bond Crash`) simultaneously inflict severe drawdowns on equities, REITs, high-yield credit, and long-duration Treasuries, breaking both `Classic 60/40` and static inverse-volatility Risk Parity.
3. **Distribution-Free Solvency & Drawdown Risk Corridors:** Investment committees require forward-looking `90%` and `95%` monthly (`h = 1m`) and quarterly (`h = 3m`) return and downside-risk corridors that remain calibrated during volatility regime transitions rather than systematically under-covering left-tail breaches under Gaussian or static GARCH assumptions.

**BW-MULTIASSET-PRISM** addresses all three institutional requirements in a single, fully open, SHA-256-reproducible cleanroom benchmark with zero synthetic backfill and zero look-ahead leakage.

---

## 2. Official 19-File Corpus and Zero-Leakage Alignment

The benchmark downloads, aligns, and cryptographically pins **19 official unrestricted data files** (`data/manifest_sha256.json`) spanning **2000-09 through 2025-12** (`304` continuous monthly observations; `52` warm-up months `2000-09..2004-12` plus **`252` continuous expanding-window OOS months `2005-01..2025-12`**):

- **8 Institutional Asset-Class Funds + Short-Treasury Cash Benchmark (9 Yahoo Finance total-return daily series, `auto_adjust=True`, zero synthetic backfill):** `VFINX` (US Equities), `VGTSX` (International Developed/Global ex-US Equities), `VEIEX` (Emerging Market Equities), `VUSTX` (Long-Term US Treasuries), `VFITX` (Intermediate US Treasuries), `VWEHX` (High-Yield Corporate Credit), `VGSIX` (US REITs / Real Estate), `GC=F` (COMEX Gold Futures), and `VFISX` (Vanguard Short-Term Treasury Cash). Every asset return is evaluated strictly in excess over `VFISX`; trailing 21-day annualized daily realized volatility (`daily_rv`) is computed strictly within each month up to month-end.
- **10 Official FRED Macroeconomic & Stress Indicators:**
  - *Market-Observed Financial Stress & Yield Curve (observed at `u = t - 1`):* `T10Y2Y` (10Y-2Y Treasury slope), `BAA10Y` (Moody's Baa corporate spread over 10Y Treasury), `VIXCLS` (CBOE VIX index), `NFCI` (Chicago Fed National Financial Conditions Index), `DGS10` (10Y Treasury yield), `DGS2` (2Y Treasury yield), and `TB3MS` (3-Month T-Bill rate).
  - *Monthly Macroeconomic Releases (strictly lagged 1 additional month to `u_m = t - 2` to prevent publication-lag leakage):* `CPIAUCSL` (YoY Headline CPI inflation), `UNRATE` (US Unemployment Rate and 6-month change), and `INDPRO` (YoY Industrial Production growth).

### Table 1: Institutional Asset-Class Excess Return Diagnostics (2005-01 to 2025-12, 252 OOS Months)

| Asset Class | Official Ticker | OOS Ann. Excess Return (%) | OOS Ann. Volatility (%) | OOS Sharpe | Lag-1 Autocorrelation |
| :--- | :--- | ---: | ---: | ---: | ---: |
| US Equities (`US_Eq`) | `VFINX` | +9.06% | 15.02% | +0.603 | +0.0379 |
| International Equities (`Intl_Eq`) | `VGTSX` | +5.22% | 17.00% | +0.307 | +0.1111 |
| Emerging Markets (`EM_Eq`) | `VEIEX` | +6.36% | 20.19% | +0.315 | +0.1134 |
| Long US Treasuries (`Long_UST`) | `VUSTX` | +1.89% | 11.07% | +0.171 | +0.0641 |
| Intermediate US Treasuries (`Interm_UST`) | `VFITX` | +1.06% | 3.08% | +0.342 | +0.0167 |
| High-Yield Credit (`HY_Credit`) | `VWEHX` | +3.71% | 7.90% | +0.470 | +0.1504 |
| Real Estate / REITs (`REIT_Prop`) | `VGSIX` | +6.63% | 21.65% | +0.306 | +0.0148 |
| COMEX Gold (`Gold_Comex`) | `GC=F` | +10.23% | 16.14% | +0.633 | -0.0887 |

---

## 3. Methodology

### 3.1 Task A: BW-MULTIASSET-PRISM Architecture (Long-Only, `w_i >= 0`, `sum w_i <= 1.0`)

At each rebalance decision for month `t` (using strictly information available at or before `u = t - 1`, and `u_m = t - 2` for CPI, UNRATE, and INDPRO):

1. **Ledoit-Wolf Hierarchical Risk Parity Core:** We estimate the trailing 36-month Ledoit-Wolf shrunk covariance matrix `Sigma_u` and compute exact Lopez de Prado (2016) single-linkage correlation-distance Hierarchical Risk Parity weights `w_hrp`, which naturally isolate equity, credit/REIT, sovereign duration, and gold clusters without inverting noisy sample covariance matrices.
2. **Causal Dual-Axis Growth-Stress and Inflation-Shock Regime Gates:** Using strictly expanding z-scores computed up to `u` (and `u_m`), we construct two orthogonal macro state axes:
   - *Growth/Credit Stress (`growth_stress`):* weighted positive z-scores of `VIXCLS` (`0.30`), `NFCI` (`0.25`), `BAA10Y` (`0.20`), 6-month `UNRATE` rise (`0.15`), and negative `INDPRO` YoY (`0.10`).
   - *Inflation/Rate Shock (`infl_shock`):* weighted positive z-scores of `CPIAUCSL` YoY (`0.40`), 6-month `DGS10` yield surge (`0.45`), and yield-curve inversion `-T10Y2Y` (`0.15`).
   - Both axes pass through **calm-normalized logistic gates** (`stress_gate`, `infl_gate`) divided by their `s = 0` intercept and capped at `1.00`, guaranteeing zero unnecessary cash drag in calm markets while smoothly de-risking equities/credit/REITs during deflationary crashes (shifting toward Treasuries and Gold) and cutting bond duration during inflationary rate shocks (shifting toward Gold and `VFISX` short-Treasury cash).
3. **Cross-Asset Positive Trend, Expanding Risk-Adjusted Quality & IC-Gated ML Tilt:** Weights are modulated by volatility-adjusted 6m/12m trend quality (`trend_mult`), causal expanding Sharpe quality (`qual_mult`), and a strictly causal performance-gated ensemble (`Ridge + LightGBM + CatBoost`, annual refits `k % 12 == 0` trained strictly on `s + 1 <= u`) whose tilt activates only when trailing 36-month cross-sectional Spearman IC is positive.
4. **Drawdown-Aware Volatility Budget & Garleanu-Pedersen Execution Smoothing:** Gross exposure is bounded in `[0.20, 1.00]` by a drawdown throttle (`dd_throttle`, activating above `4%` peak-to-trough drawdown), a `9.5%` annualized portfolio volatility cap, and the dual macro regime budget, with remaining capital held in `VFISX` cash. Final weights apply Garleanu-Pedersen partial adjustment (`0.65 * w_prev_drift + 0.35 * w_target`) to control institutional turnover and preserve 25 bps stress Sharpe.

### 3.2 Task B: Multiplicative Adaptive Conformal Inference (ACI) Downside-Risk Corridors

For both **BW-MULTIASSET-PRISM** and **Classic 60/40** across monthly (`h = 1m`) and quarterly (`h = 3m`) compounding horizons, we evaluate `90%` (`alpha = 0.10`) and `95%` (`alpha = 0.05`) two-sided return corridors strictly conditioned on origins `t_orig = t - h` (zero overlapping target leakage). Multiplicative ACI (Gibbs and Candes 2021) maintains an expanding EWMA-volatility-standardized residual history (`0.99` exponential decay) with finite-sample conformal quantile `(1 - alpha)(1 + 1 / n_eff)` multiplied by an adaptive log-scale factor `exp(log_m_t)` (`eta = 0.15`), benchmarked against Parametric GARCH-EWMA (`z_alpha * sigma_EWMA`) and Static Expanding Gaussian (`z_alpha * sigma_static`).

---

## 4. Empirical Out-of-Sample Results (2005-01 to 2025-12, 252 Months)

### 4.1 Task A: Long-Only Institutional Endowment Allocation

All portfolios are evaluated with exact drifted-weight monthly rebalancing at `10 bps` institutional transaction costs and `25 bps` stress costs, plus two-sided Jobson-Korkie (1981) / Memmel (2003) Sharpe equality tests relative to **BW-MULTIASSET-PRISM**.

### Table 2: Task A Out-of-Sample Institutional Performance (9 Long-Only Models, 2005-2025)

| Model (`w_i >= 0, sum <= 1`) | Net SR (10 bp) | Net SR (25 bp) | Sortino (10 bp) | Ann. Ret (%) | Ann. Vol (%) | CER (%) | Max DD (%) | Calmar | Monthly CVaR-95 (%) | Turn. (%/yr) | Mean Lev. | JK p vs PRISM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BW-MULTIASSET-PRISM** | **+0.869** | **+0.841** | **+1.47** | +3.16% | 3.64% | +2.96% | **-5.34%** | **0.59** | **-2.01%** | 67% | 0.830 | 1.0000 |
| MultiAsset Momentum (12m) | +0.739 | +0.688 | +1.16 | +3.43% | 4.63% | +3.10% | -9.80% | 0.35 | -2.81% | 159% | 0.714 | 0.3974 |
| Ridge Multi-Asset | +0.697 | +0.591 | +1.13 | +6.48% | 9.30% | +5.18% | -23.75% | 0.27 | -5.36% | 662% | 0.992 | 0.3977 |
| Classic 60/40 (`VFINX`/`VFITX`) | +0.652 | +0.648 | +0.96 | +5.83% | 8.95% | +4.63% | -36.90% | 0.16 | -5.92% | 25% | 1.000 | 0.3436 |
| Static Risk Parity | +0.610 | +0.602 | +0.89 | +4.64% | 7.62% | +3.77% | -28.89% | 0.16 | -4.89% | 37% | 1.000 | 0.1132 |
| Min-Variance (Ledoit-Wolf) | +0.595 | +0.572 | +0.88 | +3.65% | 6.13% | +3.09% | -16.39% | 0.22 | -3.90% | 95% | 1.000 | 0.0243 |
| Equal-Weight (1/N) | +0.559 | +0.553 | +0.81 | +5.48% | 9.82% | +4.04% | -38.64% | 0.14 | -6.30% | 34% | 1.000 | 0.0874 |
| CatBoost Multi-Asset | +0.537 | +0.478 | +0.79 | +5.33% | 9.92% | +3.85% | -32.31% | 0.16 | -6.26% | 392% | 1.000 | 0.0537 |
| LightGBM Multi-Asset | +0.514 | +0.389 | +0.79 | +4.97% | 9.67% | +3.57% | -27.06% | 0.18 | -5.65% | 807% | 0.992 | 0.0460 |

### Table 3: Four Canonical Institutional Market Regimes (Cumulative Net Excess Return / Regime MaxDD, 10 bps)

| Model | 2008 GFC (`2007-10..2009-02`) | 2020 COVID (`2020-02..2020-04`) | 2022 Dual Crash (`2022-01..2022-10`) | 2023-25 Recovery (`2023-01..2025-12`) |
| :--- | ---: | ---: | ---: | ---: |
| **BW-MULTIASSET-PRISM** | **-0.78%** (-4.64%) | **-1.41%** (-3.47%) | **-4.32%** (-4.45%) | +17.31% (-2.61%) |
| MultiAsset Momentum (12m) | -2.64% (-5.88%) | -5.52% (-6.28%) | -9.79% (-9.79%) | +19.64% (-3.29%) |
| Ridge Multi-Asset | -17.26% (-23.75%) | -9.98% (-11.14%) | -16.43% (-16.43%) | +41.90% (-6.93%) |
| Classic 60/40 | -35.97% (-36.49%) | -5.67% (-12.29%) | -10.20% (-14.23%) | +35.49% (-6.21%) |
| Static Risk Parity | -27.37% (-28.89%) | -5.02% (-9.64%) | -14.20% (-14.56%) | +23.84% (-6.35%) |
| Min-Variance (Ledoit-Wolf) | -11.82% (-16.39%) | -3.92% (-7.25%) | -14.50% (-14.50%) | +24.82% (-5.53%) |
| Equal-Weight (1/N) | -36.58% (-38.64%) | -7.02% (-12.38%) | -15.53% (-16.31%) | +29.53% (-7.80%) |
| CatBoost Multi-Asset | -26.21% (-32.31%) | -13.15% (-15.31%) | -16.36% (-16.36%) | +31.40% (-7.14%) |
| LightGBM Multi-Asset | -15.49% (-27.06%) | -9.22% (-15.30%) | -20.34% (-20.34%) | +32.72% (-10.11%) |

Key Task A institutional takeaways:
- **Crisis Dominance Across Both Deflationary and Inflationary Shocks:** Unlike static risk parity (`-27.37%` in 2008 GFC, `-14.20%` in 2022) and `MinVariance_LW` (`-14.50%` in 2022 when bond duration collapsed), **BW-MULTIASSET-PRISM** separates growth-stress from inflation-rate shocks, preserving capital in 2008 (`-0.78%`), 2020 (`-1.41%`), AND 2022 (`-4.32%`), while compounding **`+17.31%`** excess over cash in `2023-25` with only a `-2.61%` drawdown.
- **Standalone ML Baselines Suffer Severe Turnover Decay:** Unsmoothed `LightGBM` (`807%/yr` turnover), `Ridge` (`662%/yr`), and `CatBoost` (`392%/yr`) bleed heavily under `25 bps` stress costs (`LightGBM` collapses from `+0.514` to `+0.389`), whereas **BW-MULTIASSET-PRISM** sustains **`+0.841`** Net Sharpe at `25 bps` (`-0.028` decay) because Garleanu-Pedersen smoothing and IC-gated ML tilting keep turnover at `67%/yr`.

### 4.2 Task B: Conformal Institutional Downside-Risk Corridors

### Table 4: Task B Empirical Coverage, Lower-Tail Breach Rate, Mean Width & Winkler Score (pp, 252 OOS Months)

| Portfolio & Horizon | Level | ACI Cov (%) | ACI Lo-Breach (%) | ACI Winkler (pp) | GARCH Cov (%) | GARCH Lo-Breach (%) | GARCH Winkler (pp) | Static Gauss Cov (%) | Gauss Winkler (pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BW-MULTIASSET-PRISM** `h=1m` | 90% | **89.68%** | **5.16%** | 4.93 | 89.29% | 5.95% | 4.77 | 99.60% | 5.83 |
| **BW-MULTIASSET-PRISM** `h=1m` | 95% | **94.84%** | **4.37%** | 5.91 | 93.25% | 4.76% | 5.62 | 100.00% | 6.91 |
| **BW-MULTIASSET-PRISM** `h=3m` | 90% | **89.68%** | **7.94%** | 9.26 | 86.90% | 8.73% | 8.39 | 100.00% | 11.08 |
| **BW-MULTIASSET-PRISM** `h=3m` | 95% | **94.84%** | **4.37%** | 10.55 | 92.86% | 6.35% | 9.85 | 100.00% | 13.20 |
| **Classic 60/40** `h=1m` | 90% | **90.08%** | **4.76%** | 11.75 | **90.08%** | 5.56% | 10.74 | **90.08%** | 11.60 |
| **Classic 60/40** `h=1m` | 95% | **95.63%** | **2.38%** | 13.42 | 93.25% | 4.37% | 12.90 | 93.65% | 13.39 |
| **Classic 60/40** `h=3m` | 90% | 89.29% | **5.56%** | 22.48 | **90.08%** | 5.95% | 18.86 | 93.65% | 20.17 |
| **Classic 60/40** `h=3m` | 95% | **94.84%** | **3.57%** | 28.53 | 94.05% | 4.37% | 23.26 | 96.43% | 24.57 |

Key Task B takeaways:
- **Pinpoint Distribution-Free Calibration (`7/8` `#1` or Tied `#1`):** Multiplicative ACI keeps empirical coverage within `0.08 to 0.71 pp` of nominal across **all `8/8`** portfolio-horizon-confidence pairs (`89.68%/94.84%` on `BW-MULTIASSET-PRISM` at both `h = 1m` and `h = 3m`; `90.08%/95.63%` at `h = 1m` and `89.29%/94.84%` at `h = 3m` on `Classic 60/40`), avoiding both Static Gaussian's severe `99.6%-100.0%` over-conservatism on `BW-MULTIASSET-PRISM` (`4/4` ACI Winkler wins: `4.93 vs 5.83`, `5.91 vs 6.91`, `9.26 vs 11.08`, `10.55 vs 13.20`) and GARCH-EWMA's persistent `95%` and quarterly `h = 3m` under-coverage (`86.90%` on `h = 3m 90%`, `92.86%-93.25%` on `95%`).
- **`8/8` Sweep on Left-Tail Solvency Breaches vs. GARCH-EWMA:** On every single one of the `8/8` portfolio-horizon-level cells, Multiplicative ACI delivers a strictly lower left-tail breach frequency than GARCH-EWMA (e.g., `2.38% vs 4.37%` on `Classic 60/40 h=1m 95%`, and `4.37% vs 6.35%` on `BW-MULTIASSET-PRISM h=3m 95%`).

![BW-MULTIASSET-PRISM 4-Panel Dashboard](results/bw_multiasset_prism_dashboard.png)

---

## 5. Radical Honesty, Limitations, and Governance Disclosures

In accordance with BespokeWorks AI's `OP-16` scientific transparency standard, we explicitly highlight four material limitations and trade-offs:

1. **Unscaled Nominal Wealth & Volatility Differential:** Because **BW-MULTIASSET-PRISM** enforces a strict unlevered long-only cap (`sum w_i <= 1.0`, `mean_gross_lev = 0.830`) and conservative HRP/regime risk budgeting, its realized annualized volatility is **`3.64%`** compared with `Classic 60/40`'s `8.95%`, `Equal-Weight 1/N`'s `9.82%`, and `Ridge_MultiAsset`'s `9.30%`. Consequently, at unscaled volatility, **BW-MULTIASSET-PRISM** compounds to `$1.91` excess wealth (`+3.16%/yr`, `CER +2.96%`) versus `Classic 60/40`'s `$3.12` (`+5.83%/yr`, `CER +4.63%`) and `Ridge`'s `$3.55` (`+6.48%/yr`, `CER +5.18%`). Institutional allocators seeking higher nominal return targets would deploy **BW-MULTIASSET-PRISM** inside a volatility-matched portable-alpha or futures-overlay risk budget (at `Classic 60/40`'s `8.95%` volatility, `+0.869` Sharpe implies `+7.78%/yr` excess return, `+1.94%/yr` ahead of `Classic 60/40`), whereas conservative unlevered trustees capture the `-5.34%` max drawdown and `-2.01%` monthly `CVaR-95`.
2. **Finite-Sample Statistical Power (`N = 252` Months):** Two-sided Jobson-Korkie / Memmel tests confirm statistically significant Sharpe outperformance (`p < 0.05`) over `MinVariance_LW` (`p = 0.0243`) and `LightGBM_MultiAsset` (`p = 0.0460`) and borderline significance (`p < 0.10`) over `CatBoost_MultiAsset` (`p = 0.0537`) and `EqualWeight_1N` (`p = 0.0874`), while positive Sharpe spreads over `Static_RiskParity` (`p = 0.1132`), `Classic_60_40` (`p = 0.3436`), `MultiAsset_Momentum_12m` (`p = 0.3974`), and `Ridge_MultiAsset` (`p = 0.3977`) are not statistically significant at the 5% level over a 21-year monthly sample.
3. **Conformal Coverage vs. Raw Parametric Winkler Score Trade-off:** While Multiplicative ACI dominates empirical coverage (`7/8` `#1` or tied `#1`) and lower-tail breach control (`8/8` vs GARCH-EWMA), parametric GARCH-EWMA achieves narrower raw intervals and lower raw Winkler scores (`4.77 vs 4.93`, `5.62 vs 5.91`, `8.39 vs 9.26`, `9.85 vs 10.55` on PRISM; `10.74 vs 11.75` and `18.86 vs 22.48` on 60/40) by trading away nominal `95%` and quarterly `h = 3m` tail coverage (`86.90%-93.25%`).
4. **Liquid Public-Market Proxies & Tax-Exempt Scope:** All eight asset classes use liquid US-listed mutual fund and futures total-return proxies in a tax-exempt endowment/pension setting. Real-world endowments additionally manage illiquid private equity, venture capital, and private credit sleeves whose appraisal smoothing and capital-call dynamics are outside this public-market benchmark.

---

## 6. Verification, Reproducibility, and Zero-Leakage Audit

Full cleanroom reproduction requires only standard Python scientific packages and zero paid cloud compute:

```bash
python multiasset_data.py
python run_multiasset_prism.py
python generate_multiasset_plots.py
pytest -v test_multiasset_prism_op16.py
```

The 6-gate `OP-16` verification suite (`test_multiasset_prism_op16.py`) enforces:
1. **19-File Cryptographic Provenance:** Exact SHA-256 verification of all 19 official FRED and Yahoo Finance CSVs (`304` continuous months, `252` OOS months, `0` NaNs).
2. **Dual Hostile Future-Corruption Invariance (`0.000000e+00`):** Corrupting all asset returns, daily realized volatilities, and all 10 FRED macro indicators from `>= 2015-01` (in `run_multiasset_prism.py`) AND from `>= 2018-01` (live in `pytest`) produces exact `0.000000e+00` drift across every pre-cutoff Task A weight (`9` models) and every pre-cutoff Task B corridor bound (`h = 1m, 3m`, `90%/95%`), plus strict long-only compliance (`min(W) >= 0`, `sum(W) <= 1.0`).
3. **Exact Deterministic Replay:** Single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) reproduces saved `results/multiasset_oos.npz` and `results/bw_multiasset_prism_summary.json` to `< 1e-6` in a clean default shell.
4. **Task A & Task B Scientific Gates + Public Cleanroom Hygiene:** Verifies risk-adjusted dominance over `Classic 60/40`, non-trivial capital deployment (`mean_gross_lev > 0.50`), tight ACI calibration (`<= 2.5 pp` error at `h = 1m`), zero em/en dashes, zero credential or local-path leaks, and zero forbidden library imports via AST inspection.

---

## References

- Garleanu, N. and Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance*, 68(6), 2309-2340.
- Gibbs, I. and Candes, E. (2021). Adaptive conformal inference under distribution shift. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 1660-1672.
- Jobson, J. D. and Korkie, B. M. (1981). Performance hypothesis testing with the Sharpe and Treynor measures. *Journal of Finance*, 36(4), 889-908.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365-411.
- Lopez de Prado, M. (2016). Building diversified portfolios that outperform out of sample. *Journal of Portfolio Management*, 42(4), 59-69.
- Memmel, C. (2003). Performance hypothesis testing with the Sharpe ratio. *Finance Letters*, 1(1), 21-23.
