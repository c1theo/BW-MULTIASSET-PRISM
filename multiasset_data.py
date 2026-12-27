"""
BW-MULTIASSET-PRISM: Official 25-Year Institutional Endowment & UK Pension Multi-Asset Corpus.

Downloads and SHA-256 pins 19 official unrestricted datasets (2000-09..2025-12, 304 continuous months;
252 expanding-window OOS months 2005-01..2025-12), enforcing strict publication lags and zero NaNs.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import time
from typing import Dict

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

SAMPLE_START = "2000-09"
SAMPLE_END = "2025-12"
OOS_START = "2005-01"

# 8 Canonical Institutional Endowment / Pension Asset Classes + VFISX Short-Treasury Cash
ASSETS = [
    "US_Eq",
    "Intl_Eq",
    "EM_Eq",
    "Long_UST",
    "Interm_UST",
    "HY_Credit",
    "REIT_Prop",
    "Gold_Comex",
]
ASSET_TICKERS = {
    "US_Eq": "VFINX",
    "Intl_Eq": "VGTSX",
    "EM_Eq": "VEIEX",
    "Long_UST": "VUSTX",
    "Interm_UST": "VFITX",
    "HY_Credit": "VWEHX",
    "REIT_Prop": "VGSIX",
    "Gold_Comex": "GC=F",
}
CASH_TICKER = "VFISX"

# 10 Official FRED Macro-Regime & Stress Indicators
FRED_SERIES = [
    "T10Y2Y",
    "BAA10Y",
    "VIXCLS",
    "NFCI",
    "DGS10",
    "DGS2",
    "TB3MS",
    "CPIAUCSL",
    "UNRATE",
    "INDPRO",
]


def _safe_fname(ticker: str) -> str:
    return f"YF_{ticker.replace('=', '_').replace('.', '_')}.csv"


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_fred_csv(series_id: str, out_path: pathlib.Path) -> None:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    last_err = ""
    for attempt in range(4):
        res = subprocess.run(
            ["curl.exe", "-fsSL", "--max-time", "30", "-o", str(out_path), url],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 200:
            return
        last_err = res.stderr.strip()
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"FRED download failed for {series_id}: {last_err}")


def _download_yf_csv(ticker: str, out_path: pathlib.Path) -> None:
    df = yf.download(ticker, start="1998-01-01", end="2026-01-10", auto_adjust=True, progress=False)
    if df is None or len(df) < 5500:
        raise RuntimeError(f"Yahoo Finance download failed or truncated for {ticker}: n={0 if df is None else len(df)}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    out = pd.DataFrame({
        "Date": df.index.strftime("%Y-%m-%d"),
        "Close": pd.to_numeric(df["Close"], errors="coerce").to_numpy(),
    }).dropna()
    out.to_csv(out_path, index=False)


def download_all_data(force: bool = False) -> Dict[str, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, str] = {}

    for sid in FRED_SERIES:
        fp = DATA_DIR / f"{sid}.csv"
        if force or not fp.exists() or fp.stat().st_size < 200:
            _download_fred_csv(sid, fp)
        manifest[fp.name] = _sha256(fp)

    for tk in list(ASSET_TICKERS.values()) + [CASH_TICKER]:
        fp = DATA_DIR / _safe_fname(tk)
        if force or not fp.exists() or fp.stat().st_size < 1000:
            _download_yf_csv(tk, fp)
        manifest[fp.name] = _sha256(fp)

    (DATA_DIR / "manifest_sha256.json").write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n", encoding="utf-8")
    return manifest


def _read_fred_monthly(series_id: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / f"{series_id}.csv")
    c0, c1 = df.columns[0], df.columns[1]
    dt = pd.to_datetime(df[c0], errors="coerce")
    val = pd.to_numeric(df[c1], errors="coerce")
    s = pd.Series(val.to_numpy(), index=dt).dropna()
    s.index = s.index.to_period("M")
    return s.groupby(level=0).last()


def _read_yf_monthly_ret_and_rv(ticker: str) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(DATA_DIR / _safe_fname(ticker))
    dt = pd.to_datetime(df["Date"])
    px = pd.Series(pd.to_numeric(df["Close"], errors="coerce").to_numpy(), index=dt).dropna()
    dret = px.pct_change().dropna()
    m_px = px.resample("ME").last()
    m_px.index = m_px.index.to_period("M")
    m_ret = m_px.pct_change().dropna()
    rv_d = dret.rolling(21, min_periods=15).std(ddof=1) * np.sqrt(252.0)
    m_rv = rv_d.resample("ME").last()
    m_rv.index = m_rv.index.to_period("M")
    return m_ret, m_rv


def load_multiasset_panels() -> Dict[str, object]:
    """Load and align all 19 official files into strictly chronological 2000-09..2025-12 panels (T=304)."""
    idx_m = pd.period_range(SAMPLE_START, SAMPLE_END, freq="M")
    m_dates = [str(p) for p in idx_m]
    T = len(idx_m)

    cash_ret, _ = _read_yf_monthly_ret_and_rv(CASH_TICKER)
    cash_arr = cash_ret.reindex(idx_m).to_numpy(dtype=np.float64)

    N = len(ASSETS)
    excess_ret = np.zeros((T, N), dtype=np.float64)
    total_ret = np.zeros((T, N), dtype=np.float64)
    daily_rv = np.zeros((T, N), dtype=np.float64)
    oos_i0 = m_dates.index(OOS_START)
    diags: Dict[str, Dict[str, float]] = {}

    for j, aname in enumerate(ASSETS):
        tk = ASSET_TICKERS[aname]
        r_m, rv_m = _read_yf_monthly_ret_and_rv(tk)
        tot = r_m.reindex(idx_m).to_numpy(dtype=np.float64)
        ex = tot - cash_arr
        rv = rv_m.reindex(idx_m).ffill().bfill().to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(ex)):
            raise ValueError(f"Non-finite excess return in {aname} ({tk})")
        total_ret[:, j] = tot
        excess_ret[:, j] = ex
        daily_rv[:, j] = np.clip(rv, 0.015, 1.50)

        ex_oos = ex[oos_i0:]
        ann_r = 12.0 * float(np.mean(ex_oos))
        ann_v = np.sqrt(12.0) * float(np.std(ex_oos, ddof=1))
        ac1 = float(np.corrcoef(ex_oos[1:], ex_oos[:-1])[0, 1])
        diags[aname] = {
            "ticker": tk,
            "oos_ann_ret_pct": round(100.0 * ann_r, 2),
            "oos_ann_vol_pct": round(100.0 * ann_v, 2),
            "oos_sharpe": round(ann_r / max(ann_v, 1e-12), 3),
            "oos_lag1_ac": round(ac1, 4),
        }

    # Market-observed FRED stress & rates
    t10y2y = _read_fred_monthly("T10Y2Y").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    baa10 = _read_fred_monthly("BAA10Y").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    vix = _read_fred_monthly("VIXCLS").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    nfci = _read_fred_monthly("NFCI").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    dgs10 = _read_fred_monthly("DGS10").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    dgs2 = _read_fred_monthly("DGS2").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    tb3 = _read_fred_monthly("TB3MS").reindex(idx_m).ffill().to_numpy(dtype=np.float64)

    # Monthly macro series (strictly lagged 1 additional month inside engine!)
    cpi_raw = _read_fred_monthly("CPIAUCSL")
    cpi_yoy = (100.0 * (cpi_raw / cpi_raw.shift(12) - 1.0)).reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    unrate = _read_fred_monthly("UNRATE").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    indpro_raw = _read_fred_monthly("INDPRO")
    indpro_yoy = (100.0 * (indpro_raw / indpro_raw.shift(12) - 1.0)).reindex(idx_m).ffill().to_numpy(dtype=np.float64)

    return {
        "m_dates": m_dates,
        "cash_ret": cash_arr,
        "total_ret": total_ret,
        "excess_ret": excess_ret,
        "daily_rv": daily_rv,
        "asset_diagnostics": diags,
        "t10y2y": t10y2y,
        "baa10": baa10,
        "vix": vix,
        "nfci": nfci,
        "dgs10": dgs10,
        "dgs2": dgs2,
        "tb3": tb3,
        "cpi_yoy": cpi_yoy,
        "unrate": unrate,
        "indpro_yoy": indpro_yoy,
    }


if __name__ == "__main__":
    m = download_all_data(force=False)
    print(f"[BW-MULTIASSET-PRISM] Pinned {len(m)} official files")
    panels = load_multiasset_panels()
    print(f"Multi-Asset Panel: {SAMPLE_START}..{SAMPLE_END} (T={len(panels['m_dates'])}, OOS={OOS_START})")
    for an, d in panels["asset_diagnostics"].items():
        print(f"  {an:11s} ({d['ticker']:5s}): AnnRet={d['oos_ann_ret_pct']:+6.2f}% | Vol={d['oos_ann_vol_pct']:5.2f}% | SR={d['oos_sharpe']:+6.3f} | ac1={d['oos_lag1_ac']:+7.4f}")
