"""
loader.py
=========
Extract all data needed for the BL + FF6 optimizer from the
360HF_Evaluation_Dashboard_Apr2026.xlsx workbook.

Sheets consumed
---------------
GK Integration Summary  → positions, weights, alpha signals, GK scores
Factor Betas            → FF6 β per ticker, E[R] factor, factor premia
FF5 Factors             → monthly FF6 returns (Mkt-RF, SMB, HML, RMW, CMA, MOM, RF)
Brinson Attribution     → sector weights, benchmark returns (for attribution validation)
Optimizer               → constraints: IC, τ, AUM, benchmark return/vol
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
FACTOR_BETA_COLS = ["β_MKT", "β_SMB", "β_HML", "β_RMW", "β_CMA", "β_MOM"]


@dataclass
class PortfolioData:
    """All data extracted from the 360HF workbook, ready for the optimizer."""

    # ── Positions ───────────────────────────────────────────────────
    positions: pd.DataFrame          # ticker, weight, active_wt, upside, alpha, score, signal
    factor_betas: pd.DataFrame       # ticker × (β_MKT … β_MOM, E[R]_Factor, E[R]_Total)
    factor_premia: pd.Series         # factor → annualised premium (using Forecast column)
    rf: float                        # current risk-free rate (annualised)

    # ── Factor returns ───────────────────────────────────────────────
    factor_returns: pd.DataFrame     # monthly factor returns (index=date, cols=FACTORS + RF)
    factor_cov: pd.DataFrame         # annualised 6×6 factor covariance matrix

    # ── Benchmark / market info ──────────────────────────────────────
    benchmark_return: float          # FF5-implied benchmark expected return (annualised)
    benchmark_vol:    float          # annualised benchmark volatility

    # ── Optimizer settings (from Optimizer sheet) ───────────────────
    tau:        float = 0.20         # BL view confidence scalar
    ic:         float = 0.02         # Grinold-Kahn IC
    upside_wt:  float = 0.60         # weight on analyst upside in composite score
    score_wt:   float = 0.40         # weight on total score

    # ── Brinson validation data ──────────────────────────────────────
    brinson_sectors: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Optional annualized asset covariance estimated from credentialed market
    # data.  When present, FF6Model replaces only the covered submatrix and
    # keeps the factor-model fallback for Cash or unresolved identifiers.
    asset_cov: pd.DataFrame = field(default_factory=pd.DataFrame)


def load_workbook(path: str) -> PortfolioData:
    """
    Load and parse the 360HF dashboard workbook.

    Parameters
    ----------
    path : str  — full path to the .xlsx file

    Returns
    -------
    PortfolioData
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Workbook not found: {path}")

    logger.info("Loading 360HF workbook: %s", path.name)
    xl = pd.ExcelFile(path)

    # ── 1. GK Integration Summary → positions ────────────────────────
    positions = _load_positions(xl)

    # ── 2. Factor Betas → betas + premia + RF ────────────────────────
    factor_betas, factor_premia, rf = _load_factor_betas(xl)

    # ── 3. FF5 Factors → monthly FF6 returns + cov ───────────────────
    factor_returns, factor_cov = _load_factor_returns(xl)

    # ── 4. Optimizer sheet → settings ────────────────────────────────
    bench_ret, bench_vol, tau, ic, uw, sw = _load_optimizer_settings(xl)

    # ── 5. Brinson sectors ────────────────────────────────────────────
    brinson_df = _load_brinson_sectors(xl)

    logger.info(
        "Loaded: %d positions | %d months of FF6 data | τ=%.2f | IC=%.3f",
        len(positions), len(factor_returns), tau, ic
    )

    return PortfolioData(
        positions=positions,
        factor_betas=factor_betas,
        factor_premia=factor_premia,
        rf=rf,
        factor_returns=factor_returns,
        factor_cov=factor_cov,
        benchmark_return=bench_ret,
        benchmark_vol=bench_vol,
        tau=tau,
        ic=ic,
        upside_wt=uw,
        score_wt=sw,
        brinson_sectors=brinson_df,
    )


def synthetic_portfolio_data(seed: int = 42) -> PortfolioData:
    """Create a deterministic, non-proprietary dataset for CI and demos.

    The values are intentionally illustrative. They exercise the complete
    FF6, Black-Litterman, optimization, attribution, and reporting pipeline
    without requiring the private 360 Huntington Fund workbook.
    """
    rng = np.random.default_rng(seed)
    tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "XOM",
        "JNJ", "KO", "HON", "V", "ORCL", "NEM", "VST", "Cash",
    ]
    n_assets = len(tickers)

    weights = np.full(n_assets, 1.0 / n_assets)
    beta_market = np.linspace(0.88, 1.08, n_assets)
    beta_market[-1] = 0.0
    signals = ["Buy", "Strong Buy", "Hold", "Review"] * 4
    positions = pd.DataFrame({
        "ticker": tickers,
        "weight": weights,
        "active_wt": np.zeros(n_assets),
        "upside_pct": np.linspace(-0.08, 0.22, n_assets),
        "realized_alpha": np.zeros(n_assets),
        "total_score": np.linspace(165.0, 235.0, n_assets),
        "gk_signal": signals,
        "beta": beta_market,
    })

    factor_premia = pd.Series({
        "Mkt-RF": 0.0500, "SMB": 0.0025, "HML": 0.0250,
        "RMW": 0.0350, "CMA": 0.0058, "MOM": 0.0400,
    })
    beta_values = np.column_stack([
        beta_market,
        rng.normal(0.0, 0.20, n_assets),
        rng.normal(0.0, 0.18, n_assets),
        rng.normal(0.0, 0.15, n_assets),
        rng.normal(0.0, 0.12, n_assets),
        rng.normal(0.0, 0.20, n_assets),
    ])
    beta_values[-1, :] = 0.0
    er_factor = 0.042 + beta_values @ factor_premia.reindex(FACTORS).values
    factor_betas = pd.DataFrame(beta_values, columns=FACTOR_BETA_COLS)
    factor_betas.insert(0, "ticker", tickers)
    factor_betas["er_factor"] = er_factor
    factor_betas["er_total"] = er_factor

    factor_means = factor_premia.reindex(FACTORS).values / 12.0
    factor_vols = np.array([0.045, 0.025, 0.028, 0.020, 0.018, 0.035])
    factor_returns = pd.DataFrame(
        rng.normal(factor_means, factor_vols, size=(84, len(FACTORS))),
        index=pd.date_range("2019-01-31", periods=84, freq="ME"),
        columns=FACTORS,
    )
    factor_returns["RF"] = 0.042 / 12.0
    factor_cov = factor_returns[FACTORS].cov() * 12.0

    return PortfolioData(
        positions=positions,
        factor_betas=factor_betas,
        factor_premia=factor_premia,
        rf=0.042,
        factor_returns=factor_returns,
        factor_cov=factor_cov,
        benchmark_return=0.085,
        benchmark_vol=0.145,
        tau=0.20,
        ic=0.02,
        brinson_sectors=pd.DataFrame(),
    )


# ── Private parsers ───────────────────────────────────────────────────────────

def _load_positions(xl: pd.ExcelFile) -> pd.DataFrame:
    raw = pd.read_excel(xl, sheet_name="GK Integration Summary", header=None)
    cols = raw.iloc[2].tolist()
    data = raw.iloc[3:].copy()
    data.columns = cols
    data = data.dropna(subset=["Ticker"])
    data = data[data["Ticker"].astype(str).str.match(r"^[A-Z]")].copy()
    # Stop at PORTFOLIO OVERVIEW row
    data = data[~data["Ticker"].astype(str).str.contains("PORT|OVER|SUMM|DISTR", case=False)]

    data = data.rename(columns={
        "Ticker":         "ticker",
        "Weight":         "weight",
        "Active Wt":      "active_wt",
        "Upside %":       "upside_pct",
        "Realized Alpha": "realized_alpha",
        "Total Score":    "total_score",
        "GK Signal":      "gk_signal",
        "Beta":           "beta",
    })

    keep = ["ticker", "weight", "active_wt", "upside_pct",
            "realized_alpha", "total_score", "gk_signal", "beta"]
    data = data[[c for c in keep if c in data.columns]].copy()

    # Coerce numerics
    for col in ["weight", "active_wt", "upside_pct", "realized_alpha", "total_score", "beta"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data["weight"]      = data["weight"].fillna(0.0)
    data["total_score"] = data["total_score"].fillna(200.0)
    data = data.reset_index(drop=True)
    return data


def _load_factor_betas(xl: pd.ExcelFile):
    raw = pd.read_excel(xl, sheet_name="Factor Betas", header=None)

    # Factor premia: rows 5-11 (0-indexed: 4-10), cols 0,1,2,3 = Factor/LT/10Y/Forecast
    premia_raw = raw.iloc[4:12].reset_index(drop=True)
    premia_raw.columns = list(range(premia_raw.shape[1]))
    premia_raw = premia_raw.rename(columns={0: "Factor", 1: "LongTerm", 2: "Recent10Y", 3: "Forecast"})
    premia_raw = premia_raw[premia_raw["Factor"].isin(["Mkt-RF","SMB","HML","RMW","CMA","MOM","RF"])].copy()
    factor_premia = premia_raw.set_index("Factor")["Forecast"].astype(float)
    rf = float(factor_premia.get("RF", 0.042))
    factor_premia = factor_premia.drop("RF", errors="ignore")

    # Position betas: header at row 15 (index 15), data from row 16
    header = raw.iloc[15].tolist()
    data   = raw.iloc[16:].copy()
    data.columns = header
    data   = data.dropna(subset=["Ticker"])
    data   = data[data["Ticker"].astype(str).str.match(r"^[A-Z]")].copy()

    rename_map = {
        "Ticker":      "ticker",
        "Source":      "source",
        "β_MKT":       "β_MKT",
        "β_SMB":       "β_SMB",
        "β_HML":       "β_HML",
        "β_RMW":       "β_RMW",
        "β_CMA":       "β_CMA",
        "β_MOM":       "β_MOM",
        "E[R] Factor": "er_factor",
        "E[R] Total":  "er_total",
    }
    # The column at position 9 is E[R]_Factor, 10 is E[R]_Total
    data.columns = ["#","ticker","source","β_MKT","β_SMB","β_HML","β_RMW","β_CMA","β_MOM","er_factor","er_total"]
    beta_cols = ["β_MKT","β_SMB","β_HML","β_RMW","β_CMA","β_MOM","er_factor","er_total"]
    for col in beta_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    factor_betas = data[["ticker","β_MKT","β_SMB","β_HML","β_RMW","β_CMA","β_MOM","er_factor","er_total"]].copy()
    factor_betas = factor_betas.dropna(subset=["β_MKT"]).reset_index(drop=True)

    return factor_betas, factor_premia, rf


def _load_factor_returns(xl: pd.ExcelFile):
    raw = pd.read_excel(xl, sheet_name="FF5 Factors", header=None)
    data = raw.iloc[5:79].copy()
    data.columns = ["Date", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"]
    data["Date"] = pd.to_datetime(data["Date"].astype(str).str[:6], format="%Y%m")
    data = data.set_index("Date")
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna()

    factor_returns = data  # monthly, includes RF
    factor_cov     = data[FACTORS].cov() * 12   # annualised
    return factor_returns, factor_cov


def _load_optimizer_settings(xl: pd.ExcelFile):
    raw = pd.read_excel(xl, sheet_name="Optimizer", header=None)
    # Row 3 (index 3): Benchmark Return | value in col 1
    # Row 4 (index 4): Benchmark Volatility | value in col 1
    bench_ret = float(raw.iloc[3, 1])
    bench_vol = float(raw.iloc[4, 1])
    # Row 3: IC at col 4; Row 4: Upside Wt; Row 5: Score Wt; Row 10: tau
    ic      = float(raw.iloc[3, 4])
    uw      = float(raw.iloc[4, 4])
    sw      = float(raw.iloc[5, 4])
    tau     = float(raw.iloc[10, 4])
    return bench_ret, bench_vol, tau, ic, uw, sw


def _load_brinson_sectors(xl: pd.ExcelFile) -> pd.DataFrame:
    raw = pd.read_excel(xl, sheet_name="Brinson Attribution", header=None)
    header = raw.iloc[8].tolist()
    data   = raw.iloc[9:24].copy()
    data.columns = header
    data   = data.dropna(subset=["Sector"])
    data   = data[data["Sector"].astype(str).str.len() > 2].copy()
    num_cols = ["Port Weight", "Bench Weight", "Active Weight",
                "Bench Sector Ret", "Allocation Effect", "Selection Effect", "Total Effect"]
    for c in num_cols:
        if c in data.columns:
            data[c] = pd.to_numeric(data[c], errors="coerce")
    return data.reset_index(drop=True)
