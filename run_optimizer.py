#!/usr/bin/env python3
"""
run_optimizer.py
================
360 Huntington Fund — Black-Litterman FF6 Optimizer + Brinson Attribution

Pipeline
--------
1. Load 360HF workbook  → positions, FF6 betas, factor returns, GK signals
2. FF6 covariance model → Σ = BΛBᵀ + D  (factor structure)
3. BL equilibrium prior → Π = FF6 E[R] from workbook Factor Betas
4. BL views             → P, Q, Ω from GK signals (Strong Buy / Sell)
5. BL posterior         → E[R]_BL, Σ_BL
6. CVXPY optimizer      → replaces Excel Solver (GRG Nonlinear)
7. Brinson attribution  → sector-level BF + FF6 factor decomposition
8. Reports              → 8 publication-quality figures + CSV tables

Usage
-----
    python run_optimizer.py --workbook 360HF_Evaluation_Dashboard_Apr2026.xlsx
    python run_optimizer.py --workbook path/to/file.xlsx --aum 2040446
    python run_optimizer.py --help
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("360hf_optimizer")

OUT_DIR = Path("outputs")

# Sector map for Brinson (GICS sectors by ticker — sourced from the workbook)
SECTOR_MAP = {
    "VTHR":"Broad Market ETF","VFH":"Financials","VGT":"Information Technology",
    "ABT":"Health Care","AWK":"Utilities","AZO":"Consumer Discretionary",
    "CME":"Financials","DAC":"Industrials","DLB":"Information Technology",
    "EOG":"Energy","GEHC":"Health Care","GILD":"Health Care",
    "GPK":"Materials","HALO":"Health Care","HEI.A":"Industrials",
    "HRMY":"Health Care","HON":"Industrials","IBKR":"Financials",
    "KDP":"Consumer Staples","KEYS":"Information Technology",
    "LAD":"Consumer Discretionary","LMT":"Industrials","MTDR":"Energy",
    "MSFT":"Information Technology","NEM":"Materials","NTNX":"Information Technology",
    "ONON":"Consumer Discretionary","OPEN":"Real Estate","ORCL":"Information Technology",
    "OSK":"Industrials","PCTY":"Information Technology","PINS":"Communication Services",
    "PSTG":"Information Technology","QBTS":"Information Technology","RACE":"Consumer Discretionary",
    "CRM":"Information Technology","FOUR":"Financials","SLB":"Energy",
    "SOFI":"Financials","SOLS":"Utilities","KO":"Consumer Staples",
    "TJX":"Consumer Discretionary","TMUS":"Communication Services",
    "V":"Financials","VST":"Utilities","WAY":"Consumer Discretionary",
    "AAPL":"Information Technology","AMZN":"Consumer Discretionary",
    "ASML":"Information Technology","AVGO":"Information Technology",
    "GOOGL":"Communication Services","META":"Communication Services",
    "NOW":"Information Technology","ETN":"Industrials","LHX":"Industrials",
    "EADSY":"Industrials","FANG":"Energy","CEG":"Utilities",
    "WMT":"Consumer Staples","LLY":"Health Care","FROG":"Information Technology",
    "CF":"Materials","ANET":"Information Technology","NVDA":"Information Technology",
    "Cash":"Cash",
}


def _configure_console() -> None:
    """Use UTF-8 for report glyphs when supported by the host streams."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(args: argparse.Namespace) -> None:
    _configure_console()
    sys.path.insert(0, "src")
    from hf360.data.loader         import load_workbook, synthetic_portfolio_data
    from hf360.models.ff6          import FF6Model
    from hf360.models.black_litterman import BlackLitterman
    from hf360.models.optimizer    import BLOptimizer
    from hf360.attribution.brinson import BrinsonAttributor
    from hf360.reports.charts      import save_all

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tables").mkdir(exist_ok=True)

    logger.info("=" * 64)
    logger.info("  360 Huntington Fund — BL FF6 Optimizer")
    logger.info("  Black-Litterman × Fama-French 6 × Brinson Attribution")
    logger.info("=" * 64)

    # ── 1. Load workbook ───────────────────────────────────────────────
    if args.synthetic and args.wrds_returns:
        raise SystemExit("Choose either --synthetic or --wrds-returns")
    if args.synthetic:
        logger.warning("SYNTHETIC mode — using deterministic illustrative inputs")
        data = synthetic_portfolio_data(seed=args.seed)
    else:
        if not args.workbook:
            raise SystemExit("Provide --workbook PATH or use --synthetic")
        data = load_workbook(args.workbook)
        if args.wrds_returns:
            from hf360.data.wrds import WRDSMarketRequest, fetch_daily_returns, annualized_covariance
            market_tickers = [
                str(ticker).upper() for ticker in data.positions["ticker"]
                if str(ticker).upper() != "CASH"
            ]
            request = WRDSMarketRequest.create(
                market_tickers,
                args.wrds_start,
                args.wrds_end,
                args.wrds_dataset,
            )
            daily = fetch_daily_returns(request)
            data.asset_cov = annualized_covariance(daily, market_tickers)
    aum  = args.aum
    logger.info("AUM: $%.0f | Positions: %d | FF6 months: %d",
                aum, len(data.positions), len(data.factor_returns))

    # ── 2. FF6 model ───────────────────────────────────────────────────
    logger.info("Building FF6 covariance model...")
    ff6 = FF6Model(data)
    Sigma_df  = ff6.covariance_matrix()
    prior     = ff6.equilibrium_returns()

    logger.info("Universe: %d tickers | Sigma shape: %s", ff6.n, Sigma_df.shape)

    # ── 3. Black-Litterman ─────────────────────────────────────────────
    logger.info("Computing Black-Litterman posterior (τ=%.2f, IC=%.3f)...",
                data.tau, data.ic)
    bl = BlackLitterman(
        tickers=ff6.tickers,
        Sigma=Sigma_df,
        prior=prior,
        positions=data.positions,
        tau=data.tau,
        ic=data.ic,
    )
    bl_result = bl.posterior()
    logger.info("BL views: %d | prior mean: %.2f%% | posterior mean: %.2f%%",
                bl_result.n_views,
                bl_result.prior.mean() * 100,
                bl_result.posterior.mean() * 100)

    # ── 4. CVXPY optimizer ─────────────────────────────────────────────
    logger.info("Running CVXPY optimizer...")

    # Current weights indexed by ticker
    w_curr = data.positions.set_index("ticker")["weight"]

    # Benchmark weights: VTHR is the Russell 3000 proxy (weight 5.9%)
    # For optimization, use equal-weight of all tickers as a simple benchmark
    bench_w = pd.Series(
        {t: (1.0 / ff6.n) for t in ff6.tickers}, name="benchmark"
    )

    # Beta per ticker from the positions / universe
    betas = ff6.universe.set_index("ticker").get("beta",
            pd.Series(1.0, index=ff6.tickers))
    if betas is None or betas.empty:
        betas = pd.Series(1.0, index=ff6.tickers)

    opt = BLOptimizer(
        tickers=ff6.tickers,
        mu_bl=bl_result.posterior,
        Sigma_bl=bl_result.posterior_cov,
        current_weights=w_curr,
        betas=betas,
        benchmark_weights=bench_w,
        benchmark_return=data.benchmark_return,
        benchmark_vol=data.benchmark_vol,
        risk_aversion=args.risk_aversion,
    )
    opt_result = opt.optimize()

    print("\n┌─ Optimization Results ──────────────────────────────────────")
    for k, v in opt_result.gk_diagnostics.items():
        print(f"  {k:<28}: {v}")
    print("└─────────────────────────────────────────────────────────────\n")

    # ── 5. Brinson attribution ─────────────────────────────────────────
    logger.info("Running Brinson attribution...")
    sector_s = pd.Series(SECTOR_MAP)

    # Benchmark sector returns from workbook
    bench_sector_rets = None
    if not data.brinson_sectors.empty:
        bsr = data.brinson_sectors.dropna(subset=["Bench Sector Ret"])
        bench_sector_rets = bsr.set_index("Sector")["Bench Sector Ret"]

    # Realised active return from workbook GK summary (-2.28% annualised)
    realised_active = opt_result.active_return if args.synthetic else -0.022847

    attributor = BrinsonAttributor(
        portfolio_weights=opt_result.optimal_weights,
        benchmark_weights=bench_w,
        portfolio_returns=bl_result.posterior if args.synthetic else None,
        benchmark_return=data.benchmark_return,
        sector_map=sector_s,
        factor_betas=data.factor_betas,
        factor_premia=data.factor_premia,
    )
    sector_attr, factor_attr = attributor.full_attribution(
        sector_benchmark_returns=bench_sector_rets,
        realised_active_return=realised_active,
    )

    print("┌─ Brinson Sector Attribution ────────────────────────────────")
    print(sector_attr[["sector","w_p","w_b","allocation","selection","total"]]
          .to_string(index=False))
    print("└─────────────────────────────────────────────────────────────\n")

    print("┌─ FF6 Factor Attribution ────────────────────────────────────")
    print(factor_attr.to_string(index=False))
    print("└─────────────────────────────────────────────────────────────\n")

    # ── 6. Save outputs ────────────────────────────────────────────────
    logger.info("Generating figures...")
    save_all(
        bl_result=bl_result,
        opt_result=opt_result,
        brinson_sector=sector_attr,
        factor_attr=factor_attr,
        ff6_model=ff6,
        aum=aum,
        rf=data.rf,
        out_dir=OUT_DIR,
    )

    # Tables
    tbl = OUT_DIR / "tables"
    opt_result.optimal_weights.to_csv(tbl / "optimal_weights.csv", header=True)
    opt_result.trades.to_csv(tbl / "trade_list.csv", header=True)
    bl_result.posterior.to_frame("BL_posterior").join(
        bl_result.prior.to_frame("FF6_prior")).join(
        bl_result.posterior_shift.to_frame("shift")).to_csv(tbl / "bl_returns.csv")
    sector_attr.to_csv(tbl / "brinson_sector.csv", index=False)
    factor_attr.to_csv(tbl / "factor_attribution.csv", index=False)

    # Summary metrics
    summary = {
        "AUM":                    f"${aum:,.0f}",
        "Positions":              ff6.n,
        "BL Views":               bl_result.n_views,
        "BL Posterior E[R]":      f"{opt_result.expected_return:.2%}",
        "Ex-Ante TE":             f"{opt_result.tracking_error:.2%}",
        "Ex-Ante Beta":           f"{opt_result.expected_beta:.3f}",
        "Expected Active Return": f"{opt_result.active_return:.2%}",
        "Information Ratio":      f"{opt_result.info_ratio:.3f}" if opt_result.info_ratio else "N/A",
        "Turnover (one-way)":     f"{opt_result.gk_diagnostics['Turnover (one-way)']:.1%}",
        "Solver":                 opt_result.solver_status,
    }
    pd.Series(summary).to_csv(tbl / "summary.csv", header=False)

    logger.info("=" * 64)
    logger.info("  Complete  |  Outputs: %s/", OUT_DIR)
    logger.info("=" * 64)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="360HF Black-Litterman FF6 Optimizer + Brinson Attribution"
    )
    p.add_argument("--workbook",
                   help="Path to 360HF_Evaluation_Dashboard_Apr2026.xlsx")
    p.add_argument("--synthetic", action="store_true",
                   help="Run the complete pipeline with deterministic illustrative inputs")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed used by --synthetic (default: 42)")
    p.add_argument("--wrds-returns", action="store_true",
                   help="Use bounded CRSP total returns for the covariance submatrix")
    p.add_argument("--wrds-start", default="2010-01-01")
    p.add_argument("--wrds-end", default="2024-12-31")
    p.add_argument("--wrds-dataset", choices=["legacy", "annual", "quarterly"],
                   default="legacy")
    p.add_argument("--aum", type=float, default=2_040_446,
                   help="Fund AUM in dollars (default: $2,040,446)")
    p.add_argument("--risk-aversion", type=float, default=1.0,
                   help="Risk aversion for mean-variance objective (default: 1.0)")
    main(p.parse_args())
