"""
charts.py
=========
Publication-quality figures for the 360HF BL optimizer report.

Figures
-------
1.  BL Prior vs Posterior vs View Returns  — impact of analyst views
2.  Posterior Shift Waterfall               — which tickers moved most
3.  Optimal vs Current Weight Comparison    — bubble chart
4.  Trade List (top 20)                     — buys and sells
5.  Sector Brinson Attribution              — allocation vs selection
6.  Factor Attribution Waterfall            — FF6 factor contribution decomposition
7.  Portfolio Risk Decomposition            — factor vs idiosyncratic risk pie
8.  Ex-Ante Efficient Frontier              — portfolio on BL mean-variance frontier
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 360HF brand: Northeastern red
NU_RED = "#C8102E"
DARK   = "#1a1a2e"
GREY   = "#888888"
GREEN  = "#276749"

SECTOR_COLORS = {
    "Information Technology":  "#2166ac",
    "Health Care":             "#d6604d",
    "Financials":              "#4dac26",
    "Industrials":             "#a6761d",
    "Consumer Discretionary":  "#762a83",
    "Communication Services":  "#1a9641",
    "Energy":                  "#f46d43",
    "Utilities":               "#9e0142",
    "Consumer Staples":        "#5e4fa2",
    "Materials":               "#66c2a5",
    "Real Estate":             "#3288bd",
    "Broad Market ETF":        GREY,
    "Cash":                    "#dddddd",
    "Other":                   "#cccccc",
}

FACTOR_COLORS = {
    "Mkt-RF": "#2166ac",
    "SMB":    "#d6604d",
    "HML":    "#4dac26",
    "RMW":    "#762a83",
    "CMA":    "#a6761d",
    "MOM":    "#f46d43",
    "Specific (Idio / Selection)": GREY,
    "RF":     "#dddddd",
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top":  False,   "axes.spines.right": False,
    "font.size": 10,             "axes.titlesize": 12,
    "axes.titleweight": "bold",  "figure.dpi": 130,
})


def _save(fig, out: Path, name: str) -> None:
    p = out / name
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Saved %s", p)


# ── Figure 1: BL Prior vs Posterior ─────────────────────────────────────────

def fig1_bl_returns(prior: pd.Series, posterior: pd.Series,
                    view_returns: pd.Series, out: Path) -> None:
    # Show top-30 tickers sorted by posterior return
    top = posterior.sort_values(ascending=False).head(30)
    idx = top.index

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(idx))
    w = 0.28

    ax.bar(x - w, prior.reindex(idx).values * 100, w,
           color=GREY, alpha=0.7, label="FF6 Prior (Π)")
    ax.bar(x,     posterior.reindex(idx).values * 100, w,
           color=NU_RED, alpha=0.9, label="BL Posterior E[R]")
    ax.bar(x + w, view_returns.reindex(idx).fillna(np.nan).values * 100, w,
           color=GREEN, alpha=0.7, label="Analyst View (Q)")

    ax.set_xticks(x)
    ax.set_xticklabels(idx, rotation=45, ha="right", fontsize=7)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("Expected Return (%)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=1))
    ax.set_title("Figure 1: Black-Litterman — Prior vs Posterior vs Analyst Views\n"
                 "(Top 30 tickers by BL posterior return)", pad=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, out, "fig1_bl_prior_posterior.png")


# ── Figure 2: Posterior Shift Waterfall ─────────────────────────────────────

def fig2_posterior_shift(shift: pd.Series, out: Path, top_n: int = 25) -> None:
    top = shift.abs().nlargest(top_n)
    s   = shift.reindex(top.index).sort_values()

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = [GREEN if v > 0 else NU_RED for v in s.values]
    ax.barh(s.index, s.values * 100, color=colors, alpha=0.85, edgecolor="white")
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("BL Posterior Shift from FF6 Prior (pp)")
    ax.set_title(f"Figure 2: BL Posterior Shift — Top {top_n} Largest Moves\n"
                 "Green = Views push return UP  |  Red = Views push return DOWN", pad=10)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=2))
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    _save(fig, out, "fig2_posterior_shift.png")


# ── Figure 3: Optimal vs Current Weights ────────────────────────────────────

def fig3_weight_comparison(opt: pd.Series, curr: pd.Series, out: Path) -> None:
    df = pd.DataFrame({"Optimal": opt, "Current": curr}).dropna()
    df["Delta"] = df["Optimal"] - df["Current"]
    df = df.sort_values("Optimal", ascending=False).head(30)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: scatter
    ax = axes[0]
    ax.scatter(df["Current"] * 100, df["Optimal"] * 100,
               color=NU_RED, alpha=0.7, s=60, edgecolors="white", linewidth=0.5)
    lim = max(df[["Current","Optimal"]].max().max() * 100 * 1.1, 1.0)
    ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.5, label="No change")
    for _, row in df.iterrows():
        ax.annotate(row.name, (row["Current"]*100, row["Optimal"]*100),
                    fontsize=6, alpha=0.7)
    ax.set_xlabel("Current Weight (%)")
    ax.set_ylabel("Optimal Weight (%)")
    ax.set_title("Optimal vs Current Weight", fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=1))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=1))
    ax.legend(frameon=False, fontsize=8)

    # Right: delta bar chart
    ax2 = axes[1]
    df_sorted = df.sort_values("Delta")
    colors = [GREEN if v > 0 else NU_RED for v in df_sorted["Delta"]]
    ax2.barh(df_sorted.index, df_sorted["Delta"] * 100, color=colors,
             alpha=0.85, edgecolor="white")
    ax2.axvline(0, color="black", lw=0.7)
    ax2.set_xlabel("Weight Change (pp)")
    ax2.set_title("Trade Direction (Optimal − Current)", fontweight="bold")
    ax2.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=2))
    ax2.grid(axis="x", alpha=0.2)

    fig.suptitle("Figure 3: BL Optimizer — Optimal vs Current Portfolio Weights",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig3_weight_comparison.png")


# ── Figure 4: Trade List ────────────────────────────────────────────────────

def fig4_trade_list(trades: pd.Series, curr: pd.Series, opt: pd.Series,
                    aum: float, out: Path, top_n: int = 20) -> None:
    t = trades.abs().nlargest(top_n)
    df = pd.DataFrame({
        "Δ Weight (pp)":  trades.reindex(t.index) * 100,
        "$ Trade":        trades.reindex(t.index) * aum,
        "Current %":      curr.reindex(t.index) * 100,
        "Optimal %":      opt.reindex(t.index) * 100,
    }).sort_values("Δ Weight (pp)")

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = [GREEN if v > 0 else NU_RED for v in df["Δ Weight (pp)"]]
    bars = ax.barh(df.index, df["Δ Weight (pp)"], color=colors,
                   alpha=0.85, edgecolor="white")
    ax.axvline(0, color="black", lw=0.8)

    # Annotate dollar value
    for bar, (_, row) in zip(bars, df.iterrows()):
        dollar = row["$ Trade"]
        sign   = "+" if dollar > 0 else ""
        ax.text(bar.get_width() + (0.05 if dollar > 0 else -0.05),
                bar.get_y() + bar.get_height() / 2,
                f"{sign}${abs(dollar)/1000:.0f}K",
                va="center", ha="left" if dollar > 0 else "right", fontsize=7)

    ax.set_xlabel("Weight Change (pp)")
    ax.set_title(f"Figure 4: Trade List — Top {top_n} Trades\n"
                 f"Total AUM: ${aum/1e6:.2f}M  |  Green = Buy  |  Red = Sell", pad=10)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=2))
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    _save(fig, out, "fig4_trade_list.png")


# ── Figure 5: Brinson Attribution ──────────────────────────────────────────

def fig5_brinson(brinson_df: pd.DataFrame, out: Path) -> None:
    df = brinson_df[brinson_df["sector"] != "TOTAL"].copy()
    df = df.sort_values("total")

    fig, ax = plt.subplots(figsize=(13, 7))
    x = np.arange(len(df))
    w = 0.30

    ax.bar(x - w/2, df["allocation"] * 100, w,
           color="#2166ac", alpha=0.85, label="Allocation Effect")
    ax.bar(x + w/2, df["selection"] * 100,  w,
           color=NU_RED, alpha=0.85, label="Selection Effect")

    # Total as dot
    ax.scatter(x, df["total"] * 100, color=DARK, zorder=5, s=50,
               label="Total Active Return")
    ax.axhline(0, color="black", lw=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(df["sector"], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Contribution to Active Return (pp)")
    ax.set_title("Figure 5: Brinson-Fachler Sector Attribution\n"
                 "Allocation = sector weighting | Selection = stock picking within sector", pad=10)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=2))
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, out, "fig5_brinson_sector.png")


# ── Figure 6: Factor Attribution Waterfall ──────────────────────────────────

def fig6_factor_attribution(factor_df: pd.DataFrame, out: Path) -> None:
    df = factor_df[~factor_df["factor"].isin(["TOTAL"])].copy()
    df = df.dropna(subset=["contribution"])

    fig, ax = plt.subplots(figsize=(11, 5))
    colors = [FACTOR_COLORS.get(f, GREY) for f in df["factor"]]
    bars = ax.bar(df["factor"], df["contribution"], color=colors,
                  alpha=0.85, edgecolor="white", linewidth=1.5)

    ax.axhline(0, color="black", lw=0.7)
    for bar, val in zip(bars, df["contribution"]):
        offset = 0.002 if val >= 0 else -0.002
        ha     = "center"
        ax.text(bar.get_x() + bar.get_width()/2, val + offset,
                f"{val:+.3f}%", va="bottom" if val >= 0 else "top",
                ha=ha, fontsize=8, fontweight="bold")

    ax.set_ylabel("Contribution to Active Return (pp)")
    ax.set_title("Figure 6: FF6 Factor Attribution Waterfall\n"
                 "Decomposition of active return into factor exposures + security selection", pad=10)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=3))
    ax.set_xticklabels(df["factor"], rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, out, "fig6_factor_attribution.png")


# ── Figure 7: Risk Decomposition ────────────────────────────────────────────

def fig7_risk_decomposition(
    opt_weights:   pd.Series,
    curr_weights:  pd.Series,
    B:             np.ndarray,
    Lambda:        np.ndarray,
    idio_var:      np.ndarray,
    tickers:       List[str],
    out:           Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (w, label) in zip(axes, [
        (opt_weights,  "Optimal Portfolio"),
        (curr_weights, "Current Portfolio"),
    ]):
        w_arr = w.reindex(tickers).fillna(0.0).values

        # Factor variance component
        factor_var = float(w_arr @ B @ Lambda @ B.T @ w_arr)
        # Idiosyncratic
        idio_var_p = float(w_arr ** 2 @ idio_var)
        total_var  = factor_var + idio_var_p

        sizes  = [factor_var / total_var, idio_var_p / total_var]
        labels = [f"Factor Risk\n{factor_var/total_var*100:.1f}%",
                  f"Idiosyncratic\n{idio_var_p/total_var*100:.1f}%"]
        colors = [NU_RED, GREY]

        ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%",
               startangle=90, textprops={"fontsize": 10})
        ax.set_title(f"{label}\nTotal Vol: {np.sqrt(total_var*252**0):_.1%}".replace("_",""),
                     fontweight="bold")

    fig.suptitle("Figure 7: Portfolio Risk Decomposition\n"
                 "Factor (systematic) vs Idiosyncratic (security-specific) risk",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig7_risk_decomposition.png")


# ── Figure 8: Efficient Frontier ────────────────────────────────────────────

def fig8_efficient_frontier(
    mu_bl:    pd.Series,
    Sigma_bl: pd.DataFrame,
    w_opt:    pd.Series,
    w_curr:   pd.Series,
    rf:       float,
    out:      Path,
    n_port:   int = 50,
) -> None:
    tickers = mu_bl.index.tolist()
    mu      = mu_bl.values
    S       = Sigma_bl.reindex(tickers, axis=0).reindex(tickers, axis=1).values
    n       = len(tickers)

    # Simulate random portfolios
    np.random.seed(42)
    port_rets, port_vols = [], []
    for _ in range(600):
        w = np.random.dirichlet(np.ones(n))
        port_rets.append(float(mu @ w))
        port_vols.append(float(np.sqrt(max(w @ S @ w, 0))))

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(port_vols, port_rets, c=np.array(port_rets) / np.maximum(port_vols, 1e-6),
               cmap="RdYlGn", alpha=0.35, s=15, zorder=1)

    # Current portfolio
    w_c  = w_curr.reindex(tickers).fillna(0.0).values
    r_c  = float(mu @ w_c)
    v_c  = float(np.sqrt(max(w_c @ S @ w_c, 0)))
    ax.scatter(v_c, r_c, color=GREY, s=200, zorder=5, label="Current Portfolio",
               marker="D", edgecolors="black", linewidth=1.5)

    # Optimal portfolio
    w_o  = w_opt.reindex(tickers).fillna(0.0).values
    r_o  = float(mu @ w_o)
    v_o  = float(np.sqrt(max(w_o @ S @ w_o, 0)))
    ax.scatter(v_o, r_o, color=NU_RED, s=250, zorder=6, label="BL Optimal",
               marker="*", edgecolors="black", linewidth=1.0)

    ax.set_xlabel("Annualised Volatility (%)")
    ax.set_ylabel("BL Expected Return (%)")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=1))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=1))
    ax.set_title("Figure 8: Ex-Ante Efficient Frontier (BL Posterior Returns)\n"
                 "Colour = Sharpe ratio  |  ★ = BL Optimal  |  ◆ = Current", pad=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    _save(fig, out, "fig8_efficient_frontier.png")


# ── Master save ──────────────────────────────────────────────────────────────

def save_all(
    bl_result,       # BLResult
    opt_result,      # OptimizationResult
    brinson_sector,  # pd.DataFrame
    factor_attr,     # pd.DataFrame
    ff6_model,       # FF6Model
    aum:    float,
    rf:     float,
    out_dir: Path,
) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig1_bl_returns(bl_result.prior, bl_result.posterior,
                    bl_result.view_returns, fig_dir)
    fig2_posterior_shift(bl_result.posterior_shift, fig_dir)
    fig3_weight_comparison(opt_result.optimal_weights, opt_result.current_weights, fig_dir)
    fig4_trade_list(opt_result.trades, opt_result.current_weights,
                    opt_result.optimal_weights, aum, fig_dir)
    fig5_brinson(brinson_sector, fig_dir)
    fig6_factor_attribution(factor_attr, fig_dir)
    fig7_risk_decomposition(
        opt_result.optimal_weights, opt_result.current_weights,
        ff6_model.B, ff6_model.Lambda, ff6_model.idio_var,
        ff6_model.tickers, fig_dir,
    )
    fig8_efficient_frontier(
        bl_result.posterior, bl_result.posterior_cov,
        opt_result.optimal_weights, opt_result.current_weights,
        rf, fig_dir,
    )
    logger.info("All 8 figures saved to %s", fig_dir)
