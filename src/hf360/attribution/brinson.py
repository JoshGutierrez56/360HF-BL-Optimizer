"""
brinson.py
==========
Brinson-Fachler performance attribution.

Two-level decomposition
-----------------------

1. Sector-level (Brinson-Fachler 1986)
   Active return = Allocation + Selection

   Allocation_s  = (w_p,s − w_b,s) × (r_b,s − r_b)
   Selection_s   = w_b,s × (r_p,s − r_b,s)
   Total_s       = Allocation_s + Selection_s

   Where:
       w_p,s = portfolio sector weight
       w_b,s = benchmark sector weight
       r_p,s = portfolio sector return
       r_b,s = benchmark sector return
       r_b   = total benchmark return

   Note: We use Brinson-Fachler (BF), not BHB. BF avoids double-counting
   in the allocation term by using (r_b,s − r_b) rather than r_b,s alone.

2. Factor-level (FF6 attribution)
   Decompose active return into factor exposures:

   Active Return = Σ_k Δβ_k × λ_k + Specific Return

   Where:
       Δβ_k = Σ_i (w_p,i − w_b,i) × β_{i,k}  (active factor exposure)
       λ_k  = factor risk premium (annualised)
       Specific = active return not explained by factors

   This shows HOW the active return was generated:
   - How much came from overweighting momentum stocks?
   - How much from value tilt?
   - How much from pure security selection (idiosyncratic)?

References
----------
Brinson, Hood & Beebower (1986). "Determinants of Portfolio Performance."
Brinson & Fachler (1985). "Measuring Non-US Equity Portfolio Performance."
Grinold & Kahn (1999). "Active Portfolio Management." Ch. 7.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]


class BrinsonAttributor:
    """
    Multi-level performance attribution for 360HF.

    Parameters
    ----------
    portfolio_weights  : pd.Series — w_p, indexed by ticker
    benchmark_weights  : pd.Series — w_b, indexed by ticker
    portfolio_returns  : pd.Series — realised returns by ticker (or period)
    benchmark_return   : float — total benchmark return for the period
    sector_map         : pd.Series — ticker → GICS sector
    factor_betas       : pd.DataFrame — ticker × FF6 betas
    factor_premia      : pd.Series — factor → annualised premium
    factor_returns     : pd.DataFrame — realised monthly FF6 returns (optional)
    """

    def __init__(
        self,
        portfolio_weights:  pd.Series,
        benchmark_weights:  pd.Series,
        portfolio_returns:  Optional[pd.Series],
        benchmark_return:   float,
        sector_map:         pd.Series,
        factor_betas:       pd.DataFrame,
        factor_premia:      pd.Series,
        factor_returns:     Optional[pd.DataFrame] = None,
    ) -> None:
        tickers = portfolio_weights.index.union(benchmark_weights.index)
        self.w_p = portfolio_weights.reindex(tickers).fillna(0.0)
        self.w_b = benchmark_weights.reindex(tickers).fillna(0.0)
        self.r_p = portfolio_returns.reindex(tickers).fillna(0.0) \
                   if portfolio_returns is not None else None
        self.r_b_total  = benchmark_return
        self.sector_map = sector_map
        self.fb         = factor_betas.set_index("ticker") if "ticker" in factor_betas.columns \
                          else factor_betas
        self.premia     = factor_premia
        self.factor_ret = factor_returns
        self.tickers    = tickers.tolist()

    # ------------------------------------------------------------------
    # 1. Sector-level Brinson-Fachler
    # ------------------------------------------------------------------

    def sector_attribution(
        self,
        sector_benchmark_returns: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Compute Brinson-Fachler allocation and selection effects by sector.

        Parameters
        ----------
        sector_benchmark_returns : pd.Series, optional
            Benchmark return by sector (indexed by sector name).
            If None, estimated from factor model implied returns.

        Returns
        -------
        pd.DataFrame  — rows = sectors, cols = allocation, selection, total
        """
        # ── Aggregate weights by sector ───────────────────────────────
        df = pd.DataFrame({
            "ticker":   self.tickers,
            "w_p":      self.w_p.values,
            "w_b":      self.w_b.values,
        })
        df["sector"] = df["ticker"].map(self.sector_map).fillna("Other")

        # Portfolio sector returns (if position-level returns available)
        if self.r_p is not None:
            df["r_p"] = self.r_p.values
            df["contrib_p"] = df["w_p"] * df["r_p"]
        else:
            df["contrib_p"] = 0.0

        # Aggregate to sector level
        agg = df.groupby("sector").agg(
            w_p=("w_p", "sum"),
            w_b=("w_b", "sum"),
        ).reset_index()

        # Sector portfolio returns (weighted average position returns)
        if self.r_p is not None:
            sec_ret_p = (df.groupby("sector")
                           .apply(lambda g: (g["w_p"] * g["r_p"]).sum() / g["w_p"].sum()
                                  if g["w_p"].sum() > 0 else 0.0)
                           .rename("r_p_sector"))
            agg = agg.merge(sec_ret_p.reset_index(), on="sector")
        else:
            agg["r_p_sector"] = 0.0

        # Benchmark sector returns
        if sector_benchmark_returns is not None:
            agg["r_b_sector"] = agg["sector"].map(sector_benchmark_returns).fillna(self.r_b_total)
        else:
            agg["r_b_sector"] = self.r_b_total  # fallback

        # ── Brinson-Fachler formulas ──────────────────────────────────
        r_b = self.r_b_total
        agg["allocation"] = (agg["w_p"] - agg["w_b"]) * (agg["r_b_sector"] - r_b)
        agg["selection"]  = agg["w_b"] * (agg["r_p_sector"] - agg["r_b_sector"])
        agg["total"]      = agg["allocation"] + agg["selection"]

        # Sort by total effect descending
        agg = agg.sort_values("total", ascending=False).reset_index(drop=True)

        # Add summary row
        total_row = pd.DataFrame([{
            "sector":     "TOTAL",
            "w_p":        agg["w_p"].sum(),
            "w_b":        agg["w_b"].sum(),
            "r_b_sector": np.nan,
            "r_p_sector": np.nan,
            "allocation": agg["allocation"].sum(),
            "selection":  agg["selection"].sum(),
            "total":      agg["total"].sum(),
        }])
        agg = pd.concat([agg, total_row], ignore_index=True)

        logger.info(
            "Sector attribution: total=%+.3f%% (alloc=%+.3f%%, select=%+.3f%%)",
            agg.loc[agg["sector"]=="TOTAL","total"].iloc[0]*100,
            agg.loc[agg["sector"]=="TOTAL","allocation"].iloc[0]*100,
            agg.loc[agg["sector"]=="TOTAL","selection"].iloc[0]*100,
        )
        return agg

    # ------------------------------------------------------------------
    # 2. Factor-level attribution (FF6)
    # ------------------------------------------------------------------

    def factor_attribution(
        self,
        realised_active_return: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Decompose active return into FF6 factor contributions + specific return.

        Factor Contribution_k = Δβ_k × λ_k
        Specific Return = Active Return − Σ_k Factor Contribution_k

        Parameters
        ----------
        realised_active_return : float, optional
            If provided, the residual specific return is computed.

        Returns
        -------
        pd.DataFrame  — rows = factors + Specific, cols = active_beta, premium, contribution
        """
        rows = []
        for factor in FACTORS:
            beta_col = {"Mkt-RF":"β_MKT","SMB":"β_SMB","HML":"β_HML",
                        "RMW":"β_RMW","CMA":"β_CMA","MOM":"β_MOM"}[factor]

            # Active factor exposure: Δβ = Σ_i (w_p,i − w_b,i) × β_{i,k}
            delta_beta = 0.0
            for ticker in self.tickers:
                dw = float(self.w_p.get(ticker, 0)) - float(self.w_b.get(ticker, 0))
                if ticker in self.fb.index:
                    beta_val = float(self.fb.loc[ticker, beta_col]) if beta_col in self.fb.columns else 0.0
                else:
                    beta_val = 1.0 if factor == "Mkt-RF" else 0.0
                delta_beta += dw * beta_val

            premium      = float(self.premia.get(factor, 0.0))
            contribution = delta_beta * premium

            rows.append({
                "factor":       factor,
                "active_beta":  round(delta_beta, 4),
                "premium":      round(premium * 100, 2),    # as %
                "contribution": round(contribution * 100, 4), # as %
            })

        df = pd.DataFrame(rows)
        total_factor = df["contribution"].sum()

        # Specific return (security selection)
        if realised_active_return is not None:
            specific = realised_active_return * 100 - total_factor
        else:
            specific = np.nan

        df = pd.concat([df, pd.DataFrame([{
            "factor":       "Specific (Idio / Selection)",
            "active_beta":  np.nan,
            "premium":      np.nan,
            "contribution": round(specific, 4),
        }])], ignore_index=True)

        # Total row
        df = pd.concat([df, pd.DataFrame([{
            "factor":       "TOTAL",
            "active_beta":  np.nan,
            "premium":      np.nan,
            "contribution": round(total_factor + (specific if not np.isnan(specific) else 0), 4),
        }])], ignore_index=True)

        logger.info(
            "Factor attribution: factor total=%+.3f%% | specific=%+.3f%%",
            total_factor, specific if not np.isnan(specific) else 0
        )
        return df

    # ------------------------------------------------------------------
    # 3. Combined report
    # ------------------------------------------------------------------

    def full_attribution(
        self,
        sector_benchmark_returns: Optional[pd.Series] = None,
        realised_active_return:   Optional[float] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run both sector and factor attribution, return (sector_df, factor_df).
        """
        sector_df = self.sector_attribution(sector_benchmark_returns)
        factor_df = self.factor_attribution(realised_active_return)
        return sector_df, factor_df
