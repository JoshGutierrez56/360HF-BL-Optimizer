"""
ff6.py
======
Fama-French 6-Factor (FF5 + Momentum) covariance and equilibrium return model.

The FF6 model decomposes each stock's return into:
    r_i = RF + β_MKT×(Mkt-RF) + β_SMB×SMB + β_HML×HML
          + β_RMW×RMW + β_CMA×CMA + β_MOM×MOM + ε_i

Covariance Structure
--------------------
The full N×N asset covariance matrix has two components:

    Σ = B Λ Bᵀ + D

Where:
    B   : N×6 factor loading matrix (factor betas)
    Λ   : 6×6 factor covariance matrix (from monthly FF6 returns)
    D   : N×N diagonal matrix of idiosyncratic variances

This structure makes the covariance matrix well-conditioned even with
many assets and few observations, a key advantage over sample covariance.

Equilibrium Returns (Prior)
---------------------------
Under the FF6 model, the equilibrium expected return for asset i is:

    Π_i = RF + Σ_k β_{i,k} × λ_k

Where λ_k are the factor risk premia (annualised, from French data library).
These are already computed in the Factor Betas sheet of the 360HF workbook.

We use the "Forecast" column premia:
    Mkt-RF: 5.0%    SMB: 0.25%    HML: 2.5%
    RMW: 3.5%       CMA: 0.58%    MOM: 4.0%
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

from hf360.data.loader import FACTORS, FACTOR_BETA_COLS, PortfolioData

logger = logging.getLogger(__name__)


class FF6Model:
    """
    FF6 factor model — covariance matrix and equilibrium expected returns.

    Parameters
    ----------
    data : PortfolioData  — loaded from the 360HF workbook
    """

    def __init__(self, data: PortfolioData) -> None:
        self.data = data
        self._build()

    def _build(self) -> None:
        """Align positions with factor betas and build model inputs."""
        pos = self.data.positions
        fb  = self.data.factor_betas

        # Merge — positions drive the universe
        merged = pos.merge(
            fb[["ticker"] + ["β_MKT","β_SMB","β_HML","β_RMW","β_CMA","β_MOM","er_factor","er_total"]],
            on="ticker", how="left"
        )

        # For tickers missing betas (ETFs), use market-only fallback
        beta_cols = ["β_MKT","β_SMB","β_HML","β_RMW","β_CMA","β_MOM"]
        for bc in beta_cols:
            # Fallback: β_MKT = 1.0 for ETFs, 0 for others
            if bc == "β_MKT":
                merged[bc] = merged[bc].fillna(1.0)
            else:
                merged[bc] = merged[bc].fillna(0.0)

        # Cash: zero betas, zero expected return
        cash_mask = merged["ticker"].str.upper() == "CASH"
        for bc in beta_cols:
            merged.loc[cash_mask, bc] = 0.0
        merged.loc[cash_mask, "er_factor"] = self.data.rf
        merged.loc[cash_mask, "er_total"]  = self.data.rf

        self.universe = merged.reset_index(drop=True)
        self.tickers  = merged["ticker"].tolist()
        self.n        = len(self.tickers)

        # B matrix: N × 6
        self.B = merged[beta_cols].values.astype(float)

        # Factor covariance Λ (6×6, annualised)
        self.Lambda = self.data.factor_cov.values.astype(float)

        # Idiosyncratic variance: residual from factor model
        # Estimated as: Var(r_i) - Var(factor component)
        # We use a rough approximation: 20% of total variance for stocks, 5% for ETFs
        factor_var = np.diag(self.B @ self.Lambda @ self.B.T)
        # Add 20% idio-vol for stocks, 5% for broad ETFs
        etf_mask = merged["ticker"].str.match(r"^V[A-Z]{2,3}$").fillna(False)
        idio_frac = np.where(etf_mask, 0.05, 0.20)
        self.idio_var = factor_var * idio_frac / (1 - idio_frac)
        self.idio_var = np.maximum(self.idio_var, 1e-6)

    # ------------------------------------------------------------------
    # Covariance matrix
    # ------------------------------------------------------------------

    def covariance_matrix(self) -> pd.DataFrame:
        """
        Full N×N annualised covariance matrix via factor structure.

        Σ = B Λ Bᵀ + D
        """
        Sigma = self.B @ self.Lambda @ self.B.T + np.diag(self.idio_var)
        sigma_frame = pd.DataFrame(Sigma, index=self.tickers, columns=self.tickers)

        # A credentialed CRSP run may provide an empirical covariance matrix.
        # Preserve the factor-model estimate for assets not covered by CRSP
        # (most commonly Cash or an unresolved historical ticker).
        if not self.data.asset_cov.empty:
            empirical = self.data.asset_cov.copy()
            common = [ticker for ticker in self.tickers if ticker in empirical.index]
            if len(common) >= 2:
                block = empirical.loc[common, common].astype(float)
                if not np.isfinite(block.values).all():
                    raise ValueError("empirical covariance contains non-finite values")
                sigma_frame.loc[common, common] = block
                logger.info("Applied credentialed covariance to %d/%d assets", len(common), self.n)

        Sigma = sigma_frame.values

        # Ensure positive semi-definite (numerical stability)
        min_eig = np.linalg.eigvalsh(Sigma).min()
        if min_eig < 1e-8:
            Sigma += np.eye(self.n) * (abs(min_eig) + 1e-8)

        return pd.DataFrame(Sigma, index=self.tickers, columns=self.tickers)

    # ------------------------------------------------------------------
    # Equilibrium expected returns (BL prior)
    # ------------------------------------------------------------------

    def equilibrium_returns(self) -> pd.Series:
        """
        FF6 equilibrium expected returns: Π_i = RF + Σ_k β_{i,k} × λ_k

        We use the values already computed in the workbook (er_factor column)
        as the primary source, falling back to direct calculation.
        """
        # Primary: use workbook-computed FF6 E[R]
        pi = self.universe["er_factor"].copy()

        # Fallback: compute from scratch for any missing
        premia = np.array([
            self.data.factor_premia.get(f, 0.0) for f in FACTORS
        ])
        pi_calc = self.data.rf + self.B @ premia
        pi = pi.fillna(pd.Series(pi_calc, index=pi.index))

        return pd.Series(pi.values, index=self.tickers, name="Π_FF6")

    # ------------------------------------------------------------------
    # Reverse-optimization alternative (for reference)
    # ------------------------------------------------------------------

    def reverse_optimize_prior(
        self,
        w_bench: pd.Series,
        delta:   float = 2.5,
    ) -> pd.Series:
        """
        Reverse-optimize the equilibrium prior from benchmark weights.

        Π_rev = δ × Σ × w_bench

        This is the Black-Litterman canonical prior from implied market returns.
        δ is the risk aversion coefficient (typically 2.5 for global equity).

        Parameters
        ----------
        w_bench : portfolio/benchmark weights (indexed by ticker)
        delta   : risk aversion coefficient
        """
        Sigma = self.covariance_matrix()
        w = w_bench.reindex(self.tickers).fillna(0.0).values
        pi_rev = delta * Sigma.values @ w
        return pd.Series(pi_rev, index=self.tickers, name="Π_rev")

    # ------------------------------------------------------------------
    # Factor attribution helpers
    # ------------------------------------------------------------------

    def factor_expected_return(self, weights: pd.Series) -> pd.Series:
        """
        Decompose portfolio expected return into FF6 factor contributions.

        Returns
        -------
        pd.Series  — contribution of each factor + intercept + idio
        """
        w = weights.reindex(self.tickers).fillna(0.0).values
        premia = np.array([
            self.data.factor_premia.get(f, 0.0) for f in FACTORS
        ])

        # Portfolio factor exposures
        port_betas = w @ self.B   # shape (6,)
        factor_contributions = port_betas * premia

        result = pd.Series(factor_contributions, index=FACTORS)
        result["RF"]       = self.data.rf
        result["Idio/Other"] = float(w @ self.universe["er_total"].fillna(
            self.universe["er_factor"]).values) - result.sum()
        return result
