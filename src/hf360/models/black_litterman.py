"""
black_litterman.py
==================
Black-Litterman portfolio return model.

Framework  (He & Litterman 1999 / Idzorek 2005)
-------------------------------------------------

Step 1 — Prior  (FF6 equilibrium)
    Π = FF6 expected returns from factor betas × factor premia
    (or reverse-optimized from benchmark weights via Π = δΣw)

Step 2 — Views  (Analyst / GK signals)
    For each ticker with a GK view signal, we construct:
        P  : N-row "picking" matrix  (absolute views: P_i = e_i)
        Q  : view expected returns   Q_i = Π_i + α_GK_i
        Ω  : view uncertainty matrix (diagonal)
              Ω_ii = τ × (P_i Σ P_iᵀ)   [proportional to factor uncertainty]

    View strength is modulated by the analyst conviction level:
        Strong Buy → ω_scale = 0.50  (high confidence, tight uncertainty)
        Buy        → ω_scale = 0.75
        Hold       → ω_scale = 1.50  (moderate uncertainty)
        Sell/Exit  → ω_scale = 0.50  (high conviction, short signal)
        Review     → no view (omitted from P)

Step 3 — Posterior  (BL formula)
    Σ_prior = τ × Σ

    Posterior precision:
        M = (Σ_prior)⁻¹ + Pᵀ Ω⁻¹ P

    Posterior mean:
        E[R]_BL = M⁻¹ × [ (Σ_prior)⁻¹ Π + Pᵀ Ω⁻¹ Q ]

    Posterior covariance (including estimation uncertainty):
        Σ_BL = Σ + M⁻¹

Step 4 — Optimize using E[R]_BL and Σ_BL (in optimizer.py)

Parameters sourced from 360HF workbook
---------------------------------------
τ = 0.20   (View Weight — already set in Optimizer sheet)
IC = 0.02  (used to scale GK alpha signal magnitude)
z_Composite = 0.6 × z(Upside) + 0.4 × z(Score)   (GK formula)
α_GK = IC × IdioVol × z_Composite

References
----------
He, G. & Litterman, R. (1999). The Intuition Behind Black-Litterman Model Portfolios.
Idzorek, T. (2005). A Step-by-Step Guide to the Black-Litterman Model.
Qian, E. & Gorman, S. (2001). Conditional Distribution in Portfolio Theory.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

# GK signal → view confidence scalar (ω_scale)
# Lower = tighter uncertainty = stronger view
SIGNAL_OMEGA_SCALE = {
    "Strong Buy": 0.50,
    "Buy":        0.75,
    "Hold":       1.50,
    "Sell":       0.50,
    "Exit":       0.50,
    "Review":     None,   # No view generated
}


@dataclass
class BLResult:
    """Output of the Black-Litterman posterior computation."""
    tickers:      List[str]
    prior:        pd.Series        # Π  — FF6 equilibrium returns
    posterior:    pd.Series        # E[R]_BL
    posterior_cov: pd.DataFrame    # Σ_BL
    view_returns:  pd.Series       # Q (analyst-implied returns)
    n_views:       int
    view_tickers:  List[str]
    posterior_shift: pd.Series     # E[R]_BL − Π (how much views moved returns)


class BlackLitterman:
    """
    Black-Litterman posterior return model for 360HF.

    Parameters
    ----------
    tickers   : list of ticker strings (full universe)
    Sigma     : N×N annualised covariance matrix (from FF6Model)
    prior     : N-vector of equilibrium returns Π (from FF6Model)
    positions : pd.DataFrame with columns: ticker, upside_pct, realized_alpha,
                total_score, gk_signal
    tau       : float — view confidence scalar (default 0.20 from workbook)
    ic        : float — Grinold-Kahn IC (default 0.02 from workbook)
    """

    def __init__(
        self,
        tickers:   List[str],
        Sigma:     pd.DataFrame,
        prior:     pd.Series,
        positions: pd.DataFrame,
        tau:       float = 0.20,
        ic:        float = 0.02,
    ) -> None:
        self.tickers   = tickers
        self.n         = len(tickers)
        self.Sigma     = Sigma.reindex(tickers, axis=0).reindex(tickers, axis=1).values
        self.prior     = prior.reindex(tickers).fillna(0.05).values
        self.positions = positions.set_index("ticker")
        self.tau       = tau
        self.ic        = ic

        # Idiosyncratic volatility from Sigma diagonal
        self.idio_vol = np.sqrt(np.diag(self.Sigma))

    # ------------------------------------------------------------------
    # GK alpha → view returns
    # ------------------------------------------------------------------

    def _compute_gk_alpha(self, ticker: str) -> float:
        """
        GK alpha: α = IC × σ_idio × z_Composite
        z_Composite = 0.6 × z(Upside) + 0.4 × z(Score)

        Returns alpha as annualised decimal (e.g. 0.03 = 3%)
        """
        if ticker not in self.positions.index:
            return 0.0

        pos = self.positions.loc[ticker]
        upside = float(pos.get("upside_pct", 0.0) or 0.0)
        score  = float(pos.get("total_score", 200.0) or 200.0)

        # Cross-sectional z-scores
        all_upsides = pd.to_numeric(
            self.positions["upside_pct"], errors="coerce"
        ).dropna()
        all_scores  = pd.to_numeric(
            self.positions["total_score"], errors="coerce"
        ).dropna()

        z_up_s   = pd.Series(stats.zscore(all_upsides.values), index=all_upsides.index)
        z_sc_s   = pd.Series(stats.zscore(all_scores.values),  index=all_scores.index)
        z_upside = float(z_up_s.get(ticker, 0.0)) if ticker in all_upsides.index else 0.0
        z_score  = float(z_sc_s.get(ticker, 0.0)) if ticker in all_scores.index  else 0.0

        z_composite = 0.6 * z_upside + 0.4 * z_score

        # Ticker index in universe
        idx = self.tickers.index(ticker) if ticker in self.tickers else 0
        sigma_idio = self.idio_vol[idx]

        # GK alpha (annualised)
        alpha = self.ic * sigma_idio * z_composite
        return float(alpha)

    # ------------------------------------------------------------------
    # Build view matrices P, Q, Ω
    # ------------------------------------------------------------------

    def _build_views(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Construct (P, Q, Ω) from GK signals.

        Returns
        -------
        P   : K×N  picking matrix
        Q   : K    view returns
        Omega : K×K diagonal view uncertainty matrix
        view_tickers : K ticker names
        """
        P_rows    = []
        Q_vals    = []
        Omega_diag = []
        view_tickers = []

        for i, ticker in enumerate(self.tickers):
            if ticker not in self.positions.index:
                continue

            signal = str(self.positions.loc[ticker].get("gk_signal", "Review") or "Review")
            omega_scale = SIGNAL_OMEGA_SCALE.get(signal)

            if omega_scale is None:
                continue   # Review — no view generated

            # Absolute view: e_i (one-hot vector)
            p_row = np.zeros(self.n)
            p_row[i] = 1.0

            # View return = FF6 prior + GK alpha
            alpha = self._compute_gk_alpha(ticker)
            q_val = self.prior[i] + alpha

            # View uncertainty: Ω_ii = ω_scale × τ × (p Σ pᵀ)
            # = ω_scale × τ × Σ_ii  (for absolute views)
            omega_ii = omega_scale * self.tau * self.Sigma[i, i]

            P_rows.append(p_row)
            Q_vals.append(q_val)
            Omega_diag.append(omega_ii)
            view_tickers.append(ticker)

        if not P_rows:
            logger.warning("No views generated — returning unconstrained prior")
            return (np.empty((0, self.n)), np.array([]),
                    np.empty((0, 0)), [])

        P     = np.vstack(P_rows)
        Q     = np.array(Q_vals)
        Omega = np.diag(Omega_diag)

        logger.info("Views generated: %d of %d tickers", len(view_tickers), self.n)
        return P, Q, Omega, view_tickers

    # ------------------------------------------------------------------
    # BL posterior computation
    # ------------------------------------------------------------------

    def posterior(self) -> BLResult:
        """
        Compute the Black-Litterman posterior mean and covariance.

        E[R]_BL = M⁻¹ × [(τΣ)⁻¹ Π + Pᵀ Ω⁻¹ Q]
        Σ_BL    = Σ + M⁻¹
        where M = (τΣ)⁻¹ + Pᵀ Ω⁻¹ P

        Returns
        -------
        BLResult
        """
        P, Q, Omega, view_tickers = self._build_views()

        tau_Sigma    = self.tau * self.Sigma
        tau_Sigma_inv = np.linalg.inv(tau_Sigma + 1e-8 * np.eye(self.n))

        if len(view_tickers) == 0:
            # No views: posterior = prior
            mu_bl = self.prior.copy()
            Sigma_bl = self.Sigma + tau_Sigma
        else:
            Omega_inv = np.linalg.inv(Omega + 1e-10 * np.eye(len(Omega)))

            M     = tau_Sigma_inv + P.T @ Omega_inv @ P
            M_inv = np.linalg.inv(M + 1e-10 * np.eye(self.n))

            rhs   = tau_Sigma_inv @ self.prior + P.T @ Omega_inv @ Q
            mu_bl = M_inv @ rhs

            # Posterior covariance (includes estimation uncertainty)
            Sigma_bl = self.Sigma + M_inv

        # Ensure PSD
        min_eig = np.linalg.eigvalsh(Sigma_bl).min()
        if min_eig < 0:
            Sigma_bl += np.eye(self.n) * (abs(min_eig) + 1e-8)

        prior_s   = pd.Series(self.prior,  index=self.tickers, name="Prior (Π)")
        post_s    = pd.Series(mu_bl,        index=self.tickers, name="BL Posterior")
        view_s    = pd.Series(
            {t: self.prior[self.tickers.index(t)] + self._compute_gk_alpha(t)
             for t in view_tickers},
            name="View (Q)"
        )
        cov_df    = pd.DataFrame(Sigma_bl, index=self.tickers, columns=self.tickers)
        shift_s   = (post_s - prior_s).rename("Posterior Shift")

        logger.info(
            "BL posterior | prior mean=%.3f%% | posterior mean=%.3f%% | "
            "max_shift=%.2f%%",
            prior_s.mean() * 100, post_s.mean() * 100, shift_s.abs().max() * 100
        )

        return BLResult(
            tickers=self.tickers,
            prior=prior_s,
            posterior=post_s,
            posterior_cov=cov_df,
            view_returns=view_s,
            n_views=len(view_tickers),
            view_tickers=view_tickers,
            posterior_shift=shift_s,
        )
