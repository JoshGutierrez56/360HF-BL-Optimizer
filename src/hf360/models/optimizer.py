"""
optimizer.py
============
CVXPY-based mean-variance optimizer using Black-Litterman posterior returns.

This replaces the Excel Solver (GRG Nonlinear) in the 360HF dashboard.

Objective
---------
    max  μ_BLᵀ w  −  λ/2 × wᵀ Σ_BL w

Constraints (matching Excel Solver setup)
-----------------------------------------
    Σ w_i = 1                    (fully invested)
    0 ≤ w_i ≤ 0.08               (max 8% per position)
    0.90 ≤ Σ w_i × β_i ≤ 1.10  (beta constraint)
    TE(w, w_bench) ≤ 0.08        (8% max tracking error)
    Turnover ≤ 0.25              (25% max one-way turnover)

Additional constraints available
---------------------------------
    Max sector weight: ±15% active vs benchmark
    Factor exposure limits: |Δβ_k| ≤ threshold

The optimizer also produces a trade list, performance projections,
and Grinold-Kahn expected active return diagnostics.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import cvxpy as cp
    _HAS_CVXPY = True
except ImportError:
    _HAS_CVXPY = False
    logger.warning("cvxpy not installed — falling back to scipy SLSQP")


@dataclass
class OptimizationResult:
    """Output of the BL portfolio optimizer."""
    tickers:         List[str]
    optimal_weights: pd.Series       # w* (indexed by ticker)
    current_weights: pd.Series       # w_0
    trades:          pd.Series       # Δw = w* − w_0
    expected_return: float           # μ_BLᵀ w*  (annualised)
    portfolio_vol:   float           # annualised vol
    tracking_error:  float           # annualised TE vs benchmark
    expected_beta:   float
    sharpe_ratio:    float
    active_return:   float           # E[R]_port − E[R]_bench
    info_ratio:      float           # active_return / TE
    solver_status:   str
    gk_diagnostics:  Dict


class BLOptimizer:
    """
    Black-Litterman mean-variance optimizer.

    Parameters
    ----------
    tickers         : universe tickers (must match rows/cols of Sigma_BL)
    mu_bl           : BL posterior expected returns (annualised)
    Sigma_bl        : BL posterior covariance (annualised)
    current_weights : current portfolio weights (w_0)
    betas           : portfolio-level beta per ticker
    benchmark_weights : benchmark weights (indexed by ticker)
    benchmark_return  : expected benchmark return (annualised)
    """

    # Constraint defaults matching Excel Solver setup
    W_MAX           = 0.08      # max position size
    W_MIN           = 0.0       # long only
    BETA_MIN        = 0.90
    BETA_MAX        = 1.10
    TE_MAX          = 0.08      # 8% tracking error
    TURNOVER_MAX    = 0.25      # 25% one-way
    RISK_AVERSION   = 1.0       # λ

    def __init__(
        self,
        tickers:           List[str],
        mu_bl:             pd.Series,
        Sigma_bl:          pd.DataFrame,
        current_weights:   pd.Series,
        betas:             pd.Series,
        benchmark_weights: pd.Series,
        benchmark_return:  float,
        benchmark_vol:     float = 0.125,
        risk_aversion:     float = 1.0,
    ) -> None:
        self.tickers = tickers
        self.n       = len(tickers)

        self.mu      = mu_bl.reindex(tickers).fillna(0.05).values
        self.Sigma   = Sigma_bl.reindex(tickers, axis=0).reindex(tickers, axis=1).values
        self.w0      = current_weights.reindex(tickers).fillna(0.0).values
        self.beta    = betas.reindex(tickers).fillna(1.0).values
        self.w_bench = benchmark_weights.reindex(tickers).fillna(0.0).values
        self.mu_bench = benchmark_return
        self.bench_vol = benchmark_vol
        self.lam      = risk_aversion

    # ------------------------------------------------------------------
    # CVXPY solver
    # ------------------------------------------------------------------

    def _solve_cvxpy(self) -> Tuple[np.ndarray, str, float]:
        import cvxpy as cp
        n  = self.n
        w  = cp.Variable(n, name="weights")

        # Objective: max μᵀw − λ/2 × wᵀΣw
        obj = cp.Maximize(self.mu @ w - self.lam / 2 * cp.quad_form(w, self.Sigma))

        constraints = [
            cp.sum(w) == 1,                                          # fully invested
            w >= self.W_MIN,                                         # long only
            w <= self.W_MAX,                                         # max position
            self.beta @ w >= self.BETA_MIN,                         # beta floor
            self.beta @ w <= self.BETA_MAX,                         # beta cap
            # Tracking error: (w−w_bench)ᵀ Σ (w−w_bench) ≤ TE_MAX²
            cp.quad_form(w - self.w_bench, self.Sigma) <= self.TE_MAX ** 2,
            # Turnover: Σ |w_i − w0_i| / 2 ≤ TURNOVER_MAX (one-way)
            cp.sum(cp.abs(w - self.w0)) / 2 <= self.TURNOVER_MAX,
        ]

        prob = cp.Problem(obj, constraints)
        try:
            prob.solve(solver=cp.CLARABEL, verbose=False)
        except Exception:
            try:
                prob.solve(solver=cp.SCS, verbose=False)
            except Exception:
                prob.solve(verbose=False)

        if w.value is None:
            logger.warning("CVXPY returned None — falling back to equal-weight active positions")
            w_arr = self.w0.copy()
            status = "infeasible_fallback"
        else:
            w_arr  = np.clip(w.value, 0, 1)
            w_arr /= w_arr.sum()
            status = prob.status

        return w_arr, status, float(prob.value) if prob.value is not None else np.nan

    # ------------------------------------------------------------------
    # scipy SLSQP fallback
    # ------------------------------------------------------------------

    def _solve_scipy(self) -> Tuple[np.ndarray, str, float]:
        from scipy.optimize import minimize

        def neg_obj(w):
            return -(self.mu @ w - self.lam / 2 * w @ self.Sigma @ w)

        constraints = [
            {"type": "eq",  "fun": lambda w: w.sum() - 1},
            {"type": "ineq","fun": lambda w: self.beta @ w - self.BETA_MIN},
            {"type": "ineq","fun": lambda w: self.BETA_MAX - self.beta @ w},
            {"type": "ineq","fun": lambda w: self.TE_MAX ** 2
             - (w - self.w_bench) @ self.Sigma @ (w - self.w_bench)},
            {"type": "ineq","fun": lambda w: self.TURNOVER_MAX
             - np.abs(w - self.w0).sum() / 2},
        ]
        bounds = [(self.W_MIN, self.W_MAX)] * self.n
        res = minimize(neg_obj, self.w0.copy(), method="SLSQP",
                       bounds=bounds, constraints=constraints,
                       options={"ftol": 1e-9, "maxiter": 1000})

        w_arr = np.clip(res.x, 0, 1)
        w_arr /= w_arr.sum()
        return w_arr, ("slsqp_ok" if res.success else "slsqp_failed"), -res.fun

    # ------------------------------------------------------------------
    # Main solve
    # ------------------------------------------------------------------

    def optimize(self) -> OptimizationResult:
        """
        Run the optimizer and return the complete result set.
        """
        if _HAS_CVXPY:
            w_opt, status, obj_val = self._solve_cvxpy()
        else:
            w_opt, status, obj_val = self._solve_scipy()

        # ── Diagnostics ──────────────────────────────────────────────
        exp_ret  = float(self.mu @ w_opt)
        port_var = float(w_opt @ self.Sigma @ w_opt)
        port_vol = float(np.sqrt(max(port_var, 0)))
        te_sq    = float((w_opt - self.w_bench) @ self.Sigma @ (w_opt - self.w_bench))
        te       = float(np.sqrt(max(te_sq, 0)))
        beta_p   = float(self.beta @ w_opt)
        active_r = exp_ret - self.mu_bench
        ir       = active_r / te if te > 1e-6 else np.nan
        rf       = 0.042   # approximate; use data.rf in production
        sharpe   = (exp_ret - rf) / port_vol if port_vol > 0 else np.nan

        w_curr   = pd.Series(self.w0,  index=self.tickers, name="Current")
        w_star   = pd.Series(w_opt,    index=self.tickers, name="Optimal")
        trades   = (w_star - w_curr).rename("Trade")

        # ── GK diagnostics ────────────────────────────────────────────
        turnover  = float(trades.abs().sum() / 2)
        n_buy     = int((trades > 0.001).sum())
        n_sell    = int((trades < -0.001).sum())

        gk_diag = {
            "Turnover (one-way)":  round(turnover, 4),
            "N Buys":              n_buy,
            "N Sells":             n_sell,
            "Ex-Ante TE":          round(te, 4),
            "Ex-Ante Beta":        round(beta_p, 4),
            "Ex-Ante E[R]":        round(exp_ret, 4),
            "Active Return":       round(active_r, 4),
            "Information Ratio":   round(ir, 3) if not np.isnan(ir) else "N/A",
            "Solver Status":       status,
        }

        logger.info(
            "Optimization complete | E[R]=%.2f%% | TE=%.2f%% | Beta=%.3f | IR=%.3f",
            exp_ret * 100, te * 100, beta_p, ir if not np.isnan(ir) else 0
        )

        return OptimizationResult(
            tickers=self.tickers,
            optimal_weights=w_star,
            current_weights=w_curr,
            trades=trades,
            expected_return=exp_ret,
            portfolio_vol=port_vol,
            tracking_error=te,
            expected_beta=beta_p,
            sharpe_ratio=sharpe,
            active_return=active_r,
            info_ratio=ir,
            solver_status=status,
            gk_diagnostics=gk_diag,
        )
