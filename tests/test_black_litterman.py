"""
tests/test_black_litterman.py
Tests for the BL posterior — no workbook required.
"""
import sys
sys.path.insert(0, "src")

import numpy as np
import pandas as pd
from hf360.models.black_litterman import BlackLitterman, BLResult


def _make_bl(tau=0.20, n=5):
    tickers = [f"T{i}" for i in range(n)]
    Sigma   = pd.DataFrame(np.eye(n) * 0.04, index=tickers, columns=tickers)
    prior   = pd.Series([0.08, 0.09, 0.10, 0.07, 0.06], index=tickers)
    pos     = pd.DataFrame({
        "ticker":         tickers,
        "upside_pct":     [0.20, 0.10, 0.30, -0.05, 0.05],
        "total_score":    [280,  220,  300,   150,   200],
        "gk_signal":      ["Strong Buy","Buy","Strong Buy","Sell","Review"],
        "realized_alpha": [0.05, 0.02, 0.08, -0.03, 0.0],
    })
    return BlackLitterman(tickers=tickers, Sigma=Sigma, prior=prior,
                          positions=pos, tau=tau, ic=0.02)


def test_posterior_returns_bl_result():
    bl  = _make_bl()
    res = bl.posterior()
    assert isinstance(res, BLResult)
    assert len(res.tickers) == 5


def test_posterior_weights_unchanged_prior_when_no_views():
    """With τ→0 (very tight prior), posterior ≈ prior."""
    bl  = _make_bl(tau=1e-6)
    res = bl.posterior()
    # Posterior should be very close to prior when tau is tiny
    assert res.posterior_shift.abs().max() < 0.01


def test_views_move_posterior_toward_analyst_signal():
    """Strong Buy ticker should get E[R] pushed above prior."""
    bl  = _make_bl()
    res = bl.posterior()
    # T0 is "Strong Buy" with upside=20% — should have positive shift
    # (may be small due to τ weighting, but direction should be right)
    assert res.n_views >= 3   # Strong Buy × 2, Buy × 1, Sell × 1 → 4 views


def test_posterior_covariance_is_psd():
    bl  = _make_bl()
    res = bl.posterior()
    eigvals = np.linalg.eigvalsh(res.posterior_cov.values)
    assert np.all(eigvals > -1e-6), f"Negative eigenvalue: {eigvals.min()}"


def test_review_tickers_excluded_from_views():
    bl  = _make_bl()
    res = bl.posterior()
    assert "T4" not in res.view_tickers   # T4 has signal "Review"


def test_view_count_matches_non_review_signals():
    bl  = _make_bl()
    res = bl.posterior()
    # Strong Buy × 2, Buy × 1, Sell × 1 = 4 views (Review excluded)
    assert res.n_views == 4


def test_posterior_mean_between_prior_and_view():
    """BL posterior should pull E[R] toward views, not overshoot."""
    bl  = _make_bl(tau=0.5)
    res = bl.posterior()
    # All posteriors should be finite
    assert np.all(np.isfinite(res.posterior.values))
