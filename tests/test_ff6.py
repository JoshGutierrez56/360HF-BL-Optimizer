"""
tests/test_ff6.py
Tests for FF6 covariance model — no workbook required.
"""
import sys
sys.path.insert(0, "src")

import numpy as np
import pandas as pd
from hf360.data.loader import PortfolioData, FACTORS
from hf360.models.ff6  import FF6Model


def _make_data(n=5):
    tickers = [f"T{i}" for i in range(n)]
    positions = pd.DataFrame({
        "ticker":         tickers,
        "weight":         [0.25, 0.20, 0.20, 0.20, 0.15],
        "active_wt":      [0.05, 0.00, 0.00, 0.00,-0.05],
        "upside_pct":     [0.15, 0.10, 0.08, 0.05, 0.20],
        "realized_alpha": [0.02, 0.01,-0.01,-0.02, 0.03],
        "total_score":    [260, 220, 200, 190, 280],
        "gk_signal":      ["Strong Buy","Buy","Review","Review","Strong Buy"],
        "beta":           [1.1, 1.0, 0.9, 0.8, 1.2],
    })
    beta_vals = np.array([
        [1.0, 0.1, 0.2, 0.1, 0.0, 0.1],
        [0.9,-0.1, 0.3, 0.2,-0.1, 0.0],
        [1.1, 0.0,-0.2, 0.3, 0.1,-0.1],
        [0.8, 0.2, 0.1, 0.0, 0.2, 0.2],
        [1.2,-0.2, 0.4,-0.1,-0.2, 0.3],
    ])
    fb = pd.DataFrame(beta_vals, columns=["β_MKT","β_SMB","β_HML","β_RMW","β_CMA","β_MOM"])
    fb.insert(0, "ticker", tickers)
    fb["er_factor"] = [0.09, 0.10, 0.08, 0.07, 0.11]
    fb["er_total"]  = [0.10, 0.11, 0.08, 0.07, 0.12]

    factor_premia = pd.Series({"Mkt-RF":0.05,"SMB":0.0025,"HML":0.025,"RMW":0.035,"CMA":0.0058,"MOM":0.04})
    cov_data = np.diag([0.0308, 0.0130, 0.0235, 0.0080, 0.0100, 0.0200])
    factor_cov = pd.DataFrame(cov_data, index=FACTORS, columns=FACTORS)

    # Minimal monthly factor returns
    np.random.seed(42)
    dates = pd.date_range("2020-01", periods=48, freq="MS")
    fret  = pd.DataFrame(np.random.normal(0, 0.04, (48, 7)),
                         index=dates, columns=FACTORS + ["RF"])

    return PortfolioData(
        positions=positions, factor_betas=fb, factor_premia=factor_premia,
        rf=0.042, factor_returns=fret, factor_cov=factor_cov,
        benchmark_return=0.093, benchmark_vol=0.125,
    )


def test_covariance_shape():
    data  = _make_data()
    model = FF6Model(data)
    Sigma = model.covariance_matrix()
    assert Sigma.shape == (5, 5)


def test_covariance_is_symmetric():
    data  = _make_data()
    model = FF6Model(data)
    Sigma = model.covariance_matrix().values
    np.testing.assert_allclose(Sigma, Sigma.T, atol=1e-10)


def test_covariance_is_psd():
    data    = _make_data()
    model   = FF6Model(data)
    Sigma   = model.covariance_matrix().values
    eigvals = np.linalg.eigvalsh(Sigma)
    assert np.all(eigvals > -1e-8), f"Min eigenvalue: {eigvals.min()}"


def test_equilibrium_returns_indexed_by_tickers():
    data  = _make_data()
    model = FF6Model(data)
    pi    = model.equilibrium_returns()
    assert set(pi.index) == set(model.tickers)


def test_equilibrium_returns_all_positive():
    data  = _make_data()
    model = FF6Model(data)
    pi    = model.equilibrium_returns()
    # All tickers should have positive expected returns (RF ≈ 4.2%)
    assert (pi > 0).all(), f"Negative equilibrium return: {pi[pi<=0]}"


def test_factor_expected_return_decomposition():
    data  = _make_data()
    model = FF6Model(data)
    w     = pd.Series(data.positions.set_index("ticker")["weight"])
    decomp = model.factor_expected_return(w)
    assert "Mkt-RF" in decomp.index
    assert "RF" in decomp.index
    assert np.isfinite(decomp.values).all()
