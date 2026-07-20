"""
tests/test_brinson.py
Tests for Brinson-Fachler and factor attribution — no workbook required.
"""
import sys
sys.path.insert(0, "src")

import numpy as np
import pandas as pd
from hf360.attribution.brinson import BrinsonAttributor


def _make_attributor():
    tickers = ["AAPL","MSFT","JPM","JNJ","XOM","GE","WMT"]
    w_p = pd.Series([0.20, 0.15, 0.12, 0.10, 0.08, 0.20, 0.15], index=tickers)
    w_b = pd.Series([0.18, 0.18, 0.10, 0.12, 0.10, 0.18, 0.14], index=tickers)
    r_p = pd.Series([0.25, 0.18, 0.15, 0.08, 0.12, 0.20, 0.10], index=tickers)

    sector_map = pd.Series({
        "AAPL":"Information Technology","MSFT":"Information Technology",
        "JPM":"Financials","JNJ":"Health Care","XOM":"Energy",
        "GE":"Industrials","WMT":"Consumer Staples",
    })
    beta_map = {"β_MKT":1.0,"β_SMB":0.0,"β_HML":0.0,"β_RMW":0.0,"β_CMA":0.0,"β_MOM":0.0}
    fb = pd.DataFrame([{"ticker": t, **beta_map} for t in tickers])
    premia = pd.Series({"Mkt-RF":0.05,"SMB":0.0025,"HML":0.025,"RMW":0.035,"CMA":0.0058,"MOM":0.04})

    bench_sector_rets = pd.Series({
        "Information Technology": 0.20, "Financials": 0.15, "Health Care": 0.10,
        "Energy": 0.12, "Industrials": 0.18, "Consumer Staples": 0.09,
    })

    return BrinsonAttributor(
        portfolio_weights=w_p, benchmark_weights=w_b,
        portfolio_returns=r_p, benchmark_return=0.15,
        sector_map=sector_map, factor_betas=fb, factor_premia=premia,
    ), bench_sector_rets


def test_sector_attribution_returns_dataframe():
    attr, bsr = _make_attributor()
    df = attr.sector_attribution(bsr)
    assert isinstance(df, pd.DataFrame)
    assert "allocation" in df.columns and "selection" in df.columns


def test_total_row_present():
    attr, bsr = _make_attributor()
    df = attr.sector_attribution(bsr)
    assert "TOTAL" in df["sector"].values


def test_allocation_plus_selection_equals_total():
    attr, bsr = _make_attributor()
    df = attr.sector_attribution(bsr)
    non_total = df[df["sector"] != "TOTAL"]
    np.testing.assert_allclose(
        non_total["allocation"] + non_total["selection"],
        non_total["total"],
        atol=1e-10,
    )


def test_zero_active_weight_gives_zero_allocation():
    """If w_p = w_b for all sectors, allocation effect must be zero."""
    tickers = ["A", "B"]
    w = pd.Series([0.5, 0.5], index=tickers)
    r = pd.Series([0.10, 0.20], index=tickers)
    sm = pd.Series({"A":"Tech","B":"Finance"})
    fb = pd.DataFrame([{"ticker":"A","β_MKT":1.0,"β_SMB":0,"β_HML":0,"β_RMW":0,"β_CMA":0,"β_MOM":0},
                       {"ticker":"B","β_MKT":1.0,"β_SMB":0,"β_HML":0,"β_RMW":0,"β_CMA":0,"β_MOM":0}])
    premia = pd.Series({"Mkt-RF":0.05,"SMB":0.0,"HML":0.0,"RMW":0.0,"CMA":0.0,"MOM":0.0})
    attr = BrinsonAttributor(w, w, r, 0.15, sm, fb, premia)
    df = attr.sector_attribution()
    non_total = df[df["sector"] != "TOTAL"]
    np.testing.assert_allclose(non_total["allocation"].values, 0.0, atol=1e-10)


def test_factor_attribution_has_all_ff6_factors():
    attr, _ = _make_attributor()
    df = attr.factor_attribution(realised_active_return=0.02)
    factors = df["factor"].tolist()
    for f in ["Mkt-RF","SMB","HML","RMW","CMA","MOM"]:
        assert f in factors


def test_factor_total_plus_specific_matches_active():
    attr, _ = _make_attributor()
    active = 0.03
    df = attr.factor_attribution(realised_active_return=active)
    total_row = df[df["factor"] == "TOTAL"]["contribution"].iloc[0]
    np.testing.assert_allclose(total_row, active * 100, atol=1e-6)


def test_full_attribution_returns_tuple():
    attr, bsr = _make_attributor()
    result = attr.full_attribution(bsr, realised_active_return=0.02)
    assert isinstance(result, tuple) and len(result) == 2
