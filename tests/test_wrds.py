import pandas as pd
import pytest

from hf360.data.wrds import WRDSMarketRequest, annualized_covariance, build_query, normalize_daily_returns


def test_query_is_bounded_and_allowlisted():
    request = WRDSMarketRequest.create(["AAPL", "MSFT"], "2020-01-01", "2021-01-01")
    query = build_query(request)
    assert "crsp.dsf" in query
    assert "'AAPL', 'MSFT'" in query
    assert "2020-01-01" in query and "2021-01-01" in query


def test_query_rejects_untrusted_ticker():
    with pytest.raises(ValueError):
        WRDSMarketRequest.create(["AAPL'); DROP TABLE X;--"], "2020-01-01", "2021-01-01")


def test_delisting_return_and_covariance():
    dates = pd.bdate_range("2020-01-01", periods=520)
    rows = []
    for index, ticker in enumerate(["AAPL", "MSFT"]):
        for i, day in enumerate(dates):
            rows.append({
                "ticker": ticker,
                "date": day,
                "ret": 0.0002 + index * 0.0001 + (i % 7) * 0.00001,
                "dlret": -0.50 if ticker == "MSFT" and i == len(dates) - 1 else None,
            })
    frame = normalize_daily_returns(pd.DataFrame(rows))
    assert frame.iloc[-1]["total_ret"] == pytest.approx(-0.4998, rel=1e-3)
    covariance = annualized_covariance(frame, ["AAPL", "MSFT"])
    assert covariance.shape == (2, 2)
    assert (covariance.values.diagonal() >= 0).all()
