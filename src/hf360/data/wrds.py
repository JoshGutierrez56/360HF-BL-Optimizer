"""Bounded WRDS/CRSP market-data adapter for the 360HF optimizer.

The adapter never stores credentials and returns only an in-memory total-return
panel.  Provider rows should be written, if needed, only below ``data/private``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Iterable

import numpy as np
import pandas as pd


DATASETS = {
    "legacy": ("crsp.dsf", "crsp.dsenames"),
    "annual": ("crsp_a_stock.dsf", "crsp_a_stock.dsenames"),
    "quarterly": ("crsp_q_stock.dsf", "crsp_q_stock.dsenames"),
}
_TICKER = re.compile(r"^[A-Z][A-Z0-9.-]{0,11}$")


@dataclass(frozen=True)
class WRDSMarketRequest:
    tickers: tuple[str, ...]
    start: date
    end: date
    dataset: str

    @classmethod
    def create(
        cls,
        tickers: Iterable[str],
        start: str | date,
        end: str | date,
        dataset: str = "legacy",
    ) -> "WRDSMarketRequest":
        clean = tuple(dict.fromkeys(str(t).strip().upper() for t in tickers))
        if not clean or len(clean) > 150:
            raise ValueError("WRDS request requires 1-150 tickers")
        if any(not _TICKER.fullmatch(t) for t in clean):
            raise ValueError("ticker contains unsupported characters")
        start_date = pd.Timestamp(start).date()
        end_date = pd.Timestamp(end).date()
        if start_date > end_date:
            raise ValueError("start must not be after end")
        if (end_date - start_date).days > 365 * 35:
            raise ValueError("WRDS request window is capped at 35 years")
        if dataset not in DATASETS:
            raise ValueError(f"unsupported CRSP dataset: {dataset}")
        return cls(clean, start_date, end_date, dataset)


def build_query(request: WRDSMarketRequest) -> str:
    returns_table, names_table = DATASETS[request.dataset]
    tickers = ", ".join(f"'{ticker}'" for ticker in request.tickers)
    return f"""
        SELECT UPPER(names.ticker) AS ticker,
               daily.date,
               daily.ret,
               daily.dlret
        FROM {returns_table} AS daily
        JOIN {names_table} AS names
          ON daily.permno = names.permno
         AND daily.date BETWEEN names.namedt
                            AND COALESCE(names.nameendt, daily.date)
        WHERE UPPER(names.ticker) IN ({tickers})
          AND daily.date BETWEEN '{request.start.isoformat()}'
                             AND '{request.end.isoformat()}'
        ORDER BY ticker, daily.date
    """.strip()


def normalize_daily_returns(rows: pd.DataFrame) -> pd.DataFrame:
    required = {"ticker", "date", "ret", "dlret"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"CRSP rows missing columns: {sorted(missing)}")
    frame = rows.loc[:, ["ticker", "date", "ret", "dlret"]].copy()
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["ret"] = pd.to_numeric(frame["ret"], errors="coerce")
    frame["dlret"] = pd.to_numeric(frame["dlret"], errors="coerce")
    frame = frame[frame["ret"].notna() | frame["dlret"].notna()]
    if frame.duplicated(["ticker", "date"]).any():
        raise ValueError("duplicate CRSP ticker/date rows")
    frame["total_ret"] = (
        (1.0 + frame["ret"].fillna(0.0))
        * (1.0 + frame["dlret"].fillna(0.0))
        - 1.0
    )
    return frame.sort_values(["ticker", "date"]).reset_index(drop=True)


def connect_wrds():
    try:
        import wrds
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Install requirements-live.txt before using WRDS") from exc
    return wrds.Connection(verbose=False)


def fetch_daily_returns(request: WRDSMarketRequest, connection=None) -> pd.DataFrame:
    owned = connection is None
    db = connection or connect_wrds()
    try:
        rows = db.raw_sql(build_query(request), date_cols=["date"])
        frame = normalize_daily_returns(rows)
        if frame.empty:
            raise ValueError("WRDS returned no usable total-return rows")
        return frame
    finally:
        if owned and hasattr(db, "close"):
            db.close()


def annualized_covariance(
    daily: pd.DataFrame,
    tickers: Iterable[str],
    min_months: int = 24,
) -> pd.DataFrame:
    """Estimate an annualized covariance from compounded monthly returns."""
    frame = normalize_daily_returns(daily) if "total_ret" not in daily else daily.copy()
    frame["month"] = pd.to_datetime(frame["date"]).dt.to_period("M")
    monthly = (
        frame.groupby(["month", "ticker"])["total_ret"]
        .apply(lambda values: (1.0 + values).prod() - 1.0)
        .unstack("ticker")
        .sort_index()
    )
    requested = [str(t).upper() for t in tickers]
    usable = [ticker for ticker in requested if ticker in monthly and monthly[ticker].count() >= min_months]
    if len(usable) < 2:
        raise ValueError(f"fewer than two tickers have {min_months} monthly observations")
    cov = monthly[usable].cov(min_periods=min_months) * 12.0
    cov = cov.dropna(axis=0, how="any").dropna(axis=1, how="any")
    if cov.shape[0] < 2:
        raise ValueError("empirical covariance is incomplete")
    values = cov.values
    min_eigenvalue = float(np.linalg.eigvalsh(values).min())
    if min_eigenvalue < 1e-10:
        values = values + np.eye(len(values)) * (abs(min_eigenvalue) + 1e-10)
    return pd.DataFrame(values, index=cov.index, columns=cov.columns)
