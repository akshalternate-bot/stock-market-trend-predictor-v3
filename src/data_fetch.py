"""
Data fetching module — always pulls the latest available market data.
No hardcoded date ranges; training windows are relative to today.
"""

import os
import time
import logging
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (override via environment variables if needed)
# ---------------------------------------------------------------------------
DEFAULT_TRAINING_YEARS = int(os.getenv("STP_TRAINING_YEARS", 5))   # lookback for training
DEFAULT_PREDICT_DAYS   = int(os.getenv("STP_PREDICT_DAYS",  300))  # lookback for prediction
CACHE_DIR              = os.getenv("STP_DATA_DIR", "data")
CACHE_MAX_AGE_HOURS    = float(os.getenv("STP_CACHE_HOURS", 4))    # refresh after N hours
MAX_RETRIES            = 3
RETRY_DELAY_SECONDS    = 5


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cache_path(ticker: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{ticker.upper()}_data.csv")


def _cache_is_fresh(path: str) -> bool:
    """Return True if the cache file exists and is younger than CACHE_MAX_AGE_HOURS."""
    if not os.path.exists(path):
        return False
    age_hours = (time.time() - os.path.getmtime(path)) / 3600
    return age_hours < CACHE_MAX_AGE_HOURS


def _download(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download OHLCV data from yfinance with retry logic."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = yf.download(ticker, start=start, end=end,
                             interval="1d", progress=False, auto_adjust=True)
            if df is None or df.empty:
                raise ValueError(f"yfinance returned empty DataFrame for {ticker}")

            # Flatten MultiIndex columns that yfinance sometimes returns
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] for col in df.columns]

            # Ensure standard OHLCV column names
            df.index.name = "Date"
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df.dropna(inplace=True)
            return df

        except Exception as exc:
            logger.warning("Attempt %d/%d failed for %s: %s",
                           attempt, MAX_RETRIES, ticker, exc)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

    raise RuntimeError(f"Failed to download data for {ticker} after {MAX_RETRIES} attempts")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_stock_data(
    ticker: str,
    start_date: str | None = None,
    end_date: str | None = None,
    years: int = DEFAULT_TRAINING_YEARS,
    force_refresh: bool = False,
) -> str:
    """
    Fetch historical OHLCV data and cache it to disk.

    Parameters
    ----------
    ticker        : Stock ticker symbol (e.g. "AAPL").
    start_date    : ISO date string.  Defaults to `years` ago from today.
    end_date      : ISO date string.  Defaults to today.
    years         : Training window in years (used only when start_date is None).
    force_refresh : Skip cache even if fresh.

    Returns
    -------
    Path to the saved CSV file.
    """
    ticker = ticker.upper()
    path   = _cache_path(ticker)

    today = datetime.utcnow().date()

    # Resolve date range
    resolved_end   = end_date   or today.isoformat()
    resolved_start = start_date or (today - timedelta(days=years * 365)).isoformat()

    # Serve from cache if fresh and not forcing refresh
    if not force_refresh and _cache_is_fresh(path):
        logger.info("Cache hit for %s (<%g h old) — skipping download.", ticker, CACHE_MAX_AGE_HOURS)
        return path

    logger.info("Fetching %s from %s to %s …", ticker, resolved_start, resolved_end)
    df = _download(ticker, resolved_start, resolved_end)

    df.to_csv(path)
    logger.info("Saved %d rows to %s", len(df), path)
    return path


def fetch_latest_data(ticker: str, days: int = DEFAULT_PREDICT_DAYS) -> pd.DataFrame:
    """
    Convenience wrapper used by the prediction pipeline.
    Always pulls the most recent `days` calendar days of data
    (forces a refresh if the cache is stale).

    Returns a DataFrame (not a path) ready for feature engineering.
    """
    ticker = ticker.upper()
    today  = datetime.utcnow().date()
    start  = (today - timedelta(days=days)).isoformat()
    end    = today.isoformat()

    path = _cache_path(ticker)
    # Prediction always needs up-to-date data
    force = not _cache_is_fresh(path)

    fetch_stock_data(ticker, start_date=start, end_date=end, force_refresh=force)

    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(inplace=True)

    if df.empty:
        raise ValueError(f"No usable data returned for {ticker}")

    # Sanity-check: warn if the most recent row is more than 5 trading days old
    last_date = df.index[-1].date()
    lag_days  = (today - last_date).days
    if lag_days > 7:
        logger.warning(
            "Most recent data for %s is %d days old (%s). "
            "Market may be closed or data unavailable.",
            ticker, lag_days, last_date,
        )

    logger.info("Loaded %d rows for %s (latest: %s)", len(df), ticker, last_date)
    return df


def get_data_info(ticker: str) -> dict:
    """Return metadata about the cached data for a ticker."""
    path = _cache_path(ticker.upper())
    if not os.path.exists(path):
        return {"cached": False}

    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    age_hours = (time.time() - os.path.getmtime(path)) / 3600
    return {
        "cached":     True,
        "path":       path,
        "rows":       len(df),
        "start":      str(df.index[0].date()) if not df.empty else None,
        "end":        str(df.index[-1].date()) if not df.empty else None,
        "age_hours":  round(age_hours, 2),
        "is_fresh":   age_hours < CACHE_MAX_AGE_HOURS,
    }
