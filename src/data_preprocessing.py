"""
Data preprocessing — load, clean, and validate stock CSVs.
No hardcoded date ranges; all windows are relative to the data itself.
"""

import logging

import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)

# Minimum rows required before we attempt to engineer features
MIN_ROWS_REQUIRED = 60


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def load_and_clean(data_path: str) -> pd.DataFrame:
    """
    Load a CSV written by data_fetch.fetch_stock_data and return a clean
    DataFrame with a DatetimeIndex and numeric OHLCV columns.

    Raises ValueError if the file is missing or yields too few rows.
    """
    try:
        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Data file not found: {data_path}. "
            "Run fetch_stock_data() first."
        )

    # Flatten MultiIndex columns (yfinance quirk)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    # Keep only the standard OHLCV columns (drop any extras)
    ohlcv = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if len(ohlcv) < 5:
        raise ValueError(
            f"Expected OHLCV columns, found: {list(df.columns)}"
        )
    df = df[ohlcv].copy()

    # Coerce to numeric, drop un-parseable rows
    for col in ohlcv:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df.dropna(inplace=True)
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d rows with NaN values.", dropped)

    # Remove rows where price/volume is zero or negative (bad data)
    mask = (df["Close"] > 0) & (df["Volume"] >= 0)
    invalid = (~mask).sum()
    if invalid:
        logger.warning("Removing %d rows with non-positive Close/Volume.", invalid)
    df = df[mask]

    if len(df) < MIN_ROWS_REQUIRED:
        raise ValueError(
            f"Only {len(df)} clean rows available — need at least {MIN_ROWS_REQUIRED}. "
            "Try extending the date range."
        )

    df.sort_index(inplace=True)
    logger.info("Loaded %d clean rows spanning %s → %s",
                len(df), df.index[0].date(), df.index[-1].date())
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lightweight feature engineering used by the legacy pipeline.
    (Full feature engineering lives in feature_engineering.FeatureEngineer.)

    All rolling windows use the data that is actually present — no assumption
    about specific calendar dates.
    """
    df = df.copy()

    # Flatten MultiIndex if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    # Coerce OHLCV
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            if df[col].ndim > 1:
                df[col] = df[col].iloc[:, 0]
            df[col] = pd.to_numeric(df[col], errors="coerce")

    close = pd.Series(df["Close"].values, index=df.index)

    # Returns and moving averages
    df["Return"]     = df["Close"].pct_change()
    df["SMA_10"]     = df["Close"].rolling(10).mean()
    df["SMA_50"]     = df["Close"].rolling(50).mean()
    df["EMA_10"]     = df["Close"].ewm(span=10, adjust=False).mean()
    df["Volatility"] = df["Return"].rolling(10).std()

    # Momentum indicators
    df["RSI"]         = ta.momentum.RSIIndicator(close, window=14).rsi()
    _macd             = ta.trend.MACD(close)
    df["MACD"]        = _macd.macd()
    df["MACD_Signal"] = _macd.macd_signal()

    # Target: 1 if next-day close is higher, else 0
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    df.dropna(inplace=True)
    return df


def validate_dataframe(df: pd.DataFrame, context: str = "") -> pd.DataFrame:
    """
    Final sanity checks before a DataFrame enters model training or prediction.
    Logs warnings for suspicious conditions but only raises on fatal issues.
    """
    tag = f"[{context}] " if context else ""

    # Check for NaN
    nan_cols = df.columns[df.isnull().any()].tolist()
    if nan_cols:
        logger.warning("%sNaN values found in columns: %s — dropping affected rows.", tag, nan_cols)
        df = df.dropna(subset=nan_cols)

    # Check for infinite values
    num_df = df.select_dtypes(include=[np.number])
    inf_mask = np.isinf(num_df).any(axis=1)
    if inf_mask.any():
        logger.warning("%s%d rows with infinite values removed.", tag, inf_mask.sum())
        df = df[~inf_mask]

    if df.empty:
        raise ValueError(f"{tag}DataFrame is empty after validation.")

    # Warn if index is not monotonically increasing (time-series assumption)
    if not df.index.is_monotonic_increasing:
        logger.warning("%sIndex is not sorted — sorting now.", tag)
        df = df.sort_index()

    return df
