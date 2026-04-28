"""
Price band training pipeline - predicts next-day High and Low prices.

Usage
-----
  python src/train_band.py AAPL
  python src/train_band.py AAPL --model lightgbm
  python src/train_band.py AAPL --model random_forest --years 3
  python src/train_band.py AAPL --force-refresh
  python src/train_band.py --tickers AAPL MSFT NVDA TSLA AMZN META GOOGL AMD
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_fetch import DEFAULT_TRAINING_YEARS, fetch_stock_data
from data_preprocessing import load_and_clean, validate_dataframe
from feature_engineering import FeatureEngineer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BAND_MODEL_DIR = "model"
MULTI_STOCK_BAND_MODEL = "multi_stock_band_model.pkl"


def create_band_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Append next-day High and Low return targets relative to the current close."""
    df = df.copy()
    next_high = df["High"].shift(-1)
    next_low = df["Low"].shift(-1)
    df["Next_High_Return"] = (next_high / df["Close"]) - 1.0
    df["Next_Low_Return"] = (next_low / df["Close"]) - 1.0
    df.dropna(inplace=True)
    return df


def _build_lgbm() -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=500,
        learning_rate=0.01,
        max_depth=8,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.05,
        reg_lambda=0.05,
        random_state=42,
        verbose=-1,
    )


def _build_rf() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=400,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )


def _get_model(model_type: str):
    if model_type == "lightgbm":
        return _build_lgbm()
    if model_type == "random_forest":
        return _build_rf()
    raise ValueError(f"Unsupported model type: {model_type}. Choose 'lightgbm' or 'random_forest'.")


def _evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray, close_prices: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    avg_close = float(np.mean(close_prices))
    mae_pct = mae / avg_close * 100

    print(f"\n  [{name}]")
    print(f"    MAE  : ${mae:.4f}  ({mae_pct:.2f}% of avg close)")
    print(f"    RMSE : ${rmse:.4f}")
    print(f"    MAPE : {mape:.2f}%")
    return {"mae": mae, "rmse": rmse, "mape": mape}


def _load_feature_frame(ticker: str, years: int, force_refresh: bool) -> pd.DataFrame:
    path = fetch_stock_data(ticker, years=years, force_refresh=force_refresh)
    df = load_and_clean(path)
    df = validate_dataframe(df, context=f"post-load-{ticker}")

    engineer = FeatureEngineer()
    df_feat = engineer.engineer_features(df)
    df_feat = df_feat.copy()
    df_feat["High"] = df.loc[df_feat.index, "High"]
    df_feat["Low"] = df.loc[df_feat.index, "Low"]
    df_feat["Ticker_Code"] = ticker
    df_feat = create_band_targets(df_feat)
    df_feat = validate_dataframe(df_feat, context=f"post-targets-{ticker}")
    return df_feat


def train_band_model(
    ticker: str,
    model_type: str = "lightgbm",
    years: int = DEFAULT_TRAINING_YEARS,
    force_refresh: bool = False,
) -> str:
    """Train and save a next-day price-band model for one ticker."""
    ticker = ticker.upper()
    print("=" * 60)
    print("PRICE BAND MODEL - TRAINING")
    print("=" * 60)
    print(f"  Ticker       : {ticker}")
    print(f"  Model        : {model_type}")
    print(f"  Training yrs : {years}")
    print("=" * 60)

    print("\n[1/5] Fetching stock data...")
    path = fetch_stock_data(ticker, years=years, force_refresh=force_refresh)
    df = load_and_clean(path)
    df = validate_dataframe(df, context="post-load")
    print(f"  {len(df)} clean rows  |  {df.index[0].date()} -> {df.index[-1].date()}")

    print("\n[2/5] Engineering features...")
    engineer = FeatureEngineer()
    df_feat = engineer.engineer_features(df)
    df_feat = df_feat.copy()
    df_feat["High"] = df.loc[df_feat.index, "High"]
    df_feat["Low"] = df.loc[df_feat.index, "Low"]

    print("\n[3/5] Creating band targets (next-day High and Low)...")
    df_feat = create_band_targets(df_feat)
    df_feat = validate_dataframe(df_feat, context="post-targets")
    print(f"  Rows after target shift : {len(df_feat)}")

    feature_cols = [
        c for c in df_feat.columns
        if c not in ("Target", "Next_High", "Next_Low", "Next_High_Return", "Next_Low_Return")
    ]
    print(f"  Features used           : {len(feature_cols)}")

    print("\n[4/5] Splitting and training...")
    X = df_feat[feature_cols]
    y_high = df_feat["Next_High_Return"]
    y_low = df_feat["Next_Low_Return"]
    close = df_feat["Close"].values

    X_train, X_test, yh_train, yh_test, yl_train, yl_test, _, c_test = train_test_split(
        X, y_high, y_low, close, test_size=0.2, shuffle=False
    )
    print(f"  Train : {len(X_train)} rows  |  Test : {len(X_test)} rows")

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    print(f"\n  Training {model_type} model for Next_High...")
    high_model = _get_model(model_type)
    high_model.fit(X_train_scaled, yh_train)

    print(f"  Training {model_type} model for Next_Low...")
    low_model = _get_model(model_type)
    low_model.fit(X_train_scaled, yl_train)

    print("\n[5/5] Evaluating...")
    pred_high_prices = c_test * (1.0 + high_model.predict(X_test_scaled))
    pred_low_prices = c_test * (1.0 + low_model.predict(X_test_scaled))
    true_high_prices = c_test * (1.0 + yh_test.values)
    true_low_prices = c_test * (1.0 + yl_test.values)
    _evaluate("Next_High", true_high_prices, pred_high_prices, c_test)
    _evaluate("Next_Low", true_low_prices, pred_low_prices, c_test)

    output_path = os.path.join(BAND_MODEL_DIR, f"{ticker}_band_model.pkl")
    os.makedirs(BAND_MODEL_DIR, exist_ok=True)
    joblib.dump(
        {
            "ticker": ticker,
            "model_type": model_type,
            "high_model": high_model,
            "low_model": low_model,
            "scaler": scaler,
            "feature_cols": feature_cols,
            "target_mode": "close_relative_return",
        },
        output_path,
    )

    print("\n" + "=" * 60)
    print("BAND MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Model saved : {output_path}")
    print("\n  Run predictions with:")
    print(f"    python src/predict_band.py {ticker}")
    print("=" * 60)
    return output_path


def train_multi_stock_band_model(
    tickers: list[str],
    model_type: str = "lightgbm",
    years: int = DEFAULT_TRAINING_YEARS,
    force_refresh: bool = False,
    output_name: str = MULTI_STOCK_BAND_MODEL,
) -> str:
    """Train one shared band model across multiple stocks."""
    tickers = [t.upper() for t in tickers]
    ticker_code_map = {ticker: idx for idx, ticker in enumerate(tickers)}

    print("=" * 60)
    print("MULTI-STOCK PRICE BAND MODEL - TRAINING")
    print("=" * 60)
    print(f"  Tickers      : {', '.join(tickers)}")
    print(f"  Model        : {model_type}")
    print(f"  Training yrs : {years}")
    print("=" * 60)

    frames = []
    print("\n[1/5] Fetching stock data...")
    for ticker in tickers:
        print(f"  Loading {ticker}...")
        frame = _load_feature_frame(ticker, years=years, force_refresh=force_refresh)
        frame["Ticker_Code"] = ticker_code_map[ticker]
        frames.append(frame)
        print(f"    {len(frame)} rows ready")

    if not frames:
        raise ValueError("No data available for any ticker.")

    print("\n[2/5] Combining datasets...")
    df_feat = pd.concat(frames, axis=0).sort_index()
    df_feat = validate_dataframe(df_feat, context="multi-stock-combined")
    print(f"  Combined rows : {len(df_feat)}")

    print("\n[3/5] Preparing features...")
    feature_cols = [
        c for c in df_feat.columns
        if c not in ("Target", "Next_High", "Next_Low", "Next_High_Return", "Next_Low_Return")
    ]
    print(f"  Features used : {len(feature_cols)}")

    print("\n[4/5] Splitting and training...")
    X = df_feat[feature_cols]
    y_high = df_feat["Next_High_Return"]
    y_low = df_feat["Next_Low_Return"]
    close = df_feat["Close"].values

    X_train, X_test, yh_train, yh_test, yl_train, yl_test, _, c_test = train_test_split(
        X, y_high, y_low, close, test_size=0.2, shuffle=False
    )
    print(f"  Train : {len(X_train)} rows  |  Test : {len(X_test)} rows")

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    print(f"\n  Training {model_type} model for Next_High...")
    high_model = _get_model(model_type)
    high_model.fit(X_train_scaled, yh_train)

    print(f"  Training {model_type} model for Next_Low...")
    low_model = _get_model(model_type)
    low_model.fit(X_train_scaled, yl_train)

    print("\n[5/5] Evaluating...")
    pred_high_prices = c_test * (1.0 + high_model.predict(X_test_scaled))
    pred_low_prices = c_test * (1.0 + low_model.predict(X_test_scaled))
    true_high_prices = c_test * (1.0 + yh_test.values)
    true_low_prices = c_test * (1.0 + yl_test.values)
    _evaluate("Next_High", true_high_prices, pred_high_prices, c_test)
    _evaluate("Next_Low", true_low_prices, pred_low_prices, c_test)

    output_path = os.path.join(BAND_MODEL_DIR, output_name)
    os.makedirs(BAND_MODEL_DIR, exist_ok=True)
    joblib.dump(
        {
            "ticker": "MULTI",
            "model_type": model_type,
            "high_model": high_model,
            "low_model": low_model,
            "scaler": scaler,
            "feature_cols": feature_cols,
            "target_mode": "close_relative_return",
            "supported_tickers": tickers,
            "ticker_code_map": ticker_code_map,
        },
        output_path,
    )

    print("\n" + "=" * 60)
    print("MULTI-STOCK BAND MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Model saved : {output_path}")
    print("\n  Run predictions with:")
    print("    python src/predict_band.py AAPL")
    print("=" * 60)
    return output_path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a price band regression model (predicts next-day High and Low).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("ticker", nargs="?", help="Single stock ticker symbol (e.g. AAPL, TSLA)")
    parser.add_argument("--tickers", nargs="+", help="Train one shared model on multiple ticker symbols")
    parser.add_argument(
        "--model",
        "-m",
        default="lightgbm",
        choices=["lightgbm", "random_forest"],
        help="Regression model type (default: lightgbm)",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=DEFAULT_TRAINING_YEARS,
        help=f"Years of training data (default: {DEFAULT_TRAINING_YEARS})",
    )
    parser.add_argument("--output-name", default=MULTI_STOCK_BAND_MODEL,
                        help=f"Output filename for multi-stock training (default: {MULTI_STOCK_BAND_MODEL})")
    parser.add_argument("--force-refresh", action="store_true", help="Bypass cache and re-download data")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    try:
        if args.tickers:
            train_multi_stock_band_model(
                tickers=args.tickers,
                model_type=args.model,
                years=args.years,
                force_refresh=args.force_refresh,
                output_name=args.output_name,
            )
        elif args.ticker:
            train_band_model(
                ticker=args.ticker.upper(),
                model_type=args.model,
                years=args.years,
                force_refresh=args.force_refresh,
            )
        else:
            raise ValueError("Provide either a single ticker or --tickers for multi-stock training.")
    except Exception as exc:
        logger.error("Band training failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
