"""
Price band prediction — predicts next-day High and Low price range for a stock.

Usage
-----
  python src/predict_band.py AAPL
  python src/predict_band.py AAPL --model-path model/AAPL_band_model.pkl
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import joblib
import numpy as np

from data_fetch import fetch_latest_data
from data_preprocessing import validate_dataframe
from feature_engineering import FeatureEngineer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BAND_MODEL_DIR = "model"
MULTI_STOCK_BAND_MODEL = "multi_stock_band_model.pkl"

try:
    from news_sentiment import NewsSentimentAnalyzer, get_stock_sentiment
    SENTIMENT_AVAILABLE = True
except Exception as exc:
    SENTIMENT_AVAILABLE = False
    logger.warning("Band sentiment module unavailable: %s", exc)


# ── Loader ────────────────────────────────────────────────────────────────────

def _find_band_model(ticker: str, model_dir: str = BAND_MODEL_DIR) -> str:
    expected = os.path.join(model_dir, f"{ticker.upper()}_band_model.pkl")
    if os.path.exists(expected):
        return expected
    shared = os.path.join(model_dir, MULTI_STOCK_BAND_MODEL)
    if os.path.exists(shared):
        return shared
    raise FileNotFoundError(
        f"No band model found for {ticker} at '{expected}' or '{shared}'. "
        f"Train one first with:\n  python src/train_band.py {ticker}\n"
        f"  or python src/train_band.py --tickers AAPL MSFT NVDA TSLA AMZN META GOOGL AMD"
    )


def _load_band_model(model_path: str) -> dict:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    data = joblib.load(model_path)
    for key in ("high_model", "low_model", "scaler", "feature_cols"):
        if key not in data:
            raise ValueError(f"Band model is missing key: '{key}'")
    return data


def _safe_float(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"Predicted {name} is not finite.")
    return value


def _build_band_payload(
    ticker: str,
    resolved_path: str,
    model_data: dict,
    last_date: str,
    last_close: float,
    pred_low: float,
    pred_high: float,
    atr_value: float | None,
) -> dict:
    pred_low = _safe_float(pred_low, "lower bound")
    pred_high = _safe_float(pred_high, "upper bound")

    lower_bound = min(pred_low, pred_high)
    upper_bound = max(pred_low, pred_high)

    if lower_bound == upper_bound:
        pad = max((atr_value or 0.0) * 0.25, last_close * 0.0025, 0.01)
        lower_bound -= pad
        upper_bound += pad

    band_width = upper_bound - lower_bound
    midpoint = (lower_bound + upper_bound) / 2.0
    drift_pct = ((midpoint - last_close) / last_close * 100.0) if last_close else None
    contains_last_close = lower_bound <= last_close <= upper_bound

    warning = None
    if drift_pct is not None and abs(drift_pct) > 20:
        warning = (
            "Predicted band midpoint is far from the latest close. "
            "The band model may need retraining with recent data."
        )
        logger.warning(
            "Band midpoint drift for %s is %.2f%% (close=%.2f, band=[%.2f, %.2f])",
            ticker,
            drift_pct,
            last_close,
            lower_bound,
            upper_bound,
        )

    payload = {
        "ticker": ticker,
        "last_date": last_date,
        "last_close": round(last_close, 2),
        "model_type": model_data.get("model_type", "unknown"),
        "model_path": resolved_path,
        "price_band": {
            "lower_bound": round(lower_bound, 2),
            "upper_bound": round(upper_bound, 2),
            "confidence": None,
            "width": round(band_width, 2),
            "width_pct": round(band_width / last_close * 100, 2) if last_close else None,
            "midpoint": round(midpoint, 2),
            "midpoint_drift_pct": round(drift_pct, 2) if drift_pct is not None else None,
        },
        "validation": {
            "is_valid": lower_bound < upper_bound,
            "lower_less_than_upper": lower_bound < upper_bound,
            "contains_last_close": contains_last_close,
        },
    }

    # Backward-compatible aliases for the current template and scripts.
    payload["predicted_low"] = payload["price_band"]["lower_bound"]
    payload["predicted_high"] = payload["price_band"]["upper_bound"]
    payload["lower_bound"] = payload["price_band"]["lower_bound"]
    payload["upper_bound"] = payload["price_band"]["upper_bound"]
    payload["confidence"] = payload["price_band"]["confidence"]
    payload["band_width"] = payload["price_band"]["width"]
    payload["band_width_pct"] = payload["price_band"]["width_pct"]

    if warning:
        payload["warning"] = warning

    return payload


def _get_band_sentiment(ticker: str, last_close: float, midpoint: float) -> dict | None:
    if not SENTIMENT_AVAILABLE:
        return None

    try:
        data = get_stock_sentiment(ticker)
        if not data or not data.get("available"):
            return {"available": False, "message": data.get("message", "No data") if data else "Unavailable"}

        result = {
            "available": True,
            "score": round(data["overall_sentiment"], 2),
            "label": data["sentiment_label"],
            "icon": data["sentiment_icon"],
            "trend": data["sentiment_trend"],
            "articles_count": data["news_count"],
        }

        model_prediction = 1 if midpoint >= last_close else 0
        pseudo_confidence = min(abs(midpoint - last_close) / last_close, 1.0) if last_close else 0.0
        analyzer = NewsSentimentAnalyzer()
        result["agreement"] = analyzer.analyze_agreement(model_prediction, pseudo_confidence, data["overall_sentiment"])
        return result
    except Exception as exc:
        logger.warning("Band sentiment analysis failed: %s", exc)
        return {"available": False, "message": str(exc)}


# ── Prediction ────────────────────────────────────────────────────────────────

def predict_band(
    ticker: str,
    model_path: str | None = None,
    use_sentiment: bool = True,
) -> dict:
    """
    Predict the next-day price band (High and Low) for a stock.

    Returns a dict with:
        ticker, last_date, last_close,
        predicted_high, predicted_low, band_width, band_width_pct,
        model_type, model_path
    """
    ticker = ticker.upper()
    resolved_path = model_path or _find_band_model(ticker)
    logger.info("Using band model: %s", resolved_path)

    model_data   = _load_band_model(resolved_path)
    feature_cols = model_data["feature_cols"]
    scaler       = model_data["scaler"]
    high_model   = model_data["high_model"]
    low_model    = model_data["low_model"]

    # Fetch and engineer features
    df_raw  = fetch_latest_data(ticker)
    engineer = FeatureEngineer()
    df_feat  = engineer.engineer_features(df_raw)
    df_feat  = validate_dataframe(df_feat, context="band-prediction")

    ticker_code_map = model_data.get("ticker_code_map", {})
    if "Ticker_Code" in feature_cols:
        if ticker not in ticker_code_map:
            supported = ", ".join(model_data.get("supported_tickers", []))
            raise ValueError(f"Ticker {ticker} is not supported by this shared band model. Supported tickers: {supported}")
        df_feat["Ticker_Code"] = ticker_code_map[ticker]

    # Check required features exist
    missing = set(feature_cols) - set(df_feat.columns)
    if missing:
        raise ValueError(
            f"{len(missing)} required feature(s) missing: {sorted(missing)[:5]}..."
            " — retrain the band model."
        )

    # Use the last available row and preserve feature names for sklearn/lightgbm.
    X_last = df_feat[feature_cols].tail(1).copy()
    X_scaled = scaler.transform(X_last)
    X_scaled_df = X_last.astype(float).copy()
    X_scaled_df = X_scaled_df * 0.0
    X_scaled_df.iloc[:, :] = X_scaled

    last_row   = df_feat.iloc[-1]
    last_close = float(last_row["Close"])
    pred_high_raw = float(high_model.predict(X_scaled_df)[0])
    pred_low_raw = float(low_model.predict(X_scaled_df)[0])
    target_mode = model_data.get("target_mode", "absolute_price")

    if target_mode == "close_relative_return":
        pred_high = last_close * (1.0 + pred_high_raw)
        pred_low = last_close * (1.0 + pred_low_raw)
    else:
        pred_high = pred_high_raw
        pred_low = pred_low_raw

    atr_value = float(last_row["ATR"]) if "ATR" in df_feat.columns and np.isfinite(last_row["ATR"]) else None

    result = _build_band_payload(
        ticker=ticker,
        resolved_path=resolved_path,
        model_data=model_data,
        last_date=df_feat.index[-1].strftime("%Y-%m-%d"),
        last_close=last_close,
        pred_low=pred_low,
        pred_high=pred_high,
        atr_value=atr_value,
    )
    if use_sentiment:
        result["sentiment"] = _get_band_sentiment(
            ticker=ticker,
            last_close=last_close,
            midpoint=result["price_band"]["midpoint"],
        )
    logger.info(
        "Band prediction for %s: lower=%.2f upper=%.2f close=%.2f",
        ticker,
        result["price_band"]["lower_bound"],
        result["price_band"]["upper_bound"],
        result["last_close"],
    )
    return result


# ── Display ───────────────────────────────────────────────────────────────────

def _print_result(result: dict) -> None:
    sep = "=" * 60
    close       = result["last_close"]
    pred_high   = result["predicted_high"]
    pred_low    = result["predicted_low"]
    band_width  = result["band_width"]
    band_pct    = result["band_width_pct"]

    # Position of close within the predicted band
    if band_width > 0:
        pos_pct = (close - pred_low) / band_width * 100
        pos_bar = int(pos_pct / 5)           # 0-20 scale
        bar     = "─" * pos_bar + "●" + "─" * (20 - pos_bar)
    else:
        bar = "●" + "─" * 20

    print(f"\n{sep}")
    print("PRICE BAND PREDICTION")
    print(sep)
    print(f"  Ticker       : {result['ticker']}")
    print(f"  Data date    : {result['last_date']}")
    print(f"  Last close   : ${close:.2f}")
    print(f"  Model        : {result['model_type']}  ({result['model_path']})")
    print()
    print(f"  Predicted next-day trading range:")
    print(f"  ┌─ High : ${pred_high:.2f}")
    print(f"  │")
    print(f"  │  [{bar}]")
    print(f"  │  Low ${pred_low:.2f} ──────────────── High ${pred_high:.2f}")
    print(f"  │  (band width: ${band_width:.2f}  /  {band_pct:.2f}% of close)")
    print(f"  └─ Low  : ${pred_low:.2f}")
    print()
    print(sep)
    print("⚠️  Not financial advice.")
    print(sep + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict next-day price band (High / Low range) for a stock.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("ticker", help="Stock ticker symbol (e.g. AAPL)")
    parser.add_argument("--model-path", default=None,
                        help="Path to a specific band .pkl file "
                             "(default: model/<TICKER>_band_model.pkl)")
    parser.add_argument("--no-sentiment", action="store_true",
                        help="Disable news sentiment analysis")
    parser.add_argument("--json", action="store_true",
                        help="Print machine-readable JSON output")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    try:
        result = predict_band(
            ticker=args.ticker,
            model_path=args.model_path,
            use_sentiment=not args.no_sentiment,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            _print_result(result)
    except Exception as exc:
        logger.error("Band prediction failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
