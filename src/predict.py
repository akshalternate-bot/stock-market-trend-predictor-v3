import glob
import logging
import os
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(__file__))

import joblib
import numpy as np
import pandas as pd

from data_fetch import fetch_latest_data
from data_preprocessing import validate_dataframe
from feature_engineering import FeatureEngineer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = "model"
LSTM_SEQ_LEN = 10

try:
    from tensorflow.keras.models import load_model as keras_load_model
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False

try:
    from news_sentiment import NewsSentimentAnalyzer, get_stock_sentiment
    SENTIMENT_AVAILABLE = True
except Exception as exc:
    SENTIMENT_AVAILABLE = False
    logger.warning("Sentiment module unavailable: %s", exc)


@dataclass
class PredictionResult:
    ticker: str
    last_date: str
    last_close: float
    direction: str
    confidence: float | None
    model_type: str
    model_path: str
    individual_predictions: dict[str, str] = field(default_factory=dict)
    technical_indicators: dict[str, dict] = field(default_factory=dict)
    sentiment: dict | None = None

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "last_date": self.last_date,
            "last_close": round(self.last_close, 2),
            "prediction": {
                "direction": self.direction,
                "confidence": round(self.confidence * 100, 1) if self.confidence is not None else None,
                "model_type": self.model_type,
                "model_path": self.model_path,
                "individual_models": self.individual_predictions,
            },
            "technical_indicators": self.technical_indicators,
            "sentiment": self.sentiment,
        }


def _find_latest_model(model_dir: str = MODEL_DIR) -> str:
    all_pkls = glob.glob(os.path.join(model_dir, "*.pkl"))
    # Exclude band regression models — they have a different schema
    candidates = [p for p in all_pkls if not p.endswith("_band_model.pkl")]
    if not candidates:
        raise FileNotFoundError(
            f"No trained direction model found in '{model_dir}/'. "
            "Run main.py or train_advanced.py first."
        )
    return max(candidates, key=os.path.getmtime)


def _load_model(model_path: str) -> dict:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    data = joblib.load(model_path)
    required = {"model", "model_type", "feature_cols"}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Model file is missing keys: {missing}")
    return data


def _build_features(df: pd.DataFrame, model_data: dict) -> pd.DataFrame:
    engineer = FeatureEngineer()
    df_feat = engineer.engineer_features(df)

    is_advanced = any(
        "_lag_" in c or "_rolling_" in c for c in model_data["feature_cols"]
    )

    if is_advanced:
        base_cols = [
            c for c in df_feat.columns
            if c not in ("Target", "Open", "High", "Low", "Close", "Volume")
        ]
        for col in base_cols:
            for lag in (1, 2, 3):
                df_feat[f"{col}_lag_{lag}"] = df_feat[col].shift(lag)
            for w in (3, 5):
                df_feat[f"{col}_rolling_mean_{w}"] = df_feat[col].rolling(w).mean()
                df_feat[f"{col}_rolling_std_{w}"]  = df_feat[col].rolling(w).std()

    df_feat.dropna(inplace=True)
    df_feat = validate_dataframe(df_feat, context="prediction-features")
    return df_feat


def _check_features(df_feat: pd.DataFrame, feature_cols: list[str]) -> None:
    missing = set(feature_cols) - set(df_feat.columns)
    if missing:
        raise ValueError(
            f"{len(missing)} required feature(s) missing from engineered data: "
            f"{sorted(missing)[:5]}{'...' if len(missing) > 5 else ''}. "
            "Retrain the model or use a compatible model file."
        )


def _apply_scaling(features_df: pd.DataFrame, model_data: dict) -> pd.DataFrame:
    scaler = model_data.get("scaler")
    use_scaling = model_data.get("use_scaling", False)
    if use_scaling and scaler is not None:
        return pd.DataFrame(
            scaler.transform(features_df),
            columns=features_df.columns,
            index=features_df.index,
        )
    return features_df


def _predict(model_data: dict, X: np.ndarray) -> tuple[int, float | None, dict[str, str]]:
    model = model_data["model"]
    model_type = model_data["model_type"]

    if model_type in ("lstm", "bilstm"):
        if not KERAS_AVAILABLE:
            raise RuntimeError("TensorFlow/Keras is required for LSTM models.")
        lstm_path = model_data.get("lstm_path")
        if not lstm_path or not os.path.exists(lstm_path):
            raise FileNotFoundError(f"LSTM weights not found at: {lstm_path}")
        keras_model = keras_load_model(lstm_path)
        prob = float(keras_model.predict(X.reshape(1, LSTM_SEQ_LEN, -1), verbose=0)[0][0])
        direction = 1 if prob > 0.5 else 0
        confidence = prob if direction == 1 else 1.0 - prob
        return direction, confidence, {}

    if model_type == "ensemble":
        probs, individual = [], {}
        for name, m in model.items():
            p = float(m.predict_proba(X)[0][1])
            probs.append(p)
            individual[name] = "UP" if p >= 0.5 else "DOWN"
        avg = float(np.mean(probs))
        direction = 1 if avg >= 0.5 else 0
        confidence = avg if direction == 1 else 1.0 - avg
        return direction, confidence, individual

    direction = int(model.predict(X)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        p = float(model.predict_proba(X)[0][1])
        confidence = p if direction == 1 else 1.0 - p
    return direction, confidence, {}


def _technical_indicators(df_feat: pd.DataFrame) -> dict[str, dict]:
    indicators = {}
    row = df_feat.iloc[-1]

    if "RSI" in df_feat.columns:
        v = float(row["RSI"])
        indicators["RSI"] = {
            "value": round(v, 2),
            "signal": "Overbought" if v > 70 else "Oversold" if v < 30 else "Neutral",
        }
    if "MACD" in df_feat.columns:
        v = float(row["MACD"])
        indicators["MACD"] = {
            "value": round(v, 2),
            "signal": "Bullish" if v > 0 else "Bearish",
        }
    if "Volatility" in df_feat.columns:
        v = float(row["Volatility"])
        indicators["Volatility"] = {
            "value": round(v, 4),
            "signal": "High" if v > 0.03 else "Low" if v < 0.01 else "Normal",
        }
    if "BB_Width" in df_feat.columns:
        indicators["BB_Width"] = {"value": round(float(row["BB_Width"]), 4), "signal": "-"}

    return indicators


def _get_sentiment(ticker: str, prediction: int, confidence: float | None) -> dict | None:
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
        if confidence is not None:
            analyzer = NewsSentimentAnalyzer()
            agreement = analyzer.analyze_agreement(prediction, confidence, data["overall_sentiment"])
            result["agreement"] = agreement
        return result
    except Exception as exc:
        logger.warning("Sentiment analysis failed: %s", exc)
        return {"available": False, "message": str(exc)}


def predict(
    ticker: str,
    model_path: str | None = None,
    use_sentiment: bool = True,
) -> PredictionResult:
    ticker = ticker.upper()

    resolved_path = model_path or _find_latest_model()
    logger.info("Using model: %s", resolved_path)

    model_data = _load_model(resolved_path)
    model_type = model_data["model_type"]
    feature_cols = model_data["feature_cols"]

    df_raw = fetch_latest_data(ticker)
    df_feat = _build_features(df_raw, model_data)

    _check_features(df_feat, feature_cols)

    features_df = _apply_scaling(df_feat[feature_cols], model_data)

    if model_type in ("lstm", "bilstm"):
        if len(features_df) < LSTM_SEQ_LEN:
            raise ValueError(
                f"LSTM requires at least {LSTM_SEQ_LEN} rows; only {len(features_df)} available."
            )
        X = features_df.values[-LSTM_SEQ_LEN:]
    else:
        X = features_df.values[-1:]

    direction, confidence, individual = _predict(model_data, X)

    sentiment = _get_sentiment(ticker, direction, confidence) if use_sentiment else None

    last_row = df_feat.iloc[-1]
    return PredictionResult(
        ticker=ticker,
        last_date=df_feat.index[-1].strftime("%Y-%m-%d"),
        last_close=float(last_row["Close"]),
        direction="UP" if direction == 1 else "DOWN",
        confidence=confidence,
        model_type=model_type,
        model_path=resolved_path,
        individual_predictions=individual,
        technical_indicators=_technical_indicators(df_feat),
        sentiment=sentiment,
    )


def _print_result(result: PredictionResult) -> None:
    d = result.to_dict()
    sep = "=" * 60
    print(f"\n{sep}")
    print("PREDICTION RESULT")
    print(sep)
    print(f"  Ticker     : {d['ticker']}")
    print(f"  Date       : {d['last_date']}")
    print(f"  Last close : ${d['last_close']:.2f}")
    print(f"  Model      : {d['prediction']['model_type']}  ({d['prediction']['model_path']})")
    print(f"  Direction  : {d['prediction']['direction']}")
    if d["prediction"]["confidence"] is not None:
        print(f"  Confidence : {d['prediction']['confidence']:.1f}%")
    if d["prediction"]["individual_models"]:
        print("  Model votes:")
        for name, pred in d["prediction"]["individual_models"].items():
            print(f"    {name}: {pred}")
    if d["technical_indicators"]:
        print("  Indicators:")
        for name, info in d["technical_indicators"].items():
            print(f"    {name}: {info['value']}  ({info['signal']})")
    if d["sentiment"] and d["sentiment"].get("available"):
        s = d["sentiment"]
        print(f"  Sentiment  : {s['label']} {s['icon']}  (score {s['score']:+.2f}, {s['articles_count']} articles)")
        if "agreement" in s:
            print(f"  Agreement  : {s['agreement']['message']}")
    print(sep)
    print("⚠️  Not financial advice.")
    print(sep + "\n")


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Predict next-day stock direction.")
    parser.add_argument("ticker", help="Stock ticker symbol")
    parser.add_argument("model_path", nargs="?", default=None,
                        help="Path to a .pkl model file (default: latest in model/)")
    parser.add_argument("--no-sentiment", action="store_true",
                        help="Disable news sentiment analysis")
    args = parser.parse_args()

    try:
        result = predict(
            ticker=args.ticker,
            model_path=args.model_path,
            use_sentiment=not args.no_sentiment,
        )
        _print_result(result)
    except Exception as exc:
        logger.error("Prediction failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
