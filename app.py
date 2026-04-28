import logging
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import yfinance as yf
from flask import Flask, jsonify, render_template, request

from predict import predict, _find_latest_model
from predict_band import predict_band, _find_band_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)


def _ok(data: dict) -> tuple:
    return jsonify({"success": True, **data}), 200


def _err(message: str, status: int = 400) -> tuple:
    return jsonify({"success": False, "error": message}), status


def _validate_ticker(ticker: str) -> str | None:
    t = ticker.strip().upper()
    if not t:
        return None
    if len(t) > 10 or not all(c.isalpha() or c in "-." for c in t):
        return None
    return t


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


_RANGE_MAP = {30: "1mo", 90: "3mo", 180: "6mo", 365: "1y"}


@app.route("/chart-proxy", methods=["GET"])
def chart_proxy():
    raw = request.args.get("ticker", "")
    ticker = _validate_ticker(raw)
    if not ticker:
        return _err("Invalid ticker.")

    try:
        days = int(request.args.get("days", 30))
    except ValueError:
        days = 30

    period = _RANGE_MAP.get(days, "1mo")

    try:
        df = yf.download(ticker, period=period, interval="1d",
                         progress=False, auto_adjust=True)
        if df is None or df.empty:
            return _err("No price data available.", 404)

        if hasattr(df.columns, "levels"):
            df.columns = [c[0] for c in df.columns]

        df = df[["Close"]].dropna()
        dates  = [d.strftime("%b %d") for d in df.index]
        prices = [round(float(v), 2) for v in df["Close"]]

        return jsonify({"success": True, "ticker": ticker,
                        "dates": dates, "prices": prices})

    except Exception as exc:
        logger.error("chart-proxy error for %s: %s", ticker, exc)
        return _err("Failed to fetch price history.", 500)


@app.route("/health", methods=["GET"])
def health():
    try:
        model_path = _find_latest_model()
        return _ok({"status": "healthy", "model": model_path})
    except FileNotFoundError:
        return jsonify({"success": False, "status": "degraded",
                        "error": "No trained model found."}), 503


@app.route("/model/info", methods=["GET"])
def model_info():
    try:
        import joblib
        model_path = _find_latest_model()
        data = joblib.load(model_path)
        return _ok({
            "model_path":    model_path,
            "model_type":    data.get("model_type"),
            "feature_count": len(data.get("feature_cols", [])),
            "has_scaler":    data.get("scaler") is not None,
        })
    except FileNotFoundError as exc:
        return _err(str(exc), 404)
    except Exception as exc:
        logger.error("model_info error: %s", exc, exc_info=True)
        return _err("Failed to load model metadata.", 500)


@app.route("/predict", methods=["POST"])
def predict_post():
    body = request.get_json(silent=True) or {}

    ticker = _validate_ticker(body.get("ticker", ""))
    if not ticker:
        return _err("Invalid or missing ticker symbol.")

    use_sentiment = bool(body.get("use_sentiment", True))
    model_path    = body.get("model_path") or None

    return _run_prediction(ticker, use_sentiment, model_path)


@app.route("/predict/<ticker>", methods=["GET"])
def predict_get(ticker: str):
    ticker = _validate_ticker(ticker)
    if not ticker:
        return _err("Invalid ticker symbol.")

    use_sentiment = request.args.get("sentiment", "true").lower() != "false"
    model_path    = request.args.get("model_path") or None

    return _run_prediction(ticker, use_sentiment, model_path)


@app.route("/predict/<ticker>/band", methods=["GET"])
def predict_band_get(ticker: str):
    """Return next-day High/Low price band prediction for a ticker."""
    ticker = _validate_ticker(ticker)
    if not ticker:
        return _err("Invalid ticker symbol.")

    model_path = request.args.get("model_path") or None
    use_sentiment = request.args.get("sentiment", "true").lower() != "false"
    logger.info("Band prediction GET requested for %s", ticker)

    return _run_band_prediction(ticker, model_path, use_sentiment)


@app.route("/predict/band", methods=["POST"])
def predict_band_post():
    body = request.get_json(silent=True) or {}
    ticker = _validate_ticker(body.get("ticker", ""))
    if not ticker:
        return _err("Invalid or missing ticker symbol.")

    model_path = body.get("model_path") or None
    use_sentiment = bool(body.get("use_sentiment", True))
    logger.info("Band prediction POST requested for %s", ticker)
    return _run_band_prediction(ticker, model_path, use_sentiment)


@app.route("/predict/<ticker>/band/test", methods=["GET"])
def predict_band_test(ticker: str):
    ticker = _validate_ticker(ticker)
    if not ticker:
        return _err("Invalid ticker symbol.")

    model_path = request.args.get("model_path") or None

    try:
        result = predict_band(ticker=ticker, model_path=model_path)
        return _ok({"tested": True, "result": result})
    except FileNotFoundError as exc:
        return _err(str(exc), 404)
    except ValueError as exc:
        return _err(str(exc), 422)
    except Exception as exc:
        logger.error("Band prediction failed for %s: %s", ticker, exc, exc_info=True)
        return _err(f"Internal band prediction error: {exc}", 500)


@app.route("/predict/<ticker>/band-available", methods=["GET"])
def band_model_available(ticker: str):
    """Check whether a band model has been trained for this ticker."""
    ticker = _validate_ticker(ticker)
    if not ticker:
        return _err("Invalid ticker symbol.")
    try:
        path = _find_band_model(ticker)
        return _ok({"available": True, "model_path": path})
    except FileNotFoundError:
        return _ok({"available": False})


def _run_prediction(ticker: str, use_sentiment: bool, model_path: str | None) -> tuple:
    try:
        result = predict(ticker=ticker, model_path=model_path, use_sentiment=use_sentiment)
        return _ok(result.to_dict())

    except FileNotFoundError as exc:
        return _err(str(exc), 404)

    except ValueError as exc:
        return _err(str(exc), 422)

    except Exception as exc:
        logger.error("Prediction failed for %s: %s", ticker, traceback.format_exc())
        return _err(f"Internal prediction error: {exc}", 500)


def _run_band_prediction(ticker: str, model_path: str | None, use_sentiment: bool = True) -> tuple:
    try:
        result = predict_band(ticker=ticker, model_path=model_path, use_sentiment=use_sentiment)
        return _ok(result)

    except FileNotFoundError as exc:
        return _err(str(exc), 404)

    except ValueError as exc:
        return _err(str(exc), 422)

    except Exception as exc:
        logger.error("Band prediction failed for %s: %s", ticker, exc, exc_info=True)
        return _err(f"Internal band prediction error: {exc}", 500)


@app.errorhandler(404)
def not_found(_):
    return _err("Endpoint not found.", 404)


@app.errorhandler(405)
def method_not_allowed(_):
    return _err("Method not allowed.", 405)


@app.errorhandler(500)
def internal_error(_):
    return _err("Internal server error.", 500)


if __name__ == "__main__":
    port  = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

    try:
        active_model = _find_latest_model()
        logger.info("Active model: %s", active_model)
    except FileNotFoundError:
        logger.warning("No trained model found. Train one before making predictions.")

    logger.info("Starting on http://0.0.0.0:%d", port)
    app.run(host="0.0.0.0", port=port, debug=debug)
