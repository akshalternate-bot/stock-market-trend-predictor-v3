"""
Single-stock training entry point.

Usage
-----
  python main.py AAPL                                    # ensemble, all features, 5-yr window
  python main.py AAPL --model lightgbm                  # specific model
  python main.py AAPL --features basic momentum          # subset of features
  python main.py AAPL --years 3                          # shorter training window
  python main.py AAPL --force-refresh                    # bypass data cache
"""

import argparse
import logging
import os
import sys

# ── make sure src/ is on the path when invoked from the project root ──────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from data_fetch import fetch_stock_data, DEFAULT_TRAINING_YEARS
from data_preprocessing import load_and_clean, validate_dataframe
from feature_engineering import FeatureEngineer
from model_training import ModelTrainer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a stock price prediction model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("ticker", type=str,
                        help="Stock ticker symbol (e.g. AAPL, MSFT, TSLA)")
    parser.add_argument("--model", "-m", default="ensemble",
                        choices=["random_forest", "lightgbm", "lstm", "bilstm", "stacker", "ensemble"],
                        help="Model type (default: ensemble)")
    parser.add_argument("--features", "-f", nargs="+",
                        choices=["basic", "momentum", "volatility", "volume", "patterns", "advanced"],
                        default=None,
                        help="Feature groups to use (default: all)")
    parser.add_argument("--years", type=int, default=DEFAULT_TRAINING_YEARS,
                        help=f"Years of historical data to train on (default: {DEFAULT_TRAINING_YEARS})")
    parser.add_argument("--output", "-o", default="model/stock_predictor.pkl",
                        help="Output path for the trained model (default: model/stock_predictor.pkl)")
    parser.add_argument("--force-refresh", action="store_true",
                        help="Bypass the data cache and re-download from yfinance")
    return parser.parse_args()


# ── Pipeline ──────────────────────────────────────────────────────────────────

def main() -> int:
    args = parse_arguments()

    ticker       = args.ticker.upper()
    model_type   = args.model
    feature_grps = args.features
    model_path   = args.output

    print("=" * 60)
    print("STOCK PRICE PREDICTION — TRAINING")
    print("=" * 60)
    print(f"  Ticker        : {ticker}")
    print(f"  Model         : {model_type}")
    print(f"  Training years: {args.years}")
    print(f"  Features      : {feature_grps or 'all'}")
    print(f"  Output        : {model_path}")
    print(f"  Force refresh : {args.force_refresh}")
    print("=" * 60)

    try:
        # 1 ── Fetch latest data (date range computed inside fetch_stock_data) ──
        print("\n[1/4] Fetching stock data …")
        data_path = fetch_stock_data(
            ticker,
            years=args.years,
            force_refresh=args.force_refresh,
        )

        # 2 ── Load & clean ───────────────────────────────────────────────────
        print("\n[2/4] Loading and cleaning data …")
        df = load_and_clean(data_path)
        df = validate_dataframe(df, context="post-load")
        print(f"  {len(df)} clean rows  |  {df.index[0].date()} → {df.index[-1].date()}")

        # 3 ── Feature engineering ─────────────────────────────────────────────
        print("\n[3/4] Engineering features …")
        engineer    = FeatureEngineer()
        df_features = engineer.engineer_features(df, feature_grps)
        df_features = validate_dataframe(df_features, context="post-features")

        feature_cols = [
            c for c in df_features.columns
            if c not in ("Open", "High", "Low", "Close", "Volume", "Target")
        ]
        print(f"  {len(feature_cols)} features  |  {df_features.shape[0]} rows after NaN-drop")

        # 4 ── Train & save ────────────────────────────────────────────────────
        print(f"\n[4/4] Training {model_type} model …")
        trainer = ModelTrainer(model_type=model_type)

        if feature_grps:
            # Override the default feature list to match the requested groups
            trainer.feature_cols = feature_cols

        accuracy = trainer.train(df_features)

        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        trainer.save(model_path)

        print("\n" + "=" * 60)
        print("✅  TRAINING COMPLETE")
        print("=" * 60)
        print(f"  Model saved : {model_path}")
        print(f"  Test accuracy: {accuracy:.2%}")
        print(f"\n  Run predictions with:\n    python predict.py {ticker}")
        print("=" * 60)

    except Exception as exc:
        logger.error("Training failed: %s", exc, exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
