"""
Multi-stock training entry point.

Usage
-----
  python train_multi.py --preset tech --model ensemble
  python train_multi.py --tickers AAPL MSFT GOOGL TSLA --model lightgbm
  python train_multi.py --preset sp500_sample --model stacker --balance
  python train_multi.py --preset diverse --features basic momentum volatility
  python train_multi.py --preset tech --force-refresh   # bypass data cache
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import pandas as pd
from sklearn.utils import resample

from data_fetch import fetch_stock_data, DEFAULT_TRAINING_YEARS
from data_preprocessing import load_and_clean, validate_dataframe
from feature_engineering import FeatureEngineer
from model_training import ModelTrainer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ── Preset stock lists ────────────────────────────────────────────────────────

STOCK_LISTS: dict[str, list[str]] = {
    "tech":        ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "AMD"],
    "sp500_sample": [
        "AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "JNJ", "V", "PG", "MA", "HD",
        "DIS", "NFLX", "NVDA", "BAC", "XOM", "WMT", "PFE", "KO", "CSCO", "INTC",
    ],
    "diverse":  ["AAPL", "JPM", "XOM", "JNJ", "WMT", "DIS", "BA", "CAT", "GE", "F"],
    "mega_cap": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B"],
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def fetch_multiple_stocks(
    tickers: list[str],
    years: int,
    force_refresh: bool,
) -> tuple[list[str], list[str]]:
    """Fetch data for every ticker; return (successful, failed) lists."""
    print(f"\nFetching data for {len(tickers)} stocks …")
    successful, failed = [], []

    for i, ticker in enumerate(tickers, 1):
        try:
            print(f"  [{i}/{len(tickers)}] {ticker} …", end=" ", flush=True)
            fetch_stock_data(ticker, years=years, force_refresh=force_refresh)
            successful.append(ticker)
            print("✓")
        except Exception as exc:
            print(f"✗  ({exc})")
            failed.append(ticker)

    print(f"\n  Fetched {len(successful)}/{len(tickers)} successfully.")
    if failed:
        print(f"  Skipped: {', '.join(failed)}")
    return successful, failed


def load_and_engineer(ticker: str, feature_groups: list[str] | None) -> pd.DataFrame | None:
    """Load, clean, and engineer features for one ticker. Returns None on failure."""
    data_path = os.path.join("data", f"{ticker}_data.csv")
    try:
        df = load_and_clean(data_path)
        engineer = FeatureEngineer()
        df_feat = engineer.engineer_features(df, feature_groups)
        df_feat["_Ticker"] = ticker          # kept temporarily for debug; dropped before training
        return df_feat
    except Exception as exc:
        logger.warning("Skipping %s — %s", ticker, exc)
        return None


def combine_stock_data(
    tickers: list[str],
    feature_groups: list[str] | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load + engineer all tickers and return a concatenated DataFrame."""
    print(f"\nProcessing features for {len(tickers)} stocks …")
    frames, good = [], []

    for i, ticker in enumerate(tickers, 1):
        print(f"  [{i}/{len(tickers)}] {ticker} …", end=" ", flush=True)
        df = load_and_engineer(ticker, feature_groups)
        if df is not None and len(df) > 0:
            frames.append(df)
            good.append(ticker)
            print(f"✓  ({len(df)} rows)")
        else:
            print("✗  skipped")

    if not frames:
        raise ValueError("No usable data from any ticker — cannot train.")

    combined = pd.concat(frames, ignore_index=True)
    print(f"\n  Combined: {len(combined)} rows from {len(good)} stocks.")
    return combined, good


def balance_dataset(df: pd.DataFrame, target_col: str = "Target") -> pd.DataFrame:
    """Undersample the majority class to balance UP/DOWN labels."""
    counts = df[target_col].value_counts()
    majority_label = counts.idxmax()
    minority_label = counts.idxmin()
    minority_n = counts[minority_label]

    print(f"\n  Class distribution before balancing: {dict(counts)}")

    df_maj = resample(
        df[df[target_col] == majority_label],
        replace=False,
        n_samples=minority_n,
        random_state=42,
    )
    balanced = pd.concat([df_maj, df[df[target_col] == minority_label]])
    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"  Class distribution after  balancing: {dict(balanced[target_col].value_counts())}")
    return balanced


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a stock prediction model on multiple tickers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    stock_grp = parser.add_mutually_exclusive_group(required=True)
    stock_grp.add_argument("--tickers", "-t", nargs="+",
                           help="Explicit list of ticker symbols")
    stock_grp.add_argument("--preset", "-p", choices=list(STOCK_LISTS.keys()),
                           help="Use a built-in preset list of stocks")

    parser.add_argument("--model", "-m", default="ensemble",
                        choices=["random_forest", "lightgbm", "lstm", "bilstm", "stacker", "ensemble"],
                        help="Model type (default: ensemble)")
    parser.add_argument("--features", "-f", nargs="+",
                        choices=["basic", "momentum", "volatility", "volume", "patterns", "advanced"],
                        default=None,
                        help="Feature groups (default: all)")
    parser.add_argument("--years", type=int, default=DEFAULT_TRAINING_YEARS,
                        help=f"Years of data per ticker (default: {DEFAULT_TRAINING_YEARS})")
    parser.add_argument("--balance", action="store_true",
                        help="Undersample majority class to balance UP/DOWN labels")
    parser.add_argument("--output", "-o", default="model/multi_stock_predictor.pkl",
                        help="Output model path (default: model/multi_stock_predictor.pkl)")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Skip downloading; use whatever CSVs are already cached")
    parser.add_argument("--force-refresh", action="store_true",
                        help="Bypass cache and re-download all tickers")
    return parser.parse_args()


# ── Pipeline ──────────────────────────────────────────────────────────────────

def main() -> int:
    args = parse_arguments()

    tickers = (
        STOCK_LISTS[args.preset]
        if args.preset
        else [t.upper() for t in args.tickers]
    )
    preset_label = args.preset or "custom"

    print("=" * 70)
    print("MULTI-STOCK PREDICTION — TRAINING")
    print("=" * 70)
    print(f"  Preset        : {preset_label}")
    print(f"  Tickers       : {', '.join(tickers)}")
    print(f"  Model         : {args.model}")
    print(f"  Training years: {args.years}")
    print(f"  Features      : {args.features or 'all'}")
    print(f"  Balance       : {args.balance}")
    print(f"  Output        : {args.output}")
    print("=" * 70)

    try:
        # 1 ── Fetch ──────────────────────────────────────────────────────────
        if not args.no_fetch:
            print("\n[1/4] Fetching stock data …")
            tickers, _ = fetch_multiple_stocks(
                tickers, years=args.years, force_refresh=args.force_refresh
            )
        else:
            print("\n[1/4] Skipping fetch (--no-fetch).")

        if not tickers:
            raise ValueError("No tickers available to train on.")

        # 2 ── Load, clean, engineer ───────────────────────────────────────────
        print("\n[2/4] Loading and engineering features …")
        combined_df, good_tickers = combine_stock_data(tickers, args.features)

        # Drop the helper ticker column before training
        combined_df.drop(columns=["_Ticker"], inplace=True, errors="ignore")
        combined_df = validate_dataframe(combined_df, context="combined")

        # 3 ── Balance (optional) ──────────────────────────────────────────────
        if args.balance:
            print("\n[3/4] Balancing dataset …")
            combined_df = balance_dataset(combined_df)
        else:
            print("\n[3/4] Skipping balancing.")

        # 4 ── Train & save ────────────────────────────────────────────────────
        print(f"\n[4/4] Training {args.model} model on {len(combined_df)} samples …")
        trainer  = ModelTrainer(model_type=args.model)
        accuracy = trainer.train(combined_df, test_size=0.2)

        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        trainer.save(args.output)

        # Write a human-readable metadata sidecar
        meta_path = args.output.replace(".pkl", "_metadata.txt")
        with open(meta_path, "w") as fh:
            fh.write("Multi-Stock Model Metadata\n")
            fh.write("=" * 50 + "\n")
            fh.write(f"Tickers      : {', '.join(good_tickers)}\n")
            fh.write(f"Model type   : {args.model}\n")
            fh.write(f"Training yrs : {args.years}\n")
            fh.write(f"Total rows   : {len(combined_df)}\n")
            fh.write(f"Test accuracy: {accuracy:.2%}\n")
            fh.write(f"Balanced     : {args.balance}\n")
            fh.write(f"Feature grps : {args.features or 'all'}\n")

        print("\n" + "=" * 70)
        print("✅  MULTI-STOCK TRAINING COMPLETE")
        print("=" * 70)
        print(f"  Model saved   : {args.output}")
        print(f"  Metadata      : {meta_path}")
        print(f"  Trained on    : {', '.join(good_tickers)}")
        print(f"  Test accuracy : {accuracy:.2%}")
        print(f"\n  Run predictions with:\n    python predict.py AAPL {args.output}")
        print("=" * 70)

    except Exception as exc:
        logger.error("Training failed: %s", exc, exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
