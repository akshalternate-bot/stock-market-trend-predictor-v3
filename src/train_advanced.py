"""
Advanced training pipeline — feature selection, optional scaling,
data augmentation, and time-series cross-validation.

Usage
-----
  python train_advanced.py --tickers AAPL MSFT GOOGL AMZN NVDA TSLA META AMD
  python train_advanced.py --tickers AAPL MSFT --model lightgbm --max-features 25
  python train_advanced.py --tickers AAPL --no-augmentation --no-scaling
  python train_advanced.py --tickers AAPL MSFT --force-refresh
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.preprocessing import StandardScaler

from data_fetch import fetch_stock_data, DEFAULT_TRAINING_YEARS
from data_preprocessing import load_and_clean, validate_dataframe
from feature_engineering import FeatureEngineer
from model_training import ModelTrainer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ── Feature helpers ───────────────────────────────────────────────────────────

def create_lagged_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    lags: list[int] = (1, 2, 3),
) -> pd.DataFrame:
    """Append lag-N copies of every base feature column."""
    df = df.copy()
    for col in feature_cols:
        if col in df.columns:
            for lag in lags:
                df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    return df


def create_rolling_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    windows: list[int] = (3, 5),
) -> pd.DataFrame:
    """Append rolling-mean and rolling-std for every base feature column."""
    df = df.copy()
    for col in feature_cols:
        if col in df.columns:
            for w in windows:
                df[f"{col}_rolling_mean_{w}"] = df[col].rolling(w).mean()
                df[f"{col}_rolling_std_{w}"]  = df[col].rolling(w).std()
    return df


def augment_data(df: pd.DataFrame, augmentation_factor: int = 1) -> pd.DataFrame:
    """Add Gaussian noise copies of the minority class to reduce class imbalance."""
    target_col     = "Target"
    counts         = df[target_col].value_counts()
    majority_label = counts.idxmax()
    minority_label = counts.idxmin()

    df_majority = df[df[target_col] == majority_label]
    df_minority = df[df[target_col] == minority_label]

    print(f"\n  Augmentation — before: {dict(counts)}")

    numeric_cols = [c for c in df.columns
                    if c not in ("Target", "Open", "High", "Low", "Close", "Volume")
                    and pd.api.types.is_numeric_dtype(df[c])]

    augmented = []
    for _ in range(augmentation_factor):
        noisy = df_minority.copy()
        for col in numeric_cols:
            std = df[col].std()
            if std > 0:
                noisy[col] = noisy[col] + np.random.normal(0, std * 0.02, len(noisy))
        augmented.append(noisy)

    combined = pd.concat([df_majority, df_minority] + augmented, ignore_index=True)
    combined  = combined.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  Augmentation — after : {dict(combined[target_col].value_counts())}")
    return combined


def select_best_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    max_features: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Rank features by LightGBM importance and keep the top `max_features`."""
    print(f"\n  Selecting top {max_features} features …")
    selector = LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)
    selector.fit(X_train, y_train)

    importance = pd.DataFrame(
        {"feature": X_train.columns, "importance": selector.feature_importances_}
    ).sort_values("importance", ascending=False)

    print("  Top-10 features:")
    for _, row in importance.head(10).iterrows():
        print(f"    {row['feature']:<45}  {row['importance']:.4f}")

    top = importance.head(max_features)["feature"].tolist()
    return X_train[top], X_test[top], top


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit a StandardScaler on train; transform both splits."""
    scaler = StandardScaler()
    X_tr_s = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_te_s = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    return X_tr_s, X_te_s, scaler


def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "lightgbm",
    n_splits: int = 5,
) -> tuple[float, float]:
    """Time-series cross-validation; returns (mean_acc, std_acc)."""
    print(f"\n  {n_splits}-fold time-series cross-validation …")
    tscv   = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    trainer = ModelTrainer(model_type=model_type)

    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        if model_type == "lightgbm":
            model = trainer.train_lightgbm(X_tr, y_tr)
        elif model_type == "random_forest":
            model = trainer.train_random_forest(X_tr, y_tr)
        else:
            model = trainer.train_stacker(X_tr, y_tr)

        score = accuracy_score(y_val, model.predict(X_val))
        scores.append(score)
        print(f"    Fold {fold}: {score:.4f}")

    mean_s, std_s = float(np.mean(scores)), float(np.std(scores))
    print(f"  CV accuracy: {mean_s:.4f} ± {std_s:.4f}")
    return mean_s, std_s


# ── Core training function ────────────────────────────────────────────────────

def train_advanced_model(
    tickers: list[str],
    model_type: str = "lightgbm",
    years: int = DEFAULT_TRAINING_YEARS,
    use_augmentation: bool = True,
    use_feature_selection: bool = True,
    use_scaling: bool = True,
    max_features: int = 30,
    force_refresh: bool = False,
) -> float:
    """
    Full advanced training pipeline.

    Returns the final test accuracy.
    """
    print("=" * 70)
    print("ADVANCED MODEL TRAINING")
    print("=" * 70)
    print(f"  Tickers           : {', '.join(tickers)}")
    print(f"  Model             : {model_type}")
    print(f"  Training years    : {years}")
    print(f"  Augmentation      : {use_augmentation}")
    print(f"  Feature selection : {use_feature_selection}  (max {max_features})")
    print(f"  Scaling           : {use_scaling}")
    print(f"  Force refresh     : {force_refresh}")
    print("=" * 70)

    # ── 1. Fetch & load ───────────────────────────────────────────────────────
    print("\n[1/7] Fetching stock data …")
    frames: list[pd.DataFrame] = []
    for i, ticker in enumerate(tickers, 1):
        try:
            print(f"  [{i}/{len(tickers)}] {ticker} …", end=" ", flush=True)
            path = fetch_stock_data(ticker, years=years, force_refresh=force_refresh)
            df   = load_and_clean(path)
            df["_Ticker"] = ticker
            frames.append(df)
            print(f"✓  ({len(df)} rows)")
        except Exception as exc:
            print(f"✗  ({exc})")

    if not frames:
        raise ValueError("No data fetched for any ticker.")

    raw = pd.concat(frames, ignore_index=True)
    print(f"\n  Combined raw rows: {len(raw)}")

    # ── 2. Feature engineering ────────────────────────────────────────────────
    print("\n[2/7] Engineering base features …")
    engineer   = FeatureEngineer()
    df_feat    = engineer.engineer_features(raw.drop(columns=["_Ticker"], errors="ignore"))

    base_cols = [
        c for c in df_feat.columns
        if c not in ("Target", "Open", "High", "Low", "Close", "Volume")
    ]

    # ── 3. Lagged + rolling features ─────────────────────────────────────────
    print("\n[3/7] Creating lagged and rolling features …")
    df_feat = create_lagged_features(df_feat, base_cols, lags=[1, 2, 3])
    df_feat = create_rolling_features(df_feat, base_cols, windows=[3, 5])
    df_feat.dropna(inplace=True)
    df_feat = validate_dataframe(df_feat, context="post-feature-engineering")
    print(f"  Total features: {len(df_feat.columns) - 1}  |  rows: {len(df_feat)}")

    # ── 4. Augmentation ───────────────────────────────────────────────────────
    if use_augmentation:
        print("\n[4/7] Augmenting minority class …")
        df_feat = augment_data(df_feat, augmentation_factor=1)
    else:
        print("\n[4/7] Skipping augmentation.")

    # ── 5. Train / test split ─────────────────────────────────────────────────
    print("\n[5/7] Splitting train / test …")
    all_feature_cols = [c for c in df_feat.columns if c != "Target"]
    X = df_feat[all_feature_cols]
    y = df_feat["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    print(f"  Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── 6. Feature selection ──────────────────────────────────────────────────
    if use_feature_selection:
        print(f"\n[6/7] Selecting best {max_features} features …")
        X_train, X_test, selected_features = select_best_features(
            X_train, y_train, X_test, max_features
        )
    else:
        print("\n[6/7] Skipping feature selection.")
        selected_features = all_feature_cols

    # ── 7. Scaling ────────────────────────────────────────────────────────────
    scaler = None
    if use_scaling:
        print("\n[7/7] Scaling features …")
        X_train, X_test, scaler = scale_features(X_train, X_test)
    else:
        print("\n[7/7] Skipping scaling.")

    # ── Cross-validation (uses training split only) ───────────────────────────
    print("\n" + "=" * 70)
    # CV only for single-model types; skip for ensemble (too slow)
    if model_type in ("lightgbm", "random_forest", "stacker"):
        cross_validate(X_train, y_train, model_type=model_type, n_splits=5)

    # ── Final model training ──────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Training final model on full training split …")
    trainer = ModelTrainer(model_type=model_type)

    if model_type == "lightgbm":
        model  = trainer.train_lightgbm(X_train, y_train)
        y_pred = model.predict(X_test)
    elif model_type == "random_forest":
        model  = trainer.train_random_forest(X_train, y_train)
        y_pred = model.predict(X_test)
    elif model_type == "stacker":
        model  = trainer.train_stacker(X_train, y_train)
        y_pred = model.predict(X_test)
    elif model_type == "ensemble":
        model  = trainer.train_ensemble(X_train, y_train, X_test, y_test)
        preds  = [m.predict(X_test) for m in model.values()]
        y_pred = np.round(np.mean(preds, axis=0)).astype(int)
    elif model_type == "lstm":
        model, (X_test_seq, y_test_seq) = trainer.train_lstm(
            X_train, y_train, X_test, y_test
        )
        y_pred_proba = model.predict(X_test_seq)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        y_test = y_test_seq
    elif model_type == "bilstm":
        model, (X_test_seq, y_test_seq) = trainer.train_bilstm(
            X_train, y_train, X_test, y_test
        )
        y_pred_proba = model.predict(X_test_seq)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        y_test = y_test_seq
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅  Final test accuracy: {acc:.2%}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["DOWN", "UP"]))

    # ── Save ──────────────────────────────────────────────────────────────────
    output_path = f"model/advanced_{model_type}_model.pkl"
    os.makedirs("model", exist_ok=True)

    if model_type in ("lstm", "bilstm"):
        lstm_weights_path = output_path.replace(".pkl", "_weights.h5")
        model.save(lstm_weights_path)
        joblib.dump(
            {
                "model":        None,
                "lstm_path":    lstm_weights_path,
                "model_type":   model_type,
                "feature_cols": selected_features,
                "scaler":       scaler,
                "use_scaling":  use_scaling,
            },
            output_path,
        )
        print(f"Keras weights → {lstm_weights_path}")
    else:
        joblib.dump(
            {
                "model":        model,
                "model_type":   model_type,
                "feature_cols": selected_features,
                "scaler":       scaler,
                "use_scaling":  use_scaling,
            },
            output_path,
        )
    print(f"\nModel saved → {output_path}")
    return acc


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Advanced multi-ticker training with feature selection and scaling.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--tickers", nargs="+", required=True,
                        help="Stock ticker symbols")
    parser.add_argument("--model", default="lightgbm",
                        choices=["lightgbm", "random_forest", "stacker", "ensemble", "lstm", "bilstm"])
    parser.add_argument("--years", type=int, default=DEFAULT_TRAINING_YEARS,
                        help=f"Years of training data per ticker (default: {DEFAULT_TRAINING_YEARS})")
    parser.add_argument("--max-features", type=int, default=30,
                        help="Max features after selection (default: 30)")
    parser.add_argument("--no-augmentation",      action="store_true")
    parser.add_argument("--no-feature-selection", action="store_true")
    parser.add_argument("--no-scaling",           action="store_true")
    parser.add_argument("--force-refresh",        action="store_true",
                        help="Bypass cache and re-download all tickers")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    try:
        train_advanced_model(
            tickers=[t.upper() for t in args.tickers],
            model_type=args.model,
            years=args.years,
            use_augmentation=not args.no_augmentation,
            use_feature_selection=not args.no_feature_selection,
            use_scaling=not args.no_scaling,
            max_features=args.max_features,
            force_refresh=args.force_refresh,
        )
    except Exception as exc:
        logger.error("Advanced training failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
