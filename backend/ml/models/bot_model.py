"""Training and evaluation pipeline for the MisTrack AI Bot Account Detector.

Dataset:
    Cresci-2017 (``genuine_accounts`` and ``social_spambots_1`` user records).
    Original raw files under ``data/raw/`` are never modified; the engineered
    feature table is exported separately to ``data/processed/bot_dataset_enriched.csv``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


MODELS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODELS_DIR.parents[2]
CRESCI_BASE_DIR = (
    PROJECT_ROOT / "data" / "raw" / "cresci-2017.csv" / "datasets_full.csv"
)
RAW_GENUINE_PATH = (
    CRESCI_BASE_DIR / "genuine_accounts.csv" / "genuine_accounts.csv" / "users.csv"
)
RAW_SPAMBOT_PATH = (
    CRESCI_BASE_DIR / "social_spambots_1.csv" / "social_spambots_1.csv" / "users.csv"
)
PROCESSED_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "bot_dataset_enriched.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "bot_model.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "bot_model_metadata.json"

BASELINE_FEATURES = [
    "followers_to_friends_ratio",
    "avg_daily_posts",
]

ENRICHED_COLUMNS = [
    "statuses_count",
    "followers_count",
    "friends_count",
    "followers_to_friends_ratio",
    "account_age_days",
    "avg_daily_posts",
    "is_zero_followers",
    "posts_per_follower",
    "friends_per_follower",
    "friends_per_day",
    "followers_per_day",
]

# Exclude raw account_age_days from model inputs because social_spambots_1 has
# a narrow crawl-wave creation cluster (872-875 days) that does not generalize
# to newly created bots; account_age_days is still used to compute rate features.
MODEL_FEATURES = [
    "statuses_count",
    "followers_count",
    "friends_count",
    "followers_to_friends_ratio",
    "avg_daily_posts",
    "is_zero_followers",
    "posts_per_follower",
    "friends_per_follower",
    "friends_per_day",
    "followers_per_day",
]

# Domain-grounded monotonic constraints aligned with MODEL_FEATURES order:
# lower follower count / ratio increases bot likelihood (-1), while zero
# followers and high following/posting-per-follower ratios increase it (+1).
MONOTONE_CONSTRAINTS = (0, -1, 1, -1, 0, 1, 1, 1, 1, -1)


def load_raw_cresci_dataset(
    genuine_path: Path = RAW_GENUINE_PATH,
    spambot_path: Path = RAW_SPAMBOT_PATH,
) -> pd.DataFrame:
    """Load and combine Cresci-2017 genuine and spambot user CSV files."""
    if not genuine_path.exists():
        raise FileNotFoundError(f"Genuine accounts file not found: {genuine_path}")
    if not spambot_path.exists():
        raise FileNotFoundError(f"Spambot accounts file not found: {spambot_path}")

    genuine_df = pd.read_csv(genuine_path, low_memory=False)
    spambot_df = pd.read_csv(spambot_path, low_memory=False)

    genuine_df["label"] = 0
    spambot_df["label"] = 1

    combined = pd.concat([genuine_df, spambot_df], ignore_index=True)
    if "id" in combined.columns:
        combined = combined.drop_duplicates(subset=["id"], keep="first").reset_index(
            drop=True
        )
    return combined


def _parse_utc_timestamp(series: pd.Series) -> pd.Series:
    """Parse mixed Twitter timestamp strings cleanly into UTC datetimes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(series, errors="coerce", utc=True)


def engineer_bot_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free account-level behavioral features for bot detection."""
    out = pd.DataFrame(index=df.index)

    statuses = pd.to_numeric(df.get("statuses_count"), errors="coerce").clip(lower=0)
    followers = pd.to_numeric(df.get("followers_count"), errors="coerce").clip(lower=0)
    friends = pd.to_numeric(df.get("friends_count"), errors="coerce").clip(lower=0)

    if "account_age_days" in df.columns:
        account_age = pd.to_numeric(df["account_age_days"], errors="coerce").clip(
            lower=1.0
        )
    else:
        created = _parse_utc_timestamp(df["created_at"])
        reference = (
            _parse_utc_timestamp(df["crawled_at"])
            if "crawled_at" in df.columns
            else pd.Timestamp.now(tz="UTC")
        )
        account_age = ((reference - created).dt.total_seconds() / 86400.0).clip(
            lower=1.0
        )

    out["statuses_count"] = statuses
    out["followers_count"] = followers
    out["friends_count"] = friends
    out["followers_to_friends_ratio"] = followers / friends.clip(lower=1.0)
    out["account_age_days"] = account_age
    out["avg_daily_posts"] = statuses / account_age
    out["is_zero_followers"] = np.where(
        followers.isna(), np.nan, (followers == 0).astype(float)
    )
    out["posts_per_follower"] = statuses / followers.clip(lower=1.0)
    out["friends_per_follower"] = friends / followers.clip(lower=1.0)
    out["friends_per_day"] = friends / account_age
    out["followers_per_day"] = followers / account_age

    if "label" in df.columns:
        out["label"] = pd.to_numeric(df["label"], errors="coerce").astype(int)

    return out


def prepare_and_save_dataset(
    processed_path: Path = PROCESSED_DATASET_PATH,
    genuine_path: Path = RAW_GENUINE_PATH,
    spambot_path: Path = RAW_SPAMBOT_PATH,
) -> pd.DataFrame:
    """Build enriched bot dataset from raw Cresci-2017 CSVs and save to disk."""
    raw_df = load_raw_cresci_dataset(genuine_path=genuine_path, spambot_path=spambot_path)
    enriched_df = engineer_bot_features(raw_df)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(processed_path, index=False)
    return enriched_df


def build_baseline_pipeline() -> Pipeline:
    """Recreate the original 2-feature XGBoost baseline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.3,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )


def build_improved_pipeline(scale_pos_weight: float) -> Pipeline:
    """Build the regularized, imbalance-aware XGBoost pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=3,
                    learning_rate=0.1,
                    min_child_weight=3,
                    reg_lambda=1.0,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    scale_pos_weight=scale_pos_weight,
                    monotone_constraints=MONOTONE_CONSTRAINTS,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute binary classification metrics for bot detection."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "class_0_f1": float(f1_score(y_true, y_pred, pos_label=0)),
        "class_1_precision": float(precision_score(y_true, y_pred, pos_label=1)),
        "class_1_recall": float(recall_score(y_true, y_pred, pos_label=1)),
        "class_1_f1": float(f1_score(y_true, y_pred, pos_label=1)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, digits=4),
    }


def train_and_evaluate(
    processed_path: Path = PROCESSED_DATASET_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metadata_output_path: Path = DEFAULT_METADATA_PATH,
) -> dict[str, Any]:
    """Prepare dataset, compare baseline vs improved XGBoost, and save artifacts."""
    df = prepare_and_save_dataset(processed_path=processed_path)

    X = df[ENRICHED_COLUMNS]
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    class_counts = {int(k): int(v) for k, v in pd.Series(y).value_counts().items()}
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    print(f"Saved enriched dataset to {processed_path} ({df.shape[0]} rows, {len(ENRICHED_COLUMNS)} engineered features)")
    print(f"Class distribution: {class_counts} (scale_pos_weight={scale_pos_weight:.4f})")
    print(f"Train/Test split: {len(X_train)} train / {len(X_test)} test (stratified 80/20)")

    # 1. Baseline evaluation (original 2 features)
    baseline_pipe = build_baseline_pipeline()
    baseline_pipe.fit(X_train[BASELINE_FEATURES], y_train)
    base_train_prob = baseline_pipe.predict_proba(X_train[BASELINE_FEATURES])[:, 1]
    base_test_prob = baseline_pipe.predict_proba(X_test[BASELINE_FEATURES])[:, 1]
    baseline_train_metrics = evaluate_predictions(y_train, base_train_prob)
    baseline_test_metrics = evaluate_predictions(y_test, base_test_prob)

    print("\n=== Baseline (Original 2-Feature XGBClassifier) ===")
    print(
        f"Train -> Acc: {baseline_train_metrics['accuracy']:.4f}, "
        f"Macro F1: {baseline_train_metrics['macro_f1']:.4f}, "
        f"ROC-AUC: {baseline_train_metrics['roc_auc']:.4f}"
    )
    print(
        f"Test  -> Acc: {baseline_test_metrics['accuracy']:.4f}, "
        f"Macro F1: {baseline_test_metrics['macro_f1']:.4f}, "
        f"F1(1): {baseline_test_metrics['class_1_f1']:.4f}, "
        f"ROC-AUC: {baseline_test_metrics['roc_auc']:.4f}, "
        f"PR-AUC: {baseline_test_metrics['pr_auc']:.4f}"
    )
    print(baseline_test_metrics["classification_report"])
    print("Baseline Confusion Matrix:", baseline_test_metrics["confusion_matrix"])

    # 2. 5-fold stratified CV on training split only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    improved_pipe = build_improved_pipeline(scale_pos_weight=scale_pos_weight)
    oof_probs = cross_val_predict(
        improved_pipe,
        X_train[MODEL_FEATURES],
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    cv_metrics = evaluate_predictions(y_train, oof_probs)

    print("\n=== Improved Model (5-Fold Stratified OOF CV on Train Split) ===")
    print(
        f"CV -> Acc: {cv_metrics['accuracy']:.4f}, "
        f"Macro F1: {cv_metrics['macro_f1']:.4f}, "
        f"F1(0): {cv_metrics['class_0_f1']:.4f}, "
        f"F1(1): {cv_metrics['class_1_f1']:.4f}, "
        f"ROC-AUC: {cv_metrics['roc_auc']:.4f}, "
        f"PR-AUC: {cv_metrics['pr_auc']:.4f}"
    )

    # 3. Fit final improved model on full training split & evaluate once on test
    improved_pipe.fit(X_train[MODEL_FEATURES], y_train)
    imp_train_prob = improved_pipe.predict_proba(X_train[MODEL_FEATURES])[:, 1]
    imp_test_prob = improved_pipe.predict_proba(X_test[MODEL_FEATURES])[:, 1]
    imp_train_metrics = evaluate_predictions(y_train, imp_train_prob)
    imp_test_metrics = evaluate_predictions(y_test, imp_test_prob)

    print("\n=== Improved Model (Final Train vs Held-Out Test) ===")
    print(
        f"Train -> Acc: {imp_train_metrics['accuracy']:.4f}, "
        f"Macro F1: {imp_train_metrics['macro_f1']:.4f}, "
        f"ROC-AUC: {imp_train_metrics['roc_auc']:.4f}"
    )
    print(
        f"Test  -> Acc: {imp_test_metrics['accuracy']:.4f}, "
        f"Macro F1: {imp_test_metrics['macro_f1']:.4f}, "
        f"F1(0): {imp_test_metrics['class_0_f1']:.4f}, "
        f"F1(1): {imp_test_metrics['class_1_f1']:.4f}, "
        f"ROC-AUC: {imp_test_metrics['roc_auc']:.4f}, "
        f"PR-AUC: {imp_test_metrics['pr_auc']:.4f}"
    )
    print(imp_test_metrics["classification_report"])
    print("Improved Confusion Matrix:", imp_test_metrics["confusion_matrix"])

    importances = improved_pipe.named_steps["classifier"].feature_importances_
    importance_df = pd.DataFrame(
        {"feature": MODEL_FEATURES, "importance": importances}
    ).sort_values(by="importance", ascending=False)
    print("\nFeature Importances:")
    print(importance_df.to_string(index=False))

    # 4. Save artifacts
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(improved_pipe, model_output_path)

    metadata = {
        "model_type": "XGBClassifier (with SimpleImputer + monotonic behavioral constraints)",
        "dataset_path": str(processed_path.relative_to(PROJECT_ROOT)),
        "dataset_rows": int(df.shape[0]),
        "class_distribution": class_counts,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "scale_pos_weight": scale_pos_weight,
        "feature_columns": MODEL_FEATURES,
        "feature_importances": {
            row["feature"]: float(row["importance"])
            for _, row in importance_df.iterrows()
        },
        "baseline_train_metrics": {
            k: v for k, v in baseline_train_metrics.items() if k != "classification_report"
        },
        "baseline_test_metrics": {
            k: v for k, v in baseline_test_metrics.items() if k != "classification_report"
        },
        "cv_oof_metrics": {
            k: v for k, v in cv_metrics.items() if k != "classification_report"
        },
        "improved_train_metrics": {
            k: v for k, v in imp_train_metrics.items() if k != "classification_report"
        },
        "improved_test_metrics": {
            k: v for k, v in imp_test_metrics.items() if k != "classification_report"
        },
    }
    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved bot model to {model_output_path}")
    print(f"Saved evaluation metadata to {metadata_output_path}")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
