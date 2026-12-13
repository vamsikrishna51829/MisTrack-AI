"""Training and evaluation pipeline for the MisTrack AI Virality Predictor.

Note on labels:
    ``data/processed/virality_dataset.csv`` derives from FakeNewsNet
    (GossipCop headlines), where ``label=1`` indicates fake news (used as a
    proxy for viral-prone misinformation) and ``label=0`` indicates real news.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob


MODELS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODELS_DIR.parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "virality_dataset.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "virality_model.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "virality_model_metadata.json"

BASE_NUMERIC_COLUMNS = [
    "title_word_count",
    "title_char_count",
    "title_exclamation_count",
    "title_question_count",
    "title_uppercase_ratio",
    "title_sentiment",
]

ENGINEERED_NUMERIC_COLUMNS = BASE_NUMERIC_COLUMNS + [
    "title_digit_count",
    "title_quote_count",
    "title_colon_dash_count",
    "title_all_caps_words",
    "title_avg_word_len",
    "title_subjectivity",
]


def load_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load and validate the processed virality dataset."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Virality dataset not found at {dataset_path}. "
            "Ensure data/processed/virality_dataset.csv exists."
        )

    df = pd.read_csv(dataset_path)
    required_cols = {"title", "label", *BASE_NUMERIC_COLUMNS}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["title", "label"]).copy()
    df["title"] = df["title"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add leak-free lexical, punctuation, and subjectivity features from titles."""
    out = df.copy()
    titles = out["title"].fillna("").astype(str)

    out["title_digit_count"] = titles.str.count(r"\d")
    out["title_quote_count"] = titles.str.count(r"[\"\'‘’“”]")
    out["title_colon_dash_count"] = titles.str.count(r"[:—–\-]")
    out["title_all_caps_words"] = titles.apply(
        lambda text: sum(1 for word in text.split() if len(word) > 1 and word.isupper())
    )
    out["title_avg_word_len"] = out["title_char_count"] / np.maximum(
        out["title_word_count"], 1
    )
    out["title_subjectivity"] = titles.apply(
        lambda text: float(TextBlob(text).sentiment.subjectivity)
    )
    return out


def build_baseline_pipeline(numeric_columns: list[str]) -> Pipeline:
    """Recreate the original baseline Random Forest + TF-IDF pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("word_tfidf", TfidfVectorizer(max_features=1000), "title"),
            ("num", "passthrough", numeric_columns),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=100,
        random_state=50,
        class_weight="balanced",
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def build_improved_pipeline(numeric_columns: list[str]) -> Pipeline:
    """Build the improved regularized ensemble pipeline (LogReg + SVD Random Forest)."""
    sparse_text_and_num = ColumnTransformer(
        transformers=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=30000,
                    sublinear_tf=True,
                ),
                "title",
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    max_features=25000,
                    sublinear_tf=True,
                ),
                "title",
            ),
            ("num", StandardScaler(), numeric_columns),
        ]
    )

    dense_svd_and_num = ColumnTransformer(
        transformers=[
            (
                "svd_text",
                Pipeline(
                    [
                        (
                            "tfidf",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=15000,
                                sublinear_tf=True,
                            ),
                        ),
                        ("svd", TruncatedSVD(n_components=150, random_state=42)),
                    ]
                ),
                "title",
            ),
            ("num", "passthrough", numeric_columns),
        ]
    )

    lr_branch = Pipeline(
        [
            ("features", sparse_text_and_num),
            ("clf", LogisticRegression(C=1.5, max_iter=1000, random_state=42)),
        ]
    )
    rf_branch = Pipeline(
        [
            ("features", dense_svd_and_num),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=25,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    ensemble = VotingClassifier(
        estimators=[("lr", lr_branch), ("rf", rf_branch)],
        voting="soft",
        weights=[2, 1],
    )
    return Pipeline([("classifier", ensemble)])


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select probability threshold on CV predictions to maximize Macro F1."""
    best_threshold = 0.50
    best_macro_f1 = -1.0
    for threshold in np.linspace(0.25, 0.65, 41):
        preds = (y_prob >= threshold).astype(int)
        macro_f1 = f1_score(y_true, preds, average="macro")
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_threshold = float(round(threshold, 4))
    return best_threshold


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute classification metrics for binary predictions."""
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
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metadata_output_path: Path = DEFAULT_METADATA_PATH,
) -> dict[str, Any]:
    """Train baseline and improved virality models, compare metrics, and save artifacts."""
    raw_df = load_dataset(dataset_path)
    df = engineer_features(raw_df)

    feature_cols = ["title", *ENGINEERED_NUMERIC_COLUMNS]
    X = df[feature_cols]
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    class_counts = {int(k): int(v) for k, v in pd.Series(y).value_counts().items()}
    print(f"Dataset shape: {raw_df.shape[0]} rows, {len(ENGINEERED_NUMERIC_COLUMNS) + 1} input columns")
    print(f"Class distribution: {class_counts}")
    print(f"Train/Test split: {len(X_train)} train / {len(X_test)} test (stratified 80/20)")

    # 1. Baseline evaluation
    baseline_pipe = build_baseline_pipeline(BASE_NUMERIC_COLUMNS)
    baseline_pipe.fit(X_train[["title", *BASE_NUMERIC_COLUMNS]], y_train)
    base_train_prob = baseline_pipe.predict_proba(X_train[["title", *BASE_NUMERIC_COLUMNS]])[:, 1]
    base_test_prob = baseline_pipe.predict_proba(X_test[["title", *BASE_NUMERIC_COLUMNS]])[:, 1]
    baseline_train_metrics = evaluate_predictions(y_train, base_train_prob, threshold=0.50)
    baseline_test_metrics = evaluate_predictions(y_test, base_test_prob, threshold=0.50)

    print("\n=== Baseline (Original RF + Unigram TF-IDF) ===")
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

    # 2. Cross-validation & threshold selection on training split only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    improved_pipe = build_improved_pipeline(ENGINEERED_NUMERIC_COLUMNS)
    oof_probs = cross_val_predict(
        improved_pipe,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    optimal_threshold = find_optimal_threshold(y_train, oof_probs)
    cv_metrics = evaluate_predictions(y_train, oof_probs, threshold=optimal_threshold)

    print("\n=== Improved Model (5-Fold Stratified OOF CV on Train Split) ===")
    print(
        f"CV (@threshold={optimal_threshold:.2f}) -> Acc: {cv_metrics['accuracy']:.4f}, "
        f"Macro F1: {cv_metrics['macro_f1']:.4f}, "
        f"F1(0): {cv_metrics['class_0_f1']:.4f}, "
        f"F1(1): {cv_metrics['class_1_f1']:.4f}, "
        f"ROC-AUC: {cv_metrics['roc_auc']:.4f}, "
        f"PR-AUC: {cv_metrics['pr_auc']:.4f}"
    )

    # 3. Fit final improved model on full training split & evaluate once on held-out test split
    improved_pipe.fit(X_train, y_train)
    imp_train_prob = improved_pipe.predict_proba(X_train)[:, 1]
    imp_test_prob = improved_pipe.predict_proba(X_test)[:, 1]
    imp_train_metrics = evaluate_predictions(y_train, imp_train_prob, threshold=optimal_threshold)
    imp_test_metrics = evaluate_predictions(y_test, imp_test_prob, threshold=optimal_threshold)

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

    # 4. Save pipeline and metadata
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(improved_pipe, model_output_path)

    metadata = {
        "model_type": "VotingClassifier(LogisticRegression + TruncatedSVD-RandomForest)",
        "dataset_path": str(dataset_path.relative_to(PROJECT_ROOT)),
        "dataset_rows": int(raw_df.shape[0]),
        "class_distribution": class_counts,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "feature_columns": feature_cols,
        "optimal_threshold": optimal_threshold,
        "baseline_train_metrics": {k: v for k, v in baseline_train_metrics.items() if k != "classification_report"},
        "baseline_test_metrics": {k: v for k, v in baseline_test_metrics.items() if k != "classification_report"},
        "cv_oof_metrics": {k: v for k, v in cv_metrics.items() if k != "classification_report"},
        "improved_train_metrics": {k: v for k, v in imp_train_metrics.items() if k != "classification_report"},
        "improved_test_metrics": {k: v for k, v in imp_test_metrics.items() if k != "classification_report"},
    }
    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved improved model to {model_output_path}")
    print(f"Saved evaluation metadata to {metadata_output_path}")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
