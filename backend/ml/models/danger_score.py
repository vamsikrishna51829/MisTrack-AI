"""Training, evaluation, and inference for the MisTrack AI Danger Score Regressor.

Workflow:
    1. Generate 1,000 diverse misinformation scenarios and rate their danger
       (0-100) using Google Gemini, storing the labeled dataset in
       ``data/processed/danger_score.csv``.
    2. Train and tune a Ridge Regression pipeline using 5-fold cross-validation
       on the training split only, then evaluate on a held-out test split with
       MAE, RMSE, and R^2.
    3. Export ``backend/ml/models/danger_model.joblib`` and expose
       ``compute_danger_score(signals_dict)`` for inference.
"""

from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


MODELS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODELS_DIR.parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "danger_score.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "danger_model.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "danger_model_metadata.json"

FEATURE_COLUMNS = [
    "virality_prob",
    "bot_percentage",
    "mutation_severity",
    "sentiment_extremity",
    "reach_score",
]

MUTATION_SEVERITY_MAP: dict[str, int] = {
    "original": 0,
    "context_removal": 1,
    "context removal": 1,
    "exaggeration": 2,
    "reversal": 3,
}
SEVERITY_TO_LABEL: dict[int, str] = {
    0: "original",
    1: "context_removal",
    2: "exaggeration",
    3: "reversal",
}

MAX_RAW_REACH = 1_000_000.0


def normalize_reach_score(raw_reach: float) -> float:
    """Log-normalize raw reach/followers count into [0.0, 1.0]."""
    clipped = max(float(raw_reach), 0.0)
    return float(np.clip(np.log1p(clipped) / np.log1p(MAX_RAW_REACH), 0.0, 1.0))


def resolve_mutation_severity(value: Any) -> float:
    """Convert mutation label or numeric severity into [0.0, 3.0]."""
    if isinstance(value, str):
        key = value.strip().lower().replace("-", "_")
        if key in MUTATION_SEVERITY_MAP:
            return float(MUTATION_SEVERITY_MAP[key])
        try:
            return float(np.clip(float(key), 0.0, 3.0))
        except ValueError as exc:
            raise ValueError(f"Unknown mutation type: {value!r}") from exc
    if value is None:
        return 0.0
    return float(np.clip(float(value), 0.0, 3.0))


def generate_scenarios(count: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate diverse, reproducible misinformation danger scenarios."""
    rng = np.random.default_rng(seed)

    # Guarantee corner extremes exist alongside uniform coverage.
    virality = rng.uniform(0.0, 1.0, size=count)
    bot_pct = rng.uniform(0.0, 1.0, size=count)
    mutation_sev = rng.integers(0, 4, size=count)
    sentiment_ext = rng.uniform(0.0, 1.0, size=count)
    raw_reach = np.exp(rng.uniform(np.log(10.0), np.log(MAX_RAW_REACH), size=count))
    reach_score = np.array([normalize_reach_score(r) for r in raw_reach])

    # Include explicit min/max boundary scenarios in the first two rows.
    if count >= 2:
        virality[0], bot_pct[0], mutation_sev[0], sentiment_ext[0], raw_reach[0] = (
            0.0,
            0.0,
            0,
            0.0,
            0.0,
        )
        reach_score[0] = 0.0
        virality[1], bot_pct[1], mutation_sev[1], sentiment_ext[1], raw_reach[1] = (
            1.0,
            1.0,
            3,
            1.0,
            MAX_RAW_REACH,
        )
        reach_score[1] = 1.0

    return pd.DataFrame(
        {
            "virality_prob": np.round(virality, 4),
            "bot_percentage": np.round(bot_pct, 4),
            "mutation_severity": mutation_sev.astype(int),
            "sentiment_extremity": np.round(sentiment_ext, 4),
            "reach_score": np.round(reach_score, 4),
            "raw_reach": np.round(raw_reach, 1),
        }
    )


def _extract_response_text(content: Any) -> str:
    """Normalize LangChain Gemini response content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _parse_score_batch(raw_text: str, expected_len: int) -> list[float]:
    """Parse and validate a JSON array of danger scores in [0, 100]."""
    match = re.search(r"\[.*\]", raw_text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Could not locate JSON array in Gemini response: {raw_text[:200]}")

    parsed = json.loads(match.group(0))
    if not isinstance(parsed, list) or len(parsed) != expected_len:
        raise ValueError(
            f"Expected {expected_len} scores, got {len(parsed) if isinstance(parsed, list) else type(parsed)}"
        )

    scores: list[float] = []
    for item in parsed:
        score = float(item)
        if np.isnan(score) or np.isinf(score):
            raise ValueError(f"Invalid score value: {item}")
        scores.append(float(np.clip(round(score, 2), 0.0, 100.0)))
    return scores


def label_scenarios_with_gemini(
    scenarios_df: pd.DataFrame,
    batch_size: int = 50,
    delay_seconds: float = 4.2,
    max_retries: int = 4,
) -> pd.DataFrame:
    """Rate synthetic scenarios on a 0-100 danger scale using Gemini."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.0,
    )

    all_scores: list[float] = []
    total = len(scenarios_df)
    for start in range(0, total, batch_size):
        batch = scenarios_df.iloc[start : start + batch_size]
        lines = []
        for idx, (_, row) in enumerate(batch.iterrows(), start=1):
            mutation_name = SEVERITY_TO_LABEL[int(row["mutation_severity"])]
            lines.append(
                f"{idx}. virality={row['virality_prob']:.4f}, "
                f"bot_pct={row['bot_percentage']:.4f}, "
                f"mutation={mutation_name} (severity={int(row['mutation_severity'])}/3), "
                f"sentiment_extremity={row['sentiment_extremity']:.4f}, "
                f"reach={int(row['raw_reach'])} (reach_score={row['reach_score']:.4f})"
            )

        prompt = (
            "You are a trust-and-safety risk analyst scoring misinformation danger from 0.0 to 100.0.\n"
            "Scoring guidelines:\n"
            "- Higher virality, higher bot_pct, worse mutation (original < context_removal < exaggeration < reversal), "
            "stronger sentiment_extremity, and larger reach_score should consistently increase danger.\n"
            "- Minimum risk (all zeros, original, zero reach) should be near 0.\n"
            "- Maximum risk (virality=1, bot_pct=1, reversal, sentiment_extremity=1, reach_score=1) should be near 100.\n"
            f"Return ONLY a valid JSON array of {len(batch)} floats in [0, 100], in exact order, with no markdown.\n\n"
            "Scenarios:\n" + "\n".join(lines)
        )

        batch_scores: list[float] | None = None
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                response = llm.invoke(prompt)
                raw_text = _extract_response_text(response.content)
                batch_scores = _parse_score_batch(raw_text, expected_len=len(batch))
                break
            except Exception as exc:
                last_error = exc
                wait_time = delay_seconds * attempt
                print(
                    f"Batch {start}-{start + len(batch)} attempt {attempt} failed ({exc}); "
                    f"retrying in {wait_time:.1f}s..."
                )
                time.sleep(wait_time)

        if batch_scores is None:
            raise RuntimeError(
                f"Failed to label batch {start}-{start + len(batch)} via Gemini"
            ) from last_error

        all_scores.extend(batch_scores)
        print(f"Labeled {min(start + batch_size, total)}/{total} scenarios with Gemini")
        if start + batch_size < total:
            time.sleep(delay_seconds)

    labeled = scenarios_df.copy()
    labeled["danger_score"] = all_scores
    return labeled


def load_or_generate_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    num_scenarios: int = 1000,
    regenerate: bool = False,
) -> pd.DataFrame:
    """Load existing 1000-row dataset or generate it via Gemini if missing."""
    required = {*FEATURE_COLUMNS, "danger_score"}
    if dataset_path.exists() and not regenerate:
        existing = pd.read_csv(dataset_path)
        if required.issubset(existing.columns) and len(existing) >= num_scenarios:
            return existing

    scenarios = generate_scenarios(count=num_scenarios, seed=42)
    labeled = label_scenarios_with_gemini(scenarios)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(dataset_path, index=False)
    print(f"Saved {len(labeled)} labeled scenarios to {dataset_path}")
    return labeled


def build_baseline_pipeline() -> Pipeline:
    """Baseline unscaled Ridge Regression with default alpha=1.0."""
    return Pipeline([("regressor", Ridge(alpha=1.0))])


def build_ridge_pipeline(alpha: float = 1.0, poly_degree: int = 1) -> Pipeline:
    """Build a scaled Ridge Regression pipeline (optionally with degree-2 interactions)."""
    steps: list[tuple[str, Any]] = []
    if poly_degree > 1:
        steps.append(
            ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False))
        )
    steps.append(("scaler", StandardScaler()))
    steps.append(("regressor", Ridge(alpha=alpha)))
    return Pipeline(steps)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 for regression predictions."""
    clipped_pred = np.clip(y_pred, 0.0, 100.0)
    return {
        "mae": float(mean_absolute_error(y_true, clipped_pred)),
        "rmse": float(root_mean_squared_error(y_true, clipped_pred)),
        "r2": float(r2_score(y_true, clipped_pred)),
    }


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metadata_output_path: Path = DEFAULT_METADATA_PATH,
    regenerate: bool = False,
) -> dict[str, Any]:
    """Train, tune via CV, evaluate, and export the Ridge Danger Score Regressor."""
    df = load_or_generate_dataset(
        dataset_path=dataset_path,
        num_scenarios=1000,
        regenerate=regenerate,
    )

    X = df[FEATURE_COLUMNS].astype(float)
    y = df["danger_score"].astype(float).to_numpy()

    # Quantile stratification keeps danger_score distribution balanced across train/test.
    bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=bins,
    )

    print(f"Dataset: {len(df)} rows, {len(FEATURE_COLUMNS)} features")
    print(
        f"Target summary: min={y.min():.2f}, mean={y.mean():.2f}, "
        f"std={y.std():.2f}, max={y.max():.2f}"
    )
    print(f"Train/Test split: {len(X_train)} train / {len(X_test)} test (80/20)")

    # 1. Baseline Ridge
    baseline_pipe = build_baseline_pipeline()
    baseline_pipe.fit(X_train, y_train)
    base_train_metrics = evaluate_regression(y_train, baseline_pipe.predict(X_train))
    base_test_metrics = evaluate_regression(y_test, baseline_pipe.predict(X_test))
    print(
        f"\nBaseline Ridge (raw features, alpha=1.0) -> "
        f"Train R2={base_train_metrics['r2']:.4f}, "
        f"Test MAE={base_test_metrics['mae']:.4f}, "
        f"RMSE={base_test_metrics['rmse']:.4f}, "
        f"R2={base_test_metrics['r2']:.4f}"
    )

    # 2. Tune alpha and degree strictly using 5-fold CV on training split
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    best_cfg: dict[str, Any] | None = None
    for degree in (1, 2):
        for alpha in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0):
            candidate = build_ridge_pipeline(alpha=alpha, poly_degree=degree)
            oof_pred = cross_val_predict(candidate, X_train, y_train, cv=cv)
            metrics = evaluate_regression(y_train, oof_pred)
            if best_cfg is None or metrics["rmse"] < best_cfg["cv_metrics"]["rmse"]:
                best_cfg = {
                    "poly_degree": degree,
                    "alpha": alpha,
                    "cv_metrics": metrics,
                }

    assert best_cfg is not None
    print(
        f"\nBest CV config: degree={best_cfg['poly_degree']}, alpha={best_cfg['alpha']} -> "
        f"CV MAE={best_cfg['cv_metrics']['mae']:.4f}, "
        f"RMSE={best_cfg['cv_metrics']['rmse']:.4f}, "
        f"R2={best_cfg['cv_metrics']['r2']:.4f}"
    )

    # 3. Fit final tuned Ridge model on full training split & evaluate once on test
    best_pipe = build_ridge_pipeline(
        alpha=best_cfg["alpha"],
        poly_degree=best_cfg["poly_degree"],
    )
    best_pipe.fit(X_train, y_train)
    train_metrics = evaluate_regression(y_train, best_pipe.predict(X_train))
    test_metrics = evaluate_regression(y_test, best_pipe.predict(X_test))

    print("\n=== Tuned Ridge Regression (Final Train vs Held-Out Test) ===")
    print(
        f"Train -> MAE={train_metrics['mae']:.4f}, "
        f"RMSE={train_metrics['rmse']:.4f}, R2={train_metrics['r2']:.4f}"
    )
    print(
        f"Test  -> MAE={test_metrics['mae']:.4f}, "
        f"RMSE={test_metrics['rmse']:.4f}, R2={test_metrics['r2']:.4f}"
    )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, model_output_path)

    # Record standardized linear coefficients when poly_degree==1 (or top terms)
    ridge_step: Ridge = best_pipe.named_steps["regressor"]
    if "poly" in best_pipe.named_steps:
        feature_names = list(best_pipe.named_steps["poly"].get_feature_names_out(FEATURE_COLUMNS))
    else:
        feature_names = list(FEATURE_COLUMNS)
    coef_map = {
        name: float(coef) for name, coef in zip(feature_names, ridge_step.coef_)
    }

    metadata = {
        "model_type": "Ridge Regression Pipeline",
        "dataset_path": str(dataset_path.relative_to(PROJECT_ROOT)),
        "dataset_rows": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "feature_columns": FEATURE_COLUMNS,
        "selected_hyperparameters": {
            "poly_degree": best_cfg["poly_degree"],
            "alpha": best_cfg["alpha"],
        },
        "intercept": float(ridge_step.intercept_),
        "coefficients": coef_map,
        "baseline_train_metrics": base_train_metrics,
        "baseline_test_metrics": base_test_metrics,
        "cv_metrics": best_cfg["cv_metrics"],
        "improved_train_metrics": train_metrics,
        "improved_test_metrics": test_metrics,
    }
    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved danger model to {model_output_path}")
    print(f"Saved evaluation metadata to {metadata_output_path}")
    return metadata


@lru_cache(maxsize=2)
def load_danger_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the trained Ridge Regression danger model from disk (cached)."""
    resolved_path = Path(model_path)
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Danger model artifact not found at {resolved_path}. "
            "Run danger_score.py first to train and export the model."
        )
    return joblib.load(resolved_path)


def _prepare_signals_frame(signals_dict: dict[str, Any]) -> pd.DataFrame:
    """Normalize diverse caller signal keys into the 5-feature DataFrame."""
    if not isinstance(signals_dict, dict):
        raise TypeError("signals_dict must be a dictionary.")

    virality = signals_dict.get(
        "virality_prob", signals_dict.get("virality_probability", 0.0)
    )
    bot_pct = signals_dict.get(
        "bot_percentage",
        signals_dict.get("bot_pct", signals_dict.get("bot_probability", 0.0)),
    )

    mutation_raw = signals_dict.get(
        "mutation_severity", signals_dict.get("mutation_type", 0)
    )
    mutation_sev = resolve_mutation_severity(mutation_raw)

    if "sentiment_extremity" in signals_dict and signals_dict["sentiment_extremity"] is not None:
        sentiment_ext = abs(float(signals_dict["sentiment_extremity"]))
    elif "sentiment_polarity" in signals_dict and signals_dict["sentiment_polarity"] is not None:
        sentiment_ext = abs(float(signals_dict["sentiment_polarity"]))
    else:
        sentiment_ext = 0.0

    if "reach_score" in signals_dict and signals_dict["reach_score"] is not None:
        reach_score = float(signals_dict["reach_score"])
    else:
        raw_reach = signals_dict.get(
            "reach", signals_dict.get("followers_count", signals_dict.get("score", 0.0))
        )
        reach_score = normalize_reach_score(0.0 if raw_reach is None else float(raw_reach))

    row = {
        "virality_prob": float(np.clip(0.0 if virality is None else float(virality), 0.0, 1.0)),
        "bot_percentage": float(np.clip(0.0 if bot_pct is None else float(bot_pct), 0.0, 1.0)),
        "mutation_severity": mutation_sev,
        "sentiment_extremity": float(np.clip(sentiment_ext, 0.0, 1.0)),
        "reach_score": float(np.clip(reach_score, 0.0, 1.0)),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def compute_danger_score(
    signals_dict: dict[str, Any],
    model: Any | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> float:
    """Predict a 0-100 danger score from aggregated misinformation signals."""
    loaded_model = model if model is not None else load_danger_model(model_path)
    feature_frame = _prepare_signals_frame(signals_dict)
    raw_score = float(loaded_model.predict(feature_frame)[0])
    return float(np.clip(raw_score, 0.0, 100.0))


def compute_danger_score_breakdown(
    signals_dict: dict[str, Any],
    model: Any | None = None,
) -> dict[str, Any]:
    """Return the clipped 0-100 danger score plus normalized input signals."""
    feature_frame = _prepare_signals_frame(signals_dict)
    score = compute_danger_score(signals_dict, model=model)
    return {
        "danger_score": round(score, 2),
        "signals": feature_frame.iloc[0].to_dict(),
    }


if __name__ == "__main__":
    train_and_evaluate()
