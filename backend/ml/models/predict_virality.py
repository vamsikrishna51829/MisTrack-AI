"""Inference utilities for the MisTrack AI Virality Predictor."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from textblob import TextBlob

try:
    from backend.ml.models.virality_model import (
        DEFAULT_METADATA_PATH,
        DEFAULT_MODEL_PATH,
        ENGINEERED_NUMERIC_COLUMNS,
        engineer_features,
    )
except ImportError:
    from virality_model import (
        DEFAULT_METADATA_PATH,
        DEFAULT_MODEL_PATH,
        ENGINEERED_NUMERIC_COLUMNS,
        engineer_features,
    )


DEFAULT_THRESHOLD = 0.36


@lru_cache(maxsize=2)
def load_virality_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the trained virality sklearn Pipeline from disk (cached)."""
    resolved_path = Path(model_path)
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Virality model artifact not found at {resolved_path}. "
            "Run virality_model.py first to train and export the model."
        )
    return joblib.load(resolved_path)


def load_virality_threshold(
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> float:
    """Read the CV-selected decision threshold from metadata JSON, if present."""
    resolved_path = Path(metadata_path)
    if not resolved_path.exists():
        return DEFAULT_THRESHOLD

    try:
        metadata = json.loads(resolved_path.read_text(encoding="utf-8"))
        return float(metadata.get("optimal_threshold", DEFAULT_THRESHOLD))
    except (OSError, ValueError, TypeError):
        return DEFAULT_THRESHOLD


def _compute_base_title_features(title: str) -> dict[str, float | int]:
    """Compute the 6 base headline features matching virality_dataset.csv."""
    letter_count = sum(1 for ch in title if ch.isalpha())
    upper_count = sum(1 for ch in title if ch.isupper())
    return {
        "title_word_count": len(title.split()),
        "title_char_count": len(title),
        "title_exclamation_count": title.count("!"),
        "title_question_count": title.count("?"),
        "title_uppercase_ratio": (upper_count / letter_count) if letter_count > 0 else 0.0,
        "title_sentiment": float(TextBlob(title).sentiment.polarity) if title else 0.0,
    }


def _prepare_feature_frame(features_dict: dict[str, Any]) -> pd.DataFrame:
    """Normalize an input dictionary into the exact DataFrame schema expected by the pipeline."""
    if not isinstance(features_dict, dict):
        raise TypeError("features_dict must be a dictionary.")

    raw_title = features_dict.get("title", "")
    title = "" if raw_title is None else str(raw_title)

    computed_base = _compute_base_title_features(title)
    row: dict[str, Any] = {"title": title}
    for key, default_val in computed_base.items():
        provided = features_dict.get(key)
        row[key] = default_val if provided is None else float(provided)

    base_df = pd.DataFrame([row])
    engineered_df = engineer_features(base_df)
    return engineered_df[["title", *ENGINEERED_NUMERIC_COLUMNS]]


def predict_virality(
    features_dict: dict[str, Any],
    model: Any | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> float:
    """Predict virality probability in [0.0, 1.0] for a headline/feature dict."""
    loaded_model = model if model is not None else load_virality_model(model_path)
    feature_frame = _prepare_feature_frame(features_dict)
    prob = float(loaded_model.predict_proba(feature_frame)[0, 1])
    return float(np.clip(prob, 0.0, 1.0))


def predict_virality_details(
    features_dict: dict[str, Any],
    model: Any | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Return probability, binary viral prediction, and threshold used."""
    active_threshold = (
        float(threshold) if threshold is not None else load_virality_threshold()
    )
    probability = predict_virality(features_dict, model=model)
    return {
        "virality_probability": probability,
        "is_viral": probability >= active_threshold,
        "threshold": active_threshold,
    }


if __name__ == "__main__":
    samples = [
        {"title": "Did Miley Cyrus and Liam Hemsworth secretly get married?"},
        {"title": "SHOCKING: Secret Cure Revealed Before Doctors Hide It!!!"},
        {"title": "Local city council approves annual infrastructure maintenance budget"},
        {
            "title_word_count": 8,
            "title_char_count": 48,
            "title_exclamation_count": 0,
            "title_question_count": 0,
            "title_uppercase_ratio": 0.1,
            "title_sentiment": 0.0,
        },
    ]
    for sample in samples:
        result = predict_virality_details(sample)
        print(sample.get("title", "<no title>"), "->", result)
