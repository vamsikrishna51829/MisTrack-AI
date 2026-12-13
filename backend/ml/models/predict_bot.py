"""Inference utilities for the MisTrack AI Bot Account Detector."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from backend.ml.models.bot_model import DEFAULT_MODEL_PATH, MODEL_FEATURES
except ImportError:
    from bot_model import DEFAULT_MODEL_PATH, MODEL_FEATURES


DEFAULT_BOT_THRESHOLD = 0.50


@lru_cache(maxsize=2)
def load_bot_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the trained bot-detection sklearn Pipeline from disk (cached)."""
    resolved_path = Path(model_path)
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Bot model artifact not found at {resolved_path}. "
            "Run bot_model.py first to train and export the model."
        )
    return joblib.load(resolved_path)


def _to_float_or_nan(value: Any, min_value: float | None = None) -> float:
    """Safely convert optional numeric inputs to float or NaN for imputation."""
    if value is None:
        return float("nan")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if np.isnan(numeric) or np.isinf(numeric):
        return float("nan")
    if min_value is not None:
        numeric = max(numeric, min_value)
    return numeric


def _prepare_feature_frame(account_features_dict: dict[str, Any]) -> pd.DataFrame:
    """Build a single-row DataFrame matching MODEL_FEATURES for bot inference."""
    if not isinstance(account_features_dict, dict):
        raise TypeError("account_features_dict must be a dictionary.")

    statuses = _to_float_or_nan(account_features_dict.get("statuses_count"), min_value=0.0)
    followers = _to_float_or_nan(account_features_dict.get("followers_count"), min_value=0.0)
    friends = _to_float_or_nan(account_features_dict.get("friends_count"), min_value=0.0)
    account_age = _to_float_or_nan(account_features_dict.get("account_age_days"), min_value=1.0)

    ratio = _to_float_or_nan(
        account_features_dict.get("followers_to_friends_ratio"), min_value=0.0
    )
    if np.isnan(ratio) and not np.isnan(followers) and not np.isnan(friends):
        ratio = followers / max(friends, 1.0)

    avg_daily_posts = _to_float_or_nan(
        account_features_dict.get("avg_daily_posts"), min_value=0.0
    )
    if np.isnan(avg_daily_posts) and not np.isnan(statuses) and not np.isnan(account_age):
        avg_daily_posts = statuses / account_age

    is_zero_followers = _to_float_or_nan(account_features_dict.get("is_zero_followers"))
    if np.isnan(is_zero_followers) and not np.isnan(followers):
        is_zero_followers = 1.0 if followers == 0.0 else 0.0

    posts_per_follower = _to_float_or_nan(
        account_features_dict.get("posts_per_follower"), min_value=0.0
    )
    if np.isnan(posts_per_follower) and not np.isnan(statuses) and not np.isnan(followers):
        posts_per_follower = statuses / max(followers, 1.0)

    friends_per_follower = _to_float_or_nan(
        account_features_dict.get("friends_per_follower"), min_value=0.0
    )
    if np.isnan(friends_per_follower) and not np.isnan(friends) and not np.isnan(followers):
        friends_per_follower = friends / max(followers, 1.0)

    friends_per_day = _to_float_or_nan(
        account_features_dict.get("friends_per_day"), min_value=0.0
    )
    if np.isnan(friends_per_day) and not np.isnan(friends) and not np.isnan(account_age):
        friends_per_day = friends / account_age

    followers_per_day = _to_float_or_nan(
        account_features_dict.get("followers_per_day"), min_value=0.0
    )
    if np.isnan(followers_per_day) and not np.isnan(followers) and not np.isnan(account_age):
        followers_per_day = followers / account_age

    row = {
        "statuses_count": statuses,
        "followers_count": followers,
        "friends_count": friends,
        "followers_to_friends_ratio": ratio,
        "avg_daily_posts": avg_daily_posts,
        "is_zero_followers": is_zero_followers,
        "posts_per_follower": posts_per_follower,
        "friends_per_follower": friends_per_follower,
        "friends_per_day": friends_per_day,
        "followers_per_day": followers_per_day,
    }
    return pd.DataFrame([row], columns=MODEL_FEATURES)


def predict_bot(
    account_features_dict: dict[str, Any],
    model: Any | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> float:
    """Predict bot probability in [0.0, 1.0] for an account feature dictionary."""
    loaded_model = model if model is not None else load_bot_model(model_path)
    feature_frame = _prepare_feature_frame(account_features_dict)
    prob = float(loaded_model.predict_proba(feature_frame)[0, 1])
    return float(np.clip(prob, 0.0, 1.0))


def predict_bot_details(
    account_features_dict: dict[str, Any],
    model: Any | None = None,
    threshold: float = DEFAULT_BOT_THRESHOLD,
) -> dict[str, Any]:
    """Return bot probability, boolean classification, and threshold used."""
    probability = predict_bot(account_features_dict, model=model)
    return {
        "bot_probability": probability,
        "is_bot": probability >= float(threshold),
        "threshold": float(threshold),
    }


if __name__ == "__main__":
    samples = {
        "obvious_spam_bot": {
            "statuses_count": 10000,
            "followers_count": 0,
            "friends_count": 5000,
            "account_age_days": 30,
        },
        "sleeper_bot": {
            "statuses_count": 120,
            "followers_count": 0,
            "friends_count": 400,
            "account_age_days": 870,
        },
        "typical_genuine_user": {
            "statuses_count": 4500,
            "followers_count": 620,
            "friends_count": 380,
            "account_age_days": 1100,
        },
    }
    for name, features in samples.items():
        print(name, "->", predict_bot_details(features))
