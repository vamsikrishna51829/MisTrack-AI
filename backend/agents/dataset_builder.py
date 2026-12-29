"""Unified dataset builder and cleaner for MisTrack AI."""

from __future__ import annotations

import hashlib
import html
from pathlib import Path
import re

import pandas as pd
from textblob import TextBlob


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_UNIFIED_PATH = PROCESSED_DATA_DIR / "unified_dataset.csv"


def _clean_text(value: object) -> str:
    """Strip HTML tags, unescape entities, and normalize whitespace."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    raw = html.unescape(str(value))
    no_html = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", no_html).strip()


def _url_hash(url: object, fallback: str) -> str:
    """Compute a deterministic short hash for URL deduplication and item_id."""
    cleaned = _clean_text(url)
    target = cleaned if cleaned else fallback
    return hashlib.sha256(target.encode("utf-8")).hexdigest()[:16]


def news_combine(
    df1: pd.DataFrame | None = None,
    df2: pd.DataFrame | None = None,
    keyword: str = "",
    save_path: Path | None = DEFAULT_UNIFIED_PATH,
) -> pd.DataFrame:
    """Merge NewsAPI and Mastodon DataFrames, deduplicate by URL, and score sentiment."""
    frames: list[pd.DataFrame] = []

    if df1 is not None and not df1.empty:
        news_df = df1.copy()
        news_df["platform"] = "Newsapi"
        if "source" not in news_df.columns:
            news_df["source"] = "newsapi"
        frames.append(news_df)

    if df2 is not None and not df2.empty:
        mast_df = df2.copy().rename(
            columns={
                "username": "author",
                "created_at": "publishedAt",
                "display_name": "title",
                "note": "description",
            }
        )
        mast_df["platform"] = "Mastodonapi"
        mast_df["source"] = "mastodon.social"
        frames.append(mast_df)

    if not frames:
        empty_df = pd.DataFrame(
            columns=[
                "keyword",
                "item_id",
                "title",
                "description",
                "text",
                "author",
                "publishedAt",
                "timestamp",
                "source",
                "platform",
                "url",
                "sentiment_polarity",
                "sentiment_subjectivity",
            ]
        )
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            empty_df.to_csv(save_path, index=False)
        return empty_df

    merged = pd.concat(frames, ignore_index=True)

    for col in ("title", "description", "author", "publishedAt", "url", "source", "platform"):
        if col not in merged.columns:
            merged[col] = ""

    merged["title"] = merged["title"].apply(_clean_text)
    merged["description"] = merged["description"].apply(_clean_text)
    merged["author"] = merged["author"].apply(lambda v: _clean_text(v) or "unknown")
    merged["url"] = merged["url"].apply(_clean_text)
    merged["text"] = (merged["title"] + " " + merged["description"]).str.strip()
    merged["keyword"] = keyword.strip() if keyword else ""
    merged["timestamp"] = merged["publishedAt"].apply(_clean_text)

    # Deduplicate by URL hash for non-empty URLs, keeping the first occurrence.
    merged["_url_hash"] = [
        _url_hash(url, f"{idx}:{text}")
        for idx, (url, text) in enumerate(zip(merged["url"], merged["text"]))
    ]
    merged = merged.drop_duplicates(subset=["_url_hash"], keep="first").reset_index(
        drop=True
    )
    merged["item_id"] = merged["_url_hash"]
    merged = merged.drop(columns=["_url_hash"])

    # Compute TextBlob sentiment columns safely.
    polarities: list[float] = []
    subjectivities: list[float] = []
    for text in merged["text"]:
        if text:
            sent = TextBlob(text).sentiment
            polarities.append(float(sent.polarity))
            subjectivities.append(float(sent.subjectivity))
        else:
            polarities.append(0.0)
            subjectivities.append(0.0)

    merged["sentiment_polarity"] = polarities
    merged["sentiment_subjectivity"] = subjectivities

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(save_path, index=False)

    return merged
