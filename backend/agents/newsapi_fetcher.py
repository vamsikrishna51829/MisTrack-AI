"""NewsAPI data fetcher for MisTrack AI."""

from __future__ import annotations

from datetime import datetime, timezone
from os import getenv
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv
import pandas as pd
from ratelimit import limits
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
NEWSAPI_COLUMNS = ["source", "author", "title", "description", "url", "publishedAt"]


def _safe_slug(keyword: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", keyword.strip()).strip("_").lower()
    return cleaned[:40] or "query"


def convert_to_name(source: Any) -> str:
    """Extract the outlet name from a NewsAPI source object."""
    if isinstance(source, dict):
        return str(source.get("name") or source.get("id") or "newsapi")
    return str(source) if source else "newsapi"


def json_into_dataframe(
    payload: dict[str, Any],
    keyword: str = "query",
    save_csv: bool = True,
) -> pd.DataFrame:
    """Convert a NewsAPI JSON payload into a standardized DataFrame."""
    articles = payload.get("articles") or []
    if not articles:
        return pd.DataFrame(columns=NEWSAPI_COLUMNS)

    df = pd.DataFrame(data=articles)
    if "source" in df.columns:
        df["source"] = df["source"].apply(convert_to_name)
    for drop_col in ("content", "urlToImage"):
        if drop_col in df.columns:
            df = df.drop(columns=[drop_col])

    for col in NEWSAPI_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    if save_csv:
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = RAW_DATA_DIR / f"newsapi_{_safe_slug(keyword)}_{ts}.csv"
        df.to_csv(out_path, index=False)

    return df


@limits(calls=1, period=6)
def call_api(
    api_key: str,
    keyword: str,
    result_limit: int = 20,
    timeout: int = 15,
) -> pd.DataFrame:
    """Call NewsAPI /v2/everything endpoint with rate limiting."""
    page_size = min(max(int(result_limit), 1), 100)
    parameters = {
        "apiKey": api_key,
        "q": keyword,
        "pageSize": page_size,
        "language": "en",
        "sortBy": "publishedAt",
    }

    response = requests.get(
        url="https://newsapi.org/v2/everything",
        params=parameters,
        timeout=timeout,
    )
    payload = response.json()
    if response.status_code != 200:
        raise RuntimeError(
            f"NewsAPI error ({response.status_code}): {payload.get('message', payload)}"
        )

    return json_into_dataframe(payload, keyword=keyword, save_csv=True)


def get_news_from_newsapi(
    keyword: str,
    result_limit: int = 20,
) -> pd.DataFrame:
    """Fetch news articles for ``keyword`` from NewsAPI and return a DataFrame."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = getenv("NEWS_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        raise ValueError("NEWS_API_KEY is not configured in environment or .env.")

    return call_api(api_key=api_key, keyword=keyword, result_limit=result_limit)


if __name__ == "__main__":
    sample_df = get_news_from_newsapi("Dengue", result_limit=10)
    print(f"Fetched {len(sample_df)} NewsAPI rows")
