"""Mastodon data fetcher for MisTrack AI."""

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
MASTODON_COLUMNS = [
    "username",
    "acct",
    "display_name",
    "note",
    "bot",
    "followers_count",
    "following_count",
    "statuses_count",
    "created_at",
    "url",
]


def _safe_slug(keyword: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", keyword.strip()).strip("_").lower()
    return cleaned[:40] or "query"


def json_into_dataframe(
    payload: dict[str, Any],
    keyword: str = "query",
    save_csv: bool = True,
) -> pd.DataFrame:
    """Convert a Mastodon /api/v2/search payload into a DataFrame."""
    accounts = payload.get("accounts") or []
    statuses = payload.get("statuses") or []

    rows: list[dict[str, Any]] = []
    if statuses:
        for st in statuses:
            acct = st.get("account") or {}
            rows.append(
                {
                    "username": acct.get("username", ""),
                    "acct": acct.get("acct", ""),
                    "display_name": acct.get("display_name") or acct.get("username", ""),
                    "note": st.get("content") or acct.get("note", ""),
                    "bot": bool(acct.get("bot", False)),
                    "followers_count": int(acct.get("followers_count", 0) or 0),
                    "following_count": int(acct.get("following_count", 0) or 0),
                    "statuses_count": int(acct.get("statuses_count", 0) or 0),
                    "created_at": st.get("created_at") or acct.get("created_at", ""),
                    "url": st.get("url") or acct.get("url", ""),
                    "account_created_at": acct.get("created_at", ""),
                }
            )
    elif accounts:
        for acct in accounts:
            rows.append(
                {
                    "username": acct.get("username", ""),
                    "acct": acct.get("acct", ""),
                    "display_name": acct.get("display_name") or acct.get("username", ""),
                    "note": acct.get("note", ""),
                    "bot": bool(acct.get("bot", False)),
                    "followers_count": int(acct.get("followers_count", 0) or 0),
                    "following_count": int(acct.get("following_count", 0) or 0),
                    "statuses_count": int(acct.get("statuses_count", 0) or 0),
                    "created_at": acct.get("created_at", ""),
                    "url": acct.get("url", ""),
                    "account_created_at": acct.get("created_at", ""),
                }
            )

    if not rows:
        return pd.DataFrame(columns=MASTODON_COLUMNS)

    df = pd.DataFrame(rows)
    if save_csv:
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = RAW_DATA_DIR / f"Mastodonapi_{_safe_slug(keyword)}_{ts}.csv"
        df.to_csv(out_path, index=False)

    return df


@limits(calls=1, period=6)
def call_api(
    access_token: str,
    search_url: str,
    keyword: str,
    result_limit: int = 20,
    timeout: int = 15,
) -> pd.DataFrame:
    """Query Mastodon /api/v2/search with Bearer authentication and rate limiting."""
    limit = min(max(int(result_limit), 1), 40)
    headers: dict[str, str] = {}
    if access_token and not access_token.startswith("your_"):
        headers["Authorization"] = f"Bearer {access_token}"

    parameters = {
        "q": keyword,
        "limit": limit,
    }
    response = requests.get(
        url=search_url,
        params=parameters,
        headers=headers,
        timeout=timeout,
    )
    payload = response.json()
    if response.status_code != 200:
        raise RuntimeError(f"Mastodon API error ({response.status_code}): {payload}")

    return json_into_dataframe(payload, keyword=keyword, save_csv=True)


def get_news_from_mastodon(
    keyword: str,
    result_limit: int = 20,
) -> pd.DataFrame:
    """Fetch matching Mastodon statuses/accounts for ``keyword``."""
    load_dotenv(PROJECT_ROOT / ".env")
    access_token = getenv("MASTODON_ACCESS_TOKEN", "").strip()
    base_url = getenv("MASTODON_BASE_URL", "https://mastodon.social").strip().rstrip("/")
    search_url = f"{base_url}/api/v2/search"
    return call_api(
        access_token=access_token,
        search_url=search_url,
        keyword=keyword,
        result_limit=result_limit,
    )


if __name__ == "__main__":
    sample_df = get_news_from_mastodon("Dengue", result_limit=10)
    print(f"Fetched {len(sample_df)} Mastodon rows")
