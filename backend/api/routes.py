"""FastAPI route handlers for MisTrack AI."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request
import pandas as pd

from backend.agents.pipeline import run_pipeline
from backend.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    GraphData,
    PostItem,
)
from backend.graph.propagation import build_graph, graph_to_dict
from backend.ml.models.danger_score import compute_danger_score
from backend.ml.models.predict_bot import predict_bot
from backend.ml.models.predict_virality import predict_virality


logger = logging.getLogger("mistrack.api.routes")
router = APIRouter(tags=["Analysis"])

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def _safe_slug(keyword: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", keyword.strip()).strip("_").lower()
    return cleaned[:40] or "query"


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if pd.isna(num):
        return default
    return num


def _safe_str(value: Any, default: str = "") -> str:
    if value is None or pd.isna(value):
        return default
    return str(value)


def _compute_account_age_days(row: pd.Series) -> float | None:
    raw_created = row.get("account_created_at") or row.get("created_at")
    if raw_created is None or pd.isna(raw_created) or not str(raw_created).strip():
        return None
    parsed = pd.to_datetime(raw_created, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    age = (pd.Timestamp.now(tz="UTC") - parsed).total_seconds() / 86400.0
    return max(age, 1.0)


def _score_row_virality(row: pd.Series, model: Any | None) -> float:
    title = _safe_str(row.get("title")) or _safe_str(row.get("text"))
    return predict_virality({"title": title}, model=model)


def _score_row_bot(row: pd.Series, model: Any | None) -> float:
    has_account_counts = pd.notna(row.get("statuses_count")) or pd.notna(
        row.get("followers_count")
    )
    if not has_account_counts:
        return 0.0

    features: dict[str, Any] = {}
    if pd.notna(row.get("statuses_count")):
        features["statuses_count"] = _safe_float(row.get("statuses_count"))
    if pd.notna(row.get("followers_count")):
        features["followers_count"] = _safe_float(row.get("followers_count"))
    friends_raw = row.get("following_count", row.get("friends_count"))
    if pd.notna(friends_raw):
        features["friends_count"] = _safe_float(friends_raw)

    age_days = _compute_account_age_days(row)
    if age_days is not None:
        features["account_age_days"] = age_days

    return predict_bot(features, model=model)


def _save_analyzed_snapshot(df: pd.DataFrame, keyword: str) -> None:
    """Persist enriched analysis output so /graph and /report can reload it."""
    if df.empty:
        return
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = PROCESSED_DATA_DIR / f"analyzed_{_safe_slug(keyword)}_{ts}.csv"
    df.to_csv(out_path, index=False)


def _build_post_items(df: pd.DataFrame, keyword: str) -> list[PostItem]:
    items: list[PostItem] = []
    for idx, (_, row) in enumerate(df.iterrows()):
        items.append(
            PostItem(
                keyword=keyword,
                item_id=_safe_str(row.get("item_id"), f"post_{idx}"),
                text=_safe_str(row.get("text")) or _safe_str(row.get("title")),
                author=_safe_str(row.get("author"), "unknown"),
                timestamp=_safe_str(row.get("timestamp") or row.get("publishedAt")),
                source=_safe_str(row.get("source") or row.get("platform"), "unknown"),
                extracted_claim=_safe_str(row.get("extracted_claim")),
                mutation_type=_safe_str(row.get("mutation_type"), "original"),
                similarity_score=min(max(_safe_float(row.get("similarity_score"), 0.0), 0.0), 1.0),
                virality_probability=min(max(_safe_float(row.get("virality_probability"), 0.0), 0.0), 1.0),
                bot_probability=min(max(_safe_float(row.get("bot_probability"), 0.0), 0.0), 1.0),
                sentiment_polarity=min(max(_safe_float(row.get("sentiment_polarity"), 0.0), -1.0), 1.0),
            )
        )
    return items


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_claim(
    payload: AnalyzeRequest,
    request: Request,
) -> AnalyzeResponse:
    """Run the full ingestion, claim/mutation, ML, and graph pipeline for a keyword."""
    start_time = time.perf_counter()

    try:
        models: dict[str, Any] = getattr(request.app.state, "models", {})
        pipeline_result = await asyncio.to_thread(
            run_pipeline,
            keyword=payload.keyword,
            result_limit=payload.result_limit,
            similarity_threshold=0.6,
            mutation_bundle=models.get("mutation"),
        )

        df = pipeline_result.get("similar_df")
        if df is None:
            df = pd.DataFrame()
        else:
            df = df.reset_index(drop=True).copy()

        similar_pairs = list(pipeline_result.get("similar_pairs") or [])
        error_log = list(pipeline_result.get("error_log") or [])

        if df.empty:
            elapsed = round(time.perf_counter() - start_time, 3)
            return AnalyzeResponse(
                keyword=payload.keyword,
                total_posts=0,
                danger_score=0.0,
                posts=[],
                graph=GraphData(),
                mutation_summary={},
                processing_time_seconds=elapsed,
                errors=error_log,
            )

        virality_model = models.get("virality")
        bot_model = models.get("bot")
        danger_model = models.get("danger")

        df["virality_probability"] = [
            _score_row_virality(row, virality_model) for _, row in df.iterrows()
        ]
        df["bot_probability"] = [
            _score_row_bot(row, bot_model) for _, row in df.iterrows()
        ]

        _save_analyzed_snapshot(df, payload.keyword)

        graph_obj = build_graph(df, similar_pairs)
        graph_data = GraphData(**graph_to_dict(graph_obj))

        mutation_counts = dict(
            Counter(
                _safe_str(m, "original")
                for m in df.get("mutation_type", pd.Series(["original"] * len(df)))
            )
        )
        dominant_mutation = max(mutation_counts.items(), key=lambda kv: kv[1])[0]

        mean_virality = float(df["virality_probability"].mean())
        bot_percentage = float((df["bot_probability"] >= 0.5).mean())
        mean_sentiment_extremity = float(
            df.get("sentiment_polarity", pd.Series([0.0] * len(df)))
            .apply(lambda v: abs(_safe_float(v, 0.0)))
            .mean()
        )
        max_followers = (
            float(
                pd.to_numeric(df["followers_count"], errors="coerce")
                .fillna(0.0)
                .max()
            )
            if "followers_count" in df.columns
            else 0.0
        )
        reach = max(max_followers, float(len(df) * 100))

        danger_score = compute_danger_score(
            {
                "virality_prob": mean_virality,
                "bot_percentage": bot_percentage,
                "mutation_type": dominant_mutation,
                "sentiment_extremity": mean_sentiment_extremity,
                "reach": reach,
            },
            model=danger_model,
        )

        posts = _build_post_items(df, payload.keyword)
        elapsed = round(time.perf_counter() - start_time, 3)

        return AnalyzeResponse(
            keyword=payload.keyword,
            total_posts=len(posts),
            danger_score=round(danger_score, 2),
            posts=posts,
            graph=graph_data,
            mutation_summary=mutation_counts,
            processing_time_seconds=elapsed,
            errors=error_log,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unhandled error in POST /analyze for keyword=%r", payload.keyword)
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed for keyword '{payload.keyword}': {exc}",
        ) from exc
