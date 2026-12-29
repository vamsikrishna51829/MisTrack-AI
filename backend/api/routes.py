"""FastAPI route handlers for MisTrack AI."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, AsyncGenerator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.agents.pipeline import run_pipeline
from backend.agents.similarity_engine import (
    compute_similarity_matrix,
    encode_claims,
    find_similar_pairs,
)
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

_TASK_LOCK = threading.Lock()
_TASK_STATUS: dict[str, list[str]] = {}
_TASK_DONE: dict[str, bool] = {}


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


def _record_task_status(task_id: str | None, message: str) -> None:
    if not task_id:
        return
    with _TASK_LOCK:
        _TASK_STATUS.setdefault(task_id, []).append(message)


def _mark_task_done(task_id: str | None) -> None:
    if not task_id:
        return
    with _TASK_LOCK:
        _TASK_DONE[task_id] = True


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


def _load_latest_processed_df(keyword: str) -> pd.DataFrame:
    """Load the most recent processed CSV matching ``keyword``."""
    slug = _safe_slug(keyword)
    candidates = list(PROCESSED_DATA_DIR.glob(f"analyzed_{slug}_*.csv"))
    if not candidates:
        candidates = list(PROCESSED_DATA_DIR.glob(f"merged_{slug}_*.csv"))
    if not candidates:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No processed analysis data found for keyword '{keyword}'. "
                "Run POST /analyze first."
            ),
        )
    latest_path = max(candidates, key=lambda p: (p.stat().st_mtime, p.name))
    return pd.read_csv(latest_path)


def _rebuild_graph_from_df(
    df: pd.DataFrame,
    threshold: float = 0.6,
) -> GraphData:
    """Recompute pairwise similarities from extracted claims and build GraphData."""
    if df.empty:
        return GraphData()

    claim_col = "extracted_claim" if "extracted_claim" in df.columns else "text"
    claims = [_safe_str(v) for v in df.get(claim_col, pd.Series([""] * len(df))).tolist()]
    if len(claims) >= 2:
        embeddings = encode_claims(claims)
        sim_matrix = compute_similarity_matrix(embeddings)
        similar_pairs = find_similar_pairs(sim_matrix, threshold=threshold)
    else:
        similar_pairs = []

    graph_obj = build_graph(df, similar_pairs)
    return GraphData(**graph_to_dict(graph_obj))


def _compute_danger_from_df(
    df: pd.DataFrame,
    danger_model: Any | None,
) -> tuple[float, dict[str, int]]:
    """Aggregate DataFrame signals and compute the 0-100 danger score."""
    if df.empty:
        return 0.0, {}

    mutation_counts = dict(
        Counter(
            _safe_str(m, "original")
            for m in df.get("mutation_type", pd.Series(["original"] * len(df)))
        )
    )
    dominant_mutation = max(mutation_counts.items(), key=lambda kv: kv[1])[0]

    mean_virality = float(
        pd.to_numeric(df.get("virality_probability", 0.0), errors="coerce")
        .fillna(0.0)
        .mean()
    )
    bot_series = pd.to_numeric(df.get("bot_probability", 0.0), errors="coerce").fillna(0.0)
    bot_percentage = float((bot_series >= 0.5).mean())
    mean_sentiment_extremity = float(
        pd.to_numeric(df.get("sentiment_polarity", 0.0), errors="coerce")
        .fillna(0.0)
        .abs()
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

    score = compute_danger_score(
        {
            "virality_prob": mean_virality,
            "bot_percentage": bot_percentage,
            "mutation_type": dominant_mutation,
            "sentiment_extremity": mean_sentiment_extremity,
            "reach": reach,
        },
        model=danger_model,
    )
    return round(score, 2), mutation_counts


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


def _generate_killchain_pdf(
    keyword: str,
    df: pd.DataFrame,
    graph_data: GraphData,
    danger_score: float,
    mutation_counts: dict[str, int],
    output_path: Path,
) -> None:
    """Render a structured ReportLab PDF killchain report."""
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(output_path), pagesize=letter)
    story: list[Any] = []

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    story.append(Paragraph("MisTrack AI — Misinformation Killchain Report", styles["Title"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>Keyword / Claim:</b> {keyword}", styles["Normal"]))
    story.append(Paragraph(f"<b>Generated At:</b> {generated_at}", styles["Normal"]))
    story.append(Paragraph(f"<b>Total Posts Analyzed:</b> {len(df)}", styles["Normal"]))
    story.append(Paragraph(f"<b>Overall Danger Score:</b> {danger_score:.2f} / 100", styles["Heading2"]))
    story.append(Spacer(1, 10))

    # Mutation type distribution
    story.append(Paragraph("Mutation Type Distribution", styles["Heading3"]))
    mut_rows = [["Mutation Type", "Count"]]
    for m_type, count in sorted(mutation_counts.items()):
        mut_rows.append([m_type, str(count)])
    if len(mut_rows) == 1:
        mut_rows.append(["None", "0"])
    mut_table = Table(mut_rows, hAlign="LEFT")
    mut_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(mut_table)
    story.append(Spacer(1, 12))

    # Origin post details
    story.append(Paragraph("Origin Post Details", styles["Heading3"]))
    origin_node = next(
        (n for n in graph_data.nodes if n.get("id") == graph_data.origin_node_id),
        None,
    )
    if origin_node:
        story.append(Paragraph(f"<b>Author:</b> {origin_node.get('author', 'unknown')}", styles["Normal"]))
        story.append(Paragraph(f"<b>Source:</b> {origin_node.get('source', 'unknown')}", styles["Normal"]))
        story.append(Paragraph(f"<b>Timestamp:</b> {origin_node.get('timestamp', 'N/A')}", styles["Normal"]))
        story.append(Paragraph(f"<b>Extracted Claim:</b> {origin_node.get('extracted_claim') or origin_node.get('text', '')}", styles["Normal"]))
    else:
        story.append(Paragraph("No origin post identified.", styles["Normal"]))
    story.append(Spacer(1, 12))

    # Top 5 superspreader accounts
    story.append(Paragraph("Top 5 Superspreader Accounts", styles["Heading3"]))
    node_lookup = {n.get("id"): n for n in graph_data.nodes}
    ss_rows = [["Node ID", "Author", "Source", "Degree Centrality", "Bot Prob"]]
    for ss_id in graph_data.superspreaders[:5]:
        node = node_lookup.get(ss_id, {})
        ss_rows.append(
            [
                str(ss_id),
                str(node.get("author", "unknown")),
                str(node.get("source", "unknown")),
                f"{_safe_float(node.get('degree_centrality'), 0.0):.4f}",
                f"{_safe_float(node.get('bot_probability'), 0.0):.2%}",
            ]
        )
    if len(ss_rows) == 1:
        ss_rows.append(["N/A", "N/A", "N/A", "0.0000", "0.00%"])
    ss_table = Table(ss_rows, hAlign="LEFT")
    ss_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(ss_table)

    doc.build(story)


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_claim(
    payload: AnalyzeRequest,
    request: Request,
) -> AnalyzeResponse:
    """Run the full ingestion, claim/mutation, ML, and graph pipeline for a keyword."""
    start_time = time.perf_counter()
    task_id = payload.task_id

    if task_id:
        with _TASK_LOCK:
            _TASK_STATUS[task_id] = ["Starting MisTrack AI analysis..."]
            _TASK_DONE[task_id] = False

    try:
        models: dict[str, Any] = getattr(request.app.state, "models", {})
        pipeline_result = await asyncio.to_thread(
            run_pipeline,
            keyword=payload.keyword,
            result_limit=payload.result_limit,
            similarity_threshold=0.6,
            mutation_bundle=models.get("mutation"),
            status_callback=lambda msg: _record_task_status(task_id, msg),
        )

        df = pipeline_result.get("similar_df")
        if df is None:
            df = pd.DataFrame()
        else:
            df = df.reset_index(drop=True).copy()

        similar_pairs = list(pipeline_result.get("similar_pairs") or [])
        error_log = list(pipeline_result.get("error_log") or [])

        if df.empty:
            _record_task_status(task_id, "Analysis complete (0 posts found).")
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

        _record_task_status(task_id, "Scoring virality, bot probability, and danger score...")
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

        _record_task_status(task_id, "Building propagation graph...")
        graph_obj = build_graph(df, similar_pairs)
        graph_data = GraphData(**graph_to_dict(graph_obj))
        danger_score, mutation_counts = _compute_danger_from_df(df, danger_model)

        posts = _build_post_items(df, payload.keyword)
        elapsed = round(time.perf_counter() - start_time, 3)
        _record_task_status(task_id, "Analysis complete.")

        return AnalyzeResponse(
            keyword=payload.keyword,
            total_posts=len(posts),
            danger_score=danger_score,
            posts=posts,
            graph=graph_data,
            mutation_summary=mutation_counts,
            processing_time_seconds=elapsed,
            errors=error_log,
        )

    except HTTPException:
        raise
    except Exception as exc:
        _record_task_status(task_id, f"Analysis failed: {exc}")
        logger.exception("Unhandled error in POST /analyze for keyword=%r", payload.keyword)
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed for keyword '{payload.keyword}': {exc}",
        ) from exc
    finally:
        _mark_task_done(task_id)


@router.get("/graph/{keyword}", response_model=GraphData)
async def get_graph_for_keyword(keyword: str) -> GraphData:
    """Reload the latest processed CSV for ``keyword`` and return its GraphData."""
    df = _load_latest_processed_df(keyword)
    return await asyncio.to_thread(_rebuild_graph_from_df, df)


@router.get("/report/{keyword}")
async def download_report(keyword: str, request: Request) -> FileResponse:
    """Generate and return a PDF killchain report for ``keyword``."""
    df = _load_latest_processed_df(keyword)
    graph_data = await asyncio.to_thread(_rebuild_graph_from_df, df)

    models: dict[str, Any] = getattr(request.app.state, "models", {})
    danger_score, mutation_counts = _compute_danger_from_df(df, models.get("danger"))

    tmp_file = tempfile.NamedTemporaryFile(
        prefix=f"mistrack_{_safe_slug(keyword)}_",
        suffix=".pdf",
        delete=False,
    )
    tmp_path = Path(tmp_file.name)
    tmp_file.close()

    await asyncio.to_thread(
        _generate_killchain_pdf,
        keyword,
        df,
        graph_data,
        danger_score,
        mutation_counts,
        tmp_path,
    )

    return FileResponse(
        path=tmp_path,
        media_type="application/pdf",
        filename=f"mistrack_{_safe_slug(keyword)}_killchain_report.pdf",
    )


@router.get("/status/{task_id}")
async def stream_task_status(task_id: str) -> StreamingResponse:
    """Stream pipeline status updates for ``task_id`` as Server-Sent Events (SSE)."""

    async def event_stream() -> AsyncGenerator[str, None]:
        with _TASK_LOCK:
            exists = task_id in _TASK_STATUS

        if not exists:
            # Allow standalone/smoke-test SSE requests (e.g. /status/test_id) to stream cleanly.
            for msg in (
                f"Status stream connected for task '{task_id}'...",
                "Waiting for pipeline execution...",
                "[DONE]",
            ):
                yield f"data: {msg}\n\n"
            return

        cursor = 0
        while True:
            with _TASK_LOCK:
                messages = list(_TASK_STATUS.get(task_id, []))
                done = bool(_TASK_DONE.get(task_id, False))

            while cursor < len(messages):
                yield f"data: {messages[cursor]}\n\n"
                cursor += 1

            if done and cursor >= len(messages):
                yield "data: [DONE]\n\n"
                break

            await asyncio.sleep(0.25)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
