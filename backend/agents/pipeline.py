"""LangGraph multi-agent orchestration pipeline for MisTrack AI."""

from __future__ import annotations

import operator
import time
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
import pandas as pd

try:
    from backend.agents.claim_extractor import extract_claims_for_df
    from backend.agents.dataset_builder import news_combine
    from backend.agents.mastodon_fetcher import get_news_from_mastodon
    from backend.agents.newsapi_fetcher import get_news_from_newsapi
    from backend.agents.similarity_engine import analyze_claims_and_mutations
except ImportError:
    from claim_extractor import extract_claims_for_df
    from dataset_builder import news_combine
    from mastodon_fetcher import get_news_from_mastodon
    from newsapi_fetcher import get_news_from_newsapi
    from similarity_engine import analyze_claims_and_mutations


class PipelineState(TypedDict, total=False):
    """Shared state passed across LangGraph pipeline nodes."""

    keyword: str
    result_limit: int
    similarity_threshold: float
    mutation_bundle: Any
    newsapi_df: pd.DataFrame
    mastodon_df: pd.DataFrame
    merged_df: pd.DataFrame
    claims_df: pd.DataFrame
    similar_df: pd.DataFrame
    similar_pairs: list[tuple[int, int, float]]
    error_log: Annotated[list[str], operator.add]
    status_callback: Callable[[str], None] | None


def _emit_status(state: PipelineState, message: str) -> None:
    callback = state.get("status_callback")
    if callable(callback):
        callback(message)


def newsapi_node(state: PipelineState) -> dict[str, Any]:
    """Fetch articles from NewsAPI without crashing the graph on failure."""
    _emit_status(state, "Fetching NewsAPI articles...")
    new_errors: list[str] = []
    try:
        df = get_news_from_newsapi(
            keyword=state["keyword"],
            result_limit=state.get("result_limit", 20),
        )
    except Exception as exc:
        new_errors.append(f"newsapi_node: {exc}")
        df = pd.DataFrame()
    return {"newsapi_df": df, "error_log": new_errors}


def mastodon_node(state: PipelineState) -> dict[str, Any]:
    """Fetch posts/accounts from Mastodon without crashing the graph on failure."""
    _emit_status(state, "Fetching Mastodon posts...")
    new_errors: list[str] = []
    try:
        df = get_news_from_mastodon(
            keyword=state["keyword"],
            result_limit=state.get("result_limit", 20),
        )
    except Exception as exc:
        new_errors.append(f"mastodon_node: {exc}")
        df = pd.DataFrame()
    return {"mastodon_df": df, "error_log": new_errors}


def merge_data_node(state: PipelineState) -> dict[str, Any]:
    """Merge and deduplicate fetched DataFrames."""
    _emit_status(state, "Merging and cleaning collected data...")
    new_errors: list[str] = []
    try:
        merged = news_combine(
            df1=state.get("newsapi_df"),
            df2=state.get("mastodon_df"),
            keyword=state["keyword"],
        )
    except Exception as exc:
        new_errors.append(f"merge_data_node: {exc}")
        merged = pd.DataFrame()
    return {"merged_df": merged, "error_log": new_errors}


def claim_extraction_node(state: PipelineState) -> dict[str, Any]:
    """Extract single-sentence factual claims for each merged record."""
    _emit_status(state, "Extracting factual claims...")
    new_errors: list[str] = []
    merged_df = state.get("merged_df", pd.DataFrame())
    try:
        claims_df = extract_claims_for_df(merged_df)
    except Exception as exc:
        new_errors.append(f"claim_extraction_node: {exc}")
        claims_df = merged_df.copy()
        if "extracted_claim" not in claims_df.columns:
            claims_df["extracted_claim"] = claims_df.get("title", "")
    return {"claims_df": claims_df, "error_log": new_errors}


def similar_node(state: PipelineState) -> dict[str, Any]:
    """Compute pairwise semantic similarities and classify claim mutations."""
    _emit_status(state, "Analyzing claim similarity and mutations...")
    new_errors: list[str] = []
    claims_df = state.get("claims_df", pd.DataFrame())
    threshold = float(state.get("similarity_threshold", 0.6))
    try:
        similar_df, similar_pairs = analyze_claims_and_mutations(
            claims_df,
            threshold=threshold,
            mutation_bundle=state.get("mutation_bundle"),
        )
    except Exception as exc:
        new_errors.append(f"similar_node: {exc}")
        similar_df = claims_df.copy()
        similar_pairs = []
    return {
        "similar_df": similar_df,
        "similar_pairs": similar_pairs,
        "error_log": new_errors,
    }


def build_pipeline_graph():
    """Compile and return the MisTrack AI LangGraph StateGraph."""
    graph = StateGraph(PipelineState)

    graph.add_node("fetcher_newsapi_node", newsapi_node)
    graph.add_node("fetcher_mastodon_node", mastodon_node)
    graph.add_node("merge_data_node", merge_data_node)
    graph.add_node("claim_extraction_node", claim_extraction_node)
    graph.add_node("similar_node", similar_node)

    graph.add_edge(START, "fetcher_newsapi_node")
    graph.add_edge(START, "fetcher_mastodon_node")
    graph.add_edge("fetcher_newsapi_node", "merge_data_node")
    graph.add_edge("fetcher_mastodon_node", "merge_data_node")
    graph.add_edge("merge_data_node", "claim_extraction_node")
    graph.add_edge("claim_extraction_node", "similar_node")
    graph.add_edge("similar_node", END)

    return graph.compile()


def run_pipeline(
    keyword: str,
    result_limit: int = 20,
    similarity_threshold: float = 0.6,
    mutation_bundle: Any | None = None,
    status_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute the full multi-agent pipeline for a given keyword."""
    start = time.time()
    compiled = build_pipeline_graph()
    result = compiled.invoke(
        {
            "keyword": keyword,
            "result_limit": result_limit,
            "similarity_threshold": similarity_threshold,
            "mutation_bundle": mutation_bundle,
            "error_log": [],
            "status_callback": status_callback,
        }
    )
    result["elapsed_seconds"] = round(time.time() - start, 3)
    return result


if __name__ == "__main__":
    output = run_pipeline("Dengue", result_limit=10)
    print(
        f"Pipeline finished in {output['elapsed_seconds']}s | "
        f"rows={len(output.get('similar_df', []))} | "
        f"pairs={len(output.get('similar_pairs', []))} | "
        f"errors={output.get('error_log', [])}"
    )
