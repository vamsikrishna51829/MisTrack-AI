"""Semantic similarity engine and mutation classification integration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

try:
    from backend.ml.models.mutation_model import (
        load_mutation_model,
        predict_mutation,
    )
except ImportError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from backend.ml.models.mutation_model import (
        load_mutation_model,
        predict_mutation,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIFIED_PATH = PROJECT_ROOT / "data" / "processed" / "unified_dataset.csv"
DEFAULT_SIMILARITY_PATH = PROJECT_ROOT / "data" / "processed" / "similarity_dataset.csv"


@lru_cache(maxsize=1)
def get_similarity_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """Load and cache the SentenceTransformer model."""
    return SentenceTransformer(model_name)


def encode_claims(claims: list[str]) -> np.ndarray:
    """Encode a list of claim strings into L2-normalized (N, 384) embeddings."""
    if not claims:
        return np.empty((0, 384), dtype=np.float32)
    model = get_similarity_model()
    cleaned = [str(c or "").strip() for c in claims]
    embeddings = model.encode(
        cleaned,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings)


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute the N x N cosine similarity matrix via normalized dot product."""
    if embeddings.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    return np.asarray(embeddings @ embeddings.T, dtype=np.float32)


def find_similar_pairs(
    sim_matrix: np.ndarray,
    threshold: float = 0.6,
) -> list[tuple[int, int, float]]:
    """Return upper-triangle (i, j, score) pairs where score >= threshold."""
    n = sim_matrix.shape[0]
    pairs: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score >= threshold:
                pairs.append((i, j, score))
    return pairs


def _find_origin_index(df: pd.DataFrame) -> int:
    """Pick the earliest-timestamped row index as the reference origin claim."""
    if "timestamp" in df.columns:
        parsed = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        if parsed.notna().any():
            return int(parsed.idxmin())
    if "publishedAt" in df.columns:
        parsed = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True)
        if parsed.notna().any():
            return int(parsed.idxmin())
    return 0


def analyze_claims_and_mutations(
    df: pd.DataFrame,
    threshold: float = 0.6,
    mutation_bundle: dict[str, Any] | None = None,
    save_similarity_path: Path | None = DEFAULT_SIMILARITY_PATH,
) -> tuple[pd.DataFrame, list[tuple[int, int, float]]]:
    """Compute similarity pairs, origin similarity scores, and ML mutation classes."""
    out = df.reset_index(drop=True).copy()
    if out.empty:
        out["similarity_score"] = []
        out["mutation_type"] = []
        return out, []

    claim_col = "extracted_claim" if "extracted_claim" in out.columns else "title"
    claims = [str(v or "").strip() for v in out[claim_col].tolist()]

    embeddings = encode_claims(claims)
    sim_matrix = compute_similarity_matrix(embeddings)
    similar_pairs = find_similar_pairs(sim_matrix, threshold=threshold)

    origin_idx = _find_origin_index(out)
    origin_claim = claims[origin_idx]

    active_bundle = mutation_bundle
    if active_bundle is None:
        try:
            active_bundle = load_mutation_model()
        except FileNotFoundError:
            active_bundle = None

    sim_to_origin: list[float] = []
    mutation_types: list[str] = []
    for idx, claim in enumerate(claims):
        sim_score = float(np.clip(sim_matrix[origin_idx, idx], 0.0, 1.0))
        sim_to_origin.append(sim_score)
        if idx == origin_idx:
            mutation_types.append("original")
        elif active_bundle is not None:
            mutation_types.append(
                predict_mutation(origin_claim, claim, bundle=active_bundle)
            )
        else:
            mutation_types.append("original" if sim_score > 0.9 else "context_removal")

    out["similarity_score"] = sim_to_origin
    out["mutation_type"] = mutation_types

    if save_similarity_path is not None:
        pair_rows = [
            {
                "sentence1": claims[i],
                "sentence2": claims[j],
                "score": score,
            }
            for i, j, score in similar_pairs
        ]
        save_similarity_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(pair_rows, columns=["sentence1", "sentence2", "score"]).to_csv(
            save_similarity_path, index=False
        )

    return out, similar_pairs


def similarity_engine(
    threshold: float = 0.6,
    unified_path: Path = DEFAULT_UNIFIED_PATH,
    output_path: Path = DEFAULT_SIMILARITY_PATH,
) -> list[tuple[int, int, float]]:
    """Standalone helper reading unified_dataset.csv and saving similarity_dataset.csv."""
    df = pd.read_csv(unified_path)
    _, pairs = analyze_claims_and_mutations(
        df,
        threshold=threshold,
        save_similarity_path=output_path,
    )
    return pairs


if __name__ == "__main__":
    if DEFAULT_UNIFIED_PATH.exists():
        found_pairs = similarity_engine(threshold=0.6)
        print(f"Found {len(found_pairs)} similar claim pairs")
    else:
        print(f"No unified dataset found at {DEFAULT_UNIFIED_PATH}")
