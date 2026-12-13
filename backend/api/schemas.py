"""Pydantic request and response schemas for the MisTrack AI REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AnalyzeRequest(BaseModel):
    """Input payload for running a misinformation analysis pipeline."""

    model_config = ConfigDict(str_strip_whitespace=True)

    keyword: str = Field(
        ...,
        min_length=3,
        max_length=200,
        description="Claim, headline, or search keyword to track.",
        examples=["covid vaccine"],
    )
    result_limit: int = Field(
        default=50,
        ge=10,
        le=100,
        description="Maximum number of posts/articles to retrieve per source.",
    )
    task_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional client-supplied task identifier for SSE status tracking.",
    )

    @field_validator("keyword")
    @classmethod
    def validate_keyword_not_blank(cls, value: str) -> str:
        """Ensure keyword is non-empty and meets length rules after stripping."""
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("keyword must contain at least 3 non-whitespace characters.")
        return cleaned


class PostItem(BaseModel):
    """Enriched post or news article returned by the analysis pipeline."""

    keyword: str = Field(..., description="Search keyword used to fetch this item.")
    item_id: str = Field(..., description="Unique identifier of the post or article.")
    text: str = Field(default="", description="Normalized text content of the item.")
    author: str = Field(default="unknown", description="Account username or author name.")
    timestamp: str = Field(default="", description="ISO-8601 UTC publication timestamp.")
    source: str = Field(default="unknown", description="Origin platform or news source.")
    extracted_claim: str = Field(
        default="",
        description="Single-sentence factual claim extracted from the post.",
    )
    mutation_type: str = Field(
        default="original",
        description="Predicted claim mutation class (original, context_removal, exaggeration, reversal).",
    )
    similarity_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Cosine similarity score relative to the origin claim.",
    )
    virality_probability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Predicted probability that the post spreads virally.",
    )
    bot_probability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Predicted probability that the author account is automated.",
    )
    sentiment_polarity: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="TextBlob sentiment polarity score in [-1.0, 1.0].",
    )


class GraphData(BaseModel):
    """Serialized NetworkX propagation graph and centrality summary."""

    nodes: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Graph node dictionaries with post attributes and centrality metrics.",
    )
    edges: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Directed chronological edges with similarity scores.",
    )
    origin_node_id: str | None = Field(
        default=None,
        description="Node ID identified as the likely origin post.",
    )
    superspreaders: list[str] = Field(
        default_factory=list,
        description="Top 5 node IDs ranked by degree centrality.",
    )
    metrics: dict[str, int] = Field(
        default_factory=dict,
        description="Aggregate graph counts (nodes, edges, communities).",
    )


class AnalyzeResponse(BaseModel):
    """Complete JSON response returned by POST /analyze."""

    keyword: str = Field(..., description="Analyzed keyword or claim.")
    total_posts: int = Field(
        ...,
        ge=0,
        description="Total number of posts/articles included in the analysis.",
    )
    danger_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Overall 0-100 misinformation danger score.",
    )
    posts: list[PostItem] = Field(
        default_factory=list,
        description="List of enriched posts with ML and mutation predictions.",
    )
    graph: GraphData = Field(
        ...,
        description="Propagation network graph data.",
    )
    mutation_summary: dict[str, int] = Field(
        default_factory=dict,
        description="Mapping of mutation_type to post count.",
    )
    processing_time_seconds: float = Field(
        ...,
        ge=0.0,
        description="End-to-end analysis execution duration in seconds.",
    )
    errors: list[str] = Field(
        default_factory=list,
        description="Non-fatal pipeline warnings or source errors encountered during execution.",
    )
