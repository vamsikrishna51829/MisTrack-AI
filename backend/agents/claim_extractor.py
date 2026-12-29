"""LLM-based factual claim extraction using LangChain and Google Gemini."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIFIED_PATH = PROJECT_ROOT / "data" / "processed" / "unified_dataset.csv"

CLAIM_TEMPLATE = """
Title: {title}
Description: {description}
Read the Title and Description and extract the single core factual claim in one concise sentence.
If the Description is empty, base the factual claim on the Title alone.
No quotes.
No explanation.
Output only the claim in one sentence.
""".strip()


def _extract_response_text(content: Any) -> str:
    """Normalize LangChain Gemini content into a clean single-line string."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return " ".join(parts).strip()
    return str(content).strip()


def build_claim_chain(api_key: str, model_name: str = "gemini-2.5-flash") -> Any:
    """Build a reusable LangChain prompt | Gemini LLM chain."""
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.0,
    )
    prompt = PromptTemplate.from_template(template=CLAIM_TEMPLATE)
    return prompt | llm


def extract_claim(
    api_key: str,
    title: str,
    description: str | None = None,
    chain: Any | None = None,
) -> str:
    """Extract a single-sentence factual claim, falling back to title on errors."""
    fallback = str(title or description or "").strip()
    if not fallback:
        return ""
    if not api_key or api_key.startswith("your_"):
        return fallback

    active_chain = chain if chain is not None else build_claim_chain(api_key)
    try:
        response = active_chain.invoke(
            {
                "title": title or "",
                "description": description or "",
            }
        )
        extracted = _extract_response_text(response.content)
        return extracted or fallback
    except Exception:
        return fallback


def extract_claims_for_df(
    df: pd.DataFrame,
    api_key: str | None = None,
    save_path: Path | None = DEFAULT_UNIFIED_PATH,
) -> pd.DataFrame:
    """Populate the ``extracted_claim`` column for every row in ``df``."""
    if df.empty:
        out = df.copy()
        out["extracted_claim"] = []
        return out

    load_dotenv(PROJECT_ROOT / ".env")
    resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
    chain = (
        build_claim_chain(resolved_key)
        if resolved_key and not resolved_key.startswith("your_")
        else None
    )

    claims: list[str] = []
    for _, row in df.iterrows():
        title_val = str(row.get("title") or row.get("text") or "").strip()
        desc_val = str(row.get("description") or "").strip()
        claims.append(
            extract_claim(
                api_key=resolved_key,
                title=title_val,
                description=desc_val,
                chain=chain,
            )
        )

    out = df.copy()
    out["extracted_claim"] = claims
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(save_path, index=False)
    return out


def response_saving(dataset_path: Path = DEFAULT_UNIFIED_PATH) -> pd.DataFrame:
    """Read unified_dataset.csv, extract claims, and save back to disk."""
    df = pd.read_csv(dataset_path)
    return extract_claims_for_df(df, save_path=dataset_path)


if __name__ == "__main__":
    if DEFAULT_UNIFIED_PATH.exists():
        updated = response_saving()
        print(f"Extracted claims for {len(updated)} rows")
    else:
        print(f"No unified dataset found at {DEFAULT_UNIFIED_PATH}")
