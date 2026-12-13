"""Training, evaluation, and inference for the MisTrack AI Mutation Classifier.

Generates synthetic claim pairs across 4 mutation classes using Gemini:
    - ``original``: faithful restatement / no significant meaning change
    - ``context_removal``: key caveats, scope, or qualifying context stripped
    - ``exaggeration``: magnitude, certainty, or severity amplified beyond evidence
    - ``reversal``: core claim negated or inverted to the opposite conclusion

Uses ``StratifiedGroupKFold`` grouped by claim family (``group_id``) so no
base claim or topic leaks between training, cross-validation, and held-out test splits.
"""

from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from sentence_transformers import SentenceTransformer
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob


MODELS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODELS_DIR.parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "mutation_dataset.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "mutation_model.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "mutation_model_metadata.json"

MUTATION_CLASSES = [
    "original",
    "context_removal",
    "exaggeration",
    "reversal",
]

TOPIC_DOMAINS = [
    "public health and vaccines",
    "medical studies and nutrition",
    "climate change and extreme weather",
    "artificial intelligence and cybersecurity",
    "finance, inflation, and banking",
    "elections, policy, and governance",
    "renewable energy and transportation",
    "space exploration and natural disasters",
    "education and workplace productivity",
    "social media and consumer technology",
]

NEGATION_WORDS = {
    "not",
    "never",
    "no",
    "none",
    "neither",
    "nor",
    "without",
    "false",
    "fake",
    "hoax",
    "untrue",
    "unsafe",
    "ineffective",
    "useless",
    "harmful",
    "deadly",
    "kills",
    "fail",
    "failed",
    "fails",
    "reject",
    "rejected",
    "disproved",
    "debunked",
    "causes",
    "prevents",
}

QUALIFIER_WORDS = {
    "study",
    "studies",
    "lab",
    "laboratory",
    "mice",
    "animal",
    "animals",
    "preliminary",
    "small",
    "trial",
    "trials",
    "early",
    "limited",
    "may",
    "might",
    "could",
    "suggest",
    "suggests",
    "potential",
    "potentially",
    "some",
    "certain",
    "specific",
    "observational",
    "reportedly",
    "high-dose",
    "short-term",
    "among",
    "elderly",
    "patients",
    "participants",
    "conditions",
}

AMPLIFIER_WORDS = {
    "all",
    "every",
    "everyone",
    "always",
    "never",
    "millions",
    "billions",
    "thousands",
    "massive",
    "catastrophic",
    "deadly",
    "fatal",
    "lethal",
    "proven",
    "guarantees",
    "guaranteed",
    "completely",
    "totally",
    "extreme",
    "extremely",
    "unprecedented",
    "epidemic",
    "crisis",
    "collapse",
    "destroys",
    "destroy",
    "destroyed",
    "devastated",
    "wiped",
    "widespread",
    "panic",
    "irreversible",
    "hundreds",
    "dozens",
}

NUMERIC_PAIR_COLUMNS = [
    "semantic_similarity",
    "embedding_l1_dist",
    "embedding_l2_dist",
    "abs_length_ratio_dev",
    "abs_word_count_ratio_dev",
    "shrink_ratio",
    "expand_ratio",
    "jaccard_overlap",
    "removed_ratio",
    "added_ratio",
    "max_num_log_increase",
    "max_num_log_decrease",
    "num_increased",
    "num_decreased",
    "negation_count_orig",
    "negation_count_cand",
    "negation_flip",
    "sentiment_orig",
    "sentiment_cand",
    "sentiment_delta",
    "sentiment_sign_flip",
    "qualifier_removed_count",
    "amplifier_added_count",
    "exclamation_diff",
    "uppercase_ratio_diff",
]


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Load and cache the local SentenceTransformer encoder."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def _extract_response_text(content: Any) -> str:
    """Normalize LangChain Gemini response content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _parse_claim_families(raw_text: str, expected_count: int) -> list[dict[str, str]]:
    """Parse and validate a JSON list of claim-mutation families from Gemini."""
    match = re.search(r"\[.*\]", raw_text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Could not find JSON array in Gemini response: {raw_text[:200]}")

    parsed = json.loads(match.group(0))
    if not isinstance(parsed, list) or len(parsed) != expected_count:
        raise ValueError(
            f"Expected {expected_count} claim families, got {len(parsed) if isinstance(parsed, list) else type(parsed)}"
        )

    required_keys = {"base", "original", "context_removal", "exaggeration", "reversal"}
    cleaned: list[dict[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict) or not required_keys.issubset(item.keys()):
            raise ValueError(f"Family missing required keys: {item}")
        record = {k: str(item[k]).strip() for k in required_keys}
        if any(not v for v in record.values()):
            raise ValueError(f"Empty claim string in family: {record}")
        cleaned.append(record)
    return cleaned


def generate_synthetic_dataset(
    num_families: int = 150,
    batch_size: int = 15,
    delay_seconds: float = 4.2,
    max_retries: int = 4,
) -> pd.DataFrame:
    """Generate balanced synthetic claim pairs across 4 classes via Gemini."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.7,
    )

    rows: list[dict[str, Any]] = []
    seen_bases: set[str] = set()
    family_idx = 0

    for batch_num, start in enumerate(range(0, num_families, batch_size)):
        current_count = min(batch_size, num_families - start)
        domain_a = TOPIC_DOMAINS[(batch_num * 2) % len(TOPIC_DOMAINS)]
        domain_b = TOPIC_DOMAINS[(batch_num * 2 + 1) % len(TOPIC_DOMAINS)]

        prompt = (
            f"Generate {current_count} completely distinct, realistic single-sentence news/social factual claims "
            f"covering diverse topics in '{domain_a}' and '{domain_b}' (batch {batch_num + 1}).\n"
            "For EACH base claim, write 4 variants corresponding to these exact keys:\n"
            '1. "base": a grounded, specific factual claim (often with realistic numbers, scope, or caveats).\n'
            '2. "original": a faithful restatement or near-identical paraphrase preserving the exact caveats and facts.\n'
            '3. "context_removal": strips crucial qualifying context (such as sample size, lab/animal setting, timeframe, or uncertainty).\n'
            '4. "exaggeration": amplifies numbers, scope, certainty, or severity well beyond the original evidence.\n'
            '5. "reversal": negates or inverts the core conclusion to the opposite claim.\n\n'
            f"Return ONLY a valid JSON array of {current_count} objects with keys "
            '["base", "original", "context_removal", "exaggeration", "reversal"], with no markdown.'
        )

        families: list[dict[str, str]] | None = None
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                response = llm.invoke(prompt)
                raw_text = _extract_response_text(response.content)
                families = _parse_claim_families(raw_text, expected_count=current_count)
                break
            except Exception as exc:
                last_error = exc
                wait_time = delay_seconds * attempt
                print(
                    f"Batch {batch_num + 1} attempt {attempt} failed ({exc}); "
                    f"retrying in {wait_time:.1f}s..."
                )
                time.sleep(wait_time)

        if families is None:
            raise RuntimeError(
                f"Failed to generate claim families for batch {batch_num + 1}"
            ) from last_error

        for fam in families:
            base_norm = fam["base"].lower()
            if base_norm in seen_bases:
                continue
            seen_bases.add(base_norm)
            for label in MUTATION_CLASSES:
                rows.append(
                    {
                        "group_id": family_idx,
                        "original_claim": fam["base"],
                        "candidate_claim": fam[label],
                        "mutation_type": label,
                    }
                )
            family_idx += 1

        print(f"Generated {len(rows)} claim pairs ({family_idx} families)")
        if start + batch_size < num_families:
            time.sleep(delay_seconds)

    return pd.DataFrame(rows)


def load_or_generate_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    min_rows: int = 500,
    regenerate: bool = False,
) -> pd.DataFrame:
    """Load existing synthetic mutation dataset or generate via Gemini if missing."""
    required = {"group_id", "original_claim", "candidate_claim", "mutation_type"}
    if dataset_path.exists() and not regenerate:
        existing = pd.read_csv(dataset_path)
        if required.issubset(existing.columns) and len(existing) >= min_rows:
            return existing

    df = generate_synthetic_dataset(num_families=150, batch_size=15)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dataset_path, index=False)
    print(f"Saved {len(df)} claim pairs to {dataset_path}")
    return df


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def _extract_numbers(text: str) -> list[float]:
    matches = re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", text)
    nums: list[float] = []
    for raw in matches:
        try:
            nums.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return nums


def extract_pair_features(
    df: pd.DataFrame,
    include_embedding_diffs: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute leak-free lexical, structural, and semantic pair features."""
    orig_texts = df["original_claim"].fillna("").astype(str).tolist()
    cand_texts = df["candidate_claim"].fillna("").astype(str).tolist()

    embedder = get_embedder()
    orig_embs = embedder.encode(orig_texts, normalize_embeddings=True, show_progress_bar=False)
    cand_embs = embedder.encode(cand_texts, normalize_embeddings=True, show_progress_bar=False)

    records: list[dict[str, Any]] = []
    for orig, cand, emb_o, emb_c in zip(orig_texts, cand_texts, orig_embs, cand_embs):
        orig_tokens = _tokenize(orig)
        cand_tokens = _tokenize(cand)
        orig_set = set(orig_tokens)
        cand_set = set(cand_tokens)

        removed_tokens = [tok for tok in orig_tokens if tok not in cand_set]
        added_tokens = [tok for tok in cand_tokens if tok not in orig_set]

        union_size = len(orig_set | cand_set)
        jaccard = (len(orig_set & cand_set) / union_size) if union_size > 0 else 1.0

        nums_o = _extract_numbers(orig)
        nums_c = _extract_numbers(cand)
        max_o = max(nums_o) if nums_o else 0.0
        max_c = max(nums_c) if nums_c else 0.0
        num_log_ratio = float(np.log1p(max_c) - np.log1p(max_o)) if (nums_o or nums_c) else 0.0

        neg_o = sum(1 for tok in orig_tokens if tok in NEGATION_WORDS)
        neg_c = sum(1 for tok in cand_tokens if tok in NEGATION_WORDS)

        sent_o = float(TextBlob(orig).sentiment.polarity) if orig else 0.0
        sent_c = float(TextBlob(cand).sentiment.polarity) if cand else 0.0
        sign_flip = 1.0 if (sent_o * sent_c < 0 and abs(sent_o - sent_c) > 0.15) else 0.0

        upper_o = sum(1 for c in orig if c.isupper()) / max(sum(1 for c in orig if c.isalpha()), 1)
        upper_c = sum(1 for c in cand if c.isupper()) / max(sum(1 for c in cand if c.isalpha()), 1)

        length_ratio = len(cand) / max(len(orig), 1)
        word_count_ratio = len(cand_tokens) / max(len(orig_tokens), 1)

        row: dict[str, Any] = {
            "removed_text": " ".join(removed_tokens),
            "added_text": " ".join(added_tokens),
            "candidate_claim": cand,
            "semantic_similarity": float(np.dot(emb_o, emb_c)),
            "embedding_l1_dist": float(np.sum(np.abs(emb_c - emb_o))),
            "embedding_l2_dist": float(np.linalg.norm(emb_c - emb_o)),
            "abs_length_ratio_dev": abs(length_ratio - 1.0),
            "abs_word_count_ratio_dev": abs(word_count_ratio - 1.0),
            "shrink_ratio": max(0.0, 1.0 - word_count_ratio),
            "expand_ratio": max(0.0, word_count_ratio - 1.0),
            "jaccard_overlap": jaccard,
            "removed_ratio": len(removed_tokens) / max(len(orig_tokens), 1),
            "added_ratio": len(added_tokens) / max(len(cand_tokens), 1),
            "max_num_log_increase": max(0.0, num_log_ratio),
            "max_num_log_decrease": max(0.0, -num_log_ratio),
            "num_increased": 1.0 if (nums_o and nums_c and max_c > max_o) else 0.0,
            "num_decreased": 1.0 if (nums_o and nums_c and max_c < max_o) else 0.0,
            "negation_count_orig": float(neg_o),
            "negation_count_cand": float(neg_c),
            "negation_flip": 1.0 if (neg_o % 2) != (neg_c % 2) else 0.0,
            "sentiment_orig": sent_o,
            "sentiment_cand": sent_c,
            "sentiment_delta": sent_c - sent_o,
            "sentiment_sign_flip": sign_flip,
            "qualifier_removed_count": float(sum(1 for tok in removed_tokens if tok in QUALIFIER_WORDS)),
            "amplifier_added_count": float(sum(1 for tok in added_tokens if tok in AMPLIFIER_WORDS)),
            "exclamation_diff": float(cand.count("!") - orig.count("!")),
            "uppercase_ratio_diff": float(upper_c - upper_o),
        }
        records.append(row)

    feat_df = pd.DataFrame(records)
    numeric_cols = list(NUMERIC_PAIR_COLUMNS)

    if include_embedding_diffs:
        diff_embs = cand_embs - orig_embs
        emb_cols = [f"emb_diff_{i}" for i in range(diff_embs.shape[1])]
        emb_df = pd.DataFrame(diff_embs, columns=emb_cols)
        feat_df = pd.concat([feat_df, emb_df], axis=1)
        numeric_cols.extend(emb_cols)

    return feat_df, numeric_cols


def build_baseline_pipeline() -> Pipeline:
    """Baseline Logistic Regression using candidate text TF-IDF + similarity only."""
    pre = ColumnTransformer(
        [
            ("cand_tfidf", TfidfVectorizer(max_features=1000), "candidate_claim"),
            ("sim", StandardScaler(), ["semantic_similarity"]),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]
    )


def build_improved_pipeline(numeric_cols: list[str], C: float = 1.0) -> Pipeline:
    """Build Logistic Regression pipeline over diff TF-IDF + pair structural/semantic features."""
    pre = ColumnTransformer(
        [
            (
                "removed_tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000, sublinear_tf=True),
                "removed_text",
            ),
            (
                "added_tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000, sublinear_tf=True),
                "added_text",
            ),
            ("num", StandardScaler(), numeric_cols),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(C=C, max_iter=2000, random_state=42)),
        ]
    )


def evaluate_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    """Compute multi-class accuracy, macro/weighted precision/recall/F1, ROC-AUC, and confusion matrix."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro")),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "roc_auc_ovr": float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=classes, digits=4),
    }


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metadata_output_path: Path = DEFAULT_METADATA_PATH,
    regenerate: bool = False,
) -> dict[str, Any]:
    """Generate/load dataset, run group-safe CV & evaluation, and export model artifacts."""
    df = load_or_generate_dataset(
        dataset_path=dataset_path,
        min_rows=500,
        regenerate=regenerate,
    )

    feat_df, all_numeric_cols = extract_pair_features(df, include_embedding_diffs=True)
    no_emb_numeric_cols = list(NUMERIC_PAIR_COLUMNS)

    y = df["mutation_type"].astype(str).to_numpy()
    groups = df["group_id"].to_numpy()

    # Outer group-stratified 80/20 split: fold 0 is held-out test (zero shared claim families)
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(outer_cv.split(feat_df, y, groups))

    X_train = feat_df.iloc[train_idx].reset_index(drop=True)
    X_test = feat_df.iloc[test_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_test = y[test_idx]
    groups_train = groups[train_idx]

    class_counts = {k: int(v) for k, v in pd.Series(y).value_counts().items()}
    print(f"Dataset: {len(df)} claim pairs ({df['group_id'].nunique()} distinct claim families)")
    print(f"Class distribution: {class_counts}")
    print(
        f"Group-safe Train/Test split: {len(X_train)} train ({len(set(groups_train))} families) / "
        f"{len(X_test)} test ({len(set(groups[test_idx]))} families)"
    )

    # 1. Baseline Logistic Regression
    base_pipe = build_baseline_pipeline()
    base_pipe.fit(X_train, y_train)
    base_train_metrics = evaluate_multiclass(
        y_train, base_pipe.predict(X_train), base_pipe.predict_proba(X_train), base_pipe.classes_.tolist()
    )
    base_test_metrics = evaluate_multiclass(
        y_test, base_pipe.predict(X_test), base_pipe.predict_proba(X_test), base_pipe.classes_.tolist()
    )
    print("\n=== Baseline (Candidate TF-IDF + Similarity LogisticRegression) ===")
    print(f"Train -> Acc={base_train_metrics['accuracy']:.4f}, MacroF1={base_train_metrics['macro_f1']:.4f}")
    print(
        f"Test  -> Acc={base_test_metrics['accuracy']:.4f}, "
        f"MacroF1={base_test_metrics['macro_f1']:.4f}, "
        f"ROC-AUC={base_test_metrics['roc_auc_ovr']:.4f}"
    )
    print(base_test_metrics["classification_report"])

    # 2. Tune feature variant & regularization C strictly on training group CV
    inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    best_cfg: dict[str, Any] | None = None
    for use_emb_diff, num_cols in [
        (False, no_emb_numeric_cols),
        (True, all_numeric_cols),
    ]:
        for c_val in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
            candidate = build_improved_pipeline(num_cols, C=c_val)
            oof_prob = cross_val_predict(
                candidate,
                X_train,
                y_train,
                groups=groups_train,
                cv=inner_cv,
                method="predict_proba",
            )
            classes_order = sorted(np.unique(y_train).tolist())
            oof_pred = np.array([classes_order[i] for i in np.argmax(oof_prob, axis=1)])
            cv_m = evaluate_multiclass(y_train, oof_pred, oof_prob, classes_order)
            print(
                f"CV (emb_diff={str(use_emb_diff):5s}, C={c_val:4.2f}) -> "
                f"Acc={cv_m['accuracy']:.4f}, MacroF1={cv_m['macro_f1']:.4f}, AUC={cv_m['roc_auc_ovr']:.4f}"
            )
            if best_cfg is None or cv_m["macro_f1"] > best_cfg["cv_metrics"]["macro_f1"]:
                best_cfg = {
                    "use_emb_diff": use_emb_diff,
                    "num_cols": num_cols,
                    "C": c_val,
                    "cv_metrics": cv_m,
                }

    assert best_cfg is not None
    print(
        f"\nSelected config: use_emb_diff={best_cfg['use_emb_diff']}, C={best_cfg['C']} "
        f"(CV Acc={best_cfg['cv_metrics']['accuracy']:.4f}, MacroF1={best_cfg['cv_metrics']['macro_f1']:.4f})"
    )

    # 3. Fit final Logistic Regression on full training split & evaluate once on held-out test
    final_pipe = build_improved_pipeline(best_cfg["num_cols"], C=best_cfg["C"])
    final_pipe.fit(X_train, y_train)
    classes_list = final_pipe.classes_.tolist()

    imp_train_metrics = evaluate_multiclass(
        y_train, final_pipe.predict(X_train), final_pipe.predict_proba(X_train), classes_list
    )
    imp_test_metrics = evaluate_multiclass(
        y_test, final_pipe.predict(X_test), final_pipe.predict_proba(X_test), classes_list
    )

    print("\n=== Improved Logistic Regression (Final Train vs Held-Out Group Test) ===")
    print(
        f"Train -> Acc={imp_train_metrics['accuracy']:.4f}, "
        f"MacroF1={imp_train_metrics['macro_f1']:.4f}, "
        f"ROC-AUC={imp_train_metrics['roc_auc_ovr']:.4f}"
    )
    print(
        f"Test  -> Acc={imp_test_metrics['accuracy']:.4f}, "
        f"MacroF1={imp_test_metrics['macro_f1']:.4f}, "
        f"ROC-AUC={imp_test_metrics['roc_auc_ovr']:.4f}"
    )
    print(imp_test_metrics["classification_report"])
    print("Confusion Matrix (order:", MUTATION_CLASSES, "):")
    print(confusion_matrix(y_test, final_pipe.predict(X_test), labels=MUTATION_CLASSES))

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": final_pipe,
        "include_embedding_diffs": best_cfg["use_emb_diff"],
        "classes": classes_list,
    }
    joblib.dump(bundle, model_output_path)

    metadata = {
        "model_type": "LogisticRegression Mutation Classifier",
        "dataset_path": str(dataset_path.relative_to(PROJECT_ROOT)),
        "dataset_rows": int(len(df)),
        "num_claim_families": int(df["group_id"].nunique()),
        "class_distribution": class_counts,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "selected_hyperparameters": {
            "C": best_cfg["C"],
            "include_embedding_diffs": best_cfg["use_emb_diff"],
        },
        "classes": MUTATION_CLASSES,
        "baseline_train_metrics": {
            k: v for k, v in base_train_metrics.items() if k != "classification_report"
        },
        "baseline_test_metrics": {
            k: v for k, v in base_test_metrics.items() if k != "classification_report"
        },
        "cv_metrics": {
            k: v for k, v in best_cfg["cv_metrics"].items() if k != "classification_report"
        },
        "improved_train_metrics": {
            k: v for k, v in imp_train_metrics.items() if k != "classification_report"
        },
        "improved_test_metrics": {
            k: v for k, v in imp_test_metrics.items() if k != "classification_report"
        },
    }
    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved mutation model to {model_output_path}")
    print(f"Saved evaluation metadata to {metadata_output_path}")
    return metadata


@lru_cache(maxsize=2)
def load_mutation_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the saved mutation classifier bundle from disk (cached)."""
    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Mutation model artifact not found at {resolved}. "
            "Run mutation_model.py first to train and export the model."
        )
    return joblib.load(resolved)


def predict_mutation(
    original_claim: str,
    candidate_claim: str,
    bundle: dict[str, Any] | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> str:
    """Predict mutation class ('original', 'context_removal', 'exaggeration', 'reversal')."""
    details = predict_mutation_details(
        original_claim=original_claim,
        candidate_claim=candidate_claim,
        bundle=bundle,
        model_path=model_path,
    )
    return str(details["mutation_type"])


def predict_mutation_details(
    original_claim: str,
    candidate_claim: str,
    bundle: dict[str, Any] | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Predict mutation type, class probabilities, and semantic similarity for a claim pair."""
    if not isinstance(original_claim, str) or not isinstance(candidate_claim, str):
        raise TypeError("original_claim and candidate_claim must be strings.")

    loaded = bundle if bundle is not None else load_mutation_model(model_path)
    orig_clean = original_claim.strip()
    cand_clean = candidate_claim.strip()

    # Exact textual identity (ignoring case/extra punctuation) means zero mutation occurred.
    if orig_clean and _tokenize(orig_clean) == _tokenize(cand_clean):
        prob_map = {cls: (1.0 if cls == "original" else 0.0) for cls in MUTATION_CLASSES}
        return {
            "mutation_type": "original",
            "confidence": 1.0,
            "semantic_similarity": 1.0,
            "probabilities": prob_map,
        }

    pipeline = loaded["pipeline"]
    include_emb_diffs = bool(loaded.get("include_embedding_diffs", True))

    pair_df = pd.DataFrame(
        [{"original_claim": orig_clean, "candidate_claim": cand_clean}]
    )
    feat_df, _ = extract_pair_features(pair_df, include_embedding_diffs=include_emb_diffs)

    probs = pipeline.predict_proba(feat_df)[0]
    classes = pipeline.classes_.tolist()
    prob_map = {cls: float(prob) for cls, prob in zip(classes, probs)}
    pred_label = classes[int(np.argmax(probs))]

    return {
        "mutation_type": pred_label,
        "confidence": float(np.max(probs)),
        "semantic_similarity": float(feat_df["semantic_similarity"].iloc[0]),
        "probabilities": prob_map,
    }


if __name__ == "__main__":
    train_and_evaluate()
