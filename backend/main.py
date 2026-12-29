"""FastAPI backend entry point for MisTrack AI.

Initializes the FastAPI application, configures CORS for Streamlit/clients,
loads trained ML model artifacts into ``app.state`` during startup, and
exposes the ``GET /health`` endpoint.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib

from backend.api.routes import router as api_router

from backend.ml.models.danger_score import DEFAULT_MODEL_PATH as DANGER_MODEL_PATH
from backend.ml.models.mutation_model import DEFAULT_MODEL_PATH as MUTATION_MODEL_PATH
from backend.ml.models.predict_bot import DEFAULT_MODEL_PATH as BOT_MODEL_PATH
from backend.ml.models.predict_virality import DEFAULT_MODEL_PATH as VIRALITY_MODEL_PATH


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("mistrack.api")

MODEL_SPECS: tuple[tuple[str, str, Path], ...] = (
    ("virality", "Virality model loaded", VIRALITY_MODEL_PATH),
    ("bot", "Bot model loaded", BOT_MODEL_PATH),
    ("danger", "Danger model loaded", DANGER_MODEL_PATH),
    ("mutation", "Mutation model loaded", MUTATION_MODEL_PATH),
)


def load_ml_models(
    loader: Callable[[Path], Any] = joblib.load,
    model_specs: tuple[tuple[str, str, Path], ...] = MODEL_SPECS,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Load all trained ML artifacts from disk and return (models, errors)."""
    models: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for key, log_message, artifact_path in model_specs:
        try:
            if not artifact_path.exists():
                raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
            models[key] = loader(artifact_path)
            logger.info("%s (%s)", log_message, artifact_path.name)
        except Exception as exc:
            errors[key] = str(exc)
            logger.error("Failed to load %s model from %s: %s", key, artifact_path, exc)

    return models, errors


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load ML models on application startup and clean up state on shutdown."""
    models, errors = load_ml_models()
    application.state.models = models
    application.state.startup_errors = errors
    application.state.models_loaded = len(errors) == 0 and len(models) == len(MODEL_SPECS)
    yield
    application.state.models = {}
    application.state.models_loaded = False


app = FastAPI(
    title="MisTrack AI API",
    description=(
        "REST backend for MisTrack AI — Misinformation Propagation Tracker "
        "& Killchain Analyzer."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/", tags=["System"])
async def root() -> dict[str, str]:
    """Basic service metadata endpoint."""
    return {
        "service": "MisTrack AI API",
        "status": "ok",
        "docs": "/docs",
    }


@app.get("/health", tags=["System"])
async def health_check() -> dict[str, Any]:
    """Return service health, per-model load status, and UTC timestamp."""
    models: dict[str, Any] = getattr(app.state, "models", {})
    startup_errors: dict[str, str] = getattr(app.state, "startup_errors", {})
    models_loaded = bool(getattr(app.state, "models_loaded", False))

    payload: dict[str, Any] = {
        "status": "ok" if models_loaded else "degraded",
        "models_loaded": models_loaded,
        "models": {key: (key in models) for key, _, _ in MODEL_SPECS},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if startup_errors:
        payload["errors"] = startup_errors
    return payload


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
