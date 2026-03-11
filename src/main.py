"""
AegisGate — AI Security & Governance Gateway.

FastAPI application entry point. Initialises all subsystems, registers
routes, and configures middleware.
"""

from __future__ import annotations

from pathlib import Path

import logging
import logging.config
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import get_settings
from src.database import close_db, init_db
from src.dependencies import (
    get_cached_settings,
    set_pii_scanner,
)
from src.metrics import PrometheusMiddleware, metrics_endpoint, PROMETHEUS_AVAILABLE
from src.middleware.request_id import RequestIDMiddleware

logger = logging.getLogger("aegisgate")

# ---------------------------------------------------------------------------
# Startup / Shutdown
# ---------------------------------------------------------------------------


def _configure_logging(settings: object) -> None:
    """Configure logging format (text for dev, JSON for production)."""
    log_level = getattr(logging, getattr(settings, "log_level", "INFO"), logging.INFO)

    if getattr(settings, "json_logging", False):
        # JSON structured logging for production
        logging.config.dictConfig({
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "json": {
                    "()": "src.main._JsonFormatter",
                },
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "json",
                    "stream": "ext://sys.stdout",
                },
            },
            "root": {
                "level": log_level,
                "handlers": ["console"],
            },
        })
    else:
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )


class _JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter — no external deps."""

    def format(self, record: logging.LogRecord) -> str:
        import json
        from datetime import UTC, datetime

        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info and record.exc_info[1]:
            entry["error"] = str(record.exc_info[1])
        return json.dumps(entry, default=str)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application startup/shutdown lifecycle."""
    settings = get_cached_settings()

    # --- Configure logging ---
    _configure_logging(settings)

    settings.log_config()
    logger.info("AegisGate starting up...")

    # --- Initialise database ---
    await init_db(settings.database_url)

    # --- Initialise PII scanner (expensive — do once) ---
    if settings.pii_enabled:
        try:
            from src.pipeline.pii_scanner import PIIScanner

            scanner = PIIScanner(
                score_threshold=settings.pii_score_threshold,
                entities=settings.pii_entities_list,
            )
            set_pii_scanner(scanner)
            logger.info("PII scanner initialised successfully")
        except Exception:
            logger.exception(
                "Failed to initialise PII scanner. PII scanning will be unavailable. "
                "Install spaCy model: python -m spacy download en_core_web_lg"
            )

    # --- Store start time for uptime tracking ---
    from src.dashboard.router import set_start_time
    set_start_time(time.monotonic())

    # --- Seed admin key into DB if auth is required ---
    if settings.require_auth:
        await _ensure_admin_key(settings)

    logger.info("AegisGate ready on %s:%d", settings.host, settings.port)

    yield  # Application runs here

    # --- Shutdown ---
    logger.info("AegisGate shutting down...")
    await close_db()


async def _ensure_admin_key(settings: object) -> None:
    """Ensure the admin API key exists in the database."""
    from src.database import get_session
    from src.middleware.auth import hash_api_key
    from src.models.db_models import ApiKey as APIKey

    from sqlalchemy import select

    async for session in get_session():
        key_hash = hash_api_key(settings.admin_api_key)  # type: ignore[attr-defined]
        result = await session.execute(
            select(APIKey).where(APIKey.key_hash == key_hash)
        )
        if result.scalar_one_or_none() is None:
            admin_key = APIKey(
                key_hash=key_hash,
                key_prefix=settings.admin_api_key[:8],  # type: ignore[attr-defined]
                name="Admin Key (auto-generated)",
                scopes=["admin", "proxy", "audit", "inventory"],
                is_active=True,
            )
            session.add(admin_key)
            await session.commit()
            logger.info("Admin API key registered in database")
        break


# ---------------------------------------------------------------------------
# Application Factory
# ---------------------------------------------------------------------------

_settings = get_settings()

app = FastAPI(
    title="AegisGate",
    description="AI Security & Governance Gateway",
    version="0.1.0",
    lifespan=lifespan,
)

# --- Middleware ---
_cors_origins = _settings.cors_origins_list or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestIDMiddleware)

# --- Prometheus metrics middleware ---
if PROMETHEUS_AVAILABLE:
    app.add_middleware(PrometheusMiddleware)


# --- Request body size limit middleware ---
_max_body = _settings.max_request_body_bytes


@app.middleware("http")
async def enforce_body_size_limit(request: Request, call_next):  # type: ignore[no-untyped-def]
    """Reject requests with bodies larger than max_request_body_bytes."""
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > _max_body:
        return JSONResponse(
            status_code=413,
            content={
                "error": "payload_too_large",
                "message": f"Request body exceeds {_max_body} bytes limit.",
            },
        )
    return await call_next(request)


# --- Global exception handler ---
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "message": "An unexpected error occurred.",
        },
    )


# --- Health check endpoint ---
@app.get("/health", tags=["system"])
async def health_check() -> dict:
    """
    Lightweight health probe for container orchestrators (K8s, ECS).
    Returns 200 if the application is running.
    """
    return {"status": "healthy", "version": "0.1.0"}


# --- Prometheus metrics endpoint ---
app.add_api_route("/metrics", metrics_endpoint, methods=["GET"], tags=["system"], include_in_schema=False)


# --- Register routers ---
from src.proxy.router import router as proxy_router
from src.inventory.router import router as inventory_router
from src.audit.router import router as audit_router
from src.dashboard.router import router as dashboard_router
from src.lineage.router import router as lineage_router
from src.simulation.router import router as simulation_router
from src.demo.router import router as demo_router

app.include_router(proxy_router)
app.include_router(inventory_router)
app.include_router(audit_router)
app.include_router(dashboard_router)
app.include_router(lineage_router)
app.include_router(simulation_router)
app.include_router(demo_router)


# --- Static UI dashboard ---
_static_dir = Path(__file__).resolve().parent / "static"
if _static_dir.is_dir():
    app.mount("/ui", StaticFiles(directory=str(_static_dir), html=True), name="static-ui")


# --- Demo page redirect ---
from fastapi.responses import RedirectResponse


@app.get("/demo", include_in_schema=False)
async def demo_redirect() -> RedirectResponse:
    """Redirect /demo to the demo UI page."""
    return RedirectResponse(url="/ui/demo.html")


# --- Root endpoint ---
@app.get("/")
async def root() -> dict[str, str]:
    return {
        "name": "AegisGate",
        "description": "AI Security & Governance Gateway",
        "version": "0.1.0",
        "docs": "/docs",
        "dashboard": "/ui",
        "demo": "/demo",
    }
