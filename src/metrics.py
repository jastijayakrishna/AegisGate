"""
Prometheus metrics for AegisGate.

Exposes production-grade observability metrics at /metrics.
All counters and histograms follow Prometheus naming conventions.

Gracefully degrades if prometheus-client is not installed —
the gateway works without it, metrics are simply unavailable.
"""

from __future__ import annotations

import time
import logging
from typing import Any, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response as StarletteResponse

logger = logging.getLogger("aegisgate.metrics")

try:
    from prometheus_client import (
        Counter,
        Gauge,
        Histogram,
        generate_latest,
        CONTENT_TYPE_LATEST,
    )

    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

# ---------------------------------------------------------------------------
# Metric definitions (only created if prometheus-client is installed)
# ---------------------------------------------------------------------------

if PROMETHEUS_AVAILABLE:
    REQUEST_COUNT = Counter(
        "aegisgate_requests_total",
        "Total HTTP requests processed",
        ["method", "endpoint", "status"],
    )

    REQUEST_LATENCY = Histogram(
        "aegisgate_request_duration_seconds",
        "Request latency in seconds",
        ["method", "endpoint"],
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    )

    ACTIVE_REQUESTS = Gauge(
        "aegisgate_active_requests",
        "Number of requests currently being processed",
    )

    PII_ENTITIES_DETECTED = Counter(
        "aegisgate_pii_entities_detected_total",
        "Total PII entities detected",
        ["entity_type"],
    )

    PII_ACTION_COUNT = Counter(
        "aegisgate_pii_action_total",
        "PII actions taken (strip, mask, block, passthrough)",
        ["action"],
    )

    PIPELINE_STAGE_DURATION = Histogram(
        "aegisgate_pipeline_stage_seconds",
        "Duration of individual pipeline stages",
        ["stage"],
        buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
    )

    CACHE_OPERATIONS = Counter(
        "aegisgate_cache_operations_total",
        "PII-aware cache hit/miss counts",
        ["result"],  # "hit" or "miss"
    )

    UPSTREAM_REQUESTS = Counter(
        "aegisgate_upstream_requests_total",
        "Requests forwarded to upstream providers",
        ["provider", "status"],
    )

    UPSTREAM_LATENCY = Histogram(
        "aegisgate_upstream_duration_seconds",
        "Upstream provider response latency",
        ["provider"],
        buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    )


# ---------------------------------------------------------------------------
# Convenience functions (no-op if prometheus not available)
# ---------------------------------------------------------------------------


def record_pii_entities(entities: list[dict[str, Any]]) -> None:
    """Record detected PII entity types."""
    if not PROMETHEUS_AVAILABLE:
        return
    for ent in entities:
        PII_ENTITIES_DETECTED.labels(entity_type=ent.get("entity_type", "unknown")).inc()


def record_pii_action(action: str) -> None:
    """Record a PII action (strip, mask, block, passthrough)."""
    if not PROMETHEUS_AVAILABLE:
        return
    PII_ACTION_COUNT.labels(action=action).inc()


def record_cache_hit() -> None:
    if PROMETHEUS_AVAILABLE:
        CACHE_OPERATIONS.labels(result="hit").inc()


def record_cache_miss() -> None:
    if PROMETHEUS_AVAILABLE:
        CACHE_OPERATIONS.labels(result="miss").inc()


def record_upstream_request(provider: str, status: str) -> None:
    if PROMETHEUS_AVAILABLE:
        UPSTREAM_REQUESTS.labels(provider=provider, status=status).inc()


def record_upstream_latency(provider: str, seconds: float) -> None:
    if PROMETHEUS_AVAILABLE:
        UPSTREAM_LATENCY.labels(provider=provider).observe(seconds)


def record_pipeline_stage(stage: str, seconds: float) -> None:
    if PROMETHEUS_AVAILABLE:
        PIPELINE_STAGE_DURATION.labels(stage=stage).observe(seconds)


# ---------------------------------------------------------------------------
# Middleware: automatic request metrics
# ---------------------------------------------------------------------------


class PrometheusMiddleware(BaseHTTPMiddleware):
    """Records request count, latency, and active-request gauge."""

    async def dispatch(
        self, request: Request, call_next: Callable
    ) -> StarletteResponse:
        if not PROMETHEUS_AVAILABLE:
            return await call_next(request)

        # Normalise endpoint path to reduce cardinality
        path = self._normalise_path(request.url.path)
        method = request.method

        ACTIVE_REQUESTS.inc()
        start = time.perf_counter()
        try:
            response: StarletteResponse = await call_next(request)
            elapsed = time.perf_counter() - start
            status = str(response.status_code)

            REQUEST_COUNT.labels(method=method, endpoint=path, status=status).inc()
            REQUEST_LATENCY.labels(method=method, endpoint=path).observe(elapsed)

            return response
        except Exception:
            elapsed = time.perf_counter() - start
            REQUEST_COUNT.labels(method=method, endpoint=path, status="500").inc()
            REQUEST_LATENCY.labels(method=method, endpoint=path).observe(elapsed)
            raise
        finally:
            ACTIVE_REQUESTS.dec()

    @staticmethod
    def _normalise_path(path: str) -> str:
        """Collapse dynamic path segments to reduce metric cardinality."""
        parts = path.strip("/").split("/")
        if not parts:
            return "/"

        # /proxy/{provider}/{path} -> /proxy/{provider}
        if parts[0] == "proxy" and len(parts) >= 2:
            return f"/proxy/{parts[1]}"

        # /api/demo/analyze -> /api/demo/analyze  (keep as-is)
        # /ui/* -> /ui
        if parts[0] == "ui":
            return "/ui"

        return "/" + "/".join(parts[:3])  # cap at 3 segments


# ---------------------------------------------------------------------------
# Metrics endpoint handler
# ---------------------------------------------------------------------------


async def metrics_endpoint(request: Request) -> Response:
    """Prometheus metrics scrape endpoint."""
    if not PROMETHEUS_AVAILABLE:
        return Response(
            content="# prometheus-client not installed\n",
            media_type="text/plain",
            status_code=503,
        )
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
