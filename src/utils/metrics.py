"""Prometheus metrics for observability."""

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    CollectorRegistry,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

# Registry
REGISTRY = CollectorRegistry(auto_describe=True)

# Request metrics
REQUEST_COUNT = Counter(
    "legalai_request_total",
    "Total number of requests",
    ["endpoint", "method", "status"],
    registry=REGISTRY,
)

REQUEST_DURATION = Histogram(
    "legalai_request_duration_seconds",
    "Request duration in seconds",
    ["endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0),
    registry=REGISTRY,
)

# Cache metrics
CACHE_HIT = Counter(
    "legalai_cache_hit_total",
    "Total cache hits",
    ["resource_type"],
    registry=REGISTRY,
)

CACHE_MISS = Counter(
    "legalai_cache_miss_total",
    "Total cache misses",
    ["resource_type"],
    registry=REGISTRY,
)

# Retrieval stage metrics
RETRIEVAL_STAGE = Counter(
    "legalai_retrieval_stage_total",
    "Which retrieval stage returned the result",
    ["stage"],  # cache, exact, vector_rerank, fallback
    registry=REGISTRY,
)

# LLM metrics
LLM_TOKEN_USED = Counter(
    "legalai_llm_tokens_total",
    "Total LLM tokens used",
    ["model", "type"],  # type: prompt, completion
    registry=REGISTRY,
)

LLM_REQUEST_DURATION = Histogram(
    "legalai_llm_duration_seconds",
    "LLM request duration",
    ["model"],
    buckets=(0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
    registry=REGISTRY,
)

# Risk finding metrics
RISK_FINDINGS = Counter(
    "legalai_risk_findings_total",
    "Total risk findings",
    ["risk_level"],
    registry=REGISTRY,
)

# OCR metrics
OCR_PAGES = Counter(
    "legalai_ocr_pages_total",
    "Total OCR-processed pages",
    ["status"],  # success, failed
    registry=REGISTRY,
)

# Embedding metrics
EMBEDDING_DURATION = Histogram(
    "legalai_embedding_duration_seconds",
    "Embedding computation duration",
    ["model"],
    registry=REGISTRY,
)

# App info
APP_INFO = Gauge(
    "legalai_app_info",
    "Application information",
    ["version"],
    registry=REGISTRY,
)


def get_metrics_response() -> tuple[str, str]:
    """Generate Prometheus metrics endpoint response.

    Returns:
        Tuple of (metrics_text, content_type).
    """
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
