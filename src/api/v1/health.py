"""健康检查、就绪探针和指标端点。"""

import time

from fastapi import APIRouter, Request

from src.schemas.common import HealthStatus, ReadinessStatus
from src.utils.metrics import get_metrics_response, APP_INFO
from config.settings import settings

router = APIRouter()

# 应用启动时间，用于运行时长跟踪
START_TIME = time.time()


@router.get("/health", response_model=HealthStatus, summary="健康检查")
async def health_check():
    """基本存活检查 — 应用运行时始终返回 200。"""
    return HealthStatus(
        status="ok",
        version=settings.app_version,
        uptime=int(time.time() - START_TIME),
    )


@router.get("/ready", response_model=ReadinessStatus, summary="就绪探针")
async def readiness_check(request: Request):
    """就绪探针 — 检查所有依赖服务。

    返回每个依赖项（数据库、Redis、Milvus、LLM）的状态。
    如果任何关键服务不可用，响应状态仍为 200，
    但各个检查结果会指出哪些服务出现了故障。
    """
    from src.core.database import check_db_connection

    checks: dict[str, bool] = {}

    # 数据库
    try:
        checks["db"] = await check_db_connection()
    except Exception:
        checks["db"] = False

    # Redis
    try:
        redis_client = request.app.state.redis
        checks["redis"] = await redis_client.ping()
    except Exception:
        checks["redis"] = False

    # Milvus
    try:
        milvus_client = request.app.state.milvus
        checks["milvus"] = await milvus_client.ping()
    except Exception:
        checks["milvus"] = False

    # LLM
    try:
        llm_client = request.app.state.llm
        checks["llm"] = await llm_client.ping()
    except Exception:
        checks["llm"] = False

    overall = checks.get("db", False)  # 仅数据库对基本运行至关重要

    return ReadinessStatus(
        status="ready" if overall else "degraded",
        checks=checks,
    )


@router.get("/metrics", summary="监控指标")
async def metrics_endpoint():
    """Prometheus 指标端点。

    返回：
        Prometheus 展示格式的纯文本。
    """
    from fastapi.responses import Response

    # 更新应用信息指标
    APP_INFO.labels(version=settings.app_version).set(1)

    metrics_text, content_type = get_metrics_response()
    return Response(content=metrics_text, media_type=content_type)
