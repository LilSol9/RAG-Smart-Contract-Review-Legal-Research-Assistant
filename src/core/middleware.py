"""
用于 FastAPI 应用的 HTTP 中间件。

提供：
- RequestIdMiddleware：生成/回显 X-Request-ID 头
- TimingMiddleware：记录响应时间，设置 X-Response-Time 头
- 异常处理器：将 AppError 转换为结构化的 JSON 响应
"""

import time
import uuid
import logging
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from src.core.exceptions import AppError

logger = logging.getLogger(__name__)


class RequestIdMiddleware(BaseHTTPMiddleware):
    """在每个请求和响应中注入 X-Request-ID。

    如果客户端发送了 X-Request-ID，则将其回显。
    否则，生成一个新的 UUID4。
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class TimingMiddleware(BaseHTTPMiddleware):
    """记录请求耗时并设置 X-Response-Time 头。"""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        response.headers["X-Response-Time"] = str(elapsed_ms)
        return response


class CacheHeadersMiddleware(BaseHTTPMiddleware):
    """基于请求状态设置 X-Cache-Status 头。"""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)

        # 服务可设置 request.state.cache_status = "HIT" 或 "MISS"
        cache_status = getattr(request.state, "cache_status", None)
        if cache_status:
            response.headers["X-Cache-Status"] = cache_status

        # 降级模式指示器
        if getattr(request.state, "is_degraded", False):
            response.headers["X-Degraded"] = "true"

        return response


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """将任意 AppError 转换为结构化的 JSON 错误响应。"""
    logger.warning(
        "应用错误：code=%s，message=%s，path=%s",
        exc.error_code,
        exc.message,
        request.url.path,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.error_code,
                "message": exc.message,
                "details": exc.details,
                "request_id": getattr(request.state, "request_id", None),
            }
        },
    )


async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """捕获所有未被处理的异常。"""
    logger.exception(
        "未处理的异常：%s %s",
        request.method,
        request.url.path,
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_ERROR",
                "message": "发生了一个意外错误。",
                "request_id": getattr(request.state, "request_id", None),
            }
        },
    )
