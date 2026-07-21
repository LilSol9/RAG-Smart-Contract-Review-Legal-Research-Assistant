"""LegalAI 的领域异常层次结构。

每个异常都有 error_code、message 和 HTTP status_code，
用于生成一致的 JSON 错误响应。
"""

from typing import Any, Optional


class AppError(Exception):
    """应用基础异常。"""

    error_code: str = "INTERNAL_ERROR"
    message: str = "发生了一个意外错误。"
    status_code: int = 500

    def __init__(
        self,
        message: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ):
        self.message = message or self.message
        self.details = details or {}
        super().__init__(self.message)


# --- 配置 ---


class ConfigurationError(AppError):
    error_code = "CONFIGURATION_ERROR"
    status_code = 500


# --- 数据库 ---


class DatabaseError(AppError):
    error_code = "DATABASE_ERROR"
    status_code = 500


class DatabaseConnectionError(DatabaseError):
    error_code = "DATABASE_CONNECTION_ERROR"
    message = "连接数据库失败。"


# --- Redis ---


class RedisError(AppError):
    error_code = "REDIS_ERROR"
    status_code = 500


class RedisUnavailableError(RedisError):
    error_code = "REDIS_UNAVAILABLE"
    message = "Redis 缓存暂时不可用。"
    status_code = 503


# --- Milvus ---


class MilvusError(AppError):
    error_code = "MILVUS_ERROR"
    status_code = 500


class MilvusUnavailableError(MilvusError):
    error_code = "MILVUS_UNAVAILABLE"
    message = "向量数据库暂时不可用。"
    status_code = 503


# --- LLM ---


class LLMError(AppError):
    error_code = "LLM_ERROR"
    status_code = 500


class LLMTimeoutError(LLMError):
    error_code = "LLM_TIMEOUT"
    message = "AI 模型请求超时。"
    status_code = 504


class LLMRateLimitError(LLMError):
    error_code = "LLM_RATE_LIMIT"
    message = "AI 模型的请求频率限制已超出。"
    status_code = 429


class LLMTokenLimitError(LLMError):
    error_code = "LLM_TOKEN_LIMIT"
    message = "输入超过了模型的 token 限制。"
    status_code = 413


# --- 文档解析 ---


class ParsingError(AppError):
    error_code = "PARSING_ERROR"
    status_code = 422


class OCRFailureError(ParsingError):
    error_code = "OCR_FAILURE"
    message = "通过 OCR 从文档中提取文本失败。"


class UnsupportedFileTypeError(ParsingError):
    error_code = "UNSUPPORTED_FILE_TYPE"
    message = "不支持该文件类型。"
    status_code = 400


# --- 检索 ---


class RetrievalError(AppError):
    error_code = "RETRIEVAL_ERROR"
    status_code = 500


class EmptyRetrievalResult(RetrievalError):
    error_code = "RETRIEVAL_EMPTY"
    message = "未找到与您的查询相关的法律文档。"
    status_code = 200  # 并非真正的错误 — 空结果是有效结果


# --- 验证 ---


class ValidationError(AppError):
    error_code = "VALIDATION_ERROR"
    message = "请求验证失败。"
    status_code = 400


# --- 未找到 ---


class NotFoundError(AppError):
    error_code = "NOT_FOUND"
    message = "未找到请求的资源。"
    status_code = 404
