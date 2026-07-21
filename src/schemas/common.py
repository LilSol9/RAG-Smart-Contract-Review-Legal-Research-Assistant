"""分页、错误和健康检查的通用 Pydantic 模型。"""

from datetime import datetime
from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class PaginationParams(BaseModel):
    """分页查询参数。"""

    page: int = Field(default=1, ge=1, description="页码（从 1 开始）")
    page_size: int = Field(default=20, ge=1, le=100, description="每页条数")


class PaginatedResponse(BaseModel, Generic[T]):
    """通用分页响应包装。"""

    total: int = Field(..., description="数据总条数")
    page: int = Field(..., description="当前页码")
    page_size: int = Field(..., description="每页条数")
    items: list[T] = Field(default_factory=list, description="当前页数据")


class ErrorDetail(BaseModel):
    """结构化错误详情。"""

    code: str = Field(..., description="错误码标识")
    message: str = Field(..., description="人类可读的错误信息")
    details: Optional[dict[str, Any]] = Field(None, description="额外的错误上下文")
    request_id: Optional[str] = Field(None, description="用于链路追踪的 X-Request-ID")


class ErrorResponse(BaseModel):
    """标准错误响应封装。"""

    error: ErrorDetail = Field(..., description="错误详情")


class HealthStatus(BaseModel):
    """健康检查响应。"""

    status: str = Field(default="ok", description="服务状态")
    version: str = Field(..., description="应用版本")
    uptime: Optional[float] = Field(default=None, description="运行时长（秒）")


class ReadinessStatus(BaseModel):
    """就绪探针响应。"""

    status: str = Field(..., description="就绪状态")
    checks: dict[str, bool] = Field(
        default_factory=dict,
        description="各组件健康状态：{db、redis、milvus、llm}",
    )


class IngestionReport(BaseModel):
    """知识库导入结果。"""

    batch_id: str = Field(..., description="批次 ID")
    file_count: int = Field(..., description="文件数量")
    article_count: int = Field(default=0, description="导入的法律条文数量")
    chunk_count: int = Field(default=0, description="生成的分块数量")
    errors: list[str] = Field(default_factory=list, description="错误列表")
    status: str = Field(default="completed", description="导入状态")


class KnowledgeStats(BaseModel):
    """知识库统计数据。"""

    total_articles: int = Field(default=0, description="法律条文总数")
    total_chunks: int = Field(default=0, description="分块总数")
    by_category: dict[str, int] = Field(default_factory=dict, description="按类别分类的统计")
    last_ingested_at: Optional[datetime] = Field(default=None, description="最近一次导入时间")
