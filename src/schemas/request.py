"""所有 API 端点的 Pydantic 请求模型。"""

from typing import Optional, Literal

from pydantic import BaseModel, Field


# ---- 问答 ----

class QAAskRequest(BaseModel):
    """法律问答请求。"""

    question: str = Field(..., min_length=1, max_length=5000, description="用户的法律问题")
    session_id: Optional[str] = Field(None, description="会话 ID，用于上下文关联")
    top_k: int = Field(default=5, ge=1, le=20, description="检索的文档数量")
    use_cache: bool = Field(default=True, description="是否使用 Redis 缓存")
    include_sources: bool = Field(default=True, description="是否在响应中包含引用来源")

    model_config = {"json_schema_extra": {"example": {"question": "违约金过高如何认定？", "top_k": 5}}}


# ---- 知识搜索 ----

class KnowledgeSearchRequest(BaseModel):
    """直接搜索知识库（不使用 LLM）。"""

    query: str = Field(..., min_length=1, max_length=5000, description="搜索查询")
    category: Optional[str] = Field(
        None, description="按法律类别筛选（law、regulation、interpretation、template、qa）"
    )
    top_k: int = Field(default=10, ge=1, le=50, description="返回结果数量")
    threshold: float = Field(default=0.3, ge=0.0, le=1.0, description="最低相关度评分")


# ---- 知识导入 ----

class KnowledgeIngestRequest(BaseModel):
    """知识库导入参数。"""

    category: str = Field(
        ..., description="文档所属的法律类别",
        examples=["law", "regulation", "judicial_interpretation", "template", "qa"],
    )
    source: Optional[str] = Field(None, description="来源标识")


# ---- 评估 ----

class EvalRunRequest(BaseModel):
    """触发一次 RAGAS 评估运行。"""

    test_set_id: Optional[str] = Field(None, description="预定义测试集的 ID")
    metrics: list[Literal[
        "faithfulness",
        "answer_relevance",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]] = Field(
        default_factory=lambda: [
            "faithfulness",
            "answer_relevance",
            "context_precision",
            "context_recall",
        ],
        description="要计算的评估指标",
    )
    sample_limit: int = Field(default=100, ge=1, le=1000, description="最多评估的样本数")


# ---- 合同审查 ----

class ContractReviewParams(BaseModel):
    """合同审查的可选参数。"""

    review_depth: Literal["quick", "standard", "deep"] = Field(
        default="standard",
        description="审查深度：quick（仅关键条款）、standard（标准）、deep（全部条款）"
    )
    include_clause_analysis: bool = Field(default=True, description="是否包含条款分析")
    include_risk_summary: bool = Field(default=True, description="是否包含风险摘要")
