"""所有 API 端点的 Pydantic 响应模型。"""

from datetime import datetime
from typing import Optional, Literal

from pydantic import BaseModel, Field


# ---- 问答 ----

class SourceItem(BaseModel):
    """检索到的法律来源/引用。"""

    doc_id: str = Field(..., description="文档 ID")
    title: str = Field(..., description="文档标题")
    chunk_text: str = Field(..., description="相关段落")
    relevance_score: float = Field(..., description="相关度评分（0-1）")
    category: str = Field(..., description="法律类别")
    chunk_index: int = Field(default=0, description="分块索引")


class QAAnswerResponse(BaseModel):
    """法律问答答案。"""

    answer: str = Field(..., description="AI 生成的法律答案")
    intent: str = Field(..., description="分类识别出的意图")
    retrieval_path: str = Field(..., description="回答由哪个流水线阶段产生")
    sources: list[SourceItem] = Field(default_factory=list, description="引用来源列表")
    confidence: float = Field(default=0.0, description="置信度评分（0-1）")
    response_time_ms: int = Field(default=0, description="响应时间（毫秒）")
    cached: bool = Field(default=False, description="是否来自缓存")
    session_id: Optional[str] = Field(default=None, description="会话 ID")


# ---- 合同 ----

class ClauseItem(BaseModel):
    """解析后的合同条款。"""

    id: str = Field(..., description="条款 ID")
    clause_type: Optional[str] = Field(default=None, description="条款类型")
    section_number: Optional[str] = Field(default=None, description="条款编号")
    title: Optional[str] = Field(default=None, description="条款标题")
    clause_text: str = Field(..., description="条款文本")
    position_start: Optional[int] = Field(default=None, description="起始位置")
    position_end: Optional[int] = Field(default=None, description="结束位置")


class RiskFindingItem(BaseModel):
    """合同条款的风险发现。"""

    id: str = Field(..., description="风险发现 ID")
    risk_category: str = Field(..., description="风险类别")
    risk_level: Literal["low", "medium", "high", "critical"] = Field(..., description="风险等级")
    rule_id: str = Field(..., description="匹配规则 ID")
    hit_reason: Optional[str] = Field(default=None, description="命中原因")
    risk_score: float = Field(..., description="风险评分")
    suggestion: Optional[str] = Field(default=None, description="修改建议")
    reference_laws: list[dict[str, str]] = Field(
        default_factory=list,
        description="引用的法律法规，包含条款编号和内容",
    )
    clause_id: Optional[str] = Field(default=None, description="关联的条款 ID")


class ContractReviewResponse(BaseModel):
    """完整的合同审查结果。"""

    contract_id: str = Field(..., description="合同 ID")
    status: str = Field(..., description="审查状态")
    overall_risk_score: Optional[float] = Field(default=None, description="总体风险评分")
    risk_summary: Optional[str] = Field(default=None, description="风险摘要")
    findings: list[RiskFindingItem] = Field(default_factory=list, description="风险发现列表")
    clauses: list[ClauseItem] = Field(default_factory=list, description="条款列表")
    total_clauses: int = Field(default=0, description="条款总数")
    total_findings: int = Field(default=0, description="风险发现总数")
    review_time_ms: int = Field(default=0, description="审查耗时（毫秒）")


class ParseResponse(BaseModel):
    """合同解析结果（不含风险分析）。"""

    contract_id: str = Field(..., description="合同 ID")
    filename: str = Field(..., description="文件名")
    file_type: str = Field(..., description="文件类型")
    page_count: int = Field(..., description="页数")
    clause_count: int = Field(..., description="条款数量")
    clauses: list[ClauseItem] = Field(default_factory=list, description="条款列表")
    parsing_status: str = Field(..., description="解析状态")
    errors: list[str] = Field(default_factory=list, description="错误列表")


class ContractDetail(BaseModel):
    """合同元数据和详细信息。"""

    id: str = Field(..., description="合同 ID")
    filename: str = Field(..., description="文件名")
    file_type: str = Field(..., description="文件类型")
    page_count: int = Field(..., description="页数")
    parsing_status: str = Field(..., description="解析状态")
    clause_count: int = Field(..., description="条款数量")
    overall_risk_score: Optional[float] = Field(default=None, description="总体风险评分")
    created_at: Optional[datetime] = Field(default=None, description="创建时间")
    clauses: list[ClauseItem] = Field(default_factory=list, description="条款列表")


# ---- 知识库 ----

class KnowledgeSearchResult(BaseModel):
    """单条知识搜索的结果。"""

    doc_id: str = Field(..., description="文档 ID")
    title: str = Field(..., description="文档标题")
    chunk_text: str = Field(..., description="分块文本")
    score: float = Field(..., description="相关度评分")
    category: str = Field(..., description="法律类别")
    article_id: Optional[str] = Field(default=None, description="条款 ID")


class KnowledgeSearchResponse(BaseModel):
    """知识搜索结果。"""

    query: str = Field(..., description="搜索查询")
    results: list[KnowledgeSearchResult] = Field(default_factory=list, description="搜索结果列表")
    total_count: int = Field(default=0, description="结果总数")
    search_time_ms: int = Field(default=0, description="搜索耗时（毫秒）")


# ---- 评估 ----

class EvalMetricScore(BaseModel):
    """单个 RAGAS 指标的得分。"""

    metric: str = Field(..., description="指标名称")
    score: float = Field(..., description="指标得分")
    description: str = Field(..., description="指标说明")


class EvalReport(BaseModel):
    """RAGAS 评估报告。"""

    run_id: str = Field(..., description="运行 ID")
    status: str = Field(..., description="运行状态")
    sample_count: int = Field(..., description="评估样本数")
    metrics: list[EvalMetricScore] = Field(default_factory=list, description="各项指标得分")
    per_sample_scores: Optional[list[dict]] = Field(default=None, description="每个样本的得分详情")
    created_at: Optional[datetime] = Field(default=None, description="创建时间")


# ---- 查询历史 ----

class QueryLogItem(BaseModel):
    """单条查询日志记录。"""

    id: str = Field(..., description="日志 ID")
    query_text: str = Field(..., description="查询文本")
    intent: Optional[str] = Field(default=None, description="识别出的意图")
    retrieval_path: Optional[str] = Field(default=None, description="检索路径")
    cached: bool = Field(default=False, description="是否来自缓存")
    response_time_ms: int = Field(default=0, description="响应时间（毫秒）")
    created_at: Optional[datetime] = Field(default=None, description="创建时间")
