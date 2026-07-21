"""合同审查 API 端点。支持同步和异步两种模式。"""

import asyncio
import io
import logging
import os
import time
import uuid
from typing import Optional, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_contract_parser, get_risk_engine, get_db_session
from src.schemas.common import PaginatedResponse
from src.schemas.response import (
    ContractReviewResponse,
    ParseResponse,
    ContractDetail,
    RiskFindingItem,
    ClauseItem,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/contract")

# 存储异步任务引用 {task_id: asyncio.Task}
_async_tasks: dict[str, asyncio.Task] = {}


@router.post("/review", summary="上传合同并审查")
async def review_contract(
    file: UploadFile = File(..., description="合同文件（支持 PDF、DOCX、JPG、PNG）"),
    request: Request = None,
    parser=Depends(get_contract_parser),
    risk_engine=Depends(get_risk_engine),
    db: AsyncSession = Depends(get_db_session),
):
    """上传合同进行异步审查。立即返回任务 ID，前端轮询获取结果。"""
    start = time.perf_counter()

    # 保存文件到临时目录
    temp_dir = "data/contracts"
    os.makedirs(temp_dir, exist_ok=True)
    content = await file.read()

    loop = asyncio.get_running_loop()
    file_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{file.filename or 'contract'}")
    await loop.run_in_executor(None, lambda: open(file_path, "wb").write(content))

    # 重新构造一个可读的文件对象用于解析
    from io import BytesIO
    from fastapi import UploadFile as _UF
    fake_file = _UF(
        filename=file.filename,
        file=io.BytesIO(content),
    )
    parse_result = await parser.parse(fake_file)

    # 持久化合同到数据库
    from src.models.contract import Contract as ContractModel, ContractClause
    contract = ContractModel(
        id=parse_result.contract_id,
        filename=file.filename or "未知文件",
        file_path=file_path,
        file_type=parse_result.file_type,
        page_count=parse_result.page_count,
        parsing_status=parse_result.parsing_status,
        clause_count=len(parse_result.clauses),
    )
    db.add(contract)
    for clause in parse_result.clauses:
        db.add(ContractClause(
            id=clause.id,
            contract_id=parse_result.contract_id,
            clause_type=clause.clause_type,
            section_number=clause.section_number,
            title=clause.title,
            clause_text=clause.clause_text,
            position_start=clause.position_start,
            position_end=clause.position_end,
        ))
    await db.flush()

    # 创建审查任务记录
    from src.models.review import ReviewTask

    task = ReviewTask(
        id=str(uuid.uuid4()),
        contract_id=parse_result.contract_id,
        status="queued",
    )
    db.add(task)
    await db.commit()

    elapsed_ms = int((time.perf_counter() - start) * 1000)

    # 如果文件很小（< 100KB），直接同步返回结果
    if len(content) < 100 * 1024:
        review_result = await risk_engine.evaluate_contract(
            contract_id=parse_result.contract_id,
            clauses=parse_result.clauses,
        )
        task.status = "completed"
        task.completion_time_ms = int((time.perf_counter() - start) * 1000)
        await db.commit()

        # 持久化风险发现
        await _save_findings(db, task.id, review_result.findings)

        return ContractReviewResponse(
            contract_id=parse_result.contract_id,
            status="completed",
            overall_risk_score=review_result.overall_risk_score,
            risk_summary=review_result.risk_summary,
            findings=[_to_finding_item(f) for f in review_result.findings],
            clauses=[_to_clause_item(c) for c in parse_result.clauses],
            total_clauses=len(parse_result.clauses),
            total_findings=len(review_result.findings),
            review_time_ms=elapsed_ms,
        )

    # 大文件：返回 202，后台异步处理
    _start_background_review(
        task_id=task.id,
        contract_id=parse_result.contract_id,
        clauses=parse_result.clauses,
        risk_engine=risk_engine,
    )

    return {
        "task_id": task.id,
        "contract_id": parse_result.contract_id,
        "status": "queued",
        "message": f"合同已接收（{len(parse_result.clauses)} 个条款），正在后台审查中...",
        "clause_count": len(parse_result.clauses),
    }


@router.get("/review/{task_id}", summary="查询审查任务状态")
async def get_review_status(
    task_id: str,
    db: AsyncSession = Depends(get_db_session),
):
    """查询异步审查任务的状态和结果。"""
    from sqlalchemy import select
    from src.models.review import ReviewTask, RiskFinding
    from src.models.contract import ContractClause

    result = await db.execute(select(ReviewTask).where(ReviewTask.id == task_id))
    task = result.scalar_one_or_none()

    if task is None:
        from src.core.exceptions import NotFoundError
        raise NotFoundError(f"审查任务 {task_id} 未找到。")

    response = {
        "task_id": task.id,
        "contract_id": task.contract_id,
        "status": str(task.status),
        "completion_time_ms": task.completion_time_ms,
        "error": task.error_message,
    }

    # 如果已完成，返回结果
    if task.status == "completed":
        findings_q = await db.execute(
            select(RiskFinding).where(RiskFinding.review_id == task.id)
        )
        findings = findings_q.scalars().all()

        clauses_q = await db.execute(
            select(ContractClause)
            .where(ContractClause.contract_id == task.contract_id)
            .order_by(ContractClause.position_start)
        )
        clauses = clauses_q.scalars().all()

        # 计算整体风险分
        if findings:
            severity_weights = {"critical": 1.0, "high": 0.75, "medium": 0.5, "low": 0.25}
            weighted = sum(
                float(f.risk_score) * severity_weights.get(str(f.risk_level), 0.5)
                for f in findings
            )
            total_w = sum(severity_weights.get(str(f.risk_level), 0.5) for f in findings)
            overall = weighted / total_w if total_w > 0 else 0
        else:
            overall = 0

        response["overall_risk_score"] = round(overall, 2)
        response["findings"] = [_to_finding_item(f) for f in findings]
        response["clauses"] = [_to_clause_item(c) for c in clauses]
        response["total_clauses"] = len(clauses)
        response["total_findings"] = len(findings)

    return response


@router.post("/parse", response_model=ParseResponse, summary="解析合同条款")
async def parse_contract(
    file: UploadFile = File(..., description="要解析的合同文件"),
    parser=Depends(get_contract_parser),
):
    """将合同解析为结构化条款，不执行风险分析。"""
    result = await parser.parse(file)
    return ParseResponse(
        contract_id=result.contract_id,
        filename=file.filename or "未知文件",
        file_type=result.file_type,
        page_count=result.page_count,
        clause_count=len(result.clauses),
        clauses=[_to_clause_item(c) for c in result.clauses],
        parsing_status=result.parsing_status,
        errors=result.errors,
    )


@router.get("/{contract_id}", response_model=ContractDetail, summary="获取合同详情")
async def get_contract(contract_id: str, db=Depends(get_db_session)):
    """根据 ID 获取合同元数据和条款。"""
    from sqlalchemy import select
    from src.models.contract import Contract, ContractClause

    result = await db.execute(select(Contract).where(Contract.id == contract_id))
    contract = result.scalar_one_or_none()
    if contract is None:
        from src.core.exceptions import NotFoundError
        raise NotFoundError(f"合同 {contract_id} 未找到。")

    clauses_result = await db.execute(
        select(ContractClause)
        .where(ContractClause.contract_id == contract_id)
        .order_by(ContractClause.position_start)
    )
    clauses = clauses_result.scalars().all()

    return ContractDetail(
        id=contract.id,
        filename=contract.filename,
        file_type=str(contract.file_type),
        page_count=contract.page_count or 0,
        parsing_status=str(contract.parsing_status),
        clause_count=contract.clause_count or 0,
        overall_risk_score=float(contract.overall_risk_score) if contract.overall_risk_score else None,
        created_at=contract.created_at,
        clauses=[_to_clause_item(c) for c in clauses],
    )


@router.get("/{contract_id}/risks", response_model=list[RiskFindingItem], summary="获取合同风险")
async def get_contract_risks(
    contract_id: str,
    level: Optional[str] = Query(None, description="按风险等级筛选"),
    category: Optional[str] = Query(None, description="按风险类别筛选"),
    db=Depends(get_db_session),
):
    """获取合同的所有风险发现，支持按等级和类别筛选。"""
    from sqlalchemy import select
    from src.models.review import RiskFinding, ReviewTask

    query = (
        select(RiskFinding)
        .join(ReviewTask, RiskFinding.review_id == ReviewTask.id)
        .where(ReviewTask.contract_id == contract_id)
    )
    if level:
        query = query.where(RiskFinding.risk_level == level)
    if category:
        query = query.where(RiskFinding.risk_category == category)

    result = await db.execute(query)
    return [_to_finding_item(f) for f in result.scalars().all()]


@router.get("/{contract_id}/clauses", response_model=PaginatedResponse[ClauseItem], summary="获取合同条款")
async def get_contract_clauses(
    contract_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db=Depends(get_db_session),
):
    """获取合同的分页条款列表。"""
    from sqlalchemy import select, func
    from src.models.contract import ContractClause

    count_q = select(func.count()).where(ContractClause.contract_id == contract_id)
    total = (await db.execute(count_q)).scalar() or 0

    offset = (page - 1) * page_size
    q = (
        select(ContractClause)
        .where(ContractClause.contract_id == contract_id)
        .order_by(ContractClause.position_start)
        .offset(offset)
        .limit(page_size)
    )
    result = await db.execute(q)
    clauses = result.scalars().all()

    return PaginatedResponse(
        total=total, page=page, page_size=page_size,
        items=[_to_clause_item(c) for c in clauses],
    )


# ---- 后台任务 ----

def _start_background_review(
    task_id: str,
    contract_id: str,
    clauses: list,
    risk_engine,
):
    """在后台启动异步合同审查任务。"""

    async def _run():
        from src.core.database import async_session_factory
        from src.models.review import ReviewTask, RiskFinding
        from sqlalchemy import select

        start = time.perf_counter()

        async with async_session_factory() as db:
            try:
                # 更新状态为运行中
                result = await db.execute(select(ReviewTask).where(ReviewTask.id == task_id))
                task = result.scalar_one_or_none()
                if task:
                    task.status = "running"
                    await db.commit()

                # 执行风险分析
                review_result = await risk_engine.evaluate_contract(
                    contract_id=contract_id,
                    clauses=clauses,
                )

                # 保存风险发现
                await _save_findings(db, task_id, review_result.findings)

                # 更新任务状态
                result = await db.execute(select(ReviewTask).where(ReviewTask.id == task_id))
                task = result.scalar_one_or_none()
                if task:
                    task.status = "completed"
                    task.completion_time_ms = int((time.perf_counter() - start) * 1000)
                    await db.commit()

                logger.info("异步审查完成: task=%s, findings=%d, time=%dms",
                            task_id, len(review_result.findings),
                            int((time.perf_counter() - start) * 1000))

            except Exception as e:
                logger.exception("异步审查失败: task=%s, error=%s", task_id, e)
                async with async_session_factory() as db2:
                    result = await db2.execute(select(ReviewTask).where(ReviewTask.id == task_id))
                    task = result.scalar_one_or_none()
                    if task:
                        task.status = "failed"
                        task.error_message = str(e)
                        await db2.commit()

    # 使用 asyncio.create_task 启动后台任务
    loop = asyncio.get_event_loop()
    bg_task = loop.create_task(_run())
    _async_tasks[task_id] = bg_task


async def _save_findings(db, review_id: str, findings: list):
    """将风险发现持久化到数据库。"""
    from src.models.review import RiskFinding

    for f in findings:
        db.add(RiskFinding(
            id=f.id,
            review_id=review_id,
            clause_id=f.clause_id,
            risk_category=f.risk_category,
            risk_level=f.risk_level,
            rule_id=f.rule_id,
            hit_reason=f.hit_reason,
            risk_score=f.risk_score,
            suggestion=f.suggestion,
            reference_article_ids=f.reference_laws,
        ))
    await db.commit()


def _to_finding_item(f) -> RiskFindingItem:
    """将 ORM 对象或 dataclass 转换为 Pydantic schema。"""
    return RiskFindingItem(
        id=f.id if hasattr(f, 'id') else getattr(f, 'id', ''),
        risk_category=str(f.risk_category) if hasattr(f, 'risk_category') else f.get('risk_category', ''),
        risk_level=f.risk_level if hasattr(f, 'risk_level') else f.get('risk_level', 'low'),
        rule_id=f.rule_id if hasattr(f, 'rule_id') else f.get('rule_id', ''),
        hit_reason=f.hit_reason if hasattr(f, 'hit_reason') else f.get('hit_reason', ''),
        risk_score=float(f.risk_score) if hasattr(f, 'risk_score') else float(f.get('risk_score', 0)),
        suggestion=f.suggestion if hasattr(f, 'suggestion') else f.get('suggestion', ''),
        reference_laws=f.reference_article_ids if hasattr(f, 'reference_article_ids')
        else f.reference_laws if hasattr(f, 'reference_laws')
        else [],
        clause_id=f.clause_id if hasattr(f, 'clause_id') else f.get('clause_id', ''),
    )


def _to_clause_item(c) -> ClauseItem:
    """将 ORM 对象或 dataclass 转换为 Pydantic schema。"""
    return ClauseItem(
        id=c.id if hasattr(c, 'id') else c.get('id', ''),
        clause_type=c.clause_type if hasattr(c, 'clause_type') else c.get('clause_type'),
        section_number=c.section_number if hasattr(c, 'section_number') else c.get('section_number'),
        title=c.title if hasattr(c, 'title') else c.get('title'),
        clause_text=c.clause_text if hasattr(c, 'clause_text') else c.get('clause_text', ''),
        position_start=c.position_start if hasattr(c, 'position_start') else c.get('position_start'),
        position_end=c.position_end if hasattr(c, 'position_end') else c.get('position_end'),
    )
