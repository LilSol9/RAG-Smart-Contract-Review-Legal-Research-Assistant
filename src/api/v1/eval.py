"""评估 API 端点。"""

import logging
import uuid

from fastapi import APIRouter, Depends

from src.api.deps import get_evaluator
from src.schemas.request import EvalRunRequest
from src.schemas.response import EvalReport

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/eval")


@router.post("/run", response_model=EvalReport, summary="运行评估")
async def run_evaluation(
    body: EvalRunRequest,
    evaluator=Depends(get_evaluator),
):
    """触发一次 RAGAS 评估运行。

    计算忠实度、答案相关度、上下文精确度、
    上下文召回率和/或答案正确性指标。

    返回包含各项指标得分的评估报告。
    """
    run_id = str(uuid.uuid4())

    report = await evaluator.run_evaluation(
        run_id=run_id,
        test_set_id=body.test_set_id,
        metrics=body.metrics,
        sample_limit=body.sample_limit,
    )

    return EvalReport(
        run_id=run_id,
        status="completed",
        sample_count=report.sample_count,
        metrics=report.metrics,
        per_sample_scores=report.per_sample_scores,
    )


@router.get("/results/{run_id}", response_model=EvalReport, summary="获取评估结果")
async def get_eval_results(
    run_id: str,
    evaluator=Depends(get_evaluator),
):
    """获取之前某次评估运行的结果。"""
    report = await evaluator.get_results(run_id)

    if report is None:
        from src.core.exceptions import NotFoundError
        raise NotFoundError(f"评估运行 {run_id} 未找到。")

    return EvalReport(
        run_id=run_id,
        status=report.status,
        sample_count=report.sample_count,
        metrics=report.metrics,
        per_sample_scores=report.per_sample_scores,
        created_at=report.created_at,
    )
