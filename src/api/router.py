"""Aggregate all v1 API routers."""

from fastapi import APIRouter

from src.api.v1.health import router as health_router
from src.api.v1.contract import router as contract_router
from src.api.v1.qa import router as qa_router
from src.api.v1.knowledge import router as knowledge_router
from src.api.v1.eval import router as eval_router

api_router = APIRouter()

api_router.include_router(health_router, tags=["系统健康"])
api_router.include_router(contract_router, tags=["合同审查"])
api_router.include_router(qa_router, tags=["法律问答"])
api_router.include_router(knowledge_router, tags=["知识库管理"])
api_router.include_router(eval_router, tags=["质量评估"])
