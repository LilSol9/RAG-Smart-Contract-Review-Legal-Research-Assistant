"""法律问答 API 端点。"""

import logging
import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import (
    get_qa_service,
    get_db_session,
    get_redis,
    get_milvus,
    get_llm,
    get_embedding_service,
    get_reranker,
    get_intent_recognizer,
    get_retriever,
)
from src.schemas.request import QAAskRequest
from src.schemas.response import QAAnswerResponse, QueryLogItem
from src.schemas.common import PaginatedResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/qa")


@router.post("/ask", response_model=QAAnswerResponse, summary="法律问答")
async def ask_question(
    body: QAAskRequest,
    request: Request,
    qa_service=Depends(get_qa_service),
    db: AsyncSession = Depends(get_db_session),
):
    """提出法律问题，获取带有引用来源的 AI 生成答案。"""
    session_id = body.session_id or str(uuid.uuid4())

    # 从应用状态中收集依赖项
    redis_client = request.app.state.redis if hasattr(request.app.state, "redis") else None
    milvus_client = request.app.state.milvus if hasattr(request.app.state, "milvus") else None
    llm_client = request.app.state.llm if hasattr(request.app.state, "llm") else None
    embedding_svc = request.app.state.embedding_service if hasattr(request.app.state, "embedding_service") else None
    reranker_svc = request.app.state.reranker if hasattr(request.app.state, "reranker") else None
    intent_svc = request.app.state.intent_recognizer if hasattr(request.app.state, "intent_recognizer") else None
    retriever_svc = request.app.state.retriever if hasattr(request.app.state, "retriever") else None

    result = await qa_service.ask(
        question=body.question,
        session_id=session_id,
        top_k=body.top_k,
        use_cache=body.use_cache,
        include_sources=body.include_sources,
        intent_recognizer=intent_svc,
        retriever=retriever_svc,
        llm_client=llm_client,
        redis=redis_client,
        db=db,
        milvus_client=milvus_client,
        embedding_service=embedding_svc,
        reranker=reranker_svc,
    )

    # 设置缓存状态头
    request.state.cache_status = "HIT" if result.get("cached") else "MISS"

    return QAAnswerResponse(
        answer=result["answer"],
        intent=result["intent"],
        retrieval_path=result["retrieval_path"],
        sources=result.get("sources", []),
        confidence=result.get("confidence", 0.0),
        response_time_ms=result.get("response_time_ms", 0),
        cached=result.get("cached", False),
        session_id=session_id,
    )


@router.post("/stream", summary="流式问答")
async def stream_question(
    body: QAAskRequest,
    request: Request,
    qa_service=Depends(get_qa_service),
):
    """通过服务器发送事件（SSE）流式返回法律问答答案。"""

    redis_client = getattr(request.app.state, "redis", None)
    milvus_client = getattr(request.app.state, "milvus", None)
    llm_client = getattr(request.app.state, "llm", None)
    embedding_svc = getattr(request.app.state, "embedding_service", None)
    intent_svc = getattr(request.app.state, "intent_recognizer", None)
    retriever_svc = getattr(request.app.state, "retriever", None)
    reranker_svc = getattr(request.app.state, "reranker", None)

    async def event_generator():
        session_id = body.session_id or str(uuid.uuid4())
        try:
            async for chunk in qa_service.stream(
                question=body.question,
                session_id=session_id,
                top_k=body.top_k,
                use_cache=body.use_cache,
                intent_recognizer=intent_svc,
                retriever=retriever_svc,
                llm_client=llm_client,
                redis=redis_client,
                milvus_client=milvus_client,
                embedding_service=embedding_svc,
                reranker=reranker_svc,
            ):
                yield f"data: {chunk}\n\n"
        except Exception as e:
            yield f"data: [错误] {str(e)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history", response_model=PaginatedResponse[QueryLogItem], summary="查询历史")
async def get_query_history(
    session_id: str,
    page: int = 1,
    page_size: int = 20,
    db: AsyncSession = Depends(get_db_session),
):
    """获取某个会话的分页查询历史。"""
    from sqlalchemy import select, func, desc
    from src.models.query import QueryLog

    # 计数
    count_q = select(func.count()).where(QueryLog.session_id == session_id)
    total = (await db.execute(count_q)).scalar() or 0

    # 获取数据
    offset = (page - 1) * page_size
    q = (
        select(QueryLog)
        .where(QueryLog.session_id == session_id)
        .order_by(desc(QueryLog.created_at))
        .offset(offset)
        .limit(page_size)
    )
    result = await db.execute(q)
    logs = result.scalars().all()

    return PaginatedResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[
            QueryLogItem(
                id=log.id,
                query_text=log.query_text,
                intent=log.intent,
                retrieval_path=log.retrieval_path,
                cached=bool(log.cached),
                response_time_ms=log.response_time_ms or 0,
                created_at=log.created_at,
            )
            for log in logs
        ],
    )
