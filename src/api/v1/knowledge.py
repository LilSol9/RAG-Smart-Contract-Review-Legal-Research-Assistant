"""知识库 API 端点。"""

import logging
import uuid

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from src.api.deps import (
    get_knowledge_ingestion,
    get_retriever,
    get_db_session,
)
from src.schemas.request import KnowledgeSearchRequest
from src.schemas.response import KnowledgeSearchResponse, KnowledgeSearchResult
from src.schemas.common import KnowledgeStats, IngestionReport

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/knowledge")


@router.post("/search", response_model=KnowledgeSearchResponse, summary="搜索知识库")
async def search_knowledge(
    body: KnowledgeSearchRequest,
    request: Request,
    retriever=Depends(get_retriever),
):
    """直接搜索法律知识库（不生成 LLM 答案）。"""
    import time
    start = time.perf_counter()

    embedding_svc = getattr(request.app.state, "embedding_service", None)
    milvus_client = getattr(request.app.state, "milvus", None)

    results = await retriever.retrieve_knowledge(
        query=body.query,
        category=body.category,
        top_k=body.top_k,
        threshold=body.threshold,
        embedding_service=embedding_svc,
        milvus_client=milvus_client,
    )

    elapsed_ms = int((time.perf_counter() - start) * 1000)

    return KnowledgeSearchResponse(
        query=body.query,
        results=[
            KnowledgeSearchResult(
                doc_id=r.get("doc_id", ""),
                title=r.get("title", ""),
                chunk_text=r.get("chunk_text", ""),
                score=r.get("score", 0.0),
                category=r.get("category", ""),
                article_id=r.get("article_id"),
            )
            for r in results
        ],
        total_count=len(results),
        search_time_ms=elapsed_ms,
    )


@router.post("/ingest", response_model=IngestionReport, summary="导入法律文档")
async def ingest_knowledge(
    files: list[UploadFile] = File(..., description="法律文档文件"),
    category: str = Form(..., description="法律类别"),
    source: str = Form("api_upload"),
    ingestion=Depends(get_knowledge_ingestion),
):
    """将法律文档导入知识库。

    文档会被分块、嵌入向量化，并同时存储在 MySQL 和 Milvus 中。
    """
    batch_id = str(uuid.uuid4())

    report = await ingestion.ingest_batch(
        files=files,
        category=category,
        source=source,
        batch_id=batch_id,
    )

    return IngestionReport(
        batch_id=batch_id,
        file_count=len(files),
        article_count=report.article_count,
        chunk_count=report.chunk_count,
        errors=report.errors,
        status="completed" if not report.errors else "partial",
    )


@router.get("/stats", response_model=KnowledgeStats, summary="知识库统计")
async def knowledge_stats(
    db=Depends(get_db_session),
):
    """获取知识库统计数据。"""
    from sqlalchemy import select, func, text
    from src.models.knowledge import KnowledgeArticle

    total_articles_q = select(func.count()).select_from(KnowledgeArticle)
    total_articles = (await db.execute(total_articles_q)).scalar() or 0

    total_chunks_q = select(func.sum(KnowledgeArticle.chunk_count))
    total_chunks = (await db.execute(total_chunks_q)).scalar() or 0

    by_category_q = (
        select(KnowledgeArticle.category, func.count())
        .group_by(KnowledgeArticle.category)
    )
    cat_result = await db.execute(by_category_q)
    by_category = {row[0]: row[1] for row in cat_result.all()}

    last_ingested_q = (
        select(func.max(KnowledgeArticle.created_at))
    )
    last_ingested = (await db.execute(last_ingested_q)).scalar()

    return KnowledgeStats(
        total_articles=total_articles,
        total_chunks=total_chunks or 0,
        by_category=by_category,
        last_ingested_at=last_ingested,
    )
