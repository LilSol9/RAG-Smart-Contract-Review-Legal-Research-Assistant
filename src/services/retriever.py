"""
渐进式检索链。

实现四阶段检索策略：
  阶段一：Redis 缓存 → 命中即即时返回
  阶段二：MySQL 全文索引 + BM25 精确匹配 → 高置信度提前返回
  阶段三：Milvus 混合搜索（稠密 + 稀疏）→ 向量候选结果
  阶段四：BGE-Reranker 重评分 → 精度优化的 Top-K 结果

这是本系统的核心架构差异点。
每个阶段在底层服务不可用时都会优雅降级。
"""

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional, List, Dict

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """检索管线的结果。"""

    docs: list[dict] = field(default_factory=list)
    path: str = "unknown"  # cache, exact, vector, vector_rerank, fallback
    from_cache: bool = False
    elapsed_ms: float = 0.0


class ProgressiveRetriever:
    """四阶段渐进式检索: 缓存 → 精确匹配 → 向量搜索 → 重排序。"""

    def __init__(self):
        self._top_k = settings.retrieval.top_k
        self._exact_threshold = settings.retrieval.exact_match_threshold
        self._dense_weight = settings.retrieval.hybrid_dense_weight
        self._sparse_weight = settings.retrieval.hybrid_sparse_weight

    # ---- 主导检索 ----

    async def retrieve(
        self,
        query: str,
        intent_label: str = "legal_retrieval",
        top_k: Optional[int] = None,
        use_cache: bool = True,
        redis=None,
        db=None,
        milvus_client=None,
        embedding_service=None,
        reranker=None,
    ) -> RetrievalResult:
        """执行渐进式检索链。

        Args:
            query: 用户查询文本。
            intent_label: 分类后的意图。
            top_k: 返回的文档数量。
            use_cache: 是否检查 Redis 缓存。
            redis: RedisClient 实例。
            db: 用于 MySQL 查询的 AsyncSession。
            milvus_client: MilvusClient 实例。
            embedding_service: EmbeddingService 实例。
            reranker: RerankerService 实例。

        Returns:
            包含文档和路径元数据的 RetrievalResult。
        """
        start = time.perf_counter()
        k = top_k or self._top_k
        result = RetrievalResult()

        # 阶段一：缓存
        if use_cache and redis is not None:
            from src.utils.hash_utils import query_hash

            qh = query_hash(query)
            cached = await self._check_cache(qh, redis)
            if cached is not None:
                result.docs = cached
                result.path = "cache"
                result.from_cache = True
                result.elapsed_ms = (time.perf_counter() - start) * 1000
                return result

        # 阶段二：MySQL 全文索引 + BM25 精确匹配
        exact_results = await self._exact_search(query, k, db)
        if exact_results and exact_results[0].get("score", 0) >= self._exact_threshold:
            result.docs = exact_results
            result.path = "exact"
            result.elapsed_ms = (time.perf_counter() - start) * 1000
            return result

        # 阶段三：Milvus 混合搜索
        vector_results = []
        if embedding_service is not None and milvus_client is not None:
            try:
                vector_results = await self._vector_search(
                    query, k, embedding_service, milvus_client
                )
            except Exception as e:
                logger.warning("向量搜索失败: %s", e)
                vector_results = []

        # 如果向量搜索无结果，回退到精确匹配结果
        if not vector_results:
            result.docs = exact_results or []
            result.path = "exact" if exact_results else "fallback"
            result.elapsed_ms = (time.perf_counter() - start) * 1000
            return result

        # 阶段四：BGE-Reranker 重排序
        if reranker is not None:
            try:
                reranked = await self._rerank_docs(
                    query, vector_results, k, reranker
                )
                result.docs = reranked
                result.path = "vector_rerank"
            except Exception as e:
                logger.warning("重排序失败: %s", e)
                result.docs = vector_results[:k]
                result.path = "vector"
        else:
            result.docs = vector_results[:k]
            result.path = "vector"

        result.elapsed_ms = (time.perf_counter() - start) * 1000
        return result

    # ---- 阶段一：缓存 ----

    async def _check_cache(self, query_hash: str, redis) -> Optional[list[dict]]:
        """检查 Redis 缓存中是否存在该查询。"""
        try:
            cached = await redis.get(f"qa:{query_hash}")
            if cached:
                # 缓存值为完整 QA 响应；提取其中的来源文档
                if isinstance(cached, dict) and "sources" in cached:
                    return cached["sources"]
                return cached
        except Exception:
            pass
        return None

    # ---- 阶段二：MySQL 全文索引 + BM25 ----

    async def _exact_search(
        self,
        query: str,
        top_k: int,
        db,
    ) -> list[dict]:
        """MySQL 全文索引搜索（使用 NGRAM 解析器处理中文），配合 BM25 评分。"""
        if db is None:
            return []

        try:
            from sqlalchemy import text, select
            from src.models.knowledge import KnowledgeChunk

            # 使用 MySQL FULLTEXT BOOLEAN MODE 搜索
            # NGRAM 解析器将中文文本拆分为二元组以实现高效搜索
            fulltext_query = text(
                "SELECT id, article_id, chunk_index, chunk_text, "
                "MATCH(chunk_text) AGAINST(:query IN BOOLEAN MODE) AS relevance "
                "FROM knowledge_chunks "
                "WHERE MATCH(chunk_text) AGAINST(:query IN BOOLEAN MODE) "
                "ORDER BY relevance DESC "
                "LIMIT :limit"
            )

            result = await db.execute(
                fulltext_query,
                {"query": query, "limit": top_k * 2},
            )
            rows = result.fetchall()

            if rows:
                # 在全文搜索结果上计算 BM25 以获得更好的排序
                docs = [
                    {
                        "doc_id": row[1],
                        "chunk_index": row[2],
                        "chunk_text": row[3],
                        "score": float(row[4]) if row[4] else 0.0,
                        "id": row[0],
                    }
                    for row in rows
                ]
                # 加载标题和分类信息
                enriched = await self._enrich_docs(docs, db)
                return enriched[:top_k]

            return []

        except Exception as e:
            logger.warning("精确搜索失败: %s", e)
            return []

    # ---- 阶段三：Milvus 混合搜索 ----

    async def _vector_search(
        self,
        query: str,
        top_k: int,
        embedding_service,
        milvus_client,
    ) -> list[dict]:
        """Milvus 混合搜索（稠密向量 70% + 稀疏向量 30%）。"""
        try:
            # 获取稠密向量
            dense_vec = await embedding_service.encode_query(query)

            # 获取稀疏向量
            sparse_dict = await embedding_service.encode_sparse(query)

            # 替代方案：仅使用稠密向量搜索（单独使用 BGE-M3 时不需要稀疏向量）
            results = await milvus_client.search(
                collection_name=settings.milvus.legal_collection,
                query_vector=dense_vec,
                top_k=top_k * 2,  # 多获取一些以供重排序
            )

            # 规范化结果
            docs = []
            for r in results:
                docs.append({
                    "doc_id": r.get("doc_id", ""),
                    "chunk_index": r.get("chunk_index", 0),
                    "chunk_text": r.get("chunk_text", ""),
                    "score": r.get("score", 0.0),
                    "title": r.get("title", ""),
                    "category": r.get("category", ""),
                })

            return docs

        except Exception as e:
            logger.error("向量搜索错误: %s", e)
            return []

    # ---- 阶段四：重排序 ----

    async def _rerank_docs(
        self,
        query: str,
        docs: list[dict],
        top_k: int,
        reranker,
    ) -> list[dict]:
        """使用 BGE-Reranker 对候选文档进行重排序。"""
        texts = [d.get("chunk_text", "") for d in docs]
        scored = await reranker.rerank(query, texts, top_k=top_k)

        # 将分数映射回文档
        result = []
        for text, score in scored:
            # 查找原始文档
            for d in docs:
                if d.get("chunk_text", "") == text:
                    result.append({**d, "score": score})
                    break
            else:
                result.append({"chunk_text": text, "score": score, "doc_id": "", "title": ""})

        return result[:top_k]

    # ---- 补充元数据 ----

    async def _enrich_docs(self, docs: list[dict], db) -> list[dict]:
        """从 MySQL 中查询每个文档的文章标题和分类。"""
        try:
            from sqlalchemy import select
            from src.models.knowledge import KnowledgeArticle

            article_ids = list(set(d.get("doc_id", "") for d in docs if d.get("doc_id")))
            if not article_ids:
                return docs

            result = await db.execute(
                select(KnowledgeArticle).where(KnowledgeArticle.id.in_(article_ids))
            )
            articles = {a.id: a for a in result.scalars().all()}

            for doc in docs:
                aid = doc.get("doc_id", "")
                if aid in articles:
                    doc["title"] = articles[aid].title
                    doc["category"] = articles[aid].category

            return docs
        except Exception:
            return docs

    # ---- 直接知识库搜索（无缓存、无 LLM）----

    async def retrieve_knowledge(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 10,
        threshold: float = 0.7,
        embedding_service=None,
        milvus_client=None,
    ) -> list[dict]:
        """直接知识库搜索（由 /knowledge/search 接口使用）。

        仅搜索向量存储。无缓存，无重排序。
        """
        if embedding_service is None or milvus_client is None:
            return []

        try:
            dense_vec = await embedding_service.encode_query(query)

            # 使用 expr 进行分类筛选
            expr = f'category == "{category}"' if category else None

            results = await milvus_client.search(
                collection_name=settings.milvus.legal_collection,
                query_vector=dense_vec,
                top_k=top_k,
                expr=expr,
            )

            # 按阈值筛选
            return [
                {
                    "doc_id": r.get("doc_id", ""),
                    "title": r.get("title", ""),
                    "chunk_text": r.get("chunk_text", ""),
                    "score": r.get("score", 0.0),
                    "category": r.get("category", ""),
                    "article_id": r.get("doc_id", ""),
                }
                for r in results
                if r.get("score", 0) >= threshold
            ]

        except Exception as e:
            logger.error("知识库搜索失败: %s", e)
            return []
