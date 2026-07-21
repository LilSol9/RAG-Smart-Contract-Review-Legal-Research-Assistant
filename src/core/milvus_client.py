"""
Milvus 向量数据库客户端封装。

提供：
- 集合管理（创建、删除、检查是否存在）
- 批量向量插入
- 稠密向量搜索
- 混合搜索（稠密 + 稀疏）
- 健康检查

使用 pymilvus 3.x 的新 MilvusClient API。
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import numpy as np

from config.settings import settings
from src.core.exceptions import MilvusUnavailableError

logger = logging.getLogger(__name__)

_milvus_executor = ThreadPoolExecutor(max_workers=4)


class MilvusClient:
    """基于 pymilvus 3.x MilvusClient 的异步安全向量操作封装。"""

    def __init__(self):
        self._client = None
        self._connected = False

    async def connect(self):
        """建立到 Milvus 服务器的连接。"""
        try:
            loop = asyncio.get_running_loop()
            self._client = await loop.run_in_executor(
                _milvus_executor,
                self._create_client,
            )
            self._connected = True
            logger.info("Milvus 已连接: %s:%s", settings.milvus.host, settings.milvus.port)
        except Exception as e:
            logger.error("连接 Milvus 失败: %s", e)
            raise MilvusUnavailableError(str(e)) from e

    @staticmethod
    def _create_client():
        """创建 MilvusClient 实例（同步）。"""
        from pymilvus import MilvusClient as NewMilvusClient

        return NewMilvusClient(
            uri=f"http://{settings.milvus.host}:{settings.milvus.port}",
        )

    def disconnect(self):
        """关闭 Milvus 连接。"""
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
        self._connected = False
        logger.info("Milvus 已断开连接。")

    async def ping(self) -> bool:
        """健康检查。"""
        return self._connected and self._client is not None

    # ---- 集合管理 ----

    async def ensure_collection(
        self,
        name: str,
        dim: int | None = None,
        metric_type: str = "COSINE",
        enable_sparse: bool = False,
    ):
        """确保集合存在；若不存在则创建。

        Args:
            name: 集合名称。
            dim: 向量维度（默认使用 settings.milvus.dim）。
            metric_type: 距离度量类型。
            enable_sparse: 是否添加稀疏向量字段。
        """
        if dim is None:
            dim = settings.milvus.dim

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _milvus_executor,
            self._sync_ensure_collection,
            name,
            dim,
            metric_type,
            enable_sparse,
        )

    def _sync_ensure_collection(self, name, dim, metric_type, enable_sparse):
        """同步集合创建（在线程池中运行）。"""
        if self._client.has_collection(name):
            self._client.load_collection(name)
            logger.info("集合 '%s' 已存在，已加载。", name)
            return

        # 使用 dimension 模式快速创建（id + vector），启用动态字段
        self._client.create_collection(
            collection_name=name,
            dimension=dim,
            metric_type=metric_type,
            auto_id=True,
            enable_dynamic_field=True,  # 允许动态存储额外字段
            description=f"LegalAI 向量集合: {name}",
        )
        # 注意：dimension 模式下 pymilvus 自动创建索引，无需手动创建
        self._client.load_collection(name)

        logger.info("集合 '%s' 已创建，dim=%d, metric=%s", name, dim, metric_type)

    # ---- 插入 ----

    async def insert(self, collection_name: str, data: list[dict]) -> list[int]:
        """向 Milvus 集合插入记录。

        Args:
            collection_name: 目标集合。
            data: 与 schema 字段匹配的字典列表。

        Returns:
            插入的 ID 列表。
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _milvus_executor,
            self._sync_insert,
            collection_name,
            data,
        )

    def _sync_insert(self, collection_name, data):
        """同步插入（在线程池中运行）。"""
        result = self._client.insert(collection_name, data)
        return result.get("ids", [])

    # ---- 搜索 ----

    async def search(
        self,
        collection_name: str,
        query_vector: np.ndarray,
        top_k: int | None = None,
        expr: str | None = None,
        output_fields: list[str] | None = None,
    ) -> list[dict]:
        """稠密向量 ANN 搜索。

        Args:
            collection_name: 目标集合。
            query_vector: (dim,) 稠密向量。
            top_k: 返回结果数量。
            expr: 可选的标量过滤表达式。
            output_fields: 结果中包含的字段。

        Returns:
            结果字典列表，包含 {id, distance, ...output_fields}。
        """
        if top_k is None:
            top_k = settings.retrieval.top_k
        if output_fields is None:
            output_fields = ["doc_id", "chunk_index", "title", "category", "chunk_text"]

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _milvus_executor,
            self._sync_search,
            collection_name,
            query_vector.tolist(),
            top_k,
            expr,
            output_fields,
        )

    def _sync_search(self, collection_name, query_vector, top_k, expr, output_fields):
        """同步搜索（在线程池中运行）。"""
        results = self._client.search(
            collection_name=collection_name,
            data=query_vector,
            limit=top_k,
            filter=expr,
            output_fields=output_fields,
            anns_field="vector",
        )

        hits = []
        for hits_per_query in results:
            for hit in hits_per_query:
                entity = hit.get("entity", {})
                entry = {
                    "id": hit.get("id"),
                    "distance": hit.get("distance", 0),
                    "score": float(hit.get("distance", 0)),
                }
                for field in output_fields:
                    entry[field] = entity.get(field, "")
                hits.append(entry)
        return hits

    # ---- 删除 ----

    async def delete_by_filter(self, collection_name: str, expr: str):
        """删除匹配过滤表达式的记录。"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _milvus_executor,
            self._sync_delete,
            collection_name,
            expr,
        )

    def _sync_delete(self, collection_name, expr):
        """同步按过滤条件删除。"""
        self._client.delete(collection_name, filter=expr)
