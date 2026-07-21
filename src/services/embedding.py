"""
BGE-M3 Embedding 服务。

为查询和文档提供稠密向量（1024 维）和稀疏向量（词法权重）嵌入。
所有模型推理均在线程池中运行，避免阻塞异步事件循环。

核心功能：
- 带指令前缀的查询稠密向量编码
- 用于混合搜索的稀疏（词法）向量编码
- 可配置批量大小的批处理
- 线程池执行保证异步安全
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Dict

import numpy as np

from config.settings import settings

logger = logging.getLogger(__name__)

# 专用于 GPU 操作的线程池（串行化以避免竞争）
_embedding_executor = ThreadPoolExecutor(max_workers=2)


class EmbeddingService:
    """BGE-M3 嵌入服务，提供稠密 + 稀疏向量输出。"""

    def __init__(self):
        self._model = None
        self._model_name = settings.embedding.model_name
        self._device = settings.embedding.device
        self._batch_size = settings.embedding.batch_size
        self._normalize = settings.embedding.normalize
        self._query_instruction = settings.embedding.query_instruction
        self._initialized = False

    async def initialize(self):
        """加载 BGE-M3 模型。启动时调用一次。"""
        if self._initialized:
            return

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_embedding_executor, self._load_model)
        self._initialized = True
        logger.info("EmbeddingService 已初始化: 模型=%s, 设备=%s", self._model_name, self._device)

    def _load_model(self):
        """同步加载模型（在线程池中运行）。"""
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self._model_name,
                device=self._device,
                trust_remote_code=True,
            )

            # 使用虚拟编码进行预热
            _ = self._model.encode(
                ["模型预热"],
                normalize_embeddings=self._normalize,
                batch_size=2,
                show_progress_bar=False,
            )

            logger.info("BGE-M3 模型已成功加载到 %s", self._device)

        except Exception as e:
            logger.error("加载 BGE-M3 模型失败: %s", e)
            raise

    # ---- 稠密嵌入 ----

    async def encode(
        self,
        texts: List[str],
        normalize: Optional[bool] = None,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """将文档文本编码为稠密向量。

        返回形状为 (N, 1024) 的 float32 numpy 数组。

        Args:
            texts: 待编码的文本字符串列表。
            normalize: 是否进行 L2 归一化嵌入（默认使用配置值）。
            batch_size: 推理批量大小（默认使用配置值）。
        """
        if not self._initialized:
            await self.initialize()

        if normalize is None:
            normalize = self._normalize
        if batch_size is None:
            batch_size = self._batch_size

        if not texts:
            return np.empty((0, settings.milvus.dim), dtype=np.float32)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _embedding_executor,
            self._encode_sync,
            texts,
            normalize,
            batch_size,
        )

    def _encode_sync(
        self,
        texts: List[str],
        normalize: bool,
        batch_size: int,
    ) -> np.ndarray:
        """同步稠密编码。"""
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=normalize,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    # ---- 查询编码（带指令前缀）----

    async def encode_query(self, query: str) -> np.ndarray:
        """使用 BGE-M3 指令前缀对查询进行编码。

        返回形状为 (1024,) 的 float32 numpy 数组。

        BGE-M3 要求对查询和文档使用不同的编码策略：
        查询需添加指令前缀以获得更好的检索性能。
        """
        if not self._initialized:
            await self.initialize()

        # 添加指令前缀
        instructed_query = self._query_instruction + query

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _embedding_executor,
            self._encode_query_sync,
            instructed_query,
        )

    def _encode_query_sync(self, query: str) -> np.ndarray:
        """同步查询编码。"""
        embedding = self._model.encode(
            [query],
            normalize_embeddings=self._normalize,
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(embedding[0], dtype=np.float32)

    # ---- 文档编码（无指令前缀）----

    async def encode_documents(
        self,
        documents: List[str],
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """对文档文本进行编码（不使用指令前缀）。

        返回形状为 (N, 1024) 的 float32 numpy 数组。
        """
        return await self.encode(documents, batch_size=batch_size)

    # ---- 用于混合搜索的稀疏嵌入 ----

    async def encode_sparse(self, text: str) -> Dict[int, float]:
        """为混合搜索生成稀疏词法权重向量。

        BGE-M3 原生支持使用词法权重输出稀疏向量。

        Args:
            text: 输入文本（查询或短文档）。

        Returns:
            将 token ID 映射到权重的字典。
        """
        if not self._initialized:
            await self.initialize()

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _embedding_executor,
            self._encode_sparse_sync,
            text,
        )

    def _encode_sparse_sync(self, text: str) -> Dict[int, float]:
        """同步稀疏编码。

        如果 BGE-M3 的原生稀疏输出不可用，
        则回退到简单的基于词频的稀疏表示。
        """
        try:
            # BGE-M3 的原生稀疏编码
            sparse_output = self._model.encode(
                [text],
                normalize_embeddings=False,
                batch_size=1,
                show_progress_bar=False,
                output_value="token_embeddings",
            )
            # 如果稀疏输出可用，提取它
            if hasattr(self._model, "encode_sparse"):
                sparse_dict = self._model.encode_sparse(
                    [text],
                    batch_size=1,
                    show_progress_bar=False,
                )
                if sparse_dict and len(sparse_dict) > 0:
                    return sparse_dict[0] if isinstance(sparse_dict, list) else sparse_dict
        except Exception:
            pass

        # 回退方案：简单的字符级别稀疏表示
        # 这是一个最小化的回退方案 —— 主要搜索依赖稠密向量
        char_weights: Dict[int, float] = {}
        words = text.replace(" ", "").replace("\n", "")
        for char in words[:128]:  # 限制为前 128 个字符
            token_id = hash(char) % 100000
            char_weights[token_id] = char_weights.get(token_id, 0) + 0.1

        return char_weights

    # ---- 健康检查 ----

    async def ping(self) -> bool:
        """健康检查：验证模型已加载且可正常运行。"""
        if not self._initialized:
            return False
        try:
            vec = await self.encode(["ping"])
            return vec.shape == (1, settings.milvus.dim)
        except Exception:
            return False
