"""
BGE-Reranker 服务。

使用 BAAI/bge-reranker-v2-m3 对检索候选结果进行重新打分，
以提高检索精度。所有计算在线程池中运行。
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from config.settings import settings

logger = logging.getLogger(__name__)

_reranker_executor = ThreadPoolExecutor(max_workers=2)


class RerankerService:
    """交叉编码器重排序器，用于提高检索精度。"""

    def __init__(self):
        self._model = None
        self._model_name = settings.reranker.model_name
        self._device = settings.reranker.device
        self._use_fp16 = settings.reranker.use_fp16
        self._initialized = False

    async def initialize(self):
        """加载 BGE-Reranker 模型。启动时调用一次。"""
        if self._initialized:
            return

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_reranker_executor, self._load_model)
        self._initialized = True
        logger.info("RerankerService 已初始化: 模型=%s", self._model_name)

    def _load_model(self):
        """同步加载模型。"""
        try:
            from FlagEmbedding import FlagReranker

            self._model = FlagReranker(
                self._model_name,
                use_fp16=self._use_fp16,
                device=self._device,
            )
            logger.info("BGE-Reranker 已加载到 %s", self._device)
        except ImportError:
            logger.warning("FlagEmbedding 未安装; 重排序器不可用。")
            self._model = None
        except Exception as e:
            logger.error("加载重排序器失败: %s", e)
            self._model = None

    # ---- 重排序 ----

    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
    ) -> List[tuple[str, float]]:
        """根据与查询的相关性对文档进行重排序。

        Args:
            query: 用户查询。
            documents: 待评分的文档文本列表。
            top_k: 返回前 K 个结果的数量（默认: 全部返回）。

        Returns:
            (文档文本, 相关性分数) 元组列表，按分数降序排列。
        """
        if not documents:
            return []

        if not self._initialized:
            await self.initialize()

        if self._model is None:
            # 回退方案: 按原样返回文档，使用统一的默认分数
            logger.warning("重排序器不可用，返回未评分的文档。")
            return [(doc, 0.5) for doc in documents[:top_k]]

        loop = asyncio.get_running_loop()
        scored = await loop.run_in_executor(
            _reranker_executor,
            self._rerank_sync,
            query,
            documents,
        )

        # 按分数降序排列
        scored.sort(key=lambda x: x[1], reverse=True)

        if top_k:
            scored = scored[:top_k]

        return scored

    def _rerank_sync(
        self,
        query: str,
        documents: List[str],
    ) -> List[tuple[str, float]]:
        """同步重排序计算。"""
        try:
            # 构建 (查询, 文档) 对
            pairs = [[query, doc] for doc in documents]

            # 计算分数
            scores = self._model.compute_score(
                pairs,
                normalize=True,
            )

            # 处理单分数与列表的差异
            if not isinstance(scores, list):
                scores = [scores]

            # 将文档与分数配对
            return [(doc, float(score)) for doc, score in zip(documents, scores)]

        except Exception as e:
            logger.error("重排序计算失败: %s", e)
            # 回退方案: 返回零分结果
            return [(doc, 0.0) for doc in documents]

    # ---- 健康检查 ----

    async def ping(self) -> bool:
        """健康检查: 验证重排序器已加载且可正常运行。"""
        if not self._initialized or self._model is None:
            return False
        try:
            results = await self.rerank("test query", ["test document"], top_k=1)
            return len(results) == 1
        except Exception:
            return False
