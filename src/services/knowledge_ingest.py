"""
知识入库管线。

处理法律文档的批量入库：
1. 读取原始文件（txt、pdf、docx）
2. 清洗文本并切分为语义块
3. 根据内容哈希去重
4. 将文章与分块存储到 MySQL
5. 生成嵌入向量并插入 Milvus
6. 预热热门文章的 Redis 缓存

支持使用信号量进行并发入库的速率限制。
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import aiofiles
from fastapi import UploadFile

from config.settings import settings
from src.utils.text_process import clean_text, split_chunks
from src.utils.hash_utils import content_hash

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """批量入库操作的结果。"""

    batch_id: str = ""
    article_count: int = 0
    chunk_count: int = 0
    errors: list[str] = field(default_factory=list)


class KnowledgeIngestionPipeline:
    """将法律文档入库到知识库的管线。"""

    def __init__(self):
        self._chunk_size = settings.risk.chunk_size
        self._chunk_overlap = settings.risk.chunk_overlap
        self._semaphore = asyncio.Semaphore(4)  # 最大并发文件处理数

    # ---- 文件读取 ----

    async def _read_file(self, file: UploadFile) -> str:
        """从上传的文件中读取文本内容。

        支持格式: .txt, .pdf, .docx
        """
        filename = (file.filename or "").lower()
        content_bytes = await file.read()

        if filename.endswith(".txt"):
            return content_bytes.decode("utf-8", errors="replace")

        elif filename.endswith(".pdf"):
            return await self._read_pdf(content_bytes)

        elif filename.endswith(".docx"):
            return await self._read_docx(content_bytes)

        else:
            # 尝试按文本解码
            try:
                return content_bytes.decode("utf-8", errors="replace")
            except Exception:
                raise ValueError(f"不支持的文件类型: {file.filename}")

    async def _read_pdf(self, content: bytes) -> str:
        """从 PDF 字节数据中提取文本。"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._read_pdf_sync, content)

    @staticmethod
    def _read_pdf_sync(content: bytes) -> str:
        """同步 PDF 文本提取。"""
        try:
            from PyPDF2 import PdfReader
            import io

            reader = PdfReader(io.BytesIO(content))
            pages = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return "\n\n".join(pages)
        except ImportError:
            logger.warning("PyPDF2 未安装，无法读取 PDF。")
            return ""
        except Exception as e:
            logger.error("PDF 提取失败: %s", e)
            return ""

    async def _read_docx(self, content: bytes) -> str:
        """从 DOCX 字节数据中提取文本。"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._read_docx_sync, content)

    @staticmethod
    def _read_docx_sync(content: bytes) -> str:
        """同步 DOCX 文本提取。"""
        try:
            from docx import Document
            import io

            doc = Document(io.BytesIO(content))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs)
        except ImportError:
            logger.warning("python-docx 未安装，无法读取 DOCX。")
            return ""
        except Exception as e:
            logger.error("DOCX 提取失败: %s", e)
            return ""

    # ---- 分块 ----

    def _chunk_document(self, text: str) -> list[dict]:
        """将清洗后的文本切分为带哈希值的语义块。"""
        cleaned = clean_text(text)
        if not cleaned:
            return []

        raw_chunks = split_chunks(
            cleaned,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )

        chunks = []
        seen_hashes = set()

        for c in raw_chunks:
            ch = content_hash(c["text"])
            if ch in seen_hashes:
                continue
            seen_hashes.add(ch)
            chunks.append({
                "text": c["text"],
                "index": c["index"],
                "hash": ch,
            })

        return chunks

    # ---- 数据库写入 ----

    async def _store_in_db(
        self,
        db,
        title: str,
        full_text: str,
        category: str,
        source: str,
        chunks: list[dict],
    ) -> tuple[str, int]:
        """将文章和分块存储到 MySQL。返回 (article_id, chunk_count)。"""
        from src.models.knowledge import KnowledgeArticle, KnowledgeChunk

        article_id = str(uuid.uuid4())

        article = KnowledgeArticle(
            id=article_id,
            title=title,
            content=full_text,
            content_hash=content_hash(full_text),
            category=category,
            source=source,
            chunk_count=len(chunks),
        )
        db.add(article)

        for chunk_data in chunks:
            chunk = KnowledgeChunk(
                id=str(uuid.uuid4()),
                article_id=article_id,
                chunk_index=chunk_data["index"],
                chunk_text=chunk_data["text"],
                chunk_hash=chunk_data["hash"],
            )
            db.add(chunk)

        await db.flush()
        return article_id, len(chunks)

    # ---- 单个文件入库 ----

    async def ingest_file(
        self,
        file: UploadFile,
        category: str,
        source: str = "api_upload",
        db=None,
        embedding_service=None,
        milvus_client=None,
    ) -> IngestionResult:
        """处理单个文件：读取 → 清洗 → 分块 → 嵌入 → 存储。

        Args:
            file: 待入库的上传文件。
            category: 法律分类（law, regulation, interpretation, template, qa）。
            source: 来源标识。
            db: 异步数据库会话。
            embedding_service: EmbeddingService 实例。
            milvus_client: MilvusClient 实例。

        Returns:
            包含文章数/分块数和错误信息的 IngestionResult。
        """
        result = IngestionResult()

        try:
            # 1. 读取并清洗文本
            raw_text = await self._read_file(file)

            title = file.filename or "未命名文件"

            # 2. 分块
            chunks = self._chunk_document(raw_text)
            if not chunks:
                result.errors.append(f"未能从 {title} 中提取有效分块")
                return result

            # 3. 存储到 MySQL
            if db is not None:
                article_id, chunk_count = await self._store_in_db(
                    db, title, raw_text, category, source, chunks
                )
                result.article_count = 1
                result.chunk_count = chunk_count

                # 4. 嵌入并存储到 Milvus
                if embedding_service is not None and milvus_client is not None:
                    try:
                        chunk_texts = [c["text"] for c in chunks]
                        embeddings = await embedding_service.encode_documents(chunk_texts)

                        # 准备 Milvus 记录
                        records = []
                        for i, (chunk_data, emb) in enumerate(zip(chunks, embeddings)):
                            records.append({
                                "doc_id": article_id,
                                "chunk_index": chunk_data["index"],
                                "vector": emb.tolist(),
                                "title": title,
                                "category": category,
                                "chunk_text": chunk_data["text"],
                            })

                        # 每批 1000 条插入
                        batch_size = 1000
                        for i in range(0, len(records), batch_size):
                            batch = records[i : i + batch_size]
                            await milvus_client.insert(
                                settings.milvus.legal_collection,
                                batch,
                            )

                        logger.info(
                            "已入库 '%s': %d 个分块 → MySQL + Milvus",
                            title, len(chunks)
                        )

                    except Exception as e:
                        logger.error("'%s' 的 Milvus 插入失败: %s", title, e)
                        result.errors.append(f"Milvus 插入错误: {e}")

        except Exception as e:
            logger.error("'%s' 入库失败: %s", file.filename, e)
            result.errors.append(str(e))

        return result

    # ---- 批量入库 ----

    async def ingest_batch(
        self,
        files: list[UploadFile],
        category: str,
        source: str = "api_upload",
        batch_id: str = "",
        db=None,
        embedding_service=None,
        milvus_client=None,
    ) -> IngestionResult:
        """使用信号量速率限制并发入库多个文件。

        Args:
            files: 上传文件列表。
            category: 所有文件的法律分类。
            source: 来源标识。
            batch_id: 用于追踪的批次标识。
            db: 数据库会话。
            embedding_service: Embedding 服务。
            milvus_client: Milvus 客户端。

        Returns:
            聚合后的 IngestionResult。
        """
        aggregated = IngestionResult(batch_id=batch_id)

        async def process_one(file: UploadFile) -> IngestionResult:
            async with self._semaphore:
                return await self.ingest_file(
                    file=file,
                    category=category,
                    source=source,
                    db=db,
                    embedding_service=embedding_service,
                    milvus_client=milvus_client,
                )

        tasks = [process_one(f) for f in files]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in results:
            if isinstance(r, Exception):
                aggregated.errors.append(str(r))
            elif isinstance(r, IngestionResult):
                aggregated.article_count += r.article_count
                aggregated.chunk_count += r.chunk_count
                aggregated.errors.extend(r.errors)

        logger.info(
            "批次 '%s' 完成: %d 篇文章, %d 个分块, %d 个错误",
            batch_id,
            aggregated.article_count,
            aggregated.chunk_count,
            len(aggregated.errors),
        )

        return aggregated
