"""
合同解析服务。

解析上传合同文件的端到端管线：
1. 文件类型检测
2. 扫描件 OCR（PaddleOCR）或直接文本提取
3. 文本清洗与规范化
4. 章节切分与条款提取
5. 可选的条款类型分类
6. 持久化到 MySQL（合同 + 条款）

支持格式：PDF、DOCX、JPG、PNG、TXT
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from fastapi import UploadFile

from src.utils.text_process import (
    clean_text,
    split_sections,
    extract_clauses,
    detect_clause_type,
)

logger = logging.getLogger(__name__)


@dataclass
class ParsedClause:
    """单条合同条款的解析结果。"""
    id: str
    clause_type: Optional[str]
    section_number: Optional[str]
    title: Optional[str]
    clause_text: str
    position_start: Optional[int]
    position_end: Optional[int]


@dataclass
class ParseResult:
    """完整合同的解析结果。"""
    contract_id: str
    file_type: str
    page_count: int
    clauses: list[ParsedClause]
    parsing_status: str
    errors: list[str] = field(default_factory=list)


class ContractParser:
    """将合同文件解析为结构化条款。"""

    def __init__(self):
        self._ocr = None
        self._temp_dir = Path(settings_temp_dir())

    # ---- 主解析入口 ----

    async def parse(self, file: UploadFile) -> ParseResult:
        """将上传的合同文件解析为结构化条款。

        Args:
            file: FastAPI 的 UploadFile 对象。

        Returns:
            包含 contract_id、条款列表和状态的 ParseResult。
        """
        contract_id = str(uuid.uuid4())
        errors = []

        # 1. 检测文件类型
        filename = (file.filename or "").lower()
        if filename.endswith((".pdf",)):
            file_type = "pdf"
        elif filename.endswith((".docx", ".doc")):
            file_type = "docx"
        elif filename.endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif")):
            file_type = "jpg"
        elif filename.endswith((".txt",)):
            file_type = "txt"
        else:
            file_type = "pdf"  # 默认尝试 PDF

        # 2. 提取文本
        raw_text = ""
        page_count = 0

        try:
            if file_type in ("jpg", "png"):
                raw_text, page_count = await self._ocr_image(file)
            elif file_type == "pdf":
                raw_text, page_count = await self._extract_pdf(file)
            elif file_type == "docx":
                raw_text = await self._extract_docx(file)
            elif file_type == "txt":
                raw_text = await self._extract_txt(file)
            else:
                errors.append(f"不支持的文件类型: {file_type}")
        except Exception as e:
            errors.append(f"文本提取错误: {e}")
            logger.exception("无法从 %s 中提取文本", file.filename)

        if not raw_text.strip():
            errors.append("无法从文档中提取任何文本。")
            return ParseResult(
                contract_id=contract_id,
                file_type=file_type,
                page_count=page_count,
                clauses=[],
                parsing_status="failed",
                errors=errors,
            )

        # 3. 清洗文本
        cleaned = clean_text(raw_text)

        # 4. 切分为章节
        sections = split_sections(cleaned)

        # 5. 从各章节提取条款
        clauses = []
        for section in sections:
            section_clauses = extract_clauses(section["content"])

            for c in section_clauses:
                clause_type = detect_clause_type(c["text"])
                clauses.append(ParsedClause(
                    id=str(uuid.uuid4()),
                    clause_type=clause_type,
                    section_number=section.get("heading", ""),
                    title=c.get("clause_type", section.get("heading", "")),
                    clause_text=c["text"],
                    position_start=c.get("position_start"),
                    position_end=c.get("position_end"),
                ))

        logger.info(
            "已解析 '%s': 类型=%s, 页数=%d, 条款数=%d",
            file.filename, file_type, page_count, len(clauses)
        )

        return ParseResult(
            contract_id=contract_id,
            file_type=file_type,
            page_count=page_count,
            clauses=clauses,
            parsing_status="parsed",
            errors=errors,
        )

    # ---- 文本提取方法 ----

    async def _extract_txt(self, file: UploadFile) -> str:
        """从纯文本文件中提取文本。"""
        content = await file.read()
        return content.decode("utf-8", errors="replace")

    async def _extract_docx(self, file: UploadFile) -> str:
        """从 DOCX 文件中提取文本。"""
        content = await file.read()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._extract_docx_sync, content)

    @staticmethod
    def _extract_docx_sync(content: bytes) -> str:
        try:
            from docx import Document
            import io

            doc = Document(io.BytesIO(content))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            logger.warning("python-docx 未安装。")
            return ""
        except Exception as e:
            logger.error("DOCX 提取错误: %s", e)
            return ""

    async def _extract_pdf(self, file: UploadFile) -> tuple[str, int]:
        """从 PDF 文件中提取文本。优先尝试 PyPDF2，失败时回退到 OCR。"""
        content = await file.read()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._extract_pdf_sync, content)

    @staticmethod
    def _extract_pdf_sync(content: bytes) -> tuple[str, int]:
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
            text = "\n\n".join(pages)
            page_count = len(reader.pages)

            # 如果提取到的文本量很少，则可能为扫描件 PDF
            if len(text.strip()) < 50 and page_count > 0:
                logger.info("PDF 似乎为扫描件，回退到 OCR")
                return ContractParser._ocr_pdf_sync(content), page_count

            return text, page_count
        except ImportError:
            logger.warning("PyPDF2 未安装。")
            return "", 0
        except Exception as e:
            logger.error("PDF 提取错误: %s", e)
            return "", 0

    async def _ocr_image(self, file: UploadFile) -> tuple[str, int]:
        """对单张图片进行 OCR。"""
        content = await file.read()
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(None, self._ocr_image_sync, content)
        return text, 1

    @staticmethod
    def _ocr_image_sync(content: bytes) -> str:
        """同步 OCR 处理图片字节数据。"""
        try:
            from paddleocr import PaddleOCR
            import io
            from PIL import Image
            import numpy as np

            ocr = PaddleOCR(lang="ch", use_angle_cls=True, show_log=False)
            image = Image.open(io.BytesIO(content))
            img_array = np.array(image)

            result = ocr.ocr(img_array, cls=True)
            if not result or not result[0]:
                return ""

            lines = []
            for line_info in result[0]:
                text = line_info[1][0]
                lines.append(text)

            return "\n".join(lines)
        except ImportError:
            logger.warning("PaddleOCR 未安装。")
            return ""
        except Exception as e:
            logger.error("OCR 错误: %s", e)
            return ""

    @staticmethod
    def _ocr_pdf_sync(content: bytes) -> str:
        """对扫描件 PDF 逐页进行 OCR。"""
        try:
            import io
            from pdf2image import convert_from_bytes
            from paddleocr import PaddleOCR
            import numpy as np

            ocr = PaddleOCR(lang="ch", use_angle_cls=True, show_log=False)
            images = convert_from_bytes(content, dpi=200)

            all_text = []
            for i, image in enumerate(images):
                img_array = np.array(image)
                result = ocr.ocr(img_array, cls=True)
                if result and result[0]:
                    page_text = "\n".join(line[1][0] for line in result[0])
                    all_text.append(page_text)

            return "\n\n".join(all_text)
        except ImportError:
            logger.warning("pdf2image 或 PaddleOCR 未安装，无法进行 PDF OCR。")
            return ""
        except Exception as e:
            logger.error("PDF OCR 错误: %s", e)
            return ""


def settings_temp_dir() -> str:
    """从配置中获取临时目录，或使用默认值。"""
    try:
        from config.settings import settings
        return settings.ocr.temp_dir
    except Exception:
        return "/tmp/contract_ocr"
