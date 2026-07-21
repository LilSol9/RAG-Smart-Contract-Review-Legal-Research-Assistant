"""
合同解析与知识库切片所需的文本处理工具。

提供：
- clean_text：去除 OCR 伪影，规范化空白字符
- split_sections：按法律章节/标题模式拆分合同文本
- extract_clauses：在章节内进行细粒度条款抽取
- split_chunks：用于知识库导入的语义切分
- detect_clause_type：基于关键词的条款类型分类
"""

import re
from typing import List, Optional


def clean_text(raw: str) -> str:
    """Clean and normalize raw text from OCR or document extraction.

    - Remove excessive whitespace
    - Normalize line endings
    - Remove common OCR artifacts
    - Fix encoding issues (full-width characters, etc.)
    """
    if not raw:
        return ""

    # Normalize line endings
    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    # Remove control characters except newlines and tabs
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    # Normalize full-width spaces and punctuation (common in Chinese OCR output)
    text = text.replace("　", " ")  # Full-width space
    text = text.replace("，", "，")  # Full-width comma

    # Collapse multiple blank lines (max 2 consecutive)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse multiple spaces
    text = re.sub(r" {2,}", " ", text)

    # Strip leading/trailing whitespace per line, but preserve paragraph breaks
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


# Common section heading patterns in Chinese legal documents
SECTION_PATTERNS = [
    # 第X章, 第X节, 第X条
    re.compile(r"^第[一二三四五六七八九十百千\d]+[章节条]", re.MULTILINE),
    # Article X, Section X
    re.compile(r"^(?:Article|Section)\s+\d+", re.IGNORECASE | re.MULTILINE),
    # Numbered sections: 一、二、三、 or 1. 2. 3. or (1) (2) (3)
    re.compile(r"^[一二三四五六七八九十\d]+[、．.)]", re.MULTILINE),
    # Parenthesized numbers
    re.compile(r"^[（(][一二三四五六七八九十\d]+[）)]", re.MULTILINE),
]


def split_sections(text: str) -> List[dict]:
    """Split contract text into top-level sections based on heading patterns.

    Returns:
        List of sections: {heading, content, start_pos, end_pos}
    """
    if not text.strip():
        return [{"heading": "", "content": text, "start_pos": 0, "end_pos": len(text)}]

    # Find all section boundaries
    boundaries = []
    for pattern in SECTION_PATTERNS:
        for match in pattern.finditer(text):
            boundaries.append((match.start(), match.group()))

    if not boundaries:
        return [{"heading": "", "content": text, "start_pos": 0, "end_pos": len(text)}]

    # Deduplicate and sort by position
    boundaries = sorted(set(boundaries), key=lambda x: x[0])

    sections = []
    for i, (pos, heading) in enumerate(boundaries):
        next_pos = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        content = text[pos:next_pos].strip()
        sections.append({
            "heading": heading.strip(),
            "content": content,
            "start_pos": pos,
            "end_pos": next_pos,
        })

    # Add any content before the first heading
    if boundaries[0][0] > 0:
        preamble = text[: boundaries[0][0]].strip()
        if preamble:
            sections.insert(0, {
                "heading": "",
                "content": preamble,
                "start_pos": 0,
                "end_pos": boundaries[0][0],
            })

    return sections


def extract_clauses(text: str) -> List[dict]:
    """Extract individual clauses from contract section text.

    Splits on clause-level patterns:
    - Numbered items: 1. 2. 3. or (1)(2)(3) or 1) 2) 3)
    - Chinese numbered items: 一、二、三、
    - Paragraph breaks for unnumbered text

    Returns:
        List of clauses: {text, clause_type, position_start, position_end}
    """
    # Try numbered clause patterns first
    clause_patterns = [
        # (1) (2) (3)
        re.compile(r"(?:^|\n)\s*[（(]\d+[）)]\s*"),
        # 1. 2. 3.
        re.compile(r"(?:^|\n)\s*\d+[\.、]\s*"),
        # 一、二、三、
        re.compile(r"(?:^|\n)\s*[一二三四五六七八九十]+[、]\s*"),
    ]

    clauses = []
    for pattern in clause_patterns:
        splits = pattern.split(text)
        if len(splits) > 2:  # Multiple matches found
            # Reconstruct clauses with their headings
            matches = list(pattern.finditer(text))
            for i, match in enumerate(matches):
                start = match.end()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                clause_text = text[start:end].strip()
                if clause_text:
                    clauses.append({
                        "text": f"{match.group().strip()} {clause_text}",
                        "clause_type": None,
                    })
            if clauses:
                return clauses

    # Fallback: split by double newlines (paragraph breaks)
    paragraphs = re.split(r"\n\s*\n", text)
    if len(paragraphs) > 1:
        return [
            {"text": p.strip(), "clause_type": None}
            for p in paragraphs
            if p.strip()
        ]

    # Last resort: return as single clause
    return [{"text": text.strip(), "clause_type": None}]


# Keyword maps for clause type classification
CLAUSE_TYPE_KEYWORDS = {
    "违约责任": ["违约", "赔偿", "罚金", "违约金", "罚款"],
    "争议解决": ["争议", "仲裁", "诉讼", "管辖", "法院", "仲裁机构"],
    "付款条款": ["付款", "支付", "价款", "费用", "金额", "汇款"],
    "保密条款": ["保密", "机密", "商业秘密", "保密义务", "不公开"],
    "竞业限制": ["竞业", "竞争", "竞业禁止", "不竞争", "限制从业"],
    "知识产权": ["知识产权", "专利", "商标", "著作权", "版权", "许可"],
    "不可抗力": ["不可抗力", "天灾", "意外事件", "无法预见"],
    "终止条款": ["终止", "解除", "撤销", "失效"],
    "责任限制": ["责任限制", "赔偿上限", "责任限额", "免责"],
    "管辖法律": ["适用法律", "管辖", "准据法"],
}


def detect_clause_type(text: str) -> Optional[str]:
    """Detect the clause type based on keyword matching.

    Returns the most likely clause type, or None if no keywords match.
    """
    scores = {}
    for clause_type, keywords in CLAUSE_TYPE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > 0:
            scores[clause_type] = score

    if scores:
        return max(scores, key=scores.get)
    return None


def split_chunks(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 128,
    separators: Optional[List[str]] = None,
) -> List[dict]:
    """Split document text into overlapping chunks for vector embedding.

    Uses LangChain's RecursiveCharacterTextSplitter for semantic splitting.

    Args:
        text: Document text to split.
        chunk_size: Target chunk size in tokens (approximate).
        chunk_overlap: Overlap between consecutive chunks.
        separators: Priority-ordered separators for splitting.

    Returns:
        List of chunks: {text, index, start_char, end_char}
    """
    if separators is None:
        separators = [
            "\n\n",     # Paragraph breaks
            "\n",       # Line breaks
            "。",       # Chinese period
            "；",       # Chinese semicolon
            "；",       # Full-width semicolon
            "，",       # Chinese comma
            ".",        # English period
            ";",        # English semicolon
            " ",        # Space (last resort)
        ]

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        # Approximate: 1 Chinese char ≈ 2 tokens, so chunk_size / 2 chars
        char_size = max(chunk_size, 100)  # Minimum 100 characters

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=char_size,
            chunk_overlap=chunk_overlap // 2,  # Convert token overlap to char
            separators=separators,
            keep_separator=True,
            is_separator_regex=False,
        )

        doc_chunks = splitter.split_text(text)

        chunks = []
        char_pos = 0
        for i, chunk_text in enumerate(doc_chunks):
            # Find start position in original text
            start_pos = text.find(chunk_text[:50], char_pos) if char_pos < len(text) else char_pos
            if start_pos == -1:
                start_pos = char_pos
            end_pos = start_pos + len(chunk_text)
            char_pos = end_pos - chunk_overlap // 2 if i > 0 else end_pos

            chunks.append({
                "text": chunk_text.strip(),
                "index": i,
                "start_char": start_pos,
                "end_char": end_pos,
            })

        return chunks

    except ImportError:
        # Fallback: simple fixed-size chunking
        char_size = max(chunk_size, 100)
        step = char_size - (chunk_overlap // 2)
        chunks = []
        for i in range(0, len(text), step):
            chunk_text = text[i : i + char_size]
            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text.strip(),
                    "index": i // step,
                    "start_char": i,
                    "end_char": min(i + char_size, len(text)),
                })
        return chunks
