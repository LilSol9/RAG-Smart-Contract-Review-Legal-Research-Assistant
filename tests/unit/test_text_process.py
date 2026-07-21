"""Unit tests for text processing utilities."""

import pytest
from src.utils.text_process import (
    clean_text,
    split_sections,
    extract_clauses,
    detect_clause_type,
    split_chunks,
)


class TestCleanText:
    def test_clean_removes_control_characters(self):
        raw = "合同文本\x00测试\x1f内容"
        result = clean_text(raw)
        assert "\x00" not in result
        assert "测试" in result

    def test_clean_normalizes_whitespace(self):
        raw = "第一行\n\n\n\n第二行"
        result = clean_text(raw)
        assert "\n\n\n\n" not in result
        assert "第一行" in result
        assert "第二行" in result

    def test_clean_empty_string(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_clean_normalizes_line_endings(self):
        raw = "line1\r\nline2\r\n\r\nline3"
        result = clean_text(raw)
        assert "\r" not in result
        assert "line1\nline2\n\nline3" == result


class TestSplitSections:
    def test_split_by_article_numbers(self):
        text = "前言部分\n第一条 定义\n1.1 具体定义内容\n第二条 权利义务\n双方的权利义务如下："
        sections = split_sections(text)
        assert len(sections) >= 2
        assert any("第一条" in s["heading"] for s in sections)

    def test_single_section(self):
        text = "这是一段没有分节标记的合同文本。"
        sections = split_sections(text)
        assert len(sections) == 1


class TestExtractClauses:
    def test_extract_numbered_clauses(self):
        text = "（1）甲方权利义务\n具体内容A。\n（2）乙方权利义务\n具体内容B。"
        clauses = extract_clauses(text)
        assert len(clauses) >= 2

    def test_extract_paragraphs(self):
        text = "第一段内容。\n\n第二段内容。\n\n第三段内容。"
        clauses = extract_clauses(text)
        assert len(clauses) == 3


class TestDetectClauseType:
    def test_detect_breach(self):
        text = "任何一方违约的，应支付违约金。"
        result = detect_clause_type(text)
        assert result == "违约责任"

    def test_detect_confidentiality(self):
        text = "双方应对商业秘密保密。"
        result = detect_clause_type(text)
        assert result == "保密条款"

    def test_detect_unknown(self):
        text = "这是一段普通文本。"
        result = detect_clause_type(text)
        assert result is None


class TestSplitChunks:
    def test_chunk_basic(self):
        text = "这是一个测试文档。" * 100
        chunks = split_chunks(text, chunk_size=256, chunk_overlap=64)
        assert len(chunks) > 0
        for c in chunks:
            assert "text" in c
            assert "index" in c
            assert len(c["text"]) > 0

    def test_chunk_empty(self):
        chunks = split_chunks("", chunk_size=256, chunk_overlap=64)
        assert len(chunks) == 0
