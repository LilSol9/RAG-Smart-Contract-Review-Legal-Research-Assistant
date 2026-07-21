"""Unit tests for the risk rule engine."""

import pytest
from unittest.mock import patch, MagicMock
from src.services.risk_engine import RiskRuleEngine, RiskFindingResult, ReviewResult


class TestRiskRuleEngine:
    """Test the risk rule engine with mock rules."""

    @pytest.fixture
    async def engine(self):
        """Create a configured risk engine."""
        engine = RiskRuleEngine()
        # Mock loading rules directly
        engine._rules = [
            {
                "id": "breach_penalty_001",
                "category": "breach_of_contract",
                "name": "违约金比例过高",
                "description": "测试规则",
                "severity": "critical",
                "base_score": 85,
                "patterns": [
                    {"type": "keyword", "keywords": ["违约金", "违约"], "weight": 0.5},
                    {"type": "regex", "pattern": r"超过.*30%", "weight": 0.5},
                ],
                "suggestion": "建议降低违约金比例。",
                "legal_basis": [{"law": "民法典", "article": "第585条", "content": "..."}],
            },
            {
                "id": "confidentiality_001",
                "category": "confidentiality",
                "name": "保密范围过宽",
                "description": "测试规则2",
                "severity": "medium",
                "base_score": 45,
                "patterns": [
                    {"type": "keyword", "keywords": ["保密", "永久"], "weight": 1.0},
                ],
                "suggestion": "建议缩小保密范围。",
                "legal_basis": [],
            },
        ]
        engine._compiled_patterns = {}
        for rule in engine._rules:
            import re
            compiled = []
            for p in rule["patterns"]:
                if p["type"] == "regex":
                    compiled.append({"type": "regex", "regex": re.compile(p["pattern"]), "weight": p["weight"]})
                elif p["type"] == "keyword":
                    compiled.append({"type": "keyword", "keywords": p["keywords"], "weight": p["weight"]})
                elif p["type"] == "absence":
                    compiled.append({"type": "absence", "keywords": p.get("keywords", []), "weight": p.get("weight", 0.5)})
            engine._compiled_patterns[rule["id"]] = compiled
        engine._initialized = True
        return engine

    @pytest.mark.asyncio
    async def test_evaluate_single_clause_high_risk(self, engine):
        clause_text = "违约金超过合同金额30%的，违约方应承担全部责任。"
        findings = engine._evaluate_clause(clause_text, "clause-1")
        assert len(findings) >= 1
        breach_finding = next((f for f in findings if f.rule_id == "breach_penalty_001"), None)
        assert breach_finding is not None
        assert breach_finding.risk_score > 0

    @pytest.mark.asyncio
    async def test_evaluate_safe_clause(self, engine):
        clause_text = "双方应本着诚实信用的原则履行本合同。"
        findings = engine._evaluate_clause(clause_text, "clause-2")
        # Should not trigger any rules
        assert len(findings) == 0

    @pytest.mark.asyncio
    async def test_score_to_level(self, engine):
        assert engine._score_to_level(80) == "critical"
        assert engine._score_to_level(60) == "high"
        assert engine._score_to_level(40) == "medium"
        assert engine._score_to_level(10) == "low"

    @pytest.mark.asyncio
    async def test_evaluate_contract(self, engine):
        # Mock clauses
        class MockClause:
            def __init__(self, id, text):
                self.id = id
                self.clause_text = text

        clauses = [
            MockClause("c1", "违约金超过合同金额30%。"),
            MockClause("c2", "双方应永久保密。"),
            MockClause("c3", "这是一个普通条款。"),
        ]

        result = await engine.evaluate_contract("contract-1", clauses)
        assert result.status == "completed"
        assert len(result.findings) >= 2
        assert result.overall_risk_score > 0
        assert result.risk_summary != ""
