"""
合同审查风险规则引擎。

从 YAML 加载声明式风险规则，对照规则库逐一评估合同条款。
生成结构化的 RiskFinding 结果，包含：
- 风险分类、风险等级、风险评分
- 命中原因（可解释：匹配了哪个模式以及为什么）
- 建议（可操作的修改意见）
- 法律依据（引用法律名称及条款）

设计理念：基于规则（非机器学习），以确保完全可解释性和审计追踪。
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

from config.settings import settings

logger = logging.getLogger(__name__)


# ---- 数据类 ----

@dataclass
class RiskFindingResult:
    """引擎生成的单条风险发现结果。"""

    id: str
    risk_category: str
    risk_level: str  # low, medium, high, critical
    rule_id: str
    hit_reason: str
    risk_score: float
    suggestion: str
    reference_laws: list[dict] = field(default_factory=list)
    clause_id: str = ""


@dataclass
class ReviewResult:
    """合同的聚合审查结果。"""

    status: str = "completed"
    overall_risk_score: float = 0.0
    risk_summary: str = ""
    findings: list[RiskFindingResult] = field(default_factory=list)


# ---- 规则引擎 ----

class RiskRuleEngine:
    """针对合同条款的基于规则的风险分析引擎。"""

    def __init__(self, rules_path: Optional[str] = None):
        self._rules_path = Path(rules_path or settings.risk.rules_yaml_path)
        self._rules: list[dict] = []
        self._compiled_patterns: dict[str, list] = {}
        self._initialized = False

    async def initialize(self):
        """从 YAML 加载并验证规则。启动时调用一次。"""
        if self._initialized:
            return

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._load_rules)
        self._initialized = True
        logger.info("RiskRuleEngine 已初始化: 从 %s 加载了 %d 条规则",
                     len(self._rules), self._rules_path)

    def _load_rules(self):
        """从 YAML 文件加载并验证规则。"""
        if not self._rules_path.exists():
            logger.warning("风险规则文件未找到: %s", self._rules_path)
            self._rules = []
            return

        with open(self._rules_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        self._rules = config.get("rules", [])

        # 预编译正则表达式以提高性能
        for rule in self._rules:
            compiled = []
            for pattern in rule.get("patterns", []):
                if pattern["type"] == "regex":
                    compiled.append({
                        "type": "regex",
                        "regex": re.compile(pattern["pattern"], re.IGNORECASE),
                        "weight": pattern.get("weight", 0.5),
                    })
                elif pattern["type"] == "keyword":
                    compiled.append({
                        "type": "keyword",
                        "keywords": pattern.get("keywords", []),
                        "weight": pattern.get("weight", 0.5),
                    })
                elif pattern["type"] == "absence":
                    compiled.append({
                        "type": "absence",
                        "keywords": pattern.get("keywords", []),
                        "weight": pattern.get("weight", 0.5),
                    })
                elif pattern["type"] == "numeric":
                    compiled.append({
                        "type": "numeric",
                        "condition": pattern.get("condition", ""),
                        "weight": pattern.get("weight", 0.5),
                    })
            self._compiled_patterns[rule["id"]] = compiled

        logger.info("已加载 %d 条风险规则及编译后的模式。", len(self._rules))

    # ---- 模式匹配 ----

    def _evaluate_pattern(self, pattern: dict, text: str) -> tuple[float, str]:
        """针对条款文本评估单个模式。

        Returns:
            (0.0 到 1.0 的分数, 用于 hit_reason 的匹配描述)。
        """
        ptype = pattern["type"]

        if ptype == "keyword":
            hits = [kw for kw in pattern["keywords"] if kw in text]
            if hits:
                return 1.0, f"命中关键词: {', '.join(hits[:5])}"
            return 0.0, "未命中关键词"

        elif ptype == "regex":
            matches = pattern["regex"].findall(text)
            if matches:
                return 1.0, f"匹配模式: {pattern['regex'].pattern[:60]}"
            return 0.0, "未匹配到相关模式"

        elif ptype == "absence":
            present = [kw for kw in pattern["keywords"] if kw in text]
            if present:
                return 0.0, f"已包含保护性条款: {', '.join(present[:3])}"
            return 1.0, f"缺失关键保护条款"

        elif ptype == "numeric":
            # 简单的数值条件评估
            try:
                condition = pattern["condition"]
                # 从文本中提取比例（例如 "30%" → 0.3）
                ratios = re.findall(r"(\d+)%", text)
                for r in ratios:
                    val = int(r) / 100.0
                    context = {"penalty_ratio": val}
                    if eval(condition, {"__builtins__": {}}, context):
                        return 1.0, f"数值条件满足: {condition}"
                return 0.0, f"数值条件不满足: {condition}"
            except Exception:
                return 0.0, "无法计算数值条件"

        return 0.0, "未知模式类型"

    # ---- 单条款评估 ----

    def _evaluate_clause(self, clause_text: str, clause_id: str = "") -> list[RiskFindingResult]:
        """针对所有适用规则评估单个条款。

        Args:
            clause_text: 待评估的条款文本。
            clause_id: ContractClause ORM 对象的 ID。

        Returns:
            RiskFindingResult 列表（每个触发的规则对应一条）。
        """
        findings = []

        for rule in self._rules:
            compiled_patterns = self._compiled_patterns.get(rule["id"], [])

            if not compiled_patterns:
                continue

            # 评估每个模式
            pattern_scores = []
            hit_descriptions = []

            for pattern in compiled_patterns:
                score, desc = self._evaluate_pattern(pattern, clause_text)
                weighted = score * pattern["weight"]
                pattern_scores.append(weighted)
                if score > 0:
                    hit_descriptions.append(desc)

            # 加权求和
            total_score = sum(pattern_scores)  # 范围 0.0 到 1.0
            rule_score = rule["base_score"] * total_score / 100.0  # 规范化到基准分数

            # 判断规则是否触发
            if total_score < 0.3:  # 阈值：至少 30% 的模式匹配
                continue

            # 映射到风险等级
            risk_level = self._score_to_level(rule_score)

            import uuid
            findings.append(RiskFindingResult(
                id=str(uuid.uuid4()),
                risk_category=rule["category"],
                risk_level=risk_level,
                rule_id=rule["id"],
                hit_reason="; ".join(hit_descriptions) if hit_descriptions else rule["description"],
                risk_score=rule_score,
                suggestion=rule.get("suggestion", ""),
                reference_laws=rule.get("legal_basis", []),
                clause_id=clause_id,
            ))

        return findings

    # ---- 合同级别评估 ----

    async def evaluate_contract(
        self,
        contract_id: str,
        clauses: list,
    ) -> ReviewResult:
        """评估合同中的所有条款。

        Args:
            contract_id: 合同 ID。
            clauses: 包含 id、clause_text 属性的条款对象列表。

        Returns:
            包含所有风险发现和总体风险评分的 ReviewResult。
        """
        if not self._initialized:
            await self.initialize()

        all_findings = []

        for clause in clauses:
            clause_text = getattr(clause, "clause_text", "") if hasattr(clause, "clause_text") else str(clause)
            clause_id = getattr(clause, "id", "") if hasattr(clause, "id") else ""
            clause_findings = self._evaluate_clause(clause_text, clause_id)
            all_findings.extend(clause_findings)

        # 计算总体风险评分（按严重程度加权）
        severity_weights = {"critical": 1.0, "high": 0.75, "medium": 0.5, "low": 0.25}
        if all_findings:
            weighted_sum = sum(
                f.risk_score * severity_weights.get(f.risk_level, 0.5)
                for f in all_findings
            )
            total_weight = sum(
                severity_weights.get(f.risk_level, 0.5)
                for f in all_findings
            )
            overall_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        else:
            overall_score = 0.0

        # 生成风险摘要
        summary = self._generate_summary(all_findings, overall_score)

        return ReviewResult(
            status="completed",
            overall_risk_score=round(overall_score, 2),
            risk_summary=summary,
            findings=all_findings,
        )

    def _generate_summary(self, findings: list[RiskFindingResult], overall_score: float) -> str:
        """生成审查结果的人类可读摘要。"""
        if not findings:
            return "未发现显著风险点，合同条款基本合规。"

        category_counts = {}
        level_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}

        for f in findings:
            category_counts[f.risk_category] = category_counts.get(f.risk_category, 0) + 1
            level_counts[f.risk_level] = level_counts.get(f.risk_level, 0) + 1

        parts = []
        if overall_score >= 75:
            parts.append(f"合同整体风险较高（综合评分: {overall_score:.0f}/100），建议重点审查以下方面：")
        elif overall_score >= 50:
            parts.append(f"合同存在中等风险（综合评分: {overall_score:.0f}/100），需关注：")
        elif overall_score >= 25:
            parts.append(f"合同风险较低（综合评分: {overall_score:.0f}/100），但仍有改进空间：")
        else:
            parts.append(f"合同风险很低（综合评分: {overall_score:.0f}/100）。")

        if level_counts["critical"] > 0:
            parts.append(f"🔴 严重风险: {level_counts['critical']}项")
        if level_counts["high"] > 0:
            parts.append(f"🟠 高风险: {level_counts['high']}项")
        if level_counts["medium"] > 0:
            parts.append(f"🟡 中等风险: {level_counts['medium']}项")
        if level_counts["low"] > 0:
            parts.append(f"🟢 低风险: {level_counts['low']}项")

        return "\n".join(parts)

    # ---- 辅助方法 ----

    @staticmethod
    def _score_to_level(score: float) -> str:
        """将数值分数映射为风险等级字符串。"""
        if score >= 75:
            return "critical"
        elif score >= 50:
            return "high"
        elif score >= 25:
            return "medium"
        return "low"
