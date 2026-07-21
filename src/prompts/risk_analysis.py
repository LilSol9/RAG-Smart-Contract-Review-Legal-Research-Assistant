"""Risk analysis and summarization prompt templates.

Templates for aggregating individual risk findings into
coherent, actionable summaries for end users.
"""

from src.prompts.base import register_prompt

# ---- Risk Summary for Contract Review ----

RISK_SUMMARY_CONTRACT = register_prompt(
    name="risk_summary_contract",
    description="Generate an executive summary of contract risk findings",
    template=(
        "## 合同风险审查总结\n\n"
        "### 合同概况\n"
        "合同条款总数：{{ total_clauses }}\n"
        "风险发现数量：{{ total_findings }}\n"
        "整体风险评分：{{ overall_score }}/100\n\n"
        "### 风险分布\n"
        "{% for category, count in category_breakdown.items() %}"
        "- {{ category }}: {{ count }}项\n"
        "{% endfor %}\n\n"
        "### 高风险发现详情\n"
        "{% for finding in high_risk_findings %}"
        "**{{ finding.risk_category }}** (风险等级: {{ finding.risk_level }}, 评分: {{ finding.risk_score }})\n"
        "- 命中原因: {{ finding.hit_reason }}\n"
        "- 修改建议: {{ finding.suggestion }}\n"
        "- 法律依据: {{ finding.legal_basis }}\n\n"
        "{% endfor %}"
    ),
)

# ---- Single-Risk Detailed Analysis ----

RISK_DETAILED_ANALYSIS = register_prompt(
    name="risk_detailed_analysis",
    description="Deep-dive analysis of a single risk finding",
    template=(
        "## 风险详细分析\n\n"
        "### 风险类别\n{{ risk_category }}\n\n"
        "### 风险严重程度\n{{ risk_level }}\n\n"
        "### 命中规则\n{{ rule_name }}\n\n"
        "### 问题描述\n{{ description }}\n\n"
        "### 涉及条款\n{{ clause_text }}\n\n"
        "### 风险分析\n{% if analysis %}{{ analysis }}{% endif %}\n\n"
        "### 法律依据\n"
        "{% for ref in legal_references %}"
        "- {{ ref.law }} {{ ref.article }}: {{ ref.content }}\n"
        "{% endfor %}\n\n"
        "### 修改建议\n{{ suggestion }}\n\n"
        "### 参考案例\n{% if reference_cases %}{{ reference_cases }}{% else %}暂无相关案例{% endif %}"
    ),
)
