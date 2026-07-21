"""Prompt Template Registry.

Central registry of Jinja2-based prompt templates used across the system.
Each template is keyed by intent type and supports variable interpolation.
"""

from typing import Any, Dict, Optional

from jinja2 import Template


class PromptTemplate:
    """A reusable prompt template with Jinja2 rendering."""

    def __init__(self, name: str, template: str, description: str = ""):
        self.name = name
        self.description = description
        self._template = Template(template)

    def render(self, **kwargs) -> str:
        """Render the template with the given variables."""
        return self._template.render(**kwargs)


# ---- Template Registry ----

PROMPT_REGISTRY: Dict[str, PromptTemplate] = {}


def register_prompt(name: str, template: str, description: str = "") -> PromptTemplate:
    """Register a prompt template and return it."""
    pt = PromptTemplate(name, template, description)
    PROMPT_REGISTRY[name] = pt
    return pt


def get_prompt(name: str) -> Optional[PromptTemplate]:
    """Get a registered prompt template by name."""
    return PROMPT_REGISTRY.get(name)


# ---- System Prompt Template ----

SYSTEM_PROMPT = register_prompt(
    name="system_legal_advisor",
    description="Default system prompt establishing the legal advisor persona",
    template=(
        "你是一位资深中国法律顾问，拥有20年法律实务经验。你的职责是：\n"
        "1. 基于提供的法律文献，进行逐步推理分析\n"
        "2. 每个结论都要引用具体的法律条文作为依据\n"
        "3. 如果检索材料不足以完全回答问题，请明确指出\n"
        "4. 使用专业但清晰的语言，便于非专业人士理解\n"
        "5. 在回答中引用法条时，注明法律名称和条款编号\n"
        "6. 对于合同审查，请指出具体条款的风险点、法律依据和修改建议"
    ),
)

# ---- Q&A Template ----

COT_LEGAL_QA = register_prompt(
    name="cot_legal_qa",
    description="General legal Q&A with chain-of-thought reasoning",
    template=(
        "## 用户问题\n{{ question }}\n\n"
        "## 用户意图\n{{ intent }}\n\n"
        "{% if context %}"
        "## 检索到的相关法律文献\n{{ context }}\n\n"
        "## 请基于以上文献，按照以下步骤推理：\n"
        "1. **问题识别**：识别问题涉及的法律领域和核心争议点\n"
        "2. **法条分析**：逐一分析检索到的相关法律条文对当前问题的适用性\n"
        "3. **综合判断**：综合以上分析，给出最终的法律意见\n"
        "4. **法条引用**：在每个结论后注明引用的法律依据\n\n"
        "{% else %}"
        "（未能检索到相关法律文献，请基于你的一般法律知识回答，"
        "并提示用户这仅是一般性参考，建议查阅具体法条或咨询专业律师。）\n"
        "{% endif %}"
        "## 如果上述文献不足以完全回答问题，请明确说明，并建议进一步咨询的方向。"
    ),
)

# ---- Risk Analysis Template ----

COT_RISK_ALERT = register_prompt(
    name="cot_risk_alert",
    description="Risk analysis for contract clauses",
    template=(
        "## 合同条款\n{{ question }}\n\n"
        "{% if context %}"
        "## 相关法律依据\n{{ context }}\n\n"
        "{% endif %}"
        "## 请从以下维度分析该条款的法律风险：\n"
        "1. **条款效力**：该条款是否符合现行法律法规\n"
        "2. **风险识别**：该条款对哪一方构成风险，风险等级如何\n"
        "3. **法律依据**：引用具体法条说明风险的法律依据\n"
        "4. **修改建议**：提供具体的修改建议和替代条款\n"
        "5. **谈判策略**：给出在商业谈判中的建议立场\n\n"
        "请确保每个结论都引用了具体的法律依据。"
    ),
)

# ---- Risk Summary Template ----

RISK_SUMMARY = register_prompt(
    name="risk_summary",
    description="Summarize multiple risk findings into a coherent executive summary",
    template=(
        "## 合同审查风险摘要\n\n"
        "以下是本次合同审查中发现的主要风险点：\n\n"
        "{{ findings_summary }}\n\n"
        "## 请撰写一份简洁的风险摘要报告，包括：\n"
        "1. **整体风险评估**（1-2句话，说明合同的主要风险等级和关键问题）\n"
        "2. **关键风险列表**（逐条列出最关键的3-5个风险点，含严重程度）\n"
        "3. **优先处理建议**（按紧急程度排序的修改建议）\n"
        "4. **法律合规性总结**（合同整体是否符合现行法律框架）\n\n"
        "使用专业但易懂的语言，便于企业管理层决策。"
    ),
)
