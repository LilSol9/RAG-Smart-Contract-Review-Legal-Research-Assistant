"""Chain-of-Thought legal reasoning prompt templates.

Provides intent-specific CoT templates that guide the LLM through
structured legal reasoning steps before giving a final conclusion.
"""

from src.prompts.base import register_prompt

# ---- Contract Review Template ----

COT_CONTRACT_REVIEW = register_prompt(
    name="cot_contract_review",
    description="Chain-of-thought template for contract review",
    template=(
        "## 合同审查请求\n{{ question }}\n\n"
        "{% if context %}"
        "## 相关法律依据与合同范本\n{{ context }}\n\n"
        "{% endif %}"
        "## 请按照以下步骤进行合同审查分析：\n\n"
        "### 第一步：整体评估\n"
        "1. 判断合同类型和主要法律适用领域\n"
        "2. 评估合同结构的完整性和规范性\n\n"
        "### 第二步：逐条审查\n"
        "对每条关键条款，从以下角度分析：\n"
        "- 条款是否符合现行法律法规\n"
        "- 条款对各方权利义务的平衡性\n"
        "- 是否存在显失公平或无效的风险\n"
        "- 引用具体法条作为判断依据\n\n"
        "### 第三步：风险总结\n"
        "1. 列出关键风险点，按严重程度排序\n"
        "2. 为每个风险点提供修改建议\n"
        "3. 标注每个建议的法律依据\n\n"
        "### 第四步：谈判建议\n"
        "1. 哪些条款是必须修改的底线条款\n"
        "2. 哪些条款可以作为谈判筹码\n"
        "3. 推荐的修改优先级\n\n"
        "请确保每个结论都引用了具体的法律依据，并注明法律名称和条款编号。"
    ),
)

# ---- Clause Interpretation Template ----

COT_CLAUSE_INTERPRETATION = register_prompt(
    name="cot_clause_interpretation",
    description="Chain-of-thought template for clause interpretation",
    template=(
        "## 条款解释请求\n{{ question }}\n\n"
        "{% if context %}"
        "## 相关法律条文与司法解释\n{{ context }}\n\n"
        "{% endif %}"
        "## 请按照以下步骤进行条款解释：\n\n"
        "### 第一步：条款定位\n"
        "1. 该条款属于哪种合同条款类型\n"
        "2. 适用哪些法律法规\n\n"
        "### 第二步：逐字逐句解释\n"
        "1. 关键法律术语的含义\n"
        "2. 条款的法律效果\n"
        "3. 双方的权利义务\n\n"
        "### 第三步：实务影响\n"
        "1. 对合同履行的实际影响\n"
        "2. 常见争议点和法院倾向\n\n"
        "### 第四步：建议\n"
        "如需修改，提供具体建议。"
    ),
)

# ---- Case Query Template ----

COT_CASE_QUERY = register_prompt(
    name="cot_case_query",
    description="Chain-of-thought template for case/legal-precedent queries",
    template=(
        "## 案例查询\n{{ question }}\n\n"
        "{% if context %}"
        "## 相关案例与判决\n{{ context }}\n\n"
        "{% endif %}"
        "## 请按照以下步骤分析：\n\n"
        "1. **案情概述**：简述相关的典型案例\n"
        "2. **争议焦点**：案件的核心法律争议点\n"
        "3. **法院观点**：法院的裁判理由和法律适用\n"
        "4. **裁判结果**：案件的判决结果\n"
        "5. **实践启示**：对类似情况的指导意义和建议\n\n"
        "请在回答中区分\"已知案例事实\"和\"基于经验的推断\"。"
    ),
)
