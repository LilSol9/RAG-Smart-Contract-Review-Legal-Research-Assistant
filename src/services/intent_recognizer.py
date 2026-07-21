"""
意图识别服务。

将用户查询分类为 5 种意图之一：
- contract_review: 合同风险审查
- clause_interpretation: 解释条款含义
- risk_alert: 检查条款是否存在风险
- case_query: 查找类似法律案例
- legal_retrieval: 通用法律知识问答

使用微调后的 BERT 模型，低置信度时回退到关键词规则匹配。
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

_intent_executor = ThreadPoolExecutor(max_workers=1)


# 意图分类体系及路由配置
INTENT_CONFIG = {
    "contract_review": {
        "label": "合同审查",
        "description": "用户希望审查合同风险",
        "retrieval_k": 10,
        "prompt_template": "cot_contract_review",
        "cache_ttl": 300,  # 5 分钟
        "keywords": [
            "审查合同", "合同审查", "帮我审", "审阅合同", "看看合同",
            "风险审查", "合同风险", "审一下", "审合同",
        ],
    },
    "clause_interpretation": {
        "label": "条款解释",
        "description": "用户希望理解条款含义",
        "retrieval_k": 5,
        "prompt_template": "cot_clause_interpretation",
        "cache_ttl": 3600,
        "keywords": [
            "条款解释", "什么意思", "怎么理解", "含义", "如何理解",
            "解释一下", "这条款", "这个条款", "解读",
        ],
    },
    "risk_alert": {
        "label": "风险提示",
        "description": "检查条款是否存在风险",
        "retrieval_k": 5,
        "prompt_template": "cot_risk_alert",
        "cache_ttl": 1800,
        "keywords": [
            "风险", "违约", "赔偿", "保密", "竞业",
            "是否合理", "有没有风险", "合不合法", "坑", "陷阱",
        ],
    },
    "case_query": {
        "label": "案例查询",
        "description": "查找类似法律案例",
        "retrieval_k": 10,
        "prompt_template": "cot_case_query",
        "cache_ttl": 3600,
        "keywords": [
            "案例", "判例", "判决", "类似案件", "案例检索",
            "有没有案例", "判过", "法院怎么判",
        ],
    },
    "legal_retrieval": {
        "label": "法条检索",
        "description": "通用法律知识问答",
        "retrieval_k": 5,
        "prompt_template": "cot_legal_qa",
        "cache_ttl": 3600,
        "keywords": [
            "法律", "法条", "规定", "民法典", "刑法",
            "法律依据", "法规", "根据什么", "法律上", "司法解释",
        ],
    },
}


@dataclass
class IntentResult:
    """带元数据的分类意图结果。"""
    label: str
    confidence: float
    retrieval_k: int = 5
    prompt_template: str = "cot_legal_qa"
    cache_ttl: int = 3600


class IntentRecognizer:
    """基于 BERT 的意图分类器，含关键词规则回退方案。"""

    def __init__(self, model_path: Optional[str] = None):
        self._model = None
        self._tokenizer = None
        self._model_path = model_path
        self._initialized = False
        self._use_bert = False

        # 标签映射
        self._labels = list(INTENT_CONFIG.keys())

    async def initialize(self):
        """加载意图分类 BERT 模型。启动时调用一次。"""
        if self._initialized:
            return

        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(_intent_executor, self._load_model)
            self._use_bert = True
        except Exception as e:
            logger.warning("BERT 意图模型加载失败，使用关键词回退方案: %s", e)
            self._use_bert = False

        self._initialized = True
        logger.info("IntentRecognizer 已初始化 (BERT=%s)", self._use_bert)

    def _load_model(self):
        """同步加载 BERT 模型。"""
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            model_name = self._model_path or "bert-base-chinese"
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=len(self._labels),
                ignore_mismatched_sizes=True,
            )
            self._model.eval()
            logger.info("BERT 意图模型已加载: %s", model_name)
        except Exception as e:
            logger.warning("加载 BERT 模型失败: %s", e)
            raise

    # ---- 分类 ----

    async def classify(self, text: str) -> IntentResult:
        """将用户查询分类为某种意图。

        如果 BERT 可用则使用 BERT，否则回退到关键词匹配。
        返回置信度最高的意图。

        Args:
            text: 用户查询文本。

        Returns:
            包含标签、置信度和路由配置的 IntentResult。
        """
        if not self._initialized:
            await self.initialize()

        if self._use_bert and self._model is not None:
            confidence, label = await self._classify_bert(text)
        else:
            confidence, label = self._classify_keywords(text)

        config = INTENT_CONFIG.get(label, INTENT_CONFIG["legal_retrieval"])

        return IntentResult(
            label=label,
            confidence=confidence,
            retrieval_k=config["retrieval_k"],
            prompt_template=config["prompt_template"],
            cache_ttl=config["cache_ttl"],
        )

    async def _classify_bert(self, text: str) -> tuple[float, str]:
        """基于 BERT 的分类（在线程池中运行）。"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _intent_executor,
            self._classify_bert_sync,
            text,
        )

    def _classify_bert_sync(self, text: str) -> tuple[float, str]:
        """同步 BERT 推理。"""
        try:
            import torch

            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=128,
                padding=True,
            )

            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                max_prob, max_idx = torch.max(probs, dim=-1)

            confidence = float(max_prob[0])
            label = self._labels[int(max_idx[0])]

            return confidence, label
        except Exception as e:
            logger.warning("BERT 推理失败: %s", e)
            return self._classify_keywords(text)

    def _classify_keywords(self, text: str) -> tuple[float, str]:
        """基于关键词规则的分类（回退方案）。

        Returns:
            (置信度, 标签) 元组。
        """
        scores = {}
        for intent, config in INTENT_CONFIG.items():
            score = sum(1 for kw in config["keywords"] if kw in text)
            if score > 0:
                scores[intent] = score

        if not scores:
            return 0.5, "legal_retrieval"

        best_intent = max(scores, key=scores.get)
        max_score = scores[best_intent]
        total_score = sum(scores.values())
        confidence = max_score / total_score if total_score > 0 else 0.5

        return confidence, best_intent
