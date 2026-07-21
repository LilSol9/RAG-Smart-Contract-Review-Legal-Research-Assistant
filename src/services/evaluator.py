"""
RAGAS 评估管线。

使用 RAGAS 指标自动评估 RAG 质量：
- Faithfulness（忠实度）: 生成答案中的声明是否被检索上下文所支持？
- Answer Relevance（答案相关性）: 答案是否回答了问题？
- Context Precision（上下文精度）: 相关文档是否排在靠前位置？
- Context Recall（上下文召回率）: 所有相关文档是否都被检索到？
- Answer Correctness（答案正确性）: 与标准答案的准确度对比。
"""

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """单个评估样本。"""
    question: str
    answer: str = ""
    contexts: list[str] = field(default_factory=list)
    ground_truth: str = ""


@dataclass
class EvalMetric:
    """单个指标的得分。"""
    metric: str
    score: float
    description: str = ""


@dataclass
class EvalReport:
    """完整的评估报告。"""
    status: str = "pending"
    sample_count: int = 0
    metrics: list[EvalMetric] = field(default_factory=list)
    per_sample_scores: list[dict] = field(default_factory=list)
    created_at: Optional[datetime] = None


class RAGASEvaluator:
    """基于 RAGAS 的法律 Q&A 系统评估器。"""

    def __init__(self):
        self._test_sets: dict[str, list[EvalSample]] = {}
        self._results: dict[str, EvalReport] = {}

    # ---- 运行评估 ----

    async def run_evaluation(
        self,
        run_id: str,
        test_set_id: Optional[str] = None,
        metrics: Optional[list[str]] = None,
        sample_limit: int = 100,
        qa_service=None,
    ) -> EvalReport:
        """运行完整的 RAGAS 评估。

        Args:
            run_id: 本次评估运行的唯一标识。
            test_set_id: 使用哪个测试集（默认: 加载内置测试集）。
            metrics: 需要计算哪些 RAGAS 指标。
            sample_limit: 评估的最大样本数。
            qa_service: 用于运行查询的 QAService 实例。

        Returns:
            包含各指标得分的 EvalReport。
        """
        if metrics is None:
            metrics = ["faithfulness", "answer_relevance", "context_precision", "context_recall"]

        # 加载测试集
        samples = await self._load_test_set(test_set_id, sample_limit)

        if not samples:
            logger.warning("未找到评估样本。")
            return EvalReport(
                status="completed",
                sample_count=0,
                metrics=[],
            )

        # 为每个样本运行 Q&A
        eval_samples = []
        for sample in samples:
            try:
                if qa_service is not None:
                    result = await qa_service.ask(
                        question=sample.question,
                        include_sources=True,
                    )
                    eval_samples.append(EvalSample(
                        question=sample.question,
                        answer=result.get("answer", ""),
                        contexts=[
                            s.get("chunk_text", "")
                            for s in result.get("sources", [])
                        ],
                        ground_truth=sample.ground_truth,
                    ))
            except Exception as e:
                logger.warning("样本 '%s' 的 QA 查询失败: %s", sample.question[:50], e)

        if not eval_samples:
            return EvalReport(status="failed", sample_count=0, metrics=[])

        # 计算 RAGAS 指标
        report = await self._compute_ragas(
            eval_samples,
            metrics,
        )
        report.status = "completed"
        report.sample_count = len(eval_samples)
        report.created_at = datetime.utcnow()

        # 存储结果
        self._results[run_id] = report

        return report

    # ---- 计算 RAGAS ----

    async def _compute_ragas(
        self,
        samples: list[EvalSample],
        metrics: list[str],
    ) -> EvalReport:
        """在评估样本上计算 RAGAS 指标。

        如果 RAGAS 库未安装，则回退到启发式评分。
        """
        report = EvalReport()

        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                self._compute_ragas_sync,
                samples,
                metrics,
                report,
            )
        except Exception as e:
            logger.error("RAGAS 计算失败: %s", e)
            # 回退到启发式评分
            return self._compute_heuristic(samples, metrics, report)

    @staticmethod
    def _compute_ragas_sync(
        samples: list[EvalSample],
        metrics: list[str],
        report: EvalReport,
    ) -> EvalReport:
        """同步 RAGAS 计算（在线程池中运行）。"""
        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
                answer_correctness,
            )
            from datasets import Dataset

            METRIC_MAP = {
                "faithfulness": faithfulness,
                "answer_relevance": answer_relevancy,
                "context_precision": context_precision,
                "context_recall": context_recall,
                "answer_correctness": answer_correctness,
            }

            selected_metrics = [
                METRIC_MAP[m] for m in metrics if m in METRIC_MAP
            ]

            if not selected_metrics:
                return report

            # 构建 HuggingFace Dataset
            dataset_dict = {
                "question": [s.question for s in samples],
                "answer": [s.answer for s in samples],
                "contexts": [s.contexts for s in samples],
                "ground_truth": [s.ground_truth for s in samples],
            }
            dataset = Dataset.from_dict(dataset_dict)

            # 运行评估
            result = evaluate(dataset, metrics=selected_metrics)

            # 解析结果
            for metric_name in metrics:
                key = metric_name
                if key in result:
                    score = float(result[key])
                    report.metrics.append(EvalMetric(
                        metric=metric_name,
                        score=round(score, 4),
                        description=RAGASEvaluator._metric_description(metric_name),
                    ))

            # 逐样本得分
            if hasattr(result, "to_pandas"):
                df = result.to_pandas()
                report.per_sample_scores = df.to_dict(orient="records")

            return report

        except ImportError:
            logger.warning("RAGAS 未安装，使用启发式评分。")
            return RAGASEvaluator._compute_heuristic(samples, metrics, report)

    @staticmethod
    def _compute_heuristic(
        samples: list[EvalSample],
        metrics: list[str],
        report: EvalReport,
    ) -> EvalReport:
        """当 RAGAS 不可用时的启发式评分的回退方案。

        计算简单的代理指标：
        - Context Precision: 包含问题关键词的上下文百分比
        - Answer Relevance: answer_length / (answer_length + 100) 作为 sigmoid
        - Faithfulness: 答案句子中与上下文重叠的比例
        """
        for metric_name in metrics:
            if metric_name == "context_precision":
                scores = []
                for s in samples:
                    question_terms = set(s.question)
                    context_hits = sum(
                        1 for ctx in s.contexts
                        if any(t in ctx for t in question_terms if t.strip())
                    )
                    precision = context_hits / max(len(s.contexts), 1)
                    scores.append(precision)
                avg_score = sum(scores) / max(len(scores), 1)
                report.metrics.append(EvalMetric(
                    metric=metric_name,
                    score=round(avg_score, 4),
                    description="启发式上下文精度（关键词重叠）",
                ))

            elif metric_name == "answer_relevance":
                scores = []
                for s in samples:
                    # 简单启发式：更长且更多样的答案往往更相关
                    if s.answer:
                        unique_chars = len(set(s.answer))
                        total_chars = max(len(s.answer), 1)
                        diversity = unique_chars / total_chars
                        sigmoid_len = min(len(s.answer) / (len(s.answer) + 100), 1.0)
                        scores.append(0.5 * diversity + 0.5 * sigmoid_len)
                    else:
                        scores.append(0.0)
                avg_score = sum(scores) / max(len(scores), 1)
                report.metrics.append(EvalMetric(
                    metric=metric_name,
                    score=round(avg_score, 4),
                    description="启发式答案相关性（多样性 + 长度 sigmoid）",
                ))

            elif metric_name == "faithfulness":
                scores = []
                for s in samples:
                    if not s.answer or not s.contexts:
                        scores.append(0.0)
                    else:
                        context_text = " ".join(s.contexts)
                        answer_sentences = s.answer.replace("。", ".").split(".")
                        supported = sum(
                            1 for sent in answer_sentences
                            if any(w in context_text for w in sent[:20] if len(w) > 1)
                        )
                        faithfulness = supported / max(len(answer_sentences), 1)
                        scores.append(faithfulness)
                avg_score = sum(scores) / max(len(scores), 1)
                report.metrics.append(EvalMetric(
                    metric=metric_name,
                    score=round(avg_score, 4),
                    description="启发式忠实度（上下文句子重叠）",
                ))

            elif metric_name == "context_recall":
                scores = []
                for s in samples:
                    if not s.ground_truth or not s.contexts:
                        scores.append(0.5)
                    else:
                        context_text = " ".join(s.contexts)
                        gt_terms = set(s.ground_truth) - set("，。、；：""''！？ ")
                        hits = sum(1 for t in gt_terms if t in context_text)
                        recall = hits / max(len(gt_terms), 1)
                        scores.append(recall)
                avg_score = sum(scores) / max(len(scores), 1)
                report.metrics.append(EvalMetric(
                    metric=metric_name,
                    score=round(avg_score, 4),
                    description="启发式上下文召回率（与标准答案术语重叠）",
                ))

            elif metric_name == "answer_correctness":
                scores = []
                for s in samples:
                    if not s.ground_truth:
                        scores.append(0.5)
                    else:
                        # 与标准答案的简单重叠
                        gt_chars = set(s.ground_truth)
                        ans_chars = set(s.answer)
                        overlap = len(gt_chars & ans_chars)
                        union = len(gt_chars | ans_chars)
                        correctness = overlap / max(union, 1)
                        scores.append(correctness)
                avg_score = sum(scores) / max(len(scores), 1)
                report.metrics.append(EvalMetric(
                    metric=metric_name,
                    score=round(avg_score, 4),
                    description="启发式答案正确性（与标准答案的字符重叠）",
                ))

        return report

    @staticmethod
    def _metric_description(metric_name: str) -> str:
        """各指标的人类可读描述。"""
        descriptions = {
            "faithfulness": "生成答案中的声明是否被检索上下文所支持",
            "answer_relevance": "生成答案与问题的相关程度",
            "context_precision": "相关文档是否排在检索结果前列",
            "context_recall": "所有相关文档是否都被检索到",
            "answer_correctness": "生成答案与标准答案的准确度对比",
        }
        return descriptions.get(metric_name, "")

    # ---- 测试集加载 ----

    async def _load_test_set(
        self,
        test_set_id: Optional[str] = None,
        sample_limit: int = 100,
    ) -> list[EvalSample]:
        """加载评估测试样本。

        尝试从 data 目录加载，如果不存在则返回内置样本。
        """
        # 尝试从文件加载
        data_dir = Path("data/knowledge")
        test_file = data_dir / f"test_set_{test_set_id}.json" if test_set_id else data_dir / "test_set.json"

        if test_file.exists():
            try:
                with open(test_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                samples = data.get("samples", [])
                return [
                    EvalSample(
                        question=s.get("question", ""),
                        ground_truth=s.get("ground_truth", ""),
                        contexts=s.get("contexts", []),
                    )
                    for s in samples[:sample_limit]
                ]
            except Exception as e:
                logger.warning("加载测试集文件失败: %s", e)

        # Built-in minimal test samples (Chinese legal Q&A)
        built_in = [
            EvalSample(
                question="违约金过高如何认定？",
                ground_truth="根据《民法典》第585条，违约金过分高于造成的损失的，人民法院或者仲裁机构可以根据当事人的请求予以适当减少。通常违约金超过实际损失30%的，可以认定为过高。",
            ),
            EvalSample(
                question="合同中约定的仲裁条款需要包含哪些内容？",
                ground_truth="根据《仲裁法》第16条，仲裁协议应当具有请求仲裁的意思表示、仲裁事项和选定的仲裁委员会。",
            ),
            EvalSample(
                question="保密条款的期限应该如何约定？",
                ground_truth="保密义务期限应合理设定，一般为合同有效期内及合同终止后2-5年。永久保密条款在实践中可能被法院认定为不合理。",
            ),
            EvalSample(
                question="竞业限制的最长期限是多少？",
                ground_truth="根据《劳动合同法》第24条，竞业限制的期限不得超过二年。",
            ),
            EvalSample(
                question="不可抗力条款是否必须包含在合同中？",
                ground_truth="不可抗力条款不是合同的法定必备条款，但建议包含。根据《民法典》第180条，不可抗力是法定免责事由，即使未约定也可依法主张。",
            ),
        ]

        return built_in[:sample_limit]

    # ---- 获取结果 ----

    async def get_results(self, run_id: str) -> Optional[EvalReport]:
        """根据运行 ID 检索之前的评估结果。"""
        return self._results.get(run_id)
