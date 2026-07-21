"""
Q&A 服务 —— 主导编排层。

串联以下模块：
1. 意图识别 → 将用户查询分类
2. 渐进式检索 → 缓存/精确匹配/向量搜索/重排序
3. CoT 提示构建 → 构造链式思考法律提示词
4. LLM 生成 → GLM-5 答案生成
5. 缓存与日志 → 存储结果、记录分析日志
"""

import asyncio
import hashlib
import json
import logging
import time
from typing import Any, AsyncGenerator, Optional

from config.settings import settings

logger = logging.getLogger(__name__)


class QAService:
    """法律 Q&A 管线的编排器。"""

    def __init__(self):
        self._top_k = settings.retrieval.top_k

    # ---- 主导问答方法 ----

    async def ask(
        self,
        question: str,
        session_id: str = "default",
        top_k: int = 5,
        use_cache: bool = True,
        include_sources: bool = True,
        intent_recognizer=None,
        retriever=None,
        llm_client=None,
        redis=None,
        db=None,
        milvus_client=None,
        embedding_service=None,
        reranker=None,
    ) -> dict[str, Any]:
        """端到端处理法律 Q&A 查询。

        流程: 识别意图 → 检索上下文 → 构建提示 → 生成答案 → 缓存 → 记录日志
        """
        start = time.perf_counter()

        # 1. 意图识别
        intent_label = "legal_retrieval"
        confidence = 0.5
        prompt_template = "cot_legal_qa"

        if intent_recognizer is not None:
            try:
                intent_result = await intent_recognizer.classify(question)
                intent_label = intent_result.label
                confidence = intent_result.confidence
                prompt_template = intent_result.prompt_template
            except Exception as e:
                logger.warning("意图识别失败，使用默认值: %s", e)

        # 2. 渐进式检索
        retrieval_result = None
        if retriever is not None:
            try:
                retrieval_result = await retriever.retrieve(
                    query=question,
                    intent_label=intent_label,
                    top_k=top_k,
                    use_cache=use_cache,
                    redis=redis,
                    db=db,
                    milvus_client=milvus_client,
                    embedding_service=embedding_service,
                    reranker=reranker,
                )
            except Exception as e:
                logger.error("检索失败: %s", e)
                retrieval_result = None

        # 如果检索到缓存结果，直接返回
        if retrieval_result and retrieval_result.from_cache:
            cached_response = retrieval_result.docs
            if isinstance(cached_response, list):
                # docs 为来源项；仍需生成答案
                pass
            elif isinstance(cached_response, dict) and "answer" in cached_response:
                return {
                    **cached_response,
                    "cached": True,
                }

        # 3. 根据检索到的文档构建上下文
        source_docs = retrieval_result.docs if retrieval_result else []
        context_text = self._build_context(source_docs)

        # 4. 构建 CoT 提示
        prompt_messages = self._build_prompt(
            question=question,
            intent=intent_label,
            context=context_text,
            sources=source_docs,
            template_name=prompt_template,
        )

        # 5. LLM 生成
        answer = "抱歉，AI模型暂时不可用。以下是检索到的相关法律文献，供您参考。"
        llm_tokens = 0
        if llm_client is not None:
            try:
                answer = await llm_client.chat(
                    messages=prompt_messages,
                    temperature=0.3,
                )
                llm_tokens = llm_client.estimate_tokens(
                    json.dumps(prompt_messages, ensure_ascii=False) + answer
                )
            except Exception as e:
                logger.error("LLM 生成失败: %s", e)
                if source_docs:
                    answer = "AI模型暂时不可用。以下是根据检索到的相关法律文献的参考信息：\n\n" + context_text[:2000]
                else:
                    answer = "抱歉，AI模型暂时不可用，且未能检索到相关法律文献。请稍后重试。"

        # 6. 构建响应
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        retrieval_path = retrieval_result.path if retrieval_result else "llm_only"

        response = {
            "answer": answer,
            "intent": intent_label,
            "retrieval_path": retrieval_path,
            "sources": [
                {
                    "doc_id": d.get("doc_id", ""),
                    "title": d.get("title", ""),
                    "chunk_text": d.get("chunk_text", ""),
                    "relevance_score": d.get("score", 0.0),
                    "category": d.get("category", ""),
                    "chunk_index": d.get("chunk_index", 0),
                }
                for d in (source_docs[:top_k] if include_sources else [])
            ],
            "confidence": confidence,
            "response_time_ms": elapsed_ms,
            "cached": False,
        }

        # 7. 缓存响应
        if redis is not None and (retrieval_result is None or not retrieval_result.from_cache):
            try:
                qh = hashlib.sha256(question.encode()).hexdigest()
                await redis.set(f"qa:{qh}", response, ttl=settings.cache.qa_ttl_seconds)
            except Exception:
                pass

        # 8. 记录到 QueryLog
        if db is not None:
            await self._log_query(
                db=db,
                session_id=session_id,
                query_text=question,
                intent=intent_label,
                retrieval_path=retrieval_path,
                cached=False,
                response_time_ms=elapsed_ms,
                doc_count=len(source_docs),
                llm_tokens=llm_tokens,
            )

        return response

    # ---- 流式问答 ----

    async def stream(
        self,
        question: str,
        session_id: str = "default",
        top_k: int = 5,
        use_cache: bool = True,
        intent_recognizer=None,
        retriever=None,
        llm_client=None,
        redis=None,
        db=None,
        milvus_client=None,
        embedding_service=None,
        reranker=None,
    ) -> AsyncGenerator[str, None]:
        """通过 SSE 流式返回法律 Q&A 响应。

        与 ask() 使用相同管线，但以分块方式流式传输 LLM 响应。
        """
        # 1. 意图识别
        intent_label = "legal_retrieval"
        if intent_recognizer is not None:
            try:
                intent_result = await intent_recognizer.classify(question)
                intent_label = intent_result.label
            except Exception:
                pass

        # 2. 检索
        source_docs = []
        if retriever is not None:
            try:
                result = await retriever.retrieve(
                    query=question,
                    intent_label=intent_label,
                    top_k=top_k,
                    use_cache=use_cache,
                    redis=redis,
                    db=db,
                    milvus_client=milvus_client,
                    embedding_service=embedding_service,
                    reranker=reranker,
                )
                source_docs = result.docs
            except Exception:
                pass

        # 3. 构建上下文
        context_text = self._build_context(source_docs)

        # 4. 构建提示
        prompt_messages = self._build_prompt(
            question=question,
            intent=intent_label,
            context=context_text,
            sources=source_docs,
        )

        # 5. 流式传输 LLM 响应
        if llm_client is not None:
            try:
                async for chunk in llm_client.chat_stream(prompt_messages, temperature=0.3):
                    yield chunk
            except Exception as e:
                logger.error("LLM 流式输出失败: %s", e)
                yield "\n\n[AI模型响应中断，请重试。]"
        else:
            yield "抱歉，AI模型不可用。"

    # ---- 提示构建 ----

    def _build_prompt(
        self,
        question: str,
        intent: str,
        context: str,
        sources: list[dict],
        template_name: str = "cot_legal_qa",
    ) -> list[dict[str, str]]:
        """为 LLM 构建 CoT 提示消息。

        使用带有法律角色的系统提示和包含上下文的用户提示。
        """
        system_prompt = (
            "你是一位资深中国法律顾问，拥有20年法律实务经验。你的职责是：\n"
            "1. 基于提供的法律文献，进行逐步推理分析\n"
            "2. 每个结论都要引用具体的法律条文作为依据\n"
            "3. 如果检索材料不足以完全回答问题，请明确指出\n"
            "4. 使用专业但清晰的语言，便于非专业人士理解\n"
            "5. 在回答中引用法条时，注明法律名称和条款编号"
        )

        user_prompt = (
            f"## 用户问题\n{question}\n\n"
            f"## 用户意图\n{intent}\n\n"
        )

        if context:
            user_prompt += (
                f"## 检索到的相关法律文献\n{context}\n\n"
                f"## 请基于以上文献，按照以下步骤推理：\n"
                f"1. 识别问题涉及的法律领域和核心争议点\n"
                f"2. 逐一分析检索到的相关法律条文对当前问题的适用性\n"
                f"3. 综合以上分析，给出最终的法律意见\n"
                f"4. 在每个结论后注明引用的法律依据\n\n"
                f"## 如果上述文献不足以完全回答问题，请明确说明，并建议进一步咨询的方向。"
            )
        else:
            user_prompt += (
                "（未能检索到相关法律文献，请基于你的一般法律知识回答，"
                "并提示用户这仅是一般性参考，建议查阅具体法条或咨询专业律师。）"
            )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _build_context(self, docs: list[dict]) -> str:
        """根据检索到的文档构建格式化的上下文字符串。"""
        if not docs:
            return ""

        parts = []
        for i, doc in enumerate(docs):
            title = doc.get("title", "未知文献")
            category = doc.get("category", "")
            chunk_text = doc.get("chunk_text", "")
            score = doc.get("score", 0.0)

            cat_label = {"law": "法律", "regulation": "法规",
                         "judicial_interpretation": "司法解释",
                         "template": "合同模板", "qa": "常见问答"}.get(category, category)

            parts.append(
                f"[文献{i + 1}] {title}（{cat_label}，相关度: {score:.2f}）\n"
                f"{chunk_text}\n"
            )

        return "\n---\n".join(parts)

    # ---- 查询日志记录 ----

    async def _log_query(
        self,
        db,
        session_id: str,
        query_text: str,
        intent: str,
        retrieval_path: str,
        cached: bool,
        response_time_ms: int,
        doc_count: int,
        llm_tokens: int,
    ):
        """将查询持久化到 QueryLog 表以供分析。"""
        try:
            import uuid
            from src.models.query import QueryLog

            log_entry = QueryLog(
                id=str(uuid.uuid4()),
                session_id=session_id,
                query_text=query_text,
                intent=intent,
                retrieval_path=retrieval_path,
                cached=cached,
                response_time_ms=response_time_ms,
                retrieved_doc_count=doc_count,
                llm_tokens_used=llm_tokens,
                error_occurred=False,
            )
            db.add(log_entry)
        except Exception as e:
            logger.warning("记录查询日志失败: %s", e)
