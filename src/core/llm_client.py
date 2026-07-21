"""
用于 GLM-5 的异步 LLM 客户端（智谱 AI API，兼容 OpenAI 接口）。

提供：
- LLMClient：带重试逻辑的异步聊天补全
- 流式输出支持
- Token 数量估算
"""

import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Optional

import httpx

from config.settings import settings
from src.core.exceptions import (
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMTokenLimitError,
)

logger = logging.getLogger(__name__)


class LLMClient:
    """用于 GLM-5 的异步 HTTP 客户端（智谱 AI API，兼容 OpenAI 接口）。"""

    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None
        self._base_url = settings.llm.api_base.rstrip("/")
        self._api_key = settings.llm.api_key
        self._model = settings.llm.model
        self._max_tokens = settings.llm.max_tokens
        self._temperature = settings.llm.temperature
        self._timeout = settings.llm.timeout
        self._max_retries = settings.llm.max_retries

    async def connect(self):
        """初始化 HTTP 客户端会话。"""
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(self._timeout),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        logger.info("LLM 客户端已初始化：model=%s", self._model)

    async def disconnect(self):
        """关闭 HTTP 客户端会话。"""
        if self._client:
            await self._client.aclose()
        logger.info("LLM 客户端已断开连接。")

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("LLMClient 尚未连接，请先调用 connect()。")
        return self._client

    # ---- 聊天补全 ----

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs,
    ) -> str:
        """发送聊天补全请求。

        参数：
            messages: {"role": ..., "content": ...} 字典列表。
            temperature: 控制随机性（默认来自配置）。
            max_tokens: 回复中的最大 token 数（默认来自配置）。
            stream: 是否使用流式输出。
            **kwargs: 额外的 API 参数。

        返回：
            模型的回复文本。
        """
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self._temperature,
            "max_tokens": max_tokens or self._max_tokens,
            "stream": stream,
            **kwargs,
        }

        for attempt in range(1, self._max_retries + 1):
            try:
                response = await self.client.post(
                    "/chat/completions",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]

            except httpx.TimeoutException:
                if attempt < self._max_retries:
                    wait = 2 ** attempt
                    logger.warning("LLM 超时，%d 秒后重试（第 %d/%d 次尝试）",
                                   wait, attempt, self._max_retries)
                    await asyncio.sleep(wait)
                    continue
                raise LLMTimeoutError(f"LLM 请求在 {self._max_retries} 次尝试后超时。")

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    if attempt < self._max_retries:
                        wait = 5 * (2 ** attempt)
                        logger.warning("LLM 限流，%d 秒后重试", wait)
                        await asyncio.sleep(wait)
                        continue
                    raise LLMRateLimitError("LLM 请求频率超限。")
                elif e.response.status_code == 413:
                    raise LLMTokenLimitError("输入超过了模型的 token 限制。")
                else:
                    if attempt < self._max_retries:
                        wait = 2 ** attempt
                        await asyncio.sleep(wait)
                        continue
                    raise LLMError(
                        f"LLM API 错误（status={e.response.status_code}）：{e.response.text[:500]}"
                    )

            except httpx.RequestError as e:
                if attempt < self._max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise LLMError(f"LLM 请求失败：{e}")

        raise LLMError("LLM 请求超过最大重试次数。")

    # ---- 流式聊天 ----

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """流式输出聊天补全响应。

        参数：
            messages: {"role": ..., "content": ...} 字典列表。
            temperature: 控制随机性。
            max_tokens: 回复中的最大 token 数。

        生成：
            逐块输出的文本片段。
        """
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self._temperature,
            "max_tokens": max_tokens or self._max_tokens,
            "stream": True,
            **kwargs,
        }

        try:
            async with self.client.stream(
                "POST",
                "/chat/completions",
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            delta = data["choices"][0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                yield content
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue
        except httpx.TimeoutException:
            raise LLMTimeoutError("LLM 流式请求超时。")
        except httpx.HTTPStatusError as e:
            raise LLMError(f"LLM 流式输出错误：{e.response.status_code}")

    # ---- Token 估算 ----

    def estimate_tokens(self, text: str) -> int:
        """估算文本字符串的 token 数量。

        粗略估算：每个中文字符约 1.5 个 token，每个英文单词约 1 个 token。
        如需精确计数，请使用模型对应的 tiktoken 分词器。
        """
        try:
            import tiktoken

            try:
                enc = tiktoken.encoding_for_model(self._model)
            except KeyError:
                enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except ImportError:
            # 回退方案：粗略估算
            chinese_chars = sum(1 for c in text if "一" <= c <= "鿿")
            english_words = len(text.split()) - chinese_chars
            return int(chinese_chars * 1.5 + english_words * 1.3)

    # ---- 健康检查 ----

    async def ping(self) -> bool:
        """健康检查：验证 API 连接性（轻量级）。"""
        try:
            response = await self.client.get("/models")
            return response.status_code == 200
        except Exception:
            return False
