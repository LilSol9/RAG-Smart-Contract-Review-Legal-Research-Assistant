"""
异步 Redis 客户端，支持连接池和缓存工具。

提供：
- RedisClient 类，封装 redis.asyncio.Redis
- Cache-aside 模式辅助函数（get_or_set）
- 用于服务方法的 @cached 装饰器
"""

import hashlib
import json
import logging
from functools import wraps
from typing import Any, Callable, Optional

import redis.asyncio as aioredis

from config.settings import settings

logger = logging.getLogger(__name__)


class RedisClient:
    """带连接池的异步 Redis 客户端。"""

    def __init__(self):
        self._pool: Optional[aioredis.ConnectionPool] = None
        self._client: Optional[aioredis.Redis] = None

    async def connect(self):
        """创建连接池和客户端。"""
        self._pool = aioredis.ConnectionPool.from_url(
            settings.redis.url,
            max_connections=settings.redis.max_connections,
            socket_timeout=settings.redis.socket_timeout,
            socket_connect_timeout=settings.redis.socket_connect_timeout,
            decode_responses=True,
        )
        self._client = aioredis.Redis(connection_pool=self._pool)
        # 测试连接性
        await self._client.ping()
        logger.info("Redis 已连接：%s", settings.redis.url)

    async def disconnect(self):
        """关闭所有连接。"""
        if self._client:
            await self._client.close()
        if self._pool:
            await self._pool.disconnect()
        logger.info("Redis 已断开连接。")

    @property
    def client(self) -> aioredis.Redis:
        if self._client is None:
            raise RuntimeError("RedisClient 尚未连接，请先调用 connect()。")
        return self._client

    # ---- 基本操作 ----

    async def get(self, key: str) -> Optional[Any]:
        """获取并反序列化缓存值。"""
        try:
            value = await self.client.get(key)
            if value is None:
                return None
            return json.loads(value)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning("Redis GET 错误 key=%s：%s", key, e)
            return None

    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """序列化并缓存一个值，可选设置 TTL。"""
        try:
            serialized = json.dumps(value, ensure_ascii=False, default=str)
            await self.client.set(key, serialized, ex=ttl)
            return True
        except Exception as e:
            logger.warning("Redis SET 错误 key=%s：%s", key, e)
            return False

    async def delete(self, key: str) -> bool:
        """删除一个缓存键。"""
        try:
            await self.client.delete(key)
            return True
        except Exception as e:
            logger.warning("Redis DELETE 错误 key=%s：%s", key, e)
            return False

    async def exists(self, key: str) -> bool:
        """检查键是否存在。"""
        try:
            return bool(await self.client.exists(key))
        except Exception as e:
            logger.warning("Redis EXISTS 错误 key=%s：%s", key, e)
            return False

    # ---- Cache-aside 模式 ----

    async def get_or_set(
        self,
        key: str,
        ttl: int,
        factory: Callable[[], Any],
    ) -> Any:
        """Cache-aside 模式：从缓存获取，若缓存未命中则计算并存储。

        参数：
            key: Redis 缓存键。
            ttl: 以秒为单位的生存时间。
            factory: 在缓存未命中时产生值的异步或同步可调用对象。

        返回：
            缓存或计算出的值。
        """
        # 尝试从缓存获取
        cached = await self.get(key)
        if cached is not None:
            return cached

        # 计算
        import asyncio

        if asyncio.iscoroutinefunction(factory):
            value = await factory()
        else:
            value = factory()

        # 存储
        if value is not None:
            await self.set(key, value, ttl)

        return value

    # ---- 健康检查 ----

    async def ping(self) -> bool:
        """健康检查：验证 Redis 连接性。"""
        try:
            return await self.client.ping()
        except Exception:
            return False


def cached(
    ttl: int,
    prefix: str = "",
    key_builder: Optional[Callable[..., str]] = None,
):
    """装饰器：将异步方法的返回值缓存到 Redis 中。

    被装饰的方法必须属于一个拥有 ``redis`` 属性（RedisClient 实例）的类。

    参数：
        ttl: 以秒为单位的缓存 TTL。
        prefix: 键前缀（例如 "qa"、"legal"）。
        key_builder: 可选的可调用对象，接收 (*args, **kwargs) 并返回缓存键后缀。
                     默认为参数字符串表示的 SHA-256 哈希值。

    用法：
        class QAService:
            def __init__(self, redis: RedisClient):
                self.redis = redis

            @cached(ttl=3600, prefix="qa")
            async def ask(self, question: str) -> dict:
                ...
    """

    def decorator(func):
        @wraps(func)
        async def wrapper(self, *args, **kwargs):
            redis_client: RedisClient = getattr(self, "redis", None)
            if redis_client is None:
                return await func(self, *args, **kwargs)

            # 构建缓存键
            if key_builder:
                suffix = key_builder(*args, **kwargs)
            else:
                raw = json.dumps(args, sort_keys=True, default=str)
                suffix = hashlib.sha256(raw.encode()).hexdigest()[:16]

            cache_key = f"{prefix}:{suffix}" if prefix else suffix

            async def compute():
                return await func(self, *args, **kwargs)

            return await redis_client.get_or_set(cache_key, ttl, compute)

        return wrapper

    return decorator
