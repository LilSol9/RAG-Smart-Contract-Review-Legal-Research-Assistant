"""
Redis cache warming script.

Pre-populates Redis with hot legal articles and common queries
to achieve >95% cache hit rate for frequent lookups.

Usage:
    python scripts/warm_cache.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from src.core.database import async_session_factory
from src.core.redis_client import RedisClient


# 常见的法律热点查询——预加载到Redis中
HOT_QUERIES = [
    "违约金过高如何认定",
    "合同违约赔偿标准",
    "竞业限制期限规定",
    "保密协议期限多久合理",
    "不可抗力如何认定",
    "劳动合同解除赔偿标准",
    "知识产权归属如何约定",
    "仲裁条款如何约定才有效",
    "违约责任条款怎么写",
    "合同终止后保密义务是否继续",
    "民法典关于违约金的规定",
    "劳动合同法竞业限制条款",
    "工伤赔偿标准",
    "民间借贷利息上限",
    "房屋租赁合同注意事项",
    "公司股权转让流程",
    "商标侵权赔偿标准",
    "离婚财产分割原则",
    "继承法遗嘱效力",
    "合同纠纷诉讼时效",
]


async def warm_cache():
    """Pre-warm Redis with hot article data."""
    redis_client = RedisClient()
    await redis_client.connect()

    logger = __import__("logging").getLogger(__name__)

    try:
        # 1. Cache hot legal articles
        async with async_session_factory() as db:
            from sqlalchemy import select
            from src.models.knowledge import KnowledgeArticle

            result = await db.execute(
                select(KnowledgeArticle).limit(1000)
            )
            articles = result.scalars().all()

            cached_count = 0
            for article in articles:
                key = f"legal:{article.id}"
                data = {
                    "id": article.id,
                    "title": article.title,
                    "content": article.content[:5000],  # Truncate for cache
                    "category": article.category,
                }
                await redis_client.set(key, data, ttl=settings.cache.legal_article_ttl_seconds)
                cached_count += 1

            logger.info("Cached %d legal articles in Redis", cached_count)

        # 2. Pre-populate hot queries
        for query in HOT_QUERIES:
            from src.utils.hash_utils import query_hash

            qh = query_hash(query)
            # Don't cache the answer yet — just mark as "frequent"
            await redis_client.set(
                f"hot_query:{qh}",
                {"query": query, "frequency": 100},
                ttl=86400 * 7,  # 7 days
            )

        logger.info("Pre-loaded %d hot queries", len(HOT_QUERIES))

        # 3. Verify
        dbsize = await redis_client.client.dbsize()
        logger.info("Redis DBSIZE after warming: %d", dbsize)

    finally:
        await redis_client.disconnect()


if __name__ == "__main__":
    logging = __import__("logging")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    asyncio.run(warm_cache())
