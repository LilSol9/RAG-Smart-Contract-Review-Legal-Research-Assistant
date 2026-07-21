"""
用于 MySQL 的异步 SQLAlchemy 引擎与会话管理。

提供：
- 带连接池的异步引擎
- AsyncSession 工厂
- 用于会话注入的 FastAPI 依赖项
- 数据表创建工具
"""

import logging
from typing import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from config.settings import settings
from src.core.exceptions import DatabaseConnectionError

logger = logging.getLogger(__name__)

# 创建异步引擎
engine = create_async_engine(
    settings.db.url,
    echo=settings.debug,
    pool_size=settings.db.pool_size,
    max_overflow=settings.db.max_overflow,
    pool_recycle=settings.db.pool_recycle,
    pool_pre_ping=settings.db.pool_pre_ping,
    connect_args={
        "charset": "utf8mb4",
    },
)

# 会话工厂
async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI 依赖项：生成一个异步数据库会话。

    用法：
        @app.get("/items")
        async def list_items(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def check_db_connection() -> bool:
    """健康检查：验证数据库连接性。"""
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            return True
    except Exception as e:
        logger.error("数据库健康检查失败：%s", e)
        return False


async def create_tables():
    """从 SQLAlchemy 模型创建所有数据表（仅开发环境；生产环境请使用 Alembic）。"""
    from src.models.base import Base

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # 为 knowledge_chunks 添加 ngram 全文索引（ORM 不支持声明 ngram parser）
        try:
            await conn.execute(text(
                "CREATE FULLTEXT INDEX IF NOT EXISTS ft_chunk_text "
                "ON knowledge_chunks (chunk_text) WITH PARSER ngram"
            ))
        except Exception:
            pass  # 索引可能已存在或数据库不支持
    logger.info("数据库表创建成功。")


async def dispose_engine():
    """关闭数据库引擎并释放连接。"""
    await engine.dispose()
    logger.info("数据库引擎已释放。")
