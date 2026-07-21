"""Pytest fixtures for unit and integration tests."""

import asyncio
import os
import sys
from typing import AsyncGenerator

import pytest
import pytest_asyncio

# Ensure project root on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="session")
def event_loop():
    """Create a session-scoped event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator:
    """Provide a test database session (uses in-memory SQLite fallback)."""
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

    # Use SQLite for tests
    test_engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )

    from src.models.base import Base

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    test_session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)

    async with test_session_factory() as session:
        yield session

    await test_engine.dispose()


@pytest.fixture
def sample_contract_text() -> str:
    """Provide a sample Chinese contract text for testing."""
    return """
合同书

甲方：北京科技有限公司
乙方：上海信息技术有限公司

第一条 项目内容
甲方委托乙方开发智能合同管理系统，具体功能需求详见附件一。

第二条 付款条款
项目总金额为人民币100万元。甲方应于合同签订后5个工作日内支付30%首付款，
项目验收合格后10个工作日内支付剩余70%。

第三条 违约责任
任何一方违反本合同约定，应向对方支付合同总金额20%的违约金。
违约金不足以弥补损失的，违约方还应赔偿实际损失。

第四条 保密条款
双方应对合作过程中知悉的对方商业秘密永久保密，不得向任何第三方披露。
违反保密义务的一方应赔偿对方全部损失。

第五条 争议解决
因本合同引起的争议，双方应协商解决。协商不成的，任何一方可以向有管辖权的
人民法院提起诉讼，也可以向仲裁机构申请仲裁。

第六条 知识产权
项目实施过程中产生的知识产权归甲方所有。

甲方（盖章）：              乙方（盖章）：
日期：2024年1月15日        日期：2024年1月15日
"""


@pytest.fixture
def sample_legal_query() -> str:
    """Sample legal Q&A query."""
    return "违约金超过合同金额的30%是否合法？"


@pytest.fixture
def mock_redis_client(mocker):
    """Mock Redis client for unit tests."""
    mock = mocker.patch("src.core.redis_client.RedisClient")
    instance = mock.return_value
    instance.get.return_value = None
    instance.set.return_value = True
    instance.ping.return_value = True
    return instance
