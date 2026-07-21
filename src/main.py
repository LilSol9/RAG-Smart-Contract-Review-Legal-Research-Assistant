"""
FastAPI 应用工厂，含生命周期管理。

核心职责：
- 在启动时初始化所有单例服务（ML 模型、数据库连接池、缓存）
- 优雅关闭连接
- 注册中间件和异常处理器
- 挂载 API 路由
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI

from config.settings import settings
from src.api.router import api_router
from src.core.database import engine, create_tables, dispose_engine
from src.core.exceptions import AppError
from src.core.middleware import (
    RequestIdMiddleware,
    TimingMiddleware,
    CacheHeadersMiddleware,
    app_error_handler,
    generic_exception_handler,
)
from src.utils.logger import setup_logging
from src.utils.metrics import APP_INFO

# 初始化日志
setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """应用生命周期：启动与关闭。

    启动阶段：
    1. 创建数据库表（开发便利）
    2. 连接 Redis
    3. 连接 Milvus
    4. 初始化 LLM 客户端
    5. 加载 ML 模型（BGE-M3、BGE-Reranker、BERT 意图分类器）—— 延迟/可选
    6. 装配服务单例

    关闭阶段：
    1. 断开 Redis、Milvus、LLM 客户端连接
    2. 释放数据库引擎
    """
    logger.info("=" * 60)
    logger.info("正在启动 %s v%s", settings.app_name, settings.app_version)
    logger.info("=" * 60)

    # ---- 核心基础设施 ----

    # 数据库表（开发模式）
    if settings.debug:
        await create_tables()

    # Redis
    from src.core.redis_client import RedisClient

    redis_client = RedisClient()
    try:
        await redis_client.connect()
        app.state.redis = redis_client
        logger.info("[OK] Redis 已连接")
    except Exception as e:
        logger.warning("Redis 不可用: %s —— 以降级模式继续运行", e)
        app.state.redis = RedisClient()  # 占位对象（各请求独立优雅降级）

    # Milvus
    from src.core.milvus_client import MilvusClient

    milvus_client = MilvusClient()
    try:
        await milvus_client.connect()
        app.state.milvus = milvus_client
        logger.info("[OK] Milvus 已连接")
    except Exception as e:
        logger.warning("Milvus 不可用: %s —— 以降级模式继续运行", e)
        app.state.milvus = MilvusClient()

    # LLM 客户端
    from src.core.llm_client import LLMClient

    llm_client = LLMClient()
    try:
        await llm_client.connect()
        app.state.llm = llm_client
        logger.info("[OK] LLM 客户端已初始化")
    except Exception as e:
        logger.warning("LLM 客户端初始化失败: %s", e)
        app.state.llm = LLMClient()

    # ---- ML 模型（延迟初始化：仅当服务可用时加载）----

    # Embedding 服务（BGE-M3）
    app.state.embedding_service = None
    try:
        from src.services.embedding import EmbeddingService

        embedding_svc = EmbeddingService()
        await embedding_svc.initialize()
        app.state.embedding_service = embedding_svc
        logger.info("[OK] Embedding 服务已加载（BGE-M3）")
    except Exception as e:
        logger.warning("Embedding 服务未加载: %s", e)

    # Reranker（BGE-Reranker）
    app.state.reranker = None
    try:
        from src.services.reranker import RerankerService

        reranker_svc = RerankerService()
        await reranker_svc.initialize()
        app.state.reranker = reranker_svc
        logger.info("[OK] Reranker 已加载（BGE-Reranker）")
    except Exception as e:
        logger.warning("Reranker 未加载: %s", e)

    # 意图识别器（BERT）
    app.state.intent_recognizer = None
    try:
        from src.services.intent_recognizer import IntentRecognizer

        intent_svc = IntentRecognizer()
        await intent_svc.initialize()
        app.state.intent_recognizer = intent_svc
        logger.info("[OK] 意图识别器已加载（BERT）")
    except Exception as e:
        logger.warning("意图识别器未加载，使用关键词回退方案: %s", e)

    # ---- 服务组合 ----

    # 风险引擎
    try:
        from src.services.risk_engine import RiskRuleEngine

        risk_engine_svc = RiskRuleEngine()
        await risk_engine_svc.initialize()
        app.state.risk_engine = risk_engine_svc
        logger.info("[OK] 风险引擎已加载")
    except Exception as e:
        logger.warning("风险引擎未加载: %s", e)
        app.state.risk_engine = None

    # 合同解析器
    app.state.contract_parser = None
    try:
        from src.services.contract_parser import ContractParser

        parser_svc = ContractParser()
        app.state.contract_parser = parser_svc
        logger.info("[OK] 合同解析器已初始化")
    except Exception as e:
        logger.warning("合同解析器未初始化: %s", e)

    # 知识入库管线
    app.state.knowledge_ingestion = None
    try:
        from src.services.knowledge_ingest import KnowledgeIngestionPipeline

        ingest_svc = KnowledgeIngestionPipeline()
        app.state.knowledge_ingestion = ingest_svc
        logger.info("[OK] 知识入库管线已初始化")
    except Exception as e:
        logger.warning("知识入库管线未初始化: %s", e)

    # 检索器
    app.state.retriever = None
    try:
        from src.services.retriever import ProgressiveRetriever

        retriever_svc = ProgressiveRetriever()
        app.state.retriever = retriever_svc
        logger.info("[OK] 检索器已初始化")
    except Exception as e:
        logger.warning("检索器未初始化: %s", e)

    # Q&A 服务
    app.state.qa_service = None
    try:
        from src.services.qa_service import QAService

        qa_svc = QAService()
        app.state.qa_service = qa_svc
        logger.info("[OK] Q&A 服务已初始化")
    except Exception as e:
        logger.warning("Q&A 服务未初始化: %s", e)

    # 评估器
    app.state.evaluator = None
    try:
        from src.services.evaluator import RAGASEvaluator

        eval_svc = RAGASEvaluator()
        app.state.evaluator = eval_svc
        logger.info("[OK] 评估器已初始化")
    except Exception as e:
        logger.warning("评估器未初始化: %s", e)

    # 设置应用信息指标
    APP_INFO.labels(version=settings.app_version).set(1)

    logger.info("=" * 60)
    logger.info("应用启动完成")
    logger.info("=" * 60)

    yield  # <-- 此处为应用运行期间

    # ---- 关闭阶段 ----
    logger.info("正在关闭...")

    if (redis_svc := getattr(app.state, "redis", None)):
        try:
            await redis_svc.disconnect()
        except Exception:
            pass

    if (milvus_svc := getattr(app.state, "milvus", None)):
        try:
            milvus_svc.disconnect()
        except Exception:
            pass

    if (llm_svc := getattr(app.state, "llm", None)):
        try:
            await llm_svc.disconnect()
        except Exception:
            pass

    await dispose_engine()
    logger.info("关闭完成。")


def create_app() -> FastAPI:
    """构建并配置 FastAPI 应用。"""
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        summary="智能合同审查与法律检索助手 —— 为企业法务和律师提供可追溯、可解释的合同审查与法律检索服务",
        description="基于 RAG 架构、混合检索与结构化规则引擎，支持多模态合同解析（PDF/扫描件/图片）、"
                    "法条精准检索、风险自动识别与修改建议生成。",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # 中间件（顺序重要：外层 → 内层）
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(TimingMiddleware)
    app.add_middleware(CacheHeadersMiddleware)

    # 异常处理器
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(Exception, generic_exception_handler)

    # API 路由
    app.include_router(api_router, prefix="/api/v1")

    # 前端页面
    from fastapi.responses import FileResponse
    import os

    static_dir = os.path.join(os.path.dirname(__file__), "..", "static")
    if os.path.isdir(static_dir):
        @app.get("/", tags=["前端页面"], summary="主页面")
        async def serve_frontend():
            return FileResponse(os.path.join(static_dir, "index.html"))

    return app


# 创建应用实例（供 uvicorn 使用）
app = create_app()
