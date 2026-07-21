"""
FastAPI dependencies for injecting core services and clients.

All singleton services (loaded at startup via lifespan) are accessed
via ``request.app.state``. Database sessions use the standard generator pattern.
"""

from typing import AsyncGenerator, Optional

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.database import get_db


# ---- Database ----

async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Provide an async database session (committed on success, rolled back on failure)."""
    async for session in get_db():
        yield session


# ---- Core Clients (from app.state, initialized at startup) ----

def _get_from_state(request: Request, name: str):
    """Get a service/client from app.state, or raise if not initialized."""
    svc = getattr(request.app.state, name, None)
    if svc is None:
        raise RuntimeError(
            f"Service '{name}' is not initialized. Check application lifespan."
        )
    return svc


def get_redis(request: Request):
    return _get_from_state(request, "redis")

def get_milvus(request: Request):
    return _get_from_state(request, "milvus")

def get_llm(request: Request):
    return _get_from_state(request, "llm")

def get_embedding_service(request: Request):
    return _get_from_state(request, "embedding_service")

def get_reranker(request: Request):
    return _get_from_state(request, "reranker")

def get_intent_recognizer(request: Request):
    return _get_from_state(request, "intent_recognizer")

def get_risk_engine(request: Request):
    return _get_from_state(request, "risk_engine")

def get_contract_parser(request: Request):
    return _get_from_state(request, "contract_parser")

def get_retriever(request: Request):
    return _get_from_state(request, "retriever")

def get_qa_service(request: Request):
    return _get_from_state(request, "qa_service")

def get_evaluator(request: Request):
    return _get_from_state(request, "evaluator")

def get_knowledge_ingestion(request: Request):
    return _get_from_state(request, "knowledge_ingestion")
