"""Query logging and intent training data models."""

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.mysql import CHAR
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base, TimestampMixin, UUIDMixin


class QueryLog(Base, UUIDMixin, TimestampMixin):
    """Log of user queries for analytics and improvement."""

    __tablename__ = "query_logs"

    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[str] = mapped_column(String(64), nullable=True, index=True)
    retrieval_path: Mapped[str] = mapped_column(
        String(64), nullable=True,
        comment="cache, exact, vector_rerank, fallback",
    )
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    response_time_ms: Mapped[int] = mapped_column(Integer, default=0)
    retrieved_doc_count: Mapped[int] = mapped_column(Integer, default=0)
    llm_tokens_used: Mapped[int] = mapped_column(Integer, default=0)
    error_occurred: Mapped[bool] = mapped_column(Boolean, default=False)

    __table_args__ = (
        Index("idx_session", "session_id"),
        Index("idx_intent", "intent"),
        Index("idx_created_at", "created_at"),
    )


class IntentTrainingSample(Base, TimestampMixin):
    """Training data for intent classification (fine-tuning BERT)."""

    __tablename__ = "intent_training_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    intent_label: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(64), default="manual")

    __table_args__ = (
        Index("idx_label", "intent_label"),
    )
