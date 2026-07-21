"""Knowledge base ORM models."""

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.mysql import CHAR, MEDIUMTEXT
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base, TimestampMixin, UUIDMixin


class KnowledgeArticle(Base, UUIDMixin, TimestampMixin):
    """Legal knowledge article (law, regulation, interpretation, template, Q&A)."""

    __tablename__ = "knowledge_articles"

    title: Mapped[str] = mapped_column(String(1024), nullable=False)
    content: Mapped[str] = mapped_column(MEDIUMTEXT, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    category: Mapped[str] = mapped_column(
        String(128), nullable=False, index=True,
        comment="e.g. law, regulation, judicial_interpretation, template, qa",
    )
    source: Mapped[str] = mapped_column(String(512), nullable=True)
    publish_date: Mapped[str] = mapped_column(DateTime, nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)

    # Relationship
    chunks = relationship("KnowledgeChunk", back_populates="article", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_category", "category"),
        Index("idx_content_hash", "content_hash"),
        Index("idx_publish_date", "publish_date"),
    )


class KnowledgeChunk(Base, UUIDMixin, TimestampMixin):
    """A text chunk of a knowledge article."""

    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        Index("idx_article_chunk", "article_id", "chunk_index"),
        Index("idx_embedding_id", "embedding_id"),
        {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4", "mysql_collate": "utf8mb4_unicode_ci"},
    )

    article_id: Mapped[str] = mapped_column(
        CHAR(36), ForeignKey("knowledge_articles.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    chunk_text: Mapped[str] = mapped_column(MEDIUMTEXT, nullable=False)
    chunk_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_id: Mapped[int] = mapped_column(BigInteger, nullable=True, comment="Milvus auto-ID")

    # Relationship
    article = relationship("KnowledgeArticle", back_populates="chunks")
