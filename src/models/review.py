"""Review and risk finding ORM models."""

from sqlalchemy import (
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.mysql import CHAR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base, TimestampMixin, UUIDMixin


class ReviewTask(Base, UUIDMixin, TimestampMixin):
    """A contract review task (async processing)."""

    __tablename__ = "review_tasks"

    contract_id: Mapped[str] = mapped_column(
        CHAR(36), ForeignKey("contracts.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(
        Enum("queued", "running", "completed", "failed", name="review_status_enum"),
        default="queued",
    )
    reviewer_model: Mapped[str] = mapped_column(String(64), nullable=True)
    completion_time_ms: Mapped[int] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str] = mapped_column(Text, nullable=True)

    # Relationships
    contract = relationship("Contract", back_populates="reviews")
    findings = relationship("RiskFinding", back_populates="review", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_contract_review", "contract_id"),
    )


class RiskFinding(Base, UUIDMixin, TimestampMixin):
    """A specific risk finding for a contract clause."""

    __tablename__ = "risk_findings"

    review_id: Mapped[str] = mapped_column(
        CHAR(36), ForeignKey("review_tasks.id", ondelete="CASCADE"), nullable=False
    )
    clause_id: Mapped[str] = mapped_column(
        CHAR(36), ForeignKey("contract_clauses.id", ondelete="CASCADE"), nullable=False
    )
    risk_category: Mapped[str] = mapped_column(
        Enum(
            "breach_of_contract",
            "dispute_resolution",
            "payment_terms",
            "confidentiality",
            "non_compete",
            "liability",
            "ip",
            "force_majeure",
            "termination",
            "general",
            name="risk_category_enum",
        ),
        nullable=False,
    )
    risk_level: Mapped[str] = mapped_column(
        Enum("low", "medium", "high", "critical", name="risk_level_enum"),
        nullable=False,
    )
    rule_id: Mapped[str] = mapped_column(String(64), nullable=False)
    hit_reason: Mapped[str] = mapped_column(Text, nullable=True)
    risk_score: Mapped[float] = mapped_column(
        Float(asdecimal=True, decimal_return_scale=2), nullable=False
    )
    suggestion: Mapped[str] = mapped_column(Text, nullable=True)
    reference_article_ids: Mapped[dict] = mapped_column(JSON, nullable=True)

    # Relationships
    review = relationship("ReviewTask", back_populates="findings")
    clause = relationship("ContractClause", back_populates="risk_findings")

    __table_args__ = (
        Index("idx_review", "review_id"),
        Index("idx_risk_level", "risk_level"),
        Index("idx_risk_category", "risk_category"),
    )
