"""Contract ORM models."""

from sqlalchemy import (
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.mysql import CHAR, MEDIUMTEXT
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base, TimestampMixin, UUIDMixin


class Contract(Base, UUIDMixin, TimestampMixin):
    """A contract document uploaded for review."""

    __tablename__ = "contracts"

    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    file_path: Mapped[str] = mapped_column(String(2048), nullable=False)
    file_type: Mapped[str] = mapped_column(
        Enum("pdf", "docx", "jpg", "png", "txt", name="file_type_enum"),
        nullable=False,
    )
    page_count: Mapped[int] = mapped_column(Integer, default=0)
    parsing_status: Mapped[str] = mapped_column(
        Enum("pending", "parsing", "parsed", "failed", name="parsing_status_enum"),
        default="pending",
    )
    clause_count: Mapped[int] = mapped_column(Integer, default=0)
    overall_risk_score: Mapped[float] = mapped_column(
        Float(asdecimal=True, decimal_return_scale=2), nullable=True
    )

    # Relationships
    clauses = relationship("ContractClause", back_populates="contract", cascade="all, delete-orphan")
    reviews = relationship("ReviewTask", back_populates="contract", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_parsing_status", "parsing_status"),
    )


class ContractClause(Base, UUIDMixin, TimestampMixin):
    """An extracted clause from a contract."""

    __tablename__ = "contract_clauses"

    contract_id: Mapped[str] = mapped_column(
        CHAR(36), ForeignKey("contracts.id", ondelete="CASCADE"), nullable=False
    )
    clause_type: Mapped[str] = mapped_column(String(128), nullable=True, index=True)
    section_number: Mapped[str] = mapped_column(String(32), nullable=True)
    title: Mapped[str] = mapped_column(String(512), nullable=True)
    clause_text: Mapped[str] = mapped_column(MEDIUMTEXT, nullable=False)
    position_start: Mapped[int] = mapped_column(Integer, nullable=True)
    position_end: Mapped[int] = mapped_column(Integer, nullable=True)

    # Relationships
    contract = relationship("Contract", back_populates="clauses")
    risk_findings = relationship("RiskFinding", back_populates="clause", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_contract", "contract_id"),
        Index("idx_clause_type", "clause_type"),
    )
