"""SQLAlchemy ORM models.

Import all models here so they register with Base.metadata
for table creation and migrations.
"""

from src.models.base import Base, TimestampMixin, UUIDMixin
from src.models.knowledge import KnowledgeArticle, KnowledgeChunk
from src.models.contract import Contract, ContractClause
from src.models.review import ReviewTask, RiskFinding
from src.models.query import QueryLog, IntentTrainingSample

__all__ = [
    "Base",
    "TimestampMixin",
    "UUIDMixin",
    "KnowledgeArticle",
    "KnowledgeChunk",
    "Contract",
    "ContractClause",
    "ReviewTask",
    "RiskFinding",
    "QueryLog",
    "IntentTrainingSample",
]
