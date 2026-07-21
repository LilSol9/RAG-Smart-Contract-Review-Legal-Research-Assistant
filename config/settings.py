"""
Centralized configuration using Pydantic BaseSettings.
All values are read from environment variables with sensible defaults.

Usage:
    from config.settings import settings
    print(settings.db.url)
"""

from pathlib import Path
from typing import Optional, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """MySQL connection settings."""

    host: str = "localhost"
    port: int = 3306
    user: str = "legalai"
    password: str = ""  # 必须通过环境变量设置
    database: str = "legalai"
    pool_size: int = 20
    max_overflow: int = 10
    pool_recycle: int = 3600
    pool_pre_ping: bool = True

    @property
    def url(self) -> str:
        return (
            f"mysql+aiomysql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
            f"?charset=utf8mb4"
        )

    @property
    def sync_url(self) -> str:
        return (
            f"mysql+pymysql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
            f"?charset=utf8mb4"
        )


class RedisSettings(BaseSettings):
    """Redis connection settings."""

    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: Optional[str] = None
    max_connections: int = 50
    socket_timeout: int = 5
    socket_connect_timeout: int = 5

    @property
    def url(self) -> str:
        auth = f":{self.password}@" if self.password else ""
        return f"redis://{auth}{self.host}:{self.port}/{self.db}"


class MilvusSettings(BaseSettings):
    """Milvus vector database settings."""

    host: str = "localhost"
    port: int = 19530
    legal_collection: str = "legal_knowledge"
    contract_collection: str = "contract_clauses"
    index_nlist: int = 2048
    search_nprobe: int = 64
    dim: int = 1024
    metric_type: str = "COSINE"


class LLMSettings(BaseSettings):
    """GLM-5 LLM API settings (ZhipuAI compatible)."""

    api_base: str = "https://open.bigmodel.cn/api/paas/v4"
    api_key: str = Field(default="", min_length=0)
    model: str = "glm-4-plus"
    max_tokens: int = 4096
    temperature: float = 0.3
    timeout: int = 60
    max_retries: int = 3


class EmbeddingSettings(BaseSettings):
    """BGE-M3 embedding model settings."""

    model_name: str = "BAAI/bge-m3"
    device: Literal["cpu", "cuda"] = "cuda"
    batch_size: int = 32
    normalize: bool = True
    query_instruction: str = "为这个查询生成表示以用于检索相关法律文章："


class RerankerSettings(BaseSettings):
    """BGE-Reranker settings."""

    model_name: str = "BAAI/bge-reranker-v2-m3"
    device: Literal["cpu", "cuda"] = "cuda"
    use_fp16: bool = True


class RetrievalSettings(BaseSettings):
    """Retrieval pipeline parameters."""

    top_k: int = 5
    vector_top_k_multiplier: int = 2
    exact_match_threshold: float = 0.85
    hybrid_dense_weight: float = 0.7
    hybrid_sparse_weight: float = 0.3
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


class CacheSettings(BaseSettings):
    """Caching TTL settings."""

    qa_ttl_seconds: int = 3600
    legal_article_ttl_seconds: int = 86400
    contract_ttl_seconds: int = 1800
    embedding_lru_max_bytes: str = "2gb"


class RiskSettings(BaseSettings):
    """Risk rule engine settings."""

    rules_yaml_path: str = "config/risk_rules.yaml"
    chunk_size: int = 512
    chunk_overlap: int = 128


class OCRSettings(BaseSettings):
    """PaddleOCR settings."""

    lang: str = "ch"
    use_gpu: bool = True
    max_file_size_mb: int = 50
    temp_dir: str = "/tmp/contract_ocr"


class Settings(BaseSettings):
    """Root settings aggregating all subsystem configurations."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    # App metadata
    app_name: str = "智能合同审查与法律检索助手"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "console"

    # Base directory (parent of config/)
    base_dir: Path = Path(__file__).resolve().parent.parent

    # Subsystem configurations
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    milvus: MilvusSettings = Field(default_factory=MilvusSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    ocr: OCRSettings = Field(default_factory=OCRSettings)


# Singleton instance — import this everywhere
settings = Settings()
