"""
Batch knowledge base seeding script.

Reads legal documents from data/knowledge/ and ingests them
into MySQL + Milvus via the KnowledgeIngestionPipeline.

Usage:
    python scripts/seed_knowledge.py --dir data/knowledge/ --category law
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from src.core.database import async_session_factory
from src.core.redis_client import RedisClient
from src.core.milvus_client import MilvusClient
from src.services.embedding import EmbeddingService
from src.services.knowledge_ingest import KnowledgeIngestionPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def seed_from_directory(
    directory: str,
    category: str,
    source: str = "batch_import",
):
    """Read all .txt files from a directory and ingest them.

    Args:
        directory: Path to directory containing legal text files.
        category: Legal category for all documents.
        source: Source identifier for tracking.
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        logger.error("Directory not found: %s", directory)
        return

    txt_files = list(dir_path.glob("*.txt"))
    if not txt_files:
        logger.warning("No .txt files found in %s", directory)
        return

    logger.info("Found %d files in %s", len(txt_files), directory)

    # Initialize infrastructure
    milvus_client = MilvusClient()
    await milvus_client.connect()
    await milvus_client.ensure_collection(settings.milvus.legal_collection, enable_sparse=False)

    embedding_service = EmbeddingService()
    await embedding_service.initialize()

    pipeline = KnowledgeIngestionPipeline()

    # Process files
    total_articles = 0
    total_chunks = 0
    errors = []

    # Simple UploadFile-like wrapper for local files
    class LocalFile:
        def __init__(self, path: Path):
            self.filename = path.name
            self._path = path

        async def read(self):
            return self._path.read_bytes()

    for i, file_path in enumerate(txt_files):
        logger.info("[%d/%d] Ingesting: %s", i + 1, len(txt_files), file_path.name)

        async with async_session_factory() as db:
            try:
                local_file = LocalFile(file_path)
                result = await pipeline.ingest_file(
                    file=local_file,
                    category=category,
                    source=source,
                    db=db,
                    embedding_service=embedding_service,
                    milvus_client=milvus_client,
                )
                await db.commit()
                total_articles += result.article_count
                total_chunks += result.chunk_count
                errors.extend(result.errors)

            except Exception as e:
                logger.error("Failed to ingest %s: %s", file_path.name, e)
                await db.rollback()
                errors.append(str(e))

    logger.info("=" * 50)
    logger.info("Ingestion complete!")
    logger.info("  Articles: %d", total_articles)
    logger.info("  Chunks:   %d", total_chunks)
    logger.info("  Errors:   %d", len(errors))
    if errors:
        for err in errors[:10]:
            logger.warning("  - %s", err)

    # Cleanup
    milvus_client.disconnect()


async def main():
    parser = argparse.ArgumentParser(description="Seed legal knowledge base")
    parser.add_argument("--dir", required=True, help="Directory containing .txt files")
    parser.add_argument("--category", default="law", help="Legal category")
    parser.add_argument("--source", default="batch_import", help="Source identifier")
    args = parser.parse_args()

    await seed_from_directory(
        directory=args.dir,
        category=args.category,
        source=args.source,
    )


if __name__ == "__main__":
    asyncio.run(main())
