"""
Database initialization script.

Creates all tables from SQLAlchemy models.
Equivalent to: alembic upgrade head (for production use Alembic).
"""

import asyncio
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.database import engine, create_tables


async def main():
    """Create all database tables."""
    print("Initializing database...")
    print(f"Database: {engine.url.render_as_string(hide_password=True)}")

    await create_tables()
    print("[OK] Database tables created successfully.")


if __name__ == "__main__":
    asyncio.run(main())
