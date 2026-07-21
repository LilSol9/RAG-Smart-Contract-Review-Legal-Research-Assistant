"""Hashing utilities for cache keys and content deduplication."""

import hashlib
import re


def query_hash(query: str) -> str:
    """Generate a deterministic SHA-256 hash for a query string.

    Normalizes the query (lowercase, strip whitespace) before hashing
    to increase cache hit probability for semantically identical queries.

    Args:
        query: The user's query text.

    Returns:
        Hex-encoded SHA-256 hash string.
    """
    normalized = normalize_for_hash(query)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def content_hash(text: str) -> str:
    """Generate a SHA-256 hash for content deduplication.

    Normalizes whitespace and lowercases before hashing.

    Args:
        text: Document or chunk text.

    Returns:
        Hex-encoded SHA-256 hash string.
    """
    normalized = normalize_for_hash(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_for_hash(text: str) -> str:
    """Normalize text for consistent hashing.

    - Lowercase
    - Collapse whitespace
    - Strip leading/trailing whitespace
    """
    normalized = text.lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def short_hash(text: str, length: int = 16) -> str:
    """Generate a shortened hash for use in cache keys and identifiers.

    Args:
        text: Input text.
        length: Desired output length (1-64).

    Returns:
        First `length` characters of the SHA-256 hex digest.
    """
    return query_hash(text)[:length]
