"""
Danbooru Tag RAG MCP Server

Danbooruタグのセマンティック検索を提供するMCPサーバーパッケージ。
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from .config import (
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    DEFAULT_TOP_K,
    MIN_FREQUENCY,
    E5_QUERY_PREFIX,
    E5_PASSAGE_PREFIX,
)
from .exceptions import (
    DanbooruRAGError,
    DatabaseNotInitializedError,
    EmbeddingError,
    SearchError,
)
from .embeddings import EmbeddingManager
from .database import TagDatabase, DanbooruTag, SearchResult
from .server import main

__all__ = [
    "__version__",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "DEFAULT_TOP_K",
    "MIN_FREQUENCY",
    "E5_QUERY_PREFIX",
    "E5_PASSAGE_PREFIX",
    "DanbooruRAGError",
    "DatabaseNotInitializedError",
    "EmbeddingError",
    "SearchError",
    "EmbeddingManager",
    "TagDatabase",
    "DanbooruTag",
    "SearchResult",
    "main",
]
