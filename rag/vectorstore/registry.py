"""
rag/vectorstore/registry.py

Factory that builds a VectorStore from a VectorStoreConfig.

Why a registry:
  - The rest of the system never does `if config.provider == "chromadb": ...`
  - Provider selection is a single call: registry.build(config).
  - Adding a new provider = one new entry in the _REGISTRY dict.
    No if/else chains to update anywhere.

Design rule: this module is the ONLY place that imports concrete provider
classes. Everything else in the codebase only imports the abstract VectorStore.
"""

import logging
from typing import Callable, Dict

from .base import VectorStore
from .config import VectorStoreConfig
from .errors import VectorStoreConfigError

logger = logging.getLogger(__name__)

# Type alias: a factory function that takes a VectorStoreConfig and returns a VectorStore.
_ProviderFactory = Callable[[VectorStoreConfig], VectorStore]


def _build_chromadb(config: VectorStoreConfig) -> VectorStore:
    """Lazy import + construction for ChromaDB."""
    from .providers.chromadb import ChromaDBVectorStore   # noqa: import here, not at top

    if config.chromadb is None:
        raise VectorStoreConfigError(
            "provider is 'chromadb' but config.chromadb is not set"
        )
    return ChromaDBVectorStore(config=config.chromadb)


def _build_pinecone(config: VectorStoreConfig) -> VectorStore:
    """Lazy import + construction for Pinecone."""
    from pinecone import Pinecone                          # noqa: lazy
    from .providers.pinecone import PineconeVectorStore    # noqa: lazy

    if config.pinecone is None:
        raise VectorStoreConfigError(
            "provider is 'pinecone' but config.pinecone is not set"
        )

    pc = Pinecone(api_key=config.pinecone.api_key)
    index = pc.Index(config.pinecone.index_name)

    return PineconeVectorStore(config=config.pinecone, index=index)


# ── Registry map ──────────────────────────────────────────
# To add a new provider: add one key here. That is it.
_REGISTRY: Dict[str, _ProviderFactory] = {
    "chromadb": _build_chromadb,
    "pinecone": _build_pinecone,
}


def build(config: VectorStoreConfig) -> VectorStore:
    """
    Main entry point. Given a config, return a live VectorStore instance.

    Raises:
        VectorStoreConfigError: if the provider string is not recognised
                                or required sub-config is missing.
    """
    factory = _REGISTRY.get(config.provider)

    if factory is None:
        raise VectorStoreConfigError(
            f"Unknown vector store provider: '{config.provider}'. "
            f"Available: {list(_REGISTRY.keys())}"
        )

    logger.info("Building VectorStore | provider=%s", config.provider)
    return factory(config)