import logging
from typing import List
from .interfaces import (
    DocumentLoader,
    Chunker,
    Embedder,
    VectorIndexWriter,
)
from .models import EmbeddedChunk

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        loader: DocumentLoader,
        chunker: Chunker,
        embedder: Embedder,
        index_writer: VectorIndexWriter,
    ) -> None:
        self._loader = loader
        self._chunker = chunker
        self._embedder = embedder
        self._index_writer = index_writer

    async def run(self) -> None:
        logger.info("Starting ingestion pipeline")

        documents = [doc async for doc in self._loader.load()]
        logger.info("Loaded %d documents", len(documents))

        all_chunks = []
        for doc in documents:
            try:
                chunks = self._chunker.chunk(doc)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.exception("Chunking failed for doc %s", doc.id)
                continue

        all_chunks = [c for c in all_chunks if c.text.strip()]
        logger.info("Generated %d chunks (after filtering empty)", len(all_chunks))

        if not all_chunks:
            logger.warning("No valid chunks to embed. Aborting.")
            return

        embedded: List[EmbeddedChunk] = await self._embedder.embed(all_chunks)
        logger.info("Embedded %d chunks", len(embedded))

        await self._index_writer.write(embedded)
        logger.info("Ingestion pipeline completed successfully")