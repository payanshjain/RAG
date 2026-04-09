import logging
import chromadb
from uuid import uuid4
import asyncio
from datetime import datetime
from fastapi import APIRouter, BackgroundTasks, Depends

from rag.ingestion.embedding.providers.hf_simple import HuggingFaceProvider
from rag.generation import GenerationRequest, GenerationService
from rag.ingestion.chunking.rule_based import RuleBasedChunker
from rag.improvement import ImprovementService
from rag.config import MasterConfig
from rag.retrieval import RetrievalService
from rag.ingestion.models import Chunk, Document

from .dependencies import (
    get_generation_service,
    get_improvement_service,
    get_retrieval_service,
    verify_api_key,
)
from .models import (
    CitationResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    IngestResponse,
    IngestURLRequest,
    IngestTextRequest,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
    ServiceHealth,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", dependencies=[Depends(verify_api_key)])


@router.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
    generation_service: GenerationService = Depends(get_generation_service),
    improvement_service: ImprovementService = Depends(get_improvement_service),
    background_tasks: BackgroundTasks = BackgroundTasks(),
) -> QueryResponse:
    """Query the RAG system."""
    query_id = uuid4()
    
    # Step 1: Retrieve - FORCE DENSE STRATEGY
    retrieval_context = await retrieval_service.retrieve(
        raw_query=request.query,
        top_k=request.top_k,
    )
    
    # Step 2: Generate
    gen_request = GenerationRequest(
        query_id=query_id,
        query_text=request.query,
        retrieved_contexts=[r.text for r in retrieval_context.results],
        retrieval_metadata=[
            {
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "metadata": r.metadata,
            }
            for r in retrieval_context.results
        ],
        query_type=retrieval_context.query.query_type.value,
    )
    
    gen_response = await generation_service.generate(gen_request)
    
    # Step 3: Queue evaluation (background)
    background_tasks.add_task(
        improvement_service.process_response,
        query_id=query_id,
        response_id=gen_response.response_id,
        query_text=request.query,
        answer_text=gen_response.answer,
        retrieved_contexts=[r.text for r in retrieval_context.results],
    )
    
    # Step 4: Return
    return QueryResponse(
        query_id=str(query_id),
        response_id=str(gen_response.response_id),
        answer=gen_response.answer,
        citations=[
            CitationResponse(
                index=c.index,
                chunk_id=c.chunk_id,
                text=c.text,
                source=c.source,
                document_id=c.document_id,
            )
            for c in gen_response.citations
        ],
        model_used=gen_response.model_used,
        retrieval_strategy=retrieval_context.strategy.value,
        total_tokens=gen_response.total_tokens,
        cost_usd=gen_response.cost_usd,
        generation_time_ms=gen_response.generation_time_ms,
        retrieval_time_ms=retrieval_context.retrieval_time_ms,
        hallucination_score=gen_response.hallucination_score,
        toxicity_score=gen_response.toxicity_score,
    )


async def _ingest_url_task(url: str, metadata: dict) -> None:
    """Background task stub."""
    logger.info("Ingestion started | url=%s", url)
    await asyncio.sleep(2)
    logger.info("Ingestion complete | url=%s", url)


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    request: IngestURLRequest,
    background_tasks: BackgroundTasks,
) -> IngestResponse:
    """Ingest from URL (stub)."""
    job_id = str(uuid4())
    background_tasks.add_task(
        _ingest_url_task,
        url=str(request.url),
        metadata=request.metadata,
    )
    logger.info("Ingestion job queued | job_id=%s url=%s", job_id, request.url)
    return IngestResponse(
        job_id=job_id,
        status="queued",
        message=f"Ingestion job {job_id} queued",
    )

@router.post("/ingest-text", response_model=IngestResponse)
async def ingest_text(
    request: IngestTextRequest,
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
) -> IngestResponse:
    """Ingest text directly."""
    logger.info("=== Starting text ingestion | text_length=%d ===", len(request.text))

    def _run_ingest():
        config = MasterConfig()

        # 1. Chunk
        doc_id = str(uuid4())
        document = Document(
            id=doc_id,
            text=request.text,
            metadata={**request.metadata, "ingested_at": datetime.now().isoformat()},
        )
        chunker = RuleBasedChunker(
            max_tokens=request.max_tokens or 512,
            overlap=request.overlap or 50,
        )
        chunks = chunker.chunk(document)
        logger.info("INGEST THREAD - Chunking done | chunks=%d", len(chunks))

        # 2. Embed
        provider = HuggingFaceProvider(model_name=config.embedding_model)
        texts = [c.text for c in chunks]
        embeddings = provider.embed_sync(texts)
        logger.info("INGEST THREAD - Embedding done | count=%d", len(embeddings))

        # 3. Store directly in ChromaDB
        client = chromadb.PersistentClient(path=config.chromadb_persist_dir)
        col = client.get_or_create_collection(
            name=config.chromadb_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        ids = [str(c.id) for c in chunks]
        metadatas = [
            {k: str(v) for k, v in {**c.metadata, "document_id": str(c.document_id)}.items() if v is not None}
            for c in chunks
        ]
        col.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
        logger.info("INGEST THREAD - Stored | count=%d total=%d", len(chunks), col.count())

        return doc_id, len(chunks)

    try:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_run_ingest)
            doc_id, chunk_count = future.result(timeout=120)

        logger.info("=== INGESTION SUCCESS | doc_id=%s chunks=%d ===", doc_id, chunk_count)
        return IngestResponse(
            job_id=doc_id,
            status="completed",
            message=f"Successfully ingested {chunk_count} chunks",
        )

    except Exception as e:
        logger.error("=== INGESTION FAILED: %s ===", str(e), exc_info=True)
        return IngestResponse(
            job_id="error",
            status="failed",
            message=f"Ingestion failed: {str(e)}",
        )


@router.post("/feedback", response_model=FeedbackResponse)
async def feedback(
    request: FeedbackRequest,
    improvement_service: ImprovementService = Depends(get_improvement_service),
) -> FeedbackResponse:
    """Submit user feedback."""
    from rag.improvement.models import FeedbackType
    
    feedback_type_map = {
        "thumbs_up": FeedbackType.THUMBS_UP,
        "thumbs_down": FeedbackType.THUMBS_DOWN,
    }
    
    feedback_type = feedback_type_map.get(request.feedback_type)
    if not feedback_type:
        from fastapi import HTTPException
        raise HTTPException(400, f"Invalid feedback_type: {request.feedback_type}")
    
    if feedback_type == FeedbackType.THUMBS_UP:
        await improvement_service._feedback.record_thumbs_up(
            query_id=request.query_id,
            response_id=request.response_id,
        )
    else:
        await improvement_service._feedback.record_thumbs_down(
            query_id=request.query_id,
            response_id=request.response_id,
            reason=request.comment,
        )
    
    return FeedbackResponse(
        status="received",
        message="Feedback recorded",
    )


@router.get("/health", response_model=HealthResponse)
async def health(
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
    generation_service: GenerationService = Depends(get_generation_service),
) -> HealthResponse:
    """Health check."""
    services = [
        ServiceHealth(name="retrieval", status="healthy", latency_ms=None),
        ServiceHealth(name="generation", status="healthy", latency_ms=None),
    ]
    
    overall_status = "healthy"
    if any(s.status != "healthy" for s in services):
        overall_status = "degraded"
    
    return HealthResponse(status=overall_status, services=services)


@router.get("/metrics", response_model=MetricsResponse)
async def metrics(
    improvement_service: ImprovementService = Depends(get_improvement_service),
) -> MetricsResponse:
    """Get system metrics."""
    metrics = await improvement_service.get_metrics()
    
    return MetricsResponse(
        total_queries=metrics.total_queries,
        total_evaluations=metrics.total_evaluations,
        mean_overall_score=metrics.mean_overall_score,
        mean_faithfulness=metrics.mean_faithfulness,
        mean_answer_relevance=metrics.mean_answer_relevance,
        mean_context_relevance=metrics.mean_context_relevance,
        thumbs_up_rate=metrics.thumbs_up_rate,
    )


@router.get("/debug/chunks")
async def debug_chunks(
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
):
    """Debug: Show what's in the database."""
    vector_store = retrieval_service._vector_store
    collection = vector_store._collection
    results = collection.get()
    
    return {
        "total_chunks": len(results['ids']),
        "chunk_ids": results['ids'][:5] if results['ids'] else [],
        "sample_texts": results['documents'][:3] if results['documents'] else [],
    }