import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import APIConfig
from rag.config import MasterConfig 
from .dependencies import initialize_services
from .errors import APIError, api_error_handler, general_exception_handler
from .middleware import RequestLoggingMiddleware
from .routes import router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan: startup and shutdown."""
    logger.info("=== Application Starting Up ===")
    
    # Load config
    master_config = MasterConfig()
    master_config.validate()  # Validate before using
    api_config = APIConfig()
    
    # 1. Build Vector Store
    logger.info("Building vector store...")
    from rag.vectorstore import build as build_vector_store
    from rag.vectorstore.config import ChromaDBConfig, VectorStoreConfig
    
    vector_store = build_vector_store(VectorStoreConfig(
        provider="chromadb",
        chromadb=ChromaDBConfig(
            persist_directory=master_config.chromadb_persist_dir,
            collection_name=master_config.chromadb_collection_name,  # ← ADDED: collection_name
        ),
    ))
    
    # 2. Build Embedding Service (FREE - sentence-transformers)
    logger.info("Building embedding service (local)...")
    from rag.ingestion.embedding.providers.hf_simple import EmbeddingProvider
    from rag.ingestion.embedding.service import DefaultEmbeddingService
    from rag.ingestion.embedding.cost import CostTracker 
    
    embedding_provider = EmbeddingProvider(
        model_name=master_config.embedding_model
    )
    embedding_service = DefaultEmbeddingService(
        provider=embedding_provider,
        batch_size=128,
        max_retries=3,
        cost_tracker=CostTracker(cost_per_1k_tokens=0.0),
    )
    
    # 3. Build Retrieval Service
    logger.info("Building retrieval service...")
    from rag.retrieval import build_retrieval_service
    from rag.retrieval.config import RetrievalConfig, CrossEncoderRerankerConfig
    
    retrieval_service = build_retrieval_service(
        vector_store=vector_store,
        embedding_service=embedding_service,
        config=RetrievalConfig(
            default_strategy="dense",
            use_reranking=True,
            cross_encoder=CrossEncoderRerankerConfig(
                model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                top_k=master_config.reranker_top_k,
            ),
        ),
    )
    
    # 4. Build Generation Service (FREE - Groq)
    logger.info("Building generation service (Groq)...")
    from rag.generation import build_generation_service
    from rag.generation.config import GenerationConfig, GroqProviderConfig
    
    generation_service = build_generation_service(GenerationConfig(
        provider="groq",
        groq=GroqProviderConfig(
            api_key=master_config.groq_api_key,
            model=master_config.generation_model,
            temperature=master_config.generation_temperature,
            max_tokens=master_config.generation_max_tokens,
        ),
    ))
    
    # 5. Build Improvement Service
    logger.info("Building improvement service...")
    from rag.improvement import build_improvement_service
    from rag.improvement.config import ImprovementConfig
    
    improvement_service = await build_improvement_service(
        config=ImprovementConfig(),
    )
    
    # 6. Initialize dependency injection
    initialize_services(
        retrieval=retrieval_service,
        generation=generation_service,
        improvement=improvement_service,
        config=api_config,
    )
    
    logger.info("=== Application Startup Complete ===")
    logger.info(f"Using services: Groq ({master_config.generation_model}) + OpenAI embeddings")
    logger.info(f"ChromaDB: {master_config.chromadb_persist_dir}")
    
    yield  # App runs
    
    logger.info("=== Application Shutting Down ===")

app = FastAPI(
    title="Self-Improving RAG System",
    description="Production-grade RAG with automated improvement loop",
    version="1.0.0",
    lifespan=lifespan,
)

# ============================================================
# Add middleware
# ============================================================

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging
app.add_middleware(RequestLoggingMiddleware)

# ============================================================
# Register error handlers
# ============================================================

app.add_exception_handler(APIError, api_error_handler)
app.add_exception_handler(Exception, general_exception_handler)

# ============================================================
# Register routes
# ============================================================

app.include_router(router)

# ============================================================
# Root endpoint
# ============================================================

@app.get("/")
async def root():
    """Root endpoint — API info."""
    return {
        "name": "Self-Improving RAG System",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    import uvicorn
    
    config = APIConfig()
    uvicorn.run(
        "rag.api.main:app",
        host=config.host,
        port=config.port,
        reload=config.reload,
    )