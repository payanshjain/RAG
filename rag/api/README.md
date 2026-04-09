# RAG API Gateway

FastAPI-based REST API for the self-improving RAG system.

## Quick Start

```bash
# Install dependencies
pip install fastapi uvicorn pydantic

# Run the server
uvicorn rag.api.main:app --reload

# Or using Python directly
python -m rag.api.main
```

Server starts at: `http://localhost:8000`

Swagger docs: `http://localhost:8000/docs`

## Endpoints

### POST /api/v1/query
Query the RAG system.

**Request:**
```json
{
  "query": "What is a neural network?",
  "top_k": 5
}
```

**Response:**
```json
{
  "query_id": "...",
  "response_id": "...",
  "answer": "A neural network is... [1][2]\n\nSources:\n[1] textbook.pdf",
  "citations": [
    {
      "index": 1,
      "chunk_id": "...",
      "text": "Neural networks are...",
      "source": "textbook.pdf"
    }
  ],
  "model_used": "gpt-4o",
  "total_tokens": 450,
  "cost_usd": 0.012,
  "generation_time_ms": 1250.5
}
```

### POST /api/v1/ingest
Ingest content from a URL.

**Request:**
```json
{
  "url": "https://example.com/article.html",
  "metadata": {"source": "example.com"}
}
```

**Response:**
```json
{
  "job_id": "...",
  "status": "queued",
  "message": "Ingestion job queued"
}
```

### POST /api/v1/feedback
Submit user feedback.

**Request:**
```json
{
  "query_id": "...",
  "response_id": "...",
  "feedback_type": "thumbs_up"
}
```

### GET /api/v1/health
Health check.

**Response:**
```json
{
  "status": "healthy",
  "services": [
    {"name": "retrieval", "status": "healthy"},
    {"name": "generation", "status": "healthy"}
  ]
}
```

### GET /api/v1/metrics
System metrics.

**Response:**
```json
{
  "total_queries": 150,
  "total_evaluations": 23,
  "mean_overall_score": 0.78,
  "mean_faithfulness": 0.82,
  "thumbs_up_rate": 0.67
}
```

## Authentication

Authentication is **disabled by default**.

To enable:
1. Set `auth_enabled=True` in `APIConfig`
2. Set `API_KEY` environment variable
3. Include `X-API-Key` header in requests

## Configuration

Edit `rag/api/config.py`:

```python
APIConfig(
    host="0.0.0.0",
    port=8000,
    auth_enabled=False,  # Set to True for production
    cors_origins=["http://localhost:3000"],
)
```

## TODO: Integration

This API is currently a **scaffold**. To make it functional:

1. **Wire up services** in `main.py` lifespan:
   - Build actual `RetrievalService`
   - Build actual `GenerationService`
   - Build actual `ImprovementService`
   - Pass them to `initialize_services()`

2. **Implement ingestion** in `routes.py`:
   - Replace `_ingest_url_task` stub
   - Fetch URL content
   - Call ingestion pipeline

3. **Add real health checks**:
   - Ping vector store
   - Ping LLM provider
   - Check service latencies

4. **Production deployment**:
   - Use Celery + Redis for background jobs
   - Add Prometheus metrics endpoint
   - Deploy with Docker + Kubernetes
