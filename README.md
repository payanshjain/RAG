# Self-Improving RAG

A modular retrieval-augmented generation system with local embeddings, hybrid-ready retrieval, reranking, cited answers, and a background improvement loop.

The default stack is designed to run cheaply on a laptop: **sentence-transformers** for embeddings, **ChromaDB** for vectors, and **Groq** for generation.

## What it does

1. **Ingest** text (and `.txt` / `.md` files) into overlapping chunks.
2. **Embed** chunks locally with `all-MiniLM-L6-v2`.
3. **Store** vectors and text in a persistent ChromaDB collection.
4. **Retrieve** relevant chunks (dense search + cross-encoder rerank).
5. **Generate** an answer from retrieved context, with citations and basic guardrails.
6. **Improve** over time by sampling evaluations and recording thumbs up/down feedback.

## Architecture

```
Documents / text
        │
        ▼
  Rule-based chunking  →  local embeddings  →  ChromaDB
                                                    │
User query  →  query processor  →  retrieval (+ rerank)
                                                    │
                                         generation (Groq)
                                                    │
                              answer + citations + quality scores
                                                    │
                         improvement loop (eval + feedback metrics)
```

| Layer | Role |
| --- | --- |
| `rag/ingestion` | Chunking, metadata, embedding providers |
| `rag/vectorstore` | ChromaDB (local) and optional Pinecone |
| `rag/retrieval` | Query processing, dense/sparse/hybrid retrieval, rerankers |
| `rag/generation` | Prompting, Groq/OpenAI providers, citations, guardrails |
| `rag/generation/api` | FastAPI gateway |
| `rag/improvement` | Evaluation sampling, feedback, policy updates |

## Requirements

- Python 3.10+
- A free [Groq API key](https://console.groq.com)
- First run downloads embedding and reranker models (~100MB+)

### Install

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install fastapi uvicorn pydantic python-dotenv chromadb sentence-transformers httpx requests streamlit
```

Optional providers (only if you switch config away from the defaults):

```bash
pip install openai pinecone-client
```

### Environment

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Defaults live in `rag/config.py`:

| Setting | Default |
| --- | --- |
| Embeddings | `sentence_transformer` / `all-MiniLM-L6-v2` |
| Vector store | ChromaDB at `./chroma_db`, collection `rag_documents` |
| Generation | Groq `llama-3.1-8b-instant` |
| Retrieval | top 20 candidates, rerank to 5 |
| API | `0.0.0.0:8000` |

## Quick start

### 1. Start the API

```bash
uvicorn rag.generation.api.main:app --reload --host 0.0.0.0 --port 8000
```

- API: http://localhost:8000
- Swagger: http://localhost:8000/docs
- Health: http://localhost:8000/api/v1/health

The first startup loads the embedding and cross-encoder models; that can take a minute.

### 2. Ingest documents

**Via the running API** (recommended):

```bash
python batch_ingest.py
```

This uploads `.txt` / `.md` files from `./documents` to `POST /api/v1/ingest-text`. For large files:

```bash
python smart_batch_digest.py
```

**Direct CLI** (writes to ChromaDB without the API):

```bash
python ingest.py --file documents/1.txt --source "notes"
python ingest.py --text "The Eiffel Tower is in Paris." --source "manual"
```

### 3. Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/query ^
  -H "Content-Type: application/json" ^
  -d "{\"query\": \"Where is the Eiffel Tower and when was it built?\", \"top_k\": 5}"
```

On macOS/Linux, use `\` instead of `^`.

### 4. Optional dashboard

With the API running:

```bash
streamlit run streamlit_app.py
```

Tabs cover querying, ingestion, metrics, and debug inspection of stored chunks.

### 5. Diagnose the pipeline

```bash
python diagnose_rag.py
```

Checks health, ingest, retrieval, and generation against the live API.

## API

Prefix: `/api/v1`

| Method | Path | Notes |
| --- | --- | --- |
| `POST` | `/query` | Retrieve + generate. Body: `{ "query": "...", "top_k": 5 }` |
| `POST` | `/ingest-text` | Chunk, embed, and store raw text |
| `POST` | `/ingest` | URL ingest is currently a stub (queues a no-op job) |
| `POST` | `/feedback` | `{ "query_id", "response_id", "feedback_type": "thumbs_up" \| "thumbs_down" }` |
| `GET` | `/health` | Service status |
| `GET` | `/metrics` | Query counts, evaluation scores, thumbs-up rate |
| `GET` | `/debug/chunks` | Sample of stored chunk IDs and texts |

Authentication is **off** by default. To enable it, set `auth_enabled=True` in `rag/generation/api/config.py`, set `API_KEY`, and send `X-API-Key`.

## Project layout

```
ingest.py                 # CLI ingest into ChromaDB
batch_ingest.py           # Folder ingest via API
smart_batch_digest.py     # Large-file ingest via API
diagnose_rag.py           # Live pipeline checks
streamlit_app.py          # Dashboard
documents/                # Sample text/PDF corpus
rag/
  config.py               # Master settings
  ingestion/              # Chunking + embeddings
  vectorstore/            # ChromaDB / Pinecone
  retrieval/              # Search, routing, rerank
  generation/             # LLM + FastAPI app
  improvement/            # Eval + feedback loop
```

## Notes

- Vector data is written to `./chroma_db` (gitignored). Delete that folder to reset the index.
- PDFs in `documents/` are not ingested by `batch_ingest.py`; convert them to `.txt` first or pass extracted text to `/ingest-text`.
- URL ingestion (`POST /api/v1/ingest`) is not wired to the pipeline yet.
- The improvement service samples evaluations after queries and stores metrics/feedback; policy updates can be triggered when enough evaluations exist.
- Keep the same embedding model for ingest and query. Changing `embedding_model` without re-ingesting will produce mismatched vectors.

## License

Use and modify as you like for personal or project work unless you add a license file of your own.
