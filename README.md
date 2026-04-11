# PDF RAG API with Qdrant

This project lets you:
- Upload PDF files
- Store PDF chunks in Qdrant vector DB
- Ask questions answered with Retrieval-Augmented Generation (RAG)

## 1) Start Qdrant

Use Docker:

```powershell
docker compose up -d
```

Qdrant endpoint: `http://localhost:6333`

## 2) Install dependencies with uv

```powershell
uv sync
```

If `uv` is not installed yet:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## 3) Configure secrets in .env

Copy `.env.example` to `.env` and set API keys:
- `OPENAI_API_KEY`
- `QDRANT_API_KEY` (only if your Qdrant instance requires auth)

## 4) Configure constants in Hydra config

Edit `config/config.yaml` for non-secret constants:
- Qdrant URL and collection name
- Embedding model
- OpenAI model
- RAG chunking and retrieval parameters

## 5) Run API

```powershell
uv run uvicorn app.main:app --reload --port 8000
```

API docs:
- `http://127.0.0.1:8000/docs`

## 6) Upload a PDF

```powershell
curl -X POST "http://127.0.0.1:8000/upload-pdf" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@C:/project/AI_Research_Agent/data/whisper.pdf"
```

## 7) Ask a question

```powershell
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "accept: application/json" \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What is this document about?\",\"top_k\":5}"
```

## 8) List uploaded files

```powershell
curl -X GET "http://127.0.0.1:8000/files" \
  -H "accept: application/json"
```

## 9) Delete all indexed files

```powershell
curl -X DELETE "http://127.0.0.1:8000/files" \
  -H "accept: application/json"
```

## Notes

- Retrieval uses local embedding model (`fastembed`) and stores vectors in Qdrant.
- Answer generation uses OpenAI model configured in `config/config.yaml`.
- If no relevant chunks are found, the API returns a fallback answer.
