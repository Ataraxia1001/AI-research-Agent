from fastapi import FastAPI, File, HTTPException, UploadFile

from .rag_service import RAGService
from .schemas import (
    AskRequest,
    AskResponse,
    SourceChunk,
    UploadedFile,
    UploadedFilesResponse,
)

app = FastAPI(title="PDF RAG with Qdrant", version="1.0.0")
rag = RAGService()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/files", response_model=UploadedFilesResponse)
def list_files() -> UploadedFilesResponse:
    try:
        files = rag.list_uploaded_files()
        return UploadedFilesResponse(
            files=[UploadedFile(filename=item["filename"], chunks=item["chunks"]) for item in files]
        )
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not list files: {exc}") from exc


@app.delete("/files")
def delete_all_files() -> dict:
    try:
        return rag.delete_all_files()
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete files: {exc}") from exc


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        return rag.ingest_pdf(filename=file.filename, pdf_bytes=pdf_bytes)
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest) -> AskResponse:
    try:
        chunks = rag.retrieve(question=request.question, top_k=request.top_k)
        if not chunks:
            return AskResponse(
                answer="I could not find relevant content in the vector database.",
                sources=[],
            )

        answer = rag.generate_answer(question=request.question, chunks=chunks)
        sources = [
            SourceChunk(
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
                text=chunk.text,
            )
            for chunk in chunks
        ]

        return AskResponse(answer=answer, sources=sources)
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {exc}") from exc


