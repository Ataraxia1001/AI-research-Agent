from __future__ import annotations

import io
import uuid
from collections import Counter
from dataclasses import dataclass
from rich import print

from fastembed import TextEmbedding
from openai import OpenAI
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from config.settings import settings


@dataclass
class RetrievedChunk:
    filename: str
    chunk_index: int
    score: float
    text: str


class RAGService:
    def __init__(self) -> None:
        self.qdrant = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
        self.embedder: TextEmbedding | None = None
        self.embedding_size: int | None = None
        self._collection_checked = False

        self.openai_client = None
        if settings.openai_api_key:
            self.openai_client = OpenAI(api_key=settings.openai_api_key)

    def _get_embedder(self) -> TextEmbedding:
        if self.embedder is None:
            self.embedder = TextEmbedding(model_name=settings.embedding_model)
        return self.embedder

    def _ensure_collection(self) -> None:
        if self._collection_checked:
            return

        if self.embedding_size is None:
            probe_vector = next(self._get_embedder().embed(["dimension probe"]))
            self.embedding_size = len(probe_vector)

        try:
            collections = self.qdrant.get_collections().collections
            exists = any(c.name == settings.qdrant_collection for c in collections)
            if not exists:
                self.qdrant.create_collection(
                    collection_name=settings.qdrant_collection,
                    vectors_config=VectorParams(
                        size=self.embedding_size,
                        distance=Distance.COSINE,
                    ),
                )

            # Required for filter operations like delete-by-filename.
            self.qdrant.create_payload_index(
                collection_name=settings.qdrant_collection,
                field_name="filename",
                field_schema=PayloadSchemaType.KEYWORD,
                wait=True,
            )
            self._collection_checked = True
        except Exception as exc:
            raise ConnectionError(
                "Could not connect to Qdrant. Check config/config.yaml qdrant.url and QDRANT_API_KEY in .env."
            ) from exc

    @staticmethod
    def _extract_pdf_text(pdf_bytes: bytes) -> tuple[str, str]:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        all_pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            all_pages.append(text)

        full_text = "\n\n".join(all_pages).strip()
        if not full_text:
            raise ValueError("Could not extract text from this PDF.")

        return full_text, str(len(all_pages))

    @staticmethod
    def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
        if overlap >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - overlap
        return chunks

    def ingest_pdf(self, filename: str, pdf_bytes: bytes) -> dict:
        self._ensure_collection()

        text, page_count = self._extract_pdf_text(pdf_bytes)
        chunks = self._chunk_text(
            text=text,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        vectors = list(self._get_embedder().embed(chunks))

        points: list[PointStruct] = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector.tolist(),
                    payload={
                        "filename": filename,
                        "chunk_index": i,
                        "text": chunk,
                    },
                )
            )

        # Re-upload of the same filename should replace previous chunks,
        # otherwise retrieval may return duplicate content from old runs.
        self.qdrant.delete(
            collection_name=settings.qdrant_collection,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="filename",
                        match=MatchValue(value=filename),
                    )
                ]
            ),
            wait=True,
        )

        self.qdrant.upsert(
            collection_name=settings.qdrant_collection,
            points=points,
            wait=True,
        )

        return {
            "filename": filename,
            "pages": int(page_count),
            "chunks": len(chunks),
            "message": "PDF indexed successfully.",
        }

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self._ensure_collection()

        k = top_k or settings.top_k
        question_vector = next(self._get_embedder().embed([question])).tolist()
        search_limit = max(k * 4, 20)

        search_result = self.qdrant.search(
            collection_name=settings.qdrant_collection,
            query_vector=question_vector,
            limit=search_limit,
            with_payload=True,
        )

        retrieved: list[RetrievedChunk] = []
        seen: set[tuple[str, int]] = set()
        for hit in search_result:
            payload = hit.payload or {}
            filename = str(payload.get("filename", "unknown"))
            chunk_index = int(payload.get("chunk_index", -1))
            key = (filename, chunk_index)
            if key in seen:
                continue
            seen.add(key)

            retrieved.append(
                RetrievedChunk(
                    filename=filename,
                    chunk_index=chunk_index,
                    score=float(hit.score),
                    text=str(payload.get("text", "")),
                )
            )
            if len(retrieved) >= k:
                break

        return retrieved

    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        if not self.openai_client:
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to your environment to generate answers."
            )

        context = "\n\n".join(
            [
                f"[Source: {chunk.filename} | chunk {chunk.chunk_index}]\n{chunk.text}"
                for chunk in chunks
            ]
        )
        

        print(f"[green]{context}[/]")

        system_prompt = (
            "You are a helpful research assistant. Answer only using the provided context. "
            "If the context is insufficient, clearly say what is missing."
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Context:\n{context}\n\n"
            "Provide a concise answer and cite source filenames in plain text."
        )

        completion = self.openai_client.chat.completions.create(
            model=settings.openai_model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        return completion.choices[0].message.content or "No answer returned."

    def list_uploaded_files(self) -> list[dict]:
        self._ensure_collection()

        counts: Counter[str] = Counter()
        next_offset = None

        try:
            while True:
                records, next_offset = self.qdrant.scroll(
                    collection_name=settings.qdrant_collection,
                    with_payload=["filename"],
                    with_vectors=False,
                    limit=256,
                    offset=next_offset,
                )

                for record in records:
                    payload = record.payload or {}
                    filename = payload.get("filename")
                    if filename:
                        counts[str(filename)] += 1

                if next_offset is None:
                    break
        except Exception as exc:
            raise ConnectionError(
                "Could not list files from Qdrant. Check config/config.yaml qdrant.url and QDRANT_API_KEY in .env."
            ) from exc

        return [
            {"filename": filename, "chunks": chunk_count}
            for filename, chunk_count in sorted(counts.items())
        ]

    def delete_all_files(self) -> dict:
        self._ensure_collection()

        try:
            self.qdrant.delete_collection(collection_name=settings.qdrant_collection)
            self._collection_checked = False
            self._ensure_collection()
        except Exception as exc:
            raise ConnectionError(
                "Could not delete files from Qdrant. Check config/config.yaml qdrant.url and QDRANT_API_KEY in .env."
            ) from exc

        return {"message": "All indexed files deleted successfully."}
