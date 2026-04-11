from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceChunk(BaseModel):
    filename: str
    chunk_index: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


class UploadedFile(BaseModel):
    filename: str
    chunks: int


class UploadedFilesResponse(BaseModel):
    files: list[UploadedFile]
