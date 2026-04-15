from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=600)
    top_k: int | None = Field(default=None, ge=1, le=10)


class AskResponse(BaseModel):
    answer: str
    retrieved_chunks: list[dict]
    latency_ms: float
    avg_similarity: float = 0.0


class IngestResponse(BaseModel):
    message: str
    task_id: str
    filename: str


class HealthResponse(BaseModel):
    status: str
    documents_indexed: int
    chunks_indexed: int
