import time
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .config import settings
from .ingestion import ingest_document
from .llm import AnswerGenerator
from .models import AskRequest, AskResponse, HealthResponse, IngestResponse
from .vector_store import LocalVectorStore

SUPPORTED_EXTENSIONS = {".txt", ".pdf"}

app = FastAPI(title=settings.app_name)
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

vector_store = LocalVectorStore(
    model_name=settings.embedding_model_name,
    vector_store_dir=settings.vector_store_dir,
    metadata_path=settings.metadata_path,
)
answer_generator = AnswerGenerator(
    api_key=settings.openai_api_key,
    model_name=settings.llm_model_name,
    max_context_chars=settings.max_context_chars,
)

task_status: dict[str, dict] = {}
metrics_log: list[dict] = []


def _save_upload(file: UploadFile) -> Path:
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    file_ext = Path(file.filename or "").suffix.lower()
    if file_ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")

    file_name = f"{uuid.uuid4()}_{file.filename}"
    save_path = settings.upload_dir / file_name
    content = file.file.read()
    save_path.write_bytes(content)
    return save_path


def _run_ingestion(task_id: str, path: Path) -> None:
    try:
        task_status[task_id] = {"status": "running", "file": path.name}
        result = ingest_document(path=path, vector_store=vector_store)
        task_status[task_id] = {"status": "completed", "result": result}
    except Exception as exc:  # noqa: BLE001
        task_status[task_id] = {"status": "failed", "error": str(exc)}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        documents_indexed=vector_store.document_count,
        chunks_indexed=vector_store.chunk_count,
    )


@app.post("/ingest", response_model=IngestResponse)
@limiter.limit("10/minute")
def ingest_file(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> IngestResponse:
    del request
    upload_path = _save_upload(file)
    task_id = str(uuid.uuid4())
    task_status[task_id] = {"status": "queued", "file": upload_path.name}
    background_tasks.add_task(_run_ingestion, task_id, upload_path)
    return IngestResponse(
        message="Ingestion queued in background.",
        task_id=task_id,
        filename=upload_path.name,
    )


@app.get("/tasks/{task_id}")
@limiter.limit("30/minute")
def get_task_status(request: Request, task_id: str) -> JSONResponse:
    del request
    state = task_status.get(task_id)
    if not state:
        raise HTTPException(status_code=404, detail="Task id not found.")
    return JSONResponse(content=state)


@app.post("/ask", response_model=AskResponse)
@limiter.limit("20/minute")
def ask_question(request: Request, payload: AskRequest) -> AskResponse:
    del request
    start = time.perf_counter()
    effective_top_k = payload.top_k or settings.top_k
    retrieved = vector_store.search(query=payload.question, top_k=effective_top_k)
    contexts = [item["chunk"] for item in retrieved]
    answer = answer_generator.generate(question=payload.question, contexts=contexts)

    latency_ms = (time.perf_counter() - start) * 1000
    avg_similarity = (
        sum(item["similarity"] for item in retrieved) / len(retrieved) if retrieved else 0.0
    )
    metrics_log.append({"latency_ms": latency_ms, "avg_similarity": avg_similarity})

    return AskResponse(
        answer=answer,
        retrieved_chunks=retrieved,
        latency_ms=round(latency_ms, 2),
        avg_similarity=round(avg_similarity, 4),
    )


@app.get("/metrics")
@limiter.limit("30/minute")
def metrics(request: Request) -> JSONResponse:
    del request
    if not metrics_log:
        return JSONResponse(content={"samples": 0, "avg_latency_ms": 0, "avg_similarity": 0})

    avg_latency = sum(item["latency_ms"] for item in metrics_log) / len(metrics_log)
    avg_similarity = sum(item["avg_similarity"] for item in metrics_log) / len(metrics_log)
    return JSONResponse(
        content={
            "samples": len(metrics_log),
            "avg_latency_ms": round(avg_latency, 2),
            "avg_similarity": round(avg_similarity, 4),
        }
    )
