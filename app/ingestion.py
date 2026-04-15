from pathlib import Path

from .chunking import chunk_text
from .config import settings
from .loaders import load_document_text
from .vector_store import LocalVectorStore


def ingest_document(path: Path, vector_store: LocalVectorStore) -> dict:
    text = load_document_text(path)
    chunks = list(
        chunk_text(
            text=text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    )
    ingested = vector_store.add_chunks(chunks=chunks, source=path.name)
    return {"chunks_added": ingested, "filename": path.name}
