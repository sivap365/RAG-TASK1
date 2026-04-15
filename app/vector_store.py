import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class LocalVectorStore:
    def __init__(
        self,
        model_name: str,
        vector_store_dir: Path,
        metadata_path: Path,
    ) -> None:
        self.embedder = SentenceTransformer(model_name)
        self.vector_store_dir = vector_store_dir
        self.metadata_path = metadata_path
        self.index_path = self.vector_store_dir / "faiss.index"
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.index: faiss.IndexFlatIP | None = None
        self.metadata: list[dict] = []
        self._load()

    def _build_index(self, embedding_dim: int) -> None:
        self.index = faiss.IndexFlatIP(embedding_dim)

    def _load(self) -> None:
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
        self.metadata_path.write_text(
            json.dumps(self.metadata, indent=2),
            encoding="utf-8",
        )

    def add_chunks(self, chunks: list[str], source: str) -> int:
        if not chunks:
            return 0

        embeddings = self.embedder.encode(chunks, normalize_embeddings=True)
        embeddings_np = np.array(embeddings, dtype=np.float32)

        if self.index is None:
            self._build_index(embeddings_np.shape[1])

        self.index.add(embeddings_np)
        for idx, chunk in enumerate(chunks):
            self.metadata.append({"source": source, "chunk": chunk, "chunk_id": idx})

        self._save()
        return len(chunks)

    def search(self, query: str, top_k: int) -> list[dict]:
        if self.index is None or not self.metadata:
            return []

        query_embedding = self.embedder.encode([query], normalize_embeddings=True)
        query_np = np.array(query_embedding, dtype=np.float32)

        scores, indices = self.index.search(query_np, top_k)
        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0 or idx >= len(self.metadata):
                continue
            payload = self.metadata[idx].copy()
            payload["similarity"] = float(score)
            results.append(payload)
        return results

    @property
    def chunk_count(self) -> int:
        return len(self.metadata)

    @property
    def document_count(self) -> int:
        return len({item["source"] for item in self.metadata})
