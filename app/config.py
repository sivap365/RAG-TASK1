from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "Task 1 RAG API"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model_name: str = "gpt-4o-mini"
    openai_api_key: str | None = None
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 4
    max_context_chars: int = 4000

    base_dir: Path = Path(__file__).resolve().parent.parent
    upload_dir: Path = base_dir / "data" / "uploads"
    vector_store_dir: Path = base_dir / "data" / "vector_store"
    metadata_path: Path = vector_store_dir / "metadata.json"


settings = Settings()
