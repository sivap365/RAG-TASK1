from pathlib import Path

from pypdf import PdfReader


def load_document_text(path: Path) -> str:
    extension = path.suffix.lower()
    if extension == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    if extension == ".pdf":
        return _read_pdf(path)
    raise ValueError(f"Unsupported file format: {extension}")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))  # pypdf handles text extraction.
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)
