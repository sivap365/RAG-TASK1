from collections.abc import Iterable


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> Iterable[str]:
    cleaned = " ".join(text.split())  # Normalize whitespace before chunking.
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)

    while start < len(cleaned):
        chunk = cleaned[start : start + chunk_size]
        chunks.append(chunk)
        start += step

    return chunks
