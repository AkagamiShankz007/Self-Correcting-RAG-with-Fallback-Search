from dataclasses import dataclass
from io import BytesIO
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    text: str
    source: str
    url: str | None = None


def load_uploads(files: list[tuple[str, bytes]]) -> list[Passage]:
    passages = []
    for name, data in files:
        extension = Path(name).suffix.lower()
        if extension == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(data))
            pages = [(f"{name}, page {i}", page.extract_text() or "")
                     for i, page in enumerate(reader.pages, 1)]
        elif extension in {".txt", ".md"}:
            pages = [(name, data.decode("utf-8-sig"))]
        else:
            raise ValueError(f"Unsupported file: {name}")
        if not any(text.strip() for _, text in pages):
            raise ValueError(f"{name} has no extractable text. Scanned PDFs require OCR.")
        for source, text in pages:
            passages.extend(Passage(chunk, source) for chunk in split_text(text))
    if not passages:
        raise ValueError("Upload at least one document.")
    return passages


def split_text(text: str, size: int = 1000, overlap: int = 150):
    text = text.strip()
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary != -1:
                end = boundary
        yield text[start:end].strip()
        if end == len(text):
            break
        start = end - overlap
