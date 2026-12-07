"""Read PDFs and split their text into overlapping chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    """A passage of text and where it came from."""

    text: str
    source: str
    page: int  # 1-based page number


def _clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)  # join words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    """Split text into chunks of about `size` words, overlapping by `overlap` words.

    Overlap keeps a sentence that straddles a boundary findable from either side.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def load_pdf(
    file: str | Path | BinaryIO,
    source: str | None = None,
    size: int = 120,
    overlap: int = 30,
) -> list[Chunk]:
    """Extract text page by page and return chunks tagged with their page number."""
    if source is None:
        source = Path(file).name if isinstance(file, (str, Path)) else getattr(file, "name", "document.pdf")
    reader = PdfReader(file)
    chunks: list[Chunk] = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        for piece in chunk_text(text, size, overlap):
            chunks.append(Chunk(piece, source, page_no))
    return chunks


def load_pdfs(files: Iterable[str | Path], **kwargs) -> list[Chunk]:
    out: list[Chunk] = []
    for f in files:
        out.extend(load_pdf(f, **kwargs))
    return out
