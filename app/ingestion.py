import io
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}


class UnsupportedFileError(ValueError):
    """Raised when an uploaded file has an unsupported extension or empty extractable text."""


def extract_text_from_file(filename: str, content: bytes) -> str:
    """Extract UTF-8 text from plain text, Markdown, or PDF uploads."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileError(f"Unsupported file type '{suffix}'. Supported: {supported}.")

    if not content:
        raise UnsupportedFileError("Uploaded file is empty.")

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        extracted = "\n\n".join(page for page in pages if page)
    else:
        extracted = content.decode("utf-8", errors="replace").strip()

    if not extracted:
        raise UnsupportedFileError("No readable text could be extracted from the uploaded file.")
    return extracted
