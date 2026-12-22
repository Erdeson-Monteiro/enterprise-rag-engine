import io
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = (".markdown", ".md", ".pdf", ".txt")


class UnsupportedFileError(ValueError):
    """The file type is not supported."""


class UnreadableFileError(ValueError):
    """The file is empty, corrupted, encrypted or holds no text."""


class DocumentTooLargeError(ValueError):
    """The extracted text exceeds the document limit."""


def extract_text(filename: str, content: bytes, *, max_chars: int) -> str:
    """Extract text from a PDF, Markdown or plain text file."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported file type '{suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    text = _read_pdf(content, max_chars) if suffix == ".pdf" else _decode(content)
    text = text.strip()
    if not text:
        raise UnreadableFileError(
            "No text could be extracted. Scanned PDFs need OCR before the upload."
        )
    if len(text) > max_chars:
        raise DocumentTooLargeError(
            f"The document has more than {max_chars} characters. Split it into smaller files."
        )
    return text


def _read_pdf(content: bytes, max_chars: int) -> str:
    pages: list[str] = []
    try:
        reader = PdfReader(io.BytesIO(content))
        for page in reader.pages:
            pages.append(page.extract_text().strip())
            if sum(map(len, pages)) > max_chars:
                break
    except Exception as exc:  # Hostile or broken PDFs raise far more than PyPdfError.
        raise UnreadableFileError(
            f"The PDF is corrupted, encrypted or malformed ({type(exc).__name__})."
        ) from exc
    return "\n\n".join(filter(None, pages))


def _decode(content: bytes) -> str:
    if b"\x00" in content:
        raise UnreadableFileError("The file looks binary, not text.")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Windows editors still save Portuguese text as cp1252.
        return content.decode("cp1252", errors="replace")
