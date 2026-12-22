import io

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.ingestion import (
    DocumentTooLargeError,
    UnreadableFileError,
    UnsupportedFileError,
    extract_text,
)


def make_pdf(*pages: str) -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for text in pages:
        page = writer.add_blank_page(width=300, height=200)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = stream
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_pages_are_joined() -> None:
    assert extract_text("a.PDF", make_pdf("Primeira", "Segunda"), max_chars=100) == (
        "Primeira\n\nSegunda"
    )


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_text_files_keep_portuguese_accents(encoding: str) -> None:
    content = "Política de férias".encode(encoding)

    assert extract_text("a.txt", content, max_chars=100) == "Política de férias"


def test_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileError, match=r"\.exe"):
        extract_text("a.exe", b"MZ", max_chars=100)


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("corrupted.pdf", b"%PDF-1.4 garbage"),
        ("scanned.pdf", make_pdf("")),
        ("binary.txt", b"\x00\x01\x02"),
        ("empty.md", b"  \n"),
    ],
)
def test_unreadable_files(filename: str, content: bytes) -> None:
    with pytest.raises(UnreadableFileError):
        extract_text(filename, content, max_chars=100)


@pytest.mark.parametrize("content", [b"x" * 101, make_pdf("x" * 60, "x" * 60)])
def test_text_over_the_limit(content: bytes) -> None:
    filename = "a.pdf" if content.startswith(b"%PDF") else "a.txt"

    with pytest.raises(DocumentTooLargeError, match="100 characters"):
        extract_text(filename, content, max_chars=100)
