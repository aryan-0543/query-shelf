import pytest

from app.indexing.chunk_strategies import (
    chunk_pages_langchain,
    chunk_pages_source_preserving,
)
from app.ingestion.pdf_extractor import PageText


class OffsetTokenizer:
    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 2

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = False,
    ) -> list[int]:
        words = text.split()
        return ([101] if add_special_tokens else []) + list(range(len(words))) + (
            [102] if add_special_tokens else []
        )

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
        return_attention_mask: bool = False,
    ) -> dict:
        offsets = []
        for match in __import__("re").finditer(r"\S+", text):
            offsets.append((match.start(), match.end()))
        return {"offset_mapping": offsets}


def test_source_preserving_chunk_keeps_mixed_case_code_and_punctuation() -> None:
    text = "def RunJob():\n    if value != None:\n        print('PageData')\n"

    chunks = chunk_pages_source_preserving(
        [PageText(page_number=3, text=text)],
        "document",
        source_filename="code.pdf",
        tokenizer=OffsetTokenizer(),
        chunk_size=256,
        overlap=8,
    )

    assert len(chunks) == 1
    assert chunks[0].text == text
    assert "RunJob" in chunks[0].text
    assert "!=" in chunks[0].text
    assert "\n    " in chunks[0].text
    assert chunks[0].source_filename == "code.pdf"


def test_source_preserving_chunk_handles_oversized_paragraph_and_limit() -> None:
    text = " ".join(f"word{index}" for index in range(300))

    chunks = chunk_pages_source_preserving(
        [PageText(page_number=1, text=text)],
        "document",
        tokenizer=OffsetTokenizer(),
        chunk_size=128,
        overlap=32,
    )

    assert len(chunks) > 1
    assert all(chunk.token_count <= 128 for chunk in chunks)
    assert all(chunk.page_numbers == (1,) for chunk in chunks)


def test_source_preserving_empty_page_and_metadata() -> None:
    assert chunk_pages_source_preserving(
        [PageText(page_number=4, text="\n\n ")],
        "document",
        tokenizer=OffsetTokenizer(),
    ) == []

    chunks = chunk_pages_source_preserving(
        [PageText(page_number=4, text="A short paragraph.")],
        "document",
        source_filename="notes.pdf",
        tokenizer=OffsetTokenizer(),
    )
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_numbers == (4,)
    assert chunks[0].document_id == "document"
    assert chunks[0].source_filename == "notes.pdf"


def test_langchain_strategy_preserves_metadata_and_limit() -> None:
    text = "Paragraph one.\n\nParagraph two has PageData != None.\nFinal line."

    chunks = chunk_pages_langchain(
        [PageText(page_number=6, text=text)],
        "document",
        source_filename="langchain.pdf",
        tokenizer=OffsetTokenizer(),
        chunk_size=128,
        overlap=16,
    )

    assert chunks
    assert all(chunk.token_count <= 128 for chunk in chunks)
    assert all(chunk.page_numbers == (6,) for chunk in chunks)
    assert all(chunk.source_filename == "langchain.pdf" for chunk in chunks)
    assert "".join(chunks[0].text) in text
