"""Chunking strategies used by production ingestion and benchmarks."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from app.config.model_config import MODEL_MAX_LENGTH, MODEL_NAME
from app.indexing.chunker import ChunkingError, TextChunk
from app.ingestion.pdf_extractor import PageText


def _load_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_NAME)


def _encoded_length(tokenizer: Any, text: str) -> int:
    try:
        return len(
            tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
            )
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ChunkingError("Unable to tokenize extracted PDF text") from error


def _offsets(tokenizer: Any, text: str) -> tuple[list[int], list[int]]:
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
        )
        offsets = encoded["offset_mapping"]
        if hasattr(offsets, "tolist"):
            offsets = offsets.tolist()
        return (
            [int(offset[0]) for offset in offsets],
            [int(offset[1]) for offset in offsets],
        )
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        if not hasattr(tokenizer, "encode"):
            raise ChunkingError("Tokenizer cannot produce source offsets")
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            return [], []
        positions: list[int] = []
        for match in re.finditer(r"\S+", text):
            positions.extend([match.start()] * max(1, len(match.group()) // 1))
        if len(positions) < len(ids):
            positions.extend([len(text)] * (len(ids) - len(positions)))
        return positions[: len(ids)], positions[: len(ids)]


def _preferred_boundary(text: str, start: int, end: int) -> int:
    """Choose a paragraph or sentence boundary near the token-based end."""

    window = text[start:end]
    separators = (
        (r"\n\s*\n", 0),
        ("\n", 1),
        (r"[.!?][\"')\]]*\s+", 2),
    )
    for pattern, _ in separators:
        matches = list(re.finditer(pattern, window))
        if matches:
            candidates = [
                start + match.end()
                for match in matches
                if start + match.end() <= end
            ]
            if candidates:
                minimum = end - max(40, (end - start) // 4)
                return max(
                    (candidate for candidate in candidates if candidate >= minimum),
                    default=max(candidate for candidate in candidates),
                )
    return end


def chunk_pages_source_preserving(
    pages: Iterable[PageText],
    document_id: str,
    *,
    source_filename: str | None = None,
    tokenizer: Any | None = None,
    chunk_size: int = 202,
    overlap: int = 42,
) -> list[TextChunk]:
    """Create source-substring chunks with paragraph/sentence preference."""

    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
        or chunk_size > MODEL_MAX_LENGTH
    ):
        raise ValueError("chunk_size must be between 1 and 256")
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or overlap < 0
        or overlap >= chunk_size
    ):
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    tokenizer = tokenizer or _load_tokenizer()
    special_count = tokenizer.num_special_tokens_to_add(pair=False)
    text_token_limit = chunk_size - special_count
    if text_token_limit <= overlap:
        raise ValueError("chunk_size must leave room beyond the overlap")

    chunks: list[TextChunk] = []
    for page in pages:
        text = page.text
        if not text.strip():
            continue

        starts, ends = _offsets(tokenizer, text)
        if not starts:
            continue
        token_index = 0
        while token_index < len(starts):
            end_token = min(token_index + text_token_limit, len(starts))
            char_start = starts[token_index]
            char_end = ends[end_token - 1]
            if end_token == len(starts):
                char_end = len(text)
            else:
                char_end = _preferred_boundary(text, char_start, char_end)

            chunk_text = text[char_start:char_end]
            if not chunk_text.strip():
                char_end = ends[end_token - 1]
                chunk_text = text[char_start:char_end]

            while _encoded_length(tokenizer, chunk_text) > chunk_size and char_end > char_start:
                char_end = text.rfind(" ", char_start, char_end)
                if char_end <= char_start:
                    char_end = text.rfind("\n", char_start, char_end)
                if char_end <= char_start:
                    char_end = ends[end_token - 1]
                    break
                chunk_text = text[char_start:char_end]

            encoded_count = _encoded_length(tokenizer, chunk_text)
            if encoded_count > chunk_size:
                raise ChunkingError(
                    f"Unable to create a {chunk_size}-token chunk on page "
                    f"{page.page_number}"
                )
            chunks.append(
                TextChunk(
                    document_id=document_id,
                    page_numbers=(page.page_number,),
                    chunk_index=len(chunks),
                    text=chunk_text,
                    token_count=encoded_count,
                    source_filename=source_filename,
                )
            )

            if char_end >= len(text):
                break
            next_token = max(end_token - overlap, token_index + 1)
            while next_token < len(starts) and starts[next_token] < char_start:
                next_token += 1
            token_index = next_token

    return chunks


def chunk_pages_langchain(
    pages: Iterable[PageText],
    document_id: str,
    *,
    source_filename: str | None = None,
    tokenizer: Any | None = None,
    chunk_size: int = 202,
    overlap: int = 42,
) -> list[TextChunk]:
    """Use RecursiveCharacterTextSplitter for production token-aware chunking."""

    if chunk_size <= 0 or chunk_size > MODEL_MAX_LENGTH:
        raise ValueError("chunk_size must be between 1 and 256")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as error:
        raise ChunkingError(
            "langchain-text-splitters is required for LangChain chunking"
        ) from error

    tokenizer = tokenizer or _load_tokenizer()
    length_function = lambda value: _encoded_length(tokenizer, value)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=length_function,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    )

    chunks: list[TextChunk] = []
    for page in pages:
        if not page.text.strip():
            continue
        for text in splitter.split_text(page.text):
            if not text.strip():
                continue
            encoded_count = length_function(text)
            if encoded_count > chunk_size:
                raise ChunkingError(
                    f"LangChain chunk exceeds {chunk_size} tokens on page "
                    f"{page.page_number}"
                )
            chunks.append(
                TextChunk(
                    document_id=document_id,
                    page_numbers=(page.page_number,),
                    chunk_index=len(chunks),
                    text=text,
                    token_count=encoded_count,
                    source_filename=source_filename,
                )
            )
    return chunks
