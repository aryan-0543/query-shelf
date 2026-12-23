"""Index one or more local PDFs or list documents in ChromaDB."""

import argparse
from pathlib import Path
from time import perf_counter

from app.indexing.chunker import ChunkingError, TextChunk
from app.indexing.chunk_strategies import chunk_pages_langchain as chunk_pages
from app.ingestion.document_identity import content_fingerprint, document_id
from app.ingestion.document_loader import DocumentLoadError, load_pdf
from app.indexing.embeddings import (
    DEFAULT_BATCH_SIZE,
    EmbeddingError,
    embed_chunks,
)
from app.ingestion.pdf_extractor import TextExtractionError, extract_text
from app.indexing.vector_store import VectorStore, VectorStoreError

DEFAULT_PDF_DIRECTORY = Path("Data/sample_pdfs")


def main(argv: list[str] | None = None) -> int:
    """Index supplied PDFs, or PDFs in the default sample directory."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pdf_paths",
        nargs="*",
        type=Path,
        help="PDF paths to index (defaults to all PDFs in Data/sample_pdfs)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list documents currently represented in the ChromaDB collection",
    )
    args = parser.parse_args(argv)
    if args.list and args.pdf_paths:
        parser.error("PDF paths cannot be supplied together with --list")

    vector_store = VectorStore()
    if args.list:
        _print_indexed_documents(vector_store)
        return 0

    pdf_paths = args.pdf_paths or _pdfs_in_default_directory()
    if not pdf_paths:
        print(f"No PDF files found in {DEFAULT_PDF_DIRECTORY}")
        return 1

    failed = False
    for pdf_path in pdf_paths:
        try:
            _index_pdf(pdf_path, vector_store)
        except (
            DocumentLoadError,
            ChunkingError,
            TextExtractionError,
            EmbeddingError,
            VectorStoreError,
            OSError,
        ) as error:
            failed = True
            print(f"Unable to index {pdf_path}: {error}")
    return 1 if failed else 0


def _pdfs_in_default_directory() -> list[Path]:
    if not DEFAULT_PDF_DIRECTORY.is_dir():
        return []
    return sorted(
        path
        for path in DEFAULT_PDF_DIRECTORY.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


def _print_indexed_documents(vector_store: VectorStore) -> None:
    documents = vector_store.list_documents()
    print("Document ID | Filename | Number of chunks | Status")
    if not documents:
        print("(No indexed documents found.)")
        return
    for document in documents:
        print(
            f"{document.document_id} | {document.source_filename} | "
            f"{document.chunk_count} | {document.status}"
        )


def _index_pdf(pdf_path: Path, vector_store: VectorStore) -> None:
    """Extract, chunk, embed, and replace only the requested document."""

    document = None
    try:
        print(f"Loading PDF: {pdf_path}")
        document = load_pdf(pdf_path)
        current_document_id = document_id(pdf_path)
        current_fingerprint = content_fingerprint(pdf_path)

        print(f"Total pages: {document.page_count}")
        extraction_started = perf_counter()
        pages = extract_text(document)
        extraction_elapsed = perf_counter() - extraction_started

        pages_with_text = sum(bool(page.text.strip()) for page in pages)
        empty_pages = len(pages) - pages_with_text
        total_characters = sum(len(page.text) for page in pages)
        unchanged_before_processing = vector_store.is_current_document(
            current_document_id,
            current_fingerprint,
        )

        chunking_started = perf_counter()
        chunks = (
            []
            if unchanged_before_processing
            else chunk_pages(
                pages,
                current_document_id,
                source_filename=pdf_path.name,
            )
        )
        chunking_elapsed = perf_counter() - chunking_started

        embedding_started = perf_counter()
        embedded_chunks = (
            []
            if unchanged_before_processing
            else embed_chunks(chunks, batch_size=DEFAULT_BATCH_SIZE)
        )
        embedding_elapsed = perf_counter() - embedding_started

        changed = vector_store.replace_document(
            current_document_id,
            current_fingerprint,
            embedded_chunks,
            source_filename=pdf_path.name,
        )

        document_stats = vector_store.get_document_stats(current_document_id)
        retrieved_count = sum(
            vector_store.get_by_id(stored_id) is not None
            for stored_id in document_stats.chunk_ids
        )

        print(f"Text extraction completed successfully ({extraction_elapsed:.2f}s).")
        print(f"Pages processed: {len(pages)}/{document.page_count}")
        print(f"Pages containing text: {pages_with_text}")
        print(f"Empty pages: {empty_pages}")
        print(f"Total characters extracted: {total_characters}")
        print(f"Chunking completed successfully ({chunking_elapsed:.2f}s).")
        print(f"Total chunks: {len(chunks)}")
        print(
            f"Embedding generation completed successfully ({embedding_elapsed:.2f}s)."
        )
        print(f"Total embeddings: {len(embedded_chunks)}")
        dimensions = document_stats.embedding_dimension or 0
        print(f"Embedding dimensions: {dimensions}")
        print(f"Embedding batch size: {DEFAULT_BATCH_SIZE}")
        print(f"Document fingerprint: {current_fingerprint}")
        print(f"Document replacement performed: {changed}")
        print(
            f"Unchanged re-index skipped: "
            f"{unchanged_before_processing}"
        )
        if unchanged_before_processing:
            print(
                "Document unchanged; re-indexing skipped. "
                "Existing chunks are preserved in ChromaDB."
            )
        print(f"Chunks processed this run: {len(chunks)}")
        print(f"Embeddings generated this run: {len(embedded_chunks)}")
        print(f"Chunks already stored in ChromaDB: {document_stats.chunk_count}")
        print(f"Chunks retrieved by ID: {retrieved_count}")
        print(
            f"  Pages: {document.page_count} total, {pages_with_text} non-empty | "
            f"Processed: {len(chunks)} | Generated: {len(embedded_chunks)} | "
            f"Stored: {document_stats.chunk_count} | Dimensions: {dimensions} | "
            f"Retrieved: {retrieved_count}"
        )
        print("Chunk metadata examples:")
        for embedded_chunk in embedded_chunks[:3]:
            print(f"  {chunk_metadata_summary(embedded_chunk.chunk)}")
    finally:
        if document is not None:
            document.close()
            print("PDF document closed.")


def chunk_metadata_summary(chunk: TextChunk) -> str:
    """Return chunk source metadata without exposing its text."""

    return (
        f"document_id={chunk.document_id!r}, "
        f"source_filename={chunk.source_filename!r}, "
        f"pages={chunk.page_numbers}, "
        f"chunk_index={chunk.chunk_index}, "
        f"token_count={chunk.token_count}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
