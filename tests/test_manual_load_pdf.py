from pathlib import Path

import numpy as np
import pymupdf

import scripts.ingestion.manual_load_pdf as manual_load_pdf
from app.indexing.chunker import TextChunk
from app.indexing.chunk_strategies import chunk_pages_langchain
from app.indexing.embeddings import EmbeddedChunk, EXPECTED_EMBEDDING_DIMENSION
from app.indexing.vector_store import VectorStore


def test_production_ingestion_uses_e2_langchain_chunker() -> None:
    assert manual_load_pdf.chunk_pages is chunk_pages_langchain


def create_pdf(path: Path, pages: list[str]) -> None:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.save(path)
    document.close()


def configure_ingestion(monkeypatch, storage_path: Path):
    store = VectorStore(storage_path)
    embedding_calls: list[list[str]] = []

    def fake_chunk_pages(pages, current_document_id, *, source_filename):
        return [
            TextChunk(
                document_id=current_document_id,
                page_numbers=(page.page_number,),
                chunk_index=index,
                text=page.text.strip(),
                token_count=1,
                source_filename=source_filename,
            )
            for index, page in enumerate(pages)
            if page.text.strip()
        ]

    def fake_embed_chunks(chunks, *, batch_size):
        embedding_calls.append([chunk.text for chunk in chunks])
        return [
            EmbeddedChunk(
                chunk=chunk,
                embedding=np.full(
                    EXPECTED_EMBEDDING_DIMENSION,
                    float(chunk.chunk_index + 1),
                    dtype=np.float32,
                ),
            )
            for chunk in chunks
        ]

    monkeypatch.setattr(manual_load_pdf, "VectorStore", lambda: store)
    monkeypatch.setattr(manual_load_pdf, "chunk_pages", fake_chunk_pages)
    monkeypatch.setattr(manual_load_pdf, "embed_chunks", fake_embed_chunks)
    return store, embedding_calls


def test_three_pdf_ingestion_coexists_with_distinct_sources(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    pdf_paths = [
        tmp_path / "climate_report.pdf",
        tmp_path / "technology_report.pdf",
        tmp_path / "research_paper.pdf",
    ]
    for path, text in zip(
        pdf_paths,
        ["Climate findings", "Technology findings", "Research findings"],
        strict=True,
    ):
        create_pdf(path, [text, "Page two"])
    store, _ = configure_ingestion(monkeypatch, tmp_path / "chroma")
    monkeypatch.setattr(manual_load_pdf, "DEFAULT_PDF_DIRECTORY", tmp_path)

    assert manual_load_pdf.main([]) == 0

    documents = store.list_documents()
    assert {document.source_filename for document in documents} == {
        "climate_report.pdf",
        "technology_report.pdf",
        "research_paper.pdf",
    }
    assert all(document.chunk_count == 2 for document in documents)
    assert sum(document.chunk_count for document in documents) == 6
    all_chunk_ids = [
        chunk_id
        for document in documents
        for chunk_id in store.get_document_stats(document.document_id).chunk_ids
    ]
    assert len(all_chunk_ids) == len(set(all_chunk_ids)) == 6

    page_one_chunks = [
        store.get_by_id(chunk_id)
        for document in documents
        for chunk_id in store.get_document_stats(document.document_id).chunk_ids
    ]
    assert {
        (chunk.source_filename, tuple(chunk.page_numbers))
        for chunk in page_one_chunks
        if chunk is not None
    } == {
        (filename, page)
        for filename in (
            "climate_report.pdf",
            "technology_report.pdf",
            "research_paper.pdf",
        )
        for page in ((1,), (2,))
    }


def test_indexing_document_b_does_not_remove_document_a(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    first_path = tmp_path / "document_a.pdf"
    second_path = tmp_path / "document_b.pdf"
    create_pdf(first_path, ["Document A"])
    create_pdf(second_path, ["Document B"])
    store, _ = configure_ingestion(monkeypatch, tmp_path / "chroma")

    assert manual_load_pdf.main([str(first_path)]) == 0
    first_id = next(
        document.document_id
        for document in store.list_documents()
        if document.source_filename == first_path.name
    )
    first_chunk_ids = store.get_document_stats(first_id).chunk_ids

    assert manual_load_pdf.main([str(second_path)]) == 0

    assert all(store.get_by_id(chunk_id) is not None for chunk_id in first_chunk_ids)
    assert {document.source_filename for document in store.list_documents()} == {
        first_path.name,
        second_path.name,
    }


def test_replacing_document_b_only_changes_b_and_skips_unchanged_embedding(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    first_path = tmp_path / "document_a.pdf"
    second_path = tmp_path / "document_b.pdf"
    create_pdf(first_path, ["Document A"])
    create_pdf(second_path, ["Original B"])
    store, embedding_calls = configure_ingestion(monkeypatch, tmp_path / "chroma")
    manual_load_pdf.main([str(first_path), str(second_path)])

    documents = {doc.source_filename: doc for doc in store.list_documents()}
    first_ids = store.get_document_stats(
        documents[first_path.name].document_id
    ).chunk_ids
    second_ids = store.get_document_stats(
        documents[second_path.name].document_id
    ).chunk_ids
    assert manual_load_pdf.main([str(second_path)]) == 0
    assert len(embedding_calls) == 2
    assert (
        store.get_document_stats(documents[second_path.name].document_id).chunk_ids
        == second_ids
    )

    create_pdf(second_path, ["Updated B", "Additional B"])
    assert manual_load_pdf.main([str(second_path)]) == 0

    updated_b = store.get_document_stats(documents[second_path.name].document_id)
    assert updated_b.chunk_count == 2
    assert updated_b.chunk_ids[0] == second_ids[0]
    updated_chunk = store.get_by_id(second_ids[0])
    assert updated_chunk is not None
    assert updated_chunk.text == "Updated B"
    assert all(store.get_by_id(chunk_id) is not None for chunk_id in first_ids)
    assert len(embedding_calls) == 3


def test_listing_option_displays_documents_from_collection(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    pdf_path = tmp_path / "climate_report.pdf"
    create_pdf(pdf_path, ["Page one", "Page two"])
    store, _ = configure_ingestion(monkeypatch, tmp_path / "chroma")
    manual_load_pdf.main([str(pdf_path)])

    assert manual_load_pdf.main(["--list"]) == 0

    output = capsys.readouterr().out
    assert "Document ID | Filename | Number of chunks | Status" in output
    expected_line = (
        f"{next(iter(store.list_documents())).document_id} | "
        "climate_report.pdf | 2 | Indexed"
    )
    assert expected_line in output


def test_invalid_pdf_does_not_prevent_later_paths_from_indexing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    valid_path = tmp_path / "valid.pdf"
    create_pdf(valid_path, ["Valid document"])
    store, _ = configure_ingestion(monkeypatch, tmp_path / "chroma")

    result = manual_load_pdf.main(
        [str(tmp_path / "missing.pdf"), str(valid_path)]
    )

    assert result == 1
    assert [document.source_filename for document in store.list_documents()] == [
        "valid.pdf"
    ]
