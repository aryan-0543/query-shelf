from types import SimpleNamespace

import pytest

import scripts.retrieval.manual_retrieval as manual_retrieval


def install_fake_retriever(monkeypatch, received_queries: list[str]) -> None:
    class FakeRetriever:
        def retrieve(self, query):
            received_queries.append(query.text)
            chunk = SimpleNamespace(
                text="A retrieved passage.",
                rank=1,
                chunk_id="doc::chunk::0",
                document_id="doc",
                page_numbers=(5,),
                distance=0.125,
            )
            return SimpleNamespace(
                query=query,
                total_chunks=1,
                query_embedding_seconds=0.1,
                vector_search_seconds=0.2,
                chunks=(chunk,),
            )

    monkeypatch.setattr(manual_retrieval, "Retriever", FakeRetriever)


def test_uses_existing_default_query_when_no_argument_is_supplied(
    monkeypatch, capsys
) -> None:
    received_queries: list[str] = []
    install_fake_retriever(monkeypatch, received_queries)

    manual_retrieval.main([])

    assert received_queries == [manual_retrieval.DEFAULT_QUERY]
    assert f"Query: {manual_retrieval.DEFAULT_QUERY}" in capsys.readouterr().out


def test_accepts_custom_positional_query_and_preserves_output(
    monkeypatch, capsys
) -> None:
    received_queries: list[str] = []
    install_fake_retriever(monkeypatch, received_queries)

    manual_retrieval.main(["  Custom retrieval question?  "])

    output = capsys.readouterr().out
    assert received_queries == ["Custom retrieval question?"]
    assert "Query: Custom retrieval question?" in output
    assert "Retrieved chunks: 1" in output
    assert "Rank 1: chunk_id=doc::chunk::0, document_id=doc, pages=(5,)" in output
    assert "Preview: A retrieved passage." in output


def test_help_exits_before_constructing_retriever(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        manual_retrieval,
        "Retriever",
        lambda: pytest.fail("retrieval should not run for --help"),
    )

    with pytest.raises(SystemExit) as raised:
        manual_retrieval.main(["--help"])

    assert raised.value.code == 0
    help_output = capsys.readouterr().out
    assert "usage:" in help_output
    assert "[query]" in help_output
    assert "defaults to the sample author question" in help_output
