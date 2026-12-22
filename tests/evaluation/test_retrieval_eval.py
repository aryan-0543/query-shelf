from types import SimpleNamespace

import pytest

from evals.run_retrieval_eval import evaluate_records, score_answerable_question


def evidence(evidence_id: str, *, required: bool, grade: int, term: str) -> dict:
    return {
        "evidence_id": evidence_id,
        "document_id": "doc",
        "page_numbers": [1],
        "match_terms": [term],
        "required": required,
        "relevance_grade": grade,
    }


def chunk(chunk_id: str, text: str, rank: int) -> SimpleNamespace:
    return SimpleNamespace(
        chunk_id=chunk_id,
        text=text,
        document_id="doc",
        page_numbers=(1,),
        rank=rank,
    )


def test_metrics_deduplicate_repeated_chunks_and_include_optional_ideal_grade() -> None:
    record = {
        "question_id": "RQ001",
        "evidence": [
            evidence("required", required=True, grade=3, term="direct"),
            evidence("optional", required=False, grade=2, term="context"),
        ],
    }
    result = score_answerable_question(
        record,
        (
            chunk("first", "direct", 1),
            chunk("repeat", "direct", 2),
            chunk("context", "context", 3),
        ),
        3,
    )

    expected_ndcg = (7 + 3 / 2) / (7 + 3 / 1.584962500721156)
    assert result["recall_at_k"] == 1
    assert result["complete_evidence"] is True
    assert result["evidence_mrr"] == 1
    assert result["ndcg_at_k"] == pytest.approx(expected_ndcg)
    assert result["matching_chunk_ids"] == {"required": ["first", "repeat"]}


def test_ndcg_keeps_multiple_evidence_records_as_independent_units() -> None:
    record = {
        "question_id": "RQ004",
        "evidence": [
            evidence("first", required=True, grade=3, term="first"),
            evidence("second", required=True, grade=3, term="second"),
        ],
    }

    result = score_answerable_question(
        record,
        (chunk("combined", "first and second", 1),),
        1,
    )

    assert result["recall_at_k"] == 1
    assert result["ndcg_at_k"] == pytest.approx(1.0)


def test_ndcg_overlapping_chunks_do_not_repeat_evidence_credit() -> None:
    record = {
        "question_id": "RQ005",
        "evidence": [
            evidence("required", required=True, grade=3, term="direct"),
            evidence("context", required=False, grade=2, term="context"),
            evidence("additional", required=False, grade=2, term="additional"),
        ],
    }

    result = score_answerable_question(
        record,
        (
            chunk("overlap-one", "direct context", 1),
            chunk("overlap-two", "context additional", 2),
        ),
        2,
    )

    tied_discount = (1 + 1 / 1.584962500721156) / 2
    expected_dcg = (7 + 3) * tied_discount + 3 / 2
    expected_idcg = 7 + 3 / 1.584962500721156 + 3 / 2
    assert result["ndcg_at_k"] == pytest.approx(expected_dcg / expected_idcg)


def test_ndcg_ideal_ranking_is_independent_of_retrieved_chunk_overlap() -> None:
    record = {
        "question_id": "RQ006",
        "evidence": [
            evidence("required", required=True, grade=3, term="direct"),
            evidence("optional", required=False, grade=2, term="context"),
        ],
    }

    separate = score_answerable_question(
        record,
        (chunk("direct", "direct", 1), chunk("context", "context", 2)),
        2,
    )
    overlapping = score_answerable_question(
        record,
        (chunk("combined", "direct context", 1),),
        2,
    )

    ideal_dcg = 7 + 3 / 1.584962500721156
    tied_actual_dcg = (7 + 3) * (1 + 1 / 1.584962500721156) / 2
    assert separate["ndcg_at_k"] == pytest.approx(1.0)
    assert overlapping["ndcg_at_k"] == pytest.approx(tied_actual_dcg / ideal_dcg)


def test_evidence_mrr_averages_first_rank_per_required_evidence() -> None:
    record = {
        "question_id": "RQ002",
        "evidence": [
            evidence("one", required=True, grade=3, term="first"),
            evidence("two", required=True, grade=3, term="second"),
        ],
    }
    result = score_answerable_question(
        record,
        (chunk("rank-one", "first", 1), chunk("rank-two", "second", 2)),
        2,
    )

    assert result["recall_at_k"] == 1
    assert result["evidence_mrr"] == pytest.approx(0.75)


def test_scoring_uses_only_the_first_k_chunks() -> None:
    record = {
        "question_id": "RQ003",
        "evidence": [evidence("required", required=True, grade=3, term="answer")],
    }

    result = score_answerable_question(
        record,
        (chunk("first", "unrelated", 1), chunk("second", "answer", 2)),
        1,
    )

    assert result["recall_at_k"] == 0
    assert result["evidence_mrr"] == 0
    assert result["ndcg_at_k"] == 0


def test_evaluate_records_separates_answerable_and_unanswerable_questions(
    monkeypatch,
) -> None:
    records = [
        {
            "question_id": "RQ001",
            "question": "Answerable?",
            "answerable": True,
            "evidence": [evidence("required", required=True, grade=3, term="answer")],
        },
        {
            "question_id": "RQ002",
            "question": "Unanswerable?",
            "answerable": False,
            "evidence": [],
        },
    ]

    class FakeRetriever:
        def __init__(self) -> None:
            self.calls = []

        def retrieve(self, query, *, top_k):
            self.calls.append((query.text, top_k))
            chunks = (
                (chunk("found", "answer", 1),)
                if query.text == "Answerable?"
                else ()
            )
            return SimpleNamespace(
                chunks=chunks,
                query_embedding_seconds=0.01,
                vector_search_seconds=0.02,
            )

    retriever = FakeRetriever()
    clock = iter([10.0, 10.4, 20.0, 20.2])
    monkeypatch.setattr(
        "evals.run_retrieval_eval.perf_counter", lambda: next(clock)
    )
    report = evaluate_records(records, k=3, retriever=retriever)

    assert retriever.calls == [("Answerable?", 3), ("Unanswerable?", 3)]
    assert report["answerable_question_count"] == 1
    assert report["unanswerable_question_count"] == 1
    assert report["aggregates"]["recall_at_k"] == 1
    assert report["aggregates"]["mean_retrieval_latency_seconds"] == pytest.approx(
        0.3
    )
    assert report["answerable_results"][0]["retrieval_latency_seconds"] == pytest.approx(
        0.4
    )
    assert report["unanswerable_results"][0][
        "retrieval_latency_seconds"
    ] == pytest.approx(0.2)
    assert (
        report["unanswerable_results"][0]["abstention_evaluation"]
        == "not_evaluated"
    )
    assert report["abstention_evaluation"]["correct_abstention_rate"] is None


@pytest.mark.parametrize("k", [True, False, 0, -1, 1.5])
def test_evaluate_records_rejects_invalid_k(k) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_records([], k=k)
