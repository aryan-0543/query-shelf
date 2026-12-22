"""Run the frozen retrieval evaluation dataset against the configured vector store."""

from __future__ import annotations

import argparse
import json
import math
import sys
from statistics import mean
from time import perf_counter
from typing import Any

from app.retrieval.query import parse_query
from app.retrieval.retriever import RetrievedChunk, Retriever, RetrieverError
from evals.validate_dataset import (
    DATASET_PATH,
    load_records,
    matched_evidence_ids,
    validate_records,
)


def _chunk_for_matching(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "document_id": chunk.document_id,
        "page_numbers": chunk.page_numbers,
        "text": chunk.text,
    }


def _dcg(grades: list[int]) -> float:
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def score_answerable_question(
    record: dict[str, Any],
    chunks: tuple[RetrievedChunk, ...],
    k: int,
) -> dict[str, Any]:
    """Score one answerable question using distinct evidence coverage."""

    required_evidence = [
        item for item in record["evidence"] if item["required"] is True
    ]
    required_ids = {item["evidence_id"] for item in required_evidence}
    if not required_ids:
        raise ValueError(f"{record['question_id']} has no required evidence")

    top_chunks = chunks[:k]
    matcher_chunks = [_chunk_for_matching(chunk) for chunk in top_chunks]
    first_rank: dict[str, int] = {}
    matching_chunk_ids: dict[str, list[str]] = {
        evidence_id: [] for evidence_id in required_ids
    }
    for rank, (chunk, matcher_chunk) in enumerate(
        zip(top_chunks, matcher_chunks, strict=True), start=1
    ):
        for evidence_id in matched_evidence_ids(matcher_chunk, required_evidence):
            first_rank.setdefault(evidence_id, rank)
            matching_chunk_ids[evidence_id].append(chunk.chunk_id)

    covered_ids = set(first_rank)
    recall = len(covered_ids) / len(required_ids)
    evidence_mrr = mean(
        1 / first_rank[evidence_id] if evidence_id in first_rank else 0
        for evidence_id in required_ids
    )
    evidence_by_id = {item["evidence_id"]: item for item in record["evidence"]}
    first_match_rank: dict[str, int] = {}
    for rank, matcher_chunk in enumerate(matcher_chunks, start=1):
        for evidence_id in matched_evidence_ids(matcher_chunk, record["evidence"]):
            first_match_rank.setdefault(evidence_id, rank)

    dcg = 0.0
    next_evidence_rank = 1
    evidence_by_first_rank: dict[int, list[str]] = {}
    for evidence_id, rank in first_match_rank.items():
        evidence_by_first_rank.setdefault(rank, []).append(evidence_id)
    for rank in range(1, len(matcher_chunks) + 1):
        evidence_ids = evidence_by_first_rank.get(rank, [])
        start_rank = max(next_evidence_rank, rank)
        if evidence_ids:
            average_discount = mean(
                1 / math.log2(evidence_rank + 1)
                for evidence_rank in range(
                    start_rank, start_rank + len(evidence_ids)
                )
            )
            dcg += sum(
                (2 ** evidence_by_id[evidence_id]["relevance_grade"] - 1)
                * average_discount
                for evidence_id in evidence_ids
            )
            next_evidence_rank = start_rank + len(evidence_ids)
        else:
            next_evidence_rank = start_rank + 1

    ideal_dcg = _dcg(
        sorted(
            (item["relevance_grade"] for item in evidence_by_id.values()),
            reverse=True,
        )
    )

    return {
        "recall_at_k": recall,
        "complete_evidence": covered_ids == required_ids,
        "evidence_mrr": evidence_mrr,
        "ndcg_at_k": dcg / ideal_dcg if ideal_dcg else 0.0,
        "required_evidence_ids": sorted(required_ids),
        "matched_evidence_ids": sorted(covered_ids),
        "matching_chunk_ids": {
            evidence_id: matching_chunk_ids[evidence_id]
            for evidence_id in sorted(matching_chunk_ids)
            if matching_chunk_ids[evidence_id]
        },
    }


def evaluate_records(
    records: list[dict[str, Any]],
    *,
    k: int = 5,
    retriever: Retriever | None = None,
) -> dict[str, Any]:
    """Evaluate answerable retrieval metrics and report unanswerables separately."""

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    active_retriever = retriever if retriever is not None else Retriever()
    answerable_results: list[dict[str, Any]] = []
    unanswerable_results: list[dict[str, Any]] = []

    for record in records:
        query = parse_query(record["question"])
        started = perf_counter()
        retrieval = active_retriever.retrieve(query, top_k=k)
        retrieval_seconds = perf_counter() - started
        common = {
            "question_id": record["question_id"],
            "question": record["question"],
            "retrieved_chunk_ids": [chunk.chunk_id for chunk in retrieval.chunks],
            "retrieval_latency_seconds": retrieval_seconds,
            "query_embedding_seconds": retrieval.query_embedding_seconds,
            "vector_search_seconds": retrieval.vector_search_seconds,
        }
        if record["answerable"] is True:
            answerable_results.append(
                {
                    **common,
                    **score_answerable_question(record, retrieval.chunks, k),
                }
            )
        else:
            unanswerable_results.append(
                {
                    **common,
                    "abstention_evaluation": "not_evaluated",
                }
            )

    if not answerable_results:
        raise ValueError("Dataset contains no answerable questions")
    all_results = answerable_results + unanswerable_results
    aggregates = {
        "recall_at_k": mean(item["recall_at_k"] for item in answerable_results),
        "complete_evidence_rate": mean(
            item["complete_evidence"] for item in answerable_results
        ),
        "evidence_mrr": mean(item["evidence_mrr"] for item in answerable_results),
        "ndcg_at_k": mean(item["ndcg_at_k"] for item in answerable_results),
        "mean_retrieval_latency_seconds": mean(
            item["retrieval_latency_seconds"] for item in all_results
        ),
        "answerable_mean_retrieval_latency_seconds": mean(
            item["retrieval_latency_seconds"] for item in answerable_results
        ),
        "unanswerable_mean_retrieval_latency_seconds": (
            mean(item["retrieval_latency_seconds"] for item in unanswerable_results)
            if unanswerable_results
            else None
        ),
    }
    return {
        "k": k,
        "answerable_question_count": len(answerable_results),
        "unanswerable_question_count": len(unanswerable_results),
        "aggregates": aggregates,
        "answerable_results": answerable_results,
        "unanswerable_results": unanswerable_results,
        "abstention_evaluation": {
            "status": "not_evaluated",
            "correct_abstention_rate": None,
            "unsupported_answer_rate": None,
            "reason": (
                "This retrieval-only runner does not generate answers; returned "
                "chunks alone cannot establish abstention or unsupported claims."
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-k",
        "--k",
        type=int,
        default=5,
        help="number of ranked chunks to evaluate (default: 5)",
    )
    args = parser.parse_args(argv)
    if args.k <= 0:
        parser.error("-k must be a positive integer")

    try:
        records = load_records(DATASET_PATH)
        validation_errors = validate_records(records)
        if validation_errors:
            raise ValueError("Dataset validation failed: " + "; ".join(validation_errors))
        report = evaluate_records(records, k=args.k)
    except (OSError, ValueError, RetrieverError) as error:
        print(f"Retrieval evaluation failed: {error}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
