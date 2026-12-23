"""Run the Query Shelf chunking benchmark matrix against isolated collections."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

from app.config.model_config import MODEL_MAX_LENGTH
from app.indexing.chunk_strategies import (
    chunk_pages_langchain,
    chunk_pages_source_preserving,
)
from app.indexing.chunker import chunk_pages
from app.indexing.embeddings import EmbeddingError, embed_chunks, load_embedding_model
from app.indexing.vector_store import VectorStore
from app.ingestion.document_identity import content_fingerprint, document_id
from app.ingestion.document_loader import load_pdf
from app.ingestion.pdf_extractor import extract_text
from app.retrieval.retriever import Retriever
from evals.run_retrieval_eval import evaluate_records
from evals.validate_dataset import (
    DATASET_PATH,
    DOCUMENTS,
    load_records,
    validate_records,
)

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "Data" / "sample_pdfs"
BENCHMARK_STORAGE = ROOT / "Data" / "chroma_benchmark"
RESULTS_PATH = ROOT / "evals" / "chunking_benchmark_results.json"
REPORT_JSON_PATH = ROOT / "evals" / "chunking_benchmark_comparison.json"
REPORT_MARKDOWN_PATH = ROOT / "evals" / "chunking_benchmark_comparison.md"
CORRECTED_BASELINE_PATH = ROOT / "evals" / "baseline_k5_corrected_v2.json"


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    strategy: str
    size: int
    overlap: int
    collection_name: str


EXPERIMENTS = (
    Experiment("E0", "existing_custom", 202, 42, "benchmark_e0_baseline"),
    Experiment("E1", "source_preserving_custom", 202, 42, "benchmark_e1_custom_202_42"),
    Experiment("E2", "langchain_recursive", 202, 42, "benchmark_e2_langchain_202_42"),
    Experiment("E3", "source_preserving_custom", 128, 32, "benchmark_e3_custom_128_32"),
    Experiment("E4", "source_preserving_custom", 192, 32, "benchmark_e4_custom_192_32"),
    Experiment("E5", "source_preserving_custom", 240, 32, "benchmark_e5_custom_240_32"),
    Experiment("E6", "langchain_recursive", 128, 32, "benchmark_e6_langchain_128_32"),
    Experiment("E7", "langchain_recursive", 192, 32, "benchmark_e7_langchain_192_32"),
)


def _fingerprint_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def benchmark_fingerprint() -> dict[str, str]:
    fingerprint: dict[str, str] = {"dataset": _fingerprint_file(DATASET_PATH)}
    for path in sorted(PDF_DIR.glob("*.pdf")):
        fingerprint[path.name] = _fingerprint_file(path)
    fingerprint["retrieval_k"] = "5"
    fingerprint["model"] = "sentence-transformers/all-MiniLM-L6-v2"
    fingerprint["model_max_length"] = str(MODEL_MAX_LENGTH)
    return fingerprint


def _load_results(path: Path = RESULTS_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"fingerprint": benchmark_fingerprint(), "experiments": []}
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Unable to read benchmark results: {error}") from error
    if not isinstance(result, dict):
        raise RuntimeError("Benchmark results must be a JSON object")
    return result


def _save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _expected_pdfs() -> list[Path]:
    return [
        PDF_DIR / filename
        for _, (filename, _, _) in sorted(DOCUMENTS.items())
    ]


def _chunk_for_experiment(
    experiment: Experiment,
    pages: list,
    document_identifier: str,
    source_filename: str,
    tokenizer: object,
) -> list:
    if experiment.strategy == "existing_custom":
        return chunk_pages(
            pages,
            document_identifier,
            source_filename=source_filename,
            tokenizer=tokenizer,
            chunk_size=experiment.size,
            overlap=experiment.overlap,
        )
    if experiment.strategy == "source_preserving_custom":
        return chunk_pages_source_preserving(
            pages,
            document_identifier,
            source_filename=source_filename,
            tokenizer=tokenizer,
            chunk_size=experiment.size,
            overlap=experiment.overlap,
        )
    if experiment.strategy == "langchain_recursive":
        return chunk_pages_langchain(
            pages,
            document_identifier,
            source_filename=source_filename,
            tokenizer=tokenizer,
            chunk_size=experiment.size,
            overlap=experiment.overlap,
        )
    raise ValueError(f"Unknown chunking strategy: {experiment.strategy}")


def _correctness_checks(
    experiment: Experiment,
    chunks_by_document: dict[str, list],
) -> dict[str, object]:
    expected = {
        document_id(str(path)): (path.name, content_fingerprint(str(path)))
        for path in _expected_pdfs()
    }
    checks: dict[str, object] = {
        "all_expected_documents_indexed": set(chunks_by_document) == set(expected),
        "document_ids_and_filenames_correct": True,
        "page_metadata_preserved": True,
        "chunks_within_embedding_limit": True,
        "dataset_and_evidence_logic_unchanged": True,
        "collection_isolated": experiment.collection_name.startswith("benchmark_"),
    }
    for identifier, chunks in chunks_by_document.items():
        expected_filename, expected_fingerprint = expected.get(
            identifier,
            (None, None),
        )
        for chunk in chunks:
            if chunk.source_filename != expected_filename:
                checks["document_ids_and_filenames_correct"] = False
            if not chunk.page_numbers or any(page < 1 for page in chunk.page_numbers):
                checks["page_metadata_preserved"] = False
            if chunk.token_count > MODEL_MAX_LENGTH:
                checks["chunks_within_embedding_limit"] = False

    dataset_errors = validate_records(load_records(DATASET_PATH))
    checks["dataset_and_evidence_logic_unchanged"] = not dataset_errors
    checks["dataset_validation_errors"] = dataset_errors
    checks["invalid"] = not all(
        value is True
        for key, value in checks.items()
        if key != "dataset_validation_errors"
    )
    return checks


def run_corrected_baseline() -> dict[str, object]:
    """Regenerate the K=5 baseline against the existing production collection."""

    records = load_records(DATASET_PATH)
    validation_errors = validate_records(records)
    if validation_errors:
        raise RuntimeError(
            "Dataset validation failed: " + "; ".join(validation_errors)
        )
    report = evaluate_records(records, k=5)
    payload: dict[str, object] = {
        "baseline_version": "corrected-v2",
        "nDCG_method": "distinct evidence records",
        "k": 5,
        "dataset_fingerprint": _fingerprint_file(DATASET_PATH),
        "collection_name": "document_chunks",
        **report,
    }
    _save_json(CORRECTED_BASELINE_PATH, payload)
    return payload


def run_experiment(
    experiment: Experiment,
    *,
    model: object,
    dataset_records: list[dict[str, object]],
) -> dict[str, object]:
    started = perf_counter()
    chunks_by_document: dict[str, list] = {}
    store = VectorStore(
        storage_path=BENCHMARK_STORAGE,
        collection_name=experiment.collection_name,
    )
    total_chunks = 0
    indexing_failures = 0
    evaluation_failures = 0
    tokenizer = getattr(model, "tokenizer", None)

    try:
        for pdf_path in _expected_pdfs():
            try:
                identifier = document_id(str(pdf_path))
                fingerprint = content_fingerprint(str(pdf_path))
                pdf = load_pdf(pdf_path)
                try:
                    pages = extract_text(pdf)
                finally:
                    pdf.close()
                chunks = _chunk_for_experiment(
                    experiment,
                    pages,
                    identifier,
                    pdf_path.name,
                    tokenizer,
                )
                embedded = embed_chunks(
                    chunks,
                    model=model,
                    tokenizer=tokenizer,
                    batch_size=32,
                )
                store.replace_document(
                    identifier,
                    fingerprint,
                    embedded,
                    source_filename=pdf_path.name,
                )
                chunks_by_document[identifier] = chunks
                total_chunks += len(chunks)
            except (
                EmbeddingError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                indexing_failures += 1
                raise RuntimeError(
                    f"Indexing failed for {pdf_path.name}: {error}"
                ) from error
    except RuntimeError as error:
        return {
            "experiment_id": experiment.experiment_id,
            "strategy": experiment.strategy,
            "chunk_size": experiment.size,
            "overlap": experiment.overlap,
            "collection_name": experiment.collection_name,
            "status": "error",
            "reason": str(error),
            "indexing_time_seconds": perf_counter() - started,
            "chunk_count": total_chunks,
            "chunk_count_per_document": {
                key: len(value) for key, value in chunks_by_document.items()
            },
            "indexing_failures": indexing_failures,
            "evaluation_failures": evaluation_failures,
        }

    indexing_elapsed = perf_counter() - started
    correctness = _correctness_checks(experiment, chunks_by_document)
    if correctness["invalid"]:
        return {
            "experiment_id": experiment.experiment_id,
            "strategy": experiment.strategy,
            "chunk_size": experiment.size,
            "overlap": experiment.overlap,
            "collection_name": experiment.collection_name,
            "status": "invalid",
            "reason": "Correctness checks failed",
            "correctness_checks": correctness,
            "indexing_time_seconds": indexing_elapsed,
            "chunk_count": total_chunks,
            "chunk_count_per_document": {
                key: len(value) for key, value in chunks_by_document.items()
            },
            "indexing_failures": indexing_failures,
            "evaluation_failures": evaluation_failures,
        }

    try:
        retriever = Retriever(vector_store=store)
        evaluation = evaluate_records(dataset_records, k=5, retriever=retriever)
    except (
        EmbeddingError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        evaluation_failures += 1
        return {
            "experiment_id": experiment.experiment_id,
            "strategy": experiment.strategy,
            "chunk_size": experiment.size,
            "overlap": experiment.overlap,
            "collection_name": experiment.collection_name,
            "status": "error",
            "reason": f"Evaluation failed: {error}",
            "correctness_checks": correctness,
            "indexing_time_seconds": indexing_elapsed,
            "chunk_count": total_chunks,
            "chunk_count_per_document": {
                key: len(value) for key, value in chunks_by_document.items()
            },
            "indexing_failures": indexing_failures,
            "evaluation_failures": evaluation_failures,
        }

    exceeding_limit = sum(
        1
        for chunks in chunks_by_document.values()
        for chunk in chunks
        if chunk.token_count > MODEL_MAX_LENGTH
    )
    return {
        "experiment_id": experiment.experiment_id,
        "strategy": experiment.strategy,
        "chunk_size": experiment.size,
        "overlap": experiment.overlap,
        "collection_name": experiment.collection_name,
        "status": "success",
        "fingerprint": benchmark_fingerprint(),
        "correctness_checks": correctness,
        "indexing_time_seconds": indexing_elapsed,
        "chunk_count": total_chunks,
        "chunk_count_per_document": {
            key: len(value) for key, value in chunks_by_document.items()
        },
        "chunks_exceeding_embedding_limit": exceeding_limit,
        "chunks_exceeding_embedding_limit_percent": (
            100.0 * exceeding_limit / total_chunks if total_chunks else 0.0
        ),
        "indexing_failures": indexing_failures,
        "evaluation_failures": evaluation_failures,
        "retrieval": evaluation,
    }


def generate_comparison(
    baseline: dict[str, object],
    experiment_results: list[dict[str, object]],
) -> tuple[dict[str, object], str]:
    baselines = baseline["aggregates"]
    rows: list[dict[str, object]] = []
    for result in experiment_results:
        if result["status"] != "success":
            rows.append(
                {
                    "experiment_id": result["experiment_id"],
                    "strategy": result["strategy"],
                    "chunk_size": result["chunk_size"],
                    "overlap": result["overlap"],
                    "status": result["status"],
                    "reason": result.get("reason"),
                }
            )
            continue
        aggregates = result["retrieval"]["aggregates"]
        quality_score = sum(
            float(aggregates[name])
            for name in (
                "recall_at_k",
                "complete_evidence_rate",
                "evidence_mrr",
                "ndcg_at_k",
            )
        ) / 4.0
        rows.append(
            {
                "experiment_id": result["experiment_id"],
                "strategy": result["strategy"],
                "chunk_size": result["chunk_size"],
                "overlap": result["overlap"],
                "recall_at_k": aggregates["recall_at_k"],
                "complete_evidence": aggregates["complete_evidence_rate"],
                "evidence_mrr": aggregates["evidence_mrr"],
                "ndcg_at_k": aggregates["ndcg_at_k"],
                "mean_retrieval_latency_seconds": aggregates[
                    "mean_retrieval_latency_seconds"
                ],
                "chunk_count": result["chunk_count"],
                "indexing_time_seconds": result["indexing_time_seconds"],
                "quality_score": quality_score,
                "status": result["status"],
            }
        )

    successful = [row for row in rows if row["status"] == "success"]
    best_quality = (
        max(successful, key=lambda row: row["quality_score"])
        if successful
        else None
    )
    best_latency = (
        min(
            successful,
            key=lambda row: row["mean_retrieval_latency_seconds"],
        )
        if successful
        else None
    )

    changes = {}
    for row in successful:
        result_key = row["experiment_id"]
        changes[result_key] = {
            name: row[target]
            - float(baselines[name])
            for name, target in (
                ("recall_at_k", "recall_at_k"),
                ("complete_evidence_rate", "complete_evidence"),
                ("evidence_mrr", "evidence_mrr"),
                ("ndcg_at_k", "ndcg_at_k"),
            )
        }

    comparison = {
        "baseline": baseline,
        "experiments": rows,
        "baseline_to_experiment_changes": changes,
        "best_quality_configuration": best_quality,
        "best_latency_configuration": best_latency,
        "failed_or_invalid_experiments": [
            {
                "experiment_id": row["experiment_id"],
                "status": row["status"],
                "reason": row.get("reason"),
            }
            for row in rows
            if row["status"] != "success"
        ],
    }

    lines = [
        "# Chunking Benchmark Comparison",
        "",
        "| Experiment | Strategy | Size | Overlap | Recall@5 | Complete Evidence | Evidence-MRR | nDCG@5 | Mean Latency | Chunks | Indexing Time | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        def value(name: str) -> str:
            if name not in row:
                return "-"
            item = row[name]
            return f"{item:.4f}" if isinstance(item, float) else str(item)

        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["experiment_id"]),
                    str(row["strategy"]),
                    str(row["chunk_size"]),
                    str(row["overlap"]),
                    value("recall_at_k"),
                    value("complete_evidence"),
                    value("evidence_mrr"),
                    value("ndcg_at_k"),
                    value("mean_retrieval_latency_seconds"),
                    value("chunk_count"),
                    value("indexing_time_seconds"),
                    str(row["status"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Selection",
            "",
            "The quality composite is the mean of Recall@5, Complete Evidence, "
            "Evidence-MRR, and nDCG@5. It is used for comparison; no single "
            "metric is treated as a winner by itself.",
            "",
            f"Best quality: {best_quality['experiment_id'] if best_quality else 'none'}",
            f"Best latency: {best_latency['experiment_id'] if best_latency else 'none'}",
        ]
    )
    markdown = "\n".join(lines) + "\n"
    return comparison, markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="regenerate only the corrected K=5 production baseline",
    )
    args = parser.parse_args(argv)

    try:
        baseline = run_corrected_baseline()
        if args.baseline_only:
            print(json.dumps(baseline, indent=2))
            return 0

        records = load_records(DATASET_PATH)
        validation_errors = validate_records(records)
        if validation_errors:
            raise RuntimeError(
                "Dataset validation failed: " + "; ".join(validation_errors)
            )

        existing = _load_results()
        fingerprint = benchmark_fingerprint()
        if existing.get("fingerprint") != fingerprint:
            existing = {"fingerprint": fingerprint, "experiments": []}

        completed = {
            item["experiment_id"]: item
            for item in existing.get("experiments", [])
            if isinstance(item, dict)
            and item.get("status") == "success"
            and item.get("fingerprint") == fingerprint
        }
        model = load_embedding_model()
        results: list[dict[str, object]] = []
        for experiment in EXPERIMENTS:
            if experiment.experiment_id in completed:
                results.append(completed[experiment.experiment_id])
                continue
            result = run_experiment(
                experiment,
                model=model,
                dataset_records=records,
            )
            results.append(result)
            existing["fingerprint"] = fingerprint
            by_id = {
                item["experiment_id"]: item
                for item in existing.get("experiments", [])
                if isinstance(item, dict) and "experiment_id" in item
            }
            by_id[experiment.experiment_id] = result
            existing["experiments"] = [
                by_id[item.experiment_id] for item in EXPERIMENTS
                if item.experiment_id in by_id
            ]
            _save_json(RESULTS_PATH, existing)

        comparison, markdown = generate_comparison(baseline, results)
        _save_json(REPORT_JSON_PATH, comparison)
        REPORT_MARKDOWN_PATH.write_text(markdown, encoding="utf-8")
        print(json.dumps(comparison, indent=2))
        return 0
    except (
        EmbeddingError,
        OSError,
        RuntimeError,
        ValueError,
    ) as error:
        print(f"Chunking benchmark failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
