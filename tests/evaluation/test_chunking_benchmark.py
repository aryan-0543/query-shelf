import json
from pathlib import Path

from evals.run_chunking_benchmark import (
    EXPERIMENTS,
    benchmark_fingerprint,
    generate_comparison,
)


def test_experiment_matrix_contains_all_isolated_configurations() -> None:
    assert len(EXPERIMENTS) == 8
    assert [item.experiment_id for item in EXPERIMENTS] == [
        "E0",
        "E1",
        "E2",
        "E3",
        "E4",
        "E5",
        "E6",
        "E7",
    ]
    assert len({item.collection_name for item in EXPERIMENTS}) == 8
    assert all(
        item.collection_name.startswith("benchmark_")
        for item in EXPERIMENTS
    )


def test_fingerprint_includes_dataset_pdfs_model_and_k() -> None:
    fingerprint = benchmark_fingerprint()
    assert "dataset" in fingerprint
    assert "AI Agents in Action.pdf" in fingerprint
    assert "AI Engineering.pdf" in fingerprint
    assert "Clean Code.pdf" in fingerprint
    assert fingerprint["retrieval_k"] == "5"
    assert fingerprint["model"].endswith("all-MiniLM-L6-v2")


def test_comparison_handles_invalid_experiment_without_fabricated_scores() -> None:
    baseline = {
        "aggregates": {
            "recall_at_k": 0.6,
            "complete_evidence_rate": 0.5,
            "evidence_mrr": 0.4,
            "ndcg_at_k": 0.7,
        }
    }
    results = [
        {
            "experiment_id": "E0",
            "strategy": "existing_custom",
            "chunk_size": 202,
            "overlap": 42,
            "status": "success",
            "chunk_count": 100,
            "indexing_time_seconds": 1.0,
            "retrieval": {
                "aggregates": {
                    "recall_at_k": 0.7,
                    "complete_evidence_rate": 0.6,
                    "evidence_mrr": 0.5,
                    "ndcg_at_k": 0.8,
                    "mean_retrieval_latency_seconds": 0.2,
                }
            },
        },
        {
            "experiment_id": "E1",
            "strategy": "source_preserving_custom",
            "chunk_size": 202,
            "overlap": 42,
            "status": "invalid",
            "reason": "chunks exceed limit",
        },
    ]

    comparison, markdown = generate_comparison(baseline, results)

    assert comparison["best_quality_configuration"]["experiment_id"] == "E0"
    assert comparison["failed_or_invalid_experiments"][0]["experiment_id"] == "E1"
    assert "E1" in markdown
    assert "invalid" in markdown


def test_report_json_is_serializable(tmp_path: Path) -> None:
    baseline = {
        "aggregates": {
            "recall_at_k": 0.0,
            "complete_evidence_rate": 0.0,
            "evidence_mrr": 0.0,
            "ndcg_at_k": 0.0,
        }
    }
    comparison, markdown = generate_comparison(baseline, [])
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(comparison), encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8")) == comparison
