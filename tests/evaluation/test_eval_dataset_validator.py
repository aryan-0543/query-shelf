from copy import deepcopy

from evals.validate_dataset import (
    DATASET_PATH,
    load_records,
    matched_evidence_ids,
    ranked_chunk_grades,
    relevance_grade_for_chunk,
    validate_records,
)


def test_retrieval_dataset_passes_validation() -> None:
    assert validate_records(load_records(DATASET_PATH)) == []


def test_unanswerable_records_cannot_claim_supporting_documents() -> None:
    records = load_records(DATASET_PATH)
    unanswerable = next(record for record in records if not record["answerable"])
    invalid_record = deepcopy(unanswerable)
    invalid_record["primary_source"] = {
        "document_id": "bd71cbd7a333d7c0c7ff67a502eebd142531892c4faa40f4e1750a57793b589f",
        "source_filename": "AI Agents in Action.pdf",
    }

    errors = validate_records([invalid_record])

    assert any("unanswerable record has an invalid field set" in error for error in errors)
    assert any("cannot have a primary_source" in error for error in errors)


def test_multipart_questions_require_multiple_pdf_sources() -> None:
    records = load_records(DATASET_PATH)
    multipart = next(record for record in records if record["question_id"] == "RQ011")
    invalid_record = deepcopy(multipart)
    invalid_record["evidence"] = [
        item
        for item in invalid_record["evidence"]
        if item["document_id"] == invalid_record["primary_source"]["document_id"]
    ]

    errors = validate_records([invalid_record])

    assert any("at least two multi-part records" in error for error in errors)


def test_invalid_relevance_grade_is_reported_without_crashing() -> None:
    records = load_records(DATASET_PATH)
    invalid_record = deepcopy(records[0])
    invalid_record["evidence"][0]["relevance_grade"] = []

    errors = validate_records([invalid_record])

    assert any("relevance_grade must be 2 or 3" in error for error in errors)


def test_normalized_duplicate_questions_are_rejected() -> None:
    records = load_records(DATASET_PATH)
    records[1]["question"] = records[0]["question"].upper()

    errors = validate_records(records)

    assert any("duplicate normalized question" in error for error in errors)


def test_evidence_fingerprint_and_stable_id_are_validated() -> None:
    records = load_records(DATASET_PATH)
    invalid_record = deepcopy(records[0])
    invalid_record["evidence"][0]["content_fingerprint"] = "wrong"
    invalid_record["evidence"][0]["evidence_id"] = "wrong"

    errors = validate_records([invalid_record])

    assert any("content fingerprint does not match document" in error for error in errors)
    assert any("evidence_id is not reproducible" in error for error in errors)


def test_chunk_evidence_mapping_uses_document_page_and_text_not_chunk_id() -> None:
    evidence = [
        {
            "evidence_id": "direct-evidence",
            "document_id": "document-a",
            "page_numbers": [5],
            "match_terms": ["agent", "memory"],
            "relevance_grade": 3,
        },
        {
            "evidence_id": "context-evidence",
            "document_id": "document-a",
            "page_numbers": [5],
            "match_terms": ["context"],
            "relevance_grade": 2,
        },
    ]
    chunk = {
        "document_id": "document-a",
        "page_numbers": (5,),
        "text": "Agent memory provides useful context.",
    }

    assert matched_evidence_ids(chunk, evidence) == [
        "direct-evidence",
        "context-evidence",
    ]
    assert matched_evidence_ids(
        {**chunk, "chunk_id": "a-different-transient-id"}, evidence
    ) == ["direct-evidence", "context-evidence"]
    assert relevance_grade_for_chunk(chunk, evidence) == 3
    assert matched_evidence_ids(
        {**chunk, "page_numbers": (6,)}, evidence
    ) == []
    assert matched_evidence_ids(
        {**chunk, "document_id": "document-b"}, evidence
    ) == []
    assert ranked_chunk_grades([chunk, chunk], evidence) == [3, 0]


def test_context_only_chunk_receives_partial_grade() -> None:
    evidence = [
        {
            "evidence_id": "context-evidence",
            "document_id": "document-a",
            "page_numbers": [5],
            "match_terms": ["context"],
            "relevance_grade": 2,
        }
    ]
    chunk = {
        "document_id": "document-a",
        "page_numbers": "5",
        "text": "This context supports the discussion.",
    }

    assert relevance_grade_for_chunk(chunk, evidence) == 2
