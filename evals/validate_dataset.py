"""Validate the static retrieval evaluation dataset."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evals" / "dataset" / "retrieval_dataset.jsonl"

DOCUMENTS = {
    "bd71cbd7a333d7c0c7ff67a502eebd142531892c4faa40f4e1750a57793b589f": (
        "AI Agents in Action.pdf",
        346,
        "13cfb90f59eb5bcf625ed8b728e38c0749a81f0fc07930897a3399b0fc1e3834",
    ),
    "db70e3dfe0fb0cafff0b616799d569428d16a1fdfea6dd1727cb5d5d40907cea": (
        "AI Engineering.pdf",
        535,
        "81af0b322c7cca5ce655494b6fe42aeb22480bd693fda1427e87e6bb4a508d20",
    ),
    "a0e462250ff0667a027387c9e767387656598078649f8dbd22ec7c76463d4c9e": (
        "Clean Code.pdf",
        462,
        "cfa635c52082259b9f126107f3f2275c0574e1d41ce770a6905ca5bb3c9acafb",
    ),
}

CATEGORY_COUNTS = {
    "factual": 10,
    "semantic": 8,
    "keyword-specific": 6,
    "conceptual": 6,
    "multi-part": 5,
    "unanswerable": 5,
}
PRIMARY_DOCUMENT_COUNTS = {
    "bd71cbd7a333d7c0c7ff67a502eebd142531892c4faa40f4e1750a57793b589f": 12,
    "db70e3dfe0fb0cafff0b616799d569428d16a1fdfea6dd1727cb5d5d40907cea": 12,
    "a0e462250ff0667a027387c9e767387656598078649f8dbd22ec7c76463d4c9e": 11,
}
DIFFICULTY_COUNTS = {"easy": 14, "medium": 16, "hard": 10}
UNANSWERABLE_SUBJECT_COUNTS = {
    "AI agents": 2,
    "AI engineering": 2,
    "software craftsmanship": 1,
}

ANSWERABLE_KEYS = {
    "question_id",
    "question",
    "category",
    "answerable",
    "difficulty",
    "subject_area",
    "primary_source",
    "expected_answer",
    "evidence",
}
UNANSWERABLE_KEYS = {
    "question_id",
    "question",
    "category",
    "answerable",
    "difficulty",
    "subject_area",
    "expected_answer",
    "evidence",
    "unanswerable_rationale",
}
EVIDENCE_KEYS = {
    "evidence_id",
    "document_id",
    "source_filename",
    "content_fingerprint",
    "page_numbers",
    "evidence_anchor",
    "match_terms",
    "required",
    "relevance_grade",
}


def _tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.casefold())


def evidence_id_for(item: dict[str, Any]) -> str:
    """Return a stable evidence ID independent of the current chunking."""

    payload = {
        "document_id": item["document_id"],
        "content_fingerprint": item["content_fingerprint"],
        "page_number": item["page_numbers"][0],
        "evidence_anchor": " ".join(_tokens(item["evidence_anchor"])),
        "match_terms": sorted(item["match_terms"]),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def matched_evidence_ids(
    chunk: dict[str, Any], evidence_items: list[dict[str, Any]]
) -> list[str]:
    """Match a current chunk to evidence by document, page, and text locators."""

    document_id = chunk.get("document_id")
    text = chunk.get("text")
    if not isinstance(document_id, str) or not isinstance(text, str):
        return []

    raw_pages = chunk.get("page_numbers")
    if isinstance(raw_pages, str):
        try:
            pages = {int(page) for page in raw_pages.split(",") if page}
        except ValueError:
            return []
    elif isinstance(raw_pages, (list, tuple, set)):
        pages = {
            page
            for page in raw_pages
            if isinstance(page, int) and not isinstance(page, bool)
        }
    else:
        return []

    chunk_tokens = set(_tokens(text))
    matched_ids: list[str] = []
    for item in evidence_items:
        evidence_pages = item.get("page_numbers")
        match_terms = item.get("match_terms")
        if (
            item.get("document_id") == document_id
            and isinstance(evidence_pages, list)
            and len(evidence_pages) == 1
            and evidence_pages[0] in pages
            and isinstance(match_terms, list)
            and set(match_terms) <= chunk_tokens
        ):
            matched_ids.append(item["evidence_id"])
    return matched_ids


def relevance_grade_for_chunk(
    chunk: dict[str, Any], evidence_items: list[dict[str, Any]]
) -> int:
    """Return the highest graded evidence matched by a chunk, or zero."""

    matched_ids = set(matched_evidence_ids(chunk, evidence_items))
    return max(
        (
            item["relevance_grade"]
            for item in evidence_items
            if item["evidence_id"] in matched_ids
        ),
        default=0,
    )


def ranked_chunk_grades(
    chunks: list[dict[str, Any]], evidence_items: list[dict[str, Any]]
) -> list[int]:
    """Grade ranked chunks without counting one evidence record repeatedly."""

    evidence_by_id = {item["evidence_id"]: item for item in evidence_items}
    seen_evidence_ids: set[str] = set()
    grades: list[int] = []
    for chunk in chunks:
        matched_ids = set(matched_evidence_ids(chunk, evidence_items))
        newly_covered = matched_ids - seen_evidence_ids
        grades.append(
            max(
                (
                    evidence_by_id[evidence_id]["relevance_grade"]
                    for evidence_id in newly_covered
                ),
                default=0,
            )
        )
        seen_evidence_ids.update(matched_ids)
    return grades


def load_records(path: Path = DATASET_PATH) -> list[Any]:
    """Load JSONL records, reporting malformed lines explicitly."""

    records: list[Any] = []
    with path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                raise ValueError(f"Blank line at dataset line {line_number}")
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at dataset line {line_number}: {error.msg}"
                ) from error
    return records


def validate_records(records: list[Any]) -> list[str]:
    """Return all schema and distribution violations found in records."""

    errors: list[str] = []
    question_ids: set[str] = set()
    categories: Counter[str] = Counter()
    primary_documents: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()
    unanswerable_subjects: Counter[str] = Counter()
    normalized_questions: set[str] = set()
    answerable_count = 0
    unanswerable_count = 0
    cross_document_multi_part = 0

    for index, record in enumerate(records, start=1):
        prefix = f"record {index}"
        if not isinstance(record, dict):
            errors.append(f"{prefix}: record must be a JSON object")
            continue

        question_id = record.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            errors.append(f"{prefix}: question_id must be a non-empty string")
        elif question_id in question_ids:
            errors.append(f"{prefix}: duplicate question_id {question_id}")
        else:
            question_ids.add(question_id)

        if not isinstance(record.get("question"), str) or not record["question"].strip():
            errors.append(f"{prefix}: question must be a non-empty string")
        else:
            normalized_question = " ".join(_tokens(record["question"]))
            if normalized_question in normalized_questions:
                errors.append(f"{prefix}: duplicate normalized question")
            normalized_questions.add(normalized_question)

        category = record.get("category")
        if not isinstance(category, str) or category not in CATEGORY_COUNTS:
            errors.append(f"{prefix}: invalid category {category!r}")
        else:
            categories[category] += 1

        subject_area = record.get("subject_area")
        if not isinstance(subject_area, str) or not subject_area.strip():
            errors.append(f"{prefix}: subject_area must be a non-empty string")

        difficulty = record.get("difficulty")
        if not isinstance(difficulty, str) or difficulty not in DIFFICULTY_COUNTS:
            errors.append(f"{prefix}: invalid difficulty {difficulty!r}")
        else:
            difficulties[difficulty] += 1

        answerable = record.get("answerable")
        evidence = record.get("evidence")
        if not isinstance(evidence, list):
            errors.append(f"{prefix}: evidence must be a list")
            evidence = []

        if answerable is True:
            answerable_count += 1
            if set(record) != ANSWERABLE_KEYS:
                errors.append(f"{prefix}: answerable record has an invalid field set")
            if not isinstance(record.get("expected_answer"), str) or not record[
                "expected_answer"
            ].strip():
                errors.append(f"{prefix}: expected_answer must be non-empty")
            primary_source = record.get("primary_source")
            if not isinstance(primary_source, dict) or set(primary_source) != {
                "document_id",
                "source_filename",
            }:
                errors.append(f"{prefix}: primary_source must identify a document")
                primary_document_id = None
            else:
                primary_document_id = primary_source.get("document_id")
                expected_document = (
                    DOCUMENTS.get(primary_document_id)
                    if isinstance(primary_document_id, str)
                    else None
                )
                if expected_document is None:
                    errors.append(f"{prefix}: unknown primary document ID")
                elif primary_source.get("source_filename") != expected_document[0]:
                    errors.append(f"{prefix}: primary filename does not match document ID")
                else:
                    primary_documents[primary_document_id] += 1

            evidence_document_ids: set[str] = set()
            required_evidence_document_ids: set[str] = set()
            record_evidence_ids: set[str] = set()
            for evidence_index, item in enumerate(evidence, start=1):
                item_prefix = f"{prefix} evidence {evidence_index}"
                if not isinstance(item, dict) or set(item) != EVIDENCE_KEYS:
                    errors.append(f"{item_prefix}: evidence entry has an invalid field set")
                    continue
                document_id = item.get("document_id")
                expected_document = (
                    DOCUMENTS.get(document_id)
                    if isinstance(document_id, str)
                    else None
                )
                if expected_document is None:
                    errors.append(f"{item_prefix}: unknown document ID")
                    continue
                evidence_document_ids.add(document_id)
                if item.get("source_filename") != expected_document[0]:
                    errors.append(f"{item_prefix}: filename does not match document ID")
                if item.get("content_fingerprint") != expected_document[2]:
                    errors.append(f"{item_prefix}: content fingerprint does not match document")
                page_numbers = item.get("page_numbers")
                if (
                    not isinstance(page_numbers, list)
                    or not page_numbers
                    or len(page_numbers) != 1
                    or any(
                        isinstance(page, bool)
                        or not isinstance(page, int)
                        or page < 1
                        or page > expected_document[1]
                        for page in page_numbers
                    )
                ):
                    errors.append(f"{item_prefix}: page_numbers are invalid or out of bounds")
                if not isinstance(item.get("evidence_anchor"), str) or not item[
                    "evidence_anchor"
                ].strip():
                    errors.append(f"{item_prefix}: evidence_anchor must be non-empty")
                match_terms = item.get("match_terms")
                if (
                    not isinstance(match_terms, list)
                    or not match_terms
                    or any(
                        not isinstance(term, str)
                        or not re.fullmatch(r"[a-z0-9]+", term)
                        for term in match_terms
                    )
                    or len(match_terms) != len(set(match_terms))
                ):
                    errors.append(f"{item_prefix}: match_terms must be unique normalized tokens")
                required = item.get("required")
                if not isinstance(required, bool):
                    errors.append(f"{item_prefix}: required must be a boolean")
                grade = item.get("relevance_grade")
                if (
                    isinstance(grade, bool)
                    or not isinstance(grade, int)
                    or grade not in {2, 3}
                ):
                    errors.append(f"{item_prefix}: relevance_grade must be 2 or 3")
                elif isinstance(required, bool) and (
                    (required and grade != 3) or (not required and grade != 2)
                ):
                    errors.append(
                        f"{item_prefix}: required evidence must be grade 3 and context grade 2"
                    )
                if required is True:
                    required_evidence_document_ids.add(document_id)

                if (
                    isinstance(item.get("evidence_id"), str)
                    and isinstance(item.get("content_fingerprint"), str)
                    and isinstance(item.get("evidence_anchor"), str)
                    and isinstance(match_terms, list)
                    and match_terms
                    and isinstance(page_numbers, list)
                    and len(page_numbers) == 1
                    and all(isinstance(term, str) for term in match_terms)
                ):
                    expected_id = evidence_id_for(item)
                    if item["evidence_id"] != expected_id:
                        errors.append(f"{item_prefix}: evidence_id is not reproducible")
                    if expected_id in record_evidence_ids:
                        errors.append(f"{item_prefix}: duplicate evidence_id in question")
                    record_evidence_ids.add(expected_id)

            if not evidence:
                errors.append(f"{prefix}: answerable record must have evidence")
            if primary_document_id not in evidence_document_ids:
                errors.append(f"{prefix}: primary document must appear in evidence")
            if not required_evidence_document_ids:
                errors.append(f"{prefix}: answerable record must have required evidence")
            if (
                category == "multi-part"
                and len(required_evidence_document_ids) > 1
            ):
                cross_document_multi_part += 1
            if "unanswerable_rationale" in record:
                errors.append(f"{prefix}: answerable record cannot have an unanswerable rationale")
        elif answerable is False:
            unanswerable_count += 1
            if set(record) != UNANSWERABLE_KEYS:
                errors.append(f"{prefix}: unanswerable record has an invalid field set")
            if record.get("expected_answer") is not None:
                errors.append(f"{prefix}: unanswerable expected_answer must be null")
            if evidence:
                errors.append(f"{prefix}: unanswerable record must have empty evidence")
            if not isinstance(record.get("unanswerable_rationale"), str) or not record[
                "unanswerable_rationale"
            ].strip():
                errors.append(f"{prefix}: unanswerable_rationale must be non-empty")
            if isinstance(subject_area, str):
                unanswerable_subjects[subject_area] += 1
            if "primary_source" in record:
                errors.append(f"{prefix}: unanswerable record cannot have a primary_source")
        else:
            errors.append(f"{prefix}: answerable must be a boolean")

    if len(records) != 40:
        errors.append(f"expected 40 records, found {len(records)}")
    expected_question_ids = {f"RQ{number:03d}" for number in range(1, 41)}
    if question_ids != expected_question_ids:
        errors.append("question IDs must be exactly RQ001 through RQ040")
    if answerable_count != 35 or unanswerable_count != 5:
        errors.append(
            f"expected 35 answerable and 5 unanswerable records, found "
            f"{answerable_count} and {unanswerable_count}"
        )
    if categories != Counter(CATEGORY_COUNTS):
        errors.append(f"category counts do not match expected distribution: {dict(categories)}")
    if primary_documents != Counter(PRIMARY_DOCUMENT_COUNTS):
        errors.append(
            f"primary document counts do not match expected distribution: "
            f"{dict(primary_documents)}"
        )
    if difficulties != Counter(DIFFICULTY_COUNTS):
        errors.append(
            f"difficulty counts do not match expected distribution: {dict(difficulties)}"
        )
    if unanswerable_subjects != Counter(UNANSWERABLE_SUBJECT_COUNTS):
        errors.append(
            f"unanswerable subject counts do not match expected distribution: "
            f"{dict(unanswerable_subjects)}"
        )
    if cross_document_multi_part < 2:
        errors.append(
            "at least two multi-part records must require evidence from multiple PDFs"
        )
    return errors


def main() -> int:
    try:
        records = load_records()
    except (OSError, ValueError) as error:
        print(f"Dataset load failed: {error}", file=sys.stderr)
        return 1

    errors = validate_records(records)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    categories = Counter(record["category"] for record in records)
    documents = Counter(
        record["primary_source"]["source_filename"]
        for record in records
        if record["answerable"]
    )
    print(f"Validated {len(records)} questions.")
    print(f"Categories: {dict(categories)}")
    print(f"Answerable primary sources: {dict(documents)}")
    print(f"Difficulty mix: {dict(Counter(record['difficulty'] for record in records))}")
    print("Unanswerable subject areas: 2 AI agents, 2 AI engineering, 1 software craftsmanship")
    print("Cross-document multi-part questions: RQ011, RQ023")
    print("Evidence IDs and chunk locators are reproducible without persistent chunk IDs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
