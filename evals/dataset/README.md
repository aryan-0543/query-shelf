# Retrieval evaluation dataset

This is a manually curated, source-grounded fixture of 40 questions for the three PDFs currently indexed in Query Shelf. It does not add an evaluation runner, baseline metrics, or changes to the RAG pipeline.

## Dataset shape and distribution

Answerable records contain `question_id`, `question`, `category`, `answerable`, `difficulty`, `subject_area`, `primary_source`, `expected_answer`, and `evidence`. Each evidence record contains a stable `evidence_id`, document ID, filename, content fingerprint, one-based page number (represented as a one-element `page_numbers` list), a concise paraphrased anchor, `match_terms`, a `required` flag, and a relevance grade.

Unanswerable records have `answerable: false`, `expected_answer: null`, an empty evidence array, a `difficulty`, a `subject_area`, and an `unanswerable_rationale`. They deliberately have no `primary_source`, document ID, or page reference.

| Category | Questions |
|---|---:|
| Factual | 10 |
| Semantic | 8 |
| Keyword-specific | 6 |
| Conceptual | 6 |
| Multi-part | 5 |
| Unanswerable | 5 |
| **Total** | **40** |

Primary-document allocation among the 35 answerable questions:

| Primary PDF | Questions |
|---|---:|
| AI Agents in Action.pdf | 12 |
| AI Engineering.pdf | 12 |
| Clean Code.pdf | 11 |

Curated difficulty mix: 14 easy, 16 medium, and 10 hard. Multi-part and unanswerable items are marked hard; direct fact lookups are generally easy; explanation and comparison questions are generally medium.

## Source manifest

| PDF | ChromaDB document ID | Content fingerprint | PDF pages |
|---|---|---|---:|
| `AI Agents in Action.pdf` | `bd71cbd7a333d7c0c7ff67a502eebd142531892c4faa40f4e1750a57793b589f` | `13cfb90f59eb5bcf625ed8b728e38c0749a81f0fc07930897a3399b0fc1e3834` | 346 |
| `AI Engineering.pdf` | `db70e3dfe0fb0cafff0b616799d569428d16a1fdfea6dd1727cb5d5d40907cea` | `81af0b322c7cca5ce655494b6fe42aeb22480bd693fda1427e87e6bb4a508d20` | 535 |
| `Clean Code.pdf` | `a0e462250ff0667a027387c9e767387656598078649f8dbd22ec7c76463d4c9e` | `cfa635c52082259b9f126107f3f2275c0574e1d41ce770a6905ca5bb3c9acafb` | 462 |

The IDs, filenames, fingerprints, chunk counts, and metadata were checked against the current `document_chunks` ChromaDB collection. Page numbers are one-based PDF page indices, not printed page labels.

## Evidence-to-chunk mapping

Evidence anchors are navigation aids, not quotations. Each evidence record is page-specific. Its stable `evidence_id` is the SHA-256 digest of canonical JSON containing:

- `document_id`
- `content_fingerprint`
- one-based `page_number`
- the case-folded, alphanumeric-token-normalized `evidence_anchor`
- sorted `match_terms`

The canonical JSON uses sorted keys and compact separators. The implementation is `evidence_id_for()` in `../validate_dataset.py`.

To map a current chunk, require its `document_id` to equal the evidence record's ID, its page metadata to include the evidence page, and every normalized `match_term` to occur in the chunk text. `matched_evidence_ids()` implements this rule. This uses source-grounded text and page metadata, not permanent Chroma chunk IDs or chunk indices. The locators were checked to match at least one current stored chunk; after changing extraction or chunking, verify that every required evidence ID still maps to a chunk.

Grades use a 0–3 scale:

- **3**: direct, answer-bearing evidence.
- **2**: useful supporting context that is not required to answer the question.
- **0**: no mapped evidence.

Recall counts each required evidence ID at most once, so overlapping chunks do
not earn repeat credit. For nDCG, each distinct evidence record is an
independent relevance unit with its own grade; a record contributes once, at
its first matching chunk. If several evidence records are first matched at the
same chunk rank, treat them as tied and apply the average logarithmic discount
over the consecutive evidence ranks they occupy. This preserves each record
without treating a chunk as a relevance unit or inventing evidence
co-occurrence in the ideal ranking.

## Baseline retrieval runner

Run the retrieval-only baseline from the repository root:

```bash
./.venv/bin/python -m evals.run_retrieval_eval --k 5
```

`--k` controls the number of ranked chunks used for scoring. The JSON output
contains macro-averaged answerable-question metrics and per-question results.
Recall@K is the fraction of distinct required evidence IDs found in the top K;
complete-evidence rate is the fraction of answerable questions covering all
required IDs. Evidence-MRR averages reciprocal first-match ranks over required
evidence within each question, then macro-averages across questions. nDCG@K
uses the distinct evidence records (required grade 3 and optional grade 2) as
relevance units, gain `2^grade - 1`, and logarithmic rank discount. K limits
the retrieved chunks considered; each evidence record first matched by those
chunks contributes once. Simultaneously matched records use the average
discount for their tied positions. Ideal DCG is independent of retrieved
chunks: sort all distinct evidence-record grades in descending order and apply
the same gain and discount formula.

Unanswerable questions are reported in a separate per-question section and are
excluded from answerable retrieval metrics. The runner reports retrieval
latency around `Retriever.retrieve()` across all questions, with answerable and
unanswerable cohort means and separate query-embedding and vector-search
timings. It does not generate answers, so correct abstention and
unsupported-answer rates are explicitly `null`/not evaluated:
retrieved chunks alone cannot establish whether a generated answer abstained
or asserted unsupported facts.

## Audit notes

The five multi-part questions were checked component by component. `RQ011` and `RQ023` require sources from multiple PDFs. `RQ012`, `RQ024`, and `RQ035` are supported by a single passage or section; they do not require multiple pages artificially.

The five unanswerable items were checked against relevant surrounding sections and full-document searches for the requested exact details. The AgentOps figure shows an estimated $0.51 LLM cost for one joke-crew run, but no monthly run volume or monthly production total. The retrieval chapters discuss ranking metrics without reporting the requested book-specific scores, and the software-craftsmanship text does not specify a Python formatter configuration.

LangChain adds no value to this dataset audit: the repository already has its own chunking, ChromaDB, and retrieval abstractions, and no new framework is needed for evidence labels or scoring definitions.

## Validation

From the repository root:

```bash
./.venv/bin/python evals/validate_dataset.py
./.venv/bin/python -m pytest tests/evaluation/test_eval_dataset_validator.py
```

The validator checks JSONL structure, required fields, IDs, duplicate normalized questions, category/source/difficulty distributions, document fingerprints, page bounds, stable evidence IDs, evidence grades, and cross-document multi-part coverage. Source-level support was separately reviewed against the PDFs; the validator does not claim to prove semantic answerability by itself.

## Chunking benchmark

The chunking benchmark evaluates the existing custom chunker, a source-preserving
custom chunker, and LangChain's `RecursiveCharacterTextSplitter` in isolated
ChromaDB collections. It does not modify `document_chunks`.

Run the corrected K=5 baseline only:

```bash
./.venv/bin/python -m evals.run_chunking_benchmark --baseline-only
```

Run all benchmark configurations and generate the consolidated JSON and Markdown
reports:

```bash
./.venv/bin/python -m evals.run_chunking_benchmark
```

The runner writes progress to `evals/chunking_benchmark_results.json` after each
configuration. A successful result is reused on a later run only when the
dataset/PDF/model fingerprints match. Failed and invalid experiments are
rerunnable and do not prevent later configurations from running.

Benchmark collections are stored separately under `Data/chroma_benchmark/`.
Cleanup is intentionally manual; the benchmark runner never deletes existing
collections or production data.
