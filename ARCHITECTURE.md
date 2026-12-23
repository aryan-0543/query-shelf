# Query Shelf Architecture

## 1. Project Overview

Query Shelf is a local-PDF Retrieval-Augmented Generation (RAG) application.
It extracts page-aware text from PDFs, creates locally generated embeddings,
stores chunks in persistent ChromaDB, and uses retrieved context to answer
questions through a configurable Google GenAI model.

The implementation is split into small components for ingestion, retrieval,
prompt preparation, generation, response validation, and terminal interaction.
PDF ingestion is composed by `scripts/ingestion/manual_load_pdf.py`; it can index
multiple PDFs into one shared ChromaDB collection and list the documents
currently represented there. The interactive CLI runs the question-answering
pipeline but does not provide document-management commands.

## 2. Technology Stack

| Technology | Responsibility |
| --- | --- |
| Python | Application and test code. The repository does not declare a supported Python version. |
| PyMuPDF (`pymupdf`) | Opens local PDFs and extracts text page by page. |
| `transformers` tokenizer | Tokenizes and decodes page text for bounded chunking. |
| `sentence-transformers` | Loads `sentence-transformers/all-MiniLM-L6-v2` locally and encodes document chunks and user queries. |
| NumPy | Represents and validates embedding vectors and dimensions. |
| ChromaDB | Persists chunk text, embeddings, and metadata and performs native vector search. |
| Google GenAI Python SDK (`google-genai`) | Sends prepared prompts to the configured generative model. SDK-specific code is isolated in `app/generation/llm_client.py`. |
| `python-dotenv` | Loads local environment configuration from `.env`. |
| Rich | Renders Markdown answers in the terminal CLI. |
| pytest | Runs automated unit and integration-oriented tests. |

The dependencies are listed without version pins in `requirements.txt`.
`transformers` and NumPy are used by the code and are brought in through the
declared model-related dependencies rather than listed as separate direct
requirements.

## 3. High-Level Architecture

### PDF ingestion workflow

The manual ingestion script accepts explicit PDF paths or discovers PDFs in
`Data/sample_pdfs/`. It processes each PDF independently and loads/extracts it
even when the stored content fingerprint is unchanged; in that case, it skips
chunking and embedding, while refreshing missing filename metadata.

```mermaid
flowchart TD
    PDF[PDF paths or sample PDF directory] --> Loader[document_loader.load_pdf per PDF]
    Loader --> Identity[document_identity: path ID and content fingerprint]
    Loader --> Extractor[pdf_extractor.extract_text]
    Identity --> Check{Stored fingerprint matches?}
    Extractor --> Check
    Check -- Yes --> Existing[Keep existing chunks]
    Check -- No --> Chunker[chunker.chunk_pages]
    Chunker --> Embedder[embeddings.embed_chunks in batches]
    Embedder --> Store[vector_store.replace_document]
    Store --> Chroma[(Shared persistent ChromaDB collection)]
    Existing --> Chroma
    Chroma --> Summary[Manual script reports per-document counts]
    Chroma --> Listing[--list reads stored document metadata]
```

### Question-answering workflow

```mermaid
flowchart TD
    User[Question] --> CLI[cli.run_cli]
    CLI --> Parser[query.parse_query]
    Parser --> Pipeline[pipeline.RAGPipeline.run]
    Pipeline --> Retriever[retriever.Retriever]
    Retriever --> QueryEmbed[embeddings.embed_query]
    QueryEmbed --> Search[vector_store.similarity_search]
    Chroma[(Persistent ChromaDB)] --> Search
    Search --> Context[context_builder.ContextBuilder]
    Context --> Prompt[prompt_builder.PromptBuilder]
    Prompt --> LLM[llm_client.LLMClient]
    LLM --> Processor[response_processor.process_response]
    Retriever --> Processor
    Processor --> Answer[GeneratedAnswer with verified page sources]
    Answer --> CLI
    CLI --> Terminal[Rendered terminal output]
```

### Overall component interactions

```mermaid
flowchart LR
    subgraph Ingestion
        PDFs[Multiple local PDFs] --> Load[Load and extract each PDF]
        Load --> Chunk[Chunk and embed each document]
        Chunk --> Persist[Persist document records]
    end
    subgraph Shared storage
        Persist --> DB[(ChromaDB collection)]
    end
    subgraph Question answering
        Question[User question] --> CLI[Interactive CLI]
        CLI --> RAG[RAGPipeline]
        RAG --> Retrieve[Embed query and retrieve]
        DB --> Retrieve
        Retrieve --> Prepare[Build context and prompt]
        Prepare --> Generate[Google GenAI]
        Generate --> Validate[Validate cited pages]
        Validate --> CLI
    end
```

## 4. Project Structure

```text
app/
  ingestion/          PDF loading, identity, and extraction
  indexing/           Chunking, embeddings, and vector storage
  retrieval/          Query validation and retrieval
  generation/         Context, prompting, LLM, and response processing
  config/             Shared model configuration
  pipeline.py         RAG orchestration
  cli.py              Interactive terminal interface
scripts/              Manual programs organized by responsibility
tests/                Tests organized by responsibility
evals/                Dataset, validation, runner, and baselines
prompts/              System prompt content
Data/                 Sample PDFs and separately stored ChromaDB data
```

Key modules:

- [`app/ingestion/document_loader.py`](app/ingestion/document_loader.py) validates a local PDF path
  and opens an unencrypted PDF. The caller owns and closes the document.
- [`app/ingestion/document_identity.py`](app/ingestion/document_identity.py) derives a stable ID
  from a resolved path and a separate SHA-256 fingerprint from file contents.
- [`app/ingestion/pdf_extractor.py`](app/ingestion/pdf_extractor.py) returns ordered, one-based
  `PageText` records, retaining empty pages.
- [`app/indexing/chunker.py`](app/indexing/chunker.py) creates immutable `TextChunk` records
  with source pages, document identity, filename, index, text, and token count.
- [`app/config/model_config.py`](app/config/model_config.py) holds shared model, chunking,
  sequence-length, and vector-dimension constants.
- [`app/indexing/embeddings.py`](app/indexing/embeddings.py) loads the local model and creates
  document and query embeddings.
- [`app/indexing/vector_store.py`](app/indexing/vector_store.py) persists chunks and exposes
  document statistics, collection-derived document listing, ID lookup,
  fingerprint checks, replacement, and similarity search.
- [`app/retrieval/query.py`](app/retrieval/query.py) validates and normalizes user questions.
- [`app/retrieval/retriever.py`](app/retrieval/retriever.py) coordinates query embedding and
  vector search, returning ranked immutable chunks with metadata and distance.
- [`app/generation/context_builder.py`](app/generation/context_builder.py) formats retrieved chunks
  and selects those that fit its context budget.
- [`app/generation/prompt_builder.py`](app/generation/prompt_builder.py) loads system instructions
  from [`prompts/system_prompt.md`](prompts/system_prompt.md) and builds
  separate system-instruction and user-message fields.
- [`app/generation/llm_client.py`](app/generation/llm_client.py) contains the Google GenAI adapter
  and returns response text, model name, and generation duration.
- [`app/generation/response_processor.py`](app/generation/response_processor.py) normalizes answer
  whitespace and returns only citations whose pages occur in retrieved chunks.
- [`app/pipeline.py`](app/pipeline.py) coordinates the RAG stages and records
  stage timings.
- [`app/cli.py`](app/cli.py) provides an interactive question loop and
  terminal Markdown rendering.

[`scripts/ingestion/manual_load_pdf.py`](scripts/ingestion/manual_load_pdf.py) indexes explicit
PDF paths or all PDFs in `Data/sample_pdfs/`; pass `--list` to display
collection-backed document counts. The manual scripts under
`scripts/indexing/`, `scripts/retrieval/`, and `scripts/generation/` exercise
vector search, query embedding, retrieval, context and prompt construction,
LLM generation, response processing, and the complete pipeline.
[`tests/`](tests/) contains focused module tests, including tests with mocked
embedding models and LLM clients.

## 5. Component-Level Design

### Document loading and identity

`load_pdf()` accepts a path, checks that it exists and is a regular `.pdf`
file, then opens it with PyMuPDF. It rejects unreadable and password-protected
PDFs. It does not perform text extraction or close a successfully opened
document.

`document_id()` hashes the resolved path, so moving a file changes its ID.
`content_fingerprint()` hashes the PDF bytes independently, allowing the same
path to be checked for changed content.

### PDF extraction

`extract_text()` reads each page in order and returns a one-based page number
with its text. Empty pages remain in the result. Extraction failures are
reported as `TextExtractionError` with the affected page identified. OCR is
not implemented.

### Text chunking

The production ingestion script uses `chunk_pages_langchain()` with
`RecursiveCharacterTextSplitter`, preferring paragraph and line boundaries
before sentence and word separators. Its `202`-token size and `42`-token
overlap match benchmark E2; the model tokenizer's encoded length includes
special tokens and is checked against the configured 256-token limit. Each
PDF page is processed independently and original source text is retained.
Each `TextChunk` records its document ID, one-based source page, source
filename, sequential chunk index, text, and encoded token count. The previous
custom implementation remains available as `chunk_pages()` in
`app/indexing/chunker.py`.

### Embedding generation

`embed_chunks()` encodes document chunks in batches of 32 by default;
`embed_query()` uses the same model for a validated query. Both paths check
the model input length, embedding shape, expected 384 dimensions, and finite
vector values. Empty document input returns without loading a model. The
model is loaded locally on demand when no model is injected; the current
`Retriever` does not retain or inject a model between calls.

### Vector storage

`VectorStore` uses a persistent ChromaDB client at `data/chroma/` by default
and opens the `document_chunks` collection. It stores the existing
`EmbeddedChunk` vectors without regenerating them. Deterministic chunk IDs use
the form `{document_id}::chunk::{chunk_index}`. Stored records contain the
chunk text, vector, document ID, source filename, page numbers, chunk index,
and token count; the content fingerprint is included when supplied.
Page-number lists are serialized as comma-separated metadata.

The store validates required metadata, 384-dimensional finite embeddings, and
duplicate IDs within an input batch. Matching existing IDs can be upserted;
conflicting identity metadata is rejected. `replace_document()` scopes its
lookup and deletion to the supplied document ID. It skips chunk replacement
when all existing chunks have the supplied fingerprint; it may refresh filename
metadata without regenerating embeddings. Otherwise, it deletes that document's
old records and stores the new set. Different documents therefore have
disjoint deterministic chunk IDs, even when they share page numbers. This
sequence is not a multi-operation transaction.

`list_documents()` groups metadata from records actually returned by the
collection and reports a chunk count for each document. Older records without
a stored filename are listed as `(filename unavailable)` until re-indexed.

`get_by_id()` retrieves an individual record. `similarity_search()` delegates
ranking to ChromaDB and returns distances with source metadata. The current
persistent collection reports HNSW `space='l2'`; collection configuration is
not explicitly passed by `VectorStore` when creating a collection.

### Query processing and retrieval

`parse_query()` trims outer whitespace, rejects empty/non-string queries, and
limits input to 2,000 characters by default. `Retriever.retrieve()` accepts a
validated `UserQuery`, embeds it, and requests five results by default. The
retrieved result retains the query, rank, distance, chunk text, page/document
metadata, filename when available, and separate query-embedding and search
durations.

### Context building

`ContextBuilder` labels each chunk with rank, document ID, filename when
available, page numbers, and chunk ID. It includes chunks in retrieval order
when they fit a 2,000-token default budget; it excludes oversized chunks
rather than truncating them.
Unless a counter is injected, token count is approximated with Python
whitespace splitting, not the LLM provider's tokenizer.

### Prompt construction

`PromptBuilder` reads non-empty system instructions from
`prompts/system_prompt.md`. It keeps these instructions separate from the user
message and marks retrieved context and the user question with delimiters.
The component does not call the LLM.

### LLM integration

`LLMClient` is the only module that imports and calls the Google GenAI SDK.
It requires `LLM_API_KEY` and `LLM_MODEL`, sends system instructions and the
user message separately, and uses a 30,000 ms request timeout by default.
`LLMResponse` includes trimmed generated text, the configured model name, and
measured generation duration. Provider failures are wrapped in
`LLMClientError` with the original exception chained; the configured API key
is redacted from the displayed error message.

### Response processing and citation validation

`process_response()` returns immutable `GeneratedAnswer` and
`GeneratedSource` records. It recognizes case-insensitive page citation forms
such as `p. 3`, `page 3`, `pp. 3-5`, and `pages 3, 5`, expands ranges, and
deduplicates verified document/page pairs. A source is emitted only when that
page occurs in the retrieved chunks. The answer text and citation wording are
preserved apart from trimming outer whitespace; unverified citations are not
included in `sources`.

Page presence verifies that a page is represented in retrieved chunks; it
does not establish that the answer's claims are supported. Since citations
identify page numbers rather than document IDs, a cited page number found in
multiple retrieved documents is associated with each such document. Verified
sources retain each document ID and filename, so identical page numbers remain
distinguishable in CLI output.

### RAG orchestration and CLI

`RAGPipeline.run()` sequences retrieval, context building, prompt building,
generation, and response processing. Dependencies can be injected for tests.
An empty retrieval raises `RAGPipelineError` before downstream components are
called. Stage failures are wrapped with stage context and chained causes.
`last_timings` exposes immutable total and stage timings and is reset at the
start of each run.

`run_cli()` parses repeated user questions and passes valid `UserQuery`
objects to the pipeline. It displays the generated answer, verified source
references (filename, page, and document ID when available), model, and
generation duration—not retrieved chunk text. Rich
renders answer Markdown. `exit`, `quit`, Ctrl+C, and Ctrl+D end the session
gracefully. Input and output functions are injectable for tests.

## 6. Data Flow

### Documents

1. The manual ingestion script opens each PDF and calculates its path-derived
   document ID and content fingerprint.
2. PyMuPDF extracts ordered page text, including empty-page records.
3. If stored chunks already have the same fingerprint, chunking, embedding,
   and chunk replacement are skipped. Missing filename metadata is refreshed
   without embedding generation.
4. Otherwise, page text is tokenized into chunks and encoded locally in
   batches.
5. Existing embeddings and chunk metadata are stored in ChromaDB. Changed
   content replaces the prior chunk set for that document.

### Questions

1. The CLI parses and validates a question into `UserQuery`.
2. The pipeline asks the retriever to embed the query and search ChromaDB.
3. The context builder selects and labels retrieved chunks within its budget.
4. The prompt builder combines context and question in the user message while
   keeping system instructions separate.
5. The LLM client returns generated text, model, and generation duration.
6. The response processor checks page citations against retrieved metadata
   and produces the answer with verified source records.
7. The CLI renders the answer and displays its verified sources and metadata.

## 7. Configuration and Storage

| Setting | Current value or behavior |
| --- | --- |
| `LLM_API_KEY` | Required for LLM client initialization; supplied through the environment or local `.env`. |
| `LLM_MODEL` | Required model identifier; there is no code-defined default. |
| `MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2`. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 202 tokens / 42 text tokens. |
| `MODEL_MAX_LENGTH` | 256 tokens. |
| `EXPECTED_EMBEDDING_DIMENSION` | 384. |
| Embedding batch size | 32. |
| Default context budget | 2,000 approximate whitespace tokens. |
| Default retrieval count | 5 chunks. |
| LLM timeout | 30,000 milliseconds. |
| ChromaDB path | `data/chroma/`, relative to the process working directory. |
| ChromaDB collection | `document_chunks`. |

`.env.example` contains empty placeholders for `LLM_API_KEY` and `LLM_MODEL`.
The local `.env`, `data/chroma/`, and sample PDF data are excluded by
`.gitignore`. Do not commit credentials or local vector database files.

## 8. Key Design Decisions

- **Local, shared embedding model:** Documents and queries use the same local
  model and validated 384-dimensional vectors.
- **Token-aware chunks:** Production chunks use LangChain's recursive
  paragraph/line/sentence/word separators with the model tokenizer, a
  202-token total limit, and 42-token overlap.
- **Page-level provenance:** Page numbers are retained from extraction through
  chunk storage, retrieval, context construction, and answer-source
  validation.
- **Persistent local vector storage:** ChromaDB stores vectors and metadata
  under `data/chroma/`; deterministic IDs make document chunks addressable.
- **Fingerprint-based re-indexing:** An unchanged document avoids chunking,
  embedding, and chunk replacement; changed content replaces its prior chunks.
- **Small injectable boundaries:** Pipeline dependencies, model objects,
  context token counter, CLI input/output functions, and LLM SDK client can
  be substituted in tests.
- **Explicit errors and timings:** Components expose domain errors, preserve
  causes where wrapping occurs, and the pipeline records stage durations.
- **Conservative citation reporting:** Only retrieved document/page pairs
  appear as verified sources. This validates page availability, not claim
  entailment.

## 9. Error Handling and Limitations

Each component reports errors at its boundary: PDF loading and extraction,
tokenization and embedding, vector validation/search, query validation,
context/prompt construction, LLM configuration/generation, response
validation, and pipeline orchestration. The pipeline adds stage context and
chains the original exception. The CLI reports invalid questions and
pipeline/LLM configuration failures concisely; unexpected exceptions are
reported without exposing their details.

Current limitations:

- Text extraction does not include OCR for scanned or image-only PDFs.
- The ingestion workflow is exposed through a manual script; the interactive
  CLI has no document-management commands.
- The embedding model is loaded on demand, and the current retriever does not
  cache or inject it between queries.
- Context token counts are whitespace-based approximations by default.
- Citation validation checks page presence only; it cannot prove claim support.
  When multiple retrieved documents contain a cited page, each matching
  document/page pair is returned with its filename when available.
- Retrieval uses ChromaDB vector similarity. Hybrid search, reranking,
  query rewriting, and conversation memory are not implemented.
- `replace_document()` deletes existing records before storing replacements;
  that multi-step operation is not transactional.
- No supported Python version or dependency versions are declared in the
  repository.

## 10. Testing Strategy

The pytest suite is organized by component, including PDF loading and
extraction, document identity, chunking, embeddings, multi-PDF ingestion and
collection listing, vector storage, query
validation, retrieval, context and prompt construction, LLM integration,
response processing, pipeline orchestration, CLI behavior, and the manual
ingestion script's summary behavior. Tests use temporary ChromaDB storage and
mock model/API boundaries where appropriate, avoiding real LLM calls in unit
tests.

The responsibility-organized `scripts/` programs exercise real local
components and configured storage. `manual_load_pdf.py` covers multi-PDF ingestion,
collection-backed listing, and persistence;
`manual_pipeline.py` runs the full RAG entry point and therefore requires an
indexed collection and working LLM configuration for a successful answer.
