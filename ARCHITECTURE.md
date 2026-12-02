# Query Shelf Architecture

## 1. Project Overview

Query Shelf is a local-PDF Retrieval-Augmented Generation (RAG) application.
It extracts page-aware text from PDFs, creates locally generated embeddings,
stores chunks in persistent ChromaDB, and uses retrieved context to answer
questions through a configurable Google GenAI model.

The implementation is split into small components for ingestion, retrieval,
prompt preparation, generation, response validation, and terminal interaction.
PDF ingestion is currently composed by `scripts/manual_load_pdf.py`; the
interactive CLI runs the question-answering pipeline but does not provide a
PDF-import command.

## 2. Technology Stack

| Technology | Responsibility |
| --- | --- |
| Python | Application and test code. The repository does not declare a supported Python version. |
| PyMuPDF (`pymupdf`) | Opens local PDFs and extracts text page by page. |
| `transformers` tokenizer | Tokenizes and decodes page text for bounded chunking. |
| `sentence-transformers` | Loads `sentence-transformers/all-MiniLM-L6-v2` locally and encodes document chunks and user queries. |
| NumPy | Represents and validates embedding vectors and dimensions. |
| ChromaDB | Persists chunk text, embeddings, and metadata and performs native vector search. |
| Google GenAI Python SDK (`google-genai`) | Sends prepared prompts to the configured generative model. SDK-specific code is isolated in `app/llm_client.py`. |
| `python-dotenv` | Loads local environment configuration from `.env`. |
| Rich | Renders Markdown answers in the terminal CLI. |
| pytest | Runs automated unit and integration-oriented tests. |

The dependencies are listed without version pins in `requirements.txt`.
`transformers` and NumPy are used by the code and are brought in through the
declared model-related dependencies rather than listed as separate direct
requirements.

## 3. High-Level Architecture

### PDF ingestion workflow

The manual ingestion script owns the current end-to-end ingestion sequence.
It loads and extracts the PDF even when the stored content fingerprint is
unchanged; in that case, it skips chunking, embedding, and replacement.

```mermaid
flowchart TD
    PDF[Local PDF path] --> Loader[document_loader.load_pdf]
    Loader --> Identity[document_identity: path ID and content fingerprint]
    Loader --> Extractor[pdf_extractor.extract_text]
    Identity --> Check{Stored fingerprint matches?}
    Extractor --> Check
    Check -- Yes --> Existing[Keep existing chunks]
    Check -- No --> Chunker[chunker.chunk_pages]
    Chunker --> Embedder[embeddings.embed_chunks in batches]
    Embedder --> Store[vector_store.replace_document]
    Store --> Chroma[(Persistent ChromaDB)]
    Existing --> Chroma
    Chroma --> Summary[Manual script reports counts and retrieves stored IDs]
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
        PDF[PDF] --> Load[Load and extract]
        Load --> Chunk[Chunk and embed locally]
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
app/                 Application components
prompts/             System prompt content
scripts/              Manual verification programs
tests/                pytest suite
data/chroma/           Local persistent vector database (Git-ignored)
```

Key modules:

- [`app/document_loader.py`](app/document_loader.py) validates a local PDF path
  and opens an unencrypted PDF. The caller owns and closes the document.
- [`app/document_identity.py`](app/document_identity.py) derives a stable ID
  from a resolved path and a separate SHA-256 fingerprint from file contents.
- [`app/pdf_extractor.py`](app/pdf_extractor.py) returns ordered, one-based
  `PageText` records, retaining empty pages.
- [`app/chunker.py`](app/chunker.py) creates immutable `TextChunk` records
  with source pages, document identity, index, and token count.
- [`app/model_config.py`](app/model_config.py) holds shared model, chunking,
  sequence-length, and vector-dimension constants.
- [`app/embeddings.py`](app/embeddings.py) loads the local model and creates
  document and query embeddings.
- [`app/vector_store.py`](app/vector_store.py) persists chunks and exposes
  document statistics, ID lookup, fingerprint checks, replacement, and
  similarity search.
- [`app/query.py`](app/query.py) validates and normalizes user questions.
- [`app/retriever.py`](app/retriever.py) coordinates query embedding and
  vector search, returning ranked immutable chunks with metadata and distance.
- [`app/context_builder.py`](app/context_builder.py) formats retrieved chunks
  and selects those that fit its context budget.
- [`app/prompt_builder.py`](app/prompt_builder.py) loads system instructions
  from [`prompts/system_prompt.md`](prompts/system_prompt.md) and builds
  separate system-instruction and user-message fields.
- [`app/llm_client.py`](app/llm_client.py) contains the Google GenAI adapter
  and returns response text, model name, and generation duration.
- [`app/response_processor.py`](app/response_processor.py) normalizes answer
  whitespace and returns only citations whose pages occur in retrieved chunks.
- [`app/pipeline.py`](app/pipeline.py) coordinates the RAG stages and records
  stage timings.
- [`app/cli.py`](app/cli.py) provides an interactive question loop and
  terminal Markdown rendering.

[`scripts/manual_load_pdf.py`](scripts/manual_load_pdf.py) exercises the
ingestion stages and storage. Other `scripts/manual_*.py` programs exercise
query embedding, vector search, retrieval, context and prompt construction,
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

`chunk_pages()` splits text into paragraph/sentence units and uses the
embedding model's tokenizer to create page-local chunks. The defaults are
`CHUNK_SIZE = 202` tokens, including tokenizer special tokens, and
`CHUNK_OVERLAP = 42` text tokens. Chunk size cannot exceed the model's
configured 256-token maximum. Each `TextChunk` records its document ID, page
number(s), sequential chunk index, text, and encoded token count. Text is
decoded from tokens, so chunk text can have normalized spacing compared with
the PDF extraction output.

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
chunk text, vector, document ID, page numbers, chunk index, and token count;
the content fingerprint is included when supplied. Page-number lists are
serialized as comma-separated metadata.

The store validates required metadata, 384-dimensional finite embeddings, and
duplicate IDs within an input batch. Matching existing IDs can be upserted;
conflicting identity metadata is rejected. `replace_document()` skips
replacement when all existing chunks have the supplied fingerprint. Otherwise
it deletes the old document records and stores the new set. This sequence is
not a multi-operation transaction.

`get_by_id()` retrieves an individual record. `similarity_search()` delegates
ranking to ChromaDB and returns distances with source metadata. The current
persistent collection reports HNSW `space='l2'`; collection configuration is
not explicitly passed by `VectorStore` when creating a collection.

### Query processing and retrieval

`parse_query()` trims outer whitespace, rejects empty/non-string queries, and
limits input to 2,000 characters by default. `Retriever.retrieve()` accepts a
validated `UserQuery`, embeds it, and requests five results by default. The
retrieved result retains the query, rank, distance, chunk text, page/document
metadata, and separate query-embedding and search durations.

### Context building

`ContextBuilder` labels each chunk with rank, document ID, page numbers, and
chunk ID. It includes chunks in retrieval order when they fit a 2,000-token
default budget; it excludes oversized chunks rather than truncating them.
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
multiple retrieved documents is associated with each such document.

### RAG orchestration and CLI

`RAGPipeline.run()` sequences retrieval, context building, prompt building,
generation, and response processing. Dependencies can be injected for tests.
An empty retrieval raises `RAGPipelineError` before downstream components are
called. Stage failures are wrapped with stage context and chained causes.
`last_timings` exposes immutable total and stage timings and is reset at the
start of each run.

`run_cli()` parses repeated user questions and passes valid `UserQuery`
objects to the pipeline. It displays the generated answer, verified source
references, model, and generation duration—not retrieved chunk text. Rich
renders answer Markdown. `exit`, `quit`, Ctrl+C, and Ctrl+D end the session
gracefully. Input and output functions are injectable for tests.

## 6. Data Flow

### Documents

1. The manual ingestion script opens a PDF and calculates its path-derived
   document ID and content fingerprint.
2. PyMuPDF extracts ordered page text, including empty-page records.
3. If stored chunks already have the same fingerprint, chunking, embedding,
   and replacement are skipped. Extraction has already occurred.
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
- **Token-aware chunks:** Chunk boundaries use the model tokenizer, with a
  202-token total limit and a 42-token text overlap, rather than a character
  count.
- **Page-level provenance:** Page numbers are retained from extraction through
  chunk storage, retrieval, context construction, and answer-source
  validation.
- **Persistent local vector storage:** ChromaDB stores vectors and metadata
  under `data/chroma/`; deterministic IDs make document chunks addressable.
- **Fingerprint-based re-indexing:** An unchanged document avoids chunking,
  embedding, and storage replacement; changed content replaces its prior
  chunks.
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
- Citation validation checks page presence only; it cannot prove claim support
  or disambiguate a page citation to one document when multiple retrieved
  documents contain that page.
- Retrieval uses ChromaDB vector similarity. Hybrid search, reranking,
  query rewriting, and conversation memory are not implemented.
- `replace_document()` deletes existing records before storing replacements;
  that multi-step operation is not transactional.
- No supported Python version or dependency versions are declared in the
  repository.

## 10. Testing Strategy

The pytest suite is organized by component, including PDF loading and
extraction, document identity, chunking, embeddings, vector storage, query
validation, retrieval, context and prompt construction, LLM integration,
response processing, pipeline orchestration, CLI behavior, and the manual
ingestion script's summary behavior. Tests use temporary ChromaDB storage and
mock model/API boundaries where appropriate, avoiding real LLM calls in unit
tests.

The `scripts/manual_*.py` programs exercise real local components and
configured storage. `manual_load_pdf.py` covers ingestion and persistence;
`manual_pipeline.py` runs the full RAG entry point and therefore requires an
indexed collection and working LLM configuration for a successful answer.
