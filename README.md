# Query Shelf

Query Shelf lets you ask natural-language questions about locally indexed PDF
documents. It retrieves relevant document passages and uses them as context
for generated answers, with source-page references validated against the
retrieved content.

## Problem Statement

Finding a specific fact in a lengthy PDF can require searching many pages and
manually connecting relevant passages. Query Shelf uses a retrieval-augmented
generation (RAG) workflow: it indexes PDF text, retrieves passages relevant
to a question, and provides those passages to a language model as answer
context.

## Key Features

- Load local PDFs and extract text page by page.
- Split extracted text into token-bounded chunks with overlap.
- Generate document and query embeddings locally.
- Persist chunk embeddings and metadata in ChromaDB.
- Index multiple PDFs in the same ChromaDB collection and replace each
  document independently.
- List indexed documents and their stored chunk counts from collection metadata.
- Retrieve relevant chunks using ChromaDB vector similarity.
- Build bounded, source-labelled context for LLM answer generation.
- Validate cited pages against retrieved chunks before presenting verified
  sources.
- Ask multiple questions in an interactive CLI session.
- Skip chunking and embedding when an indexed document's content fingerprint
  is unchanged.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Application and test code. |
| PyMuPDF | Open PDFs and extract page-level text. |
| Transformers tokenizer | Create token-based chunks. |
| Sentence Transformers, `all-MiniLM-L6-v2` | Generate local document and query embeddings. |
| NumPy | Store and validate embedding vectors. |
| ChromaDB | Persist vectors and perform similarity retrieval. |
| Google GenAI Python SDK | Generate answers from retrieved context. |
| `python-dotenv` | Load local environment variables from `.env`. |
| Rich | Render Markdown answers in the terminal. |
| pytest | Run automated tests. |

## How It Works

```mermaid
flowchart LR
    subgraph Ingestion
        PDF[Local PDF] --> Extract[Extract page text]
        Extract --> Chunk[Create overlapping token chunks]
        Chunk --> Embed[Generate local embeddings]
        Embed --> Store[(Persistent ChromaDB)]
    end

    subgraph Question answering
        Question[Natural-language question] --> Query[Validate and embed query]
        Query --> Retrieve[Retrieve similar chunks]
        Store --> Retrieve
        Retrieve --> Context[Build bounded context and prompt]
        Context --> LLM[Generate answer with Google GenAI]
        LLM --> Validate[Validate cited pages]
        Validate --> Result[Answer and verified sources]
    end
```

## Prerequisites

- Python with versions compatible with the dependencies in `requirements.txt`.
  The repository does not currently declare a supported Python version; the
  test suite was run with Python 3.14.
- Access to a Google GenAI model and an API key for answer generation.
- Internet access may be needed to install dependencies and download the
  embedding model on first use.

## Installation and Setup

Clone the repository and enter its directory:

```bash
git clone https://github.com/aryan-0543/query-shelf.git
cd query-shelf
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and create your local environment file:

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

Set these variables in `.env`:

```dotenv
LLM_API_KEY=your_api_key
LLM_MODEL=your_model_identifier
```

`LLM_API_KEY` and `LLM_MODEL` are both required by the LLM client. The
application does not define a default model identifier. Keep `.env` private;
it is excluded from Git.

## Usage

### Index PDFs

Place PDFs in `Data/sample_pdfs/` and run the ingestion script to index every
PDF in that directory:

```bash
python -m scripts.ingestion.manual_load_pdf
```

You can also provide one or more paths explicitly:

```bash
python -m scripts.ingestion.manual_load_pdf Data/sample_pdfs/climate_report.pdf Data/sample_pdfs/technology_report.pdf
```

Each PDF is identified by its resolved path, fingerprinted by content, and
processed independently. Changed documents replace only their own chunks;
unchanged documents skip chunking and embedding. All documents share the
`document_chunks` collection at `data/chroma/`. The script uses the local
embedding model and does not require the LLM API key.

List documents currently represented in that collection:

```bash
python -m scripts.ingestion.manual_load_pdf --list
```

The listing is derived from stored chunk metadata and includes document ID,
filename, chunk count, and indexed status. Existing chunks created before
filename metadata was added are labeled `(filename unavailable)` until that
PDF is indexed again; re-indexing an unchanged file records its filename
without regenerating embeddings.

### Ask questions

After indexing a PDF and configuring the LLM environment variables, start the
interactive CLI:

```bash
python -m app.cli
```

Ask a question at the prompt, for example:

```text
You: What principles define clean code?
```

The CLI displays a generated answer, verified source references (filename,
document ID, and page when available), model name, and generation time. The
answer's wording depends on the indexed documents and configured model;
citations are included as verified sources only when their pages appear in
the retrieved chunks.

Type `exit` or `quit`, or press Ctrl+C or Ctrl+D, to leave the CLI.

## Project Structure

```text
app/                    Ingestion, indexing, retrieval, generation, and config
  ingestion/            PDF loading, identity, and extraction
  indexing/             Chunking, embeddings, and vector storage
  retrieval/            Query validation and retrieval
  generation/           Context, prompting, LLM, and response processing
  config/               Shared model configuration
  pipeline.py, cli.py   RAG orchestration and interactive CLI
prompts/                System prompt used for answer generation
scripts/                Manual programs organized by responsibility
tests/                  Tests organized by responsibility
evals/                  Retrieval dataset, validator, runner, and baselines
Data/sample_pdfs/       Sample PDF used by the manual ingestion script
data/chroma/            Local persistent vector database (Git-ignored)
requirements.txt        Python dependencies
.env.example            Environment variable template
ARCHITECTURE.md         Detailed system architecture
```

## Testing

Run the complete test suite from the repository root:

```bash
python -m pytest -q
```

The suite uses mocked model/API boundaries and temporary storage where
appropriate; it does not require a live LLM call. Verified in this checkout:
the test count depends on the checked-out project version.

## Current Limitations

- PDF indexing and collection listing are performed through a manual script;
  the interactive question CLI does not have document-management commands.
- Scanned/image-only PDFs are not processed with OCR.
- Context token counts use an approximate whitespace-based counter by
  default.
- Citation validation confirms that a cited page occurs in retrieved chunks;
  it does not verify that every claim is entailed by that content.
- Retrieval uses vector similarity; hybrid search and reranking are not
  implemented.

## Future Improvements

The implementation plan identifies these items as pending, not implemented:

- Add a one-shot question mode alongside the interactive CLI.
- Create a reviewed retrieval evaluation set and measure retrieval quality.
