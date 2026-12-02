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

### Index a PDF

The current ingestion workflow is the manual script
[`scripts/manual_load_pdf.py`](scripts/manual_load_pdf.py). It uses the PDF
path configured by its `PDF_PATH` constant, which currently points to:

```text
Data/sample_pdfs/Clean Code ( PDFDrive.com ).pdf
```

To index another PDF, set `PDF_PATH` in the script to the desired local PDF,
then run this command from the repository root:

```bash
python -m scripts.manual_load_pdf
```

The script extracts text, creates chunks and local embeddings when the file
has changed, and stores the result in the persistent ChromaDB collection at
`data/chroma/`. It reports processing and storage statistics. This script
uses the local embedding model and does not require the LLM API key.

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

The CLI displays a generated answer, verified source references (document ID
and page), model name, and generation time. The answer's wording depends on
the indexed documents and configured model; citations are included as
verified sources only when their pages appear in the retrieved chunks.

Type `exit` or `quit`, or press Ctrl+C or Ctrl+D, to leave the CLI.

## Project Structure

```text
app/                    Ingestion, retrieval, generation, and CLI components
prompts/                System prompt used for answer generation
scripts/                Manual checks for ingestion and RAG stages
tests/                  Focused pytest tests
Data/sample_pdfs/       Sample PDF used by the manual ingestion script
data/chroma/            Local persistent vector database (Git-ignored)
requirements.txt        Python dependencies
.env.example            Environment variable template
ARCHITECTURE.md         Detailed system architecture
IMPLEMENTATION_PLAN.md  Milestone plan and status
```

## Testing

Run the complete test suite from the repository root:

```bash
python -m pytest -q
```

The suite uses mocked model/API boundaries and temporary storage where
appropriate; it does not require a live LLM call. Verified in this checkout:
**178 passed, 9 warnings**.

## Current Limitations

- PDF indexing is currently performed through a manual script; the interactive
  CLI does not have document-management or indexing commands.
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
