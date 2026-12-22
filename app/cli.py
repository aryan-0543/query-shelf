"""Interactive command-line interface for Query Shelf."""

import sys
from collections.abc import Callable
from io import StringIO

from rich.console import Console
from rich.markdown import Markdown

from app.generation.llm_client import LLMClientError
from app.generation.response_processor import GeneratedAnswer
from app.pipeline import RAGPipeline, RAGPipelineError
from app.retrieval.query import QueryValidationError, parse_query


def run_cli(
    pipeline: RAGPipeline | None = None,
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> None:
    """Run an interactive question loop with injectable terminal functions."""

    read_input = input if input_fn is None else input_fn
    write_output = print if output_fn is None else output_fn
    active_pipeline = pipeline

    write_output("Welcome to Query Shelf")
    write_output("Ask a question about your indexed PDFs, or type 'exit' to quit.")

    while True:
        try:
            raw_query = read_input("You: ")
        except (EOFError, KeyboardInterrupt):
            write_output("\nGoodbye.")
            return

        command = raw_query.strip()
        if command.lower() in {"exit", "quit"}:
            write_output("Goodbye.")
            return

        try:
            query = parse_query(raw_query)
        except QueryValidationError as error:
            write_output(f"Invalid question: {error}")
            continue

        try:
            if active_pipeline is None:
                active_pipeline = RAGPipeline()
            answer = active_pipeline.run(query)
            _display_answer(answer, write_output)
        except RAGPipelineError as error:
            write_output(f"Unable to answer question: {error}")
        except LLMClientError as error:
            write_output(f"LLM configuration error: {error}")
        except Exception:
            write_output("Unexpected error while processing your question.")


def _display_answer(
    answer: GeneratedAnswer,
    output_fn: Callable[[str], None],
) -> None:
    output_fn(f"\nAnswer:\n{_render_markdown(answer.answer)}")
    output_fn(f"Model: {answer.model}")
    output_fn(f"Generation time: {answer.generation_seconds:.2f}s")
    if answer.sources:
        output_fn("Verified sources:")
        for source in answer.sources:
            if source.source_filename:
                output_fn(
                    f"- {source.source_filename} — Page {source.page_number} "
                    f"(document ID: {source.document_id})"
                )
            else:
                output_fn(f"- {source.document_id}, page {source.page_number}")
    else:
        output_fn("Verified sources: none")
    output_fn("")


def _render_markdown(markdown: str) -> str:
    terminal = sys.stdout.isatty()
    rendered = StringIO()
    console = Console(
        file=rendered,
        force_terminal=terminal,
        color_system="standard" if terminal else None,
        width=Console().width,
    )
    console.print(Markdown(markdown))
    return "\n".join(line.rstrip() for line in rendered.getvalue().splitlines()).rstrip()


if __name__ == "__main__":
    run_cli()
