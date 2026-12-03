# self-correcting-rag

An agentic, **self-correcting** RAG (Retrieval-Augmented Generation) system: you give it your PDFs
and Markdown files, and it answers questions about them by *researching* — searching, pulling in
wider context when an excerpt is too fragmented, grading its own evidence, and retrying when that
evidence doesn't actually support an answer.

It is built on [LangGraph](https://docs.langchain.com/oss/python/langgraph) (the agent is an
explicit state machine, not one giant prompt) and [Qdrant](https://qdrant.tech) (hybrid dense +
sparse retrieval).

> **Status: complete.** All 14 build stages (0–13) are done: ingestion, hybrid search, the agent
> loop, self-correction, a CLI, a Gradio UI, reranking, page-level citations and offline evaluation.
> **[PLAN.md](PLAN.md)** records how it was built, stage by stage.

## Why this repo exists

This is a learning build: a rebuild of [GiovanniPasq/agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies)
(see [Credits](#credits)). The goal is not only a working system but a codebase someone can *read*:
strictly layered, config-driven, fully typed, and tested where the logic is subtle. The design
documents that drive it are:

| Document | What it is |
|---|---|
| [`BLUEPRINT.md`](BLUEPRINT.md) | The technical specification of the baseline system this build started from |
| [`EXPLAINED.md`](EXPLAINED.md) | A plain-language conceptual tour of how agentic RAG works |
| [`IMPROVEMENTS.md`](IMPROVEMENTS.md) | The roadmap of upgrades layered on top of the baseline |
| [`PLAN.md`](PLAN.md) | The stage-by-stage build record |

## Requirements

- Python 3.12 (managed automatically by [`uv`](https://docs.astral.sh/uv/))
- An API key for **Google Gemini** or **Groq** (both have free tiers)

No GPU is needed. Embeddings run on CPU through FastEmbed's ONNX runtime, so PyTorch is never
installed.

## Getting started

```bash
uv sync --all-extras          # create the virtualenv and install everything
cp .env.example .env          # then add your API key
uv run self-rag config        # print the resolved configuration
```

## Usage

```bash
uv run self-rag ingest path/to/manual.pdf      # convert, chunk and index a document
uv run self-rag ask "How do I reset the device?"  # one grounded answer, with page citations
uv run self-rag chat                           # multi-turn chat with memory
uv run self-rag ui                             # Gradio web interface
uv run self-rag eval path/to/dataset.jsonl     # offline evaluation on a question set
```

Run `uv run self-rag --help` for every command.

## Development

Run the checks the CI runs:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

## Credits

Rebuilt from [GiovanniPasq/agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies)
(MIT), whose design is documented in [`BLUEPRINT.md`](BLUEPRINT.md). This rebuild adds a
grader-driven self-correction loop (evidence and answer grading with corrective re-retrieval),
cross-encoder reranking, page-level citations, a CLI with an offline evaluation command, strict
typing, CI and a unit-test suite (244 tests at the end of Stage 13).

## License

MIT
