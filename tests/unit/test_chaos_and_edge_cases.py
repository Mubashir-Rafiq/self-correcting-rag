"""Chaos engineering, defensive edge-case auditing, and fault-tolerance unit tests.

Validates zero-defect reliability across:
- Path traversal and malicious input injection in ParentStore
- Token estimation resilience against special tokens (<|endoftext|>)
- Reranker negative/zero slicing and fallback recovery
- Corrupted file ingestion and unsupported format guards
- Node fault-tolerance on LLM API failure / structured schema mismatch
- System and UI chat stream exception handling and empty input validation
- CLI defensive parameter bounds
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from self_rag.agent.nodes import (
    grade_answer_groundedness,
    grade_document_relevance,
    refine_query_for_retrieval,
    rewrite_query,
)
from self_rag.agent.schemas import GradeAnswer, GradeDocuments
from self_rag.agent.state import State
from self_rag.cli import _search_query
from self_rag.config import Settings
from self_rag.ingestion.converters import convert_file
from self_rag.storage.parent_store import ParentStore
from self_rag.storage.reranker import FastEmbedReranker, PassthroughReranker
from self_rag.system import RAGSystem
from self_rag.text.tokens import estimate_messages_tokens, estimate_tokens


class TestParentStoreChaos:
    """Rigorous boundary, traversal, and corruption fuzzing for ParentStore."""

    def test_path_traversal_detection(self, tmp_path: Path) -> None:
        store = ParentStore(directory=tmp_path)

        # Attempt directory traversal attacks
        with pytest.raises(ValueError, match=r"(?i)path traversal"):
            store.path_for("../../etc/passwd")

        with pytest.raises(ValueError, match=r"(?i)path traversal"):
            store.path_for("../secret")

        with pytest.raises(ValueError, match=r"(?i)path traversal"):
            store.path_for("subdir/../../../evil")

    def test_load_and_delete_safe_on_traversal(self, tmp_path: Path) -> None:
        store = ParentStore(directory=tmp_path)

        # load() and delete() must safely return None / False without raising or unlinking outside
        assert store.load("../../etc/passwd") is None
        assert store.delete("../../etc/passwd") is False

    def test_corrupted_json_parent_chunk_recovery(self, tmp_path: Path) -> None:
        store = ParentStore(directory=tmp_path)
        corrupted_file = tmp_path / "corrupt_p0.json"
        corrupted_file.write_text("{invalid json truncated", encoding="utf-8")

        # Must log warning and return None, never raise JSONDecodeError
        assert store.load("corrupt_p0") is None
        assert store.load_content("corrupt_p0") is None

    def test_load_content_many_with_missing_and_corrupt(self, tmp_path: Path) -> None:
        store = ParentStore(directory=tmp_path)
        store.save("doc_p0", Document(page_content="First chunk"))
        store.save("doc_p1", Document(page_content="Second chunk"))
        corrupt = tmp_path / "doc_p2.json"
        corrupt.write_text("not json", encoding="utf-8")

        contents = store.load_content_many(["doc_p0", "doc_p1", "doc_p2", "doc_p99"])
        assert contents == ["First chunk", "Second chunk"]


class TestTokenEstimatorChaos:
    """Audit token estimation against adversarial, empty, and special-token inputs."""

    def test_handles_special_tokens_without_crashing(self) -> None:
        # tiktoken cl100k_base raises ValueError for disallowed special tokens by default
        special_inputs = [
            "<|endoftext|>",
            "Text with <|endoftext|> in middle",
            "<|fim_prefix|> prefix <|fim_suffix|> suffix <|fim_middle|>",
            "<|im_start|>system\nAssistant instructions<|im_end|>",
        ]
        for text in special_inputs:
            count = estimate_tokens(text)
            assert count > 0

    def test_empty_and_whitespace_token_counts(self) -> None:
        assert estimate_tokens("") == 0
        assert estimate_tokens("   ") > 0

    def test_estimate_messages_tokens_with_complex_contents(self) -> None:
        msg1 = HumanMessage(content="Hello world")
        msg2 = AIMessage(content="<|endoftext|> response")
        assert estimate_messages_tokens([msg1, msg2]) > 0
        assert estimate_messages_tokens([]) == 0


class TestRerankerChaos:
    """Stress testing rerankers with edge-case limits, empty sets, and failures."""

    def test_reranker_negative_and_zero_top_n(self) -> None:
        reranker = PassthroughReranker()
        docs = [Document(page_content=f"Doc {i}") for i in range(5)]

        assert reranker.rerank("query", docs, top_n=0) == []
        assert reranker.rerank("query", docs, top_n=-1) == []
        assert reranker.rerank("query", docs, top_n=-10) == []

    def test_reranker_empty_documents_list(self) -> None:
        reranker = PassthroughReranker()
        assert reranker.rerank("query", [], top_n=5) == []

    def test_fastembed_reranker_graceful_fallback_on_model_error(self) -> None:
        mock_encoder = MagicMock()
        mock_encoder.rerank.side_effect = RuntimeError("FastEmbed inference timeout")

        reranker = FastEmbedReranker()
        reranker._encoder = mock_encoder
        docs = [Document(page_content="A"), Document(page_content="B")]

        # Must catch exception and return original candidate list
        results = reranker.rerank("test query", docs, top_n=1)
        assert len(results) == 1
        assert results[0].page_content == "A"

    def test_fastembed_reranker_zero_and_negative_top_n(self) -> None:
        mock_encoder = MagicMock()
        reranker = FastEmbedReranker()
        reranker._encoder = mock_encoder
        docs = [Document(page_content="A"), Document(page_content="B")]

        assert reranker.rerank("test query", docs, top_n=0) == []
        assert reranker.rerank("test query", docs, top_n=-2) == []
        mock_encoder.rerank.assert_not_called()


class TestIngestionChaos:
    """Validate converter boundary conditions and unsupported format exceptions."""

    def test_unsupported_file_extension_raises_value_error(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "program.exe"
        bad_file.write_bytes(b"binary data")
        output_dir = tmp_path / "out"

        with pytest.raises(ValueError, match="Unsupported file type"):
            convert_file(bad_file, output_dir)

    def test_empty_markdown_file_conversion(self, tmp_path: Path) -> None:
        md_file = tmp_path / "empty.md"
        md_file.write_text("", encoding="utf-8")
        output_dir = tmp_path / "out"

        result = convert_file(md_file, output_dir)
        assert result.is_file()
        assert result.read_text(encoding="utf-8") == ""


class TestAgentNodesFaultTolerance:
    """Ensure LLM failures during node execution fall back gracefully without graph crash."""

    def test_rewrite_query_recovers_from_llm_exception(self) -> None:
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.side_effect = RuntimeError("LLM rate limit 429")
        mock_llm.with_structured_output.return_value = mock_structured

        state: State = {
            "messages": [HumanMessage(content="Explain quantum entanglement")],
        }

        result = rewrite_query(state, mock_llm)
        assert result["questionIsClear"] is True
        assert result["rewrittenQuestions"] == ["Explain quantum entanglement"]

    def test_grade_document_relevance_recovers_from_exception(self) -> None:
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.side_effect = RuntimeError("Connection aborted")
        mock_llm.with_structured_output.return_value = mock_structured

        grade = grade_document_relevance("test question", "test document", mock_llm)
        assert isinstance(grade, GradeDocuments)
        assert grade.binary_score == "yes"
        assert "Fallback on error" in grade.explanation

    def test_grade_answer_groundedness_recovers_from_exception(self) -> None:
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.side_effect = RuntimeError("Bad gateway 502")
        mock_llm.with_structured_output.return_value = mock_structured

        grade = grade_answer_groundedness("q", "context", "answer", mock_llm)
        assert isinstance(grade, GradeAnswer)
        assert grade.binary_score == "yes"
        assert "Fallback on error" in grade.explanation

    def test_refine_query_for_retrieval_recovers_from_exception(self) -> None:
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.side_effect = RuntimeError("API failure")
        mock_llm.with_structured_output.return_value = mock_structured

        refined = refine_query_for_retrieval("initial query", "failure feedback", mock_llm)
        assert refined == "initial query"


class TestSystemAndUIResilience:
    """Stress tests for RAGSystem chat, streaming, and CLI guardrails."""

    def test_chat_empty_or_whitespace_message(self) -> None:
        mock_vm = MagicMock()
        mock_ps = MagicMock()
        mock_llm = MagicMock()

        system = RAGSystem(
            settings=Settings(),
            vector_store_manager=mock_vm,
            parent_store=mock_ps,
            llm=mock_llm,
        )

        res1 = system.chat("", "test-thread")
        assert res1["answer"] == "Please enter a valid question or message."

        res2 = system.chat("   \n\t ", "test-thread")
        assert res2["answer"] == "Please enter a valid question or message."

    def test_chat_stream_empty_or_whitespace_message(self) -> None:
        mock_vm = MagicMock()
        mock_ps = MagicMock()
        mock_llm = MagicMock()

        system = RAGSystem(
            settings=Settings(),
            vector_store_manager=mock_vm,
            parent_store=mock_ps,
            llm=mock_llm,
        )

        stream1 = list(system.chat_stream("", "test-thread"))
        assert stream1 == ["Please enter a valid question or message."]

        stream2 = list(system.chat_stream("   ", "test-thread"))
        assert stream2 == ["Please enter a valid question or message."]

    def test_chat_stream_catches_graph_exception_gracefully(self) -> None:
        mock_vm = MagicMock()
        mock_ps = MagicMock()
        mock_llm = MagicMock()

        system = RAGSystem(
            settings=Settings(),
            vector_store_manager=mock_vm,
            parent_store=mock_ps,
            llm=mock_llm,
        )

        # Mock the main_graph.stream method to raise an unhandled error mid-execution
        with patch.object(
            system.main_graph,
            "stream",
            side_effect=RuntimeError("Graph checkpointer deadlocked"),
        ):
            events = list(system.chat_stream("Valid question", "test-thread"))

        assert "🔍 Analyzing question..." in events
        assert any("⚠️ An error occurred while generating the response" in e for e in events)

    def test_cli_search_empty_query_guard(self, capsys: pytest.CaptureFixture[str]) -> None:
        settings = Settings()
        _search_query("", 5, settings)
        captured = capsys.readouterr()
        assert "error: query must not be empty." in captured.out

        _search_query("   ", 5, settings)
        captured = capsys.readouterr()
        assert "error: query must not be empty." in captured.out
