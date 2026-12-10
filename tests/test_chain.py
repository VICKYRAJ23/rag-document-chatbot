"""End-to-end chain test using fake embeddings and a fake LLM (no downloads, no API key)."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListLLM

from rag.chain import NOT_FOUND, RAGChain, format_context
from rag.vectorstore import build_index, load_index, save_index

DOCS = [
    Document(
        page_content="FAISS is a library for vector similarity search.",
        metadata={"source": "faiss.md"},
    ),
    Document(
        page_content="Streamlit turns Python scripts into web apps.",
        metadata={"source": "ui.md"},
    ),
    Document(
        page_content="Chunk overlap keeps context across splits.",
        metadata={"source": "chunks.pdf", "page": 2},
    ),
]


@pytest.fixture
def index():
    return build_index(DOCS, DeterministicFakeEmbedding(size=64))


def test_format_context_numbers_chunks_and_pages():
    context = format_context(DOCS)
    assert context.startswith("[1] (faiss.md)")
    assert "[3] (chunks.pdf, page 2)" in context


def test_exact_match_is_retrieved_first(index):
    chain = RAGChain(index, FakeListLLM(responses=["ok"]), top_k=1)
    answer = chain.ask("Streamlit turns Python scripts into web apps.")
    assert answer.sources[0].metadata["source"] == "ui.md"


def test_answer_text_and_sources_returned(index):
    llm = FakeListLLM(responses=["  FAISS does similarity search [1].  "])
    chain = RAGChain(index, llm, top_k=2)
    answer = chain.ask("What is FAISS?")
    assert answer.text == "FAISS does similarity search [1]."
    assert len(answer.sources) == 2


def test_empty_question_rejected(index):
    chain = RAGChain(index, FakeListLLM(responses=["x"]))
    with pytest.raises(ValueError):
        chain.ask("   ")


def test_index_round_trips_to_disk(index, tmp_path):
    save_index(index, tmp_path / "idx")
    reloaded = load_index(tmp_path / "idx", DeterministicFakeEmbedding(size=64))
    hits = reloaded.similarity_search("FAISS is a library for vector similarity search.", k=1)
    assert hits[0].metadata["source"] == "faiss.md"


def test_build_index_rejects_empty_input():
    with pytest.raises(ValueError):
        build_index([], DeterministicFakeEmbedding(size=8))


def test_not_found_message_is_in_prompt():
    from rag.chain import PROMPT

    assert NOT_FOUND in PROMPT.format(context="c", question="q")


def test_clean_answer_cuts_rambling_tail():
    from rag.chain import clean_answer

    assert clean_answer("Answer [1].\nSources:\n[1] a.md") == "Answer [1]."
    assert clean_answer("  plain  ") == "plain"
