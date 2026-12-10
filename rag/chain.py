"""The retrieval-augmented generation chain: retrieve -> build prompt -> generate."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.language_models import BaseLanguageModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

NOT_FOUND = "I couldn't find that in the uploaded documents."

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions using ONLY the numbered context passages you are given. "
            'If the answer is not in the context, reply exactly: "{not_found}" '
            "Cite the passages you used inline, like [1] or [2]. "
            "Be concise and do not add a separate list of sources at the end.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
).partial(not_found=NOT_FOUND)

# Small local models sometimes keep writing after the answer; cut at these markers.
_STOP_MARKERS = ("\nSources:", "\nSource:", "\nQuestion:", "\nContext:")


def clean_answer(text: str) -> str:
    for marker in _STOP_MARKERS:
        text = text.split(marker, 1)[0]
    return text.strip()


@dataclass
class Answer:
    text: str
    sources: list[Document]


def format_context(docs: list[Document]) -> str:
    """Number each retrieved chunk so the model can cite it."""
    blocks = []
    for number, doc in enumerate(docs, start=1):
        label = doc.metadata.get("source", "document")
        if "page" in doc.metadata:
            label += f", page {doc.metadata['page']}"
        blocks.append(f"[{number}] ({label})\n{doc.page_content}")
    return "\n\n".join(blocks)


class RAGChain:
    def __init__(self, vectorstore: VectorStore, llm: BaseLanguageModel, top_k: int = 4):
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
        self.generate = PROMPT | llm | StrOutputParser()

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty.")
        docs = self.retriever.invoke(question)
        if not docs:
            return Answer(text=NOT_FOUND, sources=[])
        text = self.generate.invoke({"context": format_context(docs), "question": question})
        return Answer(text=clean_answer(text), sources=docs)
