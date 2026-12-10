"""Command-line interface.

    python cli.py ingest sample_docs --index index
    python cli.py ask "What is RAG?" --index index
"""

from __future__ import annotations

import argparse

from rag.chain import RAGChain
from rag.chunking import split_documents
from rag.config import Settings
from rag.llm import get_llm
from rag.loaders import load_directory
from rag.vectorstore import build_index, get_embeddings, load_index, save_index


def ingest(args: argparse.Namespace, settings: Settings) -> None:
    docs = load_directory(args.folder)
    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    index = build_index(chunks, get_embeddings(settings))
    save_index(index, args.index)
    print(f"Indexed {len(docs)} documents into {len(chunks)} chunks -> {args.index}/")


def ask(args: argparse.Namespace, settings: Settings) -> None:
    index = load_index(args.index, get_embeddings(settings))
    chain = RAGChain(index, get_llm(settings), settings.top_k)
    answer = chain.ask(args.question)
    print(answer.text)
    print("\nSources:")
    for number, doc in enumerate(answer.sources, start=1):
        page = f", page {doc.metadata['page']}" if "page" in doc.metadata else ""
        print(f"  [{number}] {doc.metadata.get('source', 'document')}{page}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Document Chatbot")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="index a folder of documents")
    p_ingest.add_argument("folder")
    p_ingest.add_argument("--index", default="index")

    p_ask = sub.add_parser("ask", help="ask a question against a saved index")
    p_ask.add_argument("question")
    p_ask.add_argument("--index", default="index")

    args = parser.parse_args()
    settings = Settings()
    {"ingest": ingest, "ask": ask}[args.command](args, settings)


if __name__ == "__main__":
    main()
