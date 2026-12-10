# 📄 RAG Document Chatbot

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vicky-kumar-rag-chatbot.streamlit.app/)
[![CI](https://github.com/VICKYRAJ23/rag-document-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/VICKYRAJ23/rag-document-chatbot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)

> Originally built as a course project at Bennett University; rebuilt and extended in December 2026.

A **Retrieval-Augmented Generation (RAG)** chatbot that answers questions about your own documents (PDF, TXT, Markdown) and cites the passages it used. It runs **for free on your laptop** with open Hugging Face models, and switches to **OpenAI** automatically if you set an API key.

**Live demo: [vicky-kumar-rag-chatbot.streamlit.app](https://vicky-kumar-rag-chatbot.streamlit.app/)** — click *Try the sample document*, then ask a question. The first answer after the app wakes up can take up to a minute while the model loads.

## How it works

```mermaid
flowchart LR
    A[PDF / TXT / MD] --> B[Load] --> C[Chunk<br/>800 chars, 120 overlap]
    C --> D[Embed<br/>all-MiniLM-L6-v2] --> E[(FAISS index)]
    Q[User question] --> F[Embed query] --> E
    E -->|top-k chunks| G[Prompt with<br/>numbered context]
    G --> H[LLM<br/>Qwen2.5 local or OpenAI] --> I[Answer + citations]
```

1. **Load** – `pypdf` extracts text page by page and keeps the page number for citations.
2. **Chunk** – `RecursiveCharacterTextSplitter` makes overlapping chunks so context isn't lost at boundaries.
3. **Embed & index** – sentence-transformer embeddings stored in a FAISS vector index.
4. **Retrieve** – the top-k most similar chunks for each question.
5. **Generate** – the LLM answers **only** from those chunks, cites them as `[1]`, `[2]`, and says *"I couldn't find that in the uploaded documents."* when the answer isn't there.

## Features

- Streamlit chat UI with document upload and a **Sources** panel for every answer
- CLI for indexing a folder and asking questions from the terminal
- Free local backend (`Qwen/Qwen2.5-0.5B-Instruct`) or OpenAI (`gpt-4o-mini`), chosen by one env variable
- Persistent FAISS index (save once, query many times)
- Grounded prompting with an explicit "not found" answer to reduce hallucination
- Unit tests + GitHub Actions CI (lint with Ruff, tests on Python 3.11 and 3.12)

## Quick start

```bash
git clone https://github.com/VICKYRAJ23/rag-document-chatbot.git
cd rag-document-chatbot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Web app

```bash
streamlit run app.py
```

Upload one or more files in the sidebar, click **Build index**, then chat.

### Command line

```bash
python cli.py ingest sample_docs --index index
python cli.py ask "What are the steps of the RAG pipeline?" --index index
```

Real output with the free local model on the included sample document:

```text
=== Why use RAG instead of retraining?
The passage states that RAG answers stay grounded in your own data, reducing
hallucination, and updating the knowledge base without retraining the model...

=== Who won the 2022 FIFA World Cup?
I couldn't find that in the uploaded documents.
```

## Configuration

Copy `.env.example` to `.env` and edit as needed:

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | *(empty)* | Set it to use OpenAI instead of the local model |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `LOCAL_LLM` | `Qwen/Qwen2.5-0.5B-Instruct` | Hugging Face model used when no key is set |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Chunking parameters |
| `TOP_K` | `4` | Number of chunks retrieved per question |

## Project structure

```text
rag-document-chatbot/
├── app.py                  # Streamlit UI
├── cli.py                  # ingest / ask from the terminal
├── rag/
│   ├── config.py           # settings from env vars
│   ├── loaders.py          # PDF / TXT / MD loading
│   ├── chunking.py         # recursive splitting with chunk ids
│   ├── vectorstore.py      # embeddings + FAISS build/save/load
│   ├── llm.py              # local Hugging Face or OpenAI model
│   └── chain.py            # retrieval + grounded prompt + generation
├── tests/                  # pytest suite (fake embeddings/LLM, no downloads)
├── sample_docs/            # example document to try
└── .github/workflows/ci.yml
```

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -v
```

The tests use LangChain's deterministic fake embeddings and a fake LLM, so they run in under a second with no model downloads or API keys.

## Limitations & next steps

- The 0.5B local model is fast on CPU but less precise than larger models; use OpenAI or a bigger `LOCAL_LLM` for better answers.
- Scanned PDFs need OCR before their text can be indexed.
- Ideas: hybrid search (BM25 + vectors), re-ranking, conversation memory, and RAGAS-based evaluation.

## Author

**Vicky Kumar** · [LinkedIn](https://www.linkedin.com/in/vickyraj-ai) · [GitHub](https://github.com/VICKYRAJ23)
