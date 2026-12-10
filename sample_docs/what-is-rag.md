# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation combines a retriever with a language model.
Instead of answering from memory alone, the model first searches a collection
of documents for passages relevant to the question, then writes an answer
grounded in those passages.

## Pipeline

1. **Load** documents such as PDFs, text files and notes.
2. **Chunk** each document into overlapping pieces of a few hundred characters.
3. **Embed** every chunk into a vector using a sentence-embedding model.
4. **Index** the vectors in a vector store such as FAISS.
5. **Retrieve** the top-k chunks most similar to the user's question.
6. **Generate** an answer with an LLM, using only the retrieved chunks as context.

## Why RAG?

- Answers stay grounded in your own data, which reduces hallucination.
- The knowledge base can be updated without retraining the model.
- Each answer can cite the exact passages it used.
