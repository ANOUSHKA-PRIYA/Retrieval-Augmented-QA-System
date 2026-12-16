# Retrieval-Augmented QA System

A lightweight local RAG pipeline that answers Python technical questions strictly from a custom knowledge base (`Data/Python QA.txt`) without relying on external paid APIs.

## What It Does
- Loads and chunks Python Q&A notes (`CharacterTextSplitter`, 1000-character chunks with 100-character overlap)
- Generates dense embeddings locally using `sentence-transformers/all-MiniLM-L6-v2`
- Indexes chunks in an in-memory `Chroma` vector database for semantic retrieval
- Uses a local `gemma3:1b` model via `Ollama` with strict prompt guardrails so the model answers only from retrieved context and avoids hallucination

## Tech Stack
Python · LangChain · Chroma · Hugging Face (`all-MiniLM-L6-v2`) · Ollama (`gemma3:1b`)

## Repository Structure
```text
Retrieval-Augmented-QA-System/
├── Data/
│   └── Python QA.txt
├── .gitignore
├── rag_pipeline.py
└── requirements.txt
```

## Run Locally
```
pip install -r requirements.txt
ollama pull gemma3:1b
python rag_pipeline.py
```
