# LlamaIndex RAG Demo

A RAG (Retrieval-Augmented Generation) system built with LlamaIndex, with a chunking strategy comparison evaluation.

## What it does

- Answers questions over a customer support knowledge base using LlamaIndex's RAG pipeline
- Compares three chunking strategies with a custom evaluation script:
  - **LlamaIndex large chunks** — SentenceSplitter (512 tokens, ~3 nodes)
  - **LlamaIndex small chunks** — structure-aware split by section (~13 nodes)
  - **LangChain-style manual RAG** — paragraph split + ChromaDB

## Tech stack

- [LlamaIndex](https://www.llamaindex.ai/) — document loading, chunking, vector indexing, query engine
- [Groq](https://groq.com/) — LLM inference (llama-3.1-8b-instant)
- [fastembed](https://github.com/qdrant/fastembed) — local embeddings (BAAI/bge-small-en-v1.5)
- [ChromaDB](https://www.trychroma.com/) — vector store for the manual RAG pipeline

## LlamaIndex pipeline

```
Document (raw file)
    ↓
Nodes (chunks — via SentenceSplitter or structure-aware split)
    ↓
VectorStoreIndex (embeddings stored in memory)
    ↓
QueryEngine (retrieves top-k nodes → sends to LLM → returns answer)
```

## Eval results

| Metric | LI Large (~3 chunks) | LI Small (~13 chunks) | LangChain manual |
|---|---|---|---|
| faithfulness | 0.990 | 0.990 | 0.940 |
| answer_relevancy | 0.802 | 0.812 | 0.796 |
| context_precision | 0.260 | 0.537 | 0.537 |
| context_recall | 0.704 | 0.808 | 0.808 |
| **AVERAGE** | **0.689** | **0.787** | **0.770** |

**Key finding:** `context_precision` is the metric most sensitive to chunk size. Large chunks (3 nodes) score 0.26 vs 0.54 for small chunks — because each large chunk contains multiple unrelated topics, making retrieved context noisy. For structured documents with clear section boundaries, structure-aware splitting outperforms token-count splitting on every metric.

## Setup

```bash
# Install dependencies
pip install llama-index-core llama-index-llms-openai llama-index-embeddings-fastembed groq chromadb fastembed python-dotenv numpy

# Create .env file
echo "GROQ_API_KEY=your_key_here" > .env

# Run the RAG demo
python rag.py

# Run the chunking comparison eval
python eval.py
```

## Get a Groq API key

Free at [console.groq.com](https://console.groq.com)
