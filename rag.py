"""
LlamaIndex RAG Demo
-------------------
Same data as customer-support-ai — so you can compare LlamaIndex vs LangChain/ChromaDB
directly on identical content.

LlamaIndex pipeline:
  1. Load        — read files into Document objects
  2. Parse       — split Documents into Nodes (chunks)
  3. Index       — embed Nodes and store in a VectorStoreIndex
  4. Query       — ask a question, retrieve relevant Nodes, get an LLM answer
"""

import os
from typing import Any, Generator

from dotenv import load_dotenv
from groq import Groq as GroqClient
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.llms import (
    CustomLLM,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.fastembed import FastEmbedEmbedding

load_dotenv()


# ---------------------------------------------------------------------------
# Custom LLM wrapper for Groq
#
# LlamaIndex's built-in Groq integration requires a version of `transformers`
# that conflicts with our installed PyTorch version. Instead, we use
# LlamaIndex's CustomLLM base class to wrap the Groq SDK directly.
#
# CustomLLM is LlamaIndex's extension point for any LLM not natively supported.
# You only need to implement three things:
#   - metadata: tells LlamaIndex the model's context window and output size
#   - complete: takes a prompt string, returns a CompletionResponse
#   - stream_complete: same but streams tokens (we leave this unimplemented)
# ---------------------------------------------------------------------------
class GroqLLM(CustomLLM):
    model: str = "llama-3.1-8b-instant"
    api_key: str = ""

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=131072,
            num_output=8192,
            model_name=self.model,
        )

    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        client = GroqClient(api_key=self.api_key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return CompletionResponse(text=response.choices[0].message.content)

    def stream_complete(self, prompt: str, **kwargs: Any) -> CompletionResponseGen:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. Configure the LLM and embedding model
#
# LlamaIndex uses a global Settings object so you set these once and every
# part of the pipeline (indexing, querying) picks them up automatically.
# This is different from LangChain where you pass the LLM into each component.
# ---------------------------------------------------------------------------
Settings.llm = GroqLLM(api_key=os.environ["GROQ_API_KEY"])

Settings.embed_model = FastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")

# How many characters per chunk, and how many characters overlap between chunks.
# Overlap means a chunk shares some text with the previous one — this avoids
# cutting a sentence in half and losing context at the boundary.
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# ---------------------------------------------------------------------------
# 2. Load Documents
#
# SimpleDirectoryReader reads every file in a folder and wraps each one in a
# Document object. A Document holds the raw text plus metadata (filename,
# page number, etc.). It's equivalent to the manual file.read() you did in
# rag_scratch.py, but it handles PDFs, Word docs, Markdown, etc. for free.
# ---------------------------------------------------------------------------
print("Loading documents...")
documents = SimpleDirectoryReader("data").load_data()

print(f"  Loaded {len(documents)} document(s)")
for doc in documents:
    print(f"  - {doc.metadata.get('file_name', 'unknown')} ({len(doc.text)} chars)")

# ---------------------------------------------------------------------------
# 3. Parse into Nodes
#
# A Node is a chunk — a piece of a Document. LlamaIndex calls them Nodes
# rather than chunks to emphasise that they carry metadata and can have
# relationships (e.g. "this Node came before that Node").
#
# SentenceSplitter tries to break at sentence boundaries rather than
# mid-sentence — smarter than a plain character split.
# ---------------------------------------------------------------------------
print("\nParsing into nodes (chunks)...")
parser = SentenceSplitter()
nodes = parser.get_nodes_from_documents(documents)

print(f"  Created {len(nodes)} nodes")
print(f"\n  Example node content:\n  {nodes[0].text[:200]}...")

# ---------------------------------------------------------------------------
# 4. Build the Index
#
# VectorStoreIndex embeds every Node and stores the vectors in memory.
# On creation it calls Settings.embed_model for each node — same as your
# manual embed() loop in rag_scratch.py, just handled automatically.
#
# By default the index is in-memory (lost when the script ends). Later you
# can persist it to disk with index.storage_context.persist().
# ---------------------------------------------------------------------------
print("\nBuilding vector index (this embeds all nodes)...")
index = VectorStoreIndex(nodes)
print("  Index built.")

# ---------------------------------------------------------------------------
# 5. Create a Query Engine and ask questions
#
# The query engine is the RAG chain: given a question it:
#   a) Embeds the question
#   b) Finds the top-k most similar nodes (similarity_top_k)
#   c) Sends those nodes + the question to the LLM
#   d) Returns the answer
#
# This is exactly what you built manually in rag_scratch.py — embed the query,
# cosine similarity search, stuff results into a prompt, call the LLM.
# ---------------------------------------------------------------------------
query_engine = index.as_query_engine(similarity_top_k=3)

questions = [
    "What is the refund policy?",
    "How do I cancel my subscription?",
    "What support do premium plan customers get?",
]

print("\n" + "=" * 60)
print("Querying the index")
print("=" * 60)

for question in questions:
    print(f"\nQ: {question}")
    response = query_engine.query(question)
    print(f"A: {response}")
    print("-" * 40)
