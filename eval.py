"""
RAG Evaluation: Chunking Strategy Comparison
---------------------------------------------
Compares three RAG configurations on identical data and questions.
Implements evaluation metrics from scratch using only Groq + fastembed,
avoiding the ragas/langchain version conflict entirely.

Configurations compared:
  A) LlamaIndex — large chunks  (SentenceSplitter, 512 tokens → ~3 nodes)
  B) LlamaIndex — small chunks  (structure-aware split by blank line → ~13 nodes)
  C) LangChain manual           (paragraph split + ChromaDB)

Metrics (all 0.0–1.0, higher is better):
  faithfulness      — Does the answer only use facts from the retrieved context?
                      Measured by: LLM judge (Groq) reads context + answer and scores it.
  answer_relevancy  — Is the answer on-topic for the question?
                      Measured by: cosine similarity between question embedding and answer embedding.
  context_precision — Are the retrieved chunks relevant to the question?
                      Measured by: LLM judge scores each retrieved chunk for relevance.
  context_recall    — Did the retrieved chunks contain everything needed to answer?
                      Measured by: cosine similarity between retrieved context and ground truth.
"""

import os
from typing import Any

import chromadb
import numpy as np
from dotenv import load_dotenv
from fastembed import TextEmbedding
from groq import Groq as GroqClient
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.llms import (
    CompletionResponse,
    CompletionResponseGen,
    CustomLLM,
    LLMMetadata,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.embeddings.fastembed import FastEmbedEmbedding

load_dotenv()


# ---------------------------------------------------------------------------
# Groq LLM wrapper for LlamaIndex (same as rag.py)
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
# Config
# ---------------------------------------------------------------------------
TEST_QUESTIONS = [
    "What is the refund policy?",
    "How do I cancel my subscription?",
    "What support do premium plan customers get?",
    "How do I reset my password?",
    "What happens to my data if I am inactive for a long time?",
    "Which integrations are supported?",
    "What are the available pricing plans?",
    "How do I export my data?",
    "What security certifications does the company have?",
    "How do I invite team members?",
]

GROUND_TRUTHS = [
    "Customers can request a full refund within 30 days of purchase. After 30 days, only store credit is available. Refunds are processed within 5-7 business days.",
    "To cancel, go to Account Settings > Billing > Cancel Subscription. Access continues until end of billing period. No cancellation fees. Within the first 7 days, a full refund is available.",
    "Premium plan customers receive 24/7 phone support with a guaranteed 1-hour response time.",
    "Click Forgot Password on the login page. A reset link is sent to your email and expires after 24 hours. After 3 failed attempts, the account is locked for 15 minutes.",
    "After 60 days of inactivity, accounts move to read-only mode. Data is retained for 12 months, then permanently deleted. Warning emails are sent 30, 7, and 1 day before deletion.",
    "Native integrations include Slack, Microsoft Teams, Salesforce, HubSpot, Zapier, and GitHub. Available on Professional plans and above.",
    "Plans are Basic ($9/month), Professional ($29/month), Business ($59/month), and Enterprise ($99/month). Annual billing gives 20% discount. 14-day free trial available.",
    "Export from Account Settings > Data > Export. Available in CSV and JSON. Takes up to 30 minutes for standard accounts, 4 hours for Enterprise. Files available for 48 hours.",
    "The company is SOC 2 Type II certified and GDPR compliant. Data is encrypted at rest (AES-256) and in transit (TLS 1.3).",
    "Admins can invite team members from Settings > Team > Invite Members. Available roles are Owner, Admin, Editor, and Viewer.",
]

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DATA_PATH = "data/docs.txt"
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

groq_client = GroqClient(api_key=GROQ_API_KEY)
embedder = TextEmbedding(EMBED_MODEL_NAME)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Cosine similarity measures how similar two vectors are, regardless of length.
    Returns 1.0 if identical direction, 0.0 if perpendicular, -1.0 if opposite.
    We use it to compare embeddings — similar text = similar vectors = high score.
    """
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def embed(text: str) -> list[float]:
    return list(embedder.embed([text]))[0].tolist()


def llm_judge(prompt: str) -> float:
    """
    Ask the LLM to score something on a scale of 0–10, then normalise to 0.0–1.0.
    This is LLM-as-judge — the same idea behind RAGAS faithfulness/precision metrics.
    We ask for a number only to make parsing reliable.
    """
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    text = response.choices[0].message.content.strip()
    # Extract first number from response
    for token in text.split():
        token = token.strip(".,/")
        try:
            score = float(token)
            if 0 <= score <= 10:
                return score / 10.0
        except ValueError:
            continue
    return 0.5  # fallback if parsing fails


# ---------------------------------------------------------------------------
# The four metrics — implemented from scratch
# ---------------------------------------------------------------------------


def score_faithfulness(answer: str, contexts: list[str]) -> float:
    """
    Faithfulness: does the answer only contain facts from the retrieved context?
    High score = grounded in context, no hallucination.
    Low score  = LLM added facts not in the context.

    How it works: we give the LLM the context and the answer and ask it to judge
    whether every claim in the answer can be found in the context.
    This is exactly what RAGAS does internally.
    """
    context_block = "\n\n".join(contexts)
    prompt = f"""You are evaluating a RAG system. Given the context and an answer, score how faithful the answer is to the context.

Faithful means: every statement in the answer is supported by the context. The answer does not add facts not mentioned in the context.

Context:
{context_block}

Answer:
{answer}

Score from 0 to 10, where:
10 = every claim in the answer is directly supported by the context
5  = some claims are supported, some are not
0  = answer contradicts or ignores the context entirely

Reply with a single number only."""
    return llm_judge(prompt)


def score_answer_relevancy(question: str, answer: str) -> float:
    """
    Answer relevancy: is the answer actually relevant to the question?
    High score = answer directly addresses the question.
    Low score  = answer is vague, off-topic, or refuses to answer.

    How it works: we embed both the question and the answer and compute cosine
    similarity. If the answer is on-topic, its embedding will be close to the
    question's embedding in vector space.

    This is a simpler version of what RAGAS does — RAGAS generates multiple
    synthetic questions from the answer and checks if they match the original.
    """
    q_emb = embed(question)
    a_emb = embed(answer)
    # Cosine similarity ranges from -1 to 1; we clamp to 0–1
    return max(0.0, cosine_similarity(q_emb, a_emb))


def score_context_precision(question: str, contexts: list[str]) -> float:
    """
    Context precision: are the retrieved chunks actually useful for answering the question?
    High score = every retrieved chunk is relevant to the question.
    Low score  = retrieved chunks are full of unrelated noise.

    How it works: we score each retrieved chunk individually for relevance to the
    question, then average the scores. A large chunk containing many topics will
    score lower because most of its content is irrelevant to any given question.
    This directly shows the cost of large, noisy chunks.
    """
    chunk_scores = []
    for chunk in contexts:
        prompt = f"""Score how relevant this text chunk is for answering the question.

Question: {question}

Chunk:
{chunk[:500]}

Score from 0 to 10, where:
10 = chunk directly contains the answer to the question
5  = chunk is related but only partially useful
0  = chunk is completely unrelated to the question

Reply with a single number only."""
        chunk_scores.append(llm_judge(prompt))
    return sum(chunk_scores) / len(chunk_scores) if chunk_scores else 0.0


def score_context_recall(contexts: list[str], ground_truth: str) -> float:
    """
    Context recall: did the retrieved chunks contain all the information needed to answer fully?
    High score = everything in the ground truth answer is present in the retrieved context.
    Low score  = key information was not retrieved.

    How it works: we embed the combined retrieved context and the ground truth answer,
    then measure their similarity. If the context covers the same facts as the ground
    truth, their embeddings will be close.
    """
    combined_context = " ".join(contexts)
    ctx_emb = embed(combined_context)
    gt_emb = embed(ground_truth)
    return max(0.0, cosine_similarity(ctx_emb, gt_emb))


def evaluate_pipeline(questions, answers, contexts, ground_truths, label):
    """Run all four metrics on a full set of Q&A results and return average scores."""
    print(f"  Evaluating: {label}...")
    scores = {
        "faithfulness": [],
        "answer_relevancy": [],
        "context_precision": [],
        "context_recall": [],
    }

    for i, (q, a, ctx, gt) in enumerate(
        zip(questions, answers, contexts, ground_truths)
    ):
        scores["faithfulness"].append(score_faithfulness(a, ctx))
        scores["answer_relevancy"].append(score_answer_relevancy(q, a))
        scores["context_precision"].append(score_context_precision(q, ctx))
        scores["context_recall"].append(score_context_recall(ctx, gt))
        print(f"    [{i + 1}/{len(questions)}] done")

    return {metric: sum(vals) / len(vals) for metric, vals in scores.items()}


# ---------------------------------------------------------------------------
# Pipeline A: LlamaIndex large chunks (SentenceSplitter, ~3 nodes)
# ---------------------------------------------------------------------------
def build_large_chunk_pipeline():
    Settings.llm = GroqLLM(api_key=GROQ_API_KEY)
    Settings.embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL_NAME)
    Settings.chunk_size = 512
    Settings.chunk_overlap = 50
    documents = SimpleDirectoryReader("data").load_data()
    nodes = SentenceSplitter().get_nodes_from_documents(documents)
    print(f"  Large chunks: {len(nodes)} nodes")
    return VectorStoreIndex(nodes).as_query_engine(similarity_top_k=3)


# ---------------------------------------------------------------------------
# Pipeline B: LlamaIndex small chunks (structure-aware, ~13 nodes)
# ---------------------------------------------------------------------------
def build_small_chunk_pipeline():
    Settings.llm = GroqLLM(api_key=GROQ_API_KEY)
    Settings.embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL_NAME)
    with open(DATA_PATH) as f:
        text = f.read()
    sections = [s.strip() for s in text.split("\n\n") if s.strip()]
    nodes = [TextNode(text=s) for s in sections]
    print(f"  Small chunks: {len(nodes)} nodes")
    return VectorStoreIndex(nodes).as_query_engine(similarity_top_k=3)


def run_llamaindex(query_engine, questions):
    answers, contexts = [], []
    for q in questions:
        response = query_engine.query(q)
        answers.append(str(response))
        contexts.append([node.node.text for node in response.source_nodes])
    return answers, contexts


# ---------------------------------------------------------------------------
# Pipeline C: LangChain manual (paragraph split + ChromaDB)
# ---------------------------------------------------------------------------
def build_langchain_pipeline():
    with open(DATA_PATH) as f:
        text = f.read()
    raw_chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    print(f"  LangChain manual: {len(raw_chunks)} chunks")
    client = chromadb.Client()
    collection = client.create_collection("eval_docs")
    embs = list(embedder.embed(raw_chunks))
    collection.add(
        documents=raw_chunks,
        embeddings=[e.tolist() for e in embs],
        ids=[f"chunk_{i}" for i in range(len(raw_chunks))],
    )
    return collection


def run_langchain(collection, questions):
    answers, contexts = [], []
    for q in questions:
        q_emb = embed(q)
        results = collection.query(query_embeddings=[q_emb], n_results=3)
        retrieved = results["documents"][0]
        context_block = "\n\n".join(retrieved)
        prompt = f"""You are a helpful customer support assistant.
Use only the context below to answer the question.

Context:
{context_block}

Question: {q}
Answer:"""
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
        )
        answers.append(response.choices[0].message.content.strip())
        contexts.append(retrieved)
    return answers, contexts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    print("=" * 75)
    print("RAG Chunking Strategy Comparison")
    print(f"Document: {DATA_PATH}  |  Questions: {len(TEST_QUESTIONS)}")
    print("=" * 75)

    print("\nBuilding pipelines...")
    large_engine = build_large_chunk_pipeline()
    small_engine = build_small_chunk_pipeline()
    lc_collection = build_langchain_pipeline()

    print("\nRunning queries...")
    print("  Querying: LlamaIndex large chunks...")
    large_answers, large_contexts = run_llamaindex(large_engine, TEST_QUESTIONS)

    print("  Querying: LlamaIndex small chunks...")
    small_answers, small_contexts = run_llamaindex(small_engine, TEST_QUESTIONS)

    print("  Querying: LangChain manual...")
    lc_answers, lc_contexts = run_langchain(lc_collection, TEST_QUESTIONS)

    print("\nEvaluating (10 questions × 3 pipelines × 4 metrics)...")
    large_scores = evaluate_pipeline(
        TEST_QUESTIONS,
        large_answers,
        large_contexts,
        GROUND_TRUTHS,
        "LlamaIndex large (~3 chunks)",
    )
    small_scores = evaluate_pipeline(
        TEST_QUESTIONS,
        small_answers,
        small_contexts,
        GROUND_TRUTHS,
        "LlamaIndex small (~13 chunks)",
    )
    lc_scores = evaluate_pipeline(
        TEST_QUESTIONS, lc_answers, lc_contexts, GROUND_TRUTHS, "LangChain manual"
    )

    # --- Results table ---
    print("\n" + "=" * 75)
    print("RESULTS")
    print("=" * 75)
    print(
        f"{'Metric':<22} {'LI Large (~3)':>14} {'LI Small (~13)':>15} {'LangChain':>12}"
    )
    print("-" * 75)

    for metric in metrics:
        a = large_scores[metric]
        b = small_scores[metric]
        c = lc_scores[metric]
        print(f"{metric:<22} {a:>14.3f} {b:>15.3f} {c:>12.3f}")

    print("-" * 75)
    avg_a = sum(large_scores[m] for m in metrics) / len(metrics)
    avg_b = sum(small_scores[m] for m in metrics) / len(metrics)
    avg_c = sum(lc_scores[m] for m in metrics) / len(metrics)
    print(f"{'AVERAGE':<22} {avg_a:>14.3f} {avg_b:>15.3f} {avg_c:>12.3f}")
    print("=" * 75)

    scores = {"LI Large (~3)": avg_a, "LI Small (~13)": avg_b, "LangChain": avg_c}
    winner = max(scores, key=scores.get)
    print(f"\nHighest average score: {winner}")

    print("""
What to look for:
  context_precision — Large chunks should score LOWER (each chunk has lots of noise)
  context_recall    — Large chunks may score HIGHER (more text = more info covered)
  faithfulness      — Should be similar across all three (same LLM, same model)
  answer_relevancy  — Driven by how focused the retrieved context is

The key tension:
  Small chunks → precise retrieval, but risk missing surrounding context
  Large chunks → broad coverage, but noisy retrieval
  LI Small vs LangChain → same chunking strategy, different framework — any
  difference here shows the pure framework effect
""")


if __name__ == "__main__":
    main()
