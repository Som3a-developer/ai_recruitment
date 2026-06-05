"""
rag.py
------
RAG pipeline — Pinecone + Gemini embeddings via direct HTTP (embedContent).
Model: models/gemini-embedding-001  |  dim: 3072
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging
import hashlib
import requests
from typing import List, Dict, Any

import config
logger = logging.getLogger(__name__ )


# ── Embed via direct HTTP (embedContent) ─────────────────────────────────────

def _embed_one(text: str, task_type: str) -> List[float]:
    """Embed a single text using embedContent endpoint."""
    model_short = config.EMBEDDING_MODEL.replace("models/", "")
    url = (
        f"https://generativelanguage.googleapis.com/v1/models/"
        f"{model_short}:embedContent?key={config.GEMINI_API_KEY}"
    )
    payload = {
        "model"   : config.EMBEDDING_MODEL,
        "content" : {"parts": [{"text": text[:8000]}]},
        "taskType": task_type,
    }
    r = requests.post(url, json=payload, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Embedding failed {r.status_code}: {r.text[:300]}")
    return r.json()["embedding"]["values"]


def embed_documents(texts: List[str]) -> List[List[float]]:
    """Embed a list of resume texts for indexing."""
    vectors = []
    for i, text in enumerate(texts):
        logger.info("Embedding document %d/%d...", i+1, len(texts))
        vectors.append(_embed_one(text, "RETRIEVAL_DOCUMENT"))
    return vectors


def embed_query(text: str) -> List[float]:
    """Embed a single job description query."""
    return _embed_one(text, "RETRIEVAL_QUERY")


# ── LLM ───────────────────────────────────────────────────────────────────────

def get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=config.LLM_TEMPERATURE,
    )


# ── Pinecone ──────────────────────────────────────────────────────────────────

def get_pinecone_index():
    from pinecone import Pinecone, ServerlessSpec
    import time

    pc   = Pinecone(api_key=config.PINECONE_API_KEY)
    name = config.PINECONE_INDEX_NAME

    existing = [i.name for i in pc.list_indexes()]
    if name not in existing:
        logger.info("Creating Pinecone index '%s' dim=%d...", name, config.PINECONE_DIM)
        pc.create_index(
            name      = name,
            dimension = config.PINECONE_DIM,
            metric    = "cosine",
            spec      = ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)
        logger.info("Pinecone index ready.")

    return pc.Index(name)


def upsert_resumes(resumes: List[Dict[str, Any]]) -> int:
    if not resumes:
        raise ValueError("No resumes provided.")

    texts   = [r["text"] for r in resumes]
    names   = [r["name"] for r in resumes]
    vectors = embed_documents(texts)
    index   = get_pinecone_index()

    index.upsert(vectors=[
        {
            "id"      : hashlib.md5(n.encode()).hexdigest(),
            "values"  : v,
            "metadata": {"name": n, "text": t[:1000]},
        }
        for n, t, v in zip(names, texts, vectors)
    ])
    logger.info("Upserted %d vectors (dim=%d).", len(vectors), config.PINECONE_DIM)
    return len(vectors)


def retrieve_candidates(
    job_description      : str,
    top_k                : int   = config.DEFAULT_TOP_K,
    similarity_threshold : float = config.DEFAULT_SIMILARITY_THRESHOLD,
) -> List[Dict[str, Any]]:

    query_vector = embed_query(job_description)
    index        = get_pinecone_index()
    response     = index.query(
        vector=query_vector, top_k=top_k, include_metadata=True
    )

    candidates = [
        {
            "name"    : m.metadata.get("name", "Unknown"),
            "text"    : m.metadata.get("text", ""),
            "score"   : round(float(m.score), 4),
            "distance": round(1 - float(m.score), 4),
        }
        for m in response.matches
        if float(m.score) >= similarity_threshold
    ]
    candidates.sort(key=lambda x: x["score"], reverse=True)
    logger.info("Retrieved %d candidates.", len(candidates))
    return candidates


def index_has_vectors() -> bool:
    try:
        return get_pinecone_index().describe_index_stats().total_vector_count > 0
    except Exception:
        return False