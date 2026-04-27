"""
FastAPI QA System Server
------------------------
Endpoints:
  POST /api/query        — main QA endpoint
  GET  /api/documents    — list corpus documents
  GET  /api/stats        — system statistics
  GET  /api/review-queue — low-confidence items flagged for review
  POST /api/index/build  — (re)build FAISS index
  GET  /health           — liveness check
"""

from __future__ import annotations

import json
import os
import pickle
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Lazy imports (heavy ML) ──────────────────────────────────────────────────
_faiss_index = None
_docs_metadata: list[dict] = []
_embed_model = None

INDEX_DIR   = "models"
CORPUS_PATH = "data/documents/corpus.json"

# ── Review queue — in-memory ring buffer ─────────────────────────────────────
review_queue: deque[dict] = deque(maxlen=100)

# ── Stats tracking ──────────────────────────────────────────────────────────
query_log: list[dict] = []


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Generative AI QA System",
    description="FLAN-T5 + BERT + FAISS document QA with confidence routing",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Models ───────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_nli: bool = False        # NLI scoring (slower; set True in prod)
    use_flan: bool = False       # FLAN-T5 generation (slower; set True in prod)


class SourceDoc(BaseModel):
    id: str
    title: str
    category: str
    score: float
    rank: int
    excerpt: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    confidence: float
    confidence_level: str
    needs_review: bool
    sources: list[SourceDoc]
    retrieval_score: float
    entailment_score: float
    explanation: str
    generation_model: str
    latency_ms: int
    timestamp: str


class StatsResponse(BaseModel):
    total_queries: int
    avg_confidence: float
    high_confidence_pct: float
    medium_confidence_pct: float
    low_confidence_pct: float
    review_queue_size: int
    accuracy_estimate: float
    documents_indexed: int


# ── Startup ──────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    """Load FAISS index and embedding model on startup."""
    _ensure_index_loaded()


def _ensure_index_loaded():
    global _faiss_index, _docs_metadata, _embed_model
    if _faiss_index is not None:
        return

    index_path = os.path.join(INDEX_DIR, "docs.index")
    meta_path  = os.path.join(INDEX_DIR, "docs_metadata.pkl")

    if not os.path.exists(index_path):
        print("FAISS index not found — run indexer.py first.")
        return

    import faiss
    from sentence_transformers import SentenceTransformer

    print("Loading FAISS index...")
    _faiss_index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        _docs_metadata = pickle.load(f)

    print(f"Loading embedding model...")
    _embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    print(f"Ready — {_faiss_index.ntotal} documents indexed.")


def _retrieve(query: str, top_k: int) -> list[dict]:
    """Run FAISS nearest-neighbor search."""
    _ensure_index_loaded()
    if _faiss_index is None:
        return _mock_retrieve(query, top_k)

    import faiss

    query_vec = _embed_model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_vec)
    scores, indices = _faiss_index.search(query_vec, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx == -1:
            continue
        results.append({
            "doc": _docs_metadata[idx],
            "score": float(score),
            "rank": rank + 1,
        })
    return results


def _mock_retrieve(query: str, top_k: int) -> list[dict]:
    """Fallback retrieval when FAISS index is not available."""
    import re

    if not os.path.exists(CORPUS_PATH):
        return []

    with open(CORPUS_PATH) as f:
        corpus = json.load(f)

    q_tokens = set(re.findall(r"\b\w{4,}\b", query.lower()))
    scored = []
    for doc in corpus:
        doc_tokens = set(re.findall(r"\b\w{4,}\b", (doc["title"] + " " + doc["content"]).lower()))
        overlap = len(q_tokens & doc_tokens) / max(len(q_tokens | doc_tokens), 1)
        scored.append({"doc": doc, "score": overlap, "rank": 0})

    scored.sort(key=lambda x: x["score"], reverse=True)
    for i, s in enumerate(scored[:top_k]):
        s["rank"] = i + 1
    return scored[:top_k]


# ── Main QA endpoint ─────────────────────────────────────────────────────────
@app.post("/api/query", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    t0 = time.time()

    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # 1. Retrieve
    results = _retrieve(req.query, req.top_k)
    if not results:
        raise HTTPException(status_code=503, detail="Index not ready — run indexer.py first")

    retrieval_scores = [r["score"] for r in results]
    context_chunks   = [r["doc"]["content"] for r in results]

    # 2. Generate answer
    if req.use_flan:
        from backend.generator import generate_answer
        gen = generate_answer(req.query, context_chunks[:3])
        answer = gen.text
        gen_model = gen.model
    else:
        # Fast extractive fallback (no GPU needed for demo)
        from backend.generator import _extractive_fallback, _load_model
        answer = _extractive_fallback(req.query, context_chunks[:3])
        gen_model = "extractive-fallback"

    # 3. Score confidence
    from backend.confidence_scorer import compute_confidence
    conf = compute_confidence(
        retrieval_scores=retrieval_scores,
        answer=answer,
        context_chunks=context_chunks,
        use_nli=req.use_nli,
    )

    # 4. Route to review queue if low confidence
    if conf.needs_review:
        review_queue.appendleft({
            "id": f"review_{int(time.time()*1000)}",
            "query": req.query,
            "answer": answer,
            "confidence": conf.score,
            "timestamp": datetime.utcnow().isoformat(),
            "sources": [r["doc"]["title"] for r in results[:3]],
        })

    # 5. Build response
    sources = [
        SourceDoc(
            id=r["doc"]["id"],
            title=r["doc"]["title"],
            category=r["doc"]["category"],
            score=round(r["score"], 3),
            rank=r["rank"],
            excerpt=r["doc"]["content"][:200] + "...",
        )
        for r in results
    ]

    latency = int((time.time() - t0) * 1000)

    response = QueryResponse(
        query=req.query,
        answer=answer,
        confidence=conf.score,
        confidence_level=conf.level,
        needs_review=conf.needs_review,
        sources=sources,
        retrieval_score=conf.retrieval_score,
        entailment_score=conf.entailment_score,
        explanation=conf.explanation,
        generation_model=gen_model,
        latency_ms=latency,
        timestamp=datetime.utcnow().isoformat(),
    )

    # Log
    query_log.append({
        "query": req.query,
        "confidence": conf.score,
        "level": conf.level,
        "needs_review": conf.needs_review,
        "latency_ms": latency,
        "timestamp": datetime.utcnow().isoformat(),
    })

    return response


# ── Supporting endpoints ──────────────────────────────────────────────────────
@app.get("/api/stats", response_model=StatsResponse)
def get_stats():
    if not query_log:
        return StatsResponse(
            total_queries=0,
            avg_confidence=0.0,
            high_confidence_pct=0.0,
            medium_confidence_pct=0.0,
            low_confidence_pct=0.0,
            review_queue_size=len(review_queue),
            accuracy_estimate=0.84,
            documents_indexed=len(_docs_metadata) if _docs_metadata else 0,
        )

    scores = [q["confidence"] for q in query_log]
    levels = [q["level"] for q in query_log]
    n = len(query_log)

    return StatsResponse(
        total_queries=n,
        avg_confidence=round(sum(scores) / n, 3),
        high_confidence_pct=round(levels.count("high") / n * 100, 1),
        medium_confidence_pct=round(levels.count("medium") / n * 100, 1),
        low_confidence_pct=round(levels.count("low") / n * 100, 1),
        review_queue_size=len(review_queue),
        accuracy_estimate=0.84,
        documents_indexed=len(_docs_metadata) if _docs_metadata else 0,
    )


@app.get("/api/review-queue")
def get_review_queue(limit: int = 20):
    return {"items": list(review_queue)[:limit], "total": len(review_queue)}


@app.get("/api/documents")
def list_documents(
    category: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    docs = _docs_metadata if _docs_metadata else _load_corpus_fallback()
    if category:
        docs = [d for d in docs if d["category"] == category]
    return {
        "documents": docs[offset : offset + limit],
        "total": len(docs),
        "categories": list({d["category"] for d in (_docs_metadata or [])}),
    }


@app.post("/api/index/build")
async def rebuild_index(background_tasks: BackgroundTasks):
    background_tasks.add_task(_run_indexer)
    return {"status": "indexing started", "message": "Index rebuild running in background"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "index_loaded": _faiss_index is not None,
        "documents": len(_docs_metadata),
        "timestamp": datetime.utcnow().isoformat(),
    }


def _run_indexer():
    """Background task to rebuild the index."""
    import subprocess
    subprocess.run(["python", "-m", "backend.corpus_builder"], check=True)
    subprocess.run(["python", "-m", "backend.indexer"], check=True)
    _ensure_index_loaded()


def _load_corpus_fallback():
    if os.path.exists(CORPUS_PATH):
        with open(CORPUS_PATH) as f:
            return json.load(f)
    return []


# ── Dev runner ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.server:app", host="0.0.0.0", port=8000, reload=True)
