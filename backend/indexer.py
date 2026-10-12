"""
FAISS Index Builder
-------------------
Embeds all documents using sentence-transformers (all-MiniLM-L6-v2)
and builds a FAISS flat L2 index for fast nearest-neighbor retrieval.

Usage:
    python backend/indexer.py
"""

import json
import os
import pickle
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


INDEX_DIR = "models"
CORPUS_PATH = "data/documents/corpus.json"
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 64


def load_corpus(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def embed_documents(docs: list[dict], model: SentenceTransformer) -> np.ndarray:
    """Embed document content in batches."""
    texts = [f"{d['title']}. {d['content']}" for d in docs]
    print(f"\nEmbedding {len(texts)} documents (batch size={BATCH_SIZE})...")

    embeddings = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding"):
        batch = texts[i : i + BATCH_SIZE]
        batch_embeddings = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        embeddings.append(batch_embeddings)

    return np.vstack(embeddings).astype("float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build a FAISS index.
    - Uses IndexFlatIP (inner product / cosine sim) on normalized vectors.
    - For large corpora, swap to IndexIVFFlat for faster search.
    """
    dim = embeddings.shape[1]
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


def save_index(index: faiss.Index, docs: list[dict], output_dir: str):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, os.path.join(output_dir, "docs.index"))
    with open(os.path.join(output_dir, "docs_metadata.pkl"), "wb") as f:
        pickle.dump(docs, f)
    print(f"Index saved to {output_dir}/")


def load_index(index_dir: str):
    """Load a saved FAISS index and metadata."""
    index = faiss.read_index(os.path.join(index_dir, "docs.index"))
    with open(os.path.join(index_dir, "docs_metadata.pkl"), "rb") as f:
        docs = pickle.load(f)
    return index, docs


def search(
    query: str,
    index: faiss.Index,
    docs: list[dict],
    model: SentenceTransformer,
    top_k: int = 5,
) -> list[dict]:
    """
    Retrieve top-k documents for a query.
    Returns list of {doc, score, rank} dicts.
    """
    query_vec = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx == -1:
            continue
        results.append({
            "doc": docs[idx],
            "score": float(score),   # cosine similarity [0, 1]
            "rank": rank + 1,
        })
    return results


def main():
    t0 = time.time()

    # Load corpus
    print(f"Loading corpus from {CORPUS_PATH}...")
    docs = load_corpus(CORPUS_PATH)
    print(f"Loaded {len(docs)} documents")

    # Load embedding model
    print(f"\nLoading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    # Embed
    embeddings = embed_documents(docs, model)

    # Build index
    index = build_faiss_index(embeddings)

    # Save
    save_index(index, docs, INDEX_DIR)

    elapsed = time.time() - t0
    print(f"\nIndexing complete in {elapsed:.1f}s")

    # Quick smoke test
    print("\nSmoke test — query: 'How do I get a refund?'")
    results = search("How do I get a refund?", index, docs, model, top_k=3)
    for r in results:
        print(f"  [{r['rank']}] score={r['score']:.3f}  {r['doc']['title']}  ({r['doc']['category']})")


if __name__ == "__main__":
    main()
