# Generative AI QA System
### FLAN-T5 · BERT · FAISS · FastAPI · React

A support-desk QA prototype: agents ask questions in plain language over 712 generated support documents, get a
generated answer with a confidence score, and low-confidence answers are routed to a human review queue.

> **Evaluation status.** The corpus is synthetic (`corpus_builder.py`) and there is no labeled question set, so
> this repo makes no accuracy claim. Earlier versions stated "84% accuracy", "-18% wrong responses" and "30% less
> follow-up time"; none was measured (the API returned a hard-coded 0.84), and they have been removed.

---

## Architecture

```
User query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  FastAPI Server  (backend/server.py)                │
│                                                     │
│  1. FAISS Retrieval  ←── sentence-transformers      │
│     top-k semantically similar documents            │
│                                                     │
│  2. Answer Generation                               │
│     FLAN-T5-base (seq2seq QA)                       │
│     Falls back to extractive if model unavailable   │
│                                                     │
│  3. Confidence Scoring                              │
│     • Retrieval score  (cosine similarity, FAISS)   │
│     • Entailment score (NLI cross-encoder, BERT)    │
│     • Weighted blend → [0.0 – 1.0]                  │
│                                                     │
│  4. Confidence Routing                              │
│     ≥ 0.75 → High   (serve directly)               │
│  0.50-0.74 → Medium (serve with warning)            │
│     < 0.50 → Low    (→ review queue)                │
└─────────────────────────────────────────────────────┘
    │
    ▼
React Frontend  (chat UI + review queue + stats)
```

---

## Project Structure

```
qa_system/
├── backend/
│   ├── __init__.py
│   ├── corpus_builder.py    # generates 700+ synthetic documents
│   ├── indexer.py           # embeds docs + builds FAISS index
│   ├── generator.py         # FLAN-T5 answer generation
│   ├── confidence_scorer.py # BERT NLI + retrieval confidence
│   └── server.py            # FastAPI REST server
├── frontend/
│   ├── src/
│   │   ├── App.jsx          # main React UI
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── data/
│   └── documents/
│       └── corpus.json      # generated document corpus
├── models/
│   ├── docs.index           # FAISS index (generated)
│   └── docs_metadata.pkl    # document metadata (generated)
└── requirements.txt
```

---

## Setup & Run

### 1. Install Python dependencies

```bash
cd qa_system
pip install -r requirements.txt
```

### 2. Generate the document corpus

```bash
python backend/corpus_builder.py
# → data/documents/corpus.json  (712 documents)
```

### 3. Build the FAISS index

```bash
python backend/indexer.py
# → models/docs.index
# → models/docs_metadata.pkl
# Takes ~30s on CPU
```

### 4. Start the API server

```bash
uvicorn backend.server:app --host 0.0.0.0 --port 8000 --reload
# API docs at http://localhost:8000/docs
```

### 5. Start the React frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:3000
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/query` | Main QA endpoint |
| GET | `/api/stats` | System statistics |
| GET | `/api/review-queue` | Low-confidence items |
| GET | `/api/documents` | List corpus documents |
| POST | `/api/index/build` | Rebuild FAISS index |
| GET | `/health` | Liveness check |

### Query request body

```json
{
  "query": "What is the refund policy?",
  "top_k": 5,
  "use_nli": false,
  "use_flan": false
}
```

Set `use_flan: true` to enable FLAN-T5 generation (requires ~500MB model download).  
Set `use_nli: true` to enable BERT NLI confidence scoring (slower, more accurate).

### Query response

```json
{
  "query": "What is the refund policy?",
  "answer": "Refunds are processed within 5-7 business days...",
  "confidence": 0.847,
  "confidence_level": "high",
  "needs_review": false,
  "sources": [...],
  "retrieval_score": 0.91,
  "entailment_score": 0.78,
  "explanation": "Strong source match...",
  "generation_model": "google/flan-t5-base",
  "latency_ms": 234,
  "timestamp": "2024-11-15T14:32:00Z"
}
```

---

## Confidence Scoring

The system computes confidence using two complementary signals:

| Signal | Model | Weight |
|--------|-------|--------|
| Retrieval score | FAISS cosine similarity | 55% |
| Entailment score | BERT NLI cross-encoder | 45% |

**Routing thresholds:**
- `≥ 0.75` → **High** — serve directly to agent
- `0.50–0.74` → **Medium** — serve with visual warning
- `< 0.50` → **Low** — auto-route to review queue


---

## Switching to FLAN-T5 Generation

By default the server uses fast extractive retrieval (no model download needed).  
To enable full FLAN-T5 generation, send `"use_flan": true` in your request — the model (~250MB) downloads automatically on first use.

To enable it globally, set `USE_FLAN=true` in your environment.

---

## Environment Variables

```bash
USE_FLAN=false         # enable FLAN-T5 generation globally
USE_NLI=false          # enable NLI confidence scoring globally
PORT=8000              # API server port
CORPUS_PATH=data/documents/corpus.json
INDEX_DIR=models
```
