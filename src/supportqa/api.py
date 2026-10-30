"""FastAPI agent-assist service.

POST /suggest {"question": "..."} returns the top 5 professional answers, the calibrated probability
that the first one is correct, and a route: "auto_answer" above the validation-chosen threshold,
otherwise "agent_review" (the agent picks from the suggestions or writes a reply).
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .dense import DualEncoder, Tokenizer, encode_questions
from .pipeline import confidence_features

RESULTS = Path(os.environ.get("SUPPORTQA_RESULTS", Path(__file__).resolve().parents[2] / "results"))
app = FastAPI(title="SupportQA")
_s: dict = {}


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def _load():
    if not _s:
        if not (RESULTS / "model.joblib").exists():
            raise HTTPException(503, "model not trained: run python -m supportqa.pipeline")
        b = joblib.load(RESULTS / "model.joblib")
        enc = DualEncoder(b["retriever"].glove.E)
        enc.load_state_dict(torch.load(RESULTS / "dual_encoder.pt"))
        enc.eval()
        _s.update(b, encoder=enc, tok=Tokenizer(b["tokenizer_vocab"]))
    return _s


def suggest(question: str, k: int = 5) -> dict:
    s = _load()
    r, A = s["retriever"], s["answer_vectors"]
    qv = encode_questions(s["encoder"], s["tok"], [question])
    pos, bm = r.candidates([question], q_dense=qv, a_dense=A)
    feats = r.features(question, pos[0], bm[0], qv[0], A)
    scores = s["ranker"].predict(feats)
    order = np.argsort(-scores)[:k]
    conf = float(s["calibrator"].predict_proba(confidence_features([scores]))[0, 1])
    return {"route": "auto_answer" if conf >= s["threshold"] else "agent_review",
            "confidence_top_answer_correct": round(conf, 4),
            "suggestions": [{"answer_id": int(r.ids[pos[0][i]]), "text": s["answers"][int(r.ids[pos[0][i]])]}
                            for i in order]}


@app.get("/health")
def health():
    return {"status": "ok", "model_present": (RESULTS / "model.joblib").exists()}


@app.post("/suggest")
def suggest_endpoint(q: Question):
    return suggest(q.question)
