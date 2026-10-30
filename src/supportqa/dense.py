"""A dual encoder trained on InsuranceQA's own question-answer pairs.

Each tower embeds the words (initialized from GloVe, then fine-tuned), mean-pools them and projects
to 256 dimensions. Training uses in-batch negatives plus one BM25 hard negative per question:
the model learns which professional answer goes with which customer question, rather than
relying on word overlap. Runs on CPU in a few minutes.
"""
from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .retrieval import TOKEN

MAX_Q, MAX_A = 40, 200


class Tower(nn.Module):
    def __init__(self, emb: nn.Embedding, dim: int = 256):
        super().__init__()
        self.emb = emb
        self.proj = nn.Sequential(nn.Linear(emb.embedding_dim, dim), nn.Tanh(), nn.Linear(dim, dim))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids > 0).float().unsqueeze(-1)
        pooled = (self.emb(ids) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return F.normalize(self.proj(pooled), dim=-1)


class DualEncoder(nn.Module):
    def __init__(self, vectors: np.ndarray, dim: int = 256):
        super().__init__()
        pad = np.zeros((1, vectors.shape[1]), dtype=np.float32)
        emb = nn.Embedding.from_pretrained(torch.tensor(np.vstack([pad, vectors])), freeze=False, padding_idx=0)
        self.q, self.a = Tower(emb, dim), Tower(emb, dim)


class Tokenizer:
    def __init__(self, wid: dict[str, int]):
        self.wid = wid

    def encode(self, texts: list[str], max_len: int) -> torch.Tensor:
        out = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.wid[w] + 1 for w in re.findall(TOKEN, t.lower()) if w in self.wid][:max_len]
            out[i, :len(ids)] = ids
        return torch.from_numpy(out)


def train_dual_encoder(retriever, questions, hard_negatives: np.ndarray, epochs: int = 8, batch: int = 256,
                       lr: float = 2e-3, temperature: float = 0.05, seed: int = 42, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = Tokenizer(retriever.glove.wid)
    model = DualEncoder(retriever.glove.E)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    pairs = [(qi, retriever.pos[g]) for qi, q in enumerate(questions) for g in q.gold if g in retriever.pos]
    q_ids = tok.encode([q.text for q in questions], MAX_Q)
    a_ids = tok.encode(retriever.texts, MAX_A)
    gold_sets = [{retriever.pos[g] for g in q.gold} for q in questions]

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(pairs))
        total = 0.0
        for s in range(0, len(order), batch):
            b = [pairs[i] for i in order[s:s + batch]]
            qi = torch.tensor([p[0] for p in b])
            pos = [p[1] for p in b]
            neg = []
            for q, _ in b:   # one BM25 hard negative that is not a correct answer
                cands = [c for c in hard_negatives[q][:30] if c not in gold_sets[q]]
                neg.append(int(rng.choice(cands)) if cands else int(rng.integers(len(retriever.texts))))
            qv = model.q(q_ids[qi])
            av = model.a(a_ids[torch.tensor(pos + neg)])
            logits = qv @ av.T / temperature
            # mask in-batch "negatives" that are actually correct for the question
            for r, (q, _) in enumerate(b):
                for c, a in enumerate(pos + neg):
                    if c != r and a in gold_sets[q]:
                        logits[r, c] = -1e4
            loss = F.cross_entropy(logits, torch.arange(len(b)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        log(f"epoch {ep + 1}: loss {total / len(pairs):.4f}")
    model.eval()
    with torch.no_grad():
        A = torch.cat([model.a(a_ids[s:s + 2048]) for s in range(0, len(a_ids), 2048)]).numpy()
    return model, tok, A


def encode_questions(model, tok, texts: list[str]) -> np.ndarray:
    with torch.no_grad():
        return model.q(tok.encode(texts, MAX_Q)).numpy()
