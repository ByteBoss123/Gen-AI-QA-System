"""First-stage retrieval over the full answer knowledge base, and candidate features for reranking."""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

TOKEN = r"(?u)\b[a-zA-Z][a-zA-Z0-9']+\b"
FEATURES = ["bm25", "bm25_rank", "bm25_rel_top", "tfidf_cos", "lsa_cos", "lsa_rank_in_cands",
            "overlap", "answer_len_log", "question_len", "glove_cos", "glove_align", "dual_cos", "dual_rank"]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.vec = CountVectorizer(token_pattern=TOKEN, stop_words="english", lowercase=True)
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float64)
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log((n - df + 0.5) / (df + 0.5) + 1.0)
        dl = np.asarray(tf.sum(1)).ravel()
        norm = k1 * (1 - b + b * dl / dl.mean())
        tf = tf.tocoo()
        w = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + norm[tf.row])
        self.W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).T.tocsr()   # terms x docs

    def scores(self, queries: list[str]) -> np.ndarray:
        q = self.vec.transform(queries)
        q.data[:] = 1.0
        return np.asarray((q @ self.W).todense())


class GloveEncoder:
    """IDF-weighted GloVe averages plus a soft word-alignment score (each question word's best match in the answer)."""

    def __init__(self, path, idf: dict[str, float]):
        import gzip
        words, vecs = [], []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            next(f)
            for line in f:
                w, rest = line.split(" ", 1)
                if w in idf:
                    words.append(w)
                    vecs.append(np.asarray(rest.split(), dtype=np.float32))
        self.E = normalize(np.vstack(vecs)).astype(np.float32)
        self.wid = {w: i for i, w in enumerate(words)}
        self.idf = np.array([idf[w] for w in words], dtype=np.float32)

    def token_ids(self, text: str) -> np.ndarray:
        return np.array(sorted({self.wid[t] for t in re.findall(TOKEN, text.lower()) if t in self.wid}), dtype=np.int64)

    def embed(self, ids: np.ndarray) -> np.ndarray:
        if len(ids) == 0:
            return np.zeros(self.E.shape[1], dtype=np.float32)
        v = (self.E[ids] * self.idf[ids, None]).sum(0)
        return v / (np.linalg.norm(v) + 1e-9)

    def align(self, q_ids: np.ndarray, cand_ids: list[np.ndarray]) -> np.ndarray:
        if len(q_ids) == 0:
            return np.zeros(len(cand_ids))
        lens = np.array([max(len(c), 1) for c in cand_ids])
        flat = np.concatenate([c if len(c) else np.array([0]) for c in cand_ids])
        sims = self.E[flat] @ self.E[q_ids].T                      # (sum tokens) x q
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        best = np.maximum.reduceat(sims, starts, axis=0)           # per candidate: best match per q word
        w = self.idf[q_ids]
        return (best * w).sum(1) / w.sum()


class Retriever:
    def __init__(self, answers: dict[int, str], lsa_dims: int = 200, seed: int = 42, glove_path=None):
        self.ids = np.array(sorted(answers))
        self.texts = [answers[i] for i in self.ids]
        self.pos = {a: i for i, a in enumerate(self.ids)}
        self.bm25 = BM25(self.texts)
        self.tfidf = TfidfVectorizer(token_pattern=TOKEN, stop_words="english", ngram_range=(1, 2),
                                     min_df=2, sublinear_tf=True)
        self.A_tfidf = self.tfidf.fit_transform(self.texts)
        self.svd = TruncatedSVD(lsa_dims, random_state=seed).fit(self.A_tfidf)
        self.A_lsa = normalize(self.svd.transform(self.A_tfidf))
        self.alen = np.log1p(np.array([len(t.split()) for t in self.texts]))
        self.atoks = [set(re.findall(TOKEN, t.lower())) for t in self.texts]
        vocab_idf = dict(zip(self.tfidf.get_feature_names_out(), self.tfidf.idf_))
        unigram_idf = {w: v for w, v in vocab_idf.items() if " " not in w}
        self.glove = GloveEncoder(glove_path, unigram_idf) if glove_path else None
        if self.glove:
            self.a_ids = [self.glove.token_ids(t) for t in self.texts]
            self.A_glove = np.vstack([self.glove.embed(i) for i in self.a_ids])

    def candidates(self, questions: list[str], k: int = 100, batch: int = 512,
                   q_dense: np.ndarray | None = None, a_dense: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Top-k answers per question, returned sorted by BM25 score with their BM25 scores.

        With dual-encoder vectors, candidates come from reciprocal-rank fusion of BM25 and the dual encoder
        (validation recall@100: 68.4% BM25 alone, 74.7% fused). Fusing plain GloVe averages instead lowered
        recall to 65.2%, so GloVe is used only as a reranking feature."""
        idx, sc = [], []
        for s in range(0, len(questions), batch):
            qs = questions[s:s + batch]
            S = self.bm25.scores(qs)
            if q_dense is not None:
                D = q_dense[s:s + batch] @ a_dense.T
                rb = np.argsort(np.argsort(-S, axis=1, kind="stable"), axis=1, kind="stable")
                rd = np.argsort(np.argsort(-D, axis=1, kind="stable"), axis=1, kind="stable")
                fused = 1.0 / (60 + rb) + 1.0 / (60 + rd)
            else:
                fused = S
            top = np.argpartition(-fused, k, axis=1)[:, :k]
            ts = np.take_along_axis(S, top, 1)
            order = np.argsort(-ts, axis=1, kind="stable")
            idx.append(np.take_along_axis(top, order, 1))
            sc.append(np.take_along_axis(ts, order, 1))
        return np.vstack(idx), np.vstack(sc)

    def features(self, question: str, cand_pos: np.ndarray, bm25: np.ndarray,
                 q_vec: np.ndarray | None = None, a_dense: np.ndarray | None = None) -> np.ndarray:
        qt = self.tfidf.transform([question])
        tf_cos = (self.A_tfidf[cand_pos] @ qt.T).toarray().ravel()
        ql = normalize(self.svd.transform(qt))[0]
        lsa = self.A_lsa[cand_pos] @ ql
        qtok = set(re.findall(TOKEN, question.lower()))
        overlap = np.array([len(qtok & self.atoks[p]) / max(len(qtok), 1) for p in cand_pos])
        top = bm25.max() if bm25.max() > 0 else 1.0
        lsa_rank = np.argsort(np.argsort(-lsa, kind="stable"), kind="stable")
        if self.glove:
            qi = self.glove.token_ids(question)
            gcos = self.A_glove[cand_pos] @ self.glove.embed(qi)
            galign = self.glove.align(qi, [self.a_ids[p] for p in cand_pos])
        else:
            gcos = galign = np.zeros(len(cand_pos))
        dual = a_dense[cand_pos] @ q_vec if q_vec is not None else np.zeros(len(cand_pos))
        dual_rank = np.argsort(np.argsort(-dual, kind="stable"), kind="stable")
        return np.column_stack([bm25, np.arange(len(cand_pos)), bm25 / top, tf_cos, lsa, lsa_rank,
                                overlap, self.alen[cand_pos], np.full(len(cand_pos), len(qtok)),
                                gcos, galign, dual, dual_rank])
