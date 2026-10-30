"""Train and evaluate the answer-selection system, then pick a confidence threshold for routing.

1. Candidates: the top 100 of all 27,413 professional answers by reciprocal-rank fusion of BM25 and a
   dual encoder trained on the training questions (see dense.py).
2. A LightGBM LambdaRank model reranks those 100 using lexical, GloVe and dual-encoder features
   (trained on train questions, early-stopped on validation). Dual-encoder scores for training
   questions are cross-fitted: each half is scored by a model trained on the other half, so the
   reranker never sees a dual-encoder score the encoder was trained to produce.
3. A logistic calibrator turns the top answer's score and its margin over the runner-up into
   P(top answer is correct), fit on validation.
4. A routing threshold is chosen on validation so auto-sent answers are at least 80% correct;
   everything below it goes to a human agent. The test set is scored once.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import load_answers, load_questions
from .dense import encode_questions, train_dual_encoder
from .retrieval import FEATURES, Retriever

ROOT = Path(__file__).resolve().parents[2]
K = 100
TARGET_PRECISION = 0.80
SEED = 42


def build(questions, retriever: Retriever, q_dense: np.ndarray, a_dense: np.ndarray, k: int = K):
    pos, bm = retriever.candidates([q.text for q in questions], k, q_dense=q_dense, a_dense=a_dense)
    X, y, groups = [], [], []
    for q, p, b, qv in zip(questions, pos, bm, q_dense):
        X.append(retriever.features(q.text, p, b, qv, a_dense))
        gold = {retriever.pos[g] for g in q.gold if g in retriever.pos}
        y.append(np.array([int(c in gold) for c in p]))
        groups.append(len(p))
    return np.vstack(X), np.concatenate(y), np.array(groups), pos


def pool_features(q, retriever: Retriever, q_vec, a_dense):
    """Features over the benchmark's fixed 500-answer pool (for comparison with published setups)."""
    pool = np.array([retriever.pos[a] for a in q.pool if a in retriever.pos])
    s = retriever.bm25.scores([q.text])[0][pool]
    order = np.argsort(-s, kind="stable")
    pool, s = pool[order], s[order]
    gold = {retriever.pos[g] for g in q.gold}
    return retriever.features(q.text, pool, s, q_vec, a_dense), np.array([int(c in gold) for c in pool])


def ranking_metrics(scores_by_q: list[np.ndarray], labels_by_q: list[np.ndarray], n_gold_total: list[int]) -> dict:
    p1, r5, mrr, found = [], [], [], []
    for s, y, ng in zip(scores_by_q, labels_by_q, n_gold_total):
        order = np.argsort(-s, kind="stable")
        ranked = y[order]
        p1.append(ranked[0])
        r5.append(float(ranked[:5].any()))
        hit = np.flatnonzero(ranked)
        mrr.append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
        found.append(float(y.any()))
    return {"precision_at_1": round(float(np.mean(p1)), 4), "hit_at_5": round(float(np.mean(r5)), 4),
            "mrr": round(float(np.mean(mrr)), 4), "gold_in_candidates": round(float(np.mean(found)), 4)}


def split_by_group(arr, groups):
    return np.split(arr, np.cumsum(groups)[:-1])


def confidence_features(scores_by_q):
    out = []
    for s in scores_by_q:
        top2 = np.sort(s)[-2:]
        out.append([top2[1], top2[1] - top2[0], s.mean(), s.std()])
    return np.array(out)


def coverage_curve(conf, correct, thresholds):
    rows = []
    for t in thresholds:
        m = conf >= t
        rows.append({"threshold": round(float(t), 4), "auto_answered": round(float(m.mean()), 4),
                     "accuracy_when_auto": round(float(correct[m].mean()), 4) if m.any() else None})
    return rows


def run(out: Path = ROOT / "results") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    answers = load_answers()
    splits = {s: load_questions(s) for s in ("train", "valid", "test")}
    retriever = Retriever(answers, glove_path=ROOT / "data" / "raw" / "glove-wiki-gigaword-100.gz")

    # Dual encoder: one model on all training questions (for validation/test), plus two cross-fitted
    # half models that score the training questions they did not see.
    train = splits["train"]
    hard, _ = retriever.candidates([q.text for q in train], k=30)
    full_model, tok, A_full = train_dual_encoder(retriever, train, hard, log=lambda m: None)
    fold = np.random.default_rng(SEED).integers(0, 2, len(train))
    q_train = np.zeros((len(train), A_full.shape[1]), dtype=np.float32)
    a_by_q = np.zeros(len(train), dtype=int)
    fold_A = []
    for f in (0, 1):
        tr_idx, sc_idx = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        m, t, A = train_dual_encoder(retriever, [train[i] for i in tr_idx], hard[tr_idx], log=lambda m: None)
        q_train[sc_idx] = encode_questions(m, t, [train[i].text for i in sc_idx])
        fold_A.append(A)

    def build_train():
        parts = [build([train[i] for i in np.flatnonzero(fold == f)], retriever, q_train[fold == f], fold_A[f])
                 for f in (0, 1)]
        return (np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                np.concatenate([p[2] for p in parts]), None)

    q_vecs = {s: encode_questions(full_model, tok, [q.text for q in splits[s]]) for s in ("valid", "test")}
    order = np.concatenate([np.flatnonzero(fold == 0), np.flatnonzero(fold == 1)])
    splits["train"] = [train[i] for i in order]          # keep question order aligned with built features
    data = {"train": build_train(),
            "valid": build(splits["valid"], retriever, q_vecs["valid"], A_full),
            "test": build(splits["test"], retriever, q_vecs["test"], A_full)}
    Xtr, ytr, gtr, _ = data["train"]
    Xva, yva, gva, _ = data["valid"]
    Xte, yte, gte, _ = data["test"]

    ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=2000, learning_rate=0.03, num_leaves=31,
                            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            random_state=SEED, verbose=-1)
    ranker.fit(Xtr, ytr, group=gtr, eval_X=(Xva,), eval_y=(yva,), eval_group=[gva], eval_at=[1],
               callbacks=[lgb.early_stopping(100, verbose=False)])

    def evaluate(split, X, y, g):
        qs = splits[split]
        s_rr = split_by_group(ranker.predict(X), g)
        s_bm = split_by_group(X[:, FEATURES.index("bm25")], g)
        labels = split_by_group(y, g)
        ng = [len(q.gold) for q in qs]
        return s_rr, labels, {"bm25_only": ranking_metrics(s_bm, labels, ng),
                              "bm25_plus_reranker": ranking_metrics(s_rr, labels, ng)}

    s_va, l_va, m_va = evaluate("valid", Xva, yva, gva)
    s_te, l_te, m_te = evaluate("test", Xte, yte, gte)

    # Calibrated confidence that the top answer is correct (fit on validation)
    top_correct = lambda s, l: np.array([l_[np.argmax(s_)] for s_, l_ in zip(s, l)])
    c_va, c_te = top_correct(s_va, l_va), top_correct(s_te, l_te)
    calib = LogisticRegression(max_iter=1000).fit(confidence_features(s_va), c_va)
    p_va = calib.predict_proba(confidence_features(s_va))[:, 1]
    p_te = calib.predict_proba(confidence_features(s_te))[:, 1]

    grid = np.unique(np.round(p_va, 4))
    ok = [t for t in grid if (p_va >= t).any() and c_va[p_va >= t].mean() >= TARGET_PRECISION]
    thr = float(min(ok)) if ok else 1.0
    auto = p_te >= thr

    # Benchmark setup: rank the fixed 500-answer pool
    pool_s, pool_l = [], []
    for q, qv in zip(splits["test"], q_vecs["test"]):
        F, lab = pool_features(q, retriever, qv, A_full)
        pool_s.append(ranker.predict(F))
        pool_l.append(lab)
    pool_metrics = ranking_metrics(pool_s, pool_l, [len(q.gold) for q in splits["test"]])

    bins = np.quantile(p_te, np.linspace(0, 1, 11))
    report = {
        "data": {"source": "InsuranceQA V2 (Feng et al., ASRU 2015): real customer questions, professional answers",
                 "knowledge_base_answers": len(answers),
                 "questions": {s: len(q) for s, q in splits.items()}, "candidates_per_question": K},
        "reranker_best_iteration": int(ranker.best_iteration_),
        "validation": m_va,
        "test": m_te,
        "test_500_pool_benchmark": pool_metrics,
        "routing": {
            "target_precision_on_validation": TARGET_PRECISION,
            "threshold": round(thr, 4),
            "test_auto_answered_share": round(float(auto.mean()), 4),
            "test_accuracy_when_auto_answered": round(float(c_te[auto].mean()), 4) if auto.any() else None,
            "test_accuracy_if_everything_auto_answered": round(float(c_te.mean()), 4),
            "test_questions_to_human": int((~auto).sum()),
            "test_coverage_curve": coverage_curve(p_te, c_te, bins[1:-1]),
        },
        "calibration_test_brier": round(float(np.mean((p_te - c_te) ** 2)), 4),
        "feature_importance_gain": dict(sorted(zip(FEATURES, ranker.booster_.feature_importance("gain").round(1).tolist()),
                                               key=lambda kv: -kv[1])),
        "by_domain_test_precision_at_1": _by_domain(splits["test"], s_te, l_te),
    }
    (out / "results.json").write_text(json.dumps(report, indent=2))
    import torch
    torch.save(full_model.state_dict(), out / "dual_encoder.pt")
    joblib.dump({"retriever": retriever, "ranker": ranker, "calibrator": calib, "threshold": thr,
                 "answers": answers, "tokenizer_vocab": tok.wid, "answer_vectors": A_full}, out / "model.joblib")
    _plot(p_te, c_te, thr, out)
    return report


def _by_domain(questions, scores, labels) -> dict:
    by = {}
    for q, s, l in zip(questions, scores, labels):
        by.setdefault(q.domain, []).append(l[np.argmax(s)])
    return {d: {"questions": len(v), "precision_at_1": round(float(np.mean(v)), 4)}
            for d, v in sorted(by.items(), key=lambda kv: -len(kv[1]))}


def _plot(conf, correct, thr, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort(-conf)
    cov = np.arange(1, len(conf) + 1) / len(conf)
    acc = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(cov * 100, acc * 100, color="#2a6f97")
    m = conf >= thr
    ax.scatter([m.mean() * 100], [correct[m].mean() * 100], color="#c0392b", zorder=3,
               label=f"Chosen threshold: {m.mean():.0%} auto-answered at {correct[m].mean():.0%} accuracy")
    ax.set(xlabel="Share of questions answered automatically (%)", ylabel="Accuracy of those answers (%)",
           title="Answer automatically or route to a person? (test set)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "coverage_vs_accuracy.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("data", "reranker_best_iteration", "validation", "test",
                                          "test_500_pool_benchmark", "calibration_test_brier",
                                          "feature_importance_gain", "by_domain_test_precision_at_1")}, indent=1))
    print(json.dumps({k: v for k, v in r["routing"].items() if k != "test_coverage_curve"}, indent=1))
