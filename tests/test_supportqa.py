from pathlib import Path

import numpy as np
import pytest

from supportqa.pipeline import coverage_curve, ranking_metrics
from supportqa.retrieval import BM25

ROOT = Path(__file__).parents[1]


def test_bm25_ranks_the_matching_document_first():
    docs = ["term life insurance expires at the end of the term",
            "renters insurance covers personal property",
            "a deductible is what you pay before coverage starts"]
    s = BM25(docs).scores(["does renters insurance cover my property?"])[0]
    assert np.argmax(s) == 1


def test_ranking_metrics_by_hand():
    scores = [np.array([0.9, 0.5, 0.1]), np.array([0.2, 0.8, 0.3])]
    labels = [np.array([0, 1, 0]), np.array([0, 1, 0])]
    m = ranking_metrics(scores, labels, [1, 1])
    assert m["precision_at_1"] == 0.5          # second question right at rank 1, first at rank 2
    assert m["mrr"] == pytest.approx((0.5 + 1.0) / 2)
    assert m["hit_at_5"] == 1.0


def test_coverage_curve_is_monotone_in_threshold():
    conf = np.array([0.9, 0.8, 0.3, 0.2])
    correct = np.array([1, 1, 0, 0])
    rows = coverage_curve(conf, correct, [0.5, 0.1])
    assert rows[0] == {"threshold": 0.5, "auto_answered": 0.5, "accuracy_when_auto": 1.0}
    assert rows[1]["auto_answered"] == 1.0


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "vocabulary").exists(), reason="run data/download.sh")
def test_real_data_decodes_to_text():
    from supportqa.data import load_answers, load_questions
    answers = load_answers()
    test = load_questions("test")
    assert len(answers) == 27413 and len(test) == 2000
    assert test[0].text.startswith("What Happens When Term Life Insurance")
    assert all(g in answers for q in test for g in q.gold)
    # the benchmark's SOLR pools don't always contain a correct answer (about 81% do)
    assert np.mean([bool(set(q.gold) & set(q.pool)) for q in test]) > 0.75


@pytest.mark.skipif(not (ROOT / "results" / "model.joblib").exists(), reason="run the pipeline first")
def test_api_returns_suggestions():
    from fastapi.testclient import TestClient
    from supportqa.api import app
    c = TestClient(app)
    r = c.post("/suggest", json={"question": "Does renters insurance cover theft from my car?"}).json()
    assert len(r["suggestions"]) == 5 and r["route"] in {"auto_answer", "agent_review"}
    assert 0 <= r["confidence_top_answer_correct"] <= 1
    assert c.post("/suggest", json={"question": ""}).status_code == 422
