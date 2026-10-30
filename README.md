# SupportQA: Suggesting Expert Answers to Insurance Customer Questions

**The problem.** An insurance support desk answers the same kinds of questions over and over ("Does renters
insurance cover theft from my car?", "What happens when term life is paid up?"). It already has a library of
27,413 answers written by licensed professionals. For each new question, can a system find the right answer
in that library, and know when it's sure enough to send it without an agent?

Answers come only from the vetted library, never generated text, so the system can't invent a policy detail.
Anything below a confidence threshold goes to an agent with the top 5 suggestions attached.

**Data:** [InsuranceQA V2](https://github.com/shuzi/insuranceQA) (Feng et al., ASRU 2015): real questions from
insurancelibrary.com users, answered by insurance professionals. 12,889 training questions, 2,000 validation,
2,000 test, and the full 27,413-answer library. `data/download.sh` pins the source commit and checks SHA-256
hashes. **Stack:** Python, scikit-learn, LightGBM, PyTorch, NumPy, FastAPI, pytest, GitHub Actions.

## How it works (`src/supportqa/`)

1. **Candidates (100 per question)** from the whole library, by reciprocal-rank fusion of BM25 and a **dual
   encoder trained on the training questions** (PyTorch, GloVe-initialized word embeddings, in-batch and
   BM25 hard negatives). Fusion lifts the share of questions with a correct answer among the 100 candidates
   from 68.4% (BM25 alone) to 74.7% on validation.
2. **Reranker:** LightGBM LambdaRank over 13 features (BM25, TF-IDF, LSA, GloVe word alignment, dual-encoder
   score). Dual-encoder scores for training questions are cross-fitted (each half scored by a model trained
   on the other half), so the reranker never learns from scores the encoder memorized.
3. **Confidence:** a calibrator on validation turns the top answer's score and its margin over the runner-up
   into P(top answer is correct).
4. **Routing threshold** chosen on validation so auto-sent answers are at least 80% correct. The test set is
   scored once.

## Results on the 2,000 test questions (`results/results.json`)

| Ranking the full 27,413-answer library | Correct answer ranked 1st | Correct answer in top 5 | MRR |
|---|---|---|---|
| BM25 keyword search | 21.1% | 38.4% | 0.296 |
| **Fused candidates + LightGBM reranker** | **28.1%** | **46.8%** | **0.372** |

On the benchmark's standard setup (rank a fixed 500-answer pool) the system ranks a correct answer first 27.0%
of the time.

**What that means for the desk:**

![coverage vs accuracy](results/coverage_vs_accuracy.png)

| Policy | Share of questions | Accuracy |
|---|---|---|
| Auto-answer (threshold from validation) | 9.1% | 76.8% |
| Auto-answer the 20% most confident | 20% | 64.8% |
| Everything else: agent gets the top 5 suggestions | 90.9% | a correct answer is in the top 5 for 46.8% of all questions |

**The honest reading:** this is an agent-assist tool, not an auto-responder. Only about 1 in 11 questions can
be answered automatically at roughly 77% accuracy, and that falls short of the 80% target set on validation. For the rest, the
suggestion list saves the agent a search about half the time. Accuracy varies by line of business, from 43.1%
ranked first (disability insurance, 102 questions) to 12.9% (renters insurance, 140 questions).

**What drives the ranking:** BM25 score relative to the best candidate, TF-IDF similarity and GloVe word
alignment carry the most weight; the dual encoder adds a smaller signal on top of them.

## Run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[test]"
bash data/download.sh
python -m supportqa.pipeline    # about 30 minutes on 2 CPU cores
pytest -q                       # 5 tests, including a real-data decode check and an API call
uvicorn supportqa.api:app       # POST /suggest {"question": "..."}
```

## Limitations

- Pretrained transformer encoders (BERT-style) could not be downloaded in the build environment, so the
  semantic signal comes from GloVe plus an encoder trained from scratch on 12,889 questions. A transformer
  encoder is the clear next step and would likely raise accuracy substantially.
- 24% of test questions have no correct answer among the 100 candidates, which caps first-place accuracy.
- Labels come from the dataset's answer assignments; a different but valid professional answer counts as wrong.

## Changes from the earlier version

The earlier version answered over 712 generated documents with no labeled questions, so it made no accuracy
claim. This version uses real customer questions and professional answers, and every number above comes from
`results/results.json`.
