"""Decode InsuranceQA V2 (token ids -> text) into questions and an answer knowledge base."""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


@dataclass
class Question:
    qid: str
    domain: str
    text: str
    gold: list[int]          # answer ids judged correct
    pool: list[int]          # the benchmark's 500-answer candidate pool (contains the gold answers)


def _vocab(raw: Path) -> dict[str, str]:
    with open(raw / "vocabulary", encoding="utf-8") as f:
        return dict(line.rstrip("\n").split("\t", 1) for line in f if "\t" in line)


def _decode(ids: str, vocab: dict[str, str]) -> str:
    return " ".join(vocab.get(t, "") for t in ids.split())


def load_answers(raw: Path = RAW) -> dict[int, str]:
    vocab = _vocab(raw)
    out = {}
    with gzip.open(raw / "InsuranceQA.label2answer.raw.encoded.gz", "rt", encoding="utf-8") as f:
        for line in f:
            label, ids = line.rstrip("\n").split("\t", 1)
            out[int(label)] = _decode(ids, vocab)
    return out


def load_questions(split: str, raw: Path = RAW) -> list[Question]:
    vocab = _vocab(raw)
    out = []
    path = raw / f"InsuranceQA.question.anslabel.raw.500.pool.solr.{split}.encoded.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            domain, ids, gold, pool = line.rstrip("\n").split("\t")
            out.append(Question(f"{split}-{i}", domain, _decode(ids, vocab),
                                [int(x) for x in gold.split()], [int(x) for x in pool.split()]))
    return out
