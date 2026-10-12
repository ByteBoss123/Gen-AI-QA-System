"""
Answer Generator
----------------
Uses FLAN-T5-base (or large, configurable) to generate answers
from retrieved document context.

Pipeline:
  query + top-k context chunks
      → FLAN-T5 prompt
      → generated answer
      → post-process & return

FLAN-T5 is a seq2seq model fine-tuned on instruction-following tasks.
It excels at extractive/abstractive QA when given relevant context.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Optional

# Lazy model loading
_model = None
_tokenizer = None

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_NAME    = "google/flan-t5-base"   # swap to flan-t5-large for better quality
MAX_INPUT_LEN = 512
MAX_NEW_TOKENS = 200
TEMPERATURE   = 0.3   # low temp = more factual, less creative
NUM_BEAMS     = 4     # beam search for quality


@dataclass
class GeneratedAnswer:
    text: str
    model: str
    generation_time_ms: int
    input_tokens: int
    prompt_used: str = field(repr=False)


def _load_model():
    """Lazy-load FLAN-T5 model and tokenizer."""
    global _model, _tokenizer
    if _model is None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        print(f"Loading {MODEL_NAME}...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        _model.eval()
        print("Model ready.")
    return _model, _tokenizer


def build_prompt(query: str, context_chunks: list[str]) -> str:
    """
    Build a FLAN-T5 instruction prompt.

    Format:
        Answer the question based on the context below.
        Context: <chunk1> | <chunk2> | ...
        Question: <query>
        Answer:
    """
    # Truncate each chunk to keep prompt within token budget
    max_chunk_len = MAX_INPUT_LEN // max(len(context_chunks), 1)
    truncated = []
    for chunk in context_chunks:
        words = chunk.split()
        truncated.append(" ".join(words[:max_chunk_len]))

    context = " | ".join(truncated)

    prompt = (
        f"Answer the question using only the provided context. "
        f"Be concise and accurate. If the context does not contain "
        f"enough information, say so.\n\n"
        f"Context: {context}\n\n"
        f"Question: {query}\n\n"
        f"Answer:"
    )
    return prompt


def generate_answer(
    query: str,
    context_chunks: list[str],
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    num_beams: int = NUM_BEAMS,
) -> GeneratedAnswer:
    """
    Generate an answer to `query` given `context_chunks`.

    Falls back to a graceful error message if the model fails to load
    (e.g., no internet on first run).
    """
    try:
        import torch
        model, tokenizer = _load_model()

        prompt = build_prompt(query, context_chunks)

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=MAX_INPUT_LEN,
            truncation=True,
        )
        input_tokens = inputs["input_ids"].shape[-1]

        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                temperature=temperature if num_beams == 1 else None,
                do_sample=num_beams == 1,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
        elapsed_ms = int((time.time() - t0) * 1000)

        answer_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer_text = _post_process(answer_text)

        return GeneratedAnswer(
            text=answer_text,
            model=MODEL_NAME,
            generation_time_ms=elapsed_ms,
            input_tokens=input_tokens,
            prompt_used=prompt,
        )

    except Exception as e:
        # Graceful degradation — return context-based fallback
        fallback = _extractive_fallback(query, context_chunks)
        return GeneratedAnswer(
            text=fallback,
            model="fallback-extractive",
            generation_time_ms=0,
            input_tokens=0,
            prompt_used=f"[FALLBACK due to: {e}]",
        )


def _post_process(text: str) -> str:
    """Clean up model output."""
    text = text.strip()
    # Remove prompt artifacts
    text = re.sub(r"^(Answer:|Response:)\s*", "", text, flags=re.IGNORECASE)
    # Capitalize first letter
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    # Ensure sentence ends with punctuation
    if text and text[-1] not in ".!?":
        text += "."
    return text


def _extractive_fallback(query: str, context_chunks: list[str]) -> str:
    """
    Simple extractive fallback: find the most query-relevant sentence
    in the context using token overlap.
    """
    if not context_chunks:
        return "I was unable to find relevant information for your query."

    query_tokens = set(re.findall(r"\b\w{4,}\b", query.lower()))
    all_sentences = []
    for chunk in context_chunks:
        sentences = re.split(r"(?<=[.!?])\s+", chunk)
        all_sentences.extend(sentences)

    best_sentence = ""
    best_score = -1
    for sent in all_sentences:
        sent_tokens = set(re.findall(r"\b\w{4,}\b", sent.lower()))
        overlap = len(query_tokens & sent_tokens) / max(len(query_tokens), 1)
        if overlap > best_score:
            best_score = overlap
            best_sentence = sent

    return best_sentence if best_sentence else context_chunks[0][:200]


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = generate_answer(
        query="What is the refund policy?",
        context_chunks=[
            "Customers may request refunds within 30 days of purchase. Enterprise accounts are eligible for pro-rated refunds. Refunds are processed within 5-7 business days.",
            "Refunds are issued to the original payment method. Partial refunds may be issued for accounts downgraded mid-cycle.",
        ],
    )
    print(f"Model: {result.model}")
    print(f"Time: {result.generation_time_ms}ms")
    print(f"Answer: {result.text}")
