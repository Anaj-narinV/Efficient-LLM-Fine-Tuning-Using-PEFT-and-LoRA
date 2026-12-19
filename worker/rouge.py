"""Dependency-free ROUGE-1 / ROUGE-2 / ROUGE-L evaluation for the GPU worker."""

from __future__ import annotations

import re
from collections import Counter

_SUMMARIZE_RE = re.compile(r"\bsummar\w*\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def is_summarization(instruction: str) -> bool:
    return bool(_SUMMARIZE_RE.search(instruction or ""))


def summarization_subset(examples: list[dict]) -> list[dict]:
    return [ex for ex in examples if is_summarization(ex.get("instruction", ""))]


def _ngrams(tokens: list[str], n: int) -> Counter:
    if n <= 0 or len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _prf(overlap: int, cand_total: int, ref_total: int) -> tuple[float, float, float]:
    precision = overlap / cand_total if cand_total else 0.0
    recall = overlap / ref_total if ref_total else 0.0
    if precision + recall == 0:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)


def rouge_n(candidate: str, reference: str, n: int) -> tuple[float, float, float]:
    cand = _ngrams(tokenize(candidate), n)
    ref = _ngrams(tokenize(reference), n)
    overlap = sum((cand & ref).values())
    return _prf(overlap, sum(cand.values()), sum(ref.values()))


def _lcs_length(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(candidate: str, reference: str) -> tuple[float, float, float]:
    cand_tokens = tokenize(candidate)
    ref_tokens = tokenize(reference)
    lcs = _lcs_length(cand_tokens, ref_tokens)
    return _prf(lcs, len(cand_tokens), len(ref_tokens))


def score_rouge(candidate: str, reference: str) -> dict[str, dict[str, float]]:
    scores = {}
    for name, fn in (
        ("rouge1", lambda c, r: rouge_n(c, r, 1)),
        ("rouge2", lambda c, r: rouge_n(c, r, 2)),
        ("rougeL", rouge_l),
    ):
        precision, recall, f1 = fn(candidate, reference)
        scores[name] = {"precision": precision, "recall": recall, "f1": f1}
    return scores


def mean_rouge(per_example_scores: list[dict]) -> dict[str, dict[str, float]]:
    if not per_example_scores:
        return {}
    keys = per_example_scores[0].keys()
    return {
        name: {
            metric: sum(s[name][metric] for s in per_example_scores) / len(per_example_scores)
            for metric in ("precision", "recall", "f1")
        }
        for name in keys
    }
