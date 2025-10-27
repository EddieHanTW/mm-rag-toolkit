"""
Evaluation metrics for multimodal RAG systems.

Covers both retrieval quality (recall@k, MRR) and
generation quality (faithfulness, answer accuracy).
"""

import re
from typing import List, Dict, Optional, Set
from collections import defaultdict
import numpy as np


# ── Retrieval metrics ──────────────────────────────────────────────────────────

def recall_at_k(
    retrieved_ids: List[int],
    relevant_ids: Set[int],
    k: int,
) -> float:
    """
    Recall@k: fraction of relevant items retrieved in top-k.
    """
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = top_k & relevant_ids
    return len(hits) / len(relevant_ids)


def mean_reciprocal_rank(
    retrieved_ids: List[int],
    relevant_ids: Set[int],
) -> float:
    """
    MRR: 1/rank of the first relevant item retrieved.
    Returns 0 if no relevant item found.
    """
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def average_precision(
    retrieved_ids: List[int],
    relevant_ids: Set[int],
) -> float:
    """
    Average Precision (AP): area under precision-recall curve.
    """
    if not relevant_ids:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            hits += 1
            sum_prec += hits / rank
    return sum_prec / len(relevant_ids)


def evaluate_retrieval(
    results: List[Dict],  # each: {"retrieved_ids": [...], "relevant_ids": [...]}
    k_values: List[int] = [1, 5, 10],
) -> Dict[str, float]:
    """
    Evaluate retrieval quality over a set of queries.

    Args:
        results: List of result dicts, each with "retrieved_ids" and "relevant_ids".
        k_values: k values for Recall@k.

    Returns:
        dict with recall@k for each k, MRR, MAP.
    """
    all_mrr, all_ap = [], []
    recall_sums = defaultdict(float)

    for res in results:
        retrieved = res["retrieved_ids"]
        relevant = set(res["relevant_ids"])
        all_mrr.append(mean_reciprocal_rank(retrieved, relevant))
        all_ap.append(average_precision(retrieved, relevant))
        for k in k_values:
            recall_sums[k] += recall_at_k(retrieved, relevant, k)

    n = len(results)
    metrics = {
        "MRR": float(np.mean(all_mrr)),
        "MAP": float(np.mean(all_ap)),
    }
    for k in k_values:
        metrics[f"Recall@{k}"] = recall_sums[k] / n

    return metrics


# ── Generation metrics ─────────────────────────────────────────────────────────

def faithfulness_score(
    answer: str,
    context: str,
    n_gram: int = 3,
) -> float:
    """
    Lexical faithfulness: fraction of answer n-grams that appear in context.
    A rough proxy for whether the answer is grounded in retrieved content.
    """
    def get_ngrams(text: str, n: int) -> Set:
        tokens = text.lower().split()
        return {tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)}

    answer_ngrams = get_ngrams(answer, n_gram)
    context_ngrams = get_ngrams(context, n_gram)

    if not answer_ngrams:
        return 0.0
    matched = answer_ngrams & context_ngrams
    return len(matched) / len(answer_ngrams)


def answer_f1(prediction: str, ground_truth: str) -> float:
    """
    Token-level F1 between prediction and ground truth.
    Common in QA evaluation (e.g. SQuAD-style).
    """
    pred_tokens = set(prediction.lower().split())
    gt_tokens = set(ground_truth.lower().split())

    if not pred_tokens or not gt_tokens:
        return float(pred_tokens == gt_tokens)

    common = pred_tokens & gt_tokens
    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def evaluate_generation(
    predictions: List[str],
    ground_truths: List[str],
    contexts: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Evaluate answer generation quality.

    Returns:
        dict with avg_f1, avg_faithfulness (if contexts provided)
    """
    f1_scores = [answer_f1(p, g) for p, g in zip(predictions, ground_truths)]
    metrics = {"avg_f1": float(np.mean(f1_scores))}

    if contexts is not None:
        faith_scores = [
            faithfulness_score(p, c)
            for p, c in zip(predictions, contexts)
        ]
        metrics["avg_faithfulness"] = float(np.mean(faith_scores))

    return metrics


def compute_all_metrics(
    retrieval_results=None,
    predictions=None,
    ground_truths=None,
    contexts=None,
) -> dict:
    """Convenience function to compute both retrieval and generation metrics."""
    out = {}
    if retrieval_results is not None:
        out.update(evaluate_retrieval(retrieval_results))
    if predictions is not None and ground_truths is not None:
        out.update(evaluate_generation(predictions, ground_truths, contexts))
    return out
