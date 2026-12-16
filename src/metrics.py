"""
metrics.py

Information retrieval quality metrics (Recall@k, nDCG@k, MRR@k) and CPU latency
summary helpers for SOCTECSOL 2027 benchmarks.
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np


def recall_at_k(retrieved: Sequence[int], oracle_top_k: Sequence[int], k: int = 10) -> float:
    """Exact top-k overlap recall against float32 oracle top-k."""
    if k <= 0:
        return 1.0
    oracle_set = set(int(x) for x in oracle_top_k[:k])
    hits = sum(1 for x in retrieved[:k] if int(x) in oracle_set)
    return hits / float(k)


def ndcg_at_k(
    retrieved_doc_ids: Sequence[str],
    qrels: Mapping[str, float],
    k: int = 10,
) -> float:
    """Standard graded nDCG@k against BEIR human relevance judgments."""
    if not qrels:
        return 0.0
    rels = [float(qrels.get(doc_id, 0.0)) for doc_id in retrieved_doc_ids[:k]]
    dcg = sum((2.0**r - 1.0) / np.log2(rank + 2.0) for rank, r in enumerate(rels) if r > 0.0)

    ideal_rels = sorted((float(v) for v in qrels.values() if v > 0.0), reverse=True)[:k]
    idcg = sum((2.0**r - 1.0) / np.log2(rank + 2.0) for rank, r in enumerate(ideal_rels))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def mrr_at_k(
    retrieved_doc_ids: Sequence[str],
    qrels: Mapping[str, float],
    k: int = 10,
) -> float:
    """Mean Reciprocal Rank @ k for binary/positive human relevance judgments."""
    for rank, doc_id in enumerate(retrieved_doc_ids[:k]):
        if qrels.get(doc_id, 0.0) > 0.0:
            return 1.0 / float(rank + 1)
    return 0.0


def summarize_latencies_ms(latencies_ms: np.ndarray) -> Dict[str, float]:
    """Return mean, p50, p95, and p99 CPU query latencies in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }
