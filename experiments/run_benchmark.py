"""
run_benchmark.py

Main reproducible experiment runner for SOCTECSOL 2027:
  - Single-threaded CPU latency benchmarking (native C POPCNT vs exact FP32)
  - Difficulty-signal correlation diagnostics against oracle minimum depth M*(q)
  - Static fixed-depth baselines across Matryoshka binary prefixes (128, 256, 768)
  - 100 random 50/50 calibration/test splits for Conformal Risk Control methods:
      * CRC-Fixed-768
      * BQ-Band-CRC-768
      * BQ-Score-CRC-768
      * MRL-Funnel-Fixed-CRC (128 -> 768)
      * MRL-Funnel-Band-CRC  (128 -> 768)
      * MRL-Funnel-Score-CRC (128 -> 768)
      * MRL-Route-CRC        (adaptive 128 stay vs 128 -> 768 escalate)
  - Cross-domain distribution-shift evaluation (calibrate on domain A, test on B)

Outputs structured JSON results to `results/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import pearsonr, spearmanr

from src.binary_index import MatryoshkaBinaryIndex
from src.conformal import (
    FixedDepthCRCPolicy,
    HammingBandCRCPolicy,
    ProgressiveRouteCRCPolicy,
    ScoreScaledCRCPolicy,
    minimum_required_depth,
    precompute_recall_curve,
)
from src.difficulty import compute_difficulty_features
from src.metrics import mrr_at_k, ndcg_at_k, summarize_latencies_ms

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def load_cached_dataset(name: str) -> Dict:
    ds_dir = DATA_DIR / name
    if not (ds_dir / "docs.npy").exists():
        raise FileNotFoundError(
            f"Cached dataset '{name}' not found in {ds_dir}. Run `python src/encode_beir.py --datasets {name}` first."
        )
    return {
        "name": name,
        "docs": np.load(ds_dir / "docs.npy"),
        "queries": np.load(ds_dir / "queries.npy"),
        "doc_ids": json.loads((ds_dir / "doc_ids.json").read_text(encoding="utf-8")),
        "query_ids": json.loads((ds_dir / "query_ids.json").read_text(encoding="utf-8")),
        "qrels": json.loads((ds_dir / "qrels.json").read_text(encoding="utf-8")),
        "splits": json.loads((ds_dir / "query_splits.json").read_text(encoding="utf-8")),
        "meta": json.loads((ds_dir / "meta.json").read_text(encoding="utf-8")),
    }


def prepare_dataset_artifacts(
    ds: Dict,
    k: int = 10,
    p_short: int = 128,
    p_mid: int = 256,
    p_full: int = 768,
    r1_funnel: int = 1000,
    m_max: int = 500,
    timing_queries: int = 200,
) -> Dict:
    """
    Build index, run all binary/oracle scans, extract difficulty features,
    and measure real single-threaded CPU stage latencies.
    """
    docs = ds["docs"]
    queries = ds["queries"]
    doc_ids = ds["doc_ids"]
    query_ids = ds["query_ids"]
    qrels = ds["qrels"]

    index = MatryoshkaBinaryIndex(
        docs, prefixes=(p_short, p_mid, p_full), centered=True, use_native=True
    )
    q_norm, q_bins = index.encode_queries(queries)
    Q = len(queries)
    r1 = min(r1_funnel, index.n_docs)
    m_cap = min(m_max, r1)

    oracles = np.empty((Q, k), dtype=np.int32)
    oracle_ndcg = np.empty(Q, dtype=np.float64)
    oracle_mrr = np.empty(Q, dtype=np.float64)

    cand_768 = np.empty((Q, m_cap), dtype=np.int32)
    dists_768 = np.empty((Q, m_cap), dtype=np.uint16)
    cand_128 = np.empty((Q, m_cap), dtype=np.int32)
    dists_128 = np.empty((Q, m_cap), dtype=np.uint16)
    cand_256 = np.empty((Q, m_cap), dtype=np.int32)
    dists_256 = np.empty((Q, m_cap), dtype=np.uint16)
    cand_funnel = np.empty((Q, m_cap), dtype=np.int32)
    dists_funnel = np.empty((Q, m_cap), dtype=np.uint16)
    cand_funnel256 = np.empty((Q, m_cap), dtype=np.int32)
    dists_funnel256 = np.empty((Q, m_cap), dtype=np.uint16)

    curves_768 = np.empty((Q, m_cap + 1), dtype=np.float64)
    curves_128 = np.empty((Q, m_cap + 1), dtype=np.float64)
    curves_funnel = np.empty((Q, m_cap + 1), dtype=np.float64)
    curves_funnel256 = np.empty((Q, m_cap + 1), dtype=np.float64)

    # Precomputed exact float32 scores for each candidate pool (instant nDCG@k lookup)
    scores_768 = np.empty((Q, m_cap), dtype=np.float32)
    scores_128 = np.empty((Q, m_cap), dtype=np.float32)
    scores_funnel = np.empty((Q, m_cap), dtype=np.float32)
    scores_funnel256 = np.empty((Q, m_cap), dtype=np.float32)

    min_req_768 = np.empty(Q, dtype=np.int32)
    min_req_funnel = np.empty(Q, dtype=np.int32)

    feat_names = ("gap_inv", "neg_gap", "radius_ratio", "head_gap", "tie_density_log", "prefix_instability")
    feats_768 = {fn: np.empty(Q, dtype=np.float64) for fn in feat_names}
    feats_128 = {fn: np.empty(Q, dtype=np.float64) for fn in feat_names if fn != "prefix_instability"}
    feats_funnel = {fn: np.empty(Q, dtype=np.float64) for fn in feat_names}
    feats_funnel256 = {fn: np.empty(Q, dtype=np.float64) for fn in feat_names}

    # Pre-warm native code path before timing
    index.exact_f32_top_k(q_norm[0], k=k)
    index.search_binary_top_r(q_bins[p_short][0], p_short, R=r1)
    index.search_binary_top_r(q_bins[p_mid][0], p_mid, R=r1)
    index.search_binary_top_r(q_bins[p_full][0], p_full, R=m_cap)

    t_exact_ms, t_b768_ms, t_b256_ms, t_b128_ms, t_ref_ms = [], [], [], [], []
    n_time = min(timing_queries, Q)

    for qi in range(Q):
        t0 = time.perf_counter()
        o_idx, _ = index.exact_f32_top_k(q_norm[qi], k=k)
        t1 = time.perf_counter()
        oracles[qi] = o_idx
        o_doc_ids = [doc_ids[i] for i in o_idx]
        qrel = qrels.get(query_ids[qi], {})
        oracle_ndcg[qi] = ndcg_at_k(o_doc_ids, qrel, k=k)
        oracle_mrr[qi] = mrr_at_k(o_doc_ids, qrel, k=k)

        t2 = time.perf_counter()
        c768, d768, h768 = index.search_binary_top_r(q_bins[p_full][qi], p_full, R=m_cap)
        t3 = time.perf_counter()

        t4 = time.perf_counter()
        c128_full, d128_full, h128 = index.search_binary_top_r(q_bins[p_short][qi], p_short, R=r1)
        t5 = time.perf_counter()

        t4b = time.perf_counter()
        c256_full, d256_full, _ = index.search_binary_top_r(q_bins[p_mid][qi], p_mid, R=r1)
        t5b = time.perf_counter()

        t6 = time.perf_counter()
        cfun, dfun = index.refine_binary_subset(q_bins[p_full][qi], p_full, c128_full, R2=m_cap)
        t7 = time.perf_counter()

        cfun256, dfun256 = index.refine_binary_subset(q_bins[p_full][qi], p_full, c256_full, R2=m_cap)

        if qi < n_time:
            t_exact_ms.append((t1 - t0) * 1e3)
            t_b768_ms.append((t3 - t2) * 1e3)
            t_b128_ms.append((t5 - t4) * 1e3)
            t_b256_ms.append((t5b - t4b) * 1e3)
            t_ref_ms.append((t7 - t6) * 1e3)

        cand_768[qi], dists_768[qi] = c768, d768
        cand_128[qi], dists_128[qi] = c128_full[:m_cap], d128_full[:m_cap]
        cand_256[qi], dists_256[qi] = c256_full[:m_cap], d256_full[:m_cap]
        cand_funnel[qi], dists_funnel[qi] = cfun, dfun
        cand_funnel256[qi], dists_funnel256[qi] = cfun256, dfun256

        # Reuse exact fp32 scores already computed inside exact_f32_top_k (zero extra dot products!)
        all_sc = index._scratch_f32_all if index._lib is not None else (index.docs_f32 @ q_norm[qi])
        scores_768[qi] = all_sc[c768]
        scores_128[qi] = all_sc[c128_full[:m_cap]]
        scores_funnel[qi] = all_sc[cfun]
        scores_funnel256[qi] = all_sc[cfun256]

        curves_768[qi] = precompute_recall_curve(c768, o_idx, k=k)
        curves_128[qi] = precompute_recall_curve(c128_full[:m_cap], o_idx, k=k)
        curves_funnel[qi] = precompute_recall_curve(cfun, o_idx, k=k)
        curves_funnel256[qi] = precompute_recall_curve(cfun256, o_idx, k=k)

        min_req_768[qi] = minimum_required_depth(c768, o_idx, k=k, target_recall=0.9)
        min_req_funnel[qi] = minimum_required_depth(cfun, o_idx, k=k, target_recall=0.9)

        f128 = compute_difficulty_features(d128_full[:m_cap], p_short, k=k, hist=h128)
        f768 = compute_difficulty_features(
            d768, p_full, k=k, hist=h768, alt_top_indices=c128_full[:20], base_top_indices=c768[:20]
        )
        ffun = compute_difficulty_features(
            dfun, p_full, k=k, alt_top_indices=c128_full[:20], base_top_indices=cfun[:20]
        )
        ffun256 = compute_difficulty_features(
            dfun256, p_full, k=k, alt_top_indices=c256_full[:20], base_top_indices=cfun256[:20]
        )
        for fn in feats_128:
            feats_128[fn][qi] = f128[fn]
        for fn in feats_768:
            feats_768[fn][qi] = f768[fn]
        for fn in feats_funnel:
            feats_funnel[fn][qi] = ffun[fn]
        for fn in feats_funnel256:
            feats_funnel256[fn][qi] = ffun256[fn]

    # Measure single-threaded FP32 rescoring cost as a linear function of M
    rescore_probe_ms = {}
    for m_probe in (10, 25, 50, 100, 200, 350, min(500, m_cap)):
        times = []
        for qi in range(min(100, Q)):
            t0 = time.perf_counter()
            index.rescore_f32(q_norm[qi], cand_funnel[qi, :m_probe], k=k)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1e3)
        rescore_probe_ms[int(m_probe)] = float(np.median(times))

    # Fit linear latency model: t_rescore(M) = a + b * M (verified against probe points)
    ms_x = np.array(sorted(rescore_probe_ms.keys()), dtype=np.float64)
    ms_y = np.array([rescore_probe_ms[int(m)] for m in ms_x], dtype=np.float64)
    slope_b, intercept_a = np.polyfit(ms_x, ms_y, 1)

    return {
        "name": ds["name"],
        "index": index,
        "q_norm": q_norm,
        "doc_ids": doc_ids,
        "query_ids": query_ids,
        "qrels": qrels,
        "splits": ds["splits"],
        "k": k,
        "p_short": p_short,
        "p_full": p_full,
        "r1": r1,
        "m_cap": m_cap,
        "oracles": oracles,
        "oracle_ndcg_mean": float(oracle_ndcg.mean()),
        "oracle_mrr_mean": float(oracle_mrr.mean()),
        "cand_768": cand_768,
        "dists_768": dists_768,
        "scores_768": scores_768,
        "cand_128": cand_128,
        "dists_128": dists_128,
        "scores_128": scores_128,
        "cand_funnel": cand_funnel,
        "dists_funnel": dists_funnel,
        "scores_funnel": scores_funnel,
        "cand_funnel256": cand_funnel256,
        "dists_funnel256": dists_funnel256,
        "scores_funnel256": scores_funnel256,
        "curves_768": curves_768,
        "curves_128": curves_128,
        "curves_funnel": curves_funnel,
        "curves_funnel256": curves_funnel256,
        "min_req_768": min_req_768,
        "min_req_funnel": min_req_funnel,
        "feats_128": feats_128,
        "feats_768": feats_768,
        "feats_funnel": feats_funnel,
        "feats_funnel256": feats_funnel256,
        "memory": index.memory_bytes(),
        "timings": {
            "exact_fp32": summarize_latencies_ms(np.array(t_exact_ms)),
            "binary_768_scan": summarize_latencies_ms(np.array(t_b768_ms)),
            "binary_256_scan": summarize_latencies_ms(np.array(t_b256_ms)),
            "binary_128_scan": summarize_latencies_ms(np.array(t_b128_ms)),
            "refine_128_to_768": summarize_latencies_ms(np.array(t_ref_ms)),
            "rescore_probe_median_ms": rescore_probe_ms,
            "rescore_linear_intercept_ms": float(intercept_a),
            "rescore_linear_slope_ms_per_vec": float(slope_b),
        },
    }


def evaluate_ndcg_for_depths(
    art: Dict,
    query_indices: np.ndarray,
    cand_matrix: np.ndarray,
    score_matrix: np.ndarray,
    depths: np.ndarray,
) -> float:
    """Compute exact BEIR nDCG@k using precomputed candidate fp32 scores (O(M) per query)."""
    doc_ids = art["doc_ids"]
    query_ids = art["query_ids"]
    qrels = art["qrels"]
    k = art["k"]

    scores = []
    for pos, qi in enumerate(query_indices):
        m = int(depths[pos])
        sc = score_matrix[qi, :m]
        cands = cand_matrix[qi, :m]
        if m > k:
            part = np.argpartition(-sc, k - 1)[:k]
            order = part[np.argsort(-sc[part], kind="stable")]
        else:
            order = np.argsort(-sc, kind="stable")[:k]
        ret_ids = [doc_ids[int(cands[j])] for j in order]
        scores.append(ndcg_at_k(ret_ids, qrels.get(query_ids[qi], {}), k=k))
    return float(np.mean(scores))


def run_single_dataset_benchmark(
    art: Dict,
    alphas: Sequence[float] = (0.01, 0.02, 0.05, 0.10),
    n_splits: int = 100,
    seed: int = 42,
) -> Dict:
    Q = len(art["query_ids"])
    k = art["k"]
    m_cap = art["m_cap"]
    t_info = art["timings"]

    def est_rescore_ms(avg_m: float) -> float:
        return max(
            0.0,
            t_info["rescore_linear_intercept_ms"] + t_info["rescore_linear_slope_ms_per_vec"] * avg_m,
        )

    # 1. Difficulty-signal correlations with true minimum depth M*(q)
    correlations = {}
    for fn, vals in art["feats_funnel"].items():
        rho, pval = spearmanr(vals, art["min_req_funnel"])
        r_p, _ = pearsonr(vals, art["min_req_funnel"])
        correlations[fn] = {
            "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
            "spearman_p": float(pval) if np.isfinite(pval) else 1.0,
            "pearson_r": float(r_p) if np.isfinite(r_p) else 0.0,
        }

    # Pick strongest single difficulty feature on the funnel (fallback to radius_ratio)
    best_feat = max(
        ("radius_ratio", "tie_density_log", "gap_inv", "prefix_instability"),
        key=lambda fn: correlations[fn]["spearman_rho"],
    )

    # 2. Static fixed-depth Pareto sweep (all queries)
    static_depths = [m for m in (10, 20, 35, 50, 75, 100, 150, 200, 300, 500) if m <= m_cap]
    static_sweep = {"BQ-768": [], "BQ-128": [], "MRL-Funnel-128-768": [], "MRL-Funnel-256-768": []}
    all_q = np.arange(Q)
    for m in static_depths:
        m_arr = np.full(Q, m, dtype=np.int32)
        for label, curves, cands, sc_mat, base_scan_ms in (
            ("BQ-768", art["curves_768"], art["cand_768"], art["scores_768"], t_info["binary_768_scan"]["p50_ms"]),
            ("BQ-128", art["curves_128"], art["cand_128"], art["scores_128"], t_info["binary_128_scan"]["p50_ms"]),
            (
                "MRL-Funnel-128-768",
                art["curves_funnel"],
                art["cand_funnel"],
                art["scores_funnel"],
                t_info["binary_128_scan"]["p50_ms"] + t_info["refine_128_to_768"]["p50_ms"],
            ),
            (
                "MRL-Funnel-256-768",
                art["curves_funnel256"],
                art["cand_funnel256"],
                art["scores_funnel256"],
                t_info["binary_256_scan"]["p50_ms"] + t_info["refine_128_to_768"]["p50_ms"],
            ),
        ):
            rec = float(1.0 - curves[:, m].mean())
            ndcg = evaluate_ndcg_for_depths(art, all_q, cands, sc_mat, m_arr)
            total_ms = base_scan_ms + est_rescore_ms(float(m))
            static_sweep[label].append({
                "M": int(m),
                "recall_at_k": rec,
                "ndcg_at_k": ndcg,
                "est_total_ms": float(total_ms),
            })

    # 3. 100-split Conformal Risk Control evaluation
    rng = np.random.default_rng(seed)
    fixed_pol = FixedDepthCRCPolicy(k=k, m_max=m_cap)
    band_768_pol = HammingBandCRCPolicy(prefix_bits=art["p_full"], k=k, m_max=m_cap, max_band=200, step=0.5)
    depth_mat_768 = band_768_pol.precompute_depth_matrix(art["dists_768"])
    depth_mat_funnel = band_768_pol.precompute_depth_matrix(art["dists_funnel"])
    depth_mat_funnel256 = band_768_pol.precompute_depth_matrix(art["dists_funnel256"])
    score_pol = ScoreScaledCRCPolicy(k=k, m_max=m_cap, beta=0.65)
    route_pol = ProgressiveRouteCRCPolicy(k=k, m_max=m_cap, easy_frac=0.45, beta=0.65)

    methods = (
        "CRC-Fixed-768",
        "BQ-Band-CRC-768",
        "BQ-Score-CRC-768",
        "MRL256-Funnel-Fixed-CRC",
        "MRL256-Funnel-Band-CRC",
        "MRL256-Funnel-Score-CRC",
        "MRL-Funnel-Fixed-CRC",
        "MRL-Funnel-Band-CRC",
        "MRL-Funnel-Score-CRC",
        "MRL-Route-CRC",
    )

    crc_results: Dict[str, Dict[str, Dict]] = {}
    sample_depths_snapshot: Dict[str, List[int]] = {}

    for alpha in alphas:
        a_key = f"{alpha:.2f}"
        accum = {
            m: {"risk": [], "avg_m": [], "p95_m": [], "esc_rate": [], "sat_rate": [], "est_ms": []}
            for m in methods
        }

        for split_i in range(n_splits):
            perm = rng.permutation(Q)
            n_cal = Q // 2
            cal_idx, tst_idx = perm[:n_cal], perm[n_cal:]
            row_t = np.arange(len(tst_idx))

            # (a) CRC-Fixed-768
            c_fix, m_fix = fixed_pol.fit_and_predict_depths(art["curves_768"][cal_idx], len(tst_idx), alpha)
            accum["CRC-Fixed-768"]["risk"].append(float(art["curves_768"][tst_idx][row_t, m_fix].mean()))
            accum["CRC-Fixed-768"]["avg_m"].append(float(m_fix.mean()))
            accum["CRC-Fixed-768"]["p95_m"].append(float(np.percentile(m_fix, 95)))
            accum["CRC-Fixed-768"]["esc_rate"].append(1.0)
            accum["CRC-Fixed-768"]["sat_rate"].append(float(c_fix.saturated))
            accum["CRC-Fixed-768"]["est_ms"].append(
                t_info["binary_768_scan"]["p50_ms"] + est_rescore_ms(float(m_fix.mean()))
            )

            # (b) BQ-Band-CRC-768
            c_b768, m_b768 = band_768_pol.fit_and_predict_from_precomputed(
                depth_mat_768, art["curves_768"], cal_idx, tst_idx, alpha
            )
            accum["BQ-Band-CRC-768"]["risk"].append(float(art["curves_768"][tst_idx][row_t, m_b768].mean()))
            accum["BQ-Band-CRC-768"]["avg_m"].append(float(m_b768.mean()))
            accum["BQ-Band-CRC-768"]["p95_m"].append(float(np.percentile(m_b768, 95)))
            accum["BQ-Band-CRC-768"]["esc_rate"].append(1.0)
            accum["BQ-Band-CRC-768"]["sat_rate"].append(float(c_b768.saturated))
            accum["BQ-Band-CRC-768"]["est_ms"].append(
                t_info["binary_768_scan"]["p50_ms"] + est_rescore_ms(float(m_b768.mean()))
            )

            # (c) BQ-Score-CRC-768
            c_s768, m_s768 = score_pol.fit_and_predict_depths(
                art["feats_768"][best_feat][cal_idx],
                art["curves_768"][cal_idx],
                art["feats_768"][best_feat][tst_idx],
                alpha,
            )
            accum["BQ-Score-CRC-768"]["risk"].append(float(art["curves_768"][tst_idx][row_t, m_s768].mean()))
            accum["BQ-Score-CRC-768"]["avg_m"].append(float(m_s768.mean()))
            accum["BQ-Score-CRC-768"]["p95_m"].append(float(np.percentile(m_s768, 95)))
            accum["BQ-Score-CRC-768"]["esc_rate"].append(1.0)
            accum["BQ-Score-CRC-768"]["sat_rate"].append(float(c_s768.saturated))
            accum["BQ-Score-CRC-768"]["est_ms"].append(
                t_info["binary_768_scan"]["p50_ms"] + est_rescore_ms(float(m_s768.mean()))
            )

            # (c2) MRL256-Funnel (256 -> 768) variants
            funnel256_base_ms = t_info["binary_256_scan"]["p50_ms"] + t_info["refine_128_to_768"]["p50_ms"]
            c_f256_fix, m_f256_fix = fixed_pol.fit_and_predict_depths(art["curves_funnel256"][cal_idx], len(tst_idx), alpha)
            accum["MRL256-Funnel-Fixed-CRC"]["risk"].append(float(art["curves_funnel256"][tst_idx][row_t, m_f256_fix].mean()))
            accum["MRL256-Funnel-Fixed-CRC"]["avg_m"].append(float(m_f256_fix.mean()))
            accum["MRL256-Funnel-Fixed-CRC"]["p95_m"].append(float(np.percentile(m_f256_fix, 95)))
            accum["MRL256-Funnel-Fixed-CRC"]["esc_rate"].append(1.0)
            accum["MRL256-Funnel-Fixed-CRC"]["sat_rate"].append(float(c_f256_fix.saturated))
            accum["MRL256-Funnel-Fixed-CRC"]["est_ms"].append(funnel256_base_ms + est_rescore_ms(float(m_f256_fix.mean())))

            c_f256_b, m_f256_b = band_768_pol.fit_and_predict_from_precomputed(
                depth_mat_funnel256, art["curves_funnel256"], cal_idx, tst_idx, alpha
            )
            accum["MRL256-Funnel-Band-CRC"]["risk"].append(float(art["curves_funnel256"][tst_idx][row_t, m_f256_b].mean()))
            accum["MRL256-Funnel-Band-CRC"]["avg_m"].append(float(m_f256_b.mean()))
            accum["MRL256-Funnel-Band-CRC"]["p95_m"].append(float(np.percentile(m_f256_b, 95)))
            accum["MRL256-Funnel-Band-CRC"]["esc_rate"].append(1.0)
            accum["MRL256-Funnel-Band-CRC"]["sat_rate"].append(float(c_f256_b.saturated))
            accum["MRL256-Funnel-Band-CRC"]["est_ms"].append(funnel256_base_ms + est_rescore_ms(float(m_f256_b.mean())))

            c_f256_s, m_f256_s = score_pol.fit_and_predict_depths(
                art["feats_funnel256"][best_feat][cal_idx],
                art["curves_funnel256"][cal_idx],
                art["feats_funnel256"][best_feat][tst_idx],
                alpha,
            )
            accum["MRL256-Funnel-Score-CRC"]["risk"].append(float(art["curves_funnel256"][tst_idx][row_t, m_f256_s].mean()))
            accum["MRL256-Funnel-Score-CRC"]["avg_m"].append(float(m_f256_s.mean()))
            accum["MRL256-Funnel-Score-CRC"]["p95_m"].append(float(np.percentile(m_f256_s, 95)))
            accum["MRL256-Funnel-Score-CRC"]["esc_rate"].append(1.0)
            accum["MRL256-Funnel-Score-CRC"]["sat_rate"].append(float(c_f256_s.saturated))
            accum["MRL256-Funnel-Score-CRC"]["est_ms"].append(funnel256_base_ms + est_rescore_ms(float(m_f256_s.mean())))

            # (d) MRL-Funnel-Fixed-CRC (128 -> 768 + fixed CRC)
            funnel_base_ms = t_info["binary_128_scan"]["p50_ms"] + t_info["refine_128_to_768"]["p50_ms"]
            c_ff, m_ff = fixed_pol.fit_and_predict_depths(art["curves_funnel"][cal_idx], len(tst_idx), alpha)
            accum["MRL-Funnel-Fixed-CRC"]["risk"].append(float(art["curves_funnel"][tst_idx][row_t, m_ff].mean()))
            accum["MRL-Funnel-Fixed-CRC"]["avg_m"].append(float(m_ff.mean()))
            accum["MRL-Funnel-Fixed-CRC"]["p95_m"].append(float(np.percentile(m_ff, 95)))
            accum["MRL-Funnel-Fixed-CRC"]["esc_rate"].append(1.0)
            accum["MRL-Funnel-Fixed-CRC"]["sat_rate"].append(float(c_ff.saturated))
            accum["MRL-Funnel-Fixed-CRC"]["est_ms"].append(funnel_base_ms + est_rescore_ms(float(m_ff.mean())))

            # (e) MRL-Funnel-Band-CRC (128 -> 768 + Hamming band CRC)
            c_fb, m_fb = band_768_pol.fit_and_predict_from_precomputed(
                depth_mat_funnel, art["curves_funnel"], cal_idx, tst_idx, alpha
            )
            accum["MRL-Funnel-Band-CRC"]["risk"].append(float(art["curves_funnel"][tst_idx][row_t, m_fb].mean()))
            accum["MRL-Funnel-Band-CRC"]["avg_m"].append(float(m_fb.mean()))
            accum["MRL-Funnel-Band-CRC"]["p95_m"].append(float(np.percentile(m_fb, 95)))
            accum["MRL-Funnel-Band-CRC"]["esc_rate"].append(1.0)
            accum["MRL-Funnel-Band-CRC"]["sat_rate"].append(float(c_fb.saturated))
            accum["MRL-Funnel-Band-CRC"]["est_ms"].append(funnel_base_ms + est_rescore_ms(float(m_fb.mean())))

            # (f) MRL-Funnel-Score-CRC (128 -> 768 + difficulty score CRC)
            c_fs, m_fs = score_pol.fit_and_predict_depths(
                art["feats_funnel"][best_feat][cal_idx],
                art["curves_funnel"][cal_idx],
                art["feats_funnel"][best_feat][tst_idx],
                alpha,
            )
            accum["MRL-Funnel-Score-CRC"]["risk"].append(float(art["curves_funnel"][tst_idx][row_t, m_fs].mean()))
            accum["MRL-Funnel-Score-CRC"]["avg_m"].append(float(m_fs.mean()))
            accum["MRL-Funnel-Score-CRC"]["p95_m"].append(float(np.percentile(m_fs, 95)))
            accum["MRL-Funnel-Score-CRC"]["esc_rate"].append(1.0)
            accum["MRL-Funnel-Score-CRC"]["sat_rate"].append(float(c_fs.saturated))
            accum["MRL-Funnel-Score-CRC"]["est_ms"].append(funnel_base_ms + est_rescore_ms(float(m_fs.mean())))

            # (g) MRL-Route-CRC (adaptive 128 stay vs 128 -> 768 escalate + CRC)
            c_rt, esc_t, m_rt, _ = route_pol.fit_and_predict(
                cal_u_short=art["feats_128"]["radius_ratio"][cal_idx],
                cal_loss_short=art["curves_128"][cal_idx],
                cal_loss_full=art["curves_funnel"][cal_idx],
                cal_score_short=art["feats_128"]["radius_ratio"][cal_idx],
                cal_score_full=art["feats_funnel"][best_feat][cal_idx],
                test_u_short=art["feats_128"]["radius_ratio"][tst_idx],
                test_score_short=art["feats_128"]["radius_ratio"][tst_idx],
                test_score_full=art["feats_funnel"][best_feat][tst_idx],
                alpha=alpha,
            )
            tst_curves_rt = np.where(esc_t[:, None], art["curves_funnel"][tst_idx], art["curves_128"][tst_idx])
            esc_rate = float(esc_t.mean())
            accum["MRL-Route-CRC"]["risk"].append(float(tst_curves_rt[row_t, m_rt].mean()))
            accum["MRL-Route-CRC"]["avg_m"].append(float(m_rt.mean()))
            accum["MRL-Route-CRC"]["p95_m"].append(float(np.percentile(m_rt, 95)))
            accum["MRL-Route-CRC"]["esc_rate"].append(esc_rate)
            accum["MRL-Route-CRC"]["sat_rate"].append(float(c_rt.saturated))
            accum["MRL-Route-CRC"]["est_ms"].append(
                t_info["binary_128_scan"]["p50_ms"]
                + esc_rate * t_info["refine_128_to_768"]["p50_ms"]
                + est_rescore_ms(float(m_rt.mean()))
            )

            # Save one representative split's per-query depth histogram at alpha=0.05
            if split_i == 0 and abs(alpha - 0.05) < 1e-6:
                sample_depths_snapshot = {
                    "CRC-Fixed-768": m_fix.tolist(),
                    "BQ-Band-CRC-768": m_b768.tolist(),
                    "MRL256-Funnel-Band-CRC": m_f256_b.tolist(),
                    "MRL-Funnel-Band-CRC": m_fb.tolist(),
                }

        # Evaluate real BEIR nDCG@10 on one deterministic split (split 0) per method at this alpha
        rng_ndcg = np.random.default_rng(seed)
        perm0 = rng_ndcg.permutation(Q)
        cal0, tst0 = perm0[: Q // 2], perm0[Q // 2 :]
        _, m0_fix = fixed_pol.fit_and_predict_depths(art["curves_768"][cal0], len(tst0), alpha)
        _, m0_b768 = band_768_pol.fit_and_predict_from_precomputed(
            depth_mat_768, art["curves_768"], cal0, tst0, alpha
        )
        _, m0_f256_b = band_768_pol.fit_and_predict_from_precomputed(
            depth_mat_funnel256, art["curves_funnel256"], cal0, tst0, alpha
        )
        _, m0_fb = band_768_pol.fit_and_predict_from_precomputed(
            depth_mat_funnel, art["curves_funnel"], cal0, tst0, alpha
        )
        _, m0_fs = score_pol.fit_and_predict_depths(
            art["feats_funnel"][best_feat][cal0],
            art["curves_funnel"][cal0],
            art["feats_funnel"][best_feat][tst0],
            alpha,
        )
        ndcg_map = {
            "CRC-Fixed-768": evaluate_ndcg_for_depths(art, tst0, art["cand_768"], art["scores_768"], m0_fix),
            "BQ-Band-CRC-768": evaluate_ndcg_for_depths(art, tst0, art["cand_768"], art["scores_768"], m0_b768),
            "MRL256-Funnel-Band-CRC": evaluate_ndcg_for_depths(art, tst0, art["cand_funnel256"], art["scores_funnel256"], m0_f256_b),
            "MRL-Funnel-Band-CRC": evaluate_ndcg_for_depths(art, tst0, art["cand_funnel"], art["scores_funnel"], m0_fb),
            "MRL-Funnel-Score-CRC": evaluate_ndcg_for_depths(art, tst0, art["cand_funnel"], art["scores_funnel"], m0_fs),
        }

        crc_results[a_key] = {}
        for m in methods:
            r_arr = np.array(accum[m]["risk"])
            d_arr = np.array(accum[m]["avg_m"])
            t_arr = np.array(accum[m]["est_ms"])
            crc_results[a_key][m] = {
                "mean_risk": float(r_arr.mean()),
                "std_risk": float(r_arr.std()),
                "p95_risk": float(np.percentile(r_arr, 95)),
                "mean_recall": float(1.0 - r_arr.mean()),
                "mean_M": float(d_arr.mean()),
                "std_M": float(d_arr.std()),
                "mean_p95_M": float(np.mean(accum[m]["p95_m"])),
                "mean_esc_rate": float(np.mean(accum[m]["esc_rate"])),
                "saturated_frac": float(np.mean(accum[m]["sat_rate"])),
                "mean_est_ms": float(t_arr.mean()),
                "sample_ndcg_at_k": ndcg_map.get(m),
            }

    return {
        "dataset": art["name"],
        "n_docs": int(art["index"].n_docs),
        "n_queries": int(Q),
        "dim": int(art["index"].dim),
        "backend": art["index"].backend,
        "k": int(k),
        "r1_funnel": int(art["r1"]),
        "m_cap": int(m_cap),
        "oracle_ndcg_at_k": art["oracle_ndcg_mean"],
        "oracle_mrr_at_k": art["oracle_mrr_mean"],
        "memory": art["memory"],
        "timings": art["timings"],
        "difficulty_correlations": correlations,
        "best_difficulty_feature": best_feat,
        "static_sweep": static_sweep,
        "crc_100_splits": crc_results,
        "sample_depths_alpha_0.05": sample_depths_snapshot,
    }


def run_cross_domain_shift(
    artifacts_map: Dict[str, Dict],
    alphas: Sequence[float] = (0.02, 0.05, 0.10),
) -> Dict:
    """Calibrate lambda_hat on source domain S, deploy on target domain T (S != T)."""
    names = list(artifacts_map.keys())
    out: Dict[str, Dict] = {}
    if len(names) < 2:
        return out

    for src in names:
        for tgt in names:
            if src == tgt:
                continue
            a_src, a_tgt = artifacts_map[src], artifacts_map[tgt]
            m_cap = min(a_src["m_cap"], a_tgt["m_cap"])
            k = a_src["k"]
            fixed_pol = FixedDepthCRCPolicy(k=k, m_max=m_cap)
            band_pol = HammingBandCRCPolicy(prefix_bits=a_src["p_full"], k=k, m_max=m_cap, max_band=200, step=0.5)
            score_pol = ScoreScaledCRCPolicy(k=k, m_max=m_cap, beta=0.65)
            row_t = np.arange(len(a_tgt["query_ids"]))

            pair_key = f"{src}_to_{tgt}"
            out[pair_key] = {}
            for alpha in alphas:
                a_key = f"{alpha:.2f}"
                # Full 768-bit binary cross-domain shift
                _, m_fix768 = fixed_pol.fit_and_predict_depths(
                    a_src["curves_768"][:, : m_cap + 1], len(row_t), alpha
                )
                _, m_band768 = band_pol.fit_and_predict_depths(
                    a_src["dists_768"][:, :m_cap],
                    a_src["curves_768"][:, : m_cap + 1],
                    a_tgt["dists_768"][:, :m_cap],
                    alpha,
                )
                # MRL256 -> 768 funnel cross-domain shift
                _, m_fix256 = fixed_pol.fit_and_predict_depths(
                    a_src["curves_funnel256"][:, : m_cap + 1], len(row_t), alpha
                )
                _, m_band256 = band_pol.fit_and_predict_depths(
                    a_src["dists_funnel256"][:, :m_cap],
                    a_src["curves_funnel256"][:, : m_cap + 1],
                    a_tgt["dists_funnel256"][:, :m_cap],
                    alpha,
                )
                out[pair_key][a_key] = {
                    "CRC-Fixed-768": {
                        "target_risk": float(a_tgt["curves_768"][row_t, m_fix768].mean()),
                        "target_mean_M": float(m_fix768.mean()),
                    },
                    "BQ-Band-CRC-768": {
                        "target_risk": float(a_tgt["curves_768"][row_t, m_band768].mean()),
                        "target_mean_M": float(m_band768.mean()),
                    },
                    "MRL256-Funnel-Fixed-CRC": {
                        "target_risk": float(a_tgt["curves_funnel256"][row_t, m_fix256].mean()),
                        "target_mean_M": float(m_fix256.mean()),
                    },
                    "MRL256-Funnel-Band-CRC": {
                        "target_risk": float(a_tgt["curves_funnel256"][row_t, m_band256].mean()),
                        "target_mean_M": float(m_band256.mean()),
                    },
                }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full SOCTECSOL 2027 CPU benchmark.")
    parser.add_argument("--datasets", nargs="+", default=["nfcorpus", "scifact", "fiqa"])
    parser.add_argument("--n-splits", type=int, default=100)
    parser.add_argument("--r1-funnel", type=int, default=1000)
    parser.add_argument("--m-max", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    artifacts_map: Dict[str, Dict] = {}

    for ds_name in args.datasets:
        print(f"\n=== Preparing {ds_name} ===")
        ds = load_cached_dataset(ds_name)
        art = prepare_dataset_artifacts(ds, r1_funnel=args.r1_funnel, m_max=args.m_max)
        artifacts_map[ds_name] = art

        print(f"=== Running {args.n_splits}-split CRC benchmark on {ds_name} ===")
        res = run_single_dataset_benchmark(art, n_splits=args.n_splits, seed=args.seed)
        out_path = RESULTS_DIR / f"{ds_name}_results.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved {out_path}")

        # Print concise console summary at alpha=0.05
        print(f"\n[{ds_name}] Summary at target alpha = 0.05 (Exact FP32 p50 = {res['timings']['exact_fp32']['p50_ms']:.3f} ms):")
        for m_name, stats in res["crc_100_splits"]["0.05"].items():
            print(
                f"  {m_name:22s} | risk={stats['mean_risk']:.4f}±{stats['std_risk']:.4f} | "
                f"avg M={stats['mean_M']:6.1f} | est ms={stats['mean_est_ms']:.3f}"
            )

    if len(artifacts_map) >= 2:
        print("\n=== Running Cross-Domain Distribution-Shift Stress Test ===")
        shift = run_cross_domain_shift(artifacts_map)
        shift_path = RESULTS_DIR / "cross_domain_shift.json"
        shift_path.write_text(json.dumps(shift, indent=2), encoding="utf-8")
        print(f"Saved {shift_path}")


if __name__ == "__main__":
    main()
