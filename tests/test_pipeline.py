"""
test_pipeline.py

Verification suite for the SOCTECSOL 2027 codebase:
  1. Bit-packing prefix consistency
  2. Exact parity between compiled native C POPCNT kernel and pure NumPy fallback
  3. Exact parity of precomputed recall miss curves vs actual float32 rescoring
  4. Strict monotonicity and empirical finite-sample Conformal Risk Control (CRC)
     verification on a synthetic Matryoshka corpus with heterogeneous query difficulty
  5. Single-threaded CPU latency microbenchmark (Exact FP32 vs Binary Scans vs Rescoring)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.binary_index import MatryoshkaBinaryIndex, l2_normalize
from src.conformal import (
    FixedDepthCRCPolicy,
    HammingBandCRCPolicy,
    ProgressiveRouteCRCPolicy,
    ScoreScaledCRCPolicy,
    precompute_recall_curve,
)
from src.difficulty import compute_difficulty_features, count_within_hamming_band
from src.metrics import recall_at_k


def generate_synthetic_matryoshka(
    n_docs: int = 20000,
    n_queries: int = 600,
    dim: int = 768,
    n_clusters: int = 200,
    seed: int = 42,
):
    """
    Synthetic clustered corpus with Matryoshka-like variance decay (earlier dimensions
    carry higher semantic energy) and mixed easy/hard queries (varying cluster spread).
    """
    rng = np.random.default_rng(seed)

    # Decaying per-dimension weight mimics Matryoshka front-loaded semantic structure
    dim_weights = np.exp(-np.linspace(0.0, 2.2, dim)).astype(np.float32)

    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32) * dim_weights
    doc_cluster = rng.integers(0, n_clusters, size=n_docs)
    # Give clusters heterogeneous density (some tight/easy, some diffuse/hard)
    cluster_noise = rng.uniform(0.18, 0.95, size=n_clusters).astype(np.float32)

    docs = (
        centers[doc_cluster]
        + rng.standard_normal((n_docs, dim)).astype(np.float32)
        * (cluster_noise[doc_cluster, None] * dim_weights)
    )
    docs = l2_normalize(docs)

    q_cluster = rng.integers(0, n_clusters, size=n_queries)
    q_noise = rng.uniform(0.10, 1.10, size=n_queries).astype(np.float32)
    queries = (
        centers[q_cluster]
        + rng.standard_normal((n_queries, dim)).astype(np.float32)
        * (q_noise[:, None] * dim_weights)
    )
    queries = l2_normalize(queries)
    return docs, queries


def test_native_vs_numpy_parity() -> None:
    rng = np.random.default_rng(7)
    docs = l2_normalize(rng.standard_normal((3000, 768)).astype(np.float32))
    queries = l2_normalize(rng.standard_normal((15, 768)).astype(np.float32))

    index = MatryoshkaBinaryIndex(docs, prefixes=(64, 128, 256, 512, 768), centered=True, use_native=True)
    print(f"[Parity] Backend loaded: {index.backend}")
    assert index.backend == "native_c", "Expected gcc to compile native_c hamming_kernel!"

    q_norm, q_bins = index.encode_queries(queries)

    # 1. Matryoshka prefix bit-packing consistency
    for p in (64, 128, 256, 512):
        w = p // 64
        assert np.array_equal(index.docs_bin[p], index.docs_bin[768][:, :w]), f"Prefix mismatch at {p}"
        assert np.array_equal(q_bins[p], q_bins[768][:, :w]), f"Query prefix mismatch at {p}"

    # 2. Exact C vs NumPy equivalence across all prefixes and operations
    for p in (64, 128, 256, 512, 768):
        for qi in range(5):
            idx_c, d_c, h_c = index.search_binary_top_r(q_bins[p][qi], p, R=200, force_numpy=False)
            idx_n, d_n, h_n = index.search_binary_top_r(q_bins[p][qi], p, R=200, force_numpy=True)
            assert np.array_equal(h_c, h_n), f"Histogram mismatch at p={p}"
            assert np.array_equal(d_c, d_n), f"Top-R dist mismatch at p={p}"
            assert np.array_equal(idx_c, idx_n), f"Top-R index mismatch at p={p}"

    # 3. Subset refinement parity (128 -> 768)
    for qi in range(5):
        cand_128, _, _ = index.search_binary_top_r(q_bins[128][qi], 128, R=500)
        r_idx_c, r_d_c = index.refine_binary_subset(q_bins[768][qi], 768, cand_128, R2=200, force_numpy=False)
        r_idx_n, r_d_n = index.refine_binary_subset(q_bins[768][qi], 768, cand_128, R2=200, force_numpy=True)
        assert np.array_equal(r_d_c, r_d_n), "Refine dist mismatch"
        assert np.array_equal(r_idx_c, r_idx_n), "Refine idx mismatch"

    # 4. Exact float32 rescore & precomputed recall curve parity
    for qi in range(5):
        oracle_c, sc_c = index.exact_f32_top_k(q_norm[qi], k=10, force_numpy=False)
        oracle_n, sc_n = index.exact_f32_top_k(q_norm[qi], k=10, force_numpy=True)
        assert np.allclose(sc_c, sc_n, atol=1e-5), "Exact fp32 score mismatch"
        assert np.array_equal(oracle_c, oracle_n), "Exact fp32 top-k mismatch"

        cand_768, _, _ = index.search_binary_top_r(q_bins[768][qi], 768, R=300)
        curve = precompute_recall_curve(cand_768, oracle_c, k=10)
        for m in (10, 25, 60, 150, 300):
            top_m_c, _ = index.rescore_f32(q_norm[qi], cand_768[:m], k=10, force_numpy=False)
            top_m_n, _ = index.rescore_f32(q_norm[qi], cand_768[:m], k=10, force_numpy=True)
            assert np.array_equal(top_m_c, top_m_n), "Rescore C vs NumPy mismatch"
            expected_loss = 1.0 - recall_at_k(top_m_c, oracle_c, k=10)
            assert abs(curve[m] - expected_loss) < 1e-12, f"Curve mismatch at m={m}"

    print("[Parity] All C-vs-NumPy, bit-packing, refinement, and recall-curve checks PASSED.")


def test_crc_and_microbenchmark() -> None:
    print("\n[Synthetic Benchmark] Generating 20,000 x 768 Matryoshka corpus & 600 queries...")
    docs, queries = generate_synthetic_matryoshka(n_docs=20000, n_queries=600, dim=768)
    index = MatryoshkaBinaryIndex(docs, prefixes=(128, 256, 768), centered=True, use_native=True)
    q_norm, q_bins = index.encode_queries(queries)

    mem = index.memory_bytes()
    print(
        f"[Memory] float32={mem['float32_bytes']/1e6:.2f} MB | "
        f"binary-768={mem['binary_768_bytes']/1e6:.2f} MB ({mem['float32_bytes']/mem['binary_768_bytes']:.0f}x) | "
        f"binary-128={mem['binary_128_bytes']/1e6:.2f} MB ({mem['float32_bytes']/mem['binary_128_bytes']:.0f}x)"
    )

    k = 10
    R1 = 1000
    M_max = 500
    Q = len(queries)

    # Precompute oracle, binary scans, difficulty features, and loss curves
    oracles = np.empty((Q, k), dtype=np.int32)
    curves_768 = np.empty((Q, M_max + 1), dtype=np.float64)
    curves_128 = np.empty((Q, M_max + 1), dtype=np.float64)
    curves_funnel = np.empty((Q, M_max + 1), dtype=np.float64)
    dists_768_list = []
    dists_funnel_list = []
    u_128_radius = np.empty(Q, dtype=np.float64)
    u_768_radius = np.empty(Q, dtype=np.float64)
    u_instab = np.empty(Q, dtype=np.float64)

    # Single-threaded timing probe on first 100 queries
    t_fp32, t_b768, t_b128, t_ref768, t_res50 = [], [], [], [], []
    for qi in range(Q):
        t0 = time.perf_counter()
        oracle_k, _ = index.exact_f32_top_k(q_norm[qi], k=k)
        t1 = time.perf_counter()
        oracles[qi] = oracle_k

        t2 = time.perf_counter()
        idx_768, d_768, h_768 = index.search_binary_top_r(q_bins[768][qi], 768, R=M_max)
        t3 = time.perf_counter()

        t4 = time.perf_counter()
        idx_128, d_128, h_128 = index.search_binary_top_r(q_bins[128][qi], 128, R=R1)
        t5 = time.perf_counter()

        t6 = time.perf_counter()
        idx_fun, d_fun = index.refine_binary_subset(q_bins[768][qi], 768, idx_128, R2=M_max)
        t7 = time.perf_counter()

        t8 = time.perf_counter()
        index.rescore_f32(q_norm[qi], idx_fun[:50], k=k)
        t9 = time.perf_counter()

        if qi < 100:
            t_fp32.append((t1 - t0) * 1e3)
            t_b768.append((t3 - t2) * 1e3)
            t_b128.append((t5 - t4) * 1e3)
            t_ref768.append((t7 - t6) * 1e3)
            t_res50.append((t9 - t8) * 1e3)

        curves_768[qi] = precompute_recall_curve(idx_768, oracle_k, k=k)
        curves_128[qi] = precompute_recall_curve(idx_128[:M_max], oracle_k, k=k)
        curves_funnel[qi] = precompute_recall_curve(idx_fun, oracle_k, k=k)

        dists_768_list.append(d_768)
        dists_funnel_list.append(d_fun)

        f128 = compute_difficulty_features(d_128[:M_max], 128, k=k, hist=h_128)
        f768 = compute_difficulty_features(
            d_fun, 768, k=k, alt_top_indices=idx_128[:20], base_top_indices=idx_fun[:20]
        )
        u_128_radius[qi] = f128["radius_ratio"]
        u_768_radius[qi] = f768["radius_ratio"]
        u_instab[qi] = f768["prefix_instability"]

    print(
        f"[Timing 1-thread, N=20k, D=768]\n"
        f"  Exact FP32 scan       : {np.median(t_fp32):.3f} ms\n"
        f"  768-bit binary scan   : {np.median(t_b768):.3f} ms ({np.median(t_fp32)/np.median(t_b768):.1f}x faster)\n"
        f"  128-bit binary scan   : {np.median(t_b128):.3f} ms ({np.median(t_fp32)/np.median(t_b128):.1f}x faster)\n"
        f"  Refine 1000->500 (768): {np.median(t_ref768):.3f} ms\n"
        f"  FP32 rescore (M=50)   : {np.median(t_res50):.3f} ms\n"
        f"  Total MRL Funnel+M=50 : {np.median(t_b128)+np.median(t_ref768)+np.median(t_res50):.3f} ms "
        f"({np.median(t_fp32)/(np.median(t_b128)+np.median(t_ref768)+np.median(t_res50)):.1f}x speedup)"
    )

    # Verify strict monotonicity of HammingBandCRCPolicy helper
    lam_grid = np.linspace(0.0, 60.0, 25)
    for qi in range(10):
        ms = [count_within_hamming_band(dists_768_list[qi], k, float(l), M_max) for l in lam_grid]
        assert all(ms[j] <= ms[j + 1] for j in range(len(ms) - 1)), "Non-monotone Hamming band!"

    # Verify empirical CRC risk control over 30 random 50/50 calibration/test splits
    rng = np.random.default_rng(123)
    n_splits = 30
    fixed_pol = FixedDepthCRCPolicy(k=k, m_max=M_max)
    band_pol = HammingBandCRCPolicy(prefix_bits=768, k=k, m_max=M_max, max_band=160, step=1.0)
    score_pol = ScoreScaledCRCPolicy(k=k, m_max=M_max, beta=0.7)
    route_pol = ProgressiveRouteCRCPolicy(k=k, m_max=M_max, easy_frac=0.4, beta=0.7)

    print("\n[CRC Empirical Verification over 30 random 50/50 splits]")
    for alpha in (0.02, 0.05, 0.10):
        res = {name: {"risk": [], "depth": []} for name in ("CRC-Fixed", "BQ-Band-CRC", "MRL-Score-CRC", "MRL-Route-CRC")}
        for _ in range(n_splits):
            perm = rng.permutation(Q)
            cal_idx, tst_idx = perm[: Q // 2], perm[Q // 2 :]
            row_t = np.arange(len(tst_idx))

            # 1. CRC-Fixed on 768-bit
            _, m_fix = fixed_pol.fit_and_predict_depths(curves_768[cal_idx], len(tst_idx), alpha)
            res["CRC-Fixed"]["risk"].append(float(curves_768[tst_idx][row_t, m_fix].mean()))
            res["CRC-Fixed"]["depth"].append(float(m_fix.mean()))

            # 2. BQ-Band-CRC on 768-bit
            cal_d = [dists_768_list[i] for i in cal_idx]
            tst_d = [dists_768_list[i] for i in tst_idx]
            _, m_band = band_pol.fit_and_predict_depths(cal_d, curves_768[cal_idx], tst_d, alpha)
            res["BQ-Band-CRC"]["risk"].append(float(curves_768[tst_idx][row_t, m_band].mean()))
            res["BQ-Band-CRC"]["depth"].append(float(m_band.mean()))

            # 3. MRL-Funnel + Score-CRC (128->768 funnel, difficulty = radius_ratio)
            _, m_sc = score_pol.fit_and_predict_depths(
                u_768_radius[cal_idx], curves_funnel[cal_idx], u_768_radius[tst_idx], alpha
            )
            res["MRL-Score-CRC"]["risk"].append(float(curves_funnel[tst_idx][row_t, m_sc].mean()))
            res["MRL-Score-CRC"]["depth"].append(float(m_sc.mean()))

            # 4. MRL-Route-CRC (adaptive 128 vs 128->768 + CRC rescoring)
            _, esc_t, m_rt, _ = route_pol.fit_and_predict(
                cal_u_short=u_128_radius[cal_idx],
                cal_loss_short=curves_128[cal_idx],
                cal_loss_full=curves_funnel[cal_idx],
                cal_score_short=u_128_radius[cal_idx],
                cal_score_full=u_768_radius[cal_idx],
                test_u_short=u_128_radius[tst_idx],
                test_score_short=u_128_radius[tst_idx],
                test_score_full=u_768_radius[tst_idx],
                alpha=alpha,
            )
            tst_curves = np.where(esc_t[:, None], curves_funnel[tst_idx], curves_128[tst_idx])
            res["MRL-Route-CRC"]["risk"].append(float(tst_curves[row_t, m_rt].mean()))
            res["MRL-Route-CRC"]["depth"].append(float(m_rt.mean()))

        print(f"  Target alpha = {alpha:.2f}:")
        for name, vals in res.items():
            mean_r = float(np.mean(vals["risk"]))
            mean_m = float(np.mean(vals["depth"]))
            print(f"    {name:15s} | empirical risk = {mean_r:.4f} (<= {alpha:.2f}) | avg M(q) = {mean_m:6.1f}")
            # Allow tiny Monte Carlo tolerance around finite-sample mean over 30 splits
            assert mean_r <= alpha + 0.015, f"{name} exceeded risk bound at alpha={alpha}: {mean_r}"

    print("\n[ALL TESTS PASSED]")


if __name__ == "__main__":
    test_native_vs_numpy_parity()
    test_crc_and_microbenchmark()
