"""
conformal.py

Exact finite-sample Conformal Risk Control (Angelopoulos et al., ICLR 2024)
applied to adaptive float32 rescoring depth and progressive Matryoshka binary
prefix cascades.

Key theorem (Angelopoulos et al., 2024, Theorem 1):
Let L_i(lambda) in [0, B] be monotonically non-increasing in lambda for i=1..n
exchangeable calibration queries. Choosing

    lambda_hat = inf { lambda in Lambda : (n / (n + 1)) * R_hat_n(lambda) + B / (n + 1) <= alpha }

guarantees E[L_{n+1}(lambda_hat)] <= alpha for an unseen exchangeable test query.

Here L_i(lambda) = 1 - Recall@k(C_lambda(q_i)) in [0, 1] (B = 1). Because exact
float32 rescoring of candidate set C_lambda(q_i) retains every true top-k item
contained in C_lambda(q_i), nested candidate expansion (lambda_1 <= lambda_2 =>
C_{lambda_1}(q) subseteq C_{lambda_2}(q)) guarantees strict monotonicity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .difficulty import count_within_hamming_band


@dataclass
class CRCResult:
    lambda_hat: float
    alpha: float
    cal_empirical_risk: float
    cal_finite_sample_bound: float
    saturated: bool


def calibrate_crc(
    losses_matrix: np.ndarray,
    lambdas: np.ndarray,
    alpha: float,
    B: float = 1.0,
) -> CRCResult:
    """
    Solve the exact finite-sample Conformal Risk Control optimization over a
    sorted grid of lambdas where losses_matrix[i, j] = L_i(lambdas[j]) is
    monotonically non-increasing in j.

    Parameters
    ----------
    losses_matrix : float64[n_cal, n_lambdas]
        Per-query recall miss losses in [0, B].
    lambdas : float64[n_lambdas]
        Sorted candidate threshold grid (non-decreasing).
    alpha : float
        Target expected risk level (e.g., 0.01, 0.02, 0.05, 0.10).
    B : float
        Upper bound on per-query loss (1.0 for 1 - Recall@k).
    """
    n_cal, n_grid = losses_matrix.shape
    if n_cal == 0:
        raise ValueError("Calibration set cannot be empty.")

    emp_risks = losses_matrix.mean(axis=0)
    upper_bounds = (n_cal / (n_cal + 1.0)) * emp_risks + (B / (n_cal + 1.0))

    valid = np.where(upper_bounds <= alpha + 1e-12)[0]
    if valid.size > 0:
        idx = int(valid[0])
        return CRCResult(
            lambda_hat=float(lambdas[idx]),
            alpha=float(alpha),
            cal_empirical_risk=float(emp_risks[idx]),
            cal_finite_sample_bound=float(upper_bounds[idx]),
            saturated=False,
        )

    # Fallback: largest lambda in grid (maximum safety when alpha < B / (n + 1) or M_max ceiling)
    idx = n_grid - 1
    return CRCResult(
        lambda_hat=float(lambdas[idx]),
        alpha=float(alpha),
        cal_empirical_risk=float(emp_risks[idx]),
        cal_finite_sample_bound=float(upper_bounds[idx]),
        saturated=True,
    )


def precompute_recall_curve(
    cand_indices: np.ndarray,
    oracle_top_k: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """
    For a single query's fixed ranked candidate list `cand_indices` (length R)
    and exact float32 oracle top-k set `oracle_top_k` (length k), compute
    `miss_loss[m]` for every rescore depth m in 0..R, where:
      miss_loss[m] = 1 - |oracle_top_k intersect cand_indices[:m]| / k.

    Because exact float32 rescoring of `cand_indices[:m]` preserves every oracle
    element inside the first m candidates, this vector gives exact 1 - Recall@k
    in O(1) lookup for any depth m.
    """
    R = int(cand_indices.shape[0])
    oracle_set = set(oracle_top_k[:k].tolist())
    hits = np.zeros(R + 1, dtype=np.int32)
    running = 0
    for pos in range(R):
        if int(cand_indices[pos]) in oracle_set:
            running += 1
        hits[pos + 1] = running
    return 1.0 - (hits.astype(np.float64) / float(k))


def minimum_required_depth(
    cand_indices: np.ndarray,
    oracle_top_k: np.ndarray,
    k: int = 10,
    target_recall: float = 1.0,
) -> int:
    """
    Return the smallest rescore depth m >= k achieving Recall@k >= target_recall
    (or len(cand_indices) if not reached within the pool).
    """
    losses = precompute_recall_curve(cand_indices, oracle_top_k, k=k)
    max_loss = 1.0 - target_recall + 1e-12
    idx = np.where(losses[k:] <= max_loss)[0]
    if idx.size == 0:
        return int(cand_indices.shape[0])
    return int(k + idx[0])


# ---------------------------------------------------------------------------
# Policies mapping (query data, lambda) -> per-query rescore depth M_lambda(q)
# ---------------------------------------------------------------------------

class FixedDepthCRCPolicy:
    """Strongest fixed-depth baseline: M_lambda(q) = lambda calibrated via CRC."""

    def __init__(self, k: int = 10, m_max: int = 500) -> None:
        self.k = int(k)
        self.m_max = int(m_max)
        self.lambdas = np.arange(self.k, self.m_max + 1, dtype=np.float64)

    def fit_and_predict_depths(
        self,
        cal_loss_curves: np.ndarray,
        n_test: int,
        alpha: float,
    ) -> Tuple[CRCResult, np.ndarray]:
        # cal_loss_curves: [n_cal, R + 1]
        grid_idx = self.lambdas.astype(np.int32)
        losses_mat = cal_loss_curves[:, grid_idx]
        crc = calibrate_crc(losses_mat, self.lambdas, alpha=alpha, B=1.0)
        depths_test = np.full(n_test, int(round(crc.lambda_hat)), dtype=np.int32)
        return crc, depths_test


class HammingBandCRCPolicy:
    """
    Parameter-free Hamming-margin adaptive CRC policy:
      M_lambda(q) = clip(count{i : h_p(q, i) <= h_(k-1) + lambda}, k, m_max)
    with fractional tie-step interpolation across discrete Hamming buckets.
    """

    def __init__(
        self,
        prefix_bits: int,
        k: int = 10,
        m_max: int = 500,
        max_band: Optional[int] = None,
        step: float = 0.25,
    ) -> None:
        self.prefix_bits = int(prefix_bits)
        self.k = int(k)
        self.m_max = int(m_max)
        hi = max_band if max_band is not None else max(16, int(round(0.25 * prefix_bits)))
        n_steps = int(round(hi / step)) + 1
        self.lambdas = np.linspace(0.0, float(hi), n_steps, dtype=np.float64)

    def precompute_depth_matrix(self, dists_matrix: np.ndarray) -> np.ndarray:
        """
        Precompute M_lambda(q) for all queries Q and all grid lambdas G once:
        returns int32[Q, G]. Strictly identical to per-query count_within_hamming_band.
        """
        dists = np.asarray(dists_matrix)
        Q, R = dists.shape
        cap = min(self.m_max, R)
        G = len(self.lambdas)
        out = np.empty((Q, G), dtype=np.int32)
        if cap <= self.k:
            out.fill(cap)
            return out

        h_k = dists[:, min(self.k - 1, R - 1)].astype(np.int32)
        int_bands = np.unique(np.floor(self.lambdas).astype(np.int32))
        max_b = int(int_bands[-1]) + 1

        # Compute base counts for every integer offset b in 0..max_b once per query
        counts_by_b = np.empty((Q, max_b + 1), dtype=np.int32)
        for q in range(Q):
            thresholds = h_k[q] + np.arange(max_b + 1, dtype=np.int32)
            counts_by_b[q] = np.searchsorted(dists[q], thresholds, side="right")

        for j, lam in enumerate(self.lambdas):
            b_int = int(np.floor(lam))
            frac = float(lam - b_int)
            base_c = counts_by_b[:, b_int]
            if frac > 1e-12:
                next_c = counts_by_b[:, b_int + 1]
                m = base_c + np.ceil(frac * (next_c - base_c)).astype(np.int32)
            else:
                m = base_c
            out[:, j] = np.clip(m, self.k, cap)
        return out

    def fit_and_predict_from_precomputed(
        self,
        depth_matrix: np.ndarray,
        loss_curves: np.ndarray,
        cal_idx: np.ndarray,
        tst_idx: np.ndarray,
        alpha: float,
    ) -> Tuple[CRCResult, np.ndarray]:
        """O(n_cal * G) vectorized CRC calibration using precomputed depth_matrix[Q, G]."""
        cal_depths = depth_matrix[cal_idx]
        cal_curves = loss_curves[cal_idx]
        row_ids = np.arange(len(cal_idx))[:, None]
        losses_mat = cal_curves[row_ids, cal_depths]
        crc = calibrate_crc(losses_mat, self.lambdas, alpha=alpha, B=1.0)
        best_j = int(np.argmin(np.abs(self.lambdas - crc.lambda_hat)))
        depths_test = depth_matrix[tst_idx, best_j].copy()
        return crc, depths_test

    def _depths_for_dists(self, dists_list: Sequence[np.ndarray], lam: float) -> np.ndarray:
        return np.array(
            [count_within_hamming_band(d, self.k, lam, self.m_max) for d in dists_list],
            dtype=np.int32,
        )

    def fit_and_predict_depths(
        self,
        cal_dists: Sequence[np.ndarray],
        cal_loss_curves: np.ndarray,
        test_dists: Sequence[np.ndarray],
        alpha: float,
    ) -> Tuple[CRCResult, np.ndarray]:
        cal_depth_mat = self.precompute_depth_matrix(np.asarray(cal_dists))
        row_ids = np.arange(len(cal_dists))[:, None]
        losses_mat = cal_loss_curves[row_ids, cal_depth_mat]
        crc = calibrate_crc(losses_mat, self.lambdas, alpha=alpha, B=1.0)
        depths_test = self._depths_for_dists(test_dists, crc.lambda_hat)
        return crc, depths_test


class ScoreScaledCRCPolicy:
    """
    Difficulty-scaled adaptive CRC policy:
      w(q) = exp(beta * z(q))   where z(q) is standardized strictly on cal_scores
      M_lambda(q) = clip(ceil(k + lambda * w(q)), k, m_max)

    Strictly non-decreasing in lambda for every query q since w(q) > 0.
    """

    def __init__(
        self,
        k: int = 10,
        m_max: int = 500,
        beta: float = 0.6,
        z_clip: float = 2.5,
        n_grid: int = 400,
    ) -> None:
        self.k = int(k)
        self.m_max = int(m_max)
        self.beta = float(beta)
        self.z_clip = float(z_clip)
        self.n_grid = int(n_grid)

    def _compute_weights(
        self, cal_scores: np.ndarray, test_scores: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        mu = float(np.mean(cal_scores))
        sd = float(np.std(cal_scores))
        if sd < 1e-12:
            return np.ones_like(cal_scores, dtype=np.float64), np.ones_like(test_scores, dtype=np.float64)
        z_cal = np.clip((cal_scores - mu) / sd, -self.z_clip, self.z_clip)
        z_test = np.clip((test_scores - mu) / sd, -self.z_clip, self.z_clip)
        return np.exp(self.beta * z_cal), np.exp(self.beta * z_test)

    def fit_and_predict_depths(
        self,
        cal_scores: np.ndarray,
        cal_loss_curves: np.ndarray,
        test_scores: np.ndarray,
        alpha: float,
        dev_frac: float = 0.2,
    ) -> Tuple[CRCResult, np.ndarray]:
        n_total = cal_loss_curves.shape[0]
        if dev_frac > 0.0 and n_total >= 50:
            n_dev = max(10, int(round(dev_frac * n_total)))
            dev_scores = cal_scores[:n_dev]
            crc_scores = cal_scores[n_dev:]
            crc_curves = cal_loss_curves[n_dev:]
        else:
            dev_scores = cal_scores
            crc_scores = cal_scores
            crc_curves = cal_loss_curves

        mu = float(np.mean(dev_scores))
        sd = float(np.std(dev_scores))
        if sd < 1e-12:
            w_crc = np.ones_like(crc_scores, dtype=np.float64)
            w_test = np.ones_like(test_scores, dtype=np.float64)
        else:
            z_crc = np.clip((crc_scores - mu) / sd, -self.z_clip, self.z_clip)
            z_test = np.clip((test_scores - mu) / sd, -self.z_clip, self.z_clip)
            w_crc = np.exp(self.beta * z_crc)
            w_test = np.exp(self.beta * z_test)

        min_w = max(float(np.min(w_crc)), 1e-3)
        max_lam = float(self.m_max - self.k) / min_w
        # Dense geometric + linear grid so small and large depths are both resolved cleanly
        lambdas = np.unique(
            np.concatenate([
                np.array([0.0]),
                np.geomspace(0.5, max(max_lam, 1.0), self.n_grid - 1),
            ])
        )

        n_crc = crc_curves.shape[0]
        row_ids = np.arange(n_crc)[:, None]
        m_mat = np.clip(
            np.ceil(self.k + w_crc[:, None] * lambdas[None, :]), self.k, self.m_max
        ).astype(np.int32)
        losses_mat = crc_curves[row_ids, m_mat]

        crc = calibrate_crc(losses_mat, lambdas, alpha=alpha, B=1.0)
        depths_test = np.clip(
            np.ceil(self.k + crc.lambda_hat * w_test), self.k, self.m_max
        ).astype(np.int32)
        return crc, depths_test


class ProgressiveRouteCRCPolicy:
    """
    Joint Progressive Matryoshka Prefix Routing + Conformal Query-Adaptive Rescoring
    (MRL-Route-CRC):

      1. Stage 1 scans all N docs at short prefix p_short (e.g., 128-bit) and computes
         cheap query difficulty u_short(q).
      2. A routing threshold tau_route is fixed at the `easy_frac` quantile of u_short
         on a separate routing/dev split (or passed as a fixed deterministic rule).
         - Easy queries (u_short(q) <= tau_route): STAY on cheap p_short ranking (skip
           Stage-2 768-bit refinement completely) and run CRC-calibrated float32 rescoring.
         - Hard queries (u_short(q) > tau_route): ESCALATE top-R1 candidates to p_full
           (768-bit) binary refinement, then run CRC-calibrated float32 rescoring.
      3. Because the per-query ranking is fixed before CRC solves for lambda, nested
         rescoring depths M_lambda(q) remain 100% strictly monotone in lambda, preserving
         exact finite-sample risk control E[1 - Recall@k] <= alpha.
    """

    def __init__(
        self,
        k: int = 10,
        m_max: int = 500,
        easy_frac: float = 0.5,
        beta: float = 0.6,
        z_clip: float = 2.5,
        n_grid: int = 400,
    ) -> None:
        self.k = int(k)
        self.m_max = int(m_max)
        self.easy_frac = float(easy_frac)
        self.beta = float(beta)
        self.z_clip = float(z_clip)
        self.n_grid = int(n_grid)

    def fit_and_predict(
        self,
        cal_u_short: np.ndarray,
        cal_loss_short: np.ndarray,
        cal_loss_full: np.ndarray,
        cal_score_short: np.ndarray,
        cal_score_full: np.ndarray,
        test_u_short: np.ndarray,
        test_score_short: np.ndarray,
        test_score_full: np.ndarray,
        alpha: float,
        dev_frac_for_routing: float = 0.25,
    ) -> Tuple[CRCResult, np.ndarray, np.ndarray, float]:
        """
        Split calibration set cleanly into:
          - routing/standardization fold (`dev_frac_for_routing`) to fix tau_route & z-stats
            with ZERO leakage into the conformal calibration fold
          - pure conformal fold (`1 - dev_frac_for_routing`) to solve exact CRC lambda_hat.

        Returns
        -------
        crc : CRCResult
        test_escalate : bool[n_test] (True => escalated to p_full binary refinement)
        test_depths : int32[n_test] (per-query float32 rescore depth M(q))
        tau_route : float
        """
        n_total = len(cal_u_short)
        n_dev = max(20, int(round(dev_frac_for_routing * n_total)))
        if n_dev >= n_total - 20:
            n_dev = max(1, n_total // 4)

        dev_slice = slice(0, n_dev)
        crc_slice = slice(n_dev, n_total)

        # 1. Fix routing threshold tau_route strictly on dev fold
        if self.easy_frac <= 0.0:
            tau_route = -np.inf
        elif self.easy_frac >= 1.0:
            tau_route = np.inf
        else:
            tau_route = float(np.quantile(cal_u_short[dev_slice], self.easy_frac))

        dev_esc = cal_u_short[dev_slice] > tau_route
        crc_esc = cal_u_short[crc_slice] > tau_route
        test_esc = test_u_short > tau_route

        # 2. Pick active difficulty score & standardize per route strictly on dev fold
        def _std_weights(dev_vals: np.ndarray, crc_vals: np.ndarray, tst_vals: np.ndarray):
            if dev_vals.size < 2:
                return np.ones_like(crc_vals), np.ones_like(tst_vals)
            mu = float(np.mean(dev_vals))
            sd = float(np.std(dev_vals))
            if sd < 1e-12:
                return np.ones_like(crc_vals), np.ones_like(tst_vals)
            zc = np.clip((crc_vals - mu) / sd, -self.z_clip, self.z_clip)
            zt = np.clip((tst_vals - mu) / sd, -self.z_clip, self.z_clip)
            return np.exp(self.beta * zc), np.exp(self.beta * zt)

        w_crc = np.ones(n_total - n_dev, dtype=np.float64)
        w_test = np.ones(len(test_u_short), dtype=np.float64)

        # Easy route weights
        if np.any(~crc_esc) or np.any(~test_esc):
            w_c_e, w_t_e = _std_weights(
                cal_score_short[dev_slice][~dev_esc],
                cal_score_short[crc_slice][~crc_esc],
                test_score_short[~test_esc],
            )
            w_crc[~crc_esc] = w_c_e
            w_test[~test_esc] = w_t_e

        # Hard (escalated) route weights
        if np.any(crc_esc) or np.any(test_esc):
            w_c_h, w_t_h = _std_weights(
                cal_score_full[dev_slice][dev_esc],
                cal_score_full[crc_slice][crc_esc],
                test_score_full[test_esc],
            )
            w_crc[crc_esc] = w_c_h
            w_test[test_esc] = w_t_h

        # 3. Assemble active loss curves on pure conformal fold
        crc_curves = np.where(
            crc_esc[:, None],
            cal_loss_full[crc_slice],
            cal_loss_short[crc_slice],
        )

        # 4. Exact Conformal Risk Control over scalar lambda
        min_w = max(float(np.min(w_crc)), 1e-3)
        max_lam = float(self.m_max - self.k) / min_w
        lambdas = np.unique(
            np.concatenate([
                np.array([0.0]),
                np.geomspace(0.5, max(max_lam, 1.0), self.n_grid - 1),
            ])
        )

        n_crc = crc_curves.shape[0]
        row_ids = np.arange(n_crc)[:, None]
        m_mat = np.clip(
            np.ceil(self.k + w_crc[:, None] * lambdas[None, :]), self.k, self.m_max
        ).astype(np.int32)
        losses_mat = crc_curves[row_ids, m_mat]

        crc = calibrate_crc(losses_mat, lambdas, alpha=alpha, B=1.0)
        test_depths = np.clip(
            np.ceil(self.k + crc.lambda_hat * w_test), self.k, self.m_max
        ).astype(np.int32)
        return crc, test_esc, test_depths, tau_route

class OnlineBandController:
    def __init__(
        self,
        init_lam: float,
        alpha: float = 0.05,
        eta: float = 25.0,
        k: int = 10,
        m_max: int = 500,
        lam_max: float = 200.0) -> None: self.lam = float(init_lam)
    
    def reset(self) -> None:
        self.lam = self.init_lam
        
        