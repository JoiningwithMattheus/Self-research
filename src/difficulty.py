"""
difficulty.py

Zero-extra-model query-difficulty estimators computed solely from coarse
binary Hamming distances and Matryoshka cross-prefix agreement.

Higher score = harder / more ambiguous query requiring deeper float32 rescoring.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def compute_difficulty_features(
    top_dists: np.ndarray,
    prefix_bits: int,
    k: int = 10,
    lookahead_rank: int = 100,
    band_frac: float = 0.03,
    hist: Optional[np.ndarray] = None,
    alt_top_indices: Optional[np.ndarray] = None,
    base_top_indices: Optional[np.ndarray] = None,
    instability_m: int = 20,
) -> Dict[str, float]:
    """
    Compute cheap per-query difficulty signals from sorted coarse Hamming distances.

    Parameters
    ----------
    top_dists : uint16[R]
        Sorted non-decreasing Hamming distances for top-R candidates.
    prefix_bits : int
        Bit width p of the binary prefix used (e.g., 128 or 768).
    k : int
        Target retrieval cutoff (e.g., 10).
    lookahead_rank : int
        Rank r > k used to measure local neighborhood gap (h_(r-1) - h_(k-1)) / p.
    band_frac : float
        Relative Hamming band width delta = max(2, round(band_frac * p)) for tie density.
    hist : optional int32[p + 1]
        Exact full-corpus Hamming distance histogram (allows O(1) exact band count).
    alt_top_indices, base_top_indices : optional int32 arrays
        If provided (e.g., 128-bit vs 256-bit top-m indices), computes cross-prefix
        Matryoshka rank instability in [0, 1].
    """
    R = int(top_dists.shape[0])
    k_idx = min(k - 1, R - 1)
    r_idx = min(lookahead_rank - 1, R - 1)

    h_k = int(top_dists[k_idx])
    h_r = int(top_dists[r_idx])
    h_1 = int(top_dists[0])

    # 1. Inverse normalized boundary gap between rank k and rank r
    rel_gap = (h_r - h_k) / float(prefix_bits)
    gap_inv = 1.0 / (rel_gap + 0.01)

    # 2. Normalized top-k Hamming radius (closer to 0.5 => noisier quantization)
    radius_ratio = h_k / float(prefix_bits)

    # 3. Top-1 to top-k spread (narrow top-k cluster vs broad)
    head_gap = (h_k - h_1) / float(prefix_bits)

    # 4. Boundary tie-density: number of docs with Hamming dist <= h_k + delta
    delta = max(2, int(round(band_frac * prefix_bits)))
    hi = min(prefix_bits, h_k + delta)
    if hist is not None:
        band_count = int(hist[: hi + 1].sum())
    else:
        band_count = int(np.searchsorted(top_dists, hi, side="right"))

    # Log-scaled tie density keeps dynamic range clean across corpus sizes
    tie_density_log = float(np.log1p(band_count))

    feats: Dict[str, float] = {
        "gap_inv": float(gap_inv),
        "neg_gap": float(-rel_gap),
        "radius_ratio": float(radius_ratio),
        "head_gap": float(head_gap),
        "band_count": float(band_count),
        "tie_density_log": tie_density_log,
    }

    # 5. Optional Matryoshka cross-prefix instability (unique to MRL)
    if alt_top_indices is not None and base_top_indices is not None:
        m = min(instability_m, len(alt_top_indices), len(base_top_indices))
        s_base = set(base_top_indices[:m].tolist())
        s_alt = set(alt_top_indices[:m].tolist())
        overlap = len(s_base.intersection(s_alt)) / float(max(m, 1))
        feats["prefix_instability"] = float(1.0 - overlap)

    return feats


def count_within_hamming_band(
    top_dists: np.ndarray,
    k: int,
    band_lambda: float,
    m_max: int,
) -> int:
    """
    Parameter-free Hamming-margin adaptive rescore depth M_lambda(q).

    For integer band b = floor(band_lambda) and fractional interpolation f = band_lambda - b:
      - includes all candidates with dist <= h_(k-1) + b
      - smoothly interpolates fraction f of the next Hamming bucket (dist == h_(k-1) + b + 1)

    Strictly monotonically non-decreasing in `band_lambda` for every query q.
    """
    R = int(top_dists.shape[0])
    cap = min(int(m_max), R)
    if cap <= k:
        return cap

    h_k = int(top_dists[min(k - 1, R - 1)])
    b_int = int(np.floor(band_lambda))
    frac = float(band_lambda - b_int)

    base_count = int(np.searchsorted(top_dists, h_k + b_int, side="right"))
    if frac > 1e-12:
        next_count = int(np.searchsorted(top_dists, h_k + b_int + 1, side="right"))
        extra = int(np.ceil(frac * (next_count - base_count)))
        m = base_count + extra
    else:
        m = base_count

    return int(np.clip(m, k, cap))
