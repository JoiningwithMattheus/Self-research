"""
binary_index.py

Matryoshka binary quantization index with packed uint64 prefixes and dual
CPU backends:
  - Native compiled C kernel (hamming_kernel.dll / .so) using hardware POPCNT
    and O(N + p) counting-bucket top-R selection.
  - Pure NumPy fallback using np.bitwise_count (NumPy >= 2.0).

All single-query latency benchmarks use single-threaded C loops for both
binary Hamming scans and exact float32 dot-product rescoring to guarantee an
apples-to-apples CPU comparison.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
_C_SOURCE = _SRC_DIR / "hamming_kernel.c"
_LIB_EXT = ".dll" if platform.system() == "Windows" else ".so"
_LIB_PATH = _SRC_DIR / f"hamming_kernel{_LIB_EXT}"


def _load_or_compile_native_lib(force_recompile: bool = False) -> Optional[ctypes.CDLL]:
    """Compile hamming_kernel.c with gcc if needed and load via ctypes."""
    needs_build = force_recompile or (not _LIB_PATH.exists())
    if not needs_build and _C_SOURCE.exists():
        needs_build = _C_SOURCE.stat().st_mtime > _LIB_PATH.stat().st_mtime

    if needs_build:
        gcc = shutil.which("gcc")
        if gcc is None or not _C_SOURCE.exists():
            return None
        cmd = [
            gcc,
            "-O3",
            "-march=native",
            "-funroll-loops",
            "-shared",
            "-o",
            str(_LIB_PATH),
            str(_C_SOURCE),
        ]
        if platform.system() != "Windows":
            cmd.insert(1, "-fPIC")
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError:
            return None

    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
    except OSError:
        return None

    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.hamming_scan_all.argtypes = [
        c_u64_p, c_u64_p, ctypes.c_int32, ctypes.c_int32, c_u16_p
    ]
    lib.hamming_scan_all.restype = None

    lib.hamming_top_r.argtypes = [
        c_u64_p, c_u64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u16_p, c_i32_p, c_i32_p, c_u16_p
    ]
    lib.hamming_top_r.restype = None

    lib.hamming_refine_subset.argtypes = [
        c_u64_p, c_u64_p, c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_u16_p
    ]
    lib.hamming_refine_subset.restype = None

    lib.dot_f32_subset.argtypes = [
        c_f32_p, c_f32_p, c_i32_p, ctypes.c_int32, ctypes.c_int32, c_f32_p
    ]
    lib.dot_f32_subset.restype = None

    lib.dot_f32_all.argtypes = [
        c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32, c_f32_p
    ]
    lib.dot_f32_all.restype = None

    return lib


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization returning contiguous float32."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(x32, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray(x32 / norms, dtype=np.float32)


def pack_binary_uint64(vectors: np.ndarray, thresholds: np.ndarray, prefix_dims: int) -> np.ndarray:
    """
    Binarize the first `prefix_dims` dimensions via `vectors[:, :p] > thresholds[:p]`
    and pack into contiguous uint64 words of shape (N, prefix_dims // 64).
    """
    if prefix_dims % 64 != 0:
        raise ValueError(f"prefix_dims must be a multiple of 64, got {prefix_dims}")
    if vectors.shape[1] < prefix_dims:
        raise ValueError(f"vectors dim {vectors.shape[1]} < prefix_dims {prefix_dims}")

    bits = (vectors[:, :prefix_dims] > thresholds[:prefix_dims]).astype(np.uint8)
    packed_bytes = np.packbits(bits, axis=1, bitorder="little")
    packed_u64 = packed_bytes.view(np.uint64)
    return np.ascontiguousarray(packed_u64)


class MatryoshkaBinaryIndex:
    """
    Multi-prefix Matryoshka binary vector index with exact float32 rescoring.
    """

    def __init__(
        self,
        docs_f32: np.ndarray,
        prefixes: Sequence[int] = (64, 128, 256, 512, 768),
        centered: bool = True,
        use_native: bool = True,
    ) -> None:
        self.docs_f32: np.ndarray = l2_normalize(docs_f32)
        self.n_docs, self.dim = self.docs_f32.shape
        self.prefixes: Tuple[int, ...] = tuple(p for p in prefixes if p <= self.dim and p % 64 == 0)
        if not self.prefixes:
            raise ValueError(f"No valid multiple-of-64 prefixes <= {self.dim} in {prefixes}")
        self.centered = centered

        if centered:
            self.thresholds = np.ascontiguousarray(self.docs_f32.mean(axis=0), dtype=np.float32)
        else:
            self.thresholds = np.zeros(self.dim, dtype=np.float32)

        # Store contiguous prefix-specific uint64 matrices for optimal CPU L2/L3 cache locality
        self.docs_bin: Dict[int, np.ndarray] = {
            p: pack_binary_uint64(self.docs_f32, self.thresholds, p)
            for p in self.prefixes
        }

        self._lib = _load_or_compile_native_lib() if use_native else None
        self.backend = "native_c" if self._lib is not None else "numpy"

        # Reusable scratch arrays to avoid per-query allocation jitter during timing
        self._scratch_dists = np.empty(self.n_docs, dtype=np.uint16)
        self._scratch_f32_all = np.empty(self.n_docs, dtype=np.float32)

    def encode_queries(self, queries_f32: np.ndarray) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """Normalize queries and binarize them for all configured Matryoshka prefixes."""
        q_norm = l2_normalize(queries_f32)
        q_bins = {
            p: pack_binary_uint64(q_norm, self.thresholds, p)
            for p in self.prefixes
        }
        return q_norm, q_bins

    def memory_bytes(self, prefix: Optional[int] = None) -> Dict[str, int]:
        """Return exact in-memory byte sizes for float32 vs binary index."""
        fp32_bytes = int(self.docs_f32.nbytes)
        out = {"float32_bytes": fp32_bytes}
        if prefix is not None:
            b_bytes = int(self.docs_bin[prefix].nbytes)
            out[f"binary_{prefix}_bytes"] = b_bytes
            out[f"compression_ratio_{prefix}"] = fp32_bytes // max(b_bytes, 1)
        else:
            for p in self.prefixes:
                out[f"binary_{p}_bytes"] = int(self.docs_bin[p].nbytes)
        return out

    def search_binary_top_r(
        self,
        q_bin: np.ndarray,
        prefix: int,
        R: int,
        force_numpy: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Scan all N docs at `prefix`-bit binary width and return:
          - indices: int32[R] sorted by non-decreasing Hamming distance
          - dists: uint16[R] corresponding Hamming distances
          - hist: int32[prefix + 1] full distance histogram across all N docs
        """
        R = min(int(R), self.n_docs)
        docs_u64 = self.docs_bin[prefix]
        W = docs_u64.shape[1]
        q_u64 = np.ascontiguousarray(q_bin, dtype=np.uint64)

        if self._lib is not None and not force_numpy:
            hist = np.empty(prefix + 1, dtype=np.int32)
            out_idx = np.empty(R, dtype=np.int32)
            out_dists = np.empty(R, dtype=np.uint16)
            self._lib.hamming_top_r(
                docs_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                q_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_int32(self.n_docs),
                ctypes.c_int32(W),
                ctypes.c_int32(R),
                self._scratch_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
            return out_idx, out_dists, hist

        # Pure NumPy fallback (stable sort guarantees identical tie-breaking to C kernel)
        xor = np.bitwise_xor(docs_u64, q_u64)
        dists = np.bitwise_count(xor).sum(axis=1, dtype=np.uint16)
        hist = np.bincount(dists, minlength=prefix + 1).astype(np.int32)
        order = np.argsort(dists, kind="stable")[:R].astype(np.int32)
        return order, dists[order], hist

    def refine_binary_subset(
        self,
        q_bin: np.ndarray,
        prefix: int,
        cand_indices: np.ndarray,
        R2: int,
        force_numpy: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stage-2 binary refinement: recompute `prefix`-bit Hamming distances ONLY on
        `cand_indices` (length R1) and return the top-R2 sorted indices and distances.
        """
        cand = np.ascontiguousarray(cand_indices, dtype=np.int32)
        R1 = int(cand.shape[0])
        R2 = min(int(R2), R1)
        docs_u64 = self.docs_bin[prefix]
        W = docs_u64.shape[1]
        q_u64 = np.ascontiguousarray(q_bin, dtype=np.uint64)

        if self._lib is not None and not force_numpy:
            out_idx = np.empty(R2, dtype=np.int32)
            out_dists = np.empty(R2, dtype=np.uint16)
            self._lib.hamming_refine_subset(
                docs_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                q_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                cand.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(R1),
                ctypes.c_int32(W),
                ctypes.c_int32(R2),
                out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
            return out_idx, out_dists

        xor = np.bitwise_xor(docs_u64[cand], q_u64)
        sub_dists = np.bitwise_count(xor).sum(axis=1, dtype=np.uint16)
        local_order = np.argsort(sub_dists, kind="stable")[:R2]
        return cand[local_order].astype(np.int32), sub_dists[local_order]

    def rescore_f32(
        self,
        q_f32: np.ndarray,
        cand_indices: np.ndarray,
        k: int = 10,
        force_numpy: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Exact float32 dot-product rescoring of `cand_indices` (length M),
        returning the top-k document indices and cosine similarities.
        """
        cand = np.ascontiguousarray(cand_indices, dtype=np.int32)
        M = int(cand.shape[0])
        k = min(int(k), M)
        q32 = np.ascontiguousarray(q_f32, dtype=np.float32)

        if self._lib is not None and not force_numpy:
            scores = np.empty(M, dtype=np.float32)
            self._lib.dot_f32_subset(
                self.docs_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                cand.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(M),
                ctypes.c_int32(self.dim),
                scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        else:
            scores = self.docs_f32[cand] @ q32

        if M > k:
            part = np.argpartition(-scores, k - 1)[:k]
            order = part[np.argsort(-scores[part], kind="stable")]
        else:
            order = np.argsort(-scores, kind="stable")[:k]

        return cand[order].astype(np.int32), scores[order].astype(np.float32)

    def exact_f32_top_k(
        self,
        q_f32: np.ndarray,
        k: int = 10,
        force_numpy: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Single-threaded exact float32 brute-force top-k search (fair CPU baseline)."""
        k = min(int(k), self.n_docs)
        q32 = np.ascontiguousarray(q_f32, dtype=np.float32)

        if self._lib is not None and not force_numpy:
            self._lib.dot_f32_all(
                self.docs_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(self.n_docs),
                ctypes.c_int32(self.dim),
                self._scratch_f32_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            scores = self._scratch_f32_all
        else:
            scores = self.docs_f32 @ q32

        part = np.argpartition(-scores, k - 1)[:k]
        order = part[np.argsort(-scores[part], kind="stable")]
        return order.astype(np.int32), scores[order].astype(np.float32)
