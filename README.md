# SOCTECSOL 2027 — Progressive Matryoshka Binary Prefixes + Conformal Query-Adaptive Rescoring on CPU

Codebase and reproducible experiments for the **15th Student Research Conference (*SOCIETY. TECHNOLOGY. SOLUTIONS. 2027*, Vidzeme University of Applied Sciences, Latvia)**, track: *Data Mining and Artificial Intelligence*.

## Research Question
Can combining **progressive Matryoshka binary prefixes** (128-bit → 768-bit bitwise Hamming search) with **Conformal Risk Control (CRC)** over cheap binary query-difficulty signals cut CPU vector-search rescoring latency compared to fixed-depth binary rescoring, while maintaining finite-sample Recall@10 risk guarantees (`E[1 - Recall@10] <= alpha`)?

## Project Structure
- `src/hamming_kernel.c`: Native C (`-O3 -march=native`) hardware `__builtin_popcountll` kernel with `O(N + p)` counting-bucket top-R selection and single-threaded `float32` dot-product rescorer for fair CPU latency measurements.
- `src/binary_index.py`: Mean-centered `uint64` Matryoshka bit-packing, native C / NumPy dual-backend search, and exact `float32` oracle/rescorer.
- `src/difficulty.py`: Zero-model query-difficulty estimators computed from coarse Hamming distances (boundary gap, boundary tie-density, top-k radius ratio, cross-prefix instability).
- `src/conformal.py`: Exact finite-sample Conformal Risk Control (Angelopoulos et al., 2024) implementing `CRC-Fixed`, `BQ-Band-CRC`, `BQ-Score-CRC`, `MRL-Funnel-CRC`, and `MRL-Route-CRC`.
- `src/metrics.py`: Exact Recall@k, BEIR human-relevance nDCG@k / MRR@k, memory footprint, and p50/p95 CPU latency reporting.
- `src/encode_beir.py`: Downloads BEIR benchmarks (`NFCorpus`, `SciFact`, `FiQA`) and caches `nomic-embed-text-v1.5` Matryoshka embeddings to `data/`.
- `experiments/run_benchmark.py`: Runs controlled benchmarks across 100 random calibration/test splits + cross-domain shift ablations.
- `experiments/make_figures.py`: Generates publication-ready Figure 1 (Pareto frontier) and Figure 2 (CRC validation & adaptive depth histogram).
- `tests/test_pipeline.py`: Unit tests verifying bit-packing, C vs. NumPy exact equivalence, CRC monotonicity, and empirical finite-sample risk control.

## Quickstart

All dependencies are already installed in the isolated virtual environment `soctecsol2027\.venv` (avoid global `pip`, which touches unrelated system packages).

Activate the virtual environment first in PowerShell (from `e:\Downloads\ExtendedAbstract\soctecsol2027`):
```powershell
.\.venv\Scripts\Activate.ps1
```
*(Or invoke `.\.venv\Scripts\python.exe` directly without activating.)*

1. Run unit tests & synthetic CPU benchmark:
   ```powershell
   .\.venv\Scripts\python.exe tests/test_pipeline.py
   ```
2. (Already done for `nfcorpus`, `scifact`, `arguana`) Download & encode additional BEIR benchmarks (with 1,024-doc checkpointing):
   ```powershell
   .\.venv\Scripts\python.exe -u src/encode_beir.py --datasets fiqa
   ```
3. Run the 100-split CPU benchmark & cross-domain shift matrix:
   ```powershell
   .\.venv\Scripts\python.exe -u experiments/run_benchmark.py --datasets nfcorpus scifact arguana
   ```
4. Regenerate Figure 1 & Figure 2:
   ```powershell
   .\.venv\Scripts\python.exe experiments/make_figures.py --datasets nfcorpus scifact arguana --focus nfcorpus
   ```

