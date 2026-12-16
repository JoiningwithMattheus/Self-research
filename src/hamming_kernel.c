/*
 * hamming_kernel.c
 *
 * Single-threaded native C kernels for fair CPU latency benchmarking of:
 *   1. Packed uint64 Matryoshka binary Hamming scan (hardware POPCNT)
 *   2. Exact O(N + p) counting-bucket top-R candidate selection
 *   3. Subset binary Hamming refinement (e.g., 128-bit -> 768-bit stage 2)
 *   4. Single-threaded exact float32 dot-product rescoring & brute-force oracle
 *
 * Compile on Windows (MinGW gcc):
 *   gcc -O3 -march=native -shared -o hamming_kernel.dll hamming_kernel.c
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static inline int32_t popcnt64(uint64_t x) {
    return (int32_t)__builtin_popcountll(x);
}

/* Compute Hamming distances between 1 query (W uint64 words) and N docs (N x W row-major). */
API void hamming_scan_all(
    const uint64_t *docs,
    const uint64_t *query,
    int32_t N,
    int32_t W,
    uint16_t *out_dists
) {
    if (W == 1) {
        const uint64_t q0 = query[0];
        for (int32_t i = 0; i < N; ++i) {
            out_dists[i] = (uint16_t)popcnt64(docs[i] ^ q0);
        }
    } else if (W == 2) {
        const uint64_t q0 = query[0];
        const uint64_t q1 = query[1];
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t *d = docs + ((size_t)i << 1);
            out_dists[i] = (uint16_t)(popcnt64(d[0] ^ q0) + popcnt64(d[1] ^ q1));
        }
    } else if (W == 4) {
        const uint64_t q0 = query[0];
        const uint64_t q1 = query[1];
        const uint64_t q2 = query[2];
        const uint64_t q3 = query[3];
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t *d = docs + ((size_t)i << 2);
            out_dists[i] = (uint16_t)(
                popcnt64(d[0] ^ q0) + popcnt64(d[1] ^ q1) +
                popcnt64(d[2] ^ q2) + popcnt64(d[3] ^ q3)
            );
        }
    } else if (W == 8) {
        const uint64_t q0 = query[0], q1 = query[1], q2 = query[2], q3 = query[3];
        const uint64_t q4 = query[4], q5 = query[5], q6 = query[6], q7 = query[7];
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t *d = docs + ((size_t)i << 3);
            out_dists[i] = (uint16_t)(
                popcnt64(d[0] ^ q0) + popcnt64(d[1] ^ q1) +
                popcnt64(d[2] ^ q2) + popcnt64(d[3] ^ q3) +
                popcnt64(d[4] ^ q4) + popcnt64(d[5] ^ q5) +
                popcnt64(d[6] ^ q6) + popcnt64(d[7] ^ q7)
            );
        }
    } else if (W == 12) {
        const uint64_t q0 = query[0], q1 = query[1], q2 = query[2], q3 = query[3];
        const uint64_t q4 = query[4], q5 = query[5], q6 = query[6], q7 = query[7];
        const uint64_t q8 = query[8], q9 = query[9], q10 = query[10], q11 = query[11];
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t *d = docs + (size_t)i * 12;
            out_dists[i] = (uint16_t)(
                popcnt64(d[0] ^ q0) + popcnt64(d[1] ^ q1) +
                popcnt64(d[2] ^ q2) + popcnt64(d[3] ^ q3) +
                popcnt64(d[4] ^ q4) + popcnt64(d[5] ^ q5) +
                popcnt64(d[6] ^ q6) + popcnt64(d[7] ^ q7) +
                popcnt64(d[8] ^ q8) + popcnt64(d[9] ^ q9) +
                popcnt64(d[10] ^ q10) + popcnt64(d[11] ^ q11)
            );
        }
    } else {
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t *d = docs + (size_t)i * (size_t)W;
            int32_t s = 0;
            for (int32_t w = 0; w < W; ++w) {
                s += popcnt64(d[w] ^ query[w]);
            }
            out_dists[i] = (uint16_t)s;
        }
    }
}

/*
 * Exact O(N + p) top-R selection using integer Hamming buckets (0 .. max_dist).
 * Returns top-R doc indices sorted by non-decreasing Hamming distance (deterministic
 * index tie-breaking), their distances, AND the full distance histogram (length max_dist+1).
 */
API void hamming_top_r(
    const uint64_t *docs,
    const uint64_t *query,
    int32_t N,
    int32_t W,
    int32_t R,
    uint16_t *scratch_dists,   /* length N */
    int32_t *out_hist,         /* length 64*W + 1 */
    int32_t *out_indices,      /* length R */
    uint16_t *out_top_dists    /* length R */
) {
    const int32_t max_dist = W * 64;
    if (R > N) R = N;

    hamming_scan_all(docs, query, N, W, scratch_dists);

    memset(out_hist, 0, (size_t)(max_dist + 1) * sizeof(int32_t));
    for (int32_t i = 0; i < N; ++i) {
        out_hist[scratch_dists[i]]++;
    }

    /* Find cutoff bucket and compute bucket write offsets up to cutoff. */
    int32_t stack_cursor[2049];
    int32_t *cursor = (max_dist <= 2048)
        ? stack_cursor
        : (int32_t *)malloc((size_t)(max_dist + 1) * sizeof(int32_t));
    if (!cursor) return;

    int32_t cum = 0;
    int32_t cutoff = max_dist;
    for (int32_t d = 0; d <= max_dist; ++d) {
        cursor[d] = cum;
        cum += out_hist[d];
        if (cum >= R) {
            cutoff = d;
            break;
        }
    }

    for (int32_t i = 0; i < N; ++i) {
        uint16_t dist = scratch_dists[i];
        if ((int32_t)dist < cutoff) {
            int32_t pos = cursor[dist]++;
            out_indices[pos] = i;
            out_top_dists[pos] = dist;
        } else if ((int32_t)dist == cutoff) {
            int32_t pos = cursor[cutoff];
            if (pos < R) {
                cursor[cutoff] = pos + 1;
                out_indices[pos] = i;
                out_top_dists[pos] = dist;
            }
        }
    }

    if (cursor != stack_cursor) {
        free(cursor);
    }
}

/*
 * Stage-2 binary Hamming refinement on a subset of candidate indices (length R1),
 * returning top-R2 sorted indices and distances in O(R1 + p) time.
 */
API void hamming_refine_subset(
    const uint64_t *docs,
    const uint64_t *query,
    const int32_t *cand_indices,
    int32_t R1,
    int32_t W,
    int32_t R2,
    int32_t *out_indices,
    uint16_t *out_top_dists
) {
    const int32_t max_dist = W * 64;
    if (R2 > R1) R2 = R1;

    uint16_t stack_sub[4096];
    int32_t stack_hist[2049];
    int32_t stack_cursor[2049];

    uint16_t *sub_dists = (R1 <= 4096)
        ? stack_sub
        : (uint16_t *)malloc((size_t)R1 * sizeof(uint16_t));
    int32_t *hist = (max_dist <= 2048)
        ? stack_hist
        : (int32_t *)malloc((size_t)(max_dist + 1) * sizeof(int32_t));
    int32_t *cursor = (max_dist <= 2048)
        ? stack_cursor
        : (int32_t *)malloc((size_t)(max_dist + 1) * sizeof(int32_t));

    if (!sub_dists || !hist || !cursor) {
        if (sub_dists && sub_dists != stack_sub) free(sub_dists);
        if (hist && hist != stack_hist) free(hist);
        if (cursor && cursor != stack_cursor) free(cursor);
        return;
    }

    memset(hist, 0, (size_t)(max_dist + 1) * sizeof(int32_t));

    for (int32_t j = 0; j < R1; ++j) {
        const uint64_t *d = docs + (size_t)cand_indices[j] * (size_t)W;
        int32_t s = 0;
        for (int32_t w = 0; w < W; ++w) {
            s += popcnt64(d[w] ^ query[w]);
        }
        sub_dists[j] = (uint16_t)s;
        hist[s]++;
    }

    int32_t cum = 0;
    int32_t cutoff = max_dist;
    for (int32_t d = 0; d <= max_dist; ++d) {
        cursor[d] = cum;
        cum += hist[d];
        if (cum >= R2) {
            cutoff = d;
            break;
        }
    }

    for (int32_t j = 0; j < R1; ++j) {
        uint16_t dist = sub_dists[j];
        if ((int32_t)dist < cutoff) {
            int32_t pos = cursor[dist]++;
            out_indices[pos] = cand_indices[j];
            out_top_dists[pos] = dist;
        } else if ((int32_t)dist == cutoff) {
            int32_t pos = cursor[cutoff];
            if (pos < R2) {
                cursor[cutoff] = pos + 1;
                out_indices[pos] = cand_indices[j];
                out_top_dists[pos] = dist;
            }
        }
    }

    if (cursor != stack_cursor) free(cursor);
    if (hist != stack_hist) free(hist);
    if (sub_dists != stack_sub) free(sub_dists);
}

/* Single-threaded exact float32 dot product on a subset of M candidate indices. */
API void dot_f32_subset(
    const float *docs,
    const float *query,
    const int32_t *cand_indices,
    int32_t M,
    int32_t D,
    float *out_scores
) {
    for (int32_t j = 0; j < M; ++j) {
        const float *d = docs + (size_t)cand_indices[j] * (size_t)D;
        float acc = 0.0f;
        for (int32_t t = 0; t < D; ++t) {
            acc += d[t] * query[t];
        }
        out_scores[j] = acc;
    }
}

/* Single-threaded exact float32 brute-force dot product over all N docs. */
API void dot_f32_all(
    const float *docs,
    const float *query,
    int32_t N,
    int32_t D,
    float *out_scores
) {
    for (int32_t i = 0; i < N; ++i) {
        const float *d = docs + (size_t)i * (size_t)D;
        float acc = 0.0f;
        for (int32_t t = 0; t < D; ++t) {
            acc += d[t] * query[t];
        }
        out_scores[i] = acc;
    }
}
