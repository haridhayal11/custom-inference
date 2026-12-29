// Top-k over the vocabulary, target sampling, and the walk down the draft tree.
#pragma once
#include "model.cuh"
#include "engine.h"

struct Cand {
    float v;
    int id;
};

// sorts by descending value, then ascending id
__device__ __forceinline__ bool cand_less(const Cand & a, const Cand & b) {
    return a.v < b.v || (a.v == b.v && a.id > b.id);
}

// bitonic sort (descending) of n = 2^k entries in shared memory, n <= block size
__device__ __forceinline__ void sort_desc(Cand * c, int n) {
    for (int k = 2; k <= n; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int i = threadIdx.x;
            if (i < n / 2) {
                const int lo = (i / j) * 2 * j + i % j, hi = lo + j;
                const bool up = (lo / k) & 1;
                const Cand a = c[lo], b = c[hi];
                if (up ? cand_less(b, a) : cand_less(a, b)) {
                    c[lo] = b;
                    c[hi] = a;
                }
            }
            __syncthreads();
        }
}

// Each column is split over TK_PARTS blocks. In a part, the k-th largest of the 512 per-thread maxima is a
// lower bound for its k-th largest logit, and a second pass collects everything above it. The block that
// finishes a column last merges the parts.
constexpr int TK_PARTS = 8, TK_ROWS = (V + TK_PARTS - 1) / TK_PARTS, TK_BUF = 512;

struct TopkWork {
    Cand part[NODES][TK_PARTS][TOPK];
    uint done[NODES];  // finished parts, modulo TK_PARTS
};

__global__ __launch_bounds__(512, 2) void k_topk(const float * o, MMShape sh, int ncg, int k, Cand * out,
                                                 int stride, TopkWork * tw) {
    extern __shared__ Cand smc[];
    int * cnt = (int *)(smc + 512);
    const int part = blockIdx.x, col = blockIdx.y, id = threadIdx.x, r0 = part * TK_ROWS + id;
    const int end = min(V, (part + 1) * TK_ROWS);
    Cand m{-1e30f, V};
    for (int r = r0; r < end; r += 8 * 512) {
        float x[8];
        // may read rows past the end of the part, which are skipped below
        slots_sum_n(x, o, sh, ncg * 8, col, r, 512);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const Cand c{x[i], r + i * 512};
            if (c.id < end && cand_less(m, c)) m = c;
        }
    }
    smc[id] = m;
    __syncthreads();
    sort_desc(smc, 512);
    const float thr = smc[k - 1].v;
    __syncthreads();
    smc[id] = Cand{-1e30f, V};
    if (id == 0) *cnt = 0;
    __syncthreads();
    if (m.v >= thr)
        for (int r = r0; r < end; r += 8 * 512) {
            float x[8];
            slots_sum_n(x, o, sh, ncg * 8, col, r, 512);
            for (int i = 0; i < 8; ++i)
                if (r + i * 512 < end && x[i] >= thr) {
                    const int j = atomicAdd(cnt, 1);
                    if (j < TK_BUF) smc[j] = Cand{x[i], r + i * 512};
                }
        }
    __syncthreads();
    int n = *cnt <= 128 ? 128 : TK_BUF;
    __syncthreads();
    sort_desc(smc, n);
    if (id < k) tw->part[col][part][id] = smc[id];
    __threadfence();
    __syncthreads();
    if (id == 0) *cnt = atomicAdd(&tw->done[col], 1) % TK_PARTS == TK_PARTS - 1;
    __syncthreads();
    if (!*cnt) return;
    __threadfence();
    __syncthreads();
    n = TK_PARTS * k;
    if (id < n) smc[id] = tw->part[col][id / k][id % k];
    __syncthreads();
    sort_desc(smc, n);  // k is a power of two
    if (id < k) out[(size_t)col * stride + id] = smc[id];
}

// Gumbel noise from (seed, position, token). The sampled token is the argmax of logit/T + noise, which is an
// exact sample, and the text does not depend on what was drafted. The drafter adds the same noise to its own
// scores, so it can predict the outcome of the draw.
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float gumbel_at(uint64_t seed, int pos, int tok) {
    const uint64_t z = mix64(mix64(seed + 0x9E3779B97F4A7C15ull * (uint64_t)(pos + 1)) +
                             0xD1B54A32D192ED03ull * (uint64_t)(tok + 1));
    const float v = fminf(((float)(uint32_t)(z >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
    return -logf(-log1pf(-v));  // full precision for small v, where the noise is large
}

// llama.cpp order: top-k, top-p, min-p, temperature. top_k <= 0 or > TOPK means the TOPK best tokens
__device__ int sample_node(const Cand * c, const Sampling & sp, int pos) {
    if (sp.temp <= 0) return c[0].id;
    const int k = sp.top_k <= 0 ? TOPK : min(TOPK, sp.top_k);
    float l[TOPK], p[TOPK], s = 0;
    for (int i = 0; i < k; ++i) {
        l[i] = SOFTCAP * tanhf(c[i].v * LOGIT_SCALE / SOFTCAP);
        p[i] = expf(l[i] - l[0]);
        s += p[i];
    }
    int keep = k;
    float a = 0;
    for (int i = 0; i < k; ++i) {
        a += p[i] / s;
        if (a >= sp.top_p) {
            keep = i + 1;
            break;
        }
    }
    for (int i = 1; i < keep; ++i)
        if (p[i] < sp.min_p) {
            keep = i;
            break;
        }
    int best = 0;
    float m = -INFINITY;
    for (int i = 0; i < keep; ++i) {
        const float x = (l[i] - l[0]) / sp.temp + gumbel_at(sp.seed, pos, c[i].id);
        if (x > m) {
            m = x;
            best = i;
        }
    }
    return c[best].id;
}

// Samples every node with the target distribution, then follows the tree while the sampled token was drafted.
__global__ void k_accept(State * st, const Cand * top, Sampling sp, StepOut * out, int nodes, int * hist) {
    extern __shared__ int smi[];
    const int w = threadIdx.x;
    if (w < nodes) smi[w] = sample_node(top + (size_t)w * TOPK, sp, st->n + st->depth[w] + 1);
    __syncthreads();
    if (w) return;
    int cur = 0, np = 1;
    st->path[0] = 0;
    while (true) {
        const int t = smi[cur];
        int nx = -1;
        for (int j = cur + 1; j < nodes; ++j)
            if (st->parent[j] == cur && st->tok[j] == t) {
                nx = j;
                break;
            }
        if (nx < 0) break;
        cur = nx;
        st->path[np++] = nx;
    }
    st->npath = np;
    st->bonus = smi[cur];
    for (int i = 1; i < np; ++i) hist[st->n + i] = st->tok[st->path[i]];
    hist[st->n + np] = smi[cur];
    st->n += np;
    ++st->step;
    if (out) {
        StepOut * o = out + (st->step % 64);
        o->n = st->n;
        o->count = np;
        for (int i = 1; i < np; ++i) o->tok[i - 1] = st->tok[st->path[i]];
        o->tok[np - 1] = st->bonus;
        __threadfence_system();
        *(volatile int *)&o->step = st->step;
    }
}
