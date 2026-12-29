// Muse Glimmer 1.5 30B + DFlash-2 drafter: shapes, device state, and all non-matmul kernels.
#pragma once
#include "mm.cuh"

constexpr int D = 6656, FF = 19968, V = 202048, L = 52, H = 32, HD = 128, KVH = 2, SWA = 2048;
constexpr int DL = 5, DKVH = 8, BLK = 16, RANK = 256, TOPC = 16, NTAP = 5, CONV = 1664, CGRP = 16;
constexpr int DSB = D / 256, RING = 2304, MAXN = 128, NODES = 32, TOPK = 64;
constexpr float EPS = 1e-5f, EPS_POST = 1e-8f, ROPE_BASE = 500000.0f, LOGIT_SCALE = 0.1961161345243454f,
                SOFTCAP = 20.0f;
static_assert(RING % 16 == 0 && RING >= SWA + 2 * MAXN, "");

enum Mode { M_CAUSAL = 0, M_TREE = 1, M_BLOCK = 2 };

struct Sampling {
    float temp, top_p, min_p;
    int top_k;
    uint64_t seed;
};

struct State {  // lives on the GPU; the decode loop never waits for the host
    int n;      // committed positions in the KV caches
    int nact;   // columns in use
    int tok[MAXN], depth[MAXN], parent[MAXN];
    uint32_t anc[MAXN];      // ancestors of a tree node, itself included
    int npath, path[NODES];  // accepted nodes of the last step, path[0] = 0
    int bonus;               // last sampled token = next anchor
    int step;
};

// entry of a ring in pinned host memory
struct StepOut {
    int n, count, tok[NODES];
    int step;  // written last
};

// ---------- helpers
template <int RB = 0>
__device__ __forceinline__ float slots_sum(const float * o, const MMShape & sh, int ncol, int col, int row) {
    const int rb = RB ? RB : sh.rb, rt = row / rb, nr = sh.ntiles * rb, u = rt * sh.nsb;
    const int ns = mm_owner(sh, u + sh.nsb - 1) - mm_owner(sh, u) + 1;
    float s = 0;
    #pragma unroll 1
    for (int i = 0; i < ns; ++i) s += __ldg(o + ((size_t)i * ncol + col) * nr + row);
    return s;
}

// the same for M rows spaced `step` apart; all loads of a pair of slots are issued before the first use
template <int M, int RB = 0>
__device__ __forceinline__ void slots_sum_n(float (&x)[M], const float * o, const MMShape & sh, int ncol,
                                            int col, int row, int step) {
    const int rb = RB ? RB : sh.rb, nr = sh.ntiles * rb;
    int ns[M], mx = 0;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const int u = (row + m * step) / rb * sh.nsb;
        ns[m] = mm_owner(sh, u + sh.nsb - 1) - mm_owner(sh, u) + 1;
        mx = max(mx, ns[m]);
        x[m] = 0;
    }
    #pragma unroll 1
    for (int i = 0; i < mx; i += 2) {
        float a[M], b[M];
        const float *p = o + ((size_t)i * ncol + col) * nr + row, *q = p + (size_t)ncol * nr;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            a[m] = i < ns[m] ? __ldg(p + m * step) : 0.0f;
            b[m] = i + 1 < ns[m] ? __ldg(q + m * step) : 0.0f;
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            x[m] += a[m];
            x[m] += b[m];
        }
    }
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(~0u, x, o);
    return x;
}

// sum over the 26 warps of a row block
__device__ __forceinline__ float row_sum(float x, float * sm) {
    x = warp_sum(x);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sm[w] = x;
    __syncthreads();
    const float y = warp_sum(l < DSB ? sm[l] : 0.0f);
    __syncthreads();
    return y;
}

constexpr int WIDE = 16;  // column groups of a wide (prompt) batch

__device__ __forceinline__ float warp_max(float mx) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    return mx;
}

// maximum over the WSEG warps of a 256-thread block that share a scale
__device__ __forceinline__ float block_max(float a, float * sm) {
    const int w = threadIdx.x >> 5;
    const float m = warp_max(fabsf(a));
    if ((threadIdx.x & 31) == 0) sm[w] = m;
    __syncthreads();
    float r = 0;
    #pragma unroll
    for (int i = 0; i < WSEG; ++i) r = fmaxf(r, sm[w / WSEG * WSEG + i]);
    return r;
}

// One warp quantizes sub-block s of 256-block sb of column col.
// mx < 0 means one scale per 32 values. Otherwise mx is the magnitude shared by 32*WSEG values, for mm_wide.
__device__ __forceinline__ void quant_store(uint8_t * Y, int ncg, int sb, int col, int s, float a,
                                            float mx = -1.0f) {
    const int i = threadIdx.x & 31, cg = col >> 3, g = col & 7;
    if (mx < 0) mx = warp_max(fabsf(a));
    const float dy = mx / 127.0f;
    const int q = mx > 0 ? __float2int_rn(a / dy) : 0;
    int sum = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    uint8_t * y = Y + ((size_t)sb * ncg + cg) * YG_BYTES;
    ((int8_t *)(y + 256 * s))[(g * 4 + ((i & 15) >> 2)) * 8 + (i >> 4) * 4 + (i & 3)] = (int8_t)q;
    if (i == 0) {
        ((float *)(y + 2048))[s * 8 + g] = dy;
        ((half *)(y + 2304))[(g * 4 + (s >> 1)) * 2 + (s & 1)] = __float2half_rn(sum * dy);
    }
}

__device__ __forceinline__ void embed8(const ggml_q4k * emb, int tok, int sb, int lane, float (&x)[8]) {
    const ggml_q4k * b = emb + (size_t)tok * DSB + sb;
    const float d = __half2float(b->d), m = __half2float(b->dmin);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int sc, mn;
        q4k_scales(b->scales, s, sc, mn);
        const int q = b->qs[32 * (s >> 1) + lane];
        x[s] = d * sc * ((s & 1) ? q >> 4 : q & 15) - m * mn;
    }
}

// quantize the 8 sub-blocks a warp of an 832-thread kernel holds
__device__ __forceinline__ void quant8(uint8_t * Y, int ncg, int sb, int col, const float (&v)[8]) {
    float mx[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) mx[s] = -1.0f;
    if (ncg == WIDE) {
        #pragma unroll
        for (int s = 0; s < 8; s += WSEG) {
            float m = 0;
            #pragma unroll
            for (int i = 0; i < WSEG; ++i) m = fmaxf(m, fabsf(v[s + i]));
            m = warp_max(m);
            #pragma unroll
            for (int i = 0; i < WSEG; ++i) mx[s + i] = m;
        }
    }
    #pragma unroll
    for (int s = 0; s < 8; ++s) quant_store(Y, ncg, sb, col, s, v[s], mx[s]);
}

__device__ __forceinline__ float mean_scale(const float (&x)[8], float eps, float * sm) {
    float a = 0;
    #pragma unroll
    for (int s = 0; s < 8; ++s) a += x[s] * x[s];
    return 1.0f / sqrtf(row_sum(a, sm) / D + eps);
}

// ---------- target
// token embedding -> residual -> first pre-norm. 832 threads per token, one warp per 256-block
__global__ __launch_bounds__(DSB * 32, 1) void k_embed(const State * st, const ggml_q4k * emb, float * res,
                                                       const float * pre, uint8_t * Y, int ncg) {
    extern __shared__ float sm[];
    const int col = blockIdx.x, sb = threadIdx.x >> 5, l = threadIdx.x & 31;
    float x[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (col < st->nact) embed8(emb, st->tok[col], sb, l, x);
    const float s1 = mean_scale(x, EPS, sm);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        x[s] *= s1;
        res[col * D + sb * 256 + s * 32 + l] = x[s];
    }
    const float s2 = mean_scale(x, EPS, sm);
    #pragma unroll
    for (int s = 0; s < 8; ++s) x[s] *= s2 * pre[sb * 256 + s * 32 + l];
    quant8(Y, ncg, sb, col, x);
}

// matmul output -> post-norm -> residual add -> next pre-norm -> quantize
__global__ __launch_bounds__(DSB * 32, 1) void k_res(const float * o, MMShape sh, const float * post,
                                                     float * res, float * tap, const float * pre, uint8_t * Y,
                                                     int ncg, int only_col, Pull pull) {
    if (blockIdx.x >= gridDim.x - pull.blocks) {
        l2_pull(pull, gridDim.x - 1 - blockIdx.x, pull.blocks);
        return;
    }
    extern __shared__ float sm[];
    const int nc = ncg * 8, sb = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int col = only_col >= 0 ? only_col : blockIdx.x;
    float x[8];
    slots_sum_n(x, o, sh, nc, col, sb * 256 + l, 32);
    const float s1 = mean_scale(x, EPS_POST, sm);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int i = sb * 256 + s * 32 + l;
        x[s] = res[col * D + i] + x[s] * s1 * post[i];
        res[col * D + i] = x[s];
        if (tap) tap[col * D + i] = x[s];
    }
    const float s2 = mean_scale(x, EPS, sm);
    #pragma unroll
    for (int s = 0; s < 8; ++s) x[s] *= s2 * pre[sb * 256 + s * 32 + l];
    // only_col: a single output column (last prompt token) goes to column 0 of a one-group activation
    quant8(Y, only_col >= 0 ? 1 : ncg, sb, only_col >= 0 ? 0 : col, x);
}

// rows [gate | up] -> silu(gate)*up -> quantize
// pull.blocks: extra rows of the grid, first so that they start at once
__global__ void k_glu(const float * o, MMShape sh, uint8_t * Y, int ncg, Pull pull) {
    const int i = blockIdx.x * 256 + threadIdx.x, col = (int)blockIdx.y - pull.blocks;
    if (col < 0) {
        l2_pull(pull, blockIdx.y * gridDim.x + blockIdx.x, pull.blocks * gridDim.x);
        return;
    }
    float gu[2];
    slots_sum_n(gu, o, sh, ncg * 8, col, i, FF);
    const float g = gu[0], u = gu[1];
    extern __shared__ float sm[];
    const float v = g / (1.0f + expf(-g)) * u;
    quant_store(Y, ncg, blockIdx.x, col, threadIdx.x >> 5, v, ncg == WIDE ? block_max(v, sm) : -1.0f);
}

// ---------- attention
// KV tile = 16 positions of one KV head, fp16, stored as MMA fragments:
//   K: 2 octets of keys x 8 chunks of 16 dims x 32 lanes x 8 bytes  (B of m16n8k16, 16 dims x 8 keys)
//   V: 16 chunks of 8 dims x 32 lanes x 8 bytes                     (B of m16n8k16, 16 keys x 8 dims)
constexpr int KVT = 8192, ATTN_REC = 128 + 4096;

__device__ __forceinline__ int k_idx(int key, int dim) {
    const int d = dim & 15;
    return ((key >> 3) * 8 + (dim >> 4)) * 128 + ((key & 7) * 4 + ((d & 7) >> 1)) * 4 + (d >> 3) * 2 +
           (d & 1);
}

__device__ __forceinline__ int v_idx(int key, int dim) {
    return 2048 + (dim >> 3) * 128 + ((dim & 7) * 4 + ((key & 7) >> 1)) * 4 + (key >> 3) * 2 + (key & 1);
}

__device__ __forceinline__ int q_idx(int q, int dim) {
    const int d = dim & 15;
    return (dim >> 4) * 256 + ((q & 7) * 4 + ((d & 7) >> 1)) * 8 + (d >> 3) * 4 + (q >> 3) * 2 + (d & 1);
}

// One block per (token, KV head); one warp per query head, then one for K and one for V.
// rows: q0 = first query row, k0/v0 = first K/V row of the matmul output
// rope = 0: full-attention layers have no positional encoding
struct QKVArgs {
    MMShape sh;
    int ncg, hpk, kvh, q0, k0, v0, cap, neox, mode, rope;
};

__global__ void k_qkv(const State * st, const float * o, const float * qn, const float * kn, half * Q,
                      half * KV, QKVArgs a, Pull pull) {
    if (blockIdx.y >= a.kvh) {
        l2_pull(pull, (blockIdx.y - a.kvh) * gridDim.x + blockIdx.x, pull.blocks * gridDim.x);
        return;
    }
    const int col = blockIdx.x, kh = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (col >= st->nact && a.mode != M_BLOCK) return;
    const int kind = w < a.hpk ? 0 : w - a.hpk + 1;  // 0 query, 1 key, 2 value
    const int row0 = kind == 0 ? a.q0 + (kh * a.hpk + w) * HD : (kind == 1 ? a.k0 : a.v0) + kh * HD;
    const int depth = a.mode == M_TREE ? st->depth[col] : col, pos = st->n + depth;
    const int slot = (st->n + col) % a.cap;
    int di[4];
    float x[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        di[i] = a.neox ? 2 * l + (i & 1) + (i >> 1) * 64 : 4 * l + i;
    }
    {
        float v[4];
        if (a.neox) {
            float p[2], q[2];
            slots_sum_n(p, o, a.sh, a.ncg * 8, col, row0 + di[0], 1);
            slots_sum_n(q, o, a.sh, a.ncg * 8, col, row0 + di[2], 1);
            v[0] = p[0];
            v[1] = p[1];
            v[2] = q[0];
            v[3] = q[1];
        } else
            slots_sum_n(v, o, a.sh, a.ncg * 8, col, row0 + di[0], 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = v[i];
    }
    if (kind != 2) {
        const float * nw = kind == 0 ? qn : kn;
        const float s =
            1.0f / sqrtf(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / HD + EPS);
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= s * nw[di[i]];
        #pragma unroll
        for (int p = 0; p < 2; ++p)
            if (a.rope) {
                const int i0 = a.neox ? p : 2 * p, i1 = a.neox ? p + 2 : 2 * p + 1;
                const int f = a.neox ? di[p] : di[2 * p] >> 1;
                float sn, cs;
                sincosf(pos * powf(ROPE_BASE, -2.0f * f / HD), &sn, &cs);
                const float u = x[i0], v = x[i1];
                x[i0] = u * cs - v * sn;
                x[i1] = u * sn + v * cs;
            }
    }
    if (kind == 0) {
        const int q = col * a.hpk + w;
        half * o_ = Q + ((size_t)kh * (a.ncg * 8 * a.hpk >> 4) + (q >> 4)) * 2048;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_[q_idx(q & 15, di[i])] = __float2half_rn(x[i]);
    } else {
        half * t = KV + ((size_t)kh * (a.cap >> 4) + (slot >> 4)) * (KVT / 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            t[kind == 1 ? k_idx(slot & 15, di[i]) : v_idx(slot & 15, di[i])] = __float2half_rn(x[i]);
    }
}

__device__ __forceinline__ void mma16(float (&d)[4], const uint (&a)[4], uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

// Every warp owns 16 queries. The qw warps of a block share the key range, which is split over blockIdx.x.
// Output per (query warp, split), ATTN_REC bytes: {max, sum} of the 16 queries, then the 16x128 result as
// fp16 in lane order. Every store then covers whole cache lines, scattered stores took half of the run time.
// k_attn_out combines the splits. Instruction fetch is a visible part of the run time, so keep this small.
struct AttnArgs {
    int ncg, hpk, kvh, cap, swa, mode, splits, qw;
};

__global__ void k_attn(const State * st, const half * Q, const half * KV, uint8_t * part, AttnArgs a,
                       Pull pull) {
    if (blockIdx.y >= gridDim.y - pull.blocks) {
        l2_pull(pull, (gridDim.y - 1 - blockIdx.y) * gridDim.x + blockIdx.x, pull.blocks * gridDim.x);
        return;
    }
    const int l = threadIdx.x & 31, g = l >> 2, t = l & 3, w = threadIdx.x >> 5;
    const int nq = a.ncg * 8 * a.hpk, wpk = nq >> 4, qwarp = blockIdx.y * a.qw + w, kh = qwarp / wpk;
    const int qg = qwarp - kh * wpk;  // 16-query group in the KV head
    const int n = st->n, nc = a.mode == M_BLOCK ? BLK : st->nact;
    const int tok[2] = {(qg * 16 + g) / a.hpk, (qg * 16 + g + 8) / a.hpk};
    const int lo = a.swa ? max(0, n - SWA + 1) : 0, t0 = lo >> 4, nt = ((n + nc - 1) >> 4) - t0 + 1;
    const int b = t0 + (int)((uint)nt * blockIdx.x / (uint)a.splits);
    const int e = t0 + (int)((uint)nt * (blockIdx.x + 1) / (uint)a.splits);
    uint q[8][4];
    const uint4 * qp = (const uint4 *)(Q + (size_t)qwarp * 2048);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const uint4 v = __ldg(qp + c * 32 + l);
        q[c][0] = v.x;
        q[c][1] = v.y;
        q[c][2] = v.z;
        q[c][3] = v.w;
    }
    int dep[2];
    uint anc[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        dep[r] = tok[r] < nc ? (a.mode == M_TREE ? st->depth[tok[r]] : tok[r]) : 0;
        anc[r] = a.mode == M_TREE ? st->anc[tok[r]] : 0;
    }
    float acc[16][4], mx[2] = {-1e30f, -1e30f}, sum[2] = {0, 0};
    #pragma unroll
    for (int c = 0; c < 16; ++c)
        for (int i = 0; i < 4; ++i) acc[c][i] = 0;
    const int n_clean = a.swa ? n + nc - SWA : 0;  // positions in [n_clean, n) are visible to every query
    const auto tile = [&](int kt) {
        return KV + ((size_t)kh * (a.cap >> 4) + (kt % (a.cap >> 4))) * (KVT / 2);
    };
    #pragma unroll 1
    for (int kt = b; kt < e; ++kt) {
        const uint2 * T = (const uint2 *)tile(kt);
        float s[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        uint2 kf[16], vf[16];
        #pragma unroll
        for (int c = 0; c < 16; ++c) kf[c] = __ldg(T + c * 32 + l);
        #pragma unroll
        for (int c = 0; c < 16; ++c) vf[c] = __ldg(T + (16 + c) * 32 + l);
        #pragma unroll
        for (int c = 0; c < 16; ++c) mma16(s[c >> 3], q[c & 7], kf[c]);
        const float ks = 0.08838834764831845f;  // 1/sqrt(128)
        const bool clean = kt * 16 >= n_clean && kt * 16 + 16 <= n;
        #pragma unroll
        for (int oct = 0; oct < 2; ++oct)
            for (int i = 0; i < 4; ++i) {
                float v = s[oct][i] * ks;
                if (!clean) {
                    const int r = i >> 1, p = kt * 16 + oct * 8 + 2 * t + (i & 1), j = p - n;
                    bool ok;
                    if (j < 0)
                        ok = p >= 0 && (!a.swa || n + dep[r] - p < SWA);
                    else
                        ok = j < nc &&
                             (a.mode == M_TREE ? (anc[r] >> j) & 1 : a.mode == M_BLOCK || j <= tok[r]);
                    if (!ok) v = -1e30f;
                }
                s[oct][i] = v;
            }
        float m[2], sc[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float v = fmaxf(fmaxf(s[0][2 * r], s[0][2 * r + 1]), fmaxf(s[1][2 * r], s[1][2 * r + 1]));
            v = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
            v = fmaxf(v, __shfl_xor_sync(~0u, v, 2));
            m[r] = fmaxf(mx[r], v);
            sc[r] = expf(mx[r] - m[r]);
        }
        if (m[0] != mx[0] || m[1] != mx[1]) {
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                acc[c][0] *= sc[0];
                acc[c][1] *= sc[0];
                acc[c][2] *= sc[1];
                acc[c][3] *= sc[1];
            }
            sum[0] *= sc[0];
            sum[1] *= sc[1];
            mx[0] = m[0];
            mx[1] = m[1];
        }
        uint p[4];
        #pragma unroll
        for (int oct = 0; oct < 2; ++oct)
            for (int r = 0; r < 2; ++r) {
                const float u = expf(s[oct][2 * r] - mx[r]), v = expf(s[oct][2 * r + 1] - mx[r]);
                sum[r] += u + v;
                const half2 h = __floats2half2_rn(u, v);
                p[oct * 2 + r] = *(const uint *)&h;
            }
        #pragma unroll
        for (int c = 0; c < 16; ++c) mma16(acc[c], p, vf[c]);
    }
    uint8_t * rec = part + ((size_t)qwarp * a.splits + blockIdx.x) * ATTN_REC;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        sum[r] += __shfl_xor_sync(~0u, sum[r], 1);
        sum[r] += __shfl_xor_sync(~0u, sum[r], 2);
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        // the mean stays in fp16 range, the sum would not
        const float inv = sum[r] > 0 ? 1.0f / sum[r] : 0.0f;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            acc[c][2 * r] *= inv;
            acc[c][2 * r + 1] *= inv;
        }
        if (t == 0) ((float2 *)rec)[r * 8 + g] = make_float2(mx[r], sum[r]);
    }
    #pragma unroll
    for (int c = 0; c < 16; c += 2) {
        const half2 h0 = __floats2half2_rn(acc[c][0], acc[c][1]);
        const half2 h1 = __floats2half2_rn(acc[c][2], acc[c][3]);
        const half2 h2 = __floats2half2_rn(acc[c + 1][0], acc[c + 1][1]);
        const half2 h3 = __floats2half2_rn(acc[c + 1][2], acc[c + 1][3]);
        ((uint4 *)(rec + 128))[(c >> 1) * 32 + l] =
            make_uint4(*(const uint *)&h0, *(const uint *)&h1, *(const uint *)&h2, *(const uint *)&h3);
    }
}

// combine the splits, apply the output gate (g0 >= 0), quantize for the output projection
__global__ void k_attn_out(const uint8_t * part, int splits, int hpk, const float * o, MMShape sh, int g0,
                           uint8_t * Y, int ncg, Pull pull) {
    if (blockIdx.y >= gridDim.y - pull.blocks) {
        l2_pull(pull, (gridDim.y - 1 - blockIdx.y) * gridDim.x + blockIdx.x, pull.blocks * gridDim.x);
        return;
    }
    const int i = blockIdx.x * 256 + threadIdx.x, col = blockIdx.y, head = i >> 7, d = i & 127;
    const int q = col * hpk + head % hpk, qi = q & 15;  // query index in its KV head
    const uint8_t * p = part + (size_t)((head / hpk) * (ncg * 8 * hpk >> 4) + (q >> 4)) * splits * ATTN_REC;
    // where k_attn left {max, sum} and the value of this query
    const int im = qi * 2, lane = (d >> 4) * 32 + (qi & 7) * 4 + ((d & 7) >> 1);
    const int iv = 64 + ((lane * 2 + ((d >> 3) & 1)) * 2 + (qi >> 3)) * 2 + (d & 1);
    float m = -1e30f, a = 0, s = 0;
    #pragma unroll 1
    for (int x = 0; x < splits; ++x) m = fmaxf(m, __ldg((const float *)(p + (size_t)x * ATTN_REC) + im));
    #pragma unroll 1
    for (int x = 0; x < splits; x += 4) {
        float e[4], w[4];
        half v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const bool ok = x + k < splits;
            const uint8_t * r = p + (size_t)(x + k) * ATTN_REC;
            e[k] = ok ? __ldg((const float *)r + im) : -1e30f;
            w[k] = ok ? __ldg((const float *)r + im + 1) : 0.0f;
            v[k] = ok ? __ldg((const half *)r + iv) : __float2half(0.0f);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float f = expf(e[k] - m);
            s += f * w[k];
            a += f * w[k] * __half2float(v[k]);
        }
    }
    a = s > 0 ? a / s : 0.0f;
    if (g0 >= 0) {
        float g[1];
        slots_sum_n(g, o, sh, ncg * 8, col, g0 + i, 1);
        a /= 1.0f + expf(-g[0]);
    }
    extern __shared__ float sm[];
    quant_store(Y, ncg, blockIdx.x, col, threadIdx.x >> 5, a, ncg == WIDE ? block_max(a, sm) : -1.0f);
}

// Moves the accepted tree nodes to consecutive positions. One block per (layer, KV head).
__global__ void k_compact(const State * st, half * const * KV, const int * cap, int nl, int kvh) {
    extern __shared__ half smh[];
    half * kv = KV[blockIdx.x];
    const int c = cap[blockIdx.x], kh = blockIdx.y, d = threadIdx.x;
    const int n0 = st->n - st->npath, np = st->npath;  // n was already advanced
    if (np <= 1) return;
    for (int i = 1; i < np; ++i) {
        const int s = (n0 + st->path[i]) % c;
        const half * t = kv + ((size_t)kh * (c >> 4) + (s >> 4)) * (KVT / 2);
        smh[(i * 2) * HD + d] = t[k_idx(s & 15, d)];
        smh[(i * 2 + 1) * HD + d] = t[v_idx(s & 15, d)];
    }
    __syncthreads();
    for (int i = 1; i < np; ++i) {
        const int s = (n0 + i) % c;
        half * t = kv + ((size_t)kh * (c >> 4) + (s >> 4)) * (KVT / 2);
        t[k_idx(s & 15, d)] = smh[(i * 2) * HD + d];
        t[v_idx(s & 15, d)] = smh[(i * 2 + 1) * HD + d];
    }
}
