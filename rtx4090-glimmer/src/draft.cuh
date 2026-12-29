// DFlash-2 drafter: fp16 matmul for the dynamic convolutions, block diffusion layers, selector lattice and
// draft tree.
#pragma once
#include "sample.cuh"
constexpr int MASK_TOK = 201818;

// ---------- fp16 matmul
// A tile is 16 rows x 256 columns (8 KB) as 16 m16n8k16 A fragments. One warp handles a run of tiles.

// bf16 rows -> tiles
__global__ void f16_repack(const uint16_t * bf, half * dst, int nrows, int K) {
    const int rt = blockIdx.y, sb = blockIdx.x, r = threadIdx.x >> 4, k = threadIdx.x & 15;
    for (int c = 0; c < 16; ++c) {
        const uint b = (uint)bf[(size_t)(rt * 16 + r) * K + sb * 256 + c * 16 + k] << 16;
        dst[((size_t)rt * (K >> 8) + sb) * 4096 + c * 256 + ((r & 7) * 4 + ((k & 7) >> 1)) * 8 +
            (k >> 3) * 4 + (r >> 3) * 2 + (k & 1)] = __float2half_rn(__uint_as_float(b));
    }
}

// i = row index in [0, K)
__device__ __forceinline__ void store_f16(half * F, int ncg, int col, int i, float v) {
    const int r = i & 15;
    F[((size_t)(i >> 8) * ncg + (col >> 3)) * 2048 + ((i & 255) >> 4) * 128 +
      ((col & 7) * 4 + ((r & 7) >> 1)) * 4 + (r >> 3) * 2 + (r & 1)] = __float2half_rn(v);
}

// here sh.nctas counts warps and sh.ntiles 16-row tiles
template <int NCG>
__global__ void mm_f16(const half * W, const half * F, float * out, MMShape sh) {
    const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int g = l >> 2, t = l & 3;
    if (w >= sh.nctas) return;
    int u = mm_begin(sh, w);
    const int u1 = mm_begin(sh, w + 1);
    if (u >= u1) return;
    float acc[NCG][4];
    #pragma unroll
    for (int c = 0; c < NCG; ++c)
        for (int i = 0; i < 4; ++i) acc[c][i] = 0;
    for (; u < u1; ++u) {
        const int rt = u / sh.nsb, sb = u - rt * sh.nsb;
        const uint8_t * wp = (const uint8_t *)W + (size_t)u * 8192;
        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            const uint4 v = ld_stream(wp + k * 512 + l * 16);
            const uint a[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int c = 0; c < NCG; ++c)
                mma16(acc[c], a, __ldg((const uint2 *)(F + ((size_t)sb * NCG + c) * 2048 + k * 128) + l));
        }
        if (sb == sh.nsb - 1 || u == u1 - 1) {
            const int slot = w - mm_owner(sh, rt * sh.nsb), nr = sh.ntiles * 16;
            #pragma unroll
            for (int c = 0; c < NCG; ++c) {
                float * o = out + ((size_t)slot * NCG * 8 + c * 8 + 2 * t) * nr + rt * 16 + g;
                o[0] = acc[c][0];
                o[nr] = acc[c][1];
                o[8] = acc[c][2];
                o[nr + 8] = acc[c][3];
                acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0;
            }
        }
    }
}

// ---------- block diffusion layers (16 columns)
struct Conv {
    const float *dyn, *base;  // dyn is the output of the coefficient projection
    MMShape sh;
};

__device__ __forceinline__ float conv_w(const Conv & c, int side, int tap, int col, int d) {
    return slots_sum<16>(c.dyn, c.sh, BLK, col, (side * 2 + tap) * (D / CGRP) + d / CGRP) +
           c.base[(side * 2 + tap) * D + d];
}

__device__ __forceinline__ void dnorm_store(const float (&x)[8], const float * pre, float * z, half * F,
                                            uint8_t * Y, int col, float * sm) {
    const int sb = threadIdx.x >> 5, l = threadIdx.x & 31;
    const float s2 = mean_scale(x, EPS, sm);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int i = sb * 256 + s * 32 + l;
        const float v = x[s] * s2 * pre[i];
        z[col * D + i] = v;
        store_f16(F, 2, col, i, v);
        if (Y) quant_store(Y, 2, sb, col, s, v);
    }
}

__global__ __launch_bounds__(DSB * 32, 1) void k_dembed(const State * st, const ggml_q4k * emb, float * res,
                                                        const float * pre, float * z, half * F) {
    extern __shared__ float sm[];
    const int col = blockIdx.x, sb = threadIdx.x >> 5, l = threadIdx.x & 31;
    float x[8];
    embed8(emb, col ? MASK_TOK : st->bonus, sb, l, x);
    #pragma unroll
    for (int s = 0; s < 8; ++s) res[col * D + sb * 256 + s * 32 + l] = x[s];
    dnorm_store(x, pre, z, F, nullptr, col, sm);
}

__global__ void k_conv_in(const float * z, Conv c, uint8_t * Y) {
    const int d = blockIdx.x * 256 + threadIdx.x, col = blockIdx.y;
    float v = conv_w(c, 0, 0, col, d) * z[col * D + d];
    if (col) v += conv_w(c, 0, 1, col, d) * z[(col - 1) * D + d];
    quant_store(Y, 2, blockIdx.x, col, threadIdx.x >> 5, v);
}

// matmul output -> output convolution -> residual -> next pre-norm
__global__ __launch_bounds__(DSB * 32, 1) void k_dres(const float * o, MMShape sh, Conv c, float * res,
                                                      const float * pre, float * z, half * F, uint8_t * Y) {
    extern __shared__ float sm[];
    const int col = blockIdx.x, sb = threadIdx.x >> 5, l = threadIdx.x & 31;
    float x[8], o0[8], o1[8];
    slots_sum_n(o0, o, sh, BLK, col, sb * 256 + l, 32);
    if (col) slots_sum_n(o1, o, sh, BLK, col - 1, sb * 256 + l, 32);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int d = sb * 256 + s * 32 + l;
        float v = conv_w(c, 1, 0, col, d) * o0[s];
        if (col) v += conv_w(c, 1, 1, col, d) * o1[s];
        x[s] = res[col * D + d] + v;
        res[col * D + d] = x[s];
    }
    dnorm_store(x, pre, z, F, Y, col, sm);
}

// ---------- feature injection
// target layer inputs of newly committed tokens -> drafter K/V
__global__ void k_feat(const State * st, const float * taps, uint8_t * Y, int ncg, int from_path) {
    const int tap = blockIdx.x / DSB, sb = blockIdx.x % DSB, c = blockIdx.y;
    const int src = from_path ? (c < st->npath ? st->path[c] : -1) : (c < st->nact ? c : -1);
    extern __shared__ float sm[];
    const float v = src < 0 ? 0.0f : taps[((size_t)tap * MAXN + src) * D + sb * 256 + threadIdx.x];
    quant_store(Y, ncg, blockIdx.x, c, threadIdx.x >> 5, v, ncg == WIDE ? block_max(v, sm) : -1.0f);
}

__global__ __launch_bounds__(DSB * 32, 1) void k_fcnorm(const float * o, MMShape sh, const float * nw,
                                                        uint8_t * Y, int ncg) {
    extern __shared__ float sm[];
    const int col = blockIdx.x, sb = threadIdx.x >> 5, l = threadIdx.x & 31;
    float x[8];
    slots_sum_n(x, o, sh, ncg * 8, col, sb * 256 + l, 32);
    const float s1 = mean_scale(x, EPS, sm);
    #pragma unroll
    for (int s = 0; s < 8; ++s) x[s] *= s1 * nw[sb * 256 + s * 32 + l];
    quant8(Y, ncg, sb, col, x);
}

__global__ void k_inject(const State * st, const float * o, MMShape sh, const float * const * kn,
                         half * const * KV, int ncg, int from_path) {
    const int col = blockIdx.x, il = blockIdx.y, kh = blockIdx.z, val = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    if (col >= (from_path ? st->npath : st->nact)) return;
    const int pos = (from_path ? st->n - st->npath : st->n) + col, slot = pos % RING;
    const int row0 = (il * 2 + val) * DKVH * HD + kh * HD;
    const float * nw = kn[il];
    float x[4];
    int di[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        di[i] = 2 * l + (i & 1) + (i >> 1) * 64;
        x[i] = slots_sum(o, sh, ncg * 8, col, row0 + di[i]);
    }
    if (!val) {
        const float s =
            1.0f / sqrtf(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / HD + EPS);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            float sn, cs;
            sincosf(pos * powf(ROPE_BASE, -2.0f * di[p] / HD), &sn, &cs);
            const float u = x[p] * s * nw[di[p]], v = x[p + 2] * s * nw[di[p + 2]];
            x[p] = u * cs - v * sn;
            x[p + 2] = u * sn + v * cs;
        }
    }
    half * t = KV[il] + ((size_t)kh * (RING >> 4) + (slot >> 4)) * (KVT / 2);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        t[val ? v_idx(slot & 15, di[i]) : k_idx(slot & 15, di[i])] = __float2half_rn(x[i]);
}

// ---------- selector
__device__ __forceinline__ float bf(const uint16_t * p) {
    return __uint_as_float((uint)*p << 16);
}

// lat[pos][pred][cand], where cand ids are the top-16 of each position. prob holds the same as branch
// probabilities. The target will pick argmax(logit/T + noise) among the tokens top_p keeps. The noise is
// known, the lattice estimates the logits, and beta covers the error of that estimate.
__global__ void k_lattice(const State * st, const Cand * top, const float * gate, MMShape gsh,
                          const uint16_t * prev, const uint16_t * next, float * lat, float * prob,
                          Sampling sp, DraftParams dp) {
    const int i = blockIdx.x + 1, p = threadIdx.x >> 4, c = threadIdx.x & 15;
    const int pt = i == 1 ? st->bonus : top[(i - 1) * TOPC + p].id;
    const Cand k = top[i * TOPC + c];
    float s = 0;
    extern __shared__ float smg[];
    smg[threadIdx.x] = slots_sum<16>(gate, gsh, BLK, i, threadIdx.x);
    __syncthreads();  // the block size is RANK
    #pragma unroll 8
    for (int r = 0; r < RANK; ++r)
        s += bf(next + (size_t)k.id * RANK + r) * bf(prev + (size_t)pt * RANK + r) * smg[r];
    s += k.v;
    lat[(i * TOPC + p) * TOPC + c] = s;
    __syncthreads();
    smg[threadIdx.x] = s;
    __syncthreads();
    const float * r = smg + p * TOPC;
    float m = -1e30f, z = 0, above = 0;
    for (int j = 0; j < TOPC; ++j) m = fmaxf(m, r[j]);
    for (int j = 0; j < TOPC; ++j) {
        const float q = expf((r[j] - m) / dp.tau);
        z += q;
        if (r[j] > s || (r[j] == s && j < c)) above += q;
    }
    const bool keep = above == 0 || sp.temp <= 0 || above < z * (1.0f - (1.0f - sp.top_p) * dp.cut);
    const float x =
        keep ? ((s - m) / dp.tau + (sp.temp > 0 ? sp.temp * gumbel_at(sp.seed, st->n + i, k.id) : 0.0f)) /
                   dp.beta
             : -1e30f;
    __syncthreads();
    smg[threadIdx.x] = x;
    __syncthreads();
    m = -1e30f;
    z = 0;
    for (int j = 0; j < TOPC; ++j) m = fmaxf(m, r[j]);
    for (int j = 0; j < TOPC; ++j) z += expf(r[j] - m);
    prob[(i * TOPC + p) * TOPC + c] = expf(x - m) / z;
}

// ---------- context lookup
// Finds the longest earlier match (up to LOOK tokens) of the text that ends at the anchor. The latest one
// wins. hist holds the token of every position up to st->n.
// look = match length << 32 | position of the anchor's twin, 0 = none
constexpr int LOOK = 16;

__global__ void k_lookup(const State * st, const int * hist, unsigned long long * look) {
    const int n = st->n, last = hist[n], T = gridDim.x * blockDim.x;
    unsigned long long best = 0;
    for (int p = n - 1 - (int)(blockIdx.x * blockDim.x + threadIdx.x); p >= 0; p -= T)
        if (hist[p] == last) {
            int m = 1;
            while (m < LOOK && p - m >= 0 && hist[p - m] == hist[n - m]) ++m;
            const unsigned long long v = (unsigned long long)m << 32 | (uint)p;
            if (v > best) best = v;
        }
    if (best >> 32 >= 6) atomicMax(look, best);
}

// ---------- draft tree
// A long match first gives a chain that repeats what followed it. This chain may be deeper than the drafter
// can see. The remaining nodes are the drafted ones with the highest path probability, added one at a time.
// One thread per (parent node, candidate).
struct Best {
    float p;
    int id;
};

__global__ __launch_bounds__(512, 1) void k_tree(State * st, const Cand * top, const float * prob,
                                                 const int * hist, unsigned long long * look) {
    extern __shared__ Best smb[];
    int *ki = (int *)(smb + 16), *dp = ki + NODES;
    float * pr = (float *)(dp + NODES);
    int * ct = (int *)(pr + NODES);
    const int id = threadIdx.x, me = id >> 4, k = id & 15, w = id >> 5, l = id & 31;
    float p = -1;
    if (id == 0) {
        ki[0] = 0;
        dp[0] = 0;
        pr[0] = 1;
        st->tok[0] = st->bonus;
        st->depth[0] = 0;
        st->parent[0] = -1;
        st->anc[0] = 1;
        st->nact = NODES;
    }
    const int n = st->n, twin = (int)(uint)*look, len = (int)(*look >> 32);
    const int K = len >= 12 ? 26 : (len >= 6 ? 10 : 0);  // length of the chain
    const bool chain = me >= 1 && me <= K;
    if (chain && k == 0) {
        ct[me] = st->tok[me] = hist[twin + 1 + (me - 1) % (n - twin)];
        dp[me] = st->depth[me] = me;
        st->parent[me] = me - 1;
        st->anc[me] = (2u << me) - 1;
        ki[me] = -1;
        pr[me] = powf(0.97f, me);
    }
    __syncthreads();
    if (chain && me < BLK && top[me * TOPC + k].id == ct[me]) ki[me] = k;
    __syncthreads();
    if (id == 0) *look = 0;
    auto open = [&] {
        const int d = dp[me] + 1;
        if (d >= BLK || ki[me] < 0 || (me < K && top[d * TOPC + k].id == ct[d])) return;
        p = pr[me] * prob[(d * TOPC + ki[me]) * TOPC + k];
    };
    if (me <= K) open();
    for (int m = K + 1; m < NODES; ++m) {
        Best b{p, id};
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const Best q{__shfl_xor_sync(~0u, b.p, o), __shfl_xor_sync(~0u, b.id, o)};
            if (q.p > b.p || (q.p == b.p && q.id < b.id)) b = q;
        }
        if (l == 0) smb[w] = b;
        __syncthreads();
        b = l < 16 ? smb[l] : Best{-1.0f, 1 << 30};
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const Best q{__shfl_xor_sync(~0u, b.p, o), __shfl_xor_sync(~0u, b.id, o)};
            if (q.p > b.p || (q.p == b.p && q.id < b.id)) b = q;
        }
        __syncthreads();
        if (id == b.id) {
            ki[m] = k;
            dp[m] = dp[me] + 1;
            pr[m] = p;
            st->tok[m] = top[dp[m] * TOPC + k].id;
            st->depth[m] = dp[m];
            st->parent[m] = me;
            st->anc[m] = st->anc[me] | (1u << m);
            p = -1;
        }
        __syncthreads();
        if (me == m) open();
    }
}
