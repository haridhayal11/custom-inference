// Quantized matmul for a few columns: Q4_K weights x int8 activations on the int8 tensor cores.
// Every block gets the same number of consecutive units, so the matrix is read in one even wave and the
// kernel is limited by DRAM bandwidth. A row tile can be split across blocks. Each block writes its partial
// sum to its own slot, and the consumer adds the slots in a fixed order to keep results reproducible.
#pragma once
#include "q4k.cuh"

// units = ntiles*nsb, rb = rows per tile = 16 x warps per block
struct MMShape {
    int ntiles, nsb, nctas, rb;
};

__host__ __device__ inline int mm_begin(const MMShape & s, int c) {
    return (int)((int64_t)c * s.ntiles * s.nsb / s.nctas);
}

// units*nctas < 2^32 for every matrix here
__host__ __device__ inline int mm_owner(const MMShape & s, int unit) {
    return (int)(((uint32_t)(unit + 1) * (uint32_t)s.nctas - 1u) / (uint32_t)(s.ntiles * s.nsb));
}

__host__ __device__ inline int mm_slots(const MMShape & s) {
    int per = s.ntiles * s.nsb / s.nctas;
    if (per < 1) per = 1;
    return (s.nsb - 1) / per + 2;
}

// weights are read once per step, so they bypass L1
__device__ __forceinline__ uint4 ld_stream(const void * p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void mma_u8s8(int (&d)[4], uint a0, uint a1, uint a2, uint a3, uint2 b, int c) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y), "r"(c));
}

__device__ __forceinline__ void mma_f16_acc(float (&d)[4], uint a0, uint a1, uint b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ int field6(uint lo, uint hi, int i) {
    const int s = 16 + 6 * i;
    return (s < 32 ? __funnelshift_r(lo, hi, s) : hi >> (s - 32)) & 63;
}

// Touch every cache line of one 256-block of activations once per block. Cores issue in order, so without
// this each miss on an activation fragment would stall the warp separately.
template <int BYTES>
__device__ __forceinline__ void prefetch_lines(const uint8_t * p) {
    #pragma unroll
    for (int o = threadIdx.x * 128; o < BYTES; o += 128 * 128) {
        uint v;
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p + o));
    }
}

// DRAM limits a step, but it would idle between two matmuls. The small kernels in between leave SMs free, so
// they run extra blocks that fetch the first units of every block of the next matmul into the L2 cache.
struct Pull {
    const uint8_t * w;
    MMShape sh;
    int ub;         // bytes per unit
    int u0, units;  // fetches units [u0, u0 + units) of each block
    int blocks;
};

// One warp covers 1 KB, one lane per 32-byte sector. Plain loads would hold the kernel up.
__device__ __forceinline__ void l2_pull(const Pull & p, int blk, int nblk) {
    const int cu = p.ub >> 10, nw = blockDim.x >> 5, l = threadIdx.x & 31;
    const int n = p.sh.nctas * p.units * cu;
    #pragma unroll 1
    for (int c = blk * nw + (threadIdx.x >> 5); c < n; c += nblk * nw) {
        const int un = c / cu, cta = un % p.sh.nctas, u = mm_begin(p.sh, cta) + p.u0 + un / p.sh.nctas;
        if (u >= mm_begin(p.sh, cta + 1)) continue;
        const uint8_t * q = p.w + (size_t)u * p.ub + (c % cu) * 1024 + l * 32;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q));
    }
}

struct WFrag {
    uint4 sc, mn, q[4];
};

__device__ __forceinline__ void load_w(WFrag & f, const uint8_t * p, int lane) {
    f.sc = ld_stream(p + 16 * (lane >> 2));
    f.mn = ld_stream(p + 128 + 16 * (lane >> 2));
    #pragma unroll
    for (int j = 0; j < 4; ++j) f.q[j] = ld_stream(p + 256 + 512 * j + 16 * lane);
}

// out[slot][col][ntiles*128]
template <int NCG>
__global__ void mm_kernel(const uint8_t * __restrict__ W, const uint8_t * __restrict__ Y,
                          float * __restrict__ out, MMShape sh) {
    // integer accumulation on top of 1.5*2^23 leaves a float in the register
    constexpr int MAGIC = 0x4B400000;
    constexpr float MAGICF = 12582912.0f;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int u1 = mm_begin(sh, blockIdx.x + 1);
    int u = mm_begin(sh, blockIdx.x);
    if (u >= u1) return;
    int rt = u / sh.nsb, sb = u - rt * sh.nsb;
    const int ub = sh.rb / 16 * WARP_BYTES;
    const uint8_t * wp = W + (size_t)u * ub + warp * WARP_BYTES;
    float acc[NCG][4];
    #pragma unroll
    for (int c = 0; c < NCG; ++c)
        for (int i = 0; i < 4; ++i) acc[c][i] = 0.0f;
    WFrag nx;
    load_w(nx, wp, lane);
    prefetch_lines<NCG * YG_BYTES>(Y + (size_t)sb * NCG * YG_BYTES);
    while (true) {
        const WFrag w = nx;
        ++u;
        wp += ub;
        // the next unit is in flight while this one is computed
        if (u < u1) {
            load_w(nx, wp, lane);
            prefetch_lines<NCG * YG_BYTES>(Y + (size_t)(sb + 1 == sh.nsb ? 0 : sb + 1) * NCG * YG_BYTES);
        }
        const uint8_t * y = Y + (size_t)sb * NCG * YG_BYTES;
        const float d0 = __half2float(*(const half *)&w.sc.x), d1 = __half2float(*(const half *)&w.sc.z);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int s = 2 * j + hi;
                uint2 bb[NCG];
                float2 dd[NCG];
                #pragma unroll
                for (int c = 0; c < NCG; ++c) {
                    bb[c] = __ldg((const uint2 *)(y + c * YG_BYTES + 256 * s) + lane);
                    dd[c] = __ldg((const float2 *)(y + c * YG_BYTES + 2048 + 32 * s) + t);
                }
                const uint a0 = (w.q[j].x >> (4 * hi)) & 0x0F0F0F0Fu;
                const uint a1 = (w.q[j].y >> (4 * hi)) & 0x0F0F0F0Fu;
                const uint a2 = (w.q[j].z >> (4 * hi)) & 0x0F0F0F0Fu;
                const uint a3 = (w.q[j].w >> (4 * hi)) & 0x0F0F0F0Fu;
                const float s0 = d0 * (float)field6(w.sc.x, w.sc.y, s);
                const float s1 = d1 * (float)field6(w.sc.z, w.sc.w, s);
                #pragma unroll
                for (int c = 0; c < NCG; ++c) {
                    const uint2 b = bb[c];
                    const float2 dy = dd[c];
                    int m[4];
                    mma_u8s8(m, a0, a1, a2, a3, b, MAGIC);
                    acc[c][0] = fmaf(__int_as_float(m[0]) - MAGICF, s0 * dy.x, acc[c][0]);
                    acc[c][1] = fmaf(__int_as_float(m[1]) - MAGICF, s0 * dy.y, acc[c][1]);
                    acc[c][2] = fmaf(__int_as_float(m[2]) - MAGICF, s1 * dy.x, acc[c][2]);
                    acc[c][3] = fmaf(__int_as_float(m[3]) - MAGICF, s1 * dy.y, acc[c][3]);
                }
            }
        }
        {  // mins: one fp16 MMA over the 8 sub-blocks
            const float m0 = -__half2float(*(const half *)&w.mn.x);
            const float m1 = -__half2float(*(const half *)&w.mn.z);
            const half2 a0 = __floats2half2_rn(m0 * (float)field6(w.mn.x, w.mn.y, 2 * t),
                                               m0 * (float)field6(w.mn.x, w.mn.y, 2 * t + 1));
            const half2 a1 = __floats2half2_rn(m1 * (float)field6(w.mn.z, w.mn.w, 2 * t),
                                               m1 * (float)field6(w.mn.z, w.mn.w, 2 * t + 1));
            #pragma unroll
            for (int c = 0; c < NCG; ++c)
                mma_f16_acc(acc[c], *(const uint *)&a0, *(const uint *)&a1,
                            __ldg((const uint *)(y + c * YG_BYTES + 2304) + lane));
        }
        ++sb;
        if (sb == sh.nsb || u == u1) {
            const int slot = blockIdx.x - mm_owner(sh, rt * sh.nsb), nr = sh.ntiles * sh.rb;
            const int r = rt * sh.rb + warp * 16 + g;
            #pragma unroll
            for (int c = 0; c < NCG; ++c) {
                float * o = out + ((size_t)slot * NCG * 8 + c * 8 + 2 * t) * nr + r;
                o[0] = acc[c][0];
                o[nr] = acc[c][1];
                o[8] = acc[c][2];
                o[nr + 8] = acc[c][3];
                acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.0f;
            }
            if (u == u1) break;
            sb = 0;
            ++rt;
        }
    }
}

// Prompt processing: many columns, compute bound. Activations share one scale over WSEG sub-blocks (32*WSEG
// values), so the sub-block scales can be applied in integers (|sum| < 32*15*127*63*8 = 31M) and float work
// is needed once per segment instead of once per MMA.
// With WSEG = 2 the KL to llama.cpp is within ~2x of its own batch-size noise. 8 is ~15% faster at 4x the KL.
#ifndef WSEG
#define WSEG 2
#endif

template <int NCG>
__global__ void mm_wide(const uint8_t * __restrict__ W, const uint8_t * __restrict__ Y,
                        float * __restrict__ out, MMShape sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int ub = sh.rb / 16 * WARP_BYTES, u1 = mm_begin(sh, blockIdx.x + 1);
    int u = mm_begin(sh, blockIdx.x);
    if (u >= u1) return;
    int rt = u / sh.nsb, sb = u - rt * sh.nsb;
    const uint8_t * wp = W + (size_t)u * ub + warp * WARP_BYTES;
    float acc[NCG][4];
    #pragma unroll
    for (int c = 0; c < NCG; ++c)
        for (int i = 0; i < 4; ++i) acc[c][i] = 0.0f;
    WFrag nx;
    load_w(nx, wp, lane);
    while (true) {
        const WFrag w = nx;
        ++u;
        wp += ub;
        if (u < u1) load_w(nx, wp, lane);
        const uint8_t * y = Y + (size_t)sb * NCG * YG_BYTES;
        int ai[NCG][4];
        const float d0 = __half2float(*(const half *)&w.sc.x);
        const float d1 = __half2float(*(const half *)&w.sc.z);
        const float m0 = -__half2float(*(const half *)&w.mn.x);
        const float m1 = -__half2float(*(const half *)&w.mn.z);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int sh4 = 4 * (s & 1);
            const uint4 q = w.q[s >> 1];
            const bool first = s % WSEG == 0, last = s % WSEG == WSEG - 1;
            const uint a0 = (q.x >> sh4) & 0x0F0F0F0Fu, a1 = (q.y >> sh4) & 0x0F0F0F0Fu;
            const uint a2 = (q.z >> sh4) & 0x0F0F0F0Fu, a3 = (q.w >> sh4) & 0x0F0F0F0Fu;
            const int s0 = field6(w.sc.x, w.sc.y, s), s1 = field6(w.sc.z, w.sc.w, s);
            #pragma unroll
            for (int c = 0; c < NCG; ++c) {
                int m[4];
                mma_u8s8(m, a0, a1, a2, a3, __ldg((const uint2 *)(y + c * YG_BYTES + 256 * s) + lane), 0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) ai[c][i] = (first ? 0 : ai[c][i]) + m[i] * (i < 2 ? s0 : s1);
                if (last) {
                    const float2 dy = __ldg((const float2 *)(y + c * YG_BYTES + 2048 + 32 * s) + t);
                    acc[c][0] = fmaf((float)ai[c][0], d0 * dy.x, acc[c][0]);
                    acc[c][1] = fmaf((float)ai[c][1], d0 * dy.y, acc[c][1]);
                    acc[c][2] = fmaf((float)ai[c][2], d1 * dy.x, acc[c][2]);
                    acc[c][3] = fmaf((float)ai[c][3], d1 * dy.y, acc[c][3]);
                }
            }
        }
        const half2 a0 = __floats2half2_rn(m0 * (float)field6(w.mn.x, w.mn.y, 2 * t),
                                           m0 * (float)field6(w.mn.x, w.mn.y, 2 * t + 1));
        const half2 a1 = __floats2half2_rn(m1 * (float)field6(w.mn.z, w.mn.w, 2 * t),
                                           m1 * (float)field6(w.mn.z, w.mn.w, 2 * t + 1));
        #pragma unroll
        for (int c = 0; c < NCG; ++c)
            mma_f16_acc(acc[c], *(const uint *)&a0, *(const uint *)&a1,
                        __ldg((const uint *)(y + c * YG_BYTES + 2304) + lane));
        ++sb;
        if (sb == sh.nsb || u == u1) {
            const int slot = blockIdx.x - mm_owner(sh, rt * sh.nsb), nr = sh.ntiles * sh.rb;
            const int r = rt * sh.rb + warp * 16 + g;
            #pragma unroll
            for (int c = 0; c < NCG; ++c) {
                float * o = out + ((size_t)slot * NCG * 8 + c * 8 + 2 * t) * nr + r;
                o[0] = acc[c][0];
                o[nr] = acc[c][1];
                o[8] = acc[c][2];
                o[nr + 8] = acc[c][3];
                acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.0f;
            }
            if (u == u1) break;
            sb = 0;
            ++rt;
        }
    }
}
