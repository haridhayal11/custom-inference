// Weight and activation formats. The values are bit-exact with GGML Q4_K, only the byte order changes.
//
// WEIGHTS  "unit" = rb rows x 256 columns = rb/16 warps x 2304 bytes. One warp owns 16 rows:
//     [0,128)     per row 8 bytes: d (fp16) | 8 x 6-bit scales
//     [128,256)   per row 8 bytes: dmin (fp16) | 8 x 6-bit mins
//     [256,2304)  4 chunks of 512 bytes. In chunk j, lane (g,t) reads one uint4, its m16n8k32 A fragment:
//                 low nibbles = sub-block 2j, high nibbles = sub-block 2j+1
//   A matrix is units[row_tile][k_block]. Matrices that share an input are concatenated along row_tile.
//
// ACTIVATIONS  per 256 values and per group of 8 columns, 2432 bytes:
//     [0,2048)    8 sub-blocks x m16n8k32 B fragment (int8, 32 lanes x uint2)
//     [2048,2304) scale dy [sub-block][column] (fp32)
//     [2304,2432) sum(q)*dy per [sub-block][column] as the m16n8k8 fp16 B fragment (32 lanes x half2)
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

constexpr int WARP_BYTES = 2304;
constexpr int YG_BYTES = 2432;  // one column group, one 256-block

struct ggml_q4k {
    half d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

static_assert(sizeof(ggml_q4k) == 144, "");

__device__ __forceinline__ void q4k_scales(const uint8_t * s, int i, int & sc, int & mn) {
    if (i < 4) {
        sc = s[i] & 63;
        mn = s[i + 4] & 63;
    } else {
        sc = (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4);
        mn = (s[i + 4] >> 4) | ((s[i] >> 6) << 4);
    }
}

// src: ggml rows [nrows][nsb]; dst: units. One block of 2*rb threads writes one unit.
__global__ void q4k_repack(const ggml_q4k * src, uint8_t * dst, int nrows, int nsb, int first_tile, int rb) {
    const int rt = blockIdx.y, sb = blockIdx.x, tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    uint8_t * o = dst + ((size_t)(first_tile + rt) * nsb + sb) * (rb / 16) * WARP_BYTES + warp * WARP_BYTES;
    for (int half_ = 0; half_ < 2; ++half_) {
        const int r = rt * rb + warp * 16 + g + 8 * half_;
        const bool ok = r < nrows;
        const ggml_q4k * b = src + (size_t)r * nsb + sb;
        if (t == 0) {
            uint64_t a = 0, m = 0;
            if (ok) {
                a = *(const uint16_t *)&b->d;
                m = *(const uint16_t *)&b->dmin;
                for (int i = 0; i < 8; ++i) {
                    int sc, mn;
                    q4k_scales(b->scales, i, sc, mn);
                    a |= (uint64_t)sc << (16 + 6 * i);
                    m |= (uint64_t)mn << (16 + 6 * i);
                }
            }
            ((uint64_t *)o)[g * 2 + half_] = a;
            ((uint64_t *)(o + 128))[g * 2 + half_] = m;
        }
        for (int j = 0; j < 4; ++j)
            for (int h = 0; h < 2; ++h)  // h: values 16..31 of the sub-block
                ((uint32_t *)(o + 256 + 512 * j))[lane * 4 + 2 * h + half_] =
                    ok ? ((const uint32_t *)(b->qs + 32 * j))[4 * h + t] : 0u;
    }
}
