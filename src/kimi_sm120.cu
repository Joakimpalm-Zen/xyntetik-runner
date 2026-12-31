// moonshotai/Kimi-K3.1-Pro ("kimi") NVIDIA Blackwell sm_120a native block-scaled
// Tensor Core GEMM module (mma.sync.aligned.kind::mxf8f6f4.block_scale).
//
// Embedded separately into src/kimi_ptx120.h (g_kimi_ptx120_src) and loaded
// dynamically by gpu_kimi_open() on compute capability 12.0 devices while
// keeping src/kimi_ptx.h at PTX ISA 7.8 / sm_86 for universal Ampere/Ada/CI
// portability. All __shared__ arrays live directly inside the extern "C"
// kernel entry so nvcc never emits checkout-dependent _INTERNAL_ symbols.

#include <stdint.h>
#include "kimi_e8_lut.cuh"

static __device__ __constant__ uint32_t c_km120_iq3xxs_grid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

__device__ __forceinline__ float km120_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float km120_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t km120_f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ uint16_t km120_u16_le(const unsigned char *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t km120_u32_le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ void km120_get_scale_min_k4(int j, const unsigned char *q,
                                                       uint8_t *sc, uint8_t *m) {
    if (j < 4) {
        *sc = q[j] & 63u;
        *m  = q[j + 4] & 63u;
    } else {
        *sc = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ uint16_t km120_cvt_e4m3x2(float a, float b) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float km120_e4m3_to_f32(uint8_t b) {
    uint16_t in2 = (uint16_t)b;
    uint32_t f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(in2));
    uint16_t lo = (uint16_t)(f16x2 & 0xFFFFu);
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(lo));
    return out;
}

__device__ __forceinline__ uint8_t km120_pick_ue8m0(float amax) {
    if (!(amax > 0.0f)) return 0u;
    int exp_b = 0;
    frexpf(amax / 448.0f, &exp_b);
    int e8 = exp_b + 127;
    if (e8 < 0)   e8 = 0;
    if (e8 > 254) e8 = 254;
    return (uint8_t)e8;
}

__device__ __forceinline__ float km120_ue8m0_to_f32(uint8_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u); // 2^-127
    return __uint_as_float(((uint32_t)e) << 23);
}

__device__ __forceinline__ uint32_t km120_pack4_bytes(uint8_t qb) {
    uint32_t p = (uint32_t)qb;
    p |= (__shfl_xor_sync(0xFFFFFFFFu, p, 1) << 8);
    p |= (__shfl_xor_sync(0xFFFFFFFFu, p, 2) << 16);
    return p;
}

__device__ __forceinline__ uint32_t km120_pack4_e2m1_shl2(uint16_t n4) {
    uint32_t u = (uint32_t)n4;
    return ((u & 0x000Fu) << 2) |
           ((u & 0x00F0u) << 6) |
           ((u & 0x0F00u) << 10) |
           ((u & 0xF000u) << 14);
}

__device__ __forceinline__ void km120_mma_e4m3_e2m1(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb)
{
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "%10, {0, 0}, "
        "%11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(sa), "r"(sb)
    );
}

__device__ __forceinline__ void km120_mma_e4m3_e4m3(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb)
{
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "%10, {0, 0}, "
        "%11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(sa), "r"(sb)
    );
}

// Grid: ((n_out + 31) / 32, (T + 63) / 64, 1), Block: (128, 1, 1)
// Each CTA computes up to 64 token rows (4 M-tiles of 16) x 32 output rows
// (4 warps x 8 output rows/warp). Requires (n_in & 31) == 0 (and (n_in & 255) == 0
// for 256-superblock K-quant / IQ3_XXS types).
extern "C" __global__ void km_sm120_gemm_mxf8f6f4(
    const unsigned char *W,
    int wtype,
    const float *X,          // [T, x_stride]
    int x_stride,
    float *Y,                // [T, y_stride]
    int y_stride,
    int n_in,
    int n_out,
    int T,
    float beta_dst)
{
    __shared__ uint32_t sX_q[5][64][8];
    __shared__ uint8_t  sX_s[5][64];
    __shared__ uint32_t sW_q[4][5][8][8];
    __shared__ uint8_t  sW_s[4][5][8];
    __shared__ float    sW_f[4][2][8];

    int tid      = (int)threadIdx.x;
    int warp_id  = tid >> 5;   // 0..3
    int lane     = tid & 31;   // 0..31
    int gid      = lane >> 2;  // 0..7
    int tid4     = lane & 3;   // 0..3

    int row_base = (int)blockIdx.x * 32 + warp_id * 8;
    int t_base   = (int)blockIdx.y * 64;
    if (t_base >= T) return;

    int t_rows   = (T - t_base < 64) ? (T - t_base) : 64;
    int nm_tiles = (t_rows + 15) >> 4; // 1..4
    int m_pad    = nm_tiles << 4;
    int nx_terms = (wtype == 39 || wtype == 251 || wtype == 18 || wtype == 21) ? 4 : 5;

    float acc[4][4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        acc[m][0] = 0.0f;
        acc[m][1] = 0.0f;
        acc[m][2] = 0.0f;
        acc[m][3] = 0.0f;
    }

    int nb = n_in >> 5;
    size_t row_bytes = 0;
    if (wtype == 0)       row_bytes = (size_t)n_in * 4u;
    else if (wtype == 30) row_bytes = (size_t)n_in * 2u;
    else if (wtype == 8)  row_bytes = (size_t)nb * 34u;
    else if (wtype == 39) row_bytes = (size_t)nb * 17u;
    else if (wtype == 11) row_bytes = (size_t)(n_in >> 8) * 110u;
    else if (wtype == 12) row_bytes = (size_t)(n_in >> 8) * 144u;
    else if (wtype == 13) row_bytes = (size_t)(n_in >> 8) * 176u;
    else if (wtype == 14) row_bytes = (size_t)(n_in >> 8) * 210u;
    else if (wtype == 18) row_bytes = (size_t)(n_in >> 8) * 98u;
    else if (wtype == 21) row_bytes = (size_t)(n_in >> 8) * 110u;
    else if (wtype == 22) row_bytes = (size_t)(n_in >> 8) * 82u;
    else if (wtype == 23) row_bytes = (size_t)(n_in >> 8) * 136u;
    else if (wtype == 251) {
        int np = nb >> 1;
        row_bytes = (size_t)np * 25u + (size_t)(nb & 1) * 13u;
    } else {
        return;
    }

    for (int b = 0; b < nb; b++) {
        int col0 = b << 5;

        // 1. Cooperative warp-wide Split-MXFP8 activation quantization (with
        //    fused register Walsh-Hadamard transform when wtype == 251).
        uint32_t h_sbits = (wtype == 251) ? km_dual_e8_signs32_dev(b) : 0u;
        for (int r = warp_id; r < m_pad; r += 4) {
            float xv = (r < t_rows)
                     ? __ldg(&X[(size_t)(t_base + r) * (size_t)x_stride + (size_t)(col0 + lane)])
                     : 0.0f;
            if (wtype == 251) {
                xv *= (((h_sbits >> lane) & 1u) ? -1.0f : 1.0f);
                #pragma unroll
                for (int st = 1; st < 32; st <<= 1) {
                    float p = __shfl_xor_sync(0xFFFFFFFFu, xv, st);
                    xv = (lane & st) ? (p - xv) : (p + xv);
                }
                xv *= 0.17677669529663689f;
            }
            for (int tm = 0; tm < nx_terms; tm++) {
                float amax = fabsf(xv);
                #pragma unroll
                for (int st = 16; st > 0; st >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, st));
                uint8_t e8 = km120_pick_ue8m0(amax);
                if (lane == 0) sX_s[tm][r] = e8;
                float sc  = km120_ue8m0_to_f32(e8);
                float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
                uint16_t qpair = km120_cvt_e4m3x2(xv * inv, 0.0f);
                uint8_t  qb    = (uint8_t)(qpair & 0xFFu);
                xv -= km120_e4m3_to_f32(qb) * sc;
                uint32_t p32 = km120_pack4_bytes(qb);
                if (tid4 == 0) sX_q[tm][r][gid] = p32;
            }
        }
        __syncthreads();

        // 2. Per-warp weight unpack + NVIDIA Blackwell mxf8f6f4.block_scale MMA across M-tiles.
        if (wtype == 39) {
            // Native FP8 x FP4 (e4m3.e2m1) with direct ue8m0 block scale!
            int wrow = row_base + gid;
            uint32_t b0 = 0u, b1 = 0u, sb = 0u;
            if (wrow < n_out) {
                const unsigned char *blk = W + (size_t)wrow * row_bytes + (size_t)b * 17u;
                uint32_t raw4 = km120_u32_le(blk + 1u + (size_t)tid4 * 4u);
                b0 = (raw4 & 0x0F0F0F0Fu) << 2;
                b1 = ((raw4 >> 4) & 0x0F0F0F0Fu) << 2;
                if (tid4 == 0) sb = (uint32_t)__ldg(&blk[0]);
            }
            for (int m = 0; m < nm_tiles; m++) {
                int mr = (m << 4) + gid;
                for (int tx = 0; tx < 4; tx++) {
                    uint32_t a0 = sX_q[tx][mr][tid4];
                    uint32_t a1 = sX_q[tx][mr + 8][tid4];
                    uint32_t a2 = sX_q[tx][mr][tid4 + 4];
                    uint32_t a3 = sX_q[tx][mr + 8][tid4 + 4];
                    uint32_t sa = (tid4 == 0) ? (uint32_t)sX_s[tx][mr]
                                : (tid4 == 1) ? (uint32_t)sX_s[tx][mr + 8] : 0u;
                    km120_mma_e4m3_e2m1(acc[m][0], acc[m][1], acc[m][2], acc[m][3],
                                        a0, a1, a2, a3, b0, b1, sa, sb);
                }
            }
        } else if (wtype == 251) {
            // Native 2-Stage Gosset Dual-E8 FP8 x FP4 (e4m3.e2m1) with exact FP32 s1/s2 row scales!
            int wrow = row_base + gid;
            int n_pairs = nb >> 1;
            uint32_t b0_s1 = 0u, b1_s1 = 0u, b0_s2 = 0u, b1_s2 = 0u;
            float s1 = 0.0f, s2 = 0.0f;
            if (wrow < n_out) {
                const unsigned char *wr = W + (size_t)wrow * row_bytes;
                const unsigned char *s2p;
                const unsigned char *s1p;
                uint8_t u_nib;
                if (b < (n_pairs << 1)) {
                    const unsigned char *sb_p = wr + (size_t)(b >> 1) * 25u;
                    int odd = b & 1;
                    s2p   = sb_p + (size_t)odd * 8u;
                    u_nib = odd ? (__ldg(&sb_p[16]) >> 4) : (__ldg(&sb_p[16]) & 0x0Fu);
                    s1p   = sb_p + 17u + (size_t)odd * 4u;
                } else {
                    const unsigned char *tb = wr + (size_t)n_pairs * 25u;
                    s2p   = tb;
                    u_nib = __ldg(&tb[8]) & 0x0Fu;
                    s1p   = tb + 9u;
                }
                s1 = km120_f16_to_f32(km120_u16_le(s2p));
                s2 = (u_nib > 0u) ? km120_f16_to_f32(km120_f32_to_f16(s1 * ((float)u_nib / 24.0f))) : 0.0f;
                int m_lo = tid4 >> 1;     // 0 or 1
                int m_hi = m_lo + 2;      // 2 or 3
                int sh16 = (tid4 & 1) * 16;
                uint16_t sym2_lo = (m_lo == 0)
                    ? ((uint16_t)__ldg(&s2p[2]) | (((uint16_t)__ldg(&s2p[3]) & 0x0Fu) << 8))
                    : (((uint16_t)__ldg(&s2p[3]) >> 4) | ((uint16_t)__ldg(&s2p[4]) << 4));
                uint16_t sym2_hi = (m_hi == 2)
                    ? ((uint16_t)__ldg(&s2p[5]) | (((uint16_t)__ldg(&s2p[6]) & 0x0Fu) << 8))
                    : (((uint16_t)__ldg(&s2p[6]) >> 4) | ((uint16_t)__ldg(&s2p[7]) << 4));
                if (sym2_lo >= 2401u) sym2_lo = 0u;
                if (sym2_hi >= 2401u) sym2_hi = 0u;
                uint8_t sym1_lo = __ldg(&s1p[m_lo]);
                uint8_t sym1_hi = __ldg(&s1p[m_hi]);
                if (sym1_lo >= 241u) sym1_lo = 0u;
                if (sym1_hi >= 241u) sym1_hi = 0u;

                b0_s1 = km120_pack4_e2m1_shl2((uint16_t)(c_km_e8_nib8[sym2_lo] >> sh16));
                b1_s1 = km120_pack4_e2m1_shl2((uint16_t)(c_km_e8_nib8[sym2_hi] >> sh16));
                b0_s2 = km120_pack4_e2m1_shl2((uint16_t)(c_km_e8_nib8[sym1_lo] >> sh16));
                b1_s2 = km120_pack4_e2m1_shl2((uint16_t)(c_km_e8_nib8[sym1_hi] >> sh16));
            }
            if (tid4 == 0) {
                sW_f[warp_id][0][gid] = s1;
                sW_f[warp_id][1][gid] = s2;
            }
            __syncwarp();
            float s1_c0 = sW_f[warp_id][0][tid4 * 2];
            float s1_c1 = sW_f[warp_id][0][tid4 * 2 + 1];
            float s2_c0 = sW_f[warp_id][1][tid4 * 2];
            float s2_c1 = sW_f[warp_id][1][tid4 * 2 + 1];
            uint32_t sb_unit = (tid4 == 0) ? 127u : 0u;
            for (int m = 0; m < nm_tiles; m++) {
                int mr = (m << 4) + gid;
                float t1_0 = 0.f, t1_1 = 0.f, t1_2 = 0.f, t1_3 = 0.f;
                float t2_0 = 0.f, t2_1 = 0.f, t2_2 = 0.f, t2_3 = 0.f;
                for (int tx = 0; tx < 4; tx++) {
                    uint32_t a0 = sX_q[tx][mr][tid4];
                    uint32_t a1 = sX_q[tx][mr + 8][tid4];
                    uint32_t a2 = sX_q[tx][mr][tid4 + 4];
                    uint32_t a3 = sX_q[tx][mr + 8][tid4 + 4];
                    uint32_t sa = (tid4 == 0) ? (uint32_t)sX_s[tx][mr]
                                : (tid4 == 1) ? (uint32_t)sX_s[tx][mr + 8] : 0u;
                    km120_mma_e4m3_e2m1(t1_0, t1_1, t1_2, t1_3,
                                        a0, a1, a2, a3, b0_s1, b1_s1, sa, sb_unit);
                    km120_mma_e4m3_e2m1(t2_0, t2_1, t2_2, t2_3,
                                        a0, a1, a2, a3, b0_s2, b1_s2, sa, sb_unit);
                }
                acc[m][0] += t1_0 * s1_c0 + t2_0 * s2_c0;
                acc[m][1] += t1_1 * s1_c1 + t2_1 * s2_c1;
                acc[m][2] += t1_2 * s1_c0 + t2_2 * s2_c0;
                acc[m][3] += t1_3 * s1_c1 + t2_3 * s2_c1;
            }
            __syncwarp();
        } else if (wtype == 18) {
            // Exact 2-plane e4m3 decomposition of IQ3_XXS ({4,12,20,28,36,44,52,60} + {0,2})
            int sb_idx = b >> 3;
            int ib     = b & 7;
            int k4     = lane >> 2;
            int e4     = lane & 3;
            int sgrp   = lane >> 3;
            int sbit   = lane & 7;
            for (int n = 0; n < 8; n++) {
                int wrow = row_base + n;
                float w_hi = 0.0f, w_lo = 0.0f, db = 0.0f;
                if (wrow < n_out) {
                    const unsigned char *blk = W + (size_t)wrow * row_bytes + (size_t)sb_idx * 98u;
                    float d = km120_f16_to_f32(km120_u16_le(blk));
                    const unsigned char *qs = blk + 2u;
                    uint32_t aux32 = km120_u32_le(qs + 64u + (size_t)ib * 4u);
                    db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                    uint8_t signs7 = (uint8_t)((aux32 >> (7 * sgrp)) & 0x7Fu);
                    uint8_t parity = (uint8_t)(__popc((unsigned)signs7) & 1u);
                    uint8_t signs8 = signs7 | (uint8_t)(parity << 7);
                    float sgn = (signs8 & (1u << sbit)) ? -1.0f : 1.0f;
                    uint32_t gw = c_km120_iq3xxs_grid[__ldg(&qs[8 * ib + k4])];
                    uint32_t mag = (gw >> (8 * e4)) & 0xFFu;
                    w_hi = sgn * (float)((mag == 62u) ? 60u : mag);
                    w_lo = (mag == 62u) ? (sgn * 2.0f) : 0.0f;
                }
                if (lane == 0) sW_f[warp_id][0][n] = db;
                uint16_t q2 = km120_cvt_e4m3x2(w_hi, w_lo);
                uint32_t p_hi = km120_pack4_bytes((uint8_t)(q2 & 0xFFu));
                uint32_t p_lo = km120_pack4_bytes((uint8_t)(q2 >> 8));
                if (tid4 == 0) {
                    sW_q[warp_id][0][n][gid] = p_hi;
                    sW_q[warp_id][1][n][gid] = p_lo;
                }
            }
            __syncwarp();
            uint32_t b0_hi = sW_q[warp_id][0][gid][tid4];
            uint32_t b1_hi = sW_q[warp_id][0][gid][tid4 + 4];
            uint32_t b0_lo = sW_q[warp_id][1][gid][tid4];
            uint32_t b1_lo = sW_q[warp_id][1][gid][tid4 + 4];
            float db_c0 = sW_f[warp_id][0][tid4 * 2];
            float db_c1 = sW_f[warp_id][0][tid4 * 2 + 1];
            uint32_t sb_unit = (tid4 == 0) ? 127u : 0u;
            for (int m = 0; m < nm_tiles; m++) {
                int mr = (m << 4) + gid;
                float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                for (int tx = 0; tx < 4; tx++) {
                    uint32_t a0 = sX_q[tx][mr][tid4];
                    uint32_t a1 = sX_q[tx][mr + 8][tid4];
                    uint32_t a2 = sX_q[tx][mr][tid4 + 4];
                    uint32_t a3 = sX_q[tx][mr + 8][tid4 + 4];
                    uint32_t sa = (tid4 == 0) ? (uint32_t)sX_s[tx][mr]
                                : (tid4 == 1) ? (uint32_t)sX_s[tx][mr + 8] : 0u;
                    km120_mma_e4m3_e4m3(t0, t1, t2, t3, a0, a1, a2, a3, b0_hi, b1_hi, sa, sb_unit);
                    km120_mma_e4m3_e4m3(t0, t1, t2, t3, a0, a1, a2, a3, b0_lo, b1_lo, sa, sb_unit);
                }
                acc[m][0] += t0 * db_c0;
                acc[m][1] += t1 * db_c1;
                acc[m][2] += t2 * db_c0;
                acc[m][3] += t3 * db_c1;
            }
            __syncwarp();
        } else if (wtype == 21) {
            // Exact 1-plane e4m3 representation of IQ3_S ({1,3,5,7,9,11,13,15} are 0-ULP exact in e4m3!)
            int sb_idx = b >> 3;
            int ib     = b & 7;
            int k8     = lane >> 2;
            int e4     = lane & 3;
            for (int n = 0; n < 8; n++) {
                int wrow = row_base + n;
                float wv = 0.0f, db = 0.0f;
                if (wrow < n_out) {
                    const unsigned char *blk = W + (size_t)wrow * row_bytes + (size_t)sb_idx * 110u;
                    float d = km120_f16_to_f32(km120_u16_le(blk));
                    uint8_t sc_b = __ldg(&blk[106 + (ib >> 1)]);
                    int sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0xFu);
                    db = d * (float)(1 + 2 * sc4);
                    uint32_t gidx = (uint32_t)__ldg(&blk[2 + 8 * ib + k8]) |
                                    (((uint32_t)(__ldg(&blk[66 + ib]) >> k8) & 1u) << 8);
                    uint32_t mag = (c_km_iq3s_grid[gidx] >> (8 * e4)) & 0xFFu;
                    float sgn = (__ldg(&blk[74 + 4 * ib + (lane >> 3)]) & (1u << (lane & 7))) ? -1.0f : 1.0f;
                    wv = sgn * (float)mag;
                }
                if (lane == 0) sW_f[warp_id][0][n] = db;
                uint16_t q1 = km120_cvt_e4m3x2(wv, 0.0f);
                uint32_t p0 = km120_pack4_bytes((uint8_t)(q1 & 0xFFu));
                if (tid4 == 0) sW_q[warp_id][0][n][gid] = p0;
            }
            __syncwarp();
            uint32_t b0 = sW_q[warp_id][0][gid][tid4];
            uint32_t b1 = sW_q[warp_id][0][gid][tid4 + 4];
            float db_c0 = sW_f[warp_id][0][tid4 * 2];
            float db_c1 = sW_f[warp_id][0][tid4 * 2 + 1];
            uint32_t sb_unit = (tid4 == 0) ? 127u : 0u;
            for (int m = 0; m < nm_tiles; m++) {
                int mr = (m << 4) + gid;
                float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                for (int tx = 0; tx < 4; tx++) {
                    uint32_t a0 = sX_q[tx][mr][tid4];
                    uint32_t a1 = sX_q[tx][mr + 8][tid4];
                    uint32_t a2 = sX_q[tx][mr][tid4 + 4];
                    uint32_t a3 = sX_q[tx][mr + 8][tid4 + 4];
                    uint32_t sa = (tid4 == 0) ? (uint32_t)sX_s[tx][mr]
                                : (tid4 == 1) ? (uint32_t)sX_s[tx][mr + 8] : 0u;
                    km120_mma_e4m3_e4m3(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, sa, sb_unit);
                }
                acc[m][0] += t0 * db_c0;
                acc[m][1] += t1 * db_c1;
                acc[m][2] += t2 * db_c0;
                acc[m][3] += t3 * db_c1;
            }
            __syncwarp();
        } else {
            // 5-term Split-MXFP8 e4m3.e4m3 (tx + tw <= 4, 15 MMAs) for Q6_K, Q4_K, Q3_K, Q8_0, BF16, F32
            int sb_idx = b >> 3;
            int ib     = b & 7;
            for (int n = 0; n < 8; n++) {
                int wrow = row_base + n;
                float wv = 0.0f;
                if (wrow < n_out) {
                    const unsigned char *wr = W + (size_t)wrow * row_bytes;
                    if (wtype == 0) {
                        wv = __ldg(((const float *)wr) + col0 + lane);
                    } else if (wtype == 30) {
                        wv = km120_bf16_to_f32(__ldg(((const uint16_t *)wr) + col0 + lane));
                    } else if (wtype == 8) {
                        const unsigned char *blk = wr + (size_t)b * 34u;
                        float d = km120_f16_to_f32(km120_u16_le(blk));
                        wv = d * (float)((int8_t)__ldg(&blk[2 + lane]));
                    } else if (wtype == 11) {
                        const unsigned char *blk = wr + (size_t)sb_idx * 110u;
                        float dall = km120_f16_to_f32(km120_u16_le(blk + 108u));
                        uint8_t hm_lane = __ldg(&blk[lane]);
                        int half_i = ib >> 2;
                        int sub4   = ib & 3;
                        uint8_t q2 = (__ldg(&blk[32 + half_i * 32 + lane]) >> (2 * sub4)) & 3u;
                        uint8_t hb = (hm_lane >> ib) & 1u;
                        int qv = (int)(q2 | (hb << 2)) - 4;
                        int is = (ib << 1) + (lane >> 4);
                        uint8_t sc_b = (is < 8) ? (__ldg(&blk[96 + is]) & 0xFu)
                                                : (__ldg(&blk[96 + is - 8]) >> 4);
                        uint8_t sc_h = (__ldg(&blk[96 + 8 + (is & 3)]) >> (2 * (is >> 2))) & 3u;
                        int sc = (int)(sc_b | (sc_h << 4)) - 32;
                        wv = dall * (float)sc * (float)qv;
                    } else if (wtype == 12) {
                        const unsigned char *blk = wr + (size_t)sb_idx * 144u;
                        float dall = km120_f16_to_f32(km120_u16_le(blk));
                        float dmin = km120_f16_to_f32(km120_u16_le(blk + 2u));
                        uint8_t sc, mn;
                        km120_get_scale_min_k4(ib, blk + 4u, &sc, &mn);
                        uint8_t qb = __ldg(&blk[16 + (ib >> 1) * 32 + lane]);
                        uint8_t qv = (ib & 1) ? (qb >> 4) : (qb & 0xFu);
                        wv = dall * (float)sc * (float)qv - dmin * (float)mn;
                    } else if (wtype == 13) {
                        const unsigned char *blk = wr + (size_t)sb_idx * 176u;
                        float dall = km120_f16_to_f32(km120_u16_le(blk));
                        float dmin = km120_f16_to_f32(km120_u16_le(blk + 2u));
                        uint8_t sc, mn;
                        km120_get_scale_min_k4(ib, blk + 4u, &sc, &mn);
                        uint8_t qb = __ldg(&blk[48 + (ib >> 1) * 32 + lane]);
                        uint8_t qv = ((ib & 1) ? (qb >> 4) : (qb & 0xFu)) |
                                     (((__ldg(&blk[16 + lane]) >> ib) & 1u) << 4);
                        wv = dall * (float)sc * (float)qv - dmin * (float)mn;
                    } else if (wtype == 14) {
                        const unsigned char *blk = wr + (size_t)sb_idx * 210u;
                        float dall = km120_f16_to_f32(km120_u16_le(blk + 208u));
                        int half_i = ib >> 2;
                        int sub4   = ib & 3;
                        uint8_t qlb = __ldg(&blk[half_i * 64 + ((sub4 & 1) ? 32 : 0) + lane]);
                        uint8_t qhb = __ldg(&blk[128 + half_i * 32 + lane]);
                        uint8_t qlo = (sub4 >= 2) ? (qlb >> 4) : (qlb & 0xFu);
                        uint8_t qhi = (qhb >> (2 * sub4)) & 3u;
                        int qv = (int)(qlo | (qhi << 4)) - 32;
                        int sc = (int)((int8_t)__ldg(&blk[192 + ib * 2 + (lane >> 4)]));
                        wv = dall * (float)sc * (float)qv;
                    } else if (wtype == 22) {
                        const unsigned char *blk = wr + (size_t)sb_idx * 82u;
                        float d = km120_f16_to_f32(km120_u16_le(blk));
                        uint8_t sc_b = __ldg(&blk[74 + ib]);
                        int l4 = lane >> 3, j8 = lane & 7;
                        float dl = d * (0.5f + (float)((l4 < 2) ? (sc_b & 0xFu) : (sc_b >> 4))) * 0.25f;
                        uint32_t gidx = (uint32_t)__ldg(&blk[2 + 4 * ib + l4]) |
                                        (((uint32_t)__ldg(&blk[66 + ib]) << (8 - 2 * l4)) & 0x300u);
                        uint8_t mag = (uint8_t)((c_km_iq2s_grid[gidx] >> (8 * j8)) & 0xFFu);
                        float sgn = (__ldg(&blk[34 + 4 * ib + l4]) & (1u << j8)) ? -1.0f : 1.0f;
                        wv = dl * sgn * (float)mag;
                    } else if (wtype == 23) {
                        const unsigned char *blk = wr + (size_t)sb_idx * 136u;
                        float d = km120_f16_to_f32(km120_u16_le(blk));
                        uint16_t sh = km120_u16_le(blk + 2u);
                        int ls = (int)(((__ldg(&blk[4 + (ib >> 1)]) >> (4 * (ib & 1))) & 0xFu) |
                                       (((sh >> (2 * ib)) & 3u) << 4));
                        float dl = d * (float)(ls - 32);
                        uint8_t qb = __ldg(&blk[8 + 16 * ib + (lane & 15)]);
                        uint8_t nib = (lane < 16) ? (qb & 0xFu) : (qb >> 4);
                        wv = dl * (float)c_km_iq4nl_lut[nib];
                    }
                }
                for (int tw = 0; tw < 5; tw++) {
                    float amax = fabsf(wv);
                    #pragma unroll
                    for (int st = 16; st > 0; st >>= 1)
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, st));
                    uint8_t e8 = km120_pick_ue8m0(amax);
                    if (lane == 0) sW_s[warp_id][tw][n] = e8;
                    float sc  = km120_ue8m0_to_f32(e8);
                    float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
                    uint16_t qpair = km120_cvt_e4m3x2(wv * inv, 0.0f);
                    uint8_t  qb    = (uint8_t)(qpair & 0xFFu);
                    wv -= km120_e4m3_to_f32(qb) * sc;
                    uint32_t p32 = km120_pack4_bytes(qb);
                    if (tid4 == 0) sW_q[warp_id][tw][n][gid] = p32;
                }
            }
            __syncwarp();
            for (int m = 0; m < nm_tiles; m++) {
                int mr = (m << 4) + gid;
                for (int tx = 0; tx < 5; tx++) {
                    uint32_t a0 = sX_q[tx][mr][tid4];
                    uint32_t a1 = sX_q[tx][mr + 8][tid4];
                    uint32_t a2 = sX_q[tx][mr][tid4 + 4];
                    uint32_t a3 = sX_q[tx][mr + 8][tid4 + 4];
                    uint32_t sa = (tid4 == 0) ? (uint32_t)sX_s[tx][mr]
                                : (tid4 == 1) ? (uint32_t)sX_s[tx][mr + 8] : 0u;
                    for (int tw = 0; tx + tw <= 4; tw++) {
                        uint32_t b0 = sW_q[warp_id][tw][gid][tid4];
                        uint32_t b1 = sW_q[warp_id][tw][gid][tid4 + 4];
                        uint32_t sb = (tid4 == 0) ? (uint32_t)sW_s[warp_id][tw][gid] : 0u;
                        km120_mma_e4m3_e4m3(acc[m][0], acc[m][1], acc[m][2], acc[m][3],
                                            a0, a1, a2, a3, b0, b1, sa, sb);
                    }
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // 3. Epilogue: write valid (token, row) outputs with optional beta_dst accumulation.
    int col_out0 = row_base + tid4 * 2;
    int col_out1 = col_out0 + 1;
    for (int m = 0; m < nm_tiles; m++) {
        int tr0 = t_base + (m << 4) + gid;
        int tr1 = tr0 + 8;
        if (tr0 < T) {
            if (col_out0 < n_out) {
                float *dst = &Y[(size_t)tr0 * (size_t)y_stride + (size_t)col_out0];
                *dst = (beta_dst != 0.0f) ? (beta_dst * (*dst) + acc[m][0]) : acc[m][0];
            }
            if (col_out1 < n_out) {
                float *dst = &Y[(size_t)tr0 * (size_t)y_stride + (size_t)col_out1];
                *dst = (beta_dst != 0.0f) ? (beta_dst * (*dst) + acc[m][1]) : acc[m][1];
            }
        }
        if (tr1 < T) {
            if (col_out0 < n_out) {
                float *dst = &Y[(size_t)tr1 * (size_t)y_stride + (size_t)col_out0];
                *dst = (beta_dst != 0.0f) ? (beta_dst * (*dst) + acc[m][2]) : acc[m][2];
            }
            if (col_out1 < n_out) {
                float *dst = &Y[(size_t)tr1 * (size_t)y_stride + (size_t)col_out1];
                *dst = (beta_dst != 0.0f) ? (beta_dst * (*dst) + acc[m][3]) : acc[m][3];
            }
        }
    }
}
