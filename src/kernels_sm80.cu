// Tensor-core kernels for compute capability 8.0 and newer (E1 of the
// performance campaign). The pipelined TC2 GEMM of kernels_tc2.cuh, built for
// the compute_80 target so each 16-deep step is one mma.sync.m16n8k16 instead
// of two m16n8k8 (the only shape the compute_75 PTX can name). Same operands,
// same fp32 sums in another hardware order: the TC2 tolerance class.
//
// Compiled to its own PTX (make ptx -> src/kernels_ptx80.h) and loaded only on
// a device that reports 8.0 or newer (cuda.c shared_load_module). kernels.cu
// keeps every kernel for every supported device, so this module accelerates
// and is never required: when it is absent, fails to load, or
// RUNNER_CUDA_SM80=0 is set, TC2 runs its compute_75 kernels.
#include <cuda_fp16.h>

#include "kernel_args.h"

typedef unsigned char  uchar;
typedef unsigned short ushort16;
typedef unsigned int   uint;
typedef unsigned long long ulong64;

// the codebook i-quants and the K-quants / legacy quants without a
// raw-register loader: their tables, decoders and stagers, shared with
// kernels.cu, then their direct-staging TC2 loaders
#include "kernels_iq4_table.cuh"
#include "kernels_iq_grids.cuh"
#include "iq_decode.h"
#include "kernels_iq_stage.cuh"
#include "kernels_kq_stage.cuh"

#define G2_MMA_K16 1
#include "kernels_tc2.cuh"
#include "kernels_tc2_iq.cuh"
#include "kernels_tc2_kq.cuh"
#include "kernels_i8.cuh"

#define G2_80(NAME, F)                                                              \
extern "C" __global__ void __launch_bounds__(256)                                   \
NAME(const uchar *wb, const __half *xh, float *y, mv_args a, const float *bias,     \
     const float *xsc) {                                                            \
    gemm2_body<F>(wb, xh, y, a, bias, xsc);                                         \
}
G2_80(k_gemm2_80_q4_K, G2Q4K)
G2_80(k_gemm2_80_q6_K, G2Q6K)
G2_80(k_gemm2_80_q8_0, G2Q80)
G2_80(k_gemm2_80_q4_0, G2Q40)
G2_80(k_gemm2_80_iq3_s, G2IQ3S)
G2_80(k_gemm2_80_iq3_xxs, G2IQ3XXS)
G2_80(k_gemm2_80_iq2_s, G2IQ2S)
G2_80(k_gemm2_80_iq2_xs, G2IQ2XS)
G2_80(k_gemm2_80_iq2_xxs, G2IQ2XXS)
G2_80(k_gemm2_80_iq1_s, G2IQ1S)
G2_80(k_gemm2_80_iq1_m, G2IQ1M)
G2_80(k_gemm2_80_iq4_xs, G2IQ4XS)
G2_80(k_gemm2_80_iq4_nl, G2IQ4NL)
G2_80(k_gemm2_80_q5_K, G2Q5K)
G2_80(k_gemm2_80_q3_K, G2Q3K)
G2_80(k_gemm2_80_q2_K, G2Q2K)
G2_80(k_gemm2_80_q4_1, G2Q41)
G2_80(k_gemm2_80_q5_0, G2Q50)
G2_80(k_gemm2_80_q5_1, G2Q51)
G2_80(k_gemm2_80_nvfp4, G2NV4)

// The 128-column tile: each weight dequantized once for 128 token columns
// instead of 64, the integer work that bounds the 64-column kernel halved per
// output. Byte-identical to the kernels above (gemm2_body). For GEMMs over
// more than 64 columns; it needs 73,728 bytes of dynamic shared memory, which
// every compute capability 8.0+ device grants (7.5 stops at 64 KB).
#define G2_80W(NAME, F)                                                             \
extern "C" __global__ void __launch_bounds__(256)                                   \
NAME(const uchar *wb, const __half *xh, float *y, mv_args a, const float *bias,     \
     const float *xsc) {                                                            \
    gemm2_body<F, G2_BN_W>(wb, xh, y, a, bias, xsc);                                \
}
G2_80W(k_gemm2_80w_q4_K, G2Q4K)
G2_80W(k_gemm2_80w_q6_K, G2Q6K)
G2_80W(k_gemm2_80w_q8_0, G2Q80)
G2_80W(k_gemm2_80w_q4_0, G2Q40)
G2_80W(k_gemm2_80w_iq3_s, G2IQ3S)
G2_80W(k_gemm2_80w_iq3_xxs, G2IQ3XXS)
G2_80W(k_gemm2_80w_iq2_s, G2IQ2S)
G2_80W(k_gemm2_80w_iq2_xs, G2IQ2XS)
G2_80W(k_gemm2_80w_iq2_xxs, G2IQ2XXS)
G2_80W(k_gemm2_80w_iq1_s, G2IQ1S)
G2_80W(k_gemm2_80w_iq1_m, G2IQ1M)
G2_80W(k_gemm2_80w_iq4_xs, G2IQ4XS)
G2_80W(k_gemm2_80w_iq4_nl, G2IQ4NL)
G2_80W(k_gemm2_80w_q5_K, G2Q5K)
G2_80W(k_gemm2_80w_q3_K, G2Q3K)
G2_80W(k_gemm2_80w_q2_K, G2Q2K)
G2_80W(k_gemm2_80w_q4_1, G2Q41)
G2_80W(k_gemm2_80w_q5_0, G2Q50)
G2_80W(k_gemm2_80w_q5_1, G2Q51)
G2_80W(k_gemm2_80w_nvfp4, G2NV4)

// the int8 tensor-core prefill (R3.14, kernels_i8.cuh)
GEMM_I8(k_gemm_i8_q4_K, I8Q4K)
GEMM_I8(k_gemm_i8_q6_K, I8Q6K)
GEMM_I8(k_gemm_i8_q8_0, I8Q80)

// ---- moe-limb's prefill (R3.81; the route is described in kernels.cu at
// k_moe_limb_quant): the int8 MMA here gives the exact integer block sums the
// decode's dp4a gives, and the same f32 tail.
//
// One expert's slice (wb + w_off) over cnt limb columns (column c of lq/lsc;
// output y + c*ys). A block is 8 warps over R row tiles of 16 and NT column
// tiles of 8; a thread holds rows gid, gid + 8 and columns 2*tig, 2*tig + 1 of
// each. Warp w computes the decode's leaves (lanes) w, w+8, w+16, w+24: leaf
// l is fma(t, c, .) over blocks l, l + 32, ..., the block's limb fragments
// kept across the R row tiles. Those four leaves are the decode tree's subtree
// under root w (level 16 adds w+16 to w and w+24 to w+8, level 8 adds w+8 to
// w), folded in registers in that order; the tree's levels 4, 2, 1 then run
// over the 8 roots in shared memory. Every leaf and every add is the decode's,
// so a column's bits do not depend on R, NT or the other columns.
// Flagged columns are written afterwards by k_moe_limb_fix_q4_0.
static __device__ __forceinline__ void mma_s8_16832(int c[4], const unsigned a[4], const unsigned b[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int R, int NT>
static __device__ __forceinline__ void limb_tile_body(const uchar *wb, ulong64 w_off, int n_in, int n_out, int cnt, int ys,
                                            float *y, const signed char *lq, const float *lsc,
                                            float (*P)[R * 16][8 * NT]) {
    unsigned w = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    int nb = n_in / 32;
    unsigned rbase = blockIdx.x * R * 16, cb = blockIdx.y * 8 * NT;
    bool bl[NT], cl0[NT], cl1[NT];
    const int *bq[NT];
    const float *sc0[NT], *sc1[NT];
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        unsigned bc = cb + n * 8 + gid; bl[n] = bc < (unsigned)cnt;
        bq[n] = (const int *)(lq + (ulong64)(bl[n] ? bc : 0) * n_in * 3);
        unsigned c0 = cb + n * 8 + tig * 2, c1 = c0 + 1; cl0[n] = c0 < (unsigned)cnt; cl1[n] = c1 < (unsigned)cnt;
        sc0[n] = lsc + (ulong64)(cl0[n] ? c0 : 0) * nb; sc1[n] = lsc + (ulong64)(cl1[n] ? c1 : 0) * nb;
    }
    float lv[4][R][NT][4];     // the four leaves' values, in the order w, w+8, w+16, w+24
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int leaf = w + 8 * j;
        #pragma unroll
        for (int r = 0; r < R; r++)
            #pragma unroll
            for (int n = 0; n < NT; n++) lv[j][r][n][0] = lv[j][r][n][1] = lv[j][r][n][2] = lv[j][r][n][3] = 0.f;
        for (int b = leaf; b < nb; b += 32) {
            unsigned B[NT][3][2];
            float s0[NT], s1[NT];
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                #pragma unroll
                for (int l = 0; l < 3; l++) {
                    B[n][l][0] = bl[n] ? (unsigned)bq[n][(ulong64)b * 24 + l * 8 + tig] : 0u;
                    B[n][l][1] = bl[n] ? (unsigned)bq[n][(ulong64)b * 24 + l * 8 + 4 + tig] : 0u;
                }
                s0[n] = cl0[n] ? sc0[n][b] : 0.f; s1[n] = cl1[n] ? sc1[n][b] : 0.f;
            }
            #pragma unroll
            for (int r = 0; r < R; r++) {
                unsigned r0 = rbase + r * 16 + gid, r1 = r0 + 8;
                bool l0 = r0 < (unsigned)n_out, l1 = r1 < (unsigned)n_out;
                const uchar *p0 = wb + w_off + ((ulong64)(l0 ? r0 : 0) * nb + b) * 18;
                const uchar *p1 = wb + w_off + ((ulong64)(l1 ? r1 : 0) * nb + b) * 18;
                float d0 = __half2float(*(const __half *)p0), d1 = __half2float(*(const __half *)p1);
                const ushort16 *h0 = (const ushort16 *)(p0 + 2 + tig * 4), *h1 = (const ushort16 *)(p1 + 2 + tig * 4);
                unsigned u0 = (unsigned)h0[0] | ((unsigned)h0[1] << 16), u1 = (unsigned)h1[0] | ((unsigned)h1[1] << 16);
                unsigned A[4] = { __vsub4(u0 & 0x0F0F0F0Fu, 0x08080808u), __vsub4(u1 & 0x0F0F0F0Fu, 0x08080808u),
                                  __vsub4((u0 >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((u1 >> 4) & 0x0F0F0F0Fu, 0x08080808u) };
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    int S[3][4];
                    #pragma unroll
                    for (int l = 0; l < 3; l++) { S[l][0] = S[l][1] = S[l][2] = S[l][3] = 0; mma_s8_16832(S[l], A, B[n][l]); }
                    float cc[4] = { __fmul_rn(d0, s0[n]), __fmul_rn(d0, s1[n]), __fmul_rn(d1, s0[n]), __fmul_rn(d1, s1[n]) };
                    #pragma unroll
                    for (int o = 0; o < 4; o++) {
                        // exact in int32: |s0*65536 + s1*256 + s2| <= 2,139,127,808 < 2^31
                        int tot = S[0][o] * 65536 + S[1][o] * 256 + S[2][o];
                        lv[j][r][n][o] = __fmaf_rn(__int2float_rn(tot), cc[o], lv[j][r][n][o]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            float root[4];
            #pragma unroll
            for (int o = 0; o < 4; o++) {
                float qa = lv[0][r][n][o] + lv[2][r][n][o];      // level 16: w += w+16
                float qb = lv[1][r][n][o] + lv[3][r][n][o];      // level 16: w+8 += w+24
                root[o] = qa + qb;                               // level 8: w += w+8
            }
            P[w][r * 16 + gid][n * 8 + tig * 2] = root[0]; P[w][r * 16 + gid][n * 8 + tig * 2 + 1] = root[1];
            P[w][r * 16 + gid + 8][n * 8 + tig * 2] = root[2]; P[w][r * 16 + gid + 8][n * 8 + tig * 2 + 1] = root[3];
        }
    __syncthreads();
    for (int o = threadIdx.x; o < R * 16 * 8 * NT; o += blockDim.x) {
        int rr = o / (8 * NT), c = o % (8 * NT);
        float s[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) s[k] = P[k][rr][c];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            #pragma unroll
            for (int k = 0; k < off; k++) s[k] = s[k] + s[k + off];
        }
        unsigned row = rbase + rr, col = cb + c;
        if (row < (unsigned)n_out && col < (unsigned)cnt) y[(ulong64)col * ys + row] = s[0];
    }
}
// The roots' shared array is the kernel's own: declared in a static template
// body, nvcc names it with a hash of the checkout (_INTERNAL_<hash>_), and the
// embedded PTX would differ between two checkouts of the same source.
#define LIMB_TILE(NAME, R, NT)                                                                     \
extern "C" __global__ void __launch_bounds__(256) NAME(const uchar *wb, ulong64 w_off, int n_in,  \
        int n_out, int cnt, int ys, float *y, const signed char *lq, const float *lsc) {         \
    __shared__ float P[8][R * 16][8 * NT];                                                       \
    limb_tile_body<R, NT>(wb, w_off, n_in, n_out, cnt, ys, y, lq, lsc, P);                       \
}
LIMB_TILE(k_moe_limb_tile_q4_0, 1, 1)
LIMB_TILE(k_moe_limb_tile2_q4_0, 2, 2)

// ---- Native BF16 Tensor Core GEMM (m16n8k16.row.col.f32.bf16.bf16.f32) and
// device-bounded segmented MoE Tensor Core GEMMs (BM = 128, BN = 16, BK = 64).
// Shared arrays are declared inside each extern "C" kernel so nvcc never emits
// checkout-dependent _INTERNAL_<hash>_ names.

static __device__ __forceinline__ void g2_mma16_bf16(float *c, unsigned a0, unsigned a1,
                                                     unsigned a2, unsigned a3,
                                                     unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ ushort16 f32_to_bf16_rne(float v) {
    uint u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort16)((u >> 16) | 0x0040u);
    return (ushort16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ uint bf16_pack2(float lo, float hi) {
    return (uint)f32_to_bf16_rne(lo) | ((uint)f32_to_bf16_rne(hi) << 16);
}

// Dense BF16 Tensor Core GEMM (BM = 64, BN = 64, BK = 64, 128 threads = 4 warps):
// stages BF16 weights directly and converts float32 activations to BF16 in registers,
// requiring no pre-staging launch or extra workspace.
extern "C" __global__ void __launch_bounds__(128)
k_ink2_gemm_80_bf16(const uchar *wb, ulong64 w_off, const float *x, float *y,
                    int n_in, int n_out, int batch, int xs, int ys) {
    __shared__ __align__(16) ushort16 sA[2 * 64 * G2_LD];
    __shared__ __align__(16) ushort16 sB[2 * 64 * G2_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;   // 2x2 warps of 32x32
    const int row0 = blockIdx.x * 64, col0 = blockIdx.y * 64;
    const int nst = n_in / G2_BK;
    const ulong64 rb = (ulong64)n_in * 2;
    const int wr = row0 + (tid >> 1), wh = tid & 1;   // 2 threads per row (32 bf16 = 4 uint4 each)
    const bool wvalid = wr < n_out;
    const uchar *wrow = wb + w_off + (ulong64)(wvalid ? wr : 0) * rb;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;

    auto stage = [&](int s, int buf) {
        const int ks = s * G2_BK;
        ushort16 *dA = sA + buf * 64 * G2_LD + (tid >> 1) * G2_LD + wh * 32;
        if (wvalid) {
            const uint4 *pw = (const uint4 *)(wrow + (ulong64)ks * 2 + wh * 64);
            uint4 v0 = pw[0], v1 = pw[1], v2 = pw[2], v3 = pw[3];
            *(uint4 *)(dA + 0)  = v0; *(uint4 *)(dA + 8)  = v1;
            *(uint4 *)(dA + 16) = v2; *(uint4 *)(dA + 24) = v3;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; j++) *(uint4 *)(dA + j * 8) = make_uint4(0u, 0u, 0u, 0u);
        }
        // 64 cols x 64 K = 4096 floats -> 32 floats (4 uint4 of bf16) per thread across 128 threads
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = tid + j * 128;   // 0..511: col = idx >> 3 (0..63), part = idx & 7 (0..7 -> 8 elems)
            int col = idx >> 3, part = idx & 7, c = col0 + col;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (c < batch) {
                const float *xp = x + (ulong64)c * xs + ks + part * 8;
                out.x = bf16_pack2(xp[0], xp[1]);
                out.y = bf16_pack2(xp[2], xp[3]);
                out.z = bf16_pack2(xp[4], xp[5]);
                out.w = bf16_pack2(xp[6], xp[7]);
            }
            *(uint4 *)(sB + buf * 64 * G2_LD + col * G2_LD + part * 8) = out;
        }
    };

    stage(0, 0);
    __syncthreads();
    for (int s = 0; s < nst; s++) {
        const int cur = s & 1;
        if (s + 1 < nst) stage(s + 1, cur ^ 1);
        const __half *A = (const __half *)(sA + cur * 64 * G2_LD);
        const __half *B = (const __half *)(sB + cur * 64 * G2_LD);
        #pragma unroll
        for (int kk = 0; kk < G2_BK; kk += 16) {
            unsigned af[2][4], bf[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
                g2_ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                           A + (wm * 32 + mt * 16 + (lane & 15)) * G2_LD + kk + (lane >> 4) * 8);
            #pragma unroll
            for (int np = 0; np < 2; np++)
                g2_ldsm_x4(bf[np][0], bf[np][1], bf[np][2], bf[np][3],
                           B + (wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * G2_LD
                             + kk + ((lane >> 3) & 1) * 8);
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    const unsigned *b = bf[nt >> 1] + (nt & 1) * 2;
                    g2_mma16_bf16(acc[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], b[0], b[1]);
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < 4; nt++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = row0 + wm * 32 + mt * 16 + (lane >> 2) + (e >> 1) * 8;
                int c = col0 + wn * 32 + nt * 8 + (lane & 3) * 2 + (e & 1);
                if (r < n_out && c < batch) y[(ulong64)c * ys + r] = acc[mt][nt][e];
            }
}

// Device-bounded grouped MoE Tensor Core GEMM (BM = 128, BN = 16, BK = 64, 128 threads = 4 warps):
// reads tile {c0, cnt <= 16, expert} from tiles[3*(k0 + blockIdx.y)], exits immediately when
// k0 + blockIdx.y >= *knd (zero host DtoH sync), gathers activation column d_idx[c0 + col] when
// d_idx != NULL (eliminating k_moe_gather and staging only T unique token columns), and applies
// per-expert factor esc[expert] in float32.
#define G2_MOE_BN 16
template <class F>
static __device__ __forceinline__ void gemm2_moe_body(
    const uchar *wb, ulong64 w_off, int n_in, int n_out, const __half *xh, float *y,
    const int *tiles, ulong64 w_es, int ycs, int k0, const float *esc, const float *xsc,
    const int *d_idx, const int *knd, __half *sA, __half *sB) {
    const int ti = k0 + (int)blockIdx.y;
    if (knd && ti >= knd[0]) return;
    const int *tl = tiles + 3 * ti;
    const int c0 = tl[0], cnt = tl[1], ex = tl[2];
    if (cnt <= 0) return;
    const float scale = esc ? esc[ex] : 1.0f;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = (int)blockIdx.x * G2_BM;
    const int nst = n_in / G2_BK;
    const ulong64 rb = F::row_bytes(n_in);
    const int wr = row0 + tid;
    const bool wvalid = wr < n_out;
    const uchar *wrow = wb + w_off + (ulong64)ex * w_es + (ulong64)(wvalid ? wr : 0) * rb;
    const int bcol = tid >> 3, bpart = tid & 7;   // 16 cols x 8 uint4 parts = 128 threads
    const int bcin = bcol < cnt ? (d_idx ? d_idx[c0 + bcol] : (c0 + bcol)) : -1;

    typename F::raw rw;
    uint4 xr;

    auto load = [&](int s) {
        const int ks = s * G2_BK;
        if (wvalid) F::load(rw, wrow, ks, n_in);
        xr = bcin >= 0 ? *(const uint4 *)(xh + (ulong64)bcin * n_in + ks + bpart * 8)
                       : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store = [&](int s, int buf) {
        const int ks = s * G2_BK;
        __half *d = sA + buf * G2_BM * G2_LD + tid * G2_LD;
        if (wvalid) F::store(d, rw, ks);
        else {
            #pragma unroll
            for (int j = 0; j < 8; j++) *(uint4 *)(d + j * 8) = make_uint4(0u, 0u, 0u, 0u);
        }
        *(uint4 *)(sB + buf * G2_MOE_BN * G2_LD + bcol * G2_LD + bpart * 8) = xr;
    };

    float acc[2][2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;

    load(0);
    store(0, 0);
    __syncthreads();
    for (int s = 0; s < nst; s++) {
        const int cur = s & 1;
        if (s + 1 < nst) load(s + 1);
        if (F::kDirect && s + 1 < nst) store(s + 1, cur ^ 1);
        const __half *A = sA + cur * G2_BM * G2_LD;
        const __half *B = sB + cur * G2_MOE_BN * G2_LD;
        #pragma unroll
        for (int kk = 0; kk < G2_BK; kk += 16) {
            unsigned af[2][4], bf[4];
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
                g2_ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                           A + (warp * 32 + mt * 16 + (lane & 15)) * G2_LD + kk + (lane >> 4) * 8);
            g2_ldsm_x4(bf[0], bf[1], bf[2], bf[3],
                       B + ((lane & 7) + ((lane >> 4) << 3)) * G2_LD + kk + ((lane >> 3) & 1) * 8);
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                g2_mma16(acc[mt][0], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[0], bf[1]);
                g2_mma16(acc[mt][1], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[2], bf[3]);
            }
        }
        if (!F::kDirect && s + 1 < nst) store(s + 1, cur ^ 1);
        __syncthreads();
    }
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < 2; nt++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = row0 + warp * 32 + mt * 16 + (lane >> 2) + (e >> 1) * 8;
                int c = nt * 8 + (lane & 3) * 2 + (e & 1);
                if (r < n_out && c < cnt) {
                    int cin = d_idx ? d_idx[c0 + c] : (c0 + c);
                    float v = acc[mt][nt][e] * (xsc[cin] * (1.0f / 16384.0f)) * scale;
                    y[(ulong64)(c0 + c) * ycs + r] = v;
                }
            }
}

#define G2_MOE_80(NAME, F)                                                                              \
extern "C" __global__ void __launch_bounds__(128)                                                       \
NAME(const uchar *wb, ulong64 w_off, int n_in, int n_out, const __half *xh, float *y,                   \
     const int *tiles, ulong64 w_es, int ycs, int k0, const float *esc, const float *xsc,               \
     const int *d_idx, const int *knd) {                                                                \
    __shared__ __align__(16) __half sA[2 * G2_BM * G2_LD];                                              \
    __shared__ __align__(16) __half sB[2 * G2_MOE_BN * G2_LD];                                          \
    gemm2_moe_body<F>(wb, w_off, n_in, n_out, xh, y, tiles, w_es, ycs, k0, esc, xsc, d_idx, knd, sA, sB); \
}

G2_MOE_80(k_gemm2_moe_80_nvfp4, G2NV4)
G2_MOE_80(k_gemm2_moe_80_iq3_xxs, G2IQ3XXS)
G2_MOE_80(k_gemm2_moe_80_iq4_nl, G2IQ4NL)
G2_MOE_80(k_gemm2_moe_80_iq3_s, G2IQ3S)
G2_MOE_80(k_gemm2_moe_80_iq4_xs, G2IQ4XS)
G2_MOE_80(k_gemm2_moe_80_q8_0, G2Q80)
G2_MOE_80(k_gemm2_moe_80_q4_K, G2Q4K)
G2_MOE_80(k_gemm2_moe_80_q2_K, G2Q2K)
G2_MOE_80(k_gemm2_moe_80_q5_K, G2Q5K)
G2_MOE_80(k_gemm2_moe_80_q6_K, G2Q6K)
G2_MOE_80(k_gemm2_moe_80_q4_0, G2Q40)
G2_MOE_80(k_gemm2_moe_80_q3_K, G2Q3K)
G2_MOE_80(k_gemm2_moe_80_iq2_s, G2IQ2S)

// ---- Coalesced INT8 Tensor Core Grouped MoE (BM = 128, BN = 32, BK = 64, 256 threads = 8 warps) ----
// Cooperative 256-thread row weight staging eliminates strided L1/L2 misses, unpacks integer quants
// directly to 128-bit uint4 int8 tiles with zero float/fp16 conversion, and multiplies 32 token
// columns per expert weight read via m16n8k32.s8 / m16n8k16.s8.

static __device__ __forceinline__ uint sm80_e2m1_lut4(uint v) {
    uint m = v & 0x07070707u;
    uint s4 = __byte_perm(m | (m >> 4), 0u, 0x4420u);
    uint lo4 = __byte_perm(0x03020100u, 0x0c080604u, s4);
    uint hi4 = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, s4);
    uint hmask = ((v & 0x08080808u) >> 3) * 0xFFu;
    return (lo4 & ~hmask) | (hi4 & hmask);
}

static __device__ __forceinline__ uint sm80_iq4_lut4(uint v) {
    uint m = v & 0x07070707u;
    uint s4 = __byte_perm(m | (m >> 4), 0u, 0x4420u);
    uint lo4 = __byte_perm(0xbfad9881u, 0xf6eaddcfu, s4);
    uint hi4 = __byte_perm(0x26190d01u, 0x71594535u, s4);
    uint hmask = ((v & 0x08080808u) >> 3) * 0xFFu;
    return (lo4 & ~hmask) | (hi4 & hmask);
}

static __device__ __forceinline__ uint sm80_neg4(uint grid, uint s4) {
    uint b = (s4 & 1u) | ((s4 & 2u) << 7) | ((s4 & 4u) << 14) | ((s4 & 8u) << 21);
    uint mask = b * 0xFFu;
    return __vsub4(grid ^ mask, mask);
}

struct I8MOE_NV4 {
    struct super { uint sc_u, q0[4], q1[4]; };
    enum { G = 16, kGrid = 0, kSuper = 4 };
    static __device__ __forceinline__ void load_super(super &p, const uchar *ebase, ulong64 rb,
                                                      int row0, int n_out, int sb, int nseg, int tid) {
        const int u = tid & 3, r0 = tid >> 2;
        const bool v0 = (row0 + r0) < n_out;
        const uint *w0 = (const uint *)(ebase + (ulong64)(v0 ? (row0 + r0) : 0) * rb + (ulong64)sb * 36);
        p.sc_u = (v0 && u < nseg) ? w0[u * 9 + 0] : 0u;
        #pragma unroll
        for (int sg = 0; sg < 4; sg++) {
            if (v0 && sg < nseg) {
                p.q0[sg] = w0[sg * 9 + 1 + 2 * u];
                p.q1[sg] = w0[sg * 9 + 2 + 2 * u];
            } else {
                p.q0[sg] = 0u;
                p.q1[sg] = 0u;
            }
        }
    }
    static __device__ __forceinline__ void unpack_seg(signed char *sA, float *sWs, const super &p,
                                                      int row0, int n_out, int sb, int sg, int tid, const uint *) {
        (void)sb;
        const int lane = tid & 31, u = tid & 3, r0 = tid >> 2;
        const bool v0 = (row0 + r0) < n_out;
        const uint sc = __shfl_sync(0xffffffffu, p.sc_u, (lane & ~3) + sg);
        const uint a0 = (sg == 0 ? p.q0[0] : (sg == 1 ? p.q0[1] : (sg == 2 ? p.q0[2] : p.q0[3])));
        const uint a1 = (sg == 0 ? p.q1[0] : (sg == 1 ? p.q1[1] : (sg == 2 ? p.q1[2] : p.q1[3])));
        sWs[r0 * I8_NS + u] = v0 ? kq_ue4m3((sc >> (8 * u)) & 0xFFu) * 0.5f : 0.0f;
        *(uint4 *)(sA + r0 * I8_LD + 16 * u) = v0
            ? make_uint4(sm80_e2m1_lut4(a0 & 0x0F0F0F0Fu), sm80_e2m1_lut4(a1 & 0x0F0F0F0Fu),
                         sm80_e2m1_lut4((a0 >> 4) & 0x0F0F0F0Fu), sm80_e2m1_lut4((a1 >> 4) & 0x0F0F0F0Fu))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 64) * 36; }
};

struct I8MOE_IQ3XXS {
    struct super { uint hd, aux0, aux1, qw[4]; };
    enum { G = 32, kGrid = 1, kSuper = 4 };
    static __device__ __forceinline__ void load_super(super &p, const uchar *ebase, ulong64 rb,
                                                      int row0, int n_out, int sb, int nseg, int tid) {
        const int u = tid & 3, r0 = tid >> 2;
        const bool v0 = (row0 + r0) < n_out;
        const uchar *bp = ebase + (ulong64)(v0 ? (row0 + r0) : 0) * rb + (ulong64)(sb >> 2) * 98;
        p.hd = (u == 0 && v0) ? (uint)(*(const unsigned short *)bp) : 0u;
        p.aux0 = 0u; p.aux1 = 0u;
        if (v0 && u < nseg) {
            const unsigned short *a16 = (const unsigned short *)(bp + 66 + 8 * u);
            p.aux0 = (uint)a16[0] | ((uint)a16[1] << 16);
            p.aux1 = (uint)a16[2] | ((uint)a16[3] << 16);
        }
        #pragma unroll
        for (int sg = 0; sg < 4; sg++) {
            if (v0 && sg < nseg) {
                const unsigned short *q16 = (const unsigned short *)(bp + 2 + 16 * sg + 4 * u);
                p.qw[sg] = (uint)q16[0] | ((uint)q16[1] << 16);
            } else {
                p.qw[sg] = 0u;
            }
        }
    }
    static __device__ __forceinline__ void unpack_seg(signed char *sA, float *sWs, const super &p,
                                                      int row0, int n_out, int sb, int sg, int tid, const uint *s_grid) {
        (void)sb;
        const int lane = tid & 31, u = tid & 3, h = u >> 1, lp = u & 1, r0 = tid >> 2;
        const bool v0 = (row0 + r0) < n_out;
        const uint hd = __shfl_sync(0xffffffffu, p.hd, lane & ~3);
        const uint a0 = __shfl_sync(0xffffffffu, p.aux0, (lane & ~3) + sg);
        const uint a1 = __shfl_sync(0xffffffffu, p.aux1, (lane & ~3) + sg);
        const uint aux = h ? a1 : a0;
        const uint qw = (sg == 0 ? p.qw[0] : (sg == 1 ? p.qw[1] : (sg == 2 ? p.qw[2] : p.qw[3])));
        if (v0) {
            const int sh0 = 14 * lp, sh1 = sh0 + 7;
            unsigned short hds = (unsigned short)hd;
            sWs[r0 * I8_NS + u] = __half2float(*(const __half *)&hds) * (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint qp0 = qw & 0xFFFFu, qp1 = qw >> 16;
            const uint sg0 = iq_signs7((aux >> sh0) & 127u), sg1 = iq_signs7((aux >> sh1) & 127u);
            *(uint4 *)(sA + r0 * I8_LD + 16 * u) = make_uint4(
                sm80_neg4(s_grid[qp0 & 0xFFu], sg0 & 0xFu), sm80_neg4(s_grid[qp0 >> 8], (sg0 >> 4) & 0xFu),
                sm80_neg4(s_grid[qp1 & 0xFFu], sg1 & 0xFu), sm80_neg4(s_grid[qp1 >> 8], (sg1 >> 4) & 0xFu));
        } else {
            sWs[r0 * I8_NS + u] = 0.0f;
            *(uint4 *)(sA + r0 * I8_LD + 16 * u) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 256) * 98; }
};

struct I8MOE_IQ4NL {
    struct super { uint hdp, q0[4], q1[4]; };
    enum { G = 32, kGrid = 0, kSuper = 4 };
    static __device__ __forceinline__ void load_super(super &p, const uchar *ebase, ulong64 rb,
                                                      int row0, int n_out, int sb, int nseg, int tid) {
        const int u = tid & 3, blk = u >> 1, half = u & 1, r0 = tid >> 2;
        const bool v0 = (row0 + r0) < n_out;
        const unsigned short *bb = (const unsigned short *)(ebase + (ulong64)(v0 ? (row0 + r0) : 0) * rb + (ulong64)sb * 36);
        p.hdp = (v0 && u < nseg) ? ((uint)bb[u * 18 + 0] | ((uint)bb[u * 18 + 9] << 16)) : 0u;
        #pragma unroll
        for (int sg = 0; sg < 4; sg++) {
            if (v0 && sg < nseg) {
                const unsigned short *bs = bb + sg * 18 + blk * 9;
                p.q0[sg] = (uint)bs[1 + half * 4] | ((uint)bs[2 + half * 4] << 16);
                p.q1[sg] = (uint)bs[3 + half * 4] | ((uint)bs[4 + half * 4] << 16);
            } else {
                p.q0[sg] = 0u;
                p.q1[sg] = 0u;
            }
        }
    }
    static __device__ __forceinline__ void unpack_seg(signed char *sA, float *sWs, const super &p,
                                                      int row0, int n_out, int sb, int sg, int tid, const uint *) {
        (void)sb;
        const int lane = tid & 31, u = tid & 3, blk = u >> 1, half = u & 1, r0 = tid >> 2;
        const bool v0 = (row0 + r0) < n_out;
        const uint hdp = __shfl_sync(0xffffffffu, p.hdp, (lane & ~3) + sg);
        const unsigned short hds = (unsigned short)(blk ? (hdp >> 16) : (hdp & 0xFFFFu));
        const uint a0 = (sg == 0 ? p.q0[0] : (sg == 1 ? p.q0[1] : (sg == 2 ? p.q0[2] : p.q0[3])));
        const uint a1 = (sg == 0 ? p.q1[0] : (sg == 1 ? p.q1[1] : (sg == 2 ? p.q1[2] : p.q1[3])));
        sWs[r0 * I8_NS + u] = v0 ? __half2float(*(const __half *)&hds) : 0.0f;
        *(uint2 *)(sA + r0 * I8_LD + blk * 32 + half * 8) = v0
            ? make_uint2(sm80_iq4_lut4(a0 & 0x0F0F0F0Fu), sm80_iq4_lut4(a1 & 0x0F0F0F0Fu))
            : make_uint2(0u, 0u);
        *(uint2 *)(sA + r0 * I8_LD + blk * 32 + 16 + half * 8) = v0
            ? make_uint2(sm80_iq4_lut4((a0 >> 4) & 0x0F0F0F0Fu), sm80_iq4_lut4((a1 >> 4) & 0x0F0F0F0Fu))
            : make_uint2(0u, 0u);
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 32) * 18; }
};

struct I8MOE_IQ4XS {
    typedef G2IQ4XS::raw super;
    enum { G = 32, kGrid = 0, kSuper = 1 };
    static __device__ __forceinline__ void load_super(super &r, const uchar *ebase, ulong64 rb,
                                                      int row0, int n_out, int sb, int, int tid) {
        if (tid < I8_BM && row0 + tid < n_out) G2IQ4XS::load(r, ebase + (ulong64)(row0 + tid) * rb, sb * I8_BK, 0);
    }
    static __device__ __forceinline__ void unpack_seg(signed char *sA, float *sWs, const super &r,
                                                      int row0, int n_out, int sb, int, int tid, const uint *) {
        if (tid >= I8_BM) return;
        signed char *dst = sA + tid * I8_LD;
        float *ws = sWs + tid * I8_NS;
        if (row0 + tid >= n_out) {
            #pragma unroll
            for (int j = 0; j < 4; j++) *(uint4 *)(dst + j * 16) = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int j = 0; j < I8_NS; j++) ws[j] = 0.0f;
            return;
        }
        const int seg = sb & 3;
        unsigned short hd = (unsigned short)(r.hdr.x & 0xFFFFu);
        float d = __half2float(*(const __half *)&hd);
        uint sh = r.hdr.x >> 16, slw = r.hdr.y;
        uint qw[8] = { r.q0.x, r.q0.y, r.q1.x, r.q1.y, r.q2.x, r.q2.y, r.q3.x, r.q3.y };
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int ib = 2 * seg + h;
            int ls = (int)(((slw >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);
            ws[2 * h] = dl;
            ws[2 * h + 1] = dl;
            uint lo0 = sm80_iq4_lut4(qw[h * 4 + 0] & 0x0F0F0F0Fu), lo1 = sm80_iq4_lut4(qw[h * 4 + 1] & 0x0F0F0F0Fu);
            uint lo2 = sm80_iq4_lut4(qw[h * 4 + 2] & 0x0F0F0F0Fu), lo3 = sm80_iq4_lut4(qw[h * 4 + 3] & 0x0F0F0F0Fu);
            uint hi0 = sm80_iq4_lut4((qw[h * 4 + 0] >> 4) & 0x0F0F0F0Fu), hi1 = sm80_iq4_lut4((qw[h * 4 + 1] >> 4) & 0x0F0F0F0Fu);
            uint hi2 = sm80_iq4_lut4((qw[h * 4 + 2] >> 4) & 0x0F0F0F0Fu), hi3 = sm80_iq4_lut4((qw[h * 4 + 3] >> 4) & 0x0F0F0F0Fu);
            *(uint4 *)(dst + h * 32)      = make_uint4(lo0, lo1, lo2, lo3);
            *(uint4 *)(dst + h * 32 + 16) = make_uint4(hi0, hi1, hi2, hi3);
        }
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 256) * 136; }
};

struct I8MOE_Q80 {
    struct super { uint hd; uint4 q; };
    enum { G = 32, kGrid = 0, kSuper = 1 };
    static __device__ __forceinline__ void load_super(super &p, const uchar *ebase, ulong64 rb,
                                                      int row0, int n_out, int sb, int, int tid) {
        const int u = tid & 3, blk = u >> 1, half = u & 1, r0 = tid >> 2;
        const bool v0 = (row0 + r0) < n_out;
        const uchar *bp0 = ebase + (ulong64)(v0 ? (row0 + r0) : 0) * rb + (ulong64)sb * 68 + blk * 34;
        p.hd = (half == 0 && v0) ? (uint)(*(const unsigned short *)bp0) : 0u;
        p.q = make_uint4(0u, 0u, 0u, 0u);
        if (v0) {
            const unsigned short *q16 = (const unsigned short *)(bp0 + 2 + half * 16);
            p.q = make_uint4((uint)q16[0] | ((uint)q16[1] << 16), (uint)q16[2] | ((uint)q16[3] << 16),
                             (uint)q16[4] | ((uint)q16[5] << 16), (uint)q16[6] | ((uint)q16[7] << 16));
        }
    }
    static __device__ __forceinline__ void unpack_seg(signed char *sA, float *sWs, const super &p,
                                                      int row0, int n_out, int, int, int tid, const uint *) {
        const int lane = tid & 31, u = tid & 3, r0 = tid >> 2;
        const bool v0 = (row0 + r0) < n_out;
        const unsigned short hds = (unsigned short)__shfl_sync(0xffffffffu, p.hd, lane & ~1);
        sWs[r0 * I8_NS + u] = v0 ? __half2float(*(const __half *)&hds) : 0.0f;
        *(uint4 *)(sA + r0 * I8_LD + 16 * u) = p.q;
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return I8Q80::row_bytes(n_in); }
};

#define I8_MOE_BN 64
template <class F>
static __device__ __forceinline__ void gemm_i8_moe_body(
    const uchar *wb, ulong64 w_off, int n_in, int n_out, const signed char *xq, float *y,
    const int *tiles, ulong64 w_es, int ycs, int k0, const float *esc, const float *xd,
    const int *d_idx, const int *knd, signed char *sA, signed char *sB,
    float *sWs, float *sXd, uint *s_grid) {
    enum { NT = 4 };
    const int ti = k0 + (int)blockIdx.y;
    if (knd && ti >= knd[0]) return;
    const int *tl = tiles + 3 * ti;
    const int c0 = tl[0], cnt = tl[1], ex = tl[2];
    if (cnt <= 0) return;
    const float escale = esc ? esc[ex] : 1.0f;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (F::kGrid) {
        if (tid < 256) s_grid[tid] = kiq3xxs_grid[tid];
        __syncthreads();
    }
    const int wm_ = warp & 7, wn = warp >> 3;   // 8 x 2 warps of 16 M x 32 N (512 threads, only 16 acc regs/thread!)
    const bool warp_col_live = (wn == 0) || (cnt > 32);
    const int row0 = (int)blockIdx.x * I8_BM;
    const int nst = n_in / I8_BK, nbk = n_in / 32;
    const ulong64 rb = F::row_bytes(n_in);
    const uchar *ebase = wb + w_off + (ulong64)ex * w_es;

    const int bcol = tid >> 2, bpart = tid & 3;
    const int bcin = (tid < 256 && bcol < cnt) ? (d_idx ? d_idx[c0 + bcol] : (c0 + bcol)) : -1;
    const int dc = tid - 256;
    const int dcin = (dc >= 0 && dc < I8_MOE_BN && dc < cnt) ? (d_idx ? d_idx[c0 + dc] : (c0 + dc)) : -1;

    float acc[NT][4];
    #pragma unroll
    for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[j][e] = 0.0f;

    typename F::super sup;
    if (nst > 0) F::load_super(sup, ebase, rb, row0, n_out, 0, nst < F::kSuper ? nst : F::kSuper, tid);

    for (int sb = 0; sb < nst; sb += F::kSuper) {
        const int nseg = (nst - sb < F::kSuper) ? (nst - sb) : F::kSuper;
        const int nsb = sb + F::kSuper;
        const int nnseg = (nst - nsb < F::kSuper) ? (nst - nsb) : F::kSuper;
        typename F::super n_sup;
        if (nsb < nst) F::load_super(n_sup, ebase, rb, row0, n_out, nsb, nnseg, tid);
        #pragma unroll 1
        for (int sg = 0; sg < nseg; sg++) {
            const int ks = (sb + sg) * I8_BK;
            uint4 xrv = make_uint4(0u, 0u, 0u, 0u);
            if (tid < 256 && bcin >= 0) xrv = *(const uint4 *)(xq + (ulong64)bcin * n_in + ks + bpart * 16);
            float xd0 = 0.0f, xd1 = 0.0f;
            if (dc >= 0 && dc < I8_MOE_BN && dcin >= 0) {
                xd0 = xd[(ulong64)dcin * nbk + (ks >> 5) + 0];
                xd1 = xd[(ulong64)dcin * nbk + (ks >> 5) + 1];
            }
            F::unpack_seg(sA, sWs, sup, row0, n_out, sb, sg, tid, s_grid);
            if (tid < 256) *(uint4 *)(sB + bcol * I8_LD + bpart * 16) = xrv;
            if (dc >= 0 && dc < I8_MOE_BN) { sXd[dc * 2 + 0] = xd0; sXd[dc * 2 + 1] = xd1; }
            __syncthreads();
            if (warp_col_live) {
                const int r0 = wm_ * 16 + (lane >> 2), r1 = r0 + 8;
                #pragma unroll
                for (int kb = 0; kb < 2; kb++) {
                    unsigned af[4], bf[NT / 2][4];
                    i8_ldsm_x4(af[0], af[1], af[2], af[3],
                               sA + (wm_ * 16 + (lane & 15)) * I8_LD + kb * 32 + (lane >> 4) * 16);
                    #pragma unroll
                    for (int np = 0; np < NT / 2; np++)
                        i8_ldsm_x4(bf[np][0], bf[np][1], bf[np][2], bf[np][3],
                                   sB + (wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * I8_LD
                                      + kb * 32 + ((lane >> 3) & 1) * 16);
                    const float ws00 = sWs[r0 * I8_NS + 2 * kb], ws01 = sWs[r0 * I8_NS + 2 * kb + 1];
                    const float ws10 = sWs[r1 * I8_NS + 2 * kb], ws11 = sWs[r1 * I8_NS + 2 * kb + 1];
                    #pragma unroll
                    for (int nt = 0; nt < NT; nt++) {
                        const int cbase = wn * 32 + nt * 8 + (lane & 3) * 2;
                        const float xd_0 = sXd[(cbase + 0) * 2 + kb], xd_1 = sXd[(cbase + 1) * 2 + kb];
                        const unsigned *b = bf[nt >> 1] + (nt & 1) * 2;
                        if (F::G == 32) {
                            int c[4] = { 0, 0, 0, 0 };
                            i8_mma32(c, af[0], af[1], af[2], af[3], b[0], b[1]);
                            acc[nt][0] += ws00 * xd_0 * (float)c[0];
                            acc[nt][1] += ws00 * xd_1 * (float)c[1];
                            acc[nt][2] += ws10 * xd_0 * (float)c[2];
                            acc[nt][3] += ws10 * xd_1 * (float)c[3];
                        } else {
                            int c0i[4] = { 0, 0, 0, 0 }, c1i[4] = { 0, 0, 0, 0 };
                            i8_mma16(c0i, af[0], af[1], b[0]);
                            i8_mma16(c1i, af[2], af[3], b[1]);
                            acc[nt][0] += xd_0 * (ws00 * (float)c0i[0] + ws01 * (float)c1i[0]);
                            acc[nt][1] += xd_1 * (ws00 * (float)c0i[1] + ws01 * (float)c1i[1]);
                            acc[nt][2] += xd_0 * (ws10 * (float)c0i[2] + ws11 * (float)c1i[2]);
                            acc[nt][3] += xd_1 * (ws10 * (float)c0i[3] + ws11 * (float)c1i[3]);
                        }
                    }
                }
            }
            if (sb + sg + 1 < nst) __syncthreads();
        }
        if (nsb < nst) sup = n_sup;
    }
    if (warp_col_live) {
        #pragma unroll
        for (int nt = 0; nt < NT; nt++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = row0 + wm_ * 16 + (lane >> 2) + (e >> 1) * 8;
                int c = wn * 32 + nt * 8 + (lane & 3) * 2 + (e & 1);
                if (r < n_out && c < cnt) {
                    y[(ulong64)(c0 + c) * ycs + r] = acc[nt][e] * escale;
                }
            }
    }
}

#define GEMM_I8_MOE_80(NAME, F)                                                                              \
extern "C" __global__ void __launch_bounds__(512, 1)                                                         \
NAME(const uchar *wb, ulong64 w_off, int n_in, int n_out, const signed char *xq, float *y,                   \
     const int *tiles, ulong64 w_es, int ycs, int k0, const float *esc, const float *xd,                     \
     const int *d_idx, const int *knd) {                                                                     \
    __shared__ __align__(16) signed char sA[I8_BM * I8_LD];                                                  \
    __shared__ __align__(16) signed char sB[I8_MOE_BN * I8_LD];                                              \
    __shared__ __align__(16) float sWs[I8_BM * I8_NS];                                                       \
    __shared__ __align__(16) float sXd[I8_MOE_BN * 2];                                                       \
    __shared__ __align__(16) uint s_grid[F::kGrid ? 256 : 1];                                                \
    gemm_i8_moe_body<F>(wb, w_off, n_in, n_out, xq, y, tiles, w_es, ycs, k0, esc, xd, d_idx, knd,            \
                        sA, sB, sWs, sXd, s_grid);                                                           \
}

GEMM_I8_MOE_80(k_gemm_i8_moe_80_nvfp4, I8MOE_NV4)
GEMM_I8_MOE_80(k_gemm_i8_moe_80_iq3_xxs, I8MOE_IQ3XXS)
GEMM_I8_MOE_80(k_gemm_i8_moe_80_iq4_nl, I8MOE_IQ4NL)
GEMM_I8_MOE_80(k_gemm_i8_moe_80_iq4_xs, I8MOE_IQ4XS)
GEMM_I8_MOE_80(k_gemm_i8_moe_80_q8_0, I8MOE_Q80)

// Software-pipelined 512-thread 128x128 cooperative SIMD-unpacked INT8 Tensor Core Q6_K Dense GEMM:
// 16 warps (4x4 of 32Mx32N -> 32 acc regs/thread, 0 spills), 4 threads/row coalesced loads once per 128 K-elements.
#define I8W_BN 128
extern "C" __global__ void __launch_bounds__(512, 1)
k_ink2_gemm_i8w_q6_K(const uchar *wb, const signed char *xq, const float *xd,
                     float *y, mv_args a) {
    __shared__ __align__(16) signed char sA[I8_BM * I8_LD];
    __shared__ __align__(16) signed char sB[I8W_BN * I8_LD];
    __shared__ __align__(16) float sWs[I8_BM * I8_NS];
    __shared__ __align__(16) float sXd[I8W_BN * 2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm_ = warp & 3, wn = warp >> 2;   // 4 x 4 warps of 32 M x 32 N
    const int row0 = (int)blockIdx.x * I8_BM, col0 = (int)blockIdx.y * I8W_BN;
    const int nst = a.n_in >> 6, nbk = a.n_in >> 5;
    const ulong64 rb = G2Q6K::row_bytes(a.n_in);
    const int u = tid & 3, r0 = tid >> 2;
    const bool v0 = (row0 + r0) < a.n_out;
    const uchar *wb0 = wb + a.w_off + (ulong64)(v0 ? (row0 + r0) : 0) * rb;
    const int bc0 = tid >> 2, bp0_ = tid & 3, c_0 = col0 + bc0;

    auto load_q6_half = [&](int kh, uint (&ql)[4], uint (&qh)[4], uint &sca, uint &scb, uint &hd) {
        ql[0] = ql[1] = ql[2] = ql[3] = 0u;
        qh[0] = qh[1] = qh[2] = qh[3] = 0u;
        sca = scb = hd = 0u;
        if (v0) {
            const uchar *blk = wb0 + (ulong64)(kh >> 1) * 210;
            const int half_ = kh & 1;
            g2_words_a2<4>(ql, blk + half_ * 64 + u * 16);
            g2_words_a2<4>(qh, blk + 128 + half_ * 32 + (u & 1) * 16);
            if (u == 0) {
                const unsigned short *sc = (const unsigned short *)(blk + 192 + half_ * 8);
                sca = (uint)sc[0] | ((uint)sc[1] << 16);
                scb = (uint)sc[2] | ((uint)sc[3] << 16);
                hd = (uint)(*(const unsigned short *)(blk + 208));
            }
        }
    };
    auto unpack_q6_seg = [&](int sseg, const uint (&ql)[4], const uint (&qh)[4], uint sca, uint scb, uint hd) {
        const int sh = sseg * 4 + (u & 2);
        if (v0) {
            unsigned short hds = (unsigned short)hd;
            const uint scw = sseg ? scb : sca;
            sWs[r0 * I8_NS + u] = __half2float(*(const __half *)&hds)
                                * (float)(int)(signed char)((scw >> (8 * u)) & 0xFFu);
            uint q[4];
            #pragma unroll
            for (int v = 0; v < 4; v++) {
                const uint lo = sseg ? ((ql[v] >> 4) & 0x0F0F0F0Fu) : (ql[v] & 0x0F0F0F0Fu);
                const uint hi = ((qh[v] >> sh) & 0x03030303u) << 4;
                q[v] = __vsub4(lo | hi, 0x20202020u);
            }
            *(uint4 *)(sA + r0 * I8_LD + 16 * u) = make_uint4(q[0], q[1], q[2], q[3]);
        } else {
            sWs[r0 * I8_NS + u] = 0.0f;
            *(uint4 *)(sA + r0 * I8_LD + 16 * u) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;

    uint ql0[4], qh0[4], sc0_a, sc0_b, hd0;
    load_q6_half(0, ql0, qh0, sc0_a, sc0_b, hd0);
    sc0_a = __shfl_sync(0xffffffffu, sc0_a, lane & ~3);
    sc0_b = __shfl_sync(0xffffffffu, sc0_b, lane & ~3);
    hd0   = __shfl_sync(0xffffffffu, hd0,   lane & ~3);
    {
        const uint4 xr0 = c_0 < a.batch ? *(const uint4 *)(xq + (ulong64)c_0 * a.n_in + bp0_ * 16)
                                        : make_uint4(0u, 0u, 0u, 0u);
        const float xd0 = (tid < I8W_BN && col0 + tid < a.batch) ? xd[(ulong64)(col0 + tid) * nbk + 0] : 0.0f;
        const float xd1 = (tid < I8W_BN && col0 + tid < a.batch) ? xd[(ulong64)(col0 + tid) * nbk + 1] : 0.0f;
        unpack_q6_seg(0, ql0, qh0, sc0_a, sc0_b, hd0);
        *(uint4 *)(sB + bc0 * I8_LD + bp0_ * 16) = xr0;
        if (tid < I8W_BN) { sXd[tid * 2 + 0] = xd0; sXd[tid * 2 + 1] = xd1; }
    }
    __syncthreads();

    for (int s = 0; s < nst; s++) {
        uint n_ql[4], n_qh[4], n_sca = 0u, n_scb = 0u, n_hd = 0u;
        uint4 n_xr = make_uint4(0u, 0u, 0u, 0u);
        float n_xd0 = 0.0f, n_xd1 = 0.0f;
        if (s + 1 < nst) {
            const int nks = (s + 1) * 64;
            if (((s + 1) & 1) == 0) load_q6_half((s + 1) >> 1, n_ql, n_qh, n_sca, n_scb, n_hd);
            if (c_0 < a.batch) n_xr = *(const uint4 *)(xq + (ulong64)c_0 * a.n_in + nks + bp0_ * 16);
            if (tid < I8W_BN && col0 + tid < a.batch) {
                n_xd0 = xd[(ulong64)(col0 + tid) * nbk + (nks >> 5) + 0];
                n_xd1 = xd[(ulong64)(col0 + tid) * nbk + (nks >> 5) + 1];
            }
        }
        #pragma unroll
        for (int kb = 0; kb < 2; kb++) {
            unsigned bf[2][4];
            #pragma unroll
            for (int np = 0; np < 2; np++)
                i8_ldsm_x4(bf[np][0], bf[np][1], bf[np][2], bf[np][3],
                           sB + (wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * I8_LD
                              + kb * 32 + ((lane >> 3) & 1) * 16);
            float xdr[4][2];
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int cbase = wn * 32 + nt * 8 + (lane & 3) * 2;
                xdr[nt][0] = sXd[(cbase + 0) * 2 + kb];
                xdr[nt][1] = sXd[(cbase + 1) * 2 + kb];
            }
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                unsigned af[4];
                i8_ldsm_x4(af[0], af[1], af[2], af[3],
                           sA + (wm_ * 32 + mt * 16 + (lane & 15)) * I8_LD + kb * 32 + (lane >> 4) * 16);
                const int mr0 = wm_ * 32 + mt * 16 + (lane >> 2);
                const int mr1 = mr0 + 8;
                const float ws00 = sWs[mr0 * I8_NS + 2 * kb], ws01 = sWs[mr0 * I8_NS + 2 * kb + 1];
                const float ws10 = sWs[mr1 * I8_NS + 2 * kb], ws11 = sWs[mr1 * I8_NS + 2 * kb + 1];
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    const unsigned *b = bf[nt >> 1] + (nt & 1) * 2;
                    int c0i[4] = { 0, 0, 0, 0 }, c1i[4] = { 0, 0, 0, 0 };
                    i8_mma16(c0i, af[0], af[1], b[0]);
                    i8_mma16(c1i, af[2], af[3], b[1]);
                    acc[mt][nt][0] += xdr[nt][0] * (ws00 * (float)c0i[0] + ws01 * (float)c1i[0]);
                    acc[mt][nt][1] += xdr[nt][1] * (ws00 * (float)c0i[1] + ws01 * (float)c1i[1]);
                    acc[mt][nt][2] += xdr[nt][0] * (ws10 * (float)c0i[2] + ws11 * (float)c1i[2]);
                    acc[mt][nt][3] += xdr[nt][1] * (ws10 * (float)c0i[3] + ws11 * (float)c1i[3]);
                }
            }
        }
        if (s + 1 < nst) {
            if (((s + 1) & 1) == 0) {
                #pragma unroll
                for (int v = 0; v < 4; v++) { ql0[v] = n_ql[v]; qh0[v] = n_qh[v]; }
                sc0_a = __shfl_sync(0xffffffffu, n_sca, lane & ~3);
                sc0_b = __shfl_sync(0xffffffffu, n_scb, lane & ~3);
                hd0   = __shfl_sync(0xffffffffu, n_hd,  lane & ~3);
            }
            __syncthreads();
            unpack_q6_seg((s + 1) & 1, ql0, qh0, sc0_a, sc0_b, hd0);
            *(uint4 *)(sB + bc0 * I8_LD + bp0_ * 16) = n_xr;
            if (tid < I8W_BN) { sXd[tid * 2 + 0] = n_xd0; sXd[tid * 2 + 1] = n_xd1; }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < 4; nt++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = row0 + wm_ * 32 + mt * 16 + (lane >> 2) + (e >> 1) * 8;
                int c = col0 + wn * 32 + nt * 8 + (lane & 3) * 2 + (e & 1);
                if (r < a.n_out && c < a.batch) y[(ulong64)c * a.ys + r] = acc[mt][nt][e];
            }
}

// Small-M multi-SM BF16 Tensor Core GEMM (BM = 16, BN = 32, BK = 64, 64 threads = 2 warps, 6.75 KiB smem):
// fills all 36 SMs when n_out <= 32 (R, S, message wd projections).
extern "C" __global__ void __launch_bounds__(64, 4)
k_ink2_gemm_80_bf16_s(const uchar *wb, ulong64 w_off, const float *x, float *y,
                      int n_in, int n_out, int batch, int xs, int ys) {
    __shared__ __align__(16) ushort16 sA[16 * G2_LD];
    __shared__ __align__(16) ushort16 sB[32 * G2_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = (int)blockIdx.x * 16, col0 = (int)blockIdx.y * 32;
    const int nst = n_in / G2_BK;
    const ulong64 rb = (ulong64)n_in * 2;
    const int wr = row0 + (tid >> 2), wp = tid & 3;   // 4 threads per row (16 bf16 = 2 uint4 each)
    const bool wvalid = wr < n_out;
    const uchar *wrow = wb + w_off + (ulong64)(wvalid ? wr : 0) * rb;

    float acc[2][4];
    #pragma unroll
    for (int j = 0; j < 2; j++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[j][e] = 0.0f;

    for (int s = 0; s < nst; s++) {
        const int ks = s * G2_BK;
        ushort16 *dA = sA + (tid >> 2) * G2_LD + wp * 16;
        if (wvalid) {
            const uint4 *pw = (const uint4 *)(wrow + (ulong64)ks * 2 + wp * 32);
            *(uint4 *)(dA + 0) = pw[0];
            *(uint4 *)(dA + 8) = pw[1];
        } else {
            *(uint4 *)(dA + 0) = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *)(dA + 8) = make_uint4(0u, 0u, 0u, 0u);
        }
        // 32 cols x 64 K = 2048 floats -> 32 floats (4 uint4 of bf16) per thread across 64 threads
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = tid + j * 64, col = idx >> 3, part = idx & 7, c = col0 + col;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (c < batch) {
                const float *xp = x + (ulong64)c * xs + ks + part * 8;
                out.x = bf16_pack2(xp[0], xp[1]);
                out.y = bf16_pack2(xp[2], xp[3]);
                out.z = bf16_pack2(xp[4], xp[5]);
                out.w = bf16_pack2(xp[6], xp[7]);
            }
            *(uint4 *)(sB + col * G2_LD + part * 8) = out;
        }
        __syncthreads();
        const __half *A = (const __half *)sA;
        const __half *B = (const __half *)sB;
        #pragma unroll
        for (int kk = 0; kk < G2_BK; kk += 16) {
            unsigned af[4], bf[4];
            g2_ldsm_x4(af[0], af[1], af[2], af[3],
                       A + (lane & 15) * G2_LD + kk + (lane >> 4) * 8);
            g2_ldsm_x4(bf[0], bf[1], bf[2], bf[3],
                       B + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * G2_LD
                         + kk + ((lane >> 3) & 1) * 8);
            g2_mma16_bf16(acc[0], af[0], af[1], af[2], af[3], bf[0], bf[1]);
            g2_mma16_bf16(acc[1], af[0], af[1], af[2], af[3], bf[2], bf[3]);
        }
        if (s + 1 < nst) __syncthreads();
    }
    #pragma unroll
    for (int nt = 0; nt < 2; nt++)
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int r = row0 + (lane >> 2) + (e >> 1) * 8;
            int c = col0 + warp * 16 + nt * 8 + (lane & 3) * 2 + (e & 1);
            if (r < n_out && c < batch) y[(ulong64)c * ys + r] = acc[nt][e];
        }
}
