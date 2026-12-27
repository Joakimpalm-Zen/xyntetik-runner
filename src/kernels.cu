// CUDA compute kernels: the full forward pass, one token or a prompt tile.
// 1:1 port of kernels.metal for the layout, with two additions for prompt
// tiles of up to MVB tokens:
//   - k_mv_*_b matvec variants decode each weight element once and FMA it
//     against every token column (weight-bandwidth reuse; generation keeps
//     the single-column k_mv_* variants, which are faster at batch 1)
//   - every small kernel takes the token index from blockIdx.y/z, so a tile
//     costs the same number of kernel launches as a single token — launch
//     overhead (severe under Windows WDDM) does not scale with tile size
// Compiled to PTX at development time (make ptx) and embedded via
// kernels_ptx.h; the driver JIT-compiles for the resident GPU.
#include <cuda_fp16.h>
#include <mma.h>

// mv_args / moe_args / rope_args / attn_args: ONE definition, shared with
// src/cuda.c. They are passed to kernels by value, so host and device must
// agree on the layout exactly (see the header).
#include "kernel_args.h"

typedef unsigned char  uchar;
typedef unsigned short ushort16;
typedef unsigned int   uint;
typedef unsigned long long ulong64;

static __device__ __forceinline__ float f16f(const uchar *p) {
    return __half2float(*(const __half *)p);
}

// ---------------------------------------------------------------- rmsnorm
// grid.y = token column; xs/ys = element stride between columns

// The RMS scale from the block's per-thread partials: their sum in the
// pairwise order of a shared-memory tree (red[t] += red[t + off] for off =
// tpg/2 down to 1). Levels of 32 and up go through shared memory; the last
// five run as shuffles inside warp 0 on the same operands in the same order
// (lane t adds lane t + off), so the sum is the all-shared tree's bit for
// bit with five fewer barriers. tpg is a power of two from 32 to 256.
static __device__ __forceinline__ float rms_scale(float s, float *red, int tid,
                                                  int tpg, int n, float eps) {
    red[tid] = s;
    __syncthreads();
    for (int off = tpg / 2; off >= 32; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid < 32) {
        float v = red[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    return rsqrtf(red[0] / n + eps);
}

// RMSNorm of one row per block (blockIdx.y the column), 256 threads. A
// decode token's norm is one block on an otherwise idle card, so its time
// is latency: rows of up to RMS_REG elements a thread are read once, x and
// the weights together, kept in registers across the reduction and scaled
// from them, one round trip to memory instead of six. Each thread still sums
// its elements tid, tid + tpg, ... in increasing order, so every output is
// the reloading loop's bit for bit; longer rows take that loop.
#define RMS_REG 16
extern "C" __global__ void k_rmsnorm(const float *x, float *y, const float *w,
                                     int n, float eps, int xs, int ys) {
    __shared__ float red[256];
    int tid = threadIdx.x, tpg = blockDim.x;
    x += (ulong64)blockIdx.y * xs;
    y += (ulong64)blockIdx.y * ys;
    float s = 0;
    if (n <= RMS_REG * tpg) {
        float xv[RMS_REG], wv[RMS_REG];
        #pragma unroll
        for (int k = 0; k < RMS_REG; k++) {
            int i = tid + k * tpg;
            xv[k] = i < n ? x[i] : 0.0f;
            wv[k] = i < n ? w[i] : 0.0f;
        }
        #pragma unroll
        for (int k = 0; k < RMS_REG; k++)
            if (tid + k * tpg < n) s += xv[k] * xv[k];
        float r = rms_scale(s, red, tid, tpg, n, eps);
        #pragma unroll
        for (int k = 0; k < RMS_REG; k++) {
            int i = tid + k * tpg;
            if (i < n) y[i] = xv[k] * r * wv[k];
        }
        return;
    }
    for (int i = tid; i < n; i += tpg) s += x[i] * x[i];
    float r = rms_scale(s, red, tid, tpg, n, eps);
    for (int i = tid; i < n; i += tpg) y[i] = x[i] * r * w[i];
}

// per-head RMSNorm (qwen3 Q/K norm): one block per (head, token)
// LAUNCH INVARIANT: the tree reduction below (off = tpg/2; off >>= 1) and the
// red[] indexing require blockDim.x to be a power of two and <= 128 (red[]'s
// size). Host launches this with 64 — do not exceed the buffer or break pow2.
extern "C" __global__ void k_qknorm(float *v, const float *w, int hd, float eps,
                                    int vs) {
    __shared__ float red[128];
    int tid = threadIdx.x, tpg = blockDim.x;
    float *x = v + (ulong64)blockIdx.y * vs + blockIdx.x * hd;
    float s = 0;
    for (int i = tid; i < hd; i += tpg) s += x[i] * x[i];
    red[tid] = s;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float r = rsqrtf(red[0] / hd + eps);
    for (int i = tid; i < hd; i += tpg) x[i] = x[i] * r * w[i];
}

// ---------------------------------------------------------------- matvec
// One warp (32 lanes) per output row; lanes stride over blocks.
// 128 threads = 4 warps = 4 rows per block (same shape as the Metal version).
// k_mv_* handles one column (generation); k_mv_*_b applies each decoded
// weight to all MVB columns (x buffers are always MVB columns wide, so the
// unguarded reads for t >= batch touch valid, ignored memory).

#define MVT 16  // scalar-kernel tile: register arrays and xsm size
#define MVB 64  // activation BUFFER columns (keep in sync with cuda.c)


static __device__ __forceinline__ float warp_sum(float s) {
    for (int off = 16; off > 0; off >>= 1)
        s += __shfl_down_sync(0xffffffffu, s, off);
    return s;
}

#define MV_HEAD \
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); \
    unsigned lane = threadIdx.x & 31; \
    if (row >= (unsigned)a.n_out) return;

#define MV_TAIL \
    s = warp_sum(s); \
    if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;

// A prompt wider than one MVT-column tile runs as ONE launch with a tile per
// blockIdx.y (cuda.c launch_tiled), not a launch per tile: a small matrix (a
// Gated DeltaNet alpha/beta projection, 32 or 48 rows) was eight blocks a
// launch and 128 launches per 2,048-token prompt. Each (row, column) is the
// arithmetic of the per-tile launch it replaced; with one tile, blockIdx.y
// is 0 and nothing moves.
#define MV_HEAD_B \
    MV_HEAD; \
    x += (ulong64)blockIdx.y * MVT * a.xs; \
    y += (ulong64)blockIdx.y * MVT * a.ys; \
    a.batch -= (int)blockIdx.y * MVT; \
    if (a.batch > MVT) a.batch = MVT; \
    float s[MVT] = {0};

// apply one decoded weight w at element index idx to every token column
#define MV_FMA(w, idx) do { \
    float _w = (w); ulong64 _i = (idx); \
    _Pragma("unroll") \
    for (int t = 0; t < MVT; t++) s[t] += _w * x[(ulong64)t * a.xs + _i]; \
} while (0)

#define MV_TAIL_B \
    for (int t = 0; t < a.batch; t++) { \
        float r = warp_sum(s[t]); \
        if (lane == 0) y[(ulong64)t * a.ys + row] = a.has_bias ? r + bias[row] : r; \
    }

#define MV_PARAMS const uchar *wb, const float *x, float *y, mv_args a, const float *bias

// Activation staging for the one-lane-per-block matvecs (see LANE_XPAD at
// k_mv_q4_0) at any block width: EL-element blocks in rows of
// EL + 1 floats (lane l's element j in bank (l + j) % 32), for the remaining
// one-lane-per-block kernels (X21b: the decode kernels of the types with no
// coalesced GEMV, and their MoE copies). The block's rows share each copy;
// dead rows join the barriers and skip the math and the store.
#define LANE_STAGE_XN(xsm, xsrc, b0, nblk, EL)                                 \
    for (int i_ = threadIdx.x; i_ < (nblk) * (EL); i_ += blockDim.x)           \
        (xsm)[(i_ / (EL)) * ((EL) + 1) + (i_ % (EL))] = (xsrc)[(ulong64)(b0) * (EL) + i_];
#define LANE_DENSE_HEAD(EL)                                                    \
    __shared__ float xsm[32 * ((EL) + 1)];                                     \
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);        \
    unsigned lane = threadIdx.x & 31;                                          \
    bool live = row < (unsigned)a.n_out;


extern "C" __global__ void k_mv_f32(MV_PARAMS) {
    MV_HEAD;
    const float *rw = (const float *)(wb + a.w_off) + (ulong64)row * a.n_in;
    float s = 0;
    for (int i = lane; i < a.n_in; i += 32) s += rw[i] * x[i];
    MV_TAIL;
}

extern "C" __global__ void k_mv_f32_b(MV_PARAMS) {
    MV_HEAD_B;
    const float *rw = (const float *)(wb + a.w_off) + (ulong64)row * a.n_in;
    for (int i = lane; i < a.n_in; i += 32) MV_FMA(rw[i], i);
    MV_TAIL_B;
}

extern "C" __global__ void k_mv_f16(MV_PARAMS) {
    MV_HEAD;
    const __half *rw = (const __half *)(wb + a.w_off) + (ulong64)row * a.n_in;
    float s = 0;
    for (int i = lane; i < a.n_in; i += 32) s += __half2float(rw[i]) * x[i];
    MV_TAIL;
}

extern "C" __global__ void k_mv_f16_b(MV_PARAMS) {
    MV_HEAD_B;
    const __half *rw = (const __half *)(wb + a.w_off) + (ulong64)row * a.n_in;
    for (int i = lane; i < a.n_in; i += 32) MV_FMA(__half2float(rw[i]), i);
    MV_TAIL_B;
}

extern "C" __global__ void k_mv_q8_0(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 34;
    float s = 0;
    for (int b = lane; b < nb; b += 32) {
        const uchar *blk = rw + (ulong64)b * 34;
        float d = f16f(blk);
        const signed char *q = (const signed char *)(blk + 2);
        const float *xp = x + b * 32;
        float t = 0;
        for (int j = 0; j < 32; j++) t += (float)q[j] * xp[j];
        s += d * t;
    }
    MV_TAIL;
}

// -------------------------------------------------------------- staging constants
// Rows a block, 32-element blocks staged a k step, and the padding that
// keeps per-lane shared-memory reads conflict-free. The tiled prefill GEMMs
// they were written for were retired in R18.8.11; the kernels below use them.
#define GEMM_WARPS 8            // output rows per block (warps)
#define Q8_CHUNK   32           // q8 blocks staged per k-iteration (== warp lanes)
#define SMPAD      33           // 32 + 1: makes per-lane smem reads conflict-free

// -------------------------------------------------------------- decode GEMV
// Batch-1 (decode) matvec replacements for the two formats that matter here
// (Q8_0, Q4_K). The generic k_mv_* decode kernel maps one lane to a whole
// quant block, so consecutive lanes read 34-byte-strided (Q8) addresses: the
// loads never coalesce into 32-byte segments and the kernel tops out at ~18 %
// of peak weight bandwidth (memory-latency/coalescing bound, see diagnosis).
//
// These variants flip the mapping to LANE-PER-ELEMENT: within each block lane
// l owns element l, so the 32 lanes read 32 consecutive bytes -> one coalesced
// transaction per block. Each lane accumulates its own element-position across
// all blocks, then a single warp_sum reduces at the end. This REORDERS the
// k-reduction relative to k_mv_* (per-element partials summed once, vs the
// per-block d*(Sum q*x) of the originals), so identity is not bitwise and is
// established empirically by kernel-verify on the real models. Same block
// shape as k_mv_* (4 rows/block, 128 threads) so occupancy is unchanged; the
// win is purely coalescing.

// v2 (decode-bandwidth pass): the warp covers FOUR blocks per iteration —
// lane l owns bytes [(l&7)*4, +4) of block b0+(l>>3) — so each lane issues one
// aligned float4 x-load and two ushort quant loads per iteration instead of a
// single scalar element. Quart of the iterations, 4x the loads in flight; the
// per-lane partial is reduced by the same warp_sum. Reduction order differs
// from v1 (per-lane running s over its byte-quarter vs per-element), so
// identity vs CPU is established empirically by kernel-verify, like v1 was.
static __device__ __forceinline__ void k_gemv_q8_0_row(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 34;
    int bsub = (int)(lane >> 3);          // which of the 4 blocks this lane works
    int boff = ((int)lane & 7) * 4;       // this lane's 4-element chunk
    float s = 0;
    int b4 = nb & ~3;
    for (int b0 = 0; b0 < b4; b0 += 4) {
        const uchar *blk = rw + (ulong64)(b0 + bsub) * 34;
        float d = f16f(blk);
        // 34-byte stride keeps quants only 2-aligned: two ushort loads, then
        // sign-extend the four int8 lanes
        const uchar *qp = blk + 2 + boff;
        ushort16 u0 = *(const ushort16 *)qp, u1 = *(const ushort16 *)(qp + 2);
        int q0 = (int)(signed char)(u0 & 0xFF), q1 = (int)(signed char)(u0 >> 8);
        int q2 = (int)(signed char)(u1 & 0xFF), q3 = (int)(signed char)(u1 >> 8);
        const float4 xv = *(const float4 *)(x + (ulong64)(b0 + bsub) * 32 + boff);
        s += d * ((float)q0 * xv.x + (float)q1 * xv.y +
                  (float)q2 * xv.z + (float)q3 * xv.w);
    }
    // tail blocks (nb not a multiple of 4): v1's element-per-lane mapping
    for (int b = b4; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 34;
        float d = f16f(blk);
        const signed char *q = (const signed char *)(blk + 2);
        s += d * ((float)q[lane] * x[(ulong64)b * 32 + lane]);
    }
    MV_TAIL;
}

extern "C" __global__ void k_gemv_q8_0(MV_PARAMS) {
    k_gemv_q8_0_row(wb, x, y, a, bias);
}

// Q4_0 decode GEMV — the twin k_gemv_q8_0 never got (2026-08-13). Without it
// Q4_0 decode fell through to k_mv_q4_0, where one lane walks a whole 32-element
// block with a serial 16-iteration scalar loop: measured ~55 GB/s of implied
// weight bandwidth against 250-330 GB/s for every Q4_K/Q8_0 model on the same
// slice, a 5x gap that was pure kernel coverage, not arithmetic.
//
// Same shape as k_gemv_q8_0: four blocks in flight across the warp, eight lanes
// per block. A q4_0 block packs element j in the low nibble of byte j and
// element j+16 in the high nibble, so a lane taking two adjacent quant bytes
// owns four elements — two contiguous at boff and two contiguous at boff+16 —
// which is two aligned float2 activation loads and one 2-aligned ushort weight
// load (the 18-byte block stride never gives more than 2-alignment).
//
// The reduction is reordered relative to k_mv_q4_0, exactly as k_gemv_q4_K is
// relative to k_mv_q4_K, so identity is an empirical gate (kernel-verify +
// cpu_cuda_check), not an accumulation-order argument.
extern "C" __global__ void k_gemv_q4_0(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 18;
    int bsub = (int)(lane >> 3);          // which of the 4 blocks this lane works
    int boff = ((int)lane & 7) * 2;       // this lane's 2 quant bytes
    float s = 0;
    int b4 = nb & ~3;
    for (int b0 = 0; b0 < b4; b0 += 4) {
        const uchar *blk = rw + (ulong64)(b0 + bsub) * 18;
        float d = f16f(blk);
        ushort16 u = *(const ushort16 *)(blk + 2 + boff);
        int q0 = (int)( u        & 0xF) - 8;   // byte boff  low  -> elem boff
        int q1 = (int)((u >>  4) & 0xF) - 8;   // byte boff  high -> elem boff+16
        int q2 = (int)((u >>  8) & 0xF) - 8;   // byte boff+1 low  -> elem boff+1
        int q3 = (int)((u >> 12) & 0xF) - 8;   // byte boff+1 high -> elem boff+17
        const float *xp = x + (ulong64)(b0 + bsub) * 32 + boff;
        float2 xlo = *(const float2 *)xp;
        float2 xhi = *(const float2 *)(xp + 16);
        s += d * ((float)q0 * xlo.x + (float)q2 * xlo.y +
                  (float)q1 * xhi.x + (float)q3 * xhi.y);
    }
    // tail blocks (nb not a multiple of 4): one element per lane
    for (int b = b4; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 18;
        float d = f16f(blk);
        const uchar *q = blk + 2;
        int j = (int)lane & 15, hi = (int)lane >> 4;
        int qv = hi ? (q[j] >> 4) : (q[j] & 0xF);
        s += d * (float)(qv - 8) * x[(ulong64)b * 32 + lane];
    }
    MV_TAIL;
}

// Q2_0 (ggml type 42): 64 codes per 18-byte block, code j at bits 2*(j%4) of
// byte j/4, value (code - 1) * d; the device twin of quants.c dq_q2_0.
extern "C" __global__ void k_mv_q2_0(MV_PARAMS) {
    LANE_DENSE_HEAD(64)
    int nb = a.n_in / 64;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 18;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 64)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (64 + 1);
            const uchar *blk = rw + (ulong64)b * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            const float *xp = xs_;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                uchar c = q[j];
                t += ((int)(c & 3) - 1) * xp[4 * j]
                   + ((int)((c >> 2) & 3) - 1) * xp[4 * j + 1]
                   + ((int)((c >> 4) & 3) - 1) * xp[4 * j + 2]
                   + ((int)(c >> 6) - 1) * xp[4 * j + 3];
            }
            s += d * t;
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

// One lane per 32-element block (k_mv_q4_0 and k_mv_mxfp4, their MoE copies
// and their by-expert twins), with the activations staged. Read straight from
// global memory, lane l walks its own block's 32 floats of x, 128 bytes from
// its neighbours, so each warp load touched 32 cache lines. The block's warps
// (four rows a block in the dense kernels, eight in the MoE copies and the
// twins; every row of a launch reads the same column) copy 32 blocks of x at a time
// into shared memory with coalesced loads, at a row stride of LANE_XPAD = 33
// floats so lane l's element j sits in bank (l + j) % 32, conflict-free. Each
// lane still takes blocks lane, lane + 32, ... in order with the same
// expression, so the bits are the unstaged kernels'. No early return: a row
// past n_out joins the barriers and skips the math and the store. 5-7x on the
// gemma-4-26B Q4_0 and gpt-oss MXFP4 expert shapes (RTX 3070 microbench).
#define LANE_XPAD 33
#define LANE_STAGE_X(xsm, xsrc, b0, nblk)                                      \
    for (int i_ = threadIdx.x; i_ < (nblk) * 32; i_ += blockDim.x)             \
        (xsm)[(i_ >> 5) * LANE_XPAD + (i_ & 31)] = (xsrc)[(ulong64)(b0) * 32 + i_];

extern "C" __global__ void k_mv_q4_0(MV_PARAMS) {
    __shared__ float xsm[32 * LANE_XPAD];
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    unsigned lane = threadIdx.x & 31;
    bool live = row < (unsigned)a.n_out;
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 18;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_X(xsm, x, b0, nblk)
        __syncthreads();
        if (live && (int)lane < nblk) {
            const uchar *blk = rw + (ulong64)(b0 + lane) * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            const float *xp = xsm + lane * LANE_XPAD;
            float t = 0;
            for (int j = 0; j < 16; j++)
                t += ((int)(q[j] & 0xF) - 8) * xp[j] + ((int)(q[j] >> 4) - 8) * xp[j + 16];
            s += d * t;
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

extern "C" __global__ void k_mv_q4_1(MV_PARAMS) {
    LANE_DENSE_HEAD(32)
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 20;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 20;
            float d  = f16f(blk);
            float mm = f16f(blk + 2);
            const uchar *q = blk + 4;
            const float *xp = xs_;
            float t = 0, sx = 0;
            for (int j = 0; j < 16; j++) {
                t += (float)(q[j] & 0xF) * xp[j] + (float)(q[j] >> 4) * xp[j + 16];
                sx += xp[j] + xp[j + 16];
            }
            s += d * t + mm * sx;
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

extern "C" __global__ void k_mv_q5_0(MV_PARAMS) {
    LANE_DENSE_HEAD(32)
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 22;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 22;
            float d = f16f(blk);
            uint qh = (uint)blk[2] | ((uint)blk[3] << 8) |
                      ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
            const uchar *q = blk + 6;
            const float *xp = xs_;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                int x0 = (int)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) - 16;
                int x1 = (int)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                t += x0 * xp[j] + x1 * xp[j + 16];
            }
            s += d * t;
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

extern "C" __global__ void k_mv_q5_1(MV_PARAMS) {
    LANE_DENSE_HEAD(32)
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 24;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 24;
            float d  = f16f(blk);
            float mm = f16f(blk + 2);
            uint qh = (uint)blk[4] | ((uint)blk[5] << 8) |
                      ((uint)blk[6] << 16) | ((uint)blk[7] << 24);
            const uchar *q = blk + 8;
            const float *xp = xs_;
            float t = 0, sx = 0;
            for (int j = 0; j < 16; j++) {
                t += (float)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) * xp[j] +
                     (float)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) * xp[j + 16];
                sx += xp[j] + xp[j + 16];
            }
            s += d * t + mm * sx;
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

static __device__ __forceinline__ void get_scale_min_k4(int j, const uchar *q,
                                                        uchar *d, uchar *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j    ] >> 6) << 4);
    }
}

// bf16 is the top 16 bits of an f32: widening is a shift and a reinterpret,
// with no rounding, so this matches bf16_to_f32() in fp16.h exactly. Read as
// ushort and widened by hand rather than via __nv_bfloat16, which would pull
// in a header the PTX build does not otherwise need.
static __device__ __forceinline__ float bf16f(unsigned short h) {
    return __uint_as_float((unsigned int)h << 16);
}

static __device__ __forceinline__ void k_mv_bf16_row(MV_PARAMS) {
    MV_HEAD;
    const unsigned short *rw =
        (const unsigned short *)(wb + a.w_off) + (ulong64)row * a.n_in;
    float s = 0;
    for (int i = lane; i < a.n_in; i += 32) s += bf16f(rw[i]) * x[i];
    MV_TAIL;
}

extern "C" __global__ void k_mv_bf16(MV_PARAMS) {
    k_mv_bf16_row(wb, x, y, a, bias);
}

// Split-K GEMV for the few-long-rows shape (qwen4exp's hyper-connection
// down projections: 320 rows of 10,240, and the 4-row inject). A warp per
// row leaves most of the device idle and the call latency-bound; here block
// (row, split) reduces one K-slice into partial[row*splits+split] in a fixed
// tree, and k_splitk_reduce sums the splits in index order, so the result is
// deterministic (no atomics) and the same for every launch of the same shape.
extern "C" __global__ void k_mv_bf16_splitk(const uchar *wb, const float *x, float *partial,
                                            mv_args a, int splits) {
    __shared__ float red[256];
    int row = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
    int slice = a.n_in / splits, i0 = sp * slice;
    const unsigned short *rw = (const unsigned short *)(wb + a.w_off) + (ulong64)row * a.n_in + i0;
    const float *xr = x + i0;
    float s = 0;
    for (int i = tid; i < slice; i += blockDim.x) s += bf16f(rw[i]) * xr[i];
    red[tid] = s;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid == 0) partial[(ulong64)row * splits + sp] = red[0];
}

extern "C" __global__ void k_splitk_reduce(const float *partial, float *y, const float *bias,
                                           int n_out, int splits, int has_bias) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_out) return;
    float s = 0;
    for (int sp = 0; sp < splits; sp++) s += partial[(ulong64)row * splits + sp];
    y[row] = has_bias ? s + bias[row] : s;
}

extern "C" __global__ void k_mv_bf16_b(MV_PARAMS) {
    MV_HEAD_B;
    const unsigned short *rw =
        (const unsigned short *)(wb + a.w_off) + (ulong64)row * a.n_in;
    for (int i = lane; i < a.n_in; i += 32) MV_FMA(bf16f(rw[i]), i);
    MV_TAIL_B;
}

// ports quants.c dq_q2_K into the warp-per-row dot. Unlike q3_K the scale byte
// carries BOTH a scale (low nibble) and a min (high nibble), and the min is
// subtracted from the dequantized weight rather than scaling it -- so the value
// handed to the accumulate is (dl*q - ml), not a product.
#define Q2K_SETUP \
    float d = f16f(blk + 80), dmin = f16f(blk + 82); \
    const uchar *q2scales = blk; \
    const uchar *qbase = blk + 16;

static __device__ __forceinline__ uint pack4_u8(const uchar *p) {
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}

static __device__ __forceinline__ uint ld4_q2k(const uchar *p) {
    if (((ulong64)p & 3u) == 0u) return *(const uint *)p;
    return pack4_u8(p);
}

static __device__ __forceinline__ void q2k_load_half(const uchar *blk, int nh, bool w4,
                                                     uint &sc0, uint &sc1,
                                                     uint &qw0, uint &qw1, uint &qw2, uint &qw3,
                                                     uint &qw4, uint &qw5, uint &qw6, uint &qw7) {
    const uchar *sp = blk + nh * 8;
    const uchar *qp = blk + 16 + nh * 32;
    if (w4) {
        const uint *sp4 = (const uint *)sp;
        const uint *qp4 = (const uint *)qp;
        sc0 = sp4[0]; sc1 = sp4[1];
        qw0 = qp4[0]; qw1 = qp4[1]; qw2 = qp4[2]; qw3 = qp4[3];
        qw4 = qp4[4]; qw5 = qp4[5]; qw6 = qp4[6]; qw7 = qp4[7];
    } else {
        sc0 = pack4_u8(sp + 0); sc1 = pack4_u8(sp + 4);
        qw0 = pack4_u8(qp +  0); qw1 = pack4_u8(qp +  4);
        qw2 = pack4_u8(qp +  8); qw3 = pack4_u8(qp + 12);
        qw4 = pack4_u8(qp + 16); qw5 = pack4_u8(qp + 20);
        qw6 = pack4_u8(qp + 24); qw7 = pack4_u8(qp + 28);
    }
}

static __device__ __forceinline__ float q2k_fma4(float s, const float *xp, uint qw,
                                                 int shift, float dl, float ml) {
    uint qv = qw >> shift;
    s = __fmaf_rn(xp[0], __fsub_rn(__fmul_rn(dl, (float)(qv & 3u)), ml), s);
    s = __fmaf_rn(xp[1], __fsub_rn(__fmul_rn(dl, (float)((qv >> 8) & 3u)), ml), s);
    s = __fmaf_rn(xp[2], __fsub_rn(__fmul_rn(dl, (float)((qv >> 16) & 3u)), ml), s);
    s = __fmaf_rn(xp[3], __fsub_rn(__fmul_rn(dl, (float)((qv >> 24) & 3u)), ml), s);
    return s;
}

// Keep the eager and device-selected products on the same reduction tree.
// Inactive rows still participate in both barriers for every tile.
static __device__ __forceinline__ float q2k_row(const uchar *rw, const float *x,
        float *xsm, int nb, unsigned lane, bool live) {
    float s = 0;
    bool w4 = (((ulong64)rw & 3u) == 0u);
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 256)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xp = xsm + lane * (256 + 1);
            const uchar *blk = rw + (ulong64)b * 84;
            float d = f16f(blk + 80), dmin = f16f(blk + 82);
            int pos = 0;
            for (int nh = 0; nh < 2; nh++) {
                uint sc0, sc1, qw0, qw1, qw2, qw3, qw4, qw5, qw6, qw7;
                q2k_load_half(blk, nh, w4, sc0, sc1, qw0, qw1, qw2, qw3, qw4, qw5, qw6, qw7);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int shift = j * 2;
                    uint spair = ((j < 2) ? sc0 : sc1) >> (16 * (j & 1));
                    float dl0 = __fmul_rn(d, (float)(spair & 0xFu));
                    float ml0 = __fmul_rn(dmin, (float)((spair >> 4) & 0xFu));
                    float dl1 = __fmul_rn(d, (float)((spair >> 8) & 0xFu));
                    float ml1 = __fmul_rn(dmin, (float)((spair >> 12) & 0xFu));
                    s = q2k_fma4(s, xp + pos +  0, qw0, shift, dl0, ml0);
                    s = q2k_fma4(s, xp + pos +  4, qw1, shift, dl0, ml0);
                    s = q2k_fma4(s, xp + pos +  8, qw2, shift, dl0, ml0);
                    s = q2k_fma4(s, xp + pos + 12, qw3, shift, dl0, ml0);
                    s = q2k_fma4(s, xp + pos + 16, qw4, shift, dl1, ml1);
                    s = q2k_fma4(s, xp + pos + 20, qw5, shift, dl1, ml1);
                    s = q2k_fma4(s, xp + pos + 24, qw6, shift, dl1, ml1);
                    s = q2k_fma4(s, xp + pos + 28, qw7, shift, dl1, ml1);
                    pos += 32;
                }
            }
        }
        __syncthreads();
    }
    return s;
}

extern "C" __global__ void k_mv_q2_K(MV_PARAMS) {
    LANE_DENSE_HEAD(256)
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 84;
    float s = q2k_row(rw, x, xsm, nb, lane, live);
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

// Q3_K: 110-byte block, 256 elements. Layout: hmask[32] (one high bit per
// weight), qs[64] (2-bit low bits), scales[12] (packed 16x 6-bit, bias -32),
// d (f16 super-scale). Weight = d*(scale-32)*((2bit) - (highbit?0:4)). This
// ports quants.c dq_q3_K into the warp-per-row dot (dequant fused into the
// accumulate), matching the CPU reference bit-for-bit modulo reduction order.
#define Q3K_UNPACK_SCALES \
    const uint kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu; \
    const uchar *sc = blk + 96; \
    uint a0 = sc[0] | (sc[1]<<8) | (sc[2]<<16) | ((uint)sc[3]<<24); \
    uint a1 = sc[4] | (sc[5]<<8) | (sc[6]<<16) | ((uint)sc[7]<<24); \
    uint a2 = sc[8] | (sc[9]<<8) | (sc[10]<<16) | ((uint)sc[11]<<24); \
    uint xs[4]; \
    xs[2] = ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4); \
    xs[3] = ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4); \
    xs[0] = ( a0       & kmask2) | (((a2 >> 0) & kmask1) << 4); \
    xs[1] = ( a1       & kmask2) | (((a2 >> 2) & kmask1) << 4); \
    const signed char *q3scales = (const signed char *)xs; \
    float d_all = f16f(blk + 108); \
    const uchar *hm = blk; \
    const uchar *qbase = blk + 32;

extern "C" __global__ void k_mv_q3_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 110;
    float s = 0;
    for (int b = lane; b < nb; b += 32) {
        const uchar *blk = rw + (ulong64)b * 110;
        Q3K_UNPACK_SCALES;
        const float *xp = x + (ulong64)b * 256;
        int pos = 0, is = 0; uchar mbit = 1; const uchar *q = qbase;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = d_all * (q3scales[is++] - 32);
                for (int l = 0; l < 16; l++)
                    s += dl * (float)(((q[l] >> shift) & 3) - ((hm[l] & mbit) ? 0 : 4)) * xp[pos++];
                dl = d_all * (q3scales[is++] - 32);
                for (int l = 0; l < 16; l++)
                    s += dl * (float)(((q[l+16] >> shift) & 3) - ((hm[l+16] & mbit) ? 0 : 4)) * xp[pos++];
                shift += 2; mbit <<= 1;
            }
            q += 32;
        }
    }
    MV_TAIL;
}

extern "C" __global__ void k_mv_q4_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 144;
    float s = 0;
    for (int b = lane; b < nb; b += 32) {
        const uchar *blk = rw + (ulong64)b * 144;
        float d    = f16f(blk);
        float dmin = f16f(blk + 2);
        const uchar *sc = blk + 4;
        const uchar *q  = blk + 16;
        const float *xp = x + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uchar s1, m1, s2, m2;
            get_scale_min_k4(is + 0, sc, &s1, &m1);
            get_scale_min_k4(is + 1, sc, &s2, &m2);
            float d1 = d * s1, mm1 = dmin * m1;
            float d2 = d * s2, mm2 = dmin * m2;
            float t1 = 0, t2 = 0, sx1 = 0, sx2 = 0;
            const uint4 *q16 = (const uint4 *)q;   // blk+16 is 16B-aligned
            for (int v = 0; v < 2; v++) {
                uint4 w = q16[v];
                uint ws[4] = { w.x, w.y, w.z, w.w };
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int l = v * 16 + c * 4 + k;
                        uint b8 = (ws[c] >> (8 * k)) & 0xFFu;
                        t1 += (float)(b8 & 0xF) * xp[l];      sx1 += xp[l];
                        t2 += (float)(b8 >> 4)  * xp[l + 32]; sx2 += xp[l + 32];
                    }
                }
            }
            s += d1 * t1 - mm1 * sx1 + d2 * t2 - mm2 * sx2;
            q += 32; is += 2; xp += 64;
        }
    }
    MV_TAIL;
}

// ---------------------------------------------------- tensor-core Q4_K GEMM
// v2, MMQ-style (suite plan P1-prefill lever b; supersedes the per-warp v1,
// which re-dequantized per 16-element K-step through a scalar index helper and
// measured ~6-7x SLOWER than the scalar GEMM at 8 tokens). The economics that
// make this one fast:
//   - the whole BLOCK cooperates on one 64-row x 128-K fp16 weight tile per
//     step, dequantized ONCE into shared memory with 8-byte quant loads —
//     two threads per row, each unpacking one contiguous 64-element segment
//     (exactly two scale groups) — then all four warps' MMAs reuse it;
//   - activations are staged as a 128-K x 16-token fp16 tile (vectorized
//     float4 reads, zero-padded past a.batch), tiny enough to live in L2
//     across the row-block sweep;
//   - each warp owns a 16-row m16n16k16 fragment strip: 4 warps x 16 = 64
//     rows per block, accumulated in fp32 across the full K without ever
//     leaving registers (the "register-accumulate" of the plan item).
// Numerics: identical per-element weight values to the scalar Q4_K prefill
// GEMM (retired in R18.8.11), rounded to
// fp16 operands with fp32 accumulation — same numeric class as v1, still
// behind the RUNNER_CUDA_TC opt-in + tolerance gate, never the default path.
// Compiles to compute_75 PTX (fp16 WMMA is Turing+; no bf16 in sm_75).

#define TC_ROWS 64    // output rows per block (4 warps x 16-row fragments)
#define TC_K    128   // K-elements staged per step (half a q4_K super-block)
#define TC_N    64    // token columns per tile (was 16; widened to amortise the weight dequantisation)
// Leading dimension of the staged tiles, in halves. A row of TC_K halves is
// 256 bytes, so the eight 16-byte rows one ldmatrix phase reads (and the
// lanes of a staging store, one row each) all fall in the same four banks:
// every fragment load was an 8-way conflict and every scalar staging store
// up to 32-way. Eight halves of padding moves row r by 4r banks. Only shared
// addresses change: the operands, the MMAs and their order are the same, so
// the outputs are bit-identical to the unpadded kernels.
#define TC_KP   (TC_K + 8)

extern "C" __global__ void k_gemm_q4_K_tc(MV_PARAMS, const float *xsc) {
    using namespace nvcuda::wmma;
    const int tid  = threadIdx.x;         // 128 threads = 4 warps
    const int warp = tid >> 5;
    const unsigned row0 = blockIdx.x * TC_ROWS;
    __shared__ __align__(32) __half sh_w[TC_ROWS * TC_KP];   // row-major, ldm = TC_KP
    __shared__ __align__(32) __half sh_x[TC_N * TC_KP];      // col-major (k,t) at [t*TC_KP+k]
    // The epilogue tile ALIASES the weight tile: sh_w is 64*136 halves = 17 KB
    // and sh_c needs TC_ROWS*TC_N floats = 16 KB; their lifetimes are disjoint
    // (weights are dead once the last MMA has run). Separate arrays would push
    // the block past the 48 KB static shared cap at a wide tile.
    float *sh_c = (float *)sh_w;

    fragment<matrix_a, 16, 16, 16, __half, row_major> fa;
    fragment<matrix_b, 16, 16, 16, __half, col_major> fb;
    fragment<accumulator, 16, 16, 16, float> fc[TC_N / 16];
    #pragma unroll
    for (int n = 0; n < TC_N / 16; n++) fill_fragment(fc[n], 0.0f);

    int nb = a.n_in / 256;
    // this thread stages one 64-element segment of one row per K-step:
    // row srow, segment sseg (0 or 1) of the 128-K tile
    int srow = tid >> 1, sseg = tid & 1;

    for (int b = 0; b < nb; b++) {
        #pragma unroll
        for (int koff = 0; koff < 256; koff += TC_K) {
            // ---- stage weights: 64 rows x 128 K, dequantized once ----
            {
                unsigned gr = row0 + srow;
                __half *dst = sh_w + srow * TC_KP + sseg * 64;
                if (gr < (unsigned)a.n_out) {
                    const uchar *blk = wb + a.w_off +
                                       (ulong64)gr * nb * 144 + (ulong64)b * 144;
                    int e0 = koff + sseg * 64;         // segment base element
                    float dd   = f16f(blk);
                    float dmin = f16f(blk + 2);
                    uchar sg0, mg0, sg1, mg1;
                    get_scale_min_k4((e0 >> 5) + 0, blk + 4, &sg0, &mg0);
                    get_scale_min_k4((e0 >> 5) + 1, blk + 4, &sg1, &mg1);
                    float dg0 = dd * (float)sg0, mm0 = dmin * (float)mg0;
                    float dg1 = dd * (float)sg1, mm1 = dmin * (float)mg1;
                    // 64 consecutive elements live in ONE 32-byte quant
                    // segment: bytes b8 carry the low nibbles of elements
                    // 0..31 and the high nibbles of elements 32..63
                    const uint2 *q8 = (const uint2 *)(blk + 16 + (e0 >> 6) * 32);
                    #pragma unroll
                    for (int v = 0; v < 4; v++) {
                        uint2 qv = q8[v];
                        #pragma unroll
                        for (int w = 0; w < 2; w++) {
                            uint bits = w ? qv.y : qv.x;
                            int base = v * 8 + w * 4;
                            uint lo = bits & 0x0F0F0F0Fu;
                            uint hi = (bits >> 4) & 0x0F0F0F0Fu;
                            dst[base + 0]  = __float2half(dg0 * (float)(lo & 0xFF) - mm0);
                            dst[base + 1]  = __float2half(dg0 * (float)((lo >> 8) & 0xFF) - mm0);
                            dst[base + 2]  = __float2half(dg0 * (float)((lo >> 16) & 0xFF) - mm0);
                            dst[base + 3]  = __float2half(dg0 * (float)(lo >> 24) - mm0);
                            dst[base + 32] = __float2half(dg1 * (float)(hi & 0xFF) - mm1);
                            dst[base + 33] = __float2half(dg1 * (float)((hi >> 8) & 0xFF) - mm1);
                            dst[base + 34] = __float2half(dg1 * (float)((hi >> 16) & 0xFF) - mm1);
                            dst[base + 35] = __float2half(dg1 * (float)(hi >> 24) - mm1);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 64; e++) dst[e] = __float2half(0.0f);
                }
            }
            // ---- stage activations: 128 K x TC_N tokens, vectorized ----
            // Each column scaled to fp16's range by its own max|x| (xsc,
            // from k_colabsmax): a model's activation outliers can exceed
            // 65504 (Phi-4-mini requantized to IQ3_S reaches 1.6e5), and an
            // Inf operand is a NaN logit. Scaled back in the epilogue.
            {
                int col = tid / 2, part = tid % 2;
                __half *dst = sh_x + col * TC_KP + part * 64;
                if (col < a.batch) {
                    const float xinv = 16384.0f / xsc[col];
                    const float *xg = x + (ulong64)col * a.xs + b * 256 + koff
                                      + part * 64;
                    #pragma unroll
                    for (int v = 0; v < 16; v++) {
                        float4 xv = *(const float4 *)(xg + v * 4);
                        dst[v * 4 + 0] = __float2half(xv.x * xinv);
                        dst[v * 4 + 1] = __float2half(xv.y * xinv);
                        dst[v * 4 + 2] = __float2half(xv.z * xinv);
                        dst[v * 4 + 3] = __float2half(xv.w * xinv);
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 64; e++) dst[e] = __float2half(0.0f);
                }
            }
            __syncthreads();
            // ---- 8 MMA K-steps over the staged tile ----
            const __half *wt = sh_w + warp * 16 * TC_KP;
            #pragma unroll
            for (int k = 0; k < TC_K; k += 16) {
                load_matrix_sync(fa, wt + k, TC_KP);
                // one staged weight tile, reused across every n-tile: this is
                // the entire point of widening TC_N
                #pragma unroll
                for (int n = 0; n < TC_N / 16; n++) {
                    load_matrix_sync(fb, sh_x + n * 16 * TC_KP + k, TC_KP);
                    mma_sync(fc[n], fa, fb, fc[n]);
                }
            }
            __syncthreads();
        }
    }
    // sh_c aliases sh_w: every warp must be done reading weights first
    __syncthreads();
    #pragma unroll
    for (int n = 0; n < TC_N / 16; n++)
        store_matrix_sync(sh_c + warp * 16 * TC_N + n * 16, fc[n], TC_N,
                          mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < TC_ROWS * TC_N; idx += blockDim.x) {
        int rr = idx / TC_N, tt = idx % TC_N;
        unsigned gr = row0 + rr;
        if (gr < (unsigned)a.n_out && tt < a.batch) {
            float r = sh_c[rr * TC_N + tt] * (xsc[tt] * (1.0f / 16384.0f));
            y[(ulong64)tt * a.ys + gr] = a.has_bias ? r + bias[gr] : r;
        }
    }
}

// ------------------------------------- tensor-core Q8_0 / Q4_0 GEMM twins
// P3 of the moe-gpu-routing spec: the same MMQ-style structure as
// k_gemm_q4_K_tc — a 64-row x 128-K fp16 weight tile dequantized once per
// step by the whole block, a 128-K x 16-token fp16 activation tile, four
// warps of m16n16k16 MMA strips with fp32 accumulation. Per-element weight
// values match the scalar kernels' dequantization exactly, rounded to fp16
// operands. Both were opt-in when written; tc_promoted() in cuda.c now
// lists Q8_0 (2026-08-09) and Q4_0 (2026-08-13) on their make test-tc-tol
// rows, and RUNNER_CUDA_TC=0 pins the scalar path.
//
// Unlike Q4_K (256-element super-blocks, so every K-step is block-aligned),
// these formats have 32-element blocks and real models carry K dims that
// are not 128-multiples (gemma-4-MoE n_ff_exp = 704), so the K loop is
// tail-safe: elements past a.n_in stage as zeros, which the MMA then
// accumulates harmlessly.

// Stage one 64-element segment of one row: two 32-element quant blocks,
// dequantized with the scalar kernels' exact per-element arithmetic.
static __device__ __forceinline__ void tc_stage_q8_0(__half *dst,
                                                     const uchar *rw, int nb,
                                                     int e0, int n_in) {
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        int base = e0 + half * 32;
        if (base >= n_in) {
            #pragma unroll
            for (int j = 0; j < 32; j++) dst[half * 32 + j] = __float2half(0.0f);
            continue;
        }
        const uchar *blk = rw + (ulong64)(base / 32) * 34;
        float d = f16f(blk);
        const signed char *q = (const signed char *)(blk + 2);
        #pragma unroll
        for (int j = 0; j < 32; j++)
            dst[half * 32 + j] = __float2half(d * (float)q[j]);
    }
    (void)nb;
}

static __device__ __forceinline__ void tc_stage_q4_0(__half *dst,
                                                     const uchar *rw, int nb,
                                                     int e0, int n_in) {
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        int base = e0 + half * 32;
        if (base >= n_in) {
            #pragma unroll
            for (int j = 0; j < 32; j++) dst[half * 32 + j] = __float2half(0.0f);
            continue;
        }
        const uchar *blk = rw + (ulong64)(base / 32) * 18;
        float d = f16f(blk);
        const uchar *q = blk + 2;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            dst[half * 32 + j]      = __float2half(d * (float)((int)(q[j] & 0xF) - 8));
            dst[half * 32 + j + 16] = __float2half(d * (float)((int)(q[j] >> 4)  - 8));
        }
    }
    (void)nb;
}

// 32-byte-block twin of k_gemm_q4_K_tc (Q8_0, Q4_0): same 64-row x TC_K fp16
// weight tile, staged through STAGE instead of the q4_K super-block decoder.
//
// FIXED 2026-08-13 — this macro was left at the original TC_N=16 shape when
// TC_N was widened 16 -> 64 in 6cf8c70 (2026-08-08 — NOT 2026-07-29, which is
// the Q4_K promotion date; the correction matters because it sets the exposure
// window: 2026-08-08 to 2026-08-13, and only for a type promoted or forced in
// it — Q8_0 from 2026-08-09, gemma4 Q4_0 from 2026-08-12). It staged 16
// activation columns,
// accumulated a single 16-wide fragment and stored one 16x16 tile, then the
// epilogue wrote sh_c columns 16..batch-1 — never written, so UNINITIALISED
// shared memory — into y. Q8_0 is promoted by default, so the default CUDA
// prefill path produced corrupt logits for every prompt batch above 16 (the
// runner's own default is -b 64). It reproduced as: greedy output identical
// to the scalar path at -b 16, divergent at -b 32 and -b 64.
//
// The tolerance gate did not catch it, and "it was measured before the
// widening" turned out to be the wrong explanation: re-run on 2026-08-13, the
// pre-fix kernel PASSES the teacher-forced gate on phi3 and gemma4 q4_0
// ("BIT-IDENTICAL over 448/820 dispatches") while the same binary diverges in
// free-running greedy at -b 64. The gate ran at n_ctx = n_tok + 8; at a
// production context the block inherits ZEROED shared memory and the
// corruption surfaces. test_tc_tol now carries a free-running arm at ctx 4096
// that fails against this kernel.
// TC_GEMM_BLK is the same kernel for any block size: BLKELEMS elements per
// BLKBYTES-byte block, nb blocks per row, STAGE decoding one 64-element
// segment at element offset e0 of a row. TC_GEMM_32B is its 32-element
// instance (Q8_0, Q4_0, unchanged PTX); the 256-element codebook i-quants
// instantiate it below with their own stagers.
#define TC_GEMM_32B(NAME, STAGE, BLKBYTES) TC_GEMM_BLK_X(NAME, STAGE, BLKBYTES, 32, 1)
#define TC_GEMM_BLK(NAME, STAGE, BLKBYTES, BLKELEMS) TC_GEMM_BLK_X(NAME, STAGE, BLKBYTES, BLKELEMS, 1)
// XSCALED = 1, every tensor-core kernel's form since 2026-09-14: fp16 has
// no room for a model's activation outliers (Phi-4-mini requantized to
// IQ3_S reaches |x| = 1.6e5 at its first position in layer 30, found by the
// non-finite check the review asked for: every logit came out NaN), so
// each token column is staged as x * (2^14 / max|x|) and the product is
// scaled back in the epilogue. The per-column maxima arrive in the trailing
// parameter (k_colabsmax fills them right before the launch). XSCALED = 0
// is the previous unscaled form, kept for reference and unused.
#define TC_XPARAM_0
#define TC_XPARAM_1 , const float *xsc
#define TC_XSCALE_STAGE_0(col) const float xinv = 1.0f;
#define TC_XSCALE_STAGE_1(col) const float xinv = 16384.0f / xsc[col];
#define TC_XSCALE_OUT_0(tt) const float xmul = 1.0f;
#define TC_XSCALE_OUT_1(tt) const float xmul = xsc[tt] * (1.0f / 16384.0f);
#define TC_GEMM_BLK_X(NAME, STAGE, BLKBYTES, BLKELEMS, XSCALED)                \
extern "C" __global__ void NAME(MV_PARAMS TC_XPARAM_##XSCALED) {               \
    using namespace nvcuda::wmma;                                              \
    const int tid  = threadIdx.x;                                              \
    const int warp = tid >> 5;                                                 \
    const unsigned row0 = blockIdx.x * TC_ROWS;                                \
    __shared__ __align__(32) __half sh_w[TC_ROWS * TC_KP];                     \
    __shared__ __align__(32) __half sh_x[TC_N * TC_KP];                        \
    /* the epilogue tile aliases the weight tile (dead after the last MMA, */  \
    /* which the loop's closing barrier orders), as in k_gemm_q4_K_tc      */  \
    float *sh_c = (float *)sh_w;                                               \
    fragment<matrix_a, 16, 16, 16, __half, row_major> fa;                      \
    fragment<matrix_b, 16, 16, 16, __half, col_major> fb;                      \
    fragment<accumulator, 16, 16, 16, float> fc[TC_N / 16];                    \
    _Pragma("unroll")                                                          \
    for (int n = 0; n < TC_N / 16; n++) fill_fragment(fc[n], 0.0f);            \
    int nb = a.n_in / BLKELEMS;                                                \
    int srow = tid >> 1, sseg = tid & 1;                                       \
    for (int ks = 0; ks < a.n_in; ks += TC_K) {                                \
        {                                                                      \
            unsigned gr = row0 + srow;                                         \
            __half *dst = sh_w + srow * TC_KP + sseg * 64;                     \
            if (gr < (unsigned)a.n_out) {                                      \
                const uchar *rw = wb + a.w_off +                               \
                                  (ulong64)gr * nb * BLKBYTES;                 \
                STAGE(dst, rw, nb, ks + sseg * 64, a.n_in);                    \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int e = 0; e < 64; e++) dst[e] = __float2half(0.0f);      \
            }                                                                  \
        }                                                                      \
        {                                                                      \
            /* TC_N columns x TC_K elements with 128 threads: two 64-element */\
            /* halves per thread, guarded at 32-element granularity because  */\
            /* n_in is a 32-multiple (quant blocks) but need not be a        */\
            /* 64-multiple — a 64-wide part can straddle the end of the row. */\
            int col = tid >> 1, part = tid & 1;                                \
            __half *dst = sh_x + col * TC_KP + part * 64;                      \
            TC_XSCALE_STAGE_##XSCALED(col < a.batch ? col : 0)                 \
            _Pragma("unroll")                                                  \
            for (int h = 0; h < 2; h++) {                                      \
                __half *d2 = dst + h * 32;                                     \
                int e0 = ks + part * 64 + h * 32;                              \
                if (col < a.batch && e0 < a.n_in) {                            \
                    const float *xg = x + (ulong64)col * a.xs + e0;            \
                    _Pragma("unroll")                                          \
                    for (int v = 0; v < 8; v++) {                              \
                        float4 xv = *(const float4 *)(xg + v * 4);             \
                        d2[v * 4 + 0] = __float2half(xv.x * xinv);             \
                        d2[v * 4 + 1] = __float2half(xv.y * xinv);             \
                        d2[v * 4 + 2] = __float2half(xv.z * xinv);             \
                        d2[v * 4 + 3] = __float2half(xv.w * xinv);             \
                    }                                                          \
                } else {                                                       \
                    _Pragma("unroll")                                          \
                    for (int e = 0; e < 32; e++) d2[e] = __float2half(0.0f);   \
                }                                                              \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
        const __half *wt = sh_w + warp * 16 * TC_KP;                           \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < TC_K; k += 16) {                                   \
            load_matrix_sync(fa, wt + k, TC_KP);                               \
            _Pragma("unroll")                                                  \
            for (int n = 0; n < TC_N / 16; n++) {                              \
                load_matrix_sync(fb, sh_x + n * 16 * TC_KP + k, TC_KP);        \
                mma_sync(fc[n], fa, fb, fc[n]);                                \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int n = 0; n < TC_N / 16; n++)                                        \
        store_matrix_sync(sh_c + warp * 16 * TC_N + n * 16, fc[n], TC_N,       \
                          mem_row_major);                                      \
    __syncthreads();                                                           \
    for (int idx = tid; idx < TC_ROWS * TC_N; idx += blockDim.x) {             \
        int rr = idx / TC_N, tt = idx % TC_N;                                  \
        unsigned gr = row0 + rr;                                               \
        if (gr < (unsigned)a.n_out && tt < a.batch) {                          \
            TC_XSCALE_OUT_##XSCALED(tt)                                        \
            float r = sh_c[rr * TC_N + tt] * xmul;                             \
            y[(ulong64)tt * a.ys + gr] = a.has_bias ? r + bias[gr] : r;        \
        }                                                                      \
    }                                                                          \
}

// per-column max|x| over n_in elements of each of `batch` columns (stride
// xs), for the XSCALED kernels; a zero (or vanishing) column scales by 1.
// One block per column, 256 threads.
extern "C" __global__ void k_colabsmax(const float *x, float *out, int n_in,
                                       int xs, int batch) {
    __shared__ float red[256];
    int col = blockIdx.x, tid = threadIdx.x;
    if (col >= batch) return;
    const float *xc = x + (ulong64)col * xs;
    float m = 0.0f;
    for (int i = tid; i < n_in; i += blockDim.x) m = fmaxf(m, fabsf(xc[i]));
    red[tid] = m;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    if (tid == 0) out[col] = red[0] > 1e-30f ? red[0] : 1.0f;   /* a tiny max would overflow 2^14 / max */
}

TC_GEMM_32B(k_gemm_q8_0_tc, tc_stage_q8_0, 34)
TC_GEMM_32B(k_gemm_q4_0_tc, tc_stage_q4_0, 18)

// Q4_K decode GEMV: lane-per-element coalesced variant of k_mv_q4_K. Lane l
// owns the 8 elements [l*8, l*8+8), reusing the exact per-element weight
// geometry of the scalar Q4_K prefill GEMM (which passed identity
// empirically; retired in R18.8.11) -> group l/4,
// quant segment l/8, byte offset (l&3)*8, lower nibble iff group even. x is
// read from global (single decode column, small + L1-cached); the 128-byte
// quant region of each block is read coalesced across the warp. Reduction is
// reordered vs k_mv_q4_K -> identity is verified empirically.
// v2 (decode-bandwidth pass): same lane-per-8-elements geometry, but the 8
// quant bytes arrive as one aligned uint2 (blk+16 + ji*32 + bbase is 8-aligned
// within the 144-byte block) and the 8 x elements as two aligned float4s. The
// per-group affine is factored out — s += dg*sum(nib*x) - mmg*sum(x) — so the
// inner 8 elements are pure FMAs on unpacked nibbles. Per-element weights are
// unchanged from v1; only load shape and summation order differ, so identity
// vs CPU stays empirically gated by kernel-verify.
static __device__ __forceinline__ void k_gemv_q4_K_row(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 144;
    int g     = (int)(lane >> 2);         // scale/min group 0..7
    int ji    = (int)(lane >> 3);         // 32-byte quant segment 0..3
    int sh    = ((((int)lane >> 2) & 1) == 0) ? 0 : 4;   // low or high nibble
    int bbase = ((int)lane & 3) * 8;      // byte offset within the segment
    float s = 0;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 144;
        float dd   = f16f(blk);
        float dmin = f16f(blk + 2);
        uchar sg, mg;
        get_scale_min_k4(g, blk + 4, &sg, &mg);
        float dg = dd * (float)sg, mmg = dmin * (float)mg;
        uint2 qv = *(const uint2 *)(blk + 16 + ji * 32 + bbase);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        uint v0 = (qv.x >> sh) & 0x0F0F0F0Fu, v1 = (qv.y >> sh) & 0x0F0F0F0Fu;
        float t  = (float)(v0 & 0xFF)         * x0.x
                 + (float)((v0 >>  8) & 0xFF) * x0.y
                 + (float)((v0 >> 16) & 0xFF) * x0.z
                 + (float)((v0 >> 24)       ) * x0.w
                 + (float)(v1 & 0xFF)         * x1.x
                 + (float)((v1 >>  8) & 0xFF) * x1.y
                 + (float)((v1 >> 16) & 0xFF) * x1.z
                 + (float)((v1 >> 24)       ) * x1.w;
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        s += dg * t - mmg * sx;
    }
    MV_TAIL;
}

extern "C" __global__ void k_gemv_q4_K(MV_PARAMS) {
    k_gemv_q4_K_row(wb, x, y, a, bias);
}

extern "C" __global__ void k_mv_q5_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 176;
    float s = 0;
    for (int b = lane; b < nb; b += 32) {
        const uchar *blk = rw + (ulong64)b * 176;
        float d    = f16f(blk);
        float dmin = f16f(blk + 2);
        const uchar *sc = blk + 4;
        const uchar *qh = blk + 16;
        const uchar *q  = blk + 48;
        const float *xp = x + b * 256;
        int is = 0;
        uchar u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uchar s1, m1, s2, m2;
            get_scale_min_k4(is + 0, sc, &s1, &m1);
            get_scale_min_k4(is + 1, sc, &s2, &m2);
            float d1 = d * s1, mm1 = dmin * m1;
            float d2 = d * s2, mm2 = dmin * m2;
            for (int l = 0; l < 32; l++) {
                s += (d1 * (float)((q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1) * xp[l];
                s += (d2 * (float)((q[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - mm2) * xp[l + 32];
            }
            q += 32; is += 2; xp += 64; u1 <<= 2; u2 <<= 2;
        }
    }
    MV_TAIL;
}

// Q5_K decode GEMV: Q4_K's lane-per-element geometry with Q5_K's extra high
// bit. Lane l owns eight consecutive elements in scale/min group l/4. The
// nibble comes from quant segment l/8 and the fifth bit is bit l/4 of qh.
// A warp therefore processes each 256-element block cooperatively, coalescing
// the 128-byte qs region and 32-byte qh region instead of reading 176-byte-
// strided blocks across lanes.
// v2 (decode-bandwidth pass): the Q4_K v2 load shape — one aligned uint2 for
// the 8 nibbles, one aligned uint2 for the 8 qh bytes (blk+16+bbase is
// 8-aligned in the 176-byte block), two float4 x loads, and the factored
// s += dg*sum(qv*x) - mmg*sum(x). Weights per element unchanged; identity vs
// CPU empirically gated by kernel-verify as before.
// Q3_K decode GEMV in the k_gemv_q5_K geometry: lane owns 8 consecutive
// elements of each 256-block, so a 32-lane warp covers the block in one pass
// with coalesced x loads. Element e's rules from k_mv_q3_K: half = e/128,
// j = (e%128)/32 (shift 2j, high-bit mask 1<<(4*half+j)), byte l = e%32 of
// qs + 32*half, scale index 8*half + 2j + (l >= 16); value
// ((q >> shift) & 3) - (hbit ? 0 : 4), times d_all * (scale - 32).
// A Q3_K block is 110 bytes, so block k starts at 6k mod 8: only every
// fourth block is 8-byte aligned and an 8-byte load faults on the rest (a
// misaligned-address error, sticky for the context). The 8 quant and 8
// high-mask bytes a lane takes are read as four 16-bit words instead (every
// block offset is even); the same bytes, so the same values.
static __device__ __forceinline__ uint2 ld8_a2(const uchar *p) {
    const unsigned short *h = (const unsigned short *)p;
    return make_uint2((uint)h[0] | ((uint)h[1] << 16), (uint)h[2] | ((uint)h[3] << 16));
}
extern "C" __global__ void k_gemv_q3_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 110;
    int half  = (int)(lane >> 4);
    int j     = (int)(lane >> 2) & 3;
    int lseg  = ((int)lane & 3) * 8;
    int shift = 2 * j, hsh = 4 * half + j;
    int sidx  = 8 * half + 2 * j + (lseg >= 16 ? 1 : 0);
    float s = 0;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 110;
        Q3K_UNPACK_SCALES;
        float dl = d_all * (float)(q3scales[sidx] - 32);
        uint2 qv = ld8_a2(qbase + 32 * half + lseg);
        uint2 hv = ld8_a2(hm + lseg);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        uint v0 = (qv.x >> shift) & 0x03030303u, v1 = (qv.y >> shift) & 0x03030303u;
        uint h0 = (hv.x >> hsh) & 0x01010101u,  h1 = (hv.y >> hsh) & 0x01010101u;
        // value = q + 4*hbit - 4
        float t = ((float)(v0 & 0xFF)         + 4.0f * (float)(h0 & 0xFF)         - 4.0f) * x0.x
                + ((float)((v0 >>  8) & 0xFF) + 4.0f * (float)((h0 >>  8) & 0xFF) - 4.0f) * x0.y
                + ((float)((v0 >> 16) & 0xFF) + 4.0f * (float)((h0 >> 16) & 0xFF) - 4.0f) * x0.z
                + ((float)((v0 >> 24)       ) + 4.0f * (float)((h0 >> 24)       ) - 4.0f) * x0.w
                + ((float)(v1 & 0xFF)         + 4.0f * (float)(h1 & 0xFF)         - 4.0f) * x1.x
                + ((float)((v1 >>  8) & 0xFF) + 4.0f * (float)((h1 >>  8) & 0xFF) - 4.0f) * x1.y
                + ((float)((v1 >> 16) & 0xFF) + 4.0f * (float)((h1 >> 16) & 0xFF) - 4.0f) * x1.z
                + ((float)((v1 >> 24)       ) + 4.0f * (float)((h1 >> 24)       ) - 4.0f) * x1.w;
        s += dl * t;
    }
    MV_TAIL;
}

static __device__ __forceinline__ void k_gemv_q5_K_row(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 176;
    int g     = (int)(lane >> 2);         // scale/min group 0..7
    int ji    = (int)(lane >> 3);         // 32-byte quant segment 0..3
    int sh    = ((((int)lane >> 2) & 1) == 0) ? 0 : 4;
    int bbase = ((int)lane & 3) * 8;      // byte offset within segment/qh
    int hshift = g;                       // qh bit for this group
    float s = 0;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 176;
        uint2 h01 = *(const uint2 *)blk, h23 = *(const uint2 *)(blk + 8);
        unsigned short hd = (unsigned short)(h01.x & 0xFFFFu), hm = (unsigned short)(h01.x >> 16);
        float dd = __half2float(*(const __half *)&hd), dmin = __half2float(*(const __half *)&hm);
        int i4 = 8 * (g & 3);
        uint sg = (g < 4) ? ((h01.y >> i4) & 63u)
                          : (((h23.y >> i4) & 0xFu) | ((((h01.y >> i4) >> 6) & 3u) << 4));
        uint mg = (g < 4) ? ((h23.x >> i4) & 63u)
                          : ((((h23.y >> i4) >> 4) & 0xFu) | ((((h23.x >> i4) >> 6) & 3u) << 4));
        float dg = dd * (float)sg, mmg = dmin * (float)mg;
        uint2 qv = *(const uint2 *)(blk + 48 + ji * 32 + bbase);
        uint2 hv = *(const uint2 *)(blk + 16 + bbase);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        uint v0 = (qv.x >> sh) & 0x0F0F0F0Fu, v1 = (qv.y >> sh) & 0x0F0F0F0Fu;
        // fifth bit: bit `g` of each qh byte, moved to value 16
        uint h0 = ((hv.x >> hshift) & 0x01010101u) << 4;
        uint h1 = ((hv.y >> hshift) & 0x01010101u) << 4;
        v0 += h0; v1 += h1;
        float t  = (float)(v0 & 0xFF)         * x0.x
                 + (float)((v0 >>  8) & 0xFF) * x0.y
                 + (float)((v0 >> 16) & 0xFF) * x0.z
                 + (float)((v0 >> 24)       ) * x0.w
                 + (float)(v1 & 0xFF)         * x1.x
                 + (float)((v1 >>  8) & 0xFF) * x1.y
                 + (float)((v1 >> 16) & 0xFF) * x1.z
                 + (float)((v1 >> 24)       ) * x1.w;
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        s += dg * t - mmg * sx;
    }
    MV_TAIL;
}

extern "C" __global__ void k_gemv_q5_K(MV_PARAMS) {
    k_gemv_q5_K_row(wb, x, y, a, bias);
}

extern "C" __global__ void k_mv_q6_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 210;
    float s = 0;
    for (int b = lane; b < nb; b += 32) {
        const uchar *blk = rw + (ulong64)b * 210;
        const uchar *ql = blk;
        const uchar *qh = blk + 128;
        const signed char *sc = (const signed char *)(blk + 192);
        float d = f16f(blk + 208);
        const float *xp = x + b * 256;
        for (int half_i = 0; half_i < 2; half_i++) {
            float t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int l = 0; l < 32; l++) {
                int is = (l / 16) & 1;
                int q1 = (int)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                t[is * 4 + 0] += q1 * xp[l];
                t[is * 4 + 1] += q2 * xp[l + 32];
                t[is * 4 + 2] += q3 * xp[l + 64];
                t[is * 4 + 3] += q4 * xp[l + 96];
            }
            s += d * (sc[0] * t[0] + sc[2] * t[1] + sc[4] * t[2] + sc[6] * t[3] +
                      sc[1] * t[4] + sc[3] * t[5] + sc[5] * t[6] + sc[7] * t[7]);
            ql += 64; qh += 32; sc += 8; xp += 128;
        }
    }
    MV_TAIL;
}

// Q6_K decode GEMV: lane-per-element coalesced variant of k_mv_q6_K. The
// generic k_mv_q6_K maps one lane to a whole 210-byte block, so consecutive
// lanes read 210-byte-strided addresses (uncoalesced). This variant makes the
// warp process each block cooperatively: lane l owns the four sub-positions
// {l, l+32, l+64, l+96} within each of the block's two 128-element halves (8
// elements total). Then ql[l]/ql[l+32]/qh[l] each read 32 consecutive bytes
// across the warp -> coalesced. Per-element weight d*sc[base+is]*q matches
// k_mv_q6_K exactly; only the k-reduction is reordered (per-lane partials +
// one warp_sum), so identity is verified empirically by kernel-verify.
// v2 (decode-bandwidth pass): same cooperative geometry — the per-lane loads
// already coalesce across the warp — but two blocks per iteration with
// independent accumulators so twice as many loads are in flight per loop trip
// (the 210-byte stride is only 2-aligned, so wider per-lane loads are not
// available). Identity vs CPU stays empirically gated by kernel-verify.
static __device__ __forceinline__ float q6k_block_dot(const uchar *blk,
                                                      const float *xb,
                                                      int lane, int is) {
    float d = f16f(blk + 208);
    float acc = 0;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        const uchar *ql = blk + half * 64;
        const uchar *qh = blk + 128 + half * 32;
        const signed char *sc = (const signed char *)(blk + 192) + half * 8;
        int q1 = (int)((ql[lane]      & 0xF) | (((qh[lane] >> 0) & 3) << 4)) - 32;
        int q2 = (int)((ql[lane + 32] & 0xF) | (((qh[lane] >> 2) & 3) << 4)) - 32;
        int q3 = (int)((ql[lane]      >> 4)  | (((qh[lane] >> 4) & 3) << 4)) - 32;
        int q4 = (int)((ql[lane + 32] >> 4)  | (((qh[lane] >> 6) & 3) << 4)) - 32;
        const float *xp = xb + half * 128;
        acc += d * ((float)(sc[0 + is] * q1) * xp[lane] +
                    (float)(sc[2 + is] * q2) * xp[lane + 32] +
                    (float)(sc[4 + is] * q3) * xp[lane + 64] +
                    (float)(sc[6 + is] * q4) * xp[lane + 96]);
    }
    return acc;
}

static __device__ __forceinline__ void k_gemv_q6_K_row(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 210;
    int is = (int)(lane >> 4);          // (lane/16)&1 for lane 0..31 -> 0 or 1
    float s0 = 0, s1 = 0;
    int b2 = nb & ~1;
    for (int b = 0; b < b2; b += 2) {
        s0 += q6k_block_dot(rw + (ulong64)b * 210,       x + (ulong64)b * 256,
                            (int)lane, is);
        s1 += q6k_block_dot(rw + (ulong64)(b + 1) * 210, x + (ulong64)(b + 1) * 256,
                            (int)lane, is);
    }
    if (b2 < nb)
        s0 += q6k_block_dot(rw + (ulong64)b2 * 210, x + (ulong64)b2 * 256,
                            (int)lane, is);
    float s = s0 + s1;
    MV_TAIL;
}

extern "C" __global__ void k_gemv_q6_K(MV_PARAMS) {
    k_gemv_q6_K_row(wb, x, y, a, bias);
}


// ---------------------------------------------------------------------------
// Transposed matvec for training (adaptation D8): dx[t][i] += sum_j W[j][i] *
// dy[t][j], computed as the EXACT fmaf chain the CPU trainer runs — the
// accumulator STARTS from dx's incoming value, j advances serially per output
// element, and a zero dy[j] is skipped before the fmaf exactly as the CPU
// path skips it. One thread per output element i and one grid row per
// position t: outputs are independent, the serial-j reduction order is
// fixed, so the result is deterministic and
// byte-comparable against the CPU chain. Adjacent threads read adjacent
// elements of each weight row (coalesced) and share the row's block headers
// through L2. Reuses mv_args: x = dy [batch][xs], y = dx in-out [batch][ys].

#define MVT_HEAD \
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); \
    if (i >= a.n_in) return; \
    (void)bias;

// Positions are the grid's second dimension (D8 slice 4). Every dx[t][i]
// starts from its own incoming value and advances j serially, so the t
// iterations touch disjoint outputs and depend on nothing the other t's
// write: spreading them over blocks cannot move a bit, and the strided
// form stays correct for ANY gridDim.y, including the 1 the pre-slice-4
// host used. What it buys is occupancy — a projection with n_in 1536 is
// six 256-thread blocks, six of the 3070's 46 SMs, until t widens it.
#define MVT_T_LOOP \
    for (int t = (int)blockIdx.y; t < a.batch; t += (int)gridDim.y)

// ---------------------------------------------------------------------------
// Canonical-order forward matvec (R8.7.1 slice 1): y[row] = dot(W[row], x)
// computed in EXACTLY the association `vec_dot` uses under
// RUNNER_CANON_KERNELS, so the device result is bit-identical to the host's
// rather than merely close.
//
// Why this is not the usual determinism trade. The published cost of
// deterministic GPU inference is batch-invariant kernels, which give up
// tiling and split reductions and lose most of the throughput. This gives up
// neither: the canonical order is ALREADY an eight-lane tree, so the shape
// the CPU must use for cross-ISA bit-exactness is a shape a warp runs
// natively. Eight lanes hold the eight accumulators and three shuffles are
// canon_tree8:
//
//     c[l] = acc[l] + acc[l+4]      shfl_down 4   (l < 4)
//     d0   = c0 + c2, d1 = c1 + c3  shfl_down 2
//     out  = d0 + d1                shfl_down 1
//
// which is that function's association written out, not an approximation of
// it. Lane l reads element l of each eight-wide group, so the eight lanes of
// a row read 32 contiguous bytes: coalesced, and every weight byte is read
// once.
//
// The tail (n not a multiple of the group) is summed by lane 0 alone, in
// ascending order with `+` rather than fma, because that is what the scalar
// tail does after the tree.

#define CANON_LANES 8

// the three-step reduction, in canon_tree8's exact association
static __device__ __forceinline__ float canon_tree8_warp(float v) {
    float c = v + __shfl_down_sync(0xffffffffu, v, 4, CANON_LANES);
    float d = c + __shfl_down_sync(0xffffffffu, c, 2, CANON_LANES);
    return d + __shfl_down_sync(0xffffffffu, d, 1, CANON_LANES);
}

#define CANON_HEAD(ROWBYTES) \
    int lane = (int)(threadIdx.x & (CANON_LANES - 1)); \
    int row  = (int)((blockIdx.x * blockDim.x + threadIdx.x) / CANON_LANES); \
    if (row >= n_out) return; \
    const uchar *rw = wb + w_off + (ulong64)row * (ulong64)(ROWBYTES);

// canon_dot_q8_0: per 32-element block, lane l takes elements l, 8+l, 16+l,
// 24+l -- a multiply then three fmaf -- and the block scale folds in with a
// fourth fmaf into the lane accumulator.
extern "C" __global__ void k_mvcanon_q8_0(const uchar *wb, const float *x,
                                          float *y, int n_in, int n_out,
                                          ulong64 w_off, int row_bytes) {
    CANON_HEAD(row_bytes);
    int nb = n_in / 32;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 34;
        float d = f16f(blk);
        const signed char *q = (const signed char *)(blk + 2);
        const float *xp = x + b * 32;
        float t = (float)q[lane] * xp[lane];
        t = fmaf((float)q[8 + lane],  xp[8 + lane],  t);
        t = fmaf((float)q[16 + lane], xp[16 + lane], t);
        t = fmaf((float)q[24 + lane], xp[24 + lane], t);
        acc = fmaf(d, t, acc);
    }
    float s = canon_tree8_warp(acc);
    if (lane == 0) y[row] = s;
}

// canon_dot_f32: four accumulators over a 32-element stride, combined as
// (a+b) + (c+d) per lane before the tree, then a scalar tail, rounded twice
// as the canonical build's host does (-ffp-contract=off): nvcc would fuse a
// plain s += w * x.
extern "C" __global__ void k_mvcanon_f32(const uchar *wb, const float *x,
                                         float *y, int n_in, int n_out,
                                         ulong64 w_off, int row_bytes) {
    CANON_HEAD(row_bytes);
    const float *w = (const float *)rw;
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
    int i = 0;
    for (; i + 32 <= n_in; i += 32) {
        a = fmaf(w[i + lane],      x[i + lane],      a);
        b = fmaf(w[i + 8 + lane],  x[i + 8 + lane],  b);
        c = fmaf(w[i + 16 + lane], x[i + 16 + lane], c);
        d = fmaf(w[i + 24 + lane], x[i + 24 + lane], d);
    }
    float ab = a + b, cd = c + d;
    float s = canon_tree8_warp(ab + cd);
    if (lane == 0) {
        for (int j = i; j < n_in; j++) s = __fadd_rn(s, __fmul_rn(w[j], x[j]));
        y[row] = s;
    }
}

// canon_dot_f16: two accumulators over a 16-element stride, a+b per lane
// before the tree, then a scalar tail, rounded twice like canon_dot_f32's.
extern "C" __global__ void k_mvcanon_f16(const uchar *wb, const float *x,
                                         float *y, int n_in, int n_out,
                                         ulong64 w_off, int row_bytes) {
    CANON_HEAD(row_bytes);
    float a = 0.0f, b = 0.0f;
    int i = 0;
    for (; i + 16 <= n_in; i += 16) {
        a = fmaf(f16f(rw + (ulong64)(i + lane) * 2),     x[i + lane],     a);
        b = fmaf(f16f(rw + (ulong64)(i + 8 + lane) * 2), x[i + 8 + lane], b);
    }
    float s = canon_tree8_warp(a + b);
    if (lane == 0) {
        for (int j = i; j < n_in; j++)
            s = __fadd_rn(s, __fmul_rn(f16f(rw + (ulong64)j * 2), x[j]));
        y[row] = s;
    }
}

// R12.1b: Q4_0, Q4_K, Q5_K and Q6_K in the association quants.c's canonical
// section writes out (each type's AVX2 kernel shape). Lane l takes the
// elements congruent to l mod 8 of each group; every product that meets an
// addition outside an explicit fmaf is spelled __fmul_rn / __fadd_rn, so
// nvcc's default contraction (--fmad=true) cannot fuse what the CPU rounds
// twice.

// canon_tree8's association on every lane of the eight (an xor butterfly:
// IEEE addition is commutative, so the partner lanes compute the same sums)
static __device__ __forceinline__ float canon_tree8_all(float v) {
    float c = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4, CANON_LANES));
    float d = __fadd_rn(c, __shfl_xor_sync(0xffffffffu, c, 2, CANON_LANES));
    return __fadd_rn(d, __shfl_xor_sync(0xffffffffu, d, 1, CANON_LANES));
}

// get_scale_min_k4 (quants.c), the 6-bit scale and min pair j of eight
static __device__ __forceinline__ void canon_scale_min_k4(int j, const uchar *q, int *d, int *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// canon_dot_q4_0: Q8_0's tree on the nibbles less 8; element j < 16 is the
// low nibble of qs[j], j >= 16 the high one of qs[j - 16]
extern "C" __global__ void k_mvcanon_q4_0(const uchar *wb, const float *x,
                                          float *y, int n_in, int n_out,
                                          ulong64 w_off, int row_bytes) {
    CANON_HEAD(row_bytes);
    int nb = n_in / 32;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 18;
        float d = f16f(blk);
        const uchar *q = blk + 2;
        const float *xp = x + b * 32;
        float t = __fmul_rn((float)((q[lane] & 0xF) - 8), xp[lane]);
        t = fmaf((float)((q[8 + lane] & 0xF) - 8), xp[8 + lane],  t);
        t = fmaf((float)((q[lane] >> 4) - 8),      xp[16 + lane], t);
        t = fmaf((float)((q[8 + lane] >> 4) - 8),  xp[24 + lane], t);
        acc = fmaf(d, t, acc);
    }
    float s = canon_tree8_warp(acc);
    if (lane == 0) y[row] = s;
}

// canon_dot_q4_K / q5_K: per 64 weights two 32-weight sub-blocks; lane l's
// sums over l, l+8, l+16, l+24 of each, fused from +0; acc by d*sc; the min
// term from each sub-block's tree-summed x, kept on every lane, subtracted
// after the tree. qh_off < 0: Q4_K, no fifth bit.
static __device__ __forceinline__ float canon_k4_row(const uchar *rw, const float *x, int n_in, int lane,
                                                     int sblk, int qs_off, int qh_off) {
    float acc = 0.0f, msum = 0.0f;
    for (int i = 0; i < n_in / 256; i++) {
        const uchar *blk = rw + (ulong64)i * (ulong64)sblk;
        float d = f16f(blk), dmin = f16f(blk + 2);
        const uchar *sc6 = blk + 4, *q = blk + qs_off, *qh = qh_off >= 0 ? blk + qh_off : 0;
        const float *xp = x + i * 256;
        int u1 = 1, u2 = 2;
        for (int g = 0; g < 4; g++) {
            int sc, mn;
            canon_scale_min_k4(2 * g, sc6, &sc, &mn);
            float d1 = __fmul_rn(d, (float)sc), m1 = __fmul_rn(dmin, (float)mn);
            canon_scale_min_k4(2 * g + 1, sc6, &sc, &mn);
            float d2 = __fmul_rn(d, (float)sc), m2 = __fmul_rn(dmin, (float)mn);
            const uchar *qg = q + 32 * g;
            const float *x1 = xp + 64 * g, *x2 = xp + 64 * g + 32;
            float t1 = 0.0f, t2 = 0.0f;
            for (int k = 0; k < 4; k++) {
                int p = 8 * k + lane;
                int lo = qg[p] & 0xF, hi = qg[p] >> 4;
                if (qh) { lo += (qh[p] & u1) ? 16 : 0; hi += (qh[p] & u2) ? 16 : 0; }
                t1 = fmaf((float)lo, x1[p], t1);
                t2 = fmaf((float)hi, x2[p], t2);
            }
            float s1 = __fadd_rn(__fadd_rn(0.0f, __fadd_rn(x1[lane], x1[8 + lane])),
                                 __fadd_rn(x1[16 + lane], x1[24 + lane]));
            float s2 = __fadd_rn(__fadd_rn(0.0f, __fadd_rn(x2[lane], x2[8 + lane])),
                                 __fadd_rn(x2[16 + lane], x2[24 + lane]));
            float sx1 = canon_tree8_all(s1), sx2 = canon_tree8_all(s2);
            acc = fmaf(d1, t1, acc);
            acc = fmaf(d2, t2, acc);
            msum = __fadd_rn(msum, __fadd_rn(__fmul_rn(m1, sx1), __fmul_rn(m2, sx2)));
            u1 <<= 2; u2 <<= 2;
        }
    }
    float s = canon_tree8_warp(acc);
    return __fsub_rn(s, msum);
}
extern "C" __global__ void k_mvcanon_q4_K(const uchar *wb, const float *x,
                                          float *y, int n_in, int n_out,
                                          ulong64 w_off, int row_bytes) {
    CANON_HEAD(row_bytes);
    float s = canon_k4_row(rw, x, n_in, lane, 144, 16, -1);
    if (lane == 0) y[row] = s;
}
extern "C" __global__ void k_mvcanon_q5_K(const uchar *wb, const float *x,
                                          float *y, int n_in, int n_out,
                                          ulong64 w_off, int row_bytes) {
    CANON_HEAD(row_bytes);
    float s = canon_k4_row(rw, x, n_in, lane, 176, 48, 16);
    if (lane == 0) y[row] = s;
}

// canon_dot_q6_K: per 16 weights a product then one fmaf; per 128-weight
// half, two 16-steps of the four 32-apart quarters, scaled in order by d*sc
extern "C" __global__ void k_mvcanon_q6_K(const uchar *wb, const float *x,
                                          float *y, int n_in, int n_out,
                                          ulong64 w_off, int row_bytes) {
    CANON_HEAD(row_bytes);
    float acc = 0.0f;
    for (int i = 0; i < n_in / 256; i++) {
        const uchar *blk = rw + (ulong64)i * 210;
        const uchar *ql = blk, *qh = blk + 128;
        const signed char *sc = (const signed char *)(blk + 192);
        float d = f16f(blk + 208);
        const float *xp = x + i * 256;
        for (int h = 0; h < 2; h++) {
            for (int base = 0; base < 32; base += 16) {
                for (int k = 0; k < 4; k++) {
                    float v[2];
                    for (int e = 0; e < 2; e++) {
                        int p = base + 8 * e + lane;
                        int lq = ql[64 * h + p + ((k & 1) ? 32 : 0)];
                        int nib = k < 2 ? (lq & 0xF) : (lq >> 4);
                        int hb = (qh[32 * h + p] >> (2 * k)) & 3;
                        v[e] = (float)((nib | (hb << 4)) - 32);
                    }
                    const float *xk = xp + 128 * h + 32 * k + base;
                    float a = __fmul_rn(v[0], xk[lane]);
                    a = fmaf(v[1], xk[8 + lane], a);
                    float ds = __fmul_rn(d, (float)sc[8 * h + 2 * k + base / 16]);
                    acc = fmaf(ds, a, acc);
                }
            }
        }
    }
    float s = canon_tree8_warp(acc);
    if (lane == 0) y[row] = s;
}

// ---------------------------------------------------------------------------
// LoRA at inference on the device (adaptation D2 on CUDA, R8.7.2):
// y[b][j] += scale * sum_k B[j][k] * (sum_i A[k][i] * x[b][i]).
//
// Two launches rather than one fused kernel: the inner projection is r
// reductions over n_in and the outer is n_out independent dot products over
// r, so their natural grids have nothing in common. A and B are F32 (the
// adapter loader converts F16/BF16 at load), and the rank is bounded by
// LORA_R_MAX, which is what lets the second kernel stage the whole inner
// vector in static shared memory.
//
// This is not the CPU hook's arithmetic: the reduction below is a warp tree
// where the CPU walks a serial fmaf chain. That difference is the ordinary
// CPU/GPU one and is bounded by the same merged-reference gate the CPU hook
// answers to. What IS exact either way: a zero B, or a zero scale,
// contributes fmaf(scale, 0, y) == y, so an unadapted answer stays
// bit-for-bit unadapted.

#define LORA_R_MAX_DEV 512   // keep in sync with LORA_R_MAX in model.c

// t[b][k] = sum_i A[k][i] * x[b][i]; one 128-thread block per (k, position)
extern "C" __global__ void k_lora_a(const float *A, const float *x, float *t,
                                    int n_in, int r, int xs) {
    int k = (int)blockIdx.x, b = (int)blockIdx.y;
    const float *ar = A + (ulong64)k * n_in;
    const float *xr = x + (ulong64)b * xs;
    float s = 0.0f;
    for (int i = (int)threadIdx.x; i < n_in; i += (int)blockDim.x)
        s = fmaf(ar[i], xr[i], s);
    __shared__ float part[4];
    s = warp_sum(s);
    unsigned lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) part[w] = s;
    __syncthreads();
    if (threadIdx.x == 0)
        t[(ulong64)b * r + k] = (part[0] + part[1]) + (part[2] + part[3]);
}

// y[b][j] += scale * sum_k B[j][k] * t[b][k]; one thread per output element
extern "C" __global__ void k_lora_b(const float *B, const float *t, float *y,
                                    int n_out, int r, int ys, float scale) {
    __shared__ float ts[LORA_R_MAX_DEV];
    int b = (int)blockIdx.y;
    for (int k = (int)threadIdx.x; k < r; k += (int)blockDim.x)
        ts[k] = t[(ulong64)b * r + k];
    __syncthreads();
    int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= n_out) return;
    const float *br = B + (ulong64)j * r;
    float acc = 0.0f;
    for (int k = 0; k < r; k++) acc = fmaf(br[k], ts[k], acc);
    y[(ulong64)b * ys + j] = fmaf(scale, acc, y[(ulong64)b * ys + j]);
}

extern "C" __global__ void k_mvt_f32(MV_PARAMS) {
    MVT_HEAD;
    MVT_T_LOOP {
        float acc = y[(ulong64)t * a.ys + i];
        for (int j = 0; j < a.n_out; j++) {
            float v = x[(ulong64)t * a.xs + j];
            if (v == 0.0f) continue;
            const float *row = (const float *)(wb + a.w_off +
                                               (ulong64)j * a.n_in * 4);
            acc = fmaf(row[i], v, acc);
        }
        y[(ulong64)t * a.ys + i] = acc;
    }
}

extern "C" __global__ void k_mvt_f16(MV_PARAMS) {
    MVT_HEAD;
    MVT_T_LOOP {
        float acc = y[(ulong64)t * a.ys + i];
        for (int j = 0; j < a.n_out; j++) {
            float v = x[(ulong64)t * a.xs + j];
            if (v == 0.0f) continue;
            const uchar *row = wb + a.w_off + (ulong64)j * a.n_in * 2;
            acc = fmaf(f16f(row + (ulong64)i * 2), v, acc);
        }
        y[(ulong64)t * a.ys + i] = acc;
    }
}

extern "C" __global__ void k_mvt_bf16(MV_PARAMS) {
    MVT_HEAD;
    MVT_T_LOOP {
        float acc = y[(ulong64)t * a.ys + i];
        for (int j = 0; j < a.n_out; j++) {
            float v = x[(ulong64)t * a.xs + j];
            if (v == 0.0f) continue;
            const ushort16 *row = (const ushort16 *)(wb + a.w_off +
                                                     (ulong64)j * a.n_in * 2);
            uint u = ((uint)row[i]) << 16;
            acc = fmaf(__uint_as_float(u), v, acc);
        }
        y[(ulong64)t * a.ys + i] = acc;
    }
}

extern "C" __global__ void k_mvt_q8_0(MV_PARAMS) {
    MVT_HEAD;
    int nb = a.n_in / 32;
    int bi = i >> 5, el = i & 31;
    MVT_T_LOOP {
        float acc = y[(ulong64)t * a.ys + i];
        for (int j = 0; j < a.n_out; j++) {
            float v = x[(ulong64)t * a.xs + j];
            if (v == 0.0f) continue;
            const uchar *blk = wb + a.w_off + (ulong64)j * nb * 34 +
                               (ulong64)bi * 34;
            float d = f16f(blk);
            signed char q = ((const signed char *)(blk + 2))[el];
            acc = fmaf(d * (float)q, v, acc);
        }
        y[(ulong64)t * a.ys + i] = acc;
    }
}

extern "C" __global__ void k_mvt_q4_0(MV_PARAMS) {
    MVT_HEAD;
    int nb = a.n_in / 32;
    int bi = i >> 5, el = i & 31;
    MVT_T_LOOP {
        float acc = y[(ulong64)t * a.ys + i];
        for (int j = 0; j < a.n_out; j++) {
            float v = x[(ulong64)t * a.xs + j];
            if (v == 0.0f) continue;
            const uchar *blk = wb + a.w_off + (ulong64)j * nb * 18 +
                               (ulong64)bi * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            int nib = el < 16 ? (q[el] & 0xF) : (q[el - 16] >> 4);
            acc = fmaf(d * (float)(nib - 8), v, acc);
        }
        y[(ulong64)t * a.ys + i] = acc;
    }
}

extern "C" __global__ void k_mvt_q6_K(MV_PARAMS) {
    MVT_HEAD;
    int nb = a.n_in / 256;
    int bi = i >> 8, e = i & 255;
    int half = e >> 7, r = e & 127, seg = r >> 5, l = r & 31, is = l >> 4;
    MVT_T_LOOP {
        float acc = y[(ulong64)t * a.ys + i];
        for (int j = 0; j < a.n_out; j++) {
            float v = x[(ulong64)t * a.xs + j];
            if (v == 0.0f) continue;
            const uchar *blk = wb + a.w_off + (ulong64)j * nb * 210 +
                               (ulong64)bi * 210;
            const uchar *ql = blk + half * 64;
            const uchar *qh = blk + 128 + half * 32;
            const signed char *sc = (const signed char *)(blk + 192) +
                                    half * 8;
            float d = f16f(blk + 208);
            int q;
            signed char s;
            if (seg == 0) {
                q = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                s = sc[0 + is];
            } else if (seg == 1) {
                q = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                s = sc[2 + is];
            } else if (seg == 2) {
                q = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                s = sc[4 + is];
            } else {
                q = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                s = sc[6 + is];
            }
            acc = fmaf(d * (float)((int)s * q), v, acc);
        }
        y[(ulong64)t * a.ys + i] = acc;
    }
}

extern "C" __global__ void k_mvt_q4_K(MV_PARAMS) {
    MVT_HEAD;
    int nb = a.n_in / 256;
    int bi = i >> 8, e = i & 255;
    int g = e >> 5;           // 32-element scale group 0..7
    int w32 = e & 31;
    int pair = g >> 1;        // qs stores groups in nibble pairs
    int hi = g & 1;
    MVT_T_LOOP {
        float acc = y[(ulong64)t * a.ys + i];
        for (int j = 0; j < a.n_out; j++) {
            float v = x[(ulong64)t * a.xs + j];
            if (v == 0.0f) continue;
            const uchar *blk = wb + a.w_off + (ulong64)j * nb * 144 +
                               (ulong64)bi * 144;
            float dd   = f16f(blk);
            float dmin = f16f(blk + 2);
            uchar sg, mg;
            get_scale_min_k4(g, blk + 4, &sg, &mg);
            uchar byte = blk[16 + pair * 32 + w32];
            int nib = hi ? (byte >> 4) : (byte & 0xF);
            float wv = dd * (float)sg * (float)nib - dmin * (float)mg;
            acc = fmaf(wv, v, acc);
        }
        y[(ulong64)t * a.ys + i] = acc;
    }
}

#include "kernels_iq4_table.cuh"

extern "C" __global__ void k_mv_iq4_nl(MV_PARAMS) {
    LANE_DENSE_HEAD(32)
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 18;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            const float *xp = xs_;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                t += (float)kv_iq4[q[j] & 0xF] * xp[j];
                t += (float)kv_iq4[q[j] >> 4]  * xp[j + 16];
            }
            s += d * t;
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

// IQ4_XS decode GEMV, same geometry. Block 136 bytes: d f16, scales_h u16,
// scales_l[4], qs[128]. Sub-block ib (32 values) reads qs[16*ib + j]: low
// nibble -> value j, high nibble -> value j+16, through the IQ4_NL table;
// scale ls = (scales_l nibble) | (scales_h 2 bits << 4), dl = d*(ls-32).
// Lane l: ib = l/4, quarter q = l%4 owns values 8q..8q+7 of that sub-block:
// q < 2 reads the low nibbles of bytes 8q..8q+7, q >= 2 the high nibbles of
// bytes 8(q-2)..8(q-2)+7.
extern "C" __global__ void k_gemv_iq4_xs(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 136;
    int ib = (int)(lane >> 2), qd = (int)(lane & 3);
    int boff = 16 * ib + 8 * (qd & 1);
    int hi = qd >= 2;
    float s = 0;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 136;
        uint2 hdr = *(const uint2 *)blk;
        unsigned short hd = (unsigned short)(hdr.x & 0xFFFFu);
        float d = __half2float(*(const __half *)&hd);
        int ls = (int)(((hdr.y >> (4 * ib)) & 0xFu) | (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        float dl = d * (float)(ls - 32);
        uint2 qv = *(const uint2 *)(blk + 8 + boff);
        uint v0 = hi ? (qv.x >> 4) & 0x0F0F0F0Fu : qv.x & 0x0F0F0F0Fu;
        uint v1 = hi ? (qv.y >> 4) & 0x0F0F0F0Fu : qv.y & 0x0F0F0F0Fu;
        uint k0 = iq4_lut4(v0), k1 = iq4_lut4(v1);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        float t = (float)(signed char)(k0 & 0xFFu)         * x0.x
                + (float)(signed char)((k0 >>  8) & 0xFFu) * x0.y
                + (float)(signed char)((k0 >> 16) & 0xFFu) * x0.z
                + (float)((int)k0 >> 24)                   * x0.w
                + (float)(signed char)(k1 & 0xFFu)         * x1.x
                + (float)(signed char)((k1 >>  8) & 0xFFu) * x1.y
                + (float)(signed char)((k1 >> 16) & 0xFFu) * x1.z
                + (float)((int)k1 >> 24)                   * x1.w;
        s += dl * t;
    }
    MV_TAIL;
}

// k_mv_iq4_xs: lane-level since 2026-10-08, defined after the lane dots below

#include "kernels_iq_grids.cuh"


// The decode primitives (sign expansion, grid-byte magnitudes, the 2-byte
// aligned field reads) live in iq_decode.h, compiled here as device code
// and by the C compiler for tests/test_iq_decode.c.
#include "iq_decode.h"

// IQ2_XXS: 66-byte block, d (fp16) + 8 sub-blocks of 8 bytes: four grid
// indices, then one word of four 7-bit sign indices (bits 0-27) and a 4-bit
// scale (bits 28-31) decoded as (0.5 + scale) / 4.

// ---------------------------------------- codebook i-quants: lane-level dots
//
// The i-quant GEMVs below used to give each lane a whole 256-weight block
// (`for (b = lane; b < nb; b += 32)`), a shape for dense rows of 4096 and
// more. A routed expert row has n_in 2560 (gate/up: 10 of 32 lanes busy) or
// n_ff_exp (down: 4 lanes), so the device expert time of a MoE token was
// mostly idle lanes: Qwen3.8-Flash-Next IQ2_XS decoded at 8.4 tok/s with 28
// of 48 expert layers on the device against IQ3_S's 13.2 with 19 (2026-10-07).
// Here every block is split across the warp: lane L takes sub-block ib = L/4
// and the 8-weight group l = L%4 of it, the natural unit of every codebook
// format (one grid entry and its sign word), so all 32 lanes work on every
// block and the index loads coalesce. The per-lane partial sums are reduced
// by MV_TAIL's warp_sum; the summation order differs from the old kernels,
// which is inside the tolerance these device kernels are gated at (CPU score
// at logit precision, the nine gpu-identity fixtures), not a bit contract.

static __device__ __forceinline__ float iq2xxs_lane(const uchar *blk, const float *xb, int lane) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8;
    unsigned aux = iq_ld32a2(qs + 4);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
    ulong64 g = kiq2xxs_grid[qs[l]];
    unsigned signs = iq_signs7((aux >> (7 * l)) & 127);
    const float *xp = xb + ib * 32 + l * 8;
    float t = 0;
    for (int j = 0; j < 8; j++) t += iq_w8(g, j, signs) * xp[j];
    return db * t;
}

static __device__ __forceinline__ float iq2xs_lane(const uchar *blk, const float *xb, int lane) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *sc = blk + 66;
    float db = d * (0.5f + (float)(l < 2 ? (sc[ib] & 0xF) : (sc[ib] >> 4))) * 0.25f;
    unsigned q = iq_ld16(qs + 2 * l);
    ulong64 g = kiq2xs_grid[q & 511];
    unsigned signs = iq_signs7(q >> 9);
    const float *xp = xb + ib * 32 + l * 8;
    float t = 0;
    for (int j = 0; j < 8; j++) t += iq_w8(g, j, signs) * xp[j];
    return db * t;
}

static __device__ __forceinline__ float iq2s_lane(const uchar *blk, const float *xb, int lane) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 4, *sg = blk + 34 + ib * 4, *qh = blk + 66, *sc = blk + 74;
    float db = d * (0.5f + (float)(l < 2 ? (sc[ib] & 0xF) : (sc[ib] >> 4))) * 0.25f;
    unsigned hb = qh[ib];
    ulong64 g = kiq2s_grid[qs[l] | ((hb << (8 - 2 * l)) & 0x300)];
    unsigned signs = sg[l];
    const float *xp = xb + ib * 32 + l * 8;
    float t = 0;
    for (int j = 0; j < 8; j++) t += iq_w8(g, j, signs) * xp[j];
    return db * t;
}

static __device__ __forceinline__ float iq3xxs_lane(const uchar *blk, const float *xb, int lane) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *ss = blk + 66;
    unsigned aux = iq_ld32a2(ss + 4 * ib);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    unsigned g1 = kiq3xxs_grid[qs[2 * l + 0]];
    unsigned g2 = kiq3xxs_grid[qs[2 * l + 1]];
    unsigned signs = iq_signs7((aux >> (7 * l)) & 127);
    const float *xp = xb + ib * 32 + l * 8;
    float t = 0;
    for (int j = 0; j < 4; j++) {
        t += iq_w4(g1, j, signs) * xp[j];
        t += iq_w4(g2, j, signs >> 4) * xp[j + 4];
    }
    return db * t;
}

static __device__ __forceinline__ float iq3s_lane(const uchar *blk, const float *xb, int lane) {
    int ib = lane >> 2, l = lane & 3, pair = ib >> 1, h = ib & 1;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *qh = blk + 66, *sg = blk + 74 + ib * 4, *sc = blk + 106;
    float db = d * (float)(1 + 2 * (h ? (sc[pair] >> 4) : (sc[pair] & 0xF)));
    unsigned hb = qh[ib];
    unsigned g1 = kiq3s_grid[qs[2 * l + 0] | ((hb << (8 - 2 * l)) & 256)];
    unsigned g2 = kiq3s_grid[qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256)];
    unsigned signs = sg[l];
    const float *xp = xb + ib * 32 + l * 8;
    float t = 0;
    for (int j = 0; j < 4; j++) {
        t += iq_w4(g1, j, signs) * xp[j];
        t += iq_w4(g2, j, signs >> 4) * xp[j + 4];
    }
    return db * t;
}

// N-column forms of the lane dots: the lane's grid words, signs and scale are
// decoded once and the batch-1 inner loop runs per column, so column c of a
// width-classed twin emits exactly the FMA sequence the batch-1 kernel emits
// for that column (the batch-1 kernels below call these with nc = 1: one
// source, the same bits, which the speculative verify and the decode
// microbatch depend on).
static __device__ __forceinline__ void iq2xxs_lane_n(const uchar *blk, const float *xb, ulong64 xs, int lane, int nc, float *acc) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8;
    unsigned aux = iq_ld32a2(qs + 4);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
    ulong64 g = kiq2xxs_grid[qs[l]];
    unsigned signs = iq_signs7((aux >> (7 * l)) & 127);
    const float *xp0 = xb + ib * 32 + l * 8;
    float w[8];
    _Pragma("unroll")
    for (int j = 0; j < 8; j++) w[j] = iq_w8(g, j, signs);
    _Pragma("unroll")
    for (int c = 0; c < nc; c++) {
        const float *xp = xp0 + (ulong64)c * xs;
        float t = 0;
        _Pragma("unroll")
        for (int j = 0; j < 8; j++) t += w[j] * xp[j];
        acc[c] += db * t;
    }
}

static __device__ __forceinline__ void iq2xs_lane_n(const uchar *blk, const float *xb, ulong64 xs, int lane, int nc, float *acc) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *sc = blk + 66;
    float db = d * (0.5f + (float)(l < 2 ? (sc[ib] & 0xF) : (sc[ib] >> 4))) * 0.25f;
    unsigned q = iq_ld16(qs + 2 * l);
    ulong64 g = kiq2xs_grid[q & 511];
    unsigned signs = iq_signs7(q >> 9);
    const float *xp0 = xb + ib * 32 + l * 8;
    float w[8];
    _Pragma("unroll")
    for (int j = 0; j < 8; j++) w[j] = iq_w8(g, j, signs);
    _Pragma("unroll")
    for (int c = 0; c < nc; c++) {
        const float *xp = xp0 + (ulong64)c * xs;
        float t = 0;
        _Pragma("unroll")
        for (int j = 0; j < 8; j++) t += w[j] * xp[j];
        acc[c] += db * t;
    }
}

static __device__ __forceinline__ void iq2s_lane_n(const uchar *blk, const float *xb, ulong64 xs, int lane, int nc, float *acc) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 4, *sg = blk + 34 + ib * 4, *qh = blk + 66, *sc = blk + 74;
    float db = d * (0.5f + (float)(l < 2 ? (sc[ib] & 0xF) : (sc[ib] >> 4))) * 0.25f;
    unsigned hb = qh[ib];
    ulong64 g = kiq2s_grid[qs[l] | ((hb << (8 - 2 * l)) & 0x300)];
    unsigned signs = sg[l];
    const float *xp0 = xb + ib * 32 + l * 8;
    float w[8];
    _Pragma("unroll")
    for (int j = 0; j < 8; j++) w[j] = iq_w8(g, j, signs);
    _Pragma("unroll")
    for (int c = 0; c < nc; c++) {
        const float *xp = xp0 + (ulong64)c * xs;
        float t = 0;
        _Pragma("unroll")
        for (int j = 0; j < 8; j++) t += w[j] * xp[j];
        acc[c] += db * t;
    }
}

static __device__ __forceinline__ void iq3xxs_lane_n(const uchar *blk, const float *xb, ulong64 xs, int lane, int nc, float *acc) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *ss = blk + 66;
    unsigned aux = iq_ld32a2(ss + 4 * ib);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    unsigned g1 = kiq3xxs_grid[qs[2 * l + 0]];
    unsigned g2 = kiq3xxs_grid[qs[2 * l + 1]];
    unsigned signs = iq_signs7((aux >> (7 * l)) & 127);
    const float *xp0 = xb + ib * 32 + l * 8;
    float w1[4], w2[4];
    _Pragma("unroll")
    for (int j = 0; j < 4; j++) { w1[j] = iq_w4(g1, j, signs); w2[j] = iq_w4(g2, j, signs >> 4); }
    _Pragma("unroll")
    for (int c = 0; c < nc; c++) {
        const float *xp = xp0 + (ulong64)c * xs;
        float t = 0;
        _Pragma("unroll")
        for (int j = 0; j < 4; j++) {
            t += w1[j] * xp[j];
            t += w2[j] * xp[j + 4];
        }
        acc[c] += db * t;
    }
}

// R4.48.47 X2: iq3xxs_lane_n for a tile's LIVE columns (nl of the nc its loop holds): the same decode, and for each
// live column the same products and fold, from the same source expressions; a dead column is skipped instead of
// computed on staged zeros (k_mvsegt_iq3_xxs at the real mix: about a quarter of its columns were padding)
static __device__ __forceinline__ void iq3xxs_lane_live(const uchar *blk, const float *xb, ulong64 xs, int lane, int nc,
                                                       int nl, float *acc) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *ss = blk + 66;
    unsigned aux = iq_ld32a2(ss + 4 * ib);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    unsigned g1 = kiq3xxs_grid[qs[2 * l + 0]];
    unsigned g2 = kiq3xxs_grid[qs[2 * l + 1]];
    unsigned signs = iq_signs7((aux >> (7 * l)) & 127);
    const float *xp0 = xb + ib * 32 + l * 8;
    float w1[4], w2[4];
    _Pragma("unroll")
    for (int j = 0; j < 4; j++) { w1[j] = iq_w4(g1, j, signs); w2[j] = iq_w4(g2, j, signs >> 4); }
    _Pragma("unroll")
    for (int c = 0; c < nc; c++) {
        if (c < nl) {
            const float *xp = xp0 + (ulong64)c * xs;
            float t = 0;
            _Pragma("unroll")
            for (int j = 0; j < 4; j++) {
                t += w1[j] * xp[j];
                t += w2[j] * xp[j + 4];
            }
            acc[c] += db * t;
        }
    }
}

static __device__ __forceinline__ void iq3s_lane_n(const uchar *blk, const float *xb, ulong64 xs, int lane, int nc, float *acc) {
    int ib = lane >> 2, l = lane & 3, pair = ib >> 1, h = ib & 1;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *qh = blk + 66, *sg = blk + 74 + ib * 4, *sc = blk + 106;
    float db = d * (float)(1 + 2 * (h ? (sc[pair] >> 4) : (sc[pair] & 0xF)));
    unsigned hb = qh[ib];
    unsigned g1 = kiq3s_grid[qs[2 * l + 0] | ((hb << (8 - 2 * l)) & 256)];
    unsigned g2 = kiq3s_grid[qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256)];
    unsigned signs = sg[l];
    const float *xp0 = xb + ib * 32 + l * 8;
    float w1[4], w2[4];
    _Pragma("unroll")
    for (int j = 0; j < 4; j++) { w1[j] = iq_w4(g1, j, signs); w2[j] = iq_w4(g2, j, signs >> 4); }
    _Pragma("unroll")
    for (int c = 0; c < nc; c++) {
        const float *xp = xp0 + (ulong64)c * xs;
        float t = 0;
        _Pragma("unroll")
        for (int j = 0; j < 4; j++) {
            t += w1[j] * xp[j];
            t += w2[j] * xp[j + 4];
        }
        acc[c] += db * t;
    }
}

// IQ4_XS on the same lane geometry (it kept the whole-block-per-lane shape
// after the codebook formats moved, 2026-10-08): 136-byte block, d, the high
// scale bits, the low scale nibbles, 128 quant bytes; sub-block ib's 16 bytes
// carry elements 0-15 (low nibbles) and 16-31 (high). Lane L takes sub-block
// L/4, bytes 4*(L%4).. +4: elements 4l..4l+3 and 16+4l..16+4l+3.
static __device__ __forceinline__ void iq4xs_lane_n(const uchar *blk, const float *xb, ulong64 xs, int lane, int nc, float *acc) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    unsigned sh = (unsigned)blk[2] | ((unsigned)blk[3] << 8);
    int ls = ((blk[4 + ib / 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4);
    float dl = d * (ls - 32);
    const uchar *q = blk + 8 + ib * 16 + l * 4;
    const float *xp0 = xb + ib * 32 + l * 4;
    float wl[4], wh[4];
    _Pragma("unroll")
    for (int j = 0; j < 4; j++) { wl[j] = (float)kv_iq4[q[j] & 0xF]; wh[j] = (float)kv_iq4[q[j] >> 4]; }
    _Pragma("unroll")
    for (int c = 0; c < nc; c++) {
        const float *xp = xp0 + (ulong64)c * xs;
        float t = 0;
        _Pragma("unroll")
        for (int j = 0; j < 4; j++) {
            t += wl[j] * xp[j];
            t += wh[j] * xp[j + 16];
        }
        acc[c] += dl * t;
    }
}

// The twins' GEMV body. Every warp of a block reads
// the same activation, so x is staged in shared memory once per chunk of CH
// 256-weight blocks for the block's rows (4 at batch 1, GEMM_WARPS for a
// twin) instead of once per row from global: the batch-1 kernels re-read the
// whole activation per row, which on the dense Qwen3.8-27B rows held decode
// to ~150 GB/s (2026-10-08). Shared memory holds the same values as global,
// so no output changes. Columns past a.batch stage zeros (a caller's x need
// not be NC columns wide).
// Two rows per warp in the twins too: the batch-1 kernels gained 16% from a
// second row per warp, and a verify tile is the same latency-bound chain per
// column. Qwen3.8-27B IQ3_S + MTP head on the 24 GB slice: --draft-k 2
// 14.73 -> 15.43, k=3 13.62 -> 15.25, k=4 12.27 -> 13.61 tok/s, plain
// unchanged, text identical (2026-10-08). Each row's arithmetic is the
// one-row twin's, so the bits do not move. enc_mv_batch launches
// 8 * IQ_TWR rows per block for these six formats.
#define IQ_TWR 2
#define IQ_LANE_BODY(fnn, BS, NC, CH) \
    __shared__ float xsm[(NC) * (CH) * 256]; \
    unsigned row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * IQ_TWR; \
    unsigned lane = threadIdx.x & 31; \
    int nb = a.n_in / 256; \
    float acc[IQ_TWR][NC]; \
    _Pragma("unroll") for (int r = 0; r < IQ_TWR; r++) _Pragma("unroll") for (int c = 0; c < (NC); c++) acc[r][c] = 0.0f; \
    int nbat = (NC) == 1 ? 1 : a.batch; \
    for (int cs = 0; cs < nb; cs += (CH)) { \
        int cb = nb - cs < (CH) ? nb - cs : (CH); \
        int ce = cb * 256; \
        for (int t = 0; t < (NC); t++) { \
            const float *xg = x + (ulong64)t * a.xs + (ulong64)cs * 256; \
            for (int e = threadIdx.x; e < ce; e += blockDim.x) \
                xsm[t * (CH) * 256 + e] = t < nbat ? xg[e] : 0.0f; \
        } \
        __syncthreads(); \
        for (int bi = 0; bi < cb; bi++) { \
            _Pragma("unroll") \
            for (int r = 0; r < IQ_TWR; r++) \
                if (row0 + r < (unsigned)a.n_out) \
                    fnn(wb + a.w_off + ((ulong64)(row0 + r) * nb + cs + bi) * BS, xsm + bi * 256, (ulong64)(CH) * 256, lane, (NC), acc[r]); \
        } \
        __syncthreads(); \
    } \
    _Pragma("unroll") \
    for (int r = 0; r < IQ_TWR; r++) { \
        unsigned row = row0 + r; \
        if (row < (unsigned)a.n_out) \
            for (int t = 0; t < nbat && t < (NC); t++) { \
                float s_ = warp_sum(acc[r][t]); \
                if (lane == 0) y[(ulong64)t * a.ys + row] = a.has_bias ? s_ + bias[row] : s_; \
            } \
    }

// batch-1: x from global (staging for four rows measured slower: 27B decode
// 11.9 -> 10.0 tok/s); the same values as the twins' staged copy
// Two rows per warp: the batch-1 i-quant GEMV is latency-bound (a chain of
// small dependent loads per block: index bytes, then the grid word, then x),
// and a second independent row in flight per warp hides part of it. The rows
// share x through L1; each row's arithmetic is the one-row kernel's, so the
// output bits are unchanged. Qwen3.8-27B IQ3_S on the 24 GB slice: decode
// 11.96 -> 13.84 tok/s, text identical; four rows per warp 11.57 (register
// pressure), two rows at eight warps per block 13.72 (2026-10-08).
// enc_mv launches these kernels with 4 * IQ_ROWS rows per 128-thread block.
#define IQ_ROWS 2
// SC: empty, or a factor after the row's warp sum ("* f"; R4.48.39 stage 2's scaled IQ3_XXS stack)
#define IQ_LANE_MV1(fnn, BS) IQ_LANE_MV1_X(fnn, BS, )
#define IQ_LANE_MV1_X(fnn, BS, SC) \
    unsigned row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * IQ_ROWS; \
    unsigned lane = threadIdx.x & 31; \
    if (row0 >= (unsigned)a.n_out) return; \
    int nb = a.n_in / 256; \
    float acc[IQ_ROWS] = {0}; \
    _Pragma("unroll 4") \
    for (int b = 0; b < nb; b++) { \
        _Pragma("unroll") \
        for (int r = 0; r < IQ_ROWS; r++) \
            if (row0 + r < (unsigned)a.n_out) \
                fnn(wb + a.w_off + ((ulong64)(row0 + r) * nb + b) * BS, x + b * 256, 0, lane, 1, acc + r); \
    } \
    _Pragma("unroll") \
    for (int r = 0; r < IQ_ROWS; r++) { \
        float s = warp_sum(acc[r]) SC; \
        unsigned row = row0 + r; \
        if (lane == 0 && row < (unsigned)a.n_out) y[row] = a.has_bias ? s + bias[row] : s; \
    }

// width-classed twins (launched GEMM_WARPS rows per block like the GEMVB family)
#define IQ_LANE_MVB(NAME, fnn, BS, NC) \
extern "C" __global__ void NAME(MV_PARAMS) { IQ_LANE_BODY(fnn, BS, NC, 32 / (NC)) }

#define IQ_LANE_MV(fn, BS) \
    MV_HEAD; \
    int nb = a.n_in / 256; \
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * BS; \
    float s = 0; \
    for (int b = 0; b < nb; b++) s += fn(rw + (ulong64)b * BS, x + b * 256, lane); \
    MV_TAIL;

#define IQ_LANE_MOE_MV(fn, BS) \
    MOE_MV_HEAD; \
    int nb = a.n_in / 256; \
    const uchar *rw = wbase + (ulong64)row * nb * BS; \
    for (int b = 0; b < nb; b++) s += fn(rw + (ulong64)b * BS, x + b * 256, lane); \
    MOE_MV_TAIL;

extern "C" __global__ void k_mv_iq2_xxs(MV_PARAMS) {
    IQ_LANE_MV1(iq2xxs_lane_n, 66)
}

// IQ2_XS: 74-byte block, d (fp16) + 32 16-bit words (9-bit grid index, 7-bit
// sign index) + 8 scale bytes (two 4-bit scales per sub-block of 32, one per
// 16 weights) decoded as (0.5 + scale) / 4.
extern "C" __global__ void k_mv_iq2_xs(MV_PARAMS) {
    IQ_LANE_MV1(iq2xs_lane_n, 74)
}

// IQ2_S: 82-byte block, d (fp16) + 32 low index bytes + 32 sign bytes (one
// bit per weight) + 8 bytes of high index bits (two per index) + 8 scale
// bytes as in IQ2_XS.
extern "C" __global__ void k_mv_iq2_s(MV_PARAMS) {
    IQ_LANE_MV1(iq2s_lane_n, 82)
}

// IQ3_XXS: 98-byte block, d (fp16) + 64 grid indices (four magnitudes each)
// + 8 words of four 7-bit sign indices (bits 0-27) and a 4-bit scale (bits
// 28-31) decoded as (0.5 + scale) / 2.
extern "C" __global__ void k_mv_iq3_xxs(MV_PARAMS) {
    IQ_LANE_MV1(iq3xxs_lane_n, 98)
}

// IQ3_S: 110-byte block, d (fp16) + 64 grid indices (low 8 bits) + 8 bytes
// of high index bits (one per index, two sub-blocks of 32 per byte) + 32
// sign bytes (one bit per weight) + 4 scale bytes (a 4-bit scale per
// sub-block of 32, decoded as 1 + 2*scale).
extern "C" __global__ void k_mv_iq3_s(MV_PARAMS) {
    IQ_LANE_MV1(iq3s_lane_n, 110)
}

// IQ1_S: 50-byte block, d (fp16) + 32 low index bytes + 8 16-bit words per
// sub-block of 32: three high index bits per index (bits 0-11), a 3-bit
// scale (bits 12-14) decoded as 1 + 2*scale, and the sign of the shared
// 1/8 delta (bit 15).
extern "C" __global__ void k_mv_iq1_s(MV_PARAMS) {
    LANE_DENSE_HEAD(256)
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 50;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 256)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (256 + 1);
            const uchar *blk = rw + (ulong64)b * 50;
            float d = f16f(blk);
            const uchar *qs = blk + 2, *qh = blk + 34;
            const float *xp = xs_;
            for (int ib = 0; ib < 8; ib++, qs += 4) {
                unsigned h = iq_ld16(qh + 2 * ib);
                float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
                float delta = h & 0x8000 ? -IQ1_DELTA : IQ1_DELTA;
                float t = 0;
                for (int l = 0; l < 4; l++, xp += 8) {
                    ulong64 g = kiq1s_grid[qs[l] | (((h >> (3 * l)) & 7) << 8)];
                    for (int j = 0; j < 8; j++) t += iq1_w(g, j, delta) * xp[j];
                }
                s += dl * t;
            }
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

// IQ1_M: 56-byte block with no leading fp16: 32 low index bytes + 16 bytes
// of high bits (per byte: two 3-bit index extensions and two delta signs)
// + 4 16-bit scale words. Each word holds two 3-bit scales per sub-block of
// 32 (one per 16 weights, decoded as 1 + 2*scale) in its low 12 bits, and
// the block's fp16 scale is scattered across the four top nibbles.
extern "C" __global__ void k_mv_iq1_m(MV_PARAMS) {
    LANE_DENSE_HEAD(256)
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 56;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 256)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (256 + 1);
            const uchar *blk = rw + (ulong64)b * 56;
            const uchar *qs = blk, *qh = blk + 32, *scb = blk + 48;
            unsigned sc0 = iq_ld16(scb), sc1 = iq_ld16(scb + 2), sc2 = iq_ld16(scb + 4), sc3 = iq_ld16(scb + 6);
            unsigned short sd = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) |
                                ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
            float d = __half2float(__ushort_as_half(sd));
            const float *xp = xs_;
            for (int ib = 0; ib < 8; ib++, qs += 4, qh += 2) {
                unsigned sw = iq_ld16(scb + 2 * (ib >> 1)) >> (6 * (ib & 1));
                float dl0 = d * (float)(2 * (sw & 7) + 1);
                float dl1 = d * (float)(2 * ((sw >> 3) & 7) + 1);
                for (int l = 0; l < 4; l++, xp += 8) {
                    unsigned hb = qh[l >> 1];
                    unsigned idx = qs[l] | ((hb << ((l & 1) ? 4 : 8)) & 0x700);
                    float delta = hb & ((l & 1) ? 0x80 : 0x08) ? -IQ1_DELTA : IQ1_DELTA;
                    ulong64 g = kiq1s_grid[idx];
                    float t = 0;
                    for (int j = 0; j < 8; j++) t += iq1_w(g, j, delta) * xp[j];
                    s += (l < 2 ? dl0 : dl1) * t;
                }
            }
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

// ------------------------------------ tensor-core GEMMs for the codebook types
// The TC_GEMM_BLK shape with a 256-element block: the 64-row x 128-K fp16
// weight tile is staged two segments per row per K-step, each segment
// decoded by the stager in iq_decode.h that the host test holds to
// dequant_row() bit for bit, then rounded to fp16 for the MMA operand (the
// same numeric class as the Q4_K/Q6_K/Q8_0/Q4_0 tensor-core kernels: exact
// per-element weight values, fp16 operands, fp32 accumulation). Registered
// in cuda.c's TC_KERNELS and promoted with the codebook family on
// 2026-09-14 (tc_promoted); RUNNER_CUDA_TC=0 pins the scalar path.
#include "kernels_iq_stage.cuh"
TC_GEMM_BLK_X(k_gemm_iq3_s_tc, tc_stage_iq3_s, 110, 256, 1)
TC_GEMM_BLK_X(k_gemm_iq3_xxs_tc, tc_stage_iq3_xxs, 98, 256, 1)
TC_GEMM_BLK_X(k_gemm_iq2_s_tc, tc_stage_iq2_s, 82, 256, 1)
TC_GEMM_BLK_X(k_gemm_iq2_xs_tc, tc_stage_iq2_xs, 74, 256, 1)
TC_GEMM_BLK_X(k_gemm_iq2_xxs_tc, tc_stage_iq2_xxs, 66, 256, 1)
TC_GEMM_BLK_X(k_gemm_iq1_s_tc, tc_stage_iq1_s, 50, 256, 1)
TC_GEMM_BLK_X(k_gemm_iq1_m_tc, tc_stage_iq1_m, 56, 256, 1)
TC_GEMM_BLK_X(k_gemm_iq4_xs_tc, tc_stage_iq4_xs, 136, 256, 1)
TC_GEMM_BLK_X(k_gemm_iq4_nl_tc, tc_stage_iq4_nl, 18, 32, 1)

// The K-quants and legacy quants that had no tensor-core kernel (2026-10-21):
// the same shape over the stagers of kernels_kq_stage.cuh (kq_stage.h,
// held to dequant_row() by the host test), registered in TC_KERNELS. They
// run by default where tc_promoted admits them (the float32-reference rows
// of 2026-10-21 there); RUNNER_CUDA_TC=1 forces them elsewhere.
#include "kernels_kq_stage.cuh"
TC_GEMM_BLK_X(k_gemm_q5_K_tc, tc_stage_q5_K, 176, 256, 1)
TC_GEMM_BLK_X(k_gemm_q3_K_tc, tc_stage_q3_K, 110, 256, 1)
TC_GEMM_BLK_X(k_gemm_q2_K_tc, tc_stage_q2_K, 84, 256, 1)
TC_GEMM_BLK_X(k_gemm_q4_1_tc, tc_stage_q4_1, 20, 32, 1)
TC_GEMM_BLK_X(k_gemm_q5_0_tc, tc_stage_q5_0, 22, 32, 1)
TC_GEMM_BLK_X(k_gemm_q5_1_tc, tc_stage_q5_1, 24, 32, 1)
// NVFP4 (R4.9.5): the dequantizing route; Ampere has no FP4 tensor cores
TC_GEMM_BLK_X(k_gemm_nvfp4_tc, tc_stage_nvfp4, 36, 64, 1)

// MXFP4 (gpt-oss expert tensors): 17-byte block = one E8M0 scale byte (a
// biased power-of-two exponent, 2^(e-127), NOT an fp16) + 32 packed E2M1
// nibbles indexing a fixed signed codebook. Table and decode are 1:1 with
// dq_mxfp4 in quants.c — ldexpf keeps 2^(e-127) exact down into the
// subnormal range, where exp2f of a float could flush to zero.
static __device__ const float kv_mxfp4[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// activations staged as k_mv_q4_0's (LANE_XPAD), the codebook in shared
// memory instead of a global load per nibble
extern "C" __global__ void k_mv_mxfp4(MV_PARAMS) {
    __shared__ float xsm[32 * LANE_XPAD];
    __shared__ float kv[16];
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    unsigned lane = threadIdx.x & 31;
    bool live = row < (unsigned)a.n_out;
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 17;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_X(xsm, x, b0, nblk)
        __syncthreads();
        if (live && (int)lane < nblk) {
            const uchar *blk = rw + (ulong64)(b0 + lane) * 17;
            float d = ldexpf(1.0f, (int)blk[0] - 127);
            const uchar *q = blk + 1;
            const float *xp = xsm + lane * LANE_XPAD;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                t += kv[q[j] & 0xF] * xp[j];
                t += kv[q[j] >> 4]  * xp[j + 16];
            }
            s += d * t;
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

// NVFP4 (NVIDIA ModelOpt / llama.cpp type 40): a 36-byte super-block of four
// 16-element sub-blocks, one UE4M3 scale byte each (d[4]), then 32 packed
// E2M1 nibbles over the same signed codebook as MXFP4. Within sub-block s,
// byte j's low nibble is element j and its high nibble element j+8. Decode
// is 1:1 with ue4m3_to_fp32 / dq_nvfp4 in quants.c: the UE4M3 scale is
// unsigned, 4 exponent bits biased by 7, 3 mantissa bits, 0x7F is NaN and
// decodes to 0 like llama.cpp, and exponent 0 is subnormal (man * 2^-9).
// The dot sums each sub-block's 16 products before scaling (s += d * t),
// the same association as the CPU kernel. The per-tensor companion (the
// export's second level, gguf_tensor.scale, 1.0 when the file has none) is
// this kernel family's own trailing parameter, applied to the finished dot
// before the bias exactly as the CPU seam does (dot(w*s, x) = s*dot(w, x)).
// A parameter of these three kernels only, NOT a field of mv_args: widening
// the shared struct re-lays the registers of every kernel that takes it,
// and the committed PTX of kernels nobody touched must not move.
static __device__ __forceinline__ float ue4m3f(uchar x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int e = (x >> 3) & 0xF, m = x & 0x7;
    if (e == 0) return ldexpf((float)m, -9);
    return ldexpf(1.0f + (float)m / 8.0f, e - 7);
}

extern "C" __global__ void k_mv_nvfp4(MV_PARAMS, float scale) {
    __shared__ float kv[16];
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];
    LANE_DENSE_HEAD(64)
    int nb = a.n_in / 64;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 36;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 64)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (64 + 1);
            const uchar *blk = rw + (ulong64)b * 36;
            for (int sub = 0; sub < 4; sub++) {
                float d = ue4m3f(blk[sub]);
                const uchar *q = blk + 4 + sub * 8;
                const float *xp = xs_ + sub * 16;
                float t = 0;
                for (int j = 0; j < 8; j++) {
                    t += kv[q[j] & 0xF] * xp[j];
                    t += kv[q[j] >> 4]  * xp[j + 8];
                }
                s += d * t;
            }
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s) * scale;
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

// ---------------------------------------------------------------- rope
// grid: (ceil(half_dim/32), n_heads, batch); vs = element stride per column


extern "C" __global__ void k_rope(float *v, const float *fr, rope_args a,
                                  const int *posp, int vs) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y;
    if (j >= a.half_dim || h >= a.n_heads) return;
    int pos = *posp + blockIdx.z;
    float ang = pos * fr[j];
    float c = cosf(ang) * a.mscale, s = sinf(ang) * a.mscale;
    float *p = v + (ulong64)blockIdx.z * vs + h * a.head_dim;
    int i0 = a.neox ? j : 2 * j;
    int i1 = a.neox ? j + a.half_dim : i0 + 1;
    float x0 = p[i0], x1 = p[i1];
    p[i0] = x0 * c - x1 * s;
    p[i1] = x0 * s + x1 * c;
}

// ------------------------------------------------- deepseek2 (R4.4.5 c1)
// The naive multi-head latent attention's layout, the device twin of
// model.c's mla_project and attn_output. Heads run key_length (hd) wide with
// the rope slice leading, so k_rope's leading-dims rotation is the
// publisher's: Q and K as [pe | nope], V as [v | 0]. Pure copies, no
// arithmetic, so every value is the CPU's bits for the same inputs.
//
// k_mla_q: qr [cols][qs] in the publisher's per-head order [nope | pe] into
// q [cols][qs] as [pe | nope]. grid (ceil(H*hd / 256), cols).
extern "C" __global__ void k_mla_q(const float *qr, float *q, int H, int hd,
                                   int rd, int qs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * hd) return;
    int h = i / hd, d = i - h * hd, nope = hd - rd;
    const float *src = qr + (ulong64)blockIdx.y * qs + (ulong64)h * hd;
    q[(ulong64)blockIdx.y * qs + i] = d < rd ? src[nope + d] : src[d - rd];
}
// k_mla_kv: K [k_pe | k_nope] and V [v | 0] per head from kva
// [cols][r + rd] (the latent, then the one shared rope key) and kvo
// [cols][H * (nope + vd)] (kv_b's per-head [k_nope | v]). kt and vt rows are
// kvs wide. grid (ceil(H*hd / 256), cols).
extern "C" __global__ void k_mla_kv(const float *kva, const float *kvo,
                                    float *kt, float *vt, int H, int hd, int rd,
                                    int r, int vd, int kvs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * hd) return;
    int h = i / hd, d = i - h * hd, nope = hd - rd;
    ulong64 c = blockIdx.y;
    const float *kv = kvo + c * (ulong64)H * (nope + vd) + (ulong64)h * (nope + vd);
    kt[c * kvs + i] = d < rd ? kva[c * (ulong64)(r + rd) + r + d] : kv[d - rd];
    vt[c * kvs + i] = d < vd ? kv[nope + d] : 0.0f;
}
// k_mla_pack_v: each head's first vd outputs of hd, packed for attn_output:
// o [cols][xs] -> p [cols][H * vd]. grid (ceil(H*vd / 256), cols).
extern "C" __global__ void k_mla_pack_v(const float *o, float *p, int H, int hd,
                                        int vd, int xs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * vd) return;
    int h = i / vd, e = i - h * vd;
    p[(ulong64)blockIdx.y * H * vd + i] = o[(ulong64)blockIdx.y * xs + (ulong64)h * hd + e];
}

// The absorbed form (R4.4.5 c2), the device twin of model.c's absorbed
// mla_project and attn_output: one KV head per token, [k_pe | normed latent]
// (rd + r wide), read by every query head as K and V. kvb is the layer's
// attn_kv_b dequantized at load, [H * kvw][r] with kvw = qn + vd: per head
// qn k-rows, then vd v-rows.
//
// k_mla_q_absorb: q [cols][qs], per head [q_pe | k_b^T q_nope] from qr
// [cols][H * qk] in the publisher's order [q_nope | q_pe]. The sum over the
// nope dims runs in the CPU's order. grid (ceil((rd + r) / 256), H, cols).
extern "C" __global__ void k_mla_q_absorb(const float *qr, const float *kvb,
                                          float *q, int H, int qk, int rd,
                                          int r, int kvw, int qs) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rd + r) return;
    int h = blockIdx.y, qn = qk - rd;
    ulong64 c = blockIdx.z;
    const float *src = qr + c * (ulong64)H * qk + (ulong64)h * qk;
    float *dst = q + c * qs + (ulong64)h * (rd + r);
    if (j < rd) { dst[j] = src[qn + j]; return; }
    int jj = j - rd;
    const float *row = kvb + (ulong64)h * kvw * r + jj;
    float acc = 0.0f;
    for (int d = 0; d < qn; d++) acc += src[d] * row[(ulong64)d * r];
    dst[j] = acc;
}
// k_mla_kv_absorb: the one KV head, [k_pe | latent], into both kt and vt
// (kvs wide) from kva [cols][r + rd] and the normed latent lat [cols][r].
// grid (ceil((rd + r) / 256), cols).
extern "C" __global__ void k_mla_kv_absorb(const float *kva, const float *lat,
                                           float *kt, float *vt, int r, int rd,
                                           int kvs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rd + r) return;
    ulong64 c = blockIdx.y;
    float v = i < rd ? kva[c * (ulong64)(r + rd) + r + i] : lat[c * (ulong64)r + i - rd];
    kt[c * kvs + i] = v;
    vt[c * kvs + i] = v;
}
// k_mla_v_absorb: each head's output latent (its last r of rd + r) through
// the head's vd v-rows, packed for attn_output: o [cols][xs] -> p
// [cols][H * vd]. One warp per output value. grid (ceil(vd / 8), H, cols),
// 256 threads.
extern "C" __global__ void k_mla_v_absorb(const float *o, const float *kvb,
                                          float *p, int H, int rd, int r,
                                          int qn, int vd, int xs) {
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int e = blockIdx.x * 8 + w, h = blockIdx.y;
    if (e >= vd) return;            // whole warps: e is uniform across a warp
    ulong64 c = blockIdx.z;
    const float *lo = o + c * xs + (ulong64)h * (rd + r) + rd;
    const float *row = kvb + ((ulong64)h * (qn + vd) + qn + e) * r;
    float acc = 0.0f;
    for (int j = lane; j < r; j += 32) acc += row[j] * lo[j];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) p[c * (ulong64)H * vd + (ulong64)h * vd + e] = acc;
}

// ------------------------------------------------------------- kv storage
// The cache is either fp16 (2 bytes/value) or q8_0 (32 values per 34-byte
// block: one fp16 scale + 32 int8 quants), selected at load and identical in
// layout to the CPU cache so the two paths share the same host buffer. All
// cache offsets below are therefore BYTE offsets, and the pointers are byte
// pointers: a q8_0 row is only 2-byte aligned, so no wider load is legal.
//
// q8_0 quantization here is the same arithmetic as q8_quant_row() in quants.c
// (amax/127 scale, round-half-away-from-zero, RN fp16 scale), so a row
// quantized on the GPU is bit-identical to the same row quantized on the CPU.

struct q8_blk { __half d; signed char qs[32]; };   // 34 bytes, 2-byte aligned

// The `q8` argument of every KV helper is the cache KIND: 0 fp16, 1 q8_0,
// 2 fp4 (16 values per 9-byte block: one UE4M3 scale byte + 16 E2M1
// nibbles, the --kv fp4 cache). The fp4 encoder repeats quants.c's
// fp4_quant_row step for step (UE4M3 ceiling of amax/6, nearest E2M1 with
// ties up, sign in bit 3, element j in the low nibble of byte j and element
// j+8 in its high nibble), so a row quantised here is byte-identical to the
// CPU's and to Metal's. An fp4 row is only byte-aligned.
__device__ __forceinline__ unsigned kv_ue4m3_ceil(float s) {
    if (!(s > 0.0f)) return 0;
    if (s >= 448.0f) return 0x7E;
    int e;
    float f = frexpf(s, &e);
    int E = e - 1 + 7;
    if (E >= 1) {
        int mn = (int)ceilf((f * 2.0f - 1.0f) * 8.0f);
        if (mn == 8) { mn = 0; E++; }
        if (E > 15 || (E == 15 && mn == 7)) return 0x7E;
        return (unsigned)((E << 3) | mn);
    }
    int mn = (int)ceilf(s * 512.0f);
    if (mn >= 8) return 0x08;
    return (unsigned)mn;
}
__device__ __forceinline__ unsigned kv_e2m1_code(float v) {
    float a = fabsf(v);
    unsigned i = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3
               : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.0f ? 6 : 7;
    return (v < 0.0f && i) ? (i | 8) : i;
}

// cache kinds: 0 f16, 1 q8_0, 2 fp4, 3 f32 (--kv f32, R6.33). Kind 3 is
// tested first everywhere: reaching a `q8 ?` test, a 3 would read as q8_0.
#define KV_ROW_BYTES(kv_dim, q8) \
    ((q8) == 3 ? (ulong64)(kv_dim) * 4 : (q8) == 2 ? (ulong64)((kv_dim) / 16) * 9 : \
     (q8) ? (ulong64)((kv_dim) / 32) * 34 : (ulong64)(kv_dim) * 2)

__device__ __forceinline__ void kv_store_row(unsigned char *cache,
                                             const float *src, int kv_dim,
                                             int q8, int i) {
    if (q8 == 3) {
        ((float *)cache)[i] = src[i];   // f32 rows: the projection, unrounded
    } else if (q8 == 2) {
        unsigned char *blk = cache + (ulong64)i * 9;
        const float *x = src + i * 16;
        float amax = 0;
        for (int j = 0; j < 16; j++) amax = fmaxf(amax, fabsf(x[j]));
        unsigned sc = kv_ue4m3_ceil(amax / 6.0f);
        float d = ue4m3f((uchar)sc);
        float id = d > 0 ? 1.0f / d : 0.0f;
        blk[0] = (unsigned char)sc;
        for (int j = 0; j < 8; j++)
            blk[1 + j] = (unsigned char)(kv_e2m1_code(x[j] * id) |
                                         (kv_e2m1_code(x[j + 8] * id) << 4));
    } else if (q8) {
        q8_blk *b = (q8_blk *)(cache + (ulong64)i * 34);
        const float *x = src + i * 32;
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[j]));
        float d  = amax / 127.0f;
        float id = d > 0 ? 1.0f / d : 0.0f;
        b->d = __float2half(d);
        for (int j = 0; j < 32; j++) b->qs[j] = (signed char)roundf(x[j] * id);
    } else {
        ((__half *)cache)[i] = __float2half(src[i]);
    }
}

// q * k for one head: paired accumulation, mirroring the fp16 path and
// vec_dot(T_Q8_0) in quants.c (per-block int sum, then scaled)
__device__ __forceinline__ float kv_dot(const unsigned char *row,
                                        const float *qh, int hd, int q8) {
    float s = 0;
    if (q8 == 3) {
        // the f16 path's paired accumulation, over f32 rows. Scalar loads: a
        // row staged in shared memory sits at an odd 32-bit stride (the
        // `| 1` bank padding), so it is 4-byte aligned, never 8 for a float2
        const float *k = (const float *)row;
        for (int i = 0; i < hd / 2; i++)
            s += qh[2 * i] * k[2 * i] + qh[2 * i + 1] * k[2 * i + 1];
    } else if (q8 == 2) {
        for (int b = 0; b < hd / 16; b++) {
            const unsigned char *blk = row + (ulong64)b * 9;
            float d = ue4m3f(blk[0]);
            const float *xp = qh + b * 16;
            float t = 0;
            for (int j = 0; j < 8; j++)
                t += xp[j] * kv_mxfp4[blk[1 + j] & 0xF]
                   + xp[j + 8] * kv_mxfp4[blk[1 + j] >> 4];
            s += d * t;
        }
    } else if (q8) {
        for (int b = 0; b < hd / 32; b++) {
            const q8_blk *blk = (const q8_blk *)(row + (ulong64)b * 34);
            const float *xp = qh + b * 32;
            float t = 0;
            for (int j = 0; j < 32; j += 2)
                t += xp[j] * blk->qs[j] + xp[j + 1] * blk->qs[j + 1];
            s += __half2float(blk->d) * t;
        }
    } else {
        const __half2 *k2 = (const __half2 *)row;
        for (int i = 0; i < hd / 2; i++) {
            float2 kf = __half22float2(k2[i]);
            // paired add reassociates FP vs. a sequential accumulation;
            // temp-0 gate covered it on tested models
            s += qh[2 * i] * kf.x + qh[2 * i + 1] * kf.y;
        }
    }
    return s;
}

// the value pair at element offset 2*i2 of one head's row. Element pairs never
// straddle a q8 block (32 is even), so one block lookup serves both.
__device__ __forceinline__ float2 kv_pair(const unsigned char *row,
                                          int i2, int q8) {
    if (q8 == 3)   // two scalar loads: a staged row is 4-byte aligned only (kv_dot)
        return make_float2(((const float *)row)[2 * i2], ((const float *)row)[2 * i2 + 1]);
    if (q8 == 2) {
        const unsigned char *blk = row + (ulong64)(i2 / 8) * 9;
        float d = ue4m3f(blk[0]);
        int j = (2 * i2) & 15;
        unsigned c0 = j < 8 ? (blk[1 + j] & 0xF) : (blk[1 + j - 8] >> 4);
        unsigned c1 = j + 1 < 8 ? (blk[1 + j + 1] & 0xF) : (blk[1 + j + 1 - 8] >> 4);
        return make_float2(d * kv_mxfp4[c0], d * kv_mxfp4[c1]);
    }
    if (q8) {
        const q8_blk *blk = (const q8_blk *)(row + (ulong64)(i2 / 16) * 34);
        float d = __half2float(blk->d);
        int j = (2 * i2) & 31;
        return make_float2(d * blk->qs[j], d * blk->qs[j + 1]);
    }
    return __half22float2(((const __half2 *)row)[i2]);
}

// Absolute position -> cache row. A ring layer owns `ring` rows and recycles
// them, so position t lives at t % ring; ring == 0 is the flat layout where the
// row IS the position. Every KV address in the attention kernels goes through
// this: the CPU path proved bit-identical with the same mapping, and a kernel
// that skipped it read a row holding a different token (nan, RTX 3070, partial
// split, 2026-08-30).
__device__ __forceinline__ ulong64 kv_slot(int t, int ring) {
    return (ulong64)(ring > 0 ? t % ring : t);
}

// grid.y = token column; cache rows for consecutive positions are contiguous

// q8 / l_off describe the K cache, vq8 / v_off the V cache: the two differ
// under --kv k8v4 (K q8_0, V fp4), so each side computes its own row and
// unit count. The grid covers max(units_k, units_v) threads.
__device__ __forceinline__ int kv_units(int kv_dim, int q8) {
    return q8 == 3 ? kv_dim : q8 == 2 ? kv_dim / 16 : q8 ? kv_dim / 32 : kv_dim;
}

// tap (R6.161.1, a test seam; NULL off): the floats each stored unit came
// from, written to [layer][position][K, V][tap_stride] of a harness's mapped
// host buffer (tap_base is the layer's offset). Arithmetic is unchanged.
__device__ __forceinline__ void kv_tap_unit(float *t, const float *src, int q8, int i) {
    int n = q8 == 1 ? 32 : q8 == 2 ? 16 : 1;
    for (int j = 0; j < n; j++) t[i * n + j] = src[i * n + j];
}

extern "C" __global__ void k_store_kv(const float *k, const float *v,
                                      unsigned char *kc, unsigned char *vc,
                                      int kv_dim, ulong64 l_off,
                                      const int *posp, int q8, int ring,
                                      ulong64 v_off, int vq8,
                                      float *tap, int tap_npos, int tap_stride,
                                      ulong64 tap_base) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int p = *posp + blockIdx.y;
    ulong64 slot = kv_slot(p, ring);
    const float *ks = k + (ulong64)blockIdx.y * kv_dim;
    const float *vs = v + (ulong64)blockIdx.y * kv_dim;
    float *tk = tap && p < tap_npos ? tap + tap_base + (ulong64)p * 2 * tap_stride : NULL;
    if (i < kv_units(kv_dim, q8)) {
        kv_store_row(kc + l_off + slot * KV_ROW_BYTES(kv_dim, q8), ks, kv_dim, q8, i);
        if (tk) kv_tap_unit(tk, ks, q8, i);
    }
    if (i < kv_units(kv_dim, vq8)) {
        kv_store_row(vc + v_off + slot * KV_ROW_BYTES(kv_dim, vq8), vs, kv_dim, vq8, i);
        if (tk) kv_tap_unit(tk + tap_stride, vs, vq8, i);
    }
}

// ---------------------------------------------------------------- attention
// One block per (head, token): scores -> softmax -> weighted value sum.
// att scratch is MVB planes of [n_head][n_ctx].


// byte offset of head kvh's slice within a cache row
__device__ __forceinline__ ulong64 kv_head_off(int kvh, int hd, int q8) {
    return q8 == 3 ? (ulong64)(kvh * hd) * 4
         : q8 == 2 ? (ulong64)(kvh * hd / 16) * 9
         : q8      ? (ulong64)(kvh * hd / 32) * 34 : (ulong64)(kvh * hd) * 2;
}

// sinks: gpt-oss per-head learned attention-sink logits for this layer, or
// NULL. Transcribed from softmax_sink() in model.c: the sink joins the max
// scan and the denominator but has NO value row, so the probabilities over
// real positions sum to < 1 and the head's output shrinks. The sink competes
// against ALREADY-SCALED scores; it is not itself scaled.
// Position-chunk cap for the V accumulation. nchunk*lanes never exceeds the
// block, so the partial buffer is bounded at tpg*2 floats regardless.
#define ATTN_VMAX 8

extern "C" __global__ void k_attn(const float *q, const unsigned char *kc,
                                  const unsigned char *vc, float *att, float *out,
                                  attn_args a, const int *posp,
                                  const float *sinks) {
    __shared__ float red[256];
    __shared__ float vpart[256 * 2];   // nchunk*lanes <= tpg <= 256
    int h = blockIdx.x, tid = threadIdx.x, tpg = blockDim.x;
    int tk = blockIdx.y;                 // token column in the tile
    int pos = *posp + tk;
    int hd = a.head_dim;
    int kvh = h / (a.n_head / a.n_head_kv);
    int kv_dim = a.n_head_kv * hd;
    ulong64 row_b = KV_ROW_BYTES(kv_dim, a.q8);
    ulong64 base  = a.l_off + kv_head_off(kvh, hd, a.q8);
    ulong64 row_v = KV_ROW_BYTES(kv_dim, a.vq8);
    ulong64 base_v = a.v_off + kv_head_off(kvh, hd, a.vq8);
    int t0 = 0;                          // sliding-window start
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1;
    const float *qh = q + (ulong64)tk * a.qs + h * hd;
    float *ah = att + ((ulong64)tk * a.n_head + h) * a.n_ctx;

    for (int t = t0 + tid; t <= pos; t += tpg)
        ah[t] = kv_dot(kc + base + kv_slot(t, a.ring) * row_b, qh, hd, a.q8) * a.scale;
    __syncthreads();

    // max
    float mx = -1e30f;
    for (int t = t0 + tid; t <= pos; t += tpg) mx = fmaxf(mx, ah[t]);
    red[tid] = mx;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    mx = red[0];
    if (sinks && sinks[h] > mx) mx = sinks[h];
    __syncthreads();
    // exp + sum
    float sum = 0;
    for (int t = t0 + tid; t <= pos; t += tpg) {
        float e = expf(ah[t] - mx);
        ah[t] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    sum = red[0];
    if (sinks) sum += expf(sinks[h] - mx);
    __syncthreads();

    // V accumulation, spread over the whole block. `lanes` float2 dims x
    // `nchunk` disjoint position strides; each thread owns one (lane, chunk)
    // pair, and the partials are summed per lane below.
    const int lanes  = hd / 2;
    int nchunk = lanes > 0 ? tpg / lanes : 1;
    if (nchunk < 1) nchunk = 1;
    if (nchunk > ATTN_VMAX) nchunk = ATTN_VMAX;
    const int vlane  = lanes > 0 ? tid % lanes : 0;
    const int vchunk = lanes > 0 ? tid / lanes : 0;

    // Parallel path only when every lane is covered by the block. With
    // lanes > tpg (head_dim > 512, which gemma4 can reach) the chunking would
    // leave the upper dims unwritten, so that case keeps the original loop.
    if (lanes > 0 && lanes <= tpg) {
    if (vchunk < nchunk && vlane < lanes) {
        float o0 = 0, o1 = 0;
        for (int t = t0 + vchunk; t <= pos; t += nchunk) {
            float2 vf = kv_pair(vc + base_v + kv_slot(t, a.ring) * row_v, vlane, a.vq8);
            o0 += ah[t] * vf.x;
            o1 += ah[t] * vf.y;
        }
        vpart[(vchunk * lanes + vlane) * 2 + 0] = o0;
        vpart[(vchunk * lanes + vlane) * 2 + 1] = o1;
    }
    __syncthreads();
    for (int i2 = tid; i2 < lanes; i2 += tpg) {
        float s0 = 0, s1 = 0;
        for (int c = 0; c < nchunk; c++) {
            s0 += vpart[(c * lanes + i2) * 2 + 0];
            s1 += vpart[(c * lanes + i2) * 2 + 1];
        }
        out[(ulong64)tk * a.os + h * hd + 2 * i2]     = s0 / sum;
        out[(ulong64)tk * a.os + h * hd + 2 * i2 + 1] = s1 / sum;
    }
    } else {
        for (int i2 = tid; i2 < lanes; i2 += tpg) {
            float o0 = 0, o1 = 0;
            for (int t = t0; t <= pos; t++) {
                float2 vf = kv_pair(vc + base_v + kv_slot(t, a.ring) * row_v, i2, a.vq8);
                o0 += ah[t] * vf.x;
                o1 += ah[t] * vf.y;
            }
            out[(ulong64)tk * a.os + h * hd + 2 * i2]     = o0 / sum;
            out[(ulong64)tk * a.os + h * hd + 2 * i2 + 1] = o1 / sum;
        }
    }
}

// ------------------------------------------------ tiled prefill attention
// C2 step 1 (RUNNER_CUDA_ATTN_TILE, see tile_attn in cuda.c). k_attn above
// runs one block per (head, token) and reads every K and V row of the
// context from global memory for each of them: a prompt of L tokens on a
// model with G query heads per KV head reads the cache G * L times, and the
// scores make a round trip through global scratch. This kernel gives one
// block a KV head, up to R / G of its query heads' rows (or R heads at one
// token when G >= R) and a strip of query tokens, and walks the strip's key
// range in tiles of TK rows staged in shared memory, so each cache row is
// read once per R query rows.
//
// The tiling follows the design of the published flash-attention kernels
// (tiles of keys staged on chip, every query row of the block reusing them);
// the arithmetic is k_attn's own, kept to the same two passes:
//   pass 1: every score q.k * scale, through the unchanged kv_dot on the
//           staged row (the cache's own bytes, so q8_0 and fp4 rows keep
//           their per-block association), and each row's maximum;
//   pass 2: the same scores recomputed by the same call, expf(s - max),
//           their sum, and the weighted V rows through kv_pair.
// Scores and maxima are therefore bit-identical to k_attn's; only the order
// of the softmax denominator's sum and of the V accumulation differ, so the
// obligation is k_attn's: token-identical to the CPU scalar route, logits
// not bit-identical, gated empirically (test-gpu-identity, cpu_cuda_check).
// Keys a row may not see (causal, sliding window) contribute exp = 0, which
// leaves an fp32 sum unchanged; rows past the strip are zero.
//
// Shared memory: q rows [R][hd+1] floats, one K or V tile [TK][bws] words
// (row bytes rounded up to an odd word count so lanes reading different rows
// hit different banks), the probabilities [R][TK] and the row max and sum.
// Rows are r = hi * qs + ti (query head hi of the block, token ti of the
// strip). Launch: 256 threads, grid (n_kv * ngh, ceil(tn / qs)).
#define AT_THREADS 256
template <int R, int TK>
__device__ __forceinline__ void attn_tile_body(const float *q, const unsigned char *kc,
                                               const unsigned char *vc, float *out,
                                               const attn_args &a, const int *posp,
                                               const float *sinks, int tn, int hb,
                                               int qs) {
    extern __shared__ float at_sm[];
    const int hd = a.head_dim, tid = threadIdx.x;
    const int G = a.n_head / a.n_head_kv;
    const int ngh = (G + hb - 1) / hb;
    const int kvh = blockIdx.x / ngh, hg = blockIdx.x % ngh;
    const int h0 = kvh * G + hg * hb;
    const int nh = G - hg * hb < hb ? G - hg * hb : hb;
    const int tk0 = blockIdx.y * qs;
    const int nt = tn - tk0 < qs ? tn - tk0 : qs;
    const int pos0 = *posp;
    const int kv_dim = a.n_head_kv * hd;
    const ulong64 row_b = KV_ROW_BYTES(kv_dim, a.q8), row_v = KV_ROW_BYTES(kv_dim, a.vq8);
    const ulong64 base = a.l_off + kv_head_off(kvh, hd, a.q8);
    const ulong64 base_v = a.v_off + kv_head_off(kvh, hd, a.vq8);
    const int kbytes = (int)KV_ROW_BYTES(hd, a.q8), vbytes = (int)KV_ROW_BYTES(hd, a.vq8);
    const int kws = ((kbytes + 3) / 4) | 1, vws = ((vbytes + 3) / 4) | 1;
    const int bws = kws > vws ? kws : vws;
    const int qst = hd + 1;
    float *Q = at_sm;                                 // [R][qst]
    unsigned *KV = (unsigned *)(Q + R * qst);         // [TK][bws]
    float *P = (float *)(KV + TK * bws);              // [R][TK]
    float *rmax = P + R * TK;                         // [R]
    float *rsum = rmax + R;                           // [R]

    for (int i = tid; i < R * hd; i += AT_THREADS) {
        int r = i / hd, d = i - r * hd;
        int hi = r / qs, ti = r - hi * qs;
        float v = 0.0f;
        if (hi < nh && ti < nt) v = q[(ulong64)(tk0 + ti) * a.qs + (ulong64)(h0 + hi) * hd + d];
        Q[r * qst + d] = v;
    }
    // the strip's key range: the first row's window start to the last row
    const int plast = pos0 + tk0 + nt - 1;
    int klo = 0;
    if (a.window > 0) {
        int f = pos0 + tk0 - a.window + 1;
        klo = f > 0 ? f : 0;
    }
    enum { DPT = (R * TK + AT_THREADS - 1) / AT_THREADS };      // scores per thread
    float mx[DPT];
    #pragma unroll
    for (int j = 0; j < DPT; j++) mx[j] = -1e30f;

    // stage the cache rows [kt, kt + TK) of one side (K or V) as raw bytes
    auto stage = [&](const unsigned char *cache, ulong64 b0, ulong64 rb, int nbytes,
                     int ws, int kt) {
        // whole words when the head slice is word aligned and a whole number
        // of words long (fp16 always is; a q8_0 row at head width 96 or an
        // fp4 row at 80 is not, and its tail bytes would go unstaged)
        if (((b0 | rb | (ulong64)nbytes) & 3) == 0) {
            int nw = nbytes / 4;
            for (int i = tid; i < TK * nw; i += AT_THREADS) {
                int k = i / nw, w = i - k * nw, t = kt + k;
                unsigned v = 0u;
                if (t <= plast)
                    v = *(const unsigned *)(cache + b0 + kv_slot(t, a.ring) * rb + (ulong64)w * 4);
                KV[k * ws + w] = v;
            }
        } else {
            for (int i = tid; i < TK * nbytes; i += AT_THREADS) {
                int k = i / nbytes, c = i - k * nbytes, t = kt + k;
                unsigned char v = 0;
                if (t <= plast) v = cache[b0 + kv_slot(t, a.ring) * rb + (ulong64)c];
                ((unsigned char *)(KV + k * ws))[c] = v;
            }
        }
    };

    // ---- pass 1: row maxima ----
    for (int kt = klo; kt <= plast; kt += TK) {
        __syncthreads();
        stage(kc, base, row_b, kbytes, bws, kt);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < DPT; j++) {
            int idx = tid + j * AT_THREADS;
            if (idx >= R * TK) break;
            int r = idx / TK, k = idx - r * TK, t = kt + k;
            int hi = r / qs, ti = r - hi * qs;
            int pr = pos0 + tk0 + ti;
            int t0r = (a.window > 0 && pr - a.window + 1 > 0) ? pr - a.window + 1 : 0;
            if (hi < nh && ti < nt && t >= t0r && t <= pr) {
                float sc = kv_dot((const unsigned char *)(KV + k * bws), Q + r * qst, hd, a.q8) * a.scale;
                mx[j] = fmaxf(mx[j], sc);
            }
        }
    }
    // rows share a lane group of TK consecutive lanes (TK divides 32)
    #pragma unroll
    for (int j = 0; j < DPT; j++) {
        float v = mx[j];
        for (int off = TK / 2; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        int idx = tid + j * AT_THREADS;
        if (idx < R * TK && idx % TK == 0) {
            int r = idx / TK, hi = r / qs;
            if (sinks && hi < nh && sinks[h0 + hi] > v) v = sinks[h0 + hi];
            rmax[r] = v;
        }
    }

    // ---- pass 2: probabilities, their sum and the weighted values ----
    // (row, value pair) outputs per thread: the host launches only when
    // R * head_dim <= 4096 (32 rows at <= 128, 16 rows at <= 256)
    enum { OPT = 4096 / 2 / AT_THREADS };
    const int P2 = hd / 2;
    float2 acc[OPT];
    #pragma unroll
    for (int j = 0; j < OPT; j++) acc[j] = make_float2(0.0f, 0.0f);
    float sm_[DPT];
    #pragma unroll
    for (int j = 0; j < DPT; j++) sm_[j] = 0.0f;
    for (int kt = klo; kt <= plast; kt += TK) {
        __syncthreads();
        stage(kc, base, row_b, kbytes, bws, kt);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < DPT; j++) {
            int idx = tid + j * AT_THREADS;
            if (idx >= R * TK) break;
            int r = idx / TK, k = idx - r * TK, t = kt + k;
            int hi = r / qs, ti = r - hi * qs;
            int pr = pos0 + tk0 + ti;
            int t0r = (a.window > 0 && pr - a.window + 1 > 0) ? pr - a.window + 1 : 0;
            float pv = 0.0f;
            if (hi < nh && ti < nt && t >= t0r && t <= pr) {
                float sc = kv_dot((const unsigned char *)(KV + k * bws), Q + r * qst, hd, a.q8) * a.scale;
                pv = expf(sc - rmax[r]);
            }
            sm_[j] += pv;
            P[r * TK + k] = pv;
        }
        __syncthreads();
        stage(vc, base_v, row_v, vbytes, bws, kt);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < OPT; j++) {
            int idx = tid + j * AT_THREADS;
            if (idx >= R * P2) break;
            int r = idx / P2, i2 = idx - r * P2;
            float2 o = acc[j];
            for (int k = 0; k < TK; k++) {
                float pk = P[r * TK + k];
                float2 vf = kv_pair((const unsigned char *)(KV + k * bws), i2, a.vq8);
                o.x += pk * vf.x;
                o.y += pk * vf.y;
            }
            acc[j] = o;
        }
    }
    #pragma unroll
    for (int j = 0; j < DPT; j++) {
        float v = sm_[j];
        for (int off = TK / 2; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        int idx = tid + j * AT_THREADS;
        if (idx < R * TK && idx % TK == 0) {
            int r = idx / TK, hi = r / qs;
            if (sinks && hi < nh) v += expf(sinks[h0 + hi] - rmax[r]);
            rsum[r] = v;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < OPT; j++) {
        int idx = tid + j * AT_THREADS;
        if (idx >= R * P2) break;
        int r = idx / P2, i2 = idx - r * P2;
        int hi = r / qs, ti = r - hi * qs;
        if (hi >= nh || ti >= nt) continue;
        float s = rsum[r];
        ulong64 o = (ulong64)(tk0 + ti) * a.os + (ulong64)(h0 + hi) * hd + 2 * i2;
        out[o]     = acc[j].x / s;
        out[o + 1] = acc[j].y / s;
    }
}

// head_dim <= 128: 32 query rows, 32-key tiles
extern "C" __global__ void __launch_bounds__(AT_THREADS)
k_attn_tile32(const float *q, const unsigned char *kc, const unsigned char *vc,
              float *out, attn_args a, const int *posp, const float *sinks,
              int tn, int hb, int qs) {
    attn_tile_body<32, 32>(q, kc, vc, out, a, posp, sinks, tn, hb, qs);
}
// head_dim <= 256: 16 query rows, 16-key tiles (the same shared footprint)
extern "C" __global__ void __launch_bounds__(AT_THREADS)
k_attn_tile16(const float *q, const unsigned char *kc, const unsigned char *vc,
              float *out, attn_args a, const int *posp, const float *sinks,
              int tn, int hb, int qs) {
    attn_tile_body<16, 16>(q, kc, vc, out, a, posp, sinks, tn, hb, qs);
}
// head_dim <= 512 (gemma-4's global layers): 8 query rows, 8-key tiles, still
// R * head_dim <= 4096 outputs a block
extern "C" __global__ void __launch_bounds__(AT_THREADS)
k_attn_tile8(const float *q, const unsigned char *kc, const unsigned char *vc,
             float *out, attn_args a, const int *posp, const float *sinks,
             int tn, int hb, int qs) {
    attn_tile_body<8, 8>(q, kc, vc, out, a, posp, sinks, tn, hb, qs);
}

// --------------------------------------------------- flash-decoding attention
// Decode (batch==1, one query token, long KV) attention. The plain k_attn runs
// one block per (head, token): a 4B decode step is 32 blocks on a 46-SM GPU,
// each re-reading the whole fp16 KV cache serially. These two kernels split the
// KV range across ATTN_SPLITS blocks per head (fixed, compile-time constant, so
// the CUDA graph stays valid across positions) and merge the partials:
//
//   k_attn_dec  : grid (n_head, ATTN_SPLITS, tn). Each (head, split) block
//                 computes softmax over its on-device-computed KV slice with
//                 the SAME within-slice reduction structure as k_attn (paired
//                 q*k, strided-then-tree max/sum, sequential weighted-V), and
//                 writes an un-normalised partial: weighted-V + local max +
//                 local sum. Empty slices write a -inf-max sentinel.
//   k_attn_merge: grid (n_head, tn). Combines the ATTN_SPLITS partials with a
//                 global max and the standard exp(m_j - M) rescale, divides by
//                 the merged sum, writes out. Merge order is fixed (0..SPLITS)
//                 so it is deterministic across positions.
//
// The cross-slice merge reassociates the softmax sum (extra exp(m_j - M) and a
// regrouped add) relative to k_attn's single global reduction, so identity is
// not bitwise and is verified empirically by kernel-verify. Within a slice the
// order is preserved. Partials scratch layout per (tk, head, split):
//   [0..hd)  un-normalised weighted V ; [hd] local max ; [hd+1] local sum.

#define ATTN_SPLITS 8

// LAUNCH INVARIANT: blockDim.x must be a power of two and <= 128 (red[]'s
// size) for the tree reduction and shared indexing here. Host launches with 128.
extern "C" __global__ void k_attn_dec(const float *q, const unsigned char *kc,
                                      const unsigned char *vc, float *att, float *part,
                                      attn_args a, const int *posp) {
    __shared__ float red[128];
    int h = blockIdx.x, sp = blockIdx.y, tk = blockIdx.z;
    int tid = threadIdx.x, tpg = blockDim.x;
    int pos = *posp + tk;
    int hd = a.head_dim;
    int kvh = h / (a.n_head / a.n_head_kv);
    int kv_dim = a.n_head_kv * hd;
    ulong64 row_b = KV_ROW_BYTES(kv_dim, a.q8);
    ulong64 base  = a.l_off + kv_head_off(kvh, hd, a.q8);
    ulong64 row_v = KV_ROW_BYTES(kv_dim, a.vq8);
    ulong64 base_v = a.v_off + kv_head_off(kvh, hd, a.vq8);
    int t0 = 0;
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1;
    int total = pos + 1 - t0;
    int slice = (total + ATTN_SPLITS - 1) / ATTN_SPLITS;     // on-device from pos
    int s0 = t0 + sp * slice;
    int s1 = s0 + slice;
    if (s1 > pos + 1) s1 = pos + 1;
    float *P = part + (((ulong64)tk * a.n_head + h) * ATTN_SPLITS + sp) * (hd + 2);
    if (s0 >= s1) {                       // empty slice: sentinel, skipped in merge
        if (tid == 0) { P[hd] = -1e30f; P[hd + 1] = 0.f; }
        return;
    }
    const float *qh = q + (ulong64)tk * a.qs + h * hd;
    float *ah = att + ((ulong64)tk * a.n_head + h) * a.n_ctx;

    for (int t = s0 + tid; t < s1; t += tpg)
        ah[t] = kv_dot(kc + base + kv_slot(t, a.ring) * row_b, qh, hd, a.q8) * a.scale;
    __syncthreads();
    float mx = -1e30f;
    for (int t = s0 + tid; t < s1; t += tpg) mx = fmaxf(mx, ah[t]);
    red[tid] = mx;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float sum = 0;
    for (int t = s0 + tid; t < s1; t += tpg) {
        float e = expf(ah[t] - mx);
        ah[t] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    sum = red[0];
    __syncthreads();
    for (int i2 = tid; i2 < hd / 2; i2 += tpg) {
        float o0 = 0, o1 = 0;
        for (int t = s0; t < s1; t++) {
            float2 vf = kv_pair(vc + base_v + kv_slot(t, a.ring) * row_v, i2, a.vq8);
            o0 += ah[t] * vf.x;
            o1 += ah[t] * vf.y;
        }
        P[2 * i2]     = o0;               // un-normalised (merge divides by sum)
        P[2 * i2 + 1] = o1;
    }
    if (tid == 0) { P[hd] = mx; P[hd + 1] = sum; }
}

// sinks: same contract as k_attn. The sink joins at the GLOBAL reduction —
// it competes in the merged max and adds one exp term to the merged
// denominator, and since it has no value row the numerator is untouched, so
// the split partials (k_attn_dec / k_attn_dec_seq) need no sink awareness.
extern "C" __global__ void k_attn_merge(float *out, const float *part,
                                        attn_args a, const int *posp,
                                        const float *sinks) {
    int h = blockIdx.x, tk = blockIdx.y;
    int tid = threadIdx.x, tpg = blockDim.x;
    int hd = a.head_dim;
    const float *base = part + ((ulong64)tk * a.n_head + h) * ATTN_SPLITS * (hd + 2);
    float M = -1e30f;
    for (int sp = 0; sp < ATTN_SPLITS; sp++)
        M = fmaxf(M, base[sp * (hd + 2) + hd]);
    if (sinks && sinks[h] > M) M = sinks[h];
    float L = 0.f;
    for (int sp = 0; sp < ATTN_SPLITS; sp++) {
        float m = base[sp * (hd + 2) + hd];
        if (m <= -1e29f) continue;
        L += base[sp * (hd + 2) + hd + 1] * expf(m - M);
    }
    if (sinks) L += expf(sinks[h] - M);
    for (int i = tid; i < hd; i += tpg) {
        float acc = 0.f;
        for (int sp = 0; sp < ATTN_SPLITS; sp++) {
            const float *P = base + sp * (hd + 2);
            float m = P[hd];
            if (m <= -1e29f) continue;
            acc += P[i] * expf(m - M);
        }
        out[(ulong64)tk * a.os + h * hd + i] = acc / L;
    }
}

// ============================================================================
// Batched decode: one token for each of N *independent* sequences (Phase 6)
// ============================================================================
//
// The prefill tile kernels above batch N tokens of ONE sequence: consecutive
// positions, one KV cache, so a single base position and a single cache
// pointer describe the whole tile. Continuous batching needs the other shape
// — N tokens of N DIFFERENT sequences, each at its own position, each writing
// and reading its own KV region — and that is the only thing the kernels below
// change. Every column is still computed exactly as a lone token would be.
//
// Two mechanical differences from the tile kernels, and nothing else:
//
//   posp is an ARRAY indexed by the token column, not a base + column offset.
//   kcp/vcp are ARRAYS of device pointers, one KV cache per sequence, so no
//   sequence's rows are reachable from another's column.
//
// The numerical contract is the point. `k_gemv_*_b` below decode each weight
// once and FMA it into MODEL_BATCH_MAX accumulators, in the same lane mapping
// and the same warp-reduction tree as the batch-1 `k_gemv_*` they twin — so
// column t's result is BITWISE what k_gemv_* computes for that column alone.
// That is why cuda.c pairs each batched kernel with the batch-1 kernel it
// mirrors rather than reusing the prefill GEMMs, which are faster and would
// reassociate. Identity is not an accident here; it is the selection rule —
// and when a k_gemv_* body is rewritten, its twin below must be rewritten with
// it or the rule quietly stops holding (it did, for three weeks in 2026-07).
// What holds it down is tests/test_batch.c run on a QUANTIZED model: `make
// test` runs it on test-q8.gguf for exactly that reason, because the F32
// fixture takes k_mv_f32/k_mv_f32_b and never touches this family at all.

// grid: (ceil(half_dim/32), n_heads, batch); pos per column
extern "C" __global__ void k_rope_seq(float *v, const float *fr, rope_args a,
                                      const int *posp, int vs) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y;
    if (j >= a.half_dim || h >= a.n_heads) return;
    int pos = posp[blockIdx.z];
    float ang = pos * fr[j];
    float c = cosf(ang) * a.mscale, s = sinf(ang) * a.mscale;
    float *p = v + (ulong64)blockIdx.z * vs + h * a.head_dim;
    int i0 = a.neox ? j : 2 * j;
    int i1 = a.neox ? j + a.half_dim : i0 + 1;
    float x0 = p[i0], x1 = p[i1];
    p[i0] = x0 * c - x1 * s;
    p[i1] = x0 * s + x1 * c;
}

// grid.y = sequence column; each column stores into its OWN cache at its OWN
// position, so two sequences at the same position never collide
extern "C" __global__ void k_store_kv_seq(const float *k, const float *v,
                                          const ulong64 *kcp, const ulong64 *vcp,
                                          int kv_dim, ulong64 l_off,
                                          const int *posp, int q8, int ring,
                                          ulong64 v_off, int vq8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int sq = blockIdx.y;
    ulong64 slot = kv_slot(posp[sq], ring);
    const float *ks = k + (ulong64)sq * kv_dim;
    const float *vs = v + (ulong64)sq * kv_dim;
    if (i < kv_units(kv_dim, q8))
        kv_store_row((unsigned char *)kcp[sq] + l_off + slot * KV_ROW_BYTES(kv_dim, q8),
                     ks, kv_dim, q8, i);
    if (i < kv_units(kv_dim, vq8))
        kv_store_row((unsigned char *)vcp[sq] + v_off + slot * KV_ROW_BYTES(kv_dim, vq8),
                     vs, kv_dim, vq8, i);
}

struct tree_anc_map {
    int     pos_base;
    ulong64 anc_nibbles; // 16 x 4-bit physical offsets [0..15] for depths 0..15
};

__device__ __forceinline__ tree_anc_map
tree_make_map(int pos_base, unsigned mask) {
    tree_anc_map m;
    m.pos_base = pos_base;
    ulong64 nib = 0ULL;
    int n = 0;
    while (mask && n < 16) {
        ulong64 idx = (ulong64)(__ffs((int)mask) - 1) & 15ULL;
        nib |= (idx << (n * 4));
        mask &= mask - 1u;
        n++;
    }
    m.anc_nibbles = nib;
    return m;
}

template <bool TREE>
__device__ __forceinline__ ulong64
kv_slot_t(int t, int ring, const tree_anc_map &tm) {
    int phys = t;
    if (TREE && t >= tm.pos_base) {
        unsigned d = (unsigned)(t - tm.pos_base) & 15u;
        phys = tm.pos_base + (int)((tm.anc_nibbles >> (d * 4u)) & 15ULL);
    }
    return kv_slot(phys, ring);
}

// Flash-decoding attention over N sequences (TREE=false) or W<=16 speculative
// tree nodes (TREE=true, mapping logical position t >= pos_base to node
// ancestry physical KV slot pos_base + anc[t - pos_base] at 0 ULP).
// LAUNCH INVARIANT: blockDim.x must be a power of two and <= 128 (red[]'s
// size) for the tree reduction and shared indexing here. Host launches with 128.
template <bool TREE>
__device__ __forceinline__ void
attn_dec_seq_body(const float *q, const ulong64 *kcp, const ulong64 *vcp,
                  float *att, float *part, const attn_args &a, const int *posp,
                  const tree_anc_map &tm) {
    __shared__ float red[128];
    int h = blockIdx.x, sp = blockIdx.y, tk = blockIdx.z;
    int tid = threadIdx.x, tpg = blockDim.x;
    int pos = posp[tk];
    const unsigned char *kc = (const unsigned char *)kcp[tk];
    const unsigned char *vc = (const unsigned char *)vcp[tk];
    int hd = a.head_dim;
    int kvh = h / (a.n_head / a.n_head_kv);
    int kv_dim = a.n_head_kv * hd;
    ulong64 row_b = KV_ROW_BYTES(kv_dim, a.q8);
    ulong64 base  = a.l_off + kv_head_off(kvh, hd, a.q8);
    ulong64 row_v = KV_ROW_BYTES(kv_dim, a.vq8);
    ulong64 base_v = a.v_off + kv_head_off(kvh, hd, a.vq8);
    int t0 = 0;
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1;
    int total = pos + 1 - t0;
    int slice = (total + ATTN_SPLITS - 1) / ATTN_SPLITS;
    int s0 = t0 + sp * slice;
    int s1 = s0 + slice;
    if (s1 > pos + 1) s1 = pos + 1;
    float *P = part + (((ulong64)tk * a.n_head + h) * ATTN_SPLITS + sp) * (hd + 2);
    if (s0 >= s1) {                       // empty slice: sentinel, skipped in merge
        if (tid == 0) { P[hd] = -1e30f; P[hd + 1] = 0.f; }
        return;
    }
    const float *qh = q + (ulong64)tk * a.qs + h * hd;
    float *ah = att + ((ulong64)tk * a.n_head + h) * a.n_ctx;

    for (int t = s0 + tid; t < s1; t += tpg)
        ah[t] = kv_dot(kc + base + kv_slot_t<TREE>(t, a.ring, tm) * row_b, qh, hd, a.q8) * a.scale;
    __syncthreads();
    float mx = -1e30f;
    for (int t = s0 + tid; t < s1; t += tpg) mx = fmaxf(mx, ah[t]);
    red[tid] = mx;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float sum = 0;
    for (int t = s0 + tid; t < s1; t += tpg) {
        float e = expf(ah[t] - mx);
        ah[t] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    sum = red[0];
    __syncthreads();
    for (int i2 = tid; i2 < hd / 2; i2 += tpg) {
        float o0 = 0, o1 = 0;
        for (int t = s0; t < s1; t++) {
            float2 vf = kv_pair(vc + base_v + kv_slot_t<TREE>(t, a.ring, tm) * row_v, i2, a.vq8);
            o0 += ah[t] * vf.x;
            o1 += ah[t] * vf.y;
        }
        P[2 * i2]     = o0;
        P[2 * i2 + 1] = o1;
    }
    if (tid == 0) { P[hd] = mx; P[hd + 1] = sum; }
}

extern "C" __global__ void k_attn_dec_seq(const float *q, const ulong64 *kcp,
                                          const ulong64 *vcp, float *att,
                                          float *part, attn_args a,
                                          const int *posp) {
    tree_anc_map tm = { 0, 0ULL };
    attn_dec_seq_body<false>(q, kcp, vcp, att, part, a, posp, tm);
}

extern "C" __global__ void k_attn_dec_tree(const float *q, const ulong64 *kcp,
                                           const ulong64 *vcp, float *att,
                                           float *part, attn_args a,
                                           const int *posp, const unsigned *tree_mask,
                                           int pos_base) {
    tree_anc_map tm = tree_make_map(pos_base, tree_mask[blockIdx.z]);
    attn_dec_seq_body<true>(q, kcp, vcp, att, part, a, posp, tm);
}

// ---- multi-column twins of the decode GEMVs ----
//
// Two requirements pull in opposite directions here.
//
// IDENTITY says each column must emit the same FMA sequence, in the same
// order, with the same warp_sum tree, as the batch-1 k_gemv_* kernel it
// replaces. That fixes the arithmetic completely; the only freedom left is
// where x is read from, and reading it from shared memory changes no value.
//
// SPEED says the column loop must be unrolled — a runtime trip count costs
// more than the wasted columns it saves, measured. But an unrolled loop has a
// fixed width, so a kernel that always does eight columns costs the same for
// two sequences as for eight, and a half-full microbatch pays full price.
//
// Both are satisfied by generating each kernel at several fixed widths and
// letting cuda.c launch the narrowest one that covers the microbatch. The
// bodies below are macros instantiated per width for exactly that reason;
// NC is the compile-time column count, always <= MVB, and the buffers stay
// MVB columns wide so the strides are unchanged.
//
// Q4_K and Q5_K had a width-8 kernel on this same lane geometry, the scalar
// prefill GEMMs (retired in R18.8.11), but they were left alone and
// re-derived here so the prefill path kept the kernels it was
// verified with, and so every width comes from one source.
//
// DERIVE EACH BODY FROM THE CURRENT k_gemv_* SOURCE, NEVER FROM THE COMMENT
// ABOVE IT. These macros were exact twins when they were written (d0439ea,
// 2026-07-20) and stopped being twins eight days later, when 7ef0209 rewrote
// k_gemv_q8_0/_q4_K/_q5_K/_q6_K into their v2 load shapes and left the macros
// at v1. The comments still claimed twinhood the whole time, so for three weeks
// every quantized microbatch silently returned different bits than a lone
// decode — diagnosed in docs/cuda-microbatch-identity-2026-08-18.md. The macros
// below are re-derived from the v2 bodies; what holds them down now is
// `./test-batch test-q8.gguf`, a QUANTIZED fixture that make test runs, because
// the F32 fixture alone could never have caught it.
//
// Only two things may differ from the batch-1 kernel: x is read from shared
// memory rather than global, and per-block quantities the columns share are
// hoisted. Neither changes a value. The lane->element mapping, the per-lane
// accumulation order and the warp_sum partition must match exactly.

// ---- Q8_0: k_gemv_q8_0 v2 — lane l takes elements [(l&7)*4, +4) of block
// b0+(l>>3), four blocks per trip, then v1's element-per-lane tail. x staged.
// (The retired scalar Q8_0 prefill GEMM mapped a lane to a whole block
// instead, so it was not a twin.)
// Blocks are staged SMPAD floats apart, not 32: with a 32-float stride the
// four block-groups of a warp land on the same eight banks (4-way conflict);
// the odd stride spreads them across all 32.
#define GEMVB_Q8_0_C(NAME, NC, CH)                                             \
extern "C" __global__ void NAME(MV_PARAMS) {                                   \
    __shared__ float xsm[NC][(CH) * SMPAD];                                    \
    enum { R = DQ_TWR(NC) };                                                   \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row0 = (blockIdx.x * GEMM_WARPS + warp) * R;                      \
    int nb = a.n_in / 32;                                                      \
    int nc = a.batch < (NC) ? a.batch : (NC);                                  \
    const uchar *rw[R];                                                        \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        rw[r] = wb + a.w_off +                                                 \
                (ulong64)(row0 + r < (unsigned)a.n_out ? row0 + r : 0) * nb * 34; \
    int bsub = (int)(lane >> 3);                                               \
    int boff = ((int)lane & 7) * 4;                                            \
    float s[R][NC];                                                            \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        _Pragma("unroll") for (int t = 0; t < NC; t++) s[r][t] = 0.0f;         \
    for (int cs = 0; cs < nb; cs += (CH)) {                                    \
        int cblocks = nb - cs < (CH) ? nb - cs : (CH);                         \
        int celems  = cblocks * 32;                                            \
        int base_e  = cs * 32;                                                 \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            const float *xg = x + (ulong64)t * a.xs + base_e;                  \
            for (int e = threadIdx.x; e < celems; e += blockDim.x)             \
                xsm[t][(e >> 5) * SMPAD + (e & 31)] = xg[e];                   \
        }                                                                      \
        __syncthreads();                                                       \
        /* chunks are CH-aligned and CH is a multiple of 4, so the batch-1     \
           kernel's b4 = nb & ~3 boundary falls inside the LAST chunk at       \
           exactly cblocks & ~3: every lane sees the same four-block trips,    \
           then the same tail, in that order */                                \
        int c4 = cblocks & ~3;                                                 \
        for (int bi = 0; bi < c4; bi += 4) {                                   \
            float d[R], q[R][4];                                               \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < R; r++) {                                      \
                const uchar *blk = rw[r] + (ulong64)(cs + bi + bsub) * 34;     \
                d[r] = f16f(blk);                                              \
                const uchar *qp = blk + 2 + boff;                              \
                ushort16 u0 = *(const ushort16 *)qp,                           \
                         u1 = *(const ushort16 *)(qp + 2);                     \
                q[r][0] = (float)(int)(signed char)(u0 & 0xFF);                \
                q[r][1] = (float)(int)(signed char)(u0 >> 8);                  \
                q[r][2] = (float)(int)(signed char)(u1 & 0xFF);                \
                q[r][3] = (float)(int)(signed char)(u1 >> 8);                  \
            }                                                                  \
            int xo = (bi + bsub) * SMPAD + boff;                               \
            _Pragma("unroll")                                                  \
            for (int t = 0; t < NC; t++) {                                     \
                if (t >= nc) continue;                                         \
                const float *xp = xsm[t] + xo;                                 \
                float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];          \
                _Pragma("unroll")                                              \
                for (int r = 0; r < R; r++)                                    \
                    s[r][t] += d[r] * (q[r][0] * x0 + q[r][1] * x1 +           \
                                       q[r][2] * x2 + q[r][3] * x3);           \
            }                                                                  \
        }                                                                      \
        for (int bi = c4; bi < cblocks; bi++) {                                \
            float d[R], qv[R];                                                 \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < R; r++) {                                      \
                const uchar *blk = rw[r] + (ulong64)(cs + bi) * 34;            \
                d[r] = f16f(blk);                                              \
                qv[r] = (float)((const signed char *)(blk + 2))[lane];         \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int t = 0; t < NC; t++) {                                     \
                if (t >= nc) continue;                                         \
                float xv = xsm[t][bi * SMPAD + lane];                          \
                _Pragma("unroll")                                              \
                for (int r = 0; r < R; r++) s[r][t] += d[r] * (qv[r] * xv);    \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        unsigned row = row0 + r;                                               \
        if (row >= (unsigned)a.n_out) continue;                                \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            float v = warp_sum(s[r][t]);                                       \
            if (lane == 0) y[(ulong64)t * a.ys + row] =                        \
                a.has_bias ? v + bias[row] : v;                                \
        }                                                                      \
    }                                                                          \
}

// ---- Q4_0: k_gemv_q4_0's twin (2026-08-19). Q4_0 had no width-classed twin
// at all, so enc_mv_batch fell through to f_mvb: a different reduction AND no
// x staging, measured at 0.11x of sequential decode. Same four-blocks-in-
// flight shape as Q8_0; a lane's two quant bytes carry elements boff, boff+1
// (low nibbles) and boff+16, boff+17 (high nibbles).
#define GEMVB_Q4_0_C(NAME, NC, CH)                                             \
extern "C" __global__ void NAME(MV_PARAMS) {                                   \
    __shared__ float xsm[NC][(CH) * SMPAD];                                    \
    enum { R = DQ_TWR(NC) };                                                   \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row0 = (blockIdx.x * GEMM_WARPS + warp) * R;                      \
    int nb = a.n_in / 32;                                                      \
    int nc = a.batch < (NC) ? a.batch : (NC);                                  \
    const uchar *rw[R];                                                        \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        rw[r] = wb + a.w_off +                                                 \
                (ulong64)(row0 + r < (unsigned)a.n_out ? row0 + r : 0) * nb * 18; \
    int bsub = (int)(lane >> 3);                                               \
    int boff = ((int)lane & 7) * 2;                                            \
    float s[R][NC];                                                            \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        _Pragma("unroll") for (int t = 0; t < NC; t++) s[r][t] = 0.0f;         \
    for (int cs = 0; cs < nb; cs += (CH)) {                                    \
        int cblocks = nb - cs < (CH) ? nb - cs : (CH);                         \
        int celems  = cblocks * 32;                                            \
        int base_e  = cs * 32;                                                 \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            const float *xg = x + (ulong64)t * a.xs + base_e;                  \
            for (int e = threadIdx.x; e < celems; e += blockDim.x)             \
                xsm[t][(e >> 5) * SMPAD + (e & 31)] = xg[e];                   \
        }                                                                      \
        __syncthreads();                                                       \
        int c4 = cblocks & ~3;                                                 \
        for (int bi = 0; bi < c4; bi += 4) {                                   \
            float d[R], q[R][4];                                               \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < R; r++) {                                      \
                const uchar *blk = rw[r] + (ulong64)(cs + bi + bsub) * 18;     \
                d[r] = f16f(blk);                                              \
                ushort16 u = *(const ushort16 *)(blk + 2 + boff);              \
                q[r][0] = (float)((int)( u        & 0xF) - 8);                 \
                q[r][1] = (float)((int)((u >>  4) & 0xF) - 8);                 \
                q[r][2] = (float)((int)((u >>  8) & 0xF) - 8);                 \
                q[r][3] = (float)((int)((u >> 12) & 0xF) - 8);                 \
            }                                                                  \
            int xo = (bi + bsub) * SMPAD + boff;                               \
            _Pragma("unroll")                                                  \
            for (int t = 0; t < NC; t++) {                                     \
                if (t >= nc) continue;                                         \
                const float *xp = xsm[t] + xo;                                 \
                float x0 = xp[0], x1 = xp[1], x16 = xp[16], x17 = xp[17];      \
                _Pragma("unroll")                                              \
                for (int r = 0; r < R; r++)                                    \
                    s[r][t] += d[r] * (q[r][0] * x0 + q[r][2] * x1 +           \
                                       q[r][1] * x16 + q[r][3] * x17);         \
            }                                                                  \
        }                                                                      \
        for (int bi = c4; bi < cblocks; bi++) {                                \
            float w[R];                                                        \
            int j = (int)lane & 15, hi = (int)lane >> 4;                       \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < R; r++) {                                      \
                const uchar *blk = rw[r] + (ulong64)(cs + bi) * 18;            \
                float d = f16f(blk);                                           \
                const uchar *q = blk + 2;                                      \
                int qv = hi ? (q[j] >> 4) : (q[j] & 0xF);                      \
                w[r] = d * (float)(qv - 8);                                    \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int t = 0; t < NC; t++) {                                     \
                if (t >= nc) continue;                                         \
                float xv = xsm[t][bi * SMPAD + lane];                          \
                _Pragma("unroll")                                              \
                for (int r = 0; r < R; r++) s[r][t] += w[r] * xv;              \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        unsigned row = row0 + r;                                               \
        if (row >= (unsigned)a.n_out) continue;                                \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            float v = warp_sum(s[r][t]);                                       \
            if (lane == 0) y[(ulong64)t * a.ys + row] =                        \
                a.has_bias ? v + bias[row] : v;                                \
        }                                                                      \
    }                                                                          \
}

// Q4_K/Q5_K stage x in groups of the EIGHT elements a lane owns, one padding
// float per group: with a flat 256-float row all 32 lanes read el = lane*8,
// i.e. only four distinct banks (8-way conflict). A 9-float group stride makes
// bank (9*lane + k) & 31 a bijection over the warp — no conflict, same values.
#define KG8      8              // elements one lane owns in a k-quant block
#define KG8PAD   9              // 8 + 1: makes per-lane smem reads conflict-free
#define KG8ROW   (32 * KG8PAD)  // staged floats per column per 256-element block

// ---- Q4_K: k_gemv_q4_K v2 — lane l owns elements [l*8, l*8+8), the per-group
// affine factored out as dg*Sum(nib*x) - mmg*Sum(x). The v1 form this macro
// used to carry (a separate `dg*nib - mmg` FMA per element straight into s)
// is a different expression, hence different bits.
// Q5_K: k_gemv_q5_K v2, i.e. Q4_K's factored form with the fifth bit — bit g
// of each qh byte, added as 16 before the conversion to float.
//
// KQ_DBR rows a warp and KQ_DBW warps a block (kernel_args.h; 2026-10-31,
// R3.3.4). The 2026-10-21 form staged each 256-element block of x in shared
// memory between two barriers and loaded every block's weights just before
// using them. At 109 to 121 registers only two blocks fitted an SM, and the
// warps waited on those loads (Nsight Compute on the RTX 3070: long-scoreboard
// stalls, 18% of DRAM bandwidth): a five-column verify pass cost about 3.5 to
// 4.7 batch-1 passes. Now x is staged double-buffered, with the next block
// prefetched into registers while this one computes, one barrier a block, in
// a conflict-free float4 layout (column t, half k of a lane's eight, lane l at
// float4 (t*2 + k)*32 + l); and each row's next 16-byte header and quant bytes
// are loaded while this block computes, the header's scale and min unpacked
// from registers (kq_scale_min, get_scale_min_k4's bytes). Five columns cost
// about 1.8 to 2.1 batch-1 passes, four about 1.5, sixteen about 4.5 (from 10).
// Columns past a.batch are skipped rather than computed on stale x. Every
// (row, column) keeps k_gemv_q4_K's (k_gemv_q5_K's) expressions in their
// order, so its bits.
#define KG_NIBS(n, v0, v1)                                                     \
    n[0] = (float)(v0 & 0xFF);         n[1] = (float)((v0 >>  8) & 0xFF);       \
    n[2] = (float)((v0 >> 16) & 0xFF); n[3] = (float)((v0 >> 24));              \
    n[4] = (float)(v1 & 0xFF);         n[5] = (float)((v1 >>  8) & 0xFF);       \
    n[6] = (float)((v1 >> 16) & 0xFF); n[7] = (float)((v1 >> 24));
// a byte of a K-quant block header held as a uint4 (d, dmin, scales[12])
static __device__ __forceinline__ unsigned kq_hb(uint4 h, int i) {
    unsigned w = i < 4 ? h.y : i < 8 ? h.z : h.w;
    return (w >> (8 * (i & 3))) & 0xFFu;
}
// get_scale_min_k4 and the two f16 factors from a register header: the same
// bytes, so the same dg and mmg as k_gemv_q4_K computes from memory
static __device__ __forceinline__ void kq_scale_min(uint4 h, int j, float *dg,
                                                    float *mmg) {
    unsigned sg, mg;
    if (j < 4) {
        sg = kq_hb(h, j) & 63;
        mg = kq_hb(h, j + 4) & 63;
    } else {
        sg = (kq_hb(h, j + 4) & 0xF) | ((kq_hb(h, j - 4) >> 6) << 4);
        mg = (kq_hb(h, j + 4) >> 4)  | ((kq_hb(h, j) >> 6) << 4);
    }
    float dd   = __half2float(__ushort_as_half((unsigned short)(h.x & 0xFFFF)));
    float dmin = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
    *dg = dd * (float)(uchar)sg; *mmg = dmin * (float)(uchar)mg;
}
#define GEMVB_KQ(NAME, NC, BB, QOFF, HBIT)                                     \
extern "C" __global__ void __launch_bounds__(KQ_DBW(NC) * 32)                  \
NAME(MV_PARAMS) {                                                              \
    __shared__ float4 xs4[2][(NC) * 64];                                       \
    enum { R = KQ_DBR(NC), NT = KQ_DBW(NC) * 32,                               \
           PF = ((NC) * 64 + KQ_DBW(NC) * 32 - 1) / (KQ_DBW(NC) * 32) };       \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row0 = (blockIdx.x * KQ_DBW(NC) + warp) * R;                      \
    int nb = a.n_in / 256;                                                     \
    int nc = a.batch < (NC) ? a.batch : (NC);                                  \
    float s[R][NC];                                                            \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        _Pragma("unroll") for (int t = 0; t < NC; t++) s[r][t] = 0.0f;         \
    int g     = (int)(lane >> 2);                                              \
    int ji    = (int)(lane >> 3);                                              \
    int sh    = ((((int)lane >> 2) & 1) == 0) ? 0 : 4;                         \
    int bbase = ((int)lane & 3) * 8;                                           \
    const uchar *rw[R];                                                        \
    uint4 hd[R]; uint2 qd[R], hq[R];                                           \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        unsigned row = row0 + r;                                               \
        rw[r] = wb + a.w_off +                                                 \
            (ulong64)(row < (unsigned)a.n_out ? row : 0) * nb * (BB);          \
        hd[r] = *(const uint4 *)rw[r];                                         \
        qd[r] = *(const uint2 *)(rw[r] + (QOFF) + ji * 32 + bbase);            \
        hq[r] = HBIT ? *(const uint2 *)(rw[r] + 16 + bbase)                    \
                     : make_uint2(0, 0);                                       \
    }                                                                          \
    float pf[PF][4];                                                           \
    _Pragma("unroll")                                                          \
    for (int j = 0; j < PF; j++) {                                             \
        int q = (int)threadIdx.x + NT * j, t = q >> 6, gq = q & 63;            \
        if (q < (NC) * 64 && t < nc) {                                         \
            const float *xg = x + (ulong64)t * a.xs + gq * 4;                  \
            pf[j][0] = xg[0]; pf[j][1] = xg[1];                                \
            pf[j][2] = xg[2]; pf[j][3] = xg[3];                                \
            xs4[0][(t * 2 + (gq & 1)) * 32 + (gq >> 1)] =                      \
                make_float4(pf[j][0], pf[j][1], pf[j][2], pf[j][3]);           \
        }                                                                      \
    }                                                                          \
    __syncthreads();                                                           \
    for (int b = 0; b < nb; b++) {                                             \
        float dg[R], mmg[R], n[R][8];                                          \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < R; r++) {                                          \
            kq_scale_min(hd[r], g, &dg[r], &mmg[r]);                           \
            uint v0 = (qd[r].x >> sh) & 0x0F0F0F0Fu;                           \
            uint v1 = (qd[r].y >> sh) & 0x0F0F0F0Fu;                           \
            if (HBIT) {                                                        \
                v0 += ((hq[r].x >> g) & 0x01010101u) << 4;                     \
                v1 += ((hq[r].y >> g) & 0x01010101u) << 4;                     \
            }                                                                  \
            KG_NIBS(n[r], v0, v1)                                              \
        }                                                                      \
        if (b + 1 < nb) {                                                      \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < R; r++) {                                      \
                const uchar *blk = rw[r] + (ulong64)(b + 1) * (BB);            \
                hd[r] = *(const uint4 *)blk;                                   \
                qd[r] = *(const uint2 *)(blk + (QOFF) + ji * 32 + bbase);      \
                if (HBIT) hq[r] = *(const uint2 *)(blk + 16 + bbase);          \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int j = 0; j < PF; j++) {                                     \
                int q = (int)threadIdx.x + NT * j, t = q >> 6, gq = q & 63;    \
                if (q < (NC) * 64 && t < nc) {                                 \
                    const float *xg = x + (ulong64)t * a.xs +                  \
                                      (ulong64)(b + 1) * 256 + gq * 4;         \
                    pf[j][0] = xg[0]; pf[j][1] = xg[1];                        \
                    pf[j][2] = xg[2]; pf[j][3] = xg[3];                        \
                }                                                              \
            }                                                                  \
        }                                                                      \
        const float4 *xb4 = xs4[b & 1];                                        \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            float4 xa = xb4[(t * 2) * 32 + lane];                              \
            float4 xc = xb4[(t * 2 + 1) * 32 + lane];                          \
            float x0 = xa.x, x1 = xa.y, x2 = xa.z, x3 = xa.w;                  \
            float x4 = xc.x, x5 = xc.y, x6 = xc.z, x7 = xc.w;                  \
            float sx = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;                  \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < R; r++) {                                      \
                float tt = n[r][0] * x0 + n[r][1] * x1 + n[r][2] * x2          \
                         + n[r][3] * x3 + n[r][4] * x4 + n[r][5] * x5          \
                         + n[r][6] * x6 + n[r][7] * x7;                        \
                s[r][t] += dg[r] * tt - mmg[r] * sx;                           \
            }                                                                  \
        }                                                                      \
        if (b + 1 < nb) {                                                      \
            _Pragma("unroll")                                                  \
            for (int j = 0; j < PF; j++) {                                     \
                int q = (int)threadIdx.x + NT * j, t = q >> 6, gq = q & 63;    \
                if (q < (NC) * 64 && t < nc)                                   \
                    xs4[(b + 1) & 1][(t * 2 + (gq & 1)) * 32 + (gq >> 1)] =    \
                        make_float4(pf[j][0], pf[j][1], pf[j][2], pf[j][3]);   \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        unsigned row = row0 + r;                                               \
        if (row >= (unsigned)a.n_out) continue;                                \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            float v = warp_sum(s[r][t]);                                       \
            if (lane == 0) y[(ulong64)t * a.ys + row] =                        \
                a.has_bias ? v + bias[row] : v;                                \
        }                                                                      \
    }                                                                          \
}
#define GEMVB_Q4_K(NAME, NC) GEMVB_KQ(NAME, NC, 144, 16, 0)
#define GEMVB_Q5_K(NAME, NC) GEMVB_KQ(NAME, NC, 176, 48, 1)

// ---- IQ4_XS: k_gemv_iq4_xs's twin (2026-10-21). The batch-1 decode of
// IQ4_XS runs that coalesced GEMV (lane L owns elements 8L..8L+7 of a block:
// sub-block L/4, low or high nibbles of 8 bytes), but its width-classed
// twins were the codebook family's lane kernels, twins of k_mv_iq4_xs, a
// different reduction: a decode microbatch or a verify round on an IQ4_XS
// file differed from single steps in the last bits. Same staging and R rows
// a warp (KQ_TWR) as the K-quant twins; every (row, column) keeps
// k_gemv_iq4_xs's expressions in their order.
#define GEMVB_IQ4XS(NAME, NC)                                                  \
extern "C" __global__ void NAME(MV_PARAMS) {                                   \
    __shared__ float xsm[NC][KG8ROW];                                          \
    enum { R = KQ_TWR(NC) };                                                   \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row0 = (blockIdx.x * GEMM_WARPS + warp) * R;                      \
    int nb = a.n_in / 256;                                                     \
    int nc = a.batch < (NC) ? a.batch : (NC);                                  \
    float s[R][NC];                                                            \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        _Pragma("unroll") for (int t = 0; t < NC; t++) s[r][t] = 0.0f;         \
    int ib = (int)(lane >> 2), qd = (int)(lane & 3);                           \
    int boff = 16 * ib + 8 * (qd & 1);                                         \
    int hi = qd >= 2;                                                          \
    int el = (int)lane * KG8PAD;                                               \
    for (int b = 0; b < nb; b++) {                                             \
        int base_e = b * 256;                                                  \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            const float *xg = x + (ulong64)t * a.xs + base_e;                  \
            for (int e = threadIdx.x; e < 256; e += blockDim.x)                \
                xsm[t][(e >> 3) * KG8PAD + (e & 7)] = xg[e];                   \
        }                                                                      \
        __syncthreads();                                                       \
        float dl[R], w[R][8];                                                  \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < R; r++) {                                          \
            unsigned row = row0 + r;                                           \
            const uchar *blk = wb + a.w_off +                                  \
                (ulong64)(row < (unsigned)a.n_out ? row : 0) * nb * 136 +      \
                (ulong64)b * 136;                                              \
            uint2 hdr = *(const uint2 *)blk;                                   \
            unsigned short hd = (unsigned short)(hdr.x & 0xFFFFu);             \
            float d = __half2float(*(const __half *)&hd);                      \
            int ls = (int)(((hdr.y >> (4 * ib)) & 0xFu) |                      \
                     (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));                  \
            dl[r] = d * (float)(ls - 32);                                      \
            uint2 qv = *(const uint2 *)(blk + 8 + boff);                       \
            uint v0 = hi ? (qv.x >> 4) & 0x0F0F0F0Fu : qv.x & 0x0F0F0F0Fu;     \
            uint v1 = hi ? (qv.y >> 4) & 0x0F0F0F0Fu : qv.y & 0x0F0F0F0Fu;     \
            uint k0 = iq4_lut4(v0), k1 = iq4_lut4(v1);                         \
            w[r][0] = (float)(signed char)(k0 & 0xFFu);                        \
            w[r][1] = (float)(signed char)((k0 >>  8) & 0xFFu);                \
            w[r][2] = (float)(signed char)((k0 >> 16) & 0xFFu);                \
            w[r][3] = (float)((int)k0 >> 24);                                  \
            w[r][4] = (float)(signed char)(k1 & 0xFFu);                        \
            w[r][5] = (float)(signed char)((k1 >>  8) & 0xFFu);                \
            w[r][6] = (float)(signed char)((k1 >> 16) & 0xFFu);                \
            w[r][7] = (float)((int)k1 >> 24);                                  \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            const float *xp = xsm[t] + el;                                     \
            float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];              \
            float x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];              \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < R; r++) {                                      \
                float tt = w[r][0] * x0 + w[r][1] * x1 + w[r][2] * x2          \
                         + w[r][3] * x3 + w[r][4] * x4 + w[r][5] * x5          \
                         + w[r][6] * x6 + w[r][7] * x7;                        \
                s[r][t] += dl[r] * tt;                                         \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        unsigned row = row0 + r;                                               \
        if (row >= (unsigned)a.n_out) continue;                                \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            float v = warp_sum(s[r][t]);                                       \
            if (lane == 0) y[(ulong64)t * a.ys + row] =                        \
                a.has_bias ? v + bias[row] : v;                                \
        }                                                                      \
    }                                                                          \
}

// ---- Q3_K: k_gemv_q3_K's twin (2026-10-21). Q3_K had no width-classed
// twin: its _b tile measured 0.17x-0.63x of sequential decode (cuda.c,
// mvb_is_mv_twin), and a fast twin waited on a batch-1 kernel in the GEMV
// geometry, which k_gemv_q3_K has been since #243. A Q3_K file therefore
// decoded a microbatch's sequences one at a time and ran a verify round's
// Q3_K rows a column at a time. Same staging and R rows a warp (KQ_TWR) as
// the K-quant twins; every (row, column) keeps k_gemv_q3_K's expressions in
// their order.
// k_gemv_q3_K's per-element weight, q + 4 * hbit - 4, of byte k of the
// packed words v (quant bits) and h (high-mask bits)
#define Q3W(v, h, k) ((float)(((v) >> (8 * (k))) & 0xFF) + \
                      4.0f * (float)(((h) >> (8 * (k))) & 0xFF) - 4.0f)
#define GEMVB_Q3K(NAME, NC)                                                    \
extern "C" __global__ void NAME(MV_PARAMS) {                                   \
    __shared__ float xsm[NC][KG8ROW];                                          \
    enum { R = KQ_TWR(NC) };                                                   \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row0 = (blockIdx.x * GEMM_WARPS + warp) * R;                      \
    int nb = a.n_in / 256;                                                     \
    int nc = a.batch < (NC) ? a.batch : (NC);                                  \
    float s[R][NC];                                                            \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        _Pragma("unroll") for (int t = 0; t < NC; t++) s[r][t] = 0.0f;         \
    int half  = (int)(lane >> 4);                                              \
    int j     = (int)(lane >> 2) & 3;                                          \
    int lseg  = ((int)lane & 3) * 8;                                           \
    int shift = 2 * j, hsh = 4 * half + j;                                     \
    int sidx  = 8 * half + 2 * j + (lseg >= 16 ? 1 : 0);                       \
    int el    = (int)lane * KG8PAD;                                            \
    for (int b = 0; b < nb; b++) {                                             \
        int base_e = b * 256;                                                  \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            const float *xg = x + (ulong64)t * a.xs + base_e;                  \
            for (int e = threadIdx.x; e < 256; e += blockDim.x)                \
                xsm[t][(e >> 3) * KG8PAD + (e & 7)] = xg[e];                   \
        }                                                                      \
        __syncthreads();                                                       \
        float dl[R], w[R][8];                                                  \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < R; r++) {                                          \
            unsigned row = row0 + r;                                           \
            const uchar *blk = wb + a.w_off +                                  \
                (ulong64)(row < (unsigned)a.n_out ? row : 0) * nb * 110 +      \
                (ulong64)b * 110;                                              \
            Q3K_UNPACK_SCALES;                                                 \
            dl[r] = d_all * (float)(q3scales[sidx] - 32);                      \
            uint2 qv = ld8_a2(qbase + 32 * half + lseg);                       \
            uint2 hv = ld8_a2(hm + lseg);                                      \
            uint v0 = (qv.x >> shift) & 0x03030303u;                           \
            uint v1 = (qv.y >> shift) & 0x03030303u;                           \
            uint h0 = (hv.x >> hsh) & 0x01010101u;                             \
            uint h1 = (hv.y >> hsh) & 0x01010101u;                             \
            w[r][0] = Q3W(v0, h0, 0);                                          \
            w[r][1] = Q3W(v0, h0, 1);                                          \
            w[r][2] = Q3W(v0, h0, 2);                                          \
            w[r][3] = Q3W(v0, h0, 3);                                          \
            w[r][4] = Q3W(v1, h1, 0);                                          \
            w[r][5] = Q3W(v1, h1, 1);                                          \
            w[r][6] = Q3W(v1, h1, 2);                                          \
            w[r][7] = Q3W(v1, h1, 3);                                          \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            const float *xp = xsm[t] + el;                                     \
            float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];              \
            float x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];              \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < R; r++) {                                      \
                float tt = w[r][0] * x0 + w[r][1] * x1 + w[r][2] * x2          \
                         + w[r][3] * x3 + w[r][4] * x4 + w[r][5] * x5          \
                         + w[r][6] * x6 + w[r][7] * x7;                        \
                s[r][t] += dl[r] * tt;                                         \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        unsigned row = row0 + r;                                               \
        if (row >= (unsigned)a.n_out) continue;                                \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            float v = warp_sum(s[r][t]);                                       \
            if (lane == 0) y[(ulong64)t * a.ys + row] =                        \
                a.has_bias ? v + bias[row] : v;                                \
        }                                                                      \
    }                                                                          \
}

// ---- Q6_K: k_gemv_q6_K v2 — d factored out of the four-term group, a whole
// BLOCK reduced into its own accumulator, and those block sums split across
// TWO running accumulators (even blocks into s0, odd into s1, s0 + s1 at the
// end) because v2 keeps two blocks in flight. Folding both into one running
// sum, as this macro used to, is a different reduction tree.
// (The retired scalar Q6_K prefill GEMM premultiplied d into each weight
// instead, which agrees in exact arithmetic but not necessarily in floating
// point, so it was not a twin.)
// KQ_DBR rows a warp and KQ_DBW warps a block, as the Q4_K twins above
// (2026-10-31, R3.3.4): x double-buffered in shared memory (a plain layout:
// a lane's reads of each half stride 32 floats, so a warp's are conflict-free),
// the next block's x and each row's next 15 weight bytes loaded into registers
// while this block computes, one barrier a block. Five columns cost about 1.5
// to 1.7 batch-1 passes on the RTX 3070, from 2.5 to 2.7.
#define Q6_LOADW(BI)                                                           \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        const uchar *blk = rw[r] + (ulong64)(BI) * 210;                        \
        wd[r] = (unsigned)blk[208] | ((unsigned)blk[209] << 8);                \
        _Pragma("unroll")                                                      \
        for (int half = 0; half < 2; half++) {                                 \
            const uchar *ql = blk + half * 64;                                 \
            const uchar *qh = blk + 128 + half * 32;                           \
            const uchar *sc = blk + 192 + half * 8;                            \
            wq[r][half][0] = ql[lane]; wq[r][half][1] = ql[lane + 32];         \
            wq[r][half][2] = qh[lane];                                         \
            wsc[r][half] = (unsigned)sc[0 + is] |                              \
                           ((unsigned)sc[2 + is] << 8) |                       \
                           ((unsigned)sc[4 + is] << 16) |                      \
                           ((unsigned)sc[6 + is] << 24);                       \
        }                                                                      \
    }
// YT 1 (R4.48.64.22.5): the columns over grid.y, NC a block (block y: columns y * NC on, at most NC of them), so one
// launch covers any width; YT 0 is the batched twin's one block of columns, as before.
#define GEMVB_Q6_DB(NAME, NC, RR, WPB, YT)                                     \
extern "C" __global__ void __launch_bounds__((WPB) * 32) NAME(MV_PARAMS) {     \
    __shared__ float xs[2][NC][256];                                           \
    enum { R = (RR), NT = (WPB) * 32,                                          \
           PF = ((NC) * 64 + (WPB) * 32 - 1) / ((WPB) * 32) };                 \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row0 = (blockIdx.x * (WPB) + warp) * R;                           \
    if (YT) {                                                                  \
        x += (ulong64)blockIdx.y * (NC) * a.xs;                                \
        y += (ulong64)blockIdx.y * (NC) * a.ys;                                \
    }                                                                          \
    int nb = a.n_in / 256;                                                     \
    int nc0 = a.batch - ((YT) ? (int)blockIdx.y * (NC) : 0);                   \
    int nc = nc0 < (NC) ? nc0 : (NC);                                          \
    float s0[R][NC], s1[R][NC];                                                \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        _Pragma("unroll") for (int t = 0; t < NC; t++) s0[r][t] = s1[r][t] = 0.0f; \
    int is = (int)(lane >> 4);                                                 \
    const uchar *rw[R];                                                        \
    unsigned wq[R][2][3], wsc[R][2], wd[R];                                    \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        unsigned row = row0 + r;                                               \
        rw[r] = wb + a.w_off +                                                 \
            (ulong64)(row < (unsigned)a.n_out ? row : 0) * nb * 210;           \
    }                                                                          \
    Q6_LOADW(0)                                                                \
    float pf[PF][4];                                                           \
    _Pragma("unroll")                                                          \
    for (int j = 0; j < PF; j++) {                                             \
        int q = (int)threadIdx.x + NT * j, t = q >> 6, gq = q & 63;            \
        if (q < (NC) * 64 && t < nc) {                                         \
            const float *xg = x + (ulong64)t * a.xs + gq * 4;                  \
            pf[j][0] = xg[0]; pf[j][1] = xg[1];                                \
            pf[j][2] = xg[2]; pf[j][3] = xg[3];                                \
            xs[0][t][gq * 4 + 0] = pf[j][0]; xs[0][t][gq * 4 + 1] = pf[j][1];  \
            xs[0][t][gq * 4 + 2] = pf[j][2]; xs[0][t][gq * 4 + 3] = pf[j][3];  \
        }                                                                      \
    }                                                                          \
    __syncthreads();                                                           \
    for (int b = 0; b < nb; b++) {                                             \
        float d[R], c[R][2][4];                                                \
        _Pragma("unroll")                                                      \
        for (int r = 0; r < R; r++) {                                          \
            d[r] = __half2float(__ushort_as_half((unsigned short)wd[r]));      \
            _Pragma("unroll")                                                  \
            for (int half = 0; half < 2; half++) {                             \
                unsigned l0 = wq[r][half][0], l1 = wq[r][half][1];             \
                unsigned h = wq[r][half][2];                                   \
                int q1 = (int)((l0 & 0xF) | (((h >> 0) & 3) << 4)) - 32;       \
                int q2 = (int)((l1 & 0xF) | (((h >> 2) & 3) << 4)) - 32;       \
                int q3 = (int)((l0 >> 4)  | (((h >> 4) & 3) << 4)) - 32;       \
                int q4 = (int)((l1 >> 4)  | (((h >> 6) & 3) << 4)) - 32;       \
                unsigned sw = wsc[r][half];                                    \
                c[r][half][0] = (float)((int)(signed char)(sw & 0xFF) * q1);   \
                c[r][half][1] =                                                \
                    (float)((int)(signed char)((sw >> 8) & 0xFF) * q2);        \
                c[r][half][2] =                                                \
                    (float)((int)(signed char)((sw >> 16) & 0xFF) * q3);       \
                c[r][half][3] = (float)((int)(signed char)(sw >> 24) * q4);    \
            }                                                                  \
        }                                                                      \
        if (b + 1 < nb) {                                                      \
            Q6_LOADW(b + 1)                                                    \
            _Pragma("unroll")                                                  \
            for (int j = 0; j < PF; j++) {                                     \
                int q = (int)threadIdx.x + NT * j, t = q >> 6, gq = q & 63;    \
                if (q < (NC) * 64 && t < nc) {                                 \
                    const float *xg = x + (ulong64)t * a.xs +                  \
                                      (ulong64)(b + 1) * 256 + gq * 4;         \
                    pf[j][0] = xg[0]; pf[j][1] = xg[1];                        \
                    pf[j][2] = xg[2]; pf[j][3] = xg[3];                        \
                }                                                              \
            }                                                                  \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            float acc[R];                                                      \
            _Pragma("unroll") for (int r = 0; r < R; r++) acc[r] = 0.0f;       \
            _Pragma("unroll")                                                  \
            for (int half = 0; half < 2; half++) {                             \
                const float *xp = xs[b & 1][t] + half * 128;                   \
                float xa = xp[lane], xb = xp[lane + 32];                       \
                float xc = xp[lane + 64], xd = xp[lane + 96];                  \
                _Pragma("unroll")                                              \
                for (int r = 0; r < R; r++)                                    \
                    acc[r] += d[r] * (c[r][half][0] * xa + c[r][half][1] * xb + \
                                      c[r][half][2] * xc + c[r][half][3] * xd); \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int r = 0; r < R; r++) {                                      \
                if (b & 1) s1[r][t] += acc[r]; else s0[r][t] += acc[r];        \
            }                                                                  \
        }                                                                      \
        if (b + 1 < nb) {                                                      \
            _Pragma("unroll")                                                  \
            for (int j = 0; j < PF; j++) {                                     \
                int q = (int)threadIdx.x + NT * j, t = q >> 6, gq = q & 63;    \
                if (q < (NC) * 64 && t < nc) {                                 \
                    float *xd = xs[(b + 1) & 1][t] + gq * 4;                   \
                    xd[0] = pf[j][0]; xd[1] = pf[j][1];                        \
                    xd[2] = pf[j][2]; xd[3] = pf[j][3];                        \
                }                                                              \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        unsigned row = row0 + r;                                               \
        if (row >= (unsigned)a.n_out) continue;                                \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            float v = warp_sum(s0[r][t] + s1[r][t]);                           \
            if (lane == 0) y[(ulong64)t * a.ys + row] =                        \
                a.has_bias ? v + bias[row] : v;                                \
        }                                                                      \
    }                                                                          \
}
#define GEMVB_Q6_K(NAME, NC) GEMVB_Q6_DB(NAME, NC, KQ_DBR(NC), KQ_DBW(NC), 0)

// ---- BF16: k_mv_bf16's twin (2026-08-20). bf16 decodes at batch 1 through
// k_mv_bf16 (there is no k_gemv_bf16), whose lane l accumulates elements
// l, l+32, l+64, ... of the row in ascending order. bf16 is element-strided —
// no quant blocks — so a chunk of BF16_CHUNK elements (a multiple of 32)
// preserves exactly that partition and order: lane l's elements ascend within
// each chunk and chunks ascend, so only the x source (shared vs global)
// differs, which changes no value. Reads are lane-consecutive per trip, so no
// SMPAD padding is needed. Without this twin BF16 fell to f_mvb, whose
// scattered global x-loads measured well below sequential decode (the same
// 0.11x-class loss the Q4_0 comment above records).
#define BF16_CHUNK 1024
#define GEMVB_BF16_C(NAME, NC, CH)                                             \
extern "C" __global__ void NAME(MV_PARAMS) {                                   \
    __shared__ float xsm[NC][(CH)];                                            \
    enum { R = DQ_TWR(NC) };                                                   \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row0 = (blockIdx.x * GEMM_WARPS + warp) * R;                      \
    int nc = a.batch < (NC) ? a.batch : (NC);                                  \
    const unsigned short *rw[R];                                               \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        rw[r] = (const unsigned short *)(wb + a.w_off) +                       \
                (ulong64)(row0 + r < (unsigned)a.n_out ? row0 + r : 0) * a.n_in; \
    float s[R][NC];                                                            \
    _Pragma("unroll") for (int r = 0; r < R; r++)                              \
        _Pragma("unroll") for (int t = 0; t < NC; t++) s[r][t] = 0.0f;         \
    for (int cs = 0; cs < a.n_in; cs += (CH)) {                                \
        int celems = a.n_in - cs < (CH) ? a.n_in - cs : (CH);                  \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            const float *xg = x + (ulong64)t * a.xs + cs;                      \
            for (int e = threadIdx.x; e < celems; e += blockDim.x)             \
                xsm[t][e] = xg[e];                                             \
        }                                                                      \
        __syncthreads();                                                       \
        for (int i = lane; i < celems; i += 32) {                              \
            float w[R];                                                        \
            _Pragma("unroll") for (int r = 0; r < R; r++) w[r] = bf16f(rw[r][cs + i]); \
            _Pragma("unroll")                                                  \
            for (int t = 0; t < NC; t++) {                                     \
                if (t >= nc) continue;                                         \
                float xv = xsm[t][i];                                          \
                _Pragma("unroll") for (int r = 0; r < R; r++) s[r][t] += w[r] * xv; \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int r = 0; r < R; r++) {                                              \
        unsigned row = row0 + r;                                               \
        if (row >= (unsigned)a.n_out) continue;                                \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < NC; t++) {                                         \
            if (t >= nc) continue;                                             \
            float v = warp_sum(s[r][t]);                                       \
            if (lane == 0) y[(ulong64)t * a.ys + row] =                        \
                a.has_bias ? v + bias[row] : v;                                \
        }                                                                      \
    }                                                                          \
}

#define GEMVB_Q8_0(NAME, NC) GEMVB_Q8_0_C(NAME, NC, Q8_CHUNK)
#define GEMVB_Q4_0(NAME, NC) GEMVB_Q4_0_C(NAME, NC, Q8_CHUNK)
#define GEMVB_BF16(NAME, NC) GEMVB_BF16_C(NAME, NC, BF16_CHUNK)

// Widths cuda.c can pick from. Two are enough to cover 2..8 without a
// half-empty batch paying much: a microbatch of 3 runs the 4-wide kernel.
// The 16-wide ones serve a speculative verify round of 9 to 16 rows in one
// pass over the weights (cuda.c exact_rows); they stage fewer elements per
// pass so sixteen columns stay inside the static shared memory: Q8_0 and
// Q4_0 sixteen blocks (any multiple of four keeps every lane's trips and
// tail), BF16 512 elements (a lane's elements stay lane, lane + 32, ...).
GEMVB_BF16(k_gemvb_bf16_x4, 4)
GEMVB_BF16(k_gemvb_bf16_x8, 8)
GEMVB_Q8_0(k_gemvb_q8_0_x4, 4)
GEMVB_Q8_0(k_gemvb_q8_0_x8, 8)
GEMVB_Q4_0(k_gemvb_q4_0_x4, 4)
GEMVB_Q4_0(k_gemvb_q4_0_x8, 8)
GEMVB_Q4_K(k_gemvb_q4_K_x4, 4)
GEMVB_Q4_K(k_gemvb_q4_K_x8, 8)
GEMVB_Q5_K(k_gemvb_q5_K_x4, 4)
GEMVB_Q5_K(k_gemvb_q5_K_x8, 8)
GEMVB_Q6_K(k_gemvx_q6_K_x5, 5)
GEMVB_Q6_K(k_gemvx_q6_K_x6, 6)
GEMVB_Q6_K(k_gemvx_q6_K_x7, 7)
GEMVB_Q4_K(k_gemvx_q4_K_x5, 5)
GEMVB_Q5_K(k_gemvx_q5_K_x5, 5)
GEMVB_Q4_K(k_gemvx_q4_K_x6, 6)
GEMVB_Q5_K(k_gemvx_q5_K_x6, 6)
GEMVB_Q4_K(k_gemvx_q4_K_x7, 7)
GEMVB_Q5_K(k_gemvx_q5_K_x7, 7)
GEMVB_Q6_K(k_gemvb_q6_K_x4, 4)
GEMVB_Q6_K(k_gemvb_q6_K_x8, 8)
GEMVB_Q3K(k_gemvb_q3_K_x4, 4)
GEMVB_Q3K(k_gemvb_q3_K_x8, 8)
GEMVB_BF16_C(k_gemvb_bf16_x16, 16, 512)
GEMVB_Q8_0_C(k_gemvb_q8_0_x16, 16, 16)
GEMVB_Q4_0_C(k_gemvb_q4_0_x16, 16, 16)
GEMVB_Q4_K(k_gemvb_q4_K_x16, 16)
GEMVB_Q5_K(k_gemvb_q5_K_x16, 16)
GEMVB_Q6_K(k_gemvb_q6_K_x16, 16)
// R4.48.64.22.5: the 16-column twin ROW-BLOCKED, 4 rows a warp (KQ_DBR(16) is 2) and 8 warps a block, every column of a
// product in ONE launch (grid.y = ceil(columns / 16)). Each output is the x16 twin's arithmetic, lane for lane and in
// the same order (the four products of a half, d times their sum, s0 / s1 by block parity, one warp_sum), so its bits
// are the batch-1 GEMV's; the four rows share each column's x loads. The Inkling 2 CUDA route's dense Q6_K products
// take it under RUNNER_INKLING2_CUDA_DENSE_RB=1 (default off; off keeps the 16-column twin).
GEMVB_Q6_DB(k_gemvb_q6_K_rb4, 16, 4, 8, 1)
GEMVB_Q3K(k_gemvb_q3_K_x16, 16)

// ---- Q2_K: width-classed twins of k_mv_q2_K / k_moe_mv_q2_K (8 warps / 8 rows
// per CTA, one 256-weight block per lane). Zero shared memory and zero
// barriers: each active lane decodes its 84-byte weight block once in scalar
// registers and reads each column's activations from L1/L2 (float4 when 16-byte
// aligned) with the exact __fmul_rn / __fsub_rn / __fmaf_rn rounding sequence
// of q2k_row so every column matches batch-1 bit for bit at full SM occupancy.
template <int NC>
static __device__ __forceinline__ void q2k_fma4_cols(float (&s)[NC], const float *xb_pos,
                                                     int xs, int nc, bool x16,
                                                     uint qw, int shift, float dl, float ml) {
    uint qv = qw >> shift;
    float w0 = __fsub_rn(__fmul_rn(dl, (float)(qv & 3u)), ml);
    float w1 = __fsub_rn(__fmul_rn(dl, (float)((qv >> 8) & 3u)), ml);
    float w2 = __fsub_rn(__fmul_rn(dl, (float)((qv >> 16) & 3u)), ml);
    float w3 = __fsub_rn(__fmul_rn(dl, (float)((qv >> 24) & 3u)), ml);
    #pragma unroll
    for (int c = 0; c < NC; c++) {
        if (c < nc) {
            const float *xp = xb_pos + (ulong64)c * xs;
            float x0, x1, x2, x3;
            if (x16) {
                float4 xv = *(const float4 *)xp;
                x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
            } else {
                x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
            }
            float acc = s[c];
            acc = __fmaf_rn(x0, w0, acc);
            acc = __fmaf_rn(x1, w1, acc);
            acc = __fmaf_rn(x2, w2, acc);
            acc = __fmaf_rn(x3, w3, acc);
            s[c] = acc;
        }
    }
}

#define GEMVB_Q2K(NAME, NC)                                                    \
extern "C" __global__ void NAME(MV_PARAMS) {                                   \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row  = blockIdx.x * GEMM_WARPS + warp;                            \
    if (row >= (unsigned)a.n_out) return;                                      \
    int nb = a.n_in / 256;                                                     \
    int nc = a.batch < (NC) ? a.batch : (NC);                                  \
    bool x16 = (((ulong64)x & 15u) == 0u) && ((a.xs & 3) == 0);                \
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 84;                   \
    float s[NC] = {0};                                                         \
    for (int b = (int)lane; b < nb; b += 32) {                                 \
        const uchar *blk = rw + (ulong64)b * 84;                               \
        const float *xb = x + (ulong64)b * 256;                                \
        float d = f16f(blk + 80), dmin = f16f(blk + 82);                       \
        int pos = 0;                                                           \
        for (int nh = 0; nh < 2; nh++) {                                       \
            uint sc0 = ld4_q2k(blk + nh * 8);                                  \
            uint sc1 = ld4_q2k(blk + nh * 8 + 4);                              \
            const uchar *qp = blk + 16 + nh * 32;                              \
            uint qw0 = ld4_q2k(qp +  0), qw1 = ld4_q2k(qp +  4);               \
            uint qw2 = ld4_q2k(qp +  8), qw3 = ld4_q2k(qp + 12);               \
            uint qw4 = ld4_q2k(qp + 16), qw5 = ld4_q2k(qp + 20);               \
            uint qw6 = ld4_q2k(qp + 24), qw7 = ld4_q2k(qp + 28);               \
            for (int j = 0; j < 4; j++) {                                      \
                int shift = j * 2;                                             \
                uint spair = ((j < 2) ? sc0 : sc1) >> (16 * (j & 1));          \
                float dl0 = __fmul_rn(d, (float)(spair & 0xFu));               \
                float ml0 = __fmul_rn(dmin, (float)((spair >> 4) & 0xFu));     \
                float dl1 = __fmul_rn(d, (float)((spair >> 8) & 0xFu));       \
                float ml1 = __fmul_rn(dmin, (float)((spair >> 12) & 0xFu));    \
                q2k_fma4_cols<NC>(s, xb + pos +  0, a.xs, nc, x16, qw0, shift, dl0, ml0); \
                q2k_fma4_cols<NC>(s, xb + pos +  4, a.xs, nc, x16, qw1, shift, dl0, ml0); \
                q2k_fma4_cols<NC>(s, xb + pos +  8, a.xs, nc, x16, qw2, shift, dl0, ml0); \
                q2k_fma4_cols<NC>(s, xb + pos + 12, a.xs, nc, x16, qw3, shift, dl0, ml0); \
                q2k_fma4_cols<NC>(s, xb + pos + 16, a.xs, nc, x16, qw4, shift, dl1, ml1); \
                q2k_fma4_cols<NC>(s, xb + pos + 20, a.xs, nc, x16, qw5, shift, dl1, ml1); \
                q2k_fma4_cols<NC>(s, xb + pos + 24, a.xs, nc, x16, qw6, shift, dl1, ml1); \
                q2k_fma4_cols<NC>(s, xb + pos + 28, a.xs, nc, x16, qw7, shift, dl1, ml1); \
                pos += 32;                                                     \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    for (int c = 0; c < nc; c++) {                                             \
        float r = warp_sum(s[c]);                                              \
        if (lane == 0) y[(ulong64)c * a.ys + row] =                            \
            a.has_bias ? r + bias[row] : r;                                    \
    }                                                                          \
}
GEMVB_Q2K(k_gemvb_q2_K_x4, 4)
GEMVB_Q2K(k_gemvb_q2_K_x8, 8)
GEMVB_Q2K(k_gemvb_q2_K_x16, 16)

// ---- MXFP4: k_mv_mxfp4's twin (gpt-oss experts; the by-expert MoE prefill
// runs their columns through it). The batch-1 kernel gives each lane whole
// blocks (b = lane, lane + 32, ...) and reads x from global; so does this one,
// with one accumulator per column and the same inner order and warp_sum.
#define GEMVB_MXFP4(NAME, NC)                                                  \
extern "C" __global__ void NAME(MV_PARAMS) {                                   \
    __shared__ float xsm[NC][32 * LANE_XPAD];                                  \
    __shared__ float kv[16];                                                   \
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];             \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row  = blockIdx.x * GEMM_WARPS + warp;                            \
    bool live = row < (unsigned)a.n_out;                                       \
    int nb = a.n_in / 32;                                                      \
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 17;      \
    float s[NC] = {0};                                                         \
    for (int b0 = 0; b0 < nb; b0 += 32) {                                      \
        int nblk = nb - b0 < 32 ? nb - b0 : 32;                                \
        for (int c = 0; c < NC && c < a.batch; c++)                            \
            LANE_STAGE_X(xsm[c], x + (ulong64)c * a.xs, b0, nblk)              \
        __syncthreads();                                                       \
        if (live && (int)lane < nblk) {                                        \
            const uchar *blk = rw + (ulong64)(b0 + lane) * 17;                 \
            float d = ldexpf(1.0f, (int)blk[0] - 127);                         \
            const uchar *q = blk + 1;                                          \
            _Pragma("unroll")                                                  \
            for (int c = 0; c < NC; c++) {                                     \
                if (c >= a.batch) break;                                       \
                const float *xp = xsm[c] + lane * LANE_XPAD;                   \
                float t = 0;                                                   \
                for (int j = 0; j < 16; j++) {                                 \
                    t += kv[q[j] & 0xF] * xp[j];                               \
                    t += kv[q[j] >> 4]  * xp[j + 16];                          \
                }                                                              \
                s[c] += d * t;                                                 \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    if (live)                                                                  \
        for (int c = 0; c < a.batch && c < NC; c++) {                          \
            float r = warp_sum(s[c]);                                          \
            if (lane == 0) y[(ulong64)c * a.ys + row] =                        \
                a.has_bias ? r + bias[row] : r;                                \
        }                                                                      \
}
GEMVB_MXFP4(k_gemvb_mxfp4_x4, 4)
GEMVB_MXFP4(k_gemvb_mxfp4_x8, 8)
// Sixteen columns: a lane owns whole blocks (block b0 + lane), so the group
// of 32 blocks cannot shrink without moving blocks between lanes; the columns
// are staged eight at a time instead, each block's scale and quants read once
// per half. A column's sum is the same terms in the same order either way.
#define GEMVB_MXFP4_HALVES(NAME, NC)                                           \
extern "C" __global__ void NAME(MV_PARAMS) {                                   \
    __shared__ float xsm[(NC) / 2][32 * LANE_XPAD];                            \
    __shared__ float kv[16];                                                   \
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];             \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row  = blockIdx.x * GEMM_WARPS + warp;                            \
    bool live = row < (unsigned)a.n_out;                                       \
    int nb = a.n_in / 32;                                                      \
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 17;      \
    float s[NC] = {0};                                                         \
    for (int b0 = 0; b0 < nb; b0 += 32) {                                      \
        int nblk = nb - b0 < 32 ? nb - b0 : 32;                                \
        _Pragma("unroll")                                                      \
        for (int h = 0; h < 2; h++) {                                          \
            for (int c = 0; c < (NC) / 2 && h * ((NC) / 2) + c < a.batch; c++) \
                LANE_STAGE_X(xsm[c], x + (ulong64)(h * ((NC) / 2) + c) * a.xs, b0, nblk) \
            __syncthreads();                                                   \
            if (live && (int)lane < nblk) {                                    \
                const uchar *blk = rw + (ulong64)(b0 + lane) * 17;             \
                float d = ldexpf(1.0f, (int)blk[0] - 127);                     \
                const uchar *q = blk + 1;                                      \
                _Pragma("unroll")                                              \
                for (int c = 0; c < (NC) / 2; c++) {                           \
                    int cc = h * ((NC) / 2) + c;                               \
                    if (cc >= a.batch) break;                                  \
                    const float *xp = xsm[c] + lane * LANE_XPAD;               \
                    float t = 0;                                               \
                    for (int j = 0; j < 16; j++) {                             \
                        t += kv[q[j] & 0xF] * xp[j];                           \
                        t += kv[q[j] >> 4]  * xp[j + 16];                      \
                    }                                                          \
                    s[cc] += d * t;                                            \
                }                                                              \
            }                                                                  \
            __syncthreads();                                                   \
        }                                                                      \
    }                                                                          \
    if (live)                                                                  \
        for (int c = 0; c < a.batch && c < NC; c++) {                          \
            float r = warp_sum(s[c]);                                          \
            if (lane == 0) y[(ulong64)c * a.ys + row] =                        \
                a.has_bias ? r + bias[row] : r;                                \
        }                                                                      \
}
GEMVB_MXFP4_HALVES(k_gemvb_mxfp4_x16, 16)

// ---- Q4_0: k_mv_q4_0's twin. The fused MoE prefill's Q4_0 expert kernel is
// k_mv_q4_0's lane-per-block body (k_moe_mv_q4_0), not the coalesced
// k_gemv_q4_0 that k_gemvb_q4_0_x* reproduce; the by-expert prefill runs Q4_0
// expert columns through this one: whole blocks per lane (b = lane, lane +
// 32, ...), one accumulator per column, the same inner expression and warp_sum.
#define GEMVB_Q4_0_MV(NAME, NC)                                                \
extern "C" __global__ void NAME(MV_PARAMS) {                                   \
    __shared__ float xsm[NC][32 * LANE_XPAD];                                  \
    unsigned warp = threadIdx.x >> 5;                                          \
    unsigned lane = threadIdx.x & 31;                                          \
    unsigned row  = blockIdx.x * GEMM_WARPS + warp;                            \
    bool live = row < (unsigned)a.n_out;                                       \
    int nb = a.n_in / 32;                                                      \
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 18;      \
    float s[NC] = {0};                                                         \
    for (int b0 = 0; b0 < nb; b0 += 32) {                                      \
        int nblk = nb - b0 < 32 ? nb - b0 : 32;                                \
        for (int c = 0; c < NC && c < a.batch; c++)                            \
            LANE_STAGE_X(xsm[c], x + (ulong64)c * a.xs, b0, nblk)              \
        __syncthreads();                                                       \
        if (live && (int)lane < nblk) {                                        \
            const uchar *blk = rw + (ulong64)(b0 + lane) * 18;                 \
            float d = f16f(blk);                                               \
            const uchar *q = blk + 2;                                          \
            _Pragma("unroll")                                                  \
            for (int c = 0; c < NC; c++) {                                     \
                if (c >= a.batch) break;                                       \
                const float *xp = xsm[c] + lane * LANE_XPAD;                   \
                float t = 0;                                                   \
                for (int j = 0; j < 16; j++)                                   \
                    t += ((int)(q[j] & 0xF) - 8) * xp[j] + ((int)(q[j] >> 4) - 8) * xp[j + 16]; \
                s[c] += d * t;                                                 \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
    }                                                                          \
    if (live)                                                                  \
        for (int c = 0; c < a.batch && c < NC; c++) {                          \
            float r = warp_sum(s[c]);                                          \
            if (lane == 0) y[(ulong64)c * a.ys + row] =                        \
                a.has_bias ? r + bias[row] : r;                                \
        }                                                                      \
}
GEMVB_Q4_0_MV(k_gemvb_q4_0_mv_x4, 4)
GEMVB_Q4_0_MV(k_gemvb_q4_0_mv_x8, 8)

extern "C" __global__ void k_mv_iq4_xs(MV_PARAMS) {
    IQ_LANE_MV1(iq4xs_lane_n, 136)
}

// width-classed twins of the codebook GEMVs (2026-10-08): before these a
// 2-8 row verify tile ran the batch-1 kernel once per column
IQ_LANE_MVB(k_gemvb_iq2_xxs_x4, iq2xxs_lane_n, 66, 4)
IQ_LANE_MVB(k_gemvb_iq2_xxs_x8, iq2xxs_lane_n, 66, 8)
IQ_LANE_MVB(k_gemvb_iq2_xs_x4, iq2xs_lane_n, 74, 4)
IQ_LANE_MVB(k_gemvb_iq2_xs_x8, iq2xs_lane_n, 74, 8)
IQ_LANE_MVB(k_gemvb_iq2_s_x4, iq2s_lane_n, 82, 4)
IQ_LANE_MVB(k_gemvb_iq2_s_x8, iq2s_lane_n, 82, 8)
IQ_LANE_MVB(k_gemvb_iq3_xxs_x4, iq3xxs_lane_n, 98, 4)
IQ_LANE_MVB(k_gemvb_iq3_xxs_x8, iq3xxs_lane_n, 98, 8)
IQ_LANE_MVB(k_gemvb_iq3_s_x4, iq3s_lane_n, 110, 4)
IQ_LANE_MVB(k_gemvb_iq3_s_x8, iq3s_lane_n, 110, 8)
GEMVB_IQ4XS(k_gemvb_iq4_xs_x4, 4)
GEMVB_IQ4XS(k_gemvb_iq4_xs_x8, 8)
IQ_LANE_MVB(k_gemvb_iq2_xxs_x16, iq2xxs_lane_n, 66, 16)
IQ_LANE_MVB(k_gemvb_iq2_xs_x16, iq2xs_lane_n, 74, 16)
IQ_LANE_MVB(k_gemvb_iq2_s_x16, iq2s_lane_n, 82, 16)
IQ_LANE_MVB(k_gemvb_iq3_xxs_x16, iq3xxs_lane_n, 98, 16)
IQ_LANE_MVB(k_gemvb_iq3_s_x16, iq3s_lane_n, 110, 16)
GEMVB_IQ4XS(k_gemvb_iq4_xs_x16, 16)

// ---- int8-activation IQ3_S GEMV (RUNNER_CUDA_Q8X=1, EXPERIMENTAL) ----------
// Narrowed in R3.84 to IQ3_S only (+22% decode; Q4_K, Q8_0, IQ3_XXS and IQ4_XS
// retired). x is quantized once per call to int8 in 32-element blocks (scale
// amax/127), and a lane's eight codebook weights are packed into two signed
// int8x4 words for __dp4a, the route llama.cpp's MMVQ takes. A verify column
// then costs two integer dot instructions per lane-block instead of eight float
// FMAs and eight float loads. NOT the float route's bits: the activation is
// rounded to int8, so this is tolerance-gated against the CPU like every
// reassociating kernel; within the route, batch-1 and the 2..8-column kernels
// share one lane function, so a verify row is still the plain decode's bits.
extern "C" __global__ void k_quant_q8x(const float *x, signed char *xq, float *dx,
                                       int n, int ncols, int xs) {
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int nbk = n / 32;
    if (gw >= nbk * ncols) return;
    int c = gw / nbk, bk = gw - c * nbk;
    float v = x[(ulong64)c * xs + bk * 32 + lane];
    float am = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    float d = am / 127.0f;
    int q = d > 0.0f ? __float2int_rn(v / d) : 0;
    xq[(ulong64)c * n + bk * 32 + lane] = (signed char)q;
    if (lane == 0) dx[(ulong64)c * nbk + bk] = d;
}

// four magnitude bytes, negated where sign bits 0..3 are set, as int8x4
static __device__ __forceinline__ int iq_pack4(unsigned g, unsigned s) {
    unsigned m = ((s & 1u) ? 0x000000ffu : 0u) | ((s & 2u) ? 0x0000ff00u : 0u) |
                 ((s & 4u) ? 0x00ff0000u : 0u) | ((s & 8u) ? 0xff000000u : 0u);
    return (int)__vsub4(g ^ m, m);
}

#define Q8X_COLS(W1, OFF1, W2, OFF2, SCALE) \
    _Pragma("unroll") \
    for (int c = 0; c < nc; c++) { \
        const signed char *xc = xq + (ulong64)c * n; \
        int s = __dp4a(W1, *(const int *)(xc + (OFF1)), 0); \
        s = __dp4a(W2, *(const int *)(xc + (OFF2)), s); \
        acc[c] += (SCALE) * dx[(ulong64)c * (n / 32) + ib] * (float)s; \
    }

// xq/dx point at this block's 256 elements / 8 scales of column 0; n is the
// column stride (the row length)
static __device__ __forceinline__ void iq3s_q8(const uchar *blk, const signed char *xq, const float *dx,
                                               int n, int lane, int nc, float *acc) {
    int ib = lane >> 2, l = lane & 3, pair = ib >> 1, h = ib & 1;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *qh = blk + 66, *sg = blk + 74 + ib * 4, *sc = blk + 106;
    float db = d * (float)(1 + 2 * (h ? (sc[pair] >> 4) : (sc[pair] & 0xF)));
    unsigned hb = qh[ib];
    unsigned g1 = kiq3s_grid[qs[2 * l + 0] | ((hb << (8 - 2 * l)) & 256)];
    unsigned g2 = kiq3s_grid[qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256)];
    unsigned signs = sg[l];
    int w1 = iq_pack4(g1, signs), w2 = iq_pack4(g2, signs >> 4);
    Q8X_COLS(w1, ib * 32 + l * 8, w2, ib * 32 + l * 8 + 4, db)
}

#define Q8X_PARAMS const uchar *wb, const signed char *xq, const float *dx, float *y, mv_args a, const float *bias
// ROWS rows per warp, NC columns; 4 warps per 128-thread block
#define Q8X_MV(NAME, fn, BS, NC, ROWS) \
extern "C" __global__ void NAME(Q8X_PARAMS) { \
    unsigned row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * (ROWS); \
    unsigned lane = threadIdx.x & 31; \
    if (row0 >= (unsigned)a.n_out) return; \
    int nb = a.n_in / 256; \
    float acc[ROWS][NC]; \
    _Pragma("unroll") for (int r = 0; r < (ROWS); r++) _Pragma("unroll") for (int c = 0; c < (NC); c++) acc[r][c] = 0.0f; \
    for (int b = 0; b < nb; b++) { \
        _Pragma("unroll") \
        for (int r = 0; r < (ROWS); r++) \
            if (row0 + r < (unsigned)a.n_out) \
                fn(wb + a.w_off + ((ulong64)(row0 + r) * nb + b) * BS, xq + b * 256, dx + b * 8, \
                   a.n_in, lane, (NC), acc[r]); \
    } \
    _Pragma("unroll") \
    for (int r = 0; r < (ROWS); r++) { \
        unsigned row = row0 + r; \
        for (int t = 0; t < a.batch && t < (NC); t++) { \
            float s = warp_sum(acc[r][t]); \
            if (lane == 0 && row < (unsigned)a.n_out) y[(ulong64)t * a.ys + row] = a.has_bias ? s + bias[row] : s; \
        } \
    } \
}
Q8X_MV(k_q8x_iq3_s_x1, iq3s_q8, 110, 1, 2)
Q8X_MV(k_q8x_iq3_s_x2, iq3s_q8, 110, 2, 1)
Q8X_MV(k_q8x_iq3_s_x3, iq3s_q8, 110, 3, 1)
Q8X_MV(k_q8x_iq3_s_x4, iq3s_q8, 110, 4, 1)
Q8X_MV(k_q8x_iq3_s_x5, iq3s_q8, 110, 5, 1)
Q8X_MV(k_q8x_iq3_s_x6, iq3s_q8, 110, 6, 1)
Q8X_MV(k_q8x_iq3_s_x7, iq3s_q8, 110, 7, 1)
Q8X_MV(k_q8x_iq3_s_x8, iq3s_q8, 110, 8, 1)

// exact widths 2, 3, 5, 6 and 7 (2026-10-08): the x4/x8 classes made a 5-row
// verify tile (--draft-k 4) pay for eight columns; the 27B head decoded at
// 10.6 tok/s at k=4 against 13.6 at k=3 for that reason
IQ_LANE_MVB(k_gemvx_iq2_xxs_x2, iq2xxs_lane_n, 66, 2)
IQ_LANE_MVB(k_gemvx_iq2_xxs_x3, iq2xxs_lane_n, 66, 3)
IQ_LANE_MVB(k_gemvx_iq2_xxs_x5, iq2xxs_lane_n, 66, 5)
IQ_LANE_MVB(k_gemvx_iq2_xxs_x6, iq2xxs_lane_n, 66, 6)
IQ_LANE_MVB(k_gemvx_iq2_xxs_x7, iq2xxs_lane_n, 66, 7)
IQ_LANE_MVB(k_gemvx_iq2_xs_x2, iq2xs_lane_n, 74, 2)
IQ_LANE_MVB(k_gemvx_iq2_xs_x3, iq2xs_lane_n, 74, 3)
IQ_LANE_MVB(k_gemvx_iq2_xs_x5, iq2xs_lane_n, 74, 5)
IQ_LANE_MVB(k_gemvx_iq2_xs_x6, iq2xs_lane_n, 74, 6)
IQ_LANE_MVB(k_gemvx_iq2_xs_x7, iq2xs_lane_n, 74, 7)
IQ_LANE_MVB(k_gemvx_iq2_s_x2, iq2s_lane_n, 82, 2)
IQ_LANE_MVB(k_gemvx_iq2_s_x3, iq2s_lane_n, 82, 3)
IQ_LANE_MVB(k_gemvx_iq2_s_x5, iq2s_lane_n, 82, 5)
IQ_LANE_MVB(k_gemvx_iq2_s_x6, iq2s_lane_n, 82, 6)
IQ_LANE_MVB(k_gemvx_iq2_s_x7, iq2s_lane_n, 82, 7)
IQ_LANE_MVB(k_gemvx_iq3_xxs_x2, iq3xxs_lane_n, 98, 2)
IQ_LANE_MVB(k_gemvx_iq3_xxs_x3, iq3xxs_lane_n, 98, 3)
IQ_LANE_MVB(k_gemvx_iq3_xxs_x5, iq3xxs_lane_n, 98, 5)
IQ_LANE_MVB(k_gemvx_iq3_xxs_x6, iq3xxs_lane_n, 98, 6)
IQ_LANE_MVB(k_gemvx_iq3_xxs_x7, iq3xxs_lane_n, 98, 7)
IQ_LANE_MVB(k_gemvx_iq3_s_x2, iq3s_lane_n, 110, 2)
IQ_LANE_MVB(k_gemvx_iq3_s_x3, iq3s_lane_n, 110, 3)
IQ_LANE_MVB(k_gemvx_iq3_s_x5, iq3s_lane_n, 110, 5)
IQ_LANE_MVB(k_gemvx_iq3_s_x6, iq3s_lane_n, 110, 6)
IQ_LANE_MVB(k_gemvx_iq3_s_x7, iq3s_lane_n, 110, 7)

// ---------------------------------------------------------------- elementwise
// grid.y = token column for k_add (different x/d strides); silu operates on
// the contiguous [batch][n_ff] region in one launch

extern "C" __global__ void k_silu_mul(float *g, const float *u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = g[i];
        g[i] = (x / (1.0f + expf(-x))) * u[i];
    }
}

extern "C" __global__ void k_gelu_mul(float *g, const float *u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = g[i];
        float t = tanhf(0.7978845608f * (x + 0.044715f * x * x * x));
        g[i] = 0.5f * x * (1.0f + t) * u[i];
    }
}

// The exact GELU, transformers' ACT2FN["gelu"] (spark2_5): 1:1 with
// gated_act(ACT_GELU_ERF) on the host, 0.5 * g * (1 + erf(g / sqrt 2)) * u.
// erff here is CUDA's own (the PTX is built without fast math).
extern "C" __global__ void k_gelu_erf_mul(float *g, const float *u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = g[i];
        g[i] = 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)) * u[i];
    }
}

// gpt-oss clamped alpha-sigmoid GLU, 1:1 with gated_act(ACT_SWIGLU_OAI) in
// model.c (itself transcribed from llama.cpp's swiglu_oai): gate clamped
// above only, up clamped both sides, up carries a +1 shift. The x <= -50
// early-zero mirrors the CPU guard exactly so both backends emit the same
// value there (0.0f rather than the -0.0f the division limit would give).
static __device__ __forceinline__ float swiglu_oai(float g, float u) {
    const float alpha = 1.702f, limit = 7.0f;
    float x = g < limit ? g : limit;
    float y = u < -limit ? -limit : (u > limit ? limit : u);
    float gl = x < -50.0f ? 0.0f : x / (1.0f + expf(alpha * -x));
    return gl * (y + 1.0f);
}

extern "C" __global__ void k_swiglu_oai_mul(float *g, const float *u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = swiglu_oai(g[i], u[i]);
}

extern "C" __global__ void k_add(float *x, const float *d, int n, int xs, int ds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[(ulong64)blockIdx.y * xs + i] += d[(ulong64)blockIdx.y * ds + i];
}

// whole-layer output scalar (gemma4): x *= s, grid.y = token column
extern "C" __global__ void k_scale(float *x, float s, int n, int xs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[(ulong64)blockIdx.y * xs + i] *= s;
}

// ------------------------------------------------- sparse-MoE device routing
// Device-side softmax -> top-k -> renormalize, replacing the per-token
// DtoH round-trip that forced MoE decode onto the eager (graph_bad) path.
//
// BIT-IDENTITY CONTRACT (moe-gpu-routing spec): this kernel is the device
// mirror of moe_route() in model.c, and the byte-identical CPU==GPU greedy
// cert depends on it selecting exactly as the host would given the same
// logits. It therefore runs SERIALLY, one thread per token, with the host's
// exact arithmetic: same max-scan order, one expf per element in element
// order, same summation order, division (not reciprocal-multiply), and the
// strict `>` compare that sends ties to the lowest expert index. At
// n_expert <= 256 a serial thread is microseconds per token; do not
// restructure this into a parallel reduction — reordering floats here is
// what the contract forbids.
//
// logits: [tokens][ls]; sel/selw: [tokens][used]. lg[] is a local (per-
// thread) working copy so the router logits buffer itself stays intact.
//
// renorm: 1 divides the selected weights by their sum (every family that
// renormalises, expert_weights_norm true), 0 keeps them as the softmax gave
// them (deepseek2, expert_weights_norm false: the publisher's
// norm_topk_prob = False). The flag is uniform across the launch; with it
// on, each weight is the same division it was.
extern "C" __global__ void k_moe_route(const float *logits, int *sel,
                                       float *selw, int ne, int used,
                                       int tokens, int ls, int renorm) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    // MOE_ROUTE_MAX experts per token in local memory (one thread per token);
    // 512 for Qwen3.8-Flash-Next (the host clamps ne to this bound)
    float lg[512];
    const float *src = logits + (ulong64)t * ls;
    for (int e = 0; e < ne; e++) lg[e] = src[e];
    float mx = lg[0];
    for (int e = 1; e < ne; e++)
        if (lg[e] > mx) mx = lg[e];
    float ssum = 0.0f;
    for (int e = 0; e < ne; e++) {
        // Device expf differs from the host libm by ~1-2 ulp, so the fused
        // path is NOT byte-identical to the host routing — the certified
        // MoE byte-identity property is therefore defined over the EAGER
        // path (RUNNER_MOE_EAGER=1, pinned in the certification harnesses;
        // see docs/compatibility-program.md). The fused default's contract
        // is the weaker, verified class: expert selection identical, selw
        // within 1 ulp of the host reference (the reciprocal-multiply
        // mirror below keeps the divergence to expf alone). History: a
        // correctly-rounded (float)exp((double)x) here DID bit-match
        // correctly-rounded hosts (UCRT), but a fast-math/libmvec host is
        // ~4 ulp and unreachable by construction, so certification pinned
        // eager and this kernel keeps the plain fp32 expf.
        float p = expf(lg[e] - mx);
        lg[e] = p;
        ssum += p;
    }
    // Per-element division, not a hoisted reciprocal-multiply. A
    // reciprocal mirror of the host's -freciprocal-math codegen briefly
    // lived here chasing selw bit-identity; that goal was retired by the
    // eager certification pin (RUNNER_MOE_EAGER=1, bf93510), and the
    // lab MIG-slice splice-proof (suite plan, 2026-07-29 evening: per-kernel
    // PTX hashing + splicing the old body restores 102.9 tok/s from 79.7)
    // showed the rcp.rn.f32 form JITs ~58 us/launch slower on the MIG —
    // x48 layers = 23% of MoE decode. Plain division satisfies the fused
    // contract (selection identical, selw within ~2 ulp of the host).
    for (int e = 0; e < ne; e++) lg[e] /= ssum;
    int   *ts = sel  + (ulong64)t * used;
    float *tw = selw + (ulong64)t * used;
    float denom = 0.0f;
    for (int s = 0; s < used; s++) {
        int best = 0;
        float bp = -1.0f;
        for (int e = 0; e < ne; e++)
            if (lg[e] > bp) { bp = lg[e]; best = e; }
        ts[s] = best;
        tw[s] = bp;
        denom += bp;
        lg[best] = -1.0f;
    }
    // per-element division, same rationale as the softmax normalization
    if (renorm)
        for (int s = 0; s < used; s++) tw[s] /= denom;
}

// RUNNER_MOE_REPLAY on the device (R3.21.2): k_moe_route's arithmetic, but at
// a (position, layer) the trace holds, slot s takes the recorded expert, as
// model.c's moe_route and gemma_route do: the weight is this run's own
// probability for it, the remaining experts compete for the later slots, and
// the renormalisation is the same. tab is [npos][nlayer][used], -1 in slot 0
// where the trace has no record; column t is position pos0 + t. cnt[0..2]
// count the forced slots, the slots whose own choice differed, and the
// (position, layer) pairs the trace did not hold (model.c's counters).
// renorm as k_moe_route's.
extern "C" __global__ void k_moe_route_replay(const float *logits, int *sel,
                                              float *selw, int ne, int used,
                                              int tokens, int ls, const int *tab,
                                              int npos, int nlayer, int pos0,
                                              int layer, unsigned *cnt, int renorm) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    float lg[512];
    const float *src = logits + (ulong64)t * ls;
    for (int e = 0; e < ne; e++) lg[e] = src[e];
    float mx = lg[0];
    for (int e = 1; e < ne; e++)
        if (lg[e] > mx) mx = lg[e];
    float ssum = 0.0f;
    for (int e = 0; e < ne; e++) {
        float p = expf(lg[e] - mx);
        lg[e] = p;
        ssum += p;
    }
    for (int e = 0; e < ne; e++) lg[e] /= ssum;
    int pos = pos0 + t;
    const int *forced = pos >= 0 && pos < npos
        ? tab + ((ulong64)pos * nlayer + layer) * used : 0;
    if (forced && forced[0] < 0) forced = 0;
    if (!forced) atomicAdd(&cnt[2], 1u);
    int   *ts = sel  + (ulong64)t * used;
    float *tw = selw + (ulong64)t * used;
    float denom = 0.0f;
    for (int s = 0; s < used; s++) {
        int best = 0;
        float bp = -1.0f;
        for (int e = 0; e < ne; e++)
            if (lg[e] > bp) { bp = lg[e]; best = e; }
        if (forced) {
            atomicAdd(&cnt[0], 1u);
            if (forced[s] != best) atomicAdd(&cnt[1], 1u);
            if (forced[s] < ne) { best = forced[s]; bp = lg[best]; }
        }
        ts[s] = best;
        tw[s] = bp;
        denom += bp;
        lg[best] = -1.0f;
    }
    if (renorm)
        for (int s = 0; s < used; s++) tw[s] /= denom;
}

// -------------------------------------------- indirect expert matvec (MoE)
// One launch computes ALL selected experts' matvecs for one token: grid.y is
// the expert slot, the weight base is resolved in-kernel from sel[slot] and
// the fused-3D expert stride (the same arithmetic moe_expert_weight does on
// the host — moved into the kernel args so no host round-trip remains).
//
// Numerics: each body below is a verbatim copy of the kernel enc_mv would
// have launched for that quant type at batch 1 (k_gemv_* where the coalesced
// variant exists, k_mv_* otherwise) — only the weight-base computation and
// the slot-indexed x/y columns differ, so per-row results are bit-identical
// to the eager path's launches and every existing per-model cert carries
// over. Expert FFNs carry no bias in any supported arch, so there is no bias
// parameter.
//
// xs = x column stride per slot (0: all slots read the same input, the
// gate/up case; nff: per-slot hidden, the down case); ys = y column stride.


#define MOE_MV_HEAD \
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); \
    unsigned lane = threadIdx.x & 31; \
    if (row >= (unsigned)a.n_out) return; \
    const uchar *wbase = wb + a.w_off + (ulong64)sel[blockIdx.y] * a.estride; \
    x += (ulong64)blockIdx.y * a.xs; \
    float s = 0;

#define MOE_MV_TAIL \
    s = warp_sum(s); \
    if (lane == 0) y[(ulong64)blockIdx.y * a.ys + row] = s;

#define MOE_MV_PARAMS \
    const uchar *wb, const float *x, float *y, moe_args a, const int *sel

// body of k_mv_f32
extern "C" __global__ void k_moe_mv_f32(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    const float *rw = (const float *)wbase + (ulong64)row * a.n_in;
    for (int i = lane; i < a.n_in; i += 32) s += rw[i] * x[i];
    MOE_MV_TAIL;
}

// body of k_mv_f16
extern "C" __global__ void k_moe_mv_f16(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    const __half *rw = (const __half *)wbase + (ulong64)row * a.n_in;
    for (int i = lane; i < a.n_in; i += 32) s += __half2float(rw[i]) * x[i];
    MOE_MV_TAIL;
}

// body of k_gemv_q8_0 (the batch-1 kernel enc_mv picks for Q8_0)
extern "C" __global__ void k_moe_mv_q8_0(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)row * nb * 34;
    int bsub = (int)(lane >> 3);
    int boff = ((int)lane & 7) * 4;
    int b4 = nb & ~3;
    for (int b0 = 0; b0 < b4; b0 += 4) {
        const uchar *blk = rw + (ulong64)(b0 + bsub) * 34;
        float d = f16f(blk);
        const uchar *qp = blk + 2 + boff;
        ushort16 u0 = *(const ushort16 *)qp, u1 = *(const ushort16 *)(qp + 2);
        int q0 = (int)(signed char)(u0 & 0xFF), q1 = (int)(signed char)(u0 >> 8);
        int q2 = (int)(signed char)(u1 & 0xFF), q3 = (int)(signed char)(u1 >> 8);
        const float4 xv = *(const float4 *)(x + (ulong64)(b0 + bsub) * 32 + boff);
        s += d * ((float)q0 * xv.x + (float)q1 * xv.y +
                  (float)q2 * xv.z + (float)q3 * xv.w);
    }
    for (int b = b4; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 34;
        float d = f16f(blk);
        const signed char *q = (const signed char *)(blk + 2);
        s += d * ((float)q[lane] * x[(ulong64)b * 32 + lane]);
    }
    MOE_MV_TAIL;
}

// The staged form of the lane-per-block bodies (LANE_XPAD, at k_mv_q4_0):
// a launch's rows all read the slot's same x, so they share each copy.
#define MOE_LANE_HEAD                                                          \
    __shared__ float xsm[32 * LANE_XPAD];                                      \
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);        \
    unsigned lane = threadIdx.x & 31;                                          \
    bool live = row < (unsigned)a.n_out;                                       \
    const uchar *wbase = wb + a.w_off + (ulong64)sel[blockIdx.y] * a.estride;  \
    x += (ulong64)blockIdx.y * a.xs;                                           \
    float s = 0;
#define MOE_LANE_HEAD_N(EL)                                                    \
    __shared__ float xsm[32 * ((EL) + 1)];                                     \
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);        \
    unsigned lane = threadIdx.x & 31;                                          \
    bool live = row < (unsigned)a.n_out;                                       \
    const uchar *wbase = wb + a.w_off + (ulong64)sel[blockIdx.y] * a.estride;  \
    x += (ulong64)blockIdx.y * a.xs;                                           \
    float s = 0;
#define MOE_LANE_TAIL                                                          \
    if (live) {                                                                \
        s = warp_sum(s);                                                       \
        if (lane == 0) y[(ulong64)blockIdx.y * a.ys + row] = s;                \
    }

// body of k_mv_q4_0, lane per block (k_gemv_q4_0, the coalesced GEMV, came
// later and sums in another order; the by-expert prefill's Q4_0 twins below
// reproduce this body, not that one)
extern "C" __global__ void k_moe_mv_q4_0(MOE_MV_PARAMS) {
    MOE_LANE_HEAD;
    int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 18;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_X(xsm, x, b0, nblk)
        __syncthreads();
        if (live && (int)lane < nblk) {
            const uchar *blk = rw + (ulong64)(b0 + lane) * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            const float *xp = xsm + lane * LANE_XPAD;
            float t = 0;
            for (int j = 0; j < 16; j++)
                t += ((int)(q[j] & 0xF) - 8) * xp[j] + ((int)(q[j] >> 4) - 8) * xp[j + 16];
            s += d * t;
        }
        __syncthreads();
    }
    MOE_LANE_TAIL;
}

// body of k_mv_mxfp4 (gpt-oss experts; no coalesced GEMV exists for MXFP4)
extern "C" __global__ void k_moe_mv_mxfp4(MOE_MV_PARAMS) {
    __shared__ float kv[16];
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];
    MOE_LANE_HEAD;
    int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 17;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_X(xsm, x, b0, nblk)
        __syncthreads();
        if (live && (int)lane < nblk) {
            const uchar *blk = rw + (ulong64)(b0 + lane) * 17;
            float d = ldexpf(1.0f, (int)blk[0] - 127);
            const uchar *q = blk + 1;
            const float *xp = xsm + lane * LANE_XPAD;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                t += kv[q[j] & 0xF] * xp[j];
                t += kv[q[j] >> 4]  * xp[j + 16];
            }
            s += d * t;
        }
        __syncthreads();
    }
    MOE_LANE_TAIL;
}

// body of k_mv_nvfp4 (ModelOpt NVFP4 expert tensors)
extern "C" __global__ void k_moe_mv_nvfp4(MOE_MV_PARAMS, float scale) {
    __shared__ float kv[16];
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];
    MOE_LANE_HEAD_N(64)
    int nb = a.n_in / 64;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 36;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 64)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (64 + 1);
            const uchar *blk = rw + (ulong64)b * 36;
            for (int sub = 0; sub < 4; sub++) {
                float d = ue4m3f(blk[sub]);
                const uchar *q = blk + 4 + sub * 8;
                const float *xp = xs_ + sub * 16;
                float t = 0;
                for (int j = 0; j < 8; j++) {
                    t += kv[q[j] & 0xF] * xp[j];
                    t += kv[q[j] >> 4]  * xp[j + 8];
                }
                s += d * t;
            }
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s) * scale;
        if (lane == 0) y[(ulong64)blockIdx.y * a.ys + row] = s;
    }
}

// body of k_gemv_q4_K
extern "C" __global__ void k_moe_mv_q4_K(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wbase + (ulong64)row * nb * 144;
    int g     = (int)(lane >> 2);
    int ji    = (int)(lane >> 3);
    int sh    = ((((int)lane >> 2) & 1) == 0) ? 0 : 4;
    int bbase = ((int)lane & 3) * 8;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 144;
        float dd   = f16f(blk);
        float dmin = f16f(blk + 2);
        uchar sg, mg;
        get_scale_min_k4(g, blk + 4, &sg, &mg);
        float dg = dd * (float)sg, mmg = dmin * (float)mg;
        uint2 qv = *(const uint2 *)(blk + 16 + ji * 32 + bbase);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        uint v0 = (qv.x >> sh) & 0x0F0F0F0Fu, v1 = (qv.y >> sh) & 0x0F0F0F0Fu;
        float t  = (float)(v0 & 0xFF)         * x0.x
                 + (float)((v0 >>  8) & 0xFF) * x0.y
                 + (float)((v0 >> 16) & 0xFF) * x0.z
                 + (float)((v0 >> 24)       ) * x0.w
                 + (float)(v1 & 0xFF)         * x1.x
                 + (float)((v1 >>  8) & 0xFF) * x1.y
                 + (float)((v1 >> 16) & 0xFF) * x1.z
                 + (float)((v1 >> 24)       ) * x1.w;
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        s += dg * t - mmg * sx;
    }
    MOE_MV_TAIL;
}

// body of k_mv_iq3_xxs (Qwen3.8-Flash-Next gate/up experts)
extern "C" __global__ void k_moe_mv_iq3_xxs(MOE_MV_PARAMS) {
    IQ_LANE_MOE_MV(iq3xxs_lane, 98)
}

// body of k_mv_iq4_nl (Qwen3.8-Flash-Next down experts)
extern "C" __global__ void k_moe_mv_iq4_nl(MOE_MV_PARAMS) {
    MOE_LANE_HEAD_N(32)
    int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 18;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            const float *xp = xs_;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                t += (float)kv_iq4[q[j] & 0xF] * xp[j];
                t += (float)kv_iq4[q[j] >> 4]  * xp[j + 16];
            }
            s += d * t;
        }
        __syncthreads();
    }
    MOE_LANE_TAIL;
}

// The legacy 32-element types (2026-10-21): llama-quantize's Q4_K_M mix of
// gemma-4-26B-A4B stores some expert tensors as Q5_0 (a width its K-quants
// do not divide), and with no indirect kernel for it the whole model left
// the fused device routing for the eager path. Each is the body of its
// lane-per-block batch-1 kernel (k_mv_q5_0 / k_mv_q4_1 / k_mv_q5_1).
extern "C" __global__ void k_moe_mv_q5_0(MOE_MV_PARAMS) {
    MOE_LANE_HEAD_N(32)
    int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 22;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 22;
            float d = f16f(blk);
            uint qh = (uint)blk[2] | ((uint)blk[3] << 8) |
                      ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
            const uchar *q = blk + 6;
            const float *xp = xs_;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                int x0 = (int)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) - 16;
                int x1 = (int)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                t += x0 * xp[j] + x1 * xp[j + 16];
            }
            s += d * t;
        }
        __syncthreads();
    }
    MOE_LANE_TAIL;
}

extern "C" __global__ void k_moe_mv_q4_1(MOE_MV_PARAMS) {
    MOE_LANE_HEAD_N(32)
    int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 20;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 20;
            float d  = f16f(blk);
            float mm = f16f(blk + 2);
            const uchar *q = blk + 4;
            const float *xp = xs_;
            float t = 0, sx = 0;
            for (int j = 0; j < 16; j++) {
                t += (float)(q[j] & 0xF) * xp[j] + (float)(q[j] >> 4) * xp[j + 16];
                sx += xp[j] + xp[j + 16];
            }
            s += d * t + mm * sx;
        }
        __syncthreads();
    }
    MOE_LANE_TAIL;
}

extern "C" __global__ void k_moe_mv_q5_1(MOE_MV_PARAMS) {
    MOE_LANE_HEAD_N(32)
    int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 24;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 24;
            float d  = f16f(blk);
            float mm = f16f(blk + 2);
            uint qh = (uint)blk[4] | ((uint)blk[5] << 8) |
                      ((uint)blk[6] << 16) | ((uint)blk[7] << 24);
            const uchar *q = blk + 8;
            const float *xp = xs_;
            float t = 0, sx = 0;
            for (int j = 0; j < 16; j++) {
                t += (float)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) * xp[j] +
                     (float)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) * xp[j + 16];
                sx += xp[j] + xp[j + 16];
            }
            s += d * t + mm * sx;
        }
        __syncthreads();
    }
    MOE_LANE_TAIL;
}

// body of k_mv_iq2_s (Qwen3.8-Flash-Next gate/up experts on 20 of 48 blocks)
extern "C" __global__ void k_moe_mv_iq2_s(MOE_MV_PARAMS) {
    IQ_LANE_MOE_MV(iq2s_lane, 82)
}

extern "C" __global__ void k_moe_mv_iq2_xs(MOE_MV_PARAMS) {
    IQ_LANE_MOE_MV(iq2xs_lane, 74)
}

extern "C" __global__ void k_moe_mv_iq2_xxs(MOE_MV_PARAMS) {
    IQ_LANE_MOE_MV(iq2xxs_lane, 66)
}

// body of k_mv_iq3_s (Qwen3.8-Flash-Next gate/up experts on 10 of 48 blocks)
extern "C" __global__ void k_moe_mv_iq3_s(MOE_MV_PARAMS) {
    IQ_LANE_MOE_MV(iq3s_lane, 110)
}

// body of k_mv_iq4_xs (Qwen3.8-Flash-Next gate/up experts on its last block)
extern "C" __global__ void k_moe_mv_iq4_xs(MOE_MV_PARAMS) {
    MOE_LANE_HEAD_N(256)
    int nb = a.n_in / 256;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 136;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 256)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (256 + 1);
            const uchar *blk = rw + (ulong64)b * 136;
            float d = f16f(blk);
            unsigned sh = (unsigned)blk[2] | ((unsigned)blk[3] << 8);
            const uchar *sl = blk + 4;
            const uchar *q  = blk + 8;
            const float *xp = xs_;
            for (int ib = 0; ib < 8; ib++) {
                int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4);
                float dl = d * (ls - 32);
                float t = 0;
                for (int j = 0; j < 16; j++) {
                    t += (float)kv_iq4[q[j] & 0xF] * xp[j];
                    t += (float)kv_iq4[q[j] >> 4]  * xp[j + 16];
                }
                s += dl * t;
                q += 16; xp += 32;
            }
        }
        __syncthreads();
    }
    MOE_LANE_TAIL;
}

// body of k_mv_q2_0 (some blocks' down experts in the GSQ release)
extern "C" __global__ void k_moe_mv_q2_0(MOE_MV_PARAMS) {
    MOE_LANE_HEAD_N(64)
    int nb = a.n_in / 64;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 18;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 64)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (64 + 1);
            const uchar *blk = rw + (ulong64)b * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            const float *xp = xs_;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                uchar c = q[j];
                t += ((int)(c & 3) - 1) * xp[4 * j]
                   + ((int)((c >> 2) & 3) - 1) * xp[4 * j + 1]
                   + ((int)((c >> 4) & 3) - 1) * xp[4 * j + 2]
                   + ((int)(c >> 6) - 1) * xp[4 * j + 3];
            }
            s += d * t;
        }
        __syncthreads();
    }
    MOE_LANE_TAIL;
}

// body of k_gemv_q5_K
extern "C" __global__ void k_moe_mv_q5_K(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wbase + (ulong64)row * nb * 176;
    int g     = (int)(lane >> 2);
    int ji    = (int)(lane >> 3);
    int sh    = ((((int)lane >> 2) & 1) == 0) ? 0 : 4;
    int bbase = ((int)lane & 3) * 8;
    int hshift = g;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 176;
        uint2 h01 = *(const uint2 *)blk, h23 = *(const uint2 *)(blk + 8);
        unsigned short hd = (unsigned short)(h01.x & 0xFFFFu), hm = (unsigned short)(h01.x >> 16);
        float dd = __half2float(*(const __half *)&hd), dmin = __half2float(*(const __half *)&hm);
        int i4 = 8 * (g & 3);
        uint sg = (g < 4) ? ((h01.y >> i4) & 63u)
                          : (((h23.y >> i4) & 0xFu) | ((((h01.y >> i4) >> 6) & 3u) << 4));
        uint mg = (g < 4) ? ((h23.x >> i4) & 63u)
                          : ((((h23.y >> i4) >> 4) & 0xFu) | ((((h23.x >> i4) >> 6) & 3u) << 4));
        float dg = dd * (float)sg, mmg = dmin * (float)mg;
        uint2 qv = *(const uint2 *)(blk + 48 + ji * 32 + bbase);
        uint2 hv = *(const uint2 *)(blk + 16 + bbase);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        uint v0 = (qv.x >> sh) & 0x0F0F0F0Fu, v1 = (qv.y >> sh) & 0x0F0F0F0Fu;
        uint h0 = ((hv.x >> hshift) & 0x01010101u) << 4;
        uint h1 = ((hv.y >> hshift) & 0x01010101u) << 4;
        v0 += h0; v1 += h1;
        float t  = (float)(v0 & 0xFF)         * x0.x
                 + (float)((v0 >>  8) & 0xFF) * x0.y
                 + (float)((v0 >> 16) & 0xFF) * x0.z
                 + (float)((v0 >> 24)       ) * x0.w
                 + (float)(v1 & 0xFF)         * x1.x
                 + (float)((v1 >>  8) & 0xFF) * x1.y
                 + (float)((v1 >> 16) & 0xFF) * x1.z
                 + (float)((v1 >> 24)       ) * x1.w;
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        s += dg * t - mmg * sx;
    }
    MOE_MV_TAIL;
}

// body of k_gemv_q6_K
extern "C" __global__ void k_moe_mv_q6_K(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wbase + (ulong64)row * nb * 210;
    int is = (int)(lane >> 4);
    float s0 = 0, s1 = 0;
    int b2 = nb & ~1;
    for (int b = 0; b < b2; b += 2) {
        s0 += q6k_block_dot(rw + (ulong64)b * 210,       x + (ulong64)b * 256,
                            (int)lane, is);
        s1 += q6k_block_dot(rw + (ulong64)(b + 1) * 210, x + (ulong64)(b + 1) * 256,
                            (int)lane, is);
    }
    if (b2 < nb)
        s0 += q6k_block_dot(rw + (ulong64)b2 * 210, x + (ulong64)b2 * 256,
                            (int)lane, is);
    s = s0 + s1;
    MOE_MV_TAIL;
}

// Gated activation + routing-weight fold for every expert slot in one launch.
// grid.y = expert slot. Per element: the exact k_silu_mul / k_gelu_mul
// arithmetic, then a separate multiply by the slot's routing weight — the
// same two rounding steps the eager path produced with its actmul + scale
// launch pair, so values are bit-identical to it. dscale is the per-expert
// down-projection scale table (gemma-4), indexed via sel; ones when the
// model has none, so the multiply is exact and harmless.
// gbuf column stride gss, ubuf column stride uss (gemma reads gate and up
// out of one fused 2*nff column: gss = uss = 2*nff, ubuf = gbuf + nff).
// act: 0 = SiLU, 1 = tanh-GELU, 2 = gpt-oss swiglu_oai — same selector values
// as ACT_* in runner.h. gb/ub are per-expert gate/up bias tables ([n_expert]
// rows of nff, gpt-oss) or NULL; the slot's expert index picks the row, and
// the bias lands BEFORE the activation, matching moe_ffn_token on the CPU.
extern "C" __global__ void k_moe_actmul(float *gbuf, const float *ubuf,
                                        int nff, int gss, int uss, int act,
                                        const float *selw, const float *dscale,
                                        const int *sel, const float *gb,
                                        const float *ub) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nff) return;
    float *gp = gbuf + (ulong64)blockIdx.y * gss;
    const float *up = ubuf + (ulong64)blockIdx.y * uss;
    float xg = gp[i], xu = up[i], v;
    if (gb) xg += gb[(ulong64)sel[blockIdx.y] * nff + i];
    if (ub) xu += ub[(ulong64)sel[blockIdx.y] * nff + i];
    if (act == 2) {
        v = swiglu_oai(xg, xu);
    } else if (act == 1) {
        float t = tanhf(0.7978845608f * (xg + 0.044715f * xg * xg * xg));
        v = 0.5f * xg * (1.0f + t) * xu;
    } else {
        v = (xg / (1.0f + expf(-xg))) * xu;
    }
    float w = selw[blockIdx.y] * dscale[sel[blockIdx.y]];
    gp[i] = v * w;
}

// Sum the per-slot down-projections into the token's FFN output, slot 0
// first then ascending — the same accumulation order as the eager path's
// write-then-add sequence, so the sum is bit-identical to it.
// db: per-expert down-bias table ([n_expert] rows of n, gpt-oss) or NULL.
// The routing weight was folded into the hidden before the down matvec, so
// each slot's eout is already w*down(h); the CPU computes w*(down(h)+db),
// and w*down(h) + selw*db is the same quantity with the fold's association.
static __device__ __forceinline__ void moe_sum_body(float *out, const float *eout, int n,
                                                    int nslots, int es, const float *db,
                                                    const int *sel, const float *selw, int i) {
    float s = eout[i];
    if (db) s += selw[0] * db[(ulong64)sel[0] * n + i];
    for (int sl = 1; sl < nslots; sl++) {
        s += eout[(ulong64)sl * es + i];
        if (db) s += selw[sl] * db[(ulong64)sel[sl] * n + i];
    }
    out[i] = s;
}
extern "C" __global__ void k_moe_sum(float *out, const float *eout, int n,
                                     int nslots, int es, const float *db,
                                     const int *sel, const float *selw) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    moe_sum_body(out, eout, n, nslots, es, db, sel, selw, i);
}

// k_moe_sum for every token of a tile in one launch, grid.y = token: token
// t's slots are eout rows t * nslots .. t * nslots + nslots - 1 (es apart) and
// its routing at sel/selw + t * nslots; the sum lands in column t of out
// (stride os). Each token's arithmetic is k_moe_sum's (one body).
extern "C" __global__ void k_moe_sum_tile(float *out, const float *eout, int n,
                                          int nslots, int es, const float *db,
                                          const int *sel, const float *selw,
                                          int os) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ulong64 t = blockIdx.y;
    moe_sum_body(out + t * os, eout + t * (ulong64)nslots * es, n, nslots, es, db,
                 sel + t * nslots, selw + t * nslots, i);
}

// dst[pos[c]][i] = src[c][i]: an expert's per-column outputs placed at their
// (token, slot) rows of the tile's slot buffer, for k_moe_sum_tile. A copy.
extern "C" __global__ void k_moe_place(float *dst, const float *src,
                                       const int *pos, int n, int ss) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[(ulong64)pos[blockIdx.y] * n + i] = src[(ulong64)blockIdx.y * ss + i];
}

// ---------------------------------------- expert-grouped prefill (MoE P2)
// CUDA port of the CPU cabdad1 grouping: route the tile, then run each
// active expert ONCE over all the tokens routed to it as a batched GEMM.
// These three kernels are the glue around the existing k_gemm family:
// gather the expert's token columns, and scatter its weighted down outputs
// back into the per-token accumulator. grid.y = position in the expert's
// token list.

// dst[c][i] = src[idx[c]][i]; ss/ds = element stride between columns
extern "C" __global__ void k_moe_gather(float *dst, const float *src,
                                        const int *idx, int n, int ss,
                                        int ds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[(ulong64)blockIdx.y * ds + i] = src[(ulong64)idx[blockIdx.y] * ss + i];
}

// out[idx[c]][i] += w[c] * src[c][i]. Launched once per expert on the
// stream, so no two active launches write the same token column (a token
// appears at most once in one expert's list) — no atomics needed.
extern "C" __global__ void k_moe_scatter_add(float *out, const float *src,
                                             const int *idx, const float *w,
                                             int n, int os, int ss) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[(ulong64)idx[blockIdx.y] * os + i] +=
        w[blockIdx.y] * src[(ulong64)blockIdx.y * ss + i];
}

// R4.48.9 G2b step 1: Inkling 2 Mini's SoftcappedSwiGLU over gate_up's columns in place, 1:1 with ink2_swiglu in
// src/inkling2.c: softcap(g, gc) * sigmoid(g) * softcap(u, uc), softcap(v, c) = tanh(v / c) * c (a true division),
// sigmoid(g) = 1 / (1 + exp(-g)). Column c holds the gates at act + c*cs and the ups F further; the result replaces
// the gates. grid.y = column. CUDA's own tanhf/expf (the PTX is built without fast math), not the CPU fast route's
// vector polynomials, so the two agree to rounding, not bit for bit.
extern "C" __global__ void k_ink2_swiglu(float *act, int F, int cs, float gc, float uc) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= F) return;
    float *a = act + (ulong64)blockIdx.y * cs;
    const float g = a[j], u = a[F + j];
    const float sg = tanhf(g / gc) * gc;
    const float sig = 1.0f / (1.0f + expf(-g));
    const float su = tanhf(u / uc) * uc;
    a[j] = sg * sig * su;
}

// R4.48.9 (the gap note's D2): the expert body in five launches an application instead of five an expert. Its products
// run SEGMENTED: one launch over every gathered (expert, position) column of the call (expert-major), column j = j0 +
// blockIdx.y with its expert ex[j]: the weights at a.w_off + ex[j] * w_es bytes, its x at x + j * xcs, its y at
// y + j * ycs, and on NVFP4 the expert's factor esc[ex[j]] (or 1). Each kernel's row arithmetic is a VERBATIM COPY of
// its batch-1 k_mv_* (left untouched, so their PTX does not move); tests/test_inkling2_cuda.c holds the whole body to
// the former per-expert launches byte for byte.
#define MVSEG_PARAMS const uchar *wb, const float *x, float *y, mv_args a, const float *bias, const int *ex, \
                     ka_u64 w_es, int xcs, int ycs, int j0
#define MVSEG_HEAD \
    { const int j_ = j0 + (int)blockIdx.y; a.w_off += (ka_u64)ex[j_] * w_es; x += (ulong64)j_ * xcs; \
      y += (ulong64)j_ * ycs; }
extern "C" __global__ void k_mvseg_f32(MVSEG_PARAMS) {
    MVSEG_HEAD;
    MV_HEAD;
    const float *rw = (const float *)(wb + a.w_off) + (ulong64)row * a.n_in;
    float s = 0;
    for (int i = lane; i < a.n_in; i += 32) s += rw[i] * x[i];
    MV_TAIL;
}
extern "C" __global__ void k_mvseg_bf16(MVSEG_PARAMS) {
    MVSEG_HEAD;
    MV_HEAD;
    const unsigned short *rw =
        (const unsigned short *)(wb + a.w_off) + (ulong64)row * a.n_in;
    float s = 0;
    for (int i = lane; i < a.n_in; i += 32) s += bf16f(rw[i]) * x[i];
    MV_TAIL;
}
// (P1a's batched BF16 expert tile, k_mvsegb_bf16, was removed: measured 1.06x the per-column segmented launch on the
// expert body at T = 512; the BF16 experts run per column, the dense BF16 products stay batched)
extern "C" __global__ void k_mvseg_q8_0(MVSEG_PARAMS) {
    MVSEG_HEAD;
    MV_HEAD;
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 34;
    float s = 0;
    for (int b = lane; b < nb; b += 32) {
        const uchar *blk = rw + (ulong64)b * 34;
        float d = f16f(blk);
        const signed char *q = (const signed char *)(blk + 2);
        const float *xp = x + b * 32;
        float t = 0;
        for (int j = 0; j < 32; j++) t += (float)q[j] * xp[j];
        s += d * t;
    }
    MV_TAIL;
}
static __device__ __forceinline__ uint ink2_iq4_lut4(uint v) {
    uint m = v & 0x07070707u;
    uint s4 = __byte_perm(m | (m >> 4), 0u, 0x4420u);
    uint lo4 = __byte_perm(0xbfad9881u, 0xf6eaddcfu, s4);
    uint hi4 = __byte_perm(0x26190d01u, 0x71594535u, s4);
    uint hmask = ((v & 0x08080808u) >> 3) * 0xFFu;
    return (lo4 & ~hmask) | (hi4 & hmask);
}
static __device__ __forceinline__ uint ink2_e2m1_lut4(uint v) {
    uint m = v & 0x07070707u;
    uint s4 = __byte_perm(m | (m >> 4), 0u, 0x4420u);
    uint lo4 = __byte_perm(0x03020100u, 0x0c080604u, s4);
    uint hi4 = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, s4);
    uint hmask = ((v & 0x08080808u) >> 3) * 0xFFu;
    return (lo4 & ~hmask) | (hi4 & hmask);
}
static __device__ __forceinline__ float ink2_ue4m3f(uint b) {
    b &= 0xFFu;
    if (b == 0x7Fu) return 0.0f;
    uint em = b & 0x7Fu;
    if (em < 8u) return (float)em * (1.0f / 512.0f);
    return __uint_as_float((em + (120u << 3)) << 20);
}
static __device__ __forceinline__ void ink2_iq3xxs_lane_1(const uchar *blk, const float *xb, int lane,
                                                          const unsigned *s_grid, float *acc) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *ss = blk + 66;
    unsigned aux = iq_ld32a2(ss + 4 * ib);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    unsigned short q12 = *(const unsigned short *)(qs + 2 * l);
    unsigned g1 = s_grid[q12 & 0xFFu];
    unsigned g2 = s_grid[q12 >> 8];
    unsigned signs = iq_signs7((aux >> (7 * l)) & 127);
    const float *xp = xb + ib * 32 + l * 8;
    float t = 0.0f;
    _Pragma("unroll")
    for (int j = 0; j < 4; j++) {
        t = __fmaf_rn(iq_w4(g1, j, signs), xp[j], t);
        t = __fmaf_rn(iq_w4(g2, j, signs >> 4), xp[j + 4], t);
    }
    *acc = __fmaf_rn(db, t, *acc);
}
#define INK2_IQ3XXS_MV1_BODY(SC)                                                                       \
    __shared__ unsigned s_grid[256];                                                                   \
    for (unsigned gi = threadIdx.x; gi < 256; gi += blockDim.x) s_grid[gi] = kiq3xxs_grid[gi];         \
    __syncthreads();                                                                                   \
    unsigned row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * IQ_ROWS;                   \
    unsigned lane = threadIdx.x & 31;                                                                  \
    if (row0 >= (unsigned)a.n_out) return;                                                             \
    int nb = a.n_in / 256;                                                                             \
    float acc[IQ_ROWS] = {0};                                                                          \
    _Pragma("unroll 4")                                                                                \
    for (int b = 0; b < nb; b++) {                                                                     \
        _Pragma("unroll")                                                                              \
        for (int r = 0; r < IQ_ROWS; r++)                                                              \
            if (row0 + r < (unsigned)a.n_out)                                                          \
                ink2_iq3xxs_lane_1(wb + a.w_off + ((ulong64)(row0 + r) * nb + b) * 98, x + b * 256,    \
                                   (int)lane, s_grid, acc + r);                                        \
    }                                                                                                  \
    _Pragma("unroll")                                                                                  \
    for (int r = 0; r < IQ_ROWS; r++) {                                                                \
        float s = warp_sum(acc[r]) SC;                                                                 \
        unsigned row = row0 + r;                                                                       \
        if (lane == 0 && row < (unsigned)a.n_out) y[row] = a.has_bias ? s + bias[row] : s;             \
    }
extern "C" __global__ void k_mvseg_iq3_xxs(MVSEG_PARAMS) {
    MVSEG_HEAD;
    INK2_IQ3XXS_MV1_BODY()
}
// R4.48.39 stage 2, experts (1): k_mvseg_iq3_xxs for a SCALED stack (a per-expert .scale): each row's warp sum times
// its expert's factor esc[ex[j]], after the dot as the host route applies it and as k_mvseg_nvfp4 does.
extern "C" __global__ void k_mvseg_iq3_xxs_s(MVSEG_PARAMS, const float *esc) {
    const float sc_ = esc[ex[j0 + (int)blockIdx.y]];
    MVSEG_HEAD;
    INK2_IQ3XXS_MV1_BODY(* sc_)
}
// R4.48.39 stage 2, experts (1): IQ3_S stacks. The segmented twin of k_mv_iq3_s (the house's IQ3_S decode body,
// IQ_LANE_MV1 over iq3s_lane_n), and its scaled twin with each row's warp sum times its expert's factor, as IQ3_XXS's
extern "C" __global__ void k_mvseg_iq3_s(MVSEG_PARAMS) {
    MVSEG_HEAD;
    IQ_LANE_MV1(iq3s_lane_n, 110)
}
extern "C" __global__ void k_mvseg_iq3_s_s(MVSEG_PARAMS, const float *esc) {
    const float sc_ = esc[ex[j0 + (int)blockIdx.y]];
    MVSEG_HEAD;
    IQ_LANE_MV1_X(iq3s_lane_n, 110, * sc_)
}
// R4.48.39 stage 2, experts (2): IQ4_NL stacks. The segmented twin of k_mv_iq4_nl (the house's IQ4_NL decode body, a
// lane a 32-value block with the column staged), VERBATIM after MVSEG_HEAD; and its scaled twin, each row's warp sum
// times its expert's factor, as k_mvseg_nvfp4
#define INK2_IQ4NL_BLK_DOT(blk_ptr, xp_ptr, s_acc) do {                                                \
    const unsigned short *bs_ = (const unsigned short *)(blk_ptr);                                     \
    const float d_ = __half2float(*(const __half *)bs_);                                               \
    const float *xp_ = (xp_ptr);                                                                       \
    float t_ = 0.0f;                                                                                   \
    _Pragma("unroll")                                                                                  \
    for (int u_ = 0; u_ < 4; u_++) {                                                                   \
        const uint qw_ = (uint)bs_[1 + 2 * u_] | ((uint)bs_[2 + 2 * u_] << 16);                        \
        const uint kl_ = ink2_iq4_lut4(qw_ & 0x0F0F0F0Fu);                                             \
        const uint kh_ = ink2_iq4_lut4((qw_ >> 4) & 0x0F0F0F0Fu);                                      \
        _Pragma("unroll")                                                                              \
        for (int j_ = 0; j_ < 4; j_++) {                                                               \
            t_ = __fmaf_rn((float)(signed char)((kl_ >> (8 * j_)) & 0xFFu), xp_[4 * u_ + j_], t_);     \
            t_ = __fmaf_rn((float)(signed char)((kh_ >> (8 * j_)) & 0xFFu), xp_[16 + 4 * u_ + j_], t_);\
        }                                                                                              \
    }                                                                                                  \
    (s_acc) = __fmaf_rn(d_, t_, (s_acc));                                                              \
} while (0)
extern "C" __global__ void k_mvseg_iq4_nl(MVSEG_PARAMS) {
    MVSEG_HEAD;
    LANE_DENSE_HEAD(32)
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 18;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            INK2_IQ4NL_BLK_DOT(rw + (ulong64)b * 18, xsm + lane * (32 + 1), s);
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}
extern "C" __global__ void k_mvseg_iq4_nl_s(MVSEG_PARAMS, const float *esc) {
    const float sc_ = esc[ex[j0 + (int)blockIdx.y]];
    MVSEG_HEAD;
    LANE_DENSE_HEAD(32)
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 18;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            INK2_IQ4NL_BLK_DOT(rw + (ulong64)b * 18, xsm + lane * (32 + 1), s);
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s) * sc_;
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}
// R4.48.39 stage 2, experts (3): IQ4_XS stacks. The segmented twin of k_gemv_iq4_xs (the house's IQ4_XS decode GEMV:
// a warp a row, lane L elements 8L..8L+7 of each block), VERBATIM after MVSEG_HEAD; and its scaled twin, each row's
// warp sum times its expert's factor
extern "C" __global__ void k_mvseg_iq4_xs(MVSEG_PARAMS) {
    MVSEG_HEAD;
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 136;
    int ib = (int)(lane >> 2), qd = (int)(lane & 3);
    int boff = 16 * ib + 8 * (qd & 1);
    int hi = qd >= 2;
    float s = 0;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 136;
        uint2 hdr = *(const uint2 *)blk;
        unsigned short hd = (unsigned short)(hdr.x & 0xFFFFu);
        float d = __half2float(*(const __half *)&hd);
        int ls = (int)(((hdr.y >> (4 * ib)) & 0xFu) | (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        float dl = d * (float)(ls - 32);
        uint2 qv = *(const uint2 *)(blk + 8 + boff);
        uint v0 = hi ? (qv.x >> 4) & 0x0F0F0F0Fu : qv.x & 0x0F0F0F0Fu;
        uint v1 = hi ? (qv.y >> 4) & 0x0F0F0F0Fu : qv.y & 0x0F0F0F0Fu;
        uint k0 = iq4_lut4(v0), k1 = iq4_lut4(v1);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        float t = (float)(signed char)(k0 & 0xFFu)         * x0.x
                + (float)(signed char)((k0 >>  8) & 0xFFu) * x0.y
                + (float)(signed char)((k0 >> 16) & 0xFFu) * x0.z
                + (float)((int)k0 >> 24)                   * x0.w
                + (float)(signed char)(k1 & 0xFFu)         * x1.x
                + (float)(signed char)((k1 >>  8) & 0xFFu) * x1.y
                + (float)(signed char)((k1 >> 16) & 0xFFu) * x1.z
                + (float)((int)k1 >> 24)                   * x1.w;
        s += dl * t;
    }
    MV_TAIL;
}
extern "C" __global__ void k_mvseg_iq4_xs_s(MVSEG_PARAMS, const float *esc) {
    const float sc_ = esc[ex[j0 + (int)blockIdx.y]];
    MVSEG_HEAD;
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 136;
    int ib = (int)(lane >> 2), qd = (int)(lane & 3);
    int boff = 16 * ib + 8 * (qd & 1);
    int hi = qd >= 2;
    float s = 0;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 136;
        uint2 hdr = *(const uint2 *)blk;
        unsigned short hd = (unsigned short)(hdr.x & 0xFFFFu);
        float d = __half2float(*(const __half *)&hd);
        int ls = (int)(((hdr.y >> (4 * ib)) & 0xFu) | (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        float dl = d * (float)(ls - 32);
        uint2 qv = *(const uint2 *)(blk + 8 + boff);
        uint v0 = hi ? (qv.x >> 4) & 0x0F0F0F0Fu : qv.x & 0x0F0F0F0Fu;
        uint v1 = hi ? (qv.y >> 4) & 0x0F0F0F0Fu : qv.y & 0x0F0F0F0Fu;
        uint k0 = iq4_lut4(v0), k1 = iq4_lut4(v1);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        float t = (float)(signed char)(k0 & 0xFFu)         * x0.x
                + (float)(signed char)((k0 >>  8) & 0xFFu) * x0.y
                + (float)(signed char)((k0 >> 16) & 0xFFu) * x0.z
                + (float)((int)k0 >> 24)                   * x0.w
                + (float)(signed char)(k1 & 0xFFu)         * x1.x
                + (float)(signed char)((k1 >>  8) & 0xFFu) * x1.y
                + (float)(signed char)((k1 >> 16) & 0xFFu) * x1.z
                + (float)((int)k1 >> 24)                   * x1.w;
        s += dl * t;
    }
    s = warp_sum(s) * sc_;
    if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
}
// R4.48.39 stage 2, experts (4): Q4_K stacks. The segmented twin of k_gemv_q4_K (the house's Q4_K decode GEMV: a warp
// a row), VERBATIM after MVSEG_HEAD. No scaled twin: no file in scope has a scaled Q4_K stack, so one stays on the host
extern "C" __global__ void k_mvseg_q4_K(MVSEG_PARAMS) {
    MVSEG_HEAD;
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 144;
    int g     = (int)(lane >> 2);         // scale/min group 0..7
    int ji    = (int)(lane >> 3);         // 32-byte quant segment 0..3
    int sh    = ((((int)lane >> 2) & 1) == 0) ? 0 : 4;   // low or high nibble
    int bbase = ((int)lane & 3) * 8;      // byte offset within the segment
    float s = 0;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 144;
        float dd   = f16f(blk);
        float dmin = f16f(blk + 2);
        uchar sg, mg;
        get_scale_min_k4(g, blk + 4, &sg, &mg);
        float dg = dd * (float)sg, mmg = dmin * (float)mg;
        uint2 qv = *(const uint2 *)(blk + 16 + ji * 32 + bbase);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        uint v0 = (qv.x >> sh) & 0x0F0F0F0Fu, v1 = (qv.y >> sh) & 0x0F0F0F0Fu;
        float t  = (float)(v0 & 0xFF)         * x0.x
                 + (float)((v0 >>  8) & 0xFF) * x0.y
                 + (float)((v0 >> 16) & 0xFF) * x0.z
                 + (float)((v0 >> 24)       ) * x0.w
                 + (float)(v1 & 0xFF)         * x1.x
                 + (float)((v1 >>  8) & 0xFF) * x1.y
                 + (float)((v1 >> 16) & 0xFF) * x1.z
                 + (float)((v1 >> 24)       ) * x1.w;
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        s += dg * t - mmg * sx;
    }
    MV_TAIL;
}
// R4.48.39 stage 2, experts (5): Q5_0 stacks. The segmented twin of k_mv_q5_0 (the lane-dense batch-1 kernel: a lane
// a block, the column staged; 8 rows a 256-thread block), VERBATIM after MVSEG_HEAD. No scaled twin, as Q4_K
extern "C" __global__ void k_mvseg_q5_0(MVSEG_PARAMS) {
    MVSEG_HEAD;
    LANE_DENSE_HEAD(32)
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 22;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 22;
            float d = f16f(blk);
            uint qh = (uint)blk[2] | ((uint)blk[3] << 8) |
                      ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
            const uchar *q = blk + 6;
            const float *xp = xs_;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                int x0 = (int)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) - 16;
                int x1 = (int)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                t += x0 * xp[j] + x1 * xp[j + 16];
            }
            s += d * t;
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}
extern "C" __global__ void k_mvseg_nvfp4(MVSEG_PARAMS, const float *esc) {
    MVSEG_HEAD;
    const float scale = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    __shared__ float kv[16];
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];
    LANE_DENSE_HEAD(64)
    int nb = a.n_in / 64;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 36;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 64)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (64 + 1);
            const uchar *blk = rw + (ulong64)b * 36;
            for (int sub = 0; sub < 4; sub++) {
                float d = ue4m3f(blk[sub]);
                const uchar *q = blk + 4 + sub * 8;
                const float *xp = xs_ + sub * 16;
                float t = 0;
                for (int j = 0; j < 8; j++) {
                    t += kv[q[j] & 0xF] * xp[j];
                    t += kv[q[j] >> 4]  * xp[j + 8];
                }
                s += d * t;
            }
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s) * scale;
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}
// R4.48.33 (the k_qknorm pattern: the shipped order, read differently): k_mvseg_nvfp4 with each lane's block loaded
// as 9 words instead of 36 bytes. Every product and sum is the shipped body's, in the same sequence and the same warp
// tree, so its outputs are k_mvseg_nvfp4's bit for bit (test-inkling2-cuda (ws)); only the loads change.
extern "C" __global__ void k_mvseg_nvfp4_w(MVSEG_PARAMS, const float *esc) {
    MVSEG_HEAD;
    const float scale = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    LANE_DENSE_HEAD(64)
    int nb = a.n_in / 64;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 36;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 64)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (64 + 1);
            // the block's 36 bytes as 9 words (4-aligned: a row is nb * 36 bytes, an expert n_out rows of them)
            const unsigned *bw = (const unsigned *)(rw + (ulong64)b * 36);
            unsigned wq[9];
#pragma unroll
            for (int k = 0; k < 9; k++) wq[k] = bw[k];
#pragma unroll
            for (int sub = 0; sub < 4; sub++) {
                float d = ink2_ue4m3f(wq[0] >> (8 * sub));
                const unsigned q0 = wq[1 + 2 * sub], q1 = wq[2 + 2 * sub];
                const uint kl0 = ink2_e2m1_lut4(q0 & 0x0F0F0F0Fu), kh0 = ink2_e2m1_lut4((q0 >> 4) & 0x0F0F0F0Fu);
                const uint kl1 = ink2_e2m1_lut4(q1 & 0x0F0F0F0Fu), kh1 = ink2_e2m1_lut4((q1 >> 4) & 0x0F0F0F0Fu);
                const float *xp = xs_ + sub * 16;
                float t = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    t = __fmaf_rn((float)(signed char)((kl0 >> (8 * j)) & 0xFFu) * 0.5f, xp[j], t);
                    t = __fmaf_rn((float)(signed char)((kh0 >> (8 * j)) & 0xFFu) * 0.5f, xp[j + 8], t);
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    t = __fmaf_rn((float)(signed char)((kl1 >> (8 * j)) & 0xFFu) * 0.5f, xp[4 + j], t);
                    t = __fmaf_rn((float)(signed char)((kh1 >> (8 * j)) & 0xFFu) * 0.5f, xp[12 + j], t);
                }
                s = __fmaf_rn(d, t, s);
            }
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s) * scale;
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}
// R4.48.9 D1d.3a, the expert body's BOUNDED launches (the resident step's: no count read back to the host). Each
// kernel below is its sized twin above, VERBATIM after its first lines, which read the launch's live range from device
// memory and exit past it: a launch is sized by the bound (NC = T x K columns, the tile bound), the router's tables
// kernel writes the live counts (nall, ntile, nbig) to device memory, and a block past them returns before any
// read or write (whole blocks, before any __syncthreads). jsd: the first column (the tiled columns' count nbig, or NULL
// for 0), jed: one past the last (nall). The sized kernels are left untouched, so their PTX does not move.
extern "C" __global__ void k_mvseg_bf16_n(MVSEG_PARAMS, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    MVSEG_HEAD;
    MV_HEAD;
    const unsigned short *rw =
        (const unsigned short *)(wb + a.w_off) + (ulong64)row * a.n_in;
    float s = 0;
    for (int i = lane; i < a.n_in; i += 32) s += bf16f(rw[i]) * x[i];
    MV_TAIL;
}
extern "C" __global__ void k_mvseg_nvfp4_n(MVSEG_PARAMS, const float *esc, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    MVSEG_HEAD;
    const float scale = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    __shared__ float kv[16];
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];
    LANE_DENSE_HEAD(64)
    int nb = a.n_in / 64;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 36;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 64)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (64 + 1);
            const uchar *blk = rw + (ulong64)b * 36;
            for (int sub = 0; sub < 4; sub++) {
                float d = ue4m3f(blk[sub]);
                const uchar *q = blk + 4 + sub * 8;
                const float *xp = xs_ + sub * 16;
                float t = 0;
                for (int j = 0; j < 8; j++) {
                    t += kv[q[j] & 0xF] * xp[j];
                    t += kv[q[j] >> 4]  * xp[j + 8];
                }
                s += d * t;
            }
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s) * scale;
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}
// k_moe_gather / k_ink2_swiglu bounded the same way: column j0 + blockIdx.y, live while below jed[0] (nall)
extern "C" __global__ void k_ink2_gather_n(float *dst, const float *src, const int *idx, int n, int ss, int ds, int j0,
                                           const int *jed) {
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[(ulong64)blockIdx.y * ds + i] = src[(ulong64)idx[blockIdx.y] * ss + i];
}
extern "C" __global__ void k_ink2_swiglu_n(float *act, int F, int cs, float gc, float uc, int j0, const int *jed) {
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= F) return;
    float *a = act + (ulong64)blockIdx.y * cs;
    const float g = a[j], u = a[F + j];
    const float sg = tanhf(g / gc) * gc;
    const float sig = 1.0f / (1.0f + expf(-g));
    const float su = tanhf(u / uc) * uc;
    a[j] = sg * sig * su;
}
// P1b: the NVFP4 product BATCHED: each decoded weight applied to the tile's 16 columns. k_mv_nvfp4 (left untouched)
// gives each lane whole 64-element blocks b = lane, lane + 32, ... (rounds of 32 blocks, x staged in shared memory a
// round at a time, rows of 65 floats) and per block its four 16-element sub-blocks in order: t = sum over j of
// kv[lo] * x[j], kv[hi] * x[j + 8] (j ascending, lo then hi), s += d * t; then the warp tree and the factor. These
// kernels keep that per-column order exactly. Per round each lane decodes its block's 64 weights once into registers,
// then the tile's columns are staged NVFP4_B_CG at a time in k_mv_nvfp4's own layout (the block's 8 rows share each
// staged copy, as there) and the lane applies its weights to each staged column. Like k_mv_bf16_b they compute all 16
// columns of a tile (x carries 16 columns of padding past its last) and store the tile's own. 8 rows a 256-thread
// block, a warp a row, as k_mv_nvfp4. (The first version read every column's x from global per row, 8 times the x
// traffic and uncoalesced: 2.3x SLOWER than per-column launches; this staging is the fix.)
#define NVFP4_B_CG 4
#define NVFP4_B_BODY(x_, xs_, cnt_, y_, ys_, scale_)                                                                \
    __shared__ float xsm[NVFP4_B_CG * 32 * 65];                                                                     \
    const unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;              \
    const bool live = row < (unsigned)a.n_out;                                                                      \
    const int nb = a.n_in / 64;                                                                                     \
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 36;                                           \
    float s[16];                                                                                                    \
    _Pragma("unroll")                                                                                               \
    for (int c = 0; c < 16; c++) s[c] = 0;                                                                          \
    for (int b0 = 0; b0 < nb; b0 += 32) {                                                                           \
        const int nblk = nb - b0 < 32 ? nb - b0 : 32;                                                               \
        const bool mine = live && (int)lane < nblk;                                                                 \
        float d[4], w[64];                                                                                          \
        if (mine) {                                                                                                 \
            const uchar *blk = rw + (ulong64)(b0 + (int)lane) * 36;                                                 \
            _Pragma("unroll")                                                                                       \
            for (int sub = 0; sub < 4; sub++) {                                                                     \
                d[sub] = ink2_ue4m3f(blk[sub]);                                                                     \
                const uchar *q = blk + 4 + sub * 8;                                                                 \
                const uint q0_ = (uint)q[0] | ((uint)q[1] << 8) | ((uint)q[2] << 16) | ((uint)q[3] << 24);          \
                const uint q1_ = (uint)q[4] | ((uint)q[5] << 8) | ((uint)q[6] << 16) | ((uint)q[7] << 24);          \
                const uint kl0_ = ink2_e2m1_lut4(q0_ & 0x0F0F0F0Fu), kh0_ = ink2_e2m1_lut4((q0_ >> 4) & 0x0F0F0F0Fu);\
                const uint kl1_ = ink2_e2m1_lut4(q1_ & 0x0F0F0F0Fu), kh1_ = ink2_e2m1_lut4((q1_ >> 4) & 0x0F0F0F0Fu);\
                _Pragma("unroll")                                                                                   \
                for (int j = 0; j < 4; j++) {                                                                       \
                    w[sub * 16 + j]      = (float)(signed char)((kl0_ >> (8 * j)) & 0xFFu) * 0.5f;                  \
                    w[sub * 16 + 8 + j]  = (float)(signed char)((kh0_ >> (8 * j)) & 0xFFu) * 0.5f;                  \
                    w[sub * 16 + 4 + j]  = (float)(signed char)((kl1_ >> (8 * j)) & 0xFFu) * 0.5f;                  \
                    w[sub * 16 + 12 + j] = (float)(signed char)((kh1_ >> (8 * j)) & 0xFFu) * 0.5f;                  \
                }                                                                                                   \
            }                                                                                                       \
        }                                                                                                           \
        _Pragma("unroll")                                                                                           \
        for (int cg = 0; cg < 16; cg += NVFP4_B_CG) {                                                               \
            __syncthreads();                                                                                        \
            for (int i_ = threadIdx.x; i_ < NVFP4_B_CG * nblk * 64; i_ += blockDim.x) {                             \
                const int c_ = i_ / (nblk * 64), r_ = i_ % (nblk * 64);                                             \
                xsm[c_ * 32 * 65 + (r_ / 64) * 65 + (r_ % 64)] = (x_)[(ulong64)(cg + c_) * (xs_) + (ulong64)b0 * 64 + r_];\
            }                                                                                                       \
            __syncthreads();                                                                                        \
            if (mine) {                                                                                             \
                _Pragma("unroll")                                                                                   \
                for (int c = 0; c < NVFP4_B_CG; c++) {                                                              \
                    const float *xs_l = xsm + c * 32 * 65 + lane * 65;                                              \
                    _Pragma("unroll")                                                                               \
                    for (int sub = 0; sub < 4; sub++) {                                                             \
                        const float *xp = xs_l + sub * 16;                                                          \
                        float t = 0;                                                                                \
                        _Pragma("unroll")                                                                           \
                        for (int j = 0; j < 8; j++) {                                                               \
                            t += w[sub * 16 + j] * xp[j];                                                           \
                            t += w[sub * 16 + 8 + j] * xp[j + 8];                                                   \
                        }                                                                                           \
                        s[cg + c] += d[sub] * t;                                                                    \
                    }                                                                                               \
                }                                                                                                   \
            }                                                                                                       \
        }                                                                                                           \
    }                                                                                                               \
    if (live) {                                                                                                     \
        _Pragma("unroll")                                                                                           \
        for (int c = 0; c < 16; c++) {                                                                              \
            const float v = warp_sum(s[c]) * (scale_);                                                              \
            if (lane == 0 && c < (cnt_)) (y_)[(ulong64)c * (ys_) + row] = a.has_bias ? v + bias[row] : v;           \
        }                                                                                                           \
    }
// a dense product: tile blockIdx.y = columns 16 y .. (a.batch in all; a.xs / a.ys the column strides)
extern "C" __global__ void k_ink2_mv_nvfp4_b(MV_PARAMS, float scale) {
    const int c0 = (int)blockIdx.y * 16, cnt = a.batch - c0 < 16 ? a.batch - c0 : 16;
    const float *xt = x + (ulong64)c0 * a.xs;
    float *yt = y + (ulong64)c0 * a.ys;
    NVFP4_B_BODY(xt, a.xs, cnt, yt, a.ys, scale)
}
// the expert body's segmented twin: tile k = k0 + blockIdx.y of tiles[3 k..] = {first column, count, expert}
extern "C" __global__ void k_mvsegb_nvfp4(const uchar *wb, const float *x, float *y, mv_args a, const float *bias,
                                          const int *tiles, ka_u64 w_es, int xcs, int ycs, int k0, const float *esc) {
    const int *tl = tiles + 3 * (k0 + (int)blockIdx.y);
    a.w_off += (ka_u64)tl[2] * w_es;
    const float *xt = x + (ulong64)tl[0] * xcs;
    float *yt = y + (ulong64)tl[0] * ycs;
    const int cnt = tl[1];
    const float scale = esc ? esc[tl[2]] : 1.0f;
    NVFP4_B_BODY(xt, xcs, cnt, yt, ycs, scale)
}
// R4.48.47 stage B (X1): the NVFP4 expert tile re-blocked, its rows the decode body's (k_mvseg_nvfp4) bit for bit.
#include "nvfp4_segt.h"
#define NVT_ROWS 64
#define NVT_COLS 16
extern "C" __global__ void __launch_bounds__(128) k_mvsegt_nvfp4(const uchar *wb, const float *x, float *y, mv_args a,
                                                                 const float *bias, const int *tiles, ka_u64 w_es,
                                                                 int xcs, int ycs, int k0, const float *esc) {
    __shared__ __align__(16) float xs[NVT_COLS][64];
    __shared__ uint ws[NVT_ROWS][9];
    const int *tl = tiles + 3 * (k0 + (int)blockIdx.y);
    const int c0 = tl[0], cnt = tl[1], ex = tl[2];
    const float scale = esc ? esc[ex] : 1.0f;
    const uchar *we = wb + a.w_off + (ka_u64)ex * w_es;
    const int nb = a.n_in / 64, tid = (int)threadIdx.x, warp = tid >> 5;
    const int row0 = (int)blockIdx.x * NVT_ROWS, rl = (warp & 1) * 32 + (tid & 31), row = row0 + rl;
    const int cb = (warp >> 1) * 8, nc = cnt - cb <= 0 ? 0 : (cnt - cb < 8 ? cnt - cb : 8);   // warp-uniform
    const bool live = row < a.n_out && nc > 0;
    const int wr_grp = tid >> 3, wr_m = tid & 7;
    nvt_tree tr[8];
    _Pragma("unroll")
    for (int c = 0; c < 8; c++) tr[c].n0 = tr[c].n1 = tr[c].n2 = tr[c].n3 = tr[c].n4 = tr[c].root = 0.0f;
    for (int j = 0; j < 32; j++) {
        const int l = nvt_leaf(j);
        float s[8];
        _Pragma("unroll")
        for (int c = 0; c < 8; c++) s[c] = 0.0f;
        for (int b = l; b < nb; b += 32) {
            __syncthreads();
            _Pragma("unroll")
            for (int u = 0; u < 2; u++) {
                const int i = tid + 128 * u;
                const int c = i >> 4, q = i & 15;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (c < cnt) v = *(const float4 *)(x + (ulong64)(c0 + c) * xcs + (ulong64)b * 64 + 4 * q);
                *(float4 *)&xs[c][4 * q] = v;
            }
            _Pragma("unroll")
            for (int g = 0; g < 4; g++) {
                const int r = g * 16 + wr_grp;
                ws[r][wr_m] = row0 + r < a.n_out
                    ? *(const uint *)(we + ((ulong64)(row0 + r) * nb + b) * 36 + 4 * wr_m) : 0u;
            }
            if (tid < NVT_ROWS) {
                ws[tid][8] = row0 + tid < a.n_out
                    ? *(const uint *)(we + ((ulong64)(row0 + tid) * nb + b) * 36 + 32) : 0u;
            }
            __syncthreads();
            if (live) {
                const uint *wr = ws[rl];
                const uint sc4 = wr[0];
                _Pragma("unroll")
                for (int sub = 0; sub < 4; sub++) {
                    const float d = ink2_ue4m3f(sc4 >> (8 * sub));
                    const uint q0 = wr[1 + 2 * sub], q1 = wr[2 + 2 * sub];
                    const uint kl0 = ink2_e2m1_lut4(q0 & 0x0F0F0F0Fu), kh0 = ink2_e2m1_lut4((q0 >> 4) & 0x0F0F0F0Fu);
                    const uint kl1 = ink2_e2m1_lut4(q1 & 0x0F0F0F0Fu), kh1 = ink2_e2m1_lut4((q1 >> 4) & 0x0F0F0F0Fu);
                    float w[16];
                    _Pragma("unroll")
                    for (int k2 = 0; k2 < 4; k2++) {
                        w[k2]      = (float)(signed char)((kl0 >> (8 * k2)) & 0xFFu) * 0.5f;
                        w[8 + k2]  = (float)(signed char)((kh0 >> (8 * k2)) & 0xFFu) * 0.5f;
                        w[4 + k2]  = (float)(signed char)((kl1 >> (8 * k2)) & 0xFFu) * 0.5f;
                        w[12 + k2] = (float)(signed char)((kh1 >> (8 * k2)) & 0xFFu) * 0.5f;
                    }
                    _Pragma("unroll")
                    for (int c = 0; c < 8; c++) {
                        if (c < nc) {
                            const float4 *xp = (const float4 *)&xs[cb + c][16 * sub];
                            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                            const float xv[16] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                                   x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w };
                            s[c] = nvt_sub(s[c], d, w, xv);
                        }
                    }
                }
            }
        }
        _Pragma("unroll")
        for (int c = 0; c < 8; c++) nvt_fold(&tr[c], j, s[c]);
    }
    if (row < a.n_out) {
        _Pragma("unroll")
        for (int c = 0; c < 8; c++)
            if (c < nc) {
                const float v = __fmul_rn(tr[c].root, scale);
                y[(ulong64)(c0 + cb + c) * ycs + row] = a.has_bias ? __fadd_rn(v, bias[row]) : v;
            }
    }
}
// R4.48.47.4: the IQ4_NL expert tile, its rows the decode body's (k_mvseg_iq4_nl) bit for bit.
extern "C" __global__ void __launch_bounds__(128) k_mvsegt_iq4_nl(const uchar *wb, const float *x, float *y, mv_args a,
                                                                  const float *bias, const int *tiles, ka_u64 w_es,
                                                                  int xcs, int ycs, int k0, const float *esc) {
    __shared__ __align__(16) float xs[NVT_COLS][32];
    __shared__ __align__(4) unsigned short ws[NVT_ROWS][10];
    (void)esc;
    const int *tl = tiles + 3 * (k0 + (int)blockIdx.y);
    const int c0 = tl[0], cnt = tl[1], ex = tl[2];
    const uchar *we = wb + a.w_off + (ka_u64)ex * w_es;
    const int nb = a.n_in / 32, tid = (int)threadIdx.x, warp = tid >> 5;
    const int row0 = (int)blockIdx.x * NVT_ROWS, rl = (warp & 1) * 32 + (tid & 31), row = row0 + rl;
    const int cb = (warp >> 1) * 8, nc = cnt - cb <= 0 ? 0 : (cnt - cb < 8 ? cnt - cb : 8);   // warp-uniform
    const bool live = row < a.n_out && nc > 0;
    const int wr_grp = tid >> 3, wr_m = tid & 7;
    nvt_tree tr[8];
    _Pragma("unroll")
    for (int c = 0; c < 8; c++) tr[c].n0 = tr[c].n1 = tr[c].n2 = tr[c].n3 = tr[c].n4 = tr[c].root = 0.0f;
    for (int j = 0; j < 32; j++) {
        const int l = nvt_leaf(j);
        float s[8];
        _Pragma("unroll")
        for (int c = 0; c < 8; c++) s[c] = 0.0f;
        for (int b = l; b < nb; b += 32) {
            __syncthreads();
            {   // the block's x: 16 columns of 32 values, one float4 a thread
                const int c = tid >> 3, q = tid & 7;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (c < cnt) v = *(const float4 *)(x + (ulong64)(c0 + c) * xcs + (ulong64)b * 32 + 4 * q);
                *(float4 *)&xs[c][4 * q] = v;
            }
            if (tid < NVT_ROWS) {
                ws[tid][1] = row0 + tid < a.n_out
                    ? *(const unsigned short *)(we + ((ulong64)(row0 + tid) * nb + b) * 18) : (unsigned short)0;
            }
            _Pragma("unroll")
            for (int g = 0; g < 4; g++) {
                const int r = g * 16 + wr_grp;
                ws[r][2 + wr_m] = row0 + r < a.n_out
                    ? *(const unsigned short *)(we + ((ulong64)(row0 + r) * nb + b) * 18 + 2 + 2 * wr_m)
                    : (unsigned short)0;
            }
            __syncthreads();
            if (live) {
                const float d = __half2float(*(const __half *)&ws[rl][1]);
                const uint *wq = (const uint *)&ws[rl][2];
                float w[32];
                _Pragma("unroll")
                for (int u = 0; u < 4; u++) {
                    const uint qv = wq[u];
                    const uint kl = ink2_iq4_lut4(qv & 0x0F0F0F0Fu);
                    const uint kh = ink2_iq4_lut4((qv >> 4) & 0x0F0F0F0Fu);
                    _Pragma("unroll")
                    for (int k2 = 0; k2 < 4; k2++) {
                        w[4 * u + k2]      = (float)(signed char)((kl >> (8 * k2)) & 0xFFu);
                        w[16 + 4 * u + k2] = (float)(signed char)((kh >> (8 * k2)) & 0xFFu);
                    }
                }
                _Pragma("unroll")
                for (int c = 0; c < 8; c++) {
                    if (c < nc) {
                        const float *xp = xs[cb + c];
                        float t = 0.0f;
                        _Pragma("unroll")
                        for (int k2 = 0; k2 < 16; k2++) {
                            t = __fmaf_rn(w[k2], xp[k2], t);
                            t = __fmaf_rn(w[16 + k2], xp[16 + k2], t);
                        }
                        s[c] = __fmaf_rn(d, t, s[c]);
                    }
                }
            }
        }
        _Pragma("unroll")
        for (int c = 0; c < 8; c++) nvt_fold(&tr[c], j, s[c]);
    }
    if (row < a.n_out) {
        _Pragma("unroll")
        for (int c = 0; c < 8; c++)
            if (c < nc) y[(ulong64)(c0 + cb + c) * ycs + row] = a.has_bias ? __fadd_rn(tr[c].root, bias[row]) : tr[c].root;
    }
}
// R4.48.47 stage C (X2): the IQ3_XXS expert tile, its rows the decode body's (k_mvseg_iq3_xxs) bit for bit.
#define NVT_IQ_NC 16
#define NVT_IQ_CH 2
static __device__ __forceinline__ void ink2_iq3xxs_lane_live(const uchar *blk, const float *xb, ulong64 xs, int lane,
                                                             int nc, int nl, const unsigned *s_grid, float *acc) {
    int ib = lane >> 2, l = lane & 3;
    float d = f16f(blk);
    const uchar *qs = blk + 2 + ib * 8, *ss = blk + 66;
    unsigned aux = iq_ld32a2(ss + 4 * ib);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    unsigned short q12 = *(const unsigned short *)(qs + 2 * l);
    unsigned g1 = s_grid[q12 & 0xFFu];
    unsigned g2 = s_grid[q12 >> 8];
    unsigned signs = iq_signs7((aux >> (7 * l)) & 127);
    const float *xp0 = xb + ib * 32 + l * 8;
    float w1[4], w2[4];
    _Pragma("unroll")
    for (int j = 0; j < 4; j++) { w1[j] = iq_w4(g1, j, signs); w2[j] = iq_w4(g2, j, signs >> 4); }
    _Pragma("unroll")
    for (int c = 0; c < nc; c++) {
        if (c < nl) {
            const float *xp = xp0 + (ulong64)c * xs;
            const float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
            float t = 0.0f;
            t = __fmaf_rn(w1[0], x0.x, t); t = __fmaf_rn(w2[0], x1.x, t);
            t = __fmaf_rn(w1[1], x0.y, t); t = __fmaf_rn(w2[1], x1.y, t);
            t = __fmaf_rn(w1[2], x0.z, t); t = __fmaf_rn(w2[2], x1.z, t);
            t = __fmaf_rn(w1[3], x0.w, t); t = __fmaf_rn(w2[3], x1.w, t);
            acc[c] = __fmaf_rn(db, t, acc[c]);
        }
    }
}
extern "C" __global__ void __launch_bounds__(512) k_mvsegt_iq3_xxs(const uchar *wb, const float *x, float *y, mv_args a,
                                                                  const float *bias, const int *tiles, ka_u64 w_es,
                                                                  int xcs, int ycs, int k0, int *work) {
    const int *tl = tiles + 3 * (k0 + (int)blockIdx.y);
    a.w_off += (ka_u64)tl[2] * w_es;
    x += (ulong64)tl[0] * xcs;
    y += (ulong64)tl[0] * ycs;
    const int nl = tl[1] < NVT_IQ_NC ? tl[1] : NVT_IQ_NC;   // the tile's live columns
    if (work && blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(work, nl);
    __shared__ __align__(16) float xsm[NVT_IQ_NC * NVT_IQ_CH * 256];
    __shared__ unsigned s_grid[256];
    if (threadIdx.x < 256) s_grid[threadIdx.x] = kiq3xxs_grid[threadIdx.x];
    const unsigned row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * IQ_TWR, lane = threadIdx.x & 31;
    const int nb = a.n_in / 256;
    (void)iq3xxs_lane_live;
    const bool vec4_ok = ((ulong64)x & 15u) == 0u && (xcs & 3) == 0;
    float acc[IQ_TWR][NVT_IQ_NC];
    _Pragma("unroll")
    for (int r = 0; r < IQ_TWR; r++) _Pragma("unroll") for (int c = 0; c < NVT_IQ_NC; c++) acc[r][c] = 0.0f;
    for (int cs = 0; cs < nb; cs += NVT_IQ_CH) {
        const int cb = nb - cs < NVT_IQ_CH ? nb - cs : NVT_IQ_CH, ce = cb * 256;
        if (vec4_ok) {
            const int qpe = ce >> 2, tot_q = nl * qpe;
            for (int qi = (int)threadIdx.x; qi < tot_q; qi += (int)blockDim.x) {
                const int t = cb == 2 ? (qi >> 7) : (qi >> 6);
                const int q = cb == 2 ? (qi & 127) : (qi & 63);
                *(float4 *)(xsm + t * NVT_IQ_CH * 256 + 4 * q) =
                    *(const float4 *)(x + (ulong64)t * xcs + (ulong64)cs * 256 + 4 * q);
            }
        } else {
            for (int t = 0; t < nl; t++) {
                const float *xg = x + (ulong64)t * xcs + (ulong64)cs * 256;
                for (int e = threadIdx.x; e < ce; e += blockDim.x) xsm[t * NVT_IQ_CH * 256 + e] = xg[e];
            }
        }
        __syncthreads();
        for (int bi = 0; bi < cb; bi++) {
            _Pragma("unroll")
            for (int r = 0; r < IQ_TWR; r++)
                if (row0 + r < (unsigned)a.n_out)
                    ink2_iq3xxs_lane_live(wb + a.w_off + ((ulong64)(row0 + r) * nb + cs + bi) * 98, xsm + bi * 256,
                                          (ulong64)NVT_IQ_CH * 256, lane, NVT_IQ_NC, nl, s_grid, acc[r]);
        }
        __syncthreads();
    }
    _Pragma("unroll")
    for (int r = 0; r < IQ_TWR; r++) {
        const unsigned row = row0 + r;
        if (row < (unsigned)a.n_out) {
            _Pragma("unroll")
            for (int t = 0; t < NVT_IQ_NC; t++)
                if (t < nl) {
                    const float s_ = warp_sum(acc[r][t]);
                    if (lane == 0) y[(ulong64)t * ycs + row] = a.has_bias ? s_ + bias[row] : s_;
                }
        }
    }
}
// D1d.3a: the same, BOUNDED: launched over the tile bound, tile k0 + blockIdx.y live while below knd[0] (ntile)
extern "C" __global__ void k_mvsegb_nvfp4_n(const uchar *wb, const float *x, float *y, mv_args a, const float *bias,
                                            const int *tiles, ka_u64 w_es, int xcs, int ycs, int k0, const float *esc,
                                            const int *knd) {
    if (k0 + (int)blockIdx.y >= knd[0]) return;
    const int *tl = tiles + 3 * (k0 + (int)blockIdx.y);
    a.w_off += (ka_u64)tl[2] * w_es;
    const float *xt = x + (ulong64)tl[0] * xcs;
    float *yt = y + (ulong64)tl[0] * ycs;
    const int cnt = tl[1];
    const float scale = esc ? esc[tl[2]] : 1.0f;
    NVFP4_B_BODY(xt, xcs, cnt, yt, ycs, scale)
}

// The weighted sum per position, one thread a (position t = blockIdx.y, element i): out[t][i] = the sum over the
// position's columns pl[po[t]..po[t+1]) in ascending expert order of w[j] * src[j][i], accumulated as the former
// per-expert k_moe_scatter_add launches did (a zeroed accumulator, then += w * src, expert after expert), so the same
// bits; no two threads write one element, so no ordering between launches is needed.
extern "C" __global__ void k_moe_scatter_pos(float *out, const float *src, const int *po, const int *pl,
                                             const float *w, int n, int os, int ss) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float *o = out + (ulong64)blockIdx.y * os + i;
    for (int k = po[blockIdx.y]; k < po[blockIdx.y + 1]; k++) {
        const int j = pl[k];
        *o += w[j] * src[(ulong64)j * ss + i];
    }
}

// R4.48.9 G2b step 2a: Inkling 2 Mini's attention core over the application's device K/V ring, one warp per (query i
// = blockIdx.x, head h = blockIdx.y), as ink2_attn_core computes it: logits (q . k) * scale + the relative bias of
// distance d (< ext; 0 beyond), over the keys the mask admits (0 <= d, and d < window on a sliding layer), the sink as
// one more logit with a zero value; softmax; att = sum_j p_j v_j. Head h reads K/V head h / (nh / nkv). Key position
// j lives in ring row j % R. The ORDER, fixed: pass 1 the max (exact, starting from the sink); pass 2 the keys in
// chunks of 32 ascending, a lane each: e = exp(logit - max), the chunk's sum by the warp's fixed tree, the chunks'
// sums added in ascending order, and sum_j e_j v_j with the lanes over the head's dimensions (lane + 32 k), keys
// ascending; then one division by (sum + exp(sink - max)). A query reads only its own keys, so its result does not
// depend on the chunk's other queries. CUDA's expf (no fast math): equal to the CPU's to rounding, not bit for bit.
typedef struct {
    int nh, nkv, hd, C, Q, R, window, global, ext;
    float scale;
    int head_rows;
} ink2_attn_args;
static_assert(sizeof(ink2_attn_args) == 44, "ink2_attn_args ABI");

__device__ __forceinline__ const float *ink2_ring_f32(const float *base, const float *tail, int head_rows, int row, int C) {
    return (head_rows > 0 && row >= head_rows)
         ? tail + (ulong64)(row - head_rows) * C
         : base + (ulong64)row * C;
}

#define INK2_Q8_RB(C) ((ulong64)((C) / 32) * 34)
__device__ __forceinline__ const unsigned char *ink2_ring_q8(const unsigned char *base, const unsigned char *tail, int head_rows, int row, int C) {
    const ulong64 rb = INK2_Q8_RB(C);
    return (head_rows > 0 && row >= head_rows)
         ? tail + (ulong64)(row - head_rows) * rb
         : base + (ulong64)row * rb;
}
// TEST-ONLY since the decode fix: this kernel is the REFERENCE the production pair below (k_ink2_attn_logits, then
// k_ink2_attn) must equal byte for byte (tests/test_inkling2_cuda.c (n)); it ships in the same PTX module, unused by
// the route. At T = 1 its grid is nh warps, each lane a key's whole dot product twice: 0.554 ms an application on the
// slice (results of the decode diagnosis), which the pair replaces.
extern "C" __global__ void k_ink2_attn_ref(const float *q, const float *kr, const float *kt, const float *vr, const float *vt,
                                           const float *rl, const float *sk, const int *pos, float *att, ink2_attn_args a) {
    const int i = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int kh = h / (a.nh / a.nkv), pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    __shared__ float qs[256];
    __shared__ float es[32];
    const float *qi = q + (ulong64)i * a.Q + (ulong64)h * a.hd;
    for (int e = lane; e < a.hd; e += 32) qs[e] = qi[e];
    __syncwarp();
    const float *bias = rl + ((ulong64)i * a.nh + h) * a.ext;
    const float sink = sk[(ulong64)i * a.nh + h];
    // pass 1: the max over the admitted keys and the sink
    float mx = sink;
    for (int j0 = lo; j0 <= pi; j0 += 32) {
        const int j = j0 + lane;
        if (j <= pi) {
            const float *kj = ink2_ring_f32(kr, kt, a.head_rows, j % a.R, a.C) + (ulong64)kh * a.hd;
            float s = 0.0f;
            for (int e = 0; e < a.hd; e++) s = fmaf(qs[e], kj[e], s);
            const int d = pi - j;
            const float l = s * a.scale + (d < a.ext ? bias[d] : 0.0f);
            mx = fmaxf(mx, l);
        }
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    // pass 2: the exponentials, their sum and the weighted values
    float acc[8];
    for (int k = 0; k < 8; k++) acc[k] = 0.0f;
    float sum = 0.0f;
    for (int j0 = lo; j0 <= pi; j0 += 32) {
        const int j = j0 + lane;
        float ev = 0.0f;
        if (j <= pi) {
            const float *kj = ink2_ring_f32(kr, kt, a.head_rows, j % a.R, a.C) + (ulong64)kh * a.hd;
            float s = 0.0f;
            for (int e = 0; e < a.hd; e++) s = fmaf(qs[e], kj[e], s);
            const int d = pi - j;
            ev = expf(s * a.scale + (d < a.ext ? bias[d] : 0.0f) - mx);
        }
        es[lane] = ev;
        float cs = ev;
        for (int o = 16; o > 0; o >>= 1) cs += __shfl_down_sync(0xffffffffu, cs, o);
        sum += __shfl_sync(0xffffffffu, cs, 0);
        __syncwarp();
        const int nj = pi - j0 + 1 < 32 ? pi - j0 + 1 : 32;
        for (int jj = 0; jj < nj; jj++) {
            const float p = es[jj];
            const float *vj = ink2_ring_f32(vr, vt, a.head_rows, (j0 + jj) % a.R, a.C) + (ulong64)kh * a.hd;
            for (int k = 0, e = lane; e < a.hd; k++, e += 32) acc[k] = fmaf(p, vj[e], acc[k]);
        }
        __syncwarp();
    }
    const float total = sum + expf(sink - mx);
    float *ai = att + (ulong64)i * a.Q + (ulong64)h * a.hd;
    for (int k = 0, e = lane; e < a.hd; k++, e += 32) ai[e] = acc[k] / total;
}

// The production core, in two kernels that give k_ink2_attn_ref's bits (the decode fix: at T = 1 the reference runs
// nh warps). First every admitted key's logit ONCE, one thread a (key, head, query): the reference's own expression
// (its serial fmaf dot over e ascending, times the scale, plus the bias of distance d < ext), into lg[i][h][j - lo]
// (nks columns a row: the most keys a query of the call admits). Grid ((nks + 127) / 128, nh, queries), block 128.
extern "C" __global__ void k_ink2_attn_logits(const float *q, const float *kr, const float *kt, const float *rl,
                                              const int *pos, float *lg, int nks, ink2_attn_args a) {
    const int i = blockIdx.z, h = blockIdx.y, jr = blockIdx.x * blockDim.x + threadIdx.x;
    const int kh = h / (a.nh / a.nkv), pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    const int j = lo + jr;
    if (jr >= nks || j > pi) return;
    const float *qi = q + (ulong64)i * a.Q + (ulong64)h * a.hd;
    const float *kj = ink2_ring_f32(kr, kt, a.head_rows, j % a.R, a.C) + (ulong64)kh * a.hd;
    float s = 0.0f;
    for (int e = 0; e < a.hd; e++) s = fmaf(qi[e], kj[e], s);
    const int d = pi - j;
    const float *bias = rl + ((ulong64)i * a.nh + h) * a.ext;
    lg[((ulong64)i * a.nh + h) * nks + jr] = s * a.scale + (d < a.ext ? bias[d] : 0.0f);
}
// Then the core per (query i = blockIdx.x, head h = blockIdx.y) over the stored logits, hd threads (rounded up to a
// warp; hd <= 256): the max over the keys and the sink (exact in any order); e = expf(logit - max) per key, in place;
// warp 0 sums the keys in chunks of 32 by the reference's tree (__shfl_down from 16) and adds the chunks' sums in
// ascending order; each thread one dimension's fmaf chain over the keys ascending (the reference's lane held the
// dimensions lane + 32 k, each its own chain: spreading them changes no bit); one division by (sum + exp(sink - max)).
extern "C" __global__ void k_ink2_attn(const float *vr, const float *vt, const float *sk, const int *pos, float *lg,
                                       float *att, int nks, ink2_attn_args a) {
    const int i = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, nt = blockDim.x;
    const int kh = h / (a.nh / a.nkv), pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    const int nk = pi - lo + 1;
    float *li = lg + ((ulong64)i * a.nh + h) * nks;
    const float sink = sk[(ulong64)i * a.nh + h];
    __shared__ float red[8];
    __shared__ float s_mx, s_sum;
    float mx = sink;
    for (int r = tid; r < nk; r += nt) mx = fmaxf(mx, li[r]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = red[0];
        for (int w = 1; w < nt / 32; w++) m = fmaxf(m, red[w]);
        s_mx = m;
    }
    __syncthreads();
    mx = s_mx;
    for (int r = tid; r < nk; r += nt) li[r] = expf(li[r] - mx);
    __syncthreads();
    if (tid < 32) {
        float sum = 0.0f;
        for (int r0 = 0; r0 < nk; r0 += 32) {
            float cs = r0 + tid < nk ? li[r0 + tid] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) cs += __shfl_down_sync(0xffffffffu, cs, o);
            sum += __shfl_sync(0xffffffffu, cs, 0);
        }
        if (tid == 0) s_sum = sum;
    }
    float acc = 0.0f;
    if (tid < a.hd)
        for (int r = 0; r < nk; r++) {
            const float *vj = ink2_ring_f32(vr, vt, a.head_rows, (lo + r) % a.R, a.C) + (ulong64)kh * a.hd;
            acc = fmaf(li[r], vj[tid], acc);
        }
    __syncthreads();
    const float total = s_sum + expf(sink - mx);
    if (tid < a.hd) att[(ulong64)i * a.Q + (ulong64)h * a.hd + tid] = acc / total;
}

// R4.48.8.5: Inkling 2 Mini's q8 rings. A ring row is the house's q8_0 row (C/32 blocks of an fp16 scale and 32 int8
// values, 34 bytes, only 2-byte aligned: q8_blk above), value e read as (float)q * d, exact in float32. The three cores
// below are k_ink2_attn_ref and the production pair with only their K and V loads changed, so over a q8 ring each
// gives what it gives over a float32 ring holding those values, and the float32 kernels' source and PTX stay as
// they were. k_ink2_kv_store_q8 writes T rows of a chunk's float32 K or V into a q8 ring with kv_store_row's q8
// arithmetic, the host's q8_quant_row byte for byte (tests/test_inkling2_cuda.c).
__device__ __forceinline__ float ink2_kvq8_at(const unsigned char *row, int e) {
    const q8_blk *b = (const q8_blk *)row + (e >> 5);
    return (float)b->qs[e & 31] * __half2float(b->d);
}
extern "C" __global__ void k_ink2_attn_ref_q8(const float *q, const unsigned char *kr, const unsigned char *kt,
                                              const unsigned char *vr, const unsigned char *vt, const float *rl,
                                              const float *sk, const int *pos, float *att, ink2_attn_args a) {
    const int i = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int kh = h / (a.nh / a.nkv), pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    __shared__ float qs[256];
    __shared__ float es[32];
    const float *qi = q + (ulong64)i * a.Q + (ulong64)h * a.hd;
    for (int e = lane; e < a.hd; e += 32) qs[e] = qi[e];
    __syncwarp();
    const float *bias = rl + ((ulong64)i * a.nh + h) * a.ext;
    const float sink = sk[(ulong64)i * a.nh + h];
    // pass 1: the max over the admitted keys and the sink
    float mx = sink;
    for (int j0 = lo; j0 <= pi; j0 += 32) {
        const int j = j0 + lane;
        if (j <= pi) {
            const unsigned char *kj = ink2_ring_q8(kr, kt, a.head_rows, j % a.R, a.C);
            float s = 0.0f;
            for (int e = 0; e < a.hd; e++) s = fmaf(qs[e], ink2_kvq8_at(kj, kh * a.hd + e), s);
            const int d = pi - j;
            const float l = s * a.scale + (d < a.ext ? bias[d] : 0.0f);
            mx = fmaxf(mx, l);
        }
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    // pass 2: the exponentials, their sum and the weighted values
    float acc[8];
    for (int k = 0; k < 8; k++) acc[k] = 0.0f;
    float sum = 0.0f;
    for (int j0 = lo; j0 <= pi; j0 += 32) {
        const int j = j0 + lane;
        float ev = 0.0f;
        if (j <= pi) {
            const unsigned char *kj = ink2_ring_q8(kr, kt, a.head_rows, j % a.R, a.C);
            float s = 0.0f;
            for (int e = 0; e < a.hd; e++) s = fmaf(qs[e], ink2_kvq8_at(kj, kh * a.hd + e), s);
            const int d = pi - j;
            ev = expf(s * a.scale + (d < a.ext ? bias[d] : 0.0f) - mx);
        }
        es[lane] = ev;
        float cs = ev;
        for (int o = 16; o > 0; o >>= 1) cs += __shfl_down_sync(0xffffffffu, cs, o);
        sum += __shfl_sync(0xffffffffu, cs, 0);
        __syncwarp();
        const int nj = pi - j0 + 1 < 32 ? pi - j0 + 1 : 32;
        for (int jj = 0; jj < nj; jj++) {
            const float p = es[jj];
            const unsigned char *vj = ink2_ring_q8(vr, vt, a.head_rows, (j0 + jj) % a.R, a.C);
            for (int k = 0, e = lane; e < a.hd; k++, e += 32) acc[k] = fmaf(p, ink2_kvq8_at(vj, kh * a.hd + e), acc[k]);
        }
        __syncwarp();
    }
    const float total = sum + expf(sink - mx);
    float *ai = att + (ulong64)i * a.Q + (ulong64)h * a.hd;
    for (int k = 0, e = lane; e < a.hd; k++, e += 32) ai[e] = acc[k] / total;
}

extern "C" __global__ void k_ink2_attn_logits_q8(const float *q, const unsigned char *kr, const unsigned char *kt,
                                                 const float *rl, const int *pos, float *lg, int nks, ink2_attn_args a) {
    const int i = blockIdx.z, h = blockIdx.y, jr = blockIdx.x * blockDim.x + threadIdx.x;
    const int kh = h / (a.nh / a.nkv), pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    const int j = lo + jr;
    if (jr >= nks || j > pi) return;
    const float *qi = q + (ulong64)i * a.Q + (ulong64)h * a.hd;
    const unsigned char *kj = ink2_ring_q8(kr, kt, a.head_rows, j % a.R, a.C);
    float s = 0.0f;
    for (int e = 0; e < a.hd; e++) s = fmaf(qi[e], ink2_kvq8_at(kj, kh * a.hd + e), s);
    const int d = pi - j;
    const float *bias = rl + ((ulong64)i * a.nh + h) * a.ext;
    lg[((ulong64)i * a.nh + h) * nks + jr] = s * a.scale + (d < a.ext ? bias[d] : 0.0f);
}
// R4.48.47 attention: the logits at T > 1 by tiles (k_ink2_attn_logits_t over a float32 ring, _q8_t over a q8 ring). A
// block takes INK2_LT_Q queries and INK2_LT_K keys of one head (the keys from the tile's first query's lowest admitted
// key), stages the keys' rows (a q8 ring's through ink2_kvq8_at: exact) and the queries' rows in shared memory once,
// and each thread computes 4 logits. Each logit is k_ink2_attn_logits's own expression: the serial fmaf dot over e
// ascending from 0, times the scale, plus the bias of distance d < ext, written where that kernel writes it, so not
// one bit moves (R4.48.64.36: the scale and bias as ONE explicit fmaf, the value that kernel's contracted
// s * a.scale + bias gives, so no logit's multiply and add are left apart for the driver to fuse); a key a query
// does not admit is not written. Grid ((nks + INK2_LT_Q - 1 + 63) / 64, nh, query tiles over g), block 256;
// hd <= INK2_LT_HD.
#define INK2_LT_Q 16
#define INK2_LT_K 64
#define INK2_LT_HD 128
__device__ __forceinline__ void ink2_attn_logits_tile(const float *q, const float *kf, const float *kft,
                                                      const unsigned char *k8, const unsigned char *k8t,
                                                      const float *rl, const int *pos, float *lg, int nks, int g,
                                                      const ink2_attn_args &a) {
    __shared__ float ks[INK2_LT_K][INK2_LT_HD + 1];
    __shared__ float qs[INK2_LT_Q][INK2_LT_HD];
    const int h = blockIdx.y, i0 = blockIdx.z * INK2_LT_Q, kh = h / (a.nh / a.nkv), tid = threadIdx.x;
    const int nq = g - i0 < INK2_LT_Q ? g - i0 : INK2_LT_Q;
    const int p_first = pos[i0], p_last = pos[i0 + nq - 1];
    const int lo0 = a.global ? 0 : (p_first - a.window + 1 > 0 ? p_first - a.window + 1 : 0);
    const int j0 = lo0 + (int)blockIdx.x * INK2_LT_K;
    if (j0 > p_last) return;   // the whole block: no query of the tile admits these keys
    for (int x = tid; x < nq * a.hd; x += blockDim.x) {
        const int r = x / a.hd, e = x % a.hd;
        qs[r][e] = q[(ulong64)(i0 + r) * a.Q + (ulong64)h * a.hd + e];
    }
    for (int x = tid; x < INK2_LT_K * a.hd; x += blockDim.x) {
        const int r = x / a.hd, e = x % a.hd, j = j0 + r;
        float kv = 0.0f;
        if (j <= p_last)
            kv = k8 ? ink2_kvq8_at(ink2_ring_q8(k8, k8t, a.head_rows, j % a.R, a.C), kh * a.hd + e)
                    : ink2_ring_f32(kf, kft, a.head_rows, j % a.R, a.C)[kh * a.hd + e];
        ks[r][e] = kv;
    }
    __syncthreads();
    const int qi = tid >> 4, k0 = tid & 15;   // query qi of the tile, keys k0 + 16 m
    if (qi >= nq) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int e = 0; e < a.hd; e++) {
        const float qv = qs[qi][e];
        s0 = fmaf(qv, ks[k0][e], s0);
        s1 = fmaf(qv, ks[k0 + 16][e], s1);
        s2 = fmaf(qv, ks[k0 + 32][e], s2);
        s3 = fmaf(qv, ks[k0 + 48][e], s3);
    }
    const int i = i0 + qi, pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    const float *bias = rl + ((ulong64)i * a.nh + h) * a.ext;
    const float sv[4] = { s0, s1, s2, s3 };
    for (int m = 0; m < 4; m++) {
        const int j = j0 + k0 + 16 * m, jr = j - lo;
        if (j > pi || jr < 0 || jr >= nks) continue;
        const float s = sv[m];
        const int d = pi - j;
        lg[((ulong64)i * a.nh + h) * nks + jr] = fmaf(s, a.scale, d < a.ext ? bias[d] : 0.0f);
    }
}
extern "C" __global__ void k_ink2_attn_logits_t(const float *q, const float *kr, const float *kt, const float *rl,
                                                const int *pos, float *lg, int nks, int g, ink2_attn_args a) {
    ink2_attn_logits_tile(q, kr, kt, NULL, NULL, rl, pos, lg, nks, g, a);
}
extern "C" __global__ void k_ink2_attn_logits_q8_t(const float *q, const unsigned char *kr, const unsigned char *kt,
                                                   const float *rl, const int *pos, float *lg, int nks, int g,
                                                   ink2_attn_args a) {
    ink2_attn_logits_tile(q, NULL, NULL, kr, kt, rl, pos, lg, nks, g, a);
}
// Then the core per (query i = blockIdx.x, head h = blockIdx.y) over the stored logits, hd threads (rounded up to a
// warp; hd <= 256): the max over the keys and the sink (exact in any order); e = expf(logit - max) per key, in place;
// warp 0 sums the keys in chunks of 32 by the reference's tree (__shfl_down from 16) and adds the chunks' sums in
// ascending order; each thread one dimension's fmaf chain over the keys ascending (the reference's lane held the
// dimensions lane + 32 k, each its own chain: spreading them changes no bit); one division by (sum + exp(sink - max)).
extern "C" __global__ void k_ink2_attn_q8(const unsigned char *vr, const unsigned char *vt, const float *sk,
                                          const int *pos, float *lg, float *att, int nks, ink2_attn_args a) {
    const int i = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, nt = blockDim.x;
    const int kh = h / (a.nh / a.nkv), pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    const int nk = pi - lo + 1;
    float *li = lg + ((ulong64)i * a.nh + h) * nks;
    const float sink = sk[(ulong64)i * a.nh + h];
    __shared__ float red[8];
    __shared__ float s_mx, s_sum;
    float mx = sink;
    for (int r = tid; r < nk; r += nt) mx = fmaxf(mx, li[r]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = red[0];
        for (int w = 1; w < nt / 32; w++) m = fmaxf(m, red[w]);
        s_mx = m;
    }
    __syncthreads();
    mx = s_mx;
    for (int r = tid; r < nk; r += nt) li[r] = expf(li[r] - mx);
    __syncthreads();
    if (tid < 32) {
        float sum = 0.0f;
        for (int r0 = 0; r0 < nk; r0 += 32) {
            float cs = r0 + tid < nk ? li[r0 + tid] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) cs += __shfl_down_sync(0xffffffffu, cs, o);
            sum += __shfl_sync(0xffffffffu, cs, 0);
        }
        if (tid == 0) s_sum = sum;
    }
    float acc = 0.0f;
    if (tid < a.hd)
        for (int r = 0; r < nk; r++) {
            const unsigned char *vj = ink2_ring_q8(vr, vt, a.head_rows, (lo + r) % a.R, a.C);
            acc = fmaf(li[r], ink2_kvq8_at(vj, kh * a.hd + tid), acc);
        }
    __syncthreads();
    const float total = s_sum + expf(sink - mx);
    if (tid < a.hd) att[(ulong64)i * a.Q + (ulong64)h * a.hd + tid] = acc / total;
}

// R4.48.64.20: the core at one query (decode) by K/V head, k_ink2_attn_dlg[_q8] and k_ink2_attn_dcore[_q8], is at
// the end of this file (so the PTX of every kernel above keeps its labels)

// src [T][C] into ring rows (s0 + t) % R, each row's C/32 blocks quantized by kv_store_row. Grid ((C/32 + 127) / 128,
// T), block 128: one thread a block of 32 values.
extern "C" __global__ void k_ink2_kv_store_q8(const float *src, unsigned char *ring, unsigned char *ring_tail,
                                              int head_rows, int T, int C, int R, int s0) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || i >= C / 32) return;
    const int slot = (s0 + t) % R;
    unsigned char *dst = (head_rows > 0 && slot >= head_rows)
                       ? ring_tail + (ulong64)(slot - head_rows) * INK2_Q8_RB(C)
                       : ring + (ulong64)slot * INK2_Q8_RB(C);
    kv_store_row(dst, src + (ulong64)t * C, C, 1, i);
}

// R4.48.9 G2b step 2b: the attention block's glue, each kernel 1:1 with src/inkling2.c's host code, its small sums
// serial and ascending with separate multiplies and adds (__fmul_rn / __fadd_rn: the host builds that file with
// -ffp-contract=off), so given the same inputs they give the host's bits; CUDA's sqrtf and division are IEEE-rounded
// (no fast math). Only tau's logf and the gate's expf differ from the host's p_logf / p_expf, to rounding.
// ink2_scaled_clip on [T][n][d] rows (stride rs): times scale[n][d], the L2 clip at thr, on a full layer times
// tau(pos) = 1 + alpha log(max((pos + 1) / floor, 1)).
// R4.48.64.14: one warp (32 lanes) per (head = blockIdx.x, position = blockIdx.y) for coalesced loads/stores and
// SM-wide parallelism across heads while preserving the exact ascending serial __fadd_rn order of ss = sum(v[i]^2).
extern "C" __global__ void k_ink2_scaled_clip(float *y, const float *scale, int n, int d, int rs, float thr,
                                              int full, float alpha, float floor_, const int *pos) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (h >= n || d <= 0) return;
    float *yh = y + (ulong64)t * rs + (ulong64)h * d;
    const float *sc = scale + (ulong64)h * d;
    float ss = 0.0f;
    if (d == 128) {
        float v0 = __fmul_rn(yh[lane], sc[lane]);
        float v1 = __fmul_rn(yh[32 + lane], sc[32 + lane]);
        float v2 = __fmul_rn(yh[64 + lane], sc[64 + lane]);
        float v3 = __fmul_rn(yh[96 + lane], sc[96 + lane]);
        float sq0 = __fmul_rn(v0, v0), sq1 = __fmul_rn(v1, v1), sq2 = __fmul_rn(v2, v2), sq3 = __fmul_rn(v3, v3);
        #pragma unroll
        for (int j = 0; j < 32; j++) ss = __fadd_rn(ss, __shfl_sync(0xffffffffu, sq0, j));
        #pragma unroll
        for (int j = 0; j < 32; j++) ss = __fadd_rn(ss, __shfl_sync(0xffffffffu, sq1, j));
        #pragma unroll
        for (int j = 0; j < 32; j++) ss = __fadd_rn(ss, __shfl_sync(0xffffffffu, sq2, j));
        #pragma unroll
        for (int j = 0; j < 32; j++) ss = __fadd_rn(ss, __shfl_sync(0xffffffffu, sq3, j));
        float f = 0.0f, tau = 1.0f;
        if (lane == 0) {
            f = __fmul_rn(__fdiv_rn(1.0f, __fadd_rn(sqrtf(ss), 1e-6f)), thr);
            if (f > 1.0f) f = 1.0f;
            if (full) {
                float a = __fdiv_rn((float)(pos[t] + 1), floor_);
                if (a < 1.0f) a = 1.0f;
                tau = __fadd_rn(1.0f, __fmul_rn(alpha, logf(a)));
            }
        }
        f = __shfl_sync(0xffffffffu, f, 0);
        if (full) tau = __shfl_sync(0xffffffffu, tau, 0);
        v0 = __fmul_rn(v0, f); v1 = __fmul_rn(v1, f); v2 = __fmul_rn(v2, f); v3 = __fmul_rn(v3, f);
        if (full) { v0 = __fmul_rn(v0, tau); v1 = __fmul_rn(v1, tau); v2 = __fmul_rn(v2, tau); v3 = __fmul_rn(v3, tau); }
        yh[lane] = v0; yh[32 + lane] = v1; yh[64 + lane] = v2; yh[96 + lane] = v3;
        return;
    }
    if (d == 16) {
        float v0 = 0.0f, sq0 = 0.0f;
        if (lane < 16) { v0 = __fmul_rn(yh[lane], sc[lane]); sq0 = __fmul_rn(v0, v0); }
        #pragma unroll
        for (int j = 0; j < 16; j++) ss = __fadd_rn(ss, __shfl_sync(0xffffffffu, sq0, j));
        float f = 0.0f, tau = 1.0f;
        if (lane == 0) {
            f = __fmul_rn(__fdiv_rn(1.0f, __fadd_rn(sqrtf(ss), 1e-6f)), thr);
            if (f > 1.0f) f = 1.0f;
            if (full) {
                float a = __fdiv_rn((float)(pos[t] + 1), floor_);
                if (a < 1.0f) a = 1.0f;
                tau = __fadd_rn(1.0f, __fmul_rn(alpha, logf(a)));
            }
        }
        f = __shfl_sync(0xffffffffu, f, 0);
        if (full) tau = __shfl_sync(0xffffffffu, tau, 0);
        if (lane < 16) {
            v0 = __fmul_rn(v0, f);
            if (full) v0 = __fmul_rn(v0, tau);
            yh[lane] = v0;
        }
        return;
    }
    for (int base = 0; base < d; base += 32) {
        int i = base + lane;
        float sq = 0.0f;
        if (i < d) {
            float v = __fmul_rn(yh[i], sc[i]);
            yh[i] = v;
            sq = __fmul_rn(v, v);
        }
        int lim = d - base < 32 ? d - base : 32;
        for (int j = 0; j < lim; j++) ss = __fadd_rn(ss, __shfl_sync(0xffffffffu, sq, j));
    }
    float f = 0.0f, tau = 1.0f;
    if (lane == 0) {
        f = __fmul_rn(__fdiv_rn(1.0f, __fadd_rn(sqrtf(ss), 1e-6f)), thr);
        if (f > 1.0f) f = 1.0f;
        if (full) {
            float a = __fdiv_rn((float)(pos[t] + 1), floor_);
            if (a < 1.0f) a = 1.0f;
            tau = __fadd_rn(1.0f, __fmul_rn(alpha, logf(a)));
        }
    }
    f = __shfl_sync(0xffffffffu, f, 0);
    if (full) tau = __shfl_sync(0xffffffffu, tau, 0);
    for (int base = 0; base < d; base += 32) {
        int i = base + lane;
        if (i < d) {
            float r = __fmul_rn(yh[i], f);
            if (full) r = __fmul_rn(r, tau);
            yh[i] = r;
        }
    }
}
// ink2_kv_conv over T positions from p0 (lin [T][C], out [T][C]): sliding taps w[c][j] (conv1d [C][K]) or full
// dynamic taps static[lag][c] + dyn[t][c / hd][lag] (dyn [T][nkv K]); the inputs before the chunk from the history
// ring hist (row u % (K-1)) only when p0 > 0; (conv + lin) / div. One thread per (position = blockIdx.y, channel).
extern "C" __global__ void k_ink2_kv_conv(const float *lin, const float *hist, const float *dyn, const float *w,
                                          float *out, int C, int K, int hd, int nkv, int p0, int full, float div) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (ch >= C) return;
    const int R = nkv * K;
    float a = 0.0f;
    if (!full) {
        for (int j = 0; j < K; j++) {
            const int u = t - (K - 1) + j;
            if (p0 + u < 0) continue;
            const float in = u >= 0 ? lin[(ulong64)u * C + ch] : hist[(ulong64)((p0 + u) % (K - 1)) * C + ch];
            a = __fadd_rn(a, __fmul_rn(w[(ulong64)ch * K + j], in));
        }
    } else {
        for (int l = 0; l < K && p0 + t - l >= 0; l++) {
            const int u = t - l;
            const float in = u >= 0 ? lin[(ulong64)u * C + ch] : hist[(ulong64)((p0 + u) % (K - 1)) * C + ch];
            const float tap = __fadd_rn(w[(ulong64)l * C + ch], dyn[(ulong64)t * R + (ulong64)(ch / hd) * K + l]);
            a = __fadd_rn(a, __fmul_rn(in, tap));
        }
    }
    out[(ulong64)t * C + ch] = __fdiv_rn(__fadd_rn(a, lin[(ulong64)t * C + ch]), div);
}
// ink2_kv_norm per (position = blockIdx.y, K/V head): kind 0 the L2 clip at thr (k_proj), kind 1 the unweighted RMS
// norm x / sqrt(mean(x^2) + eps) (v_proj)
extern "C" __global__ void k_ink2_kv_norm(float *z, int nkv, int hd, int C, float thr, float eps, int kind) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (h >= nkv) return;
    float *zh = z + (ulong64)t * C + (ulong64)h * hd;
    float ss = 0.0f;
    for (int i = 0; i < hd; i++) ss = __fadd_rn(ss, __fmul_rn(zh[i], zh[i]));
    float f;
    if (kind) f = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)hd), eps)));
    else { f = __fmul_rn(__fdiv_rn(1.0f, __fadd_rn(sqrtf(ss), 1e-6f)), thr); if (f > 1.0f) f = 1.0f; }
    for (int i = 0; i < hd; i++) zh[i] = __fmul_rn(zh[i], f);
}
// the relative bank: rl[t][h][e] = sum_r rs[t][h][r] proj[r][e], r ascending. One thread per (t = blockIdx.y, h e).
extern "C" __global__ void k_ink2_bank(const float *rs, const float *proj, float *rl, int nh, int dr, int ext) {
    const int he = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (he >= nh * ext) return;
    const int h = he / ext, e = he % ext;
    const float *rt = rs + ((ulong64)t * nh + h) * dr;
    float a = 0.0f;
    for (int r = 0; r < dr; r++) a = __fadd_rn(a, __fmul_rn(rt[r], proj[(ulong64)r * ext + e]));
    rl[((ulong64)t * nh + h) * ext + e] = a;
}
// 8-row tiled relative bank (bit-exact to k_ink2_bank via __fadd_rn/__fmul_rn in ascending r, 8x fewer proj loads,
// 128x fewer rs loads): grid ((ext + 127) / 128, (T * nh + 7) / 8), block 128, dr <= 64.
extern "C" __global__ void __launch_bounds__(128)
k_ink2_bank_t(const float *rs, const float *proj, float *rl, int total_rows, int dr, int ext) {
    __shared__ float s_rs[8][65];
    const int e = (int)blockIdx.x * 128 + (int)threadIdx.x;
    const int r0 = (int)blockIdx.y * 8;
    const int nr = total_rows - r0 < 8 ? total_rows - r0 : 8;
    for (int i = (int)threadIdx.x; i < nr * dr; i += 128) {
        const int m = i / dr, r = i - m * dr;
        s_rs[m][r] = rs[(ulong64)(r0 + m) * dr + r];
    }
    __syncthreads();
    if (e >= ext) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int r = 0; r < dr; r++) {
        const float p = proj[(ulong64)r * ext + e];
        a0 = __fadd_rn(a0, __fmul_rn(s_rs[0][r], p));
        if (nr > 1) a1 = __fadd_rn(a1, __fmul_rn(s_rs[1][r], p));
        if (nr > 2) a2 = __fadd_rn(a2, __fmul_rn(s_rs[2][r], p));
        if (nr > 3) a3 = __fadd_rn(a3, __fmul_rn(s_rs[3][r], p));
        if (nr > 4) a4 = __fadd_rn(a4, __fmul_rn(s_rs[4][r], p));
        if (nr > 5) a5 = __fadd_rn(a5, __fmul_rn(s_rs[5][r], p));
        if (nr > 6) a6 = __fadd_rn(a6, __fmul_rn(s_rs[6][r], p));
        if (nr > 7) a7 = __fadd_rn(a7, __fmul_rn(s_rs[7][r], p));
    }
    rl[(ulong64)(r0 + 0) * ext + e] = a0;
    if (nr > 1) rl[(ulong64)(r0 + 1) * ext + e] = a1;
    if (nr > 2) rl[(ulong64)(r0 + 2) * ext + e] = a2;
    if (nr > 3) rl[(ulong64)(r0 + 3) * ext + e] = a3;
    if (nr > 4) rl[(ulong64)(r0 + 4) * ext + e] = a4;
    if (nr > 5) rl[(ulong64)(r0 + 5) * ext + e] = a5;
    if (nr > 6) rl[(ulong64)(r0 + 6) * ext + e] = a6;
    if (nr > 7) rl[(ulong64)(r0 + 7) * ext + e] = a7;
}
// o_proj's gate: att *= sigmoid(ga), sigmoid = 1 / (1 + exp(-ga)), over n values
extern "C" __global__ void k_ink2_gate(float *att, const float *ga, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    att[i] = __fmul_rn(att[i], __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-ga[i]))));
}

// R4.48.9 D1a: the loop's message gates on the device. The host's tanh there is pmath.h's p_tanhf (double precision
// over pm_exp_d), ported LINE FOR LINE: every double operation an explicit round-to-nearest intrinsic (no contraction:
// the host builds it with -ffp-contract=off), the constants the hex of the host's folded divisions
// (scripts/pm_exp_consts.py), the int conversion a truncation as C's cast; so the same bits for every float.
static __device__ double ink2_pm_ldexp2(double x, int k) {
    while (k > 1000) { x = __dmul_rn(x, 0x1p1000); k -= 1000; }
    while (k < -1000) { x = __dmul_rn(x, 0x1p-1000); k += 1000; }
    return __dmul_rn(x, __longlong_as_double((long long)(k + 1023) << 52));
}
static __device__ double ink2_pm_exp_d(double x) {
    if (x != x) return x;
    if (x > 709.0) return __longlong_as_double(0x7ff0000000000000LL);   // 1.0 / 0.0
    if (x < -745.0) return 0.0;
    const double ln2_hi = 0x1.62e42fee00000p-1, ln2_lo = 0x1.a39ef35793c76p-33, inv_ln2 = 0x1.71547652b82fep+0;
    const double kd = __dmul_rn(x, inv_ln2);
    const int k = (int)(kd >= 0 ? __dadd_rn(kd, 0.5) : __dsub_rn(kd, 0.5));
    const double r = __dsub_rn(__dsub_rn(x, __dmul_rn((double)k, ln2_hi)), __dmul_rn((double)k, ln2_lo));
    double p = 0x1.6124613a86d09p-33;                 // 1 / 13!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.1eed8eff8d898p-29);   // 1 / 12!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.ae64567f544e4p-26);   // 1 / 11!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.27e4fb7789f5cp-22);   // 1 / 10!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.71de3a556c734p-19);   // 1 / 9!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.a01a01a01a01ap-16);   // 1 / 8!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.a01a01a01a01ap-13);   // 1 / 7!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.6c16c16c16c17p-10);   // 1 / 6!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.1111111111111p-7);    // 1 / 5!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.5555555555555p-5);    // 1 / 4!
    p = __dadd_rn(__dmul_rn(p, r), 0x1.5555555555555p-3);    // 1 / 3!
    p = __dadd_rn(__dmul_rn(p, r), 0.5);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    return ink2_pm_ldexp2(p, k);
}
static __device__ float ink2_p_tanhf(float x) {
    const double xd = (double)x;
    if (xd > 20.0) return 1.0f;
    if (xd < -20.0) return -1.0f;
    if (xd < 1e-4 && xd > -1e-4)
        return __double2float_rn(__dmul_rn(xd, __dsub_rn(1.0, __dmul_rn(__dmul_rn(xd, xd), 0x1.5555555555555p-2))));
    const double e = ink2_pm_exp_d(__dmul_rn(2.0, xd));
    return __double2float_rn(__ddiv_rn(__dsub_rn(e, 1.0), __dadd_rn(e, 1.0)));
}
// TEST-ONLY: y[i] = the ported p_tanhf(x[i]) (tests/test_inkling2_cuda.c holds it to pmath.h's for every branch)
extern "C" __global__ void k_ink2_test_ptanh(const float *x, float *y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = ink2_p_tanhf(x[i]);
}
// R4.48.9.3: the Inkling norms (k_ink2_msg_norm, k_ink2_rms_rows) take one BLOCK a norm. The row goes through shared
// memory in tiles the whole block loads (coalesced), and thread 0 alone sums its squares serially in ascending order,
// the host's order, from the same floats; the factor 1 / sqrt(ss / H + eps) is then shared and the element-independent
// multiply spread over the block. Not one bit moves against the former one-thread-a-norm form: the sum's chain is the
// same and each element's product is its own. (That form left a decode step's one row to one thread, whose serial H
// loads cost about 43 ns an element on an sm_120 GPU.) Every thread of the block must reach it (the syncs): a caller
// exits whole blocks only.
#define INK2_NORM_TILE 1024
static __device__ float ink2_block_norm_factor(const float *src, int H, float eps, float *tile, float *fac) {
    float ss = 0.0f;   // thread 0's
    for (int b0 = 0; b0 < H; b0 += INK2_NORM_TILE) {
        const int n = H - b0 < INK2_NORM_TILE ? H - b0 : INK2_NORM_TILE;
        for (int i = threadIdx.x; i < n; i += blockDim.x) tile[i] = src[b0 + i];
        __syncthreads();
        if (threadIdx.x == 0) for (int i = 0; i < n; i++) ss = __fadd_rn(ss, __fmul_rn(tile[i], tile[i]));
        __syncthreads();
    }
    if (threadIdx.x == 0) *fac = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)H), eps)));
    __syncthreads();
    return *fac;
}
// the message step's norms, ink2_msg_norm_range: gh[row] = [norm(x[row]), norm(msg[row])], the unweighted RMS norm of
// ink2_unweighted_norm (a serial sum of squares ascending, the mean, + eps, 1 / sqrt, one multiply an element). One
// block a norm (norm k = blockIdx.x): n_rows rows, each two norms (x and msg), x rows and msg rows H wide (contiguous),
// gh rows 2H.
extern "C" __global__ void k_ink2_msg_norm(const float *x, const float *msg, float *gh, int n_rows, int H, float eps) {
    __shared__ float tile[INK2_NORM_TILE];
    __shared__ float fac;
    const int k = blockIdx.x;
    if (k >= 2 * n_rows) return;   // the whole block
    const int row = k >> 1, which = k & 1;
    const float *src = (which ? msg : x) + (ulong64)row * H;
    float *dst = gh + (ulong64)row * 2 * H + (which ? H : 0);
    const float r = ink2_block_norm_factor(src, H, eps, tile, &fac);
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = __fmul_rn(src[i], r);
}
// R4.48.9 D1b: the router on the device, ink2_route_one operation for operation. Its sigmoid is 1 / (1 + p_expf(-l))
// with pmath.h's p_expf, ported line for line as D1a's p_tanhf (the clamps, the double Horner chain with explicit
// round-to-nearest, the exponent-field scaling, the float conversion, the quieted-NaN select by bits).
static __device__ float ink2_p_expf(float x) {
    const double ln2_hi = 0x1.62e42fee00000p-1, ln2_lo = 0x1.a39ef35793c76p-33, inv_ln2 = 0x1.71547652b82fep+0;
    const double xd = (double)x;
    double xc = xd < 89.0 ? xd : 89.0;   // a NaN too (the select below restores it)
    xc = xc > -104.0 ? xc : -104.0;
    const double kd = __dmul_rn(xc, inv_ln2);
    const int k = (int)__dadd_rn(kd, kd >= 0 ? 0.5 : -0.5);
    const double r = __dsub_rn(__dsub_rn(xc, __dmul_rn((double)k, ln2_hi)), __dmul_rn((double)k, ln2_lo));
    double p = 0x1.6124613a86d09p-33;
    p = __dadd_rn(__dmul_rn(p, r), 0x1.1eed8eff8d898p-29);
    p = __dadd_rn(__dmul_rn(p, r), 0x1.ae64567f544e4p-26);
    p = __dadd_rn(__dmul_rn(p, r), 0x1.27e4fb7789f5cp-22);
    p = __dadd_rn(__dmul_rn(p, r), 0x1.71de3a556c734p-19);
    p = __dadd_rn(__dmul_rn(p, r), 0x1.a01a01a01a01ap-16);
    p = __dadd_rn(__dmul_rn(p, r), 0x1.a01a01a01a01ap-13);
    p = __dadd_rn(__dmul_rn(p, r), 0x1.6c16c16c16c17p-10);
    p = __dadd_rn(__dmul_rn(p, r), 0x1.1111111111111p-7);
    p = __dadd_rn(__dmul_rn(p, r), 0x1.5555555555555p-5);
    p = __dadd_rn(__dmul_rn(p, r), 0x1.5555555555555p-3);
    p = __dadd_rn(__dmul_rn(p, r), 0.5);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    const double e = __dmul_rn(p, __longlong_as_double((long long)(k + 1023) << 52));
    const unsigned xb = __float_as_uint(x), qb = xb | 0x00400000u;
    const unsigned eb = __float_as_uint(__double2float_rn(e));
    const unsigned is_nan = 0u - (unsigned)((xb & 0x7fffffffu) > 0x7f800000u);
    return __uint_as_float((qb & is_nan) | (eb & ~is_nan));
}
// ink2_sigmoid: 1 / (1 + p_expf(-x))
static __device__ float ink2_sigmoid_d(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, ink2_p_expf(-x))); }
// TEST-ONLY: y[i] = the ported p_expf(x[i])
extern "C" __global__ void k_ink2_test_pexpf(const float *x, float *y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = ink2_p_expf(x[i]);
}
// the router's logits and scores, ink2_route_range: (position t, expert e): l = the serial dot of router row e with x[t]
// over h ascending (l += row[h] * x[h], no contraction), sc[t][e] = sigmoid(l); lg if given.
// D1b.1: a block of 256 threads takes RS_E = 32 experts x RS_T = 8 positions (warp w = position t0 + w, lane = expert
// e0 + lane); the router rows and x come through shared memory a tile of RS_H = 128 columns at a time, loaded coalesced
// (a warp reads one row's 128 consecutive floats), so each row is read once a block, not once a thread. Each thread's dot
// is still ONE serial chain in ascending h: only where the operands are read from changes, no sum. The grid is 1-D
// (blockIdx.x = position block x expert blocks + expert block), so T is bounded by grid.x, not grid.y's 65535.
#define RS_E 32
#define RS_T 8
#define RS_H 128
extern "C" __global__ void __launch_bounds__(256) k_ink2_route_scores(const float *wr, const float *x, float *sc, float *lg,
                                                                      int E, int H, int T) {
    __shared__ float rw[RS_E][RS_H + 1], xs[RS_T][RS_H];   // +1: lanes reading rw[lane][h] fall in distinct banks
    const int neb = (E + RS_E - 1) / RS_E;
    const int e0 = (int)(blockIdx.x % (unsigned)neb) * RS_E, t0 = (int)(blockIdx.x / (unsigned)neb) * RS_T;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int e = e0 + lane, t = t0 + w;
    float l = 0.0f;
    for (int h0 = 0; h0 < H; h0 += RS_H) {
        const int nh = H - h0 < RS_H ? H - h0 : RS_H;
        __syncthreads();
        for (int r = w; r < RS_E; r += 8)   // warp w loads rows w, w + 8, ...: 128 consecutive floats each
            for (int c = lane; c < nh; c += 32) rw[r][c] = e0 + r < E ? wr[(ulong64)(e0 + r) * H + h0 + c] : 0.0f;
        for (int c = lane; c < nh; c += 32) xs[w][c] = t < T ? x[(ulong64)t * H + h0 + c] : 0.0f;
        __syncthreads();
        if (e < E && t < T)
            for (int c = 0; c < nh; c++) l = __fadd_rn(l, __fmul_rn(rw[lane][c], xs[w][c]));
    }
    if (e >= E || t >= T) return;
    if (lg) lg[(ulong64)t * E + e] = l;
    sc[(ulong64)t * E + e] = ink2_sigmoid_d(l);
}
// the top-k and the weights, ink2_route_one's loops: K times the unchosen e with the largest sc + br; wt[e] = sc[e] /
// (the chosen scores' sum ascending + 1e-20) * scale; pc[t] the position's chosen count; mg[t] (when given) the
// selection observer's margin: the smallest chosen sc + br minus the largest unchosen one, as ink2_expert_layer_c
// computes it.
// D1b.1: a WARP a position (4 a block). Each pass reproduces the host's serial scan `best < 0 || v > bv` exactly: its
// FIRST unchosen slot f starts as best, so when v[f] is NaN nothing compares greater and f is chosen; otherwise the
// chosen is the largest non-NaN v, the LOWEST index among equal ones (+0 and -0 compare equal: the lower index), since
// a NaN anywhere but the first slot never compares greater. The warp finds f by a min and the best by a reduction on
// (v larger, then index smaller): a max of floats rounds nothing, so the choice is the serial scan's (fmaxf is NOT
// this rule: it drops a first-slot NaN). The weights' sum stays one serial ascending chain (lane 0), as the margin.
#define RT_NONE 0x7fffffff
extern "C" __global__ void k_ink2_route_topk(const float *sc, const float *br, uchar *chosen, float *wt, int *pc,
                                             float *mg, int E, int K, float scale, int T) {
    const unsigned FULL = 0xffffffffu;
    const int lane = threadIdx.x & 31, t = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    if (t >= T) return;   // the whole warp: t is the warp's
    const float *s = sc + (ulong64)t * E;
    uchar *ch = chosen + (ulong64)t * E;
    float *w = wt + (ulong64)t * E;
    for (int e = lane; e < E; e += 32) ch[e] = 0;
    __syncwarp();
    int n = 0;
    for (int k = 0; k < K; k++) {
        int f = RT_NONE, bi = RT_NONE;
        float bv = 0.0f;
        for (int e = lane; e < E; e += 32) {   // the lane's experts ascending
            if (ch[e]) continue;
            if (f == RT_NONE) f = e;
            const float v = __fadd_rn(s[e], br[e]);
            if (v != v) continue;              // a NaN wins only as the pass's first slot (below)
            if (bi == RT_NONE || v > bv) { bi = e; bv = v; }   // strict >: the lane's lowest index on a tie
        }
        for (int o = 16; o > 0; o >>= 1) {
            const int f2 = __shfl_xor_sync(FULL, f, o), bi2 = __shfl_xor_sync(FULL, bi, o);
            const float bv2 = __shfl_xor_sync(FULL, bv, o);
            f = f2 < f ? f2 : f;
            if (bi2 != RT_NONE && (bi == RT_NONE || bv2 > bv || (bv2 == bv && bi2 < bi))) { bi = bi2; bv = bv2; }
        }
        if (f == RT_NONE) break;               // nothing unchosen (the same on every lane)
        const float vf = __fadd_rn(s[f], br[f]);
        const int best = vf != vf ? f : bi;    // v[f] not NaN: f is among bi's candidates, so bi is set
        if (lane == 0) ch[best] = 1;
        __syncwarp();
        n++;
    }
    float den = 0.0f;
    if (lane == 0) {
        float sum = 0.0f;
        for (int e = 0; e < E; e++) if (ch[e]) sum = __fadd_rn(sum, s[e]);
        den = __fadd_rn(sum, 1e-20f);
        pc[t] = n;
    }
    den = __shfl_sync(FULL, den, 0);
    for (int e = lane; e < E; e += 32) w[e] = ch[e] ? __fmul_rn(__fdiv_rn(s[e], den), scale) : 0.0f;
    if (mg && lane == 0) {
        float lo = __int_as_float(0x7f800000), hi = -__int_as_float(0x7f800000);
        for (int e = 0; e < E; e++) {
            const float v = __fadd_rn(s[e], br[e]);
            if (ch[e]) { if (v < lo) lo = v; } else if (v > hi) hi = v;
        }
        mg[t] = __fsub_rn(lo, hi);
    }
}
// the expert body's tables from the device's choices, ink2_experts_fused's host loops in their order (one block):
// cnt[e] the expert's positions; the columns numbered expert-major, the experts with at least mvb_min columns FIRST
// when tiled (P1b's renumbering), the rest after; idx/ex/wv per column (positions ascending within an expert); po/pl
// each position's columns in ascending expert order; the tiles {first column, count <= 16, expert} of the first
// group. Layout at fixed bounds NC = T * K: idx [NC], ex [NC], po [T + 1], pl [NC], tiles [3 (NC / 16 + E)]; hdr =
// {nall, ntile, nbig}. cnt and off are scratch [E] each.
// D1b.1 (the second read's F2): col [T][E] (scratch) holds each chosen (position, expert)'s column number, written in
// the per-expert pass, so each position's list reads it instead of recounting the earlier positions (O(T E), not
// O(T^2 E)); the numbers, and so every table, are the same.
extern "C" __global__ void k_ink2_route_tables(const uchar *chosen, const float *wt, const int *pc, int *tab, float *wv,
                                               int *cnt, int *off, int *toff, int *hdr, int *col, int E, int T, int K,
                                               int tiled, int mvb_min) {
    const int NC = T * K;
    int *idx = tab, *ex = tab + NC, *po = tab + 2 * NC, *pl = po + T + 1, *tl = pl + NC;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        int c = 0;
        for (int t = 0; t < T; t++) c += chosen[(ulong64)t * E + e];
        cnt[e] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nbig = 0, ntile = 0, nall = 0;
        for (int e = 0; e < E; e++) { nall += cnt[e]; if (tiled && cnt[e] >= mvb_min) { nbig += cnt[e]; } }
        for (int e = 0, jb = 0, js = nbig; e < E; e++) {
            const int big = tiled && cnt[e] >= mvb_min;
            off[e] = big ? jb : js;
            toff[e] = ntile;
            if (big) { jb += cnt[e]; ntile += (cnt[e] + 15) / 16; } else js += cnt[e];
        }
        po[0] = 0;
        for (int t = 0; t < T; t++) po[t + 1] = po[t] + pc[t];
        hdr[0] = nall; hdr[1] = ntile; hdr[2] = nbig;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        int j = off[e];
        for (int t = 0; t < T; t++)
            if (chosen[(ulong64)t * E + e]) {
                idx[j] = t; ex[j] = e; wv[j] = wt[(ulong64)t * E + e]; col[(ulong64)t * E + e] = j; j++;
            }
        if (tiled && cnt[e] >= mvb_min)
            for (int c = 0, k = toff[e]; c < cnt[e]; c += 16, k++) {
                tl[3 * k] = off[e] + c; tl[3 * k + 1] = cnt[e] - c < 16 ? cnt[e] - c : 16; tl[3 * k + 2] = e;
            }
    }
    __syncthreads();   // every column number written before any position's list reads it
    for (int t = threadIdx.x; t < T; t += blockDim.x) {   // each position's columns, experts ascending
        int k = po[t];
        for (int e = 0; e < E; e++)
            if (chosen[(ulong64)t * E + e]) pl[k++] = col[(ulong64)t * E + e];
    }
}
// ---- R4.48.9 D1d.1: the decode step's remaining host ops on the device, each the host function operation for
// operation (serial sums in ascending order, explicit round-to-nearest, no contraction) ----
// ink2_rms_norm / ink2_unweighted_norm over n_rows rows of H, one block a row (blockIdx.x; ink2_block_norm_factor):
// y = x * (1 / sqrt(ss / H + eps)), then (wt given) wt[i] * that, as the host's two loops
extern "C" __global__ void k_ink2_rms_rows(const float *x, const float *wt, float *y, int n_rows, int H, float eps) {
    __shared__ float tile[INK2_NORM_TILE];
    __shared__ float fac;
    const int row = blockIdx.x;
    if (row >= n_rows) return;   // the whole block
    const float *src = x + (ulong64)row * H;
    float *dst = y + (ulong64)row * H;
    const float r = ink2_block_norm_factor(src, H, eps, tile, &fac);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __fmul_rn(src[i], r);
        dst[i] = wt ? __fmul_rn(wt[i], v) : v;
    }
}
// ink2_depth_attn at T positions: normed [T][n_kv][H] (the states, already normed by k_ink2_rms_rows, eps 1e-6), the
// nq queries q [nq][H]; one block a (query i = blockIdx.x, position t = blockIdx.y): thread j < n_kv its score (the
// serial dot ascending h, times scale), thread 0 the max (ascending j, from -inf), the p_expf, the sum (ascending j)
// and the divisions; then each thread h its output, the serial weighted sum ascending j. out[i * ois + t * ots + h].
extern "C" __global__ void k_ink2_depth_attn(const float *q, const float *normed, float *out, int nq, int n_kv, int H,
                                             float scale, int ois, int ots) {
    extern __shared__ float sc[];   // n_kv scores
    const int i = blockIdx.x, t = blockIdx.y;
    if (i >= nq) return;
    const float *qi = q + (ulong64)i * H, *nt = normed + (ulong64)t * n_kv * H;
    for (int j = threadIdx.x; j < n_kv; j += blockDim.x) {
        const float *nj = nt + (ulong64)j * H;
        float d = 0.0f;
        for (int h = 0; h < H; h++) d = __fadd_rn(d, __fmul_rn(qi[h], nj[h]));
        sc[j] = __fmul_rn(d, scale);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -__int_as_float(0x7f800000);
        for (int j = 0; j < n_kv; j++) if (sc[j] > mx) mx = sc[j];
        float sum = 0.0f;
        for (int j = 0; j < n_kv; j++) { sc[j] = ink2_p_expf(__fsub_rn(sc[j], mx)); sum = __fadd_rn(sum, sc[j]); }
        for (int j = 0; j < n_kv; j++) sc[j] = __fdiv_rn(sc[j], sum);
    }
    __syncthreads();
    float *oi = out + (ulong64)i * ois + (ulong64)t * ots;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < n_kv; j++) a = __fadd_rn(a, __fmul_rn(sc[j], nt[(ulong64)j * H + h]));
        oi[h] = a;
    }
}
// D1d.3b: k_ink2_depth_attn at ONE position over states read through an index list: state j is the normed row
// normed + ix[j] * H (the resident step's slabs, each normed once when written; the lists fixed by the forward's walk
// and uploaded with the plan, so a read packs nothing). The arithmetic is k_ink2_depth_attn's, operation for operation.
// R4.48.9.3: the scores through shared memory in tiles of `tile` elements (gpu side: ink2_dattn_tile): the block loads
// a tile of q and of every listed state (coalesced; the states' rows padded by one so the per-state reads take
// distinct banks), then thread j carries state j's dot on over the tile, ascending h, its running sum held in sc[j]
// between tiles: the same chain as the one-pass form's, so not one bit moves. (The one-pass form read each state's row
// one element at a time from one thread, about 21 ns an element at H = 4096 on an sm_120 GPU.) Shared memory: n_kv
// scores, a tile of q, n_kv tiles of tile + 1.
extern "C" __global__ void k_ink2_depth_attn_ix(const float *q, const float *normed, const int *ix, float *out, int nq,
                                                int n_kv, int H, float scale, int ois, int tile) {
    extern __shared__ float sm_dattn[];
    float *sc = sm_dattn, *qs = sm_dattn + n_kv, *st = qs + tile;
    const int i = blockIdx.x;
    if (i >= nq) return;   // the whole block
    const float *qi = q + (ulong64)i * H;
    for (int j = threadIdx.x; j < n_kv; j += blockDim.x) sc[j] = 0.0f;
    for (int b0 = 0; b0 < H; b0 += tile) {
        const int n = H - b0 < tile ? H - b0 : tile;
        for (int t = threadIdx.x; t < n; t += blockDim.x) qs[t] = qi[b0 + t];
        for (int e = threadIdx.x; e < n_kv * n; e += blockDim.x) {
            const int j = e / n, t = e - j * n;
            st[j * (tile + 1) + t] = normed[(ulong64)ix[j] * H + b0 + t];
        }
        __syncthreads();
        for (int j = threadIdx.x; j < n_kv; j += blockDim.x) {
            const float *sj = st + j * (tile + 1);
            float d = sc[j];
            for (int t = 0; t < n; t++) d = __fadd_rn(d, __fmul_rn(qs[t], sj[t]));
            sc[j] = d;
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < n_kv; j += blockDim.x) sc[j] = __fmul_rn(sc[j], scale);
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -__int_as_float(0x7f800000);
        for (int j = 0; j < n_kv; j++) if (sc[j] > mx) mx = sc[j];
        float sum = 0.0f;
        for (int j = 0; j < n_kv; j++) { sc[j] = ink2_p_expf(__fsub_rn(sc[j], mx)); sum = __fadd_rn(sum, sc[j]); }
        for (int j = 0; j < n_kv; j++) sc[j] = __fdiv_rn(sc[j], sum);
    }
    __syncthreads();
    float *oi = out + (ulong64)i * ois;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < n_kv; j++) a = __fadd_rn(a, __fmul_rn(sc[j], normed[(ulong64)ix[j] * H + h]));
        oi[h] = a;
    }
}
// ink2_short_conv with its history (ink2_conv_hist: row u % (K - 1) holds position u's input row, C wide): thread
// (position t = blockIdx.y, channel ch): the serial sum over the taps ascending j, the input row's own value, / div
// (the host's (float)sqrt((double)(K + 1)), passed). hist NULL: p0 taken as 0 and no history (a prefill).
extern "C" __global__ void k_ink2_short_conv(const float *cw, const float *lin, float *out, const float *hist, int C,
                                             int K, int T, int p0, float div) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (ch >= C || t >= T) return;
    if (!hist) p0 = 0;
    float a = 0.0f;
    for (int j = 0; j < K; j++) {
        const int u = t - (K - 1) + j;
        if (p0 + u >= 0) {
            const float in = u >= 0 ? lin[(ulong64)u * C + ch] : hist[(ulong64)((p0 + u) % (K - 1)) * C + ch];
            a = __fadd_rn(a, __fmul_rn(cw[(ulong64)ch * K + j], in));
        }
    }
    out[(ulong64)t * C + ch] = __fdiv_rn(__fadd_rn(a, lin[(ulong64)t * C + ch]), div);
}
// ink2_conv_hist_store after the call: the last K - 1 input rows of lin [T][C] into the history
extern "C" __global__ void k_ink2_conv_store(float *hist, const float *lin, int C, int K, int T, int p0) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;   // k: the k-th of the rows stored
    const int u0 = T - (K - 1) < 0 ? 0 : T - (K - 1), u = u0 + k;
    if (ch >= C || u >= T) return;
    hist[(ulong64)((p0 + u) % (K - 1)) * C + ch] = lin[(ulong64)u * C + ch];
}
// out = a + b over n values (the residual: the host's x[i] + res[i])
extern "C" __global__ void k_ink2_add(const float *a, const float *b, float *out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __fadd_rn(a[i], b[i]);
}
// ink2_softcap over n values in place: p_tanhf(v / cap) * cap (the head's logit softcap)
extern "C" __global__ void k_ink2_softcap(float *v, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = __fmul_rn(ink2_p_tanhf(__fdiv_rn(v[i], cap)), cap);
}
// the combination, ink2_msg_comb_multi_range: out = (1 - tanh(fa)) * x + tanh(ga) * msg, over n values
extern "C" __global__ void k_ink2_msg_comb(const float *fa, const float *ga, const float *x, const float *msg,
                                           float *out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, ink2_p_tanhf(fa[i])), x[i]), __fmul_rn(ink2_p_tanhf(ga[i]), msg[i]));
}

// Gated activation over per-column gate/up at arbitrary column strides,
// with NO weight fold (the grouped path applies selw in the scatter, like
// the CPU grouping). Same per-element arithmetic as k_silu_mul/k_gelu_mul.
// Covers gemma's fused gate_up layout (gss = uss = 2*nff, ubuf = gbuf+nff),
// where the contiguous k_silu_mul cannot run across columns.
extern "C" __global__ void k_moe_actmul_plain(float *gbuf, const float *ubuf,
                                              int nff, int gss, int uss,
                                              int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nff) return;
    float *gp = gbuf + (ulong64)blockIdx.y * gss;
    const float *up = ubuf + (ulong64)blockIdx.y * uss;
    float xg = gp[i];
    if (act == 2) {
        gp[i] = swiglu_oai(xg, up[i]);
    } else if (act == 1) {
        float t = tanhf(0.7978845608f * (xg + 0.044715f * xg * xg * xg));
        gp[i] = 0.5f * xg * (1.0f + t) * up[i];
    } else {
        gp[i] = (xg / (1.0f + expf(-xg))) * up[i];
    }
}

// strided column copy: dst[c][i] = src[c][i] (accumulator -> xb columns)
extern "C" __global__ void k_moe_copy_cols(float *dst, const float *src,
                                           int n, int ds, int ss) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[(ulong64)blockIdx.y * ds + i] = src[(ulong64)blockIdx.y * ss + i];
}

// ---------------------------------------------------------- Qwen3.5 hybrid
// The generic matvec kernels above perform every learned projection.  These
// small kernels implement only the architecture-specific stateful operators,
// keeping the runtime compact and the quantized weight support in one place.

// Qwen3.5 full-attention Q is stored head-interleaved as [Q_h, gate_h].
extern "C" __global__ void k_q35_split_q(const float *packed, float *q,
                                          float *gate, int heads, int hd,
                                          int packed_stride, int q_stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int qdim = heads * hd;
    if (i >= qdim) return;
    int h = i / hd, j = i - h * hd;
    const float *src = packed + (ulong64)blockIdx.y * packed_stride;
    q[(ulong64)blockIdx.y * q_stride + i] = src[h * 2 * hd + j];
    gate[(ulong64)blockIdx.y * q_stride + i] = src[h * 2 * hd + hd + j];
}

extern "C" __global__ void k_q35_attn_gate(float *x, const float *gate,
                                            int n, int xs, int gs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        ulong64 xo = (ulong64)blockIdx.y * xs + i;
        ulong64 go = (ulong64)blockIdx.y * gs + i;
        x[xo] *= 1.0f / (1.0f + expf(-gate[go]));
    }
}

// spark2_5's per-HEAD output gate: one sigmoid per head scales every one of
// its hd outputs, x[h*hd + d] *= sigmoid(gate[h]); the host's per-head loop
// in the attention stage, with k_q35_attn_gate's arithmetic.
extern "C" __global__ void k_head_attn_gate(float *x, const float *gate,
                                            int n, int hd, int xs, int gs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        ulong64 xo = (ulong64)blockIdx.y * xs + i;
        ulong64 go = (ulong64)blockIdx.y * gs + i / hd;
        x[xo] *= 1.0f / (1.0f + expf(-gate[go]));
    }
}

// One launch per token is intentional: convolution history is recurrent, so
// prompt columns cannot update it concurrently. Each channel is independent.
extern "C" __global__ void k_q35_conv(const float *mix, float *cv,
                                       const float *weight, float *history,
                                       int convdim, int kernel) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= convdim) return;
    int histn = kernel - 1;
    const float *cw = weight + (ulong64)c * kernel;
    float sum = cw[histn] * mix[c];
    for (int k = 0; k < histn; k++)
        sum += cw[k] * history[(ulong64)k * convdim + c];
    cv[c] = sum / (1.0f + expf(-sum));
    for (int k = 0; k + 1 < histn; k++)
        history[(ulong64)k * convdim + c] =
            history[(ulong64)(k + 1) * convdim + c];
    if (histn) history[(ulong64)(histn - 1) * convdim + c] = mix[c];
}

// One block per value head. The model geometry guarantees hv == state/key
// width. State is [head][value-column][key-row], matching the CPU reference.
//
// Each thread owns a value column and walks its key row in order, twice
// (decay and prediction, then the update and the output). The rows go through
// a shared tile Q35D_KEYS keys at a time, loaded and stored by the whole block
// with consecutive threads on consecutive keys of one row: a thread reading
// its own row straight from global memory touched a different 128-byte line
// at every step (rows lie 4 * state_dim bytes apart), and the kernel moved its
// 2 MB of Qwen3.5-4B state per call at about a tenth of an RTX 3070's
// bandwidth (82 us a call, 2026-10-21). Every element takes the same
// operations in the same order as it did, so the bits are unchanged.
extern "C" __global__ void k_q35_delta(float *cv, const float *z,
                                        const float *beta_in,
                                        const float *alpha_in,
                                        const float *dt, const float *a,
                                        const float *norm, float *state,
                                        float *out, int state_dim, int groups,
                                        int heads, float eps, int gate_sigmoid) {
    __shared__ float red[256];
    int tid = threadIdx.x, h = blockIdx.x;
    if (h >= heads) return;
    int keydim = state_dim * groups;
    int group = h % groups;
    float *q = cv + group * state_dim;
    float *k = cv + keydim + group * state_dim;
    const float *v = cv + 2 * keydim + h * state_dim;
    float *st = state + (ulong64)h * state_dim * state_dim;
    float *yo = out + h * state_dim;

    float qs = 0.0f;
    for (int i = tid; i < state_dim; i += blockDim.x) qs += q[i] * q[i];
    red[tid] = qs;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float qscale = rsqrtf(red[0] + DN_L2_EPS);
    // every thread has read red[0] before any overwrites it with its k
    // partial: without this barrier warp 0 could store its ks over the q sum
    // while another warp had yet to read it (a silent wrong q scale, found
    // 2026-10-20 while reading this kernel for a whole-tile variant)
    __syncthreads();
    float ks = 0.0f;
    for (int i = tid; i < state_dim; i += blockDim.x) ks += k[i] * k[i];
    red[tid] = ks;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float kscale = rsqrtf(red[0] + DN_L2_EPS);
    float beta = 1.0f / (1.0f + expf(-beta_in[h]));
    float av = alpha_in[h] + dt[h];
    float softplus = av > 20.0f ? av : log1pf(expf(av));
    float decay = expf(a[h] * softplus);

    // tile[c][i]: key i of the chunk for column c of the pass; the pad keeps
    // a warp's column-wise reads on 32 different banks
    __shared__ float tile[Q35D_COLS][Q35D_KEYS + 1];
    for (int j0 = 0; j0 < state_dim; j0 += Q35D_COLS) {
        int ncol = min(Q35D_COLS, state_dim - j0), j = j0 + tid;
        bool mine = tid < ncol;
        float pred = 0.0f, delta = 0.0f, y = 0.0f;
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 1 && mine) delta = (v[j] - pred) * beta;
            for (int c0 = 0; c0 < state_dim; c0 += Q35D_KEYS) {
                int nk = min(Q35D_KEYS, state_dim - c0);
                for (int e = tid; e < ncol * Q35D_KEYS; e += Q35D_COLS) {
                    int c = e / Q35D_KEYS, i = e % Q35D_KEYS;
                    if (i < nk) tile[c][i] = st[(ulong64)(j0 + c) * state_dim + c0 + i];
                }
                __syncthreads();
                if (mine) {
                    if (pass == 0)
                        for (int i = 0; i < nk; i++) {
                            float r = tile[tid][i] * decay;
                            tile[tid][i] = r;
                            pred += r * (k[c0 + i] * kscale);
                        }
                    else
                        for (int i = 0; i < nk; i++) {
                            float r = tile[tid][i] + delta * (k[c0 + i] * kscale);
                            tile[tid][i] = r;
                            y += r * (q[c0 + i] * qscale);
                        }
                }
                __syncthreads();
                for (int e = tid; e < ncol * Q35D_KEYS; e += Q35D_COLS) {
                    int c = e / Q35D_KEYS, i = e % Q35D_KEYS;
                    if (i < nk) st[(ulong64)(j0 + c) * state_dim + c0 + i] = tile[c][i];
                }
                __syncthreads();
            }
        }
        if (mine) yo[j] = y * rsqrtf((float)state_dim);
    }
    __syncthreads();
    float ss = 0.0f;
    for (int j = tid; j < state_dim; j += blockDim.x) ss += yo[j] * yo[j];
    red[tid] = ss;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float rms = rsqrtf(red[0] / state_dim + eps);
    for (int j = tid; j < state_dim; j += blockDim.x) {
        int o = h * state_dim + j;
        float zv = z[o];
        // Qwen3.5 gates the normed output with silu(z); Qwen3.8 (qwen4exp)
        // with sigmoid(z), mirroring the CPU path's one numerical difference
        float sg = 1.0f / (1.0f + expf(-zv));
        yo[j] = yo[j] * rms * norm[j] * (gate_sigmoid ? sg : zv * sg);
    }
}

// The one-token step again, with each head's value columns split over
// blocks of Q35D1_COLS (grid heads x state_dim / Q35D1_COLS): k_q35_delta
// and the one-token k_q35_delta_seq both run one block of four warps per
// head (32 blocks on Qwen3.5-4B, against an RTX 3070's 46 SMs) and spent
// about 55 us a call on 2 MB of state. Each block recomputes the head's q
// and k scales with k_q35_delta's 128-thread tree, stages its rows through a
// padded shared tile with coalesced loads and stores, and its first warp
// walks each row's keys in order with k_q35_delta's operations (k * kscale
// and q * qscale are formed once per key, the same rounded products the
// loops formed). The output RMS norm needs every column of the head, so it
// is k_q35_delta_norm, k_q35_delta's epilogue in its own launch. Together
// they give k_q35_delta's bytes. state_dim a multiple of Q35D1_COLS up to
// Q35D1_MAX_SD (the dispatch checks).
extern "C" __global__ void __launch_bounds__(128)
k_q35_delta1(const float *cv, const float *beta_in, const float *alpha_in,
             const float *dt, const float *a, float *state, float *out,
             int state_dim, int groups, int heads, float eps) {
    __shared__ float red[128];
    __shared__ float kk[Q35D1_MAX_SD], qq[Q35D1_MAX_SD];
    __shared__ float tile[Q35D1_COLS][Q35D1_MAX_SD + 1];
    int tid = threadIdx.x, h = blockIdx.x, j0 = blockIdx.y * Q35D1_COLS;
    if (h >= heads || j0 >= state_dim) return;
    int keydim = state_dim * groups;
    int group = h % groups;
    const float *q = cv + group * state_dim;
    const float *k = cv + keydim + group * state_dim;
    const float *v = cv + 2 * keydim + h * state_dim;
    float *st = state + (ulong64)h * state_dim * state_dim;
    float *yo = out + h * state_dim;

    float qs = 0.0f;
    for (int i = tid; i < state_dim; i += blockDim.x) qs += q[i] * q[i];
    red[tid] = qs;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float qscale = rsqrtf(red[0] + DN_L2_EPS);
    __syncthreads();
    float ks = 0.0f;
    for (int i = tid; i < state_dim; i += blockDim.x) ks += k[i] * k[i];
    red[tid] = ks;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float kscale = rsqrtf(red[0] + DN_L2_EPS);
    float beta = 1.0f / (1.0f + expf(-beta_in[h]));
    float av = alpha_in[h] + dt[h];
    float softplus = av > 20.0f ? av : log1pf(expf(av));
    float decay = expf(a[h] * softplus);

    for (int i = tid; i < state_dim; i += blockDim.x) {
        kk[i] = k[i] * kscale;
        qq[i] = q[i] * qscale;
    }
    for (int e = tid; e < Q35D1_COLS * state_dim; e += blockDim.x) {
        int c = e / state_dim, i = e % state_dim;
        tile[c][i] = st[(ulong64)(j0 + c) * state_dim + i];
    }
    __syncthreads();
    if (tid < Q35D1_COLS) {
        int j = j0 + tid;
        float pred = 0.0f;
        for (int i = 0; i < state_dim; i++) {
            float r = tile[tid][i] * decay;
            tile[tid][i] = r;
            pred += r * kk[i];
        }
        float delta = (v[j] - pred) * beta;
        float y = 0.0f;
        for (int i = 0; i < state_dim; i++) {
            float r = tile[tid][i] + delta * kk[i];
            tile[tid][i] = r;
            y += r * qq[i];
        }
        yo[j] = y * rsqrtf((float)state_dim);
    }
    __syncthreads();
    for (int e = tid; e < Q35D1_COLS * state_dim; e += blockDim.x) {
        int c = e / state_dim, i = e % state_dim;
        st[(ulong64)(j0 + c) * state_dim + i] = tile[c][i];
    }
}

// k_q35_delta's epilogue for k_q35_delta1: the head's output RMS norm (the
// same 128-thread tree over yo[j] * yo[j]) and the silu / sigmoid gate.
extern "C" __global__ void __launch_bounds__(128)
k_q35_delta_norm(const float *z, const float *norm, float *out, int state_dim,
                 int heads, float eps, int gate_sigmoid) {
    __shared__ float red[128];
    int tid = threadIdx.x, h = blockIdx.x;
    if (h >= heads) return;
    float *yo = out + h * state_dim;
    float ss = 0.0f;
    for (int j = tid; j < state_dim; j += blockDim.x) ss += yo[j] * yo[j];
    red[tid] = ss;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float rms = rsqrtf(red[0] / state_dim + eps);
    for (int j = tid; j < state_dim; j += blockDim.x) {
        int o = h * state_dim + j;
        float zv = z[o];
        float sg = 1.0f / (1.0f + expf(-zv));
        yo[j] = yo[j] * rms * norm[j] * (gate_sigmoid ? sg : zv * sg);
    }
}

// ---- qwen4exp hyper-connections (CPU twins: hc_mix / hc_combine in model.c)
// Grouped RMSNorm: row r of x is `groups` streams of n values, each normed
// over its own n and scaled by that stream's gamma slice (w has groups*n).
// One block per (stream, row).
extern "C" __global__ void k_rmsnorm_grouped(const float *x, float *y, const float *w,
                                             int n, int groups, float eps, int xs, int ys) {
    __shared__ float red[256];
    int tid = threadIdx.x, tpg = blockDim.x, c = blockIdx.x;
    x += (ulong64)blockIdx.y * xs + (ulong64)c * n;
    y += (ulong64)blockIdx.y * ys + (ulong64)c * n;
    w += (ulong64)c * n;
    float s = 0;
    for (int i = tid; i < n; i += tpg) s += x[i] * x[i];
    red[tid] = s;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float r = rsqrtf(red[0] / n + eps);
    for (int i = tid; i < n; i += tpg) y[i] = x[i] * r * w[i];
}

// NextN/MTP head input per stream: cat[row*hc + c] = [en[row] ; hn[row][c]],
// the concat graph_mtp feeds eh_proj for every hyper-connection stream
// (CPU mtp_run builds the same rows on the host).
extern "C" __global__ void k_mtp_cat(const float *en, const float *hn, float *cat,
                                     int E, int hc) {
    int row = blockIdx.y, c = blockIdx.x;
    const float *e = en + (ulong64)row * E;
    const float *h = hn + (ulong64)row * hc * E + (ulong64)c * E;
    float *o = cat + ((ulong64)row * hc + c) * 2 * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) { o[i] = e[i]; o[E + i] = h[i]; }
}

// x[row][i] = silu(x[row][i] * s), the mixer's low-rank activation (CPU silu_f
// with its -80 cutoff: exp(80+) is inf there and g/(1+inf) is 0 here as well).
extern "C" __global__ void k_silu_scale(float *x, float s, int n, int xs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float *xr = x + (ulong64)blockIdx.y * xs;
    float g = xr[i] * s;
    xr[i] = g < -80.0f ? 0.0f : g / (1.0f + expf(-g));
}

// shared expert: y[row][i] += sigmoid(glogit[row]) * v[row][i] (the CPU's
// shexp_add tail; glogit is the 1-wide ffn_gate_inp_shexp projection)
extern "C" __global__ void k_axpy_sigmoid(float *y, const float *v, const float *glogit,
                                          int n, int ys, int vs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gsig = 1.0f / (1.0f + expf(-glogit[blockIdx.y]));
    y[(ulong64)blockIdx.y * ys + i] += gsig * v[(ulong64)blockIdx.y * vs + i];
}

// mixed[row][i] = mean over streams c of xn[row][c*n+i] * sigmoid(gate[row][c*n+i]).
// sigmoid as 1/(1+exp(-g)): exp overflow gives 1/inf = 0 and underflow gives
// exactly 1 in IEEE float, the values the CPU's guarded sigmoid_f returns.
extern "C" __global__ void k_hc_gate_mean(const float *xn, const float *gate, float *mixed,
                                          int n, int groups, int xs, int ms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float *xr = xn + (ulong64)blockIdx.y * xs;
    const float *gr = gate + (ulong64)blockIdx.y * xs;
    float acc = 0.0f;
    for (int c = 0; c < groups; c++) {
        float gv = gr[(ulong64)c * n + i];
        acc += xr[(ulong64)c * n + i] * (1.0f / (1.0f + expf(-gv)));
    }
    mixed[(ulong64)blockIdx.y * ms + i] = acc * (1.0f / (float)groups);
}

// x[row][c*n+i] += 2*sigmoid(inject[row][c]/groups) * out[row][i], every stream.
extern "C" __global__ void k_hc_combine(float *x, const float *out, const float *inject,
                                        int n, int groups, int xs, int os) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float *xr = x + (ulong64)blockIdx.y * xs;
    float ov = out[(ulong64)blockIdx.y * os + i];
    const float *inj = inject + (ulong64)blockIdx.y * groups;
    float inv = 1.0f / (float)groups;
    for (int c = 0; c < groups; c++) {
        float w = 2.0f / (1.0f + expf(-inj[c] * inv));
        xr[(ulong64)c * n + i] += w * ov;
    }
}

// Apertus ungated activation, matching model.h:xielu(). `an` and `ap` are
// already the effective softplus-transformed parameters from model_load.
// Kept after the existing kernels so adding it does not renumber their PTX
// labels and obscure review of the generated header.
extern "C" __global__ void k_xielu(float *x, int n, float an, float ap,
                                    float b, float eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        if (v > 0.0f) {
            x[i] = ap * v * v + b * v;
        } else {
            float mn = v < eps ? v : eps;
            x[i] = (expm1f(mn) - v) * an + b * v;
        }
    }
}
// --------------------------------------------- tensor-core Q6_K prefill GEMM
//
// The 2026-08-08 profile said prefill is 42.7% k_gemm_q4_K_tc, 30.2% k_attn
// and 26.0% the scalar Q6_K prefill GEMM -- and q6_K had NO tensor-core
// variant at all, so
// `attn_v` and `ffn_down` in every Q4_K_M file (40% of GEMM calls) ran the
// scalar path.
//
// Same structure as k_gemm_q4_K_tc: the block dequantizes a 64-row x 128-K
// fp16 weight tile once, its four warps' MMAs share it, and the epilogue tile
// aliases the weight tile to stay under the 48 KB shared cap.
//
// Only the unpacking differs, and it is taken verbatim from the scalar Q6_K
// prefill GEMM (retired in R18.8.11) so the
// arithmetic matches the scalar path element for element -- including the
// INTEGER `sc * q` before the float multiply:
//
//   ql = blk + half*64, qh = blk + 128 + half*32,
//   sc = (int8*)(blk+192) + half*8, d = f16(blk+208)
//   K = half*128 + l      : (ql[l]    & 0xF) | ((qh[l]>>0 & 3)<<4) - 32, sc[0+is]
//   K = half*128 + l + 32 : (ql[l+32] & 0xF) | ((qh[l]>>2 & 3)<<4) - 32, sc[2+is]
//   K = half*128 + l + 64 : (ql[l]     >> 4) | ((qh[l]>>4 & 3)<<4) - 32, sc[4+is]
//   K = half*128 + l + 96 : (ql[l+32]  >> 4) | ((qh[l]>>6 & 3)<<4) - 32, sc[6+is]
//   is = l >> 4
//
// A thread stages 64 consecutive K of one row, so sseg 0 covers the first two
// quarters of the 128-K half and sseg 1 the last two.
//
// Not bit-identical to the scalar Q6_K prefill GEMM by construction (the
// weight is dequantized
// before the multiply and the sum is reassociated into 8-element matrix
// steps), exactly like the q4_K tensor-core path, so it answers to the same
// tolerance gate.

extern "C" __global__ void k_gemm_q6_K_tc(MV_PARAMS, const float *xsc) {
    using namespace nvcuda::wmma;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const unsigned row0 = blockIdx.x * TC_ROWS;
    __shared__ __align__(32) __half sh_w[TC_ROWS * TC_KP];
    __shared__ __align__(32) __half sh_x[TC_N * TC_KP];
    float *sh_c = (float *)sh_w;

    fragment<matrix_a, 16, 16, 16, __half, row_major> fa;
    fragment<matrix_b, 16, 16, 16, __half, col_major> fb;
    fragment<accumulator, 16, 16, 16, float> fc[TC_N / 16];
    #pragma unroll
    for (int n = 0; n < TC_N / 16; n++) fill_fragment(fc[n], 0.0f);

    int nb = a.n_in / 256;
    int srow = tid >> 1, sseg = tid & 1;

    for (int b = 0; b < nb; b++) {
        #pragma unroll
        for (int koff = 0; koff < 256; koff += TC_K) {
            {   // ---- stage weights: 64 rows x 128 K, dequantized once ----
                unsigned gr = row0 + srow;
                __half *dst = sh_w + srow * TC_KP + sseg * 64;
                if (gr < (unsigned)a.n_out) {
                    const uchar *blk = wb + a.w_off +
                                       (ulong64)gr * nb * 210 + (ulong64)b * 210;
                    const int half_ = koff >> 7;          // 0 or 1
                    const uchar *ql = blk + half_ * 64;
                    const uchar *qh = blk + 128 + half_ * 32;
                    const signed char *sc =
                        (const signed char *)(blk + 192) + half_ * 8;
                    float d = f16f(blk + 208);
                    // sseg 0 -> quarters 0,1 (low nibbles, qh shifts 0,2)
                    // sseg 1 -> quarters 2,3 (high nibbles, qh shifts 4,6)
                    const int shA = sseg * 4 + 0, shB = sseg * 4 + 2;
                    const int scA = sseg * 4 + 0, scB = sseg * 4 + 2;
                    #pragma unroll
                    for (int l = 0; l < 32; l++) {
                        int is = l >> 4;
                        uchar a0 = ql[l], b0 = ql[l + 32], h = qh[l];
                        int qa = (int)((sseg ? (a0 >> 4) : (a0 & 0xF))
                                       | (((h >> shA) & 3) << 4)) - 32;
                        int qb = (int)((sseg ? (b0 >> 4) : (b0 & 0xF))
                                       | (((h >> shB) & 3) << 4)) - 32;
                        dst[l]      = __float2half(d * (float)(sc[scA + is] * qa));
                        dst[l + 32] = __float2half(d * (float)(sc[scB + is] * qb));
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 64; e++) dst[e] = __float2half(0.0f);
                }
            }
            {   // ---- stage activations: 128 K x TC_N tokens, each column
                //      scaled to fp16's range (see k_gemm_q4_K_tc) ----
                int col = tid / 2, part = tid % 2;
                __half *dst = sh_x + col * TC_KP + part * 64;
                if (col < a.batch) {
                    const float xinv = 16384.0f / xsc[col];
                    const float *xg = x + (ulong64)col * a.xs + b * 256 + koff
                                      + part * 64;
                    #pragma unroll
                    for (int v = 0; v < 16; v++) {
                        float4 xv = *(const float4 *)(xg + v * 4);
                        dst[v * 4 + 0] = __float2half(xv.x * xinv);
                        dst[v * 4 + 1] = __float2half(xv.y * xinv);
                        dst[v * 4 + 2] = __float2half(xv.z * xinv);
                        dst[v * 4 + 3] = __float2half(xv.w * xinv);
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 64; e++) dst[e] = __float2half(0.0f);
                }
            }
            __syncthreads();
            const __half *wt = sh_w + warp * 16 * TC_KP;
            #pragma unroll
            for (int k = 0; k < TC_K; k += 16) {
                load_matrix_sync(fa, wt + k, TC_KP);
                #pragma unroll
                for (int n = 0; n < TC_N / 16; n++) {
                    load_matrix_sync(fb, sh_x + n * 16 * TC_KP + k, TC_KP);
                    mma_sync(fc[n], fa, fb, fc[n]);
                }
            }
            __syncthreads();
        }
    }

    __syncthreads();
    #pragma unroll
    for (int n = 0; n < TC_N / 16; n++)
        store_matrix_sync(sh_c + warp * 16 * TC_N + n * 16, fc[n], TC_N,
                          mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < TC_ROWS * TC_N; idx += blockDim.x) {
        int rr = idx / TC_N, tt = idx % TC_N;
        unsigned gr = row0 + rr;
        if (gr < (unsigned)a.n_out && tt < a.batch) {
            float r = sh_c[idx] * (xsc[tt] * (1.0f / 16384.0f));
            y[(ulong64)tt * a.ys + gr] = a.has_bias ? r + bias[gr] : r;
        }
    }
}

// ==========================================================================
// Mamba-2 selective SSD scan (granitehybrid / nemotron_h) — decode + prefill.
// Per-token kernels launched in sequence by gpu_mamba2_recurrent (cuda.c),
// which loops tokens on the host. The conv ring and the SSD state are
// persistent device buffers updated in place, so an eager decode continues
// bit-for-bit like the CPU serial core (model.c: mamba2_ssd_core_serial):
//   conv1d over [x,B,C] + bias + silu ; h_t = exp(dt*A)*h + (dt*B)*x_t ;
//   y = C*h + D*x ; then silu(z) gate + grouped RMSNormGated.
// B/C are shared across a group of n_head/n_group heads (g = h / (nh/ng)).
// ==========================================================================

// Phase 1: causal depthwise conv1d for token t, then bias + silu, then advance
// the conv ring (drop the oldest column, append this token's PRE-conv input).
// grid = ceil(conv_dim/256), block 256; one thread per channel c. Weight row c
// is [conv_kernel] floats; tap histn multiplies the current input (llama concats
// the ring BEFORE the new column). Only thread c touches ring column c.
extern "C" __global__ void k_mamba2_conv(
        const float *proj, float *xBC, const float *conv_w, const float *conv_b,
        float *ring, int conv_dim, int inner, int d_in_proj,
        int conv_kernel, int histn, int t) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const float *cw = conv_w + (size_t)c * conv_kernel;
    float cur = proj[(size_t)t * d_in_proj + inner + c];
    float sum = conv_b[c] + cw[histn] * cur;
    for (int k = 0; k < histn; k++)
        sum += cw[k] * ring[(size_t)k * conv_dim + c];
    xBC[(size_t)t * conv_dim + c] = sum / (1.0f + expf(-sum));   // silu
    for (int k = 0; k < histn - 1; k++)                          // shift ring left
        ring[(size_t)k * conv_dim + c] = ring[(size_t)(k + 1) * conv_dim + c];
    if (histn) ring[(size_t)(histn - 1) * conv_dim + c] = cur;   // append current
}

// Phase 2: SSD recurrence for token t. grid = n_head blocks (blockIdx.x = h),
// block = head_dim threads (threadIdx.x = p). Each (h,p) sweeps d_state
// sequentially in the SAME order as the CPU inner loop, so the float rounding
// matches. dt/A/D are per head; B/C are per group g = h/gsz.
extern "C" __global__ void k_mamba2_ssd(
        const float *xBC, const float *proj, const float *A, const float *dt_b,
        const float *D, const float *state_in, float *state, float *y,
        int inner, int hd, int ds, int ng, int gsz, int conv_dim,
        int d_in_proj, int t) {
    int h = blockIdx.x;
    int p = threadIdx.x;
    if (p >= hd) return;
    int g = h / gsz;
    float dtr = proj[(size_t)t * d_in_proj + inner + conv_dim + h] + dt_b[h];
    float dt = dtr > 20.0f ? dtr : logf(1.0f + expf(dtr));       // softplus_f32
    float dA = expf(dt * A[h]);
    const float *xrow = xBC + (size_t)t * conv_dim;
    const float *Bg = xrow + inner + (size_t)g * ds;
    const float *Cg = xrow + inner + (size_t)ng * ds + (size_t)g * ds;
    float x = xrow[(size_t)h * hd + p];
    float x_dt = x * dt;
    // the row is read from state_in and written to state (the other half of
    // the double-buffered fold, or the same row on a forward's later tiles)
    const float *si = state_in + ((size_t)h * hd + p) * ds;
    float *sp = state + ((size_t)h * hd + p) * ds;
    float sumf = 0.0f;
    for (int j = 0; j < ds; j++) {
        float s = si[j] * dA + Bg[j] * x_dt;
        sumf += s * Cg[j];
        sp[j] = s;
    }
    y[(size_t)t * inner + (size_t)h * hd + p] = sumf + D[h] * x;
}

// Phase 3: gate by silu(z) then grouped RMS norm (Mamba-2 RMSNormGated) for
// token t + blockIdx.y. grid = n_group blocks (blockIdx.x = group) by one row
// per token (a single token's launch has one row), block 256. The group's
// per_g = inner/n_group activations are gated then normalized together; the
// gate is elementwise so restricting it to the group's slice is exact. Sum of
// squares is accumulated in double, matching the CPU norm (tree order differs).
// A token's arithmetic does not depend on the row it is launched in.
extern "C" __global__ void k_mamba2_gate_norm(
        const float *proj, float *y, const float *gnorm_w,
        int inner, int ng, int per_g, float eps, int d_in_proj, int t) {
    t += (int)blockIdx.y;
    int gidx = blockIdx.x;
    int tid = threadIdx.x, blk = blockDim.x;
    const float *zg = proj + (size_t)t * d_in_proj + (size_t)gidx * per_g;
    float *yg = y + (size_t)t * inner + (size_t)gidx * per_g;
    const float *wg = gnorm_w + (size_t)gidx * per_g;
    for (int i = tid; i < per_g; i += blk) {                     // gate: y *= silu(z)
        float zz = zg[i];
        yg[i] *= zz / (1.0f + expf(-zz));
    }
    __syncthreads();
    double part = 0.0;
    for (int i = tid; i < per_g; i += blk)
        part += (double)yg[i] * (double)yg[i];
    __shared__ double red[256];
    red[tid] = part;
    __syncthreads();
    for (int s = blk >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float mean = (float)(red[0] / per_g);
    float scale = 1.0f / sqrtf(mean + eps);
    __syncthreads();
    for (int i = tid; i < per_g; i += blk)
        yg[i] = yg[i] * scale * wg[i];
}

// gate-less squared-ReLU FFN activation (nemotron_h): x = relu(x)^2 in place.
extern "C" __global__ void k_relu2(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r = x[i] > 0.0f ? x[i] : 0.0f;
    x[i] = r * r;
}

// ------------------------------------------- pipelined tensor-core GEMM (TC2)
// C1 of the performance campaign (RUNNER_CUDA_TC2, see enc_mv in cuda.c).
// The same numerical class as the TC kernels above, built for throughput:
//
//   operands  every weight element is dequantized by the arithmetic the TC
//             kernel of its type uses, every activation is
//             half(x * 16384 / max|x|) of its column (k_x_half_scaled, run
//             once per GEMM input instead of once per row block), and the
//             products accumulate in fp32. Only the order of the fp32 sums
//             differs from the TC kernels, so the obligation is theirs:
//             tolerance (test-tc-tol), with RUNNER_CUDA_TC2=0 restoring them.
//   tiles     a block owns 128 rows x 64 token columns, its eight warps
//             32 x 32 each, and walks K in stages of 64. Two stages of
//             shared tiles alternate: while the warps multiply stage s, the
//             raw bytes of stage s + 1 are already in registers (loaded
//             before the multiplies), and are converted into the other
//             buffer after them, so the global load latency hides under the
//             tensor work. Rows are padded by 8 halves so ldmatrix and the
//             staging stores are free of bank conflicts.
//   mma       mma.sync m16n8k8 (f16 in, f32 accumulate) with ldmatrix,
//             both available on the compute_75 target the PTX is built for.
//
// The design follows the published register-prefetch double-buffered GEMMs
// for Turing-class tensor cores (no cp.async before compute_80); the
// layouts, the dequantization and the epilogue are this file's own.
#include "kernels_tc2.cuh"

// The scaled fp16 activations of a GEMM input: xh[c][k] =
// half(x[c * xs + k] * (16384 / xsc[c])), the TC kernels' staging value.
// grid (ceil(n_in / 256), batch), 256 threads.
extern "C" __global__ void k_x_half_scaled(const float *x, const float *xsc, __half *xh,
                                           int n_in, int xs, int batch) {
    int c = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= batch || k >= n_in) return;
    const float xinv = 16384.0f / xsc[c];
    xh[(ulong64)c * n_in + k] = __float2half(x[(ulong64)c * xs + k] * xinv);
}

#include "kernels_tc2_iq.cuh"
#include "kernels_tc2_kq.cuh"

// the activations arrive pre-scaled in half (k_x_half_scaled), so the
// kernel's x parameter is that buffer
extern "C" __global__ void __launch_bounds__(256)
k_gemm2_q4_K(const uchar *wb, const __half *xh, float *y, mv_args a, const float *bias,
             const float *xsc) {
    gemm2_body<G2Q4K>(wb, xh, y, a, bias, xsc);
}
extern "C" __global__ void __launch_bounds__(256)
k_gemm2_q6_K(const uchar *wb, const __half *xh, float *y, mv_args a, const float *bias,
             const float *xsc) {
    gemm2_body<G2Q6K>(wb, xh, y, a, bias, xsc);
}
extern "C" __global__ void __launch_bounds__(256)
k_gemm2_q8_0(const uchar *wb, const __half *xh, float *y, mv_args a, const float *bias,
             const float *xsc) {
    gemm2_body<G2Q80>(wb, xh, y, a, bias, xsc);
}
extern "C" __global__ void __launch_bounds__(256)
k_gemm2_q4_0(const uchar *wb, const __half *xh, float *y, mv_args a, const float *bias,
             const float *xsc) {
    gemm2_body<G2Q40>(wb, xh, y, a, bias, xsc);
}

// ------------------------------------------ grouped decode attention (C2)
// RUNNER_CUDA_ATTN_DEC (cuda.c tile_attn, tn == 1). k_attn_dec gives each
// QUERY head its own blocks, and every one of them reads the whole K and V
// of its KV head from global memory: a model with G query heads per KV head
// reads the cache G times per token (8 on Qwen2.5-3B, where decode at a 16K
// context fell to 17% of another engine's rate in the 2026-10-20 baseline).
// This kernel gives one block a KV head and a slice of the positions, stages
// each tile of TK cache rows once in shared memory (the cache's own bytes),
// and serves all G query heads from it. One pass over the slice (R3.29; it
// was two, a max-only pass over K and then K again with V, so a token read K
// twice): each tile's K and V rows staged together, every score through the
// unchanged kv_dot, a running maximum per head, the tile's expf(s - max)
// against it and the sum and weighted V (kv_pair) rescaled by
// expf(old - new) where the maximum rises. It writes k_attn_dec's partial
// (un-normalised V, max, sum) per head, so the merge is k_attn_dec's
// arithmetic over AD_SPLITS slices.
// Determinism: for a given geometry (head_dim, G, cache kinds) and position
// the slice bounds, the tile order, the warp butterflies and the rescale
// sequence are all fixed, so a decode is the same bytes run to run
// (tests/test_attn_dec_repeat.py holds that at two depths). The rescale
// changes the order against the two-pass kernel, so its float32-reference
// row is its own (docs/compat-reports/r3.29-*).
// Splits: AD_SPLITS is fixed (the decode graph's grid must not depend on the
// position), the slice length computed on the device from pos as before.
// Obligation: k_attn_dec's (deterministic within the route; the slice and
// reduction grouping differ, so token-identical to the CPU scalar route and
// gated empirically, not bit-identical to k_attn_dec).
#define AD_SPLITS 32
#define AD_TK 32
#define AD_THREADS 256
#define AD_GMAX 8   // query heads per block subgroup; G > AD_GMAX tiles across ceil(G / AD_GMAX) blocks per KV head

// The body for one query column: q, the cache pair, part and pos are that
// column's own, so k_attn_dec_gqa (the solo decode) and k_attn_dec_gqa_seq
// (the decode microbatch, one column per sequence) run the same arithmetic.
template <bool TREE = false>
__device__ __forceinline__ void
attn_dec_gqa_body(const float *q, const unsigned char *kc, const unsigned char *vc,
                  float *part, const attn_args &a, const int pos,
                  const tree_anc_map &tm = { 0, 0ULL }) {
    extern __shared__ float ad_sm[];
    const int G_full = a.n_head / a.n_head_kv;
    const int ngh = (G_full + AD_GMAX - 1) / AD_GMAX;
    const int kvh = (int)blockIdx.x / ngh, hg = (int)blockIdx.x % ngh;
    const int sp = blockIdx.y, tid = threadIdx.x;
    const int hd = a.head_dim, h0 = kvh * G_full + hg * AD_GMAX;
    const int G = G_full - hg * AD_GMAX < AD_GMAX ? G_full - hg * AD_GMAX : AD_GMAX;
    const int kv_dim = a.n_head_kv * hd;
    const ulong64 row_b = KV_ROW_BYTES(kv_dim, a.q8), row_v = KV_ROW_BYTES(kv_dim, a.vq8);
    const ulong64 base = a.l_off + kv_head_off(kvh, hd, a.q8);
    const ulong64 base_v = a.v_off + kv_head_off(kvh, hd, a.vq8);
    const int kbytes = (int)KV_ROW_BYTES(hd, a.q8), vbytes = (int)KV_ROW_BYTES(hd, a.vq8);
    const int kws = ((kbytes + 3) / 4) | 1, vws = ((vbytes + 3) / 4) | 1;
    const int bws = kws > vws ? kws : vws;
    int t0 = 0;
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1;
    const int total = pos + 1 - t0;
    // whole AD_TK tiles per slice: a short context then fills a few splits
    // with full tiles (the rest take the empty-slice exit below) instead of
    // giving all AD_SPLITS blocks a few rows each of a mostly idle tile
    int slice = (total + AD_SPLITS - 1) / AD_SPLITS;
    slice = (slice + AD_TK - 1) / AD_TK * AD_TK;
    const int s0 = t0 + sp * slice;
    int s1 = s0 + slice;
    if (s1 > pos + 1) s1 = pos + 1;
    if (s0 >= s1) {                      // empty slice: the merge's sentinel
        if (tid < G) {
            float *P = part + ((ulong64)(h0 + tid) * AD_SPLITS + sp) * (hd + 2);
            P[hd] = -1e30f;
            P[hd + 1] = 0.0f;
        }
        return;
    }
    // Q rows at a stride of hd + 4 floats, so a 16-byte-aligned row reads as
    // float4 (R3.29.1); every lane of a warp reads its head's row at once,
    // a broadcast, so the stride needs no bank padding
    const int QL = hd + 4;
    float *Q = ad_sm;                                   // [G][QL]
    unsigned *Ks = (unsigned *)(Q + AD_GMAX * QL);      // [AD_TK][bws]
    unsigned *Vs = Ks + AD_TK * bws;                    // [AD_TK][bws]
    float *Pr = (float *)(Vs + AD_TK * bws);            // [G][AD_TK]
    float *corr = Pr + AD_GMAX * AD_TK;                 // [G] this tile's rescale
    for (int i = tid; i < G * hd; i += AD_THREADS) {
        int g = i / hd, d = i - g * hd;
        Q[g * QL + d] = q[(ulong64)(h0 + g) * hd + d];
    }
    auto stage = [&](unsigned *dst, const unsigned char *cache, ulong64 b0, ulong64 rb, int nbytes,
                     int kt) {
        // words only for a word-aligned slice of whole words (see attn_tile_body)
        if (((b0 | rb | (ulong64)nbytes) & 3) == 0) {
            int nw = nbytes / 4;
            for (int i = tid; i < AD_TK * nw; i += AD_THREADS) {
                int k = i / nw, w = i - k * nw, t = kt + k;
                dst[k * bws + w] = t < s1 ? *(const unsigned *)(cache + b0 + kv_slot_t<TREE>(t, a.ring, tm) * rb + (ulong64)w * 4)
                                          : 0u;
            }
        } else {
            for (int i = tid; i < AD_TK * nbytes; i += AD_THREADS) {
                int k = i / nbytes, c = i - k * nbytes, t = kt + k;
                ((unsigned char *)(dst + k * bws))[c] = t < s1 ? cache[b0 + kv_slot_t<TREE>(t, a.ring, tm) * rb + (ulong64)c] : 0;
            }
        }
    };
    // One pass over the slice (R3.29), K and V of a tile staged together: a
    // running max per head, each tile's probabilities taken against it and
    // the sums and value accumulators rescaled by exp(old - new) where it
    // rises. Score mapping: warp g is head g, lane k is the tile's key k
    // (AD_TK is the warp width), so a tile's max and sum are a fixed
    // butterfly over the warp; the merge reads the same (max, sum, weighted
    // V) partials as before.
    const int sg = tid / AD_TK, sk = tid - sg * AD_TK;
    const int P2 = hd / 2;
    // fp16 rows of whole 64-element groups, 16-byte aligned: the tile moves
    // as 16-byte chunks, the next tile's loaded into registers while this one
    // computes, and chunk c of row k is stored at c ^ (k & 7), so the chunk
    // stores, the per-key score reads and the value reads each cover all
    // banks. The values read are the same, so the arithmetic is unchanged.
    const bool fast = !a.q8 && !a.vq8 && hd % 64 == 0 &&
                      ((base | row_b | base_v | row_v) & 15) == 0;
    const int nc = hd / 8, nch = AD_TK * nc;            // chunks a row, a tile
    uint4 kr[4], vr[4];
    auto fetch = [&](int kt) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * AD_THREADS;
            if (i >= nch) break;
            const int k = i / nc, c = i - k * nc, t = kt + k;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            const ulong64 slot = t < s1 ? kv_slot_t<TREE>(t, a.ring, tm) : 0;
            kr[j] = t < s1 ? *(const uint4 *)(kc + base + slot * row_b + (ulong64)c * 16) : z;
            vr[j] = t < s1 ? *(const uint4 *)(vc + base_v + slot * row_v + (ulong64)c * 16) : z;
        }
    };
    auto put = [&]() {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * AD_THREADS;
            if (i >= nch) break;
            const int k = i / nc, c = i - k * nc, at = k * nc + (c ^ (k & 7));
            ((uint4 *)Ks)[at] = kr[j];
            ((uint4 *)Vs)[at] = vr[j];
        }
    };
    if (fast) fetch(s0);
    float2 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[j] = make_float2(0.0f, 0.0f);
    float mrun = -1e30f, sum = 0.0f;
    for (int kt = s0; kt < s1; kt += AD_TK) {
        __syncthreads();                                // the last tile's K, V and Pr are read
        if (fast) {
            put();
            if (kt + AD_TK < s1) fetch(kt + AD_TK);
        } else {
            stage(Ks, kc, base, row_b, kbytes, kt);
            stage(Vs, vc, base_v, row_v, vbytes, kt);
        }
        __syncthreads();
        if (sg < G) {
            const bool live = kt + sk < s1;
            float sc = -1e30f;
            if (live && fast) {
                // kv_dot's fp16 arithmetic in its order, read through the
                // swizzle, the chunk's eight Q values as two float4
                const uint4 *r = (const uint4 *)Ks + sk * nc;
                const float4 *q4 = (const float4 *)(Q + sg * QL);
                float d = 0;
                for (int c = 0; c < nc; c++) {
                    const uint4 u = r[c ^ (sk & 7)];
                    const __half2 *h2 = (const __half2 *)&u;
                    const float4 qa = q4[2 * c], qb = q4[2 * c + 1];
                    const float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float2 kf = __half22float2(h2[e]);
                        d += qv[2 * e] * kf.x + qv[2 * e + 1] * kf.y;
                    }
                }
                sc = d * a.scale;
            } else if (live) {
                sc = kv_dot((const unsigned char *)(Ks + sk * bws), Q + sg * QL, hd, a.q8) * a.scale;
            }
            float tm = sc;
            for (int off = AD_TK / 2; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
            const float mnew = fmaxf(mrun, tm);
            const float c = expf(mrun - mnew);
            const float pv = live ? expf(sc - mnew) : 0.0f;
            float ts = pv;
            for (int off = AD_TK / 2; off > 0; off >>= 1) ts += __shfl_xor_sync(0xffffffffu, ts, off);
            sum = sum * c + ts;
            mrun = mnew;
            Pr[sg * AD_TK + sk] = pv;
            if (sk == 0) corr[sg] = c;
        }
        __syncthreads();
        if (fast && AD_THREADS % P2 == 0) {
            // every column a thread owns has the same pair i2 (the stride
            // AD_THREADS is a whole number of rows), so each V pair is read
            // once for all of them and the probabilities four keys at a
            // time; each output adds the same terms in the same order
            const int i2 = tid % P2;
            int gj[4], nj = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int idx = tid + j * AD_THREADS;
                gj[j] = idx / P2;
                if (idx < G * P2) nj = j + 1;
            }
            float2 o[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float c = j < nj ? corr[gj[j]] : 0.0f;
                o[j] = make_float2(acc[j].x * c, acc[j].y * c);
            }
            for (int k = 0; k < AD_TK; k += 4) {
                float2 vf[4];
                #pragma unroll
                for (int kk = 0; kk < 4; kk++)
                    vf[kk] = __half22float2(((const __half2 *)((const uint4 *)Vs + (k + kk) * nc +
                                                              ((i2 >> 2) ^ ((k + kk) & 7))))[i2 & 3]);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= nj) break;
                    const float4 p4 = *(const float4 *)(Pr + gj[j] * AD_TK + k);
                    const float pk[4] = { p4.x, p4.y, p4.z, p4.w };
                    #pragma unroll
                    for (int kk = 0; kk < 4; kk++) {
                        o[j].x += pk[kk] * vf[kk].x;
                        o[j].y += pk[kk] * vf[kk].y;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++)
                if (j < nj) acc[j] = o[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int idx = tid + j * AD_THREADS;
                if (idx >= G * P2) break;
                int g = idx / P2, i2 = idx - g * P2;
                const float c = corr[g];
                float2 o = make_float2(acc[j].x * c, acc[j].y * c);
                for (int k = 0; k < AD_TK; k++) {
                    float pk = Pr[g * AD_TK + k];
                    float2 vf = fast ? __half22float2(((const __half2 *)((const uint4 *)Vs + k * nc +
                                                                           ((i2 >> 2) ^ (k & 7))))[i2 & 3])
                                     : kv_pair((const unsigned char *)(Vs + k * bws), i2, a.vq8);
                    o.x += pk * vf.x;
                    o.y += pk * vf.y;
                }
                acc[j] = o;
            }
        }
    }
    if (sk == 0 && sg < G) {
        float *P = part + ((ulong64)(h0 + sg) * AD_SPLITS + sp) * (hd + 2);
        P[hd] = mrun;
        P[hd + 1] = sum;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int idx = tid + j * AD_THREADS;
        if (idx >= G * P2) break;
        int g = idx / P2, i2 = idx - g * P2;
        float *P = part + ((ulong64)(h0 + g) * AD_SPLITS + sp) * (hd + 2);
        P[2 * i2] = acc[j].x;
        P[2 * i2 + 1] = acc[j].y;
    }
}

extern "C" __global__ void __launch_bounds__(AD_THREADS, 3)
k_attn_dec_gqa(const float *q, const unsigned char *kc, const unsigned char *vc,
               float *part, attn_args a, const int *posp) {
    attn_dec_gqa_body(q, kc, vc, part, a, *posp);
}

// The decode microbatch's twin (fwd_batch): grid (KV head, slice, sequence),
// each column at its own position over its own cache (posp, kcp, vcp are
// per-column arrays, as k_attn_dec_seq takes them) and its own partials, so
// every column is bitwise what k_attn_dec_gqa computes for it alone.
extern "C" __global__ void __launch_bounds__(AD_THREADS, 3)
k_attn_dec_gqa_seq(const float *q, const ulong64 *kcp, const ulong64 *vcp,
                   float *part, attn_args a, const int *posp) {
    const int tk = blockIdx.z;
    attn_dec_gqa_body(q + (ulong64)tk * a.qs, (const unsigned char *)kcp[tk],
                      (const unsigned char *)vcp[tk],
                      part + (ulong64)tk * a.n_head * AD_SPLITS * (a.head_dim + 2), a, posp[tk]);
}

extern "C" __global__ void __launch_bounds__(AD_THREADS, 3)
k_attn_dec_gqa_tree(const float *q, const ulong64 *kcp, const ulong64 *vcp,
                    float *part, attn_args a, const int *posp,
                    const unsigned *tree_mask, int pos_base) {
    const int tk = blockIdx.z;
    tree_anc_map tm = tree_make_map(pos_base, tree_mask[tk]);
    attn_dec_gqa_body<true>(q + (ulong64)tk * a.qs, (const unsigned char *)kcp[tk],
                            (const unsigned char *)vcp[tk],
                            part + (ulong64)tk * a.n_head * AD_SPLITS * (a.head_dim + 2),
                            a, posp[tk], tm);
}

// k_attn_merge over AD_SPLITS partials (its arithmetic, a different count),
// for one column's partials into that column's output
__device__ __forceinline__ void
attn_merge32_body(float *out, const float *part, const attn_args &a, const float *sinks) {
    int h = blockIdx.x;
    int tid = threadIdx.x, tpg = blockDim.x;
    int hd = a.head_dim;
    const float *base = part + (ulong64)h * AD_SPLITS * (hd + 2);
    float M = -1e30f;
    for (int sp = 0; sp < AD_SPLITS; sp++)
        M = fmaxf(M, base[sp * (hd + 2) + hd]);
    if (sinks && sinks[h] > M) M = sinks[h];
    float L = 0.f;
    for (int sp = 0; sp < AD_SPLITS; sp++) {
        float m = base[sp * (hd + 2) + hd];
        if (m <= -1e29f) continue;
        L += base[sp * (hd + 2) + hd + 1] * expf(m - M);
    }
    if (sinks) L += expf(sinks[h] - M);
    for (int i = tid; i < hd; i += tpg) {
        float acc = 0.f;
        for (int sp = 0; sp < AD_SPLITS; sp++) {
            const float *P = base + sp * (hd + 2);
            float m = P[hd];
            if (m <= -1e29f) continue;
            acc += P[i] * expf(m - M);
        }
        out[h * hd + i] = acc / L;
    }
}

extern "C" __global__ void k_attn_merge32(float *out, const float *part,
                                          attn_args a, const int *posp,
                                          const float *sinks) {
    attn_merge32_body(out, part, a, sinks);
    (void)posp;
}

// k_attn_merge32 per microbatch column: grid (n_head, sequence)
extern "C" __global__ void k_attn_merge32_seq(float *out, const float *part,
                                              attn_args a, const int *posp,
                                              const float *sinks) {
    const int tk = blockIdx.y;
    attn_merge32_body(out + (ulong64)tk * a.os,
                      part + (ulong64)tk * a.n_head * AD_SPLITS * (a.head_dim + 2), a, sinks);
    (void)posp;
}

// ---------------------------------------- the absorbed MLA decode (R3.31)
// deepseek2's absorbed form is MQA with one wide head: G query heads (16 in
// V2-Lite) share one [k_pe | latent] row per token, hd = rope + kv_lora (576),
// and V is that row's latent slice [vlo, hd): the cache keeps no V table
// (model_kv_v_shared). k_attn_dec_gqa serves at most AD_GMAX heads of
// hd <= 256, so these layers ran k_attn_dec, one block per query head, each
// reading every cached row and its V copy for itself (16 x 2,304 B a token
// at f16). Here one block reads a slice's rows once for all G heads:
// k_attn_dec_gqa's arithmetic with one staged tile instead of two (warp g
// scores head g, lane k key k, kv_dot's fp16 order; the running max per head
// and the exp(old - new) rescale), V's pairs read from the staged K row, the
// same (weighted V, max, sum) partial per head over AD_SPLITS fixed slices,
// merged by k_attn_merge32. The partial's pe slice [0, vlo) is zero: the
// output kernel (k_mla_v_absorb) reads only the latent slice.
// Determinism: as k_attn_dec_gqa's, fixed for a geometry and a position.
#define MD_THREADS 512
#define MD_GMAX 16     // query heads a block serves (G > 16: k_attn_dec)
#define MD_NJ 8        // V pairs a thread owns: G * (hd - vlo) / 2 <= MD_NJ * MD_THREADS
#define MD_KR 5        // 16-byte chunks a thread prefetches: the fast tile, hd <= 640

template <bool TREE = false>
__device__ __forceinline__ void
attn_dec_mla_body(const float *q, const unsigned char *kc, float *part,
                  const attn_args &a, const int pos, const int vlo,
                  const tree_anc_map &tm = { 0, 0ULL }) {
    extern __shared__ float md_sm[];
    const int kvh = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
    const int hd = a.head_dim, G = a.n_head / a.n_head_kv, h0 = kvh * G;
    const int kv_dim = a.n_head_kv * hd;
    const ulong64 row_b = KV_ROW_BYTES(kv_dim, a.q8);
    const ulong64 base = a.l_off + kv_head_off(kvh, hd, a.q8);
    const int kbytes = (int)KV_ROW_BYTES(hd, a.q8);
    const int bws = ((kbytes + 3) / 4) | 1;
    int t0 = 0;
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1;
    const int total = pos + 1 - t0;
    int slice = (total + AD_SPLITS - 1) / AD_SPLITS;
    slice = (slice + AD_TK - 1) / AD_TK * AD_TK;
    const int s0 = t0 + sp * slice;
    int s1 = s0 + slice;
    if (s1 > pos + 1) s1 = pos + 1;
    if (s0 >= s1) {                      // empty slice: the merge's sentinel
        if (tid < G) {
            float *P = part + ((ulong64)(h0 + tid) * AD_SPLITS + sp) * (hd + 2);
            P[hd] = -1e30f;
            P[hd + 1] = 0.0f;
        }
        return;
    }
    const int QL = hd + 4;
    float *Q = md_sm;                                   // [G][QL]
    unsigned *Ks = (unsigned *)(Q + MD_GMAX * QL);      // [AD_TK][bws], or the fast tile's chunks
    float *Pr = (float *)(Ks + AD_TK * bws);            // [G][AD_TK]
    float *corr = Pr + MD_GMAX * AD_TK;                 // [G] this tile's rescale
    for (int i = tid; i < G * hd; i += MD_THREADS) {
        int g = i / hd, d = i - g * hd;
        Q[g * QL + d] = q[(ulong64)(h0 + g) * hd + d];
    }
    const int sg = tid / AD_TK, sk = tid - sg * AD_TK;
    const int P2 = (hd - vlo) / 2, pv0 = vlo / 2;       // V's pairs: the latent slice of the row
    // k_attn_dec_gqa's fast tile: fp16 rows of whole 64-element groups,
    // 16-byte chunks, chunk c of row k at c ^ (k & 7), the next tile
    // prefetched into registers while this one computes
    const int nc = hd / 8, nch = AD_TK * nc;
    const bool fast = !a.q8 && hd % 64 == 0 && nch <= MD_KR * MD_THREADS &&
                      ((base | row_b) & 15) == 0;
    uint4 kr[MD_KR];
    auto fetch = [&](int kt) {
        #pragma unroll
        for (int j = 0; j < MD_KR; j++) {
            const int i = tid + j * MD_THREADS;
            if (i >= nch) break;
            const int k = i / nc, c = i - k * nc, t = kt + k;
            const ulong64 slot = t < s1 ? kv_slot_t<TREE>(t, a.ring, tm) : 0;
            kr[j] = t < s1 ? *(const uint4 *)(kc + base + slot * row_b + (ulong64)c * 16)
                           : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto put = [&]() {
        #pragma unroll
        for (int j = 0; j < MD_KR; j++) {
            const int i = tid + j * MD_THREADS;
            if (i >= nch) break;
            const int k = i / nc, c = i - k * nc;
            ((uint4 *)Ks)[k * nc + (c ^ (k & 7))] = kr[j];
        }
    };
    auto stage = [&](int kt) {   // k_attn_dec_gqa's stage, K only
        if (((base | row_b | (ulong64)kbytes) & 3) == 0) {
            int nw = kbytes / 4;
            for (int i = tid; i < AD_TK * nw; i += MD_THREADS) {
                int k = i / nw, w = i - k * nw, t = kt + k;
                Ks[k * bws + w] = t < s1 ? *(const unsigned *)(kc + base + kv_slot_t<TREE>(t, a.ring, tm) * row_b + (ulong64)w * 4)
                                         : 0u;
            }
        } else {
            for (int i = tid; i < AD_TK * kbytes; i += MD_THREADS) {
                int k = i / kbytes, c = i - k * kbytes, t = kt + k;
                ((unsigned char *)(Ks + k * bws))[c] = t < s1 ? kc[base + kv_slot_t<TREE>(t, a.ring, tm) * row_b + (ulong64)c] : 0;
            }
        }
    };
    // pair p of staged row k, through the fast tile's swizzle or as kv_pair
    auto vpair = [&](int k, int p) -> float2 {
        return fast ? __half22float2(((const __half2 *)((const uint4 *)Ks + k * nc + ((p >> 2) ^ (k & 7))))[p & 3])
                    : kv_pair((const unsigned char *)(Ks + k * bws), p, a.q8);
    };
    if (fast) fetch(s0);
    float2 acc[MD_NJ];
    #pragma unroll
    for (int j = 0; j < MD_NJ; j++) acc[j] = make_float2(0.0f, 0.0f);
    float mrun = -1e30f, sum = 0.0f;
    for (int kt = s0; kt < s1; kt += AD_TK) {
        __syncthreads();                                // the last tile's K and Pr are read
        if (fast) {
            put();
            if (kt + AD_TK < s1) fetch(kt + AD_TK);
        } else {
            stage(kt);
        }
        __syncthreads();
        if (sg < G) {
            const bool live = kt + sk < s1;
            float sc = -1e30f;
            if (live && fast) {
                const uint4 *r = (const uint4 *)Ks + sk * nc;
                const float4 *q4 = (const float4 *)(Q + sg * QL);
                float d = 0;
                for (int c = 0; c < nc; c++) {
                    const uint4 u = r[c ^ (sk & 7)];
                    const __half2 *h2 = (const __half2 *)&u;
                    const float4 qa = q4[2 * c], qb = q4[2 * c + 1];
                    const float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float2 kf = __half22float2(h2[e]);
                        d += qv[2 * e] * kf.x + qv[2 * e + 1] * kf.y;
                    }
                }
                sc = d * a.scale;
            } else if (live) {
                sc = kv_dot((const unsigned char *)(Ks + sk * bws), Q + sg * QL, hd, a.q8) * a.scale;
            }
            float tm = sc;
            for (int off = AD_TK / 2; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
            const float mnew = fmaxf(mrun, tm);
            const float c = expf(mrun - mnew);
            const float pv = live ? expf(sc - mnew) : 0.0f;
            float ts = pv;
            for (int off = AD_TK / 2; off > 0; off >>= 1) ts += __shfl_xor_sync(0xffffffffu, ts, off);
            sum = sum * c + ts;
            mrun = mnew;
            Pr[sg * AD_TK + sk] = pv;
            if (sk == 0) corr[sg] = c;
        }
        __syncthreads();
        if (MD_THREADS % P2 == 0) {
            // every pair a thread owns has the same i2 (the stride is a whole
            // number of heads' pairs), so each V pair is read once for all of
            // them, four keys at a time
            const int i2 = tid % P2;
            int gj[MD_NJ], nj = 0;
            #pragma unroll
            for (int j = 0; j < MD_NJ; j++) {
                int idx = tid + j * MD_THREADS;
                gj[j] = idx / P2;
                if (idx < G * P2) nj = j + 1;
            }
            float2 o[MD_NJ];
            #pragma unroll
            for (int j = 0; j < MD_NJ; j++) {
                const float c = j < nj ? corr[gj[j]] : 0.0f;
                o[j] = make_float2(acc[j].x * c, acc[j].y * c);
            }
            for (int k = 0; k < AD_TK; k += 4) {
                float2 vf[4];
                #pragma unroll
                for (int kk = 0; kk < 4; kk++) vf[kk] = vpair(k + kk, pv0 + i2);
                #pragma unroll
                for (int j = 0; j < MD_NJ; j++) {
                    if (j >= nj) break;
                    const float4 p4 = *(const float4 *)(Pr + gj[j] * AD_TK + k);
                    const float pk[4] = { p4.x, p4.y, p4.z, p4.w };
                    #pragma unroll
                    for (int kk = 0; kk < 4; kk++) {
                        o[j].x += pk[kk] * vf[kk].x;
                        o[j].y += pk[kk] * vf[kk].y;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < MD_NJ; j++)
                if (j < nj) acc[j] = o[j];
        } else {
            #pragma unroll
            for (int j = 0; j < MD_NJ; j++) {
                int idx = tid + j * MD_THREADS;
                if (idx >= G * P2) break;
                int g = idx / P2, i2 = idx - g * P2;
                const float c = corr[g];
                float2 o = make_float2(acc[j].x * c, acc[j].y * c);
                for (int k = 0; k < AD_TK; k++) {
                    float pk = Pr[g * AD_TK + k];
                    float2 vf = vpair(k, pv0 + i2);
                    o.x += pk * vf.x;
                    o.y += pk * vf.y;
                }
                acc[j] = o;
            }
        }
    }
    if (sk == 0 && sg < G) {
        float *P = part + ((ulong64)(h0 + sg) * AD_SPLITS + sp) * (hd + 2);
        P[hd] = mrun;
        P[hd + 1] = sum;
    }
    for (int i = tid; i < G * vlo; i += MD_THREADS) {   // the pe slice nothing reads
        int g = i / vlo, d = i - g * vlo;
        part[((ulong64)(h0 + g) * AD_SPLITS + sp) * (hd + 2) + d] = 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < MD_NJ; j++) {
        int idx = tid + j * MD_THREADS;
        if (idx >= G * P2) break;
        int g = idx / P2, i2 = idx - g * P2;
        float *P = part + ((ulong64)(h0 + g) * AD_SPLITS + sp) * (hd + 2);
        P[vlo + 2 * i2] = acc[j].x;
        P[vlo + 2 * i2 + 1] = acc[j].y;
    }
}

extern "C" __global__ void __launch_bounds__(MD_THREADS, 1)
k_attn_dec_mla(const float *q, const unsigned char *kc, float *part, attn_args a,
               const int *posp, int vlo) {
    attn_dec_mla_body(q, kc, part, a, *posp, vlo);
}

// the verify rows' twin (tile_attn_rows): grid (KV head, slice, column), each
// column at its own position over the one cache, into its own partials
extern "C" __global__ void __launch_bounds__(MD_THREADS, 1)
k_attn_dec_mla_seq(const float *q, const ulong64 *kcp, float *part, attn_args a,
                   const int *posp, int vlo) {
    const int tk = blockIdx.z;
    attn_dec_mla_body(q + (ulong64)tk * a.qs, (const unsigned char *)kcp[tk],
                      part + (ulong64)tk * a.n_head * AD_SPLITS * (a.head_dim + 2), a, posp[tk], vlo);
}

extern "C" __global__ void __launch_bounds__(MD_THREADS, 1)
k_attn_dec_mla_tree(const float *q, const ulong64 *kcp, float *part, attn_args a,
                    const int *posp, int vlo, const unsigned *tree_mask, int pos_base) {
    const int tk = blockIdx.z;
    tree_anc_map tm = tree_make_map(pos_base, tree_mask[tk]);
    attn_dec_mla_body<true>(q + (ulong64)tk * a.qs, (const unsigned char *)kcp[tk],
                            part + (ulong64)tk * a.n_head * AD_SPLITS * (a.head_dim + 2),
                            a, posp[tk], vlo, tm);
}
#define G2_KERNEL(NAME, F)                                                              \
extern "C" __global__ void __launch_bounds__(256)                                       \
NAME(const uchar *wb, const __half *xh, float *y, mv_args a, const float *bias,          \
     const float *xsc) {                                                                 \
    gemm2_body<F>(wb, xh, y, a, bias, xsc);                                              \
}
G2_KERNEL(k_gemm2_iq3_s, G2IQ3S)
G2_KERNEL(k_gemm2_iq3_xxs, G2IQ3XXS)
G2_KERNEL(k_gemm2_iq2_s, G2IQ2S)
G2_KERNEL(k_gemm2_iq2_xs, G2IQ2XS)
G2_KERNEL(k_gemm2_iq2_xxs, G2IQ2XXS)
G2_KERNEL(k_gemm2_iq1_s, G2IQ1S)
G2_KERNEL(k_gemm2_iq1_m, G2IQ1M)
G2_KERNEL(k_gemm2_iq4_xs, G2IQ4XS)
G2_KERNEL(k_gemm2_iq4_nl, G2IQ4NL)
G2_KERNEL(k_gemm2_q5_K, G2Q5K)
G2_KERNEL(k_gemm2_q3_K, G2Q3K)
G2_KERNEL(k_gemm2_q2_K, G2Q2K)
G2_KERNEL(k_gemm2_q4_1, G2Q41)
G2_KERNEL(k_gemm2_q5_0, G2Q50)
G2_KERNEL(k_gemm2_q5_1, G2Q51)
G2_KERNEL(k_gemm2_nvfp4, G2NV4)

// --------------------------------------- tensor-core prefill attention (C2)
// C2 step 2 (RUNNER_CUDA_ATTN_TC, tile_attn in cuda.c): k_attn_tile's two
// passes with both products on tensor cores, for fp16 caches. A block owns 64
// query rows (heads of one KV group times a strip of tokens, k_attn_tile's
// rows), four warps of 16, and walks the strip's keys in tiles of 64:
//   pass 1: S = Q K^T (mma.sync m16n8k8, f16 in, f32 accumulate), the scale,
//           the causal / sliding mask, each row's maximum;
//   pass 2: S again, p = expf(s - max) in fp32, its row sum in fp32, then
//           O += P V with P as half operands in registers (an m16n8
//           accumulator tile is exactly the A operand of the next m16n8k8,
//           so P never leaves the warp) and V read through ldmatrix.trans.
// Q is scaled by an exact power of two per row (max|q| brought to at most
// 2^14, undone on the score), so no row overflows fp16. Q and P each go in
// as two halves, hi = half(x) and lo = half(x - hi), both multiplied against
// the exact fp16 K or V: a product carries about 22 bits of the operand
// instead of 11. With one half each, Mistral-7B's long rows read further from
// the float32 reference than k_attn's (Wilcoxon p 0.014; Q alone split, p
// 0.009); with both split they do not (X23b). K and V are the fp16 cache rows
// themselves. Obligation: tolerance, like the TC GEMM: fp32 accumulation in a
// different summation order from k_attn_tile, gated by the CPU identity
// bound, the long-context greedy rows and the fp32 distance rows. Shared
// memory (dynamic, set by cuda.c): Q hi, Q lo and the K/V tile, 3 x 64 x 136
// halves, plus the row scales: AQ_SMEM = 52,480 bytes.
#define AQ_ROWS 64
#define AQ_TK   64
#define AQ_LD   (128 + 8)     // halves per staged row (head_dim <= 128, padded)
#define AQ_SMEM (3 * AQ_ROWS * AQ_LD * 2 + AQ_ROWS * 4)

extern "C" __global__ void __launch_bounds__(128)
k_attn_tc(const float *q, const unsigned char *kc, const unsigned char *vc, float *out,
          attn_args a, const int *posp, const float *sinks, int tn, int hb, int qs) {
    extern __shared__ __align__(16) unsigned char aq_dyn[];
    __half *Qs  = (__half *)aq_dyn;
    __half *Qlo = Qs + AQ_ROWS * AQ_LD;
    __half *KVs = Qlo + AQ_ROWS * AQ_LD;
    float *qscale = (float *)(KVs + AQ_TK * AQ_LD);
    const int hd = a.head_dim, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int G = a.n_head / a.n_head_kv;
    const int ngh = (G + hb - 1) / hb;
    const int kvh = blockIdx.x / ngh, hg = blockIdx.x % ngh;
    const int h0 = kvh * G + hg * hb;
    const int nh = G - hg * hb < hb ? G - hg * hb : hb;
    const int tk0 = blockIdx.y * qs;
    const int nt = tn - tk0 < qs ? tn - tk0 : qs;
    const int pos0 = *posp;
    const int kv_dim = a.n_head_kv * hd;
    const ulong64 row_b = (ulong64)kv_dim * 2;            // fp16 rows only
    const ulong64 base = a.l_off + (ulong64)kvh * hd * 2;
    const ulong64 base_v = a.v_off + (ulong64)kvh * hd * 2;

    // ---- Q rows, each scaled by an exact power of two into fp16's range ----
    for (int r = warp; r < AQ_ROWS; r += 4) {
        int hi = r / qs, ti = r - hi * qs;
        bool ok = hi < nh && ti < nt;
        const float *qr = q + (ulong64)(tk0 + ti) * a.qs + (ulong64)(h0 + hi) * hd;
        float mx = 0.0f;
        if (ok) for (int d = lane; d < hd; d += 32) mx = fmaxf(mx, fabsf(qr[d]));
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        int e = 0;
        if (mx > 0.0f) { frexpf(mx, &e); }              // mx < 2^e
        float s = mx > 0.0f ? ldexpf(1.0f, 14 - e) : 1.0f;
        if (lane == 0) qscale[r] = s;
        for (int d = lane; d < AQ_LD - 8; d += 32) {
            float v = ok && d < hd ? qr[d] * s : 0.0f;
            __half hi = __float2half(v);
            Qs[r * AQ_LD + d] = hi;
            Qlo[r * AQ_LD + d] = __float2half(v - __half2float(hi));
        }
    }
    // the warp's 16 rows: g = lane / 4 holds rows g and g + 8 of each tile
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    auto rowpos = [&](int r, int *lo, int *hi_) {
        int hi = r / qs, ti = r - hi * qs;
        bool ok = hi < nh && ti < nt;
        int pr = pos0 + tk0 + ti;
        int t0r = (a.window > 0 && pr - a.window + 1 > 0) ? pr - a.window + 1 : 0;
        *lo = ok ? t0r : 1;
        *hi_ = ok ? pr : 0;                              // empty range for unused rows
    };
    int lo0, hi0, lo1, hi1;
    rowpos(r0, &lo0, &hi0);
    rowpos(r1, &lo1, &hi1);
    const int plast = pos0 + tk0 + nt - 1;
    int klo = 0;
    if (a.window > 0) { int f = pos0 + tk0 - a.window + 1; klo = f > 0 ? f : 0; }
    const int nkh = hd / 8;      // k8 steps over head_dim
    __syncthreads();
    const float qs0 = qscale[r0], qs1 = qscale[r1];
    auto stage = [&](const unsigned char *cache, ulong64 b0, int kt) {
        // 64 rows x hd halves, 16 bytes a thread a step
        const int per_row = hd / 8;
        for (int i = tid; i < AQ_TK * per_row; i += 128) {
            int k = i / per_row, c = i - k * per_row, t = kt + k;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t <= plast) v = *(const uint4 *)(cache + b0 + kv_slot(t, a.ring) * row_b + (ulong64)c * 16);
            *(uint4 *)(KVs + k * AQ_LD + c * 8) = v;
        }
    };
    // S for this warp's 16 rows against the 64 staged keys: 8 n8 tiles
    auto scores = [&](float (&S)[8][4]) {
        #pragma unroll
        for (int j = 0; j < 8; j++) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.0f;
        for (int kk = 0; kk < nkh; kk += 2) {          // k16 per step
            unsigned qa[4], ql[4];
            g2_ldsm_x4(qa[0], qa[1], qa[2], qa[3],
                       Qs + (warp * 16 + (lane & 15)) * AQ_LD + kk * 8 + (lane >> 4) * 8);
            g2_ldsm_x4(ql[0], ql[1], ql[2], ql[3],
                       Qlo + (warp * 16 + (lane & 15)) * AQ_LD + kk * 8 + (lane >> 4) * 8);
            #pragma unroll
            for (int np = 0; np < 4; np++) {           // two n8 key tiles a load
                unsigned kb[4];
                g2_ldsm_x4(kb[0], kb[1], kb[2], kb[3],
                           KVs + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * AQ_LD
                               + kk * 8 + ((lane >> 3) & 1) * 8);
                g2_mma(S[2 * np], qa[0], qa[1], kb[0]);
                g2_mma(S[2 * np], qa[2], qa[3], kb[1]);
                g2_mma(S[2 * np], ql[0], ql[1], kb[0]);
                g2_mma(S[2 * np], ql[2], ql[3], kb[1]);
                g2_mma(S[2 * np + 1], qa[0], qa[1], kb[2]);
                g2_mma(S[2 * np + 1], qa[2], qa[3], kb[3]);
                g2_mma(S[2 * np + 1], ql[0], ql[1], kb[2]);
                g2_mma(S[2 * np + 1], ql[2], ql[3], kb[3]);
            }
        }
    };
    // ---- pass 1: row maxima ----
    float m0 = -1e30f, m1 = -1e30f;
    for (int kt = klo; kt <= plast; kt += AQ_TK) {
        __syncthreads();
        stage(kc, base, kt);
        __syncthreads();
        float S[8][4];
        scores(S);
        #pragma unroll
        for (int j = 0; j < 8; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int t = kt + j * 8 + (lane & 3) * 2 + (e & 1);
                bool top = e < 2;
                int lo = top ? lo0 : lo1, hi = top ? hi0 : hi1;
                if (t >= lo && t <= hi) {
                    float v = S[j][e] / (top ? qs0 : qs1) * a.scale;
                    if (top) m0 = fmaxf(m0, v); else m1 = fmaxf(m1, v);
                }
            }
    }
    for (int off = 1; off < 4; off <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
    }
    if (sinks) {
        int hiA = r0 / qs, hiB = r1 / qs;
        if (hiA < nh && sinks[h0 + hiA] > m0) m0 = sinks[h0 + hiA];
        if (hiB < nh && sinks[h0 + hiB] > m1) m1 = sinks[h0 + hiB];
    }
    // ---- pass 2: probabilities, sums, O = P V ----
    float O[16][4];                                     // hd / 8 n8 tiles (hd <= 128)
    #pragma unroll
    for (int j = 0; j < 16; j++) O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.0f;
    float l0 = 0.0f, l1 = 0.0f;
    for (int kt = klo; kt <= plast; kt += AQ_TK) {
        __syncthreads();
        stage(kc, base, kt);
        __syncthreads();
        float S[8][4];
        scores(S);
        unsigned pa[8][2];                              // P as A operands, one k8 key chunk each
        unsigned pl[8][2];                              // P's low halves
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float p[4];
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int t = kt + j * 8 + (lane & 3) * 2 + (e & 1);
                bool top = e < 2;
                int lo = top ? lo0 : lo1, hi = top ? hi0 : hi1;
                p[e] = (t >= lo && t <= hi)
                     ? expf(S[j][e] / (top ? qs0 : qs1) * a.scale - (top ? m0 : m1)) : 0.0f;
            }
            l0 += p[0] + p[1];
            l1 += p[2] + p[3];
            pa[j][0] = g2_pack(p[0], p[1]);
            pa[j][1] = g2_pack(p[2], p[3]);
            pl[j][0] = g2_pack(p[0] - __half2float(__float2half(p[0])),
                               p[1] - __half2float(__float2half(p[1])));
            pl[j][1] = g2_pack(p[2] - __half2float(__float2half(p[2])),
                               p[3] - __half2float(__float2half(p[3])));
        }
        __syncthreads();
        stage(vc, base_v, kt);
        __syncthreads();
        // V as B operands: ldmatrix.trans of [key][d], one k8 key chunk x
        // two n8 d tiles per load
        #pragma unroll
        for (int dp = 0; dp < 16; dp += 4) {        // compile-time trip, so O stays in registers
            if (dp >= nkh) break;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned vb[4];
                unsigned addr = (unsigned)__cvta_generic_to_shared(
                    KVs + (j * 8 + (lane & 7)) * AQ_LD + dp * 8 + (lane >> 3) * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb[0]), "=r"(vb[1]), "=r"(vb[2]), "=r"(vb[3]) : "r"(addr));
                // vb[i]: d tile dp + i (8 wide) for this key chunk; x4 covers 4 d tiles
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    if (dp + i < nkh) {
                        g2_mma(O[dp + i], pa[j][0], pa[j][1], vb[i]);
                        g2_mma(O[dp + i], pl[j][0], pl[j][1], vb[i]);
                    }
            }
        }
    }
    for (int off = 1; off < 4; off <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, off);
        l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }
    if (sinks) {
        int hiA = r0 / qs, hiB = r1 / qs;
        if (hiA < nh) l0 += expf(sinks[h0 + hiA] - m0);
        if (hiB < nh) l1 += expf(sinks[h0 + hiB] - m1);
    }
    // ---- O / sum into the row's token and head ----
    #pragma unroll
    for (int half_ = 0; half_ < 2; half_++) {
        int r = half_ ? r1 : r0;
        int hi = r / qs, ti = r - hi * qs;
        if (hi >= nh || ti >= nt) continue;
        float inv = 1.0f / (half_ ? l1 : l0);
        float *o = out + (ulong64)(tk0 + ti) * a.os + (ulong64)(h0 + hi) * hd;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            if (j >= nkh) break;
            int d = j * 8 + (lane & 3) * 2;
            o[d]     = O[j][half_ * 2 + 0] * inv;
            o[d + 1] = O[j][half_ * 2 + 1] * inv;
        }
    }
}

// ------------------------- tensor-core prefill attention, wide heads (R3.6.3.1)
// RUNNER_CUDA_ATTN_TC_WIDE (tile_attn in cuda.c): k_attn_tc's operands and
// products for head_dim 256 to 512, where k_attn_tc's per-warp O (hd / 8 n8
// tiles for a 16-row strip) does not fit in registers. A block owns 16 query
// rows (heads of one KV group times a strip of tokens, k_attn_tc's rows) and
// its four warps split head_dim in quarters: each warp takes S = Q K^T over
// its quarter (Q as two halves, as k_attn_tc), the four partials are summed
// in shared memory in warp order, so every warp holds the same S. One pass
// over the keys in tiles of 32: a running maximum per row, the tile's
// p = expf(s - max) against it, the row sum and the warp's quarter of O
// rescaled by expf(old - new) where it rises, then O += P V for the quarter
// (P as two halves, V through ldmatrix.trans). Obligation: tolerance, as
// k_attn_tc; for a geometry the tile order, the partial sums' order and the
// butterflies are fixed, so a run is the same bytes twice.
#define AW_ROWS 16
#define AW_TK   32
#define AW_SLD  (AW_TK + 4)     // floats a row of one warp's partial S
// shared: Q hi and lo (16 rows each) and one K or V tile (32 rows) of
// hd + 8 halves, the four partial S tiles, the row scales
#define AW_SMEM(hd) ((2 * AW_ROWS + AW_TK) * ((hd) + 8) * 2 + 4 * AW_ROWS * AW_SLD * 4 + AW_ROWS * 4)
//
// MLA (k_attn_tcw_mla, R3.32): deepseek2's absorbed row, one KV head of
// [k_pe vlo | latent hd - vlo] that 16 query heads share, V the latent slice
// of the same row (the one table, R3.31). S runs over the whole row in four
// hd / 4 quarters (576: 144, nine k16 steps); the staged K tile is the V
// tile, so none is staged for V; O covers the latent in four quarters of
// (hd - vlo) / 4 (512: 128) from column vlo, and the pe slice of the output
// is written as zeros, as k_attn_dec_mla writes it. With G 16 a block's 16
// rows are the 16 heads at one token: llama.cpp's mma_f16 <576, 512, 16>
// packing.

template <bool MLA>
__device__ __forceinline__ void attn_tcw_body(const float *q, const unsigned char *kc,
                                              const unsigned char *vc, float *out,
                                              const attn_args &a, const int *posp,
                                              const float *sinks, int tn, int hb, int qs,
                                              int vlo) {
    extern __shared__ __align__(16) unsigned char aw_dyn[];
    const int hd = a.head_dim, LD = hd + 8;
    __half *Qs  = (__half *)aw_dyn;
    __half *Qlo = Qs + AW_ROWS * LD;
    __half *KVs = Qlo + AW_ROWS * LD;
    float *Sp = (float *)(KVs + AW_TK * LD);             // [4 warps][16][AW_SLD]
    float *qscale = Sp + 4 * AW_ROWS * AW_SLD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int G = a.n_head / a.n_head_kv;
    const int ngh = (G + hb - 1) / hb;
    const int kvh = blockIdx.x / ngh, hg = blockIdx.x % ngh;
    const int h0 = kvh * G + hg * hb;
    const int nh = G - hg * hb < hb ? G - hg * hb : hb;
    const int tk0 = blockIdx.y * qs;
    const int nt = tn - tk0 < qs ? tn - tk0 : qs;
    const int pos0 = *posp;
    const int kv_dim = a.n_head_kv * hd;
    const ulong64 row_b = (ulong64)kv_dim * 2;            // fp16 rows only
    const ulong64 base = a.l_off + (ulong64)kvh * hd * 2;
    const ulong64 base_v = a.v_off + (ulong64)kvh * hd * 2;
    const int dq = hd / 4, d0 = warp * dq;                // this warp's quarter of S
    // and of O: the same quarter, or under MLA a quarter of the latent
    const int dv = MLA ? (hd - vlo) / 4 : dq, v0 = MLA ? vlo + warp * dv : d0, ndt = dv / 8;
    (void)sinks;                                          // cuda.c sends none here

    // ---- Q rows, each scaled by an exact power of two (k_attn_tc's) ----
    for (int r = warp; r < AW_ROWS; r += 4) {
        int hx = r / qs, ti = r - hx * qs;
        bool ok = hx < nh && ti < nt;
        const float *qr = q + (ulong64)(tk0 + ti) * a.qs + (ulong64)(h0 + hx) * hd;
        float mx = 0.0f;
        if (ok) for (int d = lane; d < hd; d += 32) mx = fmaxf(mx, fabsf(qr[d]));
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        int e = 0;
        if (mx > 0.0f) { frexpf(mx, &e); }
        float s = mx > 0.0f ? ldexpf(1.0f, 14 - e) : 1.0f;
        if (lane == 0) qscale[r] = s;
        for (int d = lane; d < hd; d += 32) {
            float v = ok ? qr[d] * s : 0.0f;
            __half h = __float2half(v);
            Qs[r * LD + d] = h;
            Qlo[r * LD + d] = __float2half(v - __half2float(h));
        }
    }
    // every warp holds all 16 rows: lane / 4 is row r0 and r0 + 8 of a tile
    const int r0 = lane >> 2, r1 = r0 + 8;
    auto rowpos = [&](int r, int *lo, int *hi_) {
        int hx = r / qs, ti = r - hx * qs;
        bool ok = hx < nh && ti < nt;
        int pr = pos0 + tk0 + ti;
        int t0r = (a.window > 0 && pr - a.window + 1 > 0) ? pr - a.window + 1 : 0;
        *lo = ok ? t0r : 1;
        *hi_ = ok ? pr : 0;                               // empty range for unused rows
    };
    int lo0, hi0, lo1, hi1;
    rowpos(r0, &lo0, &hi0);
    rowpos(r1, &lo1, &hi1);
    const int plast = pos0 + tk0 + nt - 1;
    int klo = 0;
    if (a.window > 0) { int f = pos0 + tk0 - a.window + 1; klo = f > 0 ? f : 0; }
    __syncthreads();
    const float qs0 = qscale[r0], qs1 = qscale[r1];
    auto stage = [&](const unsigned char *cache, ulong64 b0, int kt) {
        const int per_row = hd / 8;                       // 16 bytes a thread a step
        for (int i = tid; i < AW_TK * per_row; i += 128) {
            int k = i / per_row, c = i - k * per_row, t = kt + k;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t <= plast) v = *(const uint4 *)(cache + b0 + kv_slot(t, a.ring) * row_b + (ulong64)c * 16);
            *(uint4 *)(KVs + k * LD + c * 8) = v;
        }
    };
    float O[16][4];                                       // ndt n8 tiles (dq <= 128)
    #pragma unroll
    for (int j = 0; j < 16; j++) O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    float *mine = Sp + warp * AW_ROWS * AW_SLD;
    for (int kt = klo; kt <= plast; kt += AW_TK) {
        __syncthreads();                                  // the last tile's V and partials are read
        stage(kc, base, kt);
        __syncthreads();
        // ---- this warp's partial S over its quarter of head_dim ----
        float S[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.0f;
        for (int kk = d0 / 8; kk < (d0 + dq) / 8; kk += 2) {     // k16 per step
            unsigned qa[4], ql[4];
            g2_ldsm_x4(qa[0], qa[1], qa[2], qa[3], Qs + (lane & 15) * LD + kk * 8 + (lane >> 4) * 8);
            g2_ldsm_x4(ql[0], ql[1], ql[2], ql[3], Qlo + (lane & 15) * LD + kk * 8 + (lane >> 4) * 8);
            #pragma unroll
            for (int np = 0; np < 2; np++) {              // two n8 key tiles a load
                unsigned kb[4];
                g2_ldsm_x4(kb[0], kb[1], kb[2], kb[3],
                           KVs + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * LD
                               + kk * 8 + ((lane >> 3) & 1) * 8);
                g2_mma(S[2 * np], qa[0], qa[1], kb[0]);
                g2_mma(S[2 * np], qa[2], qa[3], kb[1]);
                g2_mma(S[2 * np], ql[0], ql[1], kb[0]);
                g2_mma(S[2 * np], ql[2], ql[3], kb[1]);
                g2_mma(S[2 * np + 1], qa[0], qa[1], kb[2]);
                g2_mma(S[2 * np + 1], qa[2], qa[3], kb[3]);
                g2_mma(S[2 * np + 1], ql[0], ql[1], kb[2]);
                g2_mma(S[2 * np + 1], ql[2], ql[3], kb[3]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = j * 8 + (lane & 3) * 2;
            mine[r0 * AW_SLD + col] = S[j][0];
            mine[r0 * AW_SLD + col + 1] = S[j][1];
            mine[r1 * AW_SLD + col] = S[j][2];
            mine[r1 * AW_SLD + col + 1] = S[j][3];
        }
        __syncthreads();                                  // partials written, K read
        if (!MLA) stage(vc, base_v, kt);                  // MLA: the K tile is the V tile
        // ---- the whole S, the four partials in warp order ----
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = e < 2 ? r0 : r1, col = j * 8 + (lane & 3) * 2 + (e & 1);
                float s = Sp[r * AW_SLD + col];
                #pragma unroll
                for (int w = 1; w < 4; w++) s += Sp[(w * AW_ROWS + r) * AW_SLD + col];
                S[j][e] = s;
            }
        // ---- the running maximum, the tile's probabilities, the rescale ----
        float tm0 = -1e30f, tm1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int t = kt + j * 8 + (lane & 3) * 2 + (e & 1);
                bool top = e < 2;
                int lo = top ? lo0 : lo1, hi = top ? hi0 : hi1;
                float v = (t >= lo && t <= hi) ? S[j][e] / (top ? qs0 : qs1) * a.scale : -1e30f;
                S[j][e] = v;
                if (top) tm0 = fmaxf(tm0, v); else tm1 = fmaxf(tm1, v);
            }
        for (int off = 1; off < 4; off <<= 1) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, off));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, off));
        }
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const float c0 = expf(m0 - n0), c1 = expf(m1 - n1);
        m0 = n0;
        m1 = n1;
        unsigned pa[4][2], pl[4][2];                      // P as A operands, its low halves
        float ps0 = 0.0f, ps1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float p[4];
            #pragma unroll
            for (int e = 0; e < 4; e++)
                p[e] = S[j][e] > -1e29f ? expf(S[j][e] - (e < 2 ? n0 : n1)) : 0.0f;
            ps0 += p[0] + p[1];
            ps1 += p[2] + p[3];
            pa[j][0] = g2_pack(p[0], p[1]);
            pa[j][1] = g2_pack(p[2], p[3]);
            pl[j][0] = g2_pack(p[0] - __half2float(__float2half(p[0])),
                               p[1] - __half2float(__float2half(p[1])));
            pl[j][1] = g2_pack(p[2] - __half2float(__float2half(p[2])),
                               p[3] - __half2float(__float2half(p[3])));
        }
        l0 = l0 * c0 + ps0;
        l1 = l1 * c1 + ps1;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            O[j][0] *= c0; O[j][1] *= c0;
            O[j][2] *= c1; O[j][3] *= c1;
        }
        __syncthreads();                                  // V staged
        // ---- O += P V over this warp's quarter ----
        #pragma unroll
        for (int dp = 0; dp < 16; dp += 4) {              // compile-time trip, so O stays in registers
            if (dp >= ndt) break;
            #pragma unroll
            for (int j = 0; j < 4; j++) {                 // k8 key chunks
                unsigned vb[4];
                unsigned addr = (unsigned)__cvta_generic_to_shared(
                    KVs + (j * 8 + (lane & 7)) * LD + v0 + dp * 8 + (lane >> 3) * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb[0]), "=r"(vb[1]), "=r"(vb[2]), "=r"(vb[3]) : "r"(addr));
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    if (dp + i < ndt) {
                        g2_mma(O[dp + i], pa[j][0], pa[j][1], vb[i]);
                        g2_mma(O[dp + i], pl[j][0], pl[j][1], vb[i]);
                    }
            }
        }
    }
    for (int off = 1; off < 4; off <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, off);
        l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }
    // ---- O / sum into the row's token and head, this warp's quarter ----
    #pragma unroll
    for (int half_ = 0; half_ < 2; half_++) {
        int r = half_ ? r1 : r0;
        int hx = r / qs, ti = r - hx * qs;
        if (hx >= nh || ti >= nt) continue;
        float inv = 1.0f / (half_ ? l1 : l0);
        float *o = out + (ulong64)(tk0 + ti) * a.os + (ulong64)(h0 + hx) * hd + v0;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            if (j >= ndt) break;
            int d = j * 8 + (lane & 3) * 2;
            o[d]     = O[j][half_ * 2 + 0] * inv;
            o[d + 1] = O[j][half_ * 2 + 1] * inv;
        }
        if (MLA && warp == 0) {                           // the pe slice nothing reads
            float *pe = out + (ulong64)(tk0 + ti) * a.os + (ulong64)(h0 + hx) * hd;
            for (int d = (lane & 3) * 2; d < vlo; d += 8) { pe[d] = 0.0f; pe[d + 1] = 0.0f; }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
k_attn_tcw(const float *q, const unsigned char *kc, const unsigned char *vc, float *out,
           attn_args a, const int *posp, const float *sinks, int tn, int hb, int qs) {
    attn_tcw_body<false>(q, kc, vc, out, a, posp, sinks, tn, hb, qs, 0);
}

extern "C" __global__ void __launch_bounds__(128)
k_attn_tcw_mla(const float *q, const unsigned char *kc, const unsigned char *vc, float *out,
               attn_args a, const int *posp, const float *sinks, int tn, int hb, int qs,
               int vlo) {
    attn_tcw_body<true>(q, kc, vc, out, a, posp, sinks, tn, hb, qs, vlo);
}

// ------------------------------------------------ decode KV row gather (X3)
// RUNNER_CUDA_KV_GATHER (cuda.c kv_gather_*): the host KV cache stays
// authoritative, so every decoded token's K and V rows go back to it. That
// was two synchronous copies per offloaded layer (and a whole ring for a ring
// layer); this kernel, the last node of the decode graph, copies each
// layer's single new row (slot kv_slot(pos)) of both caches into one staging
// buffer, which one copy then brings to the host. Bytes move unchanged.
// tab: per layer {k byte offset, v byte offset, k row bytes, v row bytes,
// ring rows, staging offset}; grid (n_layers, 2), 256 threads.
extern "C" __global__ void k_kv_gather(const unsigned char *kc, const unsigned char *vc,
                                       const kvg_entry *tab, const int *posp,
                                       unsigned char *out) {
    const kvg_entry e = tab[blockIdx.x];
    const bool v = blockIdx.y == 1;
    const unsigned n = v ? e.vrow : e.krow;
    const ulong64 slot = kv_slot(*posp, e.ring);
    const unsigned char *src = (v ? vc + e.voff : kc + e.koff) + slot * n;
    unsigned char *dst = out + e.stage + (v ? e.krow : 0u);
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// ---------------------------------------- whole-window recurrent prefill (C2.3)
// RUNNER_CUDA_RECUR_SEQ (cuda.c gpu_q35_recurrent / gpu_mamba2_recurrent):
// the per-token conv and state kernels above, run over all tn columns of a
// prompt tile in ONE launch each. A thread keeps what it carried between
// launches (its conv history, its state row) in registers across the tile and
// writes it back once at the end, instead of a launch per token that reloads
// and stores the whole state through global memory. The per-token arithmetic
// is the per-token kernels' statement for statement (same reductions, same
// block widths, same order), so the outputs and the state after the tile are
// byte-equal to tn per-token launches; `make test-cuda-qwen4exp` and
// test-recurrent-rewind hold the state, GPU_ID_RECUR the logits. Conv kernels
// up to RS_MAX_HIST history taps; state rows up to RS_MAX_SD.
#define RS_MAX_HIST 7
#define RS_MAX_SD 128

extern "C" __global__ void k_q35_conv_seq(const float *mix, float *cv,
                                           const float *weight, float *history,
                                           int convdim, int kernel, int tn) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= convdim) return;
    int histn = kernel - 1;
    const float *cw = weight + (ulong64)c * kernel;
    float h[RS_MAX_HIST];
    #pragma unroll
    for (int k = 0; k < RS_MAX_HIST; k++)
        if (k < histn) h[k] = history[(ulong64)k * convdim + c];
    for (int t = 0; t < tn; t++) {
        float mx = mix[(ulong64)t * convdim + c];
        float sum = cw[histn] * mx;
        #pragma unroll
        for (int k = 0; k < RS_MAX_HIST; k++)
            if (k < histn) sum += cw[k] * h[k];
        cv[(ulong64)t * convdim + c] = sum / (1.0f + expf(-sum));
        #pragma unroll
        for (int k = 0; k + 1 < RS_MAX_HIST; k++)
            if (k + 1 < histn) h[k] = h[k + 1];
        #pragma unroll
        for (int k = 0; k < RS_MAX_HIST; k++)
            if (histn && k == histn - 1) h[k] = mx;
    }
    #pragma unroll
    for (int k = 0; k < RS_MAX_HIST; k++)
        if (k < histn) history[(ulong64)k * convdim + c] = h[k];
}

// k_q35_delta over tn tokens: one block per value head, 128 threads, thread j
// holding state row j (state_dim <= RS_MAX_SD, so at most one row a thread,
// as in k_q35_delta). cv/z/beta/alpha are [tn] rows of their per-token
// strides, out rows are xdim apart.
extern "C" __global__ void __launch_bounds__(128)
k_q35_delta_seq(const float *cv, const float *z, const float *beta_in,
                const float *alpha_in, const float *dt, const float *a,
                const float *norm, float *state, float *out, int state_dim,
                int groups, int heads, float eps, int gate_sigmoid, int tn,
                int convdim, int inner, int xdim) {
    __shared__ float red[256];
    int tid = threadIdx.x, h = blockIdx.x;
    if (h >= heads) return;
    int keydim = state_dim * groups;
    int group = h % groups;
    float *st = state + (ulong64)h * state_dim * state_dim;
    const bool owner = tid < state_dim;
    float row[RS_MAX_SD];
    if (owner) {
        #pragma unroll
        for (int i = 0; i < RS_MAX_SD; i++)
            if (i < state_dim) row[i] = st[(ulong64)tid * state_dim + i];
    }
    for (int t = 0; t < tn; t++) {
        const float *cvt = cv + (ulong64)t * convdim;
        const float *q = cvt + group * state_dim;
        const float *k = cvt + keydim + group * state_dim;
        const float *v = cvt + 2 * keydim + h * state_dim;
        float *yo = out + (ulong64)t * xdim + h * state_dim;

        float qs = 0.0f;
        for (int i = tid; i < state_dim; i += blockDim.x) qs += q[i] * q[i];
        red[tid] = qs;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        float qscale = rsqrtf(red[0] + DN_L2_EPS);
        __syncthreads();
        float ks = 0.0f;
        for (int i = tid; i < state_dim; i += blockDim.x) ks += k[i] * k[i];
        red[tid] = ks;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        float kscale = rsqrtf(red[0] + DN_L2_EPS);
        float beta = 1.0f / (1.0f + expf(-beta_in[(ulong64)t * heads + h]));
        float av = alpha_in[(ulong64)t * heads + h] + dt[h];
        float softplus = av > 20.0f ? av : log1pf(expf(av));
        float decay = expf(a[h] * softplus);

        if (owner) {
            int j = tid;
            float pred = 0.0f;
            #pragma unroll
            for (int i = 0; i < RS_MAX_SD; i++) {
                if (i < state_dim) {
                    row[i] *= decay;
                    pred += row[i] * (k[i] * kscale);
                }
            }
            float delta = (v[j] - pred) * beta;
            float y = 0.0f;
            #pragma unroll
            for (int i = 0; i < RS_MAX_SD; i++) {
                if (i < state_dim) {
                    row[i] += delta * (k[i] * kscale);
                    y += row[i] * (q[i] * qscale);
                }
            }
            yo[j] = y * rsqrtf((float)state_dim);
        }
        __syncthreads();
        float ss = 0.0f;
        for (int j = tid; j < state_dim; j += blockDim.x) ss += yo[j] * yo[j];
        red[tid] = ss;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        float rms = rsqrtf(red[0] / state_dim + eps);
        const float *zt = z + (ulong64)t * inner;
        for (int j = tid; j < state_dim; j += blockDim.x) {
            int o = h * state_dim + j;
            float zv = zt[o];
            float sg = 1.0f / (1.0f + expf(-zv));
            yo[j] = yo[j] * rms * norm[j] * (gate_sigmoid ? sg : zv * sg);
        }
        __syncthreads();   // red[] and yo[] are reused by the next token
    }
    if (owner) {
        #pragma unroll
        for (int i = 0; i < RS_MAX_SD; i++)
            if (i < state_dim) st[(ulong64)tid * state_dim + i] = row[i];
    }
}

// k_mamba2_conv over tn tokens (one thread per channel, its ring column in
// registers). snap (a speculative verify round's checkpoints, else NULL):
// the window after each row but the last, row t's at snap + t * snap_stride.
extern "C" __global__ void k_mamba2_conv_seq(
        const float *proj, float *xBC, const float *conv_w, const float *conv_b,
        float *ring, int conv_dim, int inner, int d_in_proj,
        int conv_kernel, int histn, int tn, float *snap, int snap_stride) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const float *cw = conv_w + (size_t)c * conv_kernel;
    float r[RS_MAX_HIST];
    #pragma unroll
    for (int k = 0; k < RS_MAX_HIST; k++)
        if (k < histn) r[k] = ring[(size_t)k * conv_dim + c];
    for (int t = 0; t < tn; t++) {
        float cur = proj[(size_t)t * d_in_proj + inner + c];
        float sum = conv_b[c] + cw[histn] * cur;
        #pragma unroll
        for (int k = 0; k < RS_MAX_HIST; k++)
            if (k < histn) sum += cw[k] * r[k];
        xBC[(size_t)t * conv_dim + c] = sum / (1.0f + expf(-sum));
        #pragma unroll
        for (int k = 0; k + 1 < RS_MAX_HIST; k++)
            if (k < histn - 1) r[k] = r[k + 1];
        #pragma unroll
        for (int k = 0; k < RS_MAX_HIST; k++)
            if (histn && k == histn - 1) r[k] = cur;
        if (snap && t < tn - 1) {
            #pragma unroll
            for (int k = 0; k < RS_MAX_HIST; k++)
                if (k < histn) snap[(size_t)t * snap_stride + (size_t)k * conv_dim + c] = r[k];
        }
    }
    #pragma unroll
    for (int k = 0; k < RS_MAX_HIST; k++)
        if (k < histn) ring[(size_t)k * conv_dim + c] = r[k];
}

// k_mamba2_ssd over tn tokens: thread (h, p) keeps its d_state row in
// registers (ds <= RS_MAX_SD). snap as k_mamba2_conv_seq's: the state after
// each row but the last (the last is written to state).
extern "C" __global__ void k_mamba2_ssd_seq(
        const float *xBC, const float *proj, const float *A, const float *dt_b,
        const float *D, const float *state_in, float *state, float *y,
        int inner, int hd, int ds, int ng, int gsz, int conv_dim,
        int d_in_proj, int tn, float *snap, int snap_stride) {
    int h = blockIdx.x;
    int p = threadIdx.x;
    if (p >= hd) return;
    int g = h / gsz;
    // read from state_in, written to state (see k_mamba2_ssd)
    const float *si = state_in + ((size_t)h * hd + p) * ds;
    float *sp = state + ((size_t)h * hd + p) * ds;
    float s_[RS_MAX_SD];
    #pragma unroll
    for (int j = 0; j < RS_MAX_SD; j++)
        if (j < ds) s_[j] = si[j];
    for (int t = 0; t < tn; t++) {
        float dtr = proj[(size_t)t * d_in_proj + inner + conv_dim + h] + dt_b[h];
        float dt = dtr > 20.0f ? dtr : logf(1.0f + expf(dtr));
        float dA = expf(dt * A[h]);
        const float *xrow = xBC + (size_t)t * conv_dim;
        const float *Bg = xrow + inner + (size_t)g * ds;
        const float *Cg = xrow + inner + (size_t)ng * ds + (size_t)g * ds;
        float x = xrow[(size_t)h * hd + p];
        float x_dt = x * dt;
        float sumf = 0.0f;
        #pragma unroll
        for (int j = 0; j < RS_MAX_SD; j++) {
            if (j < ds) {
                float s = s_[j] * dA + Bg[j] * x_dt;
                sumf += s * Cg[j];
                s_[j] = s;
            }
        }
        y[(size_t)t * inner + (size_t)h * hd + p] = sumf + D[h] * x;
        if (snap && t < tn - 1) {
            float *sr = snap + (size_t)t * snap_stride + ((size_t)h * hd + p) * ds;
            #pragma unroll
            for (int j = 0; j < RS_MAX_SD; j++)
                if (j < ds) sr[j] = s_[j];
        }
    }
    #pragma unroll
    for (int j = 0; j < RS_MAX_SD; j++)
        if (j < ds) sp[j] = s_[j];
}

#include "kernels_train.cuh"

// R6.62: the width-classed twin of k_mv_bf16_splitk and k_splitk_reduce, for
// a prompt's 2 to 16 columns of the same tensor (a.batch columns, a.xs apart).
// Block (row, split) runs k_mv_bf16_splitk's arithmetic for every column: each
// thread walks its slice in the same order, reading each weight once for all
// the columns, and each column takes the same fixed tree. The tree's top three
// levels (off 128, 64, 32) run in shared memory as there; its last five (off
// 16 to 1) run as warp shuffles, where lane t adds lane t + off's value to its
// own, the same pair in the same order. Partials sit column-major at
// partial[(c * splits + split) * n_out + row], so k_splitk_reduce_b reads a row
// per thread coalesced and sums the splits in index order. So column c is the
// batch-1 call's bits for that column.
// Kept at the end of the file: appended functions leave every earlier
// kernel's PTX text unchanged, byte for byte (its label numbering included).
#define SPLITK_TWIN_COLS 16
extern "C" __global__ void k_mv_bf16_splitk_b(const uchar *wb, const float *x, float *partial,
                                              mv_args a, int splits) {
    __shared__ float red[SPLITK_TWIN_COLS][256];
    int row = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x, tn = a.batch;
    int slice = a.n_in / splits, i0 = sp * slice;
    const unsigned short *rw = (const unsigned short *)(wb + a.w_off) + (ulong64)row * a.n_in + i0;
    float s[SPLITK_TWIN_COLS];
#pragma unroll
    for (int c = 0; c < SPLITK_TWIN_COLS; c++) s[c] = 0;
    for (int i = tid; i < slice; i += blockDim.x) {
        float w = bf16f(rw[i]);
#pragma unroll
        for (int c = 0; c < SPLITK_TWIN_COLS; c++)
            if (c < tn) s[c] += w * x[(ulong64)c * a.xs + i0 + i];
    }
#pragma unroll
    for (int c = 0; c < SPLITK_TWIN_COLS; c++)
        if (c < tn) red[c][tid] = s[c];
    __syncthreads();
    for (int off = blockDim.x / 2; off >= 32; off >>= 1) {
        if (tid < off)
            for (int c = 0; c < tn; c++) red[c][tid] += red[c][tid + off];
        __syncthreads();
    }
    if (tid < 32) {
        for (int c = 0; c < tn; c++) {
            float v = red[c][tid];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (tid == 0) partial[((ulong64)c * splits + sp) * a.n_out + row] = v;
        }
    }
}

extern "C" __global__ void k_splitk_reduce_b(const float *partial, float *y, const float *bias,
                                             int n_out, int splits, int has_bias, int ys) {
    int row = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (row >= n_out) return;
    const float *p = partial + (ulong64)c * splits * n_out + row;
    float s = 0;
    for (int sp = 0; sp < splits; sp++) s += p[(ulong64)sp * n_out];
    y[(ulong64)c * ys + row] = has_bias ? s + bias[row] : s;
}

// ---- moe-limb (R3.81): Q4_0 expert products whose bits do not depend on the
// width, on the kernel or on the other tokens of a prompt.
//
// Each 32-element block of an activation column is a 24-bit fixed-point
// number relative to the block's max: full = rint(x * RN(M / mb)), M =
// 8355711 = 127*65536 + 127*256 + 127 so all three int8 limbs of full fit
// (2^23 - 1 wraps the top limb to -128), and sc = RN(mb / M). A block's sum
// sum_j q_j full_j (q the nibble - 8) is then an EXACT integer, the same from
// dp4a (k_moe_limb_q4_0, the decode) and from int8 MMA (k_moe_limb_tile_q4_0
// in kernels_sm80.cu, the prefill: m16n8k32, an sm_80 instruction, is one
// Q4_0 block). The f32 tail is fixed: t =
// RN(tot), c = RN(d sc), s = fma(t, c, s) over a lane's blocks b = lane,
// lane + 32, ... and k_moe_mv_q4_0's warp_sum tree; the tile runs the same
// tree as a stack over the 32 leaves in bit-reversed order.
//
// A column with a NaN or an inf, a block max above 2^64 or a nonzero block
// max below 2^-64 is flagged (k_moe_limb_quant) and takes k_moe_mv_q4_0's own
// arithmetic, in the decode kernel and, for the prefill, in that kernel's
// flagged-only pass over the tile's columns: today's bits and result class.
#define LIMB_M 8355711
#define LIMB_HI 18446744073709551616.0f        // 2^64
#define LIMB_LO 5.42101086242752217e-20f       // 2^-64

// one block a column: lq [col][blk][3][32] int8 (top limb first), lsc
// [col][blk], lflag [col]
extern "C" __global__ void k_moe_limb_quant(const float *x, int n_in, int xs, signed char *lq,
                                            float *lsc, int *lflag) {
    unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    unsigned col = blockIdx.x;
    int nb = n_in / 32;
    const float *xc = x + (ulong64)col * xs;
    signed char *lc = lq + (ulong64)col * n_in * 3;
    float *sc = lsc + (ulong64)col * nb;
    int special = 0;
    for (int b = warp; b < nb; b += nw) {
        float v = xc[(ulong64)b * 32 + lane];
        special |= !isfinite(v);
        float mb = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        special |= !(mb <= LIMB_HI) || (mb > 0.f && mb < LIMB_LO);
        int full = 0;
        if (mb > 0.f && mb <= LIMB_HI && mb >= LIMB_LO) {
            float inv = __fdiv_rn((float)LIMB_M, mb);
            full = __float2int_rn(__fmul_rn(v, inv));
            full = full > LIMB_M ? LIMB_M : full < -LIMB_M ? -LIMB_M : full;
        }
        int l2 = ((full + 128) & 255) - 128, r = (full - l2) >> 8;
        int l1 = ((r + 128) & 255) - 128, l0 = (r - l1) >> 8;
        signed char *o = lc + (ulong64)b * 96;
        o[lane] = (signed char)l0; o[32 + lane] = (signed char)l1; o[64 + lane] = (signed char)l2;
        if (lane == 0) sc[b] = mb > 0.f && mb <= LIMB_HI ? __fdiv_rn(mb, (float)LIMB_M) : 0.f;
    }
    special = __syncthreads_or(special);
    if (threadIdx.x == 0) lflag[col] = special;
}

// k_moe_mv_q4_0's own body for one row of one column (a flagged column's
// arithmetic): x staged in xsm, blocks a lane, the same inner expression.
// Every thread of the block calls it (it synchronizes); returns the lane's s.
static __device__ __forceinline__ float limb_today_lane(const uchar *rw, const float *x, int nb, unsigned lane,
                                                         bool live, float *xsm) {
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_X(xsm, x, b0, nblk)
        __syncthreads();
        if (live && (int)lane < nblk) {
            const uchar *blk = rw + (ulong64)(b0 + lane) * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            const float *xp = xsm + lane * LANE_XPAD;
            float t = 0;
            for (int j = 0; j < 16; j++)
                t += ((int)(q[j] & 0xF) - 8) * xp[j] + ((int)(q[j] >> 4) - 8) * xp[j + 16];
            s += d * t;
        }
        __syncthreads();
    }
    return s;
}

// The decode: k_moe_mv_q4_0's launch and layout (grid.y = expert slot,
// 8 warps a block, a warp a row, a lane a block). Slot s reads limb column
// (xs ? s : 0) and, when that column is flagged, its f32 column x + s*xs
// through k_moe_mv_q4_0's own body. flagged_only (the prefill's pass over
// a tile's columns): unflagged columns return at once.
extern "C" __global__ void k_moe_limb_q4_0(const uchar *wb, const float *x, moe_args a, const int *sel,
                                           float *y, const signed char *lq, const float *lsc,
                                           const int *lflag, int flagged_only) {
    __shared__ float xsm[32 * LANE_XPAD];
    __shared__ int lsm[32 * 25];
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    unsigned lane = threadIdx.x & 31;
    bool live = row < (unsigned)a.n_out;
    int nb = a.n_in / 32;
    unsigned col = a.xs ? blockIdx.y : 0;
    bool flagged = lflag[col] != 0;
    if (flagged_only && !flagged) return;
    const uchar *wbase = wb + a.w_off + (ulong64)sel[blockIdx.y] * a.estride;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 18;
    float s = 0;
    if (flagged) {
        s = limb_today_lane(rw, x + (ulong64)blockIdx.y * a.xs, nb, lane, live, xsm);
    } else {
        const int *li = (const int *)(lq + (ulong64)col * a.n_in * 3);
        const float *sc = lsc + (ulong64)col * nb;
        for (int b0 = 0; b0 < nb; b0 += 32) {
            int nblk = nb - b0 < 32 ? nb - b0 : 32;
            for (int i = threadIdx.x; i < nblk * 24; i += blockDim.x)
                lsm[(i / 24) * 25 + i % 24] = li[(ulong64)b0 * 24 + i];
            __syncthreads();
            if (live && (int)lane < nblk) {
                const uchar *blk = rw + (ulong64)(b0 + lane) * 18;
                float d = f16f(blk);
                const ushort16 *qh2 = (const ushort16 *)(blk + 2);
                const int *L = lsm + lane * 25;
                int s0 = 0, s1 = 0, s2 = 0;
                for (int k = 0; k < 4; k++) {
                    unsigned w4 = (unsigned)qh2[2 * k] | ((unsigned)qh2[2 * k + 1] << 16);
                    int ql = (int)__vsub4(w4 & 0x0F0F0F0Fu, 0x08080808u);
                    int qh = (int)__vsub4((w4 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                    s0 = __dp4a(ql, L[k], s0);      s0 = __dp4a(qh, L[4 + k], s0);
                    s1 = __dp4a(ql, L[8 + k], s1);  s1 = __dp4a(qh, L[12 + k], s1);
                    s2 = __dp4a(ql, L[16 + k], s2); s2 = __dp4a(qh, L[20 + k], s2);
                }
                // exact in int32: q in [-8, 7] and the top limb in [-127, 127]
                // bound |s0*65536 + s1*256 + s2| by 2,139,127,808 < 2^31
                int tot = s0 * 65536 + s1 * 256 + s2;
                s = __fmaf_rn(__int2float_rn(tot), __fmul_rn(d, sc[b0 + lane]), s);
            }
            __syncthreads();
        }
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[(ulong64)blockIdx.y * a.ys + row] = s;
    }
}

// The prefill's pass for flagged columns: a block of 8 warps a row each walks
// the ncols columns (column c: x + c*xs, y + c*ys, the expert at wb + w_off)
// and runs k_moe_mv_q4_0's body for the flagged ones, the decode's flagged
// arithmetic. One launch of n_out/8 blocks whatever ncols is.
extern "C" __global__ void k_moe_limb_fix_q4_0(const uchar *wb, const float *x, moe_args a, float *y,
                                               const int *lflag, int ncols) {
    __shared__ float xsm[32 * LANE_XPAD];
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    unsigned lane = threadIdx.x & 31;
    bool live = row < (unsigned)a.n_out;
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 18;
    for (int c = 0; c < ncols; c++) {
        if (!lflag[c]) continue;
        float s = limb_today_lane(rw, x + (ulong64)c * a.xs, nb, lane, live, xsm);
        if (live) {
            s = warp_sum(s);
            if (lane == 0) y[(ulong64)c * a.ys + row] = s;
        }
    }
}

// Exact staged form of k_qknorm for full-width QK norms (OLMo 2/3, R18.12.8).
// LAUNCH INVARIANT: blockDim.x >= 64, dynamic shared memory >= hd * sizeof(float)
// bytes (caller ensures hd * 4 + 256 <= 49152 so total smem stays within 48 KB).
// All threads cooperatively stage x[0..hd) into dynamic shared memory (reusing
// sc so the PTX module header stays byte-identical), then the same 64 chain
// threads (tid < 64) accumulate the same stride-64 FMA chains in the same order
// and run the same 64-way binary tree over red[64] and the same rsqrtf, before
// all threads spread the x*r*w write-back. Bit-identical to 64-thread k_qknorm.
extern "C" __global__ void k_qknorm_full(float *v, const float *w, int hd, float eps,
                                         int vs) {
    extern __shared__ float sc[];
    __shared__ float red[64];
    int tid = threadIdx.x, tpg = blockDim.x;
    float *x = v + (ulong64)blockIdx.y * vs + blockIdx.x * hd;
    for (int i = tid; i < hd; i += tpg) sc[i] = x[i];
    __syncthreads();
    if (tid < 64) {
        float s = 0;
        for (int i = tid; i < hd; i += 64) s += sc[i] * sc[i];
        red[tid] = s;
    }
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float r = rsqrtf(red[0] / hd + eps);
    for (int i = tid; i < hd; i += tpg) x[i] = sc[i] * r * w[i];
}

// R4.48.64.20, R4.48.64.24: the core at ONE query (decode: T = 1, and every sliding call there), by K/V head, over a
// float32 or q8 ring. The pair above runs one block per (query, head) whose 128 threads each wait a memory latency at
// every key. These two kernels keep every value and every order and only move where the operands come from:
// - k_ink2_attn_dlg[_q8]: the logits. One block per (K/V head kh, INK2_DL_K keys of the query's range), 128 threads,
//   the group's nh / nkv query rows in shared memory; each logit k_ink2_attn_logits's own expression (the serial fmaf
//   over e ascending from 0, times the scale, plus the bias of distance d < ext), written where it writes it.
//   * q8 ring (R4.48.64.24): the keys' head slices loaded COALESCED into shared memory (head_dim 128: 17 8-byte words
//     a key, word x of key x / 17, a division by a constant; otherwise halfwords); thread t takes key t % INK2_DL_K
//     for heads t / INK2_DL_K and t / INK2_DL_K + 2 of the group, each value (float)q * d as ink2_kvq8_at computes
//     it, decoded once in registers for both heads' chains.
//   * float32 ring: each thread stages whole 32-value blocks (8 float4) of the keys' head slices into shared memory
//     once for the group; each logit by one thread.
// - k_ink2_attn_dcore[_q8]: the core. One block per (32 of the head's dimensions db, K/V head kh), INK2_DC_T threads.
//   The maximum over each head's keys and its sink by every warp (exact in any order). Then the keys by tiles of
//   INK2_DC_K (a whole number of 32-key chunks), two buffers in shared memory:
//   * warps INK2_DC_G .. 7 stage: tile t + 2's values and logits loaded COALESCED into registers (a q8 key's 17
//     halfwords at words k * 17 .. + 16; a float32 key's 8 float4), while tile t + 1 is written to the other buffer:
//     a q8 key's block decoded once by one thread, (float)q exactly by the 2^23 offset, times d (ink2_kvq8_at's
//     product), its 32 values stored dimension-major for every head of the group; e = expf(logit - max) for each
//     (head, key), zero past the range in the last chunk;
//   * warp w < nh / nkv runs head kh * (nh / nkv) + w, lane its dimension db * 32 + lane, on tile t: for each chunk
//     ascending, its 32 e summed in k_ink2_attn's tree (__shfl_down from 16: lane i adds lane i + o, o = 16, 8, 4,
//     2, 1, lane 0's value the chunk's sum), formed in every lane from the e it holds, and added to the head's sum;
//     then the fmaf over the chunk's keys ascending. One division by (sum + exp(sink - max)).
//   The logits are not written back as e (no later kernel reads them). Key lo + r sits in ring row lo % R + r (less R
//   past the end), the row (lo + r) % R names.
// Bits: tests/test_inkling2_cuda.c (n), (n8), (n10) and (dc), the reference kernel against these, and the CUDA gate's
// ink2-decode-core step, the rows with and without TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE=1 (the pair).
// hd a multiple of 32 up to INK2_DL_HD, nh / nkv at most INK2_DC_G, the rings 16-byte aligned; otherwise the pair above.
#define INK2_DL_K 64
#define INK2_DL_HD 128
#define INK2_DC_G 4
#define INK2_DC_K 128
#define INK2_DC_T 256
// the logits of key jr0 + r (r < INK2_DL_K) for heads g0 and g0 + 2 of the group: s * scale + bias as ONE fmaf, the
// value k_ink2_attn_logits's contracted s * a.scale + bias gives (written out, so no path's mul and add are left apart)
__device__ __forceinline__ void ink2_dl_store(float sa, float sb, int g0, int jr, int j, int pi, int ng, int kh, int i,
                                              const float *rl, float *lg, int nks, const ink2_attn_args &a) {
    const int d = pi - j;
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const int g = g0 + 2 * u;
        if (g < ng) {
            const int h = kh * ng + g;
            const float *bias = rl + ((ulong64)i * a.nh + h) * a.ext;
            lg[((ulong64)i * a.nh + h) * nks + jr] = fmaf(u ? sb : sa, a.scale, d < a.ext ? bias[d] : 0.0f);
        }
    }
}
template <bool Q8>
__device__ __forceinline__ void ink2_dl_body(const float *q, const float *kf, const float *kft,
                                             const unsigned char *k8, const unsigned char *k8t, const float *rl,
                                             const int *pos, float *lg, int nks, const ink2_attn_args &a) {
    __shared__ __align__(16) float qs[INK2_DC_G * INK2_DL_HD];
    const int kh = blockIdx.y, i = blockIdx.z, tid = threadIdx.x, ng = a.nh / a.nkv, hd = a.hd, nqb = hd >> 5;
    const int pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    const int jr0 = blockIdx.x * INK2_DL_K, s0 = lo % a.R;
    for (int x = tid; x < ng * hd; x += blockDim.x)
        qs[x] = q[(ulong64)i * a.Q + (ulong64)kh * ng * hd + x];   // head kh * ng + x / hd, dimension x % hd
    const int r = tid & (INK2_DL_K - 1), g0 = tid / INK2_DL_K, gb = g0 + 2 < ng ? g0 + 2 : g0, jr = jr0 + r, j = lo + jr;
    if (Q8) {
        // a q8 ring: the block's keys' head slices (nqb blocks of 34 bytes a key) loaded COALESCED into shared memory;
        // then thread t takes key t % INK2_DL_K for heads t / INK2_DL_K and t / INK2_DL_K + 2 of the group, each value
        // (float)q * d as ink2_kvq8_at computes it, decoded once for both heads' chains
        __shared__ __align__(16) uint2 kraw[INK2_DL_K * 17];
        unsigned short *raw16 = (unsigned short *)kraw;
        float sa = 0.0f, sb = 0.0f;
        if (hd == 128 && (INK2_Q8_RB(a.C) & 7) == 0 && ((size_t)k8 & 7) == 0 &&
            (a.head_rows <= 0 || ((size_t)k8t & 7) == 0)) {
            // head_dim 128: a key's slice is 136 bytes at an 8-byte boundary, 17 8-byte words (word x: key x / 17,
            // part x % 17, a division by a constant); the key's 34 32-bit words read from shared a block at a time
            enum { NW = INK2_DL_K * 17, NJ = (NW + 127) / 128 };
            uint2 wv[NJ];
#pragma unroll
            for (int jj = 0; jj < NJ; jj++) {
                const int x = tid + 128 * jj, rr = x / 17, jrr = jr0 + rr;
                wv[jj] = make_uint2(0u, 0u);
                if (x < NW && jrr < nks && lo + jrr <= pi) {
                    int row = s0 + jrr;
                    if (row >= a.R) row -= a.R;
                    wv[jj] = ((const uint2 *)(ink2_ring_q8(k8, k8t, a.head_rows, row, a.C) + (ulong64)kh * 136))[x - rr * 17];
                }
            }
#pragma unroll
            for (int jj = 0; jj < NJ; jj++)
                if (tid + 128 * jj < NW) kraw[tid + 128 * jj] = wv[jj];
            __syncthreads();
            const unsigned int *kw32 = (const unsigned int *)kraw + r * 34;
#pragma unroll
            for (int qb = 0; qb < 4; qb++) {
                const int B0 = qb * 34;   // the block's first byte in the slice: d at B0, B0 + 1; value l at B0 + 2 + l
                unsigned int kw[10];
#pragma unroll
                for (int c = 0; c < 10; c++) kw[c] = (B0 >> 2) + c < 34 ? kw32[(B0 >> 2) + c] : 0u;
                const float dd = __half2float(__ushort_as_half((unsigned short)(kw[0] >> ((B0 & 3) * 8))));
#pragma unroll
                for (int l4 = 0; l4 < 32; l4 += 4) {
                    const float4 qa = *(const float4 *)(qs + g0 * 128 + qb * 32 + l4);
                    const float4 qc = *(const float4 *)(qs + gb * 128 + qb * 32 + l4);
                    const float qa_[4] = {qa.x, qa.y, qa.z, qa.w}, qc_[4] = {qc.x, qc.y, qc.z, qc.w};
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const int B = B0 + 2 + l4 + u - (B0 & ~3);
                        const float kv = (float)(signed char)(kw[B >> 2] >> ((B & 3) * 8)) * dd;
                        sa = fmaf(qa_[u], kv, sa);
                        sb = fmaf(qc_[u], kv, sb);
                    }
                }
            }
        } else {
            // any other head_dim: halfwords, key x / (nqb * 17)
            const int hw = nqb * 17;
            for (int x = tid; x < INK2_DL_K * hw; x += blockDim.x) {
                const int rr = x / hw, jrr = jr0 + rr;
                unsigned short v = 0;
                if (jrr < nks && lo + jrr <= pi) {
                    int row = s0 + jrr;
                    if (row >= a.R) row -= a.R;
                    v = ((const unsigned short *)(ink2_ring_q8(k8, k8t, a.head_rows, row, a.C) + (ulong64)kh * nqb * 34))[x - rr * hw];
                }
                raw16[x] = v;
            }
            __syncthreads();
            for (int qb = 0; qb < nqb; qb++) {
                const unsigned short *w16 = raw16 + r * hw + qb * 17;
                const float dd = __half2float(__ushort_as_half(w16[0]));
                for (int l = 0; l < 32; l++) {
                    const float kv = (float)(signed char)(w16[1 + (l >> 1)] >> ((l & 1) * 8)) * dd;
                    sa = fmaf(qs[g0 * hd + qb * 32 + l], kv, sa);
                    sb = fmaf(qs[gb * hd + qb * 32 + l], kv, sb);
                }
            }
        }
        if (jr < nks && j <= pi) ink2_dl_store(sa, sb, g0, jr, j, pi, ng, kh, i, rl, lg, nks, a);
        return;
    }
    // a float32 ring: each thread stages whole 32-value blocks of the keys' head slices (8 float4), key
    // p % INK2_DL_K, block p / INK2_DL_K, into shared memory once for the group's heads; each logit by one thread
    __shared__ float ks[INK2_DL_K * (INK2_DL_HD + 1)];
    const int hs = hd + 1;
    for (int p = tid; p < INK2_DL_K * nqb; p += blockDim.x) {
        const int rr = p & (INK2_DL_K - 1), qb = p / INK2_DL_K, jrr = jr0 + rr;
        float *dst = ks + rr * hs + qb * 32;
        if (jrr < nks && lo + jrr <= pi) {
            int row = s0 + jrr;
            if (row >= a.R) row -= a.R;
            const float4 *src = (const float4 *)(ink2_ring_f32(kf, kft, a.head_rows, row, a.C) + (ulong64)kh * hd + qb * 32);
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const float4 v = src[k];
                dst[4 * k] = v.x; dst[4 * k + 1] = v.y; dst[4 * k + 2] = v.z; dst[4 * k + 3] = v.w;
            }
        } else {
#pragma unroll
            for (int l = 0; l < 32; l++) dst[l] = 0.0f;
        }
    }
    __syncthreads();
    for (int x = tid; x < INK2_DL_K * ng; x += blockDim.x) {
        const int rr = x & (INK2_DL_K - 1), g = x / INK2_DL_K, jrr = jr0 + rr, jj = lo + jrr;
        if (jrr >= nks || jj > pi) continue;
        const int d = pi - jj, h = kh * ng + g;
        float sc = 0.0f;
        for (int e = 0; e < hd; e++) sc = fmaf(qs[g * hd + e], ks[rr * hs + e], sc);
        const float *bias = rl + ((ulong64)i * a.nh + h) * a.ext;
        lg[((ulong64)i * a.nh + h) * nks + jrr] = fmaf(sc, a.scale, d < a.ext ? bias[d] : 0.0f);
    }
}
extern "C" __global__ void __launch_bounds__(128) k_ink2_attn_dlg(const float *q, const float *kr, const float *kt,
                                                                  const float *rl, const int *pos, float *lg, int nks,
                                                                  ink2_attn_args a) {
    ink2_dl_body<false>(q, kr, kt, NULL, NULL, rl, pos, lg, nks, a);
}
extern "C" __global__ void __launch_bounds__(128) k_ink2_attn_dlg_q8(const float *q, const unsigned char *kr,
                                                                     const unsigned char *kt, const float *rl,
                                                                     const int *pos, float *lg, int nks,
                                                                     ink2_attn_args a) {
    ink2_dl_body<true>(q, NULL, NULL, kr, kt, rl, pos, lg, nks, a);
}
template <bool Q8>
__device__ __forceinline__ void ink2_dc_body(const float *vf, const float *vft, const unsigned char *v8,
                                             const unsigned char *v8t, const float *sk, const int *pos,
                                             const float *lg, float *att, int nks, const ink2_attn_args &a) {
    __shared__ __align__(16) float vt[2][32][INK2_DC_K + 4];   // a tile's values, dimension-major: vt[b][lane][key]
    __shared__ __align__(16) float se[2][INK2_DC_G][INK2_DC_K];
    __shared__ unsigned short vraw[INK2_DC_K * 17];
    __shared__ float red[INK2_DC_G][INK2_DC_T / 32];
    __shared__ float mx[INK2_DC_G];
    const int db = blockIdx.x, kh = blockIdx.y, i = blockIdx.z, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int ng = a.nh / a.nkv, pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    const int nk = pi - lo + 1, s0 = lo % a.R, nt = (nk + INK2_DC_K - 1) / INK2_DC_K;
    // the maximum over each head's keys and its sink, by every warp (exact in any order)
    for (int g = 0; g < ng; g++) {
        const float *li = lg + ((ulong64)i * a.nh + kh * ng + g) * nks;
        float m = sk[(ulong64)i * a.nh + kh * ng + g];
#pragma unroll 8
        for (int r = tid; r < nk; r += INK2_DC_T) m = fmaxf(m, li[r]);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) red[g][w] = m;
    }
    __syncthreads();
    if (tid < ng) {
        float m = red[tid][0];
        for (int x = 1; x < INK2_DC_T / 32; x++) m = fmaxf(m, red[tid][x]);
        mx[tid] = m;
    }
    __syncthreads();
    float mxr[INK2_DC_G];
#pragma unroll
    for (int g = 0; g < INK2_DC_G; g++) mxr[g] = g < ng ? mx[g] : 0.0f;
    // warps 0 .. INK2_DC_G - 1 run the chains (w < ng); warps INK2_DC_G .. 7, the staging warps, stage tile t + 1 into
    // the other buffer while the chains run tile t, with tile t + 2's words already loading into their registers
    const bool stg = w >= INK2_DC_G;
    const int st = tid - INK2_DC_G * 32, sw = w - INK2_DC_G;   // staging thread 0 .. 127, staging warp 0 .. 3
    const ulong64 boff = (ulong64)((kh * a.hd) / 32 + db) * 34, coff = (ulong64)kh * a.hd + (ulong64)db * 32;
    struct words { unsigned short w[17]; float4 f[8]; float lp[INK2_DC_G]; } X0, X1;   // two tiles' words in flight
    // the words of the tile at key r0: a q8 key's 17 halfwords at words k * 17 .. + 16 (staging thread st's j-th word
    // x = st + 128 j, coalesced); a float32 key's 8 float4 at parts k * 8 .. + 7; and the logits of chunk sw of each head
    auto load = [&](int r0, words &X) {
        if (Q8) {
#pragma unroll
            for (int j = 0; j < 17; j++) {
                const int x = st + 128 * j, k = x / 17;
                if (r0 + k < nk) {
                    int row = s0 + r0 + k;
                    if (row >= a.R) row -= a.R;
                    X.w[j] = ((const unsigned short *)(ink2_ring_q8(v8, v8t, a.head_rows, row, a.C) + boff))[x - k * 17];
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int x = st + 128 * j, k = x >> 3;
                if (r0 + k < nk) {
                    int row = s0 + r0 + k;
                    if (row >= a.R) row -= a.R;
                    X.f[j] = ((const float4 *)(ink2_ring_f32(vf, vft, a.head_rows, row, a.C) + coff))[x & 7];
                }
            }
        }
#pragma unroll
        for (int g = 0; g < INK2_DC_G; g++)
            if (g < ng && r0 + sw * 32 + lane < nk)
                X.lp[g] = lg[((ulong64)i * a.nh + kh * ng + g) * nks + r0 + sw * 32 + lane];
    };
    // tile r0 into buffer b: each key's 32 values ((float)q * d for a q8 ring as ink2_kvq8_at computes them, decoded
    // once by one thread), then e = expf(logit - max) of chunk sw of each head and its sum by k_ink2_attn's tree
    auto stage = [&](int r0, int b, const words &X) {
        const int n = nk - r0 < INK2_DC_K ? nk - r0 : INK2_DC_K;
        if (Q8) {
#pragma unroll
            for (int j = 0; j < 17; j++) { const int x = st + 128 * j; if (x / 17 < n) vraw[x] = X.w[j]; }
            asm volatile("bar.sync 1, 128;" ::: "memory");
            if (st < n) {
                const unsigned short *wv = vraw + st * 17;
                const float dd = __half2float(__ushort_as_half(wv[0]));
#pragma unroll
                for (int l2 = 0; l2 < 16; l2++) {   // two values a halfword: (float)q exactly, by the 2^23 offset
                    const unsigned int u = (unsigned int)wv[1 + l2] ^ 0x8080u;
                    vt[b][2 * l2][st] = (__int_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - 8388736.0f) * dd;
                    vt[b][2 * l2 + 1][st] = (__int_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - 8388736.0f) * dd;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int x = st + 128 * j, k = x >> 3, part = x & 7;
                if (k < n) {
                    vt[b][part * 4][k] = X.f[j].x; vt[b][part * 4 + 1][k] = X.f[j].y;
                    vt[b][part * 4 + 2][k] = X.f[j].z; vt[b][part * 4 + 3][k] = X.f[j].w;
                }
            }
        }
#pragma unroll
        for (int g = 0; g < INK2_DC_G; g++)
            if (g < ng && sw * 32 < n) se[b][g][sw * 32 + lane] = sw * 32 + lane < n ? expf(X.lp[g] - mxr[g]) : 0.0f;
    };
    // tile k's words in X(k % 2), loaded at the start of the iteration before the one that stages it (the barrier that
    // ends an iteration waits for the loads in flight, so a load gets the whole iteration)
    if (stg) {
        load(0, X0);
        if (nt > 1) load(INK2_DC_K, X1);
        stage(0, 0, X0);
    }
    __syncthreads();
    float acc = 0.0f, sum = 0.0f;
    // iteration t: the chains run tile t from buffer t % 2; the staging warps load tile t + 2 into X(t % 2), then
    // stage tile t + 1 from X((t + 1) % 2) into the other buffer
    auto step = [&](int t, words &XL, const words &XS) {
        const int b = t & 1, r0 = t * INK2_DC_K, n = nk - r0 < INK2_DC_K ? nk - r0 : INK2_DC_K;
        if (stg) {
            if (t + 2 < nt) load(r0 + 2 * INK2_DC_K, XL);
            if (t + 1 < nt) stage(r0 + INK2_DC_K, b ^ 1, XS);
        } else if (w < ng) {
            const float *ev = se[b][w], *vv = vt[b][lane];
            for (int k = 0; k < n; k += 32) {   // a chunk of 32 keys, chunks ascending
                // its 32 e (zeros past the range, as the stage stores them) and values; the e summed in k_ink2_attn's
                // tree (__shfl_down from 16: lane i adds lane i + o, o = 16, 8, 4, 2, 1; lane 0's value is the chunk's
                // sum), by every lane from its registers, then added to the head's sum; then the chain over the keys
                float e[32], v[32];
#pragma unroll
                for (int u = 0; u < 8; u++) {
                    const float4 e4 = *(const float4 *)(ev + k + 4 * u);
                    e[4 * u] = e4.x; e[4 * u + 1] = e4.y; e[4 * u + 2] = e4.z; e[4 * u + 3] = e4.w;
                }
                if (k + 32 <= n) {
#pragma unroll
                    for (int u = 0; u < 8; u++) {
                        const float4 v4 = *(const float4 *)(vv + k + 4 * u);
                        v[4 * u] = v4.x; v[4 * u + 1] = v4.y; v[4 * u + 2] = v4.z; v[4 * u + 3] = v4.w;
                    }
                }
                float t16[16], t8[8], t4[4], t2[2];
#pragma unroll
                for (int x = 0; x < 16; x++) t16[x] = e[x] + e[x + 16];
#pragma unroll
                for (int x = 0; x < 8; x++) t8[x] = t16[x] + t16[x + 8];
#pragma unroll
                for (int x = 0; x < 4; x++) t4[x] = t8[x] + t8[x + 4];
#pragma unroll
                for (int x = 0; x < 2; x++) t2[x] = t4[x] + t4[x + 2];
                sum += t2[0] + t2[1];
                if (k + 32 <= n) {
#pragma unroll
                    for (int u = 0; u < 32; u++) acc = fmaf(e[u], v[u], acc);
                } else {
                    for (int u = 0; k + u < n; u++) acc = fmaf(ev[k + u], vv[k + u], acc);
                }
            }
        }
        __syncthreads();
    };
    for (int t = 0; t < nt; t += 2) {
        step(t, X0, X1);
        if (t + 1 < nt) step(t + 1, X1, X0);
    }
    if (w < ng) {
        const int hw = kh * ng + w;
        const float total = sum + expf(sk[(ulong64)i * a.nh + hw] - mx[w]);
        att[(ulong64)i * a.Q + (ulong64)hw * a.hd + db * 32 + lane] = acc / total;
    }
}
extern "C" __global__ void __launch_bounds__(INK2_DC_T, 1) k_ink2_attn_dcore_q8(const unsigned char *vr,
                                                                            const unsigned char *vt, const float *sk,
                                                                            const int *pos, const float *lg, float *att,
                                                                            int nks, ink2_attn_args a) {
    ink2_dc_body<true>(NULL, NULL, vr, vt, sk, pos, lg, att, nks, a);
}
extern "C" __global__ void __launch_bounds__(INK2_DC_T, 1) k_ink2_attn_dcore(const float *vr, const float *vt,
                                                                         const float *sk, const int *pos,
                                                                         const float *lg, float *att, int nks,
                                                                         ink2_attn_args a) {
    ink2_dc_body<false>(vr, vt, NULL, NULL, sk, pos, lg, att, nks, a);
}

// R4.48.64.21: the core at T > 1 in two passes. At the end of this file, so the PTX of every kernel above keeps its labels.
// R4.48.64.21: the core at T > 1 (a prompt's chunk, and its sliding calls) in TWO PASSES with no stored logits, by
// (K/V head, INK2_PQ queries), over a float32 or q8 ring, at Inkling 2 Mini's shape (head_dim 128, 3 heads a K/V head;
// any other shape keeps the pair above). The pair runs one block per (query, head), each re-reading its K/V head's
// keys and values for every key, and stores every logit; here a block's INK2_PR = INK2_PQ x 3 rows (query qi, head g
// of the group: row 3 qi + g) share each K and V tile of INK2_PK keys, staged once into shared memory (a q8 key's
// value (float)q * d exactly as ink2_kvq8_at computes it: (float)q by the 2^23 offset, times d). Every value and every
// order of the pair is kept:
// - k_ink2_attn_pmax[_q8] (pass 1): grid (query tiles, nkv, key splits of INK2_PS keys). Every admitted logit by
//   k_ink2_attn_logits's expression: the serial fmaf over e ascending from 0, then s * scale + the bias of d < ext as
//   ONE fmaf (written out, so no mul is left beside an add for the JIT to fuse or not); and each row's maximum over
//   its split, pm[(i * nh + h) * ns + split]. The maximum is exact in any order, which is why it may be split and
//   reduced in any order: fmaxf returns one of its operands (a NaN only if both are), so the same set of logits gives
//   the same maximum whatever the order, up to the sign of a zero; and the sign of a zero maximum moves no value that
//   uses it (x - (+0) and x - (-0) are x for x != 0, and expf of either zero is 1).
// - k_ink2_attn_pcore[_q8] (pass 2): grid (query tiles, nkv). Each row's maximum over its sink and pass 1's partials
//   (fmaxf, as above); then the block's key tiles ascending, from its first query's lo to its last query (one span of
//   the ring: at most a window plus 15 keys, or the call's keys): the same logits again, e = expf(logit - max) (the
//   pair's value), zero outside the row's range; each row's 32-key chunks counted from ITS OWN lo (the pair's
//   r = key - lo), so a chunk may span two tiles: e is kept for three tiles (es4[t % 3]), and tile t - 1's chunks
//   are summed while tile t's logits are computed. A chunk is summed by the pair's own tree: by the shuffles
//   (__shfl_down from 16 across a warp, lane x holding the chunk's key x, zero past the row's last key), a warp's 6
//   rows' trees interleaved; or, when every chunk a warp takes is a whole tile (a full layer's rows), by one lane a
//   row in registers in the same tree (lane 0's value: t16[x] = e[x] + e[x + 16], then t8, t4, t2). The chunk's
//   sum is added to the row's sum in ascending order; each
//   (row, dimension)'s fmaf chain runs over the row's keys ascending, a key outside the row's range skipped (not
//   added as a zero); one division by (sum + expf(sink - max)).
// Bits: tests/test_inkling2_cuda.c (pc): the reference kernel against these, float32 and q8, full and sliding calls,
// chunks across the window's start and every residue of a row's lo against a chunk and a tile; the CUDA gate's
// ink2-prompt-core step, the rows with and without TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1 (the pair).
// Each pass declares more shared memory than a launch gets by default: a device that will not give it (a 64 KB
// card) runs the pair.
#define INK2_PQ 16
#define INK2_PK 32
#define INK2_PR 48
#define INK2_PS 2048
#define INK2_PT 256
struct ink2_pc_smem {
    // pass 1 uses only the fields up to vs (INK2_PM_SMEM bytes)
    float4 qs4[32][INK2_PR];           // q of row r, dimensions 4x .. 4x + 3
    float4 ks4[32][INK2_PK + 1];       // the tile's K, key k, dimensions 4x .. 4x + 3 (pitch 33: conflict-free stores)
    uint2 kraw[INK2_PK * 17];          // a q8 tile's K head slices as loaded (17 8-byte words a key)
    float red[4][INK2_PR];
    int pq[INK2_PQ], lq[INK2_PQ];
    float vs[INK2_PK][132];            // the tile's V, key k, dimension d
    float4 es4[3][INK2_PK / 4][INK2_PR];  // e of row r, keys 4x .. 4x + 3 of tile t (buffer t % 3): tile t - 1's are
                                          // summed while tile t's are written, with tile t - 2's for a chunk from a
                                          // row's own lo that spans two tiles
    uint2 vraw[INK2_PK * 17];
    float mx[INK2_PR], tot[INK2_PR];
};
// the host's INK2_PM_SMEM_HOST and INK2_PC_SMEM_HOST (src/cuda.c): pass 1 declares the fields before vs, pass 2 all
static_assert(__builtin_offsetof(ink2_pc_smem, vs) == 46720, "pass 1's shared memory (INK2_PM_SMEM_HOST)");
static_assert(sizeof(ink2_pc_smem) == 86784, "pass 2's shared memory (INK2_PC_SMEM_HOST)");

// the words of tile jt's keys in registers: q8, a key's 136-byte head slice as 17 8-byte words (x = tid + 256 j, key
// x / 17); float32, a key's 32 float4 (x = tid + 256 j, key x / 32)
template <bool Q8> struct ink2_pc_words { uint2 w[Q8 ? 3 : 1]; float4 f[Q8 ? 1 : 4]; };
template <bool Q8>
__device__ __forceinline__ void ink2_pc_load(ink2_pc_words<Q8> &X, const float *rf, const float *rft,
                                             const unsigned char *r8, const unsigned char *r8t,
                                             int jt, int jlo, int jhi, int s0, int kh, const ink2_attn_args &a) {
    const int tid = threadIdx.x;
    if (Q8) {
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int x = tid + INK2_PT * j, k = x / 17;
            X.w[j] = make_uint2(0u, 0u);
            if (x < INK2_PK * 17 && jt + k <= jhi) {
                int row = s0 + (jt + k - jlo);
                if (row >= a.R) row -= a.R;
                X.w[j] = ((const uint2 *)(ink2_ring_q8(r8, r8t, a.head_rows, row, a.C) + (ulong64)kh * 136))[x - k * 17];
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int x = tid + INK2_PT * j, k = x >> 5;
            X.f[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (jt + k <= jhi) {
                int row = s0 + (jt + k - jlo);
                if (row >= a.R) row -= a.R;
                X.f[j] = ((const float4 *)(ink2_ring_f32(rf, rft, a.head_rows, row, a.C) + (ulong64)kh * 128))[x & 31];
            }
        }
    }
}
// half (H) of a q8 key's block: values H * 16 .. H * 16 + 15 of the block (v[l] is value H * 16 + l)
template <int A, int H>
__device__ __forceinline__ void ink2_pc_dec16_a(const unsigned int *w9, float v[16]) {
    enum { W0 = (A + 2 + H * 16) >> 2, W1 = (A + 2 + H * 16 + 15) >> 2 };
    unsigned int kw[W1 - W0 + 1];
#pragma unroll
    for (int c = 0; c <= W1 - W0; c++) kw[c] = w9[W0 + c] ^ 0x80808080u;
    const float dd = __half2float(__ushort_as_half((unsigned short)(w9[0] >> (A * 8))));
#pragma unroll
    for (int l = 0; l < 16; l++) {
        const int B = A + 2 + H * 16 + l;   // byte B of the slice: 0x4B0000 | (q ^ 0x80), then less 2^23 + 128
        v[l] = (__int_as_float(__byte_perm(kw[(B >> 2) - W0], 0x4B000000u, 0x7540 | (B & 3))) - 8388736.0f) * dd;
    }
}
__device__ __forceinline__ void ink2_pc_dec16(const uint2 *raw, int k, int qb, int hh, float v[16]) {
    const unsigned int *w9 = (const unsigned int *)raw + k * 34 + ((qb * 34) >> 2);
    if (qb & 1) { if (hh) ink2_pc_dec16_a<2, 1>(w9, v); else ink2_pc_dec16_a<2, 0>(w9, v); }
    else { if (hh) ink2_pc_dec16_a<0, 1>(w9, v); else ink2_pc_dec16_a<0, 0>(w9, v); }
}
// rows, ranges and q of the block's queries (rows of query qi: 3 qi + g, head kh * 3 + g)
__device__ __forceinline__ void ink2_pc_rows(ink2_pc_smem &S, const float *q, const int *pos, int i0, int nq, int kh,
                                             const ink2_attn_args &a) {
    const int tid = threadIdx.x;
    if (tid < INK2_PQ) {
        const int p = tid < nq ? pos[i0 + tid] : -1;
        S.pq[tid] = p;
        S.lq[tid] = tid < nq ? (a.global ? 0 : (p - a.window + 1 > 0 ? p - a.window + 1 : 0)) : 0x7fffffff;
    }
    for (int x = tid; x < INK2_PQ * 96; x += INK2_PT) {   // query x / 96, head (x / 32) % 3, dimensions 4 (x % 32) ..
        const int qi = x / 96, g = (x / 32) % 3, eq = x & 31;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < nq) v = ((const float4 *)(q + (ulong64)(i0 + qi) * a.Q + (ulong64)kh * 384))[g * 32 + eq];
        S.qs4[eq][qi * 3 + g] = v;
    }
}
// the tile's K into ks4, V into vs (q8: from kraw / vraw, thread t decodes half t / 128 of key t % 32's block
// (t / 32) % 4; float32: the words as loaded)
template <bool Q8>
__device__ __forceinline__ void ink2_pc_stage_k(ink2_pc_smem &S, const ink2_pc_words<Q8> &X) {
    const int tid = threadIdx.x;
    if (Q8) {
        const int k = tid & 31, qb = (tid >> 5) & 3, hh = tid >> 7;
        float v[16];
        ink2_pc_dec16(S.kraw, k, qb, hh, v);
#pragma unroll
        for (int u = 0; u < 4; u++) S.ks4[qb * 8 + hh * 4 + u][k] = make_float4(v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++) { const int x = tid + INK2_PT * j; S.ks4[x & 31][x >> 5] = X.f[j]; }
    }
}
template <bool Q8>
__device__ __forceinline__ void ink2_pc_stage_v(ink2_pc_smem &S, const ink2_pc_words<Q8> &X) {
    const int tid = threadIdx.x;
    if (Q8) {
        const int k = tid & 31, qb = (tid >> 5) & 3, hh = tid >> 7;
        float v[16];
        ink2_pc_dec16(S.vraw, k, qb, hh, v);
#pragma unroll
        for (int u = 0; u < 4; u++)
            *(float4 *)&S.vs[k][qb * 32 + hh * 16 + 4 * u] = make_float4(v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++) { const int x = tid + INK2_PT * j; *(float4 *)&S.vs[x >> 5][4 * (x & 31)] = X.f[j]; }
    }
}
// the logits of the thread's 3 rows (query rg's heads) x 2 keys (2 kg, 2 kg + 1) of tile jt, each the pair's
// expression; valid[kk]: key 2 kg + kk is in query rg's range
__device__ __forceinline__ void ink2_pc_qk(const ink2_pc_smem &S, int rg, int kg, int jt, int kh, const float *rl,
                                           int i0, int nq, float l[3][2], bool valid[2], const ink2_attn_args &a) {
    float s[3][2];
#pragma unroll
    for (int r = 0; r < 3; r++) { s[r][0] = 0.0f; s[r][1] = 0.0f; }
#pragma unroll 4
    for (int eq = 0; eq < 32; eq++) {
        const float4 k0 = S.ks4[eq][2 * kg], k1 = S.ks4[eq][2 * kg + 1];
#pragma unroll
        for (int r = 0; r < 3; r++) {
            const float4 qv = S.qs4[eq][3 * rg + r];
            s[r][0] = fmaf(qv.x, k0.x, s[r][0]); s[r][1] = fmaf(qv.x, k1.x, s[r][1]);
            s[r][0] = fmaf(qv.y, k0.y, s[r][0]); s[r][1] = fmaf(qv.y, k1.y, s[r][1]);
            s[r][0] = fmaf(qv.z, k0.z, s[r][0]); s[r][1] = fmaf(qv.z, k1.z, s[r][1]);
            s[r][0] = fmaf(qv.w, k0.w, s[r][0]); s[r][1] = fmaf(qv.w, k1.w, s[r][1]);
        }
    }
    const int p = S.pq[rg], lo = S.lq[rg];
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
        const int j = jt + 2 * kg + kk, d = p - j;
        valid[kk] = rg < nq && j >= lo && j <= p;
#pragma unroll
        for (int r = 0; r < 3; r++) {
            float b = 0.0f;
            if (valid[kk] && d < a.ext) b = rl[((ulong64)(i0 + rg) * a.nh + kh * 3 + r) * a.ext + d];
            l[r][kk] = fmaf(s[r][kk], a.scale, b);   // the pair's s * scale + bias, as ONE fmaf, written out
        }
    }
}

template <bool Q8>
__device__ __forceinline__ void ink2_pmax_body(const float *q, const float *kf, const float *kft,
                                               const unsigned char *k8, const unsigned char *k8t, const float *rl,
                                               const int *pos, float *pm, int T, int ns, const ink2_attn_args &a) {
    extern __shared__ __align__(16) unsigned char pc_dyn[];
    ink2_pc_smem &S = *(ink2_pc_smem *)pc_dyn;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, kh = blockIdx.y, i0 = blockIdx.x * INK2_PQ;
    const int nq = T - i0 < INK2_PQ ? T - i0 : INK2_PQ, split = blockIdx.z;
    ink2_pc_rows(S, q, pos, i0, nq, kh, a);
    __syncthreads();
    const int jlo = S.lq[0], jhi = S.pq[nq - 1], s0 = jlo % a.R, nt = (jhi - jlo + INK2_PK) / INK2_PK;
    const int t0 = split * (INK2_PS / INK2_PK), t1 = t0 + INK2_PS / INK2_PK < nt ? t0 + INK2_PS / INK2_PK : nt;
    const int rg = (w >> 2) * 8 + (lane >> 2), kg = (w & 3) * 4 + (lane & 3);
    float m[3] = { -INFINITY, -INFINITY, -INFINITY };
    if (t0 < t1) {
        ink2_pc_words<Q8> XK;
        ink2_pc_load<Q8>(XK, kf, kft, k8, k8t, jlo + t0 * INK2_PK, jlo, jhi, s0, kh, a);
        if (Q8) {
#pragma unroll
            for (int j = 0; j < 3; j++) if (tid + INK2_PT * j < INK2_PK * 17) S.kraw[tid + INK2_PT * j] = XK.w[j];
            __syncthreads();
        }
        ink2_pc_stage_k<Q8>(S, XK);
        if (t0 + 1 < t1) ink2_pc_load<Q8>(XK, kf, kft, k8, k8t, jlo + (t0 + 1) * INK2_PK, jlo, jhi, s0, kh, a);
        __syncthreads();
        for (int t = t0; t < t1; t++) {
            const int jt = jlo + t * INK2_PK;
            float l[3][2];
            bool valid[2];
            ink2_pc_qk(S, rg, kg, jt, kh, rl, i0, nq, l, valid, a);
#pragma unroll
            for (int kk = 0; kk < 2; kk++)
                if (valid[kk])
#pragma unroll
                    for (int r = 0; r < 3; r++) m[r] = fmaxf(m[r], l[r][kk]);
            if (Q8 && t + 1 < t1) {
#pragma unroll
                for (int j = 0; j < 3; j++) if (tid + INK2_PT * j < INK2_PK * 17) S.kraw[tid + INK2_PT * j] = XK.w[j];
            }
            __syncthreads();
            if (t + 1 < t1) {
                ink2_pc_stage_k<Q8>(S, XK);
                if (t + 2 < t1) ink2_pc_load<Q8>(XK, kf, kft, k8, k8t, jlo + (t + 2) * INK2_PK, jlo, jhi, s0, kh, a);
            }
            __syncthreads();
        }
    }
    // each row's maximum over the split: the 16 threads of query rg (4 lanes of a warp, 4 warps), fmaxf (order-free)
#pragma unroll
    for (int r = 0; r < 3; r++) {
        m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 1));
        m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 2));
        if ((lane & 3) == 0) S.red[w & 3][3 * rg + r] = m[r];
    }
    __syncthreads();
    if (tid < 3 * nq) {
        const float v = fmaxf(fmaxf(S.red[0][tid], S.red[1][tid]), fmaxf(S.red[2][tid], S.red[3][tid]));
        pm[((ulong64)(i0 + tid / 3) * a.nh + kh * 3 + tid % 3) * ns + split] = v;
    }
}

// the chunk trees of tile tt (jt its first key) for warp w's rows 6 w + rr: each pass sums the next completed chunk of
// every row that has one, the 6 rows' trees interleaved (independent shuffle chains); a row's own tree and the order
// of its sums are the pair's. ec: tile tt's e, ep: tile tt - 1's
__device__ __forceinline__ void ink2_pc_trees(const float *ec, const float *ep, int jt, int w, int lane, int ncs[6],
                                              const int prw[6], float &sum) {
    const int tend = jt + INK2_PK - 1;
    for (;;) {
        bool take[6], any = false, whole = true;
#pragma unroll
        for (int rr = 0; rr < 6; rr++) {
            take[rr] = ncs[rr] <= prw[rr] && (ncs[rr] + 31 <= tend || prw[rr] <= tend);
            any |= take[rr];
            whole &= !take[rr] || (ncs[rr] == jt && prw[rr] >= tend);
        }
        if (!any) break;
        if (whole) {
            // every chunk taken is this tile's 32 keys whole (a full layer's rows): lane rr < 6 forms row 6 w + rr's
            // tree in registers from 8 float4, the same tree the shuffles form (lane 0's value of __shfl_down from 16)
            if (lane < 6) {
                bool tk = false;
#pragma unroll
                for (int rr = 0; rr < 6; rr++) tk |= rr == lane && take[rr];
                if (tk) {
                    const int row = 6 * w + lane;
                    float e[32];
#pragma unroll
                    for (int u = 0; u < 8; u++) {
                        const float4 v = ((const float4 *)ec)[u * INK2_PR + row];
                        e[4 * u] = v.x; e[4 * u + 1] = v.y; e[4 * u + 2] = v.z; e[4 * u + 3] = v.w;
                    }
                    float t16[16], t8[8], t4[4], t2[2];
#pragma unroll
                    for (int x = 0; x < 16; x++) t16[x] = e[x] + e[x + 16];
#pragma unroll
                    for (int x = 0; x < 8; x++) t8[x] = t16[x] + t16[x + 8];
#pragma unroll
                    for (int x = 0; x < 4; x++) t4[x] = t8[x] + t8[x + 4];
#pragma unroll
                    for (int x = 0; x < 2; x++) t2[x] = t4[x] + t4[x + 2];
                    sum += t2[0] + t2[1];
                }
            }
#pragma unroll
            for (int rr = 0; rr < 6; rr++) if (take[rr]) ncs[rr] += 32;
            continue;
        }
        float cs[6];
#pragma unroll
        for (int rr = 0; rr < 6; rr++) {
            const int row = 6 * w + rr, key = ncs[rr] + lane, o = key - jt;
            cs[rr] = !take[rr] || key > prw[rr] ? 0.0f
                     : o >= 0 ? ec[((o >> 2) * INK2_PR + row) * 4 + (o & 3)]
                              : ep[(((o + INK2_PK) >> 2) * INK2_PR + row) * 4 + ((o + INK2_PK) & 3)];
        }
#pragma unroll
        for (int of = 16; of > 0; of >>= 1)
#pragma unroll
            for (int rr = 0; rr < 6; rr++) cs[rr] += __shfl_down_sync(0xffffffffu, cs[rr], of);
#pragma unroll
        for (int rr = 0; rr < 6; rr++) {
            const float c0 = __shfl_sync(0xffffffffu, cs[rr], 0);
            if (take[rr]) {
                if (lane == rr) sum += c0;
                ncs[rr] += 32;
            }
        }
    }
}

template <bool Q8>
__device__ __forceinline__ void ink2_pcore_body(const float *q, const float *kf, const float *kft,
                                                const unsigned char *k8, const unsigned char *k8t,
                                                const float *vf, const float *vft,
                                                const unsigned char *v8, const unsigned char *v8t,
                                                const float *rl, const float *sk,
                                                const int *pos, const float *pm, float *att, int T, int ns,
                                                const ink2_attn_args &a) {
    extern __shared__ __align__(16) unsigned char pc_dyn[];
    ink2_pc_smem &S = *(ink2_pc_smem *)pc_dyn;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, kh = blockIdx.y, i0 = blockIdx.x * INK2_PQ;
    const int nq = T - i0 < INK2_PQ ? T - i0 : INK2_PQ;
    ink2_pc_rows(S, q, pos, i0, nq, kh, a);
    // the maximum over the sink and pass 1's partials (fmaxf: order-free, as there)
    if (tid < 3 * nq) {
        const ulong64 ih = (ulong64)(i0 + tid / 3) * a.nh + kh * 3 + tid % 3;
        float m = sk[ih];
        for (int s = 0; s < ns; s++) m = fmaxf(m, pm[ih * ns + s]);
        S.mx[tid] = m;
    }
    __syncthreads();
    const int jlo = S.lq[0], jhi = S.pq[nq - 1], s0 = jlo % a.R, nt = (jhi - jlo + INK2_PK) / INK2_PK;
    const int lo_max = S.lq[nq - 1], p_min = S.pq[0];
    // QK: query rg (its 3 rows), keys 2 kg, 2 kg + 1; PV: rows 6 r6 .. + 5 (queries 2 r6, 2 r6 + 1), dimensions 4 dg ..
    const int rg = (w >> 2) * 8 + (lane >> 2), kg = (w & 3) * 4 + (lane & 3);
    const int r6 = lane >> 2, dg = w * 4 + (lane & 3);
    float mxr[3];
#pragma unroll
    for (int r = 0; r < 3; r++) mxr[r] = S.mx[3 * rg + r];
    float acc[6][4];
#pragma unroll
    for (int r = 0; r < 6; r++) for (int d = 0; d < 4; d++) acc[r][d] = 0.0f;
    // the sums: warp w's rows 6 w + rr (rr < 6), each chunk by the pair's shuffle tree across the warp; lane rr holds
    // row 6 w + rr's sum; ncs: the start of the row's next chunk (from its own lo), p: its last key
    float sum = 0.0f;
    int ncs[6], prw[6];
#pragma unroll
    for (int rr = 0; rr < 6; rr++) {
        const int qi = (6 * w + rr) / 3;
        ncs[rr] = qi < nq ? S.lq[qi] : 0x7fffffff;
        prw[rr] = qi < nq ? S.pq[qi] : -1;
    }
    // the prologue: K of tile 0 staged; V of tile 0 in shared (q8: raw) or registers (float32); K of tile 1 loading
    ink2_pc_words<Q8> XK, XV;
    ink2_pc_load<Q8>(XK, kf, kft, k8, k8t, jlo, jlo, jhi, s0, kh, a);
    if (Q8) {
#pragma unroll
        for (int j = 0; j < 3; j++) if (tid + INK2_PT * j < INK2_PK * 17) S.kraw[tid + INK2_PT * j] = XK.w[j];
        __syncthreads();
    }
    ink2_pc_stage_k<Q8>(S, XK);
    ink2_pc_load<Q8>(XV, vf, vft, v8, v8t, jlo, jlo, jhi, s0, kh, a);
    if (Q8) {
#pragma unroll
        for (int j = 0; j < 3; j++) if (tid + INK2_PT * j < INK2_PK * 17) S.vraw[tid + INK2_PT * j] = XV.w[j];
    }
    if (nt > 1) ink2_pc_load<Q8>(XK, kf, kft, k8, k8t, jlo + INK2_PK, jlo, jhi, s0, kh, a);
    __syncthreads();
    for (int t = 0; t < nt; t++) {
        const int jt = jlo + t * INK2_PK, cb = t % 3;
        // A: the tile's logits and e (zero outside the row's range) into es4[cb]; V of this tile staged (q8: decoded
        // from vraw; float32: from the registers); K of the next tile's words to kraw (q8); V of the next tile loading
        {
            float l[3][2];
            bool valid[2];
            ink2_pc_qk(S, rg, kg, jt, kh, rl, i0, nq, l, valid, a);
#pragma unroll
            for (int r = 0; r < 3; r++) {
                const float e0 = valid[0] ? expf(l[r][0] - mxr[r]) : 0.0f;
                const float e1 = valid[1] ? expf(l[r][1] - mxr[r]) : 0.0f;
                *(float2 *)((float *)&S.es4[cb][kg >> 1][3 * rg + r] + 2 * (kg & 1)) = make_float2(e0, e1);
            }
            // tile t - 1's chunks, beside this tile's logits (its e and tile t - 2's are not written in this phase)
            if (t > 0)
                ink2_pc_trees((const float *)&S.es4[(t + 2) % 3][0][0], (const float *)&S.es4[(t + 1) % 3][0][0],
                              jt - INK2_PK, w, lane, ncs, prw, sum);
            ink2_pc_stage_v<Q8>(S, XV);
            if (Q8 && t + 1 < nt) {
#pragma unroll
                for (int j = 0; j < 3; j++) if (tid + INK2_PT * j < INK2_PK * 17) S.kraw[tid + INK2_PT * j] = XK.w[j];
            }
            if (t + 1 < nt) ink2_pc_load<Q8>(XV, vf, vft, v8, v8t, jt + INK2_PK, jlo, jhi, s0, kh, a);
        }
        __syncthreads();
        // C: the warp's rows' completed chunks summed; the chains over the tile's keys ascending (a key outside a
        // row's range skipped); K of the next tile staged; V of the next tile's words to vraw (q8); K two ahead loading
        {
            const bool full = jt >= lo_max && jt + INK2_PK - 1 <= p_min;
            int qa_lo = 0, qa_hi = -1, qb_lo = 0, qb_hi = -1;
            if (!full) {
                if (2 * r6 < nq) { qa_lo = S.lq[2 * r6]; qa_hi = S.pq[2 * r6]; }
                if (2 * r6 + 1 < nq) { qb_lo = S.lq[2 * r6 + 1]; qb_hi = S.pq[2 * r6 + 1]; }
            }
#pragma unroll 2
            for (int kq = 0; kq < INK2_PK / 4; kq++) {
                float4 e4[6], v4[4];
#pragma unroll
                for (int r = 0; r < 6; r++) e4[r] = S.es4[cb][kq][6 * r6 + r];
#pragma unroll
                for (int u = 0; u < 4; u++) v4[u] = *(const float4 *)&S.vs[4 * kq + u][4 * dg];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const int key = jt + 4 * kq + u;
                    const bool va = full || (key >= qa_lo && key <= qa_hi), vb = full || (key >= qb_lo && key <= qb_hi);
                    const float vv[4] = { v4[u].x, v4[u].y, v4[u].z, v4[u].w };
#pragma unroll
                    for (int r = 0; r < 6; r++) {
                        const float ev = u == 0 ? e4[r].x : u == 1 ? e4[r].y : u == 2 ? e4[r].z : e4[r].w;
                        if (r < 3 ? va : vb)
#pragma unroll
                            for (int d = 0; d < 4; d++) acc[r][d] = fmaf(ev, vv[d], acc[r][d]);
                    }
                }
            }
        }
        if (t + 1 < nt) {
            ink2_pc_stage_k<Q8>(S, XK);
            if (Q8) {
#pragma unroll
                for (int j = 0; j < 3; j++) if (tid + INK2_PT * j < INK2_PK * 17) S.vraw[tid + INK2_PT * j] = XV.w[j];
            }
            if (t + 2 < nt) ink2_pc_load<Q8>(XK, kf, kft, k8, k8t, jt + 2 * INK2_PK, jlo, jhi, s0, kh, a);
        }
        __syncthreads();
    }
    // the last tile's chunks
    if (nt > 0)
        ink2_pc_trees((const float *)&S.es4[(nt - 1) % 3][0][0], (const float *)&S.es4[(nt + 1) % 3][0][0],
                      jlo + (nt - 1) * INK2_PK, w, lane, ncs, prw, sum);
    if (lane < 6) {
        const int row = 6 * w + lane;
        if (row < 3 * nq) S.tot[row] = sum + expf(sk[(ulong64)(i0 + row / 3) * a.nh + kh * 3 + row % 3] - S.mx[row]);
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 6; r++) {
        const int row = 6 * r6 + r, qi = row / 3, g = row % 3;
        if (qi < nq) {
            float4 o;
            o.x = acc[r][0] / S.tot[row]; o.y = acc[r][1] / S.tot[row]; o.z = acc[r][2] / S.tot[row]; o.w = acc[r][3] / S.tot[row];
            *(float4 *)(att + (ulong64)(i0 + qi) * a.Q + (ulong64)(kh * 3 + g) * 128 + 4 * dg) = o;
        }
    }
}
extern "C" __global__ void __launch_bounds__(INK2_PT, 2) k_ink2_attn_pmax_q8(const float *q, const unsigned char *kr,
        const unsigned char *kt, const float *rl, const int *pos, float *pm, int T, int ns, ink2_attn_args a) {
    ink2_pmax_body<true>(q, NULL, NULL, kr, kt, rl, pos, pm, T, ns, a);
}
extern "C" __global__ void __launch_bounds__(INK2_PT, 2) k_ink2_attn_pmax(const float *q, const float *kr,
        const float *kt, const float *rl, const int *pos, float *pm, int T, int ns, ink2_attn_args a) {
    ink2_pmax_body<false>(q, kr, kt, NULL, NULL, rl, pos, pm, T, ns, a);
}
extern "C" __global__ void __launch_bounds__(INK2_PT, 1) k_ink2_attn_pcore_q8(const float *q, const unsigned char *kr,
        const unsigned char *kt, const unsigned char *vr, const unsigned char *vt, const float *rl, const float *sk,
        const int *pos, const float *pm, float *att, int T, int ns, ink2_attn_args a) {
    ink2_pcore_body<true>(q, NULL, NULL, kr, kt, NULL, NULL, vr, vt, rl, sk, pos, pm, att, T, ns, a);
}
extern "C" __global__ void __launch_bounds__(INK2_PT, 1) k_ink2_attn_pcore(const float *q, const float *kr,
        const float *kt, const float *vr, const float *vt, const float *rl, const float *sk, const int *pos,
        const float *pm, float *att, int T, int ns, ink2_attn_args a) {
    ink2_pcore_body<false>(q, kr, kt, NULL, NULL, vr, vt, NULL, NULL, rl, sk, pos, pm, att, T, ns, a);
}

// R4.48.64.22.7 (D2): the one-query core over a q8 ring, at depth. k_ink2_attn_dcore_q8's grid (one block per 32 of the
// head's dimensions db and K/V head kh), its tiles of INK2_DC_K keys in two shared buffers, its chains and its sums:
// every value and every order kept. What moves is how the operands arrive. At 98K keys the core waited on its V
// reads (each block reads a 34-byte slice of every 1,088-byte row), so:
// - the maximum over each head's keys and its sink in ONE pass for the group's heads (the group's logits of key r
//   loaded together); the maximum is exact in any order (fmaxf returns one of its operands), so it is the same value,
//   up to the sign of a zero when a head's maximum is a zero: that cannot move a row, since the maximum enters only
//   expf(logit - max) and expf(sink - max), and x - (+0) and x - (-0) are x for x != 0 while either zero gives expf 1;
// - eight staging warps (INK2_DW_T = 384 threads: warps 0 .. INK2_DC_G - 1 the chains as before, warps INK2_DC_G ..
//   11 the staging) instead of four;
// - a key's V slice read as 9 4-byte words from the slice's 4-byte boundary below it (36 bytes; the rows' bytes a
//   multiple of 4, C a multiple of 64, so the words never leave the row), stored to shared memory as words; the
//   decode reads the same 17 halfwords from there (one halfword in when the slice starts at 2 mod 4), and each key's
//   32 values are decoded by two threads, 16 each, by the core's own expression ((float)q exactly by the 2^23
//   offset, times d: ink2_kvq8_at's product);
// - INK2_DW_D tiles of words in flight in the staging warps' registers: at iteration t the staging warps load tile
//   t + INK2_DW_D into the slot tile t left and stage tile t + 1, so a load has INK2_DW_D - 1 iterations to land.
// The logits of chunk sw (sw < 4) of each head and e = expf(logit - max) as before, by the first four staging warps.
// Under RUNNER_INKLING2_CUDA_DECODE_WIDE=1 (src/cuda.c; default off until its Windows CUDA run); off, k_ink2_attn_dcore_q8.
// Bits: tests/test_inkling2_cuda.c (n8) and (dc8): the reference kernel and k_ink2_attn_dcore_q8 against this kernel,
// the boundary rows included. hd a multiple of 32 up to INK2_DL_HD, nh / nkv at most INK2_DC_G, C a multiple of 64, the
// rings 16-byte aligned; otherwise k_ink2_attn_dcore_q8.
#define INK2_DW_T 384
#define INK2_DW_D 4
extern "C" __global__ void __launch_bounds__(INK2_DW_T, 1) k_ink2_attn_dcore_w_q8(const unsigned char *v8,
                                                                               const unsigned char *v8t,
                                                                               const float *sk,
                                                                               const int *pos, const float *lg, float *att,
                                                                               int nks, ink2_attn_args a) {
    enum { NW = INK2_DW_T / 32, NST = INK2_DW_T - INK2_DC_G * 32, NWJ = (INK2_DC_K * 9 + NST - 1) / NST };
    __shared__ __align__(16) float vt[2][32][INK2_DC_K + 4];   // a tile's values, dimension-major: vt[b][lane][key]
    __shared__ __align__(16) float se[2][INK2_DC_G][INK2_DC_K];
    __shared__ unsigned vraw[INK2_DC_K * 9];                    // a tile's V words as loaded, 9 a key
    __shared__ float red[INK2_DC_G][NW];
    __shared__ float mx[INK2_DC_G];
    const int db = blockIdx.x, kh = blockIdx.y, i = blockIdx.z, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int ng = a.nh / a.nkv, pi = pos[i];
    const int lo = a.global ? 0 : (pi - a.window + 1 > 0 ? pi - a.window + 1 : 0);
    const int nk = pi - lo + 1, s0 = lo % a.R, nt = (nk + INK2_DC_K - 1) / INK2_DC_K;
    {   // the maximum over each head's keys and its sink, the group's heads in one pass
        float m[INK2_DC_G];
#pragma unroll
        for (int g = 0; g < INK2_DC_G; g++) m[g] = g < ng ? sk[(ulong64)i * a.nh + kh * ng + g] : 0.0f;
        const float *l0 = lg + ((ulong64)i * a.nh + kh * ng) * nks;
#pragma unroll 8
        for (int r = tid; r < nk; r += INK2_DW_T) {
#pragma unroll
            for (int g = 0; g < INK2_DC_G; g++)
                if (g < ng) m[g] = fmaxf(m[g], l0[(ulong64)g * nks + r]);
        }
#pragma unroll
        for (int g = 0; g < INK2_DC_G; g++) {
            float x = m[g];
            for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
            if (g < ng && lane == 0) red[g][w] = x;
        }
    }
    __syncthreads();
    if (tid < ng) {
        float m = red[tid][0];
        for (int x = 1; x < NW; x++) m = fmaxf(m, red[tid][x]);
        mx[tid] = m;
    }
    __syncthreads();
    float mxr[INK2_DC_G];
#pragma unroll
    for (int g = 0; g < INK2_DC_G; g++) mxr[g] = g < ng ? mx[g] : 0.0f;
    const bool stg = w >= INK2_DC_G;
    const int st = tid - INK2_DC_G * 32, sw = w - INK2_DC_G;   // staging thread 0 .. 255, staging warp 0 .. 7
    const unsigned boff = (unsigned)(((kh * a.hd) / 32 + db) * 34), boff4 = boff & ~3u, lead = (boff & 2u) >> 1;
    struct words { unsigned u[NWJ]; float lp[INK2_DC_G]; } X[INK2_DW_D];   // INK2_DW_D tiles' words in flight
    // the words of the tile at key r0: staging thread st's j-th word x = st + NST j is word x % 9 of key x / 9; and the
    // logits of chunk sw (sw < 4) of each head
    auto load = [&](int r0, words &Y) {
#pragma unroll
        for (int j = 0; j < NWJ; j++) {
            const int x = st + NST * j, k = x / 9;
            if (x < INK2_DC_K * 9 && r0 + k < nk) {
                int row = s0 + r0 + k;
                if (row >= a.R) row -= a.R;
                Y.u[j] = ((const unsigned *)(ink2_ring_q8(v8, v8t, a.head_rows, row, a.C) + boff4))[x - k * 9];
            }
        }
#pragma unroll
        for (int g = 0; g < INK2_DC_G; g++)
            if (sw < 4 && g < ng && r0 + sw * 32 + lane < nk) Y.lp[g] = lg[((ulong64)i * a.nh + kh * ng + g) * nks + r0 + sw * 32 + lane];
    };
    // tile r0 into buffer b: key st % 128's values 16 (st / 128) .. + 15, each (float)q * d as ink2_kvq8_at computes it;
    // then e = expf(logit - max) of chunk sw of each head (zero past the range)
    auto stage = [&](int r0, int b, const words &Y) {
        const int n = nk - r0 < INK2_DC_K ? nk - r0 : INK2_DC_K;
#pragma unroll
        for (int j = 0; j < NWJ; j++) {
            const int x = st + NST * j;
            if (x < INK2_DC_K * 9 && x / 9 < n) vraw[x] = Y.u[j];
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");   // the staging warps (NST threads)
        const int key = st & (INK2_DC_K - 1), hh = st >> 7;
        if (key < n) {
            const unsigned short *wv = (const unsigned short *)(vraw + key * 9) + lead;
            const float dd = __half2float(__ushort_as_half(wv[0]));
#pragma unroll
            for (int l2i = 0; l2i < 8; l2i++) {   // two values a halfword: (float)q exactly, by the 2^23 offset
                const int l2 = hh * 8 + l2i;
                const unsigned int u = (unsigned int)wv[1 + l2] ^ 0x8080u;
                vt[b][2 * l2][key] = (__int_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - 8388736.0f) * dd;
                vt[b][2 * l2 + 1][key] = (__int_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - 8388736.0f) * dd;
            }
        }
#pragma unroll
        for (int g = 0; g < INK2_DC_G; g++)
            if (sw < 4 && g < ng && sw * 32 < n) se[b][g][sw * 32 + lane] = sw * 32 + lane < n ? expf(Y.lp[g] - mxr[g]) : 0.0f;
    };
    if (stg) {
#pragma unroll
        for (int u = 0; u < INK2_DW_D; u++)
            if (u < nt) load(u * INK2_DC_K, X[u]);
        stage(0, 0, X[0]);
    }
    __syncthreads();
    float acc = 0.0f, sum = 0.0f;
    // iteration t: the chains run tile t from buffer t % 2; the staging warps load tile t + INK2_DW_D into the slot
    // tile t left, then stage tile t + 1 into the other buffer. The chains are k_ink2_attn_dcore_q8's, unchanged.
    auto step = [&](int t, words &XL, const words &XS) {
        const int b = t & 1, r0 = t * INK2_DC_K, n = nk - r0 < INK2_DC_K ? nk - r0 : INK2_DC_K;
        if (stg) {
            if (t + INK2_DW_D < nt) load(r0 + INK2_DW_D * INK2_DC_K, XL);
            if (t + 1 < nt) stage(r0 + INK2_DC_K, b ^ 1, XS);
        } else if (w < ng) {
            const float *ev = se[b][w], *vv = vt[b][lane];
            for (int k = 0; k < n; k += 32) {
                float e[32], v[32];
#pragma unroll
                for (int u = 0; u < 8; u++) {
                    const float4 e4 = *(const float4 *)(ev + k + 4 * u);
                    e[4 * u] = e4.x; e[4 * u + 1] = e4.y; e[4 * u + 2] = e4.z; e[4 * u + 3] = e4.w;
                }
                if (k + 32 <= n) {
#pragma unroll
                    for (int u = 0; u < 8; u++) {
                        const float4 v4 = *(const float4 *)(vv + k + 4 * u);
                        v[4 * u] = v4.x; v[4 * u + 1] = v4.y; v[4 * u + 2] = v4.z; v[4 * u + 3] = v4.w;
                    }
                }
                float t16[16], t8[8], t4[4], t2[2];
#pragma unroll
                for (int x = 0; x < 16; x++) t16[x] = e[x] + e[x + 16];
#pragma unroll
                for (int x = 0; x < 8; x++) t8[x] = t16[x] + t16[x + 8];
#pragma unroll
                for (int x = 0; x < 4; x++) t4[x] = t8[x] + t8[x + 4];
#pragma unroll
                for (int x = 0; x < 2; x++) t2[x] = t4[x] + t4[x + 2];
                sum += t2[0] + t2[1];
                if (k + 32 <= n) {
#pragma unroll
                    for (int u = 0; u < 32; u++) acc = fmaf(e[u], v[u], acc);
                } else {
                    for (int u = 0; k + u < n; u++) acc = fmaf(ev[k + u], vv[k + u], acc);
                }
            }
        }
        __syncthreads();
    };
    for (int t = 0; t < nt; t += INK2_DW_D) {
#pragma unroll
        for (int u = 0; u < INK2_DW_D; u++)
            if (t + u < nt) step(t + u, X[u], X[(u + 1) % INK2_DW_D]);
    }
    if (w < ng) {
        const int hw = kh * ng + w;
        const float total = sum + expf(sk[(ulong64)i * a.nh + hw] - mx[w]);
        att[(ulong64)i * a.Q + (ulong64)hw * a.hd + db * 32 + lane] = acc / total;
    }
}

// Four-rows-per-warp coalesced Q6_K decode GEMV: loads the 8 x elements once per
// block across 4 rows, reads each block's 16 scale bytes + fp16 d in one coalesced
// 16-bit warp load + shuffle, and prefetches block b+1's weights across all 4 rows
// while multiplying block b. Preserves the exact per-half expression and even/odd
// block accumulators (s0 + s1, warp_sum) of k_gemv_q6_K_row / k_gemvb_q6_K_rb4.
static __device__ __forceinline__ void k_gemv_q6_K_mr4_row(MV_PARAMS) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    if (row0 >= (unsigned)a.n_out) return;
    const int nb = a.n_in / 256;
    const int is = (int)(lane >> 4);
    const uchar *rw[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        unsigned row = row0 + r < (unsigned)a.n_out ? row0 + r : row0;
        rw[r] = wb + a.w_off + (ulong64)row * nb * 210;
    }
    unsigned wq[4][2][3], wsc[4][2], wd[4];
    auto load_blk = [&](int bi) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const uchar *blk = rw[r] + (ulong64)bi * 210;
            const unsigned hdr = lane < 9 ? (unsigned)((const unsigned short *)(blk + 192))[lane] : 0u;
            wd[r] = __shfl_sync(0xffffffffu, hdr, 8);
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                const uchar *ql = blk + half * 64;
                const uchar *qh = blk + 128 + half * 32;
                wq[r][half][0] = ql[lane];
                wq[r][half][1] = ql[lane + 32];
                wq[r][half][2] = qh[lane];
                const unsigned s01 = __shfl_sync(0xffffffffu, hdr, 4 * half + 0);
                const unsigned s23 = __shfl_sync(0xffffffffu, hdr, 4 * half + 1);
                const unsigned s45 = __shfl_sync(0xffffffffu, hdr, 4 * half + 2);
                const unsigned s67 = __shfl_sync(0xffffffffu, hdr, 4 * half + 3);
                const unsigned sh = (unsigned)(is * 8);
                wsc[r][half] = ((s01 >> sh) & 0xFFu) |
                               (((s23 >> sh) & 0xFFu) << 8) |
                               (((s45 >> sh) & 0xFFu) << 16) |
                               (((s67 >> sh) & 0xFFu) << 24);
            }
        }
    };
    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (nb > 0) load_blk(0);
    for (int b = 0; b < nb; b++) {
        float d[4], c[4][2][4];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            d[r] = __half2float(__ushort_as_half((unsigned short)wd[r]));
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                unsigned l0 = wq[r][half][0], l1 = wq[r][half][1], h = wq[r][half][2];
                int q1 = (int)((l0 & 0xFu) | (((h >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((l1 & 0xFu) | (((h >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((l0 >> 4)   | (((h >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((l1 >> 4)   | (((h >> 6) & 3u) << 4)) - 32;
                unsigned sw = wsc[r][half];
                c[r][half][0] = (float)((int)(signed char)(sw & 0xFFu) * q1);
                c[r][half][1] = (float)((int)(signed char)((sw >> 8) & 0xFFu) * q2);
                c[r][half][2] = (float)((int)(signed char)((sw >> 16) & 0xFFu) * q3);
                c[r][half][3] = (float)((int)(signed char)(sw >> 24) * q4);
            }
        }
        if (b + 1 < nb) load_blk(b + 1);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const float *xp = x + (ulong64)b * 256 + half * 128;
            float xa = xp[lane], xb = xp[lane + 32], xc = xp[lane + 64], xd = xp[lane + 96];
            #pragma unroll
            for (int r = 0; r < 4; r++)
                acc[r] += d[r] * (c[r][half][0] * xa + c[r][half][1] * xb +
                                  c[r][half][2] * xc + c[r][half][3] * xd);
        }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (b & 1) s1[r] += acc[r]; else s0[r] += acc[r];
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        unsigned row = row0 + r;
        if (row < (unsigned)a.n_out) {
            float s = warp_sum(s0[r] + s1[r]);
            if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
        }
    }
}

// A grid row names one independent product. Its four warps execute the
// same output rows and the same reduction tree as the single-product entry.
extern "C" __global__ void k_ink2_dense_group(ink2_dense_group group) {
    const ink2_dense_product p = group.products[blockIdx.y];
    const mv_args a = { p.n_in, p.n_out, 0, 0, 1, p.n_in, p.n_out };
    const uchar *w = reinterpret_cast<const uchar *>(p.w);
    const float *x = reinterpret_cast<const float *>(p.x);
    float *y = reinterpret_cast<float *>(p.y);
    switch (p.type) {
        case 8: k_gemv_q8_0_row(w, x, y, a, nullptr); break;
        case 30: k_mv_bf16_row(w, x, y, a, nullptr); break;
        case 12: k_gemv_q4_K_row(w, x, y, a, nullptr); break;
        case 13: k_gemv_q5_K_row(w, x, y, a, nullptr); break;
        case 14: k_gemv_q6_K_mr4_row(w, x, y, a, nullptr); break;
    }
}

// ---------------------------------------------------------------- Qwen4 indexer (QSA) scores and selection
// R22.11 PR 3c: the device's twin of src/qsa_score.c, in the one arithmetic src/qsa_score.h writes down (its "FOR A
// DEVICE KERNEL" rule: one fused multiply-add for every fmaf step of the tree, a single unfused IEEE operation for
// everything else). tests/test_cuda_qsa.c holds both kernels bit for bit to qsa_select_row on identical inputs (G1a).

// k_qsa_score: sc[row * G + g] for g < cg[row], one CANON_LANES-lane subgroup per (row, group). Each head's dot is
// k_mvcanon_f32's body with the group key as the matrix row and the head's query as the vector (fmaf's product is
// commutative, so this is qsa_dot's tree exactly); lane 0 adds the tail past the last 32-wide step with
// __fmul_rn/__fadd_rn, then the head's positive part to the row's sum in head order, and divides by the correctly
// rounded root. Every lane runs every loop: a subgroup past its row's groups computes on row 0, group 0 and writes
// nothing, so canon_tree8_warp's full-mask shuffles always see the whole warp.
extern "C" __global__ void k_qsa_score(const float *q, const float *keys, float *sc, const int *cg,
                                       int n_rows, int H, int D, int G) {
    int lane = (int)(threadIdx.x & (CANON_LANES - 1));
    long long sub = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / CANON_LANES;
    int row = (int)(sub / G), g = (int)(sub % G);
    bool live = row < n_rows && g < cg[row < n_rows ? row : 0];
    if (!live) { row = 0; g = 0; }
    const float *k = keys + (size_t)g * (size_t)D;
    const float *qr = q + (size_t)row * (size_t)H * (size_t)D;
    float s = 0.0f;
    for (int h = 0; h < H; h++) {
        const float *x = qr + (size_t)h * (size_t)D;
        float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
        int i = 0;
        for (; i + 32 <= D; i += 32) {
            a = fmaf(k[i + lane],      x[i + lane],      a);
            b = fmaf(k[i + 8 + lane],  x[i + 8 + lane],  b);
            c = fmaf(k[i + 16 + lane], x[i + 16 + lane], c);
            d = fmaf(k[i + 24 + lane], x[i + 24 + lane], d);
        }
        float t = canon_tree8_warp(__fadd_rn(__fadd_rn(a, b), __fadd_rn(c, d)));
        if (lane == 0) {
            for (int j = i; j < D; j++) t = __fadd_rn(t, __fmul_rn(x[j], k[j]));
            s = __fadd_rn(s, t > 0.0f ? t : 0.0f);
        }
    }
    if (live && lane == 0) sc[(size_t)row * (size_t)G + (size_t)g] = __fdiv_rn(s, __fsqrt_rn((float)D));
}

// k_qsa_select: one block per row (blockDim a multiple of 32, at most 1024), qsa_select_row's rule on the row's
// scores. gb >= 1 is the caller's to hold, as it is qsa_select_row's: with no budget there is no gb-th score for the
// radix select to find. A row with cg <= gb attends everything: masked 0 and nothing else written. Otherwise:
//   - a score below +0 (its sign bit set) or NaN cannot come from the tree (relu parts summed, over a positive root):
//     the row's fault flag is set and nothing is selected, so the host reports an error, never a guess;
//   - the cut is the gb-th largest score, found by a radix select on the bit patterns a byte at a time from the top
//     (a score is >= +0, where unsigned order is float order);
//   - a score above the cut is kept, and of those equal to it the lowest indices until gb are (a block scan in index
//     order counts each tie's rank);
//   - the gap is the cut less the largest score not kept (__fsub_rn); cut_out holds the cut.
extern "C" __global__ void k_qsa_select(const float *sc, const int *cg_rows, int gb, int G, unsigned char *keep,
                                        float *cut_out, float *gap_out, int *masked, int *fault) {
    __shared__ unsigned hist[256];
    __shared__ int warp_sums[32];
    __shared__ unsigned sh_prefix, sh_k, sh_bad, sh_drop;
    __shared__ int sh_above, sh_base;
    const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x, nw = nt >> 5;
    const int cg = cg_rows[row];
    const float *s = sc + (size_t)row * (size_t)G;
    unsigned char *kp = keep + (size_t)row * (size_t)G;
    if (cg <= gb) {   // the same for the whole block
        if (tid == 0) { masked[row] = 0; fault[row] = 0; }
        return;
    }
    if (tid == 0) { sh_bad = 0u; sh_prefix = 0u; sh_k = (unsigned)gb; sh_above = 0; sh_drop = 0u; sh_base = 0; }
    __syncthreads();
    for (int g = tid; g < cg; g += nt) {
        unsigned u = __float_as_uint(s[g]);
        if ((u & 0x80000000u) || (u & 0x7fffffffu) > 0x7f800000u) atomicOr(&sh_bad, 1u);
    }
    __syncthreads();
    if (sh_bad) {
        if (tid == 0) { masked[row] = 1; fault[row] = 1; }
        return;
    }
    unsigned mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0u;
        __syncthreads();
        const unsigned prefix = sh_prefix;
        for (int g = tid; g < cg; g += nt) {
            unsigned u = __float_as_uint(s[g]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned k = sh_k;
            int b = 255;
            for (; b > 0; b--) {
                if (hist[b] >= k) break;
                k -= hist[b];
            }
            sh_k = k;
            sh_prefix = prefix | ((unsigned)b << shift);
        }
        __syncthreads();
        mask |= 255u << shift;
    }
    const float cut = __uint_as_float(sh_prefix);
    int above = 0;
    for (int g = tid; g < cg; g += nt) above += s[g] > cut;
    atomicAdd(&sh_above, above);
    __syncthreads();
    const int at_cut = gb - sh_above;
    for (int base = 0; base < cg; base += nt) {
        const int g = base + tid;
        const float v = g < cg ? s[g] : 0.0f;
        const int tie = g < cg && v == cut;
        int x = tie;   // inclusive scan within the warp
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, x, o);
            if ((tid & 31) >= o) x += y;
        }
        if ((tid & 31) == 31) warp_sums[tid >> 5] = x;
        __syncthreads();
        if (tid < 32) {   // inclusive scan over the warps' totals
            int w = tid < nw ? warp_sums[tid] : 0;
            for (int o = 1; o < 32; o <<= 1) {
                int y = __shfl_up_sync(0xffffffffu, w, o);
                if (tid >= o) w += y;
            }
            if (tid < nw) warp_sums[tid] = w;
        }
        __syncthreads();
        const int rank = sh_base + (tid >> 5 ? warp_sums[(tid >> 5) - 1] : 0) + x - tie;   // ties before this one
        if (g < cg) {
            const int kept = v > cut || (tie && rank < at_cut);
            kp[g] = (unsigned char)kept;
            if (!kept) atomicMax(&sh_drop, __float_as_uint(v));
        }
        __syncthreads();
        if (tid == 0) sh_base += warp_sums[nw - 1];
        __syncthreads();
    }
    if (tid == 0) {
        cut_out[row] = cut;
        gap_out[row] = __fsub_rn(cut, __uint_as_float(sh_drop));
        masked[row] = 1;
        fault[row] = 0;
    }
}

extern "C" __global__ void k_qsa_pack_hdr_keep(const int *fault, const int *masked,
                                               const unsigned char *keep, unsigned char *dst,
                                               int sn, int kb) {
    int *di = (int *)dst;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < sn) {
        di[i] = fault[i];
        di[sn + i] = masked[i];
    }
    if (i < kb)
        dst[(size_t)(2 * sn) * sizeof(int) + (size_t)i] = keep[i];
}

// QSA (R22.13 PR 3d, R22.16 PR 4): build the completed group keys for groups [g0, g0 + gridDim.x).
// LAUNCH INVARIANT: blockDim.x must be a power of two <= 128 (red[]'s size; host uses 64).
// kraw is a ring of kraw_cap rows (a multiple of R, so each group's R rows are contiguous).
// Each block owns one group g = g0 + blockIdx.x: average R consecutive raw keys from
// kraw[(g*R) % kraw_cap .. +R-1], RMSNorm with knorm, and RoPE at pos = g * R (matching model.c attn_qsa).
extern "C" __global__ void k_qsa_kgroup(const float *kraw, float *kgrp, const float *knorm,
                                        const float *fr, rope_args a, float eps,
                                        int g0, int R, int D, int kraw_cap) {
    __shared__ float red[128];
    const int g = g0 + (int)blockIdx.x;
    const int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const int rbase = (int)(((ulong64)g * (ulong64)R) % (ulong64)kraw_cap);
    const float *r0 = kraw + (ulong64)rbase * (ulong64)D;
    float *kg = kgrp + (ulong64)g * (ulong64)D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += tpg) {
        float sum = r0[i];
        for (int r = 1; r < R; r++) sum += r0[(ulong64)r * (ulong64)D + i];
        float v = sum / (float)R;
        kg[i] = v;
        ss += v * v;
    }
    red[tid] = ss;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)D + eps);
    for (int i = tid; i < D; i += tpg) kg[i] = kg[i] * inv * knorm[i];
    __syncthreads();
    int pos = g * R;
    for (int j = tid; j < a.half_dim; j += tpg) {
        float ang = (float)pos * fr[j];
        float c = cosf(ang) * a.mscale, s = sinf(ang) * a.mscale;
        int i0 = a.neox ? j : 2 * j;
        int i1 = a.neox ? j + a.half_dim : i0 + 1;
        float x0 = kg[i0], x1 = kg[i1];
        kg[i0] = x0 * c - x1 * s;
        kg[i1] = x0 * s + x1 * c;
    }
}

// QSA (R22.13 PR 3d): k_attn's twin with a per-row group keep mask.
// LAUNCH INVARIANT: blockDim.x must be a power of two <= 256 (red[]/vpart[] size; host uses 256).
// Each row tk in [0, gridDim.y) has pos = *posp + tk; when masked_rows[tk] != 0, complete groups
// t < gfull = ((pos + 1) / ratio) * ratio are skipped where keep_rows[tk * G + t / ratio] == 0.
// Unmasked rows attend the full causal span [t0, pos] identically to k_attn.
extern "C" __global__ void k_attn_qsa(const float *q, const unsigned char *kc,
                                      const unsigned char *vc, float *att, float *out,
                                      attn_args a, const int *posp, const float *sinks,
                                      const unsigned char *keep_rows, const int *masked_rows,
                                      int G, int ratio) {
    __shared__ float red[256];
    __shared__ float vpart[256 * 2];
    int h = blockIdx.x, tid = threadIdx.x, tpg = blockDim.x;
    int tk = blockIdx.y;
    int pos = *posp + tk;
    int hd = a.head_dim;
    int kvh = h / (a.n_head / a.n_head_kv);
    int kv_dim = a.n_head_kv * hd;
    ulong64 row_b = KV_ROW_BYTES(kv_dim, a.q8);
    ulong64 base  = a.l_off + kv_head_off(kvh, hd, a.q8);
    ulong64 row_v = KV_ROW_BYTES(kv_dim, a.vq8);
    ulong64 base_v = a.v_off + kv_head_off(kvh, hd, a.vq8);
    int t0 = 0;
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1;
    const float *qh = q + (ulong64)tk * a.qs + h * hd;
    float *ah = att + ((ulong64)tk * a.n_head + h) * a.n_ctx;
    const bool masked = masked_rows[tk] != 0;
    const unsigned char *keep = masked ? keep_rows + (ulong64)tk * (ulong64)G : NULL;
    const int gfull = masked ? ((pos + 1) / ratio) * ratio : 0;

    // pass 1: scores and max (skipping unkept positions)
    float mx = -3.402823466e+38f;
    for (int t = t0 + tid; t <= pos; t += tpg) {
        if (keep && t < gfull && !keep[t / ratio]) continue;
        float s = kv_dot(kc + base + kv_slot(t, a.ring) * row_b, qh, hd, a.q8) * a.scale;
        ah[t] = s;
        mx = fmaxf(mx, s);
    }
    red[tid] = mx;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    mx = red[0];
    if (sinks && sinks[h] > mx) mx = sinks[h];
    __syncthreads();

    // pass 2: exp + sum (skipping unkept positions)
    float sum = 0.0f;
    for (int t = t0 + tid; t <= pos; t += tpg) {
        if (keep && t < gfull && !keep[t / ratio]) continue;
        float e = expf(ah[t] - mx);
        ah[t] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    sum = red[0];
    if (sinks) sum += expf(sinks[h] - mx);
    __syncthreads();

    // pass 3: V accumulation (skipping unkept positions)
    const int lanes  = hd / 2;
    int nchunk = lanes > 0 ? tpg / lanes : 1;
    if (nchunk < 1) nchunk = 1;
    if (nchunk > ATTN_VMAX) nchunk = ATTN_VMAX;
    const int vlane  = lanes > 0 ? tid % lanes : 0;
    const int vchunk = lanes > 0 ? tid / lanes : 0;

    if (lanes > 0 && lanes <= tpg) {
        if (vchunk < nchunk && vlane < lanes) {
            float o0 = 0.0f, o1 = 0.0f;
            for (int t = t0 + vchunk; t <= pos; t += nchunk) {
                if (keep && t < gfull && !keep[t / ratio]) continue;
                float2 vf = kv_pair(vc + base_v + kv_slot(t, a.ring) * row_v, vlane, a.vq8);
                o0 += ah[t] * vf.x;
                o1 += ah[t] * vf.y;
            }
            vpart[(vchunk * lanes + vlane) * 2 + 0] = o0;
            vpart[(vchunk * lanes + vlane) * 2 + 1] = o1;
        }
        __syncthreads();
        for (int i2 = tid; i2 < lanes; i2 += tpg) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int c = 0; c < nchunk; c++) {
                s0 += vpart[(c * lanes + i2) * 2 + 0];
                s1 += vpart[(c * lanes + i2) * 2 + 1];
            }
            out[(ulong64)tk * a.os + h * hd + 2 * i2]     = s0 / sum;
            out[(ulong64)tk * a.os + h * hd + 2 * i2 + 1] = s1 / sum;
        }
    } else {
        for (int i2 = tid; i2 < lanes; i2 += tpg) {
            float o0 = 0.0f, o1 = 0.0f;
            for (int t = t0; t <= pos; t++) {
                if (keep && t < gfull && !keep[t / ratio]) continue;
                float2 vf = kv_pair(vc + base_v + kv_slot(t, a.ring) * row_v, i2, a.vq8);
                o0 += ah[t] * vf.x;
                o1 += ah[t] * vf.y;
            }
            out[(ulong64)tk * a.os + h * hd + 2 * i2]     = o0 / sum;
            out[(ulong64)tk * a.os + h * hd + 2 * i2 + 1] = o1 / sum;
        }
    }
}

// QSA paged attention (R22.16 PR 4): bit-identical twin of k_attn_qsa reading
// compacted staged K/V rows through per-row (row_map, row_pos, row_len).
// LAUNCH INVARIANT: blockDim.x must be a power of two <= 256 (red[]/vpart[] size; host uses 256).
// Each block owns (head h = blockIdx.x, row tk = blockIdx.y) with M = row_len[tk] kept
// positions in ascending logical order (M <= att_stride <= budget + ratio).
// Pass 1 computes exact scores and max; Pass 2 computes expf and accumulates sum in
// k_attn_qsa's exact (row_pos[j] - t0) % tpg == tid bucket order; Pass 3 accumulates V
// in k_attn_qsa's exact (row_pos[j] - t0) % nchunk == vchunk bucket order. Every score,
// max, exp, softmax sum, V sum, and output float is bit-identical to resident k_attn_qsa.
extern "C" __global__ void k_attn_qsa_paged(
    const float *q, const unsigned char *stage_k, const unsigned char *stage_v,
    float *att, float *out, attn_args a, const int *posp, const float *sinks,
    const int *row_map, const int *row_pos, const int *row_len,
    int map_stride, int att_stride) {
    __shared__ float red[256];
    __shared__ float vpart[256 * 2];
    int h = blockIdx.x, tid = threadIdx.x, tpg = blockDim.x;
    int tk = blockIdx.y;
    int pos = *posp + tk;
    int hd = a.head_dim;
    int kvh = h / (a.n_head / a.n_head_kv);
    int kv_dim = a.n_head_kv * hd;
    ulong64 row_b  = KV_ROW_BYTES(kv_dim, a.q8);
    ulong64 base   = kv_head_off(kvh, hd, a.q8);
    ulong64 row_v  = KV_ROW_BYTES(kv_dim, a.vq8);
    ulong64 base_v = kv_head_off(kvh, hd, a.vq8);
    int t0 = 0;
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1;
    const float *qh = q + (ulong64)tk * a.qs + h * hd;
    float *ah = att + ((ulong64)tk * a.n_head + h) * (ulong64)att_stride;
    const int M = row_len[tk];
    const int *rm = row_map + (ulong64)tk * (ulong64)map_stride;
    const int *rp = row_pos + (ulong64)tk * (ulong64)map_stride;

    // pass 1: scores and max over the M staged positions
    float mx = -3.402823466e+38f;
    for (int j = tid; j < M; j += tpg) {
        int st = rm[j];
        float s = kv_dot(stage_k + base + (ulong64)st * row_b, qh, hd, a.q8) * a.scale;
        ah[j] = s;
        mx = fmaxf(mx, s);
    }
    red[tid] = mx;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    mx = red[0];
    if (sinks && sinks[h] > mx) mx = sinks[h];
    __syncthreads();

    // pass 2: exp in parallel, then sum in k_attn_qsa's exact (t - t0) % tpg bucket order
    for (int j = tid; j < M; j += tpg) ah[j] = expf(ah[j] - mx);
    __syncthreads();
    float sum = 0.0f;
    for (int j = 0; j < M; j++) {
        if ((rp[j] - t0) % tpg == tid) sum += ah[j];
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    sum = red[0];
    if (sinks) sum += expf(sinks[h] - mx);
    __syncthreads();

    // pass 3: V accumulation in k_attn_qsa's exact (t - t0) % nchunk bucket order
    const int lanes  = hd / 2;
    int nchunk = lanes > 0 ? tpg / lanes : 1;
    if (nchunk < 1) nchunk = 1;
    if (nchunk > ATTN_VMAX) nchunk = ATTN_VMAX;
    const int vlane  = lanes > 0 ? tid % lanes : 0;
    const int vchunk = lanes > 0 ? tid / lanes : 0;

    if (lanes > 0 && lanes <= tpg) {
        if (vchunk < nchunk && vlane < lanes) {
            float o0 = 0.0f, o1 = 0.0f;
            for (int j = 0; j < M; j++) {
                if ((rp[j] - t0) % nchunk != vchunk) continue;
                int st = rm[j];
                float2 vf = kv_pair(stage_v + base_v + (ulong64)st * row_v, vlane, a.vq8);
                o0 += ah[j] * vf.x;
                o1 += ah[j] * vf.y;
            }
            vpart[(vchunk * lanes + vlane) * 2 + 0] = o0;
            vpart[(vchunk * lanes + vlane) * 2 + 1] = o1;
        }
        __syncthreads();
        for (int i2 = tid; i2 < lanes; i2 += tpg) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int c = 0; c < nchunk; c++) {
                s0 += vpart[(c * lanes + i2) * 2 + 0];
                s1 += vpart[(c * lanes + i2) * 2 + 1];
            }
            out[(ulong64)tk * a.os + h * hd + 2 * i2]     = s0 / sum;
            out[(ulong64)tk * a.os + h * hd + 2 * i2 + 1] = s1 / sum;
        }
    } else {
        for (int i2 = tid; i2 < lanes; i2 += tpg) {
            float o0 = 0.0f, o1 = 0.0f;
            for (int j = 0; j < M; j++) {
                int st = rm[j];
                float2 vf = kv_pair(stage_v + base_v + (ulong64)st * row_v, i2, a.vq8);
                o0 += ah[j] * vf.x;
                o1 += ah[j] * vf.y;
            }
            out[(ulong64)tk * a.os + h * hd + 2 * i2]     = o0 / sum;
            out[(ulong64)tk * a.os + h * hd + 2 * i2 + 1] = o1 / sum;
        }
    }
}

#include "kernels_ple4.cuh"

// A warp restores one packed row. Preserve all code and scale bytes, including
// rows whose packed source or cache destination is not word-aligned.
static __device__ __forceinline__ void qsa_scatter_row(unsigned char *dst, const unsigned char *src,
                                                       unsigned bytes, unsigned lane) {
    if ((((ulong64)dst | (ulong64)src) & 3) == 0) {
        for (unsigned j = lane; j < bytes / 4; j += 32)
            ((unsigned *)dst)[j] = ((const unsigned *)src)[j];
        lane += bytes & ~3u;
    }
    for (unsigned j = lane; j < bytes; j += 32) dst[j] = src[j];
}

extern "C" __global__ void k_qsa_stage_scatter(unsigned char *k, unsigned char *v,
                                                const unsigned *slots, unsigned rows,
                                                unsigned k_bytes, unsigned v_bytes) {
    unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= rows) return;
    unsigned lane = threadIdx.x & 31;
    unsigned dst = slots[i];
    const unsigned char *pk = (const unsigned char *)(slots + rows);
    qsa_scatter_row(k + (ulong64)dst * k_bytes, pk + (ulong64)i * k_bytes, k_bytes, lane);
    if (v_bytes) {
        const unsigned char *pv = pk + (ulong64)rows * k_bytes;
        qsa_scatter_row(v + (ulong64)dst * v_bytes, pv + (ulong64)i * v_bytes, v_bytes, lane);
    }
}

// Indirect Q2_K expert product, eight warps per CTA as in k_mv_q2_K.
extern "C" __global__ void k_moe_mv_q2_K(MOE_MV_PARAMS) {
    MOE_LANE_HEAD_N(256)
    int nb = a.n_in / 256;
    const uchar *rw = wbase + (ulong64)(live ? row : 0) * nb * 84;
    s = q2k_row(rw, x, xsm, nb, lane, live);
    MOE_LANE_TAIL;
}

// ============================================================================
// Inkling 2 Mini CUDA graph-safe helpers, multi-row coalesced decode kernels,
// generalized bounded segmented kernels, and zero-copy prompt primitives.
// Placed at the end of kernels.cu so all existing kernel labels stay unchanged.
// ============================================================================

extern "C" __global__ void k_gemv_q6_K_mr4(MV_PARAMS) {
    k_gemv_q6_K_mr4_row(wb, x, y, a, bias);
}

// Stream-ordered device-to-device float copy (replaces synchronous cuMemcpyDtoD in step/prompt).
extern "C" __global__ void k_ink2_copy(float *dst, const float *src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// T = 1 device-position fused k_ink2_short_conv + k_ink2_conv_store (reads p0 = pos[0] on device).
// Thread ch reads hist[(p0 + u) % (K - 1), ch] for u < 0 before writing hist[p0 % (K - 1), ch] = lin_v.
extern "C" __global__ void k_ink2_short_conv_d1(const float *cw, const float *lin, float *out,
                                                float *hist, int C, int K, const int *pos, float div) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const int p0 = hist ? pos[0] : 0;
    const float lin_v = lin[ch];
    float a = 0.0f;
    for (int j = 0; j < K; j++) {
        const int u = -(K - 1) + j;
        if (p0 + u >= 0) {
            const float in = u >= 0 ? lin_v : hist[(ulong64)((p0 + u) % (K - 1)) * C + ch];
            a = __fadd_rn(a, __fmul_rn(cw[(ulong64)ch * K + j], in));
        }
    }
    out[ch] = __fdiv_rn(__fadd_rn(a, lin_v), div);
    if (hist && K > 1) hist[(ulong64)(p0 % (K - 1)) * C + ch] = lin_v;
}

// T = 1 device-position fused K & V conv + conv-history store + head norm + ring store (f32 or q8).
// Grid: (nkv, 2, 1), blockDim.x = 256 (hd <= 256). blockIdx.y == 0 -> K (L2 clip), 1 -> V (RMS norm).
extern "C" __global__ void k_ink2_kv_prep_d1(
    const float *lin0, const float *lin1, float *hist0, float *hist1,
    const float *dyn0, const float *dyn1, const float *w0, const float *w1,
    unsigned char *ring0, unsigned char *ring1,
    unsigned char *ring0_tail, unsigned char *ring1_tail, int head_rows,
    int C, int K, int hd, int nkv, int Rr, const int *pos,
    int full, int q8, float div, float thr, float eps) {
    __shared__ float zs[256];
    __shared__ float sf;
    const int h = blockIdx.x, side = blockIdx.y, i = threadIdx.x;
    if (h >= nkv) return;
    const float *lin  = side ? lin1  : lin0;
    float       *hist = side ? hist1 : hist0;
    const float *dyn  = side ? dyn1  : dyn0;
    const float *w    = side ? w1    : w0;
    unsigned char *ring = side ? ring1 : ring0;
    unsigned char *rtail = side ? ring1_tail : ring0_tail;
    const int p0 = pos[0], ch = h * hd + i;
    float zn = 0.0f;
    if (i < hd && ch < C) {
        const float lin_v = lin[ch];
        float a = 0.0f;
        if (!full) {
            for (int j = 0; j < K; j++) {
                const int u = -(K - 1) + j;
                if (p0 + u < 0) continue;
                const float in = u >= 0 ? lin_v : hist[(ulong64)((p0 + u) % (K - 1)) * C + ch];
                a = __fadd_rn(a, __fmul_rn(w[(ulong64)ch * K + j], in));
            }
        } else {
            for (int l = 0; l < K && p0 - l >= 0; l++) {
                const int u = -l;
                const float in = u >= 0 ? lin_v : hist[(ulong64)((p0 + u) % (K - 1)) * C + ch];
                const float tap = __fadd_rn(w[(ulong64)l * C + ch], dyn[(ulong64)h * K + l]);
                a = __fadd_rn(a, __fmul_rn(in, tap));
            }
        }
        zn = __fdiv_rn(__fadd_rn(a, lin_v), div);
        if (K > 1) hist[(ulong64)(p0 % (K - 1)) * C + ch] = lin_v;
        zs[i] = zn;
    }
    __syncthreads();
    if (i == 0) {
        float ss = 0.0f;
        for (int k = 0; k < hd; k++) ss = __fadd_rn(ss, __fmul_rn(zs[k], zs[k]));
        float f;
        if (side) f = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)hd), eps)));
        else { f = __fmul_rn(__fdiv_rn(1.0f, __fadd_rn(sqrtf(ss), 1e-6f)), thr); if (f > 1.0f) f = 1.0f; }
        sf = f;
    }
    __syncthreads();
    if (i < hd) {
        zn = __fmul_rn(zn, sf);
        zs[i] = zn;
    }
    __syncthreads();
    const int s0 = p0 % Rr;
    const bool in_tail = head_rows > 0 && s0 >= head_rows;
    unsigned char *rdst = in_tail ? rtail : ring;
    const int s_loc = in_tail ? (s0 - head_rows) : s0;
    if (!q8) {
        if (i < hd && ch < C) ((float *)rdst)[(ulong64)s_loc * C + ch] = zn;
    } else {
        const int nb_h = hd / 32;
        if (i < nb_h)
            kv_store_row(rdst + (ulong64)s_loc * INK2_Q8_RB(C) + (ulong64)h * nb_h * 34, zs, hd, 1, i);
    }
}

// Device-position f32 & q8 KV ring stores for T >= 1 (replaces cuMemcpyDtoD on f32 rings).
extern "C" __global__ void k_ink2_kv_store_f32_p(const float *src, float *ring, float *ring_tail,
                                                 int head_rows, int T, int C, int R, const int *pos) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || i >= C) return;
    const int slot = (pos[0] + t) % R;
    if (head_rows > 0 && slot >= head_rows)
        ring_tail[(ulong64)(slot - head_rows) * C + i] = src[(ulong64)t * C + i];
    else
        ring[(ulong64)slot * C + i] = src[(ulong64)t * C + i];
}
extern "C" __global__ void k_ink2_kv_store_q8_p(const float *src, unsigned char *ring, unsigned char *ring_tail,
                                                int head_rows, int T, int C, int R, const int *pos) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || i >= C / 32) return;
    const int slot = (pos[0] + t) % R;
    unsigned char *dst = (head_rows > 0 && slot >= head_rows)
                       ? ring_tail + (ulong64)(slot - head_rows) * INK2_Q8_RB(C)
                       : ring + (ulong64)slot * INK2_Q8_RB(C);
    kv_store_row(dst, src + (ulong64)t * C, C, 1, i);
}

// Indexed T-position depth attention (replaces ~1,560 synchronous cuMemcpy2D pack calls per chunk).
// Grid: (nq, T, 1), block 256, dynamic smem = ink2_dattn_smem(n_kv, tile).
// State j at position t sits at normed + ix[j] * slab + t * H; bit-identical to pr_pack + k_ink2_depth_attn.
extern "C" __global__ void k_ink2_depth_attn_ix_t(const float *q, const float *normed, const int *ix,
                                                  float *out, int nq, int n_kv, int H, int T,
                                                  int slab, float scale, int ois, int tile) {
    extern __shared__ float sm_dattn[];
    float *sc = sm_dattn, *qs = sm_dattn + n_kv, *st = qs + tile;
    const int i = blockIdx.x, t = blockIdx.y;
    if (i >= nq || t >= T) return;
    const float *qi = q + (ulong64)i * H;
    for (int j = threadIdx.x; j < n_kv; j += blockDim.x) sc[j] = 0.0f;
    for (int b0 = 0; b0 < H; b0 += tile) {
        const int n = H - b0 < tile ? H - b0 : tile;
        for (int k = threadIdx.x; k < n; k += blockDim.x) qs[k] = qi[b0 + k];
        for (int e = threadIdx.x; e < n_kv * n; e += blockDim.x) {
            const int j = e / n, k = e - j * n;
            st[j * (tile + 1) + k] = normed[(ulong64)ix[j] * slab + (ulong64)t * H + b0 + k];
        }
        __syncthreads();
        for (int j = threadIdx.x; j < n_kv; j += blockDim.x) {
            const float *sj = st + j * (tile + 1);
            float d = sc[j];
            for (int k = 0; k < n; k++) d = __fadd_rn(d, __fmul_rn(qs[k], sj[k]));
            sc[j] = d;
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < n_kv; j += blockDim.x) sc[j] = __fmul_rn(sc[j], scale);
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -__int_as_float(0x7f800000);
        for (int j = 0; j < n_kv; j++) if (sc[j] > mx) mx = sc[j];
        float sum = 0.0f;
        for (int j = 0; j < n_kv; j++) { sc[j] = ink2_p_expf(__fsub_rn(sc[j], mx)); sum = __fadd_rn(sum, sc[j]); }
        for (int j = 0; j < n_kv; j++) sc[j] = __fdiv_rn(sc[j], sum);
    }
    __syncthreads();
    float *oi = out + (ulong64)i * ois + (ulong64)t * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < n_kv; j++)
            a = __fadd_rn(a, __fmul_rn(sc[j], normed[(ulong64)ix[j] * slab + (ulong64)t * H + h]));
        oi[h] = a;
    }
}

// Fused device-bounded SwiGLU + per-column absmax + scaled fp16 staging for MoE Tensor Core down_proj.
// Grid: (NC, 1, 1), block 256. Exits when blockIdx.x >= jed[0].
extern "C" __global__ void k_ink2_swiglu_xh_n(const float *act, __half *xh, float *xsc,
                                              int F, int cs, float gc, float uc, const int *jed) {
    __shared__ float red[256];
    const int col = blockIdx.x, tid = threadIdx.x;
    if (col >= jed[0]) return;
    const float *a = act + (ulong64)col * cs;
    float m = 0.0f;
    for (int j = tid; j < F; j += blockDim.x) {
        const float g = a[j], u = a[F + j];
        const float sg = tanhf(g / gc) * gc;
        const float sig = 1.0f / (1.0f + expf(-g));
        const float su = tanhf(u / uc) * uc;
        m = fmaxf(m, fabsf(sg * sig * su));
    }
    red[tid] = m;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    const float sc = red[0] > 1e-30f ? red[0] : 1.0f;
    if (tid == 0) xsc[col] = sc;
    const float xinv = 16384.0f / sc;
    __half *dst = xh + (ulong64)col * F;
    for (int j = tid; j < F; j += blockDim.x) {
        const float g = a[j], u = a[F + j];
        const float sg = tanhf(g / gc) * gc;
        const float sig = 1.0f / (1.0f + expf(-g));
        const float su = tanhf(u / uc) * uc;
        dst[j] = __float2half((sg * sig * su) * xinv);
    }
}

// Register-accumulating zero-init scatter (eliminates cuMemsetD8 before ink2_route_experts_core,
// bit-identical to zeroed out + k_moe_scatter_pos).
extern "C" __global__ void k_moe_scatter_pos_z(float *out, const float *src, const int *po, const int *pl,
                                               const float *w, int n, int os, int ss) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    const int p0 = po[blockIdx.y], p1 = po[blockIdx.y + 1];
    for (int k = p0; k < p1; k++) {
        const int j = pl[k];
        acc += w[j] * src[(ulong64)j * ss + i];
    }
    out[(ulong64)blockIdx.y * os + i] = acc;
}

// ---- Generalized bounded segmented expert kernels (*_n and *_n_s) ----
extern "C" __global__ void k_mvseg_f32_n(MVSEG_PARAMS, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    MVSEG_HEAD;
    MV_HEAD;
    const float *rw = (const float *)(wb + a.w_off) + (ulong64)row * a.n_in;
    float s = 0;
    for (int i = lane; i < a.n_in; i += 32) s += rw[i] * x[i];
    MV_TAIL;
}
extern "C" __global__ void k_mvseg_q8_0_n(MVSEG_PARAMS, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    MVSEG_HEAD;
    MV_HEAD;
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 34;
    float s = 0;
    for (int b = lane; b < nb; b += 32) {
        const uchar *blk = rw + (ulong64)b * 34;
        float d = f16f(blk);
        const signed char *q = (const signed char *)(blk + 2);
        const float *xp = x + b * 32;
        float t = 0;
        for (int j = 0; j < 32; j++) t += (float)q[j] * xp[j];
        s += d * t;
    }
    MV_TAIL;
}
extern "C" __global__ void k_mvseg_q4_K_n(MVSEG_PARAMS, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    MVSEG_HEAD;
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 144;
    int g = (int)(lane >> 2), ji = (int)(lane >> 3), sh = ((((int)lane >> 2) & 1) == 0) ? 0 : 4;
    int bbase = ((int)lane & 3) * 8;
    float s = 0;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 144;
        float dd = f16f(blk), dmin = f16f(blk + 2);
        uchar sg, mg;
        get_scale_min_k4(g, blk + 4, &sg, &mg);
        float dg = dd * (float)sg, mmg = dmin * (float)mg;
        uint2 qv = *(const uint2 *)(blk + 16 + ji * 32 + bbase);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        uint v0 = (qv.x >> sh) & 0x0F0F0F0Fu, v1 = (qv.y >> sh) & 0x0F0F0F0Fu;
        float t  = (float)(v0 & 0xFF)         * x0.x + (float)((v0 >>  8) & 0xFF) * x0.y
                 + (float)((v0 >> 16) & 0xFF) * x0.z + (float)((v0 >> 24)       ) * x0.w
                 + (float)(v1 & 0xFF)         * x1.x + (float)((v1 >>  8) & 0xFF) * x1.y
                 + (float)((v1 >> 16) & 0xFF) * x1.z + (float)((v1 >> 24)       ) * x1.w;
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        s += dg * t - mmg * sx;
    }
    MV_TAIL;
}
extern "C" __global__ void k_mvseg_q5_0_n(MVSEG_PARAMS, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    MVSEG_HEAD;
    LANE_DENSE_HEAD(32)
    int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 22;
    float s = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int nblk = nb - b0 < 32 ? nb - b0 : 32;
        LANE_STAGE_XN(xsm, x, b0, nblk, 32)
        __syncthreads();
        if (live && (int)lane < nblk) {
            int b = b0 + (int)lane;
            const float *xs_ = xsm + lane * (32 + 1);
            const uchar *blk = rw + (ulong64)b * 22;
            float d = f16f(blk);
            uint qh = (uint)blk[2] | ((uint)blk[3] << 8) | ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
            const uchar *q = blk + 6;
            float t = 0;
            for (int j = 0; j < 16; j++) {
                int x0 = (int)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) - 16;
                int x1 = (int)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                t += x0 * xs_[j] + x1 * xs_[j + 16];
            }
            s += d * t;
        }
        __syncthreads();
    }
    if (live) {
        s = warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}
extern "C" __global__ void k_mvseg_iq3_xxs_n(MVSEG_PARAMS, const float *esc, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    const float sc_ = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    MVSEG_HEAD;
    __shared__ unsigned s_grid[256];
    for (unsigned gi = threadIdx.x; gi < 256; gi += blockDim.x) s_grid[gi] = kiq3xxs_grid[gi];
    __syncthreads();
    unsigned row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * IQ_ROWS;
    unsigned lane = threadIdx.x & 31;
    if (row0 >= (unsigned)a.n_out) return;
    int nb = a.n_in / 256;
    float acc[IQ_ROWS] = {0};
    _Pragma("unroll 4")
    for (int b = 0; b < nb; b++) {
        _Pragma("unroll")
        for (int r = 0; r < IQ_ROWS; r++)
            if (row0 + r < (unsigned)a.n_out)
                ink2_iq3xxs_lane_1(wb + a.w_off + ((ulong64)(row0 + r) * nb + b) * 98, x + b * 256,
                                   (int)lane, s_grid, acc + r);
    }
    _Pragma("unroll")
    for (int r = 0; r < IQ_ROWS; r++) {
        float s = esc ? (warp_sum(acc[r]) * sc_) : warp_sum(acc[r]);
        unsigned row = row0 + r;
        if (lane == 0 && row < (unsigned)a.n_out) y[row] = a.has_bias ? s + bias[row] : s;
    }
}
extern "C" __global__ void k_mvseg_iq3_s_n(MVSEG_PARAMS, const float *esc, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    const float sc_ = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    MVSEG_HEAD;
    if (esc) { IQ_LANE_MV1_X(iq3s_lane_n, 110, * sc_) }
    else     { IQ_LANE_MV1(iq3s_lane_n, 110) }
}
extern "C" __global__ void k_mvseg_iq4_xs_n(MVSEG_PARAMS, const float *esc, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    const float sc_ = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    MVSEG_HEAD;
    MV_HEAD;
    int nb = a.n_in / 256;
    const uchar *rw = wb + a.w_off + (ulong64)row * nb * 136;
    int ib = (int)(lane >> 2), qd = (int)(lane & 3);
    int boff = 16 * ib + 8 * (qd & 1), hi = qd >= 2;
    float s = 0;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 136;
        uint2 hdr = *(const uint2 *)blk;
        unsigned short hd = (unsigned short)(hdr.x & 0xFFFFu);
        float d = __half2float(*(const __half *)&hd);
        int ls = (int)(((hdr.y >> (4 * ib)) & 0xFu) | (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        float dl = d * (float)(ls - 32);
        uint2 qv = *(const uint2 *)(blk + 8 + boff);
        uint v0 = hi ? (qv.x >> 4) & 0x0F0F0F0Fu : qv.x & 0x0F0F0F0Fu;
        uint v1 = hi ? (qv.y >> 4) & 0x0F0F0F0Fu : qv.y & 0x0F0F0F0Fu;
        uint k0 = iq4_lut4(v0), k1 = iq4_lut4(v1);
        const float *xp = x + (ulong64)b * 256 + (int)lane * 8;
        float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        float t = (float)(signed char)(k0 & 0xFFu)         * x0.x
                + (float)(signed char)((k0 >>  8) & 0xFFu) * x0.y
                + (float)(signed char)((k0 >> 16) & 0xFFu) * x0.z
                + (float)((int)k0 >> 24)                   * x0.w
                + (float)(signed char)(k1 & 0xFFu)         * x1.x
                + (float)(signed char)((k1 >>  8) & 0xFFu) * x1.y
                + (float)(signed char)((k1 >> 16) & 0xFFu) * x1.z
                + (float)((int)k1 >> 24)                   * x1.w;
        s += dl * t;
    }
    s = esc ? (warp_sum(s) * sc_) : warp_sum(s);
    if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
}

// Coalesced 128-byte-load zero-CTA-barrier NVFP4 row dot helper: 8 blocks (288 contiguous
// bytes = 72 words) loaded coalesced per warp step, all 32 lanes active (4 lanes per block,
// 1 lane per 16-value sub-block), folded in exact sub-block order onto target lane (b0 + blk_i) & 31,
// then reduced with warp_sum(s_lane) * scale. Bit-for-bit identical to k_mvseg_nvfp4_w.
static __device__ __forceinline__ float ink2_nvfp4_row_coalesced(
    const uchar *rw, const float *xs, uint *ww, int nb_chunk, int lane, float s_lane) {
    const unsigned FULL = 0xffffffffu;
    const int blk_i = lane >> 2, sub = lane & 3;
    const bool aligned4 = (((ulong64)rw) & 3u) == 0u;
    for (int b0 = 0; b0 < nb_chunk; b0 += 8) {
        const int nblk = nb_chunk - b0 < 8 ? nb_chunk - b0 : 8;
        const int nwords = nblk * 9;
        if (aligned4) {
            const uint *src = (const uint *)(rw + (ulong64)b0 * 36);
            ww[lane] = lane < nwords ? src[lane] : 0u;
            ww[32 + lane] = 32 + lane < nwords ? src[32 + lane] : 0u;
            if (lane < 8) ww[64 + lane] = 64 + lane < nwords ? src[64 + lane] : 0u;
        } else {
            const uchar *src = rw + (ulong64)b0 * 36;
            for (int w = lane; w < nwords; w += 32)
                ww[w] = (uint)src[4 * w] | ((uint)src[4 * w + 1] << 8) |
                        ((uint)src[4 * w + 2] << 16) | ((uint)src[4 * w + 3] << 24);
        }
        __syncwarp();
        float d = 0.0f, t = 0.0f;
        if (blk_i < nblk) {
            const uint *bw = ww + blk_i * 9;
            d = ink2_ue4m3f(bw[0] >> (8 * sub));
            const uint q0 = bw[1 + 2 * sub], q1 = bw[2 + 2 * sub];
            const uint kl0 = ink2_e2m1_lut4(q0 & 0x0F0F0F0Fu), kh0 = ink2_e2m1_lut4((q0 >> 4) & 0x0F0F0F0Fu);
            const uint kl1 = ink2_e2m1_lut4(q1 & 0x0F0F0F0Fu), kh1 = ink2_e2m1_lut4((q1 >> 4) & 0x0F0F0F0Fu);
            const float *xp = xs + (b0 + blk_i) * 64 + sub * 16;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                t = __fmaf_rn((float)(signed char)((kl0 >> (8 * j)) & 0xFFu) * 0.5f, xp[j], t);
                t = __fmaf_rn((float)(signed char)((kh0 >> (8 * j)) & 0xFFu) * 0.5f, xp[j + 8], t);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                t = __fmaf_rn((float)(signed char)((kl1 >> (8 * j)) & 0xFFu) * 0.5f, xp[4 + j], t);
                t = __fmaf_rn((float)(signed char)((kh1 >> (8 * j)) & 0xFFu) * 0.5f, xp[12 + j], t);
            }
        }
        const int bbase = b0 & 31;
        const bool owner = lane >= bbase && lane < bbase + nblk;
        const int sbase = owner ? (lane - bbase) * 4 : 0;
        const float d0 = __shfl_sync(FULL, d, sbase + 0), t0 = __shfl_sync(FULL, t, sbase + 0);
        const float d1 = __shfl_sync(FULL, d, sbase + 1), t1 = __shfl_sync(FULL, t, sbase + 1);
        const float d2 = __shfl_sync(FULL, d, sbase + 2), t2 = __shfl_sync(FULL, t, sbase + 2);
        const float d3 = __shfl_sync(FULL, d, sbase + 3), t3 = __shfl_sync(FULL, t, sbase + 3);
        if (owner) {
            s_lane = __fmaf_rn(d0, t0, s_lane);
            s_lane = __fmaf_rn(d1, t1, s_lane);
            s_lane = __fmaf_rn(d2, t2, s_lane);
            s_lane = __fmaf_rn(d3, t3, s_lane);
        }
        __syncwarp();
    }
    return s_lane;
}

extern "C" __global__ void __launch_bounds__(256)
k_mvseg_nvfp4_fast_n(MVSEG_PARAMS, const float *esc, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    __shared__ float xs[4096];
    __shared__ uint ws[8 * 72];
    const float scale = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    MVSEG_HEAD;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    const bool live = row < a.n_out;
    const int nb = a.n_in / 64;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 36;
    float s_lane = 0.0f;
    for (int k0 = 0; k0 < nb; k0 += 64) {
        const int nbc = nb - k0 < 64 ? nb - k0 : 64;
        for (int i = threadIdx.x; i < nbc * 64; i += 256) xs[i] = x[k0 * 64 + i];
        __syncthreads();
        if (live) s_lane = ink2_nvfp4_row_coalesced(rw + (ulong64)k0 * 36, xs, ws + warp * 72, nbc, lane, s_lane);
        if (k0 + 64 < nb) __syncthreads();
    }
    if (live) {
        float s = warp_sum(s_lane) * scale;
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

// Coalesced warp-staged IQ4_NL row dot helper: loads up to 32 blocks (576 contiguous bytes =
// 288 halfwords) coalesced across the warp into ww[288], then each active lane executes
// INK2_IQ4NL_BLK_DOT verbatim. Bit-for-bit identical to k_mvseg_iq4_nl.
static __device__ __forceinline__ float ink2_iq4nl_row_coalesced(
    const uchar *rw, const float *xs, unsigned short *ww, int nb_chunk, int lane, float s_lane) {
    for (int b0 = 0; b0 < nb_chunk; b0 += 32) {
        const int nblk = nb_chunk - b0 < 32 ? nb_chunk - b0 : 32;
        const int nhw = nblk * 9;
        const unsigned short *src = (const unsigned short *)(rw + (ulong64)b0 * 18);
        #pragma unroll
        for (int k = 0; k < 9; k++) {
            const int idx = lane + 32 * k;
            ww[idx] = idx < nhw ? src[idx] : (unsigned short)0;
        }
        __syncwarp();
        if (lane < nblk) {
            INK2_IQ4NL_BLK_DOT((const uchar *)(ww + lane * 9), xs + (b0 + lane) * 32, s_lane);
        }
        __syncwarp();
    }
    return s_lane;
}

extern "C" __global__ void __launch_bounds__(256)
k_mvseg_iq4_nl_n(MVSEG_PARAMS, const float *esc, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    __shared__ float xs[4096];
    __shared__ unsigned short ws[8 * 288];
    const float sc_ = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    MVSEG_HEAD;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    const bool live = row < a.n_out;
    const int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(live ? row : 0) * nb * 18;
    float s_lane = 0.0f;
    for (int k0 = 0; k0 < nb; k0 += 128) {
        const int nbc = nb - k0 < 128 ? nb - k0 : 128;
        for (int i = threadIdx.x; i < nbc * 32; i += 256) xs[i] = x[k0 * 32 + i];
        __syncthreads();
        if (live) s_lane = ink2_iq4nl_row_coalesced(rw + (ulong64)k0 * 18, xs, ws + warp * 288, nbc, lane, s_lane);
        if (k0 + 128 < nb) __syncthreads();
    }
    if (live) {
        float s = esc ? (warp_sum(s_lane) * sc_) : warp_sum(s_lane);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

// ---- Fused T = 1 gate_up + SwiGLU decode kernels (skip k_ink2_gather_n and k_ink2_swiglu_n!) ----
// At T = 1 all chosen experts read the single input vector dx directly (xcs = 0), compute
// gate row f and up row F + f sharing the staged activations, apply Inkling's SwiGLU in registers,
// and write y[j * ycs + f] directly for down_proj. 100% bit-for-bit identical to gather + mvseg + swiglu.
static __device__ __forceinline__ float ink2_swiglu_eval(float g, float u, float gc, float uc) {
    const float sg = tanhf(g / gc) * gc;
    const float sig = 1.0f / (1.0f + expf(-g));
    const float su = tanhf(u / uc) * uc;
    return sg * sig * su;
}

extern "C" __global__ void __launch_bounds__(256)
k_ink2_gu_nvfp4_n(const uchar *wb, const float *dx, float *y, int H, int F,
                  const int *ex, ka_u64 w_es, int ycs, const float *esc,
                  float gc, float uc, const int *jed) {
    const int j = (int)blockIdx.y;
    if (j >= jed[0]) return;
    __shared__ float xs[4096];
    __shared__ uint ws[8 * 72];
    const int e = ex[j];
    const float scale = esc ? esc[e] : 1.0f;
    const uchar *we = wb + (ulong64)e * w_es;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int f = (int)blockIdx.x * 8 + warp;
    const bool live = f < F;
    const int nb = H / 64;
    const uchar *rw_g = we + (ulong64)(live ? f : 0) * nb * 36;
    const uchar *rw_u = we + (ulong64)(live ? (F + f) : 0) * nb * 36;
    float sg_l = 0.0f, su_l = 0.0f;
    for (int k0 = 0; k0 < nb; k0 += 64) {
        const int nbc = nb - k0 < 64 ? nb - k0 : 64;
        for (int i = threadIdx.x; i < nbc * 64; i += 256) xs[i] = dx[k0 * 64 + i];
        __syncthreads();
        if (live) {
            sg_l = ink2_nvfp4_row_coalesced(rw_g + (ulong64)k0 * 36, xs, ws + warp * 72, nbc, lane, sg_l);
            su_l = ink2_nvfp4_row_coalesced(rw_u + (ulong64)k0 * 36, xs, ws + warp * 72, nbc, lane, su_l);
        }
        if (k0 + 64 < nb) __syncthreads();
    }
    if (live) {
        const float g = warp_sum(sg_l) * scale;
        const float u = warp_sum(su_l) * scale;
        if (lane == 0) y[(ulong64)j * ycs + f] = ink2_swiglu_eval(g, u, gc, uc);
    }
}

extern "C" __global__ void __launch_bounds__(256)
k_ink2_gu_iq4_nl_n(const uchar *wb, const float *dx, float *y, int H, int F,
                   const int *ex, ka_u64 w_es, int ycs, const float *esc,
                   float gc, float uc, const int *jed) {
    const int j = (int)blockIdx.y;
    if (j >= jed[0]) return;
    __shared__ float xs[4096];
    __shared__ unsigned short ws[8 * 288];
    const int e = ex[j];
    const float sc_ = esc ? esc[e] : 1.0f;
    const uchar *we = wb + (ulong64)e * w_es;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int f = (int)blockIdx.x * 8 + warp;
    const bool live = f < F;
    const int nb = H / 32;
    const uchar *rw_g = we + (ulong64)(live ? f : 0) * nb * 18;
    const uchar *rw_u = we + (ulong64)(live ? (F + f) : 0) * nb * 18;
    float sg_l = 0.0f, su_l = 0.0f;
    for (int k0 = 0; k0 < nb; k0 += 128) {
        const int nbc = nb - k0 < 128 ? nb - k0 : 128;
        for (int i = threadIdx.x; i < nbc * 32; i += 256) xs[i] = dx[k0 * 32 + i];
        __syncthreads();
        if (live) {
            sg_l = ink2_iq4nl_row_coalesced(rw_g + (ulong64)k0 * 18, xs, ws + warp * 288, nbc, lane, sg_l);
            su_l = ink2_iq4nl_row_coalesced(rw_u + (ulong64)k0 * 18, xs, ws + warp * 288, nbc, lane, su_l);
        }
        if (k0 + 128 < nb) __syncthreads();
    }
    if (live) {
        const float g = esc ? (warp_sum(sg_l) * sc_) : warp_sum(sg_l);
        const float u = esc ? (warp_sum(su_l) * sc_) : warp_sum(su_l);
        if (lane == 0) y[(ulong64)j * ycs + f] = ink2_swiglu_eval(g, u, gc, uc);
    }
}

// Fused T = 1 IQ3_XXS gate_up + SwiGLU: 4 warps/CTA (128 threads), each warp computes
// 2 gate rows (f0, f0 + 1) AND 2 up rows (F + f0, F + f0 + 1) simultaneously = 8 output
// activations per CTA, staging dx into shared memory once per CTA when H <= 4096.
extern "C" __global__ void __launch_bounds__(128)
k_ink2_gu_iq3_xxs_n(const uchar *wb, const float *dx, float *y, int H, int F,
                    const int *ex, ka_u64 w_es, int ycs, const float *esc,
                    float gc, float uc, const int *jed) {
    const int j = (int)blockIdx.y;
    if (j >= jed[0]) return;
    __shared__ unsigned s_grid[256];
    __shared__ float xs[4096];
    for (unsigned gi = threadIdx.x; gi < 256; gi += blockDim.x) s_grid[gi] = kiq3xxs_grid[gi];
    const bool use_smem = H <= 4096;
    if (use_smem) {
        if ((H & 3) == 0 && (((ulong64)dx) & 15u) == 0u) {
            for (int i = threadIdx.x; i < (H >> 2); i += 128)
                ((float4 *)xs)[i] = ((const float4 *)dx)[i];
        } else {
            for (int i = threadIdx.x; i < H; i += 128) xs[i] = dx[i];
        }
    }
    __syncthreads();
    const float *xsrc = use_smem ? xs : dx;
    const int e = ex[j];
    const float sc_ = esc ? esc[e] : 1.0f;
    const uchar *we = wb + (ulong64)e * w_es;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int f0 = (int)(blockIdx.x * 4 + warp) * 2;
    if (f0 >= F) return;
    const int nb = H / 256, ib = lane >> 2, l = lane & 3;
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float *xp = xsrc + b * 256 + ib * 32 + l * 8;
        const float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
        const float xv[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
        auto row_step = [&](int row, float &acc) {
            const uchar *blk = we + ((ulong64)row * nb + b) * 98;
            float d = f16f(blk);
            const uchar *qs = blk + 2 + ib * 8, *ss = blk + 66;
            unsigned aux = iq_ld32a2(ss + 4 * ib);
            float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            unsigned short q12 = *(const unsigned short *)(qs + 2 * l);
            unsigned g1 = s_grid[q12 & 0xFFu], g2 = s_grid[q12 >> 8];
            unsigned signs = iq_signs7((aux >> (7 * l)) & 127);
            float t = 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                t = __fmaf_rn(iq_w4(g1, m, signs), xv[m], t);
                t = __fmaf_rn(iq_w4(g2, m, signs >> 4), xv[m + 4], t);
            }
            acc = __fmaf_rn(db, t, acc);
        };
        row_step(f0, ag0);
        row_step(F + f0, au0);
        if (f0 + 1 < F) {
            row_step(f0 + 1, ag1);
            row_step(F + f0 + 1, au1);
        }
    }
    const float g0 = esc ? (warp_sum(ag0) * sc_) : warp_sum(ag0);
    const float u0 = esc ? (warp_sum(au0) * sc_) : warp_sum(au0);
    if (lane == 0) y[(ulong64)j * ycs + f0] = ink2_swiglu_eval(g0, u0, gc, uc);
    if (f0 + 1 < F) {
        const float g1 = esc ? (warp_sum(ag1) * sc_) : warp_sum(ag1);
        const float u1 = esc ? (warp_sum(au1) * sc_) : warp_sum(au1);
        if (lane == 0) y[(ulong64)j * ycs + f0 + 1] = ink2_swiglu_eval(g1, u1, gc, uc);
    }
}

// ---- Fast parallel hardware-FP32 Inkling kernels (engaged on real models, E >= 32, default fast route) ----

// Parallel warp-shuffle RMS norm (float4 vectorized, register-cached for H <= 3072).
extern "C" __global__ void __launch_bounds__(256)
k_ink2_rms_rows_fast(const float *x, const float *wt, float *y, int n_rows, int H, float eps) {
    __shared__ float wred[8];
    const int row = (int)blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *src = x + (ulong64)row * H;
    float *dst = y + (ulong64)row * H;
    float ss = 0.0f;
    const bool vec4 = (H & 3) == 0 && H <= 3072 &&
                      ((((ulong64)src) | ((ulong64)dst) | (wt ? (ulong64)wt : 0ull)) & 15ull) == 0ull;
    float4 rv[3];
    if (vec4) {
        const int n4 = H >> 2;
        const float4 *s4 = (const float4 *)src;
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            const int idx = tid + k * 256;
            float4 v = idx < n4 ? s4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
            rv[k] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < H; i += 256) { float v = src[i]; ss += v * v; }
    }
    ss = warp_sum(ss);
    if (lane == 0) wred[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 8 ? wred[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    const float r = wred[0];
    if (vec4) {
        const int n4 = H >> 2;
        float4 *d4 = (float4 *)dst;
        const float4 *w4 = (const float4 *)wt;
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            const int idx = tid + k * 256;
            if (idx < n4) {
                float4 v = rv[k];
                v.x *= r; v.y *= r; v.z *= r; v.w *= r;
                if (w4) { float4 w = w4[idx]; v.x *= w.x; v.y *= w.y; v.z *= w.z; v.w *= w.w; }
                d4[idx] = v;
            }
        }
    } else {
        for (int i = tid; i < H; i += 256) {
            float v = src[i] * r;
            dst[i] = wt ? wt[i] * v : v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
k_ink2_msg_norm_fast(const float *x, const float *msg, float *gh, int n_rows, int H, float eps) {
    __shared__ float wred[8];
    const int k = (int)blockIdx.x;
    if (k >= 2 * n_rows) return;
    const int row = k >> 1, which = k & 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *src = (which ? msg : x) + (ulong64)row * H;
    float *dst = gh + (ulong64)row * 2 * H + (which ? H : 0);
    float ss = 0.0f;
    const bool vec4 = (H & 3) == 0 && H <= 3072 && ((((ulong64)src) | ((ulong64)dst)) & 15ull) == 0ull;
    float4 rv[3];
    if (vec4) {
        const int n4 = H >> 2;
        const float4 *s4 = (const float4 *)src;
        #pragma unroll
        for (int u = 0; u < 3; u++) {
            const int idx = tid + u * 256;
            float4 v = idx < n4 ? s4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
            rv[u] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < H; i += 256) { float v = src[i]; ss += v * v; }
    }
    ss = warp_sum(ss);
    if (lane == 0) wred[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 8 ? wred[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    const float r = wred[0];
    if (vec4) {
        const int n4 = H >> 2;
        float4 *d4 = (float4 *)dst;
        #pragma unroll
        for (int u = 0; u < 3; u++) {
            const int idx = tid + u * 256;
            if (idx < n4) {
                float4 v = rv[u];
                v.x *= r; v.y *= r; v.z *= r; v.w *= r;
                d4[idx] = v;
            }
        }
    } else {
        for (int i = tid; i < H; i += 256) dst[i] = src[i] * r;
    }
}

extern "C" __global__ void k_ink2_msg_comb_fast(const float *fa, const float *ga, const float *x,
                                                const float *msg, float *out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (1.0f - tanhf(fa[i])) * x[i] + tanhf(ga[i]) * msg[i];
}

extern "C" __global__ void k_ink2_softcap_fast(float *v, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = tanhf(v[i] / cap) * cap;
}

// Fused T = 1 BF16 message projections across all n_roles <= 3:
// 1) k_ink2_msg_bf16_wd_d1: grid (r, n_roles, 1), block 128 (4 warps reduce twoH = 2*H BF16 elements).
extern "C" __global__ void __launch_bounds__(128)
k_ink2_msg_bf16_wd_d1(const ushort16 *wd0, const ushort16 *wd1, const ushort16 *wd2,
                      const float *gh, float *md, int twoH, int r,
                      float sd0, float sd1, float sd2) {
    __shared__ float wred[4];
    const int row = (int)blockIdx.x, role = (int)blockIdx.y;
    if (row >= r) return;
    const ushort16 *w = (role == 0 ? wd0 : role == 1 ? wd1 : wd2) + (ulong64)row * twoH;
    const float sc = role == 0 ? sd0 : role == 1 ? sd1 : sd2;
    const float *x = gh + (ulong64)role * twoH;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float s = 0.0f;
    if ((twoH & 3) == 0 && ((((ulong64)w) & 7ull) == 0ull) && ((((ulong64)x) & 15ull) == 0ull)) {
        const uint2 *w4 = (const uint2 *)w;
        const float4 *x4 = (const float4 *)x;
        const int n4 = twoH >> 2;
        for (int i = tid; i < n4; i += 128) {
            uint2 u = w4[i];
            float4 xv = x4[i];
            s += bf16f(u.x & 0xFFFFu) * xv.x + bf16f(u.x >> 16) * xv.y
               + bf16f(u.y & 0xFFFFu) * xv.z + bf16f(u.y >> 16) * xv.w;
        }
    } else {
        for (int i = tid; i < twoH; i += 128) s += bf16f(w[i]) * x[i];
    }
    s = warp_sum(s);
    if (lane == 0) wred[warp] = s;
    __syncthreads();
    if (tid == 0) md[(ulong64)role * r + row] = (wred[0] + wred[1] + wred[2] + wred[3]) * sc;
}

// 2) k_ink2_msg_bf16_fg_d1: grid ((H + 255)/256, n_roles, 1), block 256: computes fa = wf . d, ga = wg . d,
//    and fused (1 - tanhf(fa)) * dx + tanhf(ga) * dm -> dout in one kernel!
extern "C" __global__ void __launch_bounds__(256)
k_ink2_msg_bf16_fg_d1(const ushort16 *wf0, const ushort16 *wf1, const ushort16 *wf2,
                      const ushort16 *wg0, const ushort16 *wg1, const ushort16 *wg2,
                      const float *md, const float *dx, const float *dm, float *dout,
                      int H, int r, float sf0, float sf1, float sf2,
                      float sg0, float sg1, float sg2) {
    __shared__ float sd[64];
    const int role = (int)blockIdx.y;
    for (int i = threadIdx.x; i < r; i += 256) sd[i] = md[(ulong64)role * r + i];
    __syncthreads();
    const int h = (int)(blockIdx.x * 256 + threadIdx.x);
    if (h >= H) return;
    const ushort16 *wf = (role == 0 ? wf0 : role == 1 ? wf1 : wf2) + (ulong64)h * r;
    const ushort16 *wg = (role == 0 ? wg0 : role == 1 ? wg1 : wg2) + (ulong64)h * r;
    const float sf = role == 0 ? sf0 : role == 1 ? sf1 : sf2;
    const float sg = role == 0 ? sg0 : role == 1 ? sg1 : sg2;
    float fa = 0.0f, ga = 0.0f;
    int k = 0;
    if ((((ulong64)wf | (ulong64)wg) & 3ull) == 0ull) {
        const uint *wf2p = (const uint *)wf, *wg2p = (const uint *)wg;
        for (; k + 1 < r; k += 2) {
            uint uf = wf2p[k >> 1], ug = wg2p[k >> 1];
            float d0 = sd[k], d1 = sd[k + 1];
            fa += bf16f(uf & 0xFFFFu) * d0 + bf16f(uf >> 16) * d1;
            ga += bf16f(ug & 0xFFFFu) * d0 + bf16f(ug >> 16) * d1;
        }
    }
    for (; k < r; k++) {
        float dk = sd[k];
        fa += bf16f(wf[k]) * dk;
        ga += bf16f(wg[k]) * dk;
    }
    fa *= sf;
    ga *= sg;
    const ulong64 idx = (ulong64)role * H + h;
    dout[idx] = (1.0f - tanhf(fa)) * dx[idx] + tanhf(ga) * dm[idx];
}

// Fused T = 1 depth attention + unweighted partial RMS norm across all nq <= 4 queries and n_kv <= 64 states.
extern "C" __global__ void __launch_bounds__(256)
k_ink2_depth_attn_d1_fast(const float *partial, float *normed, int part_row, const float *q,
                          const int *ix, float *out, int nq, int n_kv, int H, float scale, int ois) {
    __shared__ float qs[4][1024];
    __shared__ float sc[4][64];
    __shared__ float wred[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    // 1. Unweighted RMS norm of partial -> normed[part_row * H]
    float *part_dst = normed + (ulong64)part_row * H;
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) { float v = partial[i]; ss += v * v; }
    ss = warp_sum(ss);
    if (lane == 0) wred[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 8 ? wred[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) wred[0] = rsqrtf(s / (float)H + 1e-6f);
    }
    __syncthreads();
    const float r_part = wred[0];
    for (int i = tid; i < H; i += 256) part_dst[i] = partial[i] * r_part;

    for (int e = tid; e < nq * n_kv; e += 256) sc[e / n_kv][e % n_kv] = 0.0f;
    __syncthreads();

    // 2. Parallel 8-warp float4 dot products over 1024-wide chunks of H
    const bool vec4 = (H & 3) == 0 && ((((ulong64)normed) | ((ulong64)q) | ((ulong64)out)) & 15ull) == 0ull && (ois & 3) == 0;
    for (int b0 = 0; b0 < H; b0 += 1024) {
        const int n = H - b0 < 1024 ? H - b0 : 1024;
        for (int iq = 0; iq < nq; iq++) {
            const float *qi = q + (ulong64)iq * H + b0;
            for (int k = tid; k < n; k += 256) qs[iq][k] = qi[k];
        }
        __syncthreads();
        for (int j = warp; j < n_kv; j += 8) {
            const float *nj = normed + (ulong64)ix[j] * H + b0;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            if (vec4 && (n & 3) == 0) {
                const float4 *n4 = (const float4 *)nj;
                const float4 *q0 = (const float4 *)qs[0], *q1 = (const float4 *)qs[1];
                const float4 *q2 = (const float4 *)qs[2], *q3 = (const float4 *)qs[3];
                const int n_4 = n >> 2;
                for (int k = lane; k < n_4; k += 32) {
                    float4 sv = n4[k], v0 = q0[k];
                    d0 += v0.x * sv.x + v0.y * sv.y + v0.z * sv.z + v0.w * sv.w;
                    if (nq > 1) { float4 v1 = q1[k]; d1 += v1.x * sv.x + v1.y * sv.y + v1.z * sv.z + v1.w * sv.w; }
                    if (nq > 2) { float4 v2 = q2[k]; d2 += v2.x * sv.x + v2.y * sv.y + v2.z * sv.z + v2.w * sv.w; }
                    if (nq > 3) { float4 v3 = q3[k]; d3 += v3.x * sv.x + v3.y * sv.y + v3.z * sv.z + v3.w * sv.w; }
                }
            } else {
                for (int k = lane; k < n; k += 32) {
                    float sv = nj[k];
                    d0 += qs[0][k] * sv;
                    if (nq > 1) d1 += qs[1][k] * sv;
                    if (nq > 2) d2 += qs[2][k] * sv;
                    if (nq > 3) d3 += qs[3][k] * sv;
                }
            }
            d0 = warp_sum(d0);
            if (nq > 1) d1 = warp_sum(d1);
            if (nq > 2) d2 = warp_sum(d2);
            if (nq > 3) d3 = warp_sum(d3);
            if (lane == 0) {
                sc[0][j] += d0;
                if (nq > 1) sc[1][j] += d1;
                if (nq > 2) sc[2][j] += d2;
                if (nq > 3) sc[3][j] += d3;
            }
        }
        __syncthreads();
    }

    // 3. Softmax per query on warp iq < nq
    if (warp < nq && lane == 0) {
        float mx = -1e38f;
        for (int j = 0; j < n_kv; j++) {
            float v = sc[warp][j] * scale;
            sc[warp][j] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int j = 0; j < n_kv; j++) { float e = __expf(sc[warp][j] - mx); sc[warp][j] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int j = 0; j < n_kv; j++) sc[warp][j] *= inv;
    }
    __syncthreads();

    // 4. Weighted sum across all nq queries in one pass over normed states
    if (vec4) {
        const int n4 = H >> 2;
        for (int k = tid; k < n4; k += 256) {
            float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0, a2 = a0, a3 = a0;
            for (int j = 0; j < n_kv; j++) {
                float4 sv = ((const float4 *)(normed + (ulong64)ix[j] * H))[k];
                float w0 = sc[0][j];
                a0.x += w0 * sv.x; a0.y += w0 * sv.y; a0.z += w0 * sv.z; a0.w += w0 * sv.w;
                if (nq > 1) { float w1 = sc[1][j]; a1.x += w1 * sv.x; a1.y += w1 * sv.y; a1.z += w1 * sv.z; a1.w += w1 * sv.w; }
                if (nq > 2) { float w2 = sc[2][j]; a2.x += w2 * sv.x; a2.y += w2 * sv.y; a2.z += w2 * sv.z; a2.w += w2 * sv.w; }
                if (nq > 3) { float w3 = sc[3][j]; a3.x += w3 * sv.x; a3.y += w3 * sv.y; a3.z += w3 * sv.z; a3.w += w3 * sv.w; }
            }
            ((float4 *)(out + 0 * ois))[k] = a0;
            if (nq > 1) ((float4 *)(out + 1 * ois))[k] = a1;
            if (nq > 2) ((float4 *)(out + 2 * ois))[k] = a2;
            if (nq > 3) ((float4 *)(out + 3 * ois))[k] = a3;
        }
    } else {
        for (int h = tid; h < H; h += 256) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int j = 0; j < n_kv; j++) {
                float sv = normed[(ulong64)ix[j] * H + h];
                a0 += sc[0][j] * sv;
                if (nq > 1) a1 += sc[1][j] * sv;
                if (nq > 2) a2 += sc[2][j] * sv;
                if (nq > 3) a3 += sc[3][j] * sv;
            }
            out[0 * ois + h] = a0;
            if (nq > 1) out[1 * ois + h] = a1;
            if (nq > 2) out[2 * ois + h] = a2;
            if (nq > 3) out[3 * ois + h] = a3;
        }
    }
}

// Fast parallel 8-warp T-position depth attention (Grid: (nq, T, 1), block 256, n_kv <= 64).
extern "C" __global__ void __launch_bounds__(256)
k_ink2_depth_attn_ix_t_fast(const float *q, const float *normed, const int *ix,
                            float *out, int nq, int n_kv, int H, int T,
                            int slab, float scale, int ois) {
    __shared__ float qs[1024];
    __shared__ float sc[64];
    const int i = (int)blockIdx.x, t = (int)blockIdx.y;
    if (i >= nq || t >= T) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *qi = q + (ulong64)i * H;
    for (int j = tid; j < n_kv; j += 256) sc[j] = 0.0f;
    __syncthreads();
    const bool vec4 = (H & 3) == 0 && (slab & 3) == 0 && (ois & 3) == 0 &&
                      ((((ulong64)q) | ((ulong64)normed) | ((ulong64)out)) & 15ull) == 0ull;
    for (int b0 = 0; b0 < H; b0 += 1024) {
        const int n = H - b0 < 1024 ? H - b0 : 1024;
        for (int k = tid; k < n; k += 256) qs[k] = qi[b0 + k];
        __syncthreads();
        for (int j = warp; j < n_kv; j += 8) {
            const float *nj = normed + (ulong64)ix[j] * slab + (ulong64)t * H + b0;
            float d = 0.0f;
            if (vec4 && (n & 3) == 0) {
                const float4 *n4 = (const float4 *)nj, *q4 = (const float4 *)qs;
                const int n_4 = n >> 2;
                for (int k = lane; k < n_4; k += 32) {
                    float4 sv = n4[k], qv = q4[k];
                    d += qv.x * sv.x + qv.y * sv.y + qv.z * sv.z + qv.w * sv.w;
                }
            } else {
                for (int k = lane; k < n; k += 32) d += qs[k] * nj[k];
            }
            d = warp_sum(d);
            if (lane == 0) sc[j] += d;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float mx = -1e38f;
        for (int j = 0; j < n_kv; j++) { float v = sc[j] * scale; sc[j] = v; if (v > mx) mx = v; }
        float sum = 0.0f;
        for (int j = 0; j < n_kv; j++) { float e = __expf(sc[j] - mx); sc[j] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int j = 0; j < n_kv; j++) sc[j] *= inv;
    }
    __syncthreads();
    float *oi = out + (ulong64)i * ois + (ulong64)t * H;
    if (vec4) {
        const int n4 = H >> 2;
        float4 *o4 = (float4 *)oi;
        for (int k = tid; k < n4; k += 256) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int j = 0; j < n_kv; j++) {
                float4 sv = ((const float4 *)(normed + (ulong64)ix[j] * slab + (ulong64)t * H))[k];
                float w = sc[j];
                a.x += w * sv.x; a.y += w * sv.y; a.z += w * sv.z; a.w += w * sv.w;
            }
            o4[k] = a;
        }
    } else {
        for (int h = tid; h < H; h += 256) {
            float a = 0.0f;
            for (int j = 0; j < n_kv; j++)
                a += sc[j] * normed[(ulong64)ix[j] * slab + (ulong64)t * H + h];
            oi[h] = a;
        }
    }
}

// Fast multi-SM T = 1 router scores: 1 warp per expert row across (E + 7)/8 CTAs of 8 warps (256 threads).
extern "C" __global__ void __launch_bounds__(256)
k_ink2_route_d1_fast(const float *wr, const float *x, float *sc, int E, int H) {
    __shared__ float xs[4096];
    const bool use_smem = H <= 4096;
    if (use_smem) {
        for (int i = threadIdx.x; i < H; i += 256) xs[i] = x[i];
        __syncthreads();
    }
    const float *xp = use_smem ? xs : x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = (int)blockIdx.x * 8 + warp;
    if (e >= E) return;
    const float *we = wr + (ulong64)e * H;
    float s = 0.0f;
    if ((H & 3) == 0 && ((((ulong64)we) | ((ulong64)xp)) & 15ull) == 0ull) {
        const float4 *w4 = (const float4 *)we, *x4 = (const float4 *)xp;
        const int n4 = H >> 2;
        for (int k = lane; k < n4; k += 32) {
            float4 wv = w4[k], xv = x4[k];
            s += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int k = lane; k < H; k += 32) s += we[k] * xp[k];
    }
    s = warp_sum(s);
    if (lane == 0) sc[e] = 1.0f / (1.0f + expf(-s));
}

// Fused T = 1 router top-K + expert tables (1 warp = 32 threads, zero extra kernel launch).
extern "C" __global__ void __launch_bounds__(32)
k_ink2_route_top_tables_d1(const float *sc, const float *br, uchar *chosen, float *wt,
                           int *pc, int *tab, float *wv, int *hdr, int E, int K, float scale) {
    const unsigned FULL = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    for (int e = lane; e < E; e += 32) chosen[e] = 0;
    __syncwarp();
    int n = 0;
    for (int k = 0; k < K; k++) {
        int f = RT_NONE, bi = RT_NONE;
        float bv = 0.0f;
        for (int e = lane; e < E; e += 32) {
            if (chosen[e]) continue;
            if (f == RT_NONE) f = e;
            const float v = sc[e] + br[e];
            if (v != v) continue;
            if (bi == RT_NONE || v > bv) { bi = e; bv = v; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const int f2 = __shfl_xor_sync(FULL, f, o), bi2 = __shfl_xor_sync(FULL, bi, o);
            const float bv2 = __shfl_xor_sync(FULL, bv, o);
            f = f2 < f ? f2 : f;
            if (bi2 != RT_NONE && (bi == RT_NONE || bv2 > bv || (bv2 == bv && bi2 < bi))) { bi = bi2; bv = bv2; }
        }
        if (f == RT_NONE) break;
        const float vf = sc[f] + br[f];
        const int best = vf != vf ? f : bi;
        if (lane == 0) chosen[best] = 1;
        __syncwarp();
        n++;
    }
    int *idx = tab, *ex = tab + K, *po = tab + 2 * K, *pl = po + 2;
    if (lane == 0) {
        float sum = 0.0f;
        for (int e = 0; e < E; e++) if (chosen[e]) sum += sc[e];
        const float inv = scale / (sum + 1e-20f);
        int j = 0;
        for (int e = 0; e < E; e++) {
            if (chosen[e]) {
                const float w = sc[e] * inv;
                wt[e] = w;
                idx[j] = 0;
                ex[j] = e;
                wv[j] = w;
                pl[j] = j;
                j++;
            } else {
                wt[e] = 0.0f;
            }
        }
        pc[0] = n;
        po[0] = 0;
        po[1] = n;
        hdr[0] = n;
        hdr[1] = 0;
        hdr[2] = 0;
    }
}

// Fast FP32-sigmoid T > 1 router scores + arbitrary tile-width route_tables_tw (tile_w = 32 for INT8 TC MoE).
extern "C" __global__ void __launch_bounds__(256)
k_ink2_route_scores_fast(const float *wr, const float *x, float *sc, float *lg, int E, int H, int T) {
    __shared__ float rw[RS_E][RS_H + 1], xs[RS_T][RS_H];
    const int neb = (E + RS_E - 1) / RS_E;
    const int e0 = (int)(blockIdx.x % (unsigned)neb) * RS_E, t0 = (int)(blockIdx.x / (unsigned)neb) * RS_T;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int e = e0 + lane, t = t0 + w;
    float l = 0.0f;
    for (int h0 = 0; h0 < H; h0 += RS_H) {
        const int nh = H - h0 < RS_H ? H - h0 : RS_H;
        __syncthreads();
        for (int r = w; r < RS_E; r += 8)
            for (int c = lane; c < nh; c += 32) rw[r][c] = e0 + r < E ? wr[(ulong64)(e0 + r) * H + h0 + c] : 0.0f;
        for (int c = lane; c < nh; c += 32) xs[w][c] = t < T ? x[(ulong64)t * H + h0 + c] : 0.0f;
        __syncthreads();
        if (e < E && t < T) {
            #pragma unroll 8
            for (int c = 0; c < nh; c++) l += rw[lane][c] * xs[w][c];
        }
    }
    if (e >= E || t >= T) return;
    if (lg) lg[(ulong64)t * E + e] = l;
    sc[(ulong64)t * E + e] = 1.0f / (1.0f + expf(-l));
}

extern "C" __global__ void k_ink2_route_tables_tw(const uchar *chosen, const float *wt, const int *pc, int *tab,
                                                  float *wv, int *cnt, int *off, int *toff, int *hdr, int *col,
                                                  int E, int T, int K, int tile_w) {
    __shared__ uint cmask[512][4];
    __shared__ int s_cnt[128], s_off[128], s_toff[128], s_pc[512], s_po[513];
    const int NC = T * K;
    int *idx = tab, *ex = tab + NC, *po = tab + 2 * NC, *pl = po + T + 1, *tl = pl + NC;
    if (T <= 512 && E == 128 && (((ulong64)chosen) & 15ull) == 0ull) {
        // Fast bitmask path: load chosen[T][128] via 16-byte uint4 loads + stage pc[T] in shared memory
        for (int u = threadIdx.x; u < T * 4; u += blockDim.x) {
            const int t = u >> 2, w = u & 3;
            const uint4 *p4 = (const uint4 *)(chosen + (ulong64)t * 128 + w * 32);
            const uint4 a = p4[0], b = p4[1];
            const uint words[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
            uint m = 0u;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint v = words[k];
                m |= ((v & 0x00000001u) | ((v >> 7) & 0x00000002u) |
                      ((v >> 14) & 0x00000004u) | ((v >> 21) & 0x00000008u)) << (4 * k);
            }
            cmask[t][w] = m;
        }
        for (int t = threadIdx.x; t < T; t += blockDim.x) s_pc[t] = pc[t];
        __syncthreads();
        if (threadIdx.x < 128) {
            const int e = threadIdx.x, w = e >> 5, bit = e & 31;
            int c = 0;
            for (int t = 0; t < T; t++) c += (int)((cmask[t][w] >> bit) & 1u);
            s_cnt[e] = c;
            cnt[e] = c;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int ntile = 0, nall = 0;
            for (int e = 0; e < 128; e++) {
                const int ce = s_cnt[e];
                s_off[e] = nall;
                s_toff[e] = ntile;
                nall += ce;
                if (ce > 0) ntile += (ce + tile_w - 1) / tile_w;
            }
            int psum = 0;
            s_po[0] = 0;
            for (int t = 0; t < T; t++) { psum += s_pc[t]; s_po[t + 1] = psum; }
            hdr[0] = nall; hdr[1] = ntile; hdr[2] = nall;
        }
        __syncthreads();
        if (threadIdx.x < 128) {
            const int e = threadIdx.x, w = e >> 5, bit = e & 31;
            off[e] = s_off[e];
            toff[e] = s_toff[e];
            int j = s_off[e];
            for (int t = 0; t < T; t++) {
                if ((cmask[t][w] >> bit) & 1u) {
                    idx[j] = t; ex[j] = e; wv[j] = wt[(ulong64)t * 128 + e]; col[(ulong64)t * 128 + e] = j; j++;
                }
            }
            const int ce = s_cnt[e];
            for (int c = 0, k = s_toff[e]; c < ce; c += tile_w, k++) {
                tl[3 * k] = s_off[e] + c;
                tl[3 * k + 1] = ce - c < tile_w ? ce - c : tile_w;
                tl[3 * k + 2] = e;
            }
        }
        for (int t = threadIdx.x; t <= T; t += blockDim.x) po[t] = s_po[t];
        __syncthreads();
        for (int t = threadIdx.x; t < T; t += blockDim.x) {
            int k = s_po[t];
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                uint m = cmask[t][w];
                while (m) {
                    int b = __ffs((int)m) - 1;
                    pl[k++] = col[(ulong64)t * 128 + w * 32 + b];
                    m &= m - 1u;
                }
            }
        }
        return;
    }
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        int c = 0;
        for (int t = 0; t < T; t++) c += chosen[(ulong64)t * E + e];
        cnt[e] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int ntile = 0, nall = 0;
        for (int e = 0; e < E; e++) {
            off[e] = nall;
            toff[e] = ntile;
            nall += cnt[e];
            if (cnt[e] > 0) ntile += (cnt[e] + tile_w - 1) / tile_w;
        }
        po[0] = 0;
        for (int t = 0; t < T; t++) po[t + 1] = po[t] + pc[t];
        hdr[0] = nall; hdr[1] = ntile; hdr[2] = nall;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        int j = off[e];
        for (int t = 0; t < T; t++)
            if (chosen[(ulong64)t * E + e]) {
                idx[j] = t; ex[j] = e; wv[j] = wt[(ulong64)t * E + e]; col[(ulong64)t * E + e] = j; j++;
            }
        for (int c = 0, k = toff[e]; c < cnt[e]; c += tile_w, k++) {
            tl[3 * k] = off[e] + c;
            tl[3 * k + 1] = cnt[e] - c < tile_w ? cnt[e] - c : tile_w;
            tl[3 * k + 2] = e;
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        int k = po[t];
        for (int e = 0; e < E; e++)
            if (chosen[(ulong64)t * E + e]) pl[k++] = col[(ulong64)t * E + e];
    }
}

// Fused device-bounded SwiGLU + 32-element INT8 quantization (zero shared memory, zero block barriers)
// for k_gemm_i8_moe_80_* down_proj!
extern "C" __global__ void __launch_bounds__(256)
k_ink2_swiglu_i8_n(const float *act, signed char *xq, float *xd, int F, int cs,
                   float gc, float uc, const int *jed) {
    const int col = (int)blockIdx.x;
    if (col >= jed[0]) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nbk = F >> 5;
    const float *a = act + (ulong64)col * cs;
    for (int bk = warp; bk < nbk; bk += 8) {
        const int idx = bk * 32 + lane;
        const float v = ink2_swiglu_eval(a[idx], a[F + idx], gc, uc);
        float am = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float d = am * (1.0f / 127.0f);
        const int q = d > 0.0f ? __float2int_rn(v / d) : 0;
        xq[(ulong64)col * F + idx] = (signed char)q;
        if (lane == 0) xd[(ulong64)col * nbk + bk] = d;
    }
}

// Zero-barrier 32-lane register-direct T = 1 NVFP4 & IQ4_NL decode kernels (fast GPU mode).
static __device__ __forceinline__ float ink2_nvfp4_sub_dot(const uchar *rw, const float *xs, int b, int sub) {
    const uint *bw = (const uint *)(rw + (ulong64)b * 36);
    const float d = ink2_ue4m3f(bw[0] >> (8 * sub)) * 0.5f;
    const uint q0 = bw[1 + 2 * sub], q1 = bw[2 + 2 * sub];
    const uint kl0 = ink2_e2m1_lut4(q0 & 0x0F0F0F0Fu), kh0 = ink2_e2m1_lut4((q0 >> 4) & 0x0F0F0F0Fu);
    const uint kl1 = ink2_e2m1_lut4(q1 & 0x0F0F0F0Fu), kh1 = ink2_e2m1_lut4((q1 >> 4) & 0x0F0F0F0Fu);
    const float4 *xp4 = (const float4 *)(xs + b * 64 + sub * 16);
    const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
    float t = (float)(signed char)(kl0 & 0xFFu)         * x0.x
            + (float)(signed char)((kl0 >>  8) & 0xFFu) * x0.y
            + (float)(signed char)((kl0 >> 16) & 0xFFu) * x0.z
            + (float)((int)kl0 >> 24)                   * x0.w
            + (float)(signed char)(kl1 & 0xFFu)         * x1.x
            + (float)(signed char)((kl1 >>  8) & 0xFFu) * x1.y
            + (float)(signed char)((kl1 >> 16) & 0xFFu) * x1.z
            + (float)((int)kl1 >> 24)                   * x1.w
            + (float)(signed char)(kh0 & 0xFFu)         * x2.x
            + (float)(signed char)((kh0 >>  8) & 0xFFu) * x2.y
            + (float)(signed char)((kh0 >> 16) & 0xFFu) * x2.z
            + (float)((int)kh0 >> 24)                   * x2.w
            + (float)(signed char)(kh1 & 0xFFu)         * x3.x
            + (float)(signed char)((kh1 >>  8) & 0xFFu) * x3.y
            + (float)(signed char)((kh1 >> 16) & 0xFFu) * x3.z
            + (float)((int)kh1 >> 24)                   * x3.w;
    return d * t;
}

extern "C" __global__ void __launch_bounds__(256)
k_mvseg_nvfp4_d1_fast(MVSEG_PARAMS, const float *esc, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    __shared__ float xs[4096];
    const float scale = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    MVSEG_HEAD;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    const int nb = a.n_in / 64, nsub = nb * 4;
    const uchar *rw = wb + a.w_off + (ulong64)(row < a.n_out ? row : 0) * nb * 36;
    float s = 0.0f;
    for (int k0 = 0; k0 < nb; k0 += 64) {
        const int nbc = nb - k0 < 64 ? nb - k0 : 64;
        for (int i = threadIdx.x; i < nbc * 64; i += 256) xs[i] = x[k0 * 64 + i];
        __syncthreads();
        if (row < a.n_out) {
            const int sub_end = nbc * 4;
            for (int si = lane; si < sub_end; si += 32)
                s += ink2_nvfp4_sub_dot(rw + (ulong64)k0 * 36, xs, si >> 2, si & 3);
        }
        if (k0 + 64 < nb) __syncthreads();
    }
    (void)nsub;
    if (row < a.n_out) {
        s = warp_sum(s) * scale;
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

extern "C" __global__ void __launch_bounds__(128)
k_ink2_gu_nvfp4_fast_n(const uchar *wb, const float *dx, float *y, int H, int F,
                       const int *ex, ka_u64 w_es, int ycs, const float *esc,
                       float gc, float uc, const int *jed) {
    const int j = (int)blockIdx.y;
    if (j >= jed[0]) return;
    __shared__ float xs[4096];
    const int e = ex[j];
    const float scale = esc ? esc[e] : 1.0f;
    const uchar *we = wb + (ulong64)e * w_es;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int f0 = (int)(blockIdx.x * 4 + warp) * 2;
    const int nb = H / 64;
    float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
    for (int k0 = 0; k0 < nb; k0 += 64) {
        const int nbc = nb - k0 < 64 ? nb - k0 : 64;
        for (int i = threadIdx.x; i < nbc * 64; i += 128) xs[i] = dx[k0 * 64 + i];
        __syncthreads();
        if (f0 < F) {
            const uchar *g0p = we + ((ulong64)f0 * nb + k0) * 36;
            const uchar *u0p = we + ((ulong64)(F + f0) * nb + k0) * 36;
            const uchar *g1p = f0 + 1 < F ? we + ((ulong64)(f0 + 1) * nb + k0) * 36 : g0p;
            const uchar *u1p = f0 + 1 < F ? we + ((ulong64)(F + f0 + 1) * nb + k0) * 36 : u0p;
            const int sub_end = nbc * 4;
            for (int si = lane; si < sub_end; si += 32) {
                const int b = si >> 2, sub = si & 3;
                ag0 += ink2_nvfp4_sub_dot(g0p, xs, b, sub);
                au0 += ink2_nvfp4_sub_dot(u0p, xs, b, sub);
                if (f0 + 1 < F) {
                    ag1 += ink2_nvfp4_sub_dot(g1p, xs, b, sub);
                    au1 += ink2_nvfp4_sub_dot(u1p, xs, b, sub);
                }
            }
        }
        if (k0 + 64 < nb) __syncthreads();
    }
    if (f0 < F) {
        const float g0 = warp_sum(ag0) * scale, u0 = warp_sum(au0) * scale;
        if (lane == 0) y[(ulong64)j * ycs + f0] = ink2_swiglu_eval(g0, u0, gc, uc);
        if (f0 + 1 < F) {
            const float g1 = warp_sum(ag1) * scale, u1 = warp_sum(au1) * scale;
            if (lane == 0) y[(ulong64)j * ycs + f0 + 1] = ink2_swiglu_eval(g1, u1, gc, uc);
        }
    }
}

// Shape-specialized 0-ULP T = 1 NVFP4 expert kernels for Inkling-2-Mini (K = 1152 down: 4.5 KiB smem,
// K = 2304 gate+up: 9 KiB smem, single-pass constant unroll vs generic 16 KiB xs[4096]).
extern "C" __global__ void __launch_bounds__(256)
k_mvseg_nvfp4_d1_fast_1152(MVSEG_PARAMS, const float *esc, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    __shared__ float xs[1152];
    const float scale = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    MVSEG_HEAD;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    const uchar *rw = wb + a.w_off + (ulong64)(row < a.n_out ? row : 0) * (18u * 36u);
    for (int i = threadIdx.x; i < 1152; i += 256) xs[i] = x[i];
    __syncthreads();
    if (row < a.n_out) {
        float s = 0.0f;
        #pragma unroll
        for (int step = 0; step < 3; step++) {
            const int si = step * 32 + lane;
            if (si < 72) s += ink2_nvfp4_sub_dot(rw, xs, si >> 2, si & 3);
        }
        s = warp_sum(s) * scale;
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

extern "C" __global__ void __launch_bounds__(128)
k_ink2_gu_nvfp4_fast_2304(const uchar *wb, const float *dx, float *y, int H, int F,
                          const int *ex, ka_u64 w_es, int ycs, const float *esc,
                          float gc, float uc, const int *jed) {
    (void)H;
    const int j = (int)blockIdx.y;
    if (j >= jed[0]) return;
    __shared__ float xs[2304];
    const int e = ex[j];
    const float scale = esc ? esc[e] : 1.0f;
    const uchar *we = wb + (ulong64)e * w_es;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int f0 = (int)(blockIdx.x * 4 + warp) * 2;
    for (int i = threadIdx.x; i < 2304; i += 128) xs[i] = dx[i];
    __syncthreads();
    if (f0 < F) {
        const uchar *g0p = we + (ulong64)f0 * (36u * 36u);
        const uchar *u0p = we + (ulong64)(F + f0) * (36u * 36u);
        const uchar *g1p = f0 + 1 < F ? we + (ulong64)(f0 + 1) * (36u * 36u) : g0p;
        const uchar *u1p = f0 + 1 < F ? we + (ulong64)(F + f0 + 1) * (36u * 36u) : u0p;
        float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
        #pragma unroll
        for (int step = 0; step < 5; step++) {
            const int si = step * 32 + lane;
            if (si < 144) {
                const int b = si >> 2, sub = si & 3;
                ag0 += ink2_nvfp4_sub_dot(g0p, xs, b, sub);
                au0 += ink2_nvfp4_sub_dot(u0p, xs, b, sub);
                if (f0 + 1 < F) {
                    ag1 += ink2_nvfp4_sub_dot(g1p, xs, b, sub);
                    au1 += ink2_nvfp4_sub_dot(u1p, xs, b, sub);
                }
            }
        }
        const float g0 = warp_sum(ag0) * scale, u0 = warp_sum(au0) * scale;
        if (lane == 0) y[(ulong64)j * ycs + f0] = ink2_swiglu_eval(g0, u0, gc, uc);
        if (f0 + 1 < F) {
            const float g1 = warp_sum(ag1) * scale, u1 = warp_sum(au1) * scale;
            if (lane == 0) y[(ulong64)j * ycs + f0 + 1] = ink2_swiglu_eval(g1, u1, gc, uc);
        }
    }
}

static __device__ __forceinline__ float ink2_iq4nl_half_dot(const uchar *rw, const float *xs, int b, int half) {
    const uchar *blk = rw + (ulong64)b * 18;
    const float d = f16f(blk);
    const unsigned short *q16 = (const unsigned short *)(blk + 2 + half * 8);
    const uint w0 = (uint)q16[0] | ((uint)q16[1] << 16);
    const uint w1 = (uint)q16[2] | ((uint)q16[3] << 16);
    const uint kl0 = ink2_iq4_lut4(w0 & 0x0F0F0F0Fu), kh0 = ink2_iq4_lut4((w0 >> 4) & 0x0F0F0F0Fu);
    const uint kl1 = ink2_iq4_lut4(w1 & 0x0F0F0F0Fu), kh1 = ink2_iq4_lut4((w1 >> 4) & 0x0F0F0F0Fu);
    const float4 x0 = *(const float4 *)(xs + b * 32 + half * 8);
    const float4 x1 = *(const float4 *)(xs + b * 32 + half * 8 + 4);
    const float4 x2 = *(const float4 *)(xs + b * 32 + 16 + half * 8);
    const float4 x3 = *(const float4 *)(xs + b * 32 + 16 + half * 8 + 4);
    float t = (float)(signed char)(kl0 & 0xFFu)         * x0.x
            + (float)(signed char)((kl0 >>  8) & 0xFFu) * x0.y
            + (float)(signed char)((kl0 >> 16) & 0xFFu) * x0.z
            + (float)((int)kl0 >> 24)                   * x0.w
            + (float)(signed char)(kl1 & 0xFFu)         * x1.x
            + (float)(signed char)((kl1 >>  8) & 0xFFu) * x1.y
            + (float)(signed char)((kl1 >> 16) & 0xFFu) * x1.z
            + (float)((int)kl1 >> 24)                   * x1.w
            + (float)(signed char)(kh0 & 0xFFu)         * x2.x
            + (float)(signed char)((kh0 >>  8) & 0xFFu) * x2.y
            + (float)(signed char)((kh0 >> 16) & 0xFFu) * x2.z
            + (float)((int)kh0 >> 24)                   * x2.w
            + (float)(signed char)(kh1 & 0xFFu)         * x3.x
            + (float)(signed char)((kh1 >>  8) & 0xFFu) * x3.y
            + (float)(signed char)((kh1 >> 16) & 0xFFu) * x3.z
            + (float)((int)kh1 >> 24)                   * x3.w;
    return d * t;
}

extern "C" __global__ void __launch_bounds__(256)
k_mvseg_iq4_nl_d1_fast(MVSEG_PARAMS, const float *esc, const int *jsd, const int *jed) {
    j0 += jsd ? jsd[0] : 0;
    if (j0 + (int)blockIdx.y >= jed[0]) return;
    __shared__ float xs[4096];
    const float sc_ = esc ? esc[ex[j0 + (int)blockIdx.y]] : 1.0f;
    MVSEG_HEAD;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    const int nb = a.n_in / 32;
    const uchar *rw = wb + a.w_off + (ulong64)(row < a.n_out ? row : 0) * nb * 18;
    float s = 0.0f;
    for (int k0 = 0; k0 < nb; k0 += 128) {
        const int nbc = nb - k0 < 128 ? nb - k0 : 128;
        for (int i = threadIdx.x; i < nbc * 32; i += 256) xs[i] = x[k0 * 32 + i];
        __syncthreads();
        if (row < a.n_out) {
            const int hend = nbc * 2;
            for (int hi = lane; hi < hend; hi += 32)
                s += ink2_iq4nl_half_dot(rw + (ulong64)k0 * 18, xs, hi >> 1, hi & 1);
        }
        if (k0 + 128 < nb) __syncthreads();
    }
    if (row < a.n_out) {
        s = esc ? (warp_sum(s) * sc_) : warp_sum(s);
        if (lane == 0) y[row] = a.has_bias ? s + bias[row] : s;
    }
}

extern "C" __global__ void __launch_bounds__(128)
k_ink2_gu_iq4_nl_fast_n(const uchar *wb, const float *dx, float *y, int H, int F,
                        const int *ex, ka_u64 w_es, int ycs, const float *esc,
                        float gc, float uc, const int *jed) {
    const int j = (int)blockIdx.y;
    if (j >= jed[0]) return;
    __shared__ float xs[4096];
    const int e = ex[j];
    const float sc_ = esc ? esc[e] : 1.0f;
    const uchar *we = wb + (ulong64)e * w_es;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int f0 = (int)(blockIdx.x * 4 + warp) * 2;
    const int nb = H / 32;
    float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
    for (int k0 = 0; k0 < nb; k0 += 128) {
        const int nbc = nb - k0 < 128 ? nb - k0 : 128;
        for (int i = threadIdx.x; i < nbc * 32; i += 128) xs[i] = dx[k0 * 32 + i];
        __syncthreads();
        if (f0 < F) {
            const uchar *g0p = we + ((ulong64)f0 * nb + k0) * 18;
            const uchar *u0p = we + ((ulong64)(F + f0) * nb + k0) * 18;
            const uchar *g1p = f0 + 1 < F ? we + ((ulong64)(f0 + 1) * nb + k0) * 18 : g0p;
            const uchar *u1p = f0 + 1 < F ? we + ((ulong64)(F + f0 + 1) * nb + k0) * 18 : u0p;
            const int hend = nbc * 2;
            for (int hi = lane; hi < hend; hi += 32) {
                const int b = hi >> 1, half = hi & 1;
                ag0 += ink2_iq4nl_half_dot(g0p, xs, b, half);
                au0 += ink2_iq4nl_half_dot(u0p, xs, b, half);
                if (f0 + 1 < F) {
                    ag1 += ink2_iq4nl_half_dot(g1p, xs, b, half);
                    au1 += ink2_iq4nl_half_dot(u1p, xs, b, half);
                }
            }
        }
        if (k0 + 128 < nb) __syncthreads();
    }
    if (f0 < F) {
        const float g0 = esc ? (warp_sum(ag0) * sc_) : warp_sum(ag0);
        const float u0 = esc ? (warp_sum(au0) * sc_) : warp_sum(au0);
        if (lane == 0) y[(ulong64)j * ycs + f0] = ink2_swiglu_eval(g0, u0, gc, uc);
        if (f0 + 1 < F) {
            const float g1 = esc ? (warp_sum(ag1) * sc_) : warp_sum(ag1);
            const float u1 = esc ? (warp_sum(au1) * sc_) : warp_sum(au1);
            if (lane == 0) y[(ulong64)j * ycs + f0 + 1] = ink2_swiglu_eval(g1, u1, gc, uc);
        }
    }
}

// ============================================================================
// Qwen4 / MoE CUDA overhaul: 256-thread Cody-Waite parallel router, 32-lane
// coalesced multi-row Q2_K / IQ3_XXS / IQ3_S indirect decode GEMVs, graph-safe
// device-position QSA indexer kernels, and zero-sync grouped TC MoE glue.
// ============================================================================

static __device__ __forceinline__ float moe_expf_cw(float x) {
    if (x <= -87.33654f) return 0.0f;
    if (x >= 88.72283f)  return __int_as_float(0x7f800000);
    float kf = rintf(x * 1.4426950408889634f);
    float r  = __fmaf_rn(kf, -0.693145751953125f, x);
    r        = __fmaf_rn(kf, -1.428606765330187e-06f, r);
    float p  = 1.9875691500e-4f;
    p = __fmaf_rn(p, r, 1.3981999507e-3f);
    p = __fmaf_rn(p, r, 8.3334519073e-3f);
    p = __fmaf_rn(p, r, 4.1665795894e-2f);
    p = __fmaf_rn(p, r, 1.6666665459e-1f);
    p = __fmaf_rn(p, r, 5.0000001201e-1f);
    p = __fmaf_rn(p, __fmul_rn(r, r), r);
    p = __fadd_rn(p, 1.0f);
    return ldexpf(p, (int)kf);
}

// 256-thread parallel softmax + top-k MoE router (1 CTA per token, ne <= 512, used <= 32).
// Ties break toward the lowest expert index, matching serial k_moe_route and host moe_route.
extern "C" __global__ void __launch_bounds__(256)
k_moe_route_fast(const float *logits, int *sel, float *selw,
                 int ne, int used, int tokens, int ls, int renorm) {
    __shared__ float s_val[8], s_tw[32], s_scalar;
    __shared__ int   s_idx[8], s_bidx;
    const int t = (int)blockIdx.x;
    if (t >= tokens) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *src = logits + (ulong64)t * (ulong64)ls;
    const int e0 = tid, e1 = tid + 256;
    const float v0 = (e0 < ne) ? src[e0] : -3.402823466e+38f;
    const float v1 = (e1 < ne) ? src[e1] : -3.402823466e+38f;

    float mx = fmaxf(v0, v1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) s_val[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? s_val[lane] : -3.402823466e+38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, off));
        if (lane == 0) s_scalar = wv;
    }
    __syncthreads();
    mx = s_scalar;

    float p0 = (e0 < ne) ? moe_expf_cw(__fsub_rn(v0, mx)) : 0.0f;
    float p1 = (e1 < ne) ? moe_expf_cw(__fsub_rn(v1, mx)) : 0.0f;
    float sm = p0 + p1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sm += __shfl_xor_sync(0xffffffffu, sm, off);
    if (lane == 0) s_val[warp] = sm;
    __syncthreads();
    if (warp == 0) {
        float ws = (lane < 8) ? s_val[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            ws += __shfl_xor_sync(0xffffffffu, ws, off);
        if (lane == 0) s_scalar = ws;
    }
    __syncthreads();
    const float ssum = s_scalar;
    p0 = (e0 < ne) ? (p0 / ssum) : -2.0f;
    p1 = (e1 < ne) ? (p1 / ssum) : -2.0f;

    int   *ts = sel  + (ulong64)t * (ulong64)used;
    float *tw = selw + (ulong64)t * (ulong64)used;
    float denom = 0.0f;
    for (int s = 0; s < used; s++) {
        float bv = p0;
        int   bi = e0;
        if (e1 < ne && (p1 > bv || (p1 == bv && e1 < bi))) { bv = p1; bi = e1; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_val[lane] : -2.0f;
            int   wi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int   oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                s_bidx = wi;
                ts[s] = wi;
                s_tw[s] = wv;
                denom += wv;
            }
        }
        __syncthreads();
        if (e0 == s_bidx) p0 = -1.0f;
        if (e1 == s_bidx) p1 = -1.0f;
    }
    if (tid == 0) {
        for (int s = 0; s < used; s++)
            tw[s] = renorm ? (s_tw[s] / denom) : s_tw[s];
    }
}

// 32-lane coalesced, 4-row-per-warp, zero-smem indirect Q2_K MoE GEMV
// (grid = ((n_out + 15) / 16, nslots, 1), block = 128).
extern "C" __global__ void __launch_bounds__(128)
k_moe_gemv_q2_K_mr4(MOE_MV_PARAMS) {
    const unsigned row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 4u;
    const unsigned lane = threadIdx.x & 31u;
    if (row0 >= (unsigned)a.n_out) return;
    const uchar *wbase = wb + a.w_off + (ulong64)sel[blockIdx.y] * a.estride;
    const float *xb = x + (ulong64)blockIdx.y * a.xs;
    const int nb = a.n_in / 256;
    const int nh = (int)(lane >> 4);
    const int shift = (int)((lane >> 2) & 3u) * 2;
    const int qoff = 16 + nh * 32 + (int)(lane & 3u) * 8;
    const int sc_idx = (int)(lane >> 1);
    const bool w4 = (((ulong64)wbase & 3u) == 0u);
    const bool x16 = (((ulong64)xb & 15u) == 0u);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = 0; b < nb; b++) {
        const float *xp = xb + (ulong64)b * 256 + lane * 8;
        float4 x0, x1;
        if (x16) {
            x0 = *(const float4 *)xp;
            x1 = *(const float4 *)(xp + 4);
        } else {
            x0 = make_float4(xp[0], xp[1], xp[2], xp[3]);
            x1 = make_float4(xp[4], xp[5], xp[6], xp[7]);
        }
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (row0 + (unsigned)r < (unsigned)a.n_out) {
                const uchar *blk = wbase + ((ulong64)(row0 + (unsigned)r) * (ulong64)nb + (ulong64)b) * 84;
                float d, dmin;
                uint q0, q1;
                if (w4) {
                    uint hdr = *(const uint *)(blk + 80);
                    unsigned short hd = (unsigned short)(hdr & 0xFFFFu);
                    unsigned short hm = (unsigned short)(hdr >> 16);
                    d    = __half2float(*(const __half *)&hd);
                    dmin = __half2float(*(const __half *)&hm);
                    const uint *qp = (const uint *)(blk + qoff);
                    q0 = qp[0];
                    q1 = qp[1];
                } else {
                    d    = f16f(blk + 80);
                    dmin = f16f(blk + 82);
                    q0   = ld4_q2k(blk + qoff);
                    q1   = ld4_q2k(blk + qoff + 4);
                }
                const uint sc = blk[sc_idx];
                const float dl = d * (float)(sc & 0xFu);
                const float ml = dmin * (float)(sc >> 4);
                const uint v0 = (q0 >> shift) & 0x03030303u;
                const uint v1 = (q1 >> shift) & 0x03030303u;
                const float t = (float)(v0 & 3u)         * x0.x
                              + (float)((v0 >>  8) & 3u) * x0.y
                              + (float)((v0 >> 16) & 3u) * x0.z
                              + (float)(v0 >> 24)        * x0.w
                              + (float)(v1 & 3u)         * x1.x
                              + (float)((v1 >>  8) & 3u) * x1.y
                              + (float)((v1 >> 16) & 3u) * x1.z
                              + (float)(v1 >> 24)        * x1.w;
                acc[r] += dl * t - ml * sx;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        unsigned row = row0 + (unsigned)r;
        if (row < (unsigned)a.n_out) {
            float s = warp_sum(acc[r]);
            if (lane == 0) y[(ulong64)blockIdx.y * a.ys + row] = s;
        }
    }
}

// 4-row-per-warp, shared-memory-codebook indirect IQ3_XXS MoE GEMV
// (bit-identical to k_moe_mv_iq3_xxs; grid = ((n_out + 15) / 16, nslots, 1), block = 128).
extern "C" __global__ void __launch_bounds__(128)
k_moe_mv_iq3_xxs_mr4(MOE_MV_PARAMS) {
    __shared__ unsigned s_grid[256];
    for (unsigned gi = threadIdx.x; gi < 256u; gi += 128u) s_grid[gi] = kiq3xxs_grid[gi];
    __syncthreads();
    const unsigned row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 4u;
    const unsigned lane = threadIdx.x & 31u;
    if (row0 >= (unsigned)a.n_out) return;
    const uchar *wbase = wb + a.w_off + (ulong64)sel[blockIdx.y] * a.estride;
    const float *xb = x + (ulong64)blockIdx.y * a.xs;
    const int nb = a.n_in / 256;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; b++) {
        const float *xblk = xb + (ulong64)b * 256;
        #pragma unroll
        for (int r = 0; r < 4; r++)
            if (row0 + (unsigned)r < (unsigned)a.n_out)
                ink2_iq3xxs_lane_1(wbase + ((ulong64)(row0 + (unsigned)r) * (ulong64)nb + (ulong64)b) * 98,
                                   xblk, (int)lane, s_grid, acc + r);
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        unsigned row = row0 + (unsigned)r;
        if (row < (unsigned)a.n_out) {
            float s = warp_sum(acc[r]);
            if (lane == 0) y[(ulong64)blockIdx.y * a.ys + row] = s;
        }
    }
}

// 4-row-per-warp, shared-memory-codebook indirect IQ3_S MoE GEMV
// (bit-identical to k_moe_mv_iq3_s; grid = ((n_out + 15) / 16, nslots, 1), block = 128).
extern "C" __global__ void __launch_bounds__(128)
k_moe_mv_iq3_s_mr4(MOE_MV_PARAMS) {
    __shared__ unsigned s_grid[512];
    for (unsigned gi = threadIdx.x; gi < 512u; gi += 128u) s_grid[gi] = kiq3s_grid[gi];
    __syncthreads();
    const unsigned row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 4u;
    const unsigned lane = threadIdx.x & 31u;
    if (row0 >= (unsigned)a.n_out) return;
    const uchar *wbase = wb + a.w_off + (ulong64)sel[blockIdx.y] * a.estride;
    const float *xb = x + (ulong64)blockIdx.y * a.xs;
    const int nb = a.n_in / 256;
    const int ib = (int)(lane >> 2), l = (int)(lane & 3u), pair = ib >> 1, h = ib & 1;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; b++) {
        const float *xp = xb + (ulong64)b * 256 + ib * 32 + l * 8;
        const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (row0 + (unsigned)r < (unsigned)a.n_out) {
                const uchar *blk = wbase + ((ulong64)(row0 + (unsigned)r) * (ulong64)nb + (ulong64)b) * 110;
                const float d = f16f(blk);
                const uchar *qs = blk + 2 + ib * 8, *qh = blk + 66, *sg = blk + 74 + ib * 4, *sc = blk + 106;
                const float db = d * (float)(1 + 2 * (h ? (sc[pair] >> 4) : (sc[pair] & 0xF)));
                const unsigned hb = qh[ib];
                const unsigned g1 = s_grid[qs[2 * l + 0] | ((hb << (8 - 2 * l)) & 256u)];
                const unsigned g2 = s_grid[qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256u)];
                const unsigned signs = sg[l];
                float t = 0.0f;
                t += iq_w4(g1, 0, signs) * x0; t += iq_w4(g2, 0, signs >> 4) * x4;
                t += iq_w4(g1, 1, signs) * x1; t += iq_w4(g2, 1, signs >> 4) * x5;
                t += iq_w4(g1, 2, signs) * x2; t += iq_w4(g2, 2, signs >> 4) * x6;
                t += iq_w4(g1, 3, signs) * x3; t += iq_w4(g2, 3, signs >> 4) * x7;
                acc[r] += db * t;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        unsigned row = row0 + (unsigned)r;
        if (row < (unsigned)a.n_out) {
            float s = warp_sum(acc[r]);
            if (lane == 0) y[(ulong64)blockIdx.y * a.ys + row] = s;
        }
    }
}

static __device__ __forceinline__ float moe_act_eval_f32(float xg, float xu, int act) {
    if (act == 2) return swiglu_oai(xg, xu);
    if (act == 1) {
        float t = tanhf(0.7978845608f * (xg + 0.044715f * xg * xg * xg));
        return 0.5f * xg * (1.0f + t) * xu;
    }
    return (xg / (1.0f + expf(-xg))) * xu;
}

// Fused 0-ULP gate + up + actmul indirect IQ3_XXS / IQ3_S MoE GEMV (grid = ((n_out + 7) / 8, nslots, 1), block = 128).
// Bit-identical to k_moe_mv_iq3_{xxs,s}_mr4(gate) + k_moe_mv_iq3_{xxs,s}_mr4(up) + k_moe_actmul.
extern "C" __global__ void __launch_bounds__(128)
k_moe_gu_act_iq3_xxs_mr2(const uchar *wb_g, const uchar *wb_u, const float *x, float *y,
                         moe_gu_args a, const int *wsel, const int *sel,
                         const float *selw, const float *dscale) {
    __shared__ unsigned s_grid[256];
    for (unsigned gi = threadIdx.x; gi < 256u; gi += 128u) s_grid[gi] = kiq3xxs_grid[gi];
    __syncthreads();
    const unsigned row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    const unsigned lane = threadIdx.x & 31u;
    if (row0 >= (unsigned)a.n_out) return;
    const ulong64 widx = (ulong64)wsel[blockIdx.y];
    const uchar *gbase = wb_g + a.g_off + widx * a.g_estride;
    const uchar *ubase = wb_u + a.u_off + widx * a.u_estride;
    const float *xb = x + (ulong64)blockIdx.y * a.xs;
    const int nb = a.n_in / 256;
    float acc_g[2] = {0.0f, 0.0f}, acc_u[2] = {0.0f, 0.0f};
    for (int b = 0; b < nb; b++) {
        const float *xblk = xb + (ulong64)b * 256;
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            if (row0 + (unsigned)r < (unsigned)a.n_out) {
                const ulong64 boff = ((ulong64)(row0 + (unsigned)r) * (ulong64)nb + (ulong64)b) * 98u;
                ink2_iq3xxs_lane_1(gbase + boff, xblk, (int)lane, s_grid, acc_g + r);
                ink2_iq3xxs_lane_1(ubase + boff, xblk, (int)lane, s_grid, acc_u + r);
            }
        }
    }
    const float w = selw[blockIdx.y] * dscale[sel[blockIdx.y]];
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        unsigned row = row0 + (unsigned)r;
        if (row < (unsigned)a.n_out) {
            float xg = warp_sum(acc_g[r]);
            float xu = warp_sum(acc_u[r]);
            if (lane == 0)
                y[(ulong64)blockIdx.y * a.ys + row] = moe_act_eval_f32(xg, xu, a.act) * w;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
k_moe_gu_act_iq3_s_mr2(const uchar *wb_g, const uchar *wb_u, const float *x, float *y,
                       moe_gu_args a, const int *wsel, const int *sel,
                       const float *selw, const float *dscale) {
    __shared__ unsigned s_grid[512];
    for (unsigned gi = threadIdx.x; gi < 512u; gi += 128u) s_grid[gi] = kiq3s_grid[gi];
    __syncthreads();
    const unsigned row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    const unsigned lane = threadIdx.x & 31u;
    if (row0 >= (unsigned)a.n_out) return;
    const ulong64 widx = (ulong64)wsel[blockIdx.y];
    const uchar *gbase = wb_g + a.g_off + widx * a.g_estride;
    const uchar *ubase = wb_u + a.u_off + widx * a.u_estride;
    const float *xb = x + (ulong64)blockIdx.y * a.xs;
    const int nb = a.n_in / 256;
    const int ib = (int)(lane >> 2), l = (int)(lane & 3u), pair = ib >> 1, h = ib & 1;
    float acc_g[2] = {0.0f, 0.0f}, acc_u[2] = {0.0f, 0.0f};
    for (int b = 0; b < nb; b++) {
        const float *xp = xb + (ulong64)b * 256 + ib * 32 + l * 8;
        const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            if (row0 + (unsigned)r < (unsigned)a.n_out) {
                const ulong64 boff = ((ulong64)(row0 + (unsigned)r) * (ulong64)nb + (ulong64)b) * 110u;
                {
                    const uchar *blk = gbase + boff;
                    const float d = f16f(blk);
                    const uchar *qs = blk + 2 + ib * 8, *qh = blk + 66, *sg = blk + 74 + ib * 4, *sc = blk + 106;
                    const float db = d * (float)(1 + 2 * (h ? (sc[pair] >> 4) : (sc[pair] & 0xF)));
                    const unsigned hb = qh[ib];
                    const unsigned g1 = s_grid[qs[2 * l + 0] | ((hb << (8 - 2 * l)) & 256u)];
                    const unsigned g2 = s_grid[qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256u)];
                    const unsigned signs = sg[l];
                    float t = 0.0f;
                    t += iq_w4(g1, 0, signs) * x0; t += iq_w4(g2, 0, signs >> 4) * x4;
                    t += iq_w4(g1, 1, signs) * x1; t += iq_w4(g2, 1, signs >> 4) * x5;
                    t += iq_w4(g1, 2, signs) * x2; t += iq_w4(g2, 2, signs >> 4) * x6;
                    t += iq_w4(g1, 3, signs) * x3; t += iq_w4(g2, 3, signs >> 4) * x7;
                    acc_g[r] += db * t;
                }
                {
                    const uchar *blk = ubase + boff;
                    const float d = f16f(blk);
                    const uchar *qs = blk + 2 + ib * 8, *qh = blk + 66, *sg = blk + 74 + ib * 4, *sc = blk + 106;
                    const float db = d * (float)(1 + 2 * (h ? (sc[pair] >> 4) : (sc[pair] & 0xF)));
                    const unsigned hb = qh[ib];
                    const unsigned g1 = s_grid[qs[2 * l + 0] | ((hb << (8 - 2 * l)) & 256u)];
                    const unsigned g2 = s_grid[qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256u)];
                    const unsigned signs = sg[l];
                    float t = 0.0f;
                    t += iq_w4(g1, 0, signs) * x0; t += iq_w4(g2, 0, signs >> 4) * x4;
                    t += iq_w4(g1, 1, signs) * x1; t += iq_w4(g2, 1, signs >> 4) * x5;
                    t += iq_w4(g1, 2, signs) * x2; t += iq_w4(g2, 2, signs >> 4) * x6;
                    t += iq_w4(g1, 3, signs) * x3; t += iq_w4(g2, 3, signs >> 4) * x7;
                    acc_u[r] += db * t;
                }
            }
        }
    }
    const float w = selw[blockIdx.y] * dscale[sel[blockIdx.y]];
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        unsigned row = row0 + (unsigned)r;
        if (row < (unsigned)a.n_out) {
            float xg = warp_sum(acc_g[r]);
            float xu = warp_sum(acc_u[r]);
            if (lane == 0)
                y[(ulong64)blockIdx.y * a.ys + row] = moe_act_eval_f32(xg, xu, a.act) * w;
        }
    }
}

// CUDA-Graph-safe T = 1 QSA indexer ring store + conditional group-key fold.
// Reads pos = pos_dev[0] on device, writes kraw[pos % kraw_cap], cg_out[0] = (pos + 1) / R,
// and folds kgrp[pos / R] whenever (pos + 1) % R == 0 (bit-identical to k_qsa_kgroup).
extern "C" __global__ void k_qsa_prep_d1(const float *qsa_k, float *kraw, float *kgrp,
                                         const float *knorm, const float *fr, rope_args a,
                                         float eps, const int *pos_dev, int *cg_out,
                                         int R, int D, int kraw_cap) {
    __shared__ float red[128];
    const int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const int pos = pos_dev[0];
    const int p0 = pos % kraw_cap;
    float *dst = kraw + (ulong64)p0 * (ulong64)D;
    for (int i = tid; i < D; i += tpg) dst[i] = qsa_k[i];
    const int g0 = pos / R, g1 = (pos + 1) / R;
    if (tid == 0) cg_out[0] = g1;
    if (g1 <= g0) return;
    __syncthreads();
    const int g = g0;
    const int rbase = (int)(((ulong64)g * (ulong64)R) % (ulong64)kraw_cap);
    const float *r0 = kraw + (ulong64)rbase * (ulong64)D;
    float *kg = kgrp + (ulong64)g * (ulong64)D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += tpg) {
        float sum = r0[i];
        for (int r = 1; r < R; r++) sum += r0[(ulong64)r * (ulong64)D + i];
        float v = sum / (float)R;
        kg[i] = v;
        ss += v * v;
    }
    red[tid] = ss;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)D + eps);
    for (int i = tid; i < D; i += tpg) kg[i] = kg[i] * inv * knorm[i];
    __syncthreads();
    int rpos = g * R;
    for (int j = tid; j < a.half_dim; j += tpg) {
        float ang = (float)rpos * fr[j];
        float c = cosf(ang) * a.mscale, s = sinf(ang) * a.mscale;
        int i0 = a.neox ? j : 2 * j;
        int i1 = a.neox ? j + a.half_dim : i0 + 1;
        float x0 = kg[i0], x1 = kg[i1];
        kg[i0] = x0 * c - x1 * s;
        kg[i1] = x0 * s + x1 * c;
    }
}

// CUDA-Graph-safe T = 1 QSA group scoring: exits immediately when cg[0] <= gb,
// otherwise runs k_qsa_score's exact canonical reduction over g < cg[0].
extern "C" __global__ void k_qsa_score_d1(const float *q, const float *keys, float *sc,
                                          const int *cg, int gb, int H, int D, int G) {
    const int n_grp = cg[0];
    if (n_grp <= gb) return;
    int lane = (int)(threadIdx.x & (CANON_LANES - 1));
    long long sub = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / CANON_LANES;
    int g = (int)sub;
    bool live = g < n_grp;
    if (!live) g = 0;
    const float *k = keys + (size_t)g * (size_t)D;
    float s = 0.0f;
    for (int h = 0; h < H; h++) {
        const float *x = q + (size_t)h * (size_t)D;
        float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
        int i = 0;
        for (; i + 32 <= D; i += 32) {
            a = fmaf(k[i + lane],      x[i + lane],      a);
            b = fmaf(k[i + 8 + lane],  x[i + 8 + lane],  b);
            c = fmaf(k[i + 16 + lane], x[i + 16 + lane], c);
            d = fmaf(k[i + 24 + lane], x[i + 24 + lane], d);
        }
        float t = canon_tree8_warp(__fadd_rn(__fadd_rn(a, b), __fadd_rn(c, d)));
        if (lane == 0) {
            for (int j = i; j < D; j++) t = __fadd_rn(t, __fmul_rn(x[j], k[j]));
            s = __fadd_rn(s, t > 0.0f ? t : 0.0f);
        }
    }
    if (live && lane == 0) sc[g] = __fdiv_rn(s, __fsqrt_rn((float)D));
}

// CUDA-Graph-safe T = 1 QSA group selection: identical to k_qsa_select for row 0,
// accumulating any fault into fault_acc[0] so zero mid-forward StreamSynchronize is needed.
extern "C" __global__ void k_qsa_select_d1(const float *sc, const int *cg_rows, int gb, int G,
                                           unsigned char *keep, float *cut_out, float *gap_out,
                                           int *masked, int *fault, int *fault_acc) {
    __shared__ unsigned hist[256];
    __shared__ int warp_sums[32];
    __shared__ unsigned sh_prefix, sh_k, sh_bad, sh_drop;
    __shared__ int sh_above, sh_base;
    (void)G;
    const int tid = threadIdx.x, nt = blockDim.x, nw = nt >> 5;
    const int cg = cg_rows[0];
    if (cg <= gb) {
        if (tid == 0) { masked[0] = 0; fault[0] = 0; }
        return;
    }
    if (tid == 0) { sh_bad = 0u; sh_prefix = 0u; sh_k = (unsigned)gb; sh_above = 0; sh_drop = 0u; sh_base = 0; }
    __syncthreads();
    for (int g = tid; g < cg; g += nt) {
        unsigned u = __float_as_uint(sc[g]);
        if ((u & 0x80000000u) || (u & 0x7fffffffu) > 0x7f800000u) atomicOr(&sh_bad, 1u);
    }
    __syncthreads();
    if (sh_bad) {
        if (tid == 0) { masked[0] = 1; fault[0] = 1; atomicOr(fault_acc, 1); }
        return;
    }
    unsigned mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0u;
        __syncthreads();
        const unsigned prefix = sh_prefix;
        for (int g = tid; g < cg; g += nt) {
            unsigned u = __float_as_uint(sc[g]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned k = sh_k;
            int b = 255;
            for (; b > 0; b--) {
                if (hist[b] >= k) break;
                k -= hist[b];
            }
            sh_k = k;
            sh_prefix = prefix | ((unsigned)b << shift);
        }
        __syncthreads();
        mask |= 255u << shift;
    }
    const unsigned cut_u = sh_prefix;
    for (int g = tid; g < cg; g += nt) {
        unsigned u = __float_as_uint(sc[g]);
        if (u > cut_u) atomicAdd(&sh_above, 1);
    }
    __syncthreads();
    const int need_ties = gb - sh_above;
    const int lane = tid & 31, warp = tid >> 5;
    for (int base = 0; base < cg; base += nt) {
        int g = base + tid;
        int is_tie = 0;
        unsigned u = 0u;
        if (g < cg) {
            u = __float_as_uint(sc[g]);
            is_tie = (u == cut_u);
        }
        int p = is_tie;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, p, d);
            if (lane >= d) p += n;
        }
        if (lane == 31) warp_sums[warp] = p;
        __syncthreads();
        if (warp == 0) {
            int wp = lane < nw ? warp_sums[lane] : 0;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, wp, d);
                if (lane >= d) wp += n;
            }
            if (lane < nw) warp_sums[lane] = wp;
        }
        __syncthreads();
        int rank = sh_base + (warp > 0 ? warp_sums[warp - 1] : 0) + p - is_tie;
        if (g < cg) {
            bool kept = (u > cut_u) || (is_tie && rank < need_ties);
            keep[g] = kept ? 1 : 0;
            if (!kept) atomicMax(&sh_drop, u);
        }
        __syncthreads();
        if (tid == 0) sh_base += warp_sums[nw - 1];
        __syncthreads();
    }
    if (tid == 0) {
        float cut = __uint_as_float(cut_u);
        cut_out[0] = cut;
        gap_out[0] = __fsub_rn(cut, __uint_as_float(sh_drop));
        masked[0] = 1;
        fault[0] = 0;
    }
}

// Deterministic zero-sync MoE tile compaction for BN = 16 Tensor Core grouped prefill
// (grid = (1, 1, 1), block = 512, ne <= 512, tn * used <= 4096).
extern "C" __global__ void __launch_bounds__(512)
k_moe_build_tiles_16(const int *sel, int tn, int used, int ne,
                     int *tiles, int *knd, int *d_idx, int *d_col) {
    __shared__ unsigned short s_sel[4096];
    __shared__ int s_ws1[16], s_ws2[16];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int total = tn * used;
    for (int i = tid; i < total; i += 512)
        s_sel[i] = (unsigned short)sel[i];
    __syncthreads();

    int my_cnt = 0;
    if (tid < ne) {
        const unsigned short me = (unsigned short)tid;
        for (int i = 0; i < total; i++)
            if (s_sel[i] == me) my_cnt++;
    }
    const int my_nt = (my_cnt + 15) >> 4;

    int ic = my_cnt, it = my_nt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int nc = __shfl_up_sync(0xffffffffu, ic, d);
        int nt = __shfl_up_sync(0xffffffffu, it, d);
        if (lane >= d) { ic += nc; it += nt; }
    }
    if (lane == 31) { s_ws1[warp] = ic; s_ws2[warp] = it; }
    __syncthreads();
    if (warp == 0) {
        int w1 = (lane < 16) ? s_ws1[lane] : 0;
        int w2 = (lane < 16) ? s_ws2[lane] : 0;
        int iw1 = w1, iw2 = w2;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            int n1 = __shfl_up_sync(0xffffffffu, iw1, d);
            int n2 = __shfl_up_sync(0xffffffffu, iw2, d);
            if (lane >= d) { iw1 += n1; iw2 += n2; }
        }
        if (lane < 16) { s_ws1[lane] = iw1 - w1; s_ws2[lane] = iw2 - w2; }
        if (lane == 15) knd[0] = iw2;
    }
    __syncthreads();

    if (tid < ne && my_cnt > 0) {
        const int my_off  = (ic - my_cnt) + s_ws1[warp];
        const int my_toff = (it - my_nt)  + s_ws2[warp];
        for (int k = 0; k < my_nt; k++) {
            int c0  = my_off + k * 16;
            int rem = my_cnt - k * 16;
            int ti  = my_toff + k;
            tiles[3 * ti + 0] = c0;
            tiles[3 * ti + 1] = rem < 16 ? rem : 16;
            tiles[3 * ti + 2] = tid;
        }
        int pos = my_off;
        const unsigned short me = (unsigned short)tid;
        for (int i = 0; i < total; i++) {
            if (s_sel[i] == me) {
                d_idx[pos] = i / used;
                d_col[i]   = pos;
                pos++;
            }
        }
    }
}

// Fused gated activation (SiLU / GELU / GELU_ERF) + per-column absmax + scaled FP16 pack
// for grouped MoE down-projection input (grid = (total_cols, 1, 1), block = 128).
extern "C" __global__ void __launch_bounds__(128)
k_moe_swiglu_half(const float *gate, const float *up, __half *xh_out, float *xsc_out,
                  int nff, int total_cols, int act) {
    __shared__ float s_max[4], s_absmax;
    const int col = (int)blockIdx.x;
    if (col >= total_cols) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *gc = gate + (ulong64)col * (ulong64)nff;
    const float *uc = up   + (ulong64)col * (ulong64)nff;
    __half *hc = xh_out + (ulong64)col * (ulong64)nff;

    auto eval_act = [&](float g) -> float {
        if (act == 1) { // GELU (tanh approximation)
            return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
        } else if (act == 2) { // GELU_ERF
            return 0.5f * g * (1.0f + erff(g * 0.7071067811865475f));
        }
        return g / (1.0f + expf(-g)); // SiLU
    };

    if (nff <= 1024) {
        float vals[8];
        float m = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int i = tid + k * 128;
            if (i < nff) {
                float v = eval_act(gc[i]) * uc[i];
                vals[k] = v;
                m = fmaxf(m, fabsf(v));
            } else {
                vals[k] = 0.0f;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) s_max[warp] = m;
        __syncthreads();
        if (warp == 0) {
            float wm = (lane < 4) ? s_max[lane] : 0.0f;
            wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
            wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
            if (lane == 0) {
                float am = wm > 1e-30f ? wm : 1.0f;
                s_absmax = am;
                xsc_out[col] = am;
            }
        }
        __syncthreads();
        const float xinv = 16384.0f / s_absmax;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int i = tid + k * 128;
            if (i < nff) hc[i] = __float2half(vals[k] * xinv);
        }
    } else {
        float m = 0.0f;
        for (int i = tid; i < nff; i += 128) {
            float v = eval_act(gc[i]) * uc[i];
            m = fmaxf(m, fabsf(v));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) s_max[warp] = m;
        __syncthreads();
        if (warp == 0) {
            float wm = (lane < 4) ? s_max[lane] : 0.0f;
            wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
            wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
            if (lane == 0) {
                float am = wm > 1e-30f ? wm : 1.0f;
                s_absmax = am;
                xsc_out[col] = am;
            }
        }
        __syncthreads();
        const float xinv = 16384.0f / s_absmax;
        for (int i = tid; i < nff; i += 128) {
            float v = eval_act(gc[i]) * uc[i];
            hc[i] = __float2half(v * xinv);
        }
    }
}

// Deterministic slot-order weighted sum of grouped MoE down-projection columns
// (grid = ((n_embd + 255) / 256, tn, 1), block = 256).
extern "C" __global__ void __launch_bounds__(256)
k_moe_sum_cols(float *xb, const float *dout, const int *d_col, const float *selw,
               int n_embd, int used, int xdim) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = (int)blockIdx.y;
    if (i >= n_embd) return;
    const int base = t * used;
    float sum = 0.0f;
    for (int s = 0; s < used; s++) {
        int c = d_col[base + s];
        sum += selw[base + s] * dout[(ulong64)c * (ulong64)n_embd + i];
    }
    xb[(ulong64)t * (ulong64)xdim + i] = sum;
}

// Pack all QSA slots' newly written raw key row (and completed group key row when
// (pos + 1) % R == 0) into one contiguous scratch slice inside the decode CUDA Graph
// so host sync moves 1 async DMA instead of 10-20 synchronous PCIe round-trips.
extern "C" __global__ void k_qsa_gather_d1(const float *kraw, const float *kgrp, float *out,
                                           const int *pos_dev, int R, int D, int kraw_cap, int G) {
    const int slot = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int pos = pos_dev[0];
    const int p0 = pos % kraw_cap, g0 = pos / R;
    const float *sr = kraw + ((ulong64)slot * (ulong64)kraw_cap + (ulong64)p0) * (ulong64)D;
    float *dr = out + (ulong64)slot * (ulong64)D;
    for (int i = tid; i < D; i += (int)blockDim.x) dr[i] = sr[i];
    if ((pos + 1) / R > g0) {
        const float *sg = kgrp + ((ulong64)slot * (ulong64)G + (ulong64)g0) * (ulong64)D;
        float *dg = out + (ulong64)(gridDim.x + (unsigned)slot) * (ulong64)D;
        for (int i = tid; i < D; i += (int)blockDim.x) dg[i] = sg[i];
    }
}

// ============================================================================
// Vision Encoder (--mmproj) CUDA Kernels (SM75+ compatible exact FP32 math)
// ============================================================================

template <int WKIND> // 0=F32, 1=F16, 2=BF16
__device__ __forceinline__ float vis_load_w(const void *W, ulong64 idx) {
    if (WKIND == 0) return ((const float *)W)[idx];
    if (WKIND == 1) return f16f((const uchar *)(((const ushort16 *)W) + idx));
    unsigned int u = ((unsigned int)((const ushort16 *)W)[idx]) << 16;
    return __uint_as_float(u);
}

// 32x32 shared-memory tiled GEMM: Y[N, O] = X[N, K] * W[O, K]^T + (bias ? bias[O] : 0)
// Grid = ((O + 31)/32, (N + 31)/32, 1), Block = (16, 16, 1) -> each thread computes 2x2 outputs.
template <int WKIND>
__device__ __forceinline__ void vis_gemm_tile_body(
    const float *X, const void *W, const float *bias, float *Y,
    int N, int K, int O, int has_bias)
{
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    const int tx = (int)threadIdx.x, ty = (int)threadIdx.y;
    const int o0 = (int)blockIdx.x * 32;
    const int n0 = (int)blockIdx.y * 32;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int dy = 0; dy < 2; dy++) {
            int nr = n0 + ty * 2 + dy;
            int wr = o0 + ty * 2 + dy;
            #pragma unroll
            for (int dx = 0; dx < 2; dx++) {
                int kc = k0 + tx * 2 + dx;
                As[ty * 2 + dy][tx * 2 + dx] = (nr < N && kc < K) ? X[(ulong64)nr * (ulong64)K + (ulong64)kc] : 0.0f;
                Bs[ty * 2 + dy][tx * 2 + dx] = (wr < O && kc < K) ? vis_load_w<WKIND>(W, (ulong64)wr * (ulong64)K + (ulong64)kc) : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk++) {
            float a0 = As[ty * 2 + 0][kk];
            float a1 = As[ty * 2 + 1][kk];
            float b0 = Bs[tx * 2 + 0][kk];
            float b1 = Bs[tx * 2 + 1][kk];
            acc00 = __fmaf_rn(a0, b0, acc00);
            acc01 = __fmaf_rn(a0, b1, acc01);
            acc10 = __fmaf_rn(a1, b0, acc10);
            acc11 = __fmaf_rn(a1, b1, acc11);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dy = 0; dy < 2; dy++) {
        int nr = n0 + ty * 2 + dy;
        if (nr < N) {
            #pragma unroll
            for (int dx = 0; dx < 2; dx++) {
                int oc = o0 + tx * 2 + dx;
                if (oc < O) {
                    float v = (dy == 0) ? (dx == 0 ? acc00 : acc01) : (dx == 0 ? acc10 : acc11);
                    if (has_bias) v += bias[oc];
                    Y[(ulong64)nr * (ulong64)O + (ulong64)oc] = v;
                }
            }
        }
    }
}

extern "C" __global__ void k_vis_gemm_f32(const float *X, const void *W, const float *bias, float *Y,
                                          int N, int K, int O, int has_bias) {
    vis_gemm_tile_body<0>(X, W, bias, Y, N, K, O, has_bias);
}
extern "C" __global__ void k_vis_gemm_f16(const float *X, const void *W, const float *bias, float *Y,
                                          int N, int K, int O, int has_bias) {
    vis_gemm_tile_body<1>(X, W, bias, Y, N, K, O, has_bias);
}
extern "C" __global__ void k_vis_gemm_bf16(const float *X, const void *W, const float *bias, float *Y,
                                           int N, int K, int O, int has_bias) {
    vis_gemm_tile_body<2>(X, W, bias, Y, N, K, O, has_bias);
}

// Transposed base weight GEMM for Vision LoRA --train-gpu: dX[N, K] = dY[N, O] @ W[O, K]
template <int WKIND>
__device__ __forceinline__ void vis_bwd_x_tile_body(
    const float *dY, const void *W, float *dX,
    int N, int K, int O)
{
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    const int tx = (int)threadIdx.x, ty = (int)threadIdx.y;
    const int k0 = (int)blockIdx.x * 32;
    const int n0 = (int)blockIdx.y * 32;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (int o0 = 0; o0 < O; o0 += 32) {
        #pragma unroll
        for (int dy = 0; dy < 2; dy++) {
            int nr = n0 + ty * 2 + dy;
            int wr = o0 + ty * 2 + dy;
            #pragma unroll
            for (int dx = 0; dx < 2; dx++) {
                int oc = o0 + tx * 2 + dx;
                int kc = k0 + tx * 2 + dx;
                As[ty * 2 + dy][tx * 2 + dx] = (nr < N && oc < O) ? dY[(ulong64)nr * (ulong64)O + (ulong64)oc] : 0.0f;
                Bs[ty * 2 + dy][tx * 2 + dx] = (wr < O && kc < K) ? vis_load_w<WKIND>(W, (ulong64)wr * (ulong64)K + (ulong64)kc) : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int oo = 0; oo < 32; oo++) {
            float a0 = As[ty * 2 + 0][oo];
            float a1 = As[ty * 2 + 1][oo];
            float b0 = Bs[oo][tx * 2 + 0];
            float b1 = Bs[oo][tx * 2 + 1];
            acc00 = __fmaf_rn(a0, b0, acc00);
            acc01 = __fmaf_rn(a0, b1, acc01);
            acc10 = __fmaf_rn(a1, b0, acc10);
            acc11 = __fmaf_rn(a1, b1, acc11);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dy = 0; dy < 2; dy++) {
        int nr = n0 + ty * 2 + dy;
        if (nr < N) {
            #pragma unroll
            for (int dx = 0; dx < 2; dx++) {
                int kc = k0 + tx * 2 + dx;
                if (kc < K) {
                    float v = (dy == 0) ? (dx == 0 ? acc00 : acc01) : (dx == 0 ? acc10 : acc11);
                    dX[(ulong64)nr * (ulong64)K + (ulong64)kc] = v;
                }
            }
        }
    }
}

extern "C" __global__ void k_vis_bwd_x_f32(const float *dY, const void *W, float *dX, int N, int K, int O) {
    vis_bwd_x_tile_body<0>(dY, W, dX, N, K, O);
}
extern "C" __global__ void k_vis_bwd_x_f16(const float *dY, const void *W, float *dX, int N, int K, int O) {
    vis_bwd_x_tile_body<1>(dY, W, dX, N, K, O);
}
extern "C" __global__ void k_vis_bwd_x_bf16(const float *dY, const void *W, float *dX, int N, int K, int O) {
    vis_bwd_x_tile_body<2>(dY, W, dX, N, K, O);
}

// Vision LoRA B-stage accumulate: Y[N, O] += scale * (T_mid[N, r] @ B[O, r]^T)
extern "C" __global__ void k_vis_lora_b_add(const float *T_mid, const float *B, float *Y,
                                            int N, int r, int O, float scale) {
    const int o = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int n = (int)blockIdx.y;
    if (o >= O || n >= N) return;
    const float *tr = T_mid + (ulong64)n * (ulong64)r;
    const float *br = B + (ulong64)o * (ulong64)r;
    float acc = 0.0f;
    for (int k = 0; k < r; k++) acc = __fmaf_rn(br[k], tr[k], acc);
    float *yd = Y + (ulong64)n * (ulong64)O + (ulong64)o;
    *yd = __fmaf_rn(scale, acc, *yd);
}

// Inkling 2 0-ULP host-chain twin LoRA kernels (matching ink2_lora_apply and kernels_ink2.metal)
extern "C" __global__ void k_ink2_lora_a(const float *A, const float *x, float *tmp,
                                         int r, int n_in, int T) {
    const int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = (int)blockIdx.y;
    if (k >= r || t >= T) return;
    const float *ak = A + (ulong64)k * (ulong64)n_in;
    const float *xt = x + (ulong64)t * (ulong64)n_in;
    float acc = 0.0f;
    for (int i = 0; i < n_in; i++) acc = __fmaf_rn(ak[i], xt[i], acc);
    tmp[(ulong64)t * (ulong64)r + (ulong64)k] = acc;
}

extern "C" __global__ void k_ink2_lora_b(const float *B, const float *tmp, float *y,
                                         int r, int n_out, int T, float scale) {
    const int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = (int)blockIdx.y;
    if (j >= n_out || t >= T) return;
    const float *bj = B + (ulong64)j * (ulong64)r;
    const float *tt = tmp + (ulong64)t * (ulong64)r;
    float *yt = y + (ulong64)t * (ulong64)n_out;
    float acc = 0.0f;
    for (int k = 0; k < r; k++) acc = __fmaf_rn(bj[k], tt[k], acc);
    yt[j] = __fmaf_rn(scale, acc, yt[j]);
}

// mode: 0 = LayerNorm (with w and optional b), 1 = weighted RMSNorm, 2 = unweighted RMSNorm
extern "C" __global__ void k_vis_norm(const float *x, const float *w, const float *b, float *y,
                                      int D, float eps, int mode, int has_b) {
    __shared__ double sm[256];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float *xr = x + (ulong64)row * (ulong64)D;
    float *yr = y + (ulong64)row * (ulong64)D;

    if (mode == 0) {
        double s = 0.0;
        for (int i = tid; i < D; i += 256) s += (double)xr[i];
        sm[tid] = s;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) sm[tid] += sm[tid + off];
            __syncthreads();
        }
        float mean = (float)(sm[0] / (double)D);
        double vs = 0.0;
        for (int i = tid; i < D; i += 256) {
            double df = (double)xr[i] - (double)mean;
            vs += df * df;
        }
        sm[tid] = vs;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) sm[tid] += sm[tid + off];
            __syncthreads();
        }
        float inv = rsqrtf((float)(sm[0] / (double)D) + eps);
        for (int i = tid; i < D; i += 256) {
            float v = (xr[i] - mean) * inv * w[i];
            if (has_b) v += b[i];
            yr[i] = v;
        }
    } else {
        double ss = 0.0;
        for (int i = tid; i < D; i += 256) ss += (double)xr[i] * (double)xr[i];
        sm[tid] = ss;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) sm[tid] += sm[tid + off];
            __syncthreads();
        }
        float inv = rsqrtf((float)(sm[0] / (double)D) + eps);
        if (mode == 1) {
            for (int i = tid; i < D; i += 256) yr[i] = xr[i] * inv * w[i];
        } else {
            for (int i = tid; i < D; i += 256) yr[i] = xr[i] * inv;
        }
    }
}

// In-place 2D RoPE on Q and K; Grid = (N, nh, 1), Block = (64, 1, 1)
extern "C" __global__ void k_vis_rope_2d(float *Q, float *K, const float *cos_tab, const float *sin_tab,
                                         int qkv_stride, int k_off, int hd, int pairwise) {
    const int t = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int j = (int)threadIdx.x;
    const int half = hd >> 1;
    if (j >= half) return;
    const float *ct = cos_tab + (ulong64)t * (ulong64)hd;
    const float *st = sin_tab + (ulong64)t * (ulong64)hd;
    float *qh = Q + (ulong64)t * (ulong64)qkv_stride + (ulong64)h * (ulong64)hd;
    float *kh = K + (ulong64)t * (ulong64)qkv_stride + (ulong64)k_off + (ulong64)h * (ulong64)hd;
    int i0 = pairwise ? (2 * j) : j;
    int i1 = pairwise ? (2 * j + 1) : (j + half);
    float q0 = qh[i0], q1 = qh[i1];
    qh[i0] = q0 * ct[i0] - q1 * st[i0];
    qh[i1] = q1 * ct[i1] + q0 * st[i1];
    float k0 = kh[i0], k1 = kh[i1];
    kh[i0] = k0 * ct[i0] - k1 * st[i0];
    kh[i1] = k1 * ct[i1] + k0 * st[i1];
}

// Online-softmax bidirectional MHA supporting full & windowed cu_seqlens (hd <= 128).
// Grid = (max_win_len, nh, n_win), Block = (32, 1, 1) -> 1 warp per (query, head).
extern "C" __global__ void k_vis_mha(const float *Q, const float *K, const float *V, float *O,
                                     const int *cu_seqlens, int qkv_stride, int k_off, int v_off,
                                     int nh, int hd, int D, float scale) {
    const int q_rel = (int)blockIdx.x;
    const int h     = (int)blockIdx.y;
    const int w     = (int)blockIdx.z;
    const int lane  = (int)threadIdx.x;
    const int s0 = cu_seqlens[w], s1 = cu_seqlens[w + 1];
    const int qi = s0 + q_rel;
    if (qi >= s1) return;

    const float *qh = Q + (ulong64)qi * (ulong64)qkv_stride + (ulong64)h * (ulong64)hd;
    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int d = lane + u * 32;
        if (d < hd) qreg[u] = qh[d];
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int kj = s0; kj < s1; kj++) {
        const float *kh = K + (ulong64)kj * (ulong64)qkv_stride + (ulong64)k_off + (ulong64)h * (ulong64)hd;
        const float *vh = V + (ulong64)kj * (ulong64)qkv_stride + (ulong64)v_off + (ulong64)h * (ulong64)hd;
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int d = lane + u * 32;
            if (d < hd) dot = __fmaf_rn(qreg[u], kh[d], dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        float sc = dot * scale;
        float m_new = fmaxf(m, sc);
        float alpha = (m > -1e29f) ? expf(m - m_new) : 0.0f;
        float p     = expf(sc - m_new);
        l = l * alpha + p;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int d = lane + u * 32;
            if (d < hd) acc[u] = acc[u] * alpha + p * vh[d];
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float *oh = O + (ulong64)qi * (ulong64)D + (ulong64)h * (ulong64)hd;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int d = lane + u * 32;
        if (d < hd) oh[d] = acc[u] * inv_l;
    }
}

// mode: 0 = gelu_exact (in-place on A), 1 = gelu_tanh (in-place on A), 2 = SwiGLU (A = silu(B_gate) * A_up)
extern "C" __global__ void k_vis_act(float *A, const float *B_gate, int n_elem, int mode) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_elem) return;
    if (mode == 0) {
        float x = A[i];
        A[i] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    } else if (mode == 1) {
        float x = A[i];
        A[i] = 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * (x + 0.044715f * x * x * x)));
    } else {
        float g = B_gate[i];
        A[i] = (g / (1.0f + expf(-g))) * A[i];
    }
}

extern "C" __global__ void k_vis_res_add_ls(float *dst, const float *src, const float *ls,
                                            int n_elem, int D, int has_ls) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_elem) return;
    float v = src[i];
    if (has_ls) v *= ls[i % D];
    dst[i] += v;
}

// ============================================================================
// Qwen4 Interleaved 3D M-RoPE [11, 11, 10] Kernels (Multimodal Turns)
// ============================================================================
extern "C" __global__ void k_rope_mrope(float *v, const float *fr, rope_args a,
                                        const int *posp, int vs,
                                        const int *mrope_pos, int mrope_n, int mrope_delta) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y;
    if (j >= a.half_dim || h >= a.n_heads) return;
    int pos = *posp + (int)blockIdx.z;
    int rpos = (pos < mrope_n) ? mrope_pos[3 * pos + (j % 3)] : (pos + mrope_delta);
    float ang = (float)rpos * fr[j];
    float c = cosf(ang) * a.mscale, s = sinf(ang) * a.mscale;
    float *p = v + (ulong64)blockIdx.z * vs + h * a.head_dim;
    int i0 = a.neox ? j : 2 * j;
    int i1 = a.neox ? j + a.half_dim : i0 + 1;
    float x0 = p[i0], x1 = p[i1];
    p[i0] = x0 * c - x1 * s;
    p[i1] = x0 * s + x1 * c;
}

extern "C" __global__ void k_qsa_kgroup_mrope(const float *kraw, float *kgrp, const float *knorm,
                                              const float *fr, rope_args a, float eps,
                                              int g0, int R, int D, int kraw_cap,
                                              const int *mrope_pos, int mrope_n, int mrope_delta) {
    __shared__ float red[128];
    const int g = g0 + (int)blockIdx.x;
    const int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const int rbase = (int)(((ulong64)g * (ulong64)R) % (ulong64)kraw_cap);
    const float *r0 = kraw + (ulong64)rbase * (ulong64)D;
    float *kg = kgrp + (ulong64)g * (ulong64)D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += tpg) {
        float sum = r0[i];
        for (int r = 1; r < R; r++) sum += r0[(ulong64)r * (ulong64)D + i];
        float v = sum / (float)R;
        kg[i] = v;
        ss += v * v;
    }
    red[tid] = ss;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)D + eps);
    for (int i = tid; i < D; i += tpg) kg[i] = kg[i] * inv * knorm[i];
    __syncthreads();
    int pos = g * R;
    for (int j = tid; j < a.half_dim; j += tpg) {
        int rpos = (pos < mrope_n) ? mrope_pos[3 * pos + (j % 3)] : (pos + mrope_delta);
        float ang = (float)rpos * fr[j];
        float c = cosf(ang) * a.mscale, s = sinf(ang) * a.mscale;
        int i0 = a.neox ? j : 2 * j;
        int i1 = a.neox ? j + a.half_dim : i0 + 1;
        float x0 = kg[i0], x1 = kg[i1];
        kg[i0] = x0 * c - x1 * s;
        kg[i1] = x0 * s + x1 * c;
    }
}

extern "C" __global__ void k_qsa_prep_d1_mrope(const float *qsa_k, float *kraw, float *kgrp,
                                               const float *knorm, const float *fr, rope_args a,
                                               float eps, const int *pos_dev, int *cg_out,
                                               int R, int D, int kraw_cap,
                                               const int *mrope_pos, int mrope_n, int mrope_delta) {
    __shared__ float red[128];
    const int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const int pos = pos_dev[0];
    const int p0 = pos % kraw_cap;
    float *dst = kraw + (ulong64)p0 * (ulong64)D;
    for (int i = tid; i < D; i += tpg) dst[i] = qsa_k[i];
    const int g0 = pos / R, g1 = (pos + 1) / R;
    if (tid == 0) cg_out[0] = g1;
    if (g1 <= g0) return;
    __syncthreads();
    const int g = g0;
    const int rbase = (int)(((ulong64)g * (ulong64)R) % (ulong64)kraw_cap);
    const float *r0 = kraw + (ulong64)rbase * (ulong64)D;
    float *kg = kgrp + (ulong64)g * (ulong64)D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += tpg) {
        float sum = r0[i];
        for (int r = 1; r < R; r++) sum += r0[(ulong64)r * (ulong64)D + i];
        float v = sum / (float)R;
        kg[i] = v;
        ss += v * v;
    }
    red[tid] = ss;
    __syncthreads();
    for (int off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)D + eps);
    for (int i = tid; i < D; i += tpg) kg[i] = kg[i] * inv * knorm[i];
    __syncthreads();
    int rpos0 = g * R;
    for (int j = tid; j < a.half_dim; j += tpg) {
        int rpos = (rpos0 < mrope_n) ? mrope_pos[3 * rpos0 + (j % 3)] : (rpos0 + mrope_delta);
        float ang = (float)rpos * fr[j];
        float c = cosf(ang) * a.mscale, s = sinf(ang) * a.mscale;
        int i0 = a.neox ? j : 2 * j;
        int i1 = a.neox ? j + a.half_dim : i0 + 1;
        float x0 = kg[i0], x1 = kg[i1];
        kg[i0] = x0 * c - x1 * s;
        kg[i1] = x0 * s + x1 * c;
    }
}

// ============================================================================
// Exact Non-Mutating GPU Head Readout (Argmax + Bitonic Top-64)
// ============================================================================
// Mirrors fp_argmax_f32 (src/fpclass.h) and cand_key / top_sorted (src/sample.c)
// without modifying g->logits in place, preserving the raw row on device for
// lazy host fallback whenever a token filter or diagnostic asks for full logits.

__device__ __forceinline__ bool dev_head_is_suppressed(const int *sup, int n_sup, int id) {
    int lo = 0, hi = n_sup;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        int v = sup[mid];
        if (v == id) return true;
        if (v < id) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

__device__ __forceinline__ unsigned int dev_head_ord_key(unsigned int u) {
    unsigned int mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0u;           // NaN: ignored unless at index 0
    if (mag == 0u) return 0x80000000u;          // -0.0f == +0.0f
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ unsigned int dev_head_cand_key(float p) {
    unsigned int b = __float_as_uint(p);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu; // NaN sorts last
    if ((b & 0x7fffffffu) == 0u) b = 0u;                     // +-0.0f tie
    unsigned int asc = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ~asc;                                             // ascending key = descending logit
}

// Grid = (64, n_rows, 1), Block = 256
extern "C" __global__ void k_head_argmax_part_f32(
    const float *logits, int n_vocab, float scale,
    const int *suppress, int n_suppress,
    unsigned long long *part_out)
{
    __shared__ unsigned long long sm[256];
    const int tid = (int)threadIdx.x;
    const int cta = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int stride = (int)(gridDim.x * blockDim.x);
    const float *x = logits + (ulong64)row * (ulong64)n_vocab;
    const bool do_scale = (scale != 1.0f && scale != 0.0f);

    unsigned long long best = 0ULL;
    for (int i = cta * 256 + tid; i < n_vocab; i += stride) {
        float v;
        if (n_suppress > 0 && dev_head_is_suppressed(suppress, n_suppress, i)) {
            v = -1e30f;
        } else {
            v = x[i];
            if (do_scale) v *= scale;
        }
        unsigned int k = dev_head_ord_key(__float_as_uint(v));
        if (k != 0u) {
            unsigned long long cand = ((unsigned long long)k << 32) |
                                      (0x7fffffffULL - (unsigned long long)i);
            if (cand > best) best = cand;
        }
    }
    sm[tid] = best;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && sm[tid + off] > sm[tid]) sm[tid] = sm[tid + off];
        __syncthreads();
    }
    if (tid == 0) part_out[(ulong64)row * (ulong64)gridDim.x + (ulong64)cta] = sm[0];
}

// Grid = (n_rows, 1, 1), Block = 64
extern "C" __global__ void k_head_argmax_final_f32(
    const float *logits, int n_vocab,
    const int *suppress, int n_suppress,
    const unsigned long long *part_in, int n_parts,
    int *out_id)
{
    __shared__ unsigned long long sm[64];
    const int tid = (int)threadIdx.x;
    const int row = (int)blockIdx.x;
    unsigned long long best = 0ULL;
    for (int p = tid; p < n_parts; p += 64) {
        unsigned long long v = part_in[(ulong64)row * (ulong64)n_parts + (ulong64)p];
        if (v > best) best = v;
    }
    sm[tid] = best;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off && sm[tid + off] > sm[tid]) sm[tid] = sm[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        if (n_vocab <= 0) {
            out_id[row] = 0;
            return;
        }
        bool sup0 = (n_suppress > 0 && dev_head_is_suppressed(suppress, n_suppress, 0));
        if (!sup0) {
            unsigned int u0 = __float_as_uint(logits[(ulong64)row * (ulong64)n_vocab]);
            if ((u0 & 0x7fffffffu) > 0x7f800000u) {
                out_id[row] = 0; // fp_argmax_f32 contract: leading NaN returns index 0
                return;
            }
        }
        unsigned long long w = sm[0];
        out_id[row] = (w == 0ULL) ? 0 : (int)(0x7fffffffu - (unsigned int)(w & 0xffffffffULL));
    }
}

// Grid = (32, n_rows, 1), Block = 256
// Produces exact sorted Top-64 per CTA partition (0 drops even if all 64 global
// winners sit inside one CTA's slice).
extern "C" __global__ void k_head_topk64_part_f32(
    const float *logits, int n_vocab, float scale,
    const int *suppress, int n_suppress, const float *d_temp,
    unsigned long long *part_key, float *part_val)
{
    __shared__ unsigned long long sk[256];
    __shared__ float              sv[256];
    const int tid = (int)threadIdx.x;
    const int cta = (int)blockIdx.x;
    const int n_ctas = (int)gridDim.x;
    const int row = (int)blockIdx.y;
    const float *x = logits + (ulong64)row * (ulong64)n_vocab;
    const bool do_scale = (scale != 1.0f && scale != 0.0f);
    const float temp = (*d_temp > 0.0f) ? *d_temp : 1.0f;

    sk[tid] = 0xffffffffffffffffULL;
    sv[tid] = 0.0f;
    __syncthreads();

    const int per_cta = (n_vocab + n_ctas - 1) / n_ctas;
    const int lo = cta * per_cta;
    int hi = lo + per_cta;
    if (hi > n_vocab) hi = n_vocab;

    for (int base = lo; base < hi; base += 192) {
        unsigned long long ck = 0xffffffffffffffffULL;
        float cv = 0.0f;
        if (tid >= 64) {
            int i = base + (tid - 64);
            if (i < hi) {
                float v;
                if (n_suppress > 0 && dev_head_is_suppressed(suppress, n_suppress, i)) {
                    v = -1e30f;
                } else {
                    v = x[i];
                    if (do_scale) v *= scale;
                }
                cv = (temp == 1.0f) ? v : (v / temp);
                ck = ((unsigned long long)dev_head_cand_key(cv) << 32) | (unsigned int)i;
            }
        }
        unsigned long long thresh = sk[63];
        if (!__syncthreads_or(ck < thresh)) continue;
        if (tid >= 64) {
            sk[tid] = ck;
            sv[tid] = cv;
        }
        __syncthreads();
        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool asc = ((tid & k) == 0);
                    unsigned long long ka = sk[tid], kb = sk[ixj];
                    if (asc ? (ka > kb) : (ka < kb)) {
                        float va = sv[tid], vb = sv[ixj];
                        sk[tid] = kb; sv[tid] = vb;
                        sk[ixj] = ka; sv[ixj] = va;
                    }
                }
                __syncthreads();
            }
        }
    }

    if (tid < 64) {
        ulong64 dst = ((ulong64)row * (ulong64)n_ctas + (ulong64)cta) * 64ULL + (ulong64)tid;
        part_key[dst] = sk[tid];
        part_val[dst] = sv[tid];
    }
}

// Grid = (n_rows, 1, 1), Block = 256
// Merges n_parts * 64 partial candidates into exact sorted Top-64 (float p, int id) pairs.
extern "C" __global__ void k_head_topk64_final_f32(
    const unsigned long long *part_key, const float *part_val,
    int n_parts,
    float *out_pairs) // layout: [n_rows][64] of { float p; int id; } (8 bytes each)
{
    __shared__ unsigned long long sk[256];
    __shared__ float              sv[256];
    const int tid = (int)threadIdx.x;
    const int row = (int)blockIdx.x;
    const int total = n_parts * 64;
    const ulong64 row_off = (ulong64)row * (ulong64)total;

    sk[tid] = 0xffffffffffffffffULL;
    sv[tid] = 0.0f;
    __syncthreads();

    for (int base = 0; base < total; base += 192) {
        unsigned long long ck = 0xffffffffffffffffULL;
        float cv = 0.0f;
        if (tid >= 64) {
            int idx = base + (tid - 64);
            if (idx < total) {
                ck = part_key[row_off + (ulong64)idx];
                cv = part_val[row_off + (ulong64)idx];
            }
        }
        unsigned long long thresh = sk[63];
        if (!__syncthreads_or(ck < thresh)) continue;
        if (tid >= 64) {
            sk[tid] = ck;
            sv[tid] = cv;
        }
        __syncthreads();
        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool asc = ((tid & k) == 0);
                    unsigned long long ka = sk[tid], kb = sk[ixj];
                    if (asc ? (ka > kb) : (ka < kb)) {
                        float va = sv[tid], vb = sv[ixj];
                        sk[tid] = kb; sv[tid] = vb;
                        sk[ixj] = ka; sv[ixj] = va;
                    }
                }
                __syncthreads();
            }
        }
    }

    if (tid < 64) {
        ulong64 o = ((ulong64)row * 64ULL + (ulong64)tid) * 2ULL;
        unsigned long long w = sk[tid];
        out_pairs[o + 0] = sv[tid];
        out_pairs[o + 1] = __uint_as_float((w == 0xffffffffffffffffULL)
                                           ? 0xffffffffu
                                           : (unsigned int)(w & 0xffffffffULL));
    }
}

// ============================================================================
// Frontier Wave B: Fixed-Bucket Verify Graph Kernels, Zero-Sync MoE Team Twins,
// and QSA Per-Layer VRAM Hot-Slot Demand Paging
// ============================================================================

extern "C" __global__ void k_store_kv_vbucket(const float *k, const float *v,
                                              unsigned char *kc, unsigned char *vc,
                                              int kv_dim, ulong64 l_off,
                                              const int *posp, const int *vnp,
                                              int q8, int ring,
                                              ulong64 v_off, int vq8,
                                              float *tap, int tap_npos, int tap_stride,
                                              ulong64 tap_base) {
    if ((int)blockIdx.y >= *vnp) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int p = *posp + (int)blockIdx.y;
    ulong64 slot = kv_slot(p, ring);
    const float *ks = k + (ulong64)blockIdx.y * kv_dim;
    const float *vs = v + (ulong64)blockIdx.y * kv_dim;
    float *tk = tap && p < tap_npos ? tap + tap_base + (ulong64)p * 2 * tap_stride : NULL;
    if (i < kv_units(kv_dim, q8)) {
        kv_store_row(kc + l_off + slot * KV_ROW_BYTES(kv_dim, q8), ks, kv_dim, q8, i);
        if (tk) kv_tap_unit(tk, ks, q8, i);
    }
    if (i < kv_units(kv_dim, vq8)) {
        kv_store_row(vc + v_off + slot * KV_ROW_BYTES(kv_dim, vq8), vs, kv_dim, vq8, i);
        if (tk) kv_tap_unit(tk + tap_stride, vs, vq8, i);
    }
}

// Grid: (n_layers, 2, w_cap), Block: 256. Gathers active [pos, pos + *vnp) KV rows in 1 launch.
extern "C" __global__ void k_kv_gather_rows_vbucket(const unsigned char *kc, const unsigned char *vc,
                                                    const kvg_entry *tab, const int *posp,
                                                    const int *vnp, ulong64 row_stride,
                                                    unsigned char *out) {
    const int r = (int)blockIdx.z;
    if (r >= *vnp) return;
    const kvg_entry e = tab[blockIdx.x];
    const bool v = blockIdx.y == 1;
    const unsigned n = v ? e.vrow : e.krow;
    const ulong64 slot = kv_slot(*posp + r, e.ring);
    const unsigned char *src = (v ? vc + e.voff : kc + e.koff) + slot * n;
    unsigned char *dst = out + (ulong64)r * row_stride + e.stage + (v ? e.krow : 0u);
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// Grid: (n_layers, 2, 1), Block: 256. Compacts selected tree KV row src_pos -> dst_pos across all owner layers.
extern "C" __global__ void k_kv_compact_tree(unsigned char *kc, unsigned char *vc,
                                             const kvg_entry *tab, int src_pos, int dst_pos) {
    const kvg_entry e = tab[blockIdx.x];
    const bool v = blockIdx.y == 1;
    const unsigned n = v ? e.vrow : e.krow;
    if (n == 0u) return;
    const ulong64 s_slot = kv_slot(src_pos, e.ring);
    const ulong64 d_slot = kv_slot(dst_pos, e.ring);
    if (s_slot == d_slot) return;
    unsigned char *base = v ? (vc + e.voff) : (kc + e.koff);
    const unsigned char *src = base + s_slot * n;
    unsigned char *dst = base + d_slot * n;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// Deterministic zero-sync MoE tile compaction for BN = 8 Tensor Core team GEMM
// (grid = (1, 1, 1), block = 512, ne <= 512, tn * used <= 4096, vnp-aware).
extern "C" __global__ void __launch_bounds__(512)
k_moe_build_tiles_8(const int *sel, const int *vnp, int tn_max, int used, int ne,
                    int *tiles, int *knd, int *d_idx, int *d_col) {
    __shared__ unsigned short s_sel[4096];
    __shared__ int s_ws1[16], s_ws2[16];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int tn = vnp ? *vnp : tn_max;
    if (tn < 0) tn = 0;
    if (tn > tn_max) tn = tn_max;
    const int total = tn * used;
    for (int i = tid; i < total; i += 512)
        s_sel[i] = (unsigned short)sel[i];
    __syncthreads();

    int my_cnt = 0;
    if (tid < ne) {
        const unsigned short me = (unsigned short)tid;
        for (int i = 0; i < total; i++)
            if (s_sel[i] == me) my_cnt++;
    }
    const int my_nt = (my_cnt + 7) >> 3;

    int ic = my_cnt, it = my_nt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int nc = __shfl_up_sync(0xffffffffu, ic, d);
        int nt = __shfl_up_sync(0xffffffffu, it, d);
        if (lane >= d) { ic += nc; it += nt; }
    }
    if (lane == 31) { s_ws1[warp] = ic; s_ws2[warp] = it; }
    __syncthreads();
    if (warp == 0) {
        int w1 = (lane < 16) ? s_ws1[lane] : 0;
        int w2 = (lane < 16) ? s_ws2[lane] : 0;
        int iw1 = w1, iw2 = w2;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            int n1 = __shfl_up_sync(0xffffffffu, iw1, d);
            int n2 = __shfl_up_sync(0xffffffffu, iw2, d);
            if (lane >= d) { iw1 += n1; iw2 += n2; }
        }
        if (lane < 16) { s_ws1[lane] = iw1 - w1; s_ws2[lane] = iw2 - w2; }
        if (lane == 15) knd[0] = iw2;
    }
    __syncthreads();

    if (tid < ne && my_cnt > 0) {
        const int my_off  = (ic - my_cnt) + s_ws1[warp];
        const int my_toff = (it - my_nt)  + s_ws2[warp];
        for (int k = 0; k < my_nt; k++) {
            int c0  = my_off + k * 8;
            int rem = my_cnt - k * 8;
            int ti  = my_toff + k;
            tiles[3 * ti + 0] = c0;
            tiles[3 * ti + 1] = rem < 8 ? rem : 8;
            tiles[3 * ti + 2] = tid;
        }
        int pos = my_off;
        const unsigned short me = (unsigned short)tid;
        for (int i = 0; i < total; i++) {
            if (s_sel[i] == me) {
                d_idx[pos] = i / used;
                d_col[i]   = pos;
                pos++;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
k_moe_sum_cols_vbucket(float *xb, const float *dout, const int *d_col, const float *selw,
                       const int *vnp, int n_embd, int used, int xdim) {
    const int t = (int)blockIdx.y;
    if (vnp && t >= *vnp) return;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_embd) return;
    const int base = t * used;
    float sum = 0.0f;
    for (int s = 0; s < used; s++) {
        int c = d_col[base + s];
        sum += selw[base + s] * dout[(ulong64)c * (ulong64)n_embd + i];
    }
    xb[(ulong64)t * (ulong64)xdim + i] = sum;
}

// Deterministic zero-sync 1..4-pair MoE team compaction for 0-ULP exact verify twins
// (grid = (1, 1, 1), block = 512, ne <= 512, tn_max * used <= 512, vnp-aware).
// Emits team_meta[2*ti + 0..1] = {expert, cnt (1..4)} and team_p[4*ti + 0..3] = {p0,p1,p2,p3}.
extern "C" __global__ void __launch_bounds__(512)
k_moe_build_teams_4(const int *sel, const int *vnp, int tn_max, int used, int ne,
                    int *team_meta, int *team_p, int *out_n_teams) {
    __shared__ unsigned short s_sel[512];
    __shared__ int s_ws[16];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int tn = vnp ? *vnp : tn_max;
    if (tn < 0) tn = 0;
    if (tn > tn_max) tn = tn_max;
    const int total = tn * used;
    for (int i = tid; i < total; i += 512)
        s_sel[i] = (unsigned short)sel[i];
    __syncthreads();

    int my_cnt = 0;
    if (tid < ne) {
        const unsigned short me = (unsigned short)tid;
        for (int i = 0; i < total; i++)
            if (s_sel[i] == me) my_cnt++;
    }
    const int my_nt = (my_cnt + 3) >> 2;

    int it = my_nt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int nt = __shfl_up_sync(0xffffffffu, it, d);
        if (lane >= d) it += nt;
    }
    if (lane == 31) s_ws[warp] = it;
    __syncthreads();
    if (warp == 0) {
        int w2 = (lane < 16) ? s_ws[lane] : 0;
        int iw2 = w2;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            int n2 = __shfl_up_sync(0xffffffffu, iw2, d);
            if (lane >= d) iw2 += n2;
        }
        if (lane < 16) s_ws[lane] = iw2 - w2;
        if (lane == 15) out_n_teams[0] = iw2;
    }
    __syncthreads();

    if (tid < ne && my_cnt > 0) {
        int ti = (it - my_nt) + s_ws[warp];
        int buf[4] = { -1, -1, -1, -1 };
        int c = 0;
        const unsigned short me = (unsigned short)tid;
        for (int i = 0; i < total; i++) {
            if (s_sel[i] == me) {
                buf[c++] = i;
                if (c == 4) {
                    team_meta[2 * ti + 0] = tid;
                    team_meta[2 * ti + 1] = 4;
                    team_p[4 * ti + 0] = buf[0];
                    team_p[4 * ti + 1] = buf[1];
                    team_p[4 * ti + 2] = buf[2];
                    team_p[4 * ti + 3] = buf[3];
                    ti++;
                    c = 0;
                    buf[0] = buf[1] = buf[2] = buf[3] = -1;
                }
            }
        }
        if (c > 0) {
            team_meta[2 * ti + 0] = tid;
            team_meta[2 * ti + 1] = c;
            team_p[4 * ti + 0] = buf[0];
            team_p[4 * ti + 1] = buf[1];
            team_p[4 * ti + 2] = buf[2];
            team_p[4 * ti + 3] = buf[3];
        }
    }
}

extern "C" __global__ void k_moe_actmul_vbucket(float *gbuf, const float *ubuf,
                                                int nff, int gss, int uss, int act,
                                                const float *selw, const float *dscale,
                                                const int *sel, const float *gb,
                                                const float *ub, const int *vnp, int used) {
    const int p = (int)blockIdx.y;
    if (vnp && p >= (*vnp) * used) return;
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nff) return;
    float *gp = gbuf + (ulong64)p * (ulong64)gss;
    const float *up = ubuf + (ulong64)p * (ulong64)uss;
    float xg = gp[i], xu = up[i], v;
    if (gb) xg += gb[(ulong64)sel[p] * nff + i];
    if (ub) xu += ub[(ulong64)sel[p] * nff + i];
    if (act == 2) {
        v = swiglu_oai(xg, xu);
    } else if (act == 1) {
        float t = tanhf(0.7978845608f * (xg + 0.044715f * xg * xg * xg));
        v = 0.5f * xg * (1.0f + t) * xu;
    } else {
        v = (xg / (1.0f + expf(-xg))) * xu;
    }
    float w = selw[p] * dscale[sel[p]];
    gp[i] = v * w;
}

extern "C" __global__ void k_moe_sum_tile_vbucket(float *out, const float *eout, int n,
                                                  int nslots, int es, const float *db,
                                                  const int *sel, const float *selw,
                                                  int os, const int *vnp) {
    const int t = (int)blockIdx.y;
    if (vnp && t >= *vnp) return;
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    moe_sum_body(out + (ulong64)t * os, eout + (ulong64)t * (ulong64)nslots * es, n, nslots, es, db,
                 sel + (ulong64)t * nslots, selw + (ulong64)t * nslots, i);
}

#define MOE_TEAM4_PARAMS \
    const uchar *wb, const float *x, float *y, moe_args a, \
    const int *team_meta, const int *team_p, const int *n_teams, int x_div

#define MOE_TEAM4_HEAD(ROWS_PER_CTA)                                           \
    const int ti = (int)blockIdx.y;                                            \
    if (ti >= n_teams[0]) return;                                              \
    const unsigned row = blockIdx.x * (ROWS_PER_CTA) + (threadIdx.x >> 5);     \
    const unsigned lane = threadIdx.x & 31u;                                   \
    if (row >= (unsigned)a.n_out) return;                                      \
    const int ex = team_meta[2 * ti + 0], cnt = team_meta[2 * ti + 1];         \
    const int pv[4] = { team_p[4 * ti + 0], team_p[4 * ti + 1],                \
                        team_p[4 * ti + 2], team_p[4 * ti + 3] };              \
    const float *xc[4] = {                                                     \
        x + (ulong64)(pv[0] / x_div) * (ulong64)a.xs,                          \
        x + (ulong64)((cnt > 1 ? pv[1] : pv[0]) / x_div) * (ulong64)a.xs,      \
        x + (ulong64)((cnt > 2 ? pv[2] : pv[0]) / x_div) * (ulong64)a.xs,      \
        x + (ulong64)((cnt > 3 ? pv[3] : pv[0]) / x_div) * (ulong64)a.xs       \
    };                                                                         \
    const uchar *wbase = wb + a.w_off + (ulong64)ex * a.estride;               \
    float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

#define MOE_TEAM4_TAIL                                                         \
    for (int c = 0; c < cnt; c++) {                                            \
        float v = warp_sum(s[c]);                                              \
        if (lane == 0) y[(ulong64)pv[c] * (ulong64)a.ys + row] = v;            \
    }

extern "C" __global__ void __launch_bounds__(128) k_moe_mv_team4_q8_0(MOE_TEAM4_PARAMS) {
    MOE_TEAM4_HEAD(4)
    const int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)row * nb * 34;
    const int bsub = (int)(lane >> 3), boff = ((int)lane & 7) * 4, b4 = nb & ~3;
    for (int b0 = 0; b0 < b4; b0 += 4) {
        const uchar *blk = rw + (ulong64)(b0 + bsub) * 34;
        float d = f16f(blk);
        const uchar *qp = blk + 2 + boff;
        ushort16 u0 = *(const ushort16 *)qp, u1 = *(const ushort16 *)(qp + 2);
        float q0 = (float)(int)(signed char)(u0 & 0xFF), q1 = (float)(int)(signed char)(u0 >> 8);
        float q2 = (float)(int)(signed char)(u1 & 0xFF), q3 = (float)(int)(signed char)(u1 >> 8);
        const ulong64 xoff = (ulong64)(b0 + bsub) * 32 + boff;
        for (int c = 0; c < cnt; c++) {
            const float4 xv = *(const float4 *)(xc[c] + xoff);
            s[c] += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
        }
    }
    for (int b = b4; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 34;
        float d = f16f(blk);
        float q = (float)((const signed char *)(blk + 2))[lane];
        for (int c = 0; c < cnt; c++)
            s[c] += d * (q * xc[c][(ulong64)b * 32 + lane]);
    }
    MOE_TEAM4_TAIL
}

extern "C" __global__ void __launch_bounds__(256) k_moe_mv_team4_q4_0(MOE_TEAM4_PARAMS) {
    MOE_TEAM4_HEAD(8)
    const int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)row * nb * 18;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int b = b0 + (int)lane;
        if (b < nb) {
            const uchar *blk = rw + (ulong64)b * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            for (int c = 0; c < cnt; c++) {
                const float *xp = xc[c] + (ulong64)b * 32;
                float t = 0.0f;
                for (int j = 0; j < 16; j++)
                    t += ((int)(q[j] & 0xF) - 8) * xp[j] + ((int)(q[j] >> 4) - 8) * xp[j + 16];
                s[c] += d * t;
            }
        }
    }
    MOE_TEAM4_TAIL
}

extern "C" __global__ void __launch_bounds__(256) k_moe_mv_team4_mxfp4(MOE_TEAM4_PARAMS) {
    __shared__ float kv[16];
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];
    __syncthreads();
    MOE_TEAM4_HEAD(8)
    const int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)row * nb * 17;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int b = b0 + (int)lane;
        if (b < nb) {
            const uchar *blk = rw + (ulong64)b * 17;
            float d = ldexpf(1.0f, (int)blk[0] - 127);
            const uchar *q = blk + 1;
            for (int c = 0; c < cnt; c++) {
                const float *xp = xc[c] + (ulong64)b * 32;
                float t = 0.0f;
                for (int j = 0; j < 16; j++) {
                    t += kv[q[j] & 0xF] * xp[j];
                    t += kv[q[j] >> 4]  * xp[j + 16];
                }
                s[c] += d * t;
            }
        }
    }
    MOE_TEAM4_TAIL
}

extern "C" __global__ void __launch_bounds__(256) k_moe_mv_team4_nvfp4(MOE_TEAM4_PARAMS, float scale) {
    __shared__ float kv[16];
    if (threadIdx.x < 16) kv[threadIdx.x] = kv_mxfp4[threadIdx.x];
    __syncthreads();
    MOE_TEAM4_HEAD(8)
    const int nb = a.n_in / 64;
    const uchar *rw = wbase + (ulong64)row * nb * 36;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int b = b0 + (int)lane;
        if (b < nb) {
            const uchar *blk = rw + (ulong64)b * 36;
            for (int sub = 0; sub < 4; sub++) {
                float d = ue4m3f(blk[sub]);
                const uchar *q = blk + 4 + sub * 8;
                for (int c = 0; c < cnt; c++) {
                    const float *xp = xc[c] + (ulong64)b * 64 + sub * 16;
                    float t = 0.0f;
                    for (int j = 0; j < 8; j++) {
                        t += kv[q[j] & 0xF] * xp[j];
                        t += kv[q[j] >> 4]  * xp[j + 8];
                    }
                    s[c] += d * t;
                }
            }
        }
    }
    for (int c = 0; c < cnt; c++) {
        float v = warp_sum(s[c]) * scale;
        if (lane == 0) y[(ulong64)pv[c] * (ulong64)a.ys + row] = v;
    }
}

extern "C" __global__ void __launch_bounds__(256) k_moe_mv_team4_iq4_nl(MOE_TEAM4_PARAMS) {
    MOE_TEAM4_HEAD(8)
    const int nb = a.n_in / 32;
    const uchar *rw = wbase + (ulong64)row * nb * 18;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int b = b0 + (int)lane;
        if (b < nb) {
            const uchar *blk = rw + (ulong64)b * 18;
            float d = f16f(blk);
            const uchar *q = blk + 2;
            for (int c = 0; c < cnt; c++) {
                const float *xp = xc[c] + (ulong64)b * 32;
                float t = 0.0f;
                for (int j = 0; j < 16; j++) {
                    t += (float)kv_iq4[q[j] & 0xF] * xp[j];
                    t += (float)kv_iq4[q[j] >> 4]  * xp[j + 16];
                }
                s[c] += d * t;
            }
        }
    }
    MOE_TEAM4_TAIL
}

extern "C" __global__ void __launch_bounds__(256) k_moe_mv_team4_iq4_xs(MOE_TEAM4_PARAMS) {
    MOE_TEAM4_HEAD(8)
    const int nb = a.n_in / 256;
    const uchar *rw = wbase + (ulong64)row * nb * 136;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        int b = b0 + (int)lane;
        if (b < nb) {
            const uchar *blk = rw + (ulong64)b * 136;
            float d = f16f(blk);
            unsigned sh = (unsigned)blk[2] | ((unsigned)blk[3] << 8);
            const uchar *sl = blk + 4;
            const uchar *q0 = blk + 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                float dl = d * (ls - 32);
                const uchar *q = q0 + ib * 16;
                for (int c = 0; c < cnt; c++) {
                    const float *xp = xc[c] + (ulong64)b * 256 + ib * 32;
                    float t = 0.0f;
                    for (int j = 0; j < 16; j++) {
                        t += (float)kv_iq4[q[j] & 0xF] * xp[j];
                        t += (float)kv_iq4[q[j] >> 4]  * xp[j + 16];
                    }
                    s[c] += dl * t;
                }
            }
        }
    }
    MOE_TEAM4_TAIL
}

extern "C" __global__ void __launch_bounds__(128) k_moe_mv_team4_q4_K(MOE_TEAM4_PARAMS) {
    MOE_TEAM4_HEAD(4)
    const int nb = a.n_in / 256;
    const uchar *rw = wbase + (ulong64)row * nb * 144;
    const int g = (int)(lane >> 2), ji = (int)(lane >> 3);
    const int sh = ((((int)lane >> 2) & 1) == 0) ? 0 : 4, bbase = ((int)lane & 3) * 8;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 144;
        float dd = f16f(blk), dmin = f16f(blk + 2);
        uchar sg, mg;
        get_scale_min_k4(g, blk + 4, &sg, &mg);
        float dg = dd * (float)sg, mmg = dmin * (float)mg;
        uint2 qv = *(const uint2 *)(blk + 16 + ji * 32 + bbase);
        uint v0 = (qv.x >> sh) & 0x0F0F0F0Fu, v1 = (qv.y >> sh) & 0x0F0F0F0Fu;
        const ulong64 xoff = (ulong64)b * 256 + (int)lane * 8;
        for (int c = 0; c < cnt; c++) {
            float4 x0 = *(const float4 *)(xc[c] + xoff), x1 = *(const float4 *)(xc[c] + xoff + 4);
            float t = (float)(v0 & 0xFF)         * x0.x
                    + (float)((v0 >>  8) & 0xFF) * x0.y
                    + (float)((v0 >> 16) & 0xFF) * x0.z
                    + (float)((v0 >> 24)       ) * x0.w
                    + (float)(v1 & 0xFF)         * x1.x
                    + (float)((v1 >>  8) & 0xFF) * x1.y
                    + (float)((v1 >> 16) & 0xFF) * x1.z
                    + (float)((v1 >> 24)       ) * x1.w;
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            s[c] += dg * t - mmg * sx;
        }
    }
    MOE_TEAM4_TAIL
}

extern "C" __global__ void __launch_bounds__(128) k_moe_mv_team4_q5_K(MOE_TEAM4_PARAMS) {
    MOE_TEAM4_HEAD(4)
    const int nb = a.n_in / 256;
    const uchar *rw = wbase + (ulong64)row * nb * 176;
    const int g = (int)(lane >> 2), ji = (int)(lane >> 3);
    const int sh = ((((int)lane >> 2) & 1) == 0) ? 0 : 4, bbase = ((int)lane & 3) * 8;
    const int hshift = g;
    for (int b = 0; b < nb; b++) {
        const uchar *blk = rw + (ulong64)b * 176;
        uint2 h01 = *(const uint2 *)blk, h23 = *(const uint2 *)(blk + 8);
        unsigned short hd = (unsigned short)(h01.x & 0xFFFFu), hm = (unsigned short)(h01.x >> 16);
        float dd = __half2float(*(const __half *)&hd), dmin = __half2float(*(const __half *)&hm);
        int i4 = 8 * (g & 3);
        uint sg = (g < 4) ? ((h01.y >> i4) & 63u)
                          : (((h23.y >> i4) & 0xFu) | ((((h01.y >> i4) >> 6) & 3u) << 4));
        uint mg = (g < 4) ? ((h23.x >> i4) & 63u)
                          : ((((h23.y >> i4) >> 4) & 0xFu) | ((((h23.x >> i4) >> 6) & 3u) << 4));
        float dg = dd * (float)sg, mmg = dmin * (float)mg;
        uint2 qv = *(const uint2 *)(blk + 48 + ji * 32 + bbase);
        uint2 hv = *(const uint2 *)(blk + 16 + bbase);
        uint v0 = ((qv.x >> sh) & 0x0F0F0F0Fu) + (((hv.x >> hshift) & 0x01010101u) << 4);
        uint v1 = ((qv.y >> sh) & 0x0F0F0F0Fu) + (((hv.y >> hshift) & 0x01010101u) << 4);
        const ulong64 xoff = (ulong64)b * 256 + (int)lane * 8;
        for (int c = 0; c < cnt; c++) {
            float4 x0 = *(const float4 *)(xc[c] + xoff), x1 = *(const float4 *)(xc[c] + xoff + 4);
            float t = (float)(v0 & 0xFF)         * x0.x
                    + (float)((v0 >>  8) & 0xFF) * x0.y
                    + (float)((v0 >> 16) & 0xFF) * x0.z
                    + (float)((v0 >> 24)       ) * x0.w
                    + (float)(v1 & 0xFF)         * x1.x
                    + (float)((v1 >>  8) & 0xFF) * x1.y
                    + (float)((v1 >> 16) & 0xFF) * x1.z
                    + (float)((v1 >> 24)       ) * x1.w;
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            s[c] += dg * t - mmg * sx;
        }
    }
    MOE_TEAM4_TAIL
}

extern "C" __global__ void __launch_bounds__(128) k_moe_mv_team4_q6_K(MOE_TEAM4_PARAMS) {
    MOE_TEAM4_HEAD(4)
    const int nb = a.n_in / 256;
    const uchar *rw = wbase + (ulong64)row * nb * 210;
    const int is = (int)(lane >> 4), b2 = nb & ~1;
    float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
    for (int b = 0; b < b2; b += 2) {
        for (int c = 0; c < cnt; c++) {
            s0[c] += q6k_block_dot(rw + (ulong64)b * 210,       xc[c] + (ulong64)b * 256, (int)lane, is);
            s1[c] += q6k_block_dot(rw + (ulong64)(b + 1) * 210, xc[c] + (ulong64)(b + 1) * 256, (int)lane, is);
        }
    }
    if (b2 < nb) {
        for (int c = 0; c < cnt; c++)
            s0[c] += q6k_block_dot(rw + (ulong64)b2 * 210, xc[c] + (ulong64)b2 * 256, (int)lane, is);
    }
    for (int c = 0; c < cnt; c++) s[c] = s0[c] + s1[c];
    MOE_TEAM4_TAIL
}

extern "C" __global__ void __launch_bounds__(128) k_moe_mv_team4_iq3_xxs(MOE_TEAM4_PARAMS) {
    __shared__ unsigned s_grid[256];
    for (unsigned gi = threadIdx.x; gi < 256u; gi += 128u) s_grid[gi] = kiq3xxs_grid[gi];
    __syncthreads();
    const int ti = (int)blockIdx.y;
    if (ti >= n_teams[0]) return;
    const unsigned row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    const unsigned lane = threadIdx.x & 31u;
    if (row0 >= (unsigned)a.n_out) return;
    const int ex = team_meta[2 * ti + 0], cnt = team_meta[2 * ti + 1];
    const int pv[4] = { team_p[4 * ti + 0], team_p[4 * ti + 1], team_p[4 * ti + 2], team_p[4 * ti + 3] };
    const float *xc[4] = {
        x + (ulong64)(pv[0] / x_div) * (ulong64)a.xs,
        x + (ulong64)((cnt > 1 ? pv[1] : pv[0]) / x_div) * (ulong64)a.xs,
        x + (ulong64)((cnt > 2 ? pv[2] : pv[0]) / x_div) * (ulong64)a.xs,
        x + (ulong64)((cnt > 3 ? pv[3] : pv[0]) / x_div) * (ulong64)a.xs
    };
    const uchar *wbase = wb + a.w_off + (ulong64)ex * a.estride;
    const int nb = a.n_in / 256;
    float acc[2][4] = { {0,0,0,0}, {0,0,0,0} };
    for (int b = 0; b < nb; b++) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            if (row0 + (unsigned)r < (unsigned)a.n_out) {
                const uchar *blk = wbase + ((ulong64)(row0 + (unsigned)r) * (ulong64)nb + (ulong64)b) * 98u;
                for (int c = 0; c < cnt; c++)
                    ink2_iq3xxs_lane_1(blk, xc[c] + (ulong64)b * 256, (int)lane, s_grid, &acc[r][c]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        unsigned row = row0 + (unsigned)r;
        if (row < (unsigned)a.n_out) {
            for (int c = 0; c < cnt; c++) {
                float v = warp_sum(acc[r][c]);
                if (lane == 0) y[(ulong64)pv[c] * (ulong64)a.ys + row] = v;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) k_moe_mv_team4_iq3_s(MOE_TEAM4_PARAMS) {
    __shared__ unsigned s_grid[512];
    for (unsigned gi = threadIdx.x; gi < 512u; gi += 128u) s_grid[gi] = kiq3s_grid[gi];
    __syncthreads();
    const int ti = (int)blockIdx.y;
    if (ti >= n_teams[0]) return;
    const unsigned row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    const unsigned lane = threadIdx.x & 31u;
    if (row0 >= (unsigned)a.n_out) return;
    const int ex = team_meta[2 * ti + 0], cnt = team_meta[2 * ti + 1];
    const int pv[4] = { team_p[4 * ti + 0], team_p[4 * ti + 1], team_p[4 * ti + 2], team_p[4 * ti + 3] };
    const float *xc[4] = {
        x + (ulong64)(pv[0] / x_div) * (ulong64)a.xs,
        x + (ulong64)((cnt > 1 ? pv[1] : pv[0]) / x_div) * (ulong64)a.xs,
        x + (ulong64)((cnt > 2 ? pv[2] : pv[0]) / x_div) * (ulong64)a.xs,
        x + (ulong64)((cnt > 3 ? pv[3] : pv[0]) / x_div) * (ulong64)a.xs
    };
    const uchar *wbase = wb + a.w_off + (ulong64)ex * a.estride;
    const int nb = a.n_in / 256;
    const int ib = (int)(lane >> 2), l = (int)(lane & 3u), pair = ib >> 1, h = ib & 1;
    float acc[2][4] = { {0,0,0,0}, {0,0,0,0} };
    for (int b = 0; b < nb; b++) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            if (row0 + (unsigned)r < (unsigned)a.n_out) {
                const uchar *blk = wbase + ((ulong64)(row0 + (unsigned)r) * (ulong64)nb + (ulong64)b) * 110u;
                const float d = f16f(blk);
                const uchar *qs = blk + 2 + ib * 8, *qh = blk + 66, *sg = blk + 74 + ib * 4, *sc = blk + 106;
                const float db = d * (float)(1 + 2 * (h ? (sc[pair] >> 4) : (sc[pair] & 0xF)));
                const unsigned hb = qh[ib];
                const unsigned g1 = s_grid[qs[2 * l + 0] | ((hb << (8 - 2 * l)) & 256u)];
                const unsigned g2 = s_grid[qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256u)];
                const unsigned signs = sg[l];
                float w0 = iq_w4(g1, 0, signs), w1 = iq_w4(g1, 1, signs), w2 = iq_w4(g1, 2, signs), w3 = iq_w4(g1, 3, signs);
                float w4 = iq_w4(g2, 0, signs >> 4), w5 = iq_w4(g2, 1, signs >> 4), w6 = iq_w4(g2, 2, signs >> 4), w7 = iq_w4(g2, 3, signs >> 4);
                for (int c = 0; c < cnt; c++) {
                    const float *xp = xc[c] + (ulong64)b * 256 + ib * 32 + l * 8;
                    float t = 0.0f;
                    t += w0 * xp[0]; t += w4 * xp[4];
                    t += w1 * xp[1]; t += w5 * xp[5];
                    t += w2 * xp[2]; t += w6 * xp[6];
                    t += w3 * xp[3]; t += w7 * xp[7];
                    acc[r][c] += db * t;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        unsigned row = row0 + (unsigned)r;
        if (row < (unsigned)a.n_out) {
            for (int c = 0; c < cnt; c++) {
                float v = warp_sum(acc[r][c]);
                if (lane == 0) y[(ulong64)pv[c] * (ulong64)a.ys + row] = v;
            }
        }
    }
}

// Fused 0-ULP gate + up + actmul 1..4-token team twins for IQ3_XXS and IQ3_S.
extern "C" __global__ void __launch_bounds__(128)
k_moe_gu_act_team4_iq3_xxs(const uchar *wb_g, const uchar *wb_u, const float *x, float *y,
                           moe_gu_args a, const int *team_meta, const int *team_p,
                           const int *n_teams, const int *sel, const float *selw,
                           const float *dscale, int used) {
    __shared__ unsigned s_grid[256];
    for (unsigned gi = threadIdx.x; gi < 256u; gi += 128u) s_grid[gi] = kiq3xxs_grid[gi];
    __syncthreads();
    const int ti = (int)blockIdx.y;
    if (ti >= n_teams[0]) return;
    const unsigned row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const unsigned lane = threadIdx.x & 31u;
    if (row >= (unsigned)a.n_out) return;
    const int ex = team_meta[2 * ti + 0], cnt = team_meta[2 * ti + 1];
    const int pv[4] = { team_p[4 * ti + 0], team_p[4 * ti + 1], team_p[4 * ti + 2], team_p[4 * ti + 3] };
    const float *xc[4] = {
        x + (ulong64)(pv[0] / used) * (ulong64)a.xs,
        x + (ulong64)((cnt > 1 ? pv[1] : pv[0]) / used) * (ulong64)a.xs,
        x + (ulong64)((cnt > 2 ? pv[2] : pv[0]) / used) * (ulong64)a.xs,
        x + (ulong64)((cnt > 3 ? pv[3] : pv[0]) / used) * (ulong64)a.xs
    };
    const uchar *gbase = wb_g + a.g_off + (ulong64)ex * a.g_estride;
    const uchar *ubase = wb_u + a.u_off + (ulong64)ex * a.u_estride;
    const int nb = a.n_in / 256;
    float acc_g[4] = {0,0,0,0}, acc_u[4] = {0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const ulong64 boff = ((ulong64)row * (ulong64)nb + (ulong64)b) * 98u;
        const uchar *gblk = gbase + boff, *ublk = ubase + boff;
        for (int c = 0; c < cnt; c++) {
            const float *xblk = xc[c] + (ulong64)b * 256;
            ink2_iq3xxs_lane_1(gblk, xblk, (int)lane, s_grid, &acc_g[c]);
            ink2_iq3xxs_lane_1(ublk, xblk, (int)lane, s_grid, &acc_u[c]);
        }
    }
    for (int c = 0; c < cnt; c++) {
        float xg = warp_sum(acc_g[c]);
        float xu = warp_sum(acc_u[c]);
        if (lane == 0) {
            int p = pv[c];
            float w = selw[p] * dscale[sel[p]];
            y[(ulong64)p * (ulong64)a.ys + row] = moe_act_eval_f32(xg, xu, a.act) * w;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
k_moe_gu_act_team4_iq3_s(const uchar *wb_g, const uchar *wb_u, const float *x, float *y,
                         moe_gu_args a, const int *team_meta, const int *team_p,
                         const int *n_teams, const int *sel, const float *selw,
                         const float *dscale, int used) {
    __shared__ unsigned s_grid[512];
    for (unsigned gi = threadIdx.x; gi < 512u; gi += 128u) s_grid[gi] = kiq3s_grid[gi];
    __syncthreads();
    const int ti = (int)blockIdx.y;
    if (ti >= n_teams[0]) return;
    const unsigned row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const unsigned lane = threadIdx.x & 31u;
    if (row >= (unsigned)a.n_out) return;
    const int ex = team_meta[2 * ti + 0], cnt = team_meta[2 * ti + 1];
    const int pv[4] = { team_p[4 * ti + 0], team_p[4 * ti + 1], team_p[4 * ti + 2], team_p[4 * ti + 3] };
    const float *xc[4] = {
        x + (ulong64)(pv[0] / used) * (ulong64)a.xs,
        x + (ulong64)((cnt > 1 ? pv[1] : pv[0]) / used) * (ulong64)a.xs,
        x + (ulong64)((cnt > 2 ? pv[2] : pv[0]) / used) * (ulong64)a.xs,
        x + (ulong64)((cnt > 3 ? pv[3] : pv[0]) / used) * (ulong64)a.xs
    };
    const uchar *gbase = wb_g + a.g_off + (ulong64)ex * a.g_estride;
    const uchar *ubase = wb_u + a.u_off + (ulong64)ex * a.u_estride;
    const int nb = a.n_in / 256;
    const int ib = (int)(lane >> 2), l = (int)(lane & 3u), pair = ib >> 1, h = ib & 1;
    float acc_g[4] = {0,0,0,0}, acc_u[4] = {0,0,0,0};
    for (int b = 0; b < nb; b++) {
        const ulong64 boff = ((ulong64)row * (ulong64)nb + (ulong64)b) * 110u;
        const uchar *gblk = gbase + boff, *ublk = ubase + boff;
        const float dg = f16f(gblk), du = f16f(ublk);
        const uchar *gqs = gblk + 2 + ib * 8, *gqh = gblk + 66, *gsg = gblk + 74 + ib * 4, *gsc = gblk + 106;
        const uchar *uqs = ublk + 2 + ib * 8, *uqh = ublk + 66, *usg = ublk + 74 + ib * 4, *usc = ublk + 106;
        const float gdb = dg * (float)(1 + 2 * (h ? (gsc[pair] >> 4) : (gsc[pair] & 0xF)));
        const float udb = du * (float)(1 + 2 * (h ? (usc[pair] >> 4) : (usc[pair] & 0xF)));
        const unsigned ghb = gqh[ib], uhb = uqh[ib];
        const unsigned gg1 = s_grid[gqs[2 * l + 0] | ((ghb << (8 - 2 * l)) & 256u)];
        const unsigned gg2 = s_grid[gqs[2 * l + 1] | ((ghb << (7 - 2 * l)) & 256u)];
        const unsigned ug1 = s_grid[uqs[2 * l + 0] | ((uhb << (8 - 2 * l)) & 256u)];
        const unsigned ug2 = s_grid[uqs[2 * l + 1] | ((uhb << (7 - 2 * l)) & 256u)];
        const unsigned gsigns = gsg[l], usigns = usg[l];
        for (int c = 0; c < cnt; c++) {
            const float *xp = xc[c] + (ulong64)b * 256 + ib * 32 + l * 8;
            float tg = 0.0f, tu = 0.0f;
            tg += iq_w4(gg1, 0, gsigns) * xp[0]; tg += iq_w4(gg2, 0, gsigns >> 4) * xp[4];
            tg += iq_w4(gg1, 1, gsigns) * xp[1]; tg += iq_w4(gg2, 1, gsigns >> 4) * xp[5];
            tg += iq_w4(gg1, 2, gsigns) * xp[2]; tg += iq_w4(gg2, 2, gsigns >> 4) * xp[6];
            tg += iq_w4(gg1, 3, gsigns) * xp[3]; tg += iq_w4(gg2, 3, gsigns >> 4) * xp[7];
            tu += iq_w4(ug1, 0, usigns) * xp[0]; tu += iq_w4(ug2, 0, usigns >> 4) * xp[4];
            tu += iq_w4(ug1, 1, usigns) * xp[1]; tu += iq_w4(ug2, 1, usigns >> 4) * xp[5];
            tu += iq_w4(ug1, 2, usigns) * xp[2]; tu += iq_w4(ug2, 2, usigns >> 4) * xp[6];
            tu += iq_w4(ug1, 3, usigns) * xp[3]; tu += iq_w4(ug2, 3, usigns >> 4) * xp[7];
            acc_g[c] += gdb * tg;
            acc_u[c] += udb * tu;
        }
    }
    for (int c = 0; c < cnt; c++) {
        float xg = warp_sum(acc_g[c]);
        float xu = warp_sum(acc_u[c]);
        if (lane == 0) {
            int p = pv[c];
            float w = selw[p] * dscale[sel[p]];
            y[(ulong64)p * (ulong64)a.ys + row] = moe_act_eval_f32(xg, xu, a.act) * w;
        }
    }
}

// ============================================================================
// Position-Invariant QSA Verify Prep + Per-Layer VRAM Hot-Slot Demand Paging
// ============================================================================

// Grid = (w_cap, 1, 1), Block = 64. Position-invariant multi-row QSA kraw write + kgrp fold.
// NOTE: CTA t first writes kraw[(pos + t) % kraw_cap], so a second launch or CTA-0 serialized
// pass folds completed groups after ALL active rows' kraw writes complete!
// Here Grid = (1, 1, 1), Block = 64 loops sequentially t = 0 .. (*vnp) - 1 (<= 8 rows!),
// guaranteeing kraw[pos + 0 .. pos + t] are all visible before folding group (pos + t) / R!
extern "C" __global__ void k_qsa_prep_vbucket(const float *qsa_k, float *kraw, float *kgrp,
                                              const float *knorm, const float *fr, rope_args a,
                                              float eps, const int *pos_dev, const int *vnp,
                                              int tn_max, int R, int D, int kraw_cap) {
    __shared__ float red[128];
    const int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const int pos0 = pos_dev[0];
    int tn = vnp ? *vnp : tn_max;
    if (tn < 0) tn = 0;
    if (tn > tn_max) tn = tn_max;
    for (int t = 0; t < tn; t++) {
        const int p = pos0 + t;
        const int p_slot = p % kraw_cap;
        const float *src = qsa_k + (ulong64)t * (ulong64)D;
        float *dst = kraw + (ulong64)p_slot * (ulong64)D;
        for (int i = tid; i < D; i += tpg) dst[i] = src[i];
        __syncthreads();
        if (((p + 1) % R) == 0) {
            const int g = p / R;
            const int rbase = (int)(((ulong64)g * (ulong64)R) % (ulong64)kraw_cap);
            const float *r0 = kraw + (ulong64)rbase * (ulong64)D;
            float *kg = kgrp + (ulong64)g * (ulong64)D;
            float ss = 0.0f;
            for (int i = tid; i < D; i += tpg) {
                float sum = r0[i];
                for (int r = 1; r < R; r++) sum += r0[(ulong64)r * (ulong64)D + i];
                float v = sum / (float)R;
                kg[i] = v;
                ss += v * v;
            }
            red[tid] = ss;
            __syncthreads();
            for (int off = tpg / 2; off > 0; off >>= 1) {
                if (tid < off) red[tid] += red[tid + off];
                __syncthreads();
            }
            float inv = rsqrtf(red[0] / (float)D + eps);
            for (int i = tid; i < D; i += tpg) kg[i] = kg[i] * inv * knorm[i];
            __syncthreads();
            int rpos = g * R;
            for (int j = tid; j < a.half_dim; j += tpg) {
                float ang = (float)rpos * fr[j];
                float c = cosf(ang) * a.mscale, s = sinf(ang) * a.mscale;
                int i0 = a.neox ? j : 2 * j;
                int i1 = a.neox ? j + a.half_dim : i0 + 1;
                float x0 = kg[i0], x1 = kg[i1];
                kg[i0] = x0 * c - x1 * s;
                kg[i1] = x0 * s + x1 * c;
            }
            __syncthreads();
        }
    }
}

// Grid = (1, 1, 1), Block = 32. Position-invariant sub-batch cg[] and sub_pos setup.
extern "C" __global__ void k_qsa_cg_sub(const int *pos_base, const int *vnp,
                                        int q_off, int bn, int R,
                                        int *cg_out, int *sub_pos_out) {
    const int tid = (int)threadIdx.x;
    const int pos0 = pos_base[0];
    if (tid == 0) sub_pos_out[0] = pos0 + q_off;
    if (tid < bn) {
        bool live = !vnp || (q_off + tid < *vnp);
        cg_out[tid] = live ? ((pos0 + q_off + tid + 1) / R) : 0;
    }
}

// Multi-row QSA radix select accumulating faults into fault_acc on device (zero mid-layer sync).
extern "C" __global__ void k_qsa_select_vb(const float *sc, const int *cg_rows, int gb, int G,
                                           unsigned char *keep, float *cut_out, float *gap_out,
                                           int *masked, int *fault, int *fault_acc) {
    __shared__ unsigned hist[256];
    __shared__ int warp_sums[32];
    __shared__ unsigned sh_prefix, sh_k, sh_bad, sh_drop;
    __shared__ int sh_above, sh_base;
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, nt = (int)blockDim.x, nw = nt >> 5;
    const int cg = cg_rows[row];
    const float *s = sc + (size_t)row * (size_t)G;
    unsigned char *kp = keep + (size_t)row * (size_t)G;
    if (cg <= gb) {
        if (tid == 0) { masked[row] = 0; fault[row] = 0; }
        return;
    }
    if (tid == 0) { sh_bad = 0u; sh_prefix = 0u; sh_k = (unsigned)gb; sh_above = 0; sh_drop = 0u; sh_base = 0; }
    __syncthreads();
    for (int g = tid; g < cg; g += nt) {
        unsigned u = __float_as_uint(s[g]);
        if ((u & 0x80000000u) || (u & 0x7fffffffu) > 0x7f800000u) atomicOr(&sh_bad, 1u);
    }
    __syncthreads();
    if (sh_bad) {
        if (tid == 0) {
            masked[row] = 1;
            fault[row] = 1;
            if (fault_acc) atomicOr(fault_acc, 1);
        }
        return;
    }
    unsigned mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0u;
        __syncthreads();
        const unsigned prefix = sh_prefix;
        for (int g = tid; g < cg; g += nt) {
            unsigned u = __float_as_uint(s[g]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned k = sh_k;
            int b = 255;
            for (; b > 0; b--) {
                if (hist[b] >= k) break;
                k -= hist[b];
            }
            sh_k = k;
            sh_prefix = prefix | ((unsigned)b << shift);
        }
        __syncthreads();
        mask |= 255u << shift;
    }
    const float cut = __uint_as_float(sh_prefix);
    int above = 0;
    for (int g = tid; g < cg; g += nt) above += s[g] > cut;
    atomicAdd(&sh_above, above);
    __syncthreads();
    const int at_cut = gb - sh_above;
    for (int base = 0; base < cg; base += nt) {
        const int g = base + tid;
        const float v = g < cg ? s[g] : 0.0f;
        const int tie = g < cg && v == cut;
        int x = tie;
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, x, o);
            if ((tid & 31) >= o) x += y;
        }
        if ((tid & 31) == 31) warp_sums[tid >> 5] = x;
        __syncthreads();
        if (tid < 32) {
            int w = tid < nw ? warp_sums[tid] : 0;
            for (int o = 1; o < 32; o <<= 1) {
                int y = __shfl_up_sync(0xffffffffu, w, o);
                if (tid >= o) w += y;
            }
            if (tid < nw) warp_sums[tid] = w;
        }
        __syncthreads();
        const int rank = sh_base + (tid >> 5 ? warp_sums[(tid >> 5) - 1] : 0) + x - tie;
        if (g < cg) {
            const int kept = v > cut || (tie && rank < at_cut);
            kp[g] = (unsigned char)kept;
            if (!kept) atomicMax(&sh_drop, __float_as_uint(v));
        }
        __syncthreads();
        if (tid == 0) sh_base += warp_sums[nw - 1];
        __syncthreads();
    }
    if (tid == 0) {
        cut_out[row] = cut;
        gap_out[row] = __fsub_rn(cut, __uint_as_float(sh_drop));
        masked[row] = 1;
        fault[row] = 0;
    }
}

// Invalidate hot-slot mappings for groups touched by newly stored KV rows [pos, pos + tn).
extern "C" __global__ void k_qsa_cell_forget(int *place, int *owner, int *used,
                                             const int *posp, const int *vnp,
                                             int tn_max, int R, int G_max, int cap_g) {
    int tn = vnp ? *vnp : tn_max;
    if (tn <= 0) return;
    int pos = *posp;
    if (pos < 0) return;
    int g0 = pos / R, g1 = (pos + tn - 1) / R;
    int idx = g0 + (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int step = (int)(gridDim.x * blockDim.x);
    for (int gi = idx; gi <= g1 && gi < G_max; gi += step) {
        int s = place[gi];
        if (s >= 0 && s < cap_g) {
            place[gi] = -1;
            owner[s] = -1;
            used[s] = 0;
        }
    }
}

// Stamp hits and collect unique missed groups for bn (1 or 2) queries.
extern "C" __global__ void k_qsa_cell_mark(const unsigned char *keep, const int *masked,
                                           const int *sub_pos, const int *vnp,
                                           int q_off, int bn, int stride, int R, int window,
                                           int *place, int *used, int *meta, int *miss, int cap_g) {
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int q = idx / stride, gi = idx - q * stride;
    if (q >= bn) return;
    if (vnp && (q_off + q) >= *vnp) return;
    const int p = sub_pos[0] + q;
    const int t0 = (window > 0 && p - window + 1 > 0) ? (p - window + 1) : 0;
    const int cg = (p + 1) / R;
    if (gi >= cg || (gi * R + R - 1) < t0) return;
    const bool take = (masked[q] == 0) || (keep[(ulong64)q * (ulong64)stride + (ulong64)gi] != 0);
    if (!take) return;
    const int round = meta[0] + 1;
    const int old = atomicCAS(&place[gi], -1, -2);
    if (old >= 0) {
        used[old] = round;
    } else if (old == -1) {
        int m = atomicAdd(&meta[1], 1);
        if (m < cap_g) miss[m] = gi;
        else place[gi] = -1;
    }
}

// Partition evictable hot group slots into 2 priority buckets: older (< round-1) at front, recent (== round-1) at back.
extern "C" __global__ void k_qsa_cell_room(const int *used, int *meta, int *room, int cap_g) {
    if (meta[1] == 0) return;
    const int s = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= cap_g) return;
    const int round = meta[0] + 1;
    const int u = used[s];
    if (u == round) return;
    if (u < round - 1) {
        int i = atomicAdd(&meta[2], 1);
        room[i] = s;
    } else {
        int i = atomicAdd(&meta[3], 1);
        room[cap_g - 1 - i] = s;
    }
}

// Claim hot slots, update owner/place, and DMA missed groups + uncached tail rows from device-mapped host KV.
extern "C" __global__ void k_qsa_cell_fill(unsigned char *hot_k, unsigned char *hot_v,
                                           const unsigned char *host_kc, const unsigned char *host_vc,
                                           ulong64 k_off, ulong64 v_off, unsigned k_row, unsigned v_row,
                                           const int *sub_pos, const int *vnp, int q_off, int bn,
                                           int R, int G_max, int cap_g,
                                           int *place, int *owner, int *used, const int *meta,
                                           const int *room, const int *miss) {
    __shared__ int sh_s, sh_gi;
    const int tid = (int)threadIdx.x;
    int n_miss = meta[1];
    if (n_miss > cap_g) n_miss = cap_g;
    for (int m = (int)blockIdx.x; m < n_miss; m += (int)gridDim.x) {
        if (tid == 0) {
            const int n_old = meta[2], n_rec = meta[3];
            const int gi = miss[m];
            const int s = (m < n_old) ? room[m]
                        : ((m - n_old < n_rec) ? room[cap_g - 1 - (m - n_old)] : -1);
            sh_gi = gi;
            sh_s = s;
            if (s >= 0) {
                int prev = owner[s];
                if (prev >= 0 && prev < G_max) place[prev] = -1;
                owner[s] = gi;
                used[s] = meta[0] + 1;
                place[gi] = s;
            } else if (gi >= 0 && gi < G_max) {
                place[gi] = -1;
            }
        }
        __syncthreads();
        if (sh_s >= 0) {
            const ulong64 kb = (ulong64)R * (ulong64)k_row;
            unsigned char *dk = hot_k + (ulong64)(sh_s * R) * (ulong64)k_row;
            const unsigned char *sk = host_kc + k_off + (ulong64)(sh_gi * R) * (ulong64)k_row;
            if ((((ulong64)dk | (ulong64)sk | kb) & 3ULL) == 0ULL) {
                ulong64 nw = kb >> 2;
                for (ulong64 i = (ulong64)tid; i < nw; i += (ulong64)blockDim.x)
                    ((unsigned *)dk)[i] = ((const unsigned *)sk)[i];
            } else {
                for (ulong64 i = (ulong64)tid; i < kb; i += (ulong64)blockDim.x)
                    dk[i] = sk[i];
            }
            if (v_row > 0) {
                const ulong64 vb = (ulong64)R * (ulong64)v_row;
                unsigned char *dv = hot_v + (ulong64)(sh_s * R) * (ulong64)v_row;
                const unsigned char *sv = host_vc + v_off + (ulong64)(sh_gi * R) * (ulong64)v_row;
                if ((((ulong64)dv | (ulong64)sv | vb) & 3ULL) == 0ULL) {
                    ulong64 nw = vb >> 2;
                    for (ulong64 i = (ulong64)tid; i < nw; i += (ulong64)blockDim.x)
                        ((unsigned *)dv)[i] = ((const unsigned *)sv)[i];
                } else {
                    for (ulong64 i = (ulong64)tid; i < vb; i += (ulong64)blockDim.x)
                        dv[i] = sv[i];
                }
            }
        }
        __syncthreads();
    }
    // CTA 0 copies uncached tail rows [t_lo .. p_last] into reserved tail slots [cap_g*R .. +).
    if (blockIdx.x == 0) {
        int bn_live = bn;
        if (vnp) {
            int rem = *vnp - q_off;
            if (rem < 0) rem = 0;
            if (rem < bn_live) bn_live = rem;
        }
        if (bn_live > 0) {
            const int p0 = sub_pos[0];
            const int t_lo = (p0 / R) * R;
            const int n_tail = (p0 + bn_live - 1) - t_lo + 1;
            if (n_tail > 0) {
                const int dst_row0 = cap_g * R;
                const ulong64 kb = (ulong64)n_tail * (ulong64)k_row;
                unsigned char *dk = hot_k + (ulong64)dst_row0 * (ulong64)k_row;
                const unsigned char *sk = host_kc + k_off + (ulong64)t_lo * (ulong64)k_row;
                if ((((ulong64)dk | (ulong64)sk | kb) & 3ULL) == 0ULL) {
                    ulong64 nw = kb >> 2;
                    for (ulong64 i = (ulong64)tid; i < nw; i += (ulong64)blockDim.x)
                        ((unsigned *)dk)[i] = ((const unsigned *)sk)[i];
                } else {
                    for (ulong64 i = (ulong64)tid; i < kb; i += (ulong64)blockDim.x)
                        dk[i] = sk[i];
                }
                if (v_row > 0) {
                    const ulong64 vb = (ulong64)n_tail * (ulong64)v_row;
                    unsigned char *dv = hot_v + (ulong64)dst_row0 * (ulong64)v_row;
                    const unsigned char *sv = host_vc + v_off + (ulong64)t_lo * (ulong64)v_row;
                    if ((((ulong64)dv | (ulong64)sv | vb) & 3ULL) == 0ULL) {
                        ulong64 nw = vb >> 2;
                        for (ulong64 i = (ulong64)tid; i < nw; i += (ulong64)blockDim.x)
                            ((unsigned *)dv)[i] = ((const unsigned *)sv)[i];
                    } else {
                        for (ulong64 i = (ulong64)tid; i < vb; i += (ulong64)blockDim.x)
                            dv[i] = sv[i];
                    }
                }
            }
        }
    }
}

// Build ascending (row_map, row_pos, row_len) on device for k_attn_qsa_paged (grid = bn, block = 256).
extern "C" __global__ void __launch_bounds__(256)
k_qsa_cell_map(const unsigned char *keep, const int *masked, const int *place,
               const int *sub_pos, const int *vnp, int q_off, int stride,
               int R, int window, int cap_g, int max_attend,
               int *row_map, int *row_pos, int *row_len) {
    __shared__ int s_ws[8];
    __shared__ int s_running;
    const int q = (int)blockIdx.x, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int *rm = row_map + (ulong64)q * (ulong64)max_attend;
    int *rp = row_pos + (ulong64)q * (ulong64)max_attend;
    if (vnp && (q_off + q) >= *vnp) {
        if (tid == 0) {
            rm[0] = cap_g * R;
            rp[0] = sub_pos[0] + q;
            row_len[q] = 1;
        }
        return;
    }
    const int p0 = sub_pos[0];
    const int p = p0 + q;
    const int t_lo = (p0 / R) * R;
    const int t0 = (window > 0 && p - window + 1 > 0) ? (p - window + 1) : 0;
    const int cg = (p + 1) / R;
    const int g_first = t0 / R;
    const bool is_masked = (masked[q] != 0);
    if (tid == 0) s_running = 0;
    __syncthreads();

    for (int base = g_first; base < cg; base += 256) {
        const int gi = base + tid;
        int cnt = 0, r_start = 0, hs = -1;
        if (gi < cg) {
            bool take = !is_masked || (keep[(ulong64)q * (ulong64)stride + (ulong64)gi] != 0);
            if (take) {
                hs = place[gi];
                if (hs >= 0) {
                    int row0 = gi * R;
                    r_start = (t0 > row0) ? (t0 - row0) : 0;
                    if (r_start < R) cnt = R - r_start;
                }
            }
        }
        int inc = cnt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += y;
        }
        if (lane == 31) s_ws[warp] = inc;
        __syncthreads();
        if (warp == 0) {
            int w = (lane < 8) ? s_ws[lane] : 0;
            int iw = w;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                int y = __shfl_up_sync(0xffffffffu, iw, o);
                if (lane >= o) iw += y;
            }
            if (lane < 8) s_ws[lane] = iw - w;
        }
        __syncthreads();
        const int off = s_running + s_ws[warp] + (inc - cnt);
        if (cnt > 0 && off + cnt <= max_attend) {
            int base_slot = hs * R;
            int base_pos  = gi * R;
            for (int k = 0; k < cnt; k++) {
                int r = r_start + k;
                rm[off + k] = base_slot + r;
                rp[off + k] = base_pos + r;
            }
        }
        __syncthreads();
        if (tid == 255) s_running += s_ws[7] + inc;
        __syncthreads();
    }
    int tail_start = cg * R;
    if (tail_start < t0) tail_start = t0;
    const int tail_n = p - tail_start + 1;
    const int out0 = s_running;
    for (int tr = tid; tr < tail_n && out0 + tr < max_attend; tr += (int)blockDim.x) {
        int t = tail_start + tr;
        rm[out0 + tr] = cap_g * R + (t - t_lo);
        rp[out0 + tr] = t;
    }
    if (tid == 0) {
        int tot = out0 + (tail_n > 0 ? tail_n : 0);
        if (tot > max_attend) tot = max_attend;
        row_len[q] = tot;
    }
}

extern "C" __global__ void k_qsa_cell_next(int *used, int *meta, int cap_g) {
    const int round = meta[0];
    if (round >= 0x3fffffff) {
        int s = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (s < cap_g) used[s] = (used[s] >= round) ? 1 : 0;
        __syncthreads();
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            meta[0] = 1; meta[1] = 0; meta[2] = 0; meta[3] = 0;
        }
        return;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        meta[0] = round + 1;
        meta[1] = 0;
        meta[2] = 0;
        meta[3] = 0;
    }
}
