// Metal compute kernels: the full single-token forward pass.
// Mirrors the CPU implementations in quants.c/model.c bit-layout for bit-layout.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------- rmsnorm

// One threadgroup per column: a prompt batch normalizes every token in one
// dispatch instead of n. Strides are explicit because x and y scratch can be
// strided differently (n_embd vs xdim).
struct norm_args { int n, x_stride, y_stride; float eps; };

kernel void k_rmsnorm(device const float *x_all [[buffer(0)]],
                      device float       *y_all [[buffer(1)]],
                      device const float *w     [[buffer(2)]],
                      constant norm_args &a     [[buffer(3)]],
                      uint3 tid3 [[thread_position_in_threadgroup]],
                      uint3 tpg3 [[threads_per_threadgroup]],
                      uint3 tgpig [[threadgroup_position_in_grid]]) {
    threadgroup float red[256];
    uint tid = tid3.x, tpg = tpg3.x;
    int n = a.n;
    float eps = a.eps;
    // grid.y: the group (k2-horizon's grouped norm, n each group's width; 0 for every other norm)
    device const float *x = x_all + (ulong)tgpig.x * a.x_stride + (ulong)tgpig.y * n;
    device float       *y = y_all + (ulong)tgpig.x * a.y_stride + (ulong)tgpig.y * n;
    device const float *wg = w + (ulong)tgpig.y * n;
    float s = 0;
    for (int i = tid; i < n; i += tpg) s += x[i] * x[i];
    red[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = rsqrt(red[0] / n + eps);
    for (int i = tid; i < n; i += tpg) y[i] = x[i] * r * wg[i];
}

// stablelm's LayerNorm (model.c layernorm()): the mean, then the population variance about it, then
// y = (x - mean) * r * w + b with r = 1/sqrt(var + eps). w and b share one buffer, [w | b] (n each), so every
// call site of the RMSNorm encoder is the LayerNorm's unchanged. One threadgroup per column; each 256-slot tree as
// k_rmsnorm's, the slots read by every thread before the next tree reuses them.
static inline float ln_tree(threadgroup float *red, float s, uint tid, uint tpg) {
    red[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float t = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}
static inline void ln_row(device const float *x, device float *y, device const float *wb, int n, float eps,
                          threadgroup float *red, uint tid, uint tpg) {
    float s = 0;
    for (int i = tid; i < n; i += tpg) s += x[i];
    const float mean = ln_tree(red, s, tid, tpg) / n;
    float v = 0;
    for (int i = tid; i < n; i += tpg) { float d = x[i] - mean; v += d * d; }
    const float r = 1.0f / sqrt(ln_tree(red, v, tid, tpg) / n + eps);
    for (int i = tid; i < n; i += tpg) y[i] = (x[i] - mean) * r * wb[i] + wb[n + i];
}
kernel void k_layernorm(device const float *x_all [[buffer(0)]],
                        device float       *y_all [[buffer(1)]],
                        device const float *wb    [[buffer(2)]],
                        constant norm_args &a     [[buffer(3)]],
                        uint3 tid3 [[thread_position_in_threadgroup]],
                        uint3 tpg3 [[threads_per_threadgroup]],
                        uint3 tgpig [[threadgroup_position_in_grid]]) {
    threadgroup float red[256];
    ln_row(x_all + (ulong)tgpig.x * a.x_stride, y_all + (ulong)tgpig.x * a.y_stride, wb, a.n, a.eps, red,
           tid3.x, tpg3.x);
}

// per-head RMSNorm (qwen3 Q/K norm): one threadgroup per head
// grid.y is the prompt batch: threadgroup (h, col) normalizes head h of column
// col. Each (head, column) pair was already an independent reduction when this
// was encoded once per token, so taking the batch in grid.y is BIT-IDENTICAL,
// not a tolerance trade -- the per-pair arithmetic is character for character
// the same and only the encoding changes. `stride` is elements between columns
// (q_dim for Q, kv_dim for K); at n_col == 1 it is never read.
kernel void k_qknorm(device float       *v   [[buffer(0)]],
                     device const float *w   [[buffer(1)]],
                     constant int       &hd  [[buffer(2)]],
                     constant float     &eps [[buffer(3)]],
                     constant int       &stride [[buffer(4)]],
                     uint2 tgpig [[threadgroup_position_in_grid]],
                     uint2 tpitg [[thread_position_in_threadgroup]],
                     uint2 ntg   [[threads_per_threadgroup]]) {
    uint tid = tpitg.x, tpg = ntg.x;
    threadgroup float red[128];
    device float *x = v + (ulong)tgpig.y * stride + tgpig.x * hd;
    float s = 0;
    for (int i = tid; i < hd; i += tpg) s += x[i] * x[i];
    red[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = rsqrt(red[0] / hd + eps);
    for (int i = tid; i < hd; i += tpg) x[i] = x[i] * r * w[i];
}

kernel void k_head_rmsnorm(device const float *src [[buffer(0)]],
                           device float       *dst [[buffer(1)]],
                           device const float *w   [[buffer(2)]],
                           constant int       &hd  [[buffer(3)]],
                           constant float     &eps [[buffer(4)]],
                           constant int       &has_weight [[buffer(5)]],
                           constant int       &stride [[buffer(6)]],
                           uint2 tgpig [[threadgroup_position_in_grid]],
                           uint2 tpitg [[thread_position_in_threadgroup]],
                           uint2 ntg   [[threads_per_threadgroup]]) {
    uint tid = tpitg.x, tpg = ntg.x;
    threadgroup float red[128];
    // Batched in grid.y for the same reason, and with the same bit-identity
    // argument, as k_qknorm above. src and dst share a stride: both the K and V
    // staging buffers are strided by kv_dim.
    ulong col = (ulong)tgpig.y * stride;
    device const float *x = src + col + tgpig.x * hd;
    device float *y = dst + col + tgpig.x * hd;
    float s = 0;
    for (int i = tid; i < hd; i += tpg) s += x[i] * x[i];
    red[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = rsqrt(red[0] / hd + eps);
    for (int i = tid; i < hd; i += tpg)
        y[i] = x[i] * r * (has_weight ? w[i] : 1.0f);
}

// ---------------------------------------------------------------- matvec
// One simdgroup (32 lanes) per output row; lanes stride over blocks.
//
// n_col > 1 turns this into a matmul: the simdgroup walks its weight row once
// per column, so for a prompt batch the row is fetched from device memory on
// the first column and served from cache for the rest — prefill stops paying
// the whole weight matrix per token. The arithmetic per output element is
// character-for-character what n_col == 1 does (same lane striding, same
// simd_sum), so batched prefill stays bit-identical to per-token submits,
// which is what the CPU==GPU gate requires.
//
// col_tile trades the two off: one threadgroup per row over ALL columns gets
// maximum cache reuse but serializes the batch and starves the GPU of
// threadgroups; col_tile columns per threadgroup keeps grid.y parallelism
// while still amortizing each weight fetch col_tile ways.
//
// x and y strides are explicit because they are NOT always n_in/n_out: the
// xb scratch is strided by xdim = max(q_dim, n_embd).

struct mv_args {
    int   n_in;
    int   n_out;
    ulong w_off;      // tensor byte offset inside the weight buffer
    int   has_bias;
    int   n_col;      // columns (prompt tokens) processed by this dispatch
    int   x_stride;   // elements between consecutive columns of x
    int   y_stride;   // elements between consecutive columns of y
    int   col_tile;   // columns per threadgroup (grid.y tiles the rest)
};

// The loop bound is uniform across the simdgroup, so every lane reaches each
// simd_sum in MV_TAIL the same number of times — a divergent simd_sum would
// be undefined.
#define MV_HEAD \
    uint row = tgpig.x * (ntg.x / 32) + sgitg; \
    if (row >= (uint)a.n_out) return; \
    int col_lo = (int)tgpig.y * a.col_tile; \
    int col_hi = min(col_lo + a.col_tile, a.n_col); \
    for (int col = col_lo; col < col_hi; col++) { \
    device const float *x = x_all + (ulong)col * a.x_stride; \
    device float       *y = y_all + (ulong)col * a.y_stride;

#define MV_TAIL \
    s = simd_sum(s); \
    if (tiisg == 0) y[row] = a.has_bias ? s + bias[row] : s; \
    }

#define MV_PARAMS \
    device const uchar *wb    [[buffer(0)]], \
    device const float *x_all [[buffer(1)]], \
    device float       *y_all [[buffer(2)]], \
    constant mv_args   &a     [[buffer(3)]], \
    device const float *bias  [[buffer(4)]], \
    uint  sgitg [[simdgroup_index_in_threadgroup]], \
    uint  tiisg [[thread_index_in_simdgroup]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint3 ntg   [[threads_per_threadgroup]]

kernel void k_mv_f32(MV_PARAMS) {
    MV_HEAD;
    device const float *rw = (device const float *)(wb + a.w_off) + (ulong)row * a.n_in;
    float s = 0;
    for (int i = tiisg; i < a.n_in; i += 32) s += rw[i] * x[i];
    MV_TAIL;
}

// Widened for the same reason as k_mv_bf16 above: one half per lane step left
// f16 decode slower on the GPU than on the CPU.
kernel void k_mv_f16(MV_PARAMS) {
    MV_HEAD;
    device const half *rw = (device const half *)(wb + a.w_off) + (ulong)row * a.n_in;
    float s = 0;
    if ((a.n_in & 3) == 0) {
        device const packed_half4 *w4 = (device const packed_half4 *)rw;
        device const packed_float4 *x4 = (device const packed_float4 *)x;
        int n4 = a.n_in >> 2;
        float4 acc = 0;
        for (int i = tiisg; i < n4; i += 32) acc += float4(w4[i]) * x4[i];
        s = acc.x + acc.y + acc.z + acc.w;
    } else {
        for (int i = tiisg; i < a.n_in; i += 32) s += (float)rw[i] * x[i];
    }
    MV_TAIL;
}

// Widened loads, unchanged arithmetic.
//
// The scalar forms below issued one memory instruction per BYTE of quant and
// one per float of activation: 48 loads to consume an 18-byte q4_0 block, 64
// for a 34-byte q8_0 one. Reading the same bytes as uchar4/float4 cuts that
// roughly fourfold and is the only bandwidth lever this route has — the lane
// that owns a block is pinned by the identity contract (see MV_HEAD), so the
// work cannot be redistributed.
//
// The rule that makes it safe: an accumulating EXPRESSION is copied character
// for character from the scalar form, and only the way its operands are LOADED
// changes. `t += A * xp[j] + B * xp[j + 16]` keeps that exact shape with xp[j]
// spelled as a component of an already-loaded float4, because the Metal
// compiler contracts multiply-add by expression shape. Resurfacing the same
// products through a float4 accumulator and a horizontal sum rounds
// differently — that is what the 2026-08-07 q4_K attempt did, and it was both
// slower and off-contract.
//
// What it is worth, so nobody re-derives it: on an 8-core M1 this is NEUTRAL.
// Five interleaved rounds against e2b-q40 — 2.6 GB of q4_0, the one local
// model actually bandwidth-bound at ~40 of the M1's ~68 GB/s — read 15.14
// tok/s against 15.11 for the byte-at-a-time form, +0.2%, well inside the
// run-to-run spread. SmolLM2-135M-Q8_0 cannot see it at all (107.13 vs 106.68,
// +0.4%): 145 MB at ~107 tok/s is 19 GB/s, i.e. dispatch-bound, not
// bandwidth-bound. It is kept because it is a strict reduction in issued loads
// at identical arithmetic, not because it was measured faster here.
// See docs/negative-result-metal-multirow-matvec.md for the rest of the sweep,
// including the multi-row arrangement that measured WORSE and is not here.
kernel void k_mv_q8_0(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 34;
    float s = 0;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 34;
        float d = (float)*(device const half *)blk;
        // packed_char4: the quants start two bytes into a 34-byte block, so
        // nothing about their address is 4-byte aligned.
        device const packed_char4 *q = (device const packed_char4 *)(blk + 2);
        device const packed_float4 *xp = (device const packed_float4 *)(x + b * 32);
        float t = 0;
        for (int k = 0; k < 8; k++) {
            char4 qq = q[k];
            float4 xv = xp[k];
            t += (float)qq.x * xv.x;
            t += (float)qq.y * xv.y;
            t += (float)qq.z * xv.z;
            t += (float)qq.w * xv.w;
        }
        s += d * t;
    }
    MV_TAIL;
}

kernel void k_mv_q4_0(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 18;
    float s = 0;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 18;
        float d = (float)*(device const half *)blk;
        device const packed_uchar4 *q = (device const packed_uchar4 *)(blk + 2);
        device const packed_float4 *xp = (device const packed_float4 *)(x + b * 32);
        float t = 0;
        for (int k = 0; k < 4; k++) {
            uchar4 qq = q[k];
            float4 xl = xp[k], xh = xp[k + 4];
            t += ((int)(qq.x & 0xF) - 8) * xl.x + ((int)(qq.x >> 4) - 8) * xh.x;
            t += ((int)(qq.y & 0xF) - 8) * xl.y + ((int)(qq.y >> 4) - 8) * xh.y;
            t += ((int)(qq.z & 0xF) - 8) * xl.z + ((int)(qq.z >> 4) - 8) * xh.z;
            t += ((int)(qq.w & 0xF) - 8) * xl.w + ((int)(qq.w >> 4) - 8) * xh.w;
        }
        s += d * t;
    }
    MV_TAIL;
}

kernel void k_mv_q4_1(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 20;
    float s = 0;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 20;
        float d = (float)*(device const half *)blk;
        float mm = (float)*(device const half *)(blk + 2);
        device const uchar *q = blk + 4;
        device const float *xp = x + b * 32;
        float t = 0, sx = 0;
        for (int j = 0; j < 16; j++) {
            t += (float)(q[j] & 0xF) * xp[j] + (float)(q[j] >> 4) * xp[j + 16];
            sx += xp[j] + xp[j + 16];
        }
        s += d * t + mm * sx;
    }
    MV_TAIL;
}

kernel void k_mv_q5_0(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 22;
    float s = 0;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 22;
        float d = (float)*(device const half *)blk;
        uint qh = (uint)blk[2] | ((uint)blk[3] << 8) |
                  ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
        device const uchar *q = blk + 6;
        device const float *xp = x + b * 32;
        float t = 0;
        for (int j = 0; j < 16; j++) {
            int x0 = (int)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) - 16;
            int x1 = (int)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            t += x0 * xp[j] + x1 * xp[j + 16];
        }
        s += d * t;
    }
    MV_TAIL;
}

kernel void k_mv_q5_1(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 24;
    float s = 0;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 24;
        float d = (float)*(device const half *)blk;
        float mm = (float)*(device const half *)(blk + 2);
        uint qh = (uint)blk[4] | ((uint)blk[5] << 8) |
                  ((uint)blk[6] << 16) | ((uint)blk[7] << 24);
        device const uchar *q = blk + 8;
        device const float *xp = x + b * 32;
        float t = 0, sx = 0;
        for (int j = 0; j < 16; j++) {
            t += (float)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) * xp[j] +
                 (float)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) * xp[j + 16];
            sx += xp[j] + xp[j + 16];
        }
        s += d * t + mm * sx;
    }
    MV_TAIL;
}

static inline void get_scale_min_k4(int j, device const uchar *q,
                                    thread uchar *d, thread uchar *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j    ] >> 6) << 4);
    }
}

// bf16 is the top 16 bits of an f32, so widening is a shift and a reinterpret
// with no rounding anywhere -- exactly what bf16_to_f32() in fp16.h does, which
// is why this path can be bit-identical to the CPU rather than merely close.
// Metal has no bfloat on every target this ships to, so the weights are read as
// ushort and widened by hand.
static inline float bf16_to_f32_m(ushort h) {
    return as_type<float>((uint)h << 16);
}

// Four weights per lane step, not one. The scalar form left this kernel LOSING
// to the CPU (measured 0.91x on a 135M model) while same-size quantised models
// won 1.5-2.1x on the same device -- the difference was never model size, it
// was that every quant kernel here already loads wide and these did not.
// packed_ushort4 because the weight pointer is row-offset and carries no
// 8-byte alignment guarantee; x is float4-indexed the way k_mv_q5_K does it.
kernel void k_mv_bf16(MV_PARAMS) {
    MV_HEAD;
    device const ushort *rw =
        (device const ushort *)(wb + a.w_off) + (ulong)row * a.n_in;
    float s = 0;
    if ((a.n_in & 3) == 0) {
        device const packed_ushort4 *w4 = (device const packed_ushort4 *)rw;
        device const packed_float4 *x4 = (device const packed_float4 *)x;
        int n4 = a.n_in >> 2;
        float4 acc = 0;
        for (int i = tiisg; i < n4; i += 32) {
            ushort4 h = w4[i];
            acc += float4(as_type<float>((uint)h.x << 16),
                          as_type<float>((uint)h.y << 16),
                          as_type<float>((uint)h.z << 16),
                          as_type<float>((uint)h.w << 16)) * x4[i];
        }
        s = acc.x + acc.y + acc.z + acc.w;
    } else {
        for (int i = tiisg; i < a.n_in; i += 32) s += bf16_to_f32_m(rw[i]) * x[i];
    }
    MV_TAIL;
}

// The IQ4 non-linear codebook. Both iq4_nl and iq4_xs index it with a plain
// 4-bit code, which is the whole difference from q4_0: same 16 codes per byte
// pair, but the value is looked up rather than being the code minus eight.
// Must stay identical to kvalues_iq4nl in quants.c -- these kernels are gated
// on producing bit-identical output to that path.
constant int kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// iq4_nl: 18-byte blocks of 32 weights, one f16 scale, no sub-block scales.
kernel void k_mv_iq4_nl(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 18;
    float s = 0;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 18;
        float d = (float)*(device const half *)blk;
        device const uchar *q = blk + 2;
        device const float *xp = x + b * 32;
        float t = 0;
        for (int j = 0; j < 16; j++)
            t += (float)kvalues_iq4nl[q[j] & 0xF] * xp[j]
               + (float)kvalues_iq4nl[q[j] >> 4]  * xp[j + 16];
        s += d * t;
    }
    MV_TAIL;
}

// iq4_xs: 136-byte superblocks of 256, worked one 32-weight sub-block per lane
// iteration. Each sub-block carries a 6-bit scale split across two places --
// four low bits packed two-per-byte in scales_l, and the top two bits in a
// 16-bit scales_h field -- biased by 32 like q3_K's. scales_h is read as two
// bytes rather than a ushort because a 136-byte block gives offset 2 no
// two-byte alignment guarantee.
kernel void k_mv_iq4_xs(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 136;
    float s = 0;
    int nq = nb * 8;
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 3, ib = u & 7;
        device const uchar *blk = rw + (ulong)b * 136;
        float d = (float)*(device const half *)blk;
        uint sh = (uint)blk[2] | ((uint)blk[3] << 8);
        int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) |
                 (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        device const uchar *q  = blk + 8 + ib * 16;
        device const float *xp = x + b * 256 + ib * 32;
        float t = 0;
        for (int j = 0; j < 16; j++)
            t += (float)kvalues_iq4nl[q[j] & 0xF] * xp[j]
               + (float)kvalues_iq4nl[q[j] >> 4]  * xp[j + 16];
        s += dl * t;
    }
    MV_TAIL;
}

// ---------------------------------------------------------------- codebook i-quants
// The seven codebook formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
// IQ3_S). Every block holds 256 weights as eight 32-weight sub-blocks, each
// four groups of 8 whose magnitudes come from a shared grid indexed by the
// packed bits; the group's signs come from a 7-bit parity-expanded index or
// a plain sign byte, and the IQ1 grids are signed (-1/0/1) with a shared
// 1/8 delta. The arithmetic is src/iq_decode.h's, the file the CUDA kernels
// and the host test compile; the tables below are the third copy of
// src/quants_iq_grids.h (device code cannot read the host arrays) and
// tests/test_metal_iq_kernels.py holds them element-for-element equal to
// the host, the same way tests/test_cuda_iq_grids.py holds the CUDA copy.
// Data, not code: do not edit the tables by hand.
// ---- iq codebook begin
constant ulong kiq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};
constant ulong kiq2xs_grid[512] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819,
    0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808,
    0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b,
    0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908,
    0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808,
    0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908,
    0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908,
    0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808,
    0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819,
    0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908,
    0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b,
    0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919,
    0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819,
    0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b,
    0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
    0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808,
    0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808,
    0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908,
    0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819,
    0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908,
    0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b,
    0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808,
    0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b,
    0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b,
    0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08,
    0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808,
    0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819,
    0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808,
    0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819,
    0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908,
    0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b,
    0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908,
    0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808,
    0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819,
    0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
    0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819,
    0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08,
    0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19,
    0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808,
    0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b,
    0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b,
    0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08,
    0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808,
    0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808,
    0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08,
    0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19,
    0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919,
    0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08,
    0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908,
    0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908,
    0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b,
    0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808,
    0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08,
    0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b,
};
constant ulong kiq2s_grid[1024] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x08080808192b192b,
    0x08080808192b2b19, 0x080808082b080808, 0x080808082b08082b, 0x080808082b081919,
    0x080808082b082b08, 0x080808082b190819, 0x080808082b191908, 0x080808082b2b0808,
    0x080808082b2b1919, 0x080808082b2b2b2b, 0x0808081908080819, 0x0808081908081908,
    0x080808190808192b, 0x0808081908082b19, 0x0808081908190808, 0x080808190819082b,
    0x0808081908191919, 0x0808081908192b08, 0x08080819082b0819, 0x08080819082b1908,
    0x0808081919080808, 0x080808191908082b, 0x0808081919081919, 0x0808081919082b08,
    0x0808081919190819, 0x0808081919191908, 0x080808191919192b, 0x0808081919192b19,
    0x08080819192b0808, 0x08080819192b1919, 0x08080819192b2b08, 0x080808192b080819,
    0x080808192b081908, 0x080808192b190808, 0x080808192b19082b, 0x080808192b191919,
    0x080808192b2b0819, 0x080808192b2b1908, 0x0808082b08080808, 0x0808082b0808082b,
    0x0808082b08081919, 0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908,
    0x0808082b082b0808, 0x0808082b082b2b2b, 0x0808082b19080819, 0x0808082b19081908,
    0x0808082b1908192b, 0x0808082b19082b19, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b081919, 0x0808082b2b082b2b, 0x0808082b2b191908,
    0x0808082b2b2b082b, 0x0808190808080819, 0x0808190808081908, 0x080819080808192b,
    0x0808190808082b19, 0x0808190808190808, 0x080819080819082b, 0x0808190808191919,
    0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908, 0x08081908082b192b,
    0x08081908082b2b19, 0x0808190819080808, 0x080819081908082b, 0x0808190819081919,
    0x0808190819082b08, 0x0808190819082b2b, 0x0808190819190819, 0x0808190819191908,
    0x080819081919192b, 0x0808190819192b19, 0x08081908192b0808, 0x08081908192b082b,
    0x08081908192b1919, 0x080819082b080819, 0x080819082b081908, 0x080819082b08192b,
    0x080819082b082b19, 0x080819082b190808, 0x080819082b191919, 0x080819082b192b08,
    0x080819082b2b0819, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b,
    0x0808191908081919, 0x0808191908082b08, 0x0808191908082b2b, 0x0808191908190819,
    0x0808191908191908, 0x080819190819192b, 0x0808191908192b19, 0x08081919082b0808,
    0x08081919082b1919, 0x08081919082b2b08, 0x0808191919080819, 0x0808191919081908,
    0x080819191908192b, 0x0808191919082b19, 0x0808191919190808, 0x080819191919082b,
    0x0808191919191919, 0x0808191919192b08, 0x08081919192b0819, 0x08081919192b1908,
    0x080819192b080808, 0x080819192b08082b, 0x080819192b081919, 0x080819192b082b08,
    0x080819192b190819, 0x080819192b191908, 0x080819192b2b0808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b0808192b, 0x0808192b08082b19, 0x0808192b08190808,
    0x0808192b08191919, 0x0808192b19080808, 0x0808192b19081919, 0x0808192b19082b08,
    0x0808192b19190819, 0x0808192b19191908, 0x0808192b192b0808, 0x0808192b2b080819,
    0x0808192b2b081908, 0x0808192b2b190808, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808190819, 0x08082b0808191908,
    0x08082b080819192b, 0x08082b0808192b19, 0x08082b08082b0808, 0x08082b08082b1919,
    0x08082b08082b2b2b, 0x08082b0819080819, 0x08082b0819081908, 0x08082b081908192b,
    0x08082b0819082b19, 0x08082b0819190808, 0x08082b081919082b, 0x08082b0819191919,
    0x08082b0819192b08, 0x08082b08192b0819, 0x08082b08192b1908, 0x08082b082b080808,
    0x08082b082b081919, 0x08082b082b191908, 0x08082b082b2b2b2b, 0x08082b1908080819,
    0x08082b1908081908, 0x08082b1908190808, 0x08082b190819082b, 0x08082b1908191919,
    0x08082b1908192b08, 0x08082b19082b0819, 0x08082b1919080808, 0x08082b1919081919,
    0x08082b1919082b08, 0x08082b1919190819, 0x08082b1919191908, 0x08082b19192b0808,
    0x08082b192b080819, 0x08082b192b190808, 0x08082b2b08080808, 0x08082b2b08190819,
    0x08082b2b08191908, 0x08082b2b082b082b, 0x08082b2b082b2b08, 0x08082b2b082b2b2b,
    0x08082b2b19190808, 0x08082b2b2b192b19, 0x0819080808080819, 0x0819080808081908,
    0x081908080808192b, 0x0819080808082b19, 0x0819080808190808, 0x081908080819082b,
    0x0819080808191919, 0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908,
    0x08190808082b192b, 0x0819080819080808, 0x081908081908082b, 0x0819080819081919,
    0x0819080819082b08, 0x0819080819190819, 0x0819080819191908, 0x081908081919192b,
    0x0819080819192b19, 0x08190808192b0808, 0x08190808192b082b, 0x08190808192b1919,
    0x08190808192b2b08, 0x081908082b080819, 0x081908082b081908, 0x081908082b08192b,
    0x081908082b190808, 0x081908082b191919, 0x081908082b192b08, 0x081908082b2b0819,
    0x081908082b2b1908, 0x0819081908080808, 0x081908190808082b, 0x0819081908081919,
    0x0819081908082b08, 0x0819081908082b2b, 0x0819081908190819, 0x0819081908191908,
    0x081908190819192b, 0x0819081908192b19, 0x08190819082b0808, 0x08190819082b082b,
    0x08190819082b1919, 0x08190819082b2b08, 0x0819081919080819, 0x0819081919081908,
    0x081908191908192b, 0x0819081919082b19, 0x0819081919190808, 0x081908191919082b,
    0x0819081919191919, 0x0819081919192b08, 0x08190819192b0819, 0x08190819192b1908,
    0x081908192b080808, 0x081908192b08082b, 0x081908192b081919, 0x081908192b082b08,
    0x081908192b190819, 0x081908192b191908, 0x0819082b08080819, 0x0819082b08081908,
    0x0819082b08082b19, 0x0819082b08190808, 0x0819082b08191919, 0x0819082b082b0819,
    0x0819082b082b1908, 0x0819082b19080808, 0x0819082b19081919, 0x0819082b19190819,
    0x0819082b19191908, 0x0819082b2b080819, 0x0819082b2b081908, 0x0819082b2b190808,
    0x0819190808080808, 0x081919080808082b, 0x0819190808081919, 0x0819190808082b08,
    0x0819190808190819, 0x0819190808191908, 0x081919080819192b, 0x0819190808192b19,
    0x08191908082b0808, 0x08191908082b1919, 0x08191908082b2b08, 0x0819190819080819,
    0x0819190819081908, 0x081919081908192b, 0x0819190819082b19, 0x0819190819190808,
    0x081919081919082b, 0x0819190819191919, 0x0819190819192b08, 0x08191908192b0819,
    0x08191908192b1908, 0x081919082b080808, 0x081919082b08082b, 0x081919082b081919,
    0x081919082b082b08, 0x081919082b190819, 0x081919082b191908, 0x081919082b2b0808,
    0x0819191908080819, 0x0819191908081908, 0x081919190808192b, 0x0819191908082b19,
    0x0819191908190808, 0x081919190819082b, 0x0819191908191919, 0x0819191908192b08,
    0x08191919082b0819, 0x08191919082b1908, 0x0819191919080808, 0x081919191908082b,
    0x0819191919081919, 0x0819191919082b08, 0x0819191919190819, 0x0819191919191908,
    0x08191919192b0808, 0x081919192b080819, 0x081919192b081908, 0x081919192b190808,
    0x0819192b08080808, 0x0819192b08081919, 0x0819192b08082b08, 0x0819192b08190819,
    0x0819192b08191908, 0x0819192b082b0808, 0x0819192b19080819, 0x0819192b19081908,
    0x0819192b19190808, 0x0819192b2b080808, 0x0819192b2b2b2b2b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b080808192b, 0x08192b0808082b19, 0x08192b0808190808,
    0x08192b0808191919, 0x08192b0808192b08, 0x08192b08082b0819, 0x08192b0819080808,
    0x08192b081908082b, 0x08192b0819081919, 0x08192b0819082b08, 0x08192b0819190819,
    0x08192b0819191908, 0x08192b08192b0808, 0x08192b082b080819, 0x08192b082b081908,
    0x08192b1908080808, 0x08192b190808082b, 0x08192b1908081919, 0x08192b1908082b08,
    0x08192b1908190819, 0x08192b1908191908, 0x08192b19082b0808, 0x08192b1919080819,
    0x08192b1919081908, 0x08192b1919190808, 0x08192b19192b2b19, 0x08192b192b2b082b,
    0x08192b2b08081908, 0x08192b2b08190808, 0x08192b2b19080808, 0x08192b2b1919192b,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808081919, 0x082b080808082b08,
    0x082b080808190819, 0x082b080808191908, 0x082b08080819192b, 0x082b080808192b19,
    0x082b0808082b0808, 0x082b0808082b1919, 0x082b0808082b2b2b, 0x082b080819080819,
    0x082b080819081908, 0x082b080819190808, 0x082b08081919082b, 0x082b080819191919,
    0x082b0808192b1908, 0x082b08082b080808, 0x082b08082b082b2b, 0x082b08082b191908,
    0x082b08082b2b2b2b, 0x082b081908080819, 0x082b081908081908, 0x082b081908190808,
    0x082b08190819082b, 0x082b081908191919, 0x082b0819082b0819, 0x082b081919080808,
    0x082b08191908082b, 0x082b081919081919, 0x082b081919190819, 0x082b081919191908,
    0x082b0819192b0808, 0x082b08192b080819, 0x082b08192b081908, 0x082b08192b190808,
    0x082b082b08080808, 0x082b082b08082b2b, 0x082b082b082b082b, 0x082b082b082b2b08,
    0x082b082b082b2b2b, 0x082b082b19081908, 0x082b082b19190808, 0x082b082b2b082b08,
    0x082b082b2b082b2b, 0x082b082b2b2b2b08, 0x082b190808080819, 0x082b190808081908,
    0x082b19080808192b, 0x082b190808082b19, 0x082b190808190808, 0x082b190808191919,
    0x082b190808192b08, 0x082b1908082b0819, 0x082b1908082b1908, 0x082b190819080808,
    0x082b19081908082b, 0x082b190819081919, 0x082b190819082b08, 0x082b190819190819,
    0x082b190819191908, 0x082b1908192b0808, 0x082b19082b080819, 0x082b19082b081908,
    0x082b19082b190808, 0x082b191908080808, 0x082b191908081919, 0x082b191908082b08,
    0x082b191908190819, 0x082b191908191908, 0x082b1919082b0808, 0x082b191919080819,
    0x082b191919081908, 0x082b191919190808, 0x082b1919192b192b, 0x082b19192b080808,
    0x082b192b08080819, 0x082b192b08081908, 0x082b192b08190808, 0x082b192b19080808,
    0x082b192b19192b19, 0x082b2b0808080808, 0x082b2b0808081919, 0x082b2b0808190819,
    0x082b2b0808191908, 0x082b2b0819080819, 0x082b2b0819081908, 0x082b2b0819190808,
    0x082b2b082b082b2b, 0x082b2b082b2b2b2b, 0x082b2b1908080819, 0x082b2b1908081908,
    0x082b2b1908190808, 0x082b2b192b191919, 0x082b2b2b08082b2b, 0x082b2b2b082b082b,
    0x082b2b2b192b1908, 0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819,
    0x1908080808081908, 0x190808080808192b, 0x1908080808082b19, 0x1908080808190808,
    0x190808080819082b, 0x1908080808191919, 0x1908080808192b08, 0x1908080808192b2b,
    0x19080808082b0819, 0x19080808082b1908, 0x19080808082b192b, 0x1908080819080808,
    0x190808081908082b, 0x1908080819081919, 0x1908080819082b08, 0x1908080819082b2b,
    0x1908080819190819, 0x1908080819191908, 0x190808081919192b, 0x1908080819192b19,
    0x19080808192b0808, 0x19080808192b082b, 0x19080808192b1919, 0x190808082b080819,
    0x190808082b081908, 0x190808082b190808, 0x190808082b191919, 0x190808082b192b08,
    0x190808082b2b0819, 0x190808082b2b1908, 0x1908081908080808, 0x190808190808082b,
    0x1908081908081919, 0x1908081908082b08, 0x1908081908190819, 0x1908081908191908,
    0x190808190819192b, 0x1908081908192b19, 0x19080819082b0808, 0x19080819082b082b,
    0x19080819082b1919, 0x1908081919080819, 0x1908081919081908, 0x190808191908192b,
    0x1908081919082b19, 0x1908081919190808, 0x190808191919082b, 0x1908081919191919,
    0x1908081919192b08, 0x19080819192b0819, 0x19080819192b1908, 0x190808192b080808,
    0x190808192b08082b, 0x190808192b081919, 0x190808192b082b08, 0x190808192b190819,
    0x190808192b191908, 0x190808192b2b0808, 0x1908082b08080819, 0x1908082b08081908,
    0x1908082b08190808, 0x1908082b0819082b, 0x1908082b08191919, 0x1908082b08192b08,
    0x1908082b082b1908, 0x1908082b19080808, 0x1908082b19081919, 0x1908082b19082b08,
    0x1908082b19190819, 0x1908082b19191908, 0x1908082b192b0808, 0x1908082b2b080819,
    0x1908082b2b081908, 0x1908190808080808, 0x190819080808082b, 0x1908190808081919,
    0x1908190808082b08, 0x1908190808082b2b, 0x1908190808190819, 0x1908190808191908,
    0x190819080819192b, 0x1908190808192b19, 0x19081908082b0808, 0x19081908082b082b,
    0x19081908082b1919, 0x19081908082b2b08, 0x1908190819080819, 0x1908190819081908,
    0x190819081908192b, 0x1908190819082b19, 0x1908190819190808, 0x190819081919082b,
    0x1908190819191919, 0x1908190819192b08, 0x19081908192b0819, 0x19081908192b1908,
    0x190819082b080808, 0x190819082b08082b, 0x190819082b081919, 0x190819082b082b08,
    0x190819082b190819, 0x190819082b191908, 0x190819082b2b0808, 0x1908191908080819,
    0x1908191908081908, 0x190819190808192b, 0x1908191908082b19, 0x1908191908190808,
    0x190819190819082b, 0x1908191908191919, 0x1908191908192b08, 0x19081919082b0819,
    0x19081919082b1908, 0x1908191919080808, 0x190819191908082b, 0x1908191919081919,
    0x1908191919082b08, 0x1908191919190819, 0x1908191919191908, 0x19081919192b0808,
    0x19081919192b2b2b, 0x190819192b080819, 0x190819192b081908, 0x190819192b190808,
    0x1908192b08080808, 0x1908192b0808082b, 0x1908192b08081919, 0x1908192b08082b08,
    0x1908192b08190819, 0x1908192b08191908, 0x1908192b082b0808, 0x1908192b19080819,
    0x1908192b19081908, 0x1908192b19190808, 0x1908192b2b080808, 0x1908192b2b2b1919,
    0x19082b0808080819, 0x19082b0808081908, 0x19082b0808082b19, 0x19082b0808190808,
    0x19082b080819082b, 0x19082b0808191919, 0x19082b0808192b08, 0x19082b08082b0819,
    0x19082b08082b1908, 0x19082b0819080808, 0x19082b081908082b, 0x19082b0819081919,
    0x19082b0819082b08, 0x19082b0819190819, 0x19082b0819191908, 0x19082b08192b0808,
    0x19082b082b081908, 0x19082b082b190808, 0x19082b1908080808, 0x19082b190808082b,
    0x19082b1908081919, 0x19082b1908082b08, 0x19082b1908190819, 0x19082b1908191908,
    0x19082b19082b0808, 0x19082b1919080819, 0x19082b1919081908, 0x19082b1919190808,
    0x19082b192b080808, 0x19082b192b19192b, 0x19082b2b08080819, 0x19082b2b08081908,
    0x19082b2b08190808, 0x19082b2b19080808, 0x1919080808080808, 0x191908080808082b,
    0x1919080808081919, 0x1919080808082b08, 0x1919080808190819, 0x1919080808191908,
    0x191908080819192b, 0x1919080808192b19, 0x19190808082b0808, 0x19190808082b082b,
    0x19190808082b1919, 0x19190808082b2b08, 0x1919080819080819, 0x1919080819081908,
    0x191908081908192b, 0x1919080819082b19, 0x1919080819190808, 0x191908081919082b,
    0x1919080819191919, 0x1919080819192b08, 0x19190808192b0819, 0x19190808192b1908,
    0x191908082b080808, 0x191908082b08082b, 0x191908082b081919, 0x191908082b082b08,
    0x191908082b190819, 0x191908082b191908, 0x1919081908080819, 0x1919081908081908,
    0x191908190808192b, 0x1919081908082b19, 0x1919081908190808, 0x191908190819082b,
    0x1919081908191919, 0x1919081908192b08, 0x19190819082b0819, 0x19190819082b1908,
    0x1919081919080808, 0x191908191908082b, 0x1919081919081919, 0x1919081919082b08,
    0x1919081919190819, 0x1919081919191908, 0x19190819192b0808, 0x191908192b080819,
    0x191908192b081908, 0x191908192b190808, 0x1919082b08080808, 0x1919082b08081919,
    0x1919082b08082b08, 0x1919082b08190819, 0x1919082b08191908, 0x1919082b082b0808,
    0x1919082b19080819, 0x1919082b19081908, 0x1919082b19190808, 0x1919082b192b2b19,
    0x1919082b2b080808, 0x1919190808080819, 0x1919190808081908, 0x191919080808192b,
    0x1919190808082b19, 0x1919190808190808, 0x191919080819082b, 0x1919190808191919,
    0x1919190808192b08, 0x19191908082b0819, 0x19191908082b1908, 0x1919190819080808,
    0x191919081908082b, 0x1919190819081919, 0x1919190819082b08, 0x1919190819190819,
    0x1919190819191908, 0x19191908192b0808, 0x191919082b080819, 0x191919082b081908,
    0x191919082b190808, 0x1919191908080808, 0x191919190808082b, 0x1919191908081919,
    0x1919191908082b08, 0x1919191908190819, 0x1919191908191908, 0x19191919082b0808,
    0x1919191919080819, 0x1919191919081908, 0x1919191919190808, 0x191919192b080808,
    0x1919192b08080819, 0x1919192b08081908, 0x1919192b08190808, 0x1919192b082b192b,
    0x1919192b19080808, 0x19192b0808080808, 0x19192b080808082b, 0x19192b0808081919,
    0x19192b0808082b08, 0x19192b0808190819, 0x19192b0808191908, 0x19192b08082b0808,
    0x19192b0819080819, 0x19192b0819081908, 0x19192b0819190808, 0x19192b0819192b2b,
    0x19192b082b080808, 0x19192b1908080819, 0x19192b1908081908, 0x19192b1908190808,
    0x19192b1919080808, 0x19192b2b08080808, 0x19192b2b08192b19, 0x19192b2b2b081919,
    0x19192b2b2b2b2b08, 0x192b080808080819, 0x192b080808081908, 0x192b08080808192b,
    0x192b080808190808, 0x192b08080819082b, 0x192b080808191919, 0x192b080808192b08,
    0x192b0808082b0819, 0x192b0808082b1908, 0x192b080819080808, 0x192b080819081919,
    0x192b080819082b08, 0x192b080819190819, 0x192b080819191908, 0x192b0808192b0808,
    0x192b08082b081908, 0x192b08082b190808, 0x192b081908080808, 0x192b08190808082b,
    0x192b081908081919, 0x192b081908082b08, 0x192b081908190819, 0x192b081908191908,
    0x192b0819082b0808, 0x192b081919080819, 0x192b081919081908, 0x192b081919190808,
    0x192b08192b080808, 0x192b08192b192b19, 0x192b082b08081908, 0x192b082b08190808,
    0x192b082b19080808, 0x192b082b1919192b, 0x192b082b2b2b0819, 0x192b190808080808,
    0x192b190808081919, 0x192b190808082b08, 0x192b190808190819, 0x192b190808191908,
    0x192b1908082b0808, 0x192b190819080819, 0x192b190819081908, 0x192b190819190808,
    0x192b19082b080808, 0x192b191908080819, 0x192b191908081908, 0x192b191908190808,
    0x192b191919080808, 0x192b191919082b2b, 0x192b1919192b2b08, 0x192b19192b19082b,
    0x192b192b08080808, 0x192b192b2b191908, 0x192b2b0808080819, 0x192b2b0808081908,
    0x192b2b0808190808, 0x192b2b08192b1919, 0x192b2b082b192b08, 0x192b2b1908080808,
    0x192b2b19082b2b2b, 0x192b2b2b1908082b, 0x192b2b2b2b2b0819, 0x2b08080808080808,
    0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819,
    0x2b08080808191908, 0x2b08080808192b19, 0x2b080808082b0808, 0x2b080808082b1919,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808081919082b,
    0x2b08080819191919, 0x2b08080819192b08, 0x2b080808192b0819, 0x2b0808082b080808,
    0x2b0808082b081919, 0x2b0808082b190819, 0x2b0808082b191908, 0x2b08081908080819,
    0x2b08081908081908, 0x2b08081908082b19, 0x2b08081908190808, 0x2b0808190819082b,
    0x2b08081908191919, 0x2b08081908192b08, 0x2b080819082b0819, 0x2b080819082b1908,
    0x2b08081919080808, 0x2b0808191908082b, 0x2b08081919081919, 0x2b08081919082b08,
    0x2b08081919190819, 0x2b08081919191908, 0x2b0808192b080819, 0x2b0808192b081908,
    0x2b0808192b190808, 0x2b0808192b2b2b19, 0x2b08082b08080808, 0x2b08082b08081919,
    0x2b08082b08082b2b, 0x2b08082b08190819, 0x2b08082b08191908, 0x2b08082b19080819,
    0x2b08082b19081908, 0x2b08082b19190808, 0x2b08190808080819, 0x2b08190808081908,
    0x2b0819080808192b, 0x2b08190808082b19, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190808192b08, 0x2b081908082b0819, 0x2b08190819080808,
    0x2b0819081908082b, 0x2b08190819081919, 0x2b08190819082b08, 0x2b08190819190819,
    0x2b08190819191908, 0x2b081908192b0808, 0x2b0819082b080819, 0x2b0819082b081908,
    0x2b0819082b190808, 0x2b08191908080808, 0x2b0819190808082b, 0x2b08191908081919,
    0x2b08191908082b08, 0x2b08191908190819, 0x2b08191908191908, 0x2b081919082b0808,
    0x2b08191919080819, 0x2b08191919081908, 0x2b08191919190808, 0x2b0819192b080808,
    0x2b0819192b082b2b, 0x2b08192b08080819, 0x2b08192b08081908, 0x2b08192b08190808,
    0x2b08192b082b2b19, 0x2b08192b19080808, 0x2b082b0808080808, 0x2b082b0808081919,
    0x2b082b0808190819, 0x2b082b0808191908, 0x2b082b0819080819, 0x2b082b0819081908,
    0x2b082b0819190808, 0x2b082b082b2b082b, 0x2b082b1908080819, 0x2b082b1908081908,
    0x2b082b1919080808, 0x2b082b19192b1919, 0x2b082b2b082b082b, 0x2b082b2b19192b08,
    0x2b082b2b19192b2b, 0x2b082b2b2b08082b, 0x2b082b2b2b2b082b, 0x2b19080808080819,
    0x2b19080808081908, 0x2b19080808082b19, 0x2b19080808190808, 0x2b1908080819082b,
    0x2b19080808191919, 0x2b19080808192b08, 0x2b190808082b1908, 0x2b19080819080808,
    0x2b1908081908082b, 0x2b19080819081919, 0x2b19080819082b08, 0x2b19080819190819,
    0x2b19080819191908, 0x2b190808192b0808, 0x2b1908082b080819, 0x2b1908082b081908,
    0x2b1908082b190808, 0x2b19081908080808, 0x2b19081908081919, 0x2b19081908190819,
    0x2b19081908191908, 0x2b19081919080819, 0x2b19081919081908, 0x2b19081919190808,
    0x2b19081919192b2b, 0x2b19082b08080819, 0x2b19082b08081908, 0x2b19082b08190808,
    0x2b19082b19080808, 0x2b19082b2b2b192b, 0x2b19190808080808, 0x2b1919080808082b,
    0x2b19190808081919, 0x2b19190808082b08, 0x2b19190808190819, 0x2b19190808191908,
    0x2b191908082b0808, 0x2b19190819080819, 0x2b19190819081908, 0x2b19190819190808,
    0x2b1919082b080808, 0x2b1919082b19192b, 0x2b19191908080819, 0x2b19191908081908,
    0x2b19191908190808, 0x2b19191919080808, 0x2b1919192b192b08, 0x2b1919192b2b0819,
    0x2b19192b08080808, 0x2b19192b1908192b, 0x2b19192b192b1908, 0x2b192b0808080819,
    0x2b192b0808081908, 0x2b192b0808190808, 0x2b192b08082b192b, 0x2b192b0819080808,
    0x2b192b082b2b2b19, 0x2b192b1908080808, 0x2b192b1919082b19, 0x2b192b191919082b,
    0x2b192b2b2b190808, 0x2b2b080808080808, 0x2b2b080808081919, 0x2b2b080808082b2b,
    0x2b2b080808191908, 0x2b2b0808082b082b, 0x2b2b0808082b2b2b, 0x2b2b080819080819,
    0x2b2b080819081908, 0x2b2b080819190808, 0x2b2b08082b2b082b, 0x2b2b08082b2b2b2b,
    0x2b2b081919080808, 0x2b2b0819192b1919, 0x2b2b082b0808082b, 0x2b2b082b08082b2b,
    0x2b2b082b082b082b, 0x2b2b082b082b2b08, 0x2b2b082b082b2b2b, 0x2b2b082b2b08082b,
    0x2b2b082b2b082b08, 0x2b2b082b2b082b2b, 0x2b2b082b2b2b2b08, 0x2b2b190808080819,
    0x2b2b190808081908, 0x2b2b190808190808, 0x2b2b190819080808, 0x2b2b19082b082b19,
    0x2b2b19082b2b1908, 0x2b2b191908080808, 0x2b2b191908192b19, 0x2b2b192b19190819,
    0x2b2b2b0808082b2b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b082b, 0x2b2b2b1919191908,
    0x2b2b2b192b08192b, 0x2b2b2b2b08082b08, 0x2b2b2b2b08082b2b, 0x2b2b2b2b082b0808,
    0x2b2b2b2b082b082b, 0x2b2b2b2b082b2b08, 0x2b2b2b2b2b082b08, 0x2b2b2b2b2b2b2b2b,
};
constant uint kiq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};
constant uint kiq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};
constant ulong kiq1s_grid[2048] = {
    0xffffffffffffffff, 0xffffffffffffff01, 0xffffffffffff0000, 0xffffffffffff01ff,
    0xffffffffffff0101, 0xffffffffff00ff00, 0xffffffffff000000, 0xffffffffff01ffff,
    0xffffffffff01ff01, 0xffffffffff0101ff, 0xffffffffff010101, 0xffffffff00ff0000,
    0xffffffff0000ff00, 0xffffffff000000ff, 0xffffffff00000001, 0xffffffff00010000,
    0xffffffff01ffffff, 0xffffffff01ffff01, 0xffffffff01ff01ff, 0xffffffff01ff0101,
    0xffffffff01000000, 0xffffffff0101ffff, 0xffffffff0101ff01, 0xffffffff010101ff,
    0xffffffff01010101, 0xffffff00ffff00ff, 0xffffff00ffff0000, 0xffffff00ff00ff00,
    0xffffff00ff0000ff, 0xffffff00ff000001, 0xffffff00ff000100, 0xffffff00ff000101,
    0xffffff00ff010000, 0xffffff0000ffff00, 0xffffff0000ff0001, 0xffffff0000ff0100,
    0xffffff000000ff01, 0xffffff0000000000, 0xffffff0000000101, 0xffffff000001ff00,
    0xffffff00000100ff, 0xffffff0000010001, 0xffffff00000101ff, 0xffffff0001ff0000,
    0xffffff000100ff00, 0xffffff00010000ff, 0xffffff0001000001, 0xffffff0001010000,
    0xffffff01ffffffff, 0xffffff01ffffff01, 0xffffff01ffff01ff, 0xffffff01ffff0101,
    0xffffff01ff000000, 0xffffff01ff01ffff, 0xffffff01ff01ff01, 0xffffff01ff0101ff,
    0xffffff01ff010101, 0xffffff0100ff0000, 0xffffff010000ff00, 0xffffff0100000100,
    0xffffff01000100ff, 0xffffff0100010100, 0xffffff0101ffffff, 0xffffff0101ffff01,
    0xffffff0101ff01ff, 0xffffff0101ff0101, 0xffffff010100ff00, 0xffffff0101000000,
    0xffffff0101000100, 0xffffff010101ffff, 0xffffff010101ff01, 0xffffff01010101ff,
    0xffffff0101010101, 0xffff00ffff00ff00, 0xffff00ffff0000ff, 0xffff00ffff000001,
    0xffff00ffff010000, 0xffff00ff00ffff00, 0xffff00ff00ff0100, 0xffff00ff00000000,
    0xffff00ff00000101, 0xffff00ff000100ff, 0xffff00ff00010000, 0xffff00ff0100ff00,
    0xffff00ff01000100, 0xffff00ff01010000, 0xffff0000ffffff00, 0xffff0000ffff00ff,
    0xffff0000ffff0000, 0xffff0000ffff0001, 0xffff0000ff000000, 0xffff0000ff0001ff,
    0xffff0000ff000101, 0xffff0000ff010100, 0xffff000000ffffff, 0xffff000000ff0000,
    0xffff000000ff0101, 0xffff00000000ffff, 0xffff00000000ff00, 0xffff0000000000ff,
    0xffff000000000000, 0xffff000000000001, 0xffff000000000100, 0xffff00000001ffff,
    0xffff00000001ff01, 0xffff000000010000, 0xffff0000000101ff, 0xffff000000010101,
    0xffff000001ffff00, 0xffff00000100ff00, 0xffff000001000000, 0xffff0000010001ff,
    0xffff000001000101, 0xffff00000101ff00, 0xffff0000010100ff, 0xffff000001010000,
    0xffff000001010001, 0xffff000001010100, 0xffff0001ff0000ff, 0xffff0001ff000100,
    0xffff000100ffff00, 0xffff000100ff00ff, 0xffff00010000ffff, 0xffff00010000ff01,
    0xffff000100000000, 0xffff0001000001ff, 0xffff00010001ffff, 0xffff00010001ff00,
    0xffff000100010001, 0xffff000100010100, 0xffff000101ff0000, 0xffff00010100ff00,
    0xffff0001010000ff, 0xffff000101000100, 0xffff01ffffffffff, 0xffff01ffffffff01,
    0xffff01ffffff01ff, 0xffff01ffffff0101, 0xffff01ffff000000, 0xffff01ffff01ffff,
    0xffff01ffff01ff01, 0xffff01ffff0101ff, 0xffff01ffff010101, 0xffff01ff00ff0000,
    0xffff01ff0000ff00, 0xffff01ff00000001, 0xffff01ff00010000, 0xffff01ff01ffffff,
    0xffff01ff01ffff01, 0xffff01ff01ff01ff, 0xffff01ff01ff0101, 0xffff01ff01000000,
    0xffff01ff0101ffff, 0xffff01ff0101ff01, 0xffff01ff010101ff, 0xffff01ff01010101,
    0xffff0100ffff0000, 0xffff0100ff00ff00, 0xffff0100ff0000ff, 0xffff0100ff000100,
    0xffff0100ff0100ff, 0xffff0100ff010000, 0xffff010000ffff00, 0xffff01000000ffff,
    0xffff01000000ff00, 0xffff010000000000, 0xffff01000001ff00, 0xffff0100000100ff,
    0xffff010000010100, 0xffff01000100ff00, 0xffff0100010000ff, 0xffff010001000001,
    0xffff010001000100, 0xffff010001010000, 0xffff0101ffffffff, 0xffff0101ffffff01,
    0xffff0101ffff01ff, 0xffff0101ffff0101, 0xffff0101ff000000, 0xffff0101ff01ffff,
    0xffff0101ff01ff01, 0xffff0101ff0101ff, 0xffff0101ff010101, 0xffff010100ff0000,
    0xffff01010000ff00, 0xffff010100000100, 0xffff01010001ff00, 0xffff010100010000,
    0xffff010101ffffff, 0xffff010101ffff01, 0xffff010101ff0000, 0xffff010101ff01ff,
    0xffff010101ff0101, 0xffff010101000000, 0xffff01010101ffff, 0xffff01010101ff01,
    0xffff0101010101ff, 0xffff010101010101, 0xff00ffffff00ffff, 0xff00ffffff00ff00,
    0xff00ffffff0000ff, 0xff00ffffff000100, 0xff00ffffff0100ff, 0xff00ffffff010000,
    0xff00ffff00ffff00, 0xff00ffff00ff00ff, 0xff00ffff0000ffff, 0xff00ffff00000000,
    0xff00ffff000001ff, 0xff00ffff0001ff00, 0xff00ffff000100ff, 0xff00ffff00010000,
    0xff00ffff00010100, 0xff00ffff0100ff00, 0xff00ffff010000ff, 0xff00ffff01000001,
    0xff00ffff0101ff00, 0xff00ffff01010000, 0xff00ff00ffffff00, 0xff00ff00ffff00ff,
    0xff00ff00ffff0001, 0xff00ff00ffff0100, 0xff00ff00ff00ffff, 0xff00ff00ff00ff01,
    0xff00ff00ff000000, 0xff00ff00ff0001ff, 0xff00ff00ff01ff00, 0xff00ff00ff0100ff,
    0xff00ff00ff010100, 0xff00ff0000ff0000, 0xff00ff0000ff0101, 0xff00ff000000ffff,
    0xff00ff000000ff00, 0xff00ff000000ff01, 0xff00ff00000000ff, 0xff00ff0000000000,
    0xff00ff0000000001, 0xff00ff0000000100, 0xff00ff000001ffff, 0xff00ff0000010000,
    0xff00ff0001ff00ff, 0xff00ff000100ff01, 0xff00ff0001000000, 0xff00ff000101ff00,
    0xff00ff00010100ff, 0xff00ff01ff00ff00, 0xff00ff01ff0000ff, 0xff00ff01ff000001,
    0xff00ff01ff010000, 0xff00ff0100ffffff, 0xff00ff0100ff0001, 0xff00ff0100ff0100,
    0xff00ff010000ff01, 0xff00ff0100000000, 0xff00ff01000001ff, 0xff00ff0100000101,
    0xff00ff01000100ff, 0xff00ff0100010001, 0xff00ff0101ff0000, 0xff00ff010100ff00,
    0xff00ff01010000ff, 0xff00ff0101000001, 0xff00ff0101010000, 0xff0000ffffffff00,
    0xff0000ffffff0001, 0xff0000ffffff0100, 0xff0000ffff0000ff, 0xff0000ffff000000,
    0xff0000ffff0001ff, 0xff0000ffff000100, 0xff0000ffff01ff00, 0xff0000ffff010001,
    0xff0000ff00ffff00, 0xff0000ff00ff0000, 0xff0000ff00ff0001, 0xff0000ff00ff01ff,
    0xff0000ff00ff0101, 0xff0000ff0000ff00, 0xff0000ff000000ff, 0xff0000ff00000000,
    0xff0000ff00000001, 0xff0000ff00000100, 0xff0000ff0001ff01, 0xff0000ff00010000,
    0xff0000ff000101ff, 0xff0000ff01ff00ff, 0xff0000ff01ff0100, 0xff0000ff0100ffff,
    0xff0000ff010000ff, 0xff0000ff01000000, 0xff0000ff010001ff, 0xff0000ff01000100,
    0xff0000ff01000101, 0xff0000ff0101ff00, 0xff0000ff010100ff, 0xff0000ff01010000,
    0xff0000ff01010100, 0xff000000ffffff01, 0xff000000ffff0000, 0xff000000ffff0101,
    0xff000000ff00ff00, 0xff000000ff0000ff, 0xff000000ff000000, 0xff000000ff000001,
    0xff000000ff000100, 0xff000000ff01ffff, 0xff000000ff01ff01, 0xff000000ff010000,
    0xff000000ff0101ff, 0xff000000ff010101, 0xff00000000ffff00, 0xff00000000ff00ff,
    0xff00000000ff0000, 0xff00000000ff0001, 0xff0000000000ff00, 0xff0000000000ff01,
    0xff000000000000ff, 0xff00000000000000, 0xff00000000000001, 0xff00000000000100,
    0xff00000000000101, 0xff0000000001ff00, 0xff000000000100ff, 0xff00000000010000,
    0xff00000000010001, 0xff00000000010100, 0xff00000001ffffff, 0xff00000001ffff01,
    0xff00000001ff00ff, 0xff00000001ff0000, 0xff00000001ff01ff, 0xff00000001ff0101,
    0xff0000000100ffff, 0xff0000000100ff00, 0xff000000010000ff, 0xff00000001000000,
    0xff00000001000001, 0xff00000001000100, 0xff00000001000101, 0xff0000000101ffff,
    0xff0000000101ff01, 0xff00000001010000, 0xff000001ffffff00, 0xff000001ffff00ff,
    0xff000001ffff0000, 0xff000001ffff0001, 0xff000001ff000000, 0xff000001ff000001,
    0xff000001ff0001ff, 0xff000001ff000101, 0xff000001ff01ff00, 0xff000001ff010001,
    0xff00000100ffffff, 0xff00000100ffff01, 0xff00000100ff00ff, 0xff00000100ff0000,
    0xff00000100ff01ff, 0xff00000100ff0101, 0xff0000010000ff00, 0xff00000100000000,
    0xff00000100000001, 0xff000001000001ff, 0xff00000100000100, 0xff0000010001ff00,
    0xff000001000100ff, 0xff00000100010000, 0xff000001000101ff, 0xff00000100010100,
    0xff00000100010101, 0xff00000101ff0001, 0xff00000101ff0101, 0xff0000010100ff01,
    0xff00000101000000, 0xff000001010100ff, 0xff00000101010100, 0xff0001ffff00ff00,
    0xff0001ffff000001, 0xff0001ffff010000, 0xff0001ff00ffff00, 0xff0001ff00ff00ff,
    0xff0001ff00ff0001, 0xff0001ff00ff0100, 0xff0001ff0000ffff, 0xff0001ff00000000,
    0xff0001ff000001ff, 0xff0001ff00000101, 0xff0001ff0001ffff, 0xff0001ff0001ff00,
    0xff0001ff000100ff, 0xff0001ff00010001, 0xff0001ff00010100, 0xff0001ff01ff0000,
    0xff0001ff0100ff00, 0xff0001ff010000ff, 0xff0001ff01010000, 0xff000100ff00ffff,
    0xff000100ff00ff01, 0xff000100ff000000, 0xff000100ff000101, 0xff000100ff01ff00,
    0xff000100ff010000, 0xff00010000ffff01, 0xff00010000ff00ff, 0xff00010000ff0000,
    0xff00010000ff01ff, 0xff0001000000ff00, 0xff000100000000ff, 0xff00010000000000,
    0xff00010000000001, 0xff00010000000100, 0xff00010000000101, 0xff0001000001ffff,
    0xff00010000010000, 0xff00010000010101, 0xff00010001ff0100, 0xff0001000100ff00,
    0xff0001000100ff01, 0xff00010001000000, 0xff000100010001ff, 0xff0001000101ff00,
    0xff00010001010001, 0xff00010001010100, 0xff000101ffff0100, 0xff000101ff000001,
    0xff000101ff0100ff, 0xff000101ff010001, 0xff00010100ff00ff, 0xff00010100ff0001,
    0xff00010100ff0100, 0xff0001010000ffff, 0xff0001010000ff01, 0xff00010100000000,
    0xff000101000001ff, 0xff0001010001ff00, 0xff00010100010001, 0xff00010100010100,
    0xff00010101ff0000, 0xff0001010100ff00, 0xff00010101000001, 0xff00010101000101,
    0xff01ffffffffffff, 0xff01ffffffffff01, 0xff01ffffffff01ff, 0xff01ffffffff0101,
    0xff01ffffff000000, 0xff01ffffff01ffff, 0xff01ffffff01ff01, 0xff01ffffff010000,
    0xff01ffffff0101ff, 0xff01ffffff010101, 0xff01ffff00ff0000, 0xff01ffff0000ff00,
    0xff01ffff00000100, 0xff01ffff0001ff00, 0xff01ffff00010000, 0xff01ffff01ffffff,
    0xff01ffff01ffff01, 0xff01ffff01ff01ff, 0xff01ffff01ff0101, 0xff01ffff01000000,
    0xff01ffff0101ffff, 0xff01ffff0101ff01, 0xff01ffff01010000, 0xff01ffff010101ff,
    0xff01ffff01010101, 0xff01ff00ffff0000, 0xff01ff00ff00ff00, 0xff01ff00ff0000ff,
    0xff01ff00ff000100, 0xff01ff00ff010000, 0xff01ff0000ffff01, 0xff01ff0000ff00ff,
    0xff01ff0000ff0100, 0xff01ff0000000000, 0xff01ff00000001ff, 0xff01ff0000000101,
    0xff01ff000001ff00, 0xff01ff00000100ff, 0xff01ff0000010000, 0xff01ff0000010001,
    0xff01ff0001ff0000, 0xff01ff000100ffff, 0xff01ff0001000001, 0xff01ff0001000100,
    0xff01ff0001010000, 0xff01ff01ffffff00, 0xff01ff01ffff01ff, 0xff01ff01ffff0101,
    0xff01ff01ff00ff00, 0xff01ff01ff000000, 0xff01ff01ff01ffff, 0xff01ff01ff01ff01,
    0xff01ff01ff0101ff, 0xff01ff01ff010101, 0xff01ff0100ff0000, 0xff01ff010000ff00,
    0xff01ff0100000001, 0xff01ff0100000100, 0xff01ff0100010000, 0xff01ff0101ffff00,
    0xff01ff0101ff01ff, 0xff01ff0101ff0101, 0xff01ff010100ff00, 0xff01ff0101000000,
    0xff01ff010101ffff, 0xff01ff010101ff01, 0xff01ff01010101ff, 0xff01ff0101010101,
    0xff0100ffffff0000, 0xff0100ffff0000ff, 0xff0100ffff000001, 0xff0100ffff000100,
    0xff0100ffff010000, 0xff0100ff00ff00ff, 0xff0100ff00ff0000, 0xff0100ff00ff0001,
    0xff0100ff00ff0100, 0xff0100ff0000ff01, 0xff0100ff00000000, 0xff0100ff000001ff,
    0xff0100ff00000101, 0xff0100ff00010001, 0xff0100ff01ff0000, 0xff0100ff0100ff00,
    0xff0100ff010000ff, 0xff0100ff01000100, 0xff0100ff0101ff00, 0xff0100ff01010000,
    0xff010000ffff0100, 0xff010000ff000000, 0xff010000ff01ff00, 0xff010000ff010100,
    0xff01000000ffffff, 0xff01000000ff0000, 0xff01000000ff01ff, 0xff0100000000ff00,
    0xff010000000000ff, 0xff01000000000000, 0xff01000000000100, 0xff0100000001ff01,
    0xff01000000010000, 0xff010000000101ff, 0xff01000001ff0100, 0xff0100000100ffff,
    0xff010000010000ff, 0xff01000001000000, 0xff010000010001ff, 0xff01000001000101,
    0xff0100000101ff00, 0xff010000010100ff, 0xff01000001010001, 0xff01000001010100,
    0xff010001ffff0000, 0xff010001ff00ffff, 0xff010001ff00ff01, 0xff010001ff000100,
    0xff010001ff010000, 0xff01000100ffff00, 0xff01000100ff0100, 0xff01000100000000,
    0xff0100010001ffff, 0xff0100010001ff00, 0xff01000100010100, 0xff01000101ff00ff,
    0xff01000101ff0001, 0xff0100010100ffff, 0xff01000101000101, 0xff0101ffffffffff,
    0xff0101ffffffff01, 0xff0101ffffff01ff, 0xff0101ffffff0101, 0xff0101ffff000000,
    0xff0101ffff01ffff, 0xff0101ffff01ff01, 0xff0101ffff0101ff, 0xff0101ffff010101,
    0xff0101ff00ff0000, 0xff0101ff0000ff00, 0xff0101ff000000ff, 0xff0101ff00010000,
    0xff0101ff01ffffff, 0xff0101ff01ffff01, 0xff0101ff01ff01ff, 0xff0101ff01ff0101,
    0xff0101ff0101ffff, 0xff0101ff0101ff01, 0xff0101ff010101ff, 0xff0101ff01010101,
    0xff010100ffff0100, 0xff010100ff00ff00, 0xff010100ff0000ff, 0xff010100ff000100,
    0xff010100ff010000, 0xff01010000ff0001, 0xff01010000ff0100, 0xff0101000000ff01,
    0xff01010000000000, 0xff0101000001ff00, 0xff010100000100ff, 0xff01010000010001,
    0xff01010000010100, 0xff01010001ff0000, 0xff0101000100ffff, 0xff01010001000001,
    0xff01010001000100, 0xff010100010100ff, 0xff01010001010000, 0xff010101ffffffff,
    0xff010101ffffff01, 0xff010101ffff01ff, 0xff010101ffff0101, 0xff010101ff01ffff,
    0xff010101ff01ff01, 0xff010101ff0101ff, 0xff010101ff010101, 0xff01010100ff0000,
    0xff0101010000ff00, 0xff01010100000001, 0xff01010100000100, 0xff01010100010000,
    0xff01010101ffffff, 0xff01010101ffff01, 0xff01010101ff01ff, 0xff01010101ff0101,
    0xff01010101000000, 0xff0101010101ffff, 0xff0101010101ff01, 0xff010101010101ff,
    0xff01010101010101, 0x00ffffffffff0000, 0x00ffffffff00ff00, 0x00ffffffff000001,
    0x00ffffffff010000, 0x00ffffff00ff0100, 0x00ffffff0000ff01, 0x00ffffff00000000,
    0x00ffffff000001ff, 0x00ffffff00000101, 0x00ffffff0001ff00, 0x00ffffff000100ff,
    0x00ffffff00010001, 0x00ffffff010000ff, 0x00ffffff01000100, 0x00ffffff0101ff00,
    0x00ffffff01010001, 0x00ffff00ffffffff, 0x00ffff00ffffff00, 0x00ffff00ffff00ff,
    0x00ffff00ffff0001, 0x00ffff00ffff0100, 0x00ffff00ff00ff01, 0x00ffff00ff000000,
    0x00ffff00ff000001, 0x00ffff00ff0001ff, 0x00ffff00ff000101, 0x00ffff00ff01ff00,
    0x00ffff00ff010001, 0x00ffff00ff010100, 0x00ffff0000ff0000, 0x00ffff0000ff01ff,
    0x00ffff0000ff0101, 0x00ffff000000ff00, 0x00ffff00000000ff, 0x00ffff0000000000,
    0x00ffff0000000001, 0x00ffff0000000100, 0x00ffff0000000101, 0x00ffff0000010000,
    0x00ffff00000101ff, 0x00ffff0000010101, 0x00ffff0001ffff00, 0x00ffff0001ff00ff,
    0x00ffff0001ff0001, 0x00ffff000100ffff, 0x00ffff000100ff01, 0x00ffff0001000000,
    0x00ffff000101ffff, 0x00ffff000101ff00, 0x00ffff000101ff01, 0x00ffff01ffff0000,
    0x00ffff01ff00ff00, 0x00ffff01ff0000ff, 0x00ffff01ff000001, 0x00ffff01ff010000,
    0x00ffff0100ffff00, 0x00ffff010000ff01, 0x00ffff0100000000, 0x00ffff0100000101,
    0x00ffff01000100ff, 0x00ffff0100010100, 0x00ffff0101ff0100, 0x00ffff01010000ff,
    0x00ffff0101010000, 0x00ff00ffffffff00, 0x00ff00ffff000000, 0x00ff00ffff000100,
    0x00ff00ffff010100, 0x00ff00ff00ff0000, 0x00ff00ff00ff01ff, 0x00ff00ff00ff0101,
    0x00ff00ff0000ff00, 0x00ff00ff000000ff, 0x00ff00ff00000000, 0x00ff00ff00000001,
    0x00ff00ff0001ff00, 0x00ff00ff0001ff01, 0x00ff00ff00010000, 0x00ff00ff000101ff,
    0x00ff00ff00010101, 0x00ff00ff01ffff00, 0x00ff00ff01ff0001, 0x00ff00ff01ff0100,
    0x00ff00ff0100ffff, 0x00ff00ff0100ff01, 0x00ff00ff01000000, 0x00ff00ff0101ffff,
    0x00ff00ff0101ff00, 0x00ff00ff01010100, 0x00ff0000ffffff00, 0x00ff0000ffffff01,
    0x00ff0000ffff0000, 0x00ff0000ffff0101, 0x00ff0000ff00ff00, 0x00ff0000ff0000ff,
    0x00ff0000ff000000, 0x00ff0000ff000001, 0x00ff0000ff000100, 0x00ff0000ff01ffff,
    0x00ff0000ff010000, 0x00ff0000ff010101, 0x00ff000000ffff00, 0x00ff000000ff00ff,
    0x00ff000000ff0000, 0x00ff000000ff0001, 0x00ff000000ff0100, 0x00ff00000000ffff,
    0x00ff00000000ff00, 0x00ff0000000000ff, 0x00ff000000000000, 0x00ff000000000001,
    0x00ff0000000001ff, 0x00ff000000000100, 0x00ff00000001ff00, 0x00ff0000000100ff,
    0x00ff000000010000, 0x00ff000000010001, 0x00ff000000010100, 0x00ff000001ffff01,
    0x00ff000001ff00ff, 0x00ff000001ff0000, 0x00ff000001ff01ff, 0x00ff00000100ff00,
    0x00ff0000010000ff, 0x00ff000001000000, 0x00ff000001000001, 0x00ff000001000100,
    0x00ff000001000101, 0x00ff000001010000, 0x00ff0000010101ff, 0x00ff000001010101,
    0x00ff0001ffffff00, 0x00ff0001ffff0000, 0x00ff0001ffff0100, 0x00ff0001ff0000ff,
    0x00ff0001ff000000, 0x00ff0001ff0001ff, 0x00ff0001ff000101, 0x00ff0001ff01ff00,
    0x00ff0001ff0100ff, 0x00ff0001ff010100, 0x00ff000100ffffff, 0x00ff000100ffff01,
    0x00ff000100ff0000, 0x00ff000100ff01ff, 0x00ff00010000ffff, 0x00ff00010000ff00,
    0x00ff00010000ff01, 0x00ff000100000000, 0x00ff000100000001, 0x00ff000100000100,
    0x00ff00010001ff01, 0x00ff000100010000, 0x00ff0001000101ff, 0x00ff000101ffff00,
    0x00ff000101ff0000, 0x00ff000101ff0101, 0x00ff0001010000ff, 0x00ff000101000000,
    0x00ff00010101ff00, 0x00ff0001010100ff, 0x00ff000101010001, 0x00ff01ffffff0000,
    0x00ff01ffff00ff00, 0x00ff01ffff000000, 0x00ff01ffff000101, 0x00ff01ffff010000,
    0x00ff01ff00ffff01, 0x00ff01ff00ff0100, 0x00ff01ff0000ffff, 0x00ff01ff00000000,
    0x00ff01ff000001ff, 0x00ff01ff0001ff00, 0x00ff01ff000100ff, 0x00ff01ff00010001,
    0x00ff01ff00010100, 0x00ff01ff01ff0000, 0x00ff01ff0100ff00, 0x00ff01ff010000ff,
    0x00ff01ff01000001, 0x00ff01ff01000100, 0x00ff01ff01010000, 0x00ff0100ffffff00,
    0x00ff0100ffff0000, 0x00ff0100ffff0001, 0x00ff0100ffff0101, 0x00ff0100ff00ffff,
    0x00ff0100ff0000ff, 0x00ff0100ff000000, 0x00ff0100ff0001ff, 0x00ff0100ff01ff00,
    0x00ff0100ff0100ff, 0x00ff0100ff010001, 0x00ff010000ffffff, 0x00ff010000ff0000,
    0x00ff010000ff0101, 0x00ff01000000ff00, 0x00ff01000000ff01, 0x00ff0100000000ff,
    0x00ff010000000000, 0x00ff010000000001, 0x00ff010000000100, 0x00ff01000001ffff,
    0x00ff01000001ff01, 0x00ff010000010000, 0x00ff010000010001, 0x00ff010000010101,
    0x00ff010001ff0001, 0x00ff010001ff0100, 0x00ff01000100ff01, 0x00ff010001000000,
    0x00ff010001000001, 0x00ff0100010001ff, 0x00ff01000101ff00, 0x00ff0100010100ff,
    0x00ff010001010001, 0x00ff010001010100, 0x00ff0101ff000001, 0x00ff010100ff00ff,
    0x00ff010100ff0001, 0x00ff010100ff0100, 0x00ff010100000000, 0x00ff0101000001ff,
    0x00ff010100000101, 0x00ff0101000100ff, 0x00ff010100010100, 0x00ff0101010000ff,
    0x00ff010101010000, 0x0000ffffffffff00, 0x0000ffffffff00ff, 0x0000ffffffff0000,
    0x0000ffffffff0001, 0x0000ffffffff0100, 0x0000ffffff00ff01, 0x0000ffffff000000,
    0x0000ffffff000101, 0x0000ffffff01ff00, 0x0000ffffff0100ff, 0x0000ffffff010100,
    0x0000ffff00ffffff, 0x0000ffff00ff0000, 0x0000ffff00ff01ff, 0x0000ffff0000ff00,
    0x0000ffff000000ff, 0x0000ffff00000000, 0x0000ffff00000001, 0x0000ffff00000100,
    0x0000ffff00010000, 0x0000ffff000101ff, 0x0000ffff01ff0001, 0x0000ffff01ff0100,
    0x0000ffff01000000, 0x0000ffff010001ff, 0x0000ffff0101ffff, 0x0000ffff0101ff00,
    0x0000ffff01010001, 0x0000ffff01010100, 0x0000ff00ffff0000, 0x0000ff00ffff01ff,
    0x0000ff00ffff0100, 0x0000ff00ffff0101, 0x0000ff00ff00ff00, 0x0000ff00ff0000ff,
    0x0000ff00ff000000, 0x0000ff00ff000001, 0x0000ff00ff0001ff, 0x0000ff00ff000100,
    0x0000ff00ff01ffff, 0x0000ff00ff010000, 0x0000ff00ff010001, 0x0000ff00ff0101ff,
    0x0000ff00ff010101, 0x0000ff0000ffff00, 0x0000ff0000ff00ff, 0x0000ff0000ff0000,
    0x0000ff0000ff0001, 0x0000ff0000ff0100, 0x0000ff000000ffff, 0x0000ff000000ff00,
    0x0000ff000000ff01, 0x0000ff00000000ff, 0x0000ff0000000000, 0x0000ff0000000001,
    0x0000ff00000001ff, 0x0000ff0000000100, 0x0000ff0000000101, 0x0000ff000001ff00,
    0x0000ff00000100ff, 0x0000ff0000010000, 0x0000ff0000010001, 0x0000ff0000010100,
    0x0000ff0001ffff01, 0x0000ff0001ff0000, 0x0000ff000100ff00, 0x0000ff00010000ff,
    0x0000ff0001000000, 0x0000ff0001000001, 0x0000ff0001000100, 0x0000ff000101ffff,
    0x0000ff0001010000, 0x0000ff0001010101, 0x0000ff01ffffff00, 0x0000ff01ffff0001,
    0x0000ff01ff00ff01, 0x0000ff01ff000000, 0x0000ff01ff000101, 0x0000ff01ff01ff00,
    0x0000ff01ff0100ff, 0x0000ff0100ffff01, 0x0000ff0100ff0000, 0x0000ff0100ff0101,
    0x0000ff010000ff00, 0x0000ff01000000ff, 0x0000ff0100000000, 0x0000ff0100000001,
    0x0000ff0100000100, 0x0000ff010001ff01, 0x0000ff0100010000, 0x0000ff0101ff0000,
    0x0000ff010100ffff, 0x0000ff010100ff01, 0x0000ff0101000000, 0x0000ff0101000100,
    0x0000ff0101000101, 0x0000ff01010100ff, 0x000000ffffff00ff, 0x000000ffffff0000,
    0x000000ffff00ff00, 0x000000ffff0000ff, 0x000000ffff000000, 0x000000ffff000001,
    0x000000ffff0001ff, 0x000000ffff000100, 0x000000ffff01ff00, 0x000000ffff010000,
    0x000000ffff0101ff, 0x000000ffff010101, 0x000000ff00ffff00, 0x000000ff00ff00ff,
    0x000000ff00ff0000, 0x000000ff00ff0001, 0x000000ff00ff0100, 0x000000ff00ff0101,
    0x000000ff0000ffff, 0x000000ff0000ff00, 0x000000ff000000ff, 0x000000ff00000000,
    0x000000ff00000001, 0x000000ff000001ff, 0x000000ff00000100, 0x000000ff00000101,
    0x000000ff0001ff00, 0x000000ff0001ff01, 0x000000ff000100ff, 0x000000ff00010000,
    0x000000ff00010001, 0x000000ff00010100, 0x000000ff01ffffff, 0x000000ff01ff01ff,
    0x000000ff01ff0101, 0x000000ff0100ff00, 0x000000ff010000ff, 0x000000ff01000000,
    0x000000ff01000001, 0x000000ff01000100, 0x000000ff0101ff00, 0x000000ff010100ff,
    0x000000ff01010000, 0x000000ff01010101, 0x00000000ffffff00, 0x00000000ffffff01,
    0x00000000ffff00ff, 0x00000000ffff0000, 0x00000000ffff0001, 0x00000000ffff0100,
    0x00000000ff00ffff, 0x00000000ff00ff00, 0x00000000ff00ff01, 0x00000000ff0000ff,
    0x00000000ff000000, 0x00000000ff000001, 0x00000000ff000100, 0x00000000ff000101,
    0x00000000ff01ff00, 0x00000000ff0100ff, 0x00000000ff010000, 0x00000000ff010001,
    0x00000000ff010100, 0x0000000000ffffff, 0x0000000000ffff00, 0x0000000000ffff01,
    0x0000000000ff00ff, 0x0000000000ff0000, 0x0000000000ff0001, 0x0000000000ff01ff,
    0x0000000000ff0100, 0x000000000000ffff, 0x000000000000ff00, 0x000000000000ff01,
    0x00000000000000ff, 0x0000000000000000, 0x0000000000000001, 0x00000000000001ff,
    0x0000000000000100, 0x0000000000000101, 0x000000000001ffff, 0x000000000001ff00,
    0x00000000000100ff, 0x0000000000010000, 0x0000000000010001, 0x00000000000101ff,
    0x0000000000010100, 0x0000000000010101, 0x0000000001ffff00, 0x0000000001ff00ff,
    0x0000000001ff0000, 0x0000000001ff0100, 0x0000000001ff0101, 0x000000000100ffff,
    0x000000000100ff00, 0x00000000010000ff, 0x0000000001000000, 0x0000000001000001,
    0x00000000010001ff, 0x0000000001000100, 0x000000000101ff00, 0x00000000010100ff,
    0x0000000001010000, 0x0000000001010001, 0x0000000001010100, 0x00000001ffffffff,
    0x00000001ffffff00, 0x00000001ffffff01, 0x00000001ffff00ff, 0x00000001ffff0001,
    0x00000001ffff01ff, 0x00000001ffff0100, 0x00000001ff00ff00, 0x00000001ff0000ff,
    0x00000001ff000000, 0x00000001ff0001ff, 0x00000001ff000100, 0x00000001ff01ffff,
    0x00000001ff01ff00, 0x00000001ff01ff01, 0x00000001ff0100ff, 0x00000001ff010000,
    0x00000001ff010001, 0x00000001ff0101ff, 0x00000001ff010100, 0x0000000100ffff00,
    0x0000000100ff0000, 0x0000000100ff0001, 0x0000000100ff01ff, 0x0000000100ff0100,
    0x0000000100ff0101, 0x000000010000ffff, 0x000000010000ff00, 0x000000010000ff01,
    0x00000001000000ff, 0x0000000100000000, 0x0000000100000001, 0x00000001000001ff,
    0x0000000100000100, 0x0000000100000101, 0x000000010001ff00, 0x00000001000100ff,
    0x0000000100010000, 0x0000000100010100, 0x0000000101ffff01, 0x0000000101ff0000,
    0x0000000101ff0001, 0x0000000101ff01ff, 0x0000000101ff0100, 0x0000000101ff0101,
    0x000000010100ff00, 0x0000000101000000, 0x0000000101000101, 0x000000010101ff01,
    0x0000000101010000, 0x0000000101010001, 0x00000001010101ff, 0x0000000101010100,
    0x000001ffffff00ff, 0x000001ffffff0000, 0x000001ffffff0001, 0x000001ffffff0100,
    0x000001ffff00ffff, 0x000001ffff000000, 0x000001ffff0001ff, 0x000001ffff01ff00,
    0x000001ffff010101, 0x000001ff00ff0000, 0x000001ff00ff01ff, 0x000001ff00ff0101,
    0x000001ff0000ff00, 0x000001ff000000ff, 0x000001ff00000000, 0x000001ff00000001,
    0x000001ff000001ff, 0x000001ff00000100, 0x000001ff0001ffff, 0x000001ff0001ff01,
    0x000001ff000100ff, 0x000001ff00010000, 0x000001ff01ffff01, 0x000001ff01ff0100,
    0x000001ff0100ffff, 0x000001ff0100ff01, 0x000001ff01000000, 0x000001ff010001ff,
    0x000001ff0101ff00, 0x000001ff01010100, 0x00000100ffffff00, 0x00000100ffffff01,
    0x00000100ffff0000, 0x00000100ffff0101, 0x00000100ff00ff00, 0x00000100ff0000ff,
    0x00000100ff000000, 0x00000100ff000001, 0x00000100ff000100, 0x00000100ff010000,
    0x0000010000ffff00, 0x0000010000ff00ff, 0x0000010000ff0000, 0x0000010000ff0001,
    0x0000010000ff0100, 0x000001000000ffff, 0x000001000000ff00, 0x000001000000ff01,
    0x00000100000000ff, 0x0000010000000000, 0x0000010000000001, 0x00000100000001ff,
    0x0000010000000100, 0x0000010000000101, 0x000001000001ff00, 0x00000100000100ff,
    0x0000010000010000, 0x0000010000010001, 0x0000010000010100, 0x0000010001ffff00,
    0x0000010001ff0000, 0x0000010001ff0100, 0x000001000100ff00, 0x00000100010000ff,
    0x0000010001000000, 0x0000010001000001, 0x00000100010001ff, 0x0000010001000100,
    0x0000010001010000, 0x00000101ffff00ff, 0x00000101ffff01ff, 0x00000101ff000000,
    0x00000101ff000101, 0x00000101ff01ffff, 0x00000101ff010000, 0x00000101ff010001,
    0x00000101ff010100, 0x0000010100ff0000, 0x0000010100ff01ff, 0x0000010100ff0100,
    0x000001010000ff00, 0x0000010100000000, 0x0000010100000001, 0x00000101000001ff,
    0x0000010100000100, 0x000001010001ff01, 0x0000010100010000, 0x00000101000101ff,
    0x0000010100010101, 0x0000010101ffff00, 0x0000010101ff0101, 0x000001010100ff01,
    0x0000010101000000, 0x0000010101000001, 0x00000101010001ff, 0x0000010101000101,
    0x000001010101ff00, 0x0001ffffffff0000, 0x0001ffffff0000ff, 0x0001ffffff000001,
    0x0001ffffff000100, 0x0001ffffff010000, 0x0001ffff00ff00ff, 0x0001ffff0000ffff,
    0x0001ffff00000000, 0x0001ffff00000001, 0x0001ffff000001ff, 0x0001ffff00000101,
    0x0001ffff0001ff00, 0x0001ffff000100ff, 0x0001ffff00010001, 0x0001ffff00010100,
    0x0001ffff01ffff00, 0x0001ffff01000001, 0x0001ffff01010000, 0x0001ff00ffffff00,
    0x0001ff00ffff00ff, 0x0001ff00ffff0001, 0x0001ff00ffff0100, 0x0001ff00ff00ff01,
    0x0001ff00ff000000, 0x0001ff00ff01ff00, 0x0001ff00ff01ff01, 0x0001ff00ff010001,
    0x0001ff00ff010100, 0x0001ff0000ff0000, 0x0001ff0000ff0100, 0x0001ff000000ff00,
    0x0001ff0000000000, 0x0001ff0000000001, 0x0001ff0000000100, 0x0001ff0000010000,
    0x0001ff0000010001, 0x0001ff0000010101, 0x0001ff0001ff00ff, 0x0001ff0001ff0101,
    0x0001ff000100ff01, 0x0001ff0001000000, 0x0001ff000101ff00, 0x0001ff0001010001,
    0x0001ff0001010100, 0x0001ff01ff00ff00, 0x0001ff01ff000001, 0x0001ff01ff000100,
    0x0001ff0100ffffff, 0x0001ff0100ffff00, 0x0001ff0100ff0001, 0x0001ff0100000000,
    0x0001ff0100000001, 0x0001ff01000001ff, 0x0001ff010001ffff, 0x0001ff0101ff0000,
    0x0001ff010100ff00, 0x0001ff0101000001, 0x0001ff0101010000, 0x000100ffff00ff00,
    0x000100ffff00ff01, 0x000100ffff000000, 0x000100ffff000001, 0x000100ffff000101,
    0x000100ffff01ff00, 0x000100ffff010001, 0x000100ffff010100, 0x000100ff00ffffff,
    0x000100ff00ffff01, 0x000100ff00ff0000, 0x000100ff00ff01ff, 0x000100ff00ff0101,
    0x000100ff0000ff00, 0x000100ff000000ff, 0x000100ff00000000, 0x000100ff00000001,
    0x000100ff00000100, 0x000100ff00000101, 0x000100ff0001ffff, 0x000100ff0001ff01,
    0x000100ff00010000, 0x000100ff01ff00ff, 0x000100ff01ff0000, 0x000100ff01ff0100,
    0x000100ff0100ffff, 0x000100ff0100ff01, 0x000100ff010000ff, 0x000100ff01000000,
    0x000100ff01000001, 0x000100ff010001ff, 0x000100ff01000101, 0x000100ff0101ff00,
    0x000100ff010100ff, 0x000100ff01010100, 0x00010000ffff0000, 0x00010000ffff01ff,
    0x00010000ffff0101, 0x00010000ff00ff00, 0x00010000ff000000, 0x00010000ff000001,
    0x00010000ff000100, 0x0001000000ff00ff, 0x0001000000ff0000, 0x0001000000ff0001,
    0x0001000000ff0100, 0x000100000000ffff, 0x000100000000ff00, 0x00010000000000ff,
    0x0001000000000000, 0x0001000000000001, 0x0001000000000100, 0x000100000001ff00,
    0x00010000000100ff, 0x0001000000010000, 0x0001000000010001, 0x0001000000010100,
    0x0001000001ff0001, 0x0001000001ff0100, 0x0001000001ff0101, 0x000100000100ff00,
    0x0001000001000000, 0x0001000001000001, 0x0001000001000100, 0x0001000001000101,
    0x000100000101ff01, 0x0001000001010000, 0x0001000001010001, 0x00010000010101ff,
    0x00010001ffffff01, 0x00010001ffff0100, 0x00010001ff000000, 0x00010001ff01ffff,
    0x00010001ff010001, 0x00010001ff0101ff, 0x00010001ff010100, 0x0001000100ffffff,
    0x0001000100ff0000, 0x0001000100ff01ff, 0x0001000100ff0101, 0x000100010000ff00,
    0x00010001000000ff, 0x0001000100000000, 0x0001000100000001, 0x00010001000001ff,
    0x0001000100000101, 0x000100010001ffff, 0x0001000100010000, 0x00010001000101ff,
    0x0001000101ffffff, 0x0001000101ffff01, 0x0001000101ff0000, 0x0001000101ff0101,
    0x00010001010000ff, 0x0001000101000001, 0x00010001010001ff, 0x0001000101000100,
    0x000100010101ffff, 0x00010001010100ff, 0x0001000101010001, 0x0001000101010101,
    0x000101ffff000001, 0x000101ffff000100, 0x000101ffff010000, 0x000101ff00ffff00,
    0x000101ff0000ff01, 0x000101ff00000000, 0x000101ff00000101, 0x000101ff0001ff00,
    0x000101ff00010100, 0x000101ff01ff0000, 0x000101ff0100ff00, 0x000101ff010001ff,
    0x000101ff01010001, 0x00010100ffffff00, 0x00010100ffff00ff, 0x00010100ff00ffff,
    0x00010100ff000000, 0x00010100ff01ff00, 0x00010100ff0100ff, 0x00010100ff010001,
    0x00010100ff010100, 0x0001010000ffffff, 0x0001010000ffff00, 0x0001010000ff0000,
    0x0001010000ff0001, 0x0001010000ff01ff, 0x000101000000ff00, 0x00010100000000ff,
    0x0001010000000000, 0x0001010000000001, 0x0001010000000100, 0x000101000001ffff,
    0x0001010000010000, 0x0001010000010101, 0x0001010001ffff01, 0x0001010001ff00ff,
    0x0001010001ff0101, 0x0001010001000000, 0x000101000101ff00, 0x00010100010100ff,
    0x0001010001010000, 0x0001010001010100, 0x00010101ff00ff00, 0x00010101ff000001,
    0x00010101ff0001ff, 0x0001010100ffff00, 0x0001010100ff00ff, 0x0001010100ff0100,
    0x000101010000ffff, 0x0001010100000000, 0x00010101000001ff, 0x0001010100000101,
    0x00010101000100ff, 0x0001010100010000, 0x0001010100010100, 0x0001010101ff0001,
    0x00010101010000ff, 0x00010101010001ff, 0x0001010101000101, 0x0001010101010001,
    0x01ffffffffffffff, 0x01ffffffffffff01, 0x01ffffffffff01ff, 0x01ffffffffff0101,
    0x01ffffffff01ffff, 0x01ffffffff01ff01, 0x01ffffffff0101ff, 0x01ffffffff010101,
    0x01ffffff00ff0000, 0x01ffffff0000ffff, 0x01ffffff0000ff00, 0x01ffffff000000ff,
    0x01ffffff00000001, 0x01ffffff00000100, 0x01ffffff00010000, 0x01ffffff01ffffff,
    0x01ffffff01ffff01, 0x01ffffff01ff01ff, 0x01ffffff01ff0101, 0x01ffffff01000000,
    0x01ffffff0101ffff, 0x01ffffff0101ff01, 0x01ffffff010101ff, 0x01ffffff01010101,
    0x01ffff00ffff0000, 0x01ffff00ff00ff00, 0x01ffff00ff0000ff, 0x01ffff00ff000001,
    0x01ffff00ff000100, 0x01ffff00ff010000, 0x01ffff0000ffff00, 0x01ffff0000ff00ff,
    0x01ffff0000ff0100, 0x01ffff000000ffff, 0x01ffff000000ff01, 0x01ffff0000000000,
    0x01ffff0000000001, 0x01ffff00000001ff, 0x01ffff0000000100, 0x01ffff00000100ff,
    0x01ffff0000010001, 0x01ffff0000010100, 0x01ffff0001ff0000, 0x01ffff0001ff0100,
    0x01ffff00010000ff, 0x01ffff0001000001, 0x01ffff0001000100, 0x01ffff0001010000,
    0x01ffff01ffffffff, 0x01ffff01ffffff01, 0x01ffff01ffff01ff, 0x01ffff01ffff0101,
    0x01ffff01ff000000, 0x01ffff01ff01ffff, 0x01ffff01ff01ff01, 0x01ffff01ff0101ff,
    0x01ffff01ff010101, 0x01ffff010000ff00, 0x01ffff01000000ff, 0x01ffff0100000100,
    0x01ffff0100010000, 0x01ffff0101ffffff, 0x01ffff0101ffff01, 0x01ffff0101ff01ff,
    0x01ffff0101ff0101, 0x01ffff0101000000, 0x01ffff010101ffff, 0x01ffff010101ff01,
    0x01ffff01010101ff, 0x01ffff0101010101, 0x01ff00ffff0000ff, 0x01ff00ffff000100,
    0x01ff00ff00ffff00, 0x01ff00ff00ff00ff, 0x01ff00ff0000ff00, 0x01ff00ff00000000,
    0x01ff00ff00000101, 0x01ff00ff0001ff00, 0x01ff00ff000100ff, 0x01ff00ff00010100,
    0x01ff00ff010000ff, 0x01ff00ff01000100, 0x01ff0000ffffff00, 0x01ff0000ffff0100,
    0x01ff0000ff00ff01, 0x01ff0000ff000000, 0x01ff0000ff000101, 0x01ff0000ff010001,
    0x01ff0000ff010100, 0x01ff000000ffffff, 0x01ff000000ffff00, 0x01ff000000ff0000,
    0x01ff000000ff01ff, 0x01ff00000000ff00, 0x01ff0000000000ff, 0x01ff000000000000,
    0x01ff000000000001, 0x01ff000000000100, 0x01ff000000000101, 0x01ff000000010000,
    0x01ff000000010001, 0x01ff0000000101ff, 0x01ff000000010101, 0x01ff000001ffff00,
    0x01ff000001ff00ff, 0x01ff000001ff0001, 0x01ff000001ff0100, 0x01ff00000100ffff,
    0x01ff00000100ff01, 0x01ff000001000000, 0x01ff0000010001ff, 0x01ff000001010001,
    0x01ff0001ff00ff00, 0x01ff0001ff000001, 0x01ff0001ff000100, 0x01ff0001ff010000,
    0x01ff000100ffff00, 0x01ff000100ff00ff, 0x01ff000100ff0100, 0x01ff000100ff0101,
    0x01ff00010000ffff, 0x01ff000100000000, 0x01ff000100000100, 0x01ff000100000101,
    0x01ff00010001ff00, 0x01ff000100010001, 0x01ff000100010101, 0x01ff000101ff0000,
    0x01ff00010100ff00, 0x01ff000101000101, 0x01ff0001010100ff, 0x01ff01ffffffffff,
    0x01ff01ffffffff01, 0x01ff01ffffff01ff, 0x01ff01ffffff0101, 0x01ff01ffff000000,
    0x01ff01ffff01ffff, 0x01ff01ffff01ff01, 0x01ff01ffff0101ff, 0x01ff01ffff010101,
    0x01ff01ff00ffff00, 0x01ff01ff00ff0000, 0x01ff01ff0000ff00, 0x01ff01ff000000ff,
    0x01ff01ff00000100, 0x01ff01ff00010000, 0x01ff01ff00010100, 0x01ff01ff01ffffff,
    0x01ff01ff01ffff01, 0x01ff01ff01ff01ff, 0x01ff01ff01ff0101, 0x01ff01ff01000000,
    0x01ff01ff0101ffff, 0x01ff01ff0101ff01, 0x01ff01ff010101ff, 0x01ff01ff01010101,
    0x01ff0100ffff0000, 0x01ff0100ffff0001, 0x01ff0100ff00ff00, 0x01ff0100ff0000ff,
    0x01ff0100ff000001, 0x01ff0100ff010000, 0x01ff010000ffff00, 0x01ff010000ff00ff,
    0x01ff010000ff0001, 0x01ff010000ff0100, 0x01ff01000000ffff, 0x01ff01000000ff01,
    0x01ff010000000000, 0x01ff010000000101, 0x01ff01000001ff00, 0x01ff0100000100ff,
    0x01ff010001ff0000, 0x01ff010001000001, 0x01ff010001000100, 0x01ff010001010000,
    0x01ff0101ffffffff, 0x01ff0101ffffff01, 0x01ff0101ffff01ff, 0x01ff0101ffff0101,
    0x01ff0101ff000000, 0x01ff0101ff01ffff, 0x01ff0101ff01ff01, 0x01ff0101ff0101ff,
    0x01ff0101ff010101, 0x01ff010100ff0000, 0x01ff01010000ff00, 0x01ff0101000000ff,
    0x01ff010100000001, 0x01ff010101ffffff, 0x01ff010101ffff01, 0x01ff010101ff01ff,
    0x01ff010101ff0101, 0x01ff010101000000, 0x01ff01010101ffff, 0x01ff01010101ff01,
    0x01ff0101010101ff, 0x01ff010101010101, 0x0100ffffffff0000, 0x0100ffffff00ff00,
    0x0100ffffff000001, 0x0100ffffff0001ff, 0x0100ffffff000100, 0x0100ffffff010000,
    0x0100ffff00ffff00, 0x0100ffff00ff0001, 0x0100ffff00ff0100, 0x0100ffff00000000,
    0x0100ffff000001ff, 0x0100ffff00000101, 0x0100ffff00010100, 0x0100ffff00010101,
    0x0100ffff01ff0000, 0x0100ffff0100ff00, 0x0100ffff010000ff, 0x0100ffff01000001,
    0x0100ffff01000100, 0x0100ffff01010000, 0x0100ff00ffffff00, 0x0100ff00ffff00ff,
    0x0100ff00ffff0001, 0x0100ff00ffff0100, 0x0100ff00ff00ffff, 0x0100ff00ff000000,
    0x0100ff00ff0001ff, 0x0100ff00ff000101, 0x0100ff00ff01ff00, 0x0100ff00ff0100ff,
    0x0100ff00ff010001, 0x0100ff00ff010100, 0x0100ff0000ffffff, 0x0100ff0000ff0000,
    0x0100ff000000ffff, 0x0100ff000000ff00, 0x0100ff00000000ff, 0x0100ff0000000000,
    0x0100ff0000000001, 0x0100ff0000000100, 0x0100ff000001ff01, 0x0100ff0000010000,
    0x0100ff0001ff00ff, 0x0100ff0001ff0001, 0x0100ff000100ff01, 0x0100ff0001000000,
    0x0100ff00010001ff, 0x0100ff000101ff00, 0x0100ff00010100ff, 0x0100ff0001010001,
    0x0100ff0001010100, 0x0100ff01ffff0000, 0x0100ff01ff00ff00, 0x0100ff01ff0000ff,
    0x0100ff01ff000100, 0x0100ff01ff010000, 0x0100ff0100ff00ff, 0x0100ff0100ff0001,
    0x0100ff0100ff0100, 0x0100ff010000ffff, 0x0100ff010000ff01, 0x0100ff0100000000,
    0x0100ff01000001ff, 0x0100ff0100010001, 0x0100ff0100010100, 0x0100ff0101ff0000,
    0x0100ff01010000ff, 0x0100ff0101000001, 0x0100ff0101010100, 0x010000ffffffff00,
    0x010000ffffff00ff, 0x010000ffffff0001, 0x010000ffff00ffff, 0x010000ffff000000,
    0x010000ffff0001ff, 0x010000ffff010001, 0x010000ff00ffffff, 0x010000ff00ff0101,
    0x010000ff0000ff00, 0x010000ff000000ff, 0x010000ff00000000, 0x010000ff00000001,
    0x010000ff000001ff, 0x010000ff00000100, 0x010000ff0001ffff, 0x010000ff0001ff00,
    0x010000ff0001ff01, 0x010000ff00010000, 0x010000ff01ff00ff, 0x010000ff01ff0001,
    0x010000ff0100ff01, 0x010000ff010000ff, 0x010000ff01000000, 0x010000ff010001ff,
    0x010000ff0101ff00, 0x010000ff01010100, 0x01000000ffffffff, 0x01000000ffff0000,
    0x01000000ffff01ff, 0x01000000ffff0101, 0x01000000ff00ffff, 0x01000000ff00ff00,
    0x01000000ff0000ff, 0x01000000ff000000, 0x01000000ff000001, 0x01000000ff000100,
    0x01000000ff01ff00, 0x01000000ff010000, 0x01000000ff010100, 0x01000000ff010101,
    0x0100000000ffff00, 0x0100000000ff00ff, 0x0100000000ff0000, 0x0100000000ff0001,
    0x0100000000ff0100, 0x010000000000ffff, 0x010000000000ff00, 0x010000000000ff01,
    0x01000000000000ff, 0x0100000000000000, 0x0100000000000001, 0x01000000000001ff,
    0x0100000000000100, 0x0100000000000101, 0x010000000001ff00, 0x01000000000100ff,
    0x0100000000010000, 0x0100000000010001, 0x0100000000010100, 0x0100000001ffff00,
    0x0100000001ff0000, 0x0100000001ff01ff, 0x010000000100ff00, 0x010000000100ff01,
    0x01000000010000ff, 0x0100000001000000, 0x0100000001000001, 0x0100000001000100,
    0x0100000001000101, 0x010000000101ffff, 0x010000000101ff01, 0x0100000001010000,
    0x01000000010101ff, 0x0100000001010101, 0x01000001ffffff00, 0x01000001ffff00ff,
    0x01000001ff00ffff, 0x01000001ff000000, 0x01000001ff000100, 0x01000001ff01ffff,
    0x01000001ff010001, 0x01000001ff010100, 0x0100000100ff0000, 0x0100000100ff01ff,
    0x0100000100ff0100, 0x010000010000ff00, 0x010000010000ff01, 0x0100000100000000,
    0x0100000100000001, 0x0100000100000100, 0x0100000100010000, 0x01000001000101ff,
    0x0100000101ffff01, 0x0100000101ff00ff, 0x0100000101ff0100, 0x0100000101ff0101,
    0x010000010100ff01, 0x01000001010000ff, 0x0100000101000000, 0x01000001010100ff,
    0x0100000101010001, 0x0100000101010100, 0x010001ffffff0000, 0x010001ffff000001,
    0x010001ffff000100, 0x010001ffff010000, 0x010001ff00ffff00, 0x010001ff00ff0001,
    0x010001ff0000ffff, 0x010001ff0000ff01, 0x010001ff00000000, 0x010001ff00000001,
    0x010001ff00000101, 0x010001ff000100ff, 0x010001ff00010000, 0x010001ff01ff0000,
    0x010001ff0100ff00, 0x010001ff01000001, 0x010001ff01000100, 0x010001ff01010000,
    0x01000100ffff00ff, 0x01000100ffff0001, 0x01000100ffff0100, 0x01000100ff00ffff,
    0x01000100ff00ff01, 0x01000100ff000000, 0x01000100ff0001ff, 0x01000100ff000101,
    0x01000100ff01ffff, 0x01000100ff01ff00, 0x01000100ff0100ff, 0x01000100ff010001,
    0x0100010000ffffff, 0x0100010000ffff01, 0x0100010000ff0000, 0x0100010000ff01ff,
    0x0100010000ff0101, 0x010001000000ff00, 0x01000100000000ff, 0x0100010000000000,
    0x0100010000000001, 0x0100010000000100, 0x010001000001ff01, 0x0100010000010000,
    0x0100010000010001, 0x0100010000010101, 0x0100010001ffff00, 0x0100010001ff00ff,
    0x010001000100ffff, 0x010001000100ff01, 0x0100010001000000, 0x0100010001000101,
    0x010001000101ff00, 0x0100010001010001, 0x01000101ffff0000, 0x01000101ff000000,
    0x01000101ff010000, 0x0100010100ff00ff, 0x0100010100ff0001, 0x0100010100ff0100,
    0x010001010000ffff, 0x0100010100000000, 0x01000101000001ff, 0x010001010001ff00,
    0x0100010101ff0000, 0x010001010100ff00, 0x01000101010000ff, 0x0100010101000000,
    0x0100010101000001, 0x0101ffffffffffff, 0x0101ffffffffff01, 0x0101ffffffff01ff,
    0x0101ffffffff0101, 0x0101ffffff000000, 0x0101ffffff01ffff, 0x0101ffffff01ff01,
    0x0101ffffff0101ff, 0x0101ffffff010101, 0x0101ffff00ff0000, 0x0101ffff0000ff00,
    0x0101ffff000000ff, 0x0101ffff00000001, 0x0101ffff00000100, 0x0101ffff01ffffff,
    0x0101ffff01ffff01, 0x0101ffff01ff01ff, 0x0101ffff01ff0101, 0x0101ffff01000000,
    0x0101ffff0101ffff, 0x0101ffff0101ff01, 0x0101ffff010101ff, 0x0101ffff01010101,
    0x0101ff00ffff0000, 0x0101ff00ffff0100, 0x0101ff00ff00ff00, 0x0101ff00ff0000ff,
    0x0101ff00ff000001, 0x0101ff00ff000100, 0x0101ff00ff000101, 0x0101ff0000ff0001,
    0x0101ff0000ff0100, 0x0101ff000000ff00, 0x0101ff0000000000, 0x0101ff00000001ff,
    0x0101ff0000000101, 0x0101ff000001ff00, 0x0101ff00000100ff, 0x0101ff0001ff0000,
    0x0101ff000100ffff, 0x0101ff000100ff01, 0x0101ff0001000001, 0x0101ff0001000100,
    0x0101ff01ffffff01, 0x0101ff01ffff01ff, 0x0101ff01ffff0101, 0x0101ff01ff00ffff,
    0x0101ff01ff000100, 0x0101ff01ff01ff01, 0x0101ff01ff0101ff, 0x0101ff01ff010101,
    0x0101ff0100ff0000, 0x0101ff010000ff00, 0x0101ff0100000001, 0x0101ff0100000100,
    0x0101ff0100010000, 0x0101ff0101ffffff, 0x0101ff0101ffff01, 0x0101ff0101ff01ff,
    0x0101ff0101ff0101, 0x0101ff0101000000, 0x0101ff010101ffff, 0x0101ff010101ff01,
    0x0101ff01010101ff, 0x0101ff0101010101, 0x010100ffff000100, 0x010100ffff010000,
    0x010100ff00ffff00, 0x010100ff00ff00ff, 0x010100ff0000ffff, 0x010100ff000000ff,
    0x010100ff00000000, 0x010100ff000001ff, 0x010100ff00000101, 0x010100ff0001ff00,
    0x010100ff00010000, 0x010100ff00010001, 0x010100ff000101ff, 0x010100ff00010100,
    0x010100ff01ff0000, 0x01010000ffff0001, 0x01010000ffff0100, 0x01010000ff00ffff,
    0x01010000ff00ff01, 0x01010000ff000000, 0x01010000ff0001ff, 0x01010000ff010001,
    0x01010000ff010100, 0x0101000000ffff01, 0x0101000000ff0000, 0x010100000000ff00,
    0x01010000000000ff, 0x0101000000000000, 0x0101000000000001, 0x0101000000000100,
    0x0101000000010000, 0x0101000000010101, 0x0101000001ffff00, 0x0101000001ff00ff,
    0x0101000001ff0000, 0x0101000001ff0001, 0x0101000001ff0100, 0x010100000100ff01,
    0x0101000001000000, 0x01010000010001ff, 0x01010001ffff0000, 0x01010001ff00ff00,
    0x01010001ff000001, 0x01010001ff000101, 0x01010001ff01ff00, 0x01010001ff010000,
    0x0101000100ff00ff, 0x0101000100ff0001, 0x0101000100ff0101, 0x010100010000ff01,
    0x0101000100000000, 0x0101000100000001, 0x01010001000001ff, 0x010100010001ffff,
    0x010100010001ff01, 0x0101000101ff0001, 0x010100010100ffff, 0x0101000101000000,
    0x0101000101000001, 0x0101000101000100, 0x010100010101ff00, 0x01010001010100ff,
    0x0101000101010001, 0x010101ffffffffff, 0x010101ffffffff01, 0x010101ffffff01ff,
    0x010101ffffff0101, 0x010101ffff01ffff, 0x010101ffff01ff01, 0x010101ffff0101ff,
    0x010101ffff010101, 0x010101ff0000ff00, 0x010101ff000000ff, 0x010101ff00000001,
    0x010101ff00000100, 0x010101ff01ffffff, 0x010101ff01ffff01, 0x010101ff01ff01ff,
    0x010101ff01ff0101, 0x010101ff01000000, 0x010101ff0101ffff, 0x010101ff0101ff01,
    0x010101ff010101ff, 0x010101ff01010101, 0x01010100ffff0000, 0x01010100ff0000ff,
    0x01010100ff000100, 0x01010100ff01ff00, 0x01010100ff010000, 0x0101010000ffff00,
    0x010101000000ffff, 0x0101010000000000, 0x0101010000000101, 0x010101000001ff00,
    0x0101010000010001, 0x0101010000010100, 0x010101000100ffff, 0x0101010001000001,
    0x01010101ffffffff, 0x01010101ffffff01, 0x01010101ffff01ff, 0x01010101ffff0101,
    0x01010101ff01ffff, 0x01010101ff01ff01, 0x01010101ff0101ff, 0x01010101ff010101,
    0x010101010000ff00, 0x01010101000000ff, 0x0101010100000001, 0x0101010101ffffff,
    0x0101010101ffff01, 0x0101010101ff01ff, 0x0101010101ff0101, 0x0101010101000000,
    0x010101010101ffff, 0x010101010101ff01, 0x01010101010101ff, 0x0101010101010101,
};

// ksigns_iq2xs[i] is i with its odd parity in bit 7 (the host test pins the
// table to this identity), so a 7-bit sign index expands arithmetically.
static inline uint iq_signs7(uint idx) { return idx | ((popcount(idx) & 1u) << 7); }
static inline float iq_w8(ulong grid, int j, uint signs) {
    float mag = (float)((grid >> (8 * j)) & 0xFF);
    return ((signs >> j) & 1) ? -mag : mag;
}
static inline float iq_w4(uint grid, int j, uint signs) {
    float mag = (float)((grid >> (8 * j)) & 0xFF);
    return ((signs >> j) & 1) ? -mag : mag;
}
static inline float iq1_w(ulong grid, int j, float delta) {
    return (float)(char)((grid >> (8 * j)) & 0xFF) + delta;
}
#define IQ1_DELTA 0.125f
static inline uint iq_ld16(device const uchar *p) { return (uint)p[0] | ((uint)p[1] << 8); }
static inline uint iq_ld32(device const uchar *p) {
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}
static inline float iq_f16(device const uchar *p) { return (float)*(device const half *)p; }
static inline float iq_f16_bits(uint h) { return (float)as_type<half>((ushort)h); }

// Each decoder writes the 8 weights of group l (0..3) of sub-block ib (0..7)
// of one 256-weight block, scale folded in: element 32*ib + 8*l + j.

// IQ2_XXS, 66 bytes: per sub-block eight bytes at 2 + 8*ib, four grid
// indices then a word of four 7-bit sign indices and a 4-bit scale.
static inline void iq2xxs_dec8(device const uchar *blk, int ib, int l, thread float *w) {
    float d = iq_f16(blk);
    device const uchar *qs = blk + 2 + 8 * ib;
    uint aux = iq_ld32(qs + 4);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
    ulong g = kiq2xxs_grid[qs[l]];
    uint signs = iq_signs7((aux >> (7 * l)) & 127);
    for (int j = 0; j < 8; j++) w[j] = db * iq_w8(g, j, signs);
}

// IQ2_XS, 74 bytes: per sub-block four 16-bit words at 2 + 8*ib (9-bit
// grid index, 7-bit sign index) and a scale byte at 66 + ib (two nibbles).
static inline void iq2xs_dec8(device const uchar *blk, int ib, int l, thread float *w) {
    float d = iq_f16(blk);
    device const uchar *qs = blk + 2 + 8 * ib;
    uint sc = blk[66 + ib];
    float db = d * (0.5f + (float)(l < 2 ? (sc & 0xF) : (sc >> 4))) * 0.25f;
    uint q = iq_ld16(qs + 2 * l);
    ulong g = kiq2xs_grid[q & 511];
    uint signs = iq_signs7(q >> 9);
    for (int j = 0; j < 8; j++) w[j] = db * iq_w8(g, j, signs);
}

// IQ2_S, 82 bytes: four low index bytes at 2 + 4*ib, four sign bytes at
// 34 + 4*ib, two high index bits per index in the byte at 66 + ib, two
// scale nibbles at 74 + ib.
static inline void iq2s_dec8(device const uchar *blk, int ib, int l, thread float *w) {
    float d = iq_f16(blk);
    device const uchar *qs = blk + 2 + 4 * ib, *sg = blk + 34 + 4 * ib;
    uint hb = blk[66 + ib], sc = blk[74 + ib];
    float db = d * (0.5f + (float)(l < 2 ? (sc & 0xF) : (sc >> 4))) * 0.25f;
    ulong g = kiq2s_grid[qs[l] | ((hb << (8 - 2 * l)) & 0x300)];
    uint signs = sg[l];
    for (int j = 0; j < 8; j++) w[j] = db * iq_w8(g, j, signs);
}

// IQ3_XXS, 98 bytes: eight grid indices per sub-block at 2 + 8*ib (four
// magnitudes each), a word of four sign indices and a 4-bit scale at
// 66 + 4*ib, scale (0.5 + nibble) / 2.
static inline void iq3xxs_dec8(device const uchar *blk, int ib, int l, thread float *w) {
    float d = iq_f16(blk);
    device const uchar *qs = blk + 2 + 8 * ib;
    uint aux = iq_ld32(blk + 66 + 4 * ib);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    uint g1 = kiq3xxs_grid[qs[2 * l]], g2 = kiq3xxs_grid[qs[2 * l + 1]];
    uint signs = iq_signs7((aux >> (7 * l)) & 127);
    for (int j = 0; j < 4; j++) {
        w[j]     = db * iq_w4(g1, j, signs);
        w[4 + j] = db * iq_w4(g2, j, signs >> 4);
    }
}

// IQ3_S, 110 bytes: sub-block pair p = ib/2 shares scale nibbles at 106 + p
// (1 + 2*nibble, low nibble first), one high-bit byte per sub-block at
// 66 + 2p + h, indices at 2 + 16p + 8h, sign bytes at 74 + 8p + 4h.
static inline void iq3s_dec8(device const uchar *blk, int ib, int l, thread float *w) {
    float d = iq_f16(blk);
    int p = ib >> 1, h = ib & 1;
    device const uchar *q = blk + 2 + 16 * p + 8 * h, *sgn = blk + 74 + 8 * p + 4 * h;
    uint hb = blk[66 + 2 * p + h], scb = blk[106 + p];
    float db = d * (float)(1 + 2 * (h ? (scb >> 4) : (scb & 0xF)));
    uint g1 = kiq3s_grid[q[2 * l]     | ((hb << (8 - 2 * l)) & 256)];
    uint g2 = kiq3s_grid[q[2 * l + 1] | ((hb << (7 - 2 * l)) & 256)];
    uint signs = sgn[l];
    for (int j = 0; j < 4; j++) {
        w[j]     = db * iq_w4(g1, j, signs);
        w[4 + j] = db * iq_w4(g2, j, signs >> 4);
    }
}

// IQ1_S, 50 bytes: four low index bytes at 2 + 4*ib and a word at 34 + 2*ib
// with three high bits per index, a 3-bit scale and the delta sign.
static inline void iq1s_dec8(device const uchar *blk, int ib, int l, thread float *w) {
    float d = iq_f16(blk);
    device const uchar *qs = blk + 2 + 4 * ib;
    uint sw = iq_ld16(blk + 34 + 2 * ib);
    float dl = d * (float)(2 * ((sw >> 12) & 7) + 1);
    float delta = (sw & 0x8000) ? -IQ1_DELTA : IQ1_DELTA;
    ulong g = kiq1s_grid[qs[l] | (((sw >> (3 * l)) & 7) << 8)];
    for (int j = 0; j < 8; j++) w[j] = dl * iq1_w(g, j, delta);
}

// IQ1_M, 56 bytes, no leading half: 32 index bytes, 16 high-bit bytes (two
// 3-bit extensions and two delta signs each), four scale words whose top
// nibbles assemble the block scale and whose low 12 bits hold two 3-bit
// scales per sub-block (one per 16 weights).
static inline void iq1m_dec8(device const uchar *blk, int ib, int l, thread float *w) {
    device const uchar *scb = blk + 48;
    uint sc0 = iq_ld16(scb), sc1 = iq_ld16(scb + 2), sc2 = iq_ld16(scb + 4), sc3 = iq_ld16(scb + 6);
    float d = iq_f16_bits((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
    device const uchar *qs = blk + 4 * ib, *qh = blk + 32 + 2 * ib;
    uint sw = iq_ld16(scb + 2 * (ib >> 1)) >> (6 * (ib & 1));
    float dl = d * (float)(2 * (l < 2 ? (sw & 7) : ((sw >> 3) & 7)) + 1);
    uint hb = qh[l >> 1];
    uint idx = qs[l] | ((hb << ((l & 1) ? 4 : 8)) & 0x700);
    float delta = (hb & ((l & 1) ? 0x80 : 0x08)) ? -IQ1_DELTA : IQ1_DELTA;
    ulong g = kiq1s_grid[idx];
    for (int j = 0; j < 8; j++) w[j] = dl * iq1_w(g, j, delta);
}
// ---- iq codebook end

// Matvec: one 32-weight sub-block per lane iteration, the k_mv_iq4_xs shape.
#define IQ_MV(NAME, BS, DEC) \
kernel void NAME(MV_PARAMS) { \
    MV_HEAD; \
    int nb = a.n_in / 256; \
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * BS; \
    float s = 0; \
    int nq = nb * 8; \
    for (int u = tiisg; u < nq; u += 32) { \
        int b = u >> 3, ib = u & 7; \
        device const uchar *blk = rw + (ulong)b * BS; \
        device const float *xp = x + b * 256 + ib * 32; \
        float t = 0; \
        for (int l = 0; l < 4; l++) { \
            float w[8]; \
            DEC(blk, ib, l, w); \
            for (int j = 0; j < 8; j++) t += w[j] * xp[8 * l + j]; \
        } \
        s += t; \
    } \
    MV_TAIL; \
}
IQ_MV(k_mv_iq2_xxs, 66,  iq2xxs_dec8)
IQ_MV(k_mv_iq2_xs,  74,  iq2xs_dec8)
IQ_MV(k_mv_iq2_s,   82,  iq2s_dec8)
IQ_MV(k_mv_iq3_xxs, 98,  iq3xxs_dec8)
IQ_MV(k_mv_iq3_s,   110, iq3s_dec8)
IQ_MV(k_mv_iq1_s,   50,  iq1s_dec8)
IQ_MV(k_mv_iq1_m,   56,  iq1m_dec8)

// q3_K's 16 six-bit scales live packed in 12 bytes: the low 4 bits of each of
// the first 8 bytes, with the top 2 bits of each scale distributed through the
// last 4. This is the same shuffle the CPU path does with three uint32 words;
// the bytes are assembled by hand rather than cast because a 110-byte block
// leaves scales at blk+96 with no alignment guarantee.
static inline void q3k_scales(device const uchar *s12, thread char *out16) {
    const uint kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint aux[4];
    for (int i = 0; i < 3; i++)
        aux[i] = (uint)s12[i * 4 + 0]        | ((uint)s12[i * 4 + 1] << 8) |
                ((uint)s12[i * 4 + 2] << 16) | ((uint)s12[i * 4 + 3] << 24);
    uint tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
    for (int i = 0; i < 4; i++)
        for (int b = 0; b < 4; b++)
            out16[i * 4 + b] = (char)((aux[i] >> (8 * b)) & 0xFF);
}

// q3_K, quarter-superblocks, same decomposition as q2_K below. Two differences
// from q2_K: the scales are the packed 6-bit set above (biased by 32, and
// signed after the bias, so a scale can be negative), and every weight carries
// a third bit in a separate 32-byte hmask that SUBTRACTS 4 when clear. That
// mask is indexed by weight position within the whole superblock, so unlike qs
// it does not advance with the half -- both halves read the same 32 bytes and
// pick different bits, one bit per (half, shift) pair.
//
// Scalar for the same measured reason as k_mv_q4_K. Do not vectorise blind.
kernel void k_mv_q3_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 110;
    float s = 0;
    int nq = nb * 4;                       // quarter-superblocks on this row
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        device const uchar *blk = rw + (ulong)b * 110;
        device const uchar *hm  = blk;                        // hmask[32]
        device const uchar *q   = blk + 32 + (jj >> 1) * 32;  // qs[64]
        float d_all = (float)*(device const half *)(blk + 108);
        char sc[16];
        q3k_scales(blk + 96, sc);
        device const float *xp = x + b * 256 + jj * 64;
        int si = (jj >> 1) * 8 + (jj & 1) * 4;
        uchar sh0 = (uchar)((jj & 1) * 4), sh1 = (uchar)(sh0 + 2);
        uchar m0 = (uchar)(1u << ((jj >> 1) * 4 + (jj & 1) * 2));
        uchar m1 = (uchar)(m0 << 1);
        float d0 = d_all * (float)((int)sc[si + 0] - 32);
        float d1 = d_all * (float)((int)sc[si + 1] - 32);
        float d2 = d_all * (float)((int)sc[si + 2] - 32);
        float d3 = d_all * (float)((int)sc[si + 3] - 32);
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int l = 0; l < 16; l++) {
            uchar qa = q[l],  qb = q[l + 16];
            uchar ha = hm[l], hb = hm[l + 16];
            t0 += (float)((int)((qa >> sh0) & 3) - ((ha & m0) ? 0 : 4)) * xp[l];
            t1 += (float)((int)((qb >> sh0) & 3) - ((hb & m0) ? 0 : 4)) * xp[l + 16];
            t2 += (float)((int)((qa >> sh1) & 3) - ((ha & m1) ? 0 : 4)) * xp[l + 32];
            t3 += (float)((int)((qb >> sh1) & 3) - ((hb & m1) ? 0 : 4)) * xp[l + 48];
        }
        s += d0 * t0 + d1 * t1 + d2 * t2 + d3 * t3;
    }
    MV_TAIL;
}

// q2_K, in quarter-superblocks for the same occupancy reason as q4_K below.
//
// The block is 84 bytes: scales[16], qs[64], then d and dmin as halves at the
// END (offsets 80 and 82), unlike q4_K/q5_K which lead with them. Its 256
// weights are two halves of 128; each half owns 32 bytes of qs and 8 scale
// bytes, and within a half the four 2-bit shifts (0,2,4,6) each cover 32
// weights as two groups of 16 (qs[0..15] and qs[16..31]). Each scale byte
// carries BOTH a scale in its low nibble and a min in its high nibble, so
// unlike q4_K there is no 6-bit unpacking helper to call.
//
// A quarter (64 weights) is therefore one half's worth of two adjacent shifts:
// h = jj>>1 picks the half, and the four scale bytes at h*8 + (jj&1)*4 are
// exactly (shift0,group0), (shift0,group1), (shift1,group0), (shift1,group1).
// The 32 qs bytes are re-read by the other quarter of the same half, which is
// the same cache-hit-for-occupancy trade k_mv_q5_K documents for its qh.
//
// Kept scalar deliberately, matching k_mv_q4_K: hand-vectorising that one was
// measured SLOWER (see its comment). Do not vectorise this without measuring.
kernel void k_mv_q2_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 84;
    float s = 0;
    int nq = nb * 4;                       // quarter-superblocks on this row
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        device const uchar *blk = rw + (ulong)b * 84;
        device const uchar *sc = blk + (jj >> 1) * 8 + (jj & 1) * 4;
        device const uchar *q  = blk + 16 + (jj >> 1) * 32;
        float d    = (float)*(device const half *)(blk + 80);
        float dmin = (float)*(device const half *)(blk + 82);
        device const float *xp = x + b * 256 + jj * 64;
        uchar sh0 = (uchar)((jj & 1) * 4), sh1 = (uchar)(sh0 + 2);
        uchar c0 = sc[0], c1 = sc[1], c2 = sc[2], c3 = sc[3];
        float d0 = d * (c0 & 0xF), m0 = dmin * (c0 >> 4);
        float d1 = d * (c1 & 0xF), m1 = dmin * (c1 >> 4);
        float d2 = d * (c2 & 0xF), m2 = dmin * (c2 >> 4);
        float d3 = d * (c3 & 0xF), m3 = dmin * (c3 >> 4);
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        float sx0 = 0, sx1 = 0, sx2 = 0, sx3 = 0;
        for (int l = 0; l < 16; l++) {
            uchar qa = q[l], qb = q[l + 16];
            float x0 = xp[l], x1 = xp[l + 16], x2 = xp[l + 32], x3 = xp[l + 48];
            t0 += (float)((qa >> sh0) & 3) * x0; sx0 += x0;
            t1 += (float)((qb >> sh0) & 3) * x1; sx1 += x1;
            t2 += (float)((qa >> sh1) & 3) * x2; sx2 += x2;
            t3 += (float)((qb >> sh1) & 3) * x3; sx3 += x3;
        }
        s += d0 * t0 - m0 * sx0 + d1 * t1 - m1 * sx1
           + d2 * t2 - m2 * sx2 + d3 * t3 - m3 * sx3;
    }
    MV_TAIL;
}

// Work is handed out in QUARTER-superblocks (64 weights), not whole ones.
// Whole-superblock striding starved the simdgroup on every matvec whose input
// is n_embd: nb = n_in/256 is 10 for a 2560-wide model, so 10 lanes worked and
// 22 idled — 31% occupancy on q/k/v/o/gate/up, and only 62% on the wider
// ffn_down (40 blocks over 32 lanes). Idle lanes cost more than their
// arithmetic here: a lane that does nothing also issues no load, so the
// simdgroup had 10 memory requests in flight where it could have had 32, and
// decode never came close to memory peak. Quartering lifts those to 62% and
// 100%.
//
// A quarter is the smallest unit that does not re-read weights: 64 weights
// live in 32 bytes of q as low and high nibbles, so splitting finer would
// fetch the same bytes twice.
kernel void k_mv_q4_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 144;
    float s = 0;
    int nq = nb * 4;                       // quarter-superblocks on this row
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        device const uchar *blk = rw + (ulong)b * 144;
        float d    = (float)*(device const half *)blk;
        float dmin = (float)*(device const half *)(blk + 2);
        device const uchar *sc = blk + 4;
        device const packed_uchar4 *q4 =
            (device const packed_uchar4 *)(blk + 16 + jj * 32);
        device const packed_float4 *xp4 =
            (device const packed_float4 *)(x + b * 256 + jj * 64);
        uchar s1, m1, s2, m2;
        get_scale_min_k4(jj * 2 + 0, sc, &s1, &m1);
        get_scale_min_k4(jj * 2 + 1, sc, &s2, &m2);
        float d1 = d * s1, mm1 = dmin * m1;
        float d2 = d * s2, mm2 = dmin * m2;
        // Hand-vectorising this loop was tried on 2026-08-07 and measured
        // SLOWER (6.58 -> 6.43 tok/s) — but that attempt moved the SUM into
        // float4 accumulators and paid for four horizontal reductions the
        // scalar form never needs. This one widens only the LOADS: the four
        // accumulators stay scalar and every `+=` keeps its original
        // expression, so the arithmetic is untouched and what disappears is 96
        // of the 128 load instructions per quarter-superblock.
        float t1 = 0, t2 = 0, sx1 = 0, sx2 = 0;
        for (int k = 0; k < 8; k++) {
            uchar4 qq = q4[k];
            float4 xl = xp4[k], xh = xp4[k + 8];
            t1 += (float)(qq.x & 0xF) * xl.x;  sx1 += xl.x;
            t2 += (float)(qq.x >> 4)  * xh.x;  sx2 += xh.x;
            t1 += (float)(qq.y & 0xF) * xl.y;  sx1 += xl.y;
            t2 += (float)(qq.y >> 4)  * xh.y;  sx2 += xh.y;
            t1 += (float)(qq.z & 0xF) * xl.z;  sx1 += xl.z;
            t2 += (float)(qq.z >> 4)  * xh.z;  sx2 += xh.z;
            t1 += (float)(qq.w & 0xF) * xl.w;  sx1 += xl.w;
            t2 += (float)(qq.w >> 4)  * xh.w;  sx2 += xh.w;
        }
        s += d1 * t1 - mm1 * sx1 + d2 * t2 - mm2 * sx2;
    }
    MV_TAIL;
}

// Quarter-superblocks per lane and a vectorised body, the same two changes
// that took q4_K and q6_K decode from behind the CPU path to ahead of it. The
// only wrinkle is qh: unlike q4_K's q pointer it does NOT advance per quarter
// — all four quarters read the same 32 bytes and pick different bit pairs out
// of them — so quartering re-reads 32 of the block's 176 bytes three extra
// times. That is a cache hit against a 22-lane occupancy win, and the
// measurement agrees.
kernel void k_mv_q5_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 176;
    float s = 0;
    int nq = nb * 4;                       // quarter-superblocks on this row
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        device const uchar *blk = rw + (ulong)b * 176;
        float d    = (float)*(device const half *)blk;
        float dmin = (float)*(device const half *)(blk + 2);
        device const uchar *sc = blk + 4;
        device const uchar *qh = blk + 16;
        device const uchar *q  = blk + 48 + jj * 32;
        device const float *xp = x + b * 256 + jj * 64;
        uchar s1, m1, s2, m2;
        get_scale_min_k4(jj * 2 + 0, sc, &s1, &m1);
        get_scale_min_k4(jj * 2 + 1, sc, &s2, &m2);
        float d1 = d * s1, mm1 = dmin * m1;
        float d2 = d * s2, mm2 = dmin * m2;
        uchar u1 = (uchar)(1u << (2 * jj)), u2 = (uchar)(2u << (2 * jj));
        // packed_uchar4 for the same reason as q6_K: 176 is a multiple of 16,
        // but q sits at blk+48+jj*32 and qh at blk+16, so only packed types
        // are safe without re-deriving alignment for every offset. The
        // activations are packed too, and for a reason that had been missed:
        // x is x_all + col * x_stride and x_stride is a model dimension, so a
        // plain float4 load off it was asserting a 16-byte alignment the
        // caller never promised.
        device const packed_uchar4 *q4  = (device const packed_uchar4 *)q;
        device const packed_uchar4 *qh4 = (device const packed_uchar4 *)qh;
        device const packed_float4 *xlo = (device const packed_float4 *)xp;
        device const packed_float4 *xhi = (device const packed_float4 *)(xp + 32);
        float4 a1v = 0, a2v = 0;
        for (int k = 0; k < 8; k++) {
            uchar4 qq = q4[k], hh = qh4[k];
            float4 hi1 = select(float4(0.0f), float4(16.0f), (hh & u1) != 0);
            float4 hi2 = select(float4(0.0f), float4(16.0f), (hh & u2) != 0);
            a1v += (d1 * (float4(qq & 0xF) + hi1) - mm1) * xlo[k];
            a2v += (d2 * (float4(qq >> 4)  + hi2) - mm2) * xhi[k];
        }
        s += a1v.x + a1v.y + a1v.z + a1v.w + a2v.x + a2v.y + a2v.z + a2v.w;
    }
    MV_TAIL;
}

// Half-superblocks per lane, for the same reason k_mv_q4_K uses quarters: at
// nb = n_in/256 = 10, whole-block striding left 22 of 32 lanes idle and the
// simdgroup with a third of the memory requests it could have had in flight.
// A half (128 weights) is the natural unit here — ql[l] and ql[l+32] both feed
// one l-iteration, and qh packs four weights' high bits into one byte, so
// splitting finer would re-read those bytes. 31% -> 62% occupancy on the
// n_embd-wide matvecs, 62% -> 100% on ffn_down.
kernel void k_mv_q6_K(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 256;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 210;
    float s = 0;
    int nh = nb * 2;                       // half-superblocks on this row
    for (int u = tiisg; u < nh; u += 32) {
        int b = u >> 1, half_i = u & 1;
        device const uchar *blk = rw + (ulong)b * 210;
        device const uchar *ql = blk + half_i * 64;
        device const uchar *qh = blk + 128 + half_i * 32;
        device const char  *sc = (device const char *)(blk + 192) + half_i * 8;
        float d = (float)*(device const half *)(blk + 208);
        device const float *xp = x + b * 256 + half_i * 128;
        float t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int is = 0; is < 2; is++) {
            // packed_uchar4, NOT uchar4: a q6_K superblock is 210 bytes, which
            // is not a multiple of 4, so ql/qh sit at odd alignments for odd
            // blocks and a uchar4 load there is undefined. It happened to
            // return correct results on an M1 and passed the tolerance gate —
            // which is exactly why it needed catching by reading the block
            // size rather than by trusting the test. packed_uchar4 has
            // 1-byte alignment and compiles to the same loads where the
            // address does happen to be aligned.
            device const packed_uchar4 *l4  = (device const packed_uchar4 *)(ql + is * 16);
            device const packed_uchar4 *l4b = (device const packed_uchar4 *)(ql + 32 + is * 16);
            device const packed_uchar4 *h4  = (device const packed_uchar4 *)(qh + is * 16);
            device const packed_float4 *x0 = (device const packed_float4 *)(xp + is * 16);
            device const packed_float4 *x1 = (device const packed_float4 *)(xp + 32 + is * 16);
            device const packed_float4 *x2 = (device const packed_float4 *)(xp + 64 + is * 16);
            device const packed_float4 *x3 = (device const packed_float4 *)(xp + 96 + is * 16);
            float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int k = 0; k < 4; k++) {
                uchar4 lo = l4[k], hi = l4b[k], h = h4[k];   // widen on load
                a0 += (float4(lo & 0xF) + float4((h >> 0) & 3) * 16.0f - 32.0f) * x0[k];
                a1 += (float4(hi & 0xF) + float4((h >> 2) & 3) * 16.0f - 32.0f) * x1[k];
                a2 += (float4(lo >> 4)  + float4((h >> 4) & 3) * 16.0f - 32.0f) * x2[k];
                a3 += (float4(hi >> 4)  + float4((h >> 6) & 3) * 16.0f - 32.0f) * x3[k];
            }
            t[is * 4 + 0] = a0.x + a0.y + a0.z + a0.w;
            t[is * 4 + 1] = a1.x + a1.y + a1.z + a1.w;
            t[is * 4 + 2] = a2.x + a2.y + a2.z + a2.w;
            t[is * 4 + 3] = a3.x + a3.y + a3.z + a3.w;
        }
        s += d * (sc[0] * t[0] + sc[2] * t[1] + sc[4] * t[2] + sc[6] * t[3] +
                  sc[1] * t[4] + sc[3] * t[5] + sc[5] * t[6] + sc[7] * t[7]);
    }
    MV_TAIL;
}

// Two rows a simdgroup for Q6_K decode (one column). Each row runs
// k_mv_q6_K's arithmetic, its vector multiply-adds written as explicit fma,
// which is what the compiler emits for k_mv_q6_K's `a += w * x`; the lane's
// activation loads are shared by the two rows. On an M1 (2026-10-22, the
// Llama 1B-14B projection shapes) +3 to +67%. Written as k_mv_q6_K's text it
// was NOT bit-identical (the compiler chose differently inside the two-row
// loop), so the engine admits this kernel only after metal_mv2_self_test has
// found it bit-identical to k_mv_q6_K on the running device; otherwise decode
// keeps k_mv_q6_K.
kernel void k_mv2_q6_K(MV_PARAMS) {
    enum { NR = 2 };
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * NR;
    if (row0 >= (uint)a.n_out) return;
    device const float *x = x_all;
    device float *y = y_all;
    int nb = a.n_in / 256;
    float s[NR] = {0, 0};
    int nh = nb * 2;                       // half-superblocks on this row
    for (int u = tiisg; u < nh; u += 32) {
        int b = u >> 1, half_i = u & 1;
        device const float *xp = x + b * 256 + half_i * 128;
        float t[NR][8];
        for (int is = 0; is < 2; is++) {
            device const packed_float4 *x0 = (device const packed_float4 *)(xp + is * 16);
            device const packed_float4 *x1 = (device const packed_float4 *)(xp + 32 + is * 16);
            device const packed_float4 *x2 = (device const packed_float4 *)(xp + 64 + is * 16);
            device const packed_float4 *x3 = (device const packed_float4 *)(xp + 96 + is * 16);
            float4 xa[4], xb[4], xc[4], xd[4];
            for (int k = 0; k < 4; k++) { xa[k] = x0[k]; xb[k] = x1[k]; xc[k] = x2[k]; xd[k] = x3[k]; }
            for (int r = 0; r < NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 210;
                device const packed_uchar4 *l4  = (device const packed_uchar4 *)(blk + half_i * 64 + is * 16);
                device const packed_uchar4 *l4b = (device const packed_uchar4 *)(blk + half_i * 64 + 32 + is * 16);
                device const packed_uchar4 *h4  = (device const packed_uchar4 *)(blk + 128 + half_i * 32 + is * 16);
                float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int k = 0; k < 4; k++) {
                    uchar4 lo = l4[k], hi = l4b[k], h = h4[k];
                    a0 = fma(float4(lo & 0xF) + float4((h >> 0) & 3) * 16.0f - 32.0f, xa[k], a0);
                    a1 = fma(float4(hi & 0xF) + float4((h >> 2) & 3) * 16.0f - 32.0f, xb[k], a1);
                    a2 = fma(float4(lo >> 4)  + float4((h >> 4) & 3) * 16.0f - 32.0f, xc[k], a2);
                    a3 = fma(float4(hi >> 4)  + float4((h >> 6) & 3) * 16.0f - 32.0f, xd[k], a3);
                }
                t[r][is * 4 + 0] = a0.x + a0.y + a0.z + a0.w;
                t[r][is * 4 + 1] = a1.x + a1.y + a1.z + a1.w;
                t[r][is * 4 + 2] = a2.x + a2.y + a2.z + a2.w;
                t[r][is * 4 + 3] = a3.x + a3.y + a3.z + a3.w;
            }
        }
        for (int r = 0; r < NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 210;
            device const char *sc = (device const char *)(blk + 192) + half_i * 8;
            float d = (float)*(device const half *)(blk + 208);
            s[r] += d * (sc[0] * t[r][0] + sc[2] * t[r][1] + sc[4] * t[r][2] + sc[6] * t[r][3] +
                         sc[1] * t[r][4] + sc[3] * t[r][5] + sc[5] * t[r][6] + sc[7] * t[r][7]);
        }
    }
    for (int r = 0; r < NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
}

// The fast decode matvec for Q4_K, the default for Q4_K tensors since the
// owner's 2026-10-23 decision (D1 rows: mean KL 0.9993x / 0.9998x; beside the
// opt-in k_mvf_q4_0 / k_mvf_q8_0): two rows a simdgroup sharing the lane's
// activation loads, vector accumulation. TOLERANCE class (about 1e-7 of the
// output range from k_mv_q4_K), not the identity kernel's bits; +3 to +49% on
// the M1 shapes. It walks columns the way MV_HEAD does, each column with the
// one-column arithmetic, so a microbatch decode column is the solo decode
// step's bits (test-batch-identity).
kernel void k_mvf_q4_K(MV_PARAMS) {
    enum { NR = 2 };
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    int nb = a.n_in / 256, nq = nb * 4;
    float s[NR] = {0, 0};
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        device const packed_float4 *xp4 = (device const packed_float4 *)(x + b * 256 + jj * 64);
        float4 xl[8], xh[8], sl = 0, sh = 0;
        for (int k = 0; k < 8; k++) { xl[k] = xp4[k]; xh[k] = xp4[k + 8]; sl += xl[k]; sh += xh[k]; }
        float sx1 = sl.x + sl.y + sl.z + sl.w, sx2 = sh.x + sh.y + sh.z + sh.w;
        for (int r = 0; r < NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 144;
            float d = (float)*(device const half *)blk;
            float dmin = (float)*(device const half *)(blk + 2);
            uchar s1, m1, s2, m2;
            get_scale_min_k4(jj * 2 + 0, blk + 4, &s1, &m1);
            get_scale_min_k4(jj * 2 + 1, blk + 4, &s2, &m2);
            device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + jj * 32);
            float4 t1 = 0, t2 = 0;
            for (int k = 0; k < 8; k++) {
                uchar4 qq = q4[k];
                t1 = fma(float4(qq & 0xF), xl[k], t1);
                t2 = fma(float4(qq >> 4), xh[k], t2);
            }
            s[r] += d * s1 * (t1.x + t1.y + t1.z + t1.w) - dmin * m1 * sx1 +
                    d * s2 * (t2.x + t2.y + t2.z + t2.w) - dmin * m2 * sx2;
        }
    }
    for (int r = 0; r < NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

// k_mvf_q4_K over several columns with each block's weights read once
// (R3.24 (a)): per lane step it loads the two rows' scales, mins and quants a
// single time, then runs every column of the tile through exactly the
// one-column kernel's arithmetic for that step: the same activation loads
// and sums, the same fma chain, the same accumulation into that column's own
// partial. Each column's partial thus sees the solo kernel's operations in
// the solo kernel's order, and its simd_sum the same lane values, so every
// column is k_mvf_q4_K's n_col == 1 bits (test-batch-identity). k_mvf_q4_K
// walks the columns outside the block loop instead, re-reading and
// re-decoding each block for every column, which on Q4_K is most of a
// column's cost. At most MVFC_COLS columns a threadgroup (the host caps
// col_tile).
#define MVFC_COLS 8
kernel void k_mvfc_q4_K(MV_PARAMS) {
    enum { NR = 2 };
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int ncol = min(min(a.col_tile, MVFC_COLS), a.n_col - col_lo);
    int nb = a.n_in / 256, nq = nb * 4;
    float s[MVFC_COLS][NR];
    for (int c = 0; c < MVFC_COLS; c++) for (int r = 0; r < NR; r++) s[c][r] = 0;
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        float d[NR], dmin[NR];
        uchar s1[NR], m1[NR], s2[NR], m2[NR];
        uchar4 q[NR][8];
        int nr = 0;
        for (int r = 0; r < NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 144;
            d[r] = (float)*(device const half *)blk;
            dmin[r] = (float)*(device const half *)(blk + 2);
            get_scale_min_k4(jj * 2 + 0, blk + 4, &s1[r], &m1[r]);
            get_scale_min_k4(jj * 2 + 1, blk + 4, &s2[r], &m2[r]);
            device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + jj * 32);
            for (int k = 0; k < 8; k++) q[r][k] = q4[k];
            nr++;
        }
        for (int c = 0; c < ncol; c++) {
            device const float *x = x_all + (ulong)(col_lo + c) * a.x_stride;
            device const packed_float4 *xp4 = (device const packed_float4 *)(x + b * 256 + jj * 64);
            float4 xl[8], xh[8], sl = 0, sh = 0;
            for (int k = 0; k < 8; k++) { xl[k] = xp4[k]; xh[k] = xp4[k + 8]; sl += xl[k]; sh += xh[k]; }
            float sx1 = sl.x + sl.y + sl.z + sl.w, sx2 = sh.x + sh.y + sh.z + sh.w;
            for (int r = 0; r < nr; r++) {
                float4 t1 = 0, t2 = 0;
                for (int k = 0; k < 8; k++) {
                    uchar4 qq = q[r][k];
                    t1 = fma(float4(qq & 0xF), xl[k], t1);
                    t2 = fma(float4(qq >> 4), xh[k], t2);
                }
                s[c][r] += d[r] * s1[r] * (t1.x + t1.y + t1.z + t1.w) - dmin[r] * m1[r] * sx1 +
                           d[r] * s2[r] * (t2.x + t2.y + t2.z + t2.w) - dmin[r] * m2[r] * sx2;
            }
        }
    }
    for (int c = 0; c < ncol; c++) {
        device float *y = y_all + (ulong)(col_lo + c) * a.y_stride;
        for (int r = 0; r < NR; r++) {
            uint row = row0 + r;
            float v = simd_sum(s[c][r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
        }
    }
}

// The narrow-slice Q4_K decode matvec (R3.28.2, k_mvg_q4_K). k_mvf_q4_K
// gives a lane a whole quarter-superblock, 64 activations against 36 weight
// bytes of a row, and R3.28 read the Q4_K route at about 55% of the Q8_0
// route's bandwidth on an Apple M1. Here eight lanes share a superblock (a
// lane takes 16 low and 16 high nibbles of one quarter, 32 activations),
// four superblocks a simdgroup step, and the lane's activations serve four
// rows. TOLERANCE class like k_mvf_q4_K (a different summation order from
// both Q4_K kernels): its fidelity row is R3.28.2's. It walks columns the
// way MV_HEAD does, each with the one-column arithmetic, so a microbatch
// column is the solo step's bits. A column-inner twin reading each block once
// was dropped: under Metal's fast math the compiler reassociated its loop, so
// it was not bit-identical to this kernel (rounding level, at most 2e-5
// relative; bit-identical with fast math off), and the column walk measured
// faster than k_mvf_q4_K with its twin anyway (4 columns 1.076x, 8 1.039x).
// The scale unpack is get_scale_min_k4's pair for the lane's fixed
// sub-blocks, branch-free (R3.28.5): the branch on j < 4 split every
// simdgroup's lanes, so each paid both sides; at Qwen3-4B's 2560-wide inputs
// it took the kernel from 38.2 to 47.9 GB/s with the same bits.
#define MVG_NR 4
#define MVG4_NR 2
static inline float q4k_tail_acc(float acc, float d, uchar s1, float dot1,
                                 float dmin, uchar m1, float sx1,
                                 uchar s2, float dot2, uchar m2, float sx2) {
#pragma clang fp contract(off) reassociate(off)
    return acc + (d * s1 * dot1 - dmin * m1 * sx1 + d * s2 * dot2 - dmin * m2 * sx2);
}
static inline float q6k_tail_acc(float acc, float d, char s0, float d0,
                                 char s2, float d1, char s4, float d2,
                                 char s6, float d3) {
#pragma clang fp contract(off) reassociate(off)
    return acc + d * (s0 * d0 + s2 * d1 + s4 * d2 + s6 * d3);
}
static inline float q80_tail_acc(float acc, float d, float dot) {
#pragma clang fp contract(off) reassociate(off)
    return acc + d * dot;
}
static inline float f4_sum4(float4 v) {
#pragma clang fp contract(off) reassociate(off)
    return (v.x + v.y + v.z) + v.w;
}

kernel void k_mvg_q4_K(MV_PARAMS) {
#pragma clang fp contract(off) reassociate(off)
    int col_lo = (int)tgpig.y * a.col_tile;
    int ncol = min(min(a.col_tile, MVFC_COLS), a.n_col - col_lo);
    int nb = a.n_in / 256;
    int ix = tiisg >> 4, tid = tiisg & 15;
    int jj = tid >> 2, ir = tid & 3, l0 = ir * 8;
    bool hi = jj >= 2;
    int soff = (jj * 2) & 3;
    if (a.col_tile <= 1) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG4_NR;
        if (row0 >= (uint)a.n_out || ncol <= 0) return;
        device const float *x = x_all + (ulong)col_lo * a.x_stride;
        device float *y = y_all + (ulong)col_lo * a.y_stride;
        float s[MVG4_NR] = {0, 0};
        for (int b = ix; b < nb; b += 2) {
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + jj * 64 + l0);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            for (int r = 0; r < MVG4_NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 144;
                float d = (float)*(device const half *)blk;
                float dmin = (float)*(device const half *)(blk + 2);
                device const uchar *qsc = blk + 4;
                ushort B = *(device const ushort *)(qsc + soff);
                ushort C = *(device const ushort *)(qsc + soff + 4);
                ushort A = *(device const ushort *)(qsc + soff + 8);
                ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
                ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
                uchar s1 = sc & 0xFF, s2 = sc >> 8, m1 = mn & 0xFF, m2 = mn >> 8;
                device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + jj * 32 + l0);
                uchar4 q0 = q4[0], q1 = q4[1];
                float4 t1 = fma(float4(q0 & 0xF), xl0, float4(q1 & 0xF) * xl1);
                float4 t2 = fma(float4(q0 >> 4),  xh0, float4(q1 >> 4)  * xh1);
                s[r] = q4k_tail_acc(s[r], d, s1, f4_sum4(t1),
                                    dmin, m1, sx1, s2, f4_sum4(t2), m2, sx2);
            }
        }
        for (int r = 0; r < MVG4_NR; r++) {
            uint row = row0 + r;
            float v = simd_sum(s[r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
        }
        return;
    }
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG4_NR;
    if (row0 >= (uint)a.n_out || ncol <= 0) return;
    float s[MVFC_COLS][MVG4_NR];
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) { s[c][0] = 0.0f; s[c][1] = 0.0f; }
    bool r1_ok = (row0 + 1u) < (uint)a.n_out;
    for (int b = ix; b < nb; b += 2) {
        float d[MVG4_NR], dmin[MVG4_NR];
        uint scmn[MVG4_NR];
        uchar4 q0[MVG4_NR], q1[MVG4_NR];
        #pragma unroll
        for (int r = 0; r < MVG4_NR; r++) {
            if (r == 1 && !r1_ok) break;
            uint row = row0 + (uint)r;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 144;
            d[r] = (float)*(device const half *)blk;
            dmin[r] = (float)*(device const half *)(blk + 2);
            device const uchar *qsc = blk + 4;
            ushort B = *(device const ushort *)(qsc + soff);
            ushort C = *(device const ushort *)(qsc + soff + 4);
            ushort A = *(device const ushort *)(qsc + soff + 8);
            ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
            ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
            scmn[r] = (uint)sc | ((uint)mn << 16);
            device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + jj * 32 + l0);
            q0[r] = q4[0]; q1[r] = q4[1];
        }
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++) {
            if (c >= ncol) break;
            device const float *x = x_all + (ulong)(col_lo + c) * a.x_stride;
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + jj * 64 + l0);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            {
                float4 t1 = fma(float4(q0[0] & 0xF), xl0, float4(q1[0] & 0xF) * xl1);
                float4 t2 = fma(float4(q0[0] >> 4),  xh0, float4(q1[0] >> 4)  * xh1);
                uint sm = scmn[0];
                s[c][0] = q4k_tail_acc(s[c][0], d[0], (uchar)(sm & 0xFFu), f4_sum4(t1),
                                       dmin[0], (uchar)((sm >> 16) & 0xFFu), sx1,
                                       (uchar)((sm >> 8) & 0xFFu), f4_sum4(t2),
                                       (uchar)(sm >> 24), sx2);
            }
            if (r1_ok) {
                float4 t1 = fma(float4(q0[1] & 0xF), xl0, float4(q1[1] & 0xF) * xl1);
                float4 t2 = fma(float4(q0[1] >> 4),  xh0, float4(q1[1] >> 4)  * xh1);
                uint sm = scmn[1];
                s[c][1] = q4k_tail_acc(s[c][1], d[1], (uchar)(sm & 0xFFu), f4_sum4(t1),
                                       dmin[1], (uchar)((sm >> 16) & 0xFFu), sx1,
                                       (uchar)((sm >> 8) & 0xFFu), f4_sum4(t2),
                                       (uchar)(sm >> 24), sx2);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) {
        if (c >= ncol) break;
        device float *y = y_all + (ulong)(col_lo + c) * a.y_stride;
        #pragma unroll
        for (int r = 0; r < MVG4_NR; r++) {
            uint row = row0 + (uint)r;
            float v = simd_sum(s[c][r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
        }
    }
}

// The narrow-slice Q6_K decode matvec (k_mvg_q6_K): 16 contiguous lanes share
// a superblock (two superblocks per simdgroup step, zero tail waste on 6656 /
// 19968 widths, 16 float activation registers per lane), serving two output
// rows per simdgroup on solo decode and four rows per simdgroup on multi-column tiles.
#define MVG6_NR 2
kernel void k_mvg_q6_K(MV_PARAMS) {
#pragma clang fp contract(off) reassociate(off)
    int col_lo = (int)tgpig.y * a.col_tile;
    int ncol = min(min(a.col_tile, MVFC_COLS), a.n_col - col_lo);
    int col_hi = col_lo + ncol;
    int nb = a.n_in / 256;
    if (nb == 1 && a.n_out >= 1024) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG6_NR;
        if (row0 >= (uint)a.n_out || ncol <= 0) return;
        int tid16 = tiisg >> 1;
        int ip = tid16 >> 3, il = tid16 & 7, l0 = il * 4 + (int)(tiisg & 1) * 2;
        int is = ip * 8 + (l0 >> 4);
        for (int col = col_lo; col < col_hi; col++) {
            device const float *x = x_all + (ulong)col * a.x_stride;
            device float *y = y_all + (ulong)col * a.y_stride;
            device const float *xp = x + ip * 128 + l0;
            float2 x0 = *(device const packed_float2 *)(xp + 0);
            float2 x1 = *(device const packed_float2 *)(xp + 32);
            float2 x2 = *(device const packed_float2 *)(xp + 64);
            float2 x3 = *(device const packed_float2 *)(xp + 96);
            float s[MVG6_NR] = {0, 0};
            for (int r = 0; r < MVG6_NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const uchar *blk = wb + a.w_off + (ulong)row * 210;
                uchar2 lo = *(device const packed_uchar2 *)(blk + ip * 64 + l0);
                uchar2 hi = *(device const packed_uchar2 *)(blk + ip * 64 + 32 + l0);
                uchar2 h  = *(device const packed_uchar2 *)(blk + 128 + ip * 32 + l0);
                device const char *sc = (device const char *)(blk + 192) + is;
                float d = (float)*(device const half *)(blk + 208);
                float2 a0 = (float2(lo & 0xF) + float2((h >> 0) & 3) * 16.0f - 32.0f) * x0;
                float2 a1 = (float2(hi & 0xF) + float2((h >> 2) & 3) * 16.0f - 32.0f) * x1;
                float2 a2 = (float2(lo >> 4)  + float2((h >> 4) & 3) * 16.0f - 32.0f) * x2;
                float2 a3 = (float2(hi >> 4)  + float2((h >> 6) & 3) * 16.0f - 32.0f) * x3;
                s[r] = d * (sc[0] * (a0.x + a0.y) + sc[2] * (a1.x + a1.y) +
                            sc[4] * (a2.x + a2.y) + sc[6] * (a3.x + a3.y));
            }
            for (int r = 0; r < MVG6_NR; r++) {
                uint row = row0 + r;
                float v = simd_sum(s[r]);
                if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
            }
        }
        return;
    }
    int ix = tiisg >> 4, tid = tiisg & 15;
    int ip = tid >> 3, il = tid & 7, l0 = il * 4, is = ip * 8 + (l0 >> 4);
    if (a.col_tile <= 1) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG6_NR;
        if (row0 >= (uint)a.n_out || ncol <= 0) return;
        device const float *x = x_all + (ulong)col_lo * a.x_stride;
        device float *y = y_all + (ulong)col_lo * a.y_stride;
        float s[MVG6_NR] = {0, 0};
        for (int b = ix; b < nb; b += 2) {
            device const packed_float4 *xp = (device const packed_float4 *)(x + b * 256 + ip * 128 + l0);
            float4 x0 = xp[0], x1 = xp[8], x2 = xp[16], x3 = xp[24];
            for (int r = 0; r < MVG6_NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 210;
                uchar4 lo = *(device const packed_uchar4 *)(blk + ip * 64 + l0);
                uchar4 hi = *(device const packed_uchar4 *)(blk + ip * 64 + 32 + l0);
                uchar4 h  = *(device const packed_uchar4 *)(blk + 128 + ip * 32 + l0);
                device const char *sc = (device const char *)(blk + 192) + is;
                float d = (float)*(device const half *)(blk + 208);
                float4 a0 = fma(float4((h >> 0) & 3), 16.0f, float4(lo & 0xF) - 32.0f) * x0;
                float4 a1 = fma(float4((h >> 2) & 3), 16.0f, float4(hi & 0xF) - 32.0f) * x1;
                float4 a2 = fma(float4((h >> 4) & 3), 16.0f, float4(lo >> 4)  - 32.0f) * x2;
                float4 a3 = fma(float4((h >> 6) & 3), 16.0f, float4(hi >> 4)  - 32.0f) * x3;
                s[r] = q6k_tail_acc(s[r], d, sc[0], f4_sum4(a0), sc[2], f4_sum4(a1),
                                    sc[4], f4_sum4(a2), sc[6], f4_sum4(a3));
            }
        }
        for (int r = 0; r < MVG6_NR; r++) {
            uint row = row0 + r;
            float v = simd_sum(s[r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
        }
        return;
    }
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG6_NR;
    if (row0 >= (uint)a.n_out || ncol <= 0) return;
    float s[MVFC_COLS][MVG6_NR];
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) { s[c][0] = 0.0f; s[c][1] = 0.0f; }
    bool r1_ok = (row0 + 1u) < (uint)a.n_out;
    for (int b = ix; b < nb; b += 2) {
        float d[MVG6_NR];
        char4 scv[MVG6_NR];
        uchar4 lo[MVG6_NR], hi[MVG6_NR], h[MVG6_NR];
        #pragma unroll
        for (int r = 0; r < MVG6_NR; r++) {
            if (r == 1 && !r1_ok) break;
            uint row = row0 + (uint)r;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 210;
            lo[r] = *(device const packed_uchar4 *)(blk + ip * 64 + l0);
            hi[r] = *(device const packed_uchar4 *)(blk + ip * 64 + 32 + l0);
            h[r]  = *(device const packed_uchar4 *)(blk + 128 + ip * 32 + l0);
            device const char *sc = (device const char *)(blk + 192) + is;
            scv[r] = char4(sc[0], sc[2], sc[4], sc[6]);
            d[r] = (float)*(device const half *)(blk + 208);
        }
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++) {
            if (c >= ncol) break;
            device const float *x = x_all + (ulong)(col_lo + c) * a.x_stride;
            device const packed_float4 *xp = (device const packed_float4 *)(x + b * 256 + ip * 128 + l0);
            float4 x0 = xp[0], x1 = xp[8], x2 = xp[16], x3 = xp[24];
            {
                float4 a0 = fma(float4((h[0] >> 0) & 3), 16.0f, float4(lo[0] & 0xF) - 32.0f) * x0;
                float4 a1 = fma(float4((h[0] >> 2) & 3), 16.0f, float4(hi[0] & 0xF) - 32.0f) * x1;
                float4 a2 = fma(float4((h[0] >> 4) & 3), 16.0f, float4(lo[0] >> 4)  - 32.0f) * x2;
                float4 a3 = fma(float4((h[0] >> 6) & 3), 16.0f, float4(hi[0] >> 4)  - 32.0f) * x3;
                char4 sv = scv[0];
                s[c][0] = q6k_tail_acc(s[c][0], d[0], sv.x, f4_sum4(a0), sv.y, f4_sum4(a1),
                                       sv.z, f4_sum4(a2), sv.w, f4_sum4(a3));
            }
            if (r1_ok) {
                float4 a0 = fma(float4((h[1] >> 0) & 3), 16.0f, float4(lo[1] & 0xF) - 32.0f) * x0;
                float4 a1 = fma(float4((h[1] >> 2) & 3), 16.0f, float4(hi[1] & 0xF) - 32.0f) * x1;
                float4 a2 = fma(float4((h[1] >> 4) & 3), 16.0f, float4(lo[1] >> 4)  - 32.0f) * x2;
                float4 a3 = fma(float4((h[1] >> 6) & 3), 16.0f, float4(hi[1] >> 4)  - 32.0f) * x3;
                char4 sv = scv[1];
                s[c][1] = q6k_tail_acc(s[c][1], d[1], sv.x, f4_sum4(a0), sv.y, f4_sum4(a1),
                                       sv.z, f4_sum4(a2), sv.w, f4_sum4(a3));
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) {
        if (c >= ncol) break;
        device float *y = y_all + (ulong)(col_lo + c) * a.y_stride;
        #pragma unroll
        for (int r = 0; r < MVG6_NR; r++) {
            uint row = row0 + (uint)r;
            float v = simd_sum(s[c][r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
        }
    }
}

// Narrow-slice decode matvecs for Q5_K (16 contiguous lanes/SB, NR=2 solo,
// NR=4 multi-column), Q8_0 (4-simdgroup K-cooperative NR=2 rows/TG so narrow
// 256-row K/V projections saturate all GPU cores alongside tall projections),
// and 4-row Q4_0, Q2_K, Q3_K, IQ4_NL, IQ4_XS, IQ2/IQ3 codebooks, BF16 and F16.
#define MVG5_NR 2
kernel void k_mvg_q5_K(MV_PARAMS) {
#pragma clang fp contract(off) reassociate(off)
    int col_lo = (int)tgpig.y * a.col_tile;
    int ncol = min(min(a.col_tile, MVFC_COLS), a.n_col - col_lo);
    int nb = a.n_in / 256;
    int ix = tiisg >> 4, tid = tiisg & 15;
    int jj = tid >> 2, ir = tid & 3, l0 = ir * 8;
    bool hi = jj >= 2;
    uchar u1 = (uchar)(1u << (2 * jj)), u2 = (uchar)(2u << (2 * jj));
    int soff = (jj * 2) & 3;
    if (a.col_tile <= 1) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG5_NR;
        if (row0 >= (uint)a.n_out || ncol <= 0) return;
        device const float *x = x_all + (ulong)col_lo * a.x_stride;
        device float *y = y_all + (ulong)col_lo * a.y_stride;
        float s[MVG5_NR] = {0, 0};
        for (int b = ix; b < nb; b += 2) {
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + jj * 64 + l0);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            for (int r = 0; r < MVG5_NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 176;
                float d = (float)*(device const half *)blk;
                float dmin = (float)*(device const half *)(blk + 2);
                device const uchar *qsc = blk + 4;
                ushort B = *(device const ushort *)(qsc + soff);
                ushort C = *(device const ushort *)(qsc + soff + 4);
                ushort A = *(device const ushort *)(qsc + soff + 8);
                ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
                ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
                uchar s1 = sc & 0xFF, s2 = sc >> 8, m1 = mn & 0xFF, m2 = mn >> 8;
                device const packed_uchar4 *q4  = (device const packed_uchar4 *)(blk + 48 + jj * 32 + l0);
                device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(blk + 16 + l0);
                uchar4 q0 = q4[0], q1 = q4[1], h0 = qh4[0], h1 = qh4[1];
                float4 t1 = fma(float4(q0 & 0xF) + select(float4(0.0f), float4(16.0f), (h0 & u1) != 0), xl0,
                               (float4(q1 & 0xF) + select(float4(0.0f), float4(16.0f), (h1 & u1) != 0)) * xl1);
                float4 t2 = fma(float4(q0 >> 4)  + select(float4(0.0f), float4(16.0f), (h0 & u2) != 0), xh0,
                               (float4(q1 >> 4)  + select(float4(0.0f), float4(16.0f), (h1 & u2) != 0)) * xh1);
                s[r] = q4k_tail_acc(s[r], d, s1, f4_sum4(t1),
                                    dmin, m1, sx1, s2, f4_sum4(t2), m2, sx2);
            }
        }
        for (int r = 0; r < MVG5_NR; r++) {
            uint row = row0 + r;
            float v = simd_sum(s[r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
        }
        return;
    }
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG5_NR;
    if (row0 >= (uint)a.n_out || ncol <= 0) return;
    float s[MVFC_COLS][MVG5_NR];
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) { s[c][0] = 0.0f; s[c][1] = 0.0f; }
    bool r1_ok = (row0 + 1u) < (uint)a.n_out;
    for (int b = ix; b < nb; b += 2) {
        float d[MVG5_NR], dmin[MVG5_NR];
        uint scmn[MVG5_NR];
        uchar4 q0[MVG5_NR], q1[MVG5_NR], h0[MVG5_NR], h1[MVG5_NR];
        #pragma unroll
        for (int r = 0; r < MVG5_NR; r++) {
            if (r == 1 && !r1_ok) break;
            uint row = row0 + (uint)r;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 176;
            d[r] = (float)*(device const half *)blk;
            dmin[r] = (float)*(device const half *)(blk + 2);
            device const uchar *qsc = blk + 4;
            ushort B = *(device const ushort *)(qsc + soff);
            ushort C = *(device const ushort *)(qsc + soff + 4);
            ushort A = *(device const ushort *)(qsc + soff + 8);
            ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
            ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
            scmn[r] = (uint)sc | ((uint)mn << 16);
            device const packed_uchar4 *q4  = (device const packed_uchar4 *)(blk + 48 + jj * 32 + l0);
            device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(blk + 16 + l0);
            q0[r] = q4[0]; q1[r] = q4[1]; h0[r] = qh4[0]; h1[r] = qh4[1];
        }
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++) {
            if (c >= ncol) break;
            device const float *x = x_all + (ulong)(col_lo + c) * a.x_stride;
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + jj * 64 + l0);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            {
                float4 t1 = fma(float4(q0[0] & 0xF) + select(float4(0.0f), float4(16.0f), (h0[0] & u1) != 0), xl0,
                               (float4(q1[0] & 0xF) + select(float4(0.0f), float4(16.0f), (h1[0] & u1) != 0)) * xl1);
                float4 t2 = fma(float4(q0[0] >> 4)  + select(float4(0.0f), float4(16.0f), (h0[0] & u2) != 0), xh0,
                               (float4(q1[0] >> 4)  + select(float4(0.0f), float4(16.0f), (h1[0] & u2) != 0)) * xh1);
                uint sm = scmn[0];
                s[c][0] = q4k_tail_acc(s[c][0], d[0], (uchar)(sm & 0xFFu), f4_sum4(t1),
                                       dmin[0], (uchar)((sm >> 16) & 0xFFu), sx1,
                                       (uchar)((sm >> 8) & 0xFFu), f4_sum4(t2),
                                       (uchar)(sm >> 24), sx2);
            }
            if (r1_ok) {
                float4 t1 = fma(float4(q0[1] & 0xF) + select(float4(0.0f), float4(16.0f), (h0[1] & u1) != 0), xl0,
                               (float4(q1[1] & 0xF) + select(float4(0.0f), float4(16.0f), (h1[1] & u1) != 0)) * xl1);
                float4 t2 = fma(float4(q0[1] >> 4)  + select(float4(0.0f), float4(16.0f), (h0[1] & u2) != 0), xh0,
                               (float4(q1[1] >> 4)  + select(float4(0.0f), float4(16.0f), (h1[1] & u2) != 0)) * xh1);
                uint sm = scmn[1];
                s[c][1] = q4k_tail_acc(s[c][1], d[1], (uchar)(sm & 0xFFu), f4_sum4(t1),
                                       dmin[1], (uchar)((sm >> 16) & 0xFFu), sx1,
                                       (uchar)((sm >> 8) & 0xFFu), f4_sum4(t2),
                                       (uchar)(sm >> 24), sx2);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) {
        if (c >= ncol) break;
        device float *y = y_all + (ulong)(col_lo + c) * a.y_stride;
        #pragma unroll
        for (int r = 0; r < MVG5_NR; r++) {
            uint row = row0 + (uint)r;
            float v = simd_sum(s[c][r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
        }
    }
}

// Tall Q8_0 matrices (n_out >= 1024) take 4 rows/simdgroup barrier-free (16 rows/TG)
// so x is reused 4x in registers with zero threadgroup barriers; narrow projections
// (n_out < 1024, e.g. GQA wk/wv with 256 rows) split K across 4 simdgroups (2 rows/TG)
// to saturate all 40 GPU cores.
kernel void k_mvg_q8_0(MV_PARAMS) {
#pragma clang fp contract(off) reassociate(off)
    if (a.n_out >= 1024) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
        if (row0 >= (uint)a.n_out) return;
        int col_lo = (int)tgpig.y * a.col_tile;
        int ncol = min(min(a.col_tile, MVFC_COLS), a.n_col - col_lo);
        int nb = a.n_in / 32;
        int il = tiisg & 3;
        if (ncol == 1) {
            device const float *x = x_all + (ulong)col_lo * a.x_stride;
            device float *y = y_all + (ulong)col_lo * a.y_stride;
            float s[MVG_NR] = {0, 0, 0, 0};
            for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
                device const packed_float4 *xp = (device const packed_float4 *)(x + b * 32 + il * 8);
                float4 x0 = xp[0], x1 = xp[1];
                for (int r = 0; r < MVG_NR; r++) {
                    uint row = row0 + r;
                    if (row >= (uint)a.n_out) break;
                    device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 34;
                    float d = (float)*(device const half *)blk;
                    device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2 + il * 8);
                    float4 t = fma(float4(q4[1]), x1, float4(q4[0]) * x0);
                    s[r] = q80_tail_acc(s[r], d, f4_sum4(t));
                }
            }
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + r;
                float v = simd_sum(s[r]);
                if (tiisg == 0 && row < (uint)a.n_out)
                    y[row] = a.has_bias ? v + bias[row] : v;
            }
            return;
        }
        float s[MVFC_COLS][MVG_NR];
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++)
            #pragma unroll
            for (int r = 0; r < MVG_NR; r++) s[c][r] = 0;
        for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
            float d[MVG_NR];
            char4 q0[MVG_NR], q1[MVG_NR];
            #pragma unroll
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + (uint)r;
                if (row >= (uint)a.n_out) break;
                device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 34;
                d[r] = (float)*(device const half *)blk;
                device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2 + il * 8);
                q0[r] = q4[0]; q1[r] = q4[1];
            }
            #pragma unroll
            for (int c = 0; c < MVFC_COLS; c++) {
                if (c >= ncol) break;
                device const float *x = x_all + (ulong)(col_lo + c) * a.x_stride;
                device const packed_float4 *xp = (device const packed_float4 *)(x + b * 32 + il * 8);
                float4 x0 = xp[0], x1 = xp[1];
                #pragma unroll
                for (int r = 0; r < MVG_NR; r++) {
                    if (row0 + (uint)r >= (uint)a.n_out) break;
                    float4 t = fma(float4(q1[r]), x1, float4(q0[r]) * x0);
                    s[c][r] = q80_tail_acc(s[c][r], d[r], f4_sum4(t));
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++) {
            if (c >= ncol) break;
            device float *y = y_all + (ulong)(col_lo + c) * a.y_stride;
            #pragma unroll
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + (uint)r;
                float v = simd_sum(s[c][r]);
                if (tiisg == 0 && row < (uint)a.n_out)
                    y[row] = a.has_bias ? v + bias[row] : v;
            }
        }
        return;
    }
    threadgroup float red[8];
    uint row0 = tgpig.x * 2;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int nb = a.n_in / 32;
    int il = tiisg & 3;
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[2] = {0, 0};
    for (int b = (int)sgitg * 8 + (int)(tiisg >> 2); b < nb; b += 32) {
        device const packed_float4 *xp = (device const packed_float4 *)(x + b * 32 + il * 8);
        float4 x0 = xp[0], x1 = xp[1];
        for (int r = 0; r < 2; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 34;
            float d = (float)*(device const half *)blk;
            device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2 + il * 8);
            float4 t = fma(float4(q4[1]), x1, float4(q4[0]) * x0);
            s[r] += d * (t.x + t.y + t.z + t.w);
        }
    }
    for (int r = 0; r < 2; r++) {
        float v = simd_sum(s[r]);
        if (tiisg == 0) red[r * 4 + sgitg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg < 2) {
        uint row = row0 + tiisg;
        if (row < (uint)a.n_out) {
            float v = (red[tiisg * 4 + 0] + red[tiisg * 4 + 1]) + (red[tiisg * 4 + 2] + red[tiisg * 4 + 3]);
            y[row] = a.has_bias ? v + bias[row] : v;
        }
    }
    if (col + 1 < col_hi) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_mvg_q4_0(MV_PARAMS) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int nb = a.n_in / 32;
    int il = tiisg & 3;
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[MVG_NR] = {0, 0, 0, 0};
    for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
        float4 xl = *(device const packed_float4 *)(x + b * 32 + il * 4);
        float4 xh = *(device const packed_float4 *)(x + b * 32 + 16 + il * 4);
        float4 xsum = xl + xh;
        float sx = xsum.x + xsum.y + xsum.z + xsum.w;
        for (int r = 0; r < MVG_NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 18;
            float d = (float)*(device const half *)blk;
            uchar4 qq = *(device const packed_uchar4 *)(blk + 2 + il * 4);
            float4 t = float4(qq & 0xF) * xl;
            t = fma(float4(qq >> 4), xh, t);
            s[r] += d * ((t.x + t.y + t.z + t.w) - 8.0f * sx);
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

kernel void k_mvg_q2_K(MV_PARAMS) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int nb = a.n_in / 256;
    int ix = tiisg >> 4, tid = tiisg & 15, il = tid >> 1, sub = (tid & 1) * 8;
    int half_i = il >> 2, pair = (il >> 1) & 1, g = il & 1;
    uchar sh0 = (uchar)(pair * 4), sh1 = (uchar)(sh0 + 2);
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[MVG_NR] = {0, 0, 0, 0};
    for (int b = ix; b < nb; b += 2) {
        device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + half_i * 128 + pair * 64 + g * 16 + sub);
        float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
        float4 sl = xl0 + xl1, sh = xh0 + xh1;
        float sx0 = sl.x + sl.y + sl.z + sl.w, sx1 = sh.x + sh.y + sh.z + sh.w;
        for (int r = 0; r < MVG_NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 84;
            float d    = (float)*(device const half *)(blk + 80);
            float dmin = (float)*(device const half *)(blk + 82);
            uchar c0 = blk[half_i * 8 + pair * 4 + g];
            uchar c1 = blk[half_i * 8 + pair * 4 + 2 + g];
            device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + half_i * 32 + g * 16 + sub);
            uchar4 q0 = q4[0], q1 = q4[1];
            float4 t0 = fma(float4((q1 >> sh0) & 3), xl1, float4((q0 >> sh0) & 3) * xl0);
            float4 t1 = fma(float4((q1 >> sh1) & 3), xh1, float4((q0 >> sh1) & 3) * xh0);
            s[r] += d * (c0 & 0xF) * (t0.x + t0.y + t0.z + t0.w) - dmin * (c0 >> 4) * sx0 +
                    d * (c1 & 0xF) * (t1.x + t1.y + t1.z + t1.w) - dmin * (c1 >> 4) * sx1;
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

kernel void k_mvg_q3_K(MV_PARAMS) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int nb = a.n_in / 256;
    int il = tiisg & 7, half_i = il >> 2, pair = (il >> 1) & 1, g = il & 1;
    uchar sh0 = (uchar)(pair * 4), sh1 = (uchar)(sh0 + 2);
    uchar m0  = (uchar)(1u << (half_i * 4 + pair * 2)), m1 = (uchar)(m0 << 1);
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[MVG_NR] = {0, 0, 0, 0};
    for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
        device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + half_i * 128 + pair * 64 + g * 16);
        device const packed_float4 *xh4 = xl4 + 8;
        float4 xl[4], xh[4];
        for (int k = 0; k < 4; k++) { xl[k] = xl4[k]; xh[k] = xh4[k]; }
        for (int r = 0; r < MVG_NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 110;
            float d_all = (float)*(device const half *)(blk + 108);
            char sc[16];
            q3k_scales(blk + 96, sc);
            float d0 = d_all * (float)((int)sc[half_i * 8 + pair * 4 + g] - 32);
            float d1 = d_all * (float)((int)sc[half_i * 8 + pair * 4 + 2 + g] - 32);
            device const packed_uchar4 *hm4 = (device const packed_uchar4 *)(blk + g * 16);
            device const packed_uchar4 *q4  = (device const packed_uchar4 *)(blk + 32 + half_i * 32 + g * 16);
            float4 t0 = 0, t1 = 0;
            for (int k = 0; k < 4; k++) {
                uchar4 qq = q4[k], hh = hm4[k];
                float4 c0 = float4(int4((qq >> sh0) & 3) - select(int4(4), int4(0), (hh & m0) != 0));
                float4 c1 = float4(int4((qq >> sh1) & 3) - select(int4(4), int4(0), (hh & m1) != 0));
                t0 = fma(c0, xl[k], t0);
                t1 = fma(c1, xh[k], t1);
            }
            s[r] += d0 * (t0.x + t0.y + t0.z + t0.w) + d1 * (t1.x + t1.y + t1.z + t1.w);
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

kernel void k_mvg_iq4_nl(MV_PARAMS) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int nb = a.n_in / 32;
    int il = tiisg & 3;
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[MVG_NR] = {0, 0, 0, 0};
    for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
        float4 xl = *(device const packed_float4 *)(x + b * 32 + il * 4);
        float4 xh = *(device const packed_float4 *)(x + b * 32 + 16 + il * 4);
        for (int r = 0; r < MVG_NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 18;
            float d = (float)*(device const half *)blk;
            uchar4 qq = *(device const packed_uchar4 *)(blk + 2 + il * 4);
            float4 vl = float4(kvalues_iq4nl[qq.x & 0xF], kvalues_iq4nl[qq.y & 0xF],
                               kvalues_iq4nl[qq.z & 0xF], kvalues_iq4nl[qq.w & 0xF]);
            float4 vh = float4(kvalues_iq4nl[qq.x >> 4],  kvalues_iq4nl[qq.y >> 4],
                               kvalues_iq4nl[qq.z >> 4],  kvalues_iq4nl[qq.w >> 4]);
            float4 t = fma(vh, xh, vl * xl);
            s[r] += d * (t.x + t.y + t.z + t.w);
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

kernel void k_mvg_iq4_xs(MV_PARAMS) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int nb = a.n_in / 256;
    int ib = tiisg & 7;
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[MVG_NR] = {0, 0, 0, 0};
    for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
        device const packed_float4 *xp = (device const packed_float4 *)(x + b * 256 + ib * 32);
        float4 xl[4], xh[4];
        for (int k = 0; k < 4; k++) { xl[k] = xp[k]; xh[k] = xp[k + 4]; }
        for (int r = 0; r < MVG_NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 136;
            float d = (float)*(device const half *)blk;
            uint sh = (uint)blk[2] | ((uint)blk[3] << 8);
            int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 8 + ib * 16);
            float4 t = 0;
            for (int k = 0; k < 4; k++) {
                uchar4 qq = q4[k];
                float4 vl = float4(kvalues_iq4nl[qq.x & 0xF], kvalues_iq4nl[qq.y & 0xF],
                                   kvalues_iq4nl[qq.z & 0xF], kvalues_iq4nl[qq.w & 0xF]);
                float4 vh = float4(kvalues_iq4nl[qq.x >> 4],  kvalues_iq4nl[qq.y >> 4],
                                   kvalues_iq4nl[qq.z >> 4],  kvalues_iq4nl[qq.w >> 4]);
                t = fma(vl, xl[k], t);
                t = fma(vh, xh[k], t);
            }
            s[r] += dl * (t.x + t.y + t.z + t.w);
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

#define IQ_MVG(NAME, BS, DEC) \
kernel void NAME(MV_PARAMS) { \
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR; \
    if (row0 >= (uint)a.n_out) return; \
    int col_lo = (int)tgpig.y * a.col_tile; \
    int col_hi = min(col_lo + a.col_tile, a.n_col); \
    int nb = a.n_in / 256; \
    int ix = tiisg >> 4, tid = tiisg & 15, ib = tid >> 1, l0 = (tid & 1) * 2; \
    for (int col = col_lo; col < col_hi; col++) { \
    device const float *x = x_all + (ulong)col * a.x_stride; \
    device float *y = y_all + (ulong)col * a.y_stride; \
    float s[MVG_NR] = {0, 0, 0, 0}; \
    for (int b = ix; b < nb; b += 2) { \
        device const packed_float4 *xp = (device const packed_float4 *)(x + b * 256 + tid * 16); \
        float4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3]; \
        for (int r = 0; r < MVG_NR; r++) { \
            uint row = row0 + r; \
            if (row >= (uint)a.n_out) break; \
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * BS; \
            float w0[8], w1[8]; \
            DEC(blk, ib, l0,     w0); \
            DEC(blk, ib, l0 + 1, w1); \
            float4 t = float4(w0[0], w0[1], w0[2], w0[3]) * xv0; \
            t = fma(float4(w0[4], w0[5], w0[6], w0[7]), xv1, t); \
            t = fma(float4(w1[0], w1[1], w1[2], w1[3]), xv2, t); \
            t = fma(float4(w1[4], w1[5], w1[6], w1[7]), xv3, t); \
            s[r] += t.x + t.y + t.z + t.w; \
        } \
    } \
    for (int r = 0; r < MVG_NR; r++) { \
        uint row = row0 + r; \
        float v = simd_sum(s[r]); \
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v; \
    } \
    } \
}
IQ_MVG(k_mvg_iq2_xxs, 66,  iq2xxs_dec8)
IQ_MVG(k_mvg_iq2_xs,  74,  iq2xs_dec8)
IQ_MVG(k_mvg_iq2_s,   82,  iq2s_dec8)
IQ_MVG(k_mvg_iq3_xxs, 98,  iq3xxs_dec8)
IQ_MVG(k_mvg_iq3_s,   110, iq3s_dec8)

kernel void k_mvg_bf16(MV_PARAMS) {
    if (a.n_out < 1024 && (a.n_in & 3) == 0) {
        threadgroup float red[8];
        uint row0 = tgpig.x * 2;
        if (row0 >= (uint)a.n_out) return;
        int col_lo = (int)tgpig.y * a.col_tile;
        int col_hi = min(col_lo + a.col_tile, a.n_col);
        int n4 = a.n_in >> 2;
        int tid = (int)sgitg * 32 + (int)tiisg;
        for (int col = col_lo; col < col_hi; col++) {
            device const packed_float4 *x4 = (device const packed_float4 *)(x_all + (ulong)col * a.x_stride);
            device float *y = y_all + (ulong)col * a.y_stride;
            float4 acc[2] = {0, 0};
            for (int i = tid; i < n4; i += 128) {
                float4 xv = x4[i];
                for (int r = 0; r < 2; r++) {
                    uint row = row0 + r;
                    if (row >= (uint)a.n_out) break;
                    device const packed_ushort4 *w4 =
                        (device const packed_ushort4 *)((device const ushort *)(wb + a.w_off) + (ulong)row * a.n_in);
                    ushort4 h = w4[i];
                    float4 wv = float4(as_type<float>((uint)h.x << 16),
                                       as_type<float>((uint)h.y << 16),
                                       as_type<float>((uint)h.z << 16),
                                       as_type<float>((uint)h.w << 16));
                    acc[r] = fma(wv, xv, acc[r]);
                }
            }
            for (int r = 0; r < 2; r++) {
                float v = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
                if (tiisg == 0) red[r * 4 + sgitg] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == 0 && tiisg < 2) {
                uint row = row0 + tiisg;
                if (row < (uint)a.n_out) {
                    float v = (red[tiisg * 4 + 0] + red[tiisg * 4 + 1]) +
                              (red[tiisg * 4 + 2] + red[tiisg * 4 + 3]);
                    y[row] = a.has_bias ? v + bias[row] : v;
                }
            }
            if (col + 1 < col_hi) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[MVG_NR] = {0, 0, 0, 0};
    if ((a.n_in & 3) == 0) {
        int n4 = a.n_in >> 2;
        device const packed_float4 *x4 = (device const packed_float4 *)x;
        float4 acc[MVG_NR] = {0, 0, 0, 0};
        for (int i = (int)tiisg; i < n4; i += 32) {
            float4 xv = x4[i];
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const packed_ushort4 *w4 =
                    (device const packed_ushort4 *)((device const ushort *)(wb + a.w_off) + (ulong)row * a.n_in);
                ushort4 h = w4[i];
                float4 wv = float4(as_type<float>((uint)h.x << 16),
                                   as_type<float>((uint)h.y << 16),
                                   as_type<float>((uint)h.z << 16),
                                   as_type<float>((uint)h.w << 16));
                acc[r] = fma(wv, xv, acc[r]);
            }
        }
        for (int r = 0; r < MVG_NR; r++) s[r] = acc[r].x + acc[r].y + acc[r].z + acc[r].w;
    } else {
        for (int i = (int)tiisg; i < a.n_in; i += 32) {
            float xv = x[i];
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const ushort *rw = (device const ushort *)(wb + a.w_off) + (ulong)row * a.n_in;
                s[r] += bf16_to_f32_m(rw[i]) * xv;
            }
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

kernel void k_mvg_f16(MV_PARAMS) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[MVG_NR] = {0, 0, 0, 0};
    if ((a.n_in & 3) == 0) {
        int n4 = a.n_in >> 2;
        device const packed_float4 *x4 = (device const packed_float4 *)x;
        float4 acc[MVG_NR] = {0, 0, 0, 0};
        for (int i = (int)tiisg; i < n4; i += 32) {
            float4 xv = x4[i];
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const packed_half4 *w4 =
                    (device const packed_half4 *)((device const half *)(wb + a.w_off) + (ulong)row * a.n_in);
                acc[r] = fma(float4(w4[i]), xv, acc[r]);
            }
        }
        for (int r = 0; r < MVG_NR; r++) s[r] = acc[r].x + acc[r].y + acc[r].z + acc[r].w;
    } else {
        for (int i = (int)tiisg; i < a.n_in; i += 32) {
            float xv = x[i];
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const half *rw = (device const half *)(wb + a.w_off) + (ulong)row * a.n_in;
                s[r] += (float)rw[i] * xv;
            }
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

kernel void k_mvg_f32(MV_PARAMS) {
    if (a.n_out >= 1024) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
        if (row0 >= (uint)a.n_out) return;
        int col_lo = (int)tgpig.y * a.col_tile;
        int col_hi = min(col_lo + a.col_tile, a.n_col);
        int n4 = a.n_in >> 2;
        for (int col = col_lo; col < col_hi; col++) {
            device const packed_float4 *x4 = (device const packed_float4 *)(x_all + (ulong)col * a.x_stride);
            device float *y = y_all + (ulong)col * a.y_stride;
            float4 acc[MVG_NR] = {0, 0, 0, 0};
            for (int i = (int)tiisg; i < n4; i += 32) {
                float4 xv = x4[i];
                for (int r = 0; r < MVG_NR; r++) {
                    uint row = row0 + r;
                    if (row >= (uint)a.n_out) break;
                    device const packed_float4 *w4 =
                        (device const packed_float4 *)((device const float *)(wb + a.w_off) + (ulong)row * a.n_in);
                    acc[r] = fma(w4[i], xv, acc[r]);
                }
            }
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + r;
                float v = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
                if (tiisg == 0 && row < (uint)a.n_out)
                    y[row] = a.has_bias ? v + bias[row] : v;
            }
        }
        return;
    }
    threadgroup float red[8];
    uint row0 = tgpig.x * 2;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int n4 = a.n_in >> 2;
    int tid = (int)sgitg * 32 + (int)tiisg;
    for (int col = col_lo; col < col_hi; col++) {
        device const packed_float4 *x4 = (device const packed_float4 *)(x_all + (ulong)col * a.x_stride);
        device float *y = y_all + (ulong)col * a.y_stride;
        float4 acc[2] = {0, 0};
        for (int i = tid; i < n4; i += 128) {
            float4 xv = x4[i];
            for (int r = 0; r < 2; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                device const packed_float4 *w4 =
                    (device const packed_float4 *)((device const float *)(wb + a.w_off) + (ulong)row * a.n_in);
                acc[r] = fma(w4[i], xv, acc[r]);
            }
        }
        for (int r = 0; r < 2; r++) {
            float v = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
            if (tiisg == 0) red[r * 4 + sgitg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg < 2) {
            uint row = row0 + tiisg;
            if (row < (uint)a.n_out) {
                float v = (red[tiisg * 4 + 0] + red[tiisg * 4 + 1]) +
                          (red[tiisg * 4 + 2] + red[tiisg * 4 + 3]);
                y[row] = a.has_bias ? v + bias[row] : v;
            }
        }
        if (col + 1 < col_hi) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// k_mv_q8_0 over several columns with each block's quants read once (R3.24
// (a)): per lane step the block's scale and its 32 quants are loaded a single
// time, then every column of the tile runs exactly k_mv_q8_0's arithmetic for
// that step, into its own partial, so each column's bits are the one-column
// kernel's. The engine admits it only after metal_mvc_self_test has seen
// those bits (the compiler may contract a rewritten loop differently).
kernel void k_mvc_q8_0(MV_PARAMS) {
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int ncol = min(min(a.col_tile, MVFC_COLS), a.n_col - col_lo);
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 34;
    float s[MVFC_COLS];
    for (int c = 0; c < MVFC_COLS; c++) s[c] = 0;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 34;
        float d = (float)*(device const half *)blk;
        device const packed_char4 *q = (device const packed_char4 *)(blk + 2);
        char4 qv[8];
        for (int k = 0; k < 8; k++) qv[k] = q[k];
        for (int c = 0; c < ncol; c++) {
            device const packed_float4 *xp = (device const packed_float4 *)
                (x_all + (ulong)(col_lo + c) * a.x_stride + b * 32);
            float t = 0;
            for (int k = 0; k < 8; k++) {
                char4 qq = qv[k];
                float4 xv = xp[k];
                t += (float)qq.x * xv.x;
                t += (float)qq.y * xv.y;
                t += (float)qq.z * xv.z;
                t += (float)qq.w * xv.w;
            }
            s[c] += d * t;
        }
    }
    for (int c = 0; c < ncol; c++) {
        float v = simd_sum(s[c]);
        device float *y = y_all + (ulong)(col_lo + c) * a.y_stride;
        if (tiisg == 0) y[row] = a.has_bias ? v + bias[row] : v;
    }
}

// k_mv_q6_K over several columns, each half-superblock's quants, high bits and
// scales read once a lane step (R3.24 (a)); every column runs k_mv_q6_K's
// arithmetic for that step into its own partial. Admitted by
// metal_mvc_self_test, as k_mvc_q8_0 is.
kernel void k_mvc_q6_K(MV_PARAMS) {
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int ncol = min(min(a.col_tile, MVFC_COLS), a.n_col - col_lo);
    int nb = a.n_in / 256;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 210;
    float s[MVFC_COLS];
    for (int c = 0; c < MVFC_COLS; c++) s[c] = 0;
    int nh = nb * 2;
    for (int u = tiisg; u < nh; u += 32) {
        int b = u >> 1, half_i = u & 1;
        device const uchar *blk = rw + (ulong)b * 210;
        device const uchar *ql = blk + half_i * 64;
        device const uchar *qh = blk + 128 + half_i * 32;
        device const char  *sc = (device const char *)(blk + 192) + half_i * 8;
        float d = (float)*(device const half *)(blk + 208);
        uchar4 lo[2][4], hi[2][4], hb[2][4];
        for (int is = 0; is < 2; is++) {
            device const packed_uchar4 *l4  = (device const packed_uchar4 *)(ql + is * 16);
            device const packed_uchar4 *l4b = (device const packed_uchar4 *)(ql + 32 + is * 16);
            device const packed_uchar4 *h4  = (device const packed_uchar4 *)(qh + is * 16);
            for (int k = 0; k < 4; k++) { lo[is][k] = l4[k]; hi[is][k] = l4b[k]; hb[is][k] = h4[k]; }
        }
        char scv[8];
        for (int i = 0; i < 8; i++) scv[i] = sc[i];
        for (int c = 0; c < ncol; c++) {
            device const float *xp = x_all + (ulong)(col_lo + c) * a.x_stride + b * 256 + half_i * 128;
            float t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int is = 0; is < 2; is++) {
                device const packed_float4 *x0 = (device const packed_float4 *)(xp + is * 16);
                device const packed_float4 *x1 = (device const packed_float4 *)(xp + 32 + is * 16);
                device const packed_float4 *x2 = (device const packed_float4 *)(xp + 64 + is * 16);
                device const packed_float4 *x3 = (device const packed_float4 *)(xp + 96 + is * 16);
                float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int k = 0; k < 4; k++) {
                    uchar4 l = lo[is][k], h2 = hi[is][k], h = hb[is][k];
                    // explicit fma, as k_mv2_q6_K writes it: what the compiler
                    // emits for k_mv_q6_K's `a += w * x`, which this loop's text
                    // did not reproduce (metal_mvc_self_test caught it)
                    a0 = fma(float4(l & 0xF) + float4((h >> 0) & 3) * 16.0f - 32.0f, x0[k], a0);
                    a1 = fma(float4(h2 & 0xF) + float4((h >> 2) & 3) * 16.0f - 32.0f, x1[k], a1);
                    a2 = fma(float4(l >> 4)  + float4((h >> 4) & 3) * 16.0f - 32.0f, x2[k], a2);
                    a3 = fma(float4(h2 >> 4) + float4((h >> 6) & 3) * 16.0f - 32.0f, x3[k], a3);
                }
                t[is * 4 + 0] = a0.x + a0.y + a0.z + a0.w;
                t[is * 4 + 1] = a1.x + a1.y + a1.z + a1.w;
                t[is * 4 + 2] = a2.x + a2.y + a2.z + a2.w;
                t[is * 4 + 3] = a3.x + a3.y + a3.z + a3.w;
            }
            s[c] += d * (scv[0] * t[0] + scv[2] * t[1] + scv[4] * t[2] + scv[6] * t[3] +
                         scv[1] * t[4] + scv[3] * t[5] + scv[5] * t[6] + scv[7] * t[7]);
        }
    }
    for (int c = 0; c < ncol; c++) {
        float v = simd_sum(s[c]);
        device float *y = y_all + (ulong)(col_lo + c) * a.y_stride;
        if (tiisg == 0) y[row] = a.has_bias ? v + bias[row] : v;
    }
}

constant float kv_mxfp4[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// NVFP4 uses one UE4M3 scale per sixteen E2M1 values (64-value blocks of 36 bytes: four scales, then the
// codes). The second level, a per-tensor or per-expert factor, is applied to the completed dot by the
// caller (enc_mv_n: dot * scale, before the bias, as the CPU's mv_rows). Both libraries compile it: the
// Inkling one takes this source ahead of its own.
constant float kue4m3_nvfp4[256] = {
             0.0f,  0.001953125f,   0.00390625f,  0.005859375f,    0.0078125f,  0.009765625f,   0.01171875f,  0.013671875f,
        0.015625f,  0.017578125f,   0.01953125f,  0.021484375f,    0.0234375f,  0.025390625f,   0.02734375f,  0.029296875f,
         0.03125f,   0.03515625f,    0.0390625f,   0.04296875f,     0.046875f,   0.05078125f,    0.0546875f,   0.05859375f,
          0.0625f,    0.0703125f,     0.078125f,    0.0859375f,      0.09375f,    0.1015625f,     0.109375f,    0.1171875f,
           0.125f,     0.140625f,      0.15625f,     0.171875f,       0.1875f,     0.203125f,      0.21875f,     0.234375f,
            0.25f,      0.28125f,       0.3125f,      0.34375f,        0.375f,      0.40625f,       0.4375f,      0.46875f,
             0.5f,       0.5625f,        0.625f,       0.6875f,         0.75f,       0.8125f,        0.875f,       0.9375f,
             1.0f,        1.125f,         1.25f,        1.375f,          1.5f,        1.625f,         1.75f,        1.875f,
             2.0f,         2.25f,          2.5f,         2.75f,          3.0f,         3.25f,          3.5f,         3.75f,
             4.0f,          4.5f,          5.0f,          5.5f,          6.0f,          6.5f,          7.0f,          7.5f,
             8.0f,          9.0f,         10.0f,         11.0f,         12.0f,         13.0f,         14.0f,         15.0f,
            16.0f,         18.0f,         20.0f,         22.0f,         24.0f,         26.0f,         28.0f,         30.0f,
            32.0f,         36.0f,         40.0f,         44.0f,         48.0f,         52.0f,         56.0f,         60.0f,
            64.0f,         72.0f,         80.0f,         88.0f,         96.0f,        104.0f,        112.0f,        120.0f,
           128.0f,        144.0f,        160.0f,        176.0f,        192.0f,        208.0f,        224.0f,        240.0f,
           256.0f,        288.0f,        320.0f,        352.0f,        384.0f,        416.0f,        448.0f,          0.0f,
             0.0f,  0.001953125f,   0.00390625f,  0.005859375f,    0.0078125f,  0.009765625f,   0.01171875f,  0.013671875f,
        0.015625f,  0.017578125f,   0.01953125f,  0.021484375f,    0.0234375f,  0.025390625f,   0.02734375f,  0.029296875f,
         0.03125f,   0.03515625f,    0.0390625f,   0.04296875f,     0.046875f,   0.05078125f,    0.0546875f,   0.05859375f,
          0.0625f,    0.0703125f,     0.078125f,    0.0859375f,      0.09375f,    0.1015625f,     0.109375f,    0.1171875f,
           0.125f,     0.140625f,      0.15625f,     0.171875f,       0.1875f,     0.203125f,      0.21875f,     0.234375f,
            0.25f,      0.28125f,       0.3125f,      0.34375f,        0.375f,      0.40625f,       0.4375f,      0.46875f,
             0.5f,       0.5625f,        0.625f,       0.6875f,         0.75f,       0.8125f,        0.875f,       0.9375f,
             1.0f,        1.125f,         1.25f,        1.375f,          1.5f,        1.625f,         1.75f,        1.875f,
             2.0f,         2.25f,          2.5f,         2.75f,          3.0f,         3.25f,          3.5f,         3.75f,
             4.0f,          4.5f,          5.0f,          5.5f,          6.0f,          6.5f,          7.0f,          7.5f,
             8.0f,          9.0f,         10.0f,         11.0f,         12.0f,         13.0f,         14.0f,         15.0f,
            16.0f,         18.0f,         20.0f,         22.0f,         24.0f,         26.0f,         28.0f,         30.0f,
            32.0f,         36.0f,         40.0f,         44.0f,         48.0f,         52.0f,         56.0f,         60.0f,
            64.0f,         72.0f,         80.0f,         88.0f,         96.0f,        104.0f,        112.0f,        120.0f,
           128.0f,        144.0f,        160.0f,        176.0f,        192.0f,        208.0f,        224.0f,        240.0f,
           256.0f,        288.0f,        320.0f,        352.0f,        384.0f,        416.0f,        448.0f,        480.0f,
};

kernel void k_mv_nvfp4(MV_PARAMS) {
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int nb = a.n_in / 64;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 36;
    uint sub0 = tiisg >> 4, sub1 = sub0 + 2;
    uint qoff0 = 4 + (sub0 << 3) + (tiisg & 7), qoff1 = qoff0 + 16;
    uint shift = (tiisg & 8) >> 1;
    for (int c0 = col_lo; c0 < col_hi; c0 += 4) {
        int ncol = min(4, col_hi - c0);
        device const float *x0 = x_all + (ulong)c0 * a.x_stride;
        device const float *x1 = ncol > 1 ? x0 + a.x_stride : x0;
        device const float *x2 = ncol > 2 ? x0 + (ulong)2 * a.x_stride : x0;
        device const float *x3 = ncol > 3 ? x0 + (ulong)3 * a.x_stride : x0;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int b = 0; b < nb; b++) {
            device const uchar *blk = rw + (ulong)b * 36;
            float w0 = kue4m3_nvfp4[blk[sub0]] * kv_mxfp4[(blk[qoff0] >> shift) & 15u];
            float w1 = kue4m3_nvfp4[blk[sub1]] * kv_mxfp4[(blk[qoff1] >> shift) & 15u];
            uint xoff = (uint)(b * 64) + tiisg;
            s0 += w0 * x0[xoff];
            s0 += w1 * x0[xoff + 32];
            if (ncol > 1) { s1 += w0 * x1[xoff]; s1 += w1 * x1[xoff + 32]; }
            if (ncol > 2) { s2 += w0 * x2[xoff]; s2 += w1 * x2[xoff + 32]; }
            if (ncol > 3) { s3 += w0 * x3[xoff]; s3 += w1 * x3[xoff + 32]; }
        }
        float sv[4] = { s0, s1, s2, s3 };
        for (int c = 0; c < ncol; c++) {
            float v = simd_sum(sv[c]);
            device float *y = y_all + (ulong)(c0 + c) * a.y_stride;
            if (tiisg == 0) y[row] = a.has_bias ? v + bias[row] : v;
        }
    }
}

kernel void k_mv_mxfp4(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 17;
    float s = 0;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 17;
        float d = ldexp(1.0f, (int)blk[0] - 127);
        device const uchar *q = blk + 1;
        device const float *xp = x + b * 32;
        float t = 0;
        for (int j = 0; j < 16; j++) {
            t += kv_mxfp4[q[j] & 0xF] * xp[j];
            t += kv_mxfp4[q[j] >> 4]  * xp[j + 16];
        }
        s += d * t;
    }
    MV_TAIL;
}


// ------------------------------------------- fast (reassociating) decode matvec
// The k_mv_* family above IS the CPU<->GPU byte-identity contract, and that
// contract is what caps it. Each output row accumulates over
// `for (i = tiisg; i < n; i += 32)` into one scalar and finishes with one
// simd_sum, so which lane owns which block decides which partial sums enter
// the reduction tree. The 2026-08-12 sweep
// (docs/negative-result-metal-multirow-matvec.md) measured the two levers that
// survive that pin — wider loads (neutral) and rows-per-simdgroup (zero-sum,
// because simdgroups x rows is fixed at n_out) — and concluded that the
// roofline gap needs the transformations identity forbids, on a SECOND kernel
// promoted by teacher-forced tolerance the way the tiled GEMM below already is.
//
// This is that kernel family. It answers to tests/test_mv_tol.c through
// gpu_mv_force(); the identity family stays reachable and byte-for-byte
// unchanged behind RUNNER_METAL_MV=0.
//
// What it does that identity forbids:
//
//   * float4 accumulation. The identity form must spell each product as its
//     own scalar `+=` in the original expression order; here four lanes of a
//     float4 accumulate independently and are summed horizontally at the end.
//     That is a different reduction tree, and it is the point: it turns the
//     per-element scalar FMA chain into one vector FMA per four elements.
//   * the q4_0 zero-point factored out of the inner loop. sum (q-8)*y*d
//     becomes d*(sum q*y) - 8d*(sum y), so the per-element integer subtract
//     disappears and the nibble goes straight to float.
//
// The hypothesis being tested, stated so a later reader can check it rather
// than re-derive it: at 36% of roofline this route is ISSUE-bound, not
// traffic-bound — weight bytes are irreducible (every byte is read exactly
// once either way), so the only thing left to cut is issued instructions per
// byte consumed. If that hypothesis is wrong the gate still passes and the
// bench simply shows nothing, which is a result worth recording either way.
//
// Decode only: enc_mv_n selects this at n_col == 1. Prefill already has the
// tiled GEMM, which is a strictly better answer for a real batch.

kernel void k_mvf_q4_0(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 18;
    float4 acc = 0;      // sum over blocks of d * (q . y)
    float  corr = 0;     // sum over blocks of d * (sum y), the -8 zero-point
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 18;
        float d = (float)*(device const half *)blk;
        device const packed_uchar4 *q = (device const packed_uchar4 *)(blk + 2);
        device const packed_float4 *xp = (device const packed_float4 *)(x + b * 32);
        float4 t = 0, sy = 0;
        for (int k = 0; k < 4; k++) {
            uchar4 qq = q[k];
            float4 xl = xp[k], xh = xp[k + 4];
            t  += float4(qq & 0xF) * xl;
            t  += float4(qq >> 4)  * xh;
            sy += xl + xh;
        }
        acc  += d * t;
        corr += d * (sy.x + sy.y + sy.z + sy.w);
    }
    float s = (acc.x + acc.y + acc.z + acc.w) - 8.0f * corr;
    MV_TAIL;
}

// q8_0 has no zero-point to factor, so this is the float4-accumulator half of
// the change alone: 8 vector FMAs per block against 32 scalar ones.
kernel void k_mvf_q8_0(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 32;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 34;
    float4 acc = 0;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 34;
        float d = (float)*(device const half *)blk;
        device const packed_char4 *q = (device const packed_char4 *)(blk + 2);
        device const packed_float4 *xp = (device const packed_float4 *)(x + b * 32);
        float4 t = 0;
        for (int k = 0; k < 8; k++) t += float4(q[k]) * xp[k];
        acc += d * t;
    }
    float s = acc.x + acc.y + acc.z + acc.w;
    MV_TAIL;
}

// ------------------------------------------------------- tiled prefill GEMM
// The matvec kernels above give one output element per simdgroup: 32 lanes
// each do one FMA and then a log-depth reduction, so almost none of the work
// is reuse. This computes an output TILE per threadgroup with Apple's
// simdgroup matrix units instead, which is where prompt processing has its
// real headroom.
//
// It is deliberately NOT bit-identical to the matvec path and cannot be: the
// weight is dequantized before the multiply (d*q)*x rather than d*(q*x), and
// the sum is reassociated into 8-element matrix steps. That is the same trade
// the CUDA tensor-core prefill makes, so it answers to the same kind of gate —
// tests/test_tc_tol.c, driven through gpu_tc_force() — rather than to an
// identity claim it cannot honour.
//
// Orientation: out[c][r] = sum_k W[r][k] * X[c][k], i.e. out = X * W^T. That
// makes the result tile row-major in the COLUMN index, which is exactly how y
// is laid out (column c at offset c*y_stride), so the store is contiguous.
// W is loaded transposed straight out of threadgroup memory.

// MM_TM/MM_TN must stay in step with the dispatch grid in metal.m
// (enc_mv_n's dispatchThreadgroups) and with tests/test_metal_kquants.m's
// `submit()` helper -- none of the three can see the other two, so a change
// here that is not mirrored there is a silent correctness bug, not a build
// error (the grid would just cover the wrong number of output tiles).
#define MM_TM 64    // output rows per threadgroup: multiple of 32 (4 simdgroups x 8)
#define MM_TN 32    // output columns (prompt tokens) per threadgroup: multiple of 8
#define MM_TK 32    // k-step: one q8_0/q4_0/mxfp4 block, and a q4_K sub-block
// Row-groups per simdgroup and column-groups per tile; every simdgroup owns a
// distinct MM_RPS-tall slice of the weight tile and all four cover the same
// MM_CG activation column-groups, for MM_RPS*MM_CG accumulators per thread.
#define MM_RPS (MM_TM / 32)
#define MM_CG  (MM_TN / 8)

struct mm_args {
    int   n_in, n_out, n_col;
    ulong w_off;
    int   has_bias, x_stride, y_stride;
};

#define MM_PARAMS \
    device const uchar *wb   [[buffer(0)]], \
    device const float *x    [[buffer(1)]], \
    device float       *y    [[buffer(2)]], \
    constant mm_args   &a    [[buffer(3)]], \
    device const float *bias [[buffer(4)]], \
    device const float *xsc  [[buffer(5)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint3 tpitg [[thread_position_in_threadgroup]], \
    uint  sgitg [[simdgroup_index_in_threadgroup]]

// Per-column max|x| for the tiled GEMMs (xsc, buffer 5 of MM_PARAMS): the
// activation tile is staged as half, and a model's activation outliers can
// exceed half's 65504 (Phi-4-mini requantized to IQ3_S reaches 1.6e5 at its
// ffn_down input; the CUDA tensor-core kernels met it first, 2026-09-14),
// where a staged Inf is a NaN logit. Each token column is staged as
// x * (2^14 / max|x|) and the product scaled back in the epilogue, the CUDA
// k_colabsmax arrangement. A tiny max would overflow 2^14 / max, so it
// floors at 1 (the column is then staged unscaled, which is exact for it).
kernel void k_colabsmax(device const float *x   [[buffer(0)]],
                        device float       *out [[buffer(1)]],
                        constant int &n_in      [[buffer(2)]],
                        constant int &xs        [[buffer(3)]],
                        constant int &batch     [[buffer(4)]],
                        uint  col   [[threadgroup_position_in_grid]],
                        uint  tid   [[thread_position_in_threadgroup]],
                        uint  sgitg [[simdgroup_index_in_threadgroup]],
                        uint  tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    if ((int)col >= batch) return;
    device const float *xc = x + (ulong)col * xs;
    float m = 0.0f;
    for (int i = (int)tid; i < n_in; i += 256) m = max(m, fabs(xc[i]));
    m = simd_max(m);
    if (tiisg == 0) red[sgitg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float r = 0.0f;
        for (int s = 0; s < 8; s++) r = max(r, red[s]);
        out[col] = r > 1e-30f ? r : 1.0f;
    }
}

// Shared prologue/epilogue; DEQ_CHUNK fills tg_w[r][0..MM_TK) for this
// thread's row/sub-range from the type's own block layout.
//
// tg_w/tg_x stage in HALF, not float: the simdgroup A/B operands are loaded
// as simdgroup_half8x8 and multiply-accumulated into a simdgroup_float8x8
// accumulator (MSL's mixed-precision simdgroup_multiply_accumulate, the same
// pattern llama.cpp's Metal mul_mm uses). That halves the threadgroup-memory
// traffic per tile and doubles the matrix-unit throughput on hardware that
// runs half-operand GEMM faster than float-operand GEMM, at the cost of a
// half-precision rounding step on every staged weight/activation value. That
// is exactly the trade this kernel family already answers to
// tests/test_tc_tol.c for (see the file comment above): not bit-identical to
// the scalar path, gated on teacher-forced logit deviation instead. The
// output accumulator (tg_c) and the final store stay float32 — only the
// per-tile operands round to half, not the reduction.
#define MM_BODY(...) \
    threadgroup half  tg_w[MM_TM * MM_TK]; \
    threadgroup half  tg_x[MM_TN * MM_TK]; \
    threadgroup float tg_c[MM_TN * MM_TM]; \
    const int row0 = (int)tgpig.x * MM_TM; \
    const int col0 = (int)tgpig.y * MM_TN; \
    const int tid  = (int)tpitg.x; \
    simdgroup_float8x8 acc[MM_RPS][MM_CG]; \
    for (int rg = 0; rg < MM_RPS; rg++) \
        for (int cg = 0; cg < MM_CG; cg++) acc[rg][cg] = simdgroup_float8x8(0.0f); \
    for (int k0 = 0; k0 < a.n_in; k0 += MM_TK) { \
        /* 128 threads x 8 values/pass = one 32-row x MM_TK weight slab;
           MM_RPS passes cover the full MM_TM-row tile */ \
        for (int p = 0; p < MM_RPS; p++) { \
            int r = p * 32 + (tid >> 2), sub = (tid & 3) * 8; \
            int row = row0 + r; \
            threadgroup half *dst = tg_w + r * MM_TK + sub; \
            if (row < a.n_out) { __VA_ARGS__; } \
            else { for (int j = 0; j < 8; j++) dst[j] = 0.0h; } \
        } \
        /* 128 threads x 4 values/pass = the MM_TN x MM_TK activation tile */ \
        /* four consecutive k of one column per pass (MM_TK is a multiple of
           4), staged scaled to half's range by the column's max|x| */ \
        for (int i = tid * 4; i < MM_TN * MM_TK; i += 128 * 4) { \
            int cc = i / MM_TK; \
            int kk = i % MM_TK; \
            if (col0 + cc < a.n_col) { \
                float xinv = 16384.0f / xsc[col0 + cc]; \
                float4 xv = *(device const packed_float4 *)(x + (ulong)(col0 + cc) * a.x_stride + k0 + kk); \
                *(threadgroup half4 *)(tg_x + i) = half4(xv * xinv); \
            } else { \
                *(threadgroup half4 *)(tg_x + i) = half4(0.0h); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (int kk = 0; kk < MM_TK / 8; kk++) { \
            simdgroup_half8x8 acols[MM_CG]; \
            for (int cg = 0; cg < MM_CG; cg++) \
                simdgroup_load(acols[cg], tg_x + cg * 8 * MM_TK + kk * 8, MM_TK); \
            for (int rg = 0; rg < MM_RPS; rg++) { \
                simdgroup_half8x8 B; \
                int wrg = (int)sgitg * MM_RPS + rg; \
                simdgroup_load(B, tg_w + wrg * 8 * MM_TK + kk * 8, MM_TK, \
                               ulong2(0, 0), true); \
                for (int cg = 0; cg < MM_CG; cg++) \
                    simdgroup_multiply_accumulate(acc[rg][cg], acols[cg], B, \
                                                  acc[rg][cg]); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    for (int rg = 0; rg < MM_RPS; rg++) { \
        int wrg = (int)sgitg * MM_RPS + rg; \
        for (int cg = 0; cg < MM_CG; cg++) \
            simdgroup_store(acc[rg][cg], tg_c + cg * 8 * MM_TM + wrg * 8, MM_TM); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (int idx = tid; idx < MM_TN * MM_TM; idx += 128) { \
        int cc = idx / MM_TM, rr = idx % MM_TM; \
        if (col0 + cc < a.n_col && row0 + rr < a.n_out) { \
            float r = tg_c[idx] * (xsc[col0 + cc] * (1.0f / 16384.0f)); \
            y[(ulong)(col0 + cc) * a.y_stride + row0 + rr] = \
                a.has_bias ? r + bias[row0 + rr] : r; \
        } \
    }

// 64-element K-step variant of MM_BODY (same 64x32 output tile, same 8x8 MMA
// accumulation order -> 0-ULP bit-identical to MM_BODY): halves threadgroup
// barrier frequency, shares tg_c with {tg_w, tg_x} in a 12 KB union (down
// from 14 KB), and lets formats with paired 32-element sub-blocks (Q5_K, Q6_K,
// Q8_0) dequantize 16 halfs (dst[0..7] and dst[32..39]) from shared block
// headers and high-bit bytes in one pass.
#define MM_BODY_TK64(...) \
    enum { MM_TK64 = 64 }; \
    threadgroup union { \
        struct { half w[MM_TM * MM_TK64]; half x[MM_TN * MM_TK64]; } s; \
        float c[MM_TN * MM_TM]; \
    } tg; \
    const int row0 = (int)tgpig.x * MM_TM; \
    const int col0 = (int)tgpig.y * MM_TN; \
    const int tid  = (int)tpitg.x; \
    simdgroup_float8x8 acc[MM_RPS][MM_CG]; \
    for (int rg = 0; rg < MM_RPS; rg++) \
        for (int cg = 0; cg < MM_CG; cg++) acc[rg][cg] = simdgroup_float8x8(0.0f); \
    for (int k0 = 0; k0 < a.n_in; k0 += MM_TK64) { \
        for (int p = 0; p < MM_RPS; p++) { \
            int r = p * 32 + (tid >> 2), sub = (tid & 3) * 8; \
            int row = row0 + r; \
            threadgroup half *dst = tg.s.w + r * MM_TK64 + sub; \
            if (row < a.n_out) { __VA_ARGS__; } \
            else { \
                *(threadgroup half4 *)(dst + 0)  = half4(0.0h); \
                *(threadgroup half4 *)(dst + 4)  = half4(0.0h); \
                *(threadgroup half4 *)(dst + 32) = half4(0.0h); \
                *(threadgroup half4 *)(dst + 36) = half4(0.0h); \
            } \
        } \
        for (int i = tid * 4; i < MM_TN * MM_TK64; i += 128 * 4) { \
            int cc = i >> 6, kk = i & 63; \
            if (col0 + cc < a.n_col && k0 + kk < a.n_in) { \
                float xinv = 16384.0f / xsc[col0 + cc]; \
                float4 xv = *(device const packed_float4 *)(x + (ulong)(col0 + cc) * a.x_stride + k0 + kk); \
                *(threadgroup half4 *)(tg.s.x + i) = half4(xv * xinv); \
            } else { \
                *(threadgroup half4 *)(tg.s.x + i) = half4(0.0h); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (int kk = 0; kk < MM_TK64 / 8; kk++) { \
            simdgroup_half8x8 acols[MM_CG]; \
            for (int cg = 0; cg < MM_CG; cg++) \
                simdgroup_load(acols[cg], tg.s.x + cg * 8 * MM_TK64 + kk * 8, MM_TK64); \
            for (int rg = 0; rg < MM_RPS; rg++) { \
                simdgroup_half8x8 B; \
                int wrg = (int)sgitg * MM_RPS + rg; \
                simdgroup_load(B, tg.s.w + wrg * 8 * MM_TK64 + kk * 8, MM_TK64, \
                               ulong2(0, 0), true); \
                for (int cg = 0; cg < MM_CG; cg++) \
                    simdgroup_multiply_accumulate(acc[rg][cg], acols[cg], B, \
                                                  acc[rg][cg]); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    for (int rg = 0; rg < MM_RPS; rg++) { \
        int wrg = (int)sgitg * MM_RPS + rg; \
        for (int cg = 0; cg < MM_CG; cg++) \
            simdgroup_store(acc[rg][cg], tg.c + cg * 8 * MM_TM + wrg * 8, MM_TM); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (int idx = tid; idx < MM_TN * MM_TM; idx += 128) { \
        int cc = idx / MM_TM, rr = idx % MM_TM; \
        if (col0 + cc < a.n_col && row0 + rr < a.n_out) { \
            float r = tg.c[idx] * (xsc[col0 + cc] * (1.0f / 16384.0f)); \
            y[(ulong)(col0 + cc) * a.y_stride + row0 + rr] = \
                a.has_bias ? r + bias[row0 + rr] : r; \
        } \
    }

kernel void k_mm_f32(MM_PARAMS) {
    MM_BODY({
        device const float *rw = (device const float *)(wb + a.w_off)
                               + (ulong)row * a.n_in + k0 + sub;
        for (int j = 0; j < 8; j++) dst[j] = rw[j];
    })
}

kernel void k_mm_f16(MM_PARAMS) {
    MM_BODY({
        device const half *rw = (device const half *)(wb + a.w_off)
                              + (ulong)row * a.n_in + k0 + sub;
        for (int j = 0; j < 8; j++) dst[j] = (float)rw[j];
    })
}

kernel void k_mm_q8_0(MM_PARAMS) {
    MM_BODY_TK64({
        int nb = a.n_in >> 5;
        device const uchar *blk0 = wb + a.w_off + ((ulong)row * nb + (k0 >> 5)) * 34;
        float d0 = (float)*(device const half *)blk0;
        device const packed_char4 *q0p = (device const packed_char4 *)(blk0 + 2 + sub);
        *(threadgroup half4 *)(dst + 0) = half4(d0 * float4(q0p[0]));
        *(threadgroup half4 *)(dst + 4) = half4(d0 * float4(q0p[1]));
        if (k0 + 32 < a.n_in) {
            device const uchar *blk1 = blk0 + 34;
            float d1 = (float)*(device const half *)blk1;
            device const packed_char4 *q1p = (device const packed_char4 *)(blk1 + 2 + sub);
            *(threadgroup half4 *)(dst + 32) = half4(d1 * float4(q1p[0]));
            *(threadgroup half4 *)(dst + 36) = half4(d1 * float4(q1p[1]));
        } else {
            *(threadgroup half4 *)(dst + 32) = half4(0.0h);
            *(threadgroup half4 *)(dst + 36) = half4(0.0h);
        }
    })
}

kernel void k_mm_q4_0(MM_PARAMS) {
    MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + a.w_off + ((ulong)row * nb + k0 / 32) * 18;
        float d = (float)*(device const half *)blk;
        device const uchar *q = blk + 2;
        /* low nibbles hold lanes 0-15, high nibbles lanes 16-31 */
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4);
            dst[j] = d * (float)(v - 8);
        }
    })
}

// Tiled-GEMM variants for the formats that only had a matvec. Without these,
// prefill fell back to the matvec path and ran SLOWER on the GPU than on the
// CPU (measured: tinyllama q2_K 36.9 -> 28.2 tok/s prompt, iq4_xs 101.5 ->
// 87.5) because the matvec re-reads every weight once per token column, while
// this reads each weight tile once for sixteen. Types that already had a
// k_mm gained 3.7-5.3x on the same measurement, which is the prize here.
//
// MM_TK is 32, and `sub` is a multiple of 8, so each chunk of 8 stays inside
// one block AND inside one nibble half -- which is what makes these as simple
// as picking the right base pointer and shift.

kernel void k_mm_bf16(MM_PARAMS) {
    MM_BODY({
        device const ushort *rw = (device const ushort *)(wb + a.w_off)
                                + (ulong)row * a.n_in + k0 + sub;
        for (int j = 0; j < 8; j++) dst[j] = bf16_to_f32_m(rw[j]);
    })
}

kernel void k_mm_iq4_nl(MM_PARAMS) {
    MM_BODY({
        int k = k0 + sub, b = k >> 5, t0 = k & 31;
        device const uchar *blk =
            wb + a.w_off + ((ulong)row * (a.n_in >> 5) + b) * 18;
        float d = (float)*(device const half *)blk;
        device const uchar *q = blk + 2;
        bool hi = t0 >= 16;
        int base = hi ? t0 - 16 : t0;
        for (int j = 0; j < 8; j++) {
            uchar by = q[base + j];
            dst[j] = d * (float)kvalues_iq4nl[hi ? (by >> 4) : (by & 0xF)];
        }
    })
}

kernel void k_mm_iq4_xs(MM_PARAMS) {
    MM_BODY({
        int k = k0 + sub, nsb = a.n_in / 256;
        int sb = k >> 8, sbk = k & 255, ib = sbk >> 5, t0 = sbk & 31;
        device const uchar *blk = wb + a.w_off + ((ulong)row * nsb + sb) * 136;
        float d = (float)*(device const half *)blk;
        uint sh = (uint)blk[2] | ((uint)blk[3] << 8);
        int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) |
                 (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        device const uchar *q = blk + 8 + ib * 16;
        bool hi = t0 >= 16;
        int base = hi ? t0 - 16 : t0;
        for (int j = 0; j < 8; j++) {
            uchar by = q[base + j];
            dst[j] = dl * (float)kvalues_iq4nl[hi ? (by >> 4) : (by & 0xF)];
        }
    })
}

// Codebook i-quant tiled GEMMs: a chunk of 8 at k = k0 + sub is one group of
// one sub-block (MM_TK is 32, sub a multiple of 8), decoded by the same
// helpers the matvecs use.
#define IQ_MM(NAME, BS, DEC) \
kernel void NAME(MM_PARAMS) { \
    MM_BODY({ \
        int k = k0 + sub, nsb = a.n_in / 256; \
        int sb = k >> 8, sbk = k & 255, ib = sbk >> 5, l = (sbk & 31) >> 3; \
        device const uchar *blk = wb + a.w_off + ((ulong)row * nsb + sb) * BS; \
        float w[8]; \
        DEC(blk, ib, l, w); \
        for (int j = 0; j < 8; j++) dst[j] = w[j]; \
    }) \
}
IQ_MM(k_mm_iq2_xxs, 66,  iq2xxs_dec8)
IQ_MM(k_mm_iq2_xs,  74,  iq2xs_dec8)
IQ_MM(k_mm_iq2_s,   82,  iq2s_dec8)
IQ_MM(k_mm_iq3_xxs, 98,  iq3xxs_dec8)
IQ_MM(k_mm_iq3_s,   110, iq3s_dec8)
IQ_MM(k_mm_iq1_s,   50,  iq1s_dec8)
IQ_MM(k_mm_iq1_m,   56,  iq1m_dec8)

kernel void k_mm_q2_K(MM_PARAMS) {
    MM_BODY({
        int k = k0 + sub, nsb = a.n_in / 256;
        int sb = k >> 8, sbk = k & 255;
        int h = sbk >> 7, rem = sbk & 127, j32 = rem >> 5, rem2 = rem & 31;
        int g = rem2 >> 4, l0 = rem2 & 15;
        device const uchar *blk = wb + a.w_off + ((ulong)row * nsb + sb) * 84;
        float d    = (float)*(device const half *)(blk + 80);
        float dmin = (float)*(device const half *)(blk + 82);
        uchar scb  = blk[h * 8 + j32 * 2 + g];
        float dl = d * (scb & 0xF), ml = dmin * (scb >> 4);
        device const uchar *q = blk + 16 + h * 32 + g * 16;
        uchar shift = (uchar)(2 * j32);
        for (int j = 0; j < 8; j++)
            dst[j] = dl * (float)((q[l0 + j] >> shift) & 3) - ml;
    })
}

kernel void k_mm_q3_K(MM_PARAMS) {
    MM_BODY({
        int k = k0 + sub, nsb = a.n_in / 256;
        int sb = k >> 8, sbk = k & 255;
        int h = sbk >> 7, rem = sbk & 127, j32 = rem >> 5, rem2 = rem & 31;
        int g = rem2 >> 4, l0 = rem2 & 15;
        device const uchar *blk = wb + a.w_off + ((ulong)row * nsb + sb) * 110;
        float d_all = (float)*(device const half *)(blk + 108);
        char sc[16];
        q3k_scales(blk + 96, sc);
        float dl = d_all * (float)((int)sc[h * 8 + j32 * 2 + g] - 32);
        device const uchar *hm = blk + g * 16;          /* not offset by half */
        device const uchar *q  = blk + 32 + h * 32 + g * 16;
        uchar shift = (uchar)(2 * j32);
        uchar mbit  = (uchar)(1u << (h * 4 + j32));
        for (int j = 0; j < 8; j++)
            dst[j] = dl * (float)((int)((q[l0 + j] >> shift) & 3)
                                  - ((hm[l0 + j] & mbit) ? 0 : 4));
    })
}

kernel void k_mm_q4_K(MM_PARAMS) {
    MM_BODY({
        int nsb = a.n_in / 256;
        int sb  = k0 / 256;              /* superblock */
        int j32 = (k0 % 256) / 32;       /* which 32-lane sub-block */
        device const uchar *blk = wb + a.w_off + ((ulong)row * nsb + sb) * 144;
        float dall = (float)*(device const half *)blk;
        float dmin = (float)*(device const half *)(blk + 2);
        device const uchar *sc = blk + 4;
        uchar s1, m1;
        get_scale_min_k4(j32, sc, &s1, &m1);
        float d = dall * s1, mm = dmin * m1;
        device const uchar *q = blk + 16 + (j32 / 2) * 32;
        bool hi = (j32 & 1) != 0;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = hi ? (int)(q[lane] >> 4) : (int)(q[lane] & 0xF);
            dst[j] = d * (float)v - mm;
        }
    })
}

// Q5_K and the 32-element legacy quants with a minimum or a fifth bit
// (Q4_1, Q5_0, Q5_1): until 2026-10-21 their prompts ran the matvec, which
// re-reads every weight once per token column (the gap the tiled variants
// above closed for q2_K and iq4_xs). Each value is its dequantizer's (quants.c
// dq_q5_K / dq_q4_1 / dq_q5_0 / dq_q5_1); a chunk of 8 at k = k0 + sub stays
// inside one 32-element (sub-)block and one nibble half.
kernel void k_mm_q5_K(MM_PARAMS) {
    MM_BODY_TK64({
        int nsb = a.n_in >> 8;
        int sb  = k0 >> 8;               /* superblock */
        int j64 = (k0 & 255) >> 6;       /* which 64-lane quarter-superblock */
        device const uchar *blk = wb + a.w_off + ((ulong)row * nsb + sb) * 176;
        float dall = (float)*(device const half *)blk;
        float dmin = (float)*(device const half *)(blk + 2);
        uchar s0, m0, s1, m1;
        get_scale_min_k4(j64 * 2 + 0, blk + 4, &s0, &m0);
        get_scale_min_k4(j64 * 2 + 1, blk + 4, &s1, &m1);
        float d0 = dall * s0, mm0 = dmin * m0;
        float d1 = dall * s1, mm1 = dmin * m1;
        device const packed_uchar4 *q4  = (device const packed_uchar4 *)(blk + 48 + j64 * 32 + sub);
        device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(blk + 16 + sub);
        uchar u0 = (uchar)(1u << (j64 * 2)), u1 = (uchar)(2u << (j64 * 2));
        uchar4 q0 = q4[0], q1 = q4[1];
        uchar4 h0 = qh4[0], h1 = qh4[1];
        int4 vl0 = int4(q0 & 0xF) + select(int4(0), int4(16), (h0 & u0) != 0);
        int4 vl1 = int4(q1 & 0xF) + select(int4(0), int4(16), (h1 & u0) != 0);
        *(threadgroup half4 *)(dst + 0)  = half4(d0 * float4(vl0) - mm0);
        *(threadgroup half4 *)(dst + 4)  = half4(d0 * float4(vl1) - mm0);
        int4 vh0 = int4(q0 >> 4) + select(int4(0), int4(16), (h0 & u1) != 0);
        int4 vh1 = int4(q1 >> 4) + select(int4(0), int4(16), (h1 & u1) != 0);
        *(threadgroup half4 *)(dst + 32) = half4(d1 * float4(vh0) - mm1);
        *(threadgroup half4 *)(dst + 36) = half4(d1 * float4(vh1) - mm1);
    })
}

kernel void k_mm_q4_1(MM_PARAMS) {
    MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + a.w_off + ((ulong)row * nb + k0 / 32) * 20;
        float d = (float)*(device const half *)blk;
        float m = (float)*(device const half *)(blk + 2);
        device const uchar *q = blk + 4;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4);
            dst[j] = (float)v * d + m;
        }
    })
}

kernel void k_mm_q5_0(MM_PARAMS) {
    MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + a.w_off + ((ulong)row * nb + k0 / 32) * 22;
        float d = (float)*(device const half *)blk;
        uint qh = (uint)blk[2] | ((uint)blk[3] << 8) |
                  ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
        device const uchar *q = blk + 6;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = (lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4)) |
                    (int)(((qh >> lane) & 1u) << 4);
            dst[j] = (float)(v - 16) * d;
        }
    })
}

kernel void k_mm_q5_1(MM_PARAMS) {
    MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + a.w_off + ((ulong)row * nb + k0 / 32) * 24;
        float d = (float)*(device const half *)blk;
        float m = (float)*(device const half *)(blk + 2);
        uint qh = (uint)blk[4] | ((uint)blk[5] << 8) |
                  ((uint)blk[6] << 16) | ((uint)blk[7] << 24);
        device const uchar *q = blk + 8;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = (lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4)) |
                    (int)(((qh >> lane) & 1u) << 4);
            dst[j] = (float)v * d + m;
        }
    })
}

kernel void k_mm_q6_K(MM_PARAMS) {
    MM_BODY_TK64({
        int nsb = a.n_in >> 8;
        int sb  = k0 >> 8;
        int rem = k0 & 255;              /* 0, 64, 128, 192 */
        int half_i = rem >> 7;
        int pair   = (rem & 127) >> 6;   /* 0: groups 0,1 (low nibs); 1: groups 2,3 (high nibs) */
        device const uchar *blk = wb + a.w_off + ((ulong)row * nsb + sb) * 210;
        device const uchar *ql  = blk + half_i * 64;
        device const uchar *qh  = blk + 128 + half_i * 32;
        device const char  *sc  = (device const char *)(blk + 192) + half_i * 8;
        float dall = (float)*(device const half *)(blk + 208);
        /* sub = (tid & 3) * 8 stays inside one 16-lane scale group */
        int is = (sub >> 4) & 1;
        int g0 = pair * 2, g1 = g0 + 1;
        float dsc0 = dall * (float)sc[g0 * 2 + is];
        float dsc1 = dall * (float)sc[g1 * 2 + is];
        int sh0 = g0 * 2, sh1 = g1 * 2;
        device const packed_uchar4 *qlA = (device const packed_uchar4 *)(ql + sub);
        device const packed_uchar4 *qlB = (device const packed_uchar4 *)(ql + 32 + sub);
        device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(qh + sub);
        uchar4 a0 = qlA[0], a1 = qlA[1];
        uchar4 b0 = qlB[0], b1 = qlB[1];
        uchar4 h0 = qh4[0], h1 = qh4[1];
        uchar4 qloA0 = pair ? (a0 >> 4) : (a0 & 0xF);
        uchar4 qloA1 = pair ? (a1 >> 4) : (a1 & 0xF);
        uchar4 qloB0 = pair ? (b0 >> 4) : (b0 & 0xF);
        uchar4 qloB1 = pair ? (b1 >> 4) : (b1 & 0xF);
        int4 va0 = (int4(qloA0) | ((int4((h0 >> sh0) & 3)) << 4)) - 32;
        int4 va1 = (int4(qloA1) | ((int4((h1 >> sh0) & 3)) << 4)) - 32;
        *(threadgroup half4 *)(dst + 0)  = half4(dsc0 * float4(va0));
        *(threadgroup half4 *)(dst + 4)  = half4(dsc0 * float4(va1));
        int4 vb0 = (int4(qloB0) | ((int4((h0 >> sh1) & 3)) << 4)) - 32;
        int4 vb1 = (int4(qloB1) | ((int4((h1 >> sh1) & 3)) << 4)) - 32;
        *(threadgroup half4 *)(dst + 32) = half4(dsc1 * float4(vb0));
        *(threadgroup half4 *)(dst + 36) = half4(dsc1 * float4(vb1));
    })
}

kernel void k_mm_mxfp4(MM_PARAMS) {
    MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + a.w_off + ((ulong)row * nb + k0 / 32) * 17;
        float d = ldexp(1.0f, (int)blk[0] - 127);
        device const uchar *q = blk + 1;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            uchar nib = lane < 16 ? (q[lane] & 0xF) : (q[lane - 16] >> 4);
            dst[j] = d * kv_mxfp4[nib];
        }
    })
}

kernel void k_mm_nvfp4(MM_PARAMS) {
    MM_BODY_TK64({
        int nb = a.n_in >> 6;
        device const uchar *blk = wb + a.w_off + ((ulong)row * nb + (k0 >> 6)) * 36;
        int sub0 = sub >> 4;
        uint shift = (sub & 8) ? 4u : 0u;
        float sc0 = kue4m3_nvfp4[blk[sub0]];
        float sc1 = kue4m3_nvfp4[blk[sub0 + 2]];
        device const uchar *q0 = blk + 4 + (sub0 << 3);
        device const uchar *q1 = q0 + 16;
        for (int j = 0; j < 8; j++) {
            dst[j]      = (half)(sc0 * kv_mxfp4[(q0[j] >> shift) & 15u]);
            dst[32 + j] = (half)(sc1 * kv_mxfp4[(q1[j] >> shift) & 15u]);
        }
    })
}

kernel void k_mvg_mxfp4(MV_PARAMS) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int nb = a.n_in / 32;
    int il = tiisg & 3;
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[MVG_NR] = {0, 0, 0, 0};
    for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
        float4 xl = *(device const packed_float4 *)(x + b * 32 + il * 4);
        float4 xh = *(device const packed_float4 *)(x + b * 32 + 16 + il * 4);
        for (int r = 0; r < MVG_NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 17;
            float d = ldexp(1.0f, (int)blk[0] - 127);
            uchar4 qq = *(device const packed_uchar4 *)(blk + 1 + il * 4);
            float4 vl = float4(kv_mxfp4[qq.x & 0xF], kv_mxfp4[qq.y & 0xF],
                               kv_mxfp4[qq.z & 0xF], kv_mxfp4[qq.w & 0xF]);
            float4 vh = float4(kv_mxfp4[qq.x >> 4],  kv_mxfp4[qq.y >> 4],
                               kv_mxfp4[qq.z >> 4],  kv_mxfp4[qq.w >> 4]);
            float4 t = fma(vh, xh, vl * xl);
            s[r] += d * (t.x + t.y + t.z + t.w);
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

kernel void k_mvg_nvfp4(MV_PARAMS) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int col_lo = (int)tgpig.y * a.col_tile;
    int col_hi = min(col_lo + a.col_tile, a.n_col);
    int nb = a.n_in / 64;
    int il = tiisg & 7, sub_s = il >> 1, half_4 = (il & 1) * 4;
    for (int col = col_lo; col < col_hi; col++) {
    device const float *x = x_all + (ulong)col * a.x_stride;
    device float *y = y_all + (ulong)col * a.y_stride;
    float s[MVG_NR] = {0, 0, 0, 0};
    for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
        float4 xl = *(device const packed_float4 *)(x + b * 64 + sub_s * 16 + half_4);
        float4 xh = *(device const packed_float4 *)(x + b * 64 + sub_s * 16 + 8 + half_4);
        for (int r = 0; r < MVG_NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            device const uchar *blk = wb + a.w_off + ((ulong)row * nb + b) * 36;
            float sc = kue4m3_nvfp4[blk[sub_s]];
            uchar4 qq = *(device const packed_uchar4 *)(blk + 4 + sub_s * 8 + half_4);
            float4 vl = float4(kv_mxfp4[qq.x & 0xF], kv_mxfp4[qq.y & 0xF],
                               kv_mxfp4[qq.z & 0xF], kv_mxfp4[qq.w & 0xF]);
            float4 vh = float4(kv_mxfp4[qq.x >> 4],  kv_mxfp4[qq.y >> 4],
                               kv_mxfp4[qq.z >> 4],  kv_mxfp4[qq.w >> 4]);
            float4 t = fma(vh, xh, vl * xl);
            s[r] += sc * (t.x + t.y + t.z + t.w);
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float v = simd_sum(s[r]);
        if (tiisg == 0 && row < (uint)a.n_out) y[row] = a.has_bias ? v + bias[row] : v;
    }
    }
}

// ---------------------------------------------------------------- rope

// pos is the FIRST column's position; column c rotates at pos + c, so a whole
// prompt batch ropes in one dispatch (grid.z selects the column).
struct rope_args {
    int   head_dim, n_heads, half_dim, pos, neox;
    float mscale;
    int   stride;     // elements between consecutive columns
};

// The rotation itself, factored so every kernel that ropes — k_rope, the
// fused k_rope_store, the attention-front megakernel — computes the SAME
// IEEE sequence. "Same expression, same contraction" is not a fact across
// kernels: under fast math cos/sin inline as polynomial chains whose fma
// contraction the compiler chooses per call site, and on M1 it chose
// differently for k_rope and k_rope_store (M5 compiled them alike), which
// broke the fusion byte-identity contract. precise::cos/sin compile to one
// defined routine instead of a per-kernel polynomial, and the pragma pins
// the rotation to two multiplies and a sub/add. Rope is a vanishing
// fraction of a decode step, so precise trig costs nothing measurable.
static inline float2 rope_rot(float x0, float x1, float ang, float mscale) {
#pragma clang fp contract(off)
    float c = precise::cos(ang) * mscale, s = precise::sin(ang) * mscale;
    return float2(x0 * c - x1 * s, x0 * s + x1 * c);
}

kernel void k_rope(device float       *v_all [[buffer(0)]],
                   device const float *fr    [[buffer(1)]],
                   constant rope_args &a     [[buffer(2)]],
                   uint3 gid [[thread_position_in_grid]]) {
    int j = gid.x, h = gid.y, col = gid.z;
    if (j >= a.half_dim || h >= a.n_heads) return;
    float ang = (a.pos + col) * fr[j];
    device float *v = v_all + (ulong)col * a.stride;
    device float *p = v + h * a.head_dim;
    int i0 = a.neox ? j : 2 * j;
    int i1 = a.neox ? j + a.half_dim : i0 + 1;
    float2 y = rope_rot(p[i0], p[i1], ang, a.mscale);
    p[i0] = y.x;
    p[i1] = y.y;
}

// ---------------------------------------------------------------- kv store
// The KV cache is fp16 (2 bytes/value), q8_0 (32 values per 34-byte block:
// one fp16 scale + 32 int8 quants) or fp4 (16 values per 9-byte block: one
// UE4M3 scale + 16 E2M1 nibbles, the --kv fp4 cache). The `q8` field of the
// argument structs carries the KIND: 0 f16, 1 q8, 2 fp4. Offsets are byte
// offsets so the CPU and Metal paths share the same cache layout, and the
// fp4 encoder repeats quants.c's fp4_quant_row step for step (UE4M3 ceiling
// of amax/6, nearest E2M1 with ties up, sign in bit 3, element j in the low
// nibble of byte j and element j+8 in its high nibble) so a row quantised
// here is byte-identical to one quantised on the CPU.

constant float kv_e2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline float kv_ue4m3_f(uint x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int e = (x >> 3) & 0xF, mn = x & 7;
    if (e == 0) return ldexp((float)mn, -9);
    return ldexp(1.0f + (float)mn / 8.0f, e - 7);
}

static inline uint kv_ue4m3_ceil(float s) {
    if (!(s > 0.0f)) return 0;
    if (s >= 448.0f) return 0x7E;
    int e;
    float f = frexp(s, e);
    int E = e - 1 + 7;
    if (E >= 1) {
        int mn = (int)ceil((f * 2.0f - 1.0f) * 8.0f);
        if (mn == 8) { mn = 0; E++; }
        if (E > 15 || (E == 15 && mn == 7)) return 0x7E;
        return (uint)((E << 3) | mn);
    }
    int mn = (int)ceil(s * 512.0f);
    if (mn >= 8) return 0x08;
    return (uint)mn;
}

static inline uint kv_e2m1_code(float v) {
    float a = fabs(v);
    uint i = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3
           : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.0f ? 6 : 7;
    return (v < 0.0f && i) ? (i | 8) : i;
}

static inline ulong kv_row_bytes(int kv_dim, int q8) {
    return q8 == 2 ? (ulong)(kv_dim / 16) * 9
         : q8      ? (ulong)(kv_dim / 32) * 34 : (ulong)kv_dim * 2;
}

static inline ulong kv_head_off(int kvh, int hd, int q8) {
    return q8 == 2 ? (ulong)(kvh * hd / 16) * 9
         : q8      ? (ulong)(kvh * hd / 32) * 34 : (ulong)(kvh * hd) * 2;
}

static inline void kv_store_row(device uchar *cache, device const float *src,
                                int q8, uint i) {
    if (q8 == 2) {
        device uchar *blk = cache + (ulong)i * 9;
        device const float *x = src + i * 16;
        float amax = 0;
        for (int j = 0; j < 16; j++) amax = max(amax, fabs(x[j]));
        // precise::divide: the library builds under fast math, whose divide
        // is not correctly rounded, and the CPU's encoder is (R6.161.1)
        uint sc = kv_ue4m3_ceil(precise::divide(amax, 6.0f));
        float d = kv_ue4m3_f(sc);
        float id = d > 0 ? precise::divide(1.0f, d) : 0.0f;
        blk[0] = (uchar)sc;
        for (int j = 0; j < 8; j++)
            blk[1 + j] = (uchar)(kv_e2m1_code(x[j] * id) |
                                 (kv_e2m1_code(x[j + 8] * id) << 4));
    } else if (q8) {
        device uchar *blk = cache + (ulong)i * 34;
        device half *dptr = (device half *)blk;
        device char *q = (device char *)(blk + 2);
        device const float *x = src + i * 32;
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = max(amax, fabs(x[j]));
        // precise::divide (R6.161.1): fast math's 1 / d was 2 ulp off on an
        // Apple GPU, so x * id fell just short of a k + 0.5 tie and the code
        // rounded toward zero where q8_quant_row rounds away
        float d = precise::divide(amax, 127.0f);
        float id = d > 0 ? precise::divide(1.0f, d) : 0.0f;
        *dptr = (half)d;
        for (int j = 0; j < 32; j++) q[j] = (char)round(x[j] * id);
    } else {
        ((device half *)cache)[i] = (half)src[i];
    }
}

static inline float kv_dot(device const uchar *row, device const float *qh,
                           int hd, int q8) {
    float s = 0;
    if (q8 == 2) {
        for (int b = 0; b < hd / 16; b++) {
            device const uchar *blk = row + (ulong)b * 9;
            float d = kv_ue4m3_f(blk[0]);
            device const float *xp = qh + b * 16;
            float t = 0;
            for (int j = 0; j < 8; j++)
                t += xp[j] * kv_e2m1[blk[1 + j] & 0xF]
                   + xp[j + 8] * kv_e2m1[blk[1 + j] >> 4];
            s += d * t;
        }
    } else if (q8) {
        for (int b = 0; b < hd / 32; b++) {
            device const uchar *blk = row + (ulong)b * 34;
            float d = (float)*(device const half *)blk;
            device const char *q = (device const char *)(blk + 2);
            device const float *xp = qh + b * 32;
            float t = 0;
            for (int j = 0; j < 32; j += 2)
                t += xp[j] * (float)q[j] + xp[j + 1] * (float)q[j + 1];
            s += d * t;
        }
    } else {
        device const half *k = (device const half *)row;
        for (int i = 0; i < hd; i++) s += qh[i] * (float)k[i];
    }
    return s;
}

static inline float2 kv_pair(device const uchar *row, int i2, int q8) {
    if (q8 == 2) {
        // elements 2*i2 and 2*i2+1 sit in the same block (16 is even) and,
        // being consecutive, in the same nibble half of two adjacent bytes
        // when 2*i2 % 16 < 8, else both in the high halves
        device const uchar *blk = row + (ulong)(i2 / 8) * 9;
        float d = kv_ue4m3_f(blk[0]);
        int j = (2 * i2) & 15;
        uint c0 = j < 8 ? (blk[1 + j] & 0xF) : (blk[1 + j - 8] >> 4);
        uint c1 = j + 1 < 8 ? (blk[1 + j + 1] & 0xF) : (blk[1 + j + 1 - 8] >> 4);
        return float2(d * kv_e2m1[c0], d * kv_e2m1[c1]);
    }
    if (q8) {
        device const uchar *blk = row + (ulong)(i2 / 16) * 34;
        float d = (float)*(device const half *)blk;
        device const char *q = (device const char *)(blk + 2);
        int j = (2 * i2) & 31;
        return float2(d * (float)q[j], d * (float)q[j + 1]);
    }
    device const half *h = (device const half *)row + 2 * i2;
    return float2((float)h[0], (float)h[1]);
}

// off is the FIRST column's byte offset; column c lands row_b bytes further on,
// so a prompt batch stores every token's K/V in one dispatch (grid.y = column).
// off is the LAYER's byte offset; the kernel places column c at position
// pos + c, modulo kv_rows when a ring is active (0 = flat absolute rows).
// q8 / off / row_b describe the K cache, vq8 / voff / vrow_b the V cache:
// the two differ under --kv k8v4 (K q8_0, V fp4).
// tap (R6.161.1, a test seam, 0 in every real run): also copy the floats a
// store reads into tap at tap_base + position * 2 * tap_stride (K), + tap_stride
// (V), for positions below tap_npos. It writes the tap and changes nothing else.
struct store_args { int kv_dim, q8, stride, pos, kv_rows; ulong off, row_b;
                    int vq8; ulong voff, vrow_b;
                    int tap, tap_stride, tap_npos, tap_pad; ulong tap_base; };

static inline int kv_units(int kv_dim, int q8) {
    return q8 == 2 ? kv_dim / 16 : q8 ? kv_dim / 32 : kv_dim;
}

kernel void k_store_kv(device const float *k_all [[buffer(0)]],
                       device const float *v_all [[buffer(1)]],
                       device uchar       *kc [[buffer(2)]],
                       device uchar       *vc [[buffer(3)]],
                       constant store_args &a [[buffer(4)]],
                       device float       *tap [[buffer(5)]],
                       uint2 gid [[thread_position_in_grid]]) {
    int nk = kv_units(a.kv_dim, a.q8), nv = kv_units(a.kv_dim, a.vq8);
    uint i = gid.x, col = gid.y;
    int p = a.pos + (int)col;
    if (a.tap && p < a.tap_npos) {   // R6.161.1: the floats this unit's store reads
        device float *t = tap + a.tap_base + (ulong)p * 2 * (ulong)a.tap_stride;
        int wk = a.q8 == 2 ? 16 : a.q8 ? 32 : 1, wv = a.vq8 == 2 ? 16 : a.vq8 ? 32 : 1;
        device const float *ks = k_all + (ulong)col * a.stride, *vs = v_all + (ulong)col * a.stride;
        if ((int)i < nk) for (int j = 0; j < wk; j++) t[i * wk + j] = ks[i * wk + j];
        if ((int)i < nv) for (int j = 0; j < wv; j++) t[a.tap_stride + i * wv + j] = vs[i * wv + j];
    }
    if (a.kv_rows > 0) p %= a.kv_rows;
    if ((int)i < nk)
        kv_store_row(kc + a.off + (ulong)p * a.row_b, k_all + (ulong)col * a.stride, a.q8, i);
    if (a.vrow_b && (int)i < nv)   // zero stride when V reads the K table
        kv_store_row(vc + a.voff + (ulong)p * a.vrow_b, v_all + (ulong)col * a.stride, a.vq8, i);
}

// ------------------------------------------------- decode fusion (n == 1)
//
// The 120B decode budget (docs/metal-decode-dispatch-budget-2026-09-01.md)
// measured 686 dispatches per token with a 3.4-4.8 us serialized chain cost
// each. These kernels fold the per-layer chain: every fused form reproduces
// the unfused kernels' arithmetic element for element — same expressions,
// same order, same conversions — so the contract is BYTE IDENTITY against
// the unfused path, gated, not argued. Justified by budget line items, not
// by what any other engine does (each kernel's saving is printed in the
// host comment beside its dispatch).

// rope(q) + rope(k) + f16-store(k,v): three dispatches -> one. Thread roles
// by flat index: q rope pairs, then k rope pairs (which also store the two
// elements they produced), then unroped k tail elements (head_dim past the
// roped span), then v pairs (straight f16 conversion). q8 caches keep the
// unfused path: a rope PAIR spans block boundaries, and the 32-wide block
// quant needs the whole roped row first.
struct rope_store_args {
    int   n_head, n_kv, head_dim, half_dim, pos, neox;
    float mscale;
    int   q_off_e, k_off_e, v_off_e;   // element offsets into the stage bufs
    ulong kc_off, vc_off;              // byte offsets of this row in the cache
    int   tap, tap_stride, tap_npos, tap_pad; ulong tap_base;   // as store_args (R6.161.1)
};

kernel void k_rope_store(device float        *q    [[buffer(0)]],
                         device float        *kt   [[buffer(1)]],
                         device const float  *vt   [[buffer(2)]],
                         device uchar        *kc   [[buffer(3)]],
                         device uchar        *vc   [[buffer(4)]],
                         device const float  *fr   [[buffer(5)]],
                         constant rope_store_args &a [[buffer(6)]],
                         device float        *tap  [[buffer(7)]],
                         uint t [[thread_position_in_grid]]) {
    int hd = a.head_dim, hf = a.half_dim;
    int rd = 2 * hf;                         // roped dims per head
    int q_pairs = a.n_head * hf;
    int k_pairs = a.n_kv * hf;
    int k_tail  = a.n_kv * (hd - rd);
    int kv_dim  = a.n_kv * hd;
    device half *kh = (device half *)(kc + a.kc_off);
    device half *vh = (device half *)(vc + a.vc_off);
    // R6.161.1: the floats each f16 store below reads, when the tap is on
    bool tapping = a.tap && a.pos < a.tap_npos;
    device float *tk = tap + a.tap_base + (ulong)a.pos * 2 * (ulong)a.tap_stride, *tv = tk + a.tap_stride;
    int i = (int)t;
    if (i < q_pairs) {
        int h = i / hf, j = i % hf;
        float ang = a.pos * fr[j];
        device float *p = q + a.q_off_e + h * hd;
        int i0 = a.neox ? j : 2 * j;
        int i1 = a.neox ? j + hf : i0 + 1;
        float2 y = rope_rot(p[i0], p[i1], ang, a.mscale);
        p[i0] = y.x;
        p[i1] = y.y;
        return;
    }
    i -= q_pairs;
    if (i < k_pairs) {
        int h = i / hf, j = i % hf;
        float ang = a.pos * fr[j];
        device float *p = kt + a.k_off_e + h * hd;
        int i0 = a.neox ? j : 2 * j;
        int i1 = a.neox ? j + hf : i0 + 1;
        float2 y = rope_rot(p[i0], p[i1], ang, a.mscale);
        p[i0] = y.x;
        p[i1] = y.y;
        kh[h * hd + i0] = (half)y.x;
        kh[h * hd + i1] = (half)y.y;
        if (tapping) { tk[h * hd + i0] = y.x; tk[h * hd + i1] = y.y; }
        return;
    }
    i -= k_pairs;
    if (i < k_tail) {
        int per = hd - rd;
        int h = i / per, j = rd + i % per;
        kh[h * hd + j] = (half)kt[a.k_off_e + h * hd + j];
        if (tapping) tk[h * hd + j] = kt[a.k_off_e + h * hd + j];
        return;
    }
    i -= k_tail;
    if (2 * i < kv_dim) {
        vh[2 * i]     = (half)vt[a.v_off_e + 2 * i];
        if (tapping) tv[2 * i] = vt[a.v_off_e + 2 * i];
        if (2 * i + 1 < kv_dim) {
            vh[2 * i + 1] = (half)vt[a.v_off_e + 2 * i + 1];
            if (tapping) tv[2 * i + 1] = vt[a.v_off_e + 2 * i + 1];
        }
    }
}

// The attention-front megakernel: residual-stream norm + Q/K/V matvecs +
// (optional qwen-style qk-norm) + rope + f16 KV store, ONE dispatch. This is
// the safe form of the persistent layer walk on Metal: a literal whole-layer
// kernel needs cross-threadgroup synchronization Metal does not guarantee
// (no forward-progress contract; a deadlock is a GPU watchdog event), so the
// walk is cut exactly where the data dependencies allow — whole heads per
// threadgroup, every dependency inside one barrier scope. Byte identity with
// the unfused chain is the gate: the norm replays k_rmsnorm's 256-thread
// tree, the dots replay the k_mv_* packed bodies through AFX (x served from
// threadgroup memory — same values, same order, no device re-reads), the
// qk-norm replays k_qknorm at its dispatched 64-thread shape, rope and store
// replay k_rope_store. n_embd caps at 7936 so the staged row and the
// reduction tree fit the 32 KB threadgroup budget; wider models keep the
// split path. A "wide" form that skipped staging and re-derived each normed
// element inline (x[i]*r*nw[i]) was built and measured 2026-09-01: the
// shader compiler contracts the inline renorm into the dot's fma chains, so
// it is NOT byte-identical on real data (the 70B caught it; fixtures did
// not — their small exact values round the same fused or not), and the 70B
// is bandwidth-bound anyway (no speed to win). Removed, negative recorded
// in docs/metal-decode-dispatch-budget-2026-09-01.md.
struct attn_front_args {
    int   n_embd, n_head, n_kv, head_dim, half_dim, pos, neox;
    float mscale, eps;
    ulong wq_off, wk_off, wv_off;
    int   has_bq, has_bk, has_bv;
    ulong kc_off, vc_off;
    int   has_qn, has_kn;
};

// Dot bodies: character-for-character the k_mv_* arithmetic with the
// activation load abstracted as AFX(i). Every accumulation keeps its
// original expression and order — that is the whole byte-identity argument.
#define AF_DOT_Q8_0(SV) { \
    int nb = NE / 32; \
    device const uchar *rw = wb + w_off + (ulong)row * nb * 34; \
    float s = 0; \
    for (int b = tiisg; b < nb; b += 32) { \
        device const uchar *blk = rw + (ulong)b * 34; \
        float d = (float)*(device const half *)blk; \
        device const packed_char4 *qq4 = (device const packed_char4 *)(blk + 2); \
        float t = 0; \
        for (int kk = 0; kk < 8; kk++) { \
            char4 qq = qq4[kk]; \
            t += (float)qq.x * AFX(b * 32 + 4 * kk + 0); \
            t += (float)qq.y * AFX(b * 32 + 4 * kk + 1); \
            t += (float)qq.z * AFX(b * 32 + 4 * kk + 2); \
            t += (float)qq.w * AFX(b * 32 + 4 * kk + 3); \
        } \
        s += d * t; \
    } \
    SV = s; }

#define AF_DOT_Q4_0(SV) { \
    int nb = NE / 32; \
    device const uchar *rw = wb + w_off + (ulong)row * nb * 18; \
    float s = 0; \
    for (int b = tiisg; b < nb; b += 32) { \
        device const uchar *blk = rw + (ulong)b * 18; \
        float d = (float)*(device const half *)blk; \
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 2); \
        float t = 0; \
        for (int kk = 0; kk < 4; kk++) { \
            uchar4 qq = q4[kk]; \
            int lo = b * 32 + 4 * kk, hi = lo + 16; \
            float4 xl = float4(AFX(lo + 0), AFX(lo + 1), AFX(lo + 2), AFX(lo + 3)); \
            float4 xh = float4(AFX(hi + 0), AFX(hi + 1), AFX(hi + 2), AFX(hi + 3)); \
            t += ((int)(qq.x & 0xF) - 8) * xl.x + ((int)(qq.x >> 4) - 8) * xh.x; \
            t += ((int)(qq.y & 0xF) - 8) * xl.y + ((int)(qq.y >> 4) - 8) * xh.y; \
            t += ((int)(qq.z & 0xF) - 8) * xl.z + ((int)(qq.z >> 4) - 8) * xh.z; \
            t += ((int)(qq.w & 0xF) - 8) * xl.w + ((int)(qq.w >> 4) - 8) * xh.w; \
        } \
        s += d * t; \
    } \
    SV = s; }

#define AF_DOT_Q4_K(SV) { \
    int nb = NE / 256; \
    device const uchar *rw = wb + w_off + (ulong)row * nb * 144; \
    float s = 0; \
    int nq = nb * 4; \
    for (int uq = tiisg; uq < nq; uq += 32) { \
        int b = uq >> 2, jj = uq & 3; \
        device const uchar *blk = rw + (ulong)b * 144; \
        float d    = (float)*(device const half *)blk; \
        float dmin = (float)*(device const half *)(blk + 2); \
        device const uchar *sc = blk + 4; \
        device const packed_uchar4 *q4 = \
            (device const packed_uchar4 *)(blk + 16 + jj * 32); \
        int xo = b * 256 + jj * 64; \
        uchar s1, m1, s2, m2; \
        get_scale_min_k4(jj * 2 + 0, sc, &s1, &m1); \
        get_scale_min_k4(jj * 2 + 1, sc, &s2, &m2); \
        float d1 = d * s1, mm1 = dmin * m1; \
        float d2 = d * s2, mm2 = dmin * m2; \
        float t1 = 0, t2 = 0, sx1 = 0, sx2 = 0; \
        for (int kk = 0; kk < 8; kk++) { \
            uchar4 qq = q4[kk]; \
            float xlv, xhv; \
            xlv = AFX(xo + 4 * kk + 0); xhv = AFX(xo + 32 + 4 * kk + 0); \
            t1 += (float)(qq.x & 0xF) * xlv;  sx1 += xlv; \
            t2 += (float)(qq.x >> 4)  * xhv;  sx2 += xhv; \
            xlv = AFX(xo + 4 * kk + 1); xhv = AFX(xo + 32 + 4 * kk + 1); \
            t1 += (float)(qq.y & 0xF) * xlv;  sx1 += xlv; \
            t2 += (float)(qq.y >> 4)  * xhv;  sx2 += xhv; \
            xlv = AFX(xo + 4 * kk + 2); xhv = AFX(xo + 32 + 4 * kk + 2); \
            t1 += (float)(qq.z & 0xF) * xlv;  sx1 += xlv; \
            t2 += (float)(qq.z >> 4)  * xhv;  sx2 += xhv; \
            xlv = AFX(xo + 4 * kk + 3); xhv = AFX(xo + 32 + 4 * kk + 3); \
            t1 += (float)(qq.w & 0xF) * xlv;  sx1 += xlv; \
            t2 += (float)(qq.w >> 4)  * xhv;  sx2 += xhv; \
        } \
        s += d1 * t1 - mm1 * sx1 + d2 * t2 - mm2 * sx2; \
    } \
    SV = s; }

#define AF_DOT_Q6_K(SV) { \
    int nb = NE / 256; \
    device const uchar *rw = wb + w_off + (ulong)row * nb * 210; \
    float s = 0; \
    int nh = nb * 2; \
    for (int uh = tiisg; uh < nh; uh += 32) { \
        int b = uh >> 1, half_i = uh & 1; \
        device const uchar *blk = rw + (ulong)b * 210; \
        device const uchar *ql = blk + half_i * 64; \
        device const uchar *qh = blk + 128 + half_i * 32; \
        device const char  *sc = (device const char *)(blk + 192) + half_i * 8; \
        float d = (float)*(device const half *)(blk + 208); \
        int xo = b * 256 + half_i * 128; \
        float t[8] = {0, 0, 0, 0, 0, 0, 0, 0}; \
        for (int is = 0; is < 2; is++) { \
            device const packed_uchar4 *l4  = (device const packed_uchar4 *)(ql + is * 16); \
            device const packed_uchar4 *l4b = (device const packed_uchar4 *)(ql + 32 + is * 16); \
            device const packed_uchar4 *h4  = (device const packed_uchar4 *)(qh + is * 16); \
            float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0; \
            for (int kk = 0; kk < 4; kk++) { \
                uchar4 lo = l4[kk], hi = l4b[kk], h = h4[kk]; \
                int x0o = xo + is * 16 + 4 * kk; \
                float4 xv0 = float4(AFX(x0o +  0), AFX(x0o +  1), AFX(x0o +  2), AFX(x0o +  3)); \
                float4 xv1 = float4(AFX(x0o + 32), AFX(x0o + 33), AFX(x0o + 34), AFX(x0o + 35)); \
                float4 xv2 = float4(AFX(x0o + 64), AFX(x0o + 65), AFX(x0o + 66), AFX(x0o + 67)); \
                float4 xv3 = float4(AFX(x0o + 96), AFX(x0o + 97), AFX(x0o + 98), AFX(x0o + 99)); \
                a0 += (float4(lo & 0xF) + float4((h >> 0) & 3) * 16.0f - 32.0f) * xv0; \
                a1 += (float4(hi & 0xF) + float4((h >> 2) & 3) * 16.0f - 32.0f) * xv1; \
                a2 += (float4(lo >> 4)  + float4((h >> 4) & 3) * 16.0f - 32.0f) * xv2; \
                a3 += (float4(hi >> 4)  + float4((h >> 6) & 3) * 16.0f - 32.0f) * xv3; \
            } \
            t[is * 4 + 0] = a0.x + a0.y + a0.z + a0.w; \
            t[is * 4 + 1] = a1.x + a1.y + a1.z + a1.w; \
            t[is * 4 + 2] = a2.x + a2.y + a2.z + a2.w; \
            t[is * 4 + 3] = a3.x + a3.y + a3.z + a3.w; \
        } \
        s += d * (sc[0] * t[0] + sc[2] * t[1] + sc[4] * t[2] + sc[6] * t[3] + \
                  sc[1] * t[4] + sc[3] * t[5] + sc[5] * t[6] + sc[7] * t[7]); \
    } \
    SV = s; }

// k_qknorm replica at the shape enc_qknorm_n actually dispatches it: 64
// threads, red tree from 32. All 256 threads reach every barrier (role and
// has_qn/has_kn are threadgroup-uniform); only tid < 64 touch data, exactly
// the lanes the unfused dispatch had.
#define AF_QKNORM(P, W) { \
    device float *pp = P; \
    float sq = 0; \
    if (tid < 64) { \
        for (int i = tid; i < hd; i += 64) sq += pp[i] * pp[i]; \
        red[tid] = sq; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint off = 32; off > 0; off >>= 1) { \
        if (tid < off) red[tid] += red[tid + off]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    float rq = rsqrt(red[0] / hd + a.eps); \
    if (tid < 64) \
        for (int i = tid; i < hd; i += 64) pp[i] = pp[i] * rq * W[i]; \
    threadgroup_barrier(mem_flags::mem_device); \
}

#define AF_PARAMS \
    device const uchar *wb    [[buffer(0)]], \
    device const float *x     [[buffer(1)]], \
    device const float *nw    [[buffer(2)]], \
    device float       *q_out [[buffer(3)]], \
    device float       *kt    [[buffer(4)]], \
    device float       *vt    [[buffer(5)]], \
    device uchar       *kc    [[buffer(6)]], \
    device uchar       *vc    [[buffer(7)]], \
    device const float *fr    [[buffer(8)]], \
    device const float *bq    [[buffer(9)]], \
    device const float *bk    [[buffer(10)]], \
    device const float *bv    [[buffer(11)]], \
    constant attn_front_args &a [[buffer(12)]], \
    device const float *qnw   [[buffer(13)]], \
    device const float *knw   [[buffer(14)]], \
    uint3 tid3  [[thread_position_in_threadgroup]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint  sgitg [[simdgroup_index_in_threadgroup]], \
    uint  tiisg [[thread_index_in_simdgroup]]

#define AF_BODY(DQ, DK, DV) \
    int u = (int)tgpig.x, hd = a.head_dim; \
    int role, head; \
    if (u < a.n_head)               { role = 0; head = u; } \
    else if (u < a.n_head + a.n_kv) { role = 1; head = u - a.n_head; } \
    else                            { role = 2; head = u - a.n_head - a.n_kv; } \
    ulong w_off = role == 0 ? a.wq_off : role == 1 ? a.wk_off : a.wv_off; \
    device float *yout = role == 0 ? q_out : role == 1 ? kt : vt; \
    device const float *bias = role == 0 ? bq : role == 1 ? bk : bv; \
    int has_bias = role == 0 ? a.has_bq : role == 1 ? a.has_bk : a.has_bv; \
    for (int rr = (int)sgitg; rr < hd; rr += 8) { \
        int row = head * hd + rr; \
        float sv = 0; \
        if (role == 0)      DQ(sv) \
        else if (role == 1) DK(sv) \
        else                DV(sv) \
        sv = simd_sum(sv); \
        if (tiisg == 0) yout[row] = has_bias ? sv + bias[row] : sv; \
    } \
    threadgroup_barrier(mem_flags::mem_device); \
    int hf = a.half_dim, rd = 2 * hf; \
    device half *kh = (device half *)(kc + a.kc_off); \
    device half *vh = (device half *)(vc + a.vc_off); \
    if (role == 0) { \
        if (a.has_qn) AF_QKNORM(q_out + head * hd, qnw) \
        for (int j = tid; j < hf; j += 256) { \
            float ang = a.pos * fr[j]; \
            device float *p = q_out + head * hd; \
            int i0 = a.neox ? j : 2 * j; \
            int i1 = a.neox ? j + hf : i0 + 1; \
            float2 y = rope_rot(p[i0], p[i1], ang, a.mscale); \
            p[i0] = y.x; \
            p[i1] = y.y; \
        } \
    } else if (role == 1) { \
        if (a.has_kn) AF_QKNORM(kt + head * hd, knw) \
        for (int j = tid; j < hf; j += 256) { \
            float ang = a.pos * fr[j]; \
            device float *p = kt + head * hd; \
            int i0 = a.neox ? j : 2 * j; \
            int i1 = a.neox ? j + hf : i0 + 1; \
            float2 y = rope_rot(p[i0], p[i1], ang, a.mscale); \
            p[i0] = y.x; \
            p[i1] = y.y; \
            kh[head * hd + i0] = (half)y.x; \
            kh[head * hd + i1] = (half)y.y; \
        } \
        for (int j = rd + tid; j < hd; j += 256) \
            kh[head * hd + j] = (half)kt[head * hd + j]; \
    } else { \
        for (int j = tid; j < hd; j += 256) \
            vh[head * hd + j] = (half)vt[head * hd + j]; \
    }

// Staged form: k_rmsnorm's exact strided sum and 256-slot tree, normed row
// parked in threadgroup memory for all three projections.
#define AF_KERNEL(NAME, DQ, DK, DV) \
kernel void NAME(AF_PARAMS) { \
    threadgroup float xb[7936]; \
    threadgroup float red[256]; \
    uint tid = tid3.x; \
    int NE = a.n_embd; \
    float s0 = 0; \
    for (int i = tid; i < NE; i += 256) s0 += x[i] * x[i]; \
    red[tid] = s0; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint off = 128; off > 0; off >>= 1) { \
        if (tid < off) red[tid] += red[tid + off]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    float r = rsqrt(red[0] / NE + a.eps); \
    for (int i = tid; i < NE; i += 256) xb[i] = x[i] * r * nw[i]; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    AF_BODY(DQ, DK, DV) \
}

#define AFX(i) xb[i]
AF_KERNEL(k_attn_front_q8_0,    AF_DOT_Q8_0, AF_DOT_Q8_0, AF_DOT_Q8_0)
AF_KERNEL(k_attn_front_q4_0,    AF_DOT_Q4_0, AF_DOT_Q4_0, AF_DOT_Q4_0)
AF_KERNEL(k_attn_front_q4_k,    AF_DOT_Q4_K, AF_DOT_Q4_K, AF_DOT_Q4_K)
AF_KERNEL(k_attn_front_q6_k,    AF_DOT_Q6_K, AF_DOT_Q6_K, AF_DOT_Q6_K)
AF_KERNEL(k_attn_front_q4k_q6k, AF_DOT_Q4_K, AF_DOT_Q4_K, AF_DOT_Q6_K)
#undef AFX

// residual add + the FOLLOWING rmsnorm: two dispatches -> one. The add and
// the reduction reproduce k_add and k_rmsnorm exactly (tid-strided square
// sum, 256-slot tree, same rounding path); x is updated in place and the
// normed row lands in y, exactly as the pair of kernels left them.
struct add_norm_args { int n; float eps; };

kernel void k_add_rmsnorm(device float       *x_all [[buffer(0)]],
                          device const float *d_all [[buffer(1)]],
                          device float       *y_all [[buffer(2)]],
                          device const float *w_all [[buffer(3)]],
                          constant add_norm_args &a [[buffer(4)]],
                          uint3 tid3 [[thread_position_in_threadgroup]],
                          uint3 tpg3 [[threads_per_threadgroup]],
                          uint3 tgpig [[threadgroup_position_in_grid]]) {
    threadgroup float red[256];
    uint tid = tid3.x, tpg = tpg3.x;
    int n = a.n;
    // grid.x: the group (k2-horizon's grouped norm, n each group's width; 0 for every other norm)
    const ulong g0 = (ulong)tgpig.x * n;
    device float *x = x_all + g0;
    device const float *d = d_all + g0;
    device float *y = y_all + g0;
    device const float *w = w_all + g0;
    for (int i = tid; i < n; i += tpg) x[i] += d[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (int i = tid; i < n; i += tpg) s += x[i] * x[i];
    red[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = rsqrt(red[0] / n + a.eps);
    for (int i = tid; i < n; i += tpg) y[i] = x[i] * r * w[i];
}

// Sandwich norm fusion (Muse-Glimmer / Gemma-2 / Gemma-3 / Gemma-4):
// post_norm(d) -> x += d_norm -> y = next_norm(x), three dispatches -> one,
// reproducing k_rmsnorm -> k_add -> k_rmsnorm bit-for-bit (0-ULP).
struct post_add_norm_args { int n; float post_eps, next_eps; };

static inline float postnorm_add_elem(float x, float d, float rp, float pw) {
#pragma clang fp contract(off)
    float dn = d * rp * pw;
    return x + dn;
}

kernel void k_postnorm_add_rmsnorm(device float       *x_all  [[buffer(0)]],
                                   device float       *d_all  [[buffer(1)]],
                                   device float       *y_all  [[buffer(2)]],
                                   device const float *pw_all [[buffer(3)]],
                                   device const float *nw_all [[buffer(4)]],
                                   constant post_add_norm_args &a [[buffer(5)]],
                                   uint3 tid3  [[thread_position_in_threadgroup]],
                                   uint3 tpg3  [[threads_per_threadgroup]],
                                   uint3 tgpig [[threadgroup_position_in_grid]]) {
    threadgroup float red[256];
    uint tid = tid3.x, tpg = tpg3.x;
    int n = a.n;
    const ulong g0 = (ulong)tgpig.x * n;
    device float *x = x_all + g0;
    device float *d = d_all + g0;
    device float *y = y_all + g0;
    device const float *pw = pw_all + g0;
    device const float *nw = nw_all + g0;

    float s0 = 0;
    for (int i = tid; i < n; i += tpg) s0 += d[i] * d[i];
    red[tid] = s0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rp = rsqrt(red[0] / n + a.post_eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s1 = 0;
    for (int i = tid; i < n; i += tpg) {
        float xi = postnorm_add_elem(x[i], d[i], rp, pw[i]);
        x[i] = xi;
        s1 += xi * xi;
    }
    red[tid] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rn = rsqrt(red[0] / n + a.next_eps);
    for (int i = tid; i < n; i += tpg) y[i] = x[i] * rn * nw[i];
}

// Decode fusion F2 for stablelm: x += d, then k_layernorm's row into y ([w | b] as there)
kernel void k_add_layernorm(device float       *x   [[buffer(0)]],
                            device const float *d   [[buffer(1)]],
                            device float       *y   [[buffer(2)]],
                            device const float *wb  [[buffer(3)]],
                            constant add_norm_args &a [[buffer(4)]],
                            uint3 tid3 [[thread_position_in_threadgroup]],
                            uint3 tpg3 [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    uint tid = tid3.x, tpg = tpg3.x;
    for (int i = tid; i < a.n; i += tpg) x[i] += d[i];
    threadgroup_barrier(mem_flags::mem_device);
    ln_row(x, y, wb, a.n, a.eps, red, tid, tpg);
}

// ---------------------------------------------------------------- attention
// One threadgroup per head: scores -> softmax -> weighted value sum.

// pos is the FIRST column's position; column c attends over [.., pos + c], so
// a prompt batch runs every token's attention in one dispatch (grid.y = col).
// Each column keeps its own score row and output slice, so the arithmetic per
// (head, position) is exactly what a per-token dispatch computed.
struct attn_args {
    int   head_dim, n_head, n_head_kv, n_ctx, pos;
    ulong l_off;      // this layer's byte offset into the K cache
    float scale;
    int   q8;         // K cache kind: 0 f16, 1 q8_0, 2 fp4
    int   window;     // sliding-window size for this layer (0 = full)
    int   has_sinks;  // gpt-oss: per-head sink joins softmax denominator only
    int   q_stride, att_stride, out_stride;
    int   kv_rows;    // ring capacity for this layer's rows (0 = flat)
    ulong v_off;      // this layer's byte offset into the V cache
    int   vq8;        // V cache kind (differs from q8 under --kv k8v4)
};

// Ring-aware KV row index: absolute position t lives at t % kv_rows when the
// window-aware ring is on. Same arithmetic as the CPU's model_kv_row_at and
// CUDA's kv_slot — three backends, one layout rule.
static inline ulong kv_row_off(int t, int kv_rows, ulong row_b) {
    return (ulong)(kv_rows > 0 ? t % kv_rows : t) * row_b;
}

// Cooperative-read variant of the K-score loop (RUNNER_METAL_ATTN_COOP=1).
//
// The 2026-08-15 diagnosis measured decode's KV read at 1.52 GB/s, ~18x worse
// per byte than the weight read in the same forward, and named the cause:
// k_attn gives each THREAD a whole KV row, so adjacent lanes address memory
// `row_b` apart -- 1024 B on e2b -- and one simdgroup load touches 32 distinct
// cache lines. (The V accumulation below is already coalesced: consecutive
// threads take consecutive elements of the SAME row, so only the score loop
// scatters, and only that loop changes here.)
//
// Cooperative form: one SIMDGROUP owns a row and its 32 lanes split the head
// dimension, so a load covers 32 consecutive elements instead of 32 rows, and
// the per-row dot finishes with one simd_sum.
//
// That reduction is why this is a separate kernel rather than an edit: summing
// 32 lane partials through a reduction tree is not the sequential accumulation
// k_attn performs, so the result is NOT bit-identical and the identity route
// cannot host it. It answers to tests/test_attn_tol.c the way the fast matvec
// answers to test_mv_tol.c, and ships off until a measurement promotes it.
static inline float kv_dot_coop(device const uchar *row, device const float *qh,
                                int hd, int q8, uint lane) {
    float s = 0;
    if (q8 == 2) {
        for (int b = (int)lane; b < hd / 16; b += 32) {
            device const uchar *blk = row + (ulong)b * 9;
            float d = kv_ue4m3_f(blk[0]);
            device const float *xp = qh + b * 16;
            float t = 0;
            for (int j = 0; j < 8; j++)
                t += xp[j] * kv_e2m1[blk[1 + j] & 0xF]
                   + xp[j + 8] * kv_e2m1[blk[1 + j] >> 4];
            s += d * t;
        }
    } else if (q8) {
        // One 32-element block per lane step: the block's scale is read once
        // and the 32 quants beneath it are contiguous.
        for (int b = (int)lane; b < hd / 32; b += 32) {
            device const uchar *blk = row + (ulong)b * 34;
            float d = (float)*(device const half *)blk;
            device const char *q = (device const char *)(blk + 2);
            device const float *xp = qh + b * 32;
            float t = 0;
            for (int j = 0; j < 32; j++) t += xp[j] * (float)q[j];
            s += d * t;
        }
    } else {
        device const half *k = (device const half *)row;
        for (int i = (int)lane; i < hd; i += 32) s += qh[i] * (float)k[i];
    }
    return simd_sum(s);
}

// Shared prologue and epilogue for the two attention kernels below. They
// differ ONLY in how the K scores are computed; keeping the rest in one place
// is what stops the gated variant from drifting from the route it is measured
// against.
#define ATTN_PROLOGUE \
    /* Decode gives this kernel only n_head threadgroups (8 on gemma-3-4b) on */ \
    /* an 8-core GPU, and its work grows linearly with context, so */ \
    /* threads-per-group is the only parallelism lever short of splitting the */ \
    /* KV range across threadgroups. 128 -> 256 is worth ~11% at 3k context; */ \
    /* 512 and 1024 measured IDENTICAL to 256 on an M1 (the pipeline allows */ \
    /* 1024), because per-thread work shrinks as fast as the reduction's */ \
    /* barrier count grows. 256 is therefore the measured size, and the extra */ \
    /* threadgroup scratch for 1024 buys nothing. The host still clamps to the */ \
    /* pipeline limit and to a power of two, which these reductions require. */ \
    threadgroup float red[256]; \
    uint tid = tid3.x, tpg = tpg3.x; \
    uint h = tgpig.x, col = tgpig.y; \
    int hd = a.head_dim; \
    int kvh = h / (a.n_head / a.n_head_kv); \
    int kv_dim = a.n_head_kv * hd; \
    ulong row_b = kv_row_bytes(kv_dim, a.q8); \
    ulong base = a.l_off + kv_head_off(kvh, hd, a.q8); \
    ulong row_v = kv_row_bytes(kv_dim, a.vq8); \
    ulong base_v = a.v_off + kv_head_off(kvh, hd, a.vq8); \
    int pos = a.pos + (int)col; \
    device const float *q = q_all + (ulong)col * a.q_stride; \
    device float *att = att_all + (ulong)col * a.att_stride; \
    device float *out = out_all + (ulong)col * a.out_stride; \
    device const float *qh = q + h * hd; \
    device float *ah = att + (ulong)h * a.n_ctx; \
    int t0 = 0; \
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1; \


#define ATTN_EPILOGUE \
 \
    /* max */ \
    float mx = -1e30f; \
    for (int t = t0 + tid; t <= pos; t += tpg) mx = max(mx, ah[t]); \
    if (a.has_sinks && tid == 0) mx = max(mx, sinks[h]); \
    red[tid] = mx; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint off = tpg / 2; off > 0; off >>= 1) { \
        if (tid < off) red[tid] = max(red[tid], red[tid + off]); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    mx = red[0]; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    /* exp + sum */ \
    float sum = 0; \
    for (int t = t0 + tid; t <= pos; t += tpg) { \
        float e = exp(ah[t] - mx); \
        ah[t] = e; \
        sum += e; \
    } \
    if (a.has_sinks && tid == 0) sum += exp(sinks[h] - mx); \
    red[tid] = sum; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint off = tpg / 2; off > 0; off >>= 1) { \
        if (tid < off) red[tid] += red[tid + off]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    sum = red[0]; \
    threadgroup_barrier(mem_flags::mem_device); \
 \
    for (int i = tid; i < hd; i += tpg) { \
        float o = 0; \
        for (int t = t0; t <= pos; t++) \
            o += ah[t] * kv_pair(vc + base_v + kv_row_off(t, a.kv_rows, row_v), i / 2, a.vq8)[i & 1]; \
        out[h * hd + i] = o / sum; \
    }

kernel void k_attn(device const float *q_all   [[buffer(0)]],
                   device const uchar *kc      [[buffer(1)]],
                   device const uchar *vc      [[buffer(2)]],
                   device float       *att_all [[buffer(3)]],
                   device float       *out_all [[buffer(4)]],
                   constant attn_args &a   [[buffer(5)]],
                   device const float *sinks [[buffer(6)]],
                   uint3 tgpig [[threadgroup_position_in_grid]],
                   uint3 tid3 [[thread_position_in_threadgroup]],
                   uint3 tpg3 [[threads_per_threadgroup]]) {
    ATTN_PROLOGUE
    for (int t = t0 + tid; t <= pos; t += tpg) {
        ah[t] = kv_dot(kc + base + kv_row_off(t, a.kv_rows, row_b), qh, hd, a.q8) * a.scale;
    }
    threadgroup_barrier(mem_flags::mem_device);
    ATTN_EPILOGUE
}

// Cooperative-read twin: one simdgroup owns a KV row and its lanes split
// head_dim, so a load covers 32 consecutive elements instead of 32 rows.
// Everything after the score loop is the shared epilogue.
kernel void k_attn_coop(device const float *q_all   [[buffer(0)]],
                   device const uchar *kc      [[buffer(1)]],
                   device const uchar *vc      [[buffer(2)]],
                   device float       *att_all [[buffer(3)]],
                   device float       *out_all [[buffer(4)]],
                   constant attn_args &a   [[buffer(5)]],
                   device const float *sinks [[buffer(6)]],
                   uint3 tgpig [[threadgroup_position_in_grid]],
                   uint3 tid3 [[thread_position_in_threadgroup]],
                   uint3 tpg3 [[threads_per_threadgroup]]) {
    ATTN_PROLOGUE
    {
        uint lane = tid & 31u, sg = tid >> 5, n_sg = tpg >> 5;
        for (int t = t0 + (int)sg; t <= pos; t += (int)n_sg) {
            float sc = kv_dot_coop(kc + base + kv_row_off(t, a.kv_rows, row_b), qh, hd,
                                   a.q8, lane) * a.scale;
            if (lane == 0) ah[t] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    ATTN_EPILOGUE
}

// ------------------------------------------------------- adapter (LoRA)
//
// The delta of a loaded adapter at one projection site, applied after the
// weight matvec has written y: t = A x, then y += scale * B t. A is [r][n_in]
// and B is [n_out][r], both f32, the same host buffers the CPU hook reads
// (model_lora_slot). One thread per rank row and column, then one per output
// element and column; each sum runs in index order.
struct lora_args { int n_in, n_out, r, xs, ys; float scale; };

kernel void k_lora_a(device const float *A [[buffer(0)]],
                     device const float *x [[buffer(1)]],
                     device float       *t [[buffer(2)]],
                     constant lora_args &a [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    uint k = gid.x, b = gid.y;
    if (k >= (uint)a.r) return;
    device const float *ar = A + (ulong)k * a.n_in;
    device const float *xr = x + (ulong)b * a.xs;
    float s = 0;
    for (int i = 0; i < a.n_in; i++) s += ar[i] * xr[i];
    t[(ulong)b * a.r + k] = s;
}

kernel void k_lora_b(device const float *B [[buffer(0)]],
                     device const float *t [[buffer(1)]],
                     device float       *y [[buffer(2)]],
                     constant lora_args &a [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, b = gid.y;
    if (j >= (uint)a.n_out) return;
    device const float *br = B + (ulong)j * a.r;
    device const float *tb = t + (ulong)b * a.r;
    float acc = 0;
    for (int k = 0; k < a.r; k++) acc += br[k] * tb[k];
    y[(ulong)b * a.ys + j] += a.scale * acc;
}

// ------------------------------------------------- tiled prefill attention
//
// k_attn at n > 1 gives every prompt column its own threadgroup, and each one
// walks the whole KV history of its head by itself: a 64-column batch over a
// 2,000-token history reads the same K and V rows 64 times per head. Measured
// on an M1 (Llama-3.2-3B, 2026-10-02) that traffic, not arithmetic, is what a
// growing agent conversation waits on: prefill fell from 61 tok/s at 700
// tokens of history to 26 at 2,100 and 16 at 3,700.
//
// Here one threadgroup takes ATTN_TILE consecutive columns. The row loops are
// the outer loops and the columns the inner ones, so a K row and a V element
// are fetched once and used by every column of the tile.
//
// The arithmetic per column is k_attn's, in k_attn's order: the same
// sequential dot per row (kv_dot), the same per-thread strided partition for
// the max and the exp-sum (started at the column's own t0, which is what the
// reduction order depends on), and the same sequential V accumulation over t.
// So this is not a tolerance route: tests/test_metal_attn_tile.py holds its
// output byte-identical to k_attn's, and RUNNER_METAL_ATTN_TILE=0 pins k_attn.
#define ATTN_TILE 8
#define ATTN_VBLK 128          // rows of scores held in threadgroup memory
struct attn_tile_args { int n_col; };

kernel void k_attn_tile(device const float *q_all   [[buffer(0)]],
                   device const uchar *kc      [[buffer(1)]],
                   device const uchar *vc      [[buffer(2)]],
                   device float       *att_all [[buffer(3)]],
                   device float       *out_all [[buffer(4)]],
                   constant attn_args &a   [[buffer(5)]],
                   device const float *sinks [[buffer(6)]],
                   constant attn_tile_args &ta [[buffer(7)]],
                   // the queries, 2 * max(head_dim, 256) float4 sized by the host
                   // (head_dim up to 512, 16 KB; the threadgroup then holds
                   // about 21 KB with red[] and pt[])
                   threadgroup float4 *qt [[threadgroup(0)]],
                   uint3 tgpig [[threadgroup_position_in_grid]],
                   uint3 tid3 [[thread_position_in_threadgroup]],
                   uint3 tpg3 [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    threadgroup float4 pt[2 * ATTN_VBLK];
    uint tid = tid3.x, tpg = tpg3.x;
    uint h = tgpig.x;
    int c0 = (int)tgpig.y * ATTN_TILE;
    int nc = min(ATTN_TILE, ta.n_col - c0);
    int hd = a.head_dim;
    int kvh = h / (a.n_head / a.n_head_kv);
    int kv_dim = a.n_head_kv * hd;
    ulong row_b = kv_row_bytes(kv_dim, a.q8);
    ulong base = a.l_off + kv_head_off(kvh, hd, a.q8);
    ulong row_v = kv_row_bytes(kv_dim, a.vq8);
    ulong base_v = a.v_off + kv_head_off(kvh, hd, a.vq8);
    int pos_lo = a.pos + c0, pos_hi = pos_lo + nc - 1;
    int t0_lo = 0;
    if (a.window > 0 && pos_lo - a.window + 1 > 0) t0_lo = pos_lo - a.window + 1;

    // The tile's queries, element-major in threadgroup memory: qt[2i] holds
    // element i of columns 0-3 and qt[2i+1] of columns 4-7 (zero past the
    // batch's last column), so the score loop reads them as two vectors
    // from on-chip memory instead of eight device streams.
    if (a.q8 == 0) {
        for (int i = (int)tid; i < hd; i += (int)tpg) {
            float4 lo = float4(0), hi = float4(0);
            for (int c = 0; c < nc; c++) {
                float v = q_all[(ulong)(c0 + c) * a.q_stride + h * hd + i];
                if (c < 4) lo[c] = v; else hi[c - 4] = v;
            }
            qt[2 * i] = lo;
            qt[2 * i + 1] = hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // scores: one K row, every column of the tile that can see it. For the
    // f16 cache each K element is loaded and widened once and feeds one
    // accumulator per column, element by element in kv_dot's order, so a
    // column's dot is the same chain of operations it is in k_attn. The
    // quantized caches go through kv_dot itself, a column at a time.
    for (int t = t0_lo + (int)tid; t <= pos_hi; t += (int)tpg) {
        device const uchar *row = kc + base + kv_row_off(t, a.kv_rows, row_b);
        // column c sees row t when t <= pos_lo + c and, under a window,
        // t >= pos_lo + c - window + 1
        int cs = t > pos_lo ? t - pos_lo : 0;
        int ce = nc;
        if (a.window > 0 && t + a.window - pos_lo < ce) ce = t + a.window - pos_lo;
        if (cs >= ce) continue;
        if (a.q8 == 0) {
            device const half *k = (device const half *)row;
            float4 acc0 = float4(0), acc1 = float4(0);
            for (int i = 0; i < hd; i++) {
                float kf = (float)k[i];
                acc0 += qt[2 * i] * kf;
                acc1 += qt[2 * i + 1] * kf;
            }
            for (int c = cs; c < ce; c++)
                att_all[(ulong)(c0 + c) * a.att_stride + (ulong)h * a.n_ctx + t] =
                    (c < 4 ? acc0[c] : acc1[c - 4]) * a.scale;
        } else {
            for (int c = cs; c < ce; c++) {
                device const float *qh = q_all + (ulong)(c0 + c) * a.q_stride + h * hd;
                att_all[(ulong)(c0 + c) * a.att_stride + (ulong)h * a.n_ctx + t] =
                    kv_dot(row, qh, hd, a.q8) * a.scale;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    // softmax, one column at a time over its own scores: k_attn's partition
    float sums[ATTN_TILE];
    for (int c = 0; c < nc; c++) {
        int pc = pos_lo + c;
        int t0 = 0;
        if (a.window > 0 && pc - a.window + 1 > 0) t0 = pc - a.window + 1;
        device float *ah = att_all + (ulong)(c0 + c) * a.att_stride + (ulong)h * a.n_ctx;
        float mx = -1e30f;
        for (int t = t0 + (int)tid; t <= pc; t += (int)tpg) mx = max(mx, ah[t]);
        if (a.has_sinks && tid == 0) mx = max(mx, sinks[h]);
        red[tid] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = tpg / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] = max(red[tid], red[tid + off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        mx = red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0;
        for (int t = t0 + (int)tid; t <= pc; t += (int)tpg) {
            float e = exp(ah[t] - mx);
            ah[t] = e;
            sum += e;
        }
        if (a.has_sinks && tid == 0) sum += exp(sinks[h] - mx);
        red[tid] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = tpg / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        sums[c] = red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);

    // values: one V element, every column of the tile, in order of t.
    //
    // A thread owns one output element and walks every row for it. Reading
    // the scores straight from the device, each thread fetched the tile's
    // whole score table, eight far-apart streams of it: head_dim copies per
    // threadgroup, and that was most of this phase (41 s of an 89 s prefill
    // of 4,321 tokens on an M1; 18 s now). The scores come through
    // threadgroup memory a block of rows at a time instead: the threads load
    // a block together, one device read per score, packed as two float4 per
    // row, and each then accumulates its element over the block. The
    // additions per (element, column) are the same ones in the same order,
    // so the output is unchanged.
    //
    // Measured and not kept (2026-10-02, same prefill, all within noise of
    // this form): four elements per thread, one float4 of columns per thread
    // so every thread is busy, the V rows staged in threadgroup memory too,
    // packed half4 V loads, and blocks of 32 to 256 rows. A block of 512
    // rows was slower (more threadgroup memory, fewer groups resident).
    int n_pass = (hd + (int)tpg - 1) / (int)tpg;
    for (int pass = 0; pass < n_pass; pass++) {
        int i = (int)tid + pass * (int)tpg;
        bool mine = i < hd;
        float4 o0 = float4(0), o1 = float4(0);
        for (int tb = t0_lo; tb <= pos_hi; tb += ATTN_VBLK) {
            int te = min(tb + ATTN_VBLK, pos_hi + 1);
            // a block of scores, row-major: pt[2r] holds columns 0-3 of row
            // tb + r and pt[2r+1] columns 4-7, zero where the column cannot
            // see the row (adding 0 * v leaves its sum as it was)
            for (int r = (int)tid; r < te - tb; r += (int)tpg) {
                int t = tb + r;
                int cs = t > pos_lo ? t - pos_lo : 0;
                int ce = nc;
                if (a.window > 0 && t + a.window - pos_lo < ce) ce = t + a.window - pos_lo;
                float4 lo = float4(0), hi = float4(0);
                for (int c = cs; c < ce; c++) {
                    float w = att_all[(ulong)(c0 + c) * a.att_stride + (ulong)h * a.n_ctx + t];
                    if (c < 4) lo[c] = w; else hi[c - 4] = w;
                }
                pt[2 * r] = lo;
                pt[2 * r + 1] = hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (mine) {
                for (int t = tb; t < te; t++) {
                    float v = kv_pair(vc + base_v + kv_row_off(t, a.kv_rows, row_v), i / 2, a.vq8)[i & 1];
                    o0 += pt[2 * (t - tb)] * v;
                    o1 += pt[2 * (t - tb) + 1] * v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (mine)
            for (int c = 0; c < nc; c++)
                out_all[(ulong)(c0 + c) * a.out_stride + h * hd + i] =
                    (c < 4 ? o0[c] : o1[c - 4]) / sums[c];
    }
}

// ------------------------------------------------- chunked decode attention
//
// k_attn gets n_head threadgroups and nothing else, so decode attention runs
// 8 threadgroups on an 8-core GPU while its work grows linearly with context.
// Widening threads-per-group bought ~11% at 3k and then saturated; the ceiling
// is threadgroup COUNT. These two kernels split the position range instead, so
// the grid becomes n_head * n_chunks.
//
// Standard online-softmax decomposition: each chunk reduces its own slice to
// (max, sum, unnormalised weighted V), and the combine pass rescales every
// chunk onto a common maximum. exp(s-m) never sees a positive argument, so the
// split cannot overflow where the single-pass kernel would not.
//
// The scores still land in the shared att buffer: chunks own disjoint position
// ranges, so they cannot collide.

struct attn_chunk_args {
    int   head_dim, n_head, n_head_kv, n_ctx, pos;
    ulong l_off;       // K cache
    float scale;
    int   q8;          // K cache kind
    int   window;
    int   chunk;       // positions per chunk
    int   n_chunks;
    int   kv_rows;     // ring capacity (0 = flat); see kv_row_off
    // No column strides: the host takes this path at n == 1 only (see the
    // n == 1 guard on the chunk dispatch in metal.m), so q, att and the
    // partials are all indexed from column zero.
    ulong v_off;       // V cache
    int   vq8;         // V cache kind
};

/* Shared halves of the chunked attention kernel; the two variants below
   differ only in how the K scores are read. */
#define ATTNC_PROLOGUE \
    threadgroup float red[256]; \
    uint tid = tid3.x, tpg = tpg3.x; \
    uint h = tgpig.x, z = tgpig.y; \
    int hd = a.head_dim; \
    int kvh = h / (a.n_head / a.n_head_kv); \
    int kv_dim = a.n_head_kv * hd; \
    ulong row_b = kv_row_bytes(kv_dim, a.q8); \
    ulong base = a.l_off + kv_head_off(kvh, hd, a.q8); \
    ulong row_v = kv_row_bytes(kv_dim, a.vq8); \
    ulong base_v = a.v_off + kv_head_off(kvh, hd, a.vq8); \
    int pos = a.pos; \
    device const float *qh = q_all + h * hd; \
    device float *ah = att_all + (ulong)h * a.n_ctx; \
 \
    int t0 = 0; \
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1; \
    int lo = t0 + (int)z * a.chunk; \
    int hi = min(lo + a.chunk - 1, pos); \
 \
    device float *acc = acc_all + ((ulong)h * a.n_chunks + z) * hd; \
    device float *ms  = ms_all  + ((ulong)h * a.n_chunks + z) * 2; \
 \
    if (lo > hi) { /* empty chunk: neutral partial */ \
        for (int i = tid; i < hd; i += tpg) acc[i] = 0; \
        if (tid == 0) { ms[0] = -1e30f; ms[1] = 0; } \
        return; \
    } \


#define ATTNC_EPILOGUE \
 \
    float mx = -1e30f; \
    for (int t = lo + (int)tid; t <= hi; t += tpg) mx = max(mx, ah[t]); \
    red[tid] = mx; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint off = tpg / 2; off > 0; off >>= 1) { \
        if (tid < off) red[tid] = max(red[tid], red[tid + off]); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    mx = red[0]; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
 \
    float sum = 0; \
    for (int t = lo + (int)tid; t <= hi; t += tpg) { \
        float e = exp(ah[t] - mx); \
        ah[t] = e; \
        sum += e; \
    } \
    red[tid] = sum; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint off = tpg / 2; off > 0; off >>= 1) { \
        if (tid < off) red[tid] += red[tid + off]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    sum = red[0]; \
    threadgroup_barrier(mem_flags::mem_device); \
 \
    /* UNNORMALISED: the combine pass owns the division, because the divisor is */ \
    /* not known until every chunk's maximum is. */ \
    for (int i = tid; i < hd; i += tpg) { \
        float o = 0; \
        for (int t = lo; t <= hi; t++) \
            o += ah[t] * kv_pair(vc + base_v + kv_row_off(t, a.kv_rows, row_v), i / 2, a.vq8)[i & 1]; \
        acc[i] = o; \
    } \
    if (tid == 0) { ms[0] = mx; ms[1] = sum; }

// Grouped-query decode attention: one threadgroup per (KV head, chunk) serves
// every query head that shares that KV head.
//
// k_attn_chunk_coop gives each QUERY head its own threadgroups, so under
// grouped-query attention the same K and V rows are fetched once per query
// head of the group: three times on Llama 3.2, and at a long context those
// fetches are the cost (4,321 rows on an M1: scores 19 ms and values 43 ms of
// a 150 ms token, against 87 ms for everything outside attention). Here a K
// element is loaded and widened once and feeds one partial sum per query
// head, and a V element one output sum per query head.
//
// Per query head it is k_attn_chunk_coop's arithmetic, operation for
// operation: the same lane partition and simd_sum for a score, the same
// reductions for the chunk's maximum and sum, the same t-ordered value sum.
// So the partials it writes are the bytes that kernel writes, and
// k_attn_combine is unchanged. f16 caches only; the host keeps the quantized
// kinds on k_attn_chunk_coop.
#define ATTN_GQA_MAX 16
kernel void k_attn_chunk_gqa(device const float *q_all   [[buffer(0)]],
                             device const uchar *kc      [[buffer(1)]],
                             device const uchar *vc      [[buffer(2)]],
                             device float       *att_all [[buffer(3)]],
                             device float       *acc_all [[buffer(4)]],
                             device float       *ms_all  [[buffer(5)]],
                             constant attn_chunk_args &a [[buffer(6)]],
                             uint3 tgpig [[threadgroup_position_in_grid]],
                             uint3 tid3  [[thread_position_in_threadgroup]],
                             uint3 tpg3  [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    uint tid = tid3.x, tpg = tpg3.x;
    uint kvh = tgpig.x, z = tgpig.y;
    int hd = a.head_dim;
    int G = a.n_head / a.n_head_kv;
    uint h0 = kvh * (uint)G;
    int kv_dim = a.n_head_kv * hd;
    ulong row_b = kv_row_bytes(kv_dim, 0);
    ulong base = a.l_off + kv_head_off(kvh, hd, 0);
    ulong base_v = a.v_off + kv_head_off(kvh, hd, 0);
    int pos = a.pos;
    int t0 = 0;
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1;
    int lo = t0 + (int)z * a.chunk;
    int hi = min(lo + a.chunk - 1, pos);

    if (lo > hi) { /* empty chunk: neutral partials for every head */
        for (int g = 0; g < G; g++) {
            device float *acc = acc_all + ((ulong)(h0 + g) * a.n_chunks + z) * hd;
            device float *ms  = ms_all  + ((ulong)(h0 + g) * a.n_chunks + z) * 2;
            for (int i = tid; i < hd; i += tpg) acc[i] = 0;
            if (tid == 0) { ms[0] = -1e30f; ms[1] = 0; }
        }
        return;
    }

    if (a.chunk <= 128) {
        threadgroup float sm_att[ATTN_GQA_MAX * 128];
        uint lane = tid & 31u, sg = tid >> 5, n_sg = tpg >> 5;
        int n_tok = hi - lo + 1;
        for (int t = lo + (int)sg; t <= hi; t += (int)n_sg) {
            device const half *k = (device const half *)(kc + base + kv_row_off(t, a.kv_rows, row_b));
            float s[ATTN_GQA_MAX];
            for (int g = 0; g < G; g++) s[g] = 0;
            for (int i = (int)lane; i < hd; i += 32) {
                float kf = (float)k[i];
                for (int g = 0; g < G; g++)
                    s[g] += q_all[(h0 + g) * hd + i] * kf;
            }
            int toff = t - lo;
            for (int g = 0; g < G; g++) {
                float sc = simd_sum(s[g]) * a.scale;
                if (lane == 0) sm_att[g * 128 + toff] = sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < G; g++) {
            threadgroup float *ah = sm_att + g * 128;
            float mx = (int)tid < n_tok ? ah[tid] : -1e30f;
            red[tid] = mx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint off = tpg / 2; off > 0; off >>= 1) {
                if (tid < off) red[tid] = max(red[tid], red[tid + off]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            mx = red[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sum = 0.0f;
            if ((int)tid < n_tok) {
                float e = exp(ah[tid] - mx);
                ah[tid] = e;
                sum = e;
            }
            red[tid] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint off = tpg / 2; off > 0; off >>= 1) {
                if (tid < off) red[tid] += red[tid + off];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            sum = red[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                device float *ms = ms_all + ((ulong)(h0 + g) * a.n_chunks + z) * 2;
                ms[0] = mx;
                ms[1] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = tid; i < hd; i += tpg) {
            float o[ATTN_GQA_MAX];
            for (int g = 0; g < G; g++) o[g] = 0.0f;
            for (int j = 0; j < n_tok; j++) {
                float v = (float)((device const half *)(vc + base_v + kv_row_off(lo + j, a.kv_rows, row_b)))[i];
                for (int g = 0; g < G; g++)
                    o[g] += sm_att[g * 128 + j] * v;
            }
            for (int g = 0; g < G; g++)
                acc_all[((ulong)(h0 + g) * a.n_chunks + z) * hd + i] = o[g];
        }
        return;
    }

    {
        uint lane = tid & 31u, sg = tid >> 5, n_sg = tpg >> 5;
        for (int t = lo + (int)sg; t <= hi; t += (int)n_sg) {
            device const half *k = (device const half *)(kc + base + kv_row_off(t, a.kv_rows, row_b));
            float s[ATTN_GQA_MAX];
            for (int g = 0; g < G; g++) s[g] = 0;
            for (int i = (int)lane; i < hd; i += 32) {
                float kf = (float)k[i];
                for (int g = 0; g < G; g++)
                    s[g] += q_all[(h0 + g) * hd + i] * kf;
            }
            for (int g = 0; g < G; g++) {
                float sc = simd_sum(s[g]) * a.scale;
                if (lane == 0) att_all[(ulong)(h0 + g) * a.n_ctx + t] = sc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (int g = 0; g < G; g++) {
        device float *ah = att_all + (ulong)(h0 + g) * a.n_ctx;
        device float *ms = ms_all + ((ulong)(h0 + g) * a.n_chunks + z) * 2;
        float mx = -1e30f;
        for (int t = lo + (int)tid; t <= hi; t += tpg) mx = max(mx, ah[t]);
        red[tid] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = tpg / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] = max(red[tid], red[tid + off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        mx = red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sum = 0;
        for (int t = lo + (int)tid; t <= hi; t += tpg) {
            float e = exp(ah[t] - mx);
            ah[t] = e;
            sum += e;
        }
        red[tid] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = tpg / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        sum = red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { ms[0] = mx; ms[1] = sum; }
    }
    threadgroup_barrier(mem_flags::mem_device);

    /* UNNORMALISED partials, as in k_attn_chunk: the combine pass divides */
    for (int i = tid; i < hd; i += tpg) {
        float o[ATTN_GQA_MAX];
        for (int g = 0; g < G; g++) o[g] = 0;
        for (int t = lo; t <= hi; t++) {
            float v = (float)((device const half *)(vc + base_v + kv_row_off(t, a.kv_rows, row_b)))[i];
            for (int g = 0; g < G; g++)
                o[g] += att_all[(ulong)(h0 + g) * a.n_ctx + t] * v;
        }
        for (int g = 0; g < G; g++)
            acc_all[((ulong)(h0 + g) * a.n_chunks + z) * hd + i] = o[g];
    }
}

kernel void k_attn_chunk(device const float *q_all   [[buffer(0)]],
                         device const uchar *kc      [[buffer(1)]],
                         device const uchar *vc      [[buffer(2)]],
                         device float       *att_all [[buffer(3)]],
                         device float       *acc_all [[buffer(4)]],
                         device float       *ms_all  [[buffer(5)]],
                         constant attn_chunk_args &a [[buffer(6)]],
                         uint3 tgpig [[threadgroup_position_in_grid]],
                         uint3 tid3  [[thread_position_in_threadgroup]],
                         uint3 tpg3  [[threads_per_threadgroup]]) {
    ATTNC_PROLOGUE
    for (int t = lo + (int)tid; t <= hi; t += tpg)
        ah[t] = kv_dot(kc + base + kv_row_off(t, a.kv_rows, row_b), qh, hd, a.q8) * a.scale;
    threadgroup_barrier(mem_flags::mem_device);
    ATTNC_EPILOGUE
}

// Cooperative-read twin of the chunked kernel. This is the one that matters
// at long context: decode takes the chunked path whenever the span is worth
// splitting, so k_attn_coop above only ever runs on short spans.
kernel void k_attn_chunk_coop(device const float *q_all   [[buffer(0)]],
                         device const uchar *kc      [[buffer(1)]],
                         device const uchar *vc      [[buffer(2)]],
                         device float       *att_all [[buffer(3)]],
                         device float       *acc_all [[buffer(4)]],
                         device float       *ms_all  [[buffer(5)]],
                         constant attn_chunk_args &a [[buffer(6)]],
                         uint3 tgpig [[threadgroup_position_in_grid]],
                         uint3 tid3  [[thread_position_in_threadgroup]],
                         uint3 tpg3  [[threads_per_threadgroup]]) {
    ATTNC_PROLOGUE
    {
        uint lane = tid & 31u, sg = tid >> 5, n_sg = tpg >> 5;
        for (int t = lo + (int)sg; t <= hi; t += (int)n_sg) {
            float sc = kv_dot_coop(kc + base + kv_row_off(t, a.kv_rows, row_b), qh, hd,
                                   a.q8, lane) * a.scale;
            if (lane == 0) ah[t] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    ATTNC_EPILOGUE
}

struct attn_comb_args { int head_dim, n_head, n_chunks, has_sinks; };

kernel void k_attn_combine(device const float *acc_all [[buffer(0)]],
                           device const float *ms_all  [[buffer(1)]],
                           device float       *out_all [[buffer(2)]],
                           constant attn_comb_args &a  [[buffer(3)]],
                           device const float *sinks   [[buffer(4)]],
                           uint3 tgpig [[threadgroup_position_in_grid]],
                           uint3 tid3  [[thread_position_in_threadgroup]],
                           uint3 tpg3  [[threads_per_threadgroup]]) {
    uint tid = tid3.x, tpg = tpg3.x;
    uint h = tgpig.x;
    int hd = a.head_dim;
    device const float *ms = ms_all + (ulong)h * a.n_chunks * 2;

    float M = -1e30f;
    for (int z = 0; z < a.n_chunks; z++) M = max(M, ms[z * 2]);
    if (a.has_sinks) M = max(M, sinks[h]);

    float denom = 0;
    for (int z = 0; z < a.n_chunks; z++) denom += ms[z * 2 + 1] * exp(ms[z * 2] - M);
    // A sink joins the denominator only -- it contributes no value vector --
    // exactly as the single-pass kernel treats it.
    if (a.has_sinks) denom += exp(sinks[h] - M);

    for (int i = tid; i < hd; i += tpg) {
        float o = 0;
        for (int z = 0; z < a.n_chunks; z++)
            o += acc_all[((ulong)h * a.n_chunks + z) * hd + i] * exp(ms[z * 2] - M);
        out_all[h * hd + i] = o / denom;
    }
}

// ---------------------------------------------------------------- elementwise

// The SiLU and the sigmoid, as the CPU route computes them (act.h's silu_f and
// sigmoid_f): the same -80 and 80 cut points, an exp within an ulp of the
// host's libm expf, and an IEEE divide (R6.123). The library is compiled with
// default options, so a bare exp() is the device's FAST exp, and its error
// differs between Apple GPU generations: on one generation it reached 16 ulp
// in [-20, 20] and 64 near +-87 against a correctly rounded exp, where
// precise::exp stays within 1 of libm. The SiLU inherited that, and
// test-kv-tol's k8v4 arm on test-q40.gguf read 5.48x its floor there (0.01x on
// an older generation). Without the cut points a -inf input gave NaN where the
// CPU gives 0. The divide is precise:: so the result is the order act.h and a
// strict build write, (x / (1 + e)) * up, on every input: with a bare / the
// compiler is free to reassociate the caller's multiply into the division.
// Every activation kernel below calls these two; gpt-oss's swiglu_oai keeps its
// own -50 cut and alpha, as model.c's gated_act does, with the same exp and
// divide. tests/test_metal_act.m holds each of them to the CPU's functions on
// boundary inputs.
static inline float act_sigmoid(float x) {
    return x < -80.0f ? 0.0f : x > 80.0f ? 1.0f : precise::divide(1.0f, 1.0f + precise::exp(-x));
}

static inline float act_silu(float x) {
    return x < -80.0f ? 0.0f : precise::divide(x, 1.0f + precise::exp(-x));
}

// The elementwise family takes the prompt batch in grid.y: thread (i, col)
// touches element i of column col, at gs/us elements per column. Each element
// was always independent, so this is BIT-IDENTICAL -- only the encoding
// changes. It exists because these ops were 175n of the 240n per-token
// dispatches measured in docs/metal-dispatch-census-2026-08-13.md, and
// batching the 65n of qknorm/headnorm was already worth +2.1% prefill.
// At n_col == 1 the strides are never read.
kernel void k_silu_mul(device float       *g [[buffer(0)]],
                       device const float *u [[buffer(1)]],
                       constant int       &n [[buffer(2)]],
                       constant int       &gs [[buffer(3)]],
                       constant int       &us [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x < n) {
        device float *gp = g + (ulong)gid.y * gs;
        device const float *up = u + (ulong)gid.y * us;
        float x = gp[gid.x];
        gp[gid.x] = act_silu(x) * up[gid.x];
    }
}

// spark2_5's per-HEAD output gate: one sigmoid per head scales every one of
// its hd outputs, x[h*hd + d] *= sigmoid(g[h]); the CPU's per-head loop in
// the attention stage with k_sigmoid_mul's arithmetic.
kernel void k_head_sigmoid_mul(device float       *x [[buffer(0)]],
                               device const float *g [[buffer(1)]],
                               constant int       &n [[buffer(2)]],
                               constant int       &xs [[buffer(3)]],
                               constant int       &gs [[buffer(4)]],
                               constant int       &hd [[buffer(5)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x < n) {
        device float *xp = x + (ulong)gid.y * xs;
        device const float *gp = g + (ulong)gid.y * gs;
        xp[gid.x] *= act_sigmoid(gp[(int)gid.x / hd]);
    }
}

// attention output gate (afmoe / muse-glimmer): x *= sigmoid(gate), the
// same arithmetic as the CPU's 1/(1+expf(-g)) and CUDA's k_q35_attn_gate.
// exp() overflow on a large negative gate saturates to 0 exactly as libm's
// expf does, so no clamp is needed for identity with the CPU oracle.
kernel void k_sigmoid_mul(device float       *x [[buffer(0)]],
                          device const float *g [[buffer(1)]],
                          constant int       &n [[buffer(2)]],
                          constant int       &xs [[buffer(3)]],
                          constant int       &gs [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x < n) {
        device float *xp = x + (ulong)gid.y * xs;
        device const float *gp = g + (ulong)gid.y * gs;
        xp[gid.x] *= act_sigmoid(gp[gid.x]);
    }
}

kernel void k_gelu_mul(device float       *g [[buffer(0)]],
                       device const float *u [[buffer(1)]],
                       constant int       &n [[buffer(2)]],
                       constant int       &gs [[buffer(3)]],
                       constant int       &us [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x < n) {
        device float *gp = g + (ulong)gid.y * gs;
        device const float *up = u + (ulong)gid.y * us;
        float x = gp[gid.x];
        // Metal compiles with fast math, where tanh() is evaluated through
        // exp(2a): for large |a| that overflows to inf and inf/inf yields NaN,
        // while the CPU oracle's libm tanhf saturates. Gemma-class models
        // reach it — gemma-3-4b's layer-0 gate produced NaN logits here, and
        // the model emitted only token 0. Clamping to a magnitude where tanh
        // is already exactly +/-1.0f in fp32 cannot change any representable
        // result, so this guard is invisible to the identity gates. Same
        // hazard, same fix as the `g < -80` early-out in the CPU silu path.
        float a = 0.7978845608f * (x + 0.044715f * x * x * x);
        float t = tanh(clamp(a, -16.0f, 16.0f));
        gp[gid.x] = 0.5f * x * (1.0f + t) * up[gid.x];
    }
}

// erf, which the Metal standard library does not provide: Abramowitz and
// Stegun 7.1.26, absolute error at most 1.5e-7. Inside the GELU,
// 0.5 * x * (1 + erf(x / sqrt 2)), that is below float rounding relative to
// the result for every x, so the CPU's libm erff and this agree at the
// identity gates' precision.
static inline float erf_as(float x) {
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                        - 0.284496736f) * t + 0.254829592f) * t) * exp(-a * a);
    return copysign(y, x);
}

// The exact GELU, transformers' ACT2FN["gelu"] (spark2_5): 1:1 with
// gated_act(ACT_GELU_ERF) on the CPU, 0.5 * g * (1 + erf(g / sqrt 2)) * u.
kernel void k_gelu_erf_mul(device float       *g [[buffer(0)]],
                           device const float *u [[buffer(1)]],
                           constant int       &n [[buffer(2)]],
                           constant int       &gs [[buffer(3)]],
                           constant int       &us [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x < n) {
        device float *gp = g + (ulong)gid.y * gs;
        device const float *up = u + (ulong)gid.y * us;
        float x = gp[gid.x];
        gp[gid.x] = 0.5f * x * (1.0f + erf_as(x * 0.70710678118654752f)) * up[gid.x];
    }
}

// Fused dense FFN Gate + Up + Activation decode kernels (0-ULP byte-identical
// to k_mvg_{q5_K,q6_K,q4_K} on w_gate and w_up followed by k_{silu,gelu,gelu_erf}_mul):
// reads x once in registers for both sibling projections and writes hb once.
struct ffn_gua_args { int n_in, n_out; ulong wg_off, wu_off; int act, n_col, x_stride, y_stride; };

static inline float ffn_gua_apply(float gx, float ux, int act) {
    if (act == 1) {
        float a = 0.7978845608f * (gx + 0.044715f * gx * gx * gx);
        float t = tanh(clamp(a, -16.0f, 16.0f));
        return 0.5f * gx * (1.0f + t) * ux;
    }
    if (act == 2) {
        return 0.5f * gx * (1.0f + erf_as(gx * 0.70710678118654752f)) * ux;
    }
    return act_silu(gx) * ux;
}

static inline float ffn_q5k_acc_16l(float acc, device const uchar *wb, ulong w_off, uint row, int nb, int b,
                                    int jj, int l0, int soff, bool hi, uchar u1, uchar u2,
                                    float4 xl0, float4 xl1, float4 xh0, float4 xh1,
                                    float sx1, float sx2) {
#pragma clang fp contract(off) reassociate(off)
    device const uchar *blk = wb + w_off + ((ulong)row * nb + b) * 176;
    float d = (float)*(device const half *)blk;
    float dmin = (float)*(device const half *)(blk + 2);
    device const uchar *qsc = blk + 4;
    ushort B = *(device const ushort *)(qsc + soff);
    ushort C = *(device const ushort *)(qsc + soff + 4);
    ushort A = *(device const ushort *)(qsc + soff + 8);
    ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
    ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
    uchar s1 = sc & 0xFF, s2 = sc >> 8, m1 = mn & 0xFF, m2 = mn >> 8;
    device const packed_uchar4 *q4  = (device const packed_uchar4 *)(blk + 48 + jj * 32 + l0);
    device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(blk + 16 + l0);
    uchar4 q0 = q4[0], q1 = q4[1], h0 = qh4[0], h1 = qh4[1];
    float4 t1 = fma(float4(q0 & 0xF) + select(float4(0.0f), float4(16.0f), (h0 & u1) != 0), xl0,
                   (float4(q1 & 0xF) + select(float4(0.0f), float4(16.0f), (h1 & u1) != 0)) * xl1);
    float4 t2 = fma(float4(q0 >> 4)  + select(float4(0.0f), float4(16.0f), (h0 & u2) != 0), xh0,
                   (float4(q1 >> 4)  + select(float4(0.0f), float4(16.0f), (h1 & u2) != 0)) * xh1);
    return q4k_tail_acc(acc, d, s1, f4_sum4(t1),
                        dmin, m1, sx1, s2, f4_sum4(t2), m2, sx2);
}

static inline float ffn_q6k_acc_16l(float acc, device const uchar *wb, ulong w_off, uint row, int nb, int b,
                                    int ip, int l0, int is,
                                    float4 x0, float4 x1, float4 x2, float4 x3) {
#pragma clang fp contract(off) reassociate(off)
    device const uchar *blk = wb + w_off + ((ulong)row * nb + b) * 210;
    uchar4 lo = *(device const packed_uchar4 *)(blk + ip * 64 + l0);
    uchar4 hi = *(device const packed_uchar4 *)(blk + ip * 64 + 32 + l0);
    uchar4 h  = *(device const packed_uchar4 *)(blk + 128 + ip * 32 + l0);
    device const char *sc = (device const char *)(blk + 192) + is;
    float d = (float)*(device const half *)(blk + 208);
    float4 a0 = fma(float4((h >> 0) & 3), 16.0f, float4(lo & 0xF) - 32.0f) * x0;
    float4 a1 = fma(float4((h >> 2) & 3), 16.0f, float4(hi & 0xF) - 32.0f) * x1;
    float4 a2 = fma(float4((h >> 4) & 3), 16.0f, float4(lo >> 4)  - 32.0f) * x2;
    float4 a3 = fma(float4((h >> 6) & 3), 16.0f, float4(hi >> 4)  - 32.0f) * x3;
    return q6k_tail_acc(acc, d, sc[0], f4_sum4(a0), sc[2], f4_sum4(a1),
                        sc[4], f4_sum4(a2), sc[6], f4_sum4(a3));
}

static inline void ffn_q5k_load_16l(device const uchar *wb, ulong w_off, uint row, int nb, int b,
                                    int jj, int l0, int soff, bool hi,
                                    thread float &d, thread float &dmin, thread uint &scmn,
                                    thread uchar4 &q0, thread uchar4 &q1, thread uchar4 &h0, thread uchar4 &h1) {
    device const uchar *blk = wb + w_off + ((ulong)row * nb + b) * 176;
    d = (float)*(device const half *)blk;
    dmin = (float)*(device const half *)(blk + 2);
    device const uchar *qsc = blk + 4;
    ushort B = *(device const ushort *)(qsc + soff);
    ushort C = *(device const ushort *)(qsc + soff + 4);
    ushort A = *(device const ushort *)(qsc + soff + 8);
    ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
    ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
    scmn = (uint)sc | ((uint)mn << 16);
    device const packed_uchar4 *q4  = (device const packed_uchar4 *)(blk + 48 + jj * 32 + l0);
    device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(blk + 16 + l0);
    q0 = q4[0]; q1 = q4[1]; h0 = qh4[0]; h1 = qh4[1];
}

static inline float ffn_q5k_dot_16l(float acc, float d, float dmin, uint sm,
                                    uchar4 q0, uchar4 q1, uchar4 h0, uchar4 h1,
                                    uchar u1, uchar u2,
                                    float4 xl0, float4 xl1, float4 xh0, float4 xh1,
                                    float sx1, float sx2) {
#pragma clang fp contract(off) reassociate(off)
    float4 t1 = fma(float4(q0 & 0xF) + select(float4(0.0f), float4(16.0f), (h0 & u1) != 0), xl0,
                   (float4(q1 & 0xF) + select(float4(0.0f), float4(16.0f), (h1 & u1) != 0)) * xl1);
    float4 t2 = fma(float4(q0 >> 4)  + select(float4(0.0f), float4(16.0f), (h0 & u2) != 0), xh0,
                   (float4(q1 >> 4)  + select(float4(0.0f), float4(16.0f), (h1 & u2) != 0)) * xh1);
    return q4k_tail_acc(acc, d, (uchar)(sm & 0xFFu), f4_sum4(t1),
                        dmin, (uchar)((sm >> 16) & 0xFFu), sx1,
                        (uchar)((sm >> 8) & 0xFFu), f4_sum4(t2),
                        (uchar)(sm >> 24), sx2);
}

static inline void ffn_q6k_load_16l(device const uchar *wb, ulong w_off, uint row, int nb, int b,
                                    int ip, int l0, int is,
                                    thread float &d, thread char4 &scv,
                                    thread uchar4 &lo, thread uchar4 &hi, thread uchar4 &h) {
    device const uchar *blk = wb + w_off + ((ulong)row * nb + b) * 210;
    lo = *(device const packed_uchar4 *)(blk + ip * 64 + l0);
    hi = *(device const packed_uchar4 *)(blk + ip * 64 + 32 + l0);
    h  = *(device const packed_uchar4 *)(blk + 128 + ip * 32 + l0);
    device const char *sc = (device const char *)(blk + 192) + is;
    scv = char4(sc[0], sc[2], sc[4], sc[6]);
    d = (float)*(device const half *)(blk + 208);
}

static inline float ffn_q6k_dot_16l(float acc, float d, char4 sv,
                                    uchar4 lo, uchar4 hi, uchar4 h,
                                    float4 x0, float4 x1, float4 x2, float4 x3) {
#pragma clang fp contract(off) reassociate(off)
    float4 a0 = fma(float4((h >> 0) & 3), 16.0f, float4(lo & 0xF) - 32.0f) * x0;
    float4 a1 = fma(float4((h >> 2) & 3), 16.0f, float4(hi & 0xF) - 32.0f) * x1;
    float4 a2 = fma(float4((h >> 4) & 3), 16.0f, float4(lo >> 4)  - 32.0f) * x2;
    float4 a3 = fma(float4((h >> 6) & 3), 16.0f, float4(hi >> 4)  - 32.0f) * x3;
    return q6k_tail_acc(acc, d, sv.x, f4_sum4(a0), sv.y, f4_sum4(a1),
                        sv.z, f4_sum4(a2), sv.w, f4_sum4(a3));
}

#define FFN_GUA_PARAMS \
    device const uchar *wbg [[buffer(0)]], \
    device const uchar *wbu [[buffer(1)]], \
    device const float *x   [[buffer(2)]], \
    device float       *y   [[buffer(3)]], \
    constant ffn_gua_args &a [[buffer(4)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint3 ntg   [[threads_per_threadgroup]], \
    ushort tiisg [[thread_index_in_simdgroup]], \
    ushort sgitg [[simdgroup_index_in_threadgroup]]

kernel void k_ffn_gua_q5_K(FFN_GUA_PARAMS) {
#pragma clang fp contract(off) reassociate(off)
    int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15;
    int jj = tid >> 2, ir = tid & 3, l0 = ir * 8, soff = (jj * 2) & 3;
    bool hi = jj >= 2;
    uchar u1 = (uchar)(1u << (2 * jj)), u2 = (uchar)(2u << (2 * jj));
    if (a.n_col <= 1) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * 2;
        if (row0 >= (uint)a.n_out) return;
        float sg[2] = {0, 0}, su[2] = {0, 0};
        for (int b = ix; b < nb; b += 2) {
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + jj * 64 + l0);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            for (int r = 0; r < 2; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                sg[r] = ffn_q5k_acc_16l(sg[r], wbg, a.wg_off, row, nb, b, jj, l0, soff, hi, u1, u2, xl0, xl1, xh0, xh1, sx1, sx2);
                su[r] = ffn_q5k_acc_16l(su[r], wbu, a.wu_off, row, nb, b, jj, l0, soff, hi, u1, u2, xl0, xl1, xh0, xh1, sx1, sx2);
            }
        }
        for (int r = 0; r < 2; r++) {
            uint row = row0 + r;
            float vg = simd_sum(sg[r]), vu = simd_sum(su[r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = ffn_gua_apply(vg, vu, a.act);
        }
        return;
    }
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out) return;
    int ncol = min(a.n_col, MVFC_COLS);
    float sg[MVFC_COLS] = {0,0,0,0,0,0,0,0}, su[MVFC_COLS] = {0,0,0,0,0,0,0,0};
    for (int b = ix; b < nb; b += 2) {
        float dg, dmg, du, dmu;
        uint smg, smu;
        uchar4 qg0, qg1, hg0, hg1, qu0, qu1, hu0, hu1;
        ffn_q5k_load_16l(wbg, a.wg_off, row, nb, b, jj, l0, soff, hi, dg, dmg, smg, qg0, qg1, hg0, hg1);
        ffn_q5k_load_16l(wbu, a.wu_off, row, nb, b, jj, l0, soff, hi, du, dmu, smu, qu0, qu1, hu0, hu1);
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++) {
            if (c >= ncol) break;
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + (ulong)c * a.x_stride + b * 256 + jj * 64 + l0);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            sg[c] = ffn_q5k_dot_16l(sg[c], dg, dmg, smg, qg0, qg1, hg0, hg1, u1, u2, xl0, xl1, xh0, xh1, sx1, sx2);
            su[c] = ffn_q5k_dot_16l(su[c], du, dmu, smu, qu0, qu1, hu0, hu1, u1, u2, xl0, xl1, xh0, xh1, sx1, sx2);
        }
    }
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) {
        if (c >= ncol) break;
        float vg = simd_sum(sg[c]), vu = simd_sum(su[c]);
        if (tiisg == 0) y[(ulong)c * a.y_stride + row] = ffn_gua_apply(vg, vu, a.act);
    }
}

kernel void k_ffn_gua_q6_K(FFN_GUA_PARAMS) {
#pragma clang fp contract(off) reassociate(off)
    int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15;
    int ip = tid >> 3, il = tid & 7, l0 = il * 4, is = ip * 8 + (l0 >> 4);
    if (a.n_col <= 1) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * 2;
        if (row0 >= (uint)a.n_out) return;
        float sg[2] = {0, 0}, su[2] = {0, 0};
        for (int b = ix; b < nb; b += 2) {
            device const packed_float4 *xp = (device const packed_float4 *)(x + b * 256 + ip * 128 + l0);
            float4 x0 = xp[0], x1 = xp[8], x2 = xp[16], x3 = xp[24];
            for (int r = 0; r < 2; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                sg[r] = ffn_q6k_acc_16l(sg[r], wbg, a.wg_off, row, nb, b, ip, l0, is, x0, x1, x2, x3);
                su[r] = ffn_q6k_acc_16l(su[r], wbu, a.wu_off, row, nb, b, ip, l0, is, x0, x1, x2, x3);
            }
        }
        for (int r = 0; r < 2; r++) {
            uint row = row0 + r;
            float vg = simd_sum(sg[r]), vu = simd_sum(su[r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = ffn_gua_apply(vg, vu, a.act);
        }
        return;
    }
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out) return;
    int ncol = min(a.n_col, MVFC_COLS);
    float sg[MVFC_COLS] = {0,0,0,0,0,0,0,0}, su[MVFC_COLS] = {0,0,0,0,0,0,0,0};
    for (int b = ix; b < nb; b += 2) {
        float dg, du;
        char4 svg, svu;
        uchar4 log, hig, hg, lou, hiu, hu;
        ffn_q6k_load_16l(wbg, a.wg_off, row, nb, b, ip, l0, is, dg, svg, log, hig, hg);
        ffn_q6k_load_16l(wbu, a.wu_off, row, nb, b, ip, l0, is, du, svu, lou, hiu, hu);
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++) {
            if (c >= ncol) break;
            device const packed_float4 *xp = (device const packed_float4 *)(x + (ulong)c * a.x_stride + b * 256 + ip * 128 + l0);
            float4 x0 = xp[0], x1 = xp[8], x2 = xp[16], x3 = xp[24];
            sg[c] = ffn_q6k_dot_16l(sg[c], dg, svg, log, hig, hg, x0, x1, x2, x3);
            su[c] = ffn_q6k_dot_16l(su[c], du, svu, lou, hiu, hu, x0, x1, x2, x3);
        }
    }
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) {
        if (c >= ncol) break;
        float vg = simd_sum(sg[c]), vu = simd_sum(su[c]);
        if (tiisg == 0) y[(ulong)c * a.y_stride + row] = ffn_gua_apply(vg, vu, a.act);
    }
}

kernel void k_ffn_gua_q5k_q6k(FFN_GUA_PARAMS) {
#pragma clang fp contract(off) reassociate(off)
    int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15;
    int jj = tid >> 2, ir = tid & 3, l0_5 = ir * 8, soff = (jj * 2) & 3;
    bool hi = jj >= 2;
    uchar u1 = (uchar)(1u << (2 * jj)), u2 = (uchar)(2u << (2 * jj));
    int ip = tid >> 3, il = tid & 7, l0_6 = il * 4, is = ip * 8 + (l0_6 >> 4);
    if (a.n_col <= 1) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * 2;
        if (row0 >= (uint)a.n_out) return;
        float sg[2] = {0, 0}, su[2] = {0, 0};
        for (int b = ix; b < nb; b += 2) {
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + jj * 64 + l0_5);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            for (int r = 0; r < 2; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                sg[r] = ffn_q5k_acc_16l(sg[r], wbg, a.wg_off, row, nb, b, jj, l0_5, soff, hi, u1, u2, xl0, xl1, xh0, xh1, sx1, sx2);
            }
            device const packed_float4 *xp6 = (device const packed_float4 *)(x + b * 256 + ip * 128 + l0_6);
            float4 x0 = xp6[0], x1 = xp6[8], x2 = xp6[16], x3 = xp6[24];
            for (int r = 0; r < 2; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                su[r] = ffn_q6k_acc_16l(su[r], wbu, a.wu_off, row, nb, b, ip, l0_6, is, x0, x1, x2, x3);
            }
        }
        for (int r = 0; r < 2; r++) {
            uint row = row0 + r;
            float vg = simd_sum(sg[r]), vu = simd_sum(su[r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = ffn_gua_apply(vg, vu, a.act);
        }
        return;
    }
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out) return;
    int ncol = min(a.n_col, MVFC_COLS);
    float sg[MVFC_COLS] = {0,0,0,0,0,0,0,0}, su[MVFC_COLS] = {0,0,0,0,0,0,0,0};
    for (int b = ix; b < nb; b += 2) {
        float dg, dmg, du;
        uint smg;
        uchar4 qg0, qg1, hg0, hg1;
        char4 svu;
        uchar4 lou, hiu, hu;
        ffn_q5k_load_16l(wbg, a.wg_off, row, nb, b, jj, l0_5, soff, hi, dg, dmg, smg, qg0, qg1, hg0, hg1);
        ffn_q6k_load_16l(wbu, a.wu_off, row, nb, b, ip, l0_6, is, du, svu, lou, hiu, hu);
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++) {
            if (c >= ncol) break;
            device const float *xc = x + (ulong)c * a.x_stride;
            device const packed_float4 *xl4 = (device const packed_float4 *)(xc + b * 256 + jj * 64 + l0_5);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            sg[c] = ffn_q5k_dot_16l(sg[c], dg, dmg, smg, qg0, qg1, hg0, hg1, u1, u2, xl0, xl1, xh0, xh1, sx1, sx2);
            device const packed_float4 *xp6 = (device const packed_float4 *)(xc + b * 256 + ip * 128 + l0_6);
            float4 x0 = xp6[0], x1 = xp6[8], x2 = xp6[16], x3 = xp6[24];
            su[c] = ffn_q6k_dot_16l(su[c], du, svu, lou, hiu, hu, x0, x1, x2, x3);
        }
    }
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) {
        if (c >= ncol) break;
        float vg = simd_sum(sg[c]), vu = simd_sum(su[c]);
        if (tiisg == 0) y[(ulong)c * a.y_stride + row] = ffn_gua_apply(vg, vu, a.act);
    }
}

kernel void k_ffn_gua_q6k_q5k(FFN_GUA_PARAMS) {
#pragma clang fp contract(off) reassociate(off)
    int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15;
    int jj = tid >> 2, ir = tid & 3, l0_5 = ir * 8, soff = (jj * 2) & 3;
    bool hi = jj >= 2;
    uchar u1 = (uchar)(1u << (2 * jj)), u2 = (uchar)(2u << (2 * jj));
    int ip = tid >> 3, il = tid & 7, l0_6 = il * 4, is = ip * 8 + (l0_6 >> 4);
    if (a.n_col <= 1) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * 2;
        if (row0 >= (uint)a.n_out) return;
        float sg[2] = {0, 0}, su[2] = {0, 0};
        for (int b = ix; b < nb; b += 2) {
            device const packed_float4 *xp6 = (device const packed_float4 *)(x + b * 256 + ip * 128 + l0_6);
            float4 x0 = xp6[0], x1 = xp6[8], x2 = xp6[16], x3 = xp6[24];
            for (int r = 0; r < 2; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                sg[r] = ffn_q6k_acc_16l(sg[r], wbg, a.wg_off, row, nb, b, ip, l0_6, is, x0, x1, x2, x3);
            }
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + jj * 64 + l0_5);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            for (int r = 0; r < 2; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                su[r] = ffn_q5k_acc_16l(su[r], wbu, a.wu_off, row, nb, b, jj, l0_5, soff, hi, u1, u2, xl0, xl1, xh0, xh1, sx1, sx2);
            }
        }
        for (int r = 0; r < 2; r++) {
            uint row = row0 + r;
            float vg = simd_sum(sg[r]), vu = simd_sum(su[r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = ffn_gua_apply(vg, vu, a.act);
        }
        return;
    }
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out) return;
    int ncol = min(a.n_col, MVFC_COLS);
    float sg[MVFC_COLS] = {0,0,0,0,0,0,0,0}, su[MVFC_COLS] = {0,0,0,0,0,0,0,0};
    for (int b = ix; b < nb; b += 2) {
        float dg, du, dmu;
        char4 svg;
        uchar4 log, hig, hg;
        uint smu;
        uchar4 qu0, qu1, hu0, hu1;
        ffn_q6k_load_16l(wbg, a.wg_off, row, nb, b, ip, l0_6, is, dg, svg, log, hig, hg);
        ffn_q5k_load_16l(wbu, a.wu_off, row, nb, b, jj, l0_5, soff, hi, du, dmu, smu, qu0, qu1, hu0, hu1);
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++) {
            if (c >= ncol) break;
            device const float *xc = x + (ulong)c * a.x_stride;
            device const packed_float4 *xp6 = (device const packed_float4 *)(xc + b * 256 + ip * 128 + l0_6);
            float4 x0 = xp6[0], x1 = xp6[8], x2 = xp6[16], x3 = xp6[24];
            sg[c] = ffn_q6k_dot_16l(sg[c], dg, svg, log, hig, hg, x0, x1, x2, x3);
            device const packed_float4 *xl4 = (device const packed_float4 *)(xc + b * 256 + jj * 64 + l0_5);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            su[c] = ffn_q5k_dot_16l(su[c], du, dmu, smu, qu0, qu1, hu0, hu1, u1, u2, xl0, xl1, xh0, xh1, sx1, sx2);
        }
    }
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) {
        if (c >= ncol) break;
        float vg = simd_sum(sg[c]), vu = simd_sum(su[c]);
        if (tiisg == 0) y[(ulong)c * a.y_stride + row] = ffn_gua_apply(vg, vu, a.act);
    }
}

static inline float ffn_q4k_acc_16l(float acc, device const uchar *wb, ulong w_off,
                                    uint row, int nb, int b, int jj, int l0, int soff, bool hi,
                                    float4 xl0, float4 xl1, float4 xh0, float4 xh1,
                                    float sx1, float sx2) {
#pragma clang fp contract(off) reassociate(off)
    device const uchar *blk = wb + w_off + ((ulong)row * nb + b) * 144;
    float d = (float)*(device const half *)blk;
    float dmin = (float)*(device const half *)(blk + 2);
    device const uchar *qsc = blk + 4;
    ushort B = *(device const ushort *)(qsc + soff);
    ushort C = *(device const ushort *)(qsc + soff + 4);
    ushort A = *(device const ushort *)(qsc + soff + 8);
    ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
    ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
    uchar s1 = sc & 0xFF, s2 = sc >> 8, m1 = mn & 0xFF, m2 = mn >> 8;
    device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + jj * 32 + l0);
    uchar4 q0 = q4[0], q1 = q4[1];
    float4 t1 = fma(float4(q0 & 0xF), xl0, float4(q1 & 0xF) * xl1);
    float4 t2 = fma(float4(q0 >> 4),  xh0, float4(q1 >> 4)  * xh1);
    return q4k_tail_acc(acc, d, s1, f4_sum4(t1),
                        dmin, m1, sx1, s2, f4_sum4(t2), m2, sx2);
}

static inline void ffn_q4k_load_16l(device const uchar *wb, ulong w_off, uint row, int nb, int b,
                                    int jj, int l0, int soff, bool hi,
                                    thread float &d, thread float &dmin, thread uint &scmn,
                                    thread uchar4 &q0, thread uchar4 &q1) {
    device const uchar *blk = wb + w_off + ((ulong)row * nb + b) * 144;
    d = (float)*(device const half *)blk;
    dmin = (float)*(device const half *)(blk + 2);
    device const uchar *qsc = blk + 4;
    ushort B = *(device const ushort *)(qsc + soff);
    ushort C = *(device const ushort *)(qsc + soff + 4);
    ushort A = *(device const ushort *)(qsc + soff + 8);
    ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
    ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
    scmn = (uint)sc | ((uint)mn << 16);
    device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + jj * 32 + l0);
    q0 = q4[0]; q1 = q4[1];
}

static inline float ffn_q4k_dot_16l(float acc, float d, float dmin, uint sm,
                                    uchar4 q0, uchar4 q1,
                                    float4 xl0, float4 xl1, float4 xh0, float4 xh1,
                                    float sx1, float sx2) {
#pragma clang fp contract(off) reassociate(off)
    float4 t1 = fma(float4(q0 & 0xF), xl0, float4(q1 & 0xF) * xl1);
    float4 t2 = fma(float4(q0 >> 4),  xh0, float4(q1 >> 4)  * xh1);
    return q4k_tail_acc(acc, d, (uchar)(sm & 0xFFu), f4_sum4(t1),
                        dmin, (uchar)((sm >> 16) & 0xFFu), sx1,
                        (uchar)((sm >> 8) & 0xFFu), f4_sum4(t2),
                        (uchar)(sm >> 24), sx2);
}

kernel void k_ffn_gua_q4_K(FFN_GUA_PARAMS) {
#pragma clang fp contract(off) reassociate(off)
    int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15;
    int jj = tid >> 2, ir = tid & 3, l0 = ir * 8, soff = (jj * 2) & 3;
    bool hi = jj >= 2;
    if (a.n_col <= 1) {
        uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG4_NR;
        if (row0 >= (uint)a.n_out) return;
        float sg[MVG4_NR] = {0, 0}, su[MVG4_NR] = {0, 0};
        for (int b = ix; b < nb; b += 2) {
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + b * 256 + jj * 64 + l0);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            for (int r = 0; r < MVG4_NR; r++) {
                uint row = row0 + r;
                if (row >= (uint)a.n_out) break;
                sg[r] = ffn_q4k_acc_16l(sg[r], wbg, a.wg_off, row, nb, b, jj, l0, soff, hi, xl0, xl1, xh0, xh1, sx1, sx2);
                su[r] = ffn_q4k_acc_16l(su[r], wbu, a.wu_off, row, nb, b, jj, l0, soff, hi, xl0, xl1, xh0, xh1, sx1, sx2);
            }
        }
        for (int r = 0; r < MVG4_NR; r++) {
            uint row = row0 + r;
            float vg = simd_sum(sg[r]), vu = simd_sum(su[r]);
            if (tiisg == 0 && row < (uint)a.n_out) y[row] = ffn_gua_apply(vg, vu, a.act);
        }
        return;
    }
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out) return;
    int ncol = min(a.n_col, MVFC_COLS);
    float sg[MVFC_COLS] = {0,0,0,0,0,0,0,0}, su[MVFC_COLS] = {0,0,0,0,0,0,0,0};
    for (int b = ix; b < nb; b += 2) {
        float dg, dmg, du, dmu;
        uint smg, smu;
        uchar4 qg0, qg1, qu0, qu1;
        ffn_q4k_load_16l(wbg, a.wg_off, row, nb, b, jj, l0, soff, hi, dg, dmg, smg, qg0, qg1);
        ffn_q4k_load_16l(wbu, a.wu_off, row, nb, b, jj, l0, soff, hi, du, dmu, smu, qu0, qu1);
        #pragma unroll
        for (int c = 0; c < MVFC_COLS; c++) {
            if (c >= ncol) break;
            device const packed_float4 *xl4 = (device const packed_float4 *)(x + (ulong)c * a.x_stride + b * 256 + jj * 64 + l0);
            float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
            float sx1 = f4_sum4(xl0 + xl1), sx2 = f4_sum4(xh0 + xh1);
            sg[c] = ffn_q4k_dot_16l(sg[c], dg, dmg, smg, qg0, qg1, xl0, xl1, xh0, xh1, sx1, sx2);
            su[c] = ffn_q4k_dot_16l(su[c], du, dmu, smu, qu0, qu1, xl0, xl1, xh0, xh1, sx1, sx2);
        }
    }
    #pragma unroll
    for (int c = 0; c < MVFC_COLS; c++) {
        if (c >= ncol) break;
        float vg = simd_sum(sg[c]), vu = simd_sum(su[c]);
        if (tiisg == 0) y[(ulong)c * a.y_stride + row] = ffn_gua_apply(vg, vu, a.act);
    }
}

kernel void k_add(device float       *x [[buffer(0)]],
                  device const float *d [[buffer(1)]],
                  constant int       &n [[buffer(2)]],
                  constant int       &xs [[buffer(3)]],
                  constant int       &ds [[buffer(4)]],
                  uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x < n)
        x[(ulong)gid.y * xs + gid.x] += d[(ulong)gid.y * ds + gid.x];
}

kernel void k_scale(device float       *x [[buffer(0)]],
                    constant float     &s [[buffer(1)]],
                    constant int       &n [[buffer(2)]],
                    constant int       &xs [[buffer(3)]],
                    uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x < n) x[(ulong)gid.y * xs + gid.x] *= s;
}

// -------------------------------------------------------------- sparse MoE
// Plain router + fused-3D expert layout. This is the Metal twin of the first
// CUDA MoE slice: softmax -> top-k -> renormalize on device, then one indirect
// expert matvec launch per projection. renorm 0 (expert_weights_norm false,
// deepseek2) keeps the top-k's softmax probabilities as they are, as the CPU's
// router and CUDA's k_moe_route do.

// The router's arithmetic (model.c moe_route), one token a thread: the probabilities (softmax over every expert,
// or a sigmoid per expert through act_sigmoid, act.h's sigmoid_f), the selection scores (the probabilities plus the
// selection-only bias where the layer has one, exp_probs_b), top-k over the scores (a tie to the lowest index; a
// chosen expert leaves at -FLT_MAX), each chosen expert's weight its UNBIASED probability, then the renormalisation
// (when renorm, clamped as the reference) and the weight scale (wscale 0 or 1: none). gating 0 softmax, 1 sigmoid.
struct moe_route_opts { int renorm, gating, has_selb; float wscale; };
// the most experts a router takes (metal.m METAL_MOE_ROUTE_MAX, the admission's limit): Nemotron 3.5 Bolt's 496
// and Super VL's 512
#define MOE_ROUTE_MAX 512
static inline void moe_route_probs(thread float *p, device const float *src, int ne, int gating) {
    for (int e = 0; e < ne; e++) p[e] = src[e];
    if (gating == 1) {
        for (int e = 0; e < ne; e++) p[e] = act_sigmoid(p[e]);
        return;
    }
    float mx = p[0];
    for (int e = 1; e < ne; e++)
        if (p[e] > mx) mx = p[e];
    float sum = 0.0f;
    for (int e = 0; e < ne; e++) {
        float q = exp(p[e] - mx);
        p[e] = q;
        sum += q;
    }
    for (int e = 0; e < ne; e++) p[e] /= sum;
}
static inline void moe_route_finish(device float *tw, int used, float denom, constant moe_route_opts &o) {
    if (o.renorm) {
        if (denom < 6.103515625e-5f) denom = 6.103515625e-5f;
        for (int s = 0; s < used; s++) tw[s] /= denom;
    }
    if (o.wscale != 0.0f && o.wscale != 1.0f)
        for (int s = 0; s < used; s++) tw[s] *= o.wscale;
}

kernel void k_moe_route(device const float *logits [[buffer(0)]],
                        device int         *sel    [[buffer(1)]],
                        device float       *selw   [[buffer(2)]],
                        constant int       &ne     [[buffer(3)]],
                        constant int       &used   [[buffer(4)]],
                        constant int       &tokens [[buffer(5)]],
                        constant int       &ls     [[buffer(6)]],
                        constant moe_route_opts &o [[buffer(7)]],
                        device const float *selb   [[buffer(8)]],
                        uint t [[thread_position_in_grid]]) {
    if ((int)t >= tokens) return;
    float p[MOE_ROUTE_MAX], sc[MOE_ROUTE_MAX];
    moe_route_probs(p, logits + (ulong)t * ls, ne, o.gating);
    for (int e = 0; e < ne; e++) sc[e] = o.has_selb ? p[e] + selb[e] : p[e];
    device int *ts = sel + (ulong)t * used;
    device float *tw = selw + (ulong)t * used;
    float denom = 0.0f;
    for (int s = 0; s < used; s++) {
        int best = 0;
        float bs = -FLT_MAX;
        for (int e = 0; e < ne; e++)
            if (sc[e] > bs) { bs = sc[e]; best = e; }
        ts[s] = best;
        tw[s] = p[best];
        denom += p[best];
        sc[best] = -FLT_MAX;
    }
    moe_route_finish(tw, used, denom, o);
}

// Simdgroup-parallel MoE router: 1 simdgroup (32 lanes) per token, holding up to
// 512 experts as 16 register floats per lane (zero 4 KB stack spill, coalesced
// 32-lane global reads, exact lowest-index tie-breaking).
kernel void k_moe_route_sg(device const float *logits [[buffer(0)]],
                           device int         *sel    [[buffer(1)]],
                           device float       *selw   [[buffer(2)]],
                           constant int       &ne     [[buffer(3)]],
                           constant int       &used   [[buffer(4)]],
                           constant int       &tokens [[buffer(5)]],
                           constant int       &ls     [[buffer(6)]],
                           constant moe_route_opts &o [[buffer(7)]],
                           device const float *selb   [[buffer(8)]],
                           uint t    [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if ((int)t >= tokens) return;
    device const float *src = logits + (ulong)t * (ulong)ls;
    float p[16], sc[16];
    if (o.gating == 1) {
        for (int k = 0; k < 16; k++) {
            int e = k * 32 + (int)lane;
            p[k] = e < ne ? act_sigmoid(src[e]) : 0.0f;
        }
    } else {
        float lmx = -FLT_MAX;
        for (int k = 0; k < 16; k++) {
            int e = k * 32 + (int)lane;
            float v = e < ne ? src[e] : -FLT_MAX;
            p[k] = v;
            lmx = max(lmx, v);
        }
        float mx = simd_max(lmx);
        float lsum = 0.0f;
        for (int k = 0; k < 16; k++) {
            int e = k * 32 + (int)lane;
            float q = e < ne ? exp(p[k] - mx) : 0.0f;
            p[k] = q;
            lsum += q;
        }
        float sum = simd_sum(lsum);
        for (int k = 0; k < 16; k++) p[k] /= sum;
    }
    for (int k = 0; k < 16; k++) {
        int e = k * 32 + (int)lane;
        sc[k] = e < ne ? (o.has_selb ? p[k] + selb[e] : p[k]) : -FLT_MAX;
    }
    device int   *ts = sel  + (ulong)t * (ulong)used;
    device float *tw = selw + (ulong)t * (ulong)used;
    float denom = 0.0f;
    for (int s = 0; s < used; s++) {
        float bval = -FLT_MAX;
        int   bidx = ne;
        for (int k = 0; k < 16; k++) {
            int e = k * 32 + (int)lane;
            if (e < ne && (sc[k] > bval || (sc[k] == bval && e < bidx))) {
                bval = sc[k];
                bidx = e;
            }
        }
        for (ushort mask = 16; mask > 0; mask >>= 1) {
            float oval = simd_shuffle_xor(bval, mask);
            int   oidx = simd_shuffle_xor(bidx, mask);
            if (oval > bval || (oval == bval && oidx < bidx)) {
                bval = oval;
                bidx = oidx;
            }
        }
        ushort win_lane = (ushort)(bidx & 31);
        int    win_k    = bidx >> 5;
        float  win_p    = 0.0f;
        if ((ushort)lane == win_lane && bidx < ne) {
            win_p = p[win_k];
            sc[win_k] = -FLT_MAX;
        }
        win_p = simd_broadcast(win_p, win_lane);
        denom += win_p;
        if (lane == 0) {
            ts[s] = bidx < ne ? bidx : 0;
            tw[s] = win_p;
        }
    }
    if (lane == 0) moe_route_finish(tw, used, denom, o);
}

// RUNNER_MOE_REPLAY on the device (R3.25.1; CUDA's k_moe_route_replay):
// k_moe_route's arithmetic, but at a (position, layer) the table holds, slot s
// takes the recorded expert, as model.c's routers do: the weight is this run's
// own probability for it, the remaining experts compete for the later slots,
// and the renormalisation is the same. tab is [npos][nlayer][used], -1 in
// slot 0 where the trace has no record; column t is position pos0 + t.
// cnt[0..2] count the forced slots, the slots whose own choice differed, and
// the (position, layer) pairs the table did not hold (model.c's counters).
kernel void k_moe_route_replay(device const float *logits [[buffer(0)]],
                               device int         *sel    [[buffer(1)]],
                               device float       *selw   [[buffer(2)]],
                               constant int       &ne     [[buffer(3)]],
                               constant int       &used   [[buffer(4)]],
                               constant int       &tokens [[buffer(5)]],
                               constant int       &ls     [[buffer(6)]],
                               device const int   *tab    [[buffer(7)]],
                               device atomic_uint *cnt    [[buffer(8)]],
                               constant int       &npos   [[buffer(9)]],
                               constant int       &nlayer [[buffer(10)]],
                               constant int       &pos0   [[buffer(11)]],
                               constant int       &layer  [[buffer(12)]],
                               constant moe_route_opts &o [[buffer(13)]],
                               device const float *selb   [[buffer(14)]],
                               uint t [[thread_position_in_grid]]) {
    if ((int)t >= tokens) return;
    float p[MOE_ROUTE_MAX], sc[MOE_ROUTE_MAX];
    moe_route_probs(p, logits + (ulong)t * ls, ne, o.gating);
    for (int e = 0; e < ne; e++) sc[e] = o.has_selb ? p[e] + selb[e] : p[e];

    int pos = pos0 + (int)t;
    device const int *forced = pos >= 0 && pos < npos && layer < nlayer
        ? tab + ((ulong)pos * nlayer + layer) * used : nullptr;
    if (forced && forced[0] < 0) forced = nullptr;
    if (!forced) atomic_fetch_add_explicit(&cnt[2], 1u, memory_order_relaxed);
    device int *ts = sel + (ulong)t * used;
    device float *tw = selw + (ulong)t * used;
    float denom = 0.0f;
    for (int s = 0; s < used; s++) {
        int best = 0;
        float bs = -FLT_MAX;
        for (int e = 0; e < ne; e++)
            if (sc[e] > bs) { bs = sc[e]; best = e; }
        if (forced) {
            atomic_fetch_add_explicit(&cnt[0], 1u, memory_order_relaxed);
            if (forced[s] != best) atomic_fetch_add_explicit(&cnt[1], 1u, memory_order_relaxed);
            if (forced[s] < ne) best = forced[s];
        }
        ts[s] = best;
        tw[s] = p[best];
        denom += p[best];
        sc[best] = -FLT_MAX;
    }
    moe_route_finish(tw, used, denom, o);
}

kernel void k_trace_copy_f32(device const float *src [[buffer(0)]],
                             device float       *dst [[buffer(1)]],
                             constant int       &n   [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    if ((int)i < n) dst[i] = src[i];
}

struct moe_args {
    int   n_in;
    int   n_out;
    ulong w_off;
    ulong estride;
    int   xs;
    int   ys;
    int   has_bias;
    int   bias_stride;
    int   slots_per_token;
    int   n_slots;   // total (token, selected-expert) slots; expert-major only
};

// One dot body per quant type, shared verbatim by BOTH dispatch shapes below
// Each expert quant type shares one dot body (slot-major k_moe_mv_*). One definition is
// what makes the two shapes bit-identical: the per-(row, slot) arithmetic and
// its accumulation order are the same instructions either way — only which
// threadgroup executes them changes.

static inline float moe_dot_f32(device const uchar *wbase, uint row, int n_in,
                                device const float *xp0, uint tiisg) {
    float s = 0;
    device const float *rw = (device const float *)wbase + (ulong)row * n_in;
    for (int i = tiisg; i < n_in; i += 32) s += rw[i] * xp0[i];
    return s;
}

static inline float moe_dot_f16(device const uchar *wbase, uint row, int n_in,
                                device const float *xp0, uint tiisg) {
    float s = 0;
    device const half *rw = (device const half *)wbase + (ulong)row * n_in;
    for (int i = tiisg; i < n_in; i += 32) s += (float)rw[i] * xp0[i];
    return s;
}

static inline float moe_dot_q8_0(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 32;
    device const uchar *rw = wbase + (ulong)row * nb * 34;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 34;
        float d = (float)*(device const half *)blk;
        device const char *q = (device const char *)(blk + 2);
        device const float *xp = xp0 + b * 32;
        float t = 0;
        for (int j = 0; j < 32; j++) t += (float)q[j] * xp[j];
        s += d * t;
    }
    return s;
}

static inline float moe_dot_q4_0(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 32;
    device const uchar *rw = wbase + (ulong)row * nb * 18;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 18;
        float d = (float)*(device const half *)blk;
        device const uchar *q = blk + 2;
        device const float *xp = xp0 + b * 32;
        float t = 0;
        for (int j = 0; j < 16; j++)
            t += ((int)(q[j] & 0xF) - 8) * xp[j] + ((int)(q[j] >> 4) - 8) * xp[j + 16];
        s += d * t;
    }
    return s;
}

// Q4_1 (flint's published type): 32 codes and two fp16 fields, d and the block's minimum m, 20 bytes; a value is
// d * q + m (quants.c dequant_row), so a block's dot is d * sum(q x) + m * sum(x)
static inline float moe_dot_q4_1(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 32;
    device const uchar *rw = wbase + (ulong)row * nb * 20;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 20;
        float d = (float)*(device const half *)blk, mn = (float)*(device const half *)(blk + 2);
        device const uchar *q = blk + 4;
        device const float *xp = xp0 + b * 32;
        float t = 0, sx = 0;
        for (int j = 0; j < 16; j++) {
            t += (float)(q[j] & 0xF) * xp[j] + (float)(q[j] >> 4) * xp[j + 16];
            sx += xp[j] + xp[j + 16];
        }
        s += d * t + mn * sx;
    }
    return s;
}

// Q5_0 and Q5_1 (Mellum's expert down banks: Q5_0 beside Q8_0 in the Q4_K_M file, Q5_1 in both Q5 files): a value
// is (q | h << 4) - 16 times d, or (q | h << 4) d + m with the block's minimum m (quants.c dq_q5_0 / dq_q5_1); each
// lane's block is the dense k_mv_q5_0 / k_mv_q5_1 body's arithmetic, op for op
static inline float moe_dot_q5_0(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 32;
    device const uchar *rw = wbase + (ulong)row * nb * 22;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 22;
        float d = (float)*(device const half *)blk;
        uint qh = (uint)blk[2] | ((uint)blk[3] << 8) |
                  ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
        device const uchar *q = blk + 6;
        device const float *xp = xp0 + b * 32;
        float t = 0;
        for (int j = 0; j < 16; j++) {
            int x0 = (int)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) - 16;
            int x1 = (int)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            t += x0 * xp[j] + x1 * xp[j + 16];
        }
        s += d * t;
    }
    return s;
}

static inline float moe_dot_q5_1(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 32;
    device const uchar *rw = wbase + (ulong)row * nb * 24;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 24;
        float d = (float)*(device const half *)blk;
        float mm = (float)*(device const half *)(blk + 2);
        uint qh = (uint)blk[4] | ((uint)blk[5] << 8) |
                  ((uint)blk[6] << 16) | ((uint)blk[7] << 24);
        device const uchar *q = blk + 8;
        device const float *xp = xp0 + b * 32;
        float t = 0, sx = 0;
        for (int j = 0; j < 16; j++) {
            t += (float)((q[j] & 0xF) | (((qh >> j) & 1u) << 4)) * xp[j] +
                 (float)((q[j] >> 4)  | (((qh >> (j + 16)) & 1u) << 4)) * xp[j + 16];
            sx += xp[j] + xp[j + 16];
        }
        s += d * t + mm * sx;
    }
    return s;
}

#define MOE_MV_HEAD \
    uint row = tgpig.x * (ntg.x / 32) + sgitg; \
    if (row >= (uint)a.n_out) return; \
    uint slot = tgpig.y; \
    int ex_mv = sel[slot]; \
    if (ex_mv < 0) return; \
    device const uchar *wbase = wb + a.w_off + (ulong)ex_mv * a.estride; \
    uint xrow = a.slots_per_token ? slot / a.slots_per_token : slot; \
    device const float *xp0 = x + (ulong)xrow * a.xs; \
    float s = 0;

#define MOE_MV_TAIL \
    s = simd_sum(s); \
    if (tiisg == 0) { \
        if (a.has_bias == 1) s += bias[(ulong)ex_mv * a.bias_stride + row]; \
        else if (a.has_bias == 2) s *= bias[ex_mv]; \
        y[(ulong)slot * a.ys + row] = s; \
    }

#define MOE_MV_PARAMS \
    device const uchar *wb  [[buffer(0)]], \
    device const float *x   [[buffer(1)]], \
    device float       *y   [[buffer(2)]], \
    constant moe_args  &a   [[buffer(3)]], \
    device const int   *sel [[buffer(4)]], \
    device const float *bias [[buffer(5)]], \
    uint  sgitg [[simdgroup_index_in_threadgroup]], \
    uint  tiisg [[thread_index_in_simdgroup]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint3 ntg   [[threads_per_threadgroup]]

kernel void k_moe_mv_f32(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_f32(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

kernel void k_moe_mv_f16(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_f16(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

kernel void k_moe_mv_q8_0(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q8_0(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

kernel void k_moe_mv_q4_0(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q4_0(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

kernel void k_moe_mv_q4_1(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q4_1(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

kernel void k_moe_mv_q5_0(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q5_0(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

kernel void k_moe_mv_q5_1(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q5_1(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

// q2_K uses the same quarter-superblock decomposition as k_mv_q2_K. Keeping
// that layout here matters for narrow expert FFNs: a 1536-wide Qwen3 expert
// has only six whole superblocks, but 24 independent quarters for the lanes.
static inline float moe_dot_q2_K(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 256;
    device const uchar *rw = wbase + (ulong)row * nb * 84;
    int nq = nb * 4;
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        device const uchar *blk = rw + (ulong)b * 84;
        device const uchar *sc = blk + (jj >> 1) * 8 + (jj & 1) * 4;
        device const uchar *q  = blk + 16 + (jj >> 1) * 32;
        float d    = (float)*(device const half *)(blk + 80);
        float dmin = (float)*(device const half *)(blk + 82);
        device const float *xp = xp0 + b * 256 + jj * 64;
        uchar sh0 = (uchar)((jj & 1) * 4), sh1 = (uchar)(sh0 + 2);
        uchar c0 = sc[0], c1 = sc[1], c2 = sc[2], c3 = sc[3];
        float d0 = d * (c0 & 0xF), m0 = dmin * (c0 >> 4);
        float d1 = d * (c1 & 0xF), m1 = dmin * (c1 >> 4);
        float d2 = d * (c2 & 0xF), m2 = dmin * (c2 >> 4);
        float d3 = d * (c3 & 0xF), m3 = dmin * (c3 >> 4);
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        float sx0 = 0, sx1 = 0, sx2 = 0, sx3 = 0;
        for (int l = 0; l < 16; l++) {
            uchar qa = q[l], qb = q[l + 16];
            float x0 = xp[l], x1 = xp[l + 16], x2 = xp[l + 32], x3 = xp[l + 48];
            t0 += (float)((qa >> sh0) & 3) * x0; sx0 += x0;
            t1 += (float)((qb >> sh0) & 3) * x1; sx1 += x1;
            t2 += (float)((qa >> sh1) & 3) * x2; sx2 += x2;
            t3 += (float)((qb >> sh1) & 3) * x3; sx3 += x3;
        }
        s += d0 * t0 - m0 * sx0 + d1 * t1 - m1 * sx1
           + d2 * t2 - m2 * sx2 + d3 * t3 - m3 * sx3;
    }
    return s;
}

kernel void k_moe_mv_q2_K(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q2_K(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

static inline float moe_dot_q3_K(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 256;
    device const uchar *rw = wbase + (ulong)row * nb * 110;
    int nq = nb * 4;
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        device const uchar *blk = rw + (ulong)b * 110;
        device const uchar *hm  = blk;
        device const uchar *q   = blk + 32 + (jj >> 1) * 32;
        float d_all = (float)*(device const half *)(blk + 108);
        char sc[16];
        q3k_scales(blk + 96, sc);
        device const float *xp = xp0 + b * 256 + jj * 64;
        int si = (jj >> 1) * 8 + (jj & 1) * 4;
        uchar sh0 = (uchar)((jj & 1) * 4), sh1 = (uchar)(sh0 + 2);
        uchar m0 = (uchar)(1u << ((jj >> 1) * 4 + (jj & 1) * 2));
        uchar m1 = (uchar)(m0 << 1);
        float d0 = d_all * (float)((int)sc[si + 0] - 32);
        float d1 = d_all * (float)((int)sc[si + 1] - 32);
        float d2 = d_all * (float)((int)sc[si + 2] - 32);
        float d3 = d_all * (float)((int)sc[si + 3] - 32);
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int l = 0; l < 16; l++) {
            uchar qa = q[l], qb = q[l + 16];
            uchar ha = hm[l], hb = hm[l + 16];
            t0 += (float)((int)((qa >> sh0) & 3) - ((ha & m0) ? 0 : 4)) * xp[l];
            t1 += (float)((int)((qb >> sh0) & 3) - ((hb & m0) ? 0 : 4)) * xp[l + 16];
            t2 += (float)((int)((qa >> sh1) & 3) - ((ha & m1) ? 0 : 4)) * xp[l + 32];
            t3 += (float)((int)((qb >> sh1) & 3) - ((hb & m1) ? 0 : 4)) * xp[l + 48];
        }
        s += d0 * t0 + d1 * t1 + d2 * t2 + d3 * t3;
    }
    return s;
}

kernel void k_moe_mv_q3_K(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q3_K(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

// The MoE kernels are twins of the dense k_mv_* family and carried the same
// occupancy defect: a whole 256-weight superblock per lane means nb =
// n_in/256 lanes work, which is 11 of 32 for a 2816-wide expert. Same fix,
// same units -- quarters for q4_K/q5_K, halves for q6_K -- chosen so no
// weight byte is read twice. The dense side measured 5.43 -> 9.22 tok/s from
// this plus vectorisation.
static inline float moe_dot_q4_K(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 256;
    device const uchar *rw = wbase + (ulong)row * nb * 144;
    int nq = nb * 4;
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        device const uchar *blk = rw + (ulong)b * 144;
        float d    = (float)*(device const half *)blk;
        float dmin = (float)*(device const half *)(blk + 2);
        device const uchar *sc = blk + 4;
        device const uchar *q  = blk + 16 + jj * 32;
        device const float *xp = xp0 + b * 256 + jj * 64;
        uchar s1, m1, s2, m2;
        get_scale_min_k4(jj * 2 + 0, sc, &s1, &m1);
        get_scale_min_k4(jj * 2 + 1, sc, &s2, &m2);
        float d1 = d * s1, mm1 = dmin * m1;
        float d2 = d * s2, mm2 = dmin * m2;
        float t1 = 0, t2 = 0, sx1 = 0, sx2 = 0;
        for (int l = 0; l < 32; l++) {
            t1 += (float)(q[l] & 0xF) * xp[l];      sx1 += xp[l];
            t2 += (float)(q[l] >> 4)  * xp[l + 32]; sx2 += xp[l + 32];
        }
        s += d1 * t1 - mm1 * sx1 + d2 * t2 - mm2 * sx2;
    }
    return s;
}

kernel void k_moe_mv_q4_K(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q4_K(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

static inline float moe_dot_q5_K(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 256;
    device const uchar *rw = wbase + (ulong)row * nb * 176;
    int nq = nb * 4;
    for (int u = tiisg; u < nq; u += 32) {
        int b = u >> 2, jj = u & 3;
        device const uchar *blk = rw + (ulong)b * 176;
        float d    = (float)*(device const half *)blk;
        float dmin = (float)*(device const half *)(blk + 2);
        device const uchar *sc = blk + 4;
        device const uchar *qh = blk + 16;   // shared by all four quarters
        device const uchar *q  = blk + 48 + jj * 32;
        device const float *xp = xp0 + b * 256 + jj * 64;
        uchar s1, m1, s2, m2;
        get_scale_min_k4(jj * 2 + 0, sc, &s1, &m1);
        get_scale_min_k4(jj * 2 + 1, sc, &s2, &m2);
        float d1 = d * s1, mm1 = dmin * m1;
        float d2 = d * s2, mm2 = dmin * m2;
        uchar u1 = (uchar)(1u << (2 * jj)), u2 = (uchar)(2u << (2 * jj));
        for (int l = 0; l < 32; l++) {
            s += (d1 * (float)((q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1) * xp[l];
            s += (d2 * (float)((q[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - mm2) * xp[l + 32];
        }
    }
    return s;
}

kernel void k_moe_mv_q5_K(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q5_K(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

static inline float moe_dot_q6_K(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 256;
    device const uchar *rw = wbase + (ulong)row * nb * 210;
    int nh = nb * 2;
    for (int u = tiisg; u < nh; u += 32) {
        int b = u >> 1, half_i = u & 1;
        device const uchar *blk = rw + (ulong)b * 210;
        device const uchar *ql = blk + half_i * 64;
        device const uchar *qh = blk + 128 + half_i * 32;
        device const char  *sc = (device const char *)(blk + 192) + half_i * 8;
        float d = (float)*(device const half *)(blk + 208);
        device const float *xp = xp0 + b * 256 + half_i * 128;
        float t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        // Vectorised exactly as the dense twin, which this shape is worth the
        // most on: four outputs per iteration assembled from ql and qh with
        // per-element shifts is more than the compiler folds. packed_uchar4
        // because a 210-byte superblock leaves ql/qh at odd alignments.
        for (int is = 0; is < 2; is++) {
            device const packed_uchar4 *l4  = (device const packed_uchar4 *)(ql + is * 16);
            device const packed_uchar4 *l4b = (device const packed_uchar4 *)(ql + 32 + is * 16);
            device const packed_uchar4 *h4  = (device const packed_uchar4 *)(qh + is * 16);
            device const packed_float4 *x0 = (device const packed_float4 *)(xp + is * 16);
            device const packed_float4 *x1 = (device const packed_float4 *)(xp + 32 + is * 16);
            device const packed_float4 *x2 = (device const packed_float4 *)(xp + 64 + is * 16);
            device const packed_float4 *x3 = (device const packed_float4 *)(xp + 96 + is * 16);
            float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int k = 0; k < 4; k++) {
                uchar4 lo = l4[k], hi = l4b[k], h = h4[k];
                a0 += (float4(lo & 0xF) + float4((h >> 0) & 3) * 16.0f - 32.0f) * x0[k];
                a1 += (float4(hi & 0xF) + float4((h >> 2) & 3) * 16.0f - 32.0f) * x1[k];
                a2 += (float4(lo >> 4)  + float4((h >> 4) & 3) * 16.0f - 32.0f) * x2[k];
                a3 += (float4(hi >> 4)  + float4((h >> 6) & 3) * 16.0f - 32.0f) * x3[k];
            }
            t[is * 4 + 0] = a0.x + a0.y + a0.z + a0.w;
            t[is * 4 + 1] = a1.x + a1.y + a1.z + a1.w;
            t[is * 4 + 2] = a2.x + a2.y + a2.z + a2.w;
            t[is * 4 + 3] = a3.x + a3.y + a3.z + a3.w;
        }
        s += d * (sc[0] * t[0] + sc[2] * t[1] + sc[4] * t[2] + sc[6] * t[3] +
                  sc[1] * t[4] + sc[3] * t[5] + sc[5] * t[6] + sc[7] * t[7]);
    }
    return s;
}

kernel void k_moe_mv_q6_K(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_q6_K(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

static inline float moe_dot_mxfp4(device const uchar *wbase, uint row, int n_in,
                                  device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 32;
    device const uchar *rw = wbase + (ulong)row * nb * 17;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 17;
        float d = ldexp(1.0f, (int)blk[0] - 127);
        device const uchar *q = blk + 1;
        device const float *xp = xp0 + b * 32;
        float t = 0;
        for (int j = 0; j < 16; j++) {
            t += kv_mxfp4[q[j] & 0xF] * xp[j];
            t += kv_mxfp4[q[j] >> 4]  * xp[j + 16];
        }
        s += d * t;
    }
    return s;
}

kernel void k_moe_mv_mxfp4(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_mxfp4(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

// IQ2_XXS (Nemotron 3.5 Bolt's routed and shared experts): 66-byte blocks of 256 (f16 d, 32 u16 grid indices and
// signs), decoded 8 at a time by iq2xxs_dec8, the dense k_mv_iq2_xxs's decoder; one 32-weight sub-block a lane
// iteration, the dense kernel's order
static inline float moe_dot_iq2_xxs(device const uchar *wbase, uint row, int n_in,
                                    device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 256;
    device const uchar *rw = wbase + (ulong)row * nb * 66;
    for (int u = (int)tiisg; u < nb * 8; u += 32) {
        int b = u >> 3, ib = u & 7;
        device const uchar *blk = rw + (ulong)b * 66;
        device const float *xp = xp0 + b * 256 + ib * 32;
        float t = 0;
        for (int l = 0; l < 4; l++) {
            float w[8];
            iq2xxs_dec8(blk, ib, l, w);
            for (int j = 0; j < 8; j++) t += w[j] * xp[8 * l + j];
        }
        s += t;
    }
    return s;
}

kernel void k_moe_mv_iq2_xxs(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_iq2_xxs(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

static inline float moe_dot_bf16(device const uchar *wbase, uint row, int n_in,
                                 device const float *xp0, uint tiisg) {
    float s = 0;
    device const ushort *rw = (device const ushort *)wbase + (ulong)row * n_in;
    for (int i = tiisg; i < n_in; i += 32) s += bf16_to_f32_m(rw[i]) * xp0[i];
    return s;
}
kernel void k_moe_mv_bf16(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_bf16(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

static inline float moe_dot_iq4_nl(device const uchar *wbase, uint row, int n_in,
                                   device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 32;
    device const uchar *rw = wbase + (ulong)row * nb * 18;
    for (int b = tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 18;
        float d = (float)*(device const half *)blk;
        device const uchar *q = blk + 2;
        device const float *xp = xp0 + b * 32;
        float t = 0;
        for (int j = 0; j < 16; j++)
            t += (float)kvalues_iq4nl[q[j] & 0xF] * xp[j]
               + (float)kvalues_iq4nl[q[j] >> 4]  * xp[j + 16];
        s += d * t;
    }
    return s;
}
kernel void k_moe_mv_iq4_nl(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_iq4_nl(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

static inline float moe_dot_iq4_xs(device const uchar *wbase, uint row, int n_in,
                                   device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 256;
    device const uchar *rw = wbase + (ulong)row * nb * 136;
    for (int u = (int)tiisg; u < nb * 8; u += 32) {
        int b = u >> 3, ib = u & 7;
        device const uchar *blk = rw + (ulong)b * 136;
        float d = (float)*(device const half *)blk;
        uint sh = (uint)blk[2] | ((uint)blk[3] << 8);
        int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        device const uchar *q  = blk + 8 + ib * 16;
        device const float *xp = xp0 + b * 256 + ib * 32;
        float t = 0;
        for (int j = 0; j < 16; j++)
            t += (float)kvalues_iq4nl[q[j] & 0xF] * xp[j]
               + (float)kvalues_iq4nl[q[j] >> 4]  * xp[j + 16];
        s += dl * t;
    }
    return s;
}
kernel void k_moe_mv_iq4_xs(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_iq4_xs(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

static inline float moe_dot_nvfp4(device const uchar *wbase, uint row, int n_in,
                                  device const float *xp0, uint tiisg) {
    float s = 0;
    int nb = n_in / 64;
    device const uchar *rw = wbase + (ulong)row * nb * 36;
    uint sub0 = tiisg >> 4, sub1 = sub0 + 2;
    uint qoff0 = 4 + (sub0 << 3) + (tiisg & 7), qoff1 = qoff0 + 16;
    uint shift = (tiisg & 8) >> 1;
    for (int b = 0; b < nb; b++) {
        device const uchar *blk = rw + (ulong)b * 36;
        float w0 = kue4m3_nvfp4[blk[sub0]] * kv_mxfp4[(blk[qoff0] >> shift) & 15u];
        float w1 = kue4m3_nvfp4[blk[sub1]] * kv_mxfp4[(blk[qoff1] >> shift) & 15u];
        uint xoff = (uint)(b * 64) + tiisg;
        s += w0 * xp0[xoff] + w1 * xp0[xoff + 32];
    }
    return s;
}
kernel void k_moe_mv_nvfp4(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    s += moe_dot_nvfp4(wbase, row, a.n_in, xp0, tiisg);
    MOE_MV_TAIL;
}

#define MOE_IQ_DOT(SUFFIX, BS, DEC) \
static inline float moe_dot_##SUFFIX(device const uchar *wbase, uint row, int n_in, \
                                     device const float *xp0, uint tiisg) { \
    float s = 0; \
    int nb = n_in / 256; \
    device const uchar *rw = wbase + (ulong)row * nb * BS; \
    for (int u = (int)tiisg; u < nb * 8; u += 32) { \
        int b = u >> 3, ib = u & 7; \
        device const uchar *blk = rw + (ulong)b * BS; \
        device const float *xp = xp0 + b * 256 + ib * 32; \
        float t = 0; \
        for (int l = 0; l < 4; l++) { \
            float w[8]; \
            DEC(blk, ib, l, w); \
            for (int j = 0; j < 8; j++) t += w[j] * xp[8 * l + j]; \
        } \
        s += t; \
    } \
    return s; \
} \
kernel void k_moe_mv_##SUFFIX(MOE_MV_PARAMS) { \
    MOE_MV_HEAD; \
    s += moe_dot_##SUFFIX(wbase, row, a.n_in, xp0, tiisg); \
    MOE_MV_TAIL; \
}
MOE_IQ_DOT(iq2_xs,  74,  iq2xs_dec8)
MOE_IQ_DOT(iq2_s,   82,  iq2s_dec8)
MOE_IQ_DOT(iq3_xxs, 98,  iq3xxs_dec8)
MOE_IQ_DOT(iq3_s,   110, iq3s_dec8)

// ---------------------------------------- grouped simdgroup-MMA MoE prefill
//
// The third grouping shape, and the one that mirrors what dense prefill
// already does: group the batch's slots by expert (k_moe_group), then run
// each expert's token group through the SAME simdgroup-MMA tile structure as
// k_mm_* — the x tile stage gathers columns through the group's slot map, and
// the store scatters them back, so no physical repack of x ever happens.
// Like dense k_mm this stages operands in half and reassociates the k-sum,
// so it is NOT byte-identical to the matvec path: it answers to the
// tolerance gates (test-moe-tol, test-gpu-identity), exactly as
// RUNNER_METAL_MM did before its promotion.
//
// Column order within an expert's group comes from atomic appends and is not
// deterministic — and does not need to be: every output column of a
// simdgroup MMA is an independent dot in fixed k-order, so a slot's value is
// the same wherever it lands in the tile, and zero-padded columns touch
// nothing. Outputs are therefore bit-stable across runs even though the
// grouping is not.

kernel void k_moe_group(device const int *sel    [[buffer(0)]],
                        device int       *colmap [[buffer(1)]],
                        device int       *eoff   [[buffer(2)]],
                        constant int     &ne     [[buffer(3)]],
                        constant int     &nslots [[buffer(4)]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint nth [[threads_per_threadgroup]]) {
    threadgroup atomic_int hist[MOE_ROUTE_MAX + 1];   // n_expert is admitted at <= MOE_ROUTE_MAX
    for (int e = (int)tid; e <= ne; e += (int)nth)
        atomic_store_explicit(&hist[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = (int)tid; i < nslots; i += (int)nth) {
        int ex = sel[i];
        if (ex >= 0 && ex < ne)
            atomic_fetch_add_explicit(&hist[ex], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {   // exclusive scan + compact active expert IDs into eoff + (ne + 1)
        device int *active_ex = eoff + (ne + 1);
        int run = 0, n_act = 0;
        for (int e = 0; e < ne; e++) {
            int c = atomic_load_explicit(&hist[e], memory_order_relaxed);
            eoff[e] = run;
            if (c > 0) active_ex[1 + n_act++] = e;
            atomic_store_explicit(&hist[e], run, memory_order_relaxed);
            run += c;
        }
        eoff[ne] = run;
        active_ex[0] = n_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = (int)tid; i < nslots; i += (int)nth) {
        int ex = sel[i];
        if (ex >= 0 && ex < ne) {
            int pos = atomic_fetch_add_explicit(&hist[ex], 1,
                                                memory_order_relaxed);
            colmap[pos] = i;
        }
    }
}

struct moe_mm_args {
    int   n_in, n_out;
    ulong w_off, estride;
    int   x_stride, y_stride, has_bias, bias_stride, slots_per_token;
};

#define MOE_MM_PARAMS \
    device const uchar *wb     [[buffer(0)]], \
    device const float *x      [[buffer(1)]], \
    device float       *y      [[buffer(2)]], \
    constant moe_mm_args &a    [[buffer(3)]], \
    device const float *bias   [[buffer(4)]], \
    device const int   *colmap [[buffer(5)]], \
    device const int   *eoff   [[buffer(6)]], \
    device const float *xsc    [[buffer(7)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint3 tpitg [[thread_position_in_threadgroup]], \
    uint  sgitg [[simdgroup_index_in_threadgroup]]

// xsc (buffer 7): per-x-row max|x| from k_colabsmax, read only by the
// half-staged twins below (the float-staged kernels take the buffer and
// ignore it, so one parameter list serves both).
//
// MM_BODY with three substitutions: the weight base carries the expert's
// stride, the x stage gathers its columns through the group map, and the
// store scatters through the same map — plus one deliberate departure from
// the dense kernel: operands stage in FLOAT, not half. The half staging is
// an NVIDIA-shaped economy (their half tensor cores run 2x float); on
// Apple's simdgroup units float matmul runs within ~10% of half (measured
// across M1-M4 in the community metal-benchmarks), so on this backend the
// operand-rounding term of the tolerance budget can simply be bought back.
// What remains vs the matvec path is k-tile reduction order alone — the
// class the identity gates are calibrated for. The half-staged twins are
// kept selectable (RUNNER_METAL_MOE_MM=half) so the trade stays measurable.
#define MOE_MM_BODY(...) \
    const int ex   = (int)tgpig.z; \
    const int cbeg = eoff[ex]; \
    const int count = eoff[ex + 1] - cbeg; \
    const int col0 = (int)tgpig.y * MM_TN; \
    if (col0 >= count) return; \
    const ulong w_off_ex = a.w_off + (ulong)ex * a.estride; \
    threadgroup float tg_w[MM_TM * MM_TK]; \
    threadgroup float tg_x[MM_TN * MM_TK]; \
    threadgroup float tg_c[MM_TN * MM_TM]; \
    const int row0 = (int)tgpig.x * MM_TM; \
    const int tid  = (int)tpitg.x; \
    simdgroup_float8x8 acc[MM_RPS][MM_CG]; \
    for (int rg = 0; rg < MM_RPS; rg++) \
        for (int cg = 0; cg < MM_CG; cg++) acc[rg][cg] = simdgroup_float8x8(0.0f); \
    for (int k0 = 0; k0 < a.n_in; k0 += MM_TK) { \
        for (int p = 0; p < MM_RPS; p++) { \
            int r = p * 32 + (tid >> 2), sub = (tid & 3) * 8; \
            int row = row0 + r; \
            threadgroup float *dst = tg_w + r * MM_TK + sub; \
            if (row < a.n_out) { __VA_ARGS__; } \
            else { for (int j = 0; j < 8; j++) dst[j] = 0.0f; } \
        } \
        for (int i = tid * 4; i < MM_TN * MM_TK; i += 128 * 4) { \
            for (int j = 0; j < 4; j++) { \
                int idx = i + j, cc = idx / MM_TK, kk = idx % MM_TK; \
                float v = 0.0f; \
                if (col0 + cc < count) { \
                    int slot = colmap[cbeg + col0 + cc]; \
                    uint xrow = a.slots_per_token \
                                    ? (uint)slot / a.slots_per_token \
                                    : (uint)slot; \
                    v = x[(ulong)xrow * a.x_stride + k0 + kk]; \
                } \
                tg_x[idx] = v; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (int kk = 0; kk < MM_TK / 8; kk++) { \
            simdgroup_float8x8 acols[MM_CG]; \
            for (int cg = 0; cg < MM_CG; cg++) \
                simdgroup_load(acols[cg], tg_x + cg * 8 * MM_TK + kk * 8, MM_TK); \
            for (int rg = 0; rg < MM_RPS; rg++) { \
                simdgroup_float8x8 B; \
                int wrg = (int)sgitg * MM_RPS + rg; \
                simdgroup_load(B, tg_w + wrg * 8 * MM_TK + kk * 8, MM_TK, \
                               ulong2(0, 0), true); \
                for (int cg = 0; cg < MM_CG; cg++) \
                    simdgroup_multiply_accumulate(acc[rg][cg], acols[cg], B, \
                                                  acc[rg][cg]); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    for (int rg = 0; rg < MM_RPS; rg++) { \
        int wrg = (int)sgitg * MM_RPS + rg; \
        for (int cg = 0; cg < MM_CG; cg++) \
            simdgroup_store(acc[rg][cg], tg_c + cg * 8 * MM_TM + wrg * 8, MM_TM); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (int idx = tid; idx < MM_TN * MM_TM; idx += 128) { \
        int cc = idx / MM_TM, rr = idx % MM_TM; \
        if (col0 + cc < count && row0 + rr < a.n_out) { \
            int slot = colmap[cbeg + col0 + cc]; \
            float v = tg_c[idx]; \
            if (a.has_bias) v += bias[(ulong)ex * a.bias_stride + row0 + rr]; \
            y[(ulong)slot * a.y_stride + row0 + rr] = v; \
        } \
    }

// The half-staged twins (dense-kernel economics), kept for measurement.
// Their activation tile is staged scaled by the row's max|x| (xsc, the
// dense MM_BODY arrangement since 2026-09-17) and scaled back in the
// epilogue, so an outlier past half's range stays finite here as well.
#define MOE_MMH_BODY(...) \
    const int ex   = (int)tgpig.z; \
    const int cbeg = eoff[ex]; \
    const int count = eoff[ex + 1] - cbeg; \
    const int col0 = (int)tgpig.y * MM_TN; \
    if (col0 >= count) return; \
    const ulong w_off_ex = a.w_off + (ulong)ex * a.estride; \
    threadgroup half  tg_w[MM_TM * MM_TK]; \
    threadgroup half  tg_x[MM_TN * MM_TK]; \
    threadgroup float tg_c[MM_TN * MM_TM]; \
    const int row0 = (int)tgpig.x * MM_TM; \
    const int tid  = (int)tpitg.x; \
    simdgroup_float8x8 acc[MM_RPS][MM_CG]; \
    for (int rg = 0; rg < MM_RPS; rg++) \
        for (int cg = 0; cg < MM_CG; cg++) acc[rg][cg] = simdgroup_float8x8(0.0f); \
    for (int k0 = 0; k0 < a.n_in; k0 += MM_TK) { \
        for (int p = 0; p < MM_RPS; p++) { \
            int r = p * 32 + (tid >> 2), sub = (tid & 3) * 8; \
            int row = row0 + r; \
            threadgroup half *dst = tg_w + r * MM_TK + sub; \
            if (row < a.n_out) { __VA_ARGS__; } \
            else { for (int j = 0; j < 8; j++) dst[j] = 0.0h; } \
        } \
        for (int i = tid * 4; i < MM_TN * MM_TK; i += 128 * 4) { \
            for (int j = 0; j < 4; j++) { \
                int idx = i + j, cc = idx / MM_TK, kk = idx % MM_TK; \
                float v = 0.0f; \
                if (col0 + cc < count) { \
                    int slot = colmap[cbeg + col0 + cc]; \
                    uint xrow = a.slots_per_token \
                                    ? (uint)slot / a.slots_per_token \
                                    : (uint)slot; \
                    v = x[(ulong)xrow * a.x_stride + k0 + kk] \
                        * (16384.0f / xsc[xrow]); \
                } \
                tg_x[idx] = (half)v; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (int kk = 0; kk < MM_TK / 8; kk++) { \
            simdgroup_half8x8 acols[MM_CG]; \
            for (int cg = 0; cg < MM_CG; cg++) \
                simdgroup_load(acols[cg], tg_x + cg * 8 * MM_TK + kk * 8, MM_TK); \
            for (int rg = 0; rg < MM_RPS; rg++) { \
                simdgroup_half8x8 B; \
                int wrg = (int)sgitg * MM_RPS + rg; \
                simdgroup_load(B, tg_w + wrg * 8 * MM_TK + kk * 8, MM_TK, \
                               ulong2(0, 0), true); \
                for (int cg = 0; cg < MM_CG; cg++) \
                    simdgroup_multiply_accumulate(acc[rg][cg], acols[cg], B, \
                                                  acc[rg][cg]); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    for (int rg = 0; rg < MM_RPS; rg++) { \
        int wrg = (int)sgitg * MM_RPS + rg; \
        for (int cg = 0; cg < MM_CG; cg++) \
            simdgroup_store(acc[rg][cg], tg_c + cg * 8 * MM_TM + wrg * 8, MM_TM); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (int idx = tid; idx < MM_TN * MM_TM; idx += 128) { \
        int cc = idx / MM_TM, rr = idx % MM_TM; \
        if (col0 + cc < count && row0 + rr < a.n_out) { \
            int slot = colmap[cbeg + col0 + cc]; \
            uint xrow = a.slots_per_token ? (uint)slot / a.slots_per_token \
                                          : (uint)slot; \
            float v = tg_c[idx] * (xsc[xrow] * (1.0f / 16384.0f)); \
            if (a.has_bias) v += bias[(ulong)ex * a.bias_stride + row0 + rr]; \
            y[(ulong)slot * a.y_stride + row0 + rr] = v; \
        } \
    }

kernel void k_moe_mm_q8_0(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nb + k0 / 32) * 34;
        float d = (float)*(device const half *)blk;
        device const char *q = (device const char *)(blk + 2) + sub;
        for (int j = 0; j < 8; j++) dst[j] = d * (float)q[j];
    })
}

kernel void k_moe_mm_mxfp4(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nb + k0 / 32) * 17;
        float d = ldexp(1.0f, (int)blk[0] - 127);
        device const uchar *q = blk + 1;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            uchar nib = lane < 16 ? (q[lane] & 0xF) : (q[lane - 16] >> 4);
            dst[j] = d * kv_mxfp4[nib];
        }
    })
}

// The rest of the roster, ratified 2026-09-01 when the owner adopted the
// house fidelity bar as the sparse-routing prefill instrument: each chunk is
// its dense k_mm_* twin verbatim with the per-expert weight base. q5_K has no
// dense mm chunk to twin, so it stays on the matvec path per-tensor.
kernel void k_moe_mm_f32(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        device const float *rw = (device const float *)(wb + w_off_ex)
                               + (ulong)row * a.n_in + k0 + sub;
        for (int j = 0; j < 8; j++) dst[j] = rw[j];
    })
}

kernel void k_moe_mm_f16(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        device const half *rw = (device const half *)(wb + w_off_ex)
                              + (ulong)row * a.n_in + k0 + sub;
        for (int j = 0; j < 8; j++) dst[j] = (float)rw[j];
    })
}

kernel void k_moe_mm_q4_1(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nb + k0 / 32) * 20;
        float d = (float)*(device const half *)blk, mn = (float)*(device const half *)(blk + 2);
        device const uchar *q = blk + 4;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4);
            dst[j] = d * (float)v + mn;
        }
    })
}

// the dense k_mm_q5_0 / k_mm_q5_1 chunks verbatim, with the expert's weight base
kernel void k_moe_mm_q5_0(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nb + k0 / 32) * 22;
        float d = (float)*(device const half *)blk;
        uint qh = (uint)blk[2] | ((uint)blk[3] << 8) |
                  ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
        device const uchar *q = blk + 6;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = (lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4)) |
                    (int)(((qh >> lane) & 1u) << 4);
            dst[j] = (float)(v - 16) * d;
        }
    })
}

kernel void k_moe_mm_q5_1(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nb + k0 / 32) * 24;
        float d = (float)*(device const half *)blk;
        float m = (float)*(device const half *)(blk + 2);
        uint qh = (uint)blk[4] | ((uint)blk[5] << 8) |
                  ((uint)blk[6] << 16) | ((uint)blk[7] << 24);
        device const uchar *q = blk + 8;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = (lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4)) |
                    (int)(((qh >> lane) & 1u) << 4);
            dst[j] = (float)v * d + m;
        }
    })
}

kernel void k_moe_mm_q4_0(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nb + k0 / 32) * 18;
        float d = (float)*(device const half *)blk;
        device const uchar *q = blk + 2;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4);
            dst[j] = d * (float)(v - 8);
        }
    })
}

kernel void k_moe_mm_q2_K(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int k = k0 + sub, nsb = a.n_in / 256;
        int sb = k >> 8, sbk = k & 255;
        int h = sbk >> 7, rem = sbk & 127, j32 = rem >> 5, rem2 = rem & 31;
        int g = rem2 >> 4, l0 = rem2 & 15;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nsb + sb) * 84;
        float d    = (float)*(device const half *)(blk + 80);
        float dmin = (float)*(device const half *)(blk + 82);
        uchar scb  = blk[h * 8 + j32 * 2 + g];
        float dl = d * (scb & 0xF), ml = dmin * (scb >> 4);
        device const uchar *q = blk + 16 + h * 32 + g * 16;
        uchar shift = (uchar)(2 * j32);
        for (int j = 0; j < 8; j++)
            dst[j] = dl * (float)((q[l0 + j] >> shift) & 3) - ml;
    })
}

kernel void k_moe_mm_q3_K(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int k = k0 + sub, nsb = a.n_in / 256;
        int sb = k >> 8, sbk = k & 255;
        int h = sbk >> 7, rem = sbk & 127, j32 = rem >> 5, rem2 = rem & 31;
        int g = rem2 >> 4, l0 = rem2 & 15;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nsb + sb) * 110;
        float d_all = (float)*(device const half *)(blk + 108);
        char sc[16];
        q3k_scales(blk + 96, sc);
        float dl = d_all * (float)((int)sc[h * 8 + j32 * 2 + g] - 32);
        device const uchar *hm = blk + g * 16;
        device const uchar *q  = blk + 32 + h * 32 + g * 16;
        uchar shift = (uchar)(2 * j32);
        uchar mbit  = (uchar)(1u << (h * 4 + j32));
        for (int j = 0; j < 8; j++)
            dst[j] = dl * (float)((int)((q[l0 + j] >> shift) & 3)
                                  - ((hm[l0 + j] & mbit) ? 0 : 4));
    })
}

kernel void k_moe_mm_q4_K(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int nsb = a.n_in / 256;
        int sb  = k0 / 256;
        int j32 = (k0 % 256) / 32;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nsb + sb) * 144;
        float dall = (float)*(device const half *)blk;
        float dmin = (float)*(device const half *)(blk + 2);
        device const uchar *sc = blk + 4;
        uchar s1, m1;
        get_scale_min_k4(j32, sc, &s1, &m1);
        float d = dall * s1, mm2 = dmin * m1;
        device const uchar *q = blk + 16 + (j32 / 2) * 32;
        bool hi = (j32 & 1) != 0;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = hi ? (int)(q[lane] >> 4) : (int)(q[lane] & 0xF);
            dst[j] = d * (float)v - mm2;
        }
    })
}

kernel void k_moe_mm_q6_K(MOE_MM_PARAMS) {
    MOE_MM_BODY({
        int nsb = a.n_in / 256;
        int sb  = k0 / 256;
        int off = k0 % 256;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nsb + sb) * 210;
        float dall = (float)*(device const half *)(blk + 208);
        device const char *scs = (device const char *)(blk + 192);
        int half_i = off / 128, within = off % 128;
        device const uchar *ql = blk + half_i * 64;
        device const uchar *qh = blk + 128 + half_i * 32;
        device const char  *sc = scs + half_i * 8;
        for (int j = 0; j < 8; j++) {
            int lane = within + sub + j;
            int l = lane % 32, grp = lane / 32;
            int qb = (int)ql[l + (grp & 1) * 32];
            int qlv = (grp >= 2) ? (qb >> 4) : (qb & 0xF);
            int qhv = ((int)(qh[l] >> (grp * 2)) & 3) << 4;
            int is = (l / 16) & 1;
            dst[j] = dall * (float)sc[grp * 2 + is] * (float)((qlv | qhv) - 32);
        }
    })
}

kernel void k_moe_mmh_q8_0(MOE_MM_PARAMS) {
    MOE_MMH_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nb + k0 / 32) * 34;
        float d = (float)*(device const half *)blk;
        device const char *q = (device const char *)(blk + 2) + sub;
        for (int j = 0; j < 8; j++) dst[j] = d * (float)q[j];
    })
}

kernel void k_moe_mmh_mxfp4(MOE_MM_PARAMS) {
    MOE_MMH_BODY({
        int nb = a.n_in / 32;
        device const uchar *blk = wb + w_off_ex + ((ulong)row * nb + k0 / 32) * 17;
        float d = ldexp(1.0f, (int)blk[0] - 127);
        device const uchar *q = blk + 1;
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            uchar nib = lane < 16 ? (q[lane] & 0xF) : (q[lane - 16] >> 4);
            dst[j] = d * kv_mxfp4[nib];
        }
    })
}

static inline float swiglu_oai(float g, float u) {
    const float alpha = 1.702f, limit = 7.0f;
    float x = g < limit ? g : limit;
    float y = clamp(u, -limit, limit);
    float gl = x < -50.0f ? 0.0f : precise::divide(x, 1.0f + precise::exp(alpha * -x));   // as act_silu (R6.123)
    return gl * (y + 1.0f);
}

kernel void k_moe_actmul(device float       *gbuf [[buffer(0)]],
                         device const float *ubuf [[buffer(1)]],
                         constant int4      &args [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    int nff = args.x, gss = args.y, uss = args.z, act = args.w;
    int i = gid.x, slot = gid.y;
    if (i >= nff) return;
    device float *g = gbuf + (ulong)slot * gss;
    device const float *u = ubuf + (ulong)slot * uss;
    float x = g[i];
    if (act == 2) {
        g[i] = swiglu_oai(x, u[i]);
    } else if (act == 1) {
        // Same fast-math tanh overflow as k_gelu_mul, and the same fix. This
        // kernel is the ROUTED-expert twin of that dense path: the clamp was
        // applied there when gemma-3-4b's layer-0 gate produced NaN, but this
        // copy was missed, so gemma-4-26B-A4B reached it at layer 3 and the
        // model emitted only token 0 on Metal while the CPU arm was correct.
        // tanh is already exactly +/-1.0f in fp32 well inside +/-16, so the
        // clamp cannot change a representable result.
        float t = tanh(clamp(0.7978845608f * (x + 0.044715f * x * x * x),
                             -16.0f, 16.0f));
        g[i] = 0.5f * x * (1.0f + t) * u[i];
    } else {
        g[i] = act_silu(x) * u[i];
    }
}

// gate-mv + up-mv + actmul: three dispatches -> one. Per (row, slot) one
// simdgroup computes the gate dot and the up dot with the SAME per-type dot
// bodies the separate matvecs use (same order, simd_sum reduction), adds the
// per-expert biases exactly where the matvec tails added them, and applies
// the activation copied verbatim from k_moe_actmul (including the tanh
// clamp that kernel's history mandates). hb receives exactly the bytes the
// three-kernel chain produced.
struct moe_gua_args {
    int   n_in, n_out;
    ulong g_off, u_off, estride_g, estride_u;
    int   xs, has_bias, act, slots_per_token, ys;
};

static inline float moe_ink2_tanh(float x) {
    float ax = fabs(x);
    if (ax > 20.0f) return copysign(1.0f, x);
    if (ax < 0.01f) return x * (1.0f - x * x * (0.33333334f - 0.13333334f * x * x));
    float e = exp(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

static inline float moe_ink2_swiglu(float g, float u, float gc, float uc) {
    float sg = moe_ink2_tanh(g / gc) * gc;
    float sig = 1.0f / (1.0f + exp(-g));
    float su = moe_ink2_tanh(u / uc) * uc;
    return sg * sig * su;
}

#define MOE_GUA_KERNEL(NAME, DOTFN) \
kernel void NAME(device const uchar *wb    [[buffer(0)]], \
                 device const float *x     [[buffer(1)]], \
                 device float       *y     [[buffer(2)]], \
                 constant moe_gua_args &a  [[buffer(3)]], \
                 device const int   *sel   [[buffer(4)]], \
                 device const float *gbias [[buffer(5)]], \
                 device const float *ubias [[buffer(6)]], \
                 uint  sgitg [[simdgroup_index_in_threadgroup]], \
                 uint  tiisg [[thread_index_in_simdgroup]], \
                 uint3 tgpig [[threadgroup_position_in_grid]], \
                 uint3 ntg   [[threads_per_threadgroup]]) { \
    uint row = tgpig.x * (ntg.x / 32) + sgitg; \
    if (row >= (uint)a.n_out) return; \
    uint slot = tgpig.y; \
    int  ex = sel[slot]; \
    if (ex < 0) return; \
    uint xrow = a.slots_per_token ? slot / a.slots_per_token : slot; \
    device const float *xp0 = x + (ulong)xrow * a.xs; \
    float sg = DOTFN(wb + a.g_off + (ulong)ex * a.estride_g, row, a.n_in, \
                     xp0, tiisg); \
    float su = DOTFN(wb + a.u_off + (ulong)ex * a.estride_u, row, a.n_in, \
                     xp0, tiisg); \
    sg = simd_sum(sg); \
    su = simd_sum(su); \
    if (tiisg != 0) return; \
    if (a.has_bias == 1) { \
        sg += gbias[(ulong)ex * a.n_out + row]; \
        su += ubias[(ulong)ex * a.n_out + row]; \
    } else if (a.has_bias == 2) { \
        float esc = gbias[ex]; \
        sg *= esc; \
        su *= esc; \
    } \
    float out; \
    if (a.act == 3) { \
        out = moe_ink2_swiglu(sg, su, ubias[0], ubias[1]); \
    } else if (a.act == 2) { \
        out = swiglu_oai(sg, su); \
    } else if (a.act == 1) { \
        float t = tanh(clamp(0.7978845608f * (sg + 0.044715f * sg * sg * sg), \
                             -16.0f, 16.0f)); \
        out = 0.5f * sg * (1.0f + t) * su; \
    } else { \
        out = act_silu(sg) * su; \
    } \
    y[(ulong)slot * a.ys + row] = out; \
}

MOE_GUA_KERNEL(k_moe_gua_f32,   moe_dot_f32)
MOE_GUA_KERNEL(k_moe_gua_f16,   moe_dot_f16)
MOE_GUA_KERNEL(k_moe_gua_q8_0,  moe_dot_q8_0)
MOE_GUA_KERNEL(k_moe_gua_q4_0,  moe_dot_q4_0)
MOE_GUA_KERNEL(k_moe_gua_q4_1,  moe_dot_q4_1)
MOE_GUA_KERNEL(k_moe_gua_q5_0,  moe_dot_q5_0)
MOE_GUA_KERNEL(k_moe_gua_q5_1,  moe_dot_q5_1)
MOE_GUA_KERNEL(k_moe_gua_q2_K,  moe_dot_q2_K)
MOE_GUA_KERNEL(k_moe_gua_q3_K,  moe_dot_q3_K)
MOE_GUA_KERNEL(k_moe_gua_q4_K,  moe_dot_q4_K)
MOE_GUA_KERNEL(k_moe_gua_q5_K,  moe_dot_q5_K)
MOE_GUA_KERNEL(k_moe_gua_q6_K,  moe_dot_q6_K)
MOE_GUA_KERNEL(k_moe_gua_mxfp4, moe_dot_mxfp4)
MOE_GUA_KERNEL(k_moe_gua_iq2_xxs, moe_dot_iq2_xxs)
MOE_GUA_KERNEL(k_moe_gua_bf16,    moe_dot_bf16)
MOE_GUA_KERNEL(k_moe_gua_iq4_nl,  moe_dot_iq4_nl)
MOE_GUA_KERNEL(k_moe_gua_iq4_xs,  moe_dot_iq4_xs)
MOE_GUA_KERNEL(k_moe_gua_nvfp4,   moe_dot_nvfp4)
MOE_GUA_KERNEL(k_moe_gua_iq2_xs,  moe_dot_iq2_xs)
MOE_GUA_KERNEL(k_moe_gua_iq2_s,   moe_dot_iq2_s)
MOE_GUA_KERNEL(k_moe_gua_iq3_xxs, moe_dot_iq3_xxs)
MOE_GUA_KERNEL(k_moe_gua_iq3_s,   moe_dot_iq3_s)

// 4-row coalesced MoE decode matvecs (k_moe_mvg_*) and 4+4-row fused Gate+Up+Act
// (k_moe_guag_*): one simdgroup loads a narrow activation slice into registers
// once and reuses it across 4 output rows (8 weight rows in guag!), cutting
// MoE decode threadgroup count 4x and coalescing per-expert block reads.
static inline float moe_apply_act(float sg, float su, int act) {
    if (act == 2) return swiglu_oai(sg, su);
    if (act == 1) {
        float t = tanh(clamp(0.7978845608f * (sg + 0.044715f * sg * sg * sg), -16.0f, 16.0f));
        return 0.5f * sg * (1.0f + t) * su;
    }
    return act_silu(sg) * su;
}

#define MOE_MVG_PAIR(SUFFIX, SETUP_EXPR, STEP_EXPR) \
kernel void k_moe_mvg_##SUFFIX(MOE_MV_PARAMS) { \
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR; \
    if (row0 >= (uint)a.n_out) return; \
    uint slot = tgpig.y; \
    int ex = sel[slot]; \
    if (ex < 0) return; \
    device const uchar *wbase = wb + a.w_off + (ulong)ex * a.estride; \
    uint xrow = a.slots_per_token ? slot / a.slots_per_token : slot; \
    device const float *x_in = x + (ulong)xrow * a.xs; \
    float s[MVG_NR] = {0, 0, 0, 0}; \
    SETUP_EXPR; \
    for (int r = 0; r < MVG_NR; r++) { \
        uint row = row0 + r; \
        float v = simd_sum(s[r]); \
        if (tiisg == 0 && row < (uint)a.n_out) { \
            if (a.has_bias == 1) v += bias[(ulong)ex * a.bias_stride + row]; \
            else if (a.has_bias == 2) v *= bias[ex]; \
            y[(ulong)slot * a.ys + row] = v; \
        } \
    } \
} \
kernel void k_moe_guag_##SUFFIX(device const uchar *wb    [[buffer(0)]], \
                                device const float *x     [[buffer(1)]], \
                                device float       *y     [[buffer(2)]], \
                                constant moe_gua_args &a  [[buffer(3)]], \
                                device const int   *sel   [[buffer(4)]], \
                                device const float *gbias [[buffer(5)]], \
                                device const float *ubias [[buffer(6)]], \
                                uint  sgitg [[simdgroup_index_in_threadgroup]], \
                                uint  tiisg [[thread_index_in_simdgroup]], \
                                uint3 tgpig [[threadgroup_position_in_grid]], \
                                uint3 ntg   [[threads_per_threadgroup]]) { \
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR; \
    if (row0 >= (uint)a.n_out) return; \
    uint slot = tgpig.y; \
    int ex = sel[slot]; \
    if (ex < 0) return; \
    device const uchar *gbase = wb + a.g_off + (ulong)ex * a.estride_g; \
    device const uchar *ubase = wb + a.u_off + (ulong)ex * a.estride_u; \
    uint xrow = a.slots_per_token ? slot / a.slots_per_token : slot; \
    device const float *x_in = x + (ulong)xrow * a.xs; \
    float sg[MVG_NR] = {0, 0, 0, 0}, su[MVG_NR] = {0, 0, 0, 0}; \
    STEP_EXPR; \
    for (int r = 0; r < MVG_NR; r++) { \
        uint row = row0 + r; \
        float vg = simd_sum(sg[r]); \
        float vu = simd_sum(su[r]); \
        if (tiisg == 0 && row < (uint)a.n_out) { \
            if (a.has_bias == 1) { \
                vg += gbias[(ulong)ex * a.n_out + row]; \
                vu += ubias[(ulong)ex * a.n_out + row]; \
            } else if (a.has_bias == 2) { \
                float esc = gbias[ex]; \
                vg *= esc; \
                vu *= esc; \
            } \
            y[(ulong)slot * a.ys + row] = (a.act == 3) ? moe_ink2_swiglu(vg, vu, ubias[0], ubias[1]) \
                                                       : moe_apply_act(vg, vu, a.act); \
        } \
    } \
}

#define MOE_ROW_Q4_0(BASE, ACC) do { \
    device const uchar *blk = (BASE) + ((ulong)row * nb + b) * 18; \
    float d = (float)*(device const half *)blk; \
    uchar4 qq = *(device const packed_uchar4 *)(blk + 2 + il * 4); \
    float4 t = fma(float4(qq >> 4), x1, float4(qq & 0xF) * x0); \
    (ACC) += d * ((t.x + t.y + t.z + t.w) - 8.0f * sx); \
} while (0)
MOE_MVG_PAIR(q4_0,
    ({ int nb = a.n_in / 32, il = tiisg & 3;
      for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
          device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 32);
          float4 x0 = xp[il], x1 = xp[il + 4], sv = x0 + x1;
          float sx = sv.x + sv.y + sv.z + sv.w;
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q4_0(wbase, s[r]); }
      } }),
    ({ int nb = a.n_in / 32, il = tiisg & 3;
      for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
          device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 32);
          float4 x0 = xp[il], x1 = xp[il + 4], sv = x0 + x1;
          float sx = sv.x + sv.y + sv.z + sv.w;
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q4_0(gbase, sg[r]); MOE_ROW_Q4_0(ubase, su[r]); }
      } }))

#define MOE_ROW_Q8_0(BASE, ACC) do { \
    device const uchar *blk = (BASE) + ((ulong)row * nb + b) * 34; \
    float d = (float)*(device const half *)blk; \
    device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2 + il * 8); \
    float4 t = fma(float4(q4[1]), x1, float4(q4[0]) * x0); \
    (ACC) += d * (t.x + t.y + t.z + t.w); \
} while (0)
MOE_MVG_PAIR(q8_0,
    ({ int nb = a.n_in / 32, il = tiisg & 3;
      for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
          device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 32 + il * 8);
          float4 x0 = xp[0], x1 = xp[1];
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q8_0(wbase, s[r]); }
      } }),
    ({ int nb = a.n_in / 32, il = tiisg & 3;
      for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
          device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 32 + il * 8);
          float4 x0 = xp[0], x1 = xp[1];
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q8_0(gbase, sg[r]); MOE_ROW_Q8_0(ubase, su[r]); }
      } }))

#define MOE_ROW_Q2_K(BASE, ACC) do { \
    device const uchar *blk = (BASE) + ((ulong)row * nb + b) * 84; \
    float d = (float)*(device const half *)(blk + 80), dmin = (float)*(device const half *)(blk + 82); \
    uchar c0 = blk[half_i * 8 + pair * 4 + g], c1 = blk[half_i * 8 + pair * 4 + 2 + g]; \
    device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + half_i * 32 + g * 16 + sub); \
    uchar4 q0 = q4[0], q1 = q4[1]; \
    float4 t0 = fma(float4((q1 >> sh0) & 3), xl1, float4((q0 >> sh0) & 3) * xl0); \
    float4 t1 = fma(float4((q1 >> sh1) & 3), xh1, float4((q0 >> sh1) & 3) * xh0); \
    (ACC) += d * (c0 & 0xF) * (t0.x + t0.y + t0.z + t0.w) - dmin * (c0 >> 4) * sx0 + \
             d * (c1 & 0xF) * (t1.x + t1.y + t1.z + t1.w) - dmin * (c1 >> 4) * sx1; \
} while (0)
MOE_MVG_PAIR(q2_K,
    ({ int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15, il = tid >> 1, sub = (tid & 1) * 8;
      int half_i = il >> 2, pair = (il >> 1) & 1, g = il & 1;
      uchar sh0 = (uchar)(pair * 4), sh1 = (uchar)(sh0 + 2);
      for (int b = ix; b < nb; b += 2) {
          device const packed_float4 *xl4 = (device const packed_float4 *)(x_in + b * 256 + half_i * 128 + pair * 64 + g * 16 + sub);
          float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
          float4 sl = xl0 + xl1, sh = xh0 + xh1;
          float sx0 = sl.x + sl.y + sl.z + sl.w, sx1 = sh.x + sh.y + sh.z + sh.w;
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q2_K(wbase, s[r]); }
      } }),
    ({ int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15, il = tid >> 1, sub = (tid & 1) * 8;
      int half_i = il >> 2, pair = (il >> 1) & 1, g = il & 1;
      uchar sh0 = (uchar)(pair * 4), sh1 = (uchar)(sh0 + 2);
      for (int b = ix; b < nb; b += 2) {
          device const packed_float4 *xl4 = (device const packed_float4 *)(x_in + b * 256 + half_i * 128 + pair * 64 + g * 16 + sub);
          float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
          float4 sl = xl0 + xl1, sh = xh0 + xh1;
          float sx0 = sl.x + sl.y + sl.z + sl.w, sx1 = sh.x + sh.y + sh.z + sh.w;
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q2_K(gbase, sg[r]); MOE_ROW_Q2_K(ubase, su[r]); }
      } }))

#define MOE_ROW_Q3_K(BASE, ACC) do { \
    device const uchar *blk = (BASE) + ((ulong)row * nb + b) * 110; \
    float d_all = (float)*(device const half *)(blk + 108); \
    char sc[16]; q3k_scales(blk + 96, sc); \
    float d0 = d_all * (float)((int)sc[half_i * 8 + pair * 4 + g] - 32); \
    float d1 = d_all * (float)((int)sc[half_i * 8 + pair * 4 + 2 + g] - 32); \
    device const packed_uchar4 *hm4 = (device const packed_uchar4 *)(blk + g * 16); \
    device const packed_uchar4 *q4  = (device const packed_uchar4 *)(blk + 32 + half_i * 32 + g * 16); \
    float4 t0 = 0, t1 = 0; \
    for (int k = 0; k < 4; k++) { \
        uchar4 qq = q4[k], hh = hm4[k]; \
        t0 = fma(float4(int4((qq >> sh0) & 3) - select(int4(4), int4(0), (hh & m0) != 0)), xl[k], t0); \
        t1 = fma(float4(int4((qq >> sh1) & 3) - select(int4(4), int4(0), (hh & m1) != 0)), xh[k], t1); \
    } \
    (ACC) += d0 * (t0.x + t0.y + t0.z + t0.w) + d1 * (t1.x + t1.y + t1.z + t1.w); \
} while (0)
MOE_MVG_PAIR(q3_K,
    ({ int nb = a.n_in / 256, il = tiisg & 7, half_i = il >> 2, pair = (il >> 1) & 1, g = il & 1;
      uchar sh0 = (uchar)(pair * 4), sh1 = (uchar)(sh0 + 2);
      uchar m0  = (uchar)(1u << (half_i * 4 + pair * 2)), m1 = (uchar)(m0 << 1);
      for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
          device const packed_float4 *xl4 = (device const packed_float4 *)(x_in + b * 256 + half_i * 128 + pair * 64 + g * 16), *xh4 = xl4 + 8;
          float4 xl[4], xh[4];
          for (int k = 0; k < 4; k++) { xl[k] = xl4[k]; xh[k] = xh4[k]; }
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q3_K(wbase, s[r]); }
      } }),
    ({ int nb = a.n_in / 256, il = tiisg & 7, half_i = il >> 2, pair = (il >> 1) & 1, g = il & 1;
      uchar sh0 = (uchar)(pair * 4), sh1 = (uchar)(sh0 + 2);
      uchar m0  = (uchar)(1u << (half_i * 4 + pair * 2)), m1 = (uchar)(m0 << 1);
      for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
          device const packed_float4 *xl4 = (device const packed_float4 *)(x_in + b * 256 + half_i * 128 + pair * 64 + g * 16), *xh4 = xl4 + 8;
          float4 xl[4], xh[4];
          for (int k = 0; k < 4; k++) { xl[k] = xl4[k]; xh[k] = xh4[k]; }
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q3_K(gbase, sg[r]); MOE_ROW_Q3_K(ubase, su[r]); }
      } }))

#define MOE_ROW_Q4_K(BASE, ACC) do { \
    device const uchar *blk = (BASE) + ((ulong)row * nb + b) * 144; \
    float d = (float)*(device const half *)blk, dmin = (float)*(device const half *)(blk + 2); \
    device const uchar *qsc = blk + 4; \
    ushort B = (ushort)iq_ld16(qsc + soff), C = (ushort)iq_ld16(qsc + soff + 4), A = (ushort)iq_ld16(qsc + soff + 8); \
    ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F); \
    ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F); \
    uchar s1 = sc & 0xFF, s2 = sc >> 8, m1 = mn & 0xFF, m2 = mn >> 8; \
    device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + jj * 32 + l0); \
    uchar4 q0 = q4[0], q1 = q4[1]; \
    float4 t0 = fma(float4(q1 & 0xF), xl1, float4(q0 & 0xF) * xl0); \
    float4 t1 = fma(float4(q1 >> 4),  xh1, float4(q0 >> 4)  * xh0); \
    (ACC) += d * s1 * (t0.x + t0.y + t0.z + t0.w) - dmin * m1 * sx0 + \
             d * s2 * (t1.x + t1.y + t1.z + t1.w) - dmin * m2 * sx1; \
} while (0)
MOE_MVG_PAIR(q4_K,
    ({ int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15, jj = tid >> 2, l0 = (tid & 3) * 8;
      int soff = (jj * 2) & 3; bool hi = jj >= 2;
      for (int b = ix; b < nb; b += 2) {
          device const packed_float4 *xl4 = (device const packed_float4 *)(x_in + b * 256 + jj * 64 + l0);
          float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
          float4 sl = xl0 + xl1, sh = xh0 + xh1;
          float sx0 = sl.x + sl.y + sl.z + sl.w, sx1 = sh.x + sh.y + sh.z + sh.w;
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q4_K(wbase, s[r]); }
      } }),
    ({ int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15, jj = tid >> 2, l0 = (tid & 3) * 8;
      int soff = (jj * 2) & 3; bool hi = jj >= 2;
      for (int b = ix; b < nb; b += 2) {
          device const packed_float4 *xl4 = (device const packed_float4 *)(x_in + b * 256 + jj * 64 + l0);
          float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
          float4 sl = xl0 + xl1, sh = xh0 + xh1;
          float sx0 = sl.x + sl.y + sl.z + sl.w, sx1 = sh.x + sh.y + sh.z + sh.w;
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q4_K(gbase, sg[r]); MOE_ROW_Q4_K(ubase, su[r]); }
      } }))

kernel void k_moe_guag_q2k_q4k(device const uchar *wb    [[buffer(0)]],
                               device const float *x     [[buffer(1)]],
                               device float       *y     [[buffer(2)]],
                               constant moe_gua_args &a  [[buffer(3)]],
                               device const int   *sel   [[buffer(4)]],
                               device const float *gbias [[buffer(5)]],
                               device const float *ubias [[buffer(6)]],
                               uint  sgitg [[simdgroup_index_in_threadgroup]],
                               uint  tiisg [[thread_index_in_simdgroup]],
                               uint3 tgpig [[threadgroup_position_in_grid]],
                               uint3 ntg   [[threads_per_threadgroup]]) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    uint slot = tgpig.y;
    int ex = sel[slot];
    device const uchar *gbase = wb + a.g_off + (ulong)ex * a.estride_g;
    device const uchar *ubase = wb + a.u_off + (ulong)ex * a.estride_u;
    uint xrow = a.slots_per_token ? slot / a.slots_per_token : slot;
    device const float *x_in = x + (ulong)xrow * a.xs;
    float sg[MVG_NR] = {0, 0, 0, 0}, su[MVG_NR] = {0, 0, 0, 0};
    int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15;
    int il = tid >> 1, sub = (tid & 1) * 8;
    int half_i = il >> 2, pair = (il >> 1) & 1, g = il & 1;
    int jj = tid >> 2, l0 = (tid & 3) * 8, soff = (jj * 2) & 3;
    bool hi = jj >= 2;
    uchar sh0 = (uchar)(pair * 4), sh1 = (uchar)(sh0 + 2);
    for (int b = ix; b < nb; b += 2) {
        device const packed_float4 *xl4 = (device const packed_float4 *)(x_in + b * 256 + jj * 64 + l0);
        float4 xl0 = xl4[0], xl1 = xl4[1], xh0 = xl4[8], xh1 = xl4[9];
        float4 sl = xl0 + xl1, sh = xh0 + xh1;
        float sx0 = sl.x + sl.y + sl.z + sl.w, sx1 = sh.x + sh.y + sh.z + sh.w;
        for (int r = 0; r < MVG_NR; r++) {
            uint row = row0 + r;
            if (row >= (uint)a.n_out) break;
            MOE_ROW_Q2_K(gbase, sg[r]);
            MOE_ROW_Q4_K(ubase, su[r]);
        }
    }
    for (int r = 0; r < MVG_NR; r++) {
        uint row = row0 + r;
        float vg = simd_sum(sg[r]);
        float vu = simd_sum(su[r]);
        if (tiisg == 0 && row < (uint)a.n_out) {
            if (a.has_bias) {
                vg += gbias[(ulong)ex * a.n_out + row];
                vu += ubias[(ulong)ex * a.n_out + row];
            }
            y[(ulong)slot * a.ys + row] = moe_apply_act(vg, vu, a.act);
        }
    }
}

#define MOE_ROW_Q5_K(BASE, ACC) do { \
    device const uchar *blk = (BASE) + ((ulong)row * nb + b) * 176; \
    float d = (float)*(device const half *)blk, dmin = (float)*(device const half *)(blk + 2); \
    device const uchar *qsc = blk + 4; int soff = (jj * 2) & 3; \
    ushort B = (ushort)iq_ld16(qsc + soff), C = (ushort)iq_ld16(qsc + soff + 4), A = (ushort)iq_ld16(qsc + soff + 8); \
    ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F); \
    ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F); \
    uchar s1 = sc & 0xFF, s2 = sc >> 8, m1 = mn & 0xFF, m2 = mn >> 8; \
    device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 48 + jj * 32 + h * 16); \
    device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(blk + 16 + h * 16); \
    float4 t1 = 0, t2 = 0; \
    for (int k = 0; k < 4; k++) { \
        uchar4 qq = q4[k], hh = qh4[k]; \
        t1 = fma(float4(qq & 0xF) + select(float4(0.0f), float4(16.0f), (hh & u1) != 0), xl[k], t1); \
        t2 = fma(float4(qq >> 4)  + select(float4(0.0f), float4(16.0f), (hh & u2) != 0), xh[k], t2); \
    } \
    (ACC) += d * s1 * (t1.x + t1.y + t1.z + t1.w) - dmin * m1 * sx1 + \
             d * s2 * (t2.x + t2.y + t2.z + t2.w) - dmin * m2 * sx2; \
} while (0)
MOE_MVG_PAIR(q5_K,
    ({ int nb = a.n_in / 256, il = tiisg & 7, jj = il >> 1, h = il & 1; bool hi = jj >= 2;
      uchar u1 = (uchar)(1u << (2 * jj)), u2 = (uchar)(2u << (2 * jj));
      for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
          device const packed_float4 *xl4 = (device const packed_float4 *)(x_in + b * 256 + jj * 64 + h * 16), *xh4 = xl4 + 8;
          float4 xl[4], xh[4], sl = 0, sh = 0;
          for (int k = 0; k < 4; k++) { xl[k] = xl4[k]; xh[k] = xh4[k]; sl += xl[k]; sh += xh[k]; }
          float sx1 = sl.x + sl.y + sl.z + sl.w, sx2 = sh.x + sh.y + sh.z + sh.w;
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q5_K(wbase, s[r]); }
      } }),
    ({ int nb = a.n_in / 256, il = tiisg & 7, jj = il >> 1, h = il & 1; bool hi = jj >= 2;
      uchar u1 = (uchar)(1u << (2 * jj)), u2 = (uchar)(2u << (2 * jj));
      for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
          device const packed_float4 *xl4 = (device const packed_float4 *)(x_in + b * 256 + jj * 64 + h * 16), *xh4 = xl4 + 8;
          float4 xl[4], xh[4], sl = 0, sh = 0;
          for (int k = 0; k < 4; k++) { xl[k] = xl4[k]; xh[k] = xh4[k]; sl += xl[k]; sh += xh[k]; }
          float sx1 = sl.x + sl.y + sl.z + sl.w, sx2 = sh.x + sh.y + sh.z + sh.w;
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q5_K(gbase, sg[r]); MOE_ROW_Q5_K(ubase, su[r]); }
      } }))

#define MOE_ROW_Q6_K(BASE, ACC) do { \
    device const uchar *blk = (BASE) + ((ulong)row * nb + b) * 210; \
    device const packed_uchar4 *l4  = (device const packed_uchar4 *)(blk + half_i * 64 + l0); \
    device const packed_uchar4 *l4b = (device const packed_uchar4 *)(blk + half_i * 64 + 32 + l0); \
    device const packed_uchar4 *h4  = (device const packed_uchar4 *)(blk + 128 + half_i * 32 + l0); \
    device const char *sc = (device const char *)(blk + 192) + half_i * 8; \
    float d = (float)*(device const half *)(blk + 208); \
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0; \
    for (int k = 0; k < 2; k++) { \
        uchar4 lo = l4[k], hi = l4b[k], h = h4[k]; \
        a0 = fma(float4(lo & 0xF) + float4((h >> 0) & 3) * 16.0f - 32.0f, xa[k], a0); \
        a1 = fma(float4(hi & 0xF) + float4((h >> 2) & 3) * 16.0f - 32.0f, xb[k], a1); \
        a2 = fma(float4(lo >> 4)  + float4((h >> 4) & 3) * 16.0f - 32.0f, xc[k], a2); \
        a3 = fma(float4(hi >> 4)  + float4((h >> 6) & 3) * 16.0f - 32.0f, xd[k], a3); \
    } \
    (ACC) += d * (sc[is] * (a0.x + a0.y + a0.z + a0.w) + sc[is + 2] * (a1.x + a1.y + a1.z + a1.w) + \
                  sc[is + 4] * (a2.x + a2.y + a2.z + a2.w) + sc[is + 6] * (a3.x + a3.y + a3.z + a3.w)); \
} while (0)
MOE_MVG_PAIR(q6_K,
    ({ int nb = a.n_in / 256, il = tiisg & 7, half_i = il >> 2, l0 = (il & 3) * 8, is = l0 >> 4;
      for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
          device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 256 + half_i * 128 + l0);
          float4 xa[2], xb[2], xc[2], xd[2];
          for (int k = 0; k < 2; k++) { xa[k] = xp[k]; xb[k] = xp[8 + k]; xc[k] = xp[16 + k]; xd[k] = xp[24 + k]; }
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q6_K(wbase, s[r]); }
      } }),
    ({ int nb = a.n_in / 256, il = tiisg & 7, half_i = il >> 2, l0 = (il & 3) * 8, is = l0 >> 4;
      for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
          device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 256 + half_i * 128 + l0);
          float4 xa[2], xb[2], xc[2], xd[2];
          for (int k = 0; k < 2; k++) { xa[k] = xp[k]; xb[k] = xp[8 + k]; xc[k] = xp[16 + k]; xd[k] = xp[24 + k]; }
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_Q6_K(gbase, sg[r]); MOE_ROW_Q6_K(ubase, su[r]); }
      } }))

#define MOE_ROW_IQ4_NL(BASE, ACC) do { \
    device const uchar *blk = (BASE) + ((ulong)row * nb + b) * 18; \
    float d = (float)*(device const half *)blk; \
    uchar4 qq = *(device const packed_uchar4 *)(blk + 2 + il * 4); \
    float4 vl = float4(kvalues_iq4nl[qq.x & 0xF], kvalues_iq4nl[qq.y & 0xF], kvalues_iq4nl[qq.z & 0xF], kvalues_iq4nl[qq.w & 0xF]); \
    float4 vh = float4(kvalues_iq4nl[qq.x >> 4],  kvalues_iq4nl[qq.y >> 4],  kvalues_iq4nl[qq.z >> 4],  kvalues_iq4nl[qq.w >> 4]); \
    float4 t = fma(vh, xh, vl * xl); \
    (ACC) += d * (t.x + t.y + t.z + t.w); \
} while (0)
MOE_MVG_PAIR(iq4_nl,
    ({ int nb = a.n_in / 32, il = tiisg & 3;
      for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
          float4 xl = *(device const packed_float4 *)(x_in + b * 32 + il * 4);
          float4 xh = *(device const packed_float4 *)(x_in + b * 32 + 16 + il * 4);
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_IQ4_NL(wbase, s[r]); }
      } }),
    ({ int nb = a.n_in / 32, il = tiisg & 3;
      for (int b = (int)(tiisg >> 2); b < nb; b += 8) {
          float4 xl = *(device const packed_float4 *)(x_in + b * 32 + il * 4);
          float4 xh = *(device const packed_float4 *)(x_in + b * 32 + 16 + il * 4);
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_IQ4_NL(gbase, sg[r]); MOE_ROW_IQ4_NL(ubase, su[r]); }
      } }))

static inline float moe_nvfp4_acc8(float acc, float sc, float4 vl, float4 vh, float4 xl, float4 xh) {
#pragma clang fp contract(off) reassociate(off)
    float4 t = fma(vh, xh, vl * xl);
    return acc + sc * ((t.x + t.y + t.z) + t.w);
}

static inline float moe_iq_acc16(float acc, float4 w0a, float4 w0b, float4 w1a, float4 w1b,
                                 float4 xv0, float4 xv1, float4 xv2, float4 xv3) {
#pragma clang fp contract(off) reassociate(off)
    float4 t = w0a * xv0;
    t = fma(w0b, xv1, t);
    t = fma(w1a, xv2, t);
    t = fma(w1b, xv3, t);
    return acc + ((t.x + t.y + t.z) + t.w);
}

#define MOE_ROW_NVFP4(BASE, ACC) do { \
    device const uchar *blk = (BASE) + ((ulong)row * nb + b) * 36; \
    float sc = kue4m3_nvfp4[blk[sub_s]]; \
    uchar4 qq = *(device const packed_uchar4 *)(blk + 4 + sub_s * 8 + half_4); \
    float4 vl = float4(kv_mxfp4[qq.x & 0xF], kv_mxfp4[qq.y & 0xF], kv_mxfp4[qq.z & 0xF], kv_mxfp4[qq.w & 0xF]); \
    float4 vh = float4(kv_mxfp4[qq.x >> 4],  kv_mxfp4[qq.y >> 4],  kv_mxfp4[qq.z >> 4],  kv_mxfp4[qq.w >> 4]); \
    (ACC) = moe_nvfp4_acc8((ACC), sc, vl, vh, xl, xh); \
} while (0)
MOE_MVG_PAIR(nvfp4,
    ({ int nb = a.n_in / 64, il = tiisg & 7, sub_s = il >> 1, half_4 = (il & 1) * 4;
      for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
          float4 xl = *(device const packed_float4 *)(x_in + b * 64 + sub_s * 16 + half_4);
          float4 xh = *(device const packed_float4 *)(x_in + b * 64 + sub_s * 16 + 8 + half_4);
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_NVFP4(wbase, s[r]); }
      } }),
    ({ int nb = a.n_in / 64, il = tiisg & 7, sub_s = il >> 1, half_4 = (il & 1) * 4;
      for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
          float4 xl = *(device const packed_float4 *)(x_in + b * 64 + sub_s * 16 + half_4);
          float4 xh = *(device const packed_float4 *)(x_in + b * 64 + sub_s * 16 + 8 + half_4);
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_NVFP4(gbase, sg[r]); MOE_ROW_NVFP4(ubase, su[r]); }
      } }))

#define MOE_IQ_MVG_PAIR(SUFFIX, BS, DEC) \
MOE_MVG_PAIR(SUFFIX, \
    ({ int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15, ib = tid >> 1, l0 = (tid & 1) * 2; \
      for (int b = ix; b < nb; b += 2) { \
          device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 256 + tid * 16); \
          float4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3]; \
          for (int r = 0; r < MVG_NR; r++) { \
              uint row = row0 + r; if (row >= (uint)a.n_out) break; \
              device const uchar *blk = wbase + ((ulong)row * nb + b) * BS; \
              float w0[8], w1[8]; DEC(blk, ib, l0, w0); DEC(blk, ib, l0 + 1, w1); \
              s[r] = moe_iq_acc16(s[r], float4(w0[0], w0[1], w0[2], w0[3]), float4(w0[4], w0[5], w0[6], w0[7]), \
                                  float4(w1[0], w1[1], w1[2], w1[3]), float4(w1[4], w1[5], w1[6], w1[7]), \
                                  xv0, xv1, xv2, xv3); \
          } \
      } }), \
    ({ int nb = a.n_in / 256, ix = tiisg >> 4, tid = tiisg & 15, ib = tid >> 1, l0 = (tid & 1) * 2; \
      for (int b = ix; b < nb; b += 2) { \
          device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 256 + tid * 16); \
          float4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3]; \
          for (int r = 0; r < MVG_NR; r++) { \
              uint row = row0 + r; if (row >= (uint)a.n_out) break; \
              device const uchar *gblk = gbase + ((ulong)row * nb + b) * BS; \
              device const uchar *ublk = ubase + ((ulong)row * nb + b) * BS; \
              float wg0[8], wg1[8], wu0[8], wu1[8]; \
              DEC(gblk, ib, l0, wg0); DEC(gblk, ib, l0 + 1, wg1); \
              DEC(ublk, ib, l0, wu0); DEC(ublk, ib, l0 + 1, wu1); \
              sg[r] = moe_iq_acc16(sg[r], float4(wg0[0], wg0[1], wg0[2], wg0[3]), float4(wg0[4], wg0[5], wg0[6], wg0[7]), \
                                   float4(wg1[0], wg1[1], wg1[2], wg1[3]), float4(wg1[4], wg1[5], wg1[6], wg1[7]), \
                                   xv0, xv1, xv2, xv3); \
              su[r] = moe_iq_acc16(su[r], float4(wu0[0], wu0[1], wu0[2], wu0[3]), float4(wu0[4], wu0[5], wu0[6], wu0[7]), \
                                   float4(wu1[0], wu1[1], wu1[2], wu1[3]), float4(wu1[4], wu1[5], wu1[6], wu1[7]), \
                                   xv0, xv1, xv2, xv3); \
          } \
      } }))
MOE_IQ_MVG_PAIR(iq2_xxs, 66,  iq2xxs_dec8)
MOE_IQ_MVG_PAIR(iq2_xs,  74,  iq2xs_dec8)
MOE_IQ_MVG_PAIR(iq2_s,   82,  iq2s_dec8)
MOE_IQ_MVG_PAIR(iq3_xxs, 98,  iq3xxs_dec8)
MOE_IQ_MVG_PAIR(iq3_s,   110, iq3s_dec8)

// 0-ULP grouped multi-column MoE decode/verify kernels: after k_moe_group sorts
// slots by expert into eoff[0..ne], active_ex = eoff + (ne + 1), and colmap[0..nslots-1],
// grid.y iterates over compacted active experts (<= min(nslots, ne)), fast-paths
// singleton experts (cnt == 1) with x loaded once across all rows, and tiles
// multi-token experts in 4-slot chunks (<= 48 registers -> 10+ simdgroups/core!).
#define MOE_GRP_COLS 4

kernel void k_moe_mvg_grp_nvfp4(device const uchar *wb        [[buffer(0)]],
                                device const float *x         [[buffer(1)]],
                                device float       *y         [[buffer(2)]],
                                constant moe_args  &a         [[buffer(3)]],
                                device const int   *eoff      [[buffer(4)]],
                                device const int   *colmap    [[buffer(5)]],
                                device const float *bias      [[buffer(6)]],
                                device const int   *active_ex [[buffer(7)]],
                                uint  sgitg [[simdgroup_index_in_threadgroup]],
                                uint  tiisg [[thread_index_in_simdgroup]],
                                uint3 tgpig [[threadgroup_position_in_grid]],
                                uint3 ntg   [[threads_per_threadgroup]]) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR;
    if (row0 >= (uint)a.n_out) return;
    int act_idx = (int)tgpig.y;
    if (act_idx >= active_ex[0]) return;
    int ex = active_ex[1 + act_idx];
    int e0 = eoff[ex], cnt_all = eoff[ex + 1] - e0;
    if (cnt_all <= 0) return;
    device const uchar *wbase = wb + a.w_off + (ulong)ex * a.estride;
    int nb = a.n_in / 64, il = (int)(tiisg & 7), sub_s = il >> 1, half_4 = (il & 1) * 4;
    if (cnt_all == 1) {
        uint slot = (uint)colmap[e0];
        uint xrow = a.slots_per_token ? slot / (uint)a.slots_per_token : slot;
        device const float *x_in = x + (ulong)xrow * a.xs;
        float s[MVG_NR] = {0, 0, 0, 0};
        for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
            float4 xl = *(device const packed_float4 *)(x_in + b * 64 + sub_s * 16 + half_4);
            float4 xh = *(device const packed_float4 *)(x_in + b * 64 + sub_s * 16 + 8 + half_4);
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + (uint)r;
                if (row >= (uint)a.n_out) break;
                MOE_ROW_NVFP4(wbase, s[r]);
            }
        }
        for (int r = 0; r < MVG_NR; r++) {
            uint row = row0 + (uint)r;
            float v = simd_sum(s[r]);
            if (tiisg == 0 && row < (uint)a.n_out) {
                if (a.has_bias == 1) v += bias[(ulong)ex * a.bias_stride + row];
                else if (a.has_bias == 2) v *= bias[ex];
                y[(ulong)slot * a.ys + row] = v;
            }
        }
        return;
    }
    for (int base_c = 0; base_c < cnt_all; base_c += MOE_GRP_COLS) {
        int ncol = min(MOE_GRP_COLS, cnt_all - base_c);
        uint slot_c[MOE_GRP_COLS], xrow_c[MOE_GRP_COLS];
        float s[MOE_GRP_COLS][MVG_NR];
        #pragma unroll
        for (int c = 0; c < MOE_GRP_COLS; c++) {
            uint sl = c < ncol ? (uint)colmap[e0 + base_c + c] : 0u;
            slot_c[c] = sl;
            xrow_c[c] = a.slots_per_token ? sl / (uint)a.slots_per_token : sl;
            #pragma unroll
            for (int r = 0; r < MVG_NR; r++) s[c][r] = 0.0f;
        }
        for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + (uint)r;
                if (row >= (uint)a.n_out) break;
                device const uchar *blk = wbase + ((ulong)row * nb + b) * 36;
                float sc = kue4m3_nvfp4[blk[sub_s]];
                uchar4 qq = *(device const packed_uchar4 *)(blk + 4 + sub_s * 8 + half_4);
                float4 vl = float4(kv_mxfp4[qq.x & 0xF], kv_mxfp4[qq.y & 0xF], kv_mxfp4[qq.z & 0xF], kv_mxfp4[qq.w & 0xF]);
                float4 vh = float4(kv_mxfp4[qq.x >> 4],  kv_mxfp4[qq.y >> 4],  kv_mxfp4[qq.z >> 4],  kv_mxfp4[qq.w >> 4]);
                #pragma unroll
                for (int c = 0; c < MOE_GRP_COLS; c++) {
                    if (c >= ncol) break;
                    device const float *x_in = x + (ulong)xrow_c[c] * a.xs + b * 64 + sub_s * 16 + half_4;
                    s[c][r] = moe_nvfp4_acc8(s[c][r], sc, vl, vh,
                                             *(device const packed_float4 *)x_in,
                                             *(device const packed_float4 *)(x_in + 8));
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < MOE_GRP_COLS; c++) {
            if (c >= ncol) break;
            uint slot = slot_c[c];
            #pragma unroll
            for (int r = 0; r < MVG_NR; r++) {
                uint row = row0 + (uint)r;
                float v = simd_sum(s[c][r]);
                if (tiisg == 0 && row < (uint)a.n_out) {
                    if (a.has_bias == 1) v += bias[(ulong)ex * a.bias_stride + row];
                    else if (a.has_bias == 2) v *= bias[ex];
                    y[(ulong)slot * a.ys + row] = v;
                }
            }
        }
    }
}

kernel void k_moe_guag_grp_nvfp4(device const uchar *wb        [[buffer(0)]],
                                 device const float *x         [[buffer(1)]],
                                 device float       *y         [[buffer(2)]],
                                 constant moe_gua_args &a      [[buffer(3)]],
                                 device const int   *eoff      [[buffer(4)]],
                                 device const int   *colmap    [[buffer(5)]],
                                 device const float *gbias     [[buffer(6)]],
                                 device const float *ubias     [[buffer(7)]],
                                 device const int   *active_ex [[buffer(8)]],
                                 uint  sgitg [[simdgroup_index_in_threadgroup]],
                                 uint  tiisg [[thread_index_in_simdgroup]],
                                 uint3 tgpig [[threadgroup_position_in_grid]],
                                 uint3 ntg   [[threads_per_threadgroup]]) {
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * 2u;
    if (row0 >= (uint)a.n_out) return;
    int act_idx = (int)tgpig.y;
    if (act_idx >= active_ex[0]) return;
    int ex = active_ex[1 + act_idx];
    int e0 = eoff[ex], cnt_all = eoff[ex + 1] - e0;
    if (cnt_all <= 0) return;
    device const uchar *gbase = wb + a.g_off + (ulong)ex * a.estride_g;
    device const uchar *ubase = wb + a.u_off + (ulong)ex * a.estride_u;
    int nb = a.n_in / 64, il = (int)(tiisg & 7), sub_s = il >> 1, half_4 = (il & 1) * 4;
    if (cnt_all == 1) {
        uint slot = (uint)colmap[e0];
        uint xrow = a.slots_per_token ? slot / (uint)a.slots_per_token : slot;
        device const float *x_in = x + (ulong)xrow * a.xs;
        float sg[2] = {0, 0}, su[2] = {0, 0};
        for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
            float4 xl = *(device const packed_float4 *)(x_in + b * 64 + sub_s * 16 + half_4);
            float4 xh = *(device const packed_float4 *)(x_in + b * 64 + sub_s * 16 + 8 + half_4);
            for (int r = 0; r < 2; r++) {
                uint row = row0 + (uint)r;
                if (row >= (uint)a.n_out) break;
                MOE_ROW_NVFP4(gbase, sg[r]);
                MOE_ROW_NVFP4(ubase, su[r]);
            }
        }
        for (int r = 0; r < 2; r++) {
            uint row = row0 + (uint)r;
            float vg = simd_sum(sg[r]), vu = simd_sum(su[r]);
            if (tiisg == 0 && row < (uint)a.n_out) {
                if (a.has_bias == 1) {
                    vg += gbias[(ulong)ex * a.n_out + row];
                    vu += ubias[(ulong)ex * a.n_out + row];
                } else if (a.has_bias == 2) {
                    float esc = gbias[ex];
                    vg *= esc;
                    vu *= esc;
                }
                y[(ulong)slot * a.ys + row] = (a.act == 3) ? moe_ink2_swiglu(vg, vu, ubias[0], ubias[1])
                                                           : moe_apply_act(vg, vu, a.act);
            }
        }
        return;
    }
    for (int base_c = 0; base_c < cnt_all; base_c += MOE_GRP_COLS) {
        int ncol = min(MOE_GRP_COLS, cnt_all - base_c);
        uint slot_c[MOE_GRP_COLS], xrow_c[MOE_GRP_COLS];
        float sg[MOE_GRP_COLS][2], su[MOE_GRP_COLS][2];
        #pragma unroll
        for (int c = 0; c < MOE_GRP_COLS; c++) {
            uint sl = c < ncol ? (uint)colmap[e0 + base_c + c] : 0u;
            slot_c[c] = sl;
            xrow_c[c] = a.slots_per_token ? sl / (uint)a.slots_per_token : sl;
            sg[c][0] = 0; sg[c][1] = 0; su[c][0] = 0; su[c][1] = 0;
        }
        for (int b = (int)(tiisg >> 3); b < nb; b += 4) {
            for (int r = 0; r < 2; r++) {
                uint row = row0 + (uint)r;
                if (row >= (uint)a.n_out) break;
                device const uchar *gblk = gbase + ((ulong)row * nb + b) * 36;
                device const uchar *ublk = ubase + ((ulong)row * nb + b) * 36;
                float scg = kue4m3_nvfp4[gblk[sub_s]], scu = kue4m3_nvfp4[ublk[sub_s]];
                uchar4 qg = *(device const packed_uchar4 *)(gblk + 4 + sub_s * 8 + half_4);
                uchar4 qu = *(device const packed_uchar4 *)(ublk + 4 + sub_s * 8 + half_4);
                float4 gl = float4(kv_mxfp4[qg.x & 0xF], kv_mxfp4[qg.y & 0xF], kv_mxfp4[qg.z & 0xF], kv_mxfp4[qg.w & 0xF]);
                float4 gh = float4(kv_mxfp4[qg.x >> 4],  kv_mxfp4[qg.y >> 4],  kv_mxfp4[qg.z >> 4],  kv_mxfp4[qg.w >> 4]);
                float4 ul = float4(kv_mxfp4[qu.x & 0xF], kv_mxfp4[qu.y & 0xF], kv_mxfp4[qu.z & 0xF], kv_mxfp4[qu.w & 0xF]);
                float4 uh = float4(kv_mxfp4[qu.x >> 4],  kv_mxfp4[qu.y >> 4],  kv_mxfp4[qu.z >> 4],  kv_mxfp4[qu.w >> 4]);
                #pragma unroll
                for (int c = 0; c < MOE_GRP_COLS; c++) {
                    if (c >= ncol) break;
                    device const float *x_in = x + (ulong)xrow_c[c] * a.xs + b * 64 + sub_s * 16 + half_4;
                    float4 xl = *(device const packed_float4 *)x_in;
                    float4 xh = *(device const packed_float4 *)(x_in + 8);
                    sg[c][r] = moe_nvfp4_acc8(sg[c][r], scg, gl, gh, xl, xh);
                    su[c][r] = moe_nvfp4_acc8(su[c][r], scu, ul, uh, xl, xh);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < MOE_GRP_COLS; c++) {
            if (c >= ncol) break;
            uint slot = slot_c[c];
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                uint row = row0 + (uint)r;
                float vg = simd_sum(sg[c][r]);
                float vu = simd_sum(su[c][r]);
                if (tiisg == 0 && row < (uint)a.n_out) {
                    if (a.has_bias == 1) {
                        vg += gbias[(ulong)ex * a.n_out + row];
                        vu += ubias[(ulong)ex * a.n_out + row];
                    } else if (a.has_bias == 2) {
                        float esc = gbias[ex];
                        vg *= esc;
                        vu *= esc;
                    }
                    y[(ulong)slot * a.ys + row] = (a.act == 3) ? moe_ink2_swiglu(vg, vu, ubias[0], ubias[1])
                                                               : moe_apply_act(vg, vu, a.act);
                }
            }
        }
    }
}

#define MOE_IQ_MVG_GRP_PAIR(SUFFIX, BS, DEC) \
kernel void k_moe_mvg_grp_##SUFFIX(device const uchar *wb        [[buffer(0)]], \
                                   device const float *x         [[buffer(1)]], \
                                   device float       *y         [[buffer(2)]], \
                                   constant moe_args  &a         [[buffer(3)]], \
                                   device const int   *eoff      [[buffer(4)]], \
                                   device const int   *colmap    [[buffer(5)]], \
                                   device const float *bias      [[buffer(6)]], \
                                   device const int   *active_ex [[buffer(7)]], \
                                   uint  sgitg [[simdgroup_index_in_threadgroup]], \
                                   uint  tiisg [[thread_index_in_simdgroup]], \
                                   uint3 tgpig [[threadgroup_position_in_grid]], \
                                   uint3 ntg   [[threads_per_threadgroup]]) { \
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * MVG_NR; \
    if (row0 >= (uint)a.n_out) return; \
    int act_idx = (int)tgpig.y; \
    if (act_idx >= active_ex[0]) return; \
    int ex = active_ex[1 + act_idx]; \
    int e0 = eoff[ex], cnt_all = eoff[ex + 1] - e0; \
    if (cnt_all <= 0) return; \
    device const uchar *wbase = wb + a.w_off + (ulong)ex * a.estride; \
    int nb = a.n_in / 256, ix = (int)(tiisg >> 4), tid = (int)(tiisg & 15), ib = tid >> 1, l0 = (tid & 1) * 2; \
    if (cnt_all == 1) { \
        uint slot = (uint)colmap[e0]; \
        uint xrow = a.slots_per_token ? slot / (uint)a.slots_per_token : slot; \
        device const float *x_in = x + (ulong)xrow * a.xs; \
        float s[MVG_NR] = {0, 0, 0, 0}; \
        for (int b = ix; b < nb; b += 2) { \
            device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 256 + tid * 16); \
            float4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3]; \
            for (int r = 0; r < MVG_NR; r++) { \
                uint row = row0 + (uint)r; if (row >= (uint)a.n_out) break; \
                device const uchar *blk = wbase + ((ulong)row * nb + b) * BS; \
                float w0[8], w1[8]; DEC(blk, ib, l0, w0); DEC(blk, ib, l0 + 1, w1); \
                s[r] = moe_iq_acc16(s[r], float4(w0[0], w0[1], w0[2], w0[3]), float4(w0[4], w0[5], w0[6], w0[7]), \
                                    float4(w1[0], w1[1], w1[2], w1[3]), float4(w1[4], w1[5], w1[6], w1[7]), \
                                    xv0, xv1, xv2, xv3); \
            } \
        } \
        for (int r = 0; r < MVG_NR; r++) { \
            uint row = row0 + (uint)r; \
            float v = simd_sum(s[r]); \
            if (tiisg == 0 && row < (uint)a.n_out) { \
                if (a.has_bias == 1) v += bias[(ulong)ex * a.bias_stride + row]; \
                else if (a.has_bias == 2) v *= bias[ex]; \
                y[(ulong)slot * a.ys + row] = v; \
            } \
        } \
        return; \
    } \
    for (int base_c = 0; base_c < cnt_all; base_c += MOE_GRP_COLS) { \
        int ncol = min(MOE_GRP_COLS, cnt_all - base_c); \
        uint slot_c[MOE_GRP_COLS], xrow_c[MOE_GRP_COLS]; \
        float s[MOE_GRP_COLS][MVG_NR]; \
        _Pragma("unroll") \
        for (int c = 0; c < MOE_GRP_COLS; c++) { \
            uint sl = c < ncol ? (uint)colmap[e0 + base_c + c] : 0u; \
            slot_c[c] = sl; \
            xrow_c[c] = a.slots_per_token ? sl / (uint)a.slots_per_token : sl; \
            _Pragma("unroll") \
            for (int r = 0; r < MVG_NR; r++) s[c][r] = 0.0f; \
        } \
        for (int b = ix; b < nb; b += 2) { \
            for (int r = 0; r < MVG_NR; r++) { \
                uint row = row0 + (uint)r; \
                if (row >= (uint)a.n_out) break; \
                device const uchar *blk = wbase + ((ulong)row * nb + b) * BS; \
                float w0[8], w1[8]; DEC(blk, ib, l0, w0); DEC(blk, ib, l0 + 1, w1); \
                float4 w0a = float4(w0[0], w0[1], w0[2], w0[3]), w0b = float4(w0[4], w0[5], w0[6], w0[7]); \
                float4 w1a = float4(w1[0], w1[1], w1[2], w1[3]), w1b = float4(w1[4], w1[5], w1[6], w1[7]); \
                _Pragma("unroll") \
                for (int c = 0; c < MOE_GRP_COLS; c++) { \
                    if (c >= ncol) break; \
                    device const packed_float4 *xp = (device const packed_float4 *)(x + (ulong)xrow_c[c] * a.xs + b * 256 + tid * 16); \
                    s[c][r] = moe_iq_acc16(s[c][r], w0a, w0b, w1a, w1b, xp[0], xp[1], xp[2], xp[3]); \
                } \
            } \
        } \
        _Pragma("unroll") \
        for (int c = 0; c < MOE_GRP_COLS; c++) { \
            if (c >= ncol) break; \
            uint slot = slot_c[c]; \
            _Pragma("unroll") \
            for (int r = 0; r < MVG_NR; r++) { \
                uint row = row0 + (uint)r; \
                float v = simd_sum(s[c][r]); \
                if (tiisg == 0 && row < (uint)a.n_out) { \
                    if (a.has_bias == 1) v += bias[(ulong)ex * a.bias_stride + row]; \
                    else if (a.has_bias == 2) v *= bias[ex]; \
                    y[(ulong)slot * a.ys + row] = v; \
                } \
            } \
        } \
    } \
} \
kernel void k_moe_guag_grp_##SUFFIX(device const uchar *wb        [[buffer(0)]], \
                                    device const float *x         [[buffer(1)]], \
                                    device float       *y         [[buffer(2)]], \
                                    constant moe_gua_args &a      [[buffer(3)]], \
                                    device const int   *eoff      [[buffer(4)]], \
                                    device const int   *colmap    [[buffer(5)]], \
                                    device const float *gbias     [[buffer(6)]], \
                                    device const float *ubias     [[buffer(7)]], \
                                    device const int   *active_ex [[buffer(8)]], \
                                    uint  sgitg [[simdgroup_index_in_threadgroup]], \
                                    uint  tiisg [[thread_index_in_simdgroup]], \
                                    uint3 tgpig [[threadgroup_position_in_grid]], \
                                    uint3 ntg   [[threads_per_threadgroup]]) { \
    uint row0 = (tgpig.x * (ntg.x / 32) + sgitg) * 2u; \
    if (row0 >= (uint)a.n_out) return; \
    int act_idx = (int)tgpig.y; \
    if (act_idx >= active_ex[0]) return; \
    int ex = active_ex[1 + act_idx]; \
    int e0 = eoff[ex], cnt_all = eoff[ex + 1] - e0; \
    if (cnt_all <= 0) return; \
    device const uchar *gbase = wb + a.g_off + (ulong)ex * a.estride_g; \
    device const uchar *ubase = wb + a.u_off + (ulong)ex * a.estride_u; \
    int nb = a.n_in / 256, ix = (int)(tiisg >> 4), tid = (int)(tiisg & 15), ib = tid >> 1, l0 = (tid & 1) * 2; \
    if (cnt_all == 1) { \
        uint slot = (uint)colmap[e0]; \
        uint xrow = a.slots_per_token ? slot / (uint)a.slots_per_token : slot; \
        device const float *x_in = x + (ulong)xrow * a.xs; \
        float sg[2] = {0, 0}, su[2] = {0, 0}; \
        for (int b = ix; b < nb; b += 2) { \
            device const packed_float4 *xp = (device const packed_float4 *)(x_in + b * 256 + tid * 16); \
            float4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3]; \
            for (int r = 0; r < 2; r++) { \
                uint row = row0 + (uint)r; if (row >= (uint)a.n_out) break; \
                float w0[8], w1[8]; \
                device const uchar *gblk = gbase + ((ulong)row * nb + b) * BS; \
                DEC(gblk, ib, l0, w0); DEC(gblk, ib, l0 + 1, w1); \
                sg[r] = moe_iq_acc16(sg[r], float4(w0[0], w0[1], w0[2], w0[3]), float4(w0[4], w0[5], w0[6], w0[7]), \
                                     float4(w1[0], w1[1], w1[2], w1[3]), float4(w1[4], w1[5], w1[6], w1[7]), \
                                     xv0, xv1, xv2, xv3); \
                device const uchar *ublk = ubase + ((ulong)row * nb + b) * BS; \
                DEC(ublk, ib, l0, w0); DEC(ublk, ib, l0 + 1, w1); \
                su[r] = moe_iq_acc16(su[r], float4(w0[0], w0[1], w0[2], w0[3]), float4(w0[4], w0[5], w0[6], w0[7]), \
                                     float4(w1[0], w1[1], w1[2], w1[3]), float4(w1[4], w1[5], w1[6], w1[7]), \
                                     xv0, xv1, xv2, xv3); \
            } \
        } \
        for (int r = 0; r < 2; r++) { \
            uint row = row0 + (uint)r; \
            float vg = simd_sum(sg[r]), vu = simd_sum(su[r]); \
            if (tiisg == 0 && row < (uint)a.n_out) { \
                if (a.has_bias == 1) { \
                    vg += gbias[(ulong)ex * a.n_out + row]; \
                    vu += ubias[(ulong)ex * a.n_out + row]; \
                } else if (a.has_bias == 2) { \
                    float esc = gbias[ex]; \
                    vg *= esc; \
                    vu *= esc; \
                } \
                y[(ulong)slot * a.ys + row] = (a.act == 3) ? moe_ink2_swiglu(vg, vu, ubias[0], ubias[1]) \
                                                           : moe_apply_act(vg, vu, a.act); \
            } \
        } \
        return; \
    } \
    for (int base_c = 0; base_c < cnt_all; base_c += MOE_GRP_COLS) { \
        int ncol = min(MOE_GRP_COLS, cnt_all - base_c); \
        uint slot_c[MOE_GRP_COLS], xrow_c[MOE_GRP_COLS]; \
        float sg[MOE_GRP_COLS][2], su[MOE_GRP_COLS][2]; \
        _Pragma("unroll") \
        for (int c = 0; c < MOE_GRP_COLS; c++) { \
            uint sl = c < ncol ? (uint)colmap[e0 + base_c + c] : 0u; \
            slot_c[c] = sl; \
            xrow_c[c] = a.slots_per_token ? sl / (uint)a.slots_per_token : sl; \
            sg[c][0] = 0; sg[c][1] = 0; su[c][0] = 0; su[c][1] = 0; \
        } \
        for (int b = ix; b < nb; b += 2) { \
            for (int r = 0; r < 2; r++) { \
                uint row = row0 + (uint)r; \
                if (row >= (uint)a.n_out) break; \
                float w0[8], w1[8]; \
                device const uchar *gblk = gbase + ((ulong)row * nb + b) * BS; \
                DEC(gblk, ib, l0, w0); DEC(gblk, ib, l0 + 1, w1); \
                float4 w0a = float4(w0[0], w0[1], w0[2], w0[3]), w0b = float4(w0[4], w0[5], w0[6], w0[7]); \
                float4 w1a = float4(w1[0], w1[1], w1[2], w1[3]), w1b = float4(w1[4], w1[5], w1[6], w1[7]); \
                _Pragma("unroll") \
                for (int c = 0; c < MOE_GRP_COLS; c++) { \
                    if (c >= ncol) break; \
                    device const packed_float4 *xp = (device const packed_float4 *)(x + (ulong)xrow_c[c] * a.xs + b * 256 + tid * 16); \
                    sg[c][r] = moe_iq_acc16(sg[c][r], w0a, w0b, w1a, w1b, xp[0], xp[1], xp[2], xp[3]); \
                } \
                device const uchar *ublk = ubase + ((ulong)row * nb + b) * BS; \
                DEC(ublk, ib, l0, w0); DEC(ublk, ib, l0 + 1, w1); \
                w0a = float4(w0[0], w0[1], w0[2], w0[3]); w0b = float4(w0[4], w0[5], w0[6], w0[7]); \
                w1a = float4(w1[0], w1[1], w1[2], w1[3]); w1b = float4(w1[4], w1[5], w1[6], w1[7]); \
                _Pragma("unroll") \
                for (int c = 0; c < MOE_GRP_COLS; c++) { \
                    if (c >= ncol) break; \
                    device const packed_float4 *xp = (device const packed_float4 *)(x + (ulong)xrow_c[c] * a.xs + b * 256 + tid * 16); \
                    su[c][r] = moe_iq_acc16(su[c][r], w0a, w0b, w1a, w1b, xp[0], xp[1], xp[2], xp[3]); \
                } \
            } \
        } \
        _Pragma("unroll") \
        for (int c = 0; c < MOE_GRP_COLS; c++) { \
            if (c >= ncol) break; \
            uint slot = slot_c[c]; \
            _Pragma("unroll") \
            for (int r = 0; r < 2; r++) { \
                uint row = row0 + (uint)r; \
                float vg = simd_sum(sg[c][r]); \
                float vu = simd_sum(su[c][r]); \
                if (tiisg == 0 && row < (uint)a.n_out) { \
                    if (a.has_bias == 1) { \
                        vg += gbias[(ulong)ex * a.n_out + row]; \
                        vu += ubias[(ulong)ex * a.n_out + row]; \
                    } else if (a.has_bias == 2) { \
                        float esc = gbias[ex]; \
                        vg *= esc; \
                        vu *= esc; \
                    } \
                    y[(ulong)slot * a.ys + row] = (a.act == 3) ? moe_ink2_swiglu(vg, vu, ubias[0], ubias[1]) \
                                                               : moe_apply_act(vg, vu, a.act); \
                } \
            } \
        } \
    } \
}
MOE_IQ_MVG_GRP_PAIR(iq3_xxs, 98,  iq3xxs_dec8)
MOE_IQ_MVG_GRP_PAIR(iq3_s,   110, iq3s_dec8)

#define MOE_ROW_BF16(BASE, ACC) do { \
    ushort4 w4 = ((device const packed_ushort4 *)(BASE))[(ulong)row * n4 + i4]; \
    float4 wf = as_type<float4>(uint4(w4) << 16); \
    float4 prod = wf * xv; \
    (ACC) += (prod.x + prod.y) + (prod.z + prod.w); \
} while (0)
MOE_MVG_PAIR(bf16,
    ({ int n4 = a.n_in >> 2;
      for (int i4 = (int)tiisg; i4 < n4; i4 += 32) {
          float4 xv = ((device const packed_float4 *)x_in)[i4];
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_BF16(wbase, s[r]); }
      } }),
    ({ int n4 = a.n_in >> 2;
      for (int i4 = (int)tiisg; i4 < n4; i4 += 32) {
          float4 xv = ((device const packed_float4 *)x_in)[i4];
          for (int r = 0; r < MVG_NR; r++) { uint row = row0 + r; if (row >= (uint)a.n_out) break; MOE_ROW_BF16(gbase, sg[r]); MOE_ROW_BF16(ubase, su[r]); }
      } }))

kernel void k_moe_sum(device float       *out    [[buffer(0)]],
                      device const float *eout   [[buffer(1)]],
                      device const float *selw   [[buffer(2)]],
                      device const float *dscale [[buffer(3)]],
                      device const int   *sel    [[buffer(4)]],
                      constant int       &n      [[buffer(5)]],
                      constant int       &nslots [[buffer(6)]],
                      constant int       &es     [[buffer(7)]],
                      constant int       &has_dscale [[buffer(8)]],
                      constant int       &tokens [[buffer(9)]],
                      constant int       &out_stride [[buffer(10)]],
                      constant int       &fuse_add   [[buffer(11)]],
                      uint2 gid [[thread_position_in_grid]]) {
    int i = gid.x, token = gid.y;
    if ((int)i >= n) return;
    if (token >= tokens) return;
    int slot0 = token * nslots;
    float s = 0.0f;
    for (int slot = 0; slot < nslots; slot++) {
        int si = slot0 + slot;
        int ex = sel[si];
        if (ex < 0) continue;
        float w = selw[si] * (has_dscale ? dscale[ex] : 1.0f);
        s += w * eout[(ulong)si * es + i];
    }
    // Decode fusion F5: the post-FFN residual add folded into the expert
    // sum — out IS the residual stream and x[i] + s is character for
    // character what k_add computed from the stored sum. One fewer
    // dispatch per layer; byte identity is the gate, as ever.
    device float *o = out + (ulong)token * out_stride + i;
    *o = fuse_add ? *o + s : s;
}

kernel void k_moe_sum_sh(device float       *out    [[buffer(0)]],
                         device const float *eout   [[buffer(1)]],
                         device const float *selw   [[buffer(2)]],
                         device const float *dscale [[buffer(3)]],
                         device const int   *sel    [[buffer(4)]],
                         device const float *sh     [[buffer(5)]],
                         constant int       &n      [[buffer(6)]],
                         constant int       &nslots [[buffer(7)]],
                         constant int       &es     [[buffer(8)]],
                         constant int       &has_dscale [[buffer(9)]],
                         constant int       &tokens [[buffer(10)]],
                         constant int       &out_stride [[buffer(11)]],
                         constant int       &fuse_add   [[buffer(12)]],
                         uint2 gid [[thread_position_in_grid]]) {
    int i = gid.x, token = gid.y;
    if (i >= n || token >= tokens) return;
    int slot0 = token * nslots;
    float s = 0.0f;
    for (int slot = 0; slot < nslots; slot++) {
        int si = slot0 + slot;
        int ex = sel[si];
        if (ex < 0) continue;
        float w = selw[si] * (has_dscale ? dscale[ex] : 1.0f);
        s += w * eout[(ulong)si * es + i];
    }
    device float *o = out + (ulong)token * out_stride + i;
    float v = fuse_add ? *o + s : s;
    *o = v + sh[(ulong)token * n + i];
}

// ---- qwen35 Gated DeltaNet (R4.10) ------------------------------------------
// The recurrent mixer of a Qwen3.5 linear-attention layer, the ops of
// model.c's qwen35_linear between its projections and ssm_out: the causal
// depthwise conv over the persistent window and its silu (k_dn_conv), the
// window's slide (k_dn_ring), the q/k L2 norms (k_dn_l2norm), the recurrence
// (k_dn_recur) and the gated output norm (k_dn_gnorm). The state lives in a
// buffer the host also reads (unified memory), laid out as the CPU's:
// [layer][head][value row j][key column i]. The recurrence's lane layout (one
// simdgroup per value row, the row's key columns across the lanes, simd_sum
// for both dot products) is ported from ggml-metal's kernel_gated_delta_net
// (llama.cpp 0ec4027, MIT, NOTICE). Every reduction here sums in another order
// than the CPU's sequential loops, so the gate is test-gpu-identity's
// tolerance, not byte identity.
struct dn_args {
    int n;            // columns (tokens) in this forward
    int convdim;      // conv channels: q, k (keydim each) and v (inner)
    int histn;        // window rows (conv_kernel - 1)
    int K;            // conv taps
    int in_stride;    // floats between columns of the projection buffer
    int sk, ng, nh, hv, keydim, inner;
    float l2_eps, rms_eps;
    int gate_sigmoid; // 1: qwen4exp sigmoid output gate; 0: qwen35 silu gate
    int z_stride;     // 0 => inner; >0 => stride between columns of z
    int ba_stride;    // 0 => nh;    >0 => stride between columns of braw/araw
};

// thread (c, b): channel c of column b, its taps over the window rows then
// the columns before it (an extended sequence [window, column 0 .. n-1]),
// the current input's tap first and the window's oldest to newest after, as
// the CPU sums them
kernel void k_dn_conv(device const float *in   [[buffer(0)]],
                      device const float *ring [[buffer(1)]],
                      device const float *w    [[buffer(2)]],
                      device float       *out  [[buffer(3)]],
                      constant dn_args   &a    [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    int c = (int)gid.x, b = (int)gid.y;
    if (c >= a.convdim || b >= a.n) return;
    device const float *wc = w + (ulong)c * a.K;
    float sum = wc[a.histn] * in[(ulong)b * a.in_stride + c];
    for (int k = 0; k < a.histn; k++) {
        int e = b + k;
        float v = e < a.histn ? ring[(ulong)e * a.convdim + c]
                              : in[(ulong)(e - a.histn) * a.in_stride + c];
        sum += wc[k] * v;
    }
    out[(ulong)b * a.convdim + c] = act_silu(sum);
}

// thread c: the window after the n columns, the last histn rows of the
// extended sequence; read whole before any row is written
kernel void k_dn_ring(device const float *in   [[buffer(0)]],
                      device float       *ring [[buffer(1)]],
                      constant dn_args   &a    [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    int c = (int)gid;
    if (c >= a.convdim) return;
    float keep[8];
    for (int k = 0; k < a.histn; k++) {
        int e = a.n + k;
        keep[k] = e < a.histn ? ring[(ulong)e * a.convdim + c]
                              : in[(ulong)(e - a.histn) * a.in_stride + c];
    }
    for (int k = 0; k < a.histn; k++) ring[(ulong)k * a.convdim + c] = keep[k];
}

// one simdgroup per (vector, column): vectors 0..ng-1 are the q groups,
// ng..2ng-1 the k groups, each sk long, normed in place as x / sqrt(eps + |x|^2)
kernel void k_dn_l2norm(device float     *x [[buffer(0)]],
                        constant dn_args &a [[buffer(1)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    device float *v = x + (ulong)tg.y * a.convdim + (ulong)tg.x * a.sk;
    float s = 0.0f;
    for (int j = lane; j < a.sk; j += 32) s += v[j] * v[j];
    s = simd_sum(s);
    float r = 1.0f / sqrt(a.l2_eps + s);
    for (int j = lane; j < a.sk; j += 32) v[j] *= r;
}

// Fused decode (n == 1, sk == 128) causal conv + window slide + q/k L2 norm:
// 0-ULP byte-identical to k_dn_conv + k_dn_ring + k_dn_l2norm in 1 launch.
kernel void k_dn_conv_ring_l2(device const float *in   [[buffer(0)]],
                              device float       *ring [[buffer(1)]],
                              device const float *w    [[buffer(2)]],
                              device float       *out  [[buffer(3)]],
                              constant dn_args   &a    [[buffer(4)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint sgitg [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]]) {
    int g = (int)tgpig * 4 + (int)sgitg;
    int base_c = g * 128;
    if (base_c >= a.convdim) return;
    float val[4];
    for (int t = 0; t < 4; t++) {
        int c = base_c + (int)lane + t * 32;
        device const float *wc = w + (ulong)c * a.K;
        float cur = in[c];
        float sum = wc[a.histn] * cur;
        float rprev[8];
        for (int k = 0; k < a.histn; k++) {
            float rk = ring[(ulong)k * a.convdim + c];
            rprev[k] = rk;
            sum += wc[k] * rk;
        }
        if (a.histn > 0) {
            for (int k = 0; k < a.histn - 1; k++)
                ring[(ulong)k * a.convdim + c] = rprev[k + 1];
            ring[(ulong)(a.histn - 1) * a.convdim + c] = cur;
        }
        val[t] = act_silu(sum);
    }
    if (g < 2 * a.ng) {
        float s = 0.0f;
        for (int t = 0; t < 4; t++) s += val[t] * val[t];
        s = simd_sum(s);
        float r = 1.0f / sqrt(a.l2_eps + s);
        for (int t = 0; t < 4; t++) val[t] *= r;
    }
    for (int t = 0; t < 4; t++)
        out[base_c + (int)lane + t * 32] = val[t];
}

// log(1 + e^a) without losing the small end, as the CPU's log1pf keeps it
static inline float dn_softplus(float x) {
    if (x > 20.0f) return x;
    float e = exp(x);
    return e < 1e-4f ? e - 0.5f * e * e : log(1.0f + e);
}

// one simdgroup per (value row j, head h): the row's key columns across the
// lanes (up to 8 a lane, so hv <= 256). Per column in order: beta and the
// decay from the raw projections, decay the row, predict, correct by the
// delta, read out against q. y gets the raw readout scaled by 1/sqrt(sk).
kernel void k_dn_recur(device const float *cv    [[buffer(0)]],
                       device const float *braw  [[buffer(1)]],
                       device const float *araw  [[buffer(2)]],
                       device const float *dt    [[buffer(3)]],
                       device const float *A     [[buffer(4)]],
                       device float       *state [[buffer(5)]],
                       device float       *y     [[buffer(6)]],
                       constant dn_args   &a     [[buffer(7)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    int j = (int)tg.x, h = (int)tg.y, hv = a.hv;
    if (j >= hv || h >= a.nh) return;
    device float *st = state + ((ulong)h * hv + j) * hv;
    float ls[8];
    for (int t = 0; t < 8; t++) {
        int i = lane + 32 * t;
        ls[t] = i < hv ? st[i] : 0.0f;
    }
    int group = h % a.ng;
    int bas = a.ba_stride > 0 ? a.ba_stride : a.nh;
    float qscale = sqrt((float)a.sk);
    for (int b = 0; b < a.n; b++) {
        device const float *c = cv + (ulong)b * a.convdim;
        device const float *q = c + group * a.sk;
        device const float *k = c + a.keydim + group * a.sk;
        float v = c[2 * a.keydim + h * hv + j];
        float bt = braw[(ulong)b * bas + h];
        float beta = act_sigmoid(bt);
        float decay = exp(A[h] * dn_softplus(araw[(ulong)b * bas + h] + dt[h]));
        float pred = 0.0f;
        for (int t = 0; t < 8; t++) {
            int i = lane + 32 * t;
            if (i < hv) { ls[t] *= decay; pred += ls[t] * k[i]; }
        }
        pred = simd_sum(pred);
        float delta = (v - pred) * beta;
        float out = 0.0f;
        for (int t = 0; t < 8; t++) {
            int i = lane + 32 * t;
            if (i < hv) { ls[t] += delta * k[i]; out += ls[t] * q[i]; }
        }
        out = simd_sum(out);
        if (lane == 0) y[(ulong)b * a.inner + h * hv + j] = out / qscale;
    }
    for (int t = 0; t < 8; t++) {
        int i = lane + 32 * t;
        if (i < hv) st[i] = ls[t];
    }
}

// 4 value rows per simdgroup (16 value rows per 128-thread TG) for hv == 128,
// sk == 128: loads q, k and evaluates beta/decay once per 4 value rows,
// cutting q/k global reads and exp/log calls 4x and TG count 16x.
kernel void k_dn_recur4(device const float *cv    [[buffer(0)]],
                        device const float *braw  [[buffer(1)]],
                        device const float *araw  [[buffer(2)]],
                        device const float *dt    [[buffer(3)]],
                        device const float *A     [[buffer(4)]],
                        device float       *state [[buffer(5)]],
                        device float       *y     [[buffer(6)]],
                        constant dn_args   &a     [[buffer(7)]],
                        uint2 tg    [[threadgroup_position_in_grid]],
                        uint  sgitg [[simdgroup_index_in_threadgroup]],
                        uint  lane  [[thread_index_in_simdgroup]]) {
    int j0 = ((int)tg.x * 4 + (int)sgitg) * 4;
    int h  = (int)tg.y, hv = a.hv;
    if (j0 >= hv || h >= a.nh) return;
    float ls[4][4];
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        device float *st = state + ((ulong)h * (ulong)hv + (ulong)(j0 + r)) * (ulong)hv;
        #pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) ls[r][t] = st[lane + 32 * t];
    }
    int group = h % a.ng;
    int bas = a.ba_stride > 0 ? a.ba_stride : a.nh;
    float qscale = sqrt((float)a.sk);
    float dt_h = dt[h], A_h = A[h];
    for (int b = 0; b < a.n; b++) {
        device const float *c = cv + (ulong)b * (ulong)a.convdim;
        device const float *q = c + group * 128;
        device const float *k = c + a.keydim + group * 128;
        float q0 = q[lane], q1 = q[lane + 32], q2 = q[lane + 64], q3 = q[lane + 96];
        float k0 = k[lane], k1 = k[lane + 32], k2 = k[lane + 64], k3 = k[lane + 96];
        float beta  = act_sigmoid(braw[(ulong)b * (ulong)bas + (ulong)h]);
        float decay = exp(A_h * dn_softplus(araw[(ulong)b * (ulong)bas + (ulong)h] + dt_h));
        device const float *vp = c + 2 * a.keydim + h * hv + j0;
        device float *yp = y + (ulong)b * (ulong)a.inner + h * hv + j0;
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            ls[r][0] *= decay; ls[r][1] *= decay; ls[r][2] *= decay; ls[r][3] *= decay;
            float pred = simd_sum(ls[r][0] * k0 + ls[r][1] * k1 + ls[r][2] * k2 + ls[r][3] * k3);
            float delta = (vp[r] - pred) * beta;
            ls[r][0] += delta * k0; ls[r][1] += delta * k1; ls[r][2] += delta * k2; ls[r][3] += delta * k3;
            float out = simd_sum(ls[r][0] * q0 + ls[r][1] * q1 + ls[r][2] * q2 + ls[r][3] * q3);
            if (lane == 0) yp[r] = out / qscale;
        }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        device float *st = state + ((ulong)h * (ulong)hv + (ulong)(j0 + r)) * (ulong)hv;
        #pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) st[lane + 32 * t] = ls[r][t];
    }
}

struct dn_keep_args {
    ulong row_stride;
    ulong slot_off;
};

// Speculative verify per-row conv window checkpoint: before k_dn_ring overwrites
// the persistent ring, file row b's post-step conv window [histn][convdim].
kernel void k_dn_conv_keep(device const float  *in        [[buffer(0)]],
                           device const float  *ring      [[buffer(1)]],
                           device float        *conv_keep [[buffer(2)]],
                           constant dn_args    &a         [[buffer(3)]],
                           constant dn_keep_args &ka      [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    int c = (int)gid.x, b = (int)gid.y;
    if (c >= a.convdim || b >= a.n || a.histn <= 0) return;
    device float *dst = conv_keep + (ulong)b * ka.row_stride + ka.slot_off;
    for (int k = 0; k < a.histn; k++) {
        int e = (b + 1) + k;
        float v = e < a.histn ? ring[(ulong)e * (ulong)a.convdim + (ulong)c]
                              : in[(ulong)(e - a.histn) * (ulong)a.in_stride + (ulong)c];
        dst[(ulong)k * (ulong)a.convdim + (ulong)c] = v;
    }
}

// Speculative verify twin of k_dn_recur4: identical register recurrence per step b,
// additionally filing each row b's post-step DeltaNet state for O(1) rollback.
kernel void k_dn_recur4_keep(device const float  *cv         [[buffer(0)]],
                             device const float  *braw       [[buffer(1)]],
                             device const float  *araw       [[buffer(2)]],
                             device const float  *dt         [[buffer(3)]],
                             device const float  *A          [[buffer(4)]],
                             device float        *state      [[buffer(5)]],
                             device float        *y          [[buffer(6)]],
                             constant dn_args    &a          [[buffer(7)]],
                             device float        *state_keep [[buffer(8)]],
                             constant dn_keep_args &ka       [[buffer(9)]],
                             uint2 tg    [[threadgroup_position_in_grid]],
                             uint  sgitg [[simdgroup_index_in_threadgroup]],
                             uint  lane  [[thread_index_in_simdgroup]]) {
    int j0 = ((int)tg.x * 4 + (int)sgitg) * 4;
    int h  = (int)tg.y, hv = a.hv;
    if (j0 >= hv || h >= a.nh) return;
    float ls[4][4];
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        device float *st = state + ((ulong)h * (ulong)hv + (ulong)(j0 + r)) * (ulong)hv;
        #pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) ls[r][t] = st[lane + 32 * t];
    }
    int group = h % a.ng;
    int bas = a.ba_stride > 0 ? a.ba_stride : a.nh;
    float qscale = sqrt((float)a.sk);
    float dt_h = dt[h], A_h = A[h];
    for (int b = 0; b < a.n; b++) {
        device const float *c = cv + (ulong)b * (ulong)a.convdim;
        device const float *q = c + group * 128;
        device const float *k = c + a.keydim + group * 128;
        float q0 = q[lane], q1 = q[lane + 32], q2 = q[lane + 64], q3 = q[lane + 96];
        float k0 = k[lane], k1 = k[lane + 32], k2 = k[lane + 64], k3 = k[lane + 96];
        float beta  = act_sigmoid(braw[(ulong)b * (ulong)bas + (ulong)h]);
        float decay = exp(A_h * dn_softplus(araw[(ulong)b * (ulong)bas + (ulong)h] + dt_h));
        device const float *vp = c + 2 * a.keydim + h * hv + j0;
        device float *yp = y + (ulong)b * (ulong)a.inner + h * hv + j0;
        device float *skp = state_keep + (ulong)b * ka.row_stride + ka.slot_off;
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            ls[r][0] *= decay; ls[r][1] *= decay; ls[r][2] *= decay; ls[r][3] *= decay;
            float pred = simd_sum(ls[r][0] * k0 + ls[r][1] * k1 + ls[r][2] * k2 + ls[r][3] * k3);
            float delta = (vp[r] - pred) * beta;
            ls[r][0] += delta * k0; ls[r][1] += delta * k1; ls[r][2] += delta * k2; ls[r][3] += delta * k3;
            float out = simd_sum(ls[r][0] * q0 + ls[r][1] * q1 + ls[r][2] * q2 + ls[r][3] * q3);
            if (lane == 0) yp[r] = out / qscale;
            device float *dst = skp + ((ulong)h * (ulong)hv + (ulong)(j0 + r)) * (ulong)hv;
            #pragma clang loop unroll(full)
            for (int t = 0; t < 4; t++) dst[lane + 32 * t] = ls[r][t];
        }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        device float *st = state + ((ulong)h * (ulong)hv + (ulong)(j0 + r)) * (ulong)hv;
        #pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) st[lane + 32 * t] = ls[r][t];
    }
}

// one simdgroup per (head, column): y's head slice RMS-normed by the shared
// hv-wide weight, then gated by silu(z), in place
kernel void k_dn_gnorm(device float       *y [[buffer(0)]],
                       device const float *z [[buffer(1)]],
                       device const float *w [[buffer(2)]],
                       constant dn_args   &a [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    int zs = a.z_stride > 0 ? a.z_stride : a.inner;
    device float *yh = y + (ulong)tg.y * a.inner + (ulong)tg.x * a.hv;
    device const float *zh = z + (ulong)tg.y * zs + (ulong)tg.x * a.hv;
    float s = 0.0f;
    for (int j = lane; j < a.hv; j += 32) s += yh[j] * yh[j];
    s = simd_sum(s);
    float r = 1.0f / sqrt(s / a.hv + a.rms_eps);
    for (int j = lane; j < a.hv; j += 32) {
        float zz = zh[j];
        float g = a.gate_sigmoid ? act_sigmoid(zz) : act_silu(zz);
        yh[j] = yh[j] * r * w[j] * g;
    }
}

// qwen35 attention: Q and the output gate share one projection, interleaved
// per head ([q head 0 | gate head 0 | q head 1 | ...]); thread (i, b) moves
// element i of column b's Q and of its gate to their own buffers
kernel void k_q35_split(device const float *src  [[buffer(0)]],
                        device float       *q    [[buffer(1)]],
                        device float       *gate [[buffer(2)]],
                        constant int       &q_dim [[buffer(3)]],
                        constant int       &hd    [[buffer(4)]],
                        constant int       &q_stride [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    int i = (int)gid.x, b = (int)gid.y;
    if (i >= q_dim) return;
    int h = i / hd, d = i - h * hd;
    device const float *s = src + (ulong)b * 2 * q_dim + (ulong)h * 2 * hd + d;
    q[(ulong)b * q_stride + i] = s[0];
    gate[(ulong)b * q_stride + i] = s[hd];
}

// ---- Mamba-2 hybrids (granitehybrid, nemotron_h) (R4.10) ---------------------
// model.c's mamba2_ssd_core_serial between in_proj and out_proj: the causal
// conv with its bias and silu (k_m2_conv; the window's slide is k_dn_ring's),
// the selective scan with the D skip (k_m2_scan) and the silu(z) gate with
// the grouped RMS norm (k_m2_gnorm). The projection column is
// [z (inner) | xBC (conv_dim) | dt (nh)], d_in_proj floats; the state is the
// CPU's [layer][head][head_dim row p][d_state j]. Heads map to groups
// contiguously (h / (nh / ng)), as repeat_interleave does. Reductions sum in
// another order than the CPU's loops: the gate is test-gpu-identity's.
struct m2_args {
    int n;            // columns in this forward
    int conv_dim, histn, K;
    int d_in_proj;    // floats between projection columns
    int inner, ng, nh, hd, ds;
    float rms_eps;
};

// thread (c, b): conv channel c of column b; the bias and the current input's
// tap first, then the window's taps oldest to newest, as the CPU sums them
kernel void k_m2_conv(device const float *proj [[buffer(0)]],
                      device const float *ring [[buffer(1)]],
                      device const float *w    [[buffer(2)]],
                      device const float *bias [[buffer(3)]],
                      device float       *out  [[buffer(4)]],
                      constant m2_args   &a    [[buffer(5)]],
                      uint2 gid [[thread_position_in_grid]]) {
    int c = (int)gid.x, b = (int)gid.y;
    if (c >= a.conv_dim || b >= a.n) return;
    device const float *in = proj + a.inner;           // xBC within a column
    device const float *wc = w + (ulong)c * a.K;
    float sum = bias[c] + wc[a.histn] * in[(ulong)b * a.d_in_proj + c];
    for (int k = 0; k < a.histn; k++) {
        int e = b + k;
        float v = e < a.histn ? ring[(ulong)e * a.conv_dim + c]
                              : in[(ulong)(e - a.histn) * a.d_in_proj + c];
        sum += wc[k] * v;
    }
    out[(ulong)b * a.conv_dim + c] = act_silu(sum);
}

// R3.42: LFM2's short convolution (model.c lfm2_shortconv), a FIR over the
// extended sequence [window, column 0 .. n-1] of B*x: no bias, no activation,
// the result gated by C. The projection column is [B | C | x], E each.
struct lf_args {
    int n;            // columns in this forward
    int E;            // channels (the hidden width)
    int histn, K;     // window rows (conv_kernel - 1), taps
    int stride;       // floats between projection columns (3E)
};

// thread (c, b): channel c of column b. The window's taps oldest to newest,
// then the current input's, as the CPU sums them (from 0, in that order);
// y = C * sum
kernel void k_lfm2_conv(device const float *proj [[buffer(0)]],
                        device const float *ring [[buffer(1)]],
                        device const float *w    [[buffer(2)]],
                        device float       *y    [[buffer(3)]],
                        constant lf_args   &a    [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
    int c = (int)gid.x, b = (int)gid.y;
    if (c >= a.E || b >= a.n) return;
    device const float *wc = w + (ulong)c * a.K;
    float sum = 0.0f;
    for (int k = 0; k < a.histn; k++) {
        int e = b + k;
        float v;
        if (e < a.histn) v = ring[(ulong)e * a.E + c];
        else {
            device const float *col = proj + (ulong)(e - a.histn) * a.stride;
            v = col[c] * col[2 * a.E + c];
        }
        sum += wc[k] * v;
    }
    device const float *cur = proj + (ulong)b * a.stride;
    sum += wc[a.histn] * (cur[c] * cur[2 * a.E + c]);
    y[(ulong)b * a.E + c] = cur[a.E + c] * sum;
}

// thread c: the window after the n columns, the last histn rows of the
// extended sequence of B*x; read whole before any row is written
kernel void k_lfm2_ring(device const float *proj [[buffer(0)]],
                        device float       *ring [[buffer(1)]],
                        constant lf_args   &a    [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    int c = (int)gid;
    if (c >= a.E) return;
    float keep[8];
    for (int k = 0; k < a.histn; k++) {
        int e = a.n + k;
        if (e < a.histn) keep[k] = ring[(ulong)e * a.E + c];
        else {
            device const float *col = proj + (ulong)(e - a.histn) * a.stride;
            keep[k] = col[c] * col[2 * a.E + c];
        }
    }
    for (int k = 0; k < a.histn; k++) ring[(ulong)k * a.E + c] = keep[k];
}

// one simdgroup per (head row p, head h): the row's d_state entries across
// the lanes (up to 8 a lane, so ds <= 256). Per column in order:
// dt = softplus(dt_raw + dt_bias), the state decays by exp(dt * A) and takes
// B * x * dt, and y = C . state + D * x
kernel void k_m2_scan(device const float *xbc   [[buffer(0)]],
                      device const float *proj  [[buffer(1)]],
                      device const float *dtb   [[buffer(2)]],
                      device const float *A     [[buffer(3)]],
                      device const float *D     [[buffer(4)]],
                      device float       *state [[buffer(5)]],
                      device float       *y     [[buffer(6)]],
                      constant m2_args   &a     [[buffer(7)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    int p = (int)tg.x, h = (int)tg.y, ds = a.ds;
    if (p >= a.hd || h >= a.nh) return;
    device float *sp = state + ((ulong)h * a.hd + p) * ds;
    float s[8];
    for (int t = 0; t < 8; t++) {
        int j = lane + 32 * t;
        s[t] = j < ds ? sp[j] : 0.0f;
    }
    int g = h / (a.nh / a.ng);
    for (int b = 0; b < a.n; b++) {
        device const float *xc = xbc + (ulong)b * a.conv_dim;
        device const float *Bg = xc + a.inner + g * ds;
        device const float *Cg = xc + a.inner + a.ng * ds + g * ds;
        float dr = proj[(ulong)b * a.d_in_proj + a.inner + a.conv_dim + h] + dtb[h];
        float dt = dr > 20.0f ? dr : log(1.0f + exp(dr));
        float dA = exp(dt * A[h]);
        float x = xc[h * a.hd + p];
        float x_dt = x * dt;
        float sum = 0.0f;
        for (int t = 0; t < 8; t++) {
            int j = lane + 32 * t;
            if (j < ds) { s[t] = s[t] * dA + Bg[j] * x_dt; sum += s[t] * Cg[j]; }
        }
        sum = simd_sum(sum);
        if (lane == 0) y[(ulong)b * a.inner + h * a.hd + p] = sum + D[h] * x;
    }
    for (int t = 0; t < 8; t++) {
        int j = lane + 32 * t;
        if (j < ds) sp[j] = s[t];
    }
}

// one threadgroup of 256 per (group g, column b): y's group slice gated by
// silu(z), then RMS-normed over the group by its slice of the norm weight
kernel void k_m2_gnorm(device float       *y    [[buffer(0)]],
                       device const float *proj [[buffer(1)]],
                       device const float *w    [[buffer(2)]],
                       constant m2_args   &a    [[buffer(3)]],
                       uint2 tg  [[threadgroup_position_in_grid]],
                       uint  tid [[thread_index_in_threadgroup]],
                       uint  lane [[thread_index_in_simdgroup]],
                       uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    int per_g = a.inner / a.ng;
    ulong off = (ulong)tg.x * per_g;
    device float *yg = y + (ulong)tg.y * a.inner + off;
    device const float *zg = proj + (ulong)tg.y * a.d_in_proj + off;   // z leads the column
    device const float *wg = w + off;
    float s = 0.0f;
    for (int i = tid; i < per_g; i += 256) {
        float zz = zg[i];
        float v = yg[i] * act_silu(zz);
        yg[i] = v;
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int k = 0; k < 8; k++) tot += part[k];
    float r = 1.0f / sqrt(tot / per_g + a.rms_eps);
    for (int i = tid; i < per_g; i += 256) yg[i] = yg[i] * r * wg[i];
}

// nemotron_h's gate-less MLP activation, in place: relu(x)^2, as the CPU's
// layer_dense_ffn squares the clamped value
kernel void k_relu2(device float *x [[buffer(0)]],
                    constant int &n [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) {
    if ((int)gid < n) {
        float r = x[gid] > 0.0f ? x[gid] : 0.0f;
        x[gid] = r * r;
    }
}

// expm1 for xIELU's negative branch, where Metal has none: exp(x) - 1 cancels
// near 0 and Apertus's alpha_n can be in the hundreds, so |x| < 1e-2 takes the
// series (its next term is under 1e-12) and the rest precise::exp.
static inline float xielu_expm1(float x) {
    if (fabs(x) < 1e-2f) return x + x * x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f)));
    return precise::exp(x) - 1.0f;
}

// Apertus's xIELU in place (model.h xielu), with one layer's EFFECTIVE
// parameters p = (alpha_n, alpha_p, beta, eps), as the loader keeps them:
//   x >  0 : alpha_p * x^2 + beta * x
//   x <= 0 : (expm1(min(x, eps)) - x) * alpha_n + beta * x
kernel void k_xielu(device float *x [[buffer(0)]],
                    constant int &n [[buffer(1)]],
                    constant float4 &p [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
    if ((int)gid < n) {
        float v = x[gid];
        if (v > 0.0f) {
            x[gid] = p.y * v * v + p.z * v;
        } else {
            float mn = v < p.w ? v : p.w;
            x[gid] = (xielu_expm1(mn) - v) * p.x + p.z * v;
        }
    }
}

// ---- deepseek2's multi-head latent attention on the Apple GPU (model.c mla_project / attn_output): the layout
// steps around the shared attention kernels. H heads, a latent of r, rope keys of rd, the publisher's head of qk
// (qn = qk - rd nope dims), a value width of vd, the device head width hd (the naive form's qk, the absorbed
// form's rd + r). Every element is the CPU's copy or its own short reduction, in the CPU loop's order.
struct mla_args { int n, H, r, rd, hd, qk, qn, vd, q_dim, kv_dim, xdim; };

// naive: the raw Q (src, rows kv_dim apart, each head [nope | pe]) laid out [pe | nope] into q
kernel void k_mla_q_naive(device const float *src [[buffer(0)]], device float *q [[buffer(1)]],
                          constant mla_args &a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const int i = (int)gid.x, b = (int)gid.y;
    if (i >= a.H * a.hd || b >= a.n) return;
    const int h = i / a.hd, d = i % a.hd, nope = a.hd - a.rd;
    device const float *s = src + (ulong)b * a.kv_dim + (ulong)h * a.hd;
    q[(ulong)b * a.q_dim + i] = d < a.rd ? s[nope + d] : s[d - a.rd];
}

// naive: K = [pe | k_nope] and V = [v | 0] per head, from the rope key (kva's last rd) and kv_b's output
kernel void k_mla_kv_naive(device const float *kva [[buffer(0)]], device const float *kvo [[buffer(1)]],
                           device float *k [[buffer(2)]], device float *v [[buffer(3)]],
                           constant mla_args &a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const int i = (int)gid.x, b = (int)gid.y;
    if (i >= a.H * a.hd || b >= a.n) return;
    const int h = i / a.hd, d = i % a.hd, nope = a.hd - a.rd, kvw = nope + a.vd;
    device const float *kv = kvo + (ulong)b * a.H * kvw + (ulong)h * kvw;
    k[(ulong)b * a.kv_dim + i] = d < a.rd ? kva[(ulong)b * (a.r + a.rd) + a.r + d] : kv[d - a.rd];
    v[(ulong)b * a.kv_dim + i] = d < a.vd ? kv[nope + d] : 0.0f;
}

// naive: the first vd of each head's output (o, rows xdim apart, heads hd apart) packed [H * vd]
kernel void k_mla_pack(device const float *o [[buffer(0)]], device float *out [[buffer(1)]],
                       constant mla_args &a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const int i = (int)gid.x, b = (int)gid.y;
    if (i >= a.H * a.vd || b >= a.n) return;
    const int h = i / a.vd, e = i % a.vd;
    out[(ulong)b * a.H * a.vd + i] = o[(ulong)b * a.xdim + (ulong)h * a.hd + e];
}

// absorbed: Q per head [q_pe | k_b^T q_nope] from the raw Q (qr, [H * qk] a row, each head [nope | pe]) and kv_b's
// k-rows dequantized (kvb, [H * (qn + vd)][r]), summed over the nope dims in ascending order
kernel void k_mla_q_absorb(device const float *qr [[buffer(0)]], device const float *kvb [[buffer(1)]],
                           device float *q [[buffer(2)]], constant mla_args &a [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const int i = (int)gid.x, b = (int)gid.y;
    if (i >= a.H * a.hd || b >= a.n) return;
    const int h = i / a.hd, d = i % a.hd, kvw = a.qn + a.vd;
    device const float *src = qr + (ulong)b * a.H * a.qk + (ulong)h * a.qk;
    if (d < a.rd) { q[(ulong)b * a.q_dim + i] = src[a.qn + d]; return; }
    const int j = d - a.rd;
    float acc = 0.0f;
    for (int dd = 0; dd < a.qn; dd++) acc += src[dd] * kvb[((ulong)h * kvw + dd) * a.r + j];
    q[(ulong)b * a.q_dim + i] = acc;
}

// absorbed: the one KV head [k_pe | latent], the same row into V (V reads the K row)
kernel void k_mla_k_absorb(device const float *kva [[buffer(0)]], device const float *lat [[buffer(1)]],
                           device float *k [[buffer(2)]], device float *v [[buffer(3)]],
                           constant mla_args &a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const int i = (int)gid.x, b = (int)gid.y;
    if (i >= a.hd || b >= a.n) return;
    const float x = i < a.rd ? kva[(ulong)b * (a.r + a.rd) + a.r + i] : lat[(ulong)b * a.r + i - a.rd];
    k[(ulong)b * a.kv_dim + i] = x;
    v[(ulong)b * a.kv_dim + i] = x;
}

// absorbed: each head's latent slice (o, heads hd apart, past the rd pe dims) through kv_b's v-rows, [H * vd] a row
kernel void k_mla_out_absorb(device const float *o [[buffer(0)]], device const float *kvb [[buffer(1)]],
                             device float *out [[buffer(2)]], constant mla_args &a [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const int i = (int)gid.x, b = (int)gid.y;
    if (i >= a.H * a.vd || b >= a.n) return;
    const int h = i / a.vd, e = i % a.vd, kvw = a.qn + a.vd;
    device const float *lo = o + (ulong)b * a.xdim + (ulong)h * a.hd + a.rd;
    device const float *row = kvb + ((ulong)h * kvw + a.qn + e) * a.r;
    float acc = 0.0f;
    for (int j = 0; j < a.r; j++) acc += row[j] * lo[j];
    out[(ulong)b * a.H * a.vd + i] = acc;
}

// Accumulate each F32 latent projection in the same four groups of four
// as dot_f32_row. Differences at a quantization boundary in the shared
// rope key propagate to every head of the expanded cache.
kernel void k_mla_mv_f32(device const uchar *wb [[buffer(0)]], device const float *x_all [[buffer(1)]],
                         device float *y [[buffer(2)]], constant mv_args &a [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    int j = (int)gid.x, c = (int)gid.y;
    if (j >= a.n_out || c >= a.n_col) return;
    device const float *w = (device const float *)(wb + a.w_off) + (ulong)j * a.n_in;
    device const float *x = x_all + (ulong)c * a.x_stride;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int i = 0; i < a.n_in; i += 16) {
        device const float4 *wi = (device const float4 *)(w + i);
        device const float4 *xi = (device const float4 *)(x + i);
        a0 = fma(wi[0], xi[0], a0);
        a1 = fma(wi[1], xi[1], a1);
        a2 = fma(wi[2], xi[2], a2);
        a3 = fma(wi[3], xi[3], a3);
    }
    float4 v = (a0 + a1) + (a2 + a3);
    y[(ulong)c * a.y_stride + j] = (v.x + v.y) + (v.z + v.w);
}

// ---- qwen4exp: hyper-connections, PLE4 n-gram block, and device QSA ----------

struct hc_args { int E, hc, xs, ms, is, n_col; };

kernel void k_hc_embed_init(device const float *x    [[buffer(0)]],
                            device float       *x_hc [[buffer(1)]],
                            constant int       &E    [[buffer(2)]],
                            constant int       &hc   [[buffer(3)]],
                            constant int       &n    [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
    int i = (int)gid.x, b = (int)gid.y;
    int hcd = hc * E;
    if (i >= hcd || b >= n) return;
    x_hc[(ulong)b * hcd + i] = x[(ulong)b * E + (i % E)];
}

kernel void k_silu_scale(device float  *x   [[buffer(0)]],
                         constant int  &n   [[buffer(1)]],
                         constant int  &xs  [[buffer(2)]],
                         constant float &s  [[buffer(3)]],
                         constant int  &nc  [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    int i = (int)gid.x, b = (int)gid.y;
    if (i >= n || b >= nc) return;
    ulong idx = (ulong)b * xs + i;
    x[idx] = act_silu(x[idx] * s);
}

kernel void k_hc_gate_mean(device const float *xn    [[buffer(0)]],
                           device const float *gate  [[buffer(1)]],
                           device float       *mixed [[buffer(2)]],
                           constant hc_args   &a     [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    int i = (int)gid.x, b = (int)gid.y;
    if (i >= a.E || b >= a.n_col) return;
    device const float *xr = xn + (ulong)b * a.xs;
    device const float *gr = gate + (ulong)b * a.xs;
    float acc = 0.0f;
    for (int c = 0; c < a.hc; c++)
        acc += xr[(ulong)c * a.E + i] * act_sigmoid(gr[(ulong)c * a.E + i]);
    mixed[(ulong)b * a.ms + i] = acc * (1.0f / (float)a.hc);
}

struct hc_up_args {
    int   E;
    ulong w_off;
    float inv_hc;
    int   lo_stride;
    int   out_stride;
    int   pad;
};

// Fused Hyper-Connection tail (lr==256, hc==4, 4*E>=1024, grid=((E+1)/2, n, 1)): stages
// act_silu(hc_lo * inv_hc) for column tgpig.y in threadgroup SRAM (leaving global hc_lo
// untouched), runs the exact 0-ULP k_mvg_{q6_K,q8_0} per-lane dot across the 4 stream
// rows (e, E+e, 2E+e, 3E+e), and accumulates the ordered c=0..3 sigmoid-gated mean.
kernel void k_hc_up_gate_mean_q6_K(device const uchar *wb    [[buffer(0)]],
                                   device const float *hc_lo [[buffer(1)]],
                                   device const float *xn    [[buffer(2)]],
                                   device float       *mixed [[buffer(3)]],
                                   constant hc_up_args &a    [[buffer(4)]],
                                   uint3 tgpig [[threadgroup_position_in_grid]],
                                   uint  tid   [[thread_index_in_threadgroup]],
                                   uint  tiisg [[thread_index_in_simdgroup]],
                                   uint  sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_lo[256];
    uint col = tgpig.y;
    device const float *lo_col = hc_lo + (ulong)col * (ulong)a.lo_stride;
    for (uint i = tid; i < 256u; i += 64u)
        tg_lo[i] = act_silu(lo_col[i] * a.inv_hc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e = tgpig.x * 2u + sgitg;
    if (e >= (uint)a.E) return;

    device const float *xn_col = xn + (ulong)col * (ulong)(4 * a.E);
    device float *out_col = mixed + (ulong)col * (ulong)a.out_stride;
    int tid16 = (int)(tiisg >> 1);
    int ip = tid16 >> 3, il = tid16 & 7, l0 = il * 4 + (int)(tiisg & 1u) * 2;
    int is = ip * 8 + (l0 >> 4);
    threadgroup const float *xp = tg_lo + ip * 128 + l0;
    float2 x0 = float2(xp[0],  xp[1]);
    float2 x1 = float2(xp[32], xp[33]);
    float2 x2 = float2(xp[64], xp[65]);
    float2 x3 = float2(xp[96], xp[97]);

    float acc = 0.0f;
    for (int c = 0; c < 4; c++) {
        uint row = (uint)c * (uint)a.E + e;
        device const uchar *blk = wb + a.w_off + (ulong)row * 210ul;
        uchar2 lo = *(device const packed_uchar2 *)(blk + ip * 64 + l0);
        uchar2 hi = *(device const packed_uchar2 *)(blk + ip * 64 + 32 + l0);
        uchar2 h  = *(device const packed_uchar2 *)(blk + 128 + ip * 32 + l0);
        device const char *sc = (device const char *)(blk + 192) + is;
        float d = (float)*(device const half *)(blk + 208);
        float2 a0 = (float2(lo & 0xF) + float2((h >> 0) & 3) * 16.0f - 32.0f) * x0;
        float2 a1 = (float2(hi & 0xF) + float2((h >> 2) & 3) * 16.0f - 32.0f) * x1;
        float2 a2 = (float2(lo >> 4)  + float2((h >> 4) & 3) * 16.0f - 32.0f) * x2;
        float2 a3 = (float2(hi >> 4)  + float2((h >> 6) & 3) * 16.0f - 32.0f) * x3;
        float sr = d * (sc[0] * (a0.x + a0.y) + sc[2] * (a1.x + a1.y) +
                        sc[4] * (a2.x + a2.y) + sc[6] * (a3.x + a3.y));
        float gc = simd_sum(sr);
        if (tiisg == 0u)
            acc += xn_col[(ulong)c * (ulong)a.E + (ulong)e] * act_sigmoid(gc);
    }
    if (tiisg == 0u)
        out_col[e] = acc * a.inv_hc;
}

kernel void k_hc_up_gate_mean_q8_0(device const uchar *wb    [[buffer(0)]],
                                   device const float *hc_lo [[buffer(1)]],
                                   device const float *xn    [[buffer(2)]],
                                   device float       *mixed [[buffer(3)]],
                                   constant hc_up_args &a    [[buffer(4)]],
                                   uint3 tgpig [[threadgroup_position_in_grid]],
                                   uint  tid   [[thread_index_in_threadgroup]],
                                   uint  tiisg [[thread_index_in_simdgroup]],
                                   uint  sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_lo[256];
    uint col = tgpig.y;
    device const float *lo_col = hc_lo + (ulong)col * (ulong)a.lo_stride;
    for (uint i = tid; i < 256u; i += 64u)
        tg_lo[i] = act_silu(lo_col[i] * a.inv_hc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e = tgpig.x * 2u + sgitg;
    if (e >= (uint)a.E) return;

    device const float *xn_col = xn + (ulong)col * (ulong)(4 * a.E);
    device float *out_col = mixed + (ulong)col * (ulong)a.out_stride;
    int b = (int)(tiisg >> 2), il = (int)(tiisg & 3u);
    threadgroup const float4 *xp = (threadgroup const float4 *)(tg_lo + b * 32 + il * 8);
    float4 x0 = xp[0], x1 = xp[1];

    float acc = 0.0f;
    for (int c = 0; c < 4; c++) {
        uint row = (uint)c * (uint)a.E + e;
        device const uchar *blk = wb + a.w_off + ((ulong)row * 8ul + (ulong)b) * 34ul;
        float d = (float)*(device const half *)blk;
        device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2 + il * 8);
        float4 t = fma(float4(q4[1]), x1, float4(q4[0]) * x0);
        float sr = d * (t.x + t.y + t.z + t.w);
        float gc = simd_sum(sr);
        if (tiisg == 0u)
            acc += xn_col[(ulong)c * (ulong)a.E + (ulong)e] * act_sigmoid(gc);
    }
    if (tiisg == 0u)
        out_col[e] = acc * a.inv_hc;
}

kernel void k_hc_combine(device float       *x_hc   [[buffer(0)]],
                         device const float *out    [[buffer(1)]],
                         device const float *inject [[buffer(2)]],
                         constant hc_args   &a      [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    int i = (int)gid.x, b = (int)gid.y;
    if (i >= a.E || b >= a.n_col) return;
    device float *xr = x_hc + (ulong)b * a.xs;
    float ov = out[(ulong)b * a.ms + i];
    device const float *inj = inject + (ulong)b * a.is;
    float inv_hc = 1.0f / (float)a.hc;
    for (int c = 0; c < a.hc; c++) {
        float w = 2.0f * act_sigmoid(inj[c] * inv_hc);
        xr[(ulong)c * a.E + i] += w * ov;
    }
}

kernel void k_hc_combine_rmsnorm(device float       *x_hc   [[buffer(0)]],
                                 device const float *out    [[buffer(1)]],
                                 device const float *inject [[buffer(2)]],
                                 device float       *xn     [[buffer(3)]],
                                 device const float *nw     [[buffer(4)]],
                                 constant hc_args   &a      [[buffer(5)]],
                                 constant float     &eps    [[buffer(6)]],
                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                 uint2 tid2  [[thread_position_in_threadgroup]],
                                 uint2 ntg2  [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    uint b = tgpig.x, c = tgpig.y;
    uint tid = tid2.x, tpg = ntg2.x;
    if ((int)b >= a.n_col || (int)c >= a.hc) return;
    device float *xr = x_hc + (ulong)b * (ulong)a.xs + (ulong)c * (ulong)a.E;
    device float *yr = xn   + (ulong)b * (ulong)(a.hc * a.E) + (ulong)c * (ulong)a.E;
    device const float *orow = out + (ulong)b * (ulong)a.ms;
    device const float *wrow = nw  + (ulong)c * (ulong)a.E;
    float w = 2.0f * act_sigmoid(inject[(ulong)b * (ulong)a.is + c] * (1.0f / (float)a.hc));
    float s = 0.0f;
    for (int i = (int)tid; i < a.E; i += (int)tpg) {
        float v = xr[i] + w * orow[i];
        xr[i] = v;
        s += v * v;
    }
    red[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = rsqrt(red[0] / a.E + eps);
    for (int i = (int)tid; i < a.E; i += (int)tpg)
        yr[i] = xr[i] * r * wrow[i];
}

struct ple4_args { int E, hc, hcd, K, dil, hist, n; };

kernel void k_ple4_gate_bcast(device const float *key   [[buffer(0)]],
                              device const float *qry   [[buffer(1)]],
                              device const float *val   [[buffer(2)]],
                              device float       *gated [[buffer(3)]],
                              constant ple4_args &a     [[buffer(4)]],
                              uint2 tgpig [[threadgroup_position_in_grid]],
                              uint2 tid2  [[thread_position_in_threadgroup]],
                              uint2 ntg2  [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    uint tid = tid2.x, tpg = ntg2.x;
    uint c = tgpig.x, b = tgpig.y;
    if ((int)c >= a.hc || (int)b >= a.n) return;
    device const float *k = key + (ulong)b * a.hcd + (ulong)c * a.E;
    device const float *q = qry + (ulong)b * a.hcd + (ulong)c * a.E;
    float s = 0.0f;
    for (int i = (int)tid; i < a.E; i += (int)tpg) s += k[i] * q[i];
    red[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float dot = red[0] * rsqrt((float)a.E);
    float mag = sqrt(max(fabs(dot), 1e-6f));
    float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
    float g = act_sigmoid(sgn * mag);
    device float *dst = gated + (ulong)b * a.hcd + (ulong)c * a.E;
    device const float *v = val + (ulong)b * a.E;
    for (int i = (int)tid; i < a.E; i += (int)tpg) dst[i] = v[i] * g;
}

kernel void k_ple4_conv_add(device float       *x_hc    [[buffer(0)]],
                            device const float *gated   [[buffer(1)]],
                            device const float *histbuf [[buffer(2)]],
                            device const float *wk      [[buffer(3)]],
                            constant ple4_args &a       [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
    int ch = (int)gid.x, b = (int)gid.y;
    if (ch >= a.hcd || b >= a.n) return;
    float acc = 0.0f;
    for (int k = 0; k < a.K; k++) {
        int t = a.hist + b - (a.K - 1 - k) * a.dil;
        acc += wk[(ulong)ch * a.K + k] * histbuf[(ulong)t * a.hcd + ch];
    }
    float co = act_silu(acc);
    x_hc[(ulong)b * a.hcd + ch] += gated[(ulong)b * a.hcd + ch] + co;
}

kernel void k_ple4_hist_slide(device float       *histbuf [[buffer(0)]],
                              constant ple4_args &a       [[buffer(1)]],
                              uint gid [[thread_position_in_grid]]) {
    int ch = (int)gid;
    if (ch >= a.hcd) return;
    float keep[32];
    for (int r = 0; r < a.hist; r++)
        keep[r] = histbuf[(ulong)(a.n + r) * a.hcd + ch];
    for (int r = 0; r < a.hist; r++)
        histbuf[(ulong)r * a.hcd + ch] = keep[r];
}

struct qsa_args {
    int pos, n_rows, H, D, R, gb, G, kraw_cap, g0;
    float eps;
};

kernel void k_qsa_store_kraw(device const float *qsa_k [[buffer(0)]],
                             device float       *kraw  [[buffer(1)]],
                             constant qsa_args  &a     [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    int i = (int)gid.x, b = (int)gid.y;
    if (i >= a.D || b >= a.n_rows) return;
    int slot = (a.pos + b) % a.kraw_cap;
    kraw[(ulong)slot * a.D + i] = qsa_k[(ulong)b * a.D + i];
}

kernel void k_qsa_kgroup(device const float *kraw  [[buffer(0)]],
                         device float       *kgrp  [[buffer(1)]],
                         device const float *knorm [[buffer(2)]],
                         device const float *fr    [[buffer(3)]],
                         constant qsa_args  &qa    [[buffer(4)]],
                         constant rope_args &ra    [[buffer(5)]],
                         uint  tgpig [[threadgroup_position_in_grid]],
                         uint  tid   [[thread_position_in_threadgroup]],
                         uint  tpg   [[threads_per_threadgroup]]) {
    threadgroup float red[128];
    int g = qa.g0 + (int)tgpig;
    int rbase = (int)(((ulong)g * (ulong)qa.R) % (ulong)qa.kraw_cap);
    device const float *r0 = kraw + (ulong)rbase * (ulong)qa.D;
    device float *kg = kgrp + (ulong)g * (ulong)qa.D;
    float ss = 0.0f;
    for (int i = (int)tid; i < qa.D; i += (int)tpg) {
        float sum = r0[i];
        for (int r = 1; r < qa.R; r++) sum += r0[(ulong)r * (ulong)qa.D + i];
        float v = sum / (float)qa.R;
        kg[i] = v;
        ss += v * v;
    }
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(red[0] / (float)qa.D + qa.eps);
    for (int i = (int)tid; i < qa.D; i += (int)tpg) kg[i] = kg[i] * inv * knorm[i];
    threadgroup_barrier(mem_flags::mem_device);
    int gpos = g * qa.R;
    for (int j = (int)tid; j < ra.half_dim; j += (int)tpg) {
        float ang = (float)gpos * fr[j];
        int i0 = ra.neox ? j : 2 * j;
        int i1 = ra.neox ? j + ra.half_dim : i0 + 1;
        float2 y = rope_rot(kg[i0], kg[i1], ang, ra.mscale);
        kg[i0] = y.x;
        kg[i1] = y.y;
    }
}

kernel void k_qsa_score(device const float *q    [[buffer(0)]],
                        device const float *keys [[buffer(1)]],
                        device float       *sc   [[buffer(2)]],
                        constant qsa_args  &a    [[buffer(3)]],
                        uint2 tgpig [[threadgroup_position_in_grid]],
                        uint  sgitg [[simdgroup_index_in_threadgroup]],
                        uint  lane  [[thread_index_in_simdgroup]]) {
    int g = (int)tgpig.x * 4 + (int)sgitg;
    int row = (int)tgpig.y;
    if (row >= a.n_rows) return;
    int cg = (a.pos + row + 1) / a.R;
    if (g >= cg) return;
    device const float *kg = keys + (ulong)g * (ulong)a.D;
    device const float *qr = q + (ulong)row * (ulong)(a.H * a.D);
    float s = 0.0f;
    for (int h = 0; h < a.H; h++) {
        device const float *qh = qr + (ulong)h * (ulong)a.D;
        float dot = 0.0f;
        for (int i = (int)lane; i < a.D; i += 32) dot += kg[i] * qh[i];
        float t = simd_sum(dot);
        if (t > 0.0f) s += t;
    }
    if (lane == 0) sc[(ulong)row * (ulong)a.G + (ulong)g] = s * rsqrt((float)a.D);
}

kernel void k_qsa_select(device const float *sc     [[buffer(0)]],
                         device uchar       *keep   [[buffer(1)]],
                         device int         *masked [[buffer(2)]],
                         constant qsa_args  &a      [[buffer(3)]],
                         uint  row   [[threadgroup_position_in_grid]],
                         uint  tid   [[thread_position_in_threadgroup]],
                         uint  tpg   [[threads_per_threadgroup]],
                         uint  sgitg [[simdgroup_index_in_threadgroup]],
                         uint  tiisg [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup int warp_sums[8];
    threadgroup int warp_offs[8];
    threadgroup uint sh_prefix, sh_k;
    threadgroup int sh_above, sh_base, sh_wtotal;
    if ((int)row >= a.n_rows) return;
    int cg = (a.pos + (int)row + 1) / a.R;
    if (cg <= a.gb) {
        if (tid == 0) masked[row] = 0;
        return;
    }
    device const float *s = sc + (ulong)row * (ulong)a.G;
    device uchar *kp = keep + (ulong)row * (ulong)a.G;
    if (tid == 0) {
        sh_prefix = 0u;
        sh_k = (uint)a.gb;
        sh_above = 0;
        sh_base = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 256; i += tpg)
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix = sh_prefix;
        for (int g = (int)tid; g < cg; g += (int)tpg) {
            float sv = max(s[g], 0.0f);
            uint u = as_type<uint>(sv);
            if ((u & mask) == prefix)
                atomic_fetch_add_explicit(&hist[(u >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint k = sh_k;
            int b = 255;
            for (; b > 0; b--) {
                uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (c >= k) break;
                k -= c;
            }
            sh_k = k;
            sh_prefix = prefix | ((uint)b << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mask |= 255u << shift;
    }
    float cut = as_type<float>(sh_prefix);
    int my_above = 0;
    for (int g = (int)tid; g < cg; g += (int)tpg) my_above += (max(s[g], 0.0f) > cut) ? 1 : 0;
    int sg_ab = simd_sum(my_above);
    if (tiisg == 0) warp_sums[sgitg] = sg_ab;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = tpg >> 5;
    if (tid == 0) {
        int tot = 0;
        for (uint w = 0; w < nw; w++) tot += warp_sums[w];
        sh_above = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int at_cut = a.gb - sh_above;
    for (int base = 0; base < cg; base += (int)tpg) {
        int g = base + (int)tid;
        float v = g < cg ? max(s[g], 0.0f) : 0.0f;
        int tie = (g < cg && v == cut) ? 1 : 0;
        int sg_ex = simd_prefix_exclusive_sum(tie);
        int sg_tot = simd_sum(tie);
        if (tiisg == 0) warp_sums[sgitg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            int w = tiisg < nw ? warp_sums[tiisg] : 0;
            int w_ex = simd_prefix_exclusive_sum(w);
            int w_tot = simd_sum(w);
            if (tiisg < nw) warp_offs[tiisg] = w_ex;
            if (tiisg == 0) sh_wtotal = w_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int rank = sh_base + warp_offs[sgitg] + sg_ex;
        if (g < cg) kp[g] = (uchar)((v > cut || (tie && rank < at_cut)) ? 1 : 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) sh_base += sh_wtotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) masked[row] = 1;
}

kernel void k_attn_qsa(device const float *q_all       [[buffer(0)]],
                       device const uchar *kc          [[buffer(1)]],
                       device const uchar *vc          [[buffer(2)]],
                       device float       *out_all     [[buffer(4)]],
                       constant attn_args &a           [[buffer(5)]],
                       device const float *sinks       [[buffer(6)]],
                       device const uchar *keep_rows   [[buffer(7)]],
                       device const int   *masked_rows [[buffer(8)]],
                       constant qsa_args  &qa          [[buffer(9)]],
                       uint3 tgpig [[threadgroup_position_in_grid]],
                       uint3 tid3  [[thread_position_in_threadgroup]],
                       uint3 tpg3  [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    threadgroup int   kept_pos[2056];
    threadgroup float sm_scores[2056];
    threadgroup int   sg_cnt[8], sg_off[8];
    threadgroup int   sg_sum;

    uint tid = tid3.x, tpg = tpg3.x;
    uint lane = tid & 31u, sg = tid >> 5, n_sg = tpg >> 5;
    uint h = tgpig.x, col = tgpig.y;
    int hd = a.head_dim;
    int kvh = (int)h / (a.n_head / a.n_head_kv);
    int kv_dim = a.n_head_kv * hd;
    ulong row_b = kv_row_bytes(kv_dim, a.q8);
    ulong base = a.l_off + kv_head_off(kvh, hd, a.q8);
    ulong row_v = kv_row_bytes(kv_dim, a.vq8);
    ulong base_v = a.v_off + kv_head_off(kvh, hd, a.vq8);
    int pos = a.pos + (int)col;
    device const float *qh = q_all + (ulong)col * a.q_stride + h * hd;
    device float *out = out_all + (ulong)col * a.out_stride;
    int t0 = 0;
    if (a.window > 0 && pos - a.window + 1 > 0) t0 = pos - a.window + 1;

    bool is_masked = masked_rows[col] != 0;
    device const uchar *kp = is_masked ? (keep_rows + (ulong)col * (ulong)qa.G) : nullptr;
    int gfull = is_masked ? ((pos + 1) / qa.R) * qa.R : 0;

    int n_kept = 0;
    for (int base_t = t0; base_t <= pos; base_t += (int)tpg) {
        int t = base_t + (int)tid;
        int take = (t <= pos && (!is_masked || t >= gfull || kp[t / qa.R] != 0)) ? 1 : 0;
        int sg_ex = simd_prefix_exclusive_sum(take);
        int sg_tot = simd_sum(take);
        if (lane == 0) sg_cnt[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            int c = lane < n_sg ? sg_cnt[lane] : 0;
            int ex = simd_prefix_exclusive_sum(c);
            int tot = simd_sum(c);
            if (lane < n_sg) sg_off[lane] = ex;
            if (lane == 0) sg_sum = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (take && n_kept + sg_off[sg] + sg_ex < 2056)
            kept_pos[n_kept + sg_off[sg] + sg_ex] = t;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n_kept += sg_sum;
    }

    if (hd >= 64) {
        for (int idx = (int)sg; idx < n_kept; idx += (int)n_sg) {
            int t = kept_pos[idx];
            float sc = kv_dot_coop(kc + base + kv_row_off(t, a.kv_rows, row_b), qh, hd,
                                   a.q8, lane) * a.scale;
            if (lane == 0) sm_scores[idx] = sc;
        }
    } else {
        for (int idx = (int)tid; idx < n_kept; idx += (int)tpg) {
            int t = kept_pos[idx];
            sm_scores[idx] = kv_dot(kc + base + kv_row_off(t, a.kv_rows, row_b), qh, hd,
                                    a.q8) * a.scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = -1e30f;
    for (int idx = (int)tid; idx < n_kept; idx += (int)tpg) mx = max(mx, sm_scores[idx]);
    if (a.has_sinks && tid == 0) mx = max(mx, sinks[h]);
    red[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = max(red[tid], red[tid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mx = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (int idx = (int)tid; idx < n_kept; idx += (int)tpg) {
        float e = exp(sm_scores[idx] - mx);
        sm_scores[idx] = e;
        sum += e;
    }
    if (a.has_sinks && tid == 0) sum += exp(sinks[h] - mx);
    red[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tpg / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int)tid; i < hd; i += (int)tpg) {
        float o = 0.0f;
        for (int idx = 0; idx < n_kept; idx++) {
            int t = kept_pos[idx];
            o += sm_scores[idx] * kv_pair(vc + base_v + kv_row_off(t, a.kv_rows, row_v), i / 2, a.vq8)[i & 1];
        }
        out[h * hd + i] = o / sum;
    }
}

// ---- DFlash2 parallel block-diffusion speculative drafting kernels ----------

struct dflash_cap_args {
    int H, n_slots, slot, pos, n_rows, src_stride, r_skip;
};

kernel void k_dflash_capture_slot(device const float *src       [[buffer(0)]],
                                  device float       *feat_ring [[buffer(1)]],
                                  constant dflash_cap_args &a   [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    int ch = (int)gid.x, r = (int)gid.y + a.r_skip;
    if (ch >= a.H || r >= a.n_rows) return;
    uint ring_row = (uint)(a.pos + r) & 2047u;
    ulong dst_idx = ((ulong)ring_row * (ulong)a.n_slots + (ulong)a.slot) * (ulong)a.H + (ulong)ch;
    feat_ring[dst_idx] = src[(ulong)r * (ulong)a.src_stride + (ulong)ch];
}

struct dflash_gather_args {
    int width, start_pos, n_rows, pad0;
};

kernel void k_dflash_gather_feat(device const float *feat_ring [[buffer(0)]],
                                 device float       *dst       [[buffer(1)]],
                                 constant dflash_gather_args &a [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    int ch = (int)gid.x, r = (int)gid.y;
    if (ch >= a.width || r >= a.n_rows) return;
    uint ring_row = (uint)(a.start_pos + r) & 2047u;
    dst[(ulong)r * (ulong)a.width + (ulong)ch] = feat_ring[(ulong)ring_row * (ulong)a.width + (ulong)ch];
}

struct dflash_rms_args {
    int H, n_rows, x_stride, y_stride;
    float eps;
    ulong w_off;
};

kernel void k_dflash_rmsnorm_bf16w(device const uchar *w_raw [[buffer(0)]],
                                   device const float *x     [[buffer(1)]],
                                   device float       *y     [[buffer(2)]],
                                   constant dflash_rms_args &a [[buffer(3)]],
                                   uint  row [[threadgroup_position_in_grid]],
                                   uint  tid [[thread_index_in_threadgroup]],
                                   uint  lane [[thread_index_in_simdgroup]],
                                   uint  sg  [[simdgroup_index_in_threadgroup]]) {
    if ((int)row >= a.n_rows) return;
    threadgroup float red[8];
    device const float  *xr = x + (ulong)row * (ulong)a.x_stride;
    device float        *yr = y + (ulong)row * (ulong)a.y_stride;
    device const ushort *w  = (device const ushort *)(w_raw + a.w_off);
    float ss = 0.0f;
    for (int i = (int)tid; i < a.H; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = lane < 8 ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) red[0] = rsqrt(v / (float)a.H + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];
    for (int i = (int)tid; i < a.H; i += 256)
        yr[i] = xr[i] * inv * bf16_to_f32_m(w[i]);
}

struct dflash_conv_args {
    int H, n_rows, finish, pad0;
    ulong base_off;
};

kernel void k_dflash_conv_phase(device const uchar *w_raw    [[buffer(0)]],
                                device const float *input    [[buffer(1)]],
                                device const float *dynamic  [[buffer(2)]],
                                device const float *residual [[buffer(3)]],
                                device float       *output   [[buffer(4)]],
                                constant dflash_conv_args &a [[buffer(5)]],
                                uint gid [[thread_position_in_grid]]) {
    uint total = (uint)a.n_rows * (uint)a.H;
    if (gid >= total) return;
    uint row = gid / (uint)a.H;
    uint ch  = gid - row * (uint)a.H;
    uint conv_groups = (uint)a.H / 16u;
    uint dyn_width   = 4u * conv_groups;
    uint cg          = ch / 16u;
    uint kind        = a.finish ? 1u : 0u;
    device const ushort *base = (device const ushort *)(w_raw + a.base_off);
    float val = input[gid] * (bf16_to_f32_m(base[(kind * 2u) * (uint)a.H + ch]) +
                              dynamic[(ulong)row * dyn_width + (kind * 2u) * conv_groups + cg]);
    if (row > 0u) {
        val += input[gid - (uint)a.H] * (bf16_to_f32_m(base[(kind * 2u + 1u) * (uint)a.H + ch]) +
                                         dynamic[(ulong)row * dyn_width + (kind * 2u + 1u) * conv_groups + cg]);
    }
    if (a.finish) val += residual[gid];
    output[gid] = val;
}

struct dflash_ctx_kv_args {
    int n_kv, n_rows, start_pos, layer;
    float eps, rope_theta;
    ulong knorm_off;
};

kernel void k_dflash_ctx_kv_store(device const uchar *w_raw  [[buffer(0)]],
                                  device const float *k_in   [[buffer(1)]],
                                  device const float *v_in   [[buffer(2)]],
                                  device half        *k_ring [[buffer(3)]],
                                  device half        *v_ring [[buffer(4)]],
                                  constant dflash_ctx_kv_args &a [[buffer(5)]],
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  uint  tid   [[thread_index_in_threadgroup]],
                                  uint  lane  [[thread_index_in_simdgroup]],
                                  uint  sg    [[simdgroup_index_in_threadgroup]]) {
    int kvh = (int)tgpig.x, row = (int)tgpig.y;
    if (kvh >= a.n_kv || row >= a.n_rows) return;
    threadgroup float red[4];
    threadgroup float head[128];
    const int kv_dim = a.n_kv * 128;
    device const float  *ks = k_in + (ulong)row * (ulong)kv_dim + (ulong)kvh * 128ul;
    device const float  *vs = v_in + (ulong)row * (ulong)kv_dim + (ulong)kvh * 128ul;
    device const ushort *kn = (device const ushort *)(w_raw + a.knorm_off);
    float val = tid < 128u ? ks[tid] : 0.0f;
    float ss  = simd_sum(val * val);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = lane < 4u ? red[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / 128.0f) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) head[tid] = val * red[0] * bf16_to_f32_m(kn[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int pos = a.start_pos + row;
    uint slot = (uint)pos & 2047u;
    ulong dst_base = (((ulong)a.layer * 2048ul + (ulong)slot) * (ulong)a.n_kv + (ulong)kvh) * 128ul;
    if (tid < 64u) {
        float inv_f = pow(a.rope_theta, -2.0f * (float)tid * (1.0f / 128.0f));
        float ang   = (float)pos * inv_f;
        float cs = cos(ang), sn = sin(ang);
        float f0 = head[tid], f1 = head[tid + 64u];
        k_ring[dst_base + tid]       = (half)(f0 * cs - f1 * sn);
        k_ring[dst_base + tid + 64u] = (half)(f1 * cs + f0 * sn);
    }
    if (tid < 128u)
        v_ring[dst_base + tid] = (half)vs[tid];
}

struct dflash_qkv_prep_args {
    int n_head, n_kv, n_rows, cur_pos;
    float eps, rope_theta;
    ulong qnorm_off, knorm_off;
};

kernel void k_dflash_qkv_prep(device const uchar *w_raw [[buffer(0)]],
                              device float       *q_buf [[buffer(1)]],
                              device float       *k_buf [[buffer(2)]],
                              constant dflash_qkv_prep_args &a [[buffer(3)]],
                              uint2 tgpig [[threadgroup_position_in_grid]],
                              uint  tid   [[thread_index_in_threadgroup]],
                              uint  lane  [[thread_index_in_simdgroup]],
                              uint  sg    [[simdgroup_index_in_threadgroup]]) {
    int task = (int)tgpig.x, row = (int)tgpig.y;
    if (row >= a.n_rows || task >= a.n_head + a.n_kv) return;
    threadgroup float red[4];
    threadgroup float head[128];
    bool is_q = task < a.n_head;
    int h_idx = is_q ? task : (task - a.n_head);
    int stride = (is_q ? a.n_head : a.n_kv) * 128;
    device float *vec = (is_q ? q_buf : k_buf) + (ulong)row * (ulong)stride + (ulong)h_idx * 128ul;
    device const ushort *nw = (device const ushort *)(w_raw + (is_q ? a.qnorm_off : a.knorm_off));
    float val = tid < 128u ? vec[tid] : 0.0f;
    float ss  = simd_sum(val * val);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = lane < 4u ? red[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / 128.0f) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) head[tid] = val * red[0] * bf16_to_f32_m(nw[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        int pos = a.cur_pos + row;
        float inv_f = pow(a.rope_theta, -2.0f * (float)tid * (1.0f / 128.0f));
        float ang   = (float)pos * inv_f;
        float cs = cos(ang), sn = sin(ang);
        float f0 = head[tid], f1 = head[tid + 64u];
        vec[tid]       = f0 * cs - f1 * sn;
        vec[tid + 64u] = f1 * cs + f0 * sn;
    }
}

struct dflash_attn_args {
    int n_head, n_kv, n_rows, cur_pos, ring_lo, layer, is_causal, pad0;
};

kernel void k_dflash_attn(device const float *q_buf  [[buffer(0)]],
                          device const float *k_buf  [[buffer(1)]],
                          device const float *v_buf  [[buffer(2)]],
                          device const half  *k_ring [[buffer(3)]],
                          device const half  *v_ring [[buffer(4)]],
                          device float       *out    [[buffer(5)]],
                          constant dflash_attn_args &a [[buffer(6)]],
                          uint2 tgpig [[threadgroup_position_in_grid]],
                          uint  tid   [[thread_index_in_threadgroup]],
                          uint  lane  [[thread_index_in_simdgroup]],
                          uint  sg    [[simdgroup_index_in_threadgroup]]) {
    int qh = (int)tgpig.x, row = (int)tgpig.y;
    if (qh >= a.n_head || row >= a.n_rows) return;
    const int kvh = qh / (a.n_head / a.n_kv);
    const float scale = 0.08838834765f; // 1 / sqrt(128)
    device const float *q = q_buf + ((ulong)row * (ulong)a.n_head + (ulong)qh) * 128ul;
    float q0 = q[lane], q1 = q[lane + 32u], q2 = q[lane + 64u], q3 = q[lane + 96u];

    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    int q_pos = a.cur_pos + row;
    int p_lo  = q_pos >= 2047 ? (q_pos - 2047) : 0;
    if (p_lo < a.ring_lo) p_lo = a.ring_lo;

    for (int p = p_lo + (int)sg; p < a.cur_pos; p += 8) {
        uint slot = (uint)p & 2047u;
        ulong base = (((ulong)a.layer * 2048ul + (ulong)slot) * (ulong)a.n_kv + (ulong)kvh) * 128ul;
        device const half *kr = k_ring + base;
        float dot = q0 * (float)kr[lane] + q1 * (float)kr[lane + 32u] +
                    q2 * (float)kr[lane + 64u] + q3 * (float)kr[lane + 96u];
        float sc = simd_sum(dot) * scale;
        float m_new = max(m_i, sc);
        float alpha = exp(m_i - m_new);
        float beta  = exp(sc - m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;
        device const half *vr = v_ring + base;
        o0 = o0 * alpha + beta * (float)vr[lane];
        o1 = o1 * alpha + beta * (float)vr[lane + 32u];
        o2 = o2 * alpha + beta * (float)vr[lane + 64u];
        o3 = o3 * alpha + beta * (float)vr[lane + 96u];
    }

    int c_hi = a.is_causal ? row : (a.n_rows - 1);
    for (int c = (int)sg; c <= c_hi; c += 8) {
        ulong base = ((ulong)c * (ulong)a.n_kv + (ulong)kvh) * 128ul;
        device const float *kc = k_buf + base;
        float dot = q0 * kc[lane] + q1 * kc[lane + 32u] + q2 * kc[lane + 64u] + q3 * kc[lane + 96u];
        float sc = simd_sum(dot) * scale;
        float m_new = max(m_i, sc);
        float alpha = exp(m_i - m_new);
        float beta  = exp(sc - m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;
        device const float *vc = v_buf + base;
        o0 = o0 * alpha + beta * vc[lane];
        o1 = o1 * alpha + beta * vc[lane + 32u];
        o2 = o2 * alpha + beta * vc[lane + 64u];
        o3 = o3 * alpha + beta * vc[lane + 96u];
    }

    threadgroup float sm_m[8], sm_l[8];
    threadgroup float sm_o[8][128];
    if (lane == 0u) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
    sm_o[sg][lane]       = o0;
    sm_o[sg][lane + 32u] = o1;
    sm_o[sg][lane + 64u] = o2;
    sm_o[sg][lane + 96u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        float g_m = sm_m[0];
        for (int s = 1; s < 8; s++) g_m = max(g_m, sm_m[s]);
        float g_l = 0.0f, acc = 0.0f;
        for (int s = 0; s < 8; s++) {
            float w = sm_l[s] > 0.0f ? exp(sm_m[s] - g_m) : 0.0f;
            g_l += sm_l[s] * w;
            acc += sm_o[s][tid] * w;
        }
        out[((ulong)row * (ulong)a.n_head + (ulong)qh) * 128ul + (ulong)tid] = g_l > 0.0f ? (acc / g_l) : 0.0f;
    }
}

struct dflash_sel_args {
    int n_prop, valid_vocab, logit_stride, n_shards;
    int anchor_tok, softcap_after, draft_vocab, pad0;
    float softcap, pad1;
    ulong pred_cb_off, succ_cb_off;
};

static inline bool dflash_beats(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
}

kernel void k_dflash_top16_part(device const float *logits   [[buffer(0)]],
                                device float       *part_val [[buffer(1)]],
                                device int         *part_id  [[buffer(2)]],
                                constant dflash_sel_args &a  [[buffer(3)]],
                                uint2 tgpig [[threadgroup_position_in_grid]],
                                uint  tid   [[thread_index_in_threadgroup]],
                                uint  lane  [[thread_index_in_simdgroup]],
                                uint  sg    [[simdgroup_index_in_threadgroup]]) {
    int shard = (int)tgpig.x, p = (int)tgpig.y;
    if (shard >= a.n_shards || p >= a.n_prop) return;
    int chunk = (a.valid_vocab + a.n_shards - 1) / a.n_shards;
    int v0 = shard * chunk;
    int v1 = min(a.valid_vocab, v0 + chunk);

    float top_v[16];
    int   top_i[16];
    for (int k = 0; k < 16; k++) { top_v[k] = -1e30f; top_i[k] = -1; }

    device const float *row = logits + (ulong)p * (ulong)a.logit_stride;
    const bool pre_cap = (a.softcap > 0.0f && a.softcap_after == 0);
    for (int v = v0 + (int)tid; v < v1; v += 256) {
        float x = row[v];
        if (pre_cap) x = a.softcap * precise::tanh(x / a.softcap);
        if (!dflash_beats(x, v, top_v[15], top_i[15])) continue;
        int pos = 15;
        while (pos > 0 && dflash_beats(x, v, top_v[pos - 1], top_i[pos - 1])) {
            top_v[pos] = top_v[pos - 1];
            top_i[pos] = top_i[pos - 1];
            pos--;
        }
        top_v[pos] = x;
        top_i[pos] = v;
    }

    threadgroup float sg_v[8];
    threadgroup int   sg_i[8];
    threadgroup float win_v;
    threadgroup int   win_i;
    int base_out = (p * a.n_shards + shard) * 16;
    for (int rank = 0; rank < 16; rank++) {
        float hv = top_v[0];
        int   hi = top_i[0];
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(hv, off);
            int   oi = simd_shuffle_down(hi, off);
            if (dflash_beats(ov, oi, hv, hi)) { hv = ov; hi = oi; }
        }
        if (lane == 0u) { sg_v[sg] = hv; sg_i[sg] = hi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = sg_v[0];
            int   bi = sg_i[0];
            for (int s = 1; s < 8; s++)
                if (dflash_beats(sg_v[s], sg_i[s], bv, bi)) { bv = sg_v[s]; bi = sg_i[s]; }
            win_v = bv;
            win_i = bi;
            part_val[base_out + rank] = bv;
            part_id[base_out + rank]  = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (top_i[0] == win_i) {
            for (int k = 0; k < 15; k++) { top_v[k] = top_v[k + 1]; top_i[k] = top_i[k + 1]; }
            top_v[15] = -1e30f;
            top_i[15] = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_dflash_select_chain(device const uchar *w_raw      [[buffer(0)]],
                                  device const float *part_val   [[buffer(1)]],
                                  device const int   *part_id    [[buffer(2)]],
                                  device const float *sel_hidden [[buffer(3)]],
                                  device int         *out_tokens [[buffer(4)]],
                                  constant dflash_sel_args &a    [[buffer(5)]],
                                  uint tid  [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float cand_v[16][16];
    threadgroup int   cand_i[16][16];
    threadgroup float sg_v[8];
    threadgroup int   sg_i[8];
    threadgroup float win_v;
    threadgroup int   win_i;

    int total_shard_entries = a.n_shards * 16;
    for (int p = 0; p < a.n_prop; p++) {
        float my_v = -1e30f;
        int   my_i = -1;
        if ((int)tid < total_shard_entries) {
            my_v = part_val[p * total_shard_entries + (int)tid];
            my_i = part_id[p * total_shard_entries + (int)tid];
        }
        for (int rank = 0; rank < 16; rank++) {
            float hv = my_v;
            int   hi = my_i;
            for (uint off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(hv, off);
                int   oi = simd_shuffle_down(hi, off);
                if (dflash_beats(ov, oi, hv, hi)) { hv = ov; hi = oi; }
            }
            if (lane == 0u) { sg_v[sg] = hv; sg_i[sg] = hi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float bv = sg_v[0];
                int   bi = sg_i[0];
                for (int s = 1; s < 8; s++)
                    if (dflash_beats(sg_v[s], sg_i[s], bv, bi)) { bv = sg_v[s]; bi = sg_i[s]; }
                win_v = bv;
                win_i = bi;
                cand_v[p][rank] = bv;
                cand_i[p][rank] = bi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (my_i == win_i) { my_v = -1e30f; my_i = -1; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device const ushort *pred_cb = (device const ushort *)(w_raw + a.pred_cb_off);
    device const ushort *succ_cb = (device const ushort *)(w_raw + a.succ_cb_off);
    threadgroup float edge_scores[16];
    threadgroup int   pred_shared;
    if (tid == 0u) pred_shared = a.anchor_tok;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int p = 0; p < a.n_prop; p++) {
        uint safe_pred = (uint)clamp(pred_shared, 0, a.draft_vocab - 1);
        device const float *sh = sel_hidden + (ulong)p * 256ul;
        float ctx[8];
        for (uint i = 0; i < 8u; i++) {
            uint d = lane + i * 32u;
            ctx[i] = bf16_to_f32_m(pred_cb[(ulong)safe_pred * 256ul + (ulong)d]) * sh[d];
        }
        for (uint c = sg; c < 16u; c += 8u) {
            int cid = cand_i[p][c];
            float sc = -1e30f;
            if (cid >= 0) {
                uint safe_c = (uint)min(cid, a.draft_vocab - 1);
                float dot = 0.0f;
                for (uint i = 0; i < 8u; i++) {
                    uint d = lane + i * 32u;
                    dot += ctx[i] * bf16_to_f32_m(succ_cb[(ulong)safe_c * 256ul + (ulong)d]);
                }
                dot = simd_sum(dot);
                sc = cand_v[p][c] + dot;
                if (a.softcap > 0.0f && a.softcap_after != 0)
                    sc = a.softcap * precise::tanh(sc / a.softcap);
            }
            if (lane == 0u) edge_scores[c] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int best_c = 0;
            float best_s = edge_scores[0];
            for (int c = 1; c < 16; c++) {
                if (edge_scores[c] > best_s) {
                    best_s = edge_scores[c];
                    best_c = c;
                }
            }
            int chosen = cand_i[p][best_c];
            out_tokens[p] = chosen;
            pred_shared = chosen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
