#pragma METAL fp contract(off)
// Inkling 2 Mini's Metal library (R4.48.71), its own library beside metal.m's main one. The line above must stay the
// source's FIRST line: under it the compiler fuses no product into a following add (a fused multiply-add happens only
// where a kernel writes fma()). metal.m compiles this source with MTLMathModeSafe, precise math functions and Metal
// 3.2 (ink2_library); MTLMathModeSafe alone does fuse a*b + c, measured on two Apple GPU generations. The pragma and
// those options belong to this library alone: metal.m's main library (kernels.metal, options:nil) is untouched, so no
// other model's kernels change. gpu_ink2_test_contract checks it every run, against a control built from this same
// source without its first line, which must differ.
#include <metal_stdlib>
using namespace metal;

// The contraction check's probe (gpu_ink2_test_contract): per element y0 = a*b + c and y1 = a*b - c*d as written, and
// y2 = fma(a, b, c) explicitly. The host's unfused arithmetic is y0's and y1's reference, fmaf y2's.
kernel void k_ink2_contract_probe(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                                  device const float *c [[buffer(2)]], device const float *d [[buffer(3)]],
                                  device float *y0 [[buffer(4)]], device float *y1 [[buffer(5)]],
                                  device float *y2 [[buffer(6)]], constant uint &n [[buffer(7)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float x = a[i], w = b[i], z = c[i], v = d[i];
    y0[i] = x * w + z;
    y1[i] = x * w - z * v;
    y2[i] = fma(x, w, z);
}

// Stored formats whose projections are only used by the Metal hybrid routes.
// Q2_0 has 64 consecutive two-bit codes and one fp16 scale per block.
kernel void k_mv_q2_0(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 64;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 18;
    float s = 0;
    for (int b = 0; b < nb; b++) {
        device const uchar *blk = rw + (ulong)b * 18;
        ushort scale = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = (float)as_type<half>(scale);
        for (int j = (int)tiisg; j < 64; j += 32) {
            int code = ((blk[2 + j / 4] >> (2 * (j % 4))) & 3) - 1;
            s += d * (float)code * x[b * 64 + j];
        }
    }
    MV_TAIL;
}


struct ink2_moe_tile {
    ulong w_off;
    uint x_off;
    uint y_off;
    uint n_col;
    uint pad;
};
struct ink2_moe_args {
    int n_in;
    int n_out;
    int n_tiles;
    int pad;
};

#define INK2_MOE_PARAMS \
    device const uchar *wb            [[buffer(0)]], \
    device const float *x_all         [[buffer(1)]], \
    device float *y_all               [[buffer(2)]], \
    device const ink2_moe_tile *tiles [[buffer(3)]], \
    constant ink2_moe_args &a         [[buffer(4)]], \
    uint3 tgpig                       [[threadgroup_position_in_grid]], \
    uint tiisg                        [[thread_index_in_simdgroup]], \
    uint sgitg                        [[simdgroup_index_in_threadgroup]], \
    uint3 ntg                         [[threads_per_threadgroup]]

kernel void k_ink2_moe_nvfp4(INK2_MOE_PARAMS) {
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out || (int)tgpig.y >= a.n_tiles) return;
    const ink2_moe_tile td = tiles[tgpig.y];
    const int ncol = (int)td.n_col;
    const int nb = a.n_in / 64;
    const ulong xs = (ulong)a.n_in;
    const ulong ys = (ulong)a.n_out;
    device const uchar *rw = wb + td.w_off + (ulong)row * nb * 36;
    device const float *x0 = x_all + td.x_off;
    uint sub0 = tiisg >> 4, sub1 = sub0 + 2;
    uint qoff0 = 4 + (sub0 << 3) + (tiisg & 7), qoff1 = qoff0 + 16;
    uint shift = (tiisg & 8) >> 1;
    device float *y0 = y_all + td.y_off;
    if (ncol == 4) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int b = 0; b < nb; b++) {
            device const uchar *blk = rw + (ulong)b * 36;
            float w0 = kue4m3_nvfp4[blk[sub0]] * kv_mxfp4[(blk[qoff0] >> shift) & 15u];
            float w1 = kue4m3_nvfp4[blk[sub1]] * kv_mxfp4[(blk[qoff1] >> shift) & 15u];
            device const float *xp = x0 + (uint)(b * 64) + tiisg;
            s0 += w0 * xp[0];      s0 += w1 * xp[32];
            s1 += w0 * xp[xs];     s1 += w1 * xp[xs + 32];
            s2 += w0 * xp[2 * xs]; s2 += w1 * xp[2 * xs + 32];
            s3 += w0 * xp[3 * xs]; s3 += w1 * xp[3 * xs + 32];
        }
        float v0 = simd_sum(s0), v1 = simd_sum(s1), v2 = simd_sum(s2), v3 = simd_sum(s3);
        if (tiisg == 0) { y0[row] = v0; y0[ys + row] = v1; y0[2 * ys + row] = v2; y0[3 * ys + row] = v3; }
        return;
    }
    float s0 = 0, s1 = 0, s2 = 0;
    for (int b = 0; b < nb; b++) {
        device const uchar *blk = rw + (ulong)b * 36;
        float w0 = kue4m3_nvfp4[blk[sub0]] * kv_mxfp4[(blk[qoff0] >> shift) & 15u];
        float w1 = kue4m3_nvfp4[blk[sub1]] * kv_mxfp4[(blk[qoff1] >> shift) & 15u];
        device const float *xp = x0 + (uint)(b * 64) + tiisg;
        s0 += w0 * xp[0]; s0 += w1 * xp[32];
        if (ncol > 1) { s1 += w0 * xp[xs]; s1 += w1 * xp[xs + 32]; }
        if (ncol > 2) { s2 += w0 * xp[2 * xs]; s2 += w1 * xp[2 * xs + 32]; }
    }
    float v0 = simd_sum(s0);
    if (tiisg == 0) y0[row] = v0;
    if (ncol > 1) { float v1 = simd_sum(s1); if (tiisg == 0) y0[ys + row] = v1; }
    if (ncol > 2) { float v2 = simd_sum(s2); if (tiisg == 0) y0[2 * ys + row] = v2; }
}

kernel void k_ink2_moe_iq3_xxs(INK2_MOE_PARAMS) {
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out || (int)tgpig.y >= a.n_tiles) return;
    const ink2_moe_tile td = tiles[tgpig.y];
    const int ncol = (int)td.n_col;
    const int nb = a.n_in / 256;
    const int nq = nb * 8;
    const ulong xs = (ulong)a.n_in;
    const ulong ys = (ulong)a.n_out;
    device const uchar *rw = wb + td.w_off + (ulong)row * nb * 98;
    device const float *x0 = x_all + td.x_off;
    device float *y0 = y_all + td.y_off;
    if (ncol == 4) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int u = (int)tiisg; u < nq; u += 32) {
            int b = u >> 3, ib = u & 7;
            device const uchar *blk = rw + (ulong)b * 98;
            device const float *xb = x0 + b * 256 + ib * 32;
            float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            for (int l = 0; l < 4; l++) {
                float w[8];
                iq3xxs_dec8(blk, ib, l, w);
                device const float *xp = xb + 8 * l;
                for (int j = 0; j < 8; j++) {
                    float wj = w[j];
                    t0 += wj * xp[j];
                    t1 += wj * xp[xs + j];
                    t2 += wj * xp[2 * xs + j];
                    t3 += wj * xp[3 * xs + j];
                }
            }
            s0 += t0; s1 += t1; s2 += t2; s3 += t3;
        }
        float v0 = simd_sum(s0), v1 = simd_sum(s1), v2 = simd_sum(s2), v3 = simd_sum(s3);
        if (tiisg == 0) { y0[row] = v0; y0[ys + row] = v1; y0[2 * ys + row] = v2; y0[3 * ys + row] = v3; }
        return;
    }
    float s0 = 0, s1 = 0, s2 = 0;
    for (int u = (int)tiisg; u < nq; u += 32) {
        int b = u >> 3, ib = u & 7;
        device const uchar *blk = rw + (ulong)b * 98;
        device const float *xb = x0 + b * 256 + ib * 32;
        float t0 = 0, t1 = 0, t2 = 0;
        for (int l = 0; l < 4; l++) {
            float w[8];
            iq3xxs_dec8(blk, ib, l, w);
            device const float *xp = xb + 8 * l;
            for (int j = 0; j < 8; j++) t0 += w[j] * xp[j];
            if (ncol > 1) for (int j = 0; j < 8; j++) t1 += w[j] * xp[xs + j];
            if (ncol > 2) for (int j = 0; j < 8; j++) t2 += w[j] * xp[2 * xs + j];
        }
        s0 += t0;
        if (ncol > 1) s1 += t1;
        if (ncol > 2) s2 += t2;
    }
    float v0 = simd_sum(s0);
    if (tiisg == 0) y0[row] = v0;
    if (ncol > 1) { float v1 = simd_sum(s1); if (tiisg == 0) y0[ys + row] = v1; }
    if (ncol > 2) { float v2 = simd_sum(s2); if (tiisg == 0) y0[2 * ys + row] = v2; }
}

kernel void k_ink2_moe_iq4_nl(INK2_MOE_PARAMS) {
    uint row = tgpig.x * (ntg.x / 32) + sgitg;
    if (row >= (uint)a.n_out || (int)tgpig.y >= a.n_tiles) return;
    const ink2_moe_tile td = tiles[tgpig.y];
    const int ncol = (int)td.n_col;
    const int nb = a.n_in / 32;
    const ulong xs = (ulong)a.n_in;
    const ulong ys = (ulong)a.n_out;
    device const uchar *rw = wb + td.w_off + (ulong)row * nb * 18;
    device const float *x0 = x_all + td.x_off;
    device float *y0 = y_all + td.y_off;
    if (ncol == 4) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int b = (int)tiisg; b < nb; b += 32) {
            device const uchar *blk = rw + (ulong)b * 18;
            float d = (float)*(device const half *)blk;
            device const uchar *q = blk + 2;
            device const float *xp = x0 + b * 32;
            float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            for (int j = 0; j < 16; j++) {
                float wlo = (float)kvalues_iq4nl[q[j] & 0xF];
                float whi = (float)kvalues_iq4nl[q[j] >> 4];
                t0 += wlo * xp[j] + whi * xp[j + 16];
                t1 += wlo * xp[xs + j] + whi * xp[xs + j + 16];
                t2 += wlo * xp[2 * xs + j] + whi * xp[2 * xs + j + 16];
                t3 += wlo * xp[3 * xs + j] + whi * xp[3 * xs + j + 16];
            }
            s0 += d * t0; s1 += d * t1; s2 += d * t2; s3 += d * t3;
        }
        float v0 = simd_sum(s0), v1 = simd_sum(s1), v2 = simd_sum(s2), v3 = simd_sum(s3);
        if (tiisg == 0) { y0[row] = v0; y0[ys + row] = v1; y0[2 * ys + row] = v2; y0[3 * ys + row] = v3; }
        return;
    }
    float s0 = 0, s1 = 0, s2 = 0;
    for (int b = (int)tiisg; b < nb; b += 32) {
        device const uchar *blk = rw + (ulong)b * 18;
        float d = (float)*(device const half *)blk;
        device const uchar *q = blk + 2;
        device const float *xp = x0 + b * 32;
        float t0 = 0, t1 = 0, t2 = 0;
        for (int j = 0; j < 16; j++) {
            float wlo = (float)kvalues_iq4nl[q[j] & 0xF];
            float whi = (float)kvalues_iq4nl[q[j] >> 4];
            t0 += wlo * xp[j] + whi * xp[j + 16];
            if (ncol > 1) t1 += wlo * xp[xs + j] + whi * xp[xs + j + 16];
            if (ncol > 2) t2 += wlo * xp[2 * xs + j] + whi * xp[2 * xs + j + 16];
        }
        s0 += d * t0;
        if (ncol > 1) s1 += d * t1;
        if (ncol > 2) s2 += d * t2;
    }
    float v0 = simd_sum(s0);
    if (tiisg == 0) y0[row] = v0;
    if (ncol > 1) { float v1 = simd_sum(s1); if (tiisg == 0) y0[ys + row] = v1; }
    if (ncol > 2) { float v2 = simd_sum(s2); if (tiisg == 0) y0[2 * ys + row] = v2; }
}

struct ink2_attn_args {
    uint pos, heads, kv_heads, dim;
    uint capacity, row_bytes, window, extent, keys, q8;
    float scale;
};

static inline uint ink2_first_key(uint pos, uint window) {
    return window && pos + 1 > window ? pos + 1 - window : 0;
}

static inline float ink2_ring_value(device const uchar *row, uint col, bool q8) {
    if (!q8) return ((device const float *)row)[col];
    device const uchar *block = row + col / 32 * 34;
    float scale = (float)*(device const half *)block;
    return scale * (float)as_type<char>(block[2 + col % 32]);
}

kernel void k_ink2_logits(device const float *q [[buffer(0)]],
                          device const uchar *keys [[buffer(1)]],
                          device const float *relative [[buffer(2)]],
                          device float *scores [[buffer(3)]],
                          constant ink2_attn_args &a [[buffer(4)]],
                          uint3 tid [[thread_position_in_grid]]) {
    const uint pos = a.pos + tid.z, first = ink2_first_key(pos, a.window), key = first + tid.x;
    if (tid.x >= a.keys || key > pos) return;
    const uint h = tid.y, row = tid.z * a.heads + h;
    const uint channel = h / (a.heads / a.kv_heads) * a.dim;
    device const float *query = q + (ulong)row * a.dim;
    device const uchar *k = keys + (ulong)(key % a.capacity) * a.row_bytes;
    float dot = 0.0f;
    for (uint j = 0; j < a.dim; j++) dot += query[j] * ink2_ring_value(k, channel + j, a.q8);
    const uint lag = pos - key;
    float bias = lag < a.extent ? relative[(ulong)row * a.extent + lag] : 0.0f;
    scores[(ulong)row * a.keys + tid.x] = dot * a.scale + bias;
}

kernel void k_ink2_weighted_values(device const uchar *values [[buffer(0)]],
                                   device const float *sink [[buffer(1)]],
                                   device float *scores [[buffer(2)]],
                                   device float *out [[buffer(3)]],
                                   constant ink2_attn_args &a [[buffer(4)]],
                                   uint2 gid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float s_sum;
    const uint row = gid.x + gid.y * a.heads, pos = a.pos + gid.y;
    const uint first = ink2_first_key(pos, a.window), count = pos + 1 - first;
    const uint channel = gid.x / (a.heads / a.kv_heads) * a.dim;
    device float *logits = scores + (ulong)row * a.keys;
    if (simd_id == 0) {
        float max_logit = sink[row];
        for (uint j = lane; j < count; j += 32) max_logit = max(max_logit, logits[j]);
        max_logit = simd_max(max_logit);

        float sum = lane == 0 ? exp(sink[row] - max_logit) : 0.0f;
        for (uint j = lane; j < count; j += 32) {
            float e = exp(logits[j] - max_logit);
            logits[j] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        if (lane == 0) s_sum = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const float denom = s_sum;
    for (uint j = tid; j < count; j += 128) logits[j] = logits[j] / denom;
    threadgroup_barrier(mem_flags::mem_device);
    const uint start = first % a.capacity;
    const uint n1 = min(count, a.capacity - start);
    const ulong row_bytes = (ulong)a.row_bytes;
    for (uint i = tid; i < a.dim; i += 128) {
        const uint col = channel + i;
        float acc = 0.0f;
        device const uchar *v = values + (ulong)start * row_bytes;
        uint j = 0;
        for (; j + 4 <= n1; j += 4, v += 4 * row_bytes) {
            const float l0 = logits[j], l1 = logits[j + 1], l2 = logits[j + 2], l3 = logits[j + 3];
            const float v0 = ink2_ring_value(v, col, a.q8);
            const float v1 = ink2_ring_value(v + row_bytes, col, a.q8);
            const float v2 = ink2_ring_value(v + 2 * row_bytes, col, a.q8);
            const float v3 = ink2_ring_value(v + 3 * row_bytes, col, a.q8);
            acc += l0 * v0;
            acc += l1 * v1;
            acc += l2 * v2;
            acc += l3 * v3;
        }
        for (; j < n1; j++, v += row_bytes)
            acc += logits[j] * ink2_ring_value(v, col, a.q8);
        v = values;
        for (; j + 4 <= count; j += 4, v += 4 * row_bytes) {
            const float l0 = logits[j], l1 = logits[j + 1], l2 = logits[j + 2], l3 = logits[j + 3];
            const float v0 = ink2_ring_value(v, col, a.q8);
            const float v1 = ink2_ring_value(v + row_bytes, col, a.q8);
            const float v2 = ink2_ring_value(v + 2 * row_bytes, col, a.q8);
            const float v3 = ink2_ring_value(v + 3 * row_bytes, col, a.q8);
            acc += l0 * v0;
            acc += l1 * v1;
            acc += l2 * v2;
            acc += l3 * v3;
        }
        for (; j < count; j++, v += row_bytes)
            acc += logits[j] * ink2_ring_value(v, col, a.q8);
        out[(ulong)row * a.dim + i] = acc;
    }
}

// Qwen4's host indexer supplies the selected K/V positions in increasing
// order. Dense rows carry the full causal span through the same kernel.
struct qwen4_attn_args {
    uint dim, heads, kv_heads, map_stride;
    int k_kind, v_kind;
    ulong k_offset, v_offset, k_stride, v_stride;
    float scale;
};

kernel void k_qwen4_sparse_attention(device const float *q [[buffer(0)]],
                                      device const uchar *k [[buffer(1)]],
                                      device const uchar *v [[buffer(2)]],
                                      device const uint *rows [[buffer(3)]],
                                      device float *scratch [[buffer(4)]],
                                      device float *out [[buffer(5)]],
                                      constant qwen4_attn_args &a [[buffer(6)]],
                                      uint3 gid [[threadgroup_position_in_grid]],
                                      uint3 tid3 [[thread_position_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float reduction[128];
    const uint tid = tid3.x;
    const uint head = gid.x, token = gid.y, kv_head = head / (a.heads / a.kv_heads);
    const ulong row = (ulong)token * a.heads + head;
    device const float *query = q + row * a.dim;
    device float *dst = out + row * a.dim;
    device const uint *map = rows + (ulong)token * a.map_stride;
    const uint count = *map++;
    device float *scores = scratch + row * (a.map_stride - 1);
    const ulong k_head = a.k_kind == 3 ? (ulong)kv_head * a.dim * sizeof(float) : kv_head_off(kv_head, a.dim, a.k_kind);
    const ulong v_head = a.v_kind == 3 ? (ulong)kv_head * a.dim * sizeof(float) : kv_head_off(kv_head, a.dim, a.v_kind);

    for (uint j = simd; j < count; j += 4) {
        device const uchar *key = k + a.k_offset + (ulong)map[j] * a.k_stride + k_head;
        float dot = 0.0f;
        if (a.k_kind == 3) {
            device const float *key_f = (device const float *)key;
            for (uint i = lane; i < a.dim; i += 32) dot += query[i] * key_f[i];
            dot = simd_sum(dot);
        } else {
            dot = kv_dot_coop(key, query, a.dim, a.k_kind, lane);
        }
        if (lane == 0) scores[j] = dot * a.scale;
    }
    threadgroup_barrier(mem_flags::mem_device);

    float mx = -INFINITY;
    for (uint j = tid; j < count; j += 128) mx = max(mx, scores[j]);
    reduction[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 64; step > 0; step /= 2) {
        if (tid < step) reduction[tid] = max(reduction[tid], reduction[tid + step]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mx = reduction[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint j = tid; j < count; j += 128) {
        float e = exp(scores[j] - mx);
        scores[j] = e;
        sum += e;
    }
    reduction[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint step = 64; step > 0; step /= 2) {
        if (tid < step) reduction[tid] += reduction[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = reduction[0];

    for (uint i = tid; i < a.dim; i += 128) {
        float acc = 0.0f;
        for (uint j = 0; j < count; j++) {
            device const uchar *value = v + a.v_offset + (ulong)map[j] * a.v_stride + v_head;
            float vi = a.v_kind == 3 ? ((device const float *)value)[i] : kv_pair(value, i / 2, a.v_kind)[i & 1];
            acc += (scores[j] / sum) * vi;
        }
        dst[i] = acc;
    }
}

// --train-gpu's transposed product on the Apple GPU (Metal training, the backward's dx += W^T dy): for every input
// element i and every column t, dx[t][i] += sum over the rows j of W[j][i] * dy[t][j]. One thread holds one i and up to
// TMVT_COLS columns, and walks the rows in ascending j with an explicit fma per column, a zero dy skipped: the CPU
// trainer's chain (model.c mvt_worker, tests/test_train_gpu.c cpu_mvt) element for element, each W[j][i] decoded with
// dequant_row's own arithmetic. A column's value depends on no other column of the call (the gate holds it batch-
// invariant). Under this library's contract(off) nothing else is fused.
struct tmvt_args { int n_in; int n_out; int nb; int row_bytes; ulong w_off; };
#define TMVT_COLS 8

static inline float tmvt_w_f32(device const uchar *r, int i) { return ((device const float *)r)[i]; }
static inline float tmvt_w_f16(device const uchar *r, int i) { return (float)((device const half *)r)[i]; }
static inline float tmvt_w_bf16(device const uchar *r, int i) {
    return as_type<float>((uint)((device const ushort *)r)[i] << 16);
}
// block_q8_0: fp16 d, 32 int8 codes (34 bytes); dequant_row: d * q
static inline float tmvt_w_q8_0(device const uchar *r, int i) {
    device const uchar *b = r + (i / 32) * 34;
    return (float)*(device const half *)b * (float)as_type<char>(b[2 + i % 32]);
}
// block_q4_0: fp16 d, 16 bytes of nibbles (18 bytes), element l the low nibble of byte l (l < 16) or the high
// nibble of byte l - 16; dequant_row (quants.c dq_q4_0 and its NEON twin): (q - 8) * d
static inline float tmvt_w_q4_0(device const uchar *r, int i) {
    device const uchar *b = r + (i / 32) * 18;
    const int l = i % 32;
    const uchar qb = b[2 + (l & 15)];
    return (float)((int)(l < 16 ? qb & 0xF : qb >> 4) - 8) * (float)*(device const half *)b;
}
// block_q4_1: fp16 d, fp16 m, 16 bytes of nibbles (20 bytes), element l the low nibble of byte l (l < 16) or the
// high nibble of byte l - 16; dequant_row and vec_dot's generic decode (quants.c dq_q4_1): q * d + m, which the
// CPU build contracts into one fma (clang, -ffast-math); this library keeps contraction off, so it is written
static inline float tq41_dq(uint q, float d, float m) { return fma((float)q, d, m); }
static inline float tmvt_w_q4_1(device const uchar *r, int i) {
    device const uchar *b = r + (i / 32) * 20;
    const int l = i % 32;
    const uchar qb = b[4 + (l & 15)];
    return tq41_dq(l < 16 ? qb & 0xF : qb >> 4, (float)*(device const half *)b,
                   (float)*(device const half *)(b + 2));
}
// block_q5_0 / block_q5_1 (Mellum's expert down banks): fp16 d (and for Q5_1 fp16 m), four bytes of fifth bits qh,
// 16 bytes of nibbles (22 / 24 bytes). Element l is the low nibble of byte l (l < 16) or the high nibble of byte
// l - 16, with bit l of qh as its fifth bit. dequant_row and vec_dot's generic decode (quants.c dq_q5_0 /
// dq_q5_1, no NEON twin): (q - 16) * d, nothing to contract; q * d + m, which the CPU build contracts into one fma
// as it does Q4_1's (tq41_dq)
static inline uint tq5_code(device const uchar *qh, device const uchar *qs, int l) {
    const uint h = (uint)qh[0] | ((uint)qh[1] << 8) | ((uint)qh[2] << 16) | ((uint)qh[3] << 24);
    const uchar qb = qs[l & 15];
    return (uint)(l < 16 ? qb & 0xF : qb >> 4) | (((h >> l) & 1u) << 4);
}
static inline float tmvt_w_q5_0(device const uchar *r, int i) {
    device const uchar *b = r + (i / 32) * 22;
    return (float)((int)tq5_code(b + 2, b + 6, i % 32) - 16) * (float)*(device const half *)b;
}
static inline float tmvt_w_q5_1(device const uchar *r, int i) {
    device const uchar *b = r + (i / 32) * 24;
    return tq41_dq(tq5_code(b + 4, b + 8, i % 32), (float)*(device const half *)b,
                   (float)*(device const half *)(b + 2));
}
// Q4_K and Q5_K share a scale/min pair per 32 weights. Q5_K inserts
// 32 high-bit bytes before the nibbles, one bit per sub-block.
static inline float tmvt_qk(device const uchar *b, int i, bool five) {
    const int j = (i % 256) / 32, l = i % 32;
    uchar sc, mn;
    get_scale_min_k4(j, b + 4, &sc, &mn);
    const uchar qb = b[(five ? 48 : 16) + 32 * (j / 2) + l];
    uint q = (j & 1) ? qb >> 4 : qb & 15;
    if (five) q |= ((b[16 + l] >> j) & 1) << 4;
    return (iq_f16(b) * sc) * float(q) - iq_f16(b + 2) * mn;
}
static inline float tmvt_w_q4_K(device const uchar *r, int i) {
    return tmvt_qk(r + (i / 256) * 144, i, false);
}
static inline float tmvt_w_q5_K(device const uchar *r, int i) {
    return tmvt_qk(r + (i / 256) * 176, i, true);
}
static inline float tmvt_w_iq3_s(device const uchar *r, int i) {
    float w[8];
    iq3s_dec8(r + (i / 256) * 110, (i / 32) & 7, (i / 8) & 3, w);
    return w[i & 7];
}
// block_q6_K: 128 bytes of low nibbles, 64 of high bit pairs, 16 int8 scales, fp16 d (210 bytes); dequant_row
// (quants.c dq_q6_K): d * sc * q, in that order, for each 128-element half's four 32-element quarters
static inline float tmvt_w_q6_K(device const uchar *r, int i) {
    device const uchar *b = r + (i / 256) * 210;
    const int e = i % 256, h = e / 128, qq = (e % 128) / 32, l = e % 32;
    device const uchar *ql = b + 64 * h, *qh = b + 128 + 32 * h;
    device const char *sc = (device const char *)(b + 192) + 8 * h;
    const uchar lo = qq & 1 ? ql[l + 32] : ql[l];
    const int q = (int)((qq < 2 ? lo & 0xF : lo >> 4) | (((qh[l] >> (2 * qq)) & 3) << 4)) - 32;
    const float d = (float)*(device const half *)(b + 208);
    return d * (float)sc[l / 16 + 2 * qq] * (float)q;
}

#define TMVT_KERNEL(NAME, WFN)                                                                                         \
kernel void NAME(device const uchar *wb [[buffer(0)]], device const float *dy [[buffer(1)]],                         \
                 device float *dx [[buffer(2)]], constant tmvt_args &a [[buffer(3)]],                                \
                 uint2 gid [[thread_position_in_grid]]) {                                                             \
    const int i = (int)gid.x, t0 = (int)gid.y * TMVT_COLS;                                                            \
    if (i >= a.n_in || t0 >= a.nb) return;                                                                            \
    const int tn = min(TMVT_COLS, a.nb - t0);                                                                         \
    float acc[TMVT_COLS];                                                                                             \
    for (int k = 0; k < tn; k++) acc[k] = dx[(ulong)(t0 + k) * a.n_in + i];                                           \
    device const uchar *r = wb + a.w_off;                                                                             \
    for (int j = 0; j < a.n_out; j++, r += a.row_bytes) {                                                             \
        const float w = WFN(r, i);                                                                                    \
        for (int k = 0; k < tn; k++) {                                                                                \
            const float d = dy[(ulong)(t0 + k) * a.n_out + j];                                                        \
            if (d != 0.0f) acc[k] = fma(w, d, acc[k]);                                                                \
        }                                                                                                             \
    }                                                                                                                 \
    for (int k = 0; k < tn; k++) dx[(ulong)(t0 + k) * a.n_in + i] = acc[k];                                           \
}
TMVT_KERNEL(k_tmvt_f32, tmvt_w_f32)
TMVT_KERNEL(k_tmvt_f16, tmvt_w_f16)
TMVT_KERNEL(k_tmvt_bf16, tmvt_w_bf16)
TMVT_KERNEL(k_tmvt_q8_0, tmvt_w_q8_0)
TMVT_KERNEL(k_tmvt_q4_0, tmvt_w_q4_0)
TMVT_KERNEL(k_tmvt_q4_1, tmvt_w_q4_1)
TMVT_KERNEL(k_tmvt_q5_0, tmvt_w_q5_0)
TMVT_KERNEL(k_tmvt_q5_1, tmvt_w_q5_1)
TMVT_KERNEL(k_tmvt_q4_K, tmvt_w_q4_K)
TMVT_KERNEL(k_tmvt_q6_K, tmvt_w_q6_K)
TMVT_KERNEL(k_tmvt_q5_K, tmvt_w_q5_K)
TMVT_KERNEL(k_tmvt_iq3_s, tmvt_w_iq3_s)

// --train-gpu's forward product in the CPU's own order (Metal training): y[t][j] = vec_dot(row j, x[t]) exactly as
// quants.c's arm64 kernel computes it, the dot every column of the CPU trainer's products takes (t_mv_exact: one
// column, or vec_dot_multi's columns, byte-equal to it). One thread per row and column. Q8_0 (dot_q8_0_neon, dot32 /
// dot32f): per block, four lanes of the first sixteen codes times x, then a fused multiply-add of the second sixteen
// onto them, the four partials summed (t0 + t1) + (t2 + t3), and that fused into the accumulator by the block's
// scale; at the end vaddvq_f32's (a0 + a1) + (a2 + a3). Explicit fma() where the NEON code fuses, nothing else fused
// (this library's contract(off)).
struct tmm_args { int n_in; int n_out; int nb; int row_bytes; ulong w_off; };
static inline float4 tmm_c4(device const char *q) { return float4((float)q[0], (float)q[1], (float)q[2], (float)q[3]); }
static inline float4 tmm_x4(device const float *x) { return float4(x[0], x[1], x[2], x[3]); }
static inline float tmm_hsum(float4 a) { return (a.x + a.y) + (a.z + a.w); }

// The backward projects the per-layer embedding inputs again. At eight or
// more columns the CPU decodes each row before the dot, then accumulates a
// single four-lane vector (vec_dot_f32_tile on arm64). Use the transposed
// kernels' decoders and the same fused steps, including the scalar tail.
#define TMM_PLE_KERNEL(NAME, WFN)                                                                             \
kernel void NAME(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],                   \
                 device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],                           \
                 uint2 gid [[thread_position_in_grid]]) {                                                     \
    int j = (int)gid.x, t = (int)gid.y;                                                                       \
    if (j >= a.n_out || t >= a.nb) return;                                                                    \
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;                                            \
    device const float *xc = x + (ulong)t * a.n_in;                                                           \
    float4 acc = float4(0.0f);                                                                                \
    int i = 0;                                                                                                \
    for (; i + 4 <= a.n_in; i += 4) {                                                                         \
        float4 w = float4(WFN(r, i), WFN(r, i + 1), WFN(r, i + 2), WFN(r, i + 3));                            \
        acc = fma(w, tmm_x4(xc + i), acc);                                                                    \
    }                                                                                                         \
    float s = tmm_hsum(acc);                                                                                  \
    for (; i < a.n_in; i++) s = fma(WFN(r, i), xc[i], s);                                                     \
    y[(ulong)t * a.n_out + j] = s;                                                                            \
}
TMM_PLE_KERNEL(k_tmm_ple_f32, tmvt_w_f32)
TMM_PLE_KERNEL(k_tmm_ple_f16, tmvt_w_f16)
TMM_PLE_KERNEL(k_tmm_ple_bf16, tmvt_w_bf16)
TMM_PLE_KERNEL(k_tmm_ple_q8_0, tmvt_w_q8_0)
TMM_PLE_KERNEL(k_tmm_ple_q4_0, tmvt_w_q4_0)
TMM_PLE_KERNEL(k_tmm_ple_q4_1, tmvt_w_q4_1)
TMM_PLE_KERNEL(k_tmm_ple_q5_0, tmvt_w_q5_0)
TMM_PLE_KERNEL(k_tmm_ple_q5_1, tmvt_w_q5_1)
TMM_PLE_KERNEL(k_tmm_ple_q4_K, tmvt_w_q4_K)
TMM_PLE_KERNEL(k_tmm_ple_q5_K, tmvt_w_q5_K)
TMM_PLE_KERNEL(k_tmm_ple_q6_K, tmvt_w_q6_K)
TMM_PLE_KERNEL(k_tmm_ple_iq3_s, tmvt_w_iq3_s)

kernel void k_tmm_neon_q8_0(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc = float4(0.0f);
    for (int i = 0; i < a.n_in / 32; i++) {
        device const uchar *b = r + (ulong)i * 34;
        device const char *q = (device const char *)(b + 2);
        device const float *xp = xc + i * 32;
        float4 t0 = tmm_c4(q) * tmm_x4(xp);
        float4 t1 = tmm_c4(q + 4) * tmm_x4(xp + 4);
        float4 t2 = tmm_c4(q + 8) * tmm_x4(xp + 8);
        float4 t3 = tmm_c4(q + 12) * tmm_x4(xp + 12);
        t0 = fma(tmm_c4(q + 16), tmm_x4(xp + 16), t0);
        t1 = fma(tmm_c4(q + 20), tmm_x4(xp + 20), t1);
        t2 = fma(tmm_c4(q + 24), tmm_x4(xp + 24), t2);
        t3 = fma(tmm_c4(q + 28), tmm_x4(xp + 28), t3);
        const float d = (float)*(device const half *)b;
        acc = fma((t0 + t1) + (t2 + t3), float4(d), acc);
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc);
}

// Q4_0 (dot_q4_0_neon, dot32 / dot32f on the codes minus 8): the low nibbles against the block's first sixteen x,
// the high nibbles against the next sixteen, in Q8_0's shape
static inline float4 tmm_n8(device const uchar *q, int hi) {
    return hi ? float4((float)((int)(q[0] >> 4) - 8), (float)((int)(q[1] >> 4) - 8),
                       (float)((int)(q[2] >> 4) - 8), (float)((int)(q[3] >> 4) - 8))
              : float4((float)((int)(q[0] & 0xF) - 8), (float)((int)(q[1] & 0xF) - 8),
                       (float)((int)(q[2] & 0xF) - 8), (float)((int)(q[3] & 0xF) - 8));
}
kernel void k_tmm_neon_q4_0(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc = float4(0.0f);
    for (int i = 0; i < a.n_in / 32; i++) {
        device const uchar *b = r + (ulong)i * 18;
        device const uchar *q = b + 2;
        device const float *xp = xc + i * 32;
        float4 t0 = tmm_n8(q, 0) * tmm_x4(xp);
        float4 t1 = tmm_n8(q + 4, 0) * tmm_x4(xp + 4);
        float4 t2 = tmm_n8(q + 8, 0) * tmm_x4(xp + 8);
        float4 t3 = tmm_n8(q + 12, 0) * tmm_x4(xp + 12);
        t0 = fma(tmm_n8(q, 1), tmm_x4(xp + 16), t0);
        t1 = fma(tmm_n8(q + 4, 1), tmm_x4(xp + 20), t1);
        t2 = fma(tmm_n8(q + 8, 1), tmm_x4(xp + 24), t2);
        t3 = fma(tmm_n8(q + 12, 1), tmm_x4(xp + 28), t3);
        const float d = (float)*(device const half *)b;
        acc = fma((t0 + t1) + (t2 + t3), float4(d), acc);
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc);
}

// Q4_1 (vec_dot's generic branch: each block decoded, q * d + m, then dot_f32_row over its 32 values, the blocks'
// sums added in order): dot_f32_row's four accumulators start at zero (an fma onto +0, so a -0 product stays +0),
// take the first sixteen values and then fma the next sixteen, and reduce as vaddvq of (a0 + a1) + (a2 + a3)
static inline float4 tq41_dq4(device const uchar *q, int hi, float d, float m) {
    return hi ? float4(tq41_dq(q[0] >> 4, d, m), tq41_dq(q[1] >> 4, d, m), tq41_dq(q[2] >> 4, d, m),
                       tq41_dq(q[3] >> 4, d, m))
              : float4(tq41_dq(q[0] & 0xF, d, m), tq41_dq(q[1] & 0xF, d, m), tq41_dq(q[2] & 0xF, d, m),
                       tq41_dq(q[3] & 0xF, d, m));
}
kernel void k_tmm_neon_q4_1(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float s = 0.0f;
    for (int i = 0; i < a.n_in / 32; i++) {
        device const uchar *b = r + (ulong)i * 20;
        device const uchar *q = b + 4;
        device const float *xp = xc + i * 32;
        const float d = (float)*(device const half *)b, m = (float)*(device const half *)(b + 2);
        float4 a0 = fma(tq41_dq4(q, 0, d, m), tmm_x4(xp), float4(0.0f));
        float4 a1 = fma(tq41_dq4(q + 4, 0, d, m), tmm_x4(xp + 4), float4(0.0f));
        float4 a2 = fma(tq41_dq4(q + 8, 0, d, m), tmm_x4(xp + 8), float4(0.0f));
        float4 a3 = fma(tq41_dq4(q + 12, 0, d, m), tmm_x4(xp + 12), float4(0.0f));
        a0 = fma(tq41_dq4(q, 1, d, m), tmm_x4(xp + 16), a0);
        a1 = fma(tq41_dq4(q + 4, 1, d, m), tmm_x4(xp + 20), a1);
        a2 = fma(tq41_dq4(q + 8, 1, d, m), tmm_x4(xp + 24), a2);
        a3 = fma(tq41_dq4(q + 12, 1, d, m), tmm_x4(xp + 28), a3);
        s += tmm_hsum((a0 + a1) + (a2 + a3));
    }
    y[(ulong)t * a.n_out + j] = s;
}

// Q5_0 and Q5_1: vec_dot's generic branch as Q4_1's (k_tmm_neon_q4_1): each block decoded by dq_q5_0 / dq_q5_1
// (tmvt_w_q5_0 / _q5_1, the block at r), then dot_f32_row's four accumulators over its 32 values, fma onto +0 for
// the first sixteen and onto them for the next sixteen, reduced (a0 + a1) + (a2 + a3), the blocks' sums added in order
#define TMM_GENERIC32_KERNEL(NAME, BYTES, WFN)                                                                   \
kernel void NAME(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],                      \
                 device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],                              \
                 uint2 gid [[thread_position_in_grid]]) {                                                        \
    const int j = (int)gid.x, t = (int)gid.y;                                                                    \
    if (j >= a.n_out || t >= a.nb) return;                                                                       \
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;                                               \
    device const float *xc = x + (ulong)t * a.n_in;                                                              \
    float s = 0.0f;                                                                                              \
    for (int i = 0; i < a.n_in / 32; i++) {                                                                      \
        device const uchar *b = r + (ulong)i * BYTES;                                                            \
        device const float *xp = xc + i * 32;                                                                    \
        float4 a0 = fma(float4(WFN(b, 0), WFN(b, 1), WFN(b, 2), WFN(b, 3)), tmm_x4(xp), float4(0.0f));           \
        float4 a1 = fma(float4(WFN(b, 4), WFN(b, 5), WFN(b, 6), WFN(b, 7)), tmm_x4(xp + 4), float4(0.0f));       \
        float4 a2 = fma(float4(WFN(b, 8), WFN(b, 9), WFN(b, 10), WFN(b, 11)), tmm_x4(xp + 8), float4(0.0f));     \
        float4 a3 = fma(float4(WFN(b, 12), WFN(b, 13), WFN(b, 14), WFN(b, 15)), tmm_x4(xp + 12), float4(0.0f));  \
        a0 = fma(float4(WFN(b, 16), WFN(b, 17), WFN(b, 18), WFN(b, 19)), tmm_x4(xp + 16), a0);                   \
        a1 = fma(float4(WFN(b, 20), WFN(b, 21), WFN(b, 22), WFN(b, 23)), tmm_x4(xp + 20), a1);                   \
        a2 = fma(float4(WFN(b, 24), WFN(b, 25), WFN(b, 26), WFN(b, 27)), tmm_x4(xp + 24), a2);                   \
        a3 = fma(float4(WFN(b, 28), WFN(b, 29), WFN(b, 30), WFN(b, 31)), tmm_x4(xp + 28), a3);                   \
        s += tmm_hsum((a0 + a1) + (a2 + a3));                                                                    \
    }                                                                                                            \
    y[(ulong)t * a.n_out + j] = s;                                                                               \
}
TMM_GENERIC32_KERNEL(k_tmm_neon_q5_0, 22, tmvt_w_q5_0)
TMM_GENERIC32_KERNEL(k_tmm_neon_q5_1, 24, tmvt_w_q5_1)
#undef TMM_GENERIC32_KERNEL

// The same for the dense float types (dot_f32_row, dot_f16_neon, dot_bf16_neon): four lane accumulators, each a fused
// multiply-add of four weights a 16-element step, summed (a0 + a1) + (a2 + a3) and across lanes; a tail past the last
// whole step added one element at a time onto that sum, as each C tail is written: dot_f32_row's and dot_f16_neon's
// s += w * x unfused (the compiler leaves it so, measured by the gate), bf16_dot_tail's explicit fmaf (DOT_TAIL).
#define TMM_DENSE_KERNEL(NAME, W4, W1, WT, TAIL)                                                                       \
kernel void NAME(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],                          \
                 device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],                                 \
                 uint2 gid [[thread_position_in_grid]]) {                                                              \
    const int j = (int)gid.x, t = (int)gid.y;                                                                          \
    if (j >= a.n_out || t >= a.nb) return;                                                                             \
    device const WT *w = (device const WT *)(wb + a.w_off + (ulong)j * a.row_bytes);                                   \
    device const float *xc = x + (ulong)t * a.n_in;                                                                    \
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);                                \
    int i = 0;                                                                                                         \
    for (; i + 16 <= a.n_in; i += 16) {                                                                                \
        a0 = fma(W4(w + i), tmm_x4(xc + i), a0);                                                                       \
        a1 = fma(W4(w + i + 4), tmm_x4(xc + i + 4), a1);                                                               \
        a2 = fma(W4(w + i + 8), tmm_x4(xc + i + 8), a2);                                                               \
        a3 = fma(W4(w + i + 12), tmm_x4(xc + i + 12), a3);                                                             \
    }                                                                                                                  \
    float s = tmm_hsum((a0 + a1) + (a2 + a3));                                                                         \
    for (; i < a.n_in; i++) s = TAIL(W1(w[i]), xc[i], s);                                                              \
    y[(ulong)t * a.n_out + j] = s;                                                                                     \
}
static inline float4 tmm_f32x4(device const float *w) { return float4(w[0], w[1], w[2], w[3]); }
static inline float tmm_f32x1(float w) { return w; }
static inline float4 tmm_f16x4(device const half *w) { return float4((float)w[0], (float)w[1], (float)w[2], (float)w[3]); }
static inline float tmm_f16x1(half w) { return (float)w; }
static inline float tmm_bf16x1(ushort w) { return as_type<float>((uint)w << 16); }
static inline float4 tmm_bf16x4(device const ushort *w) {
    return float4(tmm_bf16x1(w[0]), tmm_bf16x1(w[1]), tmm_bf16x1(w[2]), tmm_bf16x1(w[3]));
}
static inline float tmm_tail_add(float w, float x, float s) { return s + w * x; }   // two roundings
static inline float tmm_tail_fma(float w, float x, float s) { return fma(w, x, s); }
TMM_DENSE_KERNEL(k_tmm_neon_f32, tmm_f32x4, tmm_f32x1, float, tmm_tail_add)
TMM_DENSE_KERNEL(k_tmm_neon_f16, tmm_f16x4, tmm_f16x1, half, tmm_tail_add)
TMM_DENSE_KERNEL(k_tmm_neon_bf16, tmm_bf16x4, tmm_bf16x1, ushort, tmm_tail_fma)

// Q4_K (dot_q4_K_neon_xs) and Q5_K (dot_q5_K_neon_xs, the same shape plus a fifth bit plane): per 64-element chunk,
// the low nibbles' 32 against x and the high nibbles' against the next 32, each in dot32f's shape, fused into one
// accumulator by d1 and d2; the min term apart, from each 32 x's sum in sum32's shape, msum += m1 * sx1 + m2 * sx2 as
// the C compiler contracts it (the left product fused); at the end vaddvq_f32(acc) - msum. Q5_K's code is the nibble
// plus 16 where the chunk's bit of qh is set (u1 for the low nibbles, u2 for the high, both two bits higher each
// chunk; qh is the block's same 32 bytes for every chunk), an integer below 32 converted exactly, as vaddq_u8 then
// the widening does. One routine for both (tmm_qk_row): Q4_K's instance is the operations it always ran.
static inline float4 tmm_n4(device const uchar *q, int hi) {
    return hi ? float4((float)(q[0] >> 4), (float)(q[1] >> 4), (float)(q[2] >> 4), (float)(q[3] >> 4))
              : float4((float)(q[0] & 0xF), (float)(q[1] & 0xF), (float)(q[2] & 0xF), (float)(q[3] & 0xF));
}
template <bool Q5>
static inline float4 tmm_nq4(device const uchar *q, device const uchar *qh, int hi, uint u) {
    if (!Q5) return tmm_n4(q, hi);
    float4 v;
    for (int k = 0; k < 4; k++)
        v[k] = (float)((hi ? (uint)(q[k] >> 4) : (uint)(q[k] & 0xF)) + ((qh[k] & u) ? 16u : 0u));
    return v;
}
template <bool Q5>
static inline float4 tmm_dot32q(device const uchar *q, device const uchar *qh, int hi, uint u, device const float *x) {
    float4 t0 = tmm_nq4<Q5>(q, qh, hi, u) * tmm_x4(x);
    float4 t1 = tmm_nq4<Q5>(q + 4, qh + 4, hi, u) * tmm_x4(x + 4);
    float4 t2 = tmm_nq4<Q5>(q + 8, qh + 8, hi, u) * tmm_x4(x + 8);
    float4 t3 = tmm_nq4<Q5>(q + 12, qh + 12, hi, u) * tmm_x4(x + 12);
    t0 = fma(tmm_nq4<Q5>(q + 16, qh + 16, hi, u), tmm_x4(x + 16), t0);
    t1 = fma(tmm_nq4<Q5>(q + 20, qh + 20, hi, u), tmm_x4(x + 20), t1);
    t2 = fma(tmm_nq4<Q5>(q + 24, qh + 24, hi, u), tmm_x4(x + 24), t2);
    t3 = fma(tmm_nq4<Q5>(q + 28, qh + 28, hi, u), tmm_x4(x + 28), t3);
    return (t0 + t1) + (t2 + t3);
}
static inline float tmm_sum32(device const float *x) {
    float4 t0 = tmm_x4(x) + tmm_x4(x + 16), t1 = tmm_x4(x + 4) + tmm_x4(x + 20);
    float4 t2 = tmm_x4(x + 8) + tmm_x4(x + 24), t3 = tmm_x4(x + 12) + tmm_x4(x + 28);
    return tmm_hsum((t0 + t1) + (t2 + t3));
}
// block_q4_K: fp16 d, fp16 dmin, 12 scale bytes, 128 code bytes (144); block_q5_K: the same with 32 bytes of the
// fifth bit (qh) after the scales, the codes at 48 (176)
template <bool Q5>
static inline float tmm_qk_row(device const uchar *r, device const float *xc, int n_in) {
    const ulong bs = Q5 ? 176 : 144;
    float4 acc = float4(0.0f);
    float msum = 0.0f;
    for (int i = 0; i < n_in / 256; i++) {
        device const uchar *b = r + (ulong)i * bs, *s = b + 4, *qh = b + 16, *q = b + (Q5 ? 48 : 16);
        const float d = (float)*(device const half *)b, dmin = (float)*(device const half *)(b + 2);
        device const float *xp = xc + i * 256;
        uint u1 = 1, u2 = 2;
        for (int c = 0; c < 4; c++) {
            const int j0 = 2 * c, j1 = 2 * c + 1;
            uint sc0, mn0, sc1, mn1;
            if (j0 < 4) { sc0 = s[j0] & 63; mn0 = s[j0 + 4] & 63; }
            else { sc0 = (s[j0 + 4] & 0xF) | ((s[j0 - 4] >> 6) << 4); mn0 = (s[j0 + 4] >> 4) | ((s[j0] >> 6) << 4); }
            if (j1 < 4) { sc1 = s[j1] & 63; mn1 = s[j1 + 4] & 63; }
            else { sc1 = (s[j1 + 4] & 0xF) | ((s[j1 - 4] >> 6) << 4); mn1 = (s[j1 + 4] >> 4) | ((s[j1] >> 6) << 4); }
            const float d1 = d * (float)sc0, m1 = dmin * (float)mn0, d2 = d * (float)sc1, m2 = dmin * (float)mn1;
            const float4 t1 = tmm_dot32q<Q5>(q, qh, 0, u1, xp), t2 = tmm_dot32q<Q5>(q, qh, 1, u2, xp + 32);
            const float sx1 = tmm_sum32(xp), sx2 = tmm_sum32(xp + 32);
            acc = fma(t1, float4(d1), acc);
            acc = fma(t2, float4(d2), acc);
            msum = msum + fma(m1, sx1, m2 * sx2);
            q += 32;
            xp += 64;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return tmm_hsum(acc) - msum;
}
kernel void k_tmm_neon_q4_K(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    y[(ulong)t * a.n_out + j] = tmm_qk_row<false>(wb + a.w_off + (ulong)j * a.row_bytes, x + (ulong)t * a.n_in, a.n_in);
}
kernel void k_tmm_neon_q5_K(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    y[(ulong)t * a.n_out + j] = tmm_qk_row<true>(wb + a.w_off + (ulong)j * a.row_bytes, x + (ulong)t * a.n_in, a.n_in);
}

// IQ3_S (dot_iq3_s_neon): per 32-weight sub-block, its eight 4-weight groups from the grid (neon_iq3s_w32: the grid
// word qs[g] | bit g of the sub-block's qh byte << 8, its four bytes as floats, each sign bit of signs[...] flipping
// the float's sign bit, so a zero magnitude becomes -0.0 as the CPU's XOR does; groups 0-3 in fa, 4-7 in fb) in
// dot32f's shape (four products, four fused multiply-adds, (t0 + t1) + (t2 + t3)), fused into one accumulator by
// db = d * (1 + 2 * scale nibble); at the end vaddvq_f32(acc). block_iq3_s: fp16 d, 64 qs, 8 qh, 32 signs, 4 scales.
static inline float4 tmm_iq3s_w4(device const uchar *qs, uint h, int g, uchar s, int hi) {
    const uint gw = kiq3s_grid[(uint)qs[g] | (((h >> g) & 1u) << 8)];
    uint4 b = as_type<uint4>(float4((float)(gw & 0xFFu), (float)((gw >> 8) & 0xFFu), (float)((gw >> 16) & 0xFFu),
                                    (float)(gw >> 24)));
    for (int j = 0; j < 4; j++)
        if ((s >> (4 * hi + j)) & 1) b[j] ^= 0x80000000u;
    return as_type<float4>(b);
}
kernel void k_tmm_neon_iq3_s(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                             device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc = float4(0.0f);
    for (int i = 0; i < a.n_in / 256; i++) {
        device const uchar *b = r + (ulong)i * 110, *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106;
        const float d = (float)*(device const half *)b;
        device const float *xp = xc + i * 256;
        for (int ib = 0; ib < 8; ib++) {
            const float db = d * (float)(1 + 2 * ((scales[ib / 2] >> (4 * (ib & 1))) & 0xF));
            const uint h = qh[ib];
            device const float *xs = xp + 32 * ib;
            float4 t0 = tmm_iq3s_w4(qs, h, 0, signs[0], 0) * tmm_x4(xs);
            float4 t1 = tmm_iq3s_w4(qs, h, 1, signs[0], 1) * tmm_x4(xs + 4);
            float4 t2 = tmm_iq3s_w4(qs, h, 2, signs[1], 0) * tmm_x4(xs + 8);
            float4 t3 = tmm_iq3s_w4(qs, h, 3, signs[1], 1) * tmm_x4(xs + 12);
            t0 = fma(tmm_iq3s_w4(qs, h, 4, signs[2], 0), tmm_x4(xs + 16), t0);
            t1 = fma(tmm_iq3s_w4(qs, h, 5, signs[2], 1), tmm_x4(xs + 20), t1);
            t2 = fma(tmm_iq3s_w4(qs, h, 6, signs[3], 0), tmm_x4(xs + 24), t2);
            t3 = fma(tmm_iq3s_w4(qs, h, 7, signs[3], 1), tmm_x4(xs + 28), t3);
            acc = fma((t0 + t1) + (t2 + t3), float4(db), acc);
            qs += 8;
            signs += 4;
        }
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc);
}

// IQ2_XXS and NVFP4 in --train-gpu (Nemotron 3.5 Bolt's experts and its scaled SSM projections), in the CPU trainer's
// own order. The transposed product (matvec_t: dequant_row, then the ascending-row fmaf chain; a scaled tensor's row
// multiplied by its companion first): tmvt_w_iq2_xxs decodes dq_iq2_xxs's value (db * +-grid, iq2xxs_dec8's
// arithmetic), tmvt_w_nvfp4 dq_nvfp4's (the E2M1 value times its UE4M3 sub-block scale, an exact product), and
// k_tmvt_nvfp4 multiplies it by the companion (buffer 4) before the chain.
static inline float tmvt_w_iq2_xxs(device const uchar *r, int i) {
    device const uchar *b = r + (i / 256) * 66;
    const int e = i % 256, ib = e / 32, l = (e % 32) / 8, j = e % 8;
    float w[8];
    iq2xxs_dec8(b, ib, l, w);
    return w[j];
}
static inline float tnv_ue4m3(uint u) {   // quants.c ue4m3_to_fp32: 0x00 and 0x7F are 0
    if (u == 0u || u == 0x7Fu) return 0.0f;
    const int ex = (int)((u >> 3) & 15u), man = (int)(u & 7u);
    return ex == 0 ? ldexp((float)man, -9) : ldexp(1.0f + (float)man / 8.0f, ex - 7);
}
static inline float tmvt_w_nvfp4(device const uchar *r, int i) {
    device const uchar *b = r + (i / 64) * 36;
    const int e = i % 64, sub = e / 16, k = e % 16;
    const uint code = (b[4 + sub * 8 + (k & 7)] >> (k >= 8 ? 4 : 0)) & 15u;
    return kv_mxfp4[code] * tnv_ue4m3(b[sub]);
}
TMVT_KERNEL(k_tmvt_iq2_xxs, tmvt_w_iq2_xxs)
kernel void k_tmvt_nvfp4(device const uchar *wb [[buffer(0)]], device const float *dy [[buffer(1)]],
                         device float *dx [[buffer(2)]], constant tmvt_args &a [[buffer(3)]],
                         constant float &sc [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const int i = (int)gid.x, t0 = (int)gid.y * TMVT_COLS;
    if (i >= a.n_in || t0 >= a.nb) return;
    const int tn = min(TMVT_COLS, a.nb - t0);
    float acc[TMVT_COLS];
    for (int k = 0; k < tn; k++) acc[k] = dx[(ulong)(t0 + k) * a.n_in + i];
    device const uchar *r = wb + a.w_off;
    for (int j = 0; j < a.n_out; j++, r += a.row_bytes) {
        const float w = tmvt_w_nvfp4(r, i) * sc;
        for (int k = 0; k < tn; k++) {
            const float d = dy[(ulong)(t0 + k) * a.n_out + j];
            if (d != 0.0f) acc[k] = fma(w, d, acc[k]);
        }
    }
    for (int k = 0; k < tn; k++) dx[(ulong)(t0 + k) * a.n_in + i] = acc[k];
}

// The NVFP4 forward follows dot_nvfp4_neon on arm64. Each 64-value block has two halves of 16 code bytes.
// Route their low and high nibbles through the doubled
// E2M1 table (kvalues_mxfp4_i8) into an even sub-block (the first eight bytes' low then high nibbles) and an odd one
// (the last eight's), each dotted by dot16 (two products, two fused steps, their sum) and fused into its own
// accumulator by the halved UE4M3 scale; the two accumulators added, then summed across the lanes. The caller applies
// a scale companion (dot * scale + bias, as mv_rows)
constant float tnv_kv2[16] = { 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
                               0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f };
static inline float4 tnv_dot16(thread const float *f, device const float *xx) {
    float4 t0 = float4(f[0], f[1], f[2], f[3]) * tmm_x4(xx);
    float4 t1 = float4(f[4], f[5], f[6], f[7]) * tmm_x4(xx + 4);
    t0 = fma(float4(f[8], f[9], f[10], f[11]), tmm_x4(xx + 8), t0);
    t1 = fma(float4(f[12], f[13], f[14], f[15]), tmm_x4(xx + 12), t1);
    return t0 + t1;
}
kernel void k_tmm_neon_nvfp4(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                             device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (int i = 0; i < a.n_in / 64; i++) {
        device const uchar *b = r + (ulong)i * 36;
        device const float *xp = xc + i * 64;
        for (int h = 0; h < 2; h++) {
            device const uchar *q = b + 4 + 16 * h;
            float e[16], o[16];
            for (int k = 0; k < 8; k++) {
                e[k] = tnv_kv2[q[k] & 15u];     e[k + 8] = tnv_kv2[q[k] >> 4];
                o[k] = tnv_kv2[q[8 + k] & 15u]; o[k + 8] = tnv_kv2[q[8 + k] >> 4];
            }
            acc0 = fma(tnv_dot16(e, xp + 32 * h), float4(0.5f * tnv_ue4m3(b[2 * h])), acc0);
            acc1 = fma(tnv_dot16(o, xp + 32 * h + 16), float4(0.5f * tnv_ue4m3(b[2 * h + 1])), acc1);
        }
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc0 + acc1);
}

// The block-256 types vec_dot takes through its generic branch on arm64 (Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M), in
// --train-gpu: each block decoded as dequant_block decodes it (the NEON dequant, eight values at a time below), then
// dot_f32_row over its 256 values (four lane accumulators, sixteen fused steps from +0, (a0 + a1) + (a2 + a3), summed
// across the lanes), the blocks' sums added in order; the transposed product decodes the
// element the same way and takes matvec_t's ascending-row fmaf chain. The IQ decoders are the inference library's own
// (iq2xxs_dec8, iq2xs_dec8, iq2s_dec8, iq1s_dec8, iq1m_dec8: dq_*_neon's products in its order); Q2_K decodes here. Q3_K uses the generic decoder only for transpose and PLE.
// Q2_K (84 bytes: 16 scale bytes, 64 code bytes, fp16 d and dmin), dq_q2_K_neon: element e of half h = e / 128, plane
// p = (e % 128) / 32, lane j = e % 32 is (qs[32h + j] >> 2p) & 3, scaled through st16fm: fma(q, d * (sc & 15),
// -(dmin * (sc >> 4))) with sc = scales[8h + 2p + (j >= 16)]
static inline void tq2k_dec8(device const uchar *blk, int ib, int l, thread float *w) {
    const int h = ib / 4, p = ib % 4;
    const float d = (float)*(device const half *)(blk + 80), dmin = (float)*(device const half *)(blk + 82);
    const uint sc = blk[8 * h + 2 * p + (l >= 2 ? 1 : 0)];
    const float dl = d * (float)(sc & 15u), ml = dmin * (float)(sc >> 4);
    device const uchar *q = blk + 16 + 32 * h + 8 * l;
    for (int j = 0; j < 8; j++) w[j] = fma((float)((q[j] >> (2 * p)) & 3u), dl, -ml);
}
// Q3_K (110 bytes: 32 high-bit bytes, 64 code bytes, 12 scale bytes, fp16 d), dq_q3_K_neon: the two low bits of
// element e as Q2_K's, minus 4 where its high bit (hmask[j], bit 4h + p) is clear, times d * (scale - 32) (q3k_scales'
// shuffle, the CPU's aux words)
static inline void tq3k_dec8(device const uchar *blk, int ib, int l, thread float *w) {
    const int h = ib / 4, p = ib % 4;
    char sc[16];
    q3k_scales(blk + 96, sc);
    const float d = (float)*(device const half *)(blk + 108);
    const float dl = d * (float)(sc[8 * h + 2 * p + (l >= 2 ? 1 : 0)] - 32);
    const uint m = 1u << (4 * h + p);
    device const uchar *q = blk + 32 + 32 * h + 8 * l, *hm = blk + 8 * l;
    for (int j = 0; j < 8; j++) {
        const int v = (int)((q[j] >> (2 * p)) & 3u) - ((hm[j] & m) ? 0 : 4);
        w[j] = (float)v * dl;
    }
}
#define TMM_GENERIC256_KERNEL(NAME, BYTES, DEC8)                                                                  \
kernel void NAME(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],                      \
                 device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],                              \
                 uint2 gid [[thread_position_in_grid]]) {                                                        \
    const int j = (int)gid.x, t = (int)gid.y;                                                                    \
    if (j >= a.n_out || t >= a.nb) return;                                                                       \
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;                                               \
    device const float *xc = x + (ulong)t * a.n_in;                                                              \
    float s = 0.0f;                                                                                              \
    for (int i = 0; i < a.n_in / 256; i++) {                                                                     \
        device const uchar *b = r + (ulong)i * BYTES;                                                            \
        device const float *xp = xc + i * 256;                                                                   \
        float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };                              \
        for (int ib = 0; ib < 8; ib++)                                                                           \
            for (int l = 0; l < 4; l++) {                                                                        \
                float w[8];                                                                                      \
                DEC8(b, ib, l, w);                                                                               \
                const int e0 = ib * 32 + l * 8, g = (e0 % 16) / 4;                                               \
                acc[g] = fma(float4(w[0], w[1], w[2], w[3]), tmm_x4(xp + e0), acc[g]);                           \
                acc[g + 1] = fma(float4(w[4], w[5], w[6], w[7]), tmm_x4(xp + e0 + 4), acc[g + 1]);               \
            }                                                                                                    \
        s += tmm_hsum((acc[0] + acc[1]) + (acc[2] + acc[3]));                                                    \
    }                                                                                                            \
    y[(ulong)t * a.n_out + j] = s;                                                                               \
}
#define TMVT_W_GENERIC256(NAME, BYTES, DEC8)                                                                      \
static inline float NAME(device const uchar *r, int i) {                                                         \
    device const uchar *b = r + (i / 256) * BYTES;                                                               \
    const int e = i % 256;                                                                                       \
    float w[8];                                                                                                  \
    DEC8(b, e / 32, (e % 32) / 8, w);                                                                            \
    return w[e % 8];                                                                                             \
}
TMVT_W_GENERIC256(tmvt_w_q2_K_t, 84, tq2k_dec8)
TMVT_KERNEL(k_tmvt_q2_K, tmvt_w_q2_K_t)
TMM_GENERIC256_KERNEL(k_tmm_neon_q2_K, 84, tq2k_dec8)
TMM_PLE_KERNEL(k_tmm_ple_q2_K, tmvt_w_q2_K_t)
TMVT_W_GENERIC256(tmvt_w_q3_K_t, 110, tq3k_dec8)
TMVT_KERNEL(k_tmvt_q3_K, tmvt_w_q3_K_t)
// Match dot_q3_K_neon: dot the unscaled signed codes in groups of 16, then
// fuse each group scale into one accumulator carried across all blocks.
kernel void k_tmm_neon_q3_K(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc = float4(0.0f);
    for (int i = 0; i < a.n_in / 256; i++) {
        device const uchar *b = r + (ulong)i * 110;
        char sc[16];
        q3k_scales(b + 96, sc);
        const float d = (float)*(device const half *)(b + 108);
        for (int g = 0; g < 16; g++) {
            const int lane = (g & 1) * 16;
            const int shift = 2 * ((g / 2) % 4);
            const uint mask = 1u << (g / 2);
            device const uchar *q = b + 32 + 32 * (g / 8) + lane;
            float v[16];
            for (int k = 0; k < 16; k++)
                v[k] = (float)((int)((q[k] >> shift) & 3u) - ((b[lane + k] & mask) ? 0 : 4));
            acc = fma(tnv_dot16(v, xc + i * 256 + g * 16), float4(d * (float)(sc[g] - 32)), acc);
        }
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc);
}
TMM_PLE_KERNEL(k_tmm_ple_q3_K, tmvt_w_q3_K_t)
TMM_GENERIC256_KERNEL(k_tmm_neon_iq2_xxs, 66, iq2xxs_dec8)
TMM_PLE_KERNEL(k_tmm_ple_iq2_xxs, tmvt_w_iq2_xxs)
TMVT_W_GENERIC256(tmvt_w_iq2_xs, 74, iq2xs_dec8)
TMVT_KERNEL(k_tmvt_iq2_xs, tmvt_w_iq2_xs)
TMM_GENERIC256_KERNEL(k_tmm_neon_iq2_xs, 74, iq2xs_dec8)
TMM_PLE_KERNEL(k_tmm_ple_iq2_xs, tmvt_w_iq2_xs)
TMVT_W_GENERIC256(tmvt_w_iq2_s, 82, iq2s_dec8)
TMVT_KERNEL(k_tmvt_iq2_s, tmvt_w_iq2_s)
TMM_GENERIC256_KERNEL(k_tmm_neon_iq2_s, 82, iq2s_dec8)
TMM_PLE_KERNEL(k_tmm_ple_iq2_s, tmvt_w_iq2_s)
TMVT_W_GENERIC256(tmvt_w_iq1_s, 50, iq1s_dec8)
TMVT_KERNEL(k_tmvt_iq1_s, tmvt_w_iq1_s)
TMM_GENERIC256_KERNEL(k_tmm_neon_iq1_s, 50, iq1s_dec8)
TMM_PLE_KERNEL(k_tmm_ple_iq1_s, tmvt_w_iq1_s)
TMVT_W_GENERIC256(tmvt_w_iq1_m, 56, iq1m_dec8)
TMVT_KERNEL(k_tmvt_iq1_m, tmvt_w_iq1_m)
TMM_GENERIC256_KERNEL(k_tmm_neon_iq1_m, 56, iq1m_dec8)
TMM_PLE_KERNEL(k_tmm_ple_iq1_m, tmvt_w_iq1_m)

// The types with a NEON dot of their own (IQ4_NL, IQ4_XS, IQ3_XXS, Q2_0: the Qwen 3.8 and Qwen4 mixes), in
// --train-gpu, each in its CPU kernel's order. Their 32-value dots are dot32 / dot32f: the first sixteen values'
// products (four lanes of four), the next sixteen fused onto them, then (t0 + t1) + (t2 + t3) lane by lane.
static inline float4 tdot32(thread const float *v, device const float *x) {
    float4 t0 = float4(v[0], v[1], v[2], v[3]) * tmm_x4(x);
    float4 t1 = float4(v[4], v[5], v[6], v[7]) * tmm_x4(x + 4);
    float4 t2 = float4(v[8], v[9], v[10], v[11]) * tmm_x4(x + 8);
    float4 t3 = float4(v[12], v[13], v[14], v[15]) * tmm_x4(x + 12);
    t0 = fma(float4(v[16], v[17], v[18], v[19]), tmm_x4(x + 16), t0);
    t1 = fma(float4(v[20], v[21], v[22], v[23]), tmm_x4(x + 20), t1);
    t2 = fma(float4(v[24], v[25], v[26], v[27]), tmm_x4(x + 24), t2);
    t3 = fma(float4(v[28], v[29], v[30], v[31]), tmm_x4(x + 28), t3);
    return (t0 + t1) + (t2 + t3);
}
// 32 IQ4 codes from 16 bytes (dot_iq4_nl_neon's table lookups): the low nibbles are values 0..15, the high 16..31
static inline void tiq4_vals(device const uchar *q, thread float *v) {
    for (int k = 0; k < 16; k++) {
        v[k] = (float)kvalues_iq4nl[q[k] & 15u];
        v[16 + k] = (float)kvalues_iq4nl[q[k] >> 4];
    }
}
// IQ4_NL (18 bytes: fp16 d, 16 code bytes), dot_iq4_nl_neon: acc += dot32 * d fused, summed across the lanes at the end
kernel void k_tmm_neon_iq4_nl(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                              device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc = float4(0.0f);
    for (int i = 0; i < a.n_in / 32; i++) {
        device const uchar *b = r + (ulong)i * 18;
        float v[32];
        tiq4_vals(b + 2, v);
        acc = fma(tdot32(v, xc + i * 32), float4((float)*(device const half *)b), acc);
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc);
}
// IQ4_XS (136 bytes: fp16 d, u16 scales_h, 4 scales_l bytes, 128 code bytes), dot_iq4_xs_neon: per 32-value sub-block
// s += d * (ls - 32) * vaddvq(dot32), the product's last multiply fused with the add as the compiler contracts it
kernel void k_tmm_neon_iq4_xs(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                              device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float s = 0.0f;
    for (int i = 0; i < a.n_in / 256; i++) {
        device const uchar *b = r + (ulong)i * 136;
        const float d = (float)*(device const half *)b;
        const uint sh = (uint)b[2] | ((uint)b[3] << 8);
        for (int ib = 0; ib < 8; ib++) {
            const int ls = (int)(((b[4 + ib / 2] >> (4 * (ib % 2))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4));
            float v[32];
            tiq4_vals(b + 8 + 16 * ib, v);
            s = fma(d * (float)(ls - 32), tmm_hsum(tdot32(v, xc + i * 256 + 32 * ib)), s);
        }
    }
    y[(ulong)t * a.n_out + j] = s;
}
// IQ3_XXS (98 bytes: fp16 d, 64 grid-index bytes, 32 bytes of scale-and-sign words), dot_iq3_xxs_neon: each 32-value
// sub-block's signed grid values (neon_iq3xxs_w32: grid magnitudes, the sign bits XORed in) dotted by dot32f, then
// acc += that * db fused (db = d * (0.5 + ls) * 0.5), summed across the lanes at the end
static inline void tiq3xxs_vals(device const uchar *blk, int ib, thread float *v) {
    device const uchar *qs = blk + 2 + 8 * ib;
    const uint aux = iq_ld32(blk + 66 + 4 * ib);
    for (int l = 0; l < 4; l++) {
        const uint g1 = kiq3xxs_grid[qs[2 * l]], g2 = kiq3xxs_grid[qs[2 * l + 1]];
        const uint signs = iq_signs7((aux >> (7 * l)) & 127);
        for (int k = 0; k < 4; k++) {
            v[8 * l + k] = iq_w4(g1, k, signs);
            v[8 * l + 4 + k] = iq_w4(g2, k, signs >> 4);
        }
    }
}
kernel void k_tmm_neon_iq3_xxs(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                               device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc = float4(0.0f);
    for (int i = 0; i < a.n_in / 256; i++) {
        device const uchar *b = r + (ulong)i * 98;
        const float d = iq_f16(b);
        for (int ib = 0; ib < 8; ib++) {
            const uint aux = iq_ld32(b + 66 + 4 * ib);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            float v[32];
            tiq3xxs_vals(b, ib, v);
            acc = fma(tdot32(v, xc + i * 256 + 32 * ib), float4(db), acc);
        }
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc);
}
// Q2_0 (18 bytes: fp16 d, 16 bytes of 2-bit codes, value j = ((qs[j / 4] >> 2(j % 4)) & 3) - 1), dot_q2_0_neon: the
// block's two dot32s added lane by lane, acc += that * d fused, summed across the lanes at the end
kernel void k_tmm_neon_q2_0(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc = float4(0.0f);
    for (int i = 0; i < a.n_in / 64; i++) {
        device const uchar *b = r + (ulong)i * 18;
        float v[64];
        for (int k = 0; k < 64; k++) v[k] = (float)((int)((b[2 + k / 4] >> (2 * (k % 4))) & 3u) - 1);
        const float4 tt = tdot32(v, xc + i * 64) + tdot32(v + 32, xc + i * 64 + 32);
        acc = fma(tt, float4((float)*(device const half *)b), acc);
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc);
}
// Their transposed products: dequant_row's values (the NEON dequants: table or code value times d or d * (ls - 32),
// IQ3_XXS's db * +-grid as iq3xxs_dec8), then matvec_t's chain
static inline float tmvt_w_iq4_nl(device const uchar *r, int i) {
    device const uchar *b = r + (i / 32) * 18;
    const int k = i % 32;
    const uint code = k < 16 ? (b[2 + k] & 15u) : (b[2 + k - 16] >> 4);
    return (float)kvalues_iq4nl[code] * (float)*(device const half *)b;
}
static inline float tmvt_w_iq4_xs(device const uchar *r, int i) {
    device const uchar *b = r + (i / 256) * 136;
    const int e = i % 256, ib = e / 32, k = e % 32;
    const uint sh = (uint)b[2] | ((uint)b[3] << 8);
    const int ls = (int)(((b[4 + ib / 2] >> (4 * (ib % 2))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4));
    const float dl = (float)*(device const half *)b * (float)(ls - 32);
    device const uchar *q = b + 8 + 16 * ib;
    const uint code = k < 16 ? (q[k] & 15u) : (q[k - 16] >> 4);
    return (float)kvalues_iq4nl[code] * dl;
}
TMVT_W_GENERIC256(tmvt_w_iq3_xxs, 98, iq3xxs_dec8)
static inline float tmvt_w_q2_0(device const uchar *r, int i) {
    device const uchar *b = r + (i / 64) * 18;
    const int k = i % 64;
    return (float)((int)((b[2 + k / 4] >> (2 * (k % 4))) & 3u) - 1) * (float)*(device const half *)b;
}
TMVT_KERNEL(k_tmvt_iq4_nl, tmvt_w_iq4_nl)
TMVT_KERNEL(k_tmvt_iq4_xs, tmvt_w_iq4_xs)
TMVT_KERNEL(k_tmvt_iq3_xxs, tmvt_w_iq3_xxs)
TMVT_KERNEL(k_tmvt_q2_0, tmvt_w_q2_0)

// MXFP4 (17 bytes: the E8M0 exponent, 16 code bytes; gpt-oss's experts) on f32 activations, dot_mxfp4_neon: per block
// dot32 over kvalues_mxfp4_i8's codes (the low nibbles values 0..15, the high 16..31), then acc += t * the halved
// scale fused, summed across the lanes at the end; the transposed product dq_mxfp4_neon's code * scale, then
// matvec_t's chain. The halved scale is g_e8m0_half bit for bit: 2^(e - 128), its subnormals at e 0 and 1, inf at
// 255. NemoChonk's MXFP4 keeps its own canonical-Q8 path (nc_tr_mxfp4_q8, nc_tr_tmvt_mxfp4), which train_mtl selects
// for that engine before these tables are read.
constant int tmx4_i8[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
static inline float tmx4_half_scale(uint e) {
    if (e == 0u) return as_type<float>(0x00200000u);
    if (e == 1u) return as_type<float>(0x00400000u);
    if (e == 255u) return as_type<float>(0x7F800000u);
    return as_type<float>((e - 1u) << 23);
}
static inline void tmx4_vals(device const uchar *q, thread float *v) {
    for (int k = 0; k < 16; k++) {
        v[k] = (float)tmx4_i8[q[k] & 15u];
        v[16 + k] = (float)tmx4_i8[q[k] >> 4];
    }
}
kernel void k_tmm_neon_mxfp4(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                             device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc = float4(0.0f);
    for (int i = 0; i < a.n_in / 32; i++) {
        device const uchar *b = r + (ulong)i * 17;
        float v[32];
        tmx4_vals(b + 1, v);
        acc = fma(tdot32(v, xc + i * 32), float4(tmx4_half_scale((uint)b[0])), acc);
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc);
}
static inline float tmvt_w_mxfp4(device const uchar *r, int i) {
    device const uchar *b = r + (i / 32) * 17;
    const int k = i % 32;
    const uint code = k < 16 ? (b[1 + k] & 15u) : (b[1 + k - 16] >> 4);
    return (float)tmx4_i8[code] * tmx4_half_scale((uint)b[0]);
}
TMVT_KERNEL(k_tmvt_mxfp4, tmvt_w_mxfp4)
TMM_PLE_KERNEL(k_tmm_ple_mxfp4, tmvt_w_mxfp4)

TMM_PLE_KERNEL(k_tmm_ple_iq4_nl, tmvt_w_iq4_nl)
TMM_PLE_KERNEL(k_tmm_ple_iq4_xs, tmvt_w_iq4_xs)
TMM_PLE_KERNEL(k_tmm_ple_iq3_xxs, tmvt_w_iq3_xxs)
TMM_PLE_KERNEL(k_tmm_ple_q2_0, tmvt_w_q2_0)
#undef TMVT_W_GENERIC256
#undef TMM_GENERIC256_KERNEL
#undef TMM_PLE_KERNEL

// Q6_K (dot_q6_K_neon): per 128-element half and 16-element base, four sixteens of codes in dot16f's shape (two
// products, two fused multiply-adds, summed), each fused into one accumulator by d * sc (rounded, then broadcast), in
// the order q1 q2 q3 q4; at the end vaddvq_f32(acc).
static inline float4 tmm_q6(device const uchar *ql, device const uchar *qh, int qq) {
    float4 v;
    for (int k = 0; k < 4; k++) {
        const uchar lo = qq & 1 ? ql[k + 32] : ql[k];
        v[k] = (float)((int)((qq < 2 ? lo & 0xF : lo >> 4) | (((qh[k] >> (2 * qq)) & 3) << 4)) - 32);
    }
    return v;
}
static inline float4 tmm_dot16q6(device const uchar *ql, device const uchar *qh, int qq, device const float *x) {
    float4 t0 = tmm_q6(ql, qh, qq) * tmm_x4(x);
    float4 t1 = tmm_q6(ql + 4, qh + 4, qq) * tmm_x4(x + 4);
    t0 = fma(tmm_q6(ql + 8, qh + 8, qq), tmm_x4(x + 8), t0);
    t1 = fma(tmm_q6(ql + 12, qh + 12, qq), tmm_x4(x + 12), t1);
    return t0 + t1;
}
kernel void k_tmm_neon_q6_K(device const uchar *wb [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant tmm_args &a [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, t = (int)gid.y;
    if (j >= a.n_out || t >= a.nb) return;
    device const uchar *r = wb + a.w_off + (ulong)j * a.row_bytes;
    device const float *xc = x + (ulong)t * a.n_in;
    float4 acc = float4(0.0f);
    for (int i = 0; i < a.n_in / 256; i++) {
        device const uchar *b = r + (ulong)i * 210;
        device const uchar *ql = b, *qh = b + 128;
        device const char *sc = (device const char *)(b + 192);
        const float d = (float)*(device const half *)(b + 208);
        device const float *xp = xc + i * 256;
        for (int half_ = 0; half_ < 2; half_++) {
            for (int base = 0; base < 32; base += 16) {
                const int is = base / 16;
                acc = fma(tmm_dot16q6(ql + base, qh + base, 0, xp + base), float4(d * (float)sc[is]), acc);
                acc = fma(tmm_dot16q6(ql + base, qh + base, 1, xp + 32 + base), float4(d * (float)sc[2 + is]), acc);
                acc = fma(tmm_dot16q6(ql + base, qh + base, 2, xp + 64 + base), float4(d * (float)sc[4 + is]), acc);
                acc = fma(tmm_dot16q6(ql + base, qh + base, 3, xp + 96 + base), float4(d * (float)sc[6 + is]), acc);
            }
            ql += 64; qh += 32; sc += 8; xp += 128;
        }
    }
    y[(ulong)t * a.n_out + j] = tmm_hsum(acc);
}

// ---- Inkling 2 Mini's LoRA training on Metal (--train-gpu): the reference route's two weight products, each exactly
// the host loop's arithmetic per output, plus a guard. The host loops (src/inkling2.c ink2_matvec, src/inkling2_bwd.c
// b_mvT_range) are serial: y = sum_i w[i] x[i], each product rounded then added (contraction off), ascending i, from
// 0; and dx = fmaf(w[o], dy[o], dx) for ascending o, from the caller's dx, skipping a dy that is zero. One thread per
// output runs the same chain, so the order needs no reduction at all. What the device cannot promise is the range:
// it flushes float32 subnormals (measured with this library's Safe and precise options and the pragma), and its NaN
// bits are its own. The guard sets an output's flag, from the values' bits (a flushed value cannot hide one), where
// the chain could leave the range both sides compute alike: an operand subnormal or below 2^-102, a product of
// nonzero operands below 2^-100, a running sum below 2^-102 (or, under fma, cancelled to zero), a NaN result. Below
// none of those, every add has operands that are zero or at least 2^-102, so its exact result is zero or at least
// 2^-125, a normal float, and fma likewise: the device's bits are the host's. A flagged output is the host's to
// compute (src/inkling2_model.c recomputes it with the CPU's loop from the caller's untouched input).
// skip: the transposed chain skips a dy that is zero (the dense backward's b_mvT_range) or not (the experts')
struct ink2_tr_dims { uint n_out, n_in, T, x_stride, y_stride, skip; };

static inline bool ink2_tr_tiny(float v) {
    const uint b = as_type<uint>(v) & 0x7fffffffu;
    return b != 0u && b < (25u << 23);          // nonzero and below 2^-102 (subnormals included)
}
static inline bool ink2_tr_nz(float v) { return (as_type<uint>(v) & 0x7fffffffu) != 0u; }
static inline bool ink2_tr_small_product(float p) { return (as_type<uint>(p) & 0x7fffffffu) < (27u << 23); }   // < 2^-100
static inline bool ink2_tr_nan(float v) { return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u; }

// y[t][o] = W[o] . x[t] (W from the buffer's offset: the call's first row), one thread per (o, t)
kernel void k_ink2_tr_rows(device const float *W [[buffer(0)]], device const float *x [[buffer(1)]],
                           device float *y [[buffer(2)]], device uchar *flag [[buffer(3)]],
                           constant ink2_tr_dims &d [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint o = g.x, t = g.y;
    if (o >= d.n_out || t >= d.T) return;
    device const float *row = W + (ulong)o * d.n_in;
    device const float *xt = x + (ulong)t * d.x_stride;
    float a = 0.0f;
    bool f = false;
    for (uint i = 0; i < d.n_in; i++) {
        const float w = row[i], v = xt[i];
        const float p = w * v;
        f = f || ink2_tr_tiny(w) || ink2_tr_tiny(v) || (ink2_tr_nz(w) && ink2_tr_nz(v) && ink2_tr_small_product(p));
        a += p;
        f = f || ink2_tr_tiny(a);
    }
    y[(ulong)t * d.y_stride + o] = a;
    flag[(ulong)t * d.n_out + o] = (f || ink2_tr_nan(a)) ? 1 : 0;
}

// dx_out[t][i] = dx_in[t][i] + sum_o W[o][i] dy[t][o] by fma in ascending o, skipping dy == 0 when d.skip (the experts'
// chains take every term); one thread per (i, t). dx_in is the caller's (untouched: a failed or flagged output is
// recomputed from it)
kernel void k_ink2_tr_mvT(device const float *W [[buffer(0)]], device const float *dy [[buffer(1)]],
                          device const float *dx_in [[buffer(2)]], device float *dx_out [[buffer(3)]],
                          device uchar *flag [[buffer(4)]], constant ink2_tr_dims &d [[buffer(5)]],
                          uint2 g [[thread_position_in_grid]]) {
    const uint i = g.x, t = g.y;
    if (i >= d.n_in || t >= d.T) return;
    device const float *dyt = dy + (ulong)t * d.y_stride;
    float acc = dx_in[(ulong)t * d.n_in + i];
    bool f = ink2_tr_tiny(acc);
    for (uint o = 0; o < d.n_out; o++) {
        const float v = dyt[o];
        if (d.skip && !ink2_tr_nz(v)) continue;      // the host skips dy == 0 (a subnormal dy is not zero there)
        const float w = W[(ulong)o * d.n_in + i];
        const float p = w * v;
        const float prev = acc;
        acc = fma(w, v, acc);
        f = f || ink2_tr_tiny(w) || ink2_tr_tiny(v) || (ink2_tr_nz(w) && ink2_tr_nz(v) && ink2_tr_small_product(p)) ||
            ink2_tr_tiny(acc) || (!ink2_tr_nz(acc) && ink2_tr_nz(w) && ink2_tr_nz(v) && ink2_tr_nz(prev));
    }
    dx_out[(ulong)t * d.n_in + i] = acc;
    flag[(ulong)t * d.n_in + i] = (f || ink2_tr_nan(acc)) ? 1 : 0;
}

// ---- Inkling 2 Mini's LoRA adapter on the device (inkling2.c ink2_lora_apply's chains, per output): tmp[t][k] =
// sum_i A[k][i] x[t][i] by fma ascending i from 0 (one thread per (k, t)); then y[t][j] = fma(scale, sum_k B[j][k]
// tmp[t][k] by fma ascending k from 0, y[t][j]) (one thread per (j, t)). This library fuses only where fma() is
// written (its first line), so each value is the host's chain operation for operation.
struct ink2_lora_dims { uint r, n_in, n_out, T; float scale; };
kernel void k_ink2_lora_a(device const float *A [[buffer(0)]], device const float *x [[buffer(1)]],
                          device float *tmp [[buffer(2)]], constant ink2_lora_dims &d [[buffer(3)]],
                          uint2 g [[thread_position_in_grid]]) {
    const uint k = g.x, t = g.y;
    if (k >= d.r || t >= d.T) return;
    device const float *ak = A + (ulong)k * d.n_in;
    device const float *xt = x + (ulong)t * d.n_in;
    float acc = 0.0f;
    for (uint i = 0; i < d.n_in; i++) acc = fma(ak[i], xt[i], acc);
    tmp[(ulong)t * d.r + k] = acc;
}
kernel void k_ink2_lora_b(device const float *B [[buffer(0)]], device const float *tmp [[buffer(1)]],
                          device float *y [[buffer(2)]], constant ink2_lora_dims &d [[buffer(3)]],
                          uint2 g [[thread_position_in_grid]]) {
    const uint j = g.x, t = g.y;
    if (j >= d.n_out || t >= d.T) return;
    device const float *bj = B + (ulong)j * d.r;
    device const float *tt = tmp + (ulong)t * d.r;
    float acc = 0.0f;
    for (uint k = 0; k < d.r; k++) acc = fma(bj[k], tt[k], acc);
    device float *yt = y + (ulong)t * d.n_out;
    yt[j] = fma(d.scale, acc, yt[j]);
}

// ---- The Qwen4 route's Gated DeltaNet heads in the CPU's own order (model.c q35_heads_worker, read from Apple clang's
// arm64 build of it at -O3 -ffast-math): per token, the decay multiplies the head's state; for each value row j,
// pred = st[j] . k and y = st[j] . q (dn_cpu_dot), delta = (v[j] - pred) * beta, st[j] = fma(delta, k, st[j]), and the
// output is y * rcp, the reciprocal of sqrtf(sk) the build multiplies by. Beta, decay and rcp come from the host
// (dn_gates, whose expf and log1pf are libm's). One thread a value row, every token of the call in order; a row
// reads and writes its own state row only. The gated output norm stays the host's (dn_gate_worker).
struct dn_cpu_args { int n, cd, sk, ng, nh, hv, kd, inner; float rcp; };

// The CPU build's dot of a state row with q or k: sixteen-wide steps into four four-lane accumulators of fused
// multiply-adds, summed (acc3 + acc2) + (acc1 + acc0) and then pairwise ((l0 + l1) + (l2 + l3)); a four-wide
// remainder carries that sum in its lane 0 and is summed the same way; a scalar fused tail. Rows of three or fewer
// take the scalar tail alone.
// The device flushes float32 subnormals; the CPU keeps them, and a subnormal state value can decide a bit (the decay
// drives one there, and it breaks a tie in the update's fma). Every operation below is NemoChonk's guarded one
// (nc_fadd, nc_fmul, nc_ffma: spliced into this library from kernels_nc.metal), which takes the native result
// where it is exact and computes the rest in software binary64; the four-lane forms take the native vector result
// unless a lane needs the guard.
static inline bool4 dn_subn4(uint4 u) { return (u & 0x7F800000u) == 0u && (u & 0x007FFFFFu) != 0u; }
static inline bool4 dn_tiny4(uint4 u) { return (u & 0x7F800000u) <= 0x00800000u; }
static inline float4 dn_ffma4(float4 a, float4 b, float4 c) {
    const float4 r = fma(a, b, c);
    if (!any(dn_subn4(as_type<uint4>(a)) || dn_subn4(as_type<uint4>(b)) || dn_subn4(as_type<uint4>(c)) ||
             dn_tiny4(as_type<uint4>(r))))
        return r;
    return float4(nc_ffma(a.x, b.x, c.x), nc_ffma(a.y, b.y, c.y), nc_ffma(a.z, b.z, c.z), nc_ffma(a.w, b.w, c.w));
}
static inline float4 dn_fadd4(float4 a, float4 b) {
    return float4(nc_fadd(a.x, b.x), nc_fadd(a.y, b.y), nc_fadd(a.z, b.z), nc_fadd(a.w, b.w));
}

static inline float dn_cpu_dot(device const float *a, device const float *b, int n) {
    int i = 0;
    float s = 0.0f;
    if (n > 3) {
        if (n >= 16) {
            float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f), c3 = float4(0.0f);
            for (; i + 16 <= n; i += 16) {
                c0 = dn_ffma4(float4(a[i], a[i + 1], a[i + 2], a[i + 3]), float4(b[i], b[i + 1], b[i + 2], b[i + 3]),
                              c0);
                c1 = dn_ffma4(float4(a[i + 4], a[i + 5], a[i + 6], a[i + 7]),
                              float4(b[i + 4], b[i + 5], b[i + 6], b[i + 7]), c1);
                c2 = dn_ffma4(float4(a[i + 8], a[i + 9], a[i + 10], a[i + 11]),
                              float4(b[i + 8], b[i + 9], b[i + 10], b[i + 11]), c2);
                c3 = dn_ffma4(float4(a[i + 12], a[i + 13], a[i + 14], a[i + 15]),
                              float4(b[i + 12], b[i + 13], b[i + 14], b[i + 15]), c3);
            }
            const float4 c = dn_fadd4(dn_fadd4(c3, c2), dn_fadd4(c1, c0));
            s = nc_fadd(nc_fadd(c.x, c.y), nc_fadd(c.z, c.w));
        }
        const int n4 = n & ~3;
        if (i < n4) {
            float4 v = float4(s, 0.0f, 0.0f, 0.0f);
            for (; i + 4 <= n4; i += 4)
                v = dn_ffma4(float4(a[i], a[i + 1], a[i + 2], a[i + 3]), float4(b[i], b[i + 1], b[i + 2], b[i + 3]),
                             v);
            s = nc_fadd(nc_fadd(v.x, v.y), nc_fadd(v.z, v.w));
        }
    }
    for (; i < n; i++) s = nc_ffma(a[i], b[i], s);
    return s;
}

kernel void k_dn_recur_cpu(device const float *cv [[buffer(0)]], device const float *beta [[buffer(1)]],
                           device const float *decay [[buffer(2)]], device float *state [[buffer(3)]],
                           device float *y [[buffer(4)]], constant dn_cpu_args &a [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const int j = (int)gid.x, h = (int)gid.y;
    if (j >= a.hv || h >= a.nh) return;
    device float *st = state + ((ulong)h * a.hv + j) * a.hv;
    const int group = h % a.ng;
    for (int b = 0; b < a.n; b++) {
        device const float *row = cv + (ulong)b * a.cd;
        device const float *q = row + group * a.sk, *k = row + a.kd + group * a.sk;
        const float v = row[2 * a.kd + h * a.hv + j];
        const float dec = decay[(ulong)b * a.nh + h], bt = beta[(ulong)b * a.nh + h];
        for (int i = 0; i < a.hv; i++) st[i] = nc_fmul(st[i], dec);
        const float pred = dn_cpu_dot(st, k, a.hv);
        const float delta = nc_fmul(nc_fsub(v, pred), bt);
        for (int i = 0; i < a.hv; i++) st[i] = nc_ffma(delta, k[i], st[i]);
        y[(ulong)b * a.inner + h * a.hv + j] = nc_fmul(dn_cpu_dot(st, q, a.hv), a.rcp);
    }
}

// ---- The Qwen4 route's exact attention (gpu_qwen4_metal_attn_exact): the scores and the values in the CPU's own
// order (model.c attn_scores and attn_values, read from Apple clang's arm64 build at -O3 -ffast-math), the softmax on
// the host by the CPU's own attn_softmax between the two. The row map is the device route's (map[0] the count, then
// the attended positions in order); scores and probabilities share one tile laid out [row][head][key].
struct qa_cpu_args { uint dim, heads, kv_heads, map_stride; int k_kind, v_kind; ulong k_offset, v_offset, k_stride,
                     v_stride; float scale; };

// attn_scores' dot of a query head with an f16 key row: thirty-two-wide steps into eight four-lane accumulators of
// fused multiply-adds, the groups g0..g7 (four elements each, in order) summed ((g6 + g4) + (g2 + g0)) +
// ((g7 + g5) + (g3 + g1)) and then pairwise; a four-wide remainder carrying that sum in its lane 0; a scalar tail.
static inline float qa_cpu_dot_f16(device const float *q, device const half *k, int n) {
    int i = 0;
    float s = 0.0f;
    if (n > 3) {
        if (n >= 32) {
            float4 g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
            for (; i + 32 <= n; i += 32) {
#define QA_G(G, O) G = fma(float4(q[i + O], q[i + O + 1], q[i + O + 2], q[i + O + 3]), \
                           float4(float(k[i + O]), float(k[i + O + 1]), float(k[i + O + 2]), float(k[i + O + 3])), G)
                QA_G(g0, 0); QA_G(g1, 4); QA_G(g2, 8); QA_G(g3, 12); QA_G(g4, 16); QA_G(g5, 20); QA_G(g6, 24);
                QA_G(g7, 28);
#undef QA_G
            }
            const float4 c = ((g6 + g4) + (g2 + g0)) + ((g7 + g5) + (g3 + g1));
            s = (c.x + c.y) + (c.z + c.w);
        }
        const int n4 = n & ~3;
        if (i < n4) {
            float4 v = float4(s, 0.0f, 0.0f, 0.0f);
            for (; i + 4 <= n4; i += 4)
                v = fma(float4(q[i], q[i + 1], q[i + 2], q[i + 3]),
                        float4(float(k[i]), float(k[i + 1]), float(k[i + 2]), float(k[i + 3])), v);
            s = (v.x + v.y) + (v.z + v.w);
        }
    }
    for (; i < n; i++) s = fma(q[i], float(k[i]), s);
    return s;
}

// attn_scores' dot with an f32 key row: sixteen-wide steps into four accumulators, (g3 + g2) + (g1 + g0) and then
// pairwise, the four-wide remainder in lane 0, a scalar tail (the DeltaNet heads' dot, dn_cpu_dot, over f32 keys).
static inline float qa_cpu_dot_f32(device const float *q, device const float *k, int n) {
    int i = 0;
    float s = 0.0f;
    if (n > 3) {
        if (n >= 16) {
            float4 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            for (; i + 16 <= n; i += 16) {
                c0 = fma(float4(q[i], q[i + 1], q[i + 2], q[i + 3]), float4(k[i], k[i + 1], k[i + 2], k[i + 3]), c0);
                c1 = fma(float4(q[i + 4], q[i + 5], q[i + 6], q[i + 7]),
                         float4(k[i + 4], k[i + 5], k[i + 6], k[i + 7]), c1);
                c2 = fma(float4(q[i + 8], q[i + 9], q[i + 10], q[i + 11]),
                         float4(k[i + 8], k[i + 9], k[i + 10], k[i + 11]), c2);
                c3 = fma(float4(q[i + 12], q[i + 13], q[i + 14], q[i + 15]),
                         float4(k[i + 12], k[i + 13], k[i + 14], k[i + 15]), c3);
            }
            const float4 c = (c3 + c2) + (c1 + c0);
            s = (c.x + c.y) + (c.z + c.w);
        }
        const int n4 = n & ~3;
        if (i < n4) {
            float4 v = float4(s, 0.0f, 0.0f, 0.0f);
            for (; i + 4 <= n4; i += 4)
                v = fma(float4(q[i], q[i + 1], q[i + 2], q[i + 3]), float4(k[i], k[i + 1], k[i + 2], k[i + 3]), v);
            s = (v.x + v.y) + (v.z + v.w);
        }
    }
    for (; i < n; i++) s = fma(q[i], k[i], s);
    return s;
}

// one score a thread: (key j, head, row t of the tile); scores[(t * heads + h) * keys + j] = dot * scale
kernel void k_qwen4_attn_scores_cpu(device const float *q [[buffer(0)]], device const uchar *kc [[buffer(1)]],
                                    device const uint *rows [[buffer(2)]], device float *scores [[buffer(3)]],
                                    constant qa_cpu_args &a [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, h = gid.y, t = gid.z, keys = a.map_stride - 1;
    device const uint *map = rows + (ulong)t * a.map_stride;
    if (h >= a.heads || j >= map[0]) return;
    const uint kvh = h / (a.heads / a.kv_heads);
    device const float *qh = q + ((ulong)t * a.heads + h) * a.dim;
    device const uchar *row = kc + a.k_offset + (ulong)map[j + 1] * a.k_stride;
    const float dot = a.k_kind == 3 ? qa_cpu_dot_f32(qh, (device const float *)row + (ulong)kvh * a.dim, a.dim)
                                    : qa_cpu_dot_f16(qh, (device const half *)row + (ulong)kvh * a.dim, a.dim);
    scores[((ulong)t * a.heads + h) * keys + j] = dot * a.scale;
}

// one output channel a thread: (channel i, head, row t); attn_values: out = sum over the attended keys, in order, of
// fma(v, p, out) from 0 (its f16 tile and its tail loop both fuse, a term a position)
kernel void k_qwen4_attn_values_cpu(device const float *probs [[buffer(0)]], device const uchar *vc [[buffer(1)]],
                                    device const uint *rows [[buffer(2)]], device float *out [[buffer(3)]],
                                    constant qa_cpu_args &a [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, h = gid.y, t = gid.z, keys = a.map_stride - 1;
    if (i >= a.dim || h >= a.heads) return;
    device const uint *map = rows + (ulong)t * a.map_stride;
    const uint kvh = h / (a.heads / a.kv_heads), count = map[0];
    device const float *p = probs + ((ulong)t * a.heads + h) * keys;
    float acc = 0.0f;
    for (uint j = 0; j < count; j++) {
        device const uchar *row = vc + a.v_offset + (ulong)map[j + 1] * a.v_stride;
        const float v = a.v_kind == 3 ? ((device const float *)row)[(ulong)kvh * a.dim + i]
                                      : float(((device const half *)row)[(ulong)kvh * a.dim + i]);
        acc = fma(v, p[j], acc);
    }
    out[((ulong)t * a.heads + h) * a.dim + i] = acc;
}

// =============================================================================
// Resident Inkling 2 Mini (inkling2_loop) Device Kernels (Step & Prompt)
// =============================================================================

kernel void k_moe_mv_q2_0(MOE_MV_PARAMS) {
    MOE_MV_HEAD;
    int nb = a.n_in / 64;
    device const uchar *rw = wbase + (ulong)row * nb * 18;
    for (int b = 0; b < nb; b++) {
        device const uchar *blk = rw + (ulong)b * 18;
        ushort scale = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = (float)as_type<half>(scale);
        for (int j = (int)tiisg; j < 64; j += 32) {
            int code = ((blk[2 + j / 4] >> (2 * (j % 4))) & 3) - 1;
            s += d * (float)code * xp0[b * 64 + j];
        }
    }
    MOE_MV_TAIL;
}

// ---- Exact software binary64 pmath.h ports (via nc_f64 spliced above) & fast Apple M5 FP32 helpers ----
static inline nc_f64 ink2_pm_ldexp2_d(nc_f64 x, int k) {
    while (k > 1000)  { x = nc_f64_mul(x, 0x7e70000000000000ul); k -= 1000; }
    while (k < -1000) { x = nc_f64_mul(x, 0x0170000000000000ul); k += 1000; }
    return nc_f64_mul(x, ulong(k + 1023) << 52);
}

static inline nc_f64 ink2_pm_exp_d(nc_f64 x) {
    if (nc_f64_isnan(x)) return x;
    if (nc_f64_gt(x, 0x4086280000000000ul)) return NC_F64_INF;          // 709.0
    if (nc_f64_lt(x, 0xc087480000000000ul)) return 0ul;                 // -745.0
    const nc_f64 ln2_hi  = 0x3fe62e42fee00000ul;
    const nc_f64 ln2_lo  = 0x3dea39ef35793c76ul;
    const nc_f64 inv_ln2 = 0x3ff71547652b82feul;
    const nc_f64 half_d  = 0x3fe0000000000000ul;
    const nc_f64 one_d   = 0x3ff0000000000000ul;
    nc_f64 kd = nc_f64_mul(x, inv_ln2);
    int k = nc_f64_to_i32((kd & NC_F64_SIGN) == 0 ? nc_f64_add(kd, half_d) : nc_f64_sub(kd, half_d));
    nc_f64 k_d = nc_f64_from_i32(k);
    nc_f64 r = nc_f64_sub(nc_f64_sub(x, nc_f64_mul(k_d, ln2_hi)), nc_f64_mul(k_d, ln2_lo));
    nc_f64 p = 0x3de6124613a86d09ul;                                    // 1/13!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3e21eed8eff8d898ul);             // 1/12!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3e5ae64567f544e4ul);             // 1/11!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3e927e4fb7789f5cul);             // 1/10!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3ec71de3a556c734ul);             // 1/9!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3efa01a01a01a01aul);             // 1/8!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3f2a01a01a01a01aul);             // 1/7!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3f56c16c16c16c17ul);             // 1/6!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3f81111111111111ul);             // 1/5!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3fa5555555555555ul);             // 1/4!
    p = nc_f64_add(nc_f64_mul(p, r), 0x3fc5555555555555ul);             // 1/3!
    p = nc_f64_add(nc_f64_mul(p, r), half_d);
    p = nc_f64_add(nc_f64_mul(p, r), one_d);
    p = nc_f64_add(nc_f64_mul(p, r), one_d);
    return ink2_pm_ldexp2_d(p, k);
}

static inline float ink2_p_expf_exact(float x) {
    const uint xb = as_type<uint>(x);
    if ((xb & 0x7fffffffu) > 0x7f800000u) return as_type<float>(xb | 0x00400000u);
    nc_f64 xd = nc_f64_from_f32(x);
    const nc_f64 hi = 0x4056400000000000ul;   // 89.0
    const nc_f64 lo = 0xc05a000000000000ul;   // -104.0
    nc_f64 xc = nc_f64_lt(xd, hi) ? xd : hi;
    xc = nc_f64_gt(xc, lo) ? xc : lo;
    const nc_f64 ln2_hi  = 0x3fe62e42fee00000ul;
    const nc_f64 ln2_lo  = 0x3dea39ef35793c76ul;
    const nc_f64 inv_ln2 = 0x3ff71547652b82feul;
    const nc_f64 half_d  = 0x3fe0000000000000ul;
    const nc_f64 one_d   = 0x3ff0000000000000ul;
    nc_f64 kd = nc_f64_mul(xc, inv_ln2);
    int k = nc_f64_to_i32((kd & NC_F64_SIGN) == 0 ? nc_f64_add(kd, half_d) : nc_f64_sub(kd, half_d));
    nc_f64 k_d = nc_f64_from_i32(k);
    nc_f64 r = nc_f64_sub(nc_f64_sub(xc, nc_f64_mul(k_d, ln2_hi)), nc_f64_mul(k_d, ln2_lo));
    nc_f64 p = 0x3de6124613a86d09ul;
    p = nc_f64_add(nc_f64_mul(p, r), 0x3e21eed8eff8d898ul);
    p = nc_f64_add(nc_f64_mul(p, r), 0x3e5ae64567f544e4ul);
    p = nc_f64_add(nc_f64_mul(p, r), 0x3e927e4fb7789f5cul);
    p = nc_f64_add(nc_f64_mul(p, r), 0x3ec71de3a556c734ul);
    p = nc_f64_add(nc_f64_mul(p, r), 0x3efa01a01a01a01aul);
    p = nc_f64_add(nc_f64_mul(p, r), 0x3f2a01a01a01a01aul);
    p = nc_f64_add(nc_f64_mul(p, r), 0x3f56c16c16c16c17ul);
    p = nc_f64_add(nc_f64_mul(p, r), 0x3f81111111111111ul);
    p = nc_f64_add(nc_f64_mul(p, r), 0x3fa5555555555555ul);
    p = nc_f64_add(nc_f64_mul(p, r), 0x3fc5555555555555ul);
    p = nc_f64_add(nc_f64_mul(p, r), half_d);
    p = nc_f64_add(nc_f64_mul(p, r), one_d);
    p = nc_f64_add(nc_f64_mul(p, r), one_d);
    return nc_f64_to_f32(nc_f64_mul(p, ulong(k + 1023) << 52));
}

static inline float ink2_p_tanhf_exact(float x) {
    const uint xb = as_type<uint>(x);
    if ((xb & 0x7fffffffu) > 0x7f800000u) return as_type<float>(xb | 0x00400000u);
    nc_f64 xd = nc_f64_from_f32(x);
    if (nc_f64_gt(xd, 0x4034000000000000ul)) return 1.0f;               // 20.0
    if (nc_f64_lt(xd, 0xc034000000000000ul)) return -1.0f;              // -20.0
    const nc_f64 one_d = 0x3ff0000000000000ul;
    if (nc_f64_lt(xd, 0x3f1a36e2eb1c432dul) && nc_f64_gt(xd, 0xbf1a36e2eb1c432dul)) { // 1e-4
        nc_f64 x2 = nc_f64_mul(xd, xd);
        return nc_f64_to_f32(nc_f64_mul(xd, nc_f64_sub(one_d, nc_f64_mul(x2, 0x3fd5555555555555ul))));
    }
    nc_f64 e = ink2_pm_exp_d(nc_f64_mul(0x4000000000000000ul, xd));
    return nc_f64_to_f32(nc_f64_div(nc_f64_sub(e, one_d), nc_f64_add(e, one_d)));
}

static inline float ink2_p_logf_exact(float x) {
    const uint xb = as_type<uint>(x);
    if ((xb & 0x7fffffffu) > 0x7f800000u) return as_type<float>(xb | 0x00400000u);
    if (x <= 0.0f) return x == 0.0f ? -INFINITY : NAN;
    if (xb == 0x7f800000u) return x;
    nc_f64 v = nc_f64_from_f32(x);
    int k = int((v >> 52) & 0x7fful) - 1023;
    nc_f64 m = (v & 0x000ffffffffffffful) | 0x3ff0000000000000ul;
    if (nc_f64_gt(m, 0x3ff6a09e667f3bcdul)) {                           // sqrt(2)
        m = nc_f64_mul(m, 0x3fe0000000000000ul);
        k += 1;
    }
    const nc_f64 one_d = 0x3ff0000000000000ul;
    nc_f64 s = nc_f64_div(nc_f64_sub(m, one_d), nc_f64_add(m, one_d));
    nc_f64 s2 = nc_f64_mul(s, s);
    nc_f64 p = 0x3fa47ae147ae147bul;                                    // 1/25
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fa642c8590b2164ul);            // 1/23
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fa8618618618618ul);            // 1/21
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3faaf286bca1af28ul);            // 1/19
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fae1e1e1e1e1e1eul);            // 1/17
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fb1111111111111ul);            // 1/15
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fb3b13b13b13b14ul);            // 1/13
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fb745d1745d1746ul);            // 1/11
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fbc71c71c71c71cul);            // 1/9
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fc2492492492492ul);            // 1/7
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fc999999999999aul);            // 1/5
    p = nc_f64_add(nc_f64_mul(p, s2), 0x3fd5555555555555ul);            // 1/3
    p = nc_f64_add(nc_f64_mul(p, s2), one_d);
    nc_f64 term1 = nc_f64_mul(nc_f64_from_i32(k), 0x3fe62e42fefa39eful);
    nc_f64 term2 = nc_f64_mul(nc_f64_mul(0x4000000000000000ul, s), p);
    return nc_f64_to_f32(nc_f64_add(term1, term2));
}

static inline float ink2_tanhf_eval(float x, int fast) {
    if (!fast) return ink2_p_tanhf_exact(x);
    return moe_ink2_tanh(x);
}

static inline float ink2_expf_eval(float x, int fast) {
    if (!fast) return ink2_p_expf_exact(x);
    return exp(x);
}

static inline float ink2_logf_eval(float x, int fast) {
    if (!fast) return ink2_p_logf_exact(x);
    return log(x);
}

kernel void k_ink2_test_ptanh(device const float *x [[buffer(0)]],
                              device float *y       [[buffer(1)]],
                              constant int &n       [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if ((int)gid < n) y[gid] = ink2_p_tanhf_exact(x[gid]);
}

kernel void k_ink2_test_pexpf(device const float *x [[buffer(0)]],
                              device float *y       [[buffer(1)]],
                              constant int &n       [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if ((int)gid < n) y[gid] = ink2_p_expf_exact(x[gid]);
}

struct ink2_rms_args {
    int n_rows, H, has_wt, fast;
    float eps;
};

static inline float ink2_norm_factor(device const float *src, int H, float eps, int fast,
                                     threadgroup float *tile, threadgroup float *red,
                                     uint tid, uint lane, uint sg) {
    if (!fast) {
        float ss = 0.0f;
        for (int b0 = 0; b0 < H; b0 += 1024) {
            int n = min(1024, H - b0);
            for (int i = (int)tid; i < n; i += 256) tile[i] = src[b0 + i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                for (int i = 0; i < n; i++) ss += tile[i] * tile[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) red[0] = 1.0f / sqrt(ss / float(H) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return red[0];
    }
    float ss = 0.0f;
    if ((H & 3) == 0) {
        int n4 = H >> 2;
        device const packed_float4 *s4 = (device const packed_float4 *)src;
        for (int i = (int)tid; i < n4; i += 256) {
            float4 v = s4[i];
            ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
    } else {
        for (int i = (int)tid; i < H; i += 256) {
            float v = src[i];
            ss += v * v;
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) red[0] = rsqrt(tot / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[0];
}

kernel void k_ink2_rms_rows(device const float *x  [[buffer(0)]],
                            device const float *wt [[buffer(1)]],
                            device float       *y  [[buffer(2)]],
                            constant ink2_rms_args &a [[buffer(3)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tid   [[thread_index_in_threadgroup]],
                            uint lane  [[thread_index_in_simdgroup]],
                            uint sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tile[1024];
    threadgroup float red[8];
    if ((int)tgpig >= a.n_rows) return;
    device const float *src = x + (ulong)tgpig * (ulong)a.H;
    device float *dst = y + (ulong)tgpig * (ulong)a.H;
    float r = ink2_norm_factor(src, a.H, a.eps, a.fast, tile, red, tid, lane, sg);
    if (a.has_wt) {
        for (int i = (int)tid; i < a.H; i += 256) {
            float v = src[i] * r;
            dst[i] = wt[i] * v;
        }
    } else {
        for (int i = (int)tid; i < a.H; i += 256) dst[i] = src[i] * r;
    }
}

kernel void k_ink2_msg_norm(device const float *x   [[buffer(0)]],
                            device const float *msg [[buffer(1)]],
                            device float       *gh  [[buffer(2)]],
                            constant ink2_rms_args &a [[buffer(3)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tid   [[thread_index_in_threadgroup]],
                            uint lane  [[thread_index_in_simdgroup]],
                            uint sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tile[1024];
    threadgroup float red[8];
    int k = (int)tgpig;
    if (k >= 2 * a.n_rows) return;
    int row = k >> 1, which = k & 1;
    device const float *src = (which ? msg : x) + (ulong)row * (ulong)a.H;
    device float *dst = gh + (ulong)row * (ulong)(2 * a.H) + (ulong)(which ? a.H : 0);
    float r = ink2_norm_factor(src, a.H, a.eps, a.fast, tile, red, tid, lane, sg);
    for (int i = (int)tid; i < a.H; i += 256) dst[i] = src[i] * r;
}

struct ink2_elem_args {
    int n, fast;
    float cap;
};

kernel void k_ink2_msg_comb(device const float *fa  [[buffer(0)]],
                            device const float *ga  [[buffer(1)]],
                            device const float *x   [[buffer(2)]],
                            device const float *msg [[buffer(3)]],
                            device float       *out [[buffer(4)]],
                            constant ink2_elem_args &a [[buffer(5)]],
                            uint gid [[thread_position_in_grid]]) {
    if ((int)gid >= a.n) return;
    float tf = ink2_tanhf_eval(fa[gid], a.fast);
    float tg = ink2_tanhf_eval(ga[gid], a.fast);
    out[gid] = (1.0f - tf) * x[gid] + tg * msg[gid];
}

kernel void k_ink2_add(device const float *a   [[buffer(0)]],
                       device const float *b   [[buffer(1)]],
                       device float       *out [[buffer(2)]],
                       constant int       &n   [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if ((int)gid < n) out[gid] = a[gid] + b[gid];
}

kernel void k_ink2_copy(device float       *dst [[buffer(0)]],
                        device const float *src [[buffer(1)]],
                        constant int       &n   [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if ((int)gid < n) dst[gid] = src[gid];
}

kernel void k_ink2_softcap(device float *v            [[buffer(0)]],
                           constant ink2_elem_args &a [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
    if ((int)gid < a.n) v[gid] = ink2_tanhf_eval(v[gid] / a.cap, a.fast) * a.cap;
}

// ---- Zero-copy indexed depth attention (handles T == 1 and T > 1 uniformly!) ----
struct ink2_dattn_args {
    int nq, n_kv, H, T, slab, ois, ots, ix_off, fast;
    float scale;
};

kernel void k_ink2_depth_attn_ix_t(device const float *q      [[buffer(0)]],
                                   device const float *normed [[buffer(1)]],
                                   device const int   *ix     [[buffer(2)]],
                                   device float       *out    [[buffer(3)]],
                                   constant ink2_dattn_args &a [[buffer(4)]],
                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                   uint  tid   [[thread_index_in_threadgroup]],
                                   uint  lane  [[thread_index_in_simdgroup]],
                                   uint  sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qs[1024];
    threadgroup float sc[260];
    int i = (int)tgpig.x, t = (int)tgpig.y;
    if (i >= a.nq || t >= a.T) return;
    device const float *qi = q + (ulong)i * (ulong)a.H;
    device const int *lst = ix + a.ix_off;
    for (int j = (int)tid; j < a.n_kv; j += 256) sc[j] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!a.fast) {
        for (int b0 = 0; b0 < a.H; b0 += 1024) {
            int n = min(1024, a.H - b0);
            for (int k = (int)tid; k < n; k += 256) qs[k] = qi[b0 + k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = (int)tid; j < a.n_kv; j += 256) {
                device const float *nj = normed + (ulong)lst[j] * (ulong)a.slab + (ulong)t * (ulong)a.H + b0;
                float d = sc[j];
                for (int k = 0; k < n; k++) d += qs[k] * nj[k];
                sc[j] = d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int j = (int)tid; j < a.n_kv; j += 256) sc[j] *= a.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float mx = -INFINITY;
            for (int j = 0; j < a.n_kv; j++) if (sc[j] > mx) mx = sc[j];
            float sum = 0.0f;
            for (int j = 0; j < a.n_kv; j++) {
                sc[j] = ink2_p_expf_exact(sc[j] - mx);
                sum += sc[j];
            }
            for (int j = 0; j < a.n_kv; j++) sc[j] /= sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float *oi = out + (ulong)i * (ulong)a.ois + (ulong)t * (ulong)a.ots;
        for (int h = (int)tid; h < a.H; h += 256) {
            float acc = 0.0f;
            for (int j = 0; j < a.n_kv; j++)
                acc += sc[j] * normed[(ulong)lst[j] * (ulong)a.slab + (ulong)t * (ulong)a.H + h];
            oi[h] = acc;
        }
        return;
    }

    const bool vec4 = ((a.H & 3) == 0) && ((a.slab & 3) == 0) && ((a.ois & 3) == 0) && ((a.ots & 3) == 0);
    for (int b0 = 0; b0 < a.H; b0 += 1024) {
        int n = min(1024, a.H - b0);
        for (int k = (int)tid; k < n; k += 256) qs[k] = qi[b0 + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = (int)sg; j < a.n_kv; j += 8) {
            device const float *nj = normed + (ulong)lst[j] * (ulong)a.slab + (ulong)t * (ulong)a.H + b0;
            float d = 0.0f;
            if (vec4 && (n & 3) == 0) {
                int n4 = n >> 2;
                device const packed_float4 *n4p = (device const packed_float4 *)nj;
                threadgroup const float4 *q4p = (threadgroup const float4 *)qs;
                for (int k = (int)lane; k < n4; k += 32) {
                    float4 sv = n4p[k], qv = q4p[k];
                    d += (qv.x * sv.x + qv.y * sv.y) + (qv.z * sv.z + qv.w * sv.w);
                }
            } else {
                for (int k = (int)lane; k < n; k += 32) d += qs[k] * nj[k];
            }
            d = simd_sum(d);
            if (lane == 0) sc[j] += d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < a.n_kv; j++) {
            float v = sc[j] * a.scale;
            sc[j] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int j = 0; j < a.n_kv; j++) {
            float e = exp(sc[j] - mx);
            sc[j] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int j = 0; j < a.n_kv; j++) sc[j] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *oi = out + (ulong)i * (ulong)a.ois + (ulong)t * (ulong)a.ots;
    if (vec4) {
        int n4 = a.H >> 2;
        device packed_float4 *o4 = (device packed_float4 *)oi;
        for (int k = (int)tid; k < n4; k += 256) {
            float4 acc = float4(0.0f);
            for (int j = 0; j < a.n_kv; j++) {
                float4 sv = ((device const packed_float4 *)(normed + (ulong)lst[j] * (ulong)a.slab + (ulong)t * (ulong)a.H))[k];
                acc += sc[j] * sv;
            }
            o4[k] = acc;
        }
    } else {
        for (int h = (int)tid; h < a.H; h += 256) {
            float acc = 0.0f;
            for (int j = 0; j < a.n_kv; j++)
                acc += sc[j] * normed[(ulong)lst[j] * (ulong)a.slab + (ulong)t * (ulong)a.H + h];
            oi[h] = acc;
        }
    }
}

struct ink2_step_read_args {
    int nq, n_kv, H, part_idx, ix_off, fast;
    float scale;
};

// Fused T == 1 rms(pbuf) + indexed depth_attn_ix_t (0-ULP identical to k_ink2_rms_rows + k_ink2_depth_attn_ix_t).
kernel void k_ink2_step_read_t1(device const float *q      [[buffer(0)]],
                                device const float *pbuf   [[buffer(1)]],
                                device float       *normed [[buffer(2)]],
                                device const int   *ix     [[buffer(3)]],
                                device float       *out    [[buffer(4)]],
                                constant ink2_step_read_args &a [[buffer(5)]],
                                uint  tgpig [[threadgroup_position_in_grid]],
                                uint  tid   [[thread_index_in_threadgroup]],
                                uint  lane  [[thread_index_in_simdgroup]],
                                uint  sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qs[1024];
    threadgroup float sc[260];
    threadgroup float red[8];
    int i = (int)tgpig;
    if (i >= a.nq) return;

    const float p_r = ink2_norm_factor(pbuf, a.H, 1e-6f, a.fast, qs, red, tid, lane, sg);
    if (i == 0) {
        device float *pdst = normed + (ulong)a.part_idx * (ulong)a.H;
        for (int h = (int)tid; h < a.H; h += 256) pdst[h] = pbuf[h] * p_r;
    }

    device const float *qi = q + (ulong)i * (ulong)a.H;
    device const int *lst = ix + a.ix_off;
    for (int j = (int)tid; j < a.n_kv; j += 256) sc[j] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!a.fast) {
        for (int b0 = 0; b0 < a.H; b0 += 1024) {
            int n = min(1024, a.H - b0);
            for (int k = (int)tid; k < n; k += 256) qs[k] = qi[b0 + k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = (int)tid; j < a.n_kv; j += 256) {
                int idx = lst[j];
                float d = sc[j];
                if (idx == a.part_idx) {
                    device const float *pj = pbuf + b0;
                    for (int k = 0; k < n; k++) d += qs[k] * (pj[k] * p_r);
                } else {
                    device const float *nj = normed + (ulong)idx * (ulong)a.H + b0;
                    for (int k = 0; k < n; k++) d += qs[k] * nj[k];
                }
                sc[j] = d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int j = (int)tid; j < a.n_kv; j += 256) sc[j] *= a.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float mx = -INFINITY;
            for (int j = 0; j < a.n_kv; j++) if (sc[j] > mx) mx = sc[j];
            float sum = 0.0f;
            for (int j = 0; j < a.n_kv; j++) {
                sc[j] = ink2_p_expf_exact(sc[j] - mx);
                sum += sc[j];
            }
            for (int j = 0; j < a.n_kv; j++) sc[j] /= sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float *oi = out + (ulong)i * (ulong)a.H;
        for (int h = (int)tid; h < a.H; h += 256) {
            float acc = 0.0f;
            for (int j = 0; j < a.n_kv; j++) {
                int idx = lst[j];
                float nv = (idx == a.part_idx) ? (pbuf[h] * p_r) : normed[(ulong)idx * (ulong)a.H + h];
                acc += sc[j] * nv;
            }
            oi[h] = acc;
        }
        return;
    }

    const bool vec4 = ((a.H & 3) == 0);
    for (int b0 = 0; b0 < a.H; b0 += 1024) {
        int n = min(1024, a.H - b0);
        for (int k = (int)tid; k < n; k += 256) qs[k] = qi[b0 + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = (int)sg; j < a.n_kv; j += 8) {
            int idx = lst[j];
            float d = 0.0f;
            if (vec4 && (n & 3) == 0) {
                int n4 = n >> 2;
                threadgroup const float4 *q4p = (threadgroup const float4 *)qs;
                if (idx == a.part_idx) {
                    device const packed_float4 *p4p = (device const packed_float4 *)(pbuf + b0);
                    for (int k = (int)lane; k < n4; k += 32) {
                        float4 sv = float4(p4p[k]) * p_r, qv = q4p[k];
                        d += (qv.x * sv.x + qv.y * sv.y) + (qv.z * sv.z + qv.w * sv.w);
                    }
                } else {
                    device const packed_float4 *n4p = (device const packed_float4 *)(normed + (ulong)idx * (ulong)a.H + b0);
                    for (int k = (int)lane; k < n4; k += 32) {
                        float4 sv = n4p[k], qv = q4p[k];
                        d += (qv.x * sv.x + qv.y * sv.y) + (qv.z * sv.z + qv.w * sv.w);
                    }
                }
            } else if (idx == a.part_idx) {
                device const float *pj = pbuf + b0;
                for (int k = (int)lane; k < n; k += 32) d += qs[k] * (pj[k] * p_r);
            } else {
                device const float *nj = normed + (ulong)idx * (ulong)a.H + b0;
                for (int k = (int)lane; k < n; k += 32) d += qs[k] * nj[k];
            }
            d = simd_sum(d);
            if (lane == 0) sc[j] += d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < a.n_kv; j++) {
            float v = sc[j] * a.scale;
            sc[j] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int j = 0; j < a.n_kv; j++) {
            float e = exp(sc[j] - mx);
            sc[j] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int j = 0; j < a.n_kv; j++) sc[j] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *oi = out + (ulong)i * (ulong)a.H;
    if (vec4) {
        int n4 = a.H >> 2;
        device packed_float4 *o4 = (device packed_float4 *)oi;
        device const packed_float4 *p4all = (device const packed_float4 *)pbuf;
        for (int k = (int)tid; k < n4; k += 256) {
            float4 acc = float4(0.0f);
            float4 pv = float4(p4all[k]) * p_r;
            for (int j = 0; j < a.n_kv; j++) {
                int idx = lst[j];
                float4 sv = (idx == a.part_idx)
                    ? pv
                    : float4(((device const packed_float4 *)(normed + (ulong)idx * (ulong)a.H))[k]);
                acc += sc[j] * sv;
            }
            o4[k] = acc;
        }
    } else {
        for (int h = (int)tid; h < a.H; h += 256) {
            float acc = 0.0f;
            float pv = pbuf[h] * p_r;
            for (int j = 0; j < a.n_kv; j++) {
                int idx = lst[j];
                float sv = (idx == a.part_idx) ? pv : normed[(ulong)idx * (ulong)a.H + h];
                acc += sc[j] * sv;
            }
            oi[h] = acc;
        }
    }
}

kernel void k_ink2_depth_attn(device const float *q      [[buffer(0)]],
                              device const float *normed [[buffer(1)]],
                              device float       *out    [[buffer(2)]],
                              constant ink2_dattn_args &a [[buffer(3)]],
                              uint2 tgpig [[threadgroup_position_in_grid]],
                              uint  tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sc[260];
    int i = (int)tgpig.x, t = (int)tgpig.y;
    if (i >= a.nq || t >= a.T) return;
    device const float *qi = q + (ulong)i * (ulong)a.H;
    device const float *nt = normed + (ulong)t * (ulong)a.n_kv * (ulong)a.H;
    for (int j = (int)tid; j < a.n_kv; j += 256) {
        device const float *nj = nt + (ulong)j * (ulong)a.H;
        float d = 0.0f;
        for (int h = 0; h < a.H; h++) d += qi[h] * nj[h];
        sc[j] = d * a.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < a.n_kv; j++) if (sc[j] > mx) mx = sc[j];
        float sum = 0.0f;
        for (int j = 0; j < a.n_kv; j++) { sc[j] = ink2_p_expf_exact(sc[j] - mx); sum += sc[j]; }
        for (int j = 0; j < a.n_kv; j++) sc[j] /= sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *oi = out + (ulong)i * (ulong)a.ois + (ulong)t * (ulong)a.ots;
    for (int h = (int)tid; h < a.H; h += 256) {
        float acc = 0.0f;
        for (int j = 0; j < a.n_kv; j++) acc += sc[j] * nt[(ulong)j * (ulong)a.H + h];
        oi[h] = acc;
    }
}

// ---- Attention Block Glue & Convolutions ----
struct ink2_sclip_args {
    int n, d, rs, full, p0, fast;
    float thr, alpha, floor_val;
};

kernel void k_ink2_scaled_clip(device float       *y     [[buffer(0)]],
                               device const float *scale [[buffer(1)]],
                               device const int   *pos   [[buffer(2)]],
                               constant ink2_sclip_args &a [[buffer(3)]],
                               uint2 tgpig [[threadgroup_position_in_grid]],
                               uint  lane  [[thread_index_in_simdgroup]]) {
    int h = (int)tgpig.x, t = (int)tgpig.y;
    if (h >= a.n || a.d <= 0) return;
    device float *yh = y + (ulong)t * (ulong)a.rs + (ulong)h * (ulong)a.d;
    device const float *sc = scale + (ulong)h * (ulong)a.d;
    float ss = 0.0f;
    for (int base = 0; base < a.d; base += 32) {
        int i = base + (int)lane;
        float sq = 0.0f;
        if (i < a.d) {
            float v = yh[i] * sc[i];
            yh[i] = v;
            sq = v * v;
        }
        if (!a.fast) {
            int lim = min(32, a.d - base);
            for (int j = 0; j < lim; j++) ss += simd_shuffle(sq, (ushort)j);
        } else {
            ss += simd_sum(sq);
        }
    }
    float f = 0.0f, tau = 1.0f;
    if (lane == 0) {
        f = (1.0f / (sqrt(ss) + 1e-6f)) * a.thr;
        if (f > 1.0f) f = 1.0f;
        if (a.full) {
            int pt = pos ? pos[t] : (a.p0 + t);
            float ratio = float(pt + 1) / a.floor_val;
            if (ratio < 1.0f) ratio = 1.0f;
            tau = 1.0f + a.alpha * ink2_logf_eval(ratio, a.fast);
        }
    }
    f = simd_broadcast(f, 0);
    if (a.full) tau = simd_broadcast(tau, 0);
    for (int base = 0; base < a.d; base += 32) {
        int i = base + (int)lane;
        if (i < a.d) {
            float r = yh[i] * f;
            if (a.full) r *= tau;
            yh[i] = r;
        }
    }
}

struct ink2_kv_prep_args {
    int C, K, hd, nkv, R_ring, p0, full, q8, fast;
    uint rb;
    float div, thr, eps;
};

// Fused K/V shortconv + dynamic taps + L2/RMS norm + modulo ring store (F32 or Q8_0).
// Grid: (nkv, T, 2), threadgroup: (128, 1, 1).
kernel void k_ink2_kv_prep(device const float *lin_k  [[buffer(0)]],
                           device const float *lin_v  [[buffer(1)]],
                           device const float *hk     [[buffer(2)]],
                           device const float *hv     [[buffer(3)]],
                           device const float *dyn_k  [[buffer(4)]],
                           device const float *dyn_v  [[buffer(5)]],
                           device const float *w_k    [[buffer(6)]],
                           device const float *w_v    [[buffer(7)]],
                           device uchar       *ring_k [[buffer(8)]],
                           device uchar       *ring_v [[buffer(9)]],
                           constant ink2_kv_prep_args &a [[buffer(10)]],
                           uint3 tgpig [[threadgroup_position_in_grid]],
                           uint  tid   [[thread_index_in_threadgroup]],
                           uint  lane  [[thread_index_in_simdgroup]],
                           uint  sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float z[256];
    threadgroup float red[4];
    threadgroup float s_fac;
    int kv_h = (int)tgpig.x, t = (int)tgpig.y, side = (int)tgpig.z;
    if (kv_h >= a.nkv || a.hd <= 0 || a.hd > 256) return;
    device const float *lin  = side ? lin_v : lin_k;
    device const float *hist = side ? hv    : hk;
    device const float *dyn  = side ? dyn_v : dyn_k;
    device const float *w    = side ? w_v   : w_k;
    device uchar       *ring = side ? ring_v : ring_k;
    const int R_dyn = a.nkv * a.K;
    const int K1 = a.K - 1;

    for (int i = (int)tid; i < a.hd; i += 128) {
        int ch = kv_h * a.hd + i;
        float acc = 0.0f;
        if (!a.full) {
            for (int j = 0; j < a.K; j++) {
                int u = t - K1 + j;
                if (a.p0 + u < 0) continue;
                float in_v = (u >= 0) ? lin[(ulong)u * (ulong)a.C + ch]
                                      : hist[(ulong)((a.p0 + u) % K1) * (ulong)a.C + ch];
                acc += w[(ulong)ch * (ulong)a.K + j] * in_v;
            }
        } else {
            for (int l = 0; l < a.K && a.p0 + t - l >= 0; l++) {
                int u = t - l;
                float in_v = (u >= 0) ? lin[(ulong)u * (ulong)a.C + ch]
                                      : hist[(ulong)((a.p0 + u) % K1) * (ulong)a.C + ch];
                float tap = w[(ulong)l * (ulong)a.C + ch] +
                            dyn[(ulong)t * (ulong)R_dyn + (ulong)kv_h * (ulong)a.K + l];
                acc += in_v * tap;
            }
        }
        z[i] = (acc + lin[(ulong)t * (ulong)a.C + ch]) / a.div;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!a.fast) {
        if (tid == 0) {
            float ss = 0.0f;
            for (int i = 0; i < a.hd; i++) ss += z[i] * z[i];
            float f;
            if (side == 1) f = 1.0f / sqrt(ss / float(a.hd) + a.eps);
            else {
                f = (1.0f / (sqrt(ss) + 1e-6f)) * a.thr;
                if (f > 1.0f) f = 1.0f;
            }
            s_fac = f;
        }
    } else {
        float sq = 0.0f;
        for (int i = (int)tid; i < a.hd; i += 128) sq += z[i] * z[i];
        sq = simd_sum(sq);
        if (lane == 0) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float ss = red[0] + red[1] + red[2] + red[3];
            float f;
            if (side == 1) f = 1.0f / sqrt(ss / float(a.hd) + a.eps);
            else {
                f = (1.0f / (sqrt(ss) + 1e-6f)) * a.thr;
                if (f > 1.0f) f = 1.0f;
            }
            s_fac = f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float fac = s_fac;
    for (int i = (int)tid; i < a.hd; i += 128) z[i] *= fac;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot = (uint)(a.p0 + t) % (uint)a.R_ring;
    device uchar *dst_row = ring + (ulong)slot * (ulong)a.rb;
    if (!a.q8) {
        device float *dst_f = (device float *)dst_row + kv_h * a.hd;
        for (int i = (int)tid; i < a.hd; i += 128) dst_f[i] = z[i];
    } else {
        int nb = a.hd >> 5;
        for (int b = (int)sg; b < nb; b += 4) {
            float v = z[b * 32 + (int)lane];
            float amax = simd_max(fabs(v));
            float d = precise::divide(amax, 127.0f);
            float id = d > 0.0f ? precise::divide(1.0f, d) : 0.0f;
            device uchar *blk = dst_row + (ulong)(kv_h * nb + b) * 34ul;
            if (lane == 0) *(device half *)blk = (half)d;
            ((device char *)(blk + 2))[lane] = (char)round(v * id);
        }
    }
}

struct ink2_q8_test_args {
    int T, C, R, s0;
};

kernel void k_ink2_kv_store_q8_test(device const float *src [[buffer(0)]],
                                    device uchar       *ring [[buffer(1)]],
                                    constant ink2_q8_test_args &a [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    int blk_i = (int)gid.x, t = (int)gid.y;
    int nb = a.C / 32;
    if (t >= a.T || blk_i >= nb) return;
    ulong rb = (ulong)nb * 34ul;
    int slot = (a.s0 + t) % a.R;
    kv_store_row(ring + (ulong)slot * rb, src + (ulong)t * (ulong)a.C, 1, (uint)blk_i);
}

struct ink2_sconv_args {
    int C, K, T, p0, has_hist;
    float div;
};

kernel void k_ink2_short_conv(device const float *cw   [[buffer(0)]],
                              device const float *lin  [[buffer(1)]],
                              device float       *out  [[buffer(2)]],
                              device const float *hist [[buffer(3)]],
                              constant ink2_sconv_args &a [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
    int ch = (int)gid.x, t = (int)gid.y;
    if (ch >= a.C || t >= a.T) return;
    int p0 = a.has_hist ? a.p0 : 0;
    int K1 = a.K - 1;
    float acc = 0.0f;
    for (int j = 0; j < a.K; j++) {
        int u = t - K1 + j;
        if (p0 + u >= 0) {
            float in_v = (u >= 0) ? lin[(ulong)u * (ulong)a.C + ch]
                                  : hist[(ulong)((p0 + u) % K1) * (ulong)a.C + ch];
            acc += cw[(ulong)ch * (ulong)a.K + j] * in_v;
        }
    }
    out[(ulong)t * (ulong)a.C + ch] = (acc + lin[(ulong)t * (ulong)a.C + ch]) / a.div;
}

kernel void k_ink2_conv_store(device float       *hist [[buffer(0)]],
                              device const float *lin  [[buffer(1)]],
                              constant ink2_sconv_args &a [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    int ch = (int)gid.x, k = (int)gid.y;
    int K1 = a.K - 1;
    if (K1 <= 0 || ch >= a.C) return;
    int u0 = a.T - K1 < 0 ? 0 : a.T - K1;
    int u = u0 + k;
    if (u >= a.T) return;
    hist[(ulong)((a.p0 + u) % K1) * (ulong)a.C + ch] = lin[(ulong)u * (ulong)a.C + ch];
}

struct ink2_sconv_t1_args {
    int C, K, p0, has_add;
    float div;
};

// Fused T == 1 short_conv + conv_store + optional residual add (0-ULP identical to 3 separate dispatches).
kernel void k_ink2_sconv_store_add_t1(device const float *cw     [[buffer(0)]],
                                      device const float *lin    [[buffer(1)]],
                                      device float       *hist   [[buffer(2)]],
                                      device const float *add_in [[buffer(3)]],
                                      device float       *out    [[buffer(4)]],
                                      constant ink2_sconv_t1_args &a [[buffer(5)]],
                                      uint gid [[thread_position_in_grid]]) {
    int ch = (int)gid;
    int K1 = a.K - 1;
    if (K1 <= 0 || ch >= a.C) return;
    const float x_val = lin[ch];
    float acc = 0.0f;
    for (int j = 0; j < K1; j++) {
        int u = j - K1;
        if (a.p0 + u >= 0)
            acc += cw[(ulong)ch * (ulong)a.K + j] * hist[(ulong)((a.p0 + u) % K1) * (ulong)a.C + ch];
    }
    if (a.p0 >= 0)
        acc += cw[(ulong)ch * (ulong)a.K + K1] * x_val;
    hist[(ulong)(a.p0 % K1) * (ulong)a.C + ch] = x_val;
    float y = (acc + x_val) / a.div;
    out[ch] = a.has_add ? (add_in[ch] + y) : y;
}

struct ink2_bank_args {
    int total_rows, dr, ext;
};

kernel void k_ink2_bank_t(device const float *rs   [[buffer(0)]],
                          device const float *proj [[buffer(1)]],
                          device float       *rl   [[buffer(2)]],
                          constant ink2_bank_args &a [[buffer(3)]],
                          uint2 tgpig [[threadgroup_position_in_grid]],
                          uint  tid   [[thread_index_in_threadgroup]]) {
    threadgroup float s_rs[8][65];
    int e = (int)tgpig.x * 128 + (int)tid;
    int r0 = (int)tgpig.y * 8;
    int nr = min(8, a.total_rows - r0);
    if (nr <= 0) return;
    if (a.dr <= 64) {
        for (int i = (int)tid; i < nr * a.dr; i += 128) {
            int m = i / a.dr, r = i - m * a.dr;
            s_rs[m][r] = rs[(ulong)(r0 + m) * (ulong)a.dr + r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e >= a.ext) return;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int r = 0; r < a.dr; r++) {
            float p = proj[(ulong)r * (ulong)a.ext + e];
            for (int m = 0; m < nr; m++) acc[m] += s_rs[m][r] * p;
        }
        for (int m = 0; m < nr; m++) rl[(ulong)(r0 + m) * (ulong)a.ext + e] = acc[m];
    } else {
        if (e >= a.ext) return;
        for (int m = 0; m < nr; m++) {
            device const float *rt = rs + (ulong)(r0 + m) * (ulong)a.dr;
            float acc = 0.0f;
            for (int r = 0; r < a.dr; r++) acc += rt[r] * proj[(ulong)r * (ulong)a.ext + e];
            rl[(ulong)(r0 + m) * (ulong)a.ext + e] = acc;
        }
    }
}

kernel void k_ink2_gate(device float       *att [[buffer(0)]],
                        device const float *ga  [[buffer(1)]],
                        constant ink2_elem_args &a [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if ((int)gid >= a.n) return;
    att[gid] *= 1.0f / (1.0f + ink2_expf_eval(-ga[gid], a.fast));
}

// ---- Fast 3:1 GQA 8-Chunk Ring Attention (hd == 128, G <= 4, F32 & Q8_0, 0-ULP T=1 vs T=2..15) ----
static inline float4 ink2_ring_load4(device const uchar *ring, uint slot, uint row_bytes,
                                     uint kv_h, uint lane, uint q8) {
    device const uchar *row = ring + (ulong)slot * (ulong)row_bytes;
    if (!q8) {
        return ((device const packed_float4 *)((device const float *)row + kv_h * 128u))[lane];
    }
    uint b = lane >> 3, off = (lane & 7u) << 2;
    device const uchar *blk = row + (ulong)(kv_h * 4u + b) * 34ul;
    float d = float(*(device const half *)blk);
    char4 q4 = *(device const packed_char4 *)(blk + 2 + off);
    return float4(q4) * d;
}

// Grid: (nkv, T, 8), threadgroup: (128, 1, 1) (4 simdgroups)
kernel void k_ink2_gqa_chunk(device const float *q        [[buffer(0)]],
                             device const uchar *keys     [[buffer(1)]],
                             device const uchar *values   [[buffer(2)]],
                             device const float *relative [[buffer(3)]],
                             device float2      *part_ml  [[buffer(4)]],
                             device float4      *part_o   [[buffer(5)]],
                             constant ink2_attn_args &a   [[buffer(6)]],
                             uint3 tgpig [[threadgroup_position_in_grid]],
                             uint  lane  [[thread_index_in_simdgroup]],
                             uint  sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float  sm_m[4][4];
    threadgroup float  sm_l[4][4];
    threadgroup float4 sm_o[4][4][32];

    const uint kv_h  = tgpig.x;
    const uint tok   = tgpig.y;
    const uint chunk = tgpig.z;
    const uint G     = a.heads / a.kv_heads;
    if (kv_h >= a.kv_heads || G > 4u || a.dim != 128u) return;

    const uint pos_t   = a.pos + tok;
    const uint first_t = ink2_first_key(pos_t, a.window);
    const uint count_t = pos_t + 1u - first_t;
    const uint per_chk = max((count_t + 7u) >> 3, 16u);
    const uint j_beg   = chunk * per_chk;
    const uint j_end   = min(count_t, j_beg + per_chk);

    if (j_beg >= count_t) {
        if (sg == 0) {
            for (uint g = 0; g < G; g++) {
                uint h = kv_h * G + g;
                ulong idx = ((ulong)tok * a.heads + h) * 8ul + chunk;
                if (lane == 0) part_ml[idx] = float2(-INFINITY, 0.0f);
                part_o[idx * 32ul + lane] = float4(0.0f);
            }
        }
        return;
    }

    float4 q_reg[4];
    for (uint g = 0; g < G; g++) {
        uint h = kv_h * G + g;
        q_reg[g] = ((device const packed_float4 *)(q + ((ulong)tok * a.heads + h) * 128ul))[lane];
    }

    float  m_sg[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float  l_sg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 o_sg[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint j = j_beg + sg; j < j_end; j += 4u) {
        uint key = first_t + j;
        uint slot = key % a.capacity;
        uint lag = pos_t - key;
        float4 kv = ink2_ring_load4(keys, slot, a.row_bytes, kv_h, lane, a.q8);
        float4 vv = ink2_ring_load4(values, slot, a.row_bytes, kv_h, lane, a.q8);

        for (uint g = 0; g < G; g++) {
            uint h = kv_h * G + g;
            float4 prod = q_reg[g] * kv;
            float dot = simd_sum((prod.x + prod.y) + (prod.z + prod.w));
            float bias = (lag < a.extent)
                ? relative[((ulong)tok * a.heads + h) * (ulong)a.extent + lag]
                : 0.0f;
            float sc = dot * a.scale + bias;
            float m_new = max(m_sg[g], sc);
            float alpha = (m_sg[g] == -INFINITY) ? 0.0f : exp(m_sg[g] - m_new);
            float p = exp(sc - m_new);
            m_sg[g] = m_new;
            l_sg[g] = l_sg[g] * alpha + p;
            o_sg[g] = o_sg[g] * alpha + p * vv;
        }
    }

    for (uint g = 0; g < G; g++) {
        if (lane == 0) {
            sm_m[sg][g] = m_sg[g];
            sm_l[sg][g] = l_sg[g];
        }
        sm_o[sg][g][lane] = o_sg[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < G) {
        uint g = sg;
        uint h = kv_h * G + g;
        float mx = max(max(sm_m[0][g], sm_m[1][g]), max(sm_m[2][g], sm_m[3][g]));
        float l_tot = 0.0f;
        float4 o_tot = float4(0.0f);
        if (mx > -INFINITY) {
            for (uint w = 0; w < 4u; w++) {
                if (sm_l[w][g] > 0.0f) {
                    float e = exp(sm_m[w][g] - mx);
                    l_tot += sm_l[w][g] * e;
                    o_tot += e * sm_o[w][g][lane];
                }
            }
        }
        ulong idx = ((ulong)tok * a.heads + h) * 8ul + chunk;
        if (lane == 0) part_ml[idx] = float2(mx, l_tot);
        part_o[idx * 32ul + lane] = o_tot;
    }
}

// Grid: (nh, T, 1), threadgroup: (32, 1, 1) (1 simdgroup)
kernel void k_ink2_gqa_reduce(device const float2 *part_ml [[buffer(0)]],
                              device const float4 *part_o  [[buffer(1)]],
                              device const float  *sink    [[buffer(2)]],
                              device float4       *out     [[buffer(3)]],
                              constant ink2_attn_args &a   [[buffer(4)]],
                              uint2 tgpig [[threadgroup_position_in_grid]],
                              uint  lane  [[thread_index_in_simdgroup]]) {
    uint h = tgpig.x, tok = tgpig.y;
    if (h >= a.heads) return;
    ulong row = (ulong)tok * a.heads + h;
    float sk = sink[row];
    float mx = sk;
    float2 ml[8];
    for (uint c = 0; c < 8u; c++) {
        ml[c] = part_ml[row * 8ul + c];
        if (ml[c].y > 0.0f) mx = max(mx, ml[c].x);
    }
    float denom = exp(sk - mx);
    for (uint c = 0; c < 8u; c++) {
        if (ml[c].y > 0.0f) denom += ml[c].y * exp(ml[c].x - mx);
    }
    float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float4 acc = float4(0.0f);
    for (uint c = 0; c < 8u; c++) {
        if (ml[c].y > 0.0f) {
            float w = exp(ml[c].x - mx) * inv_d;
            acc += w * part_o[(row * 8ul + c) * 32ul + lane];
        }
    }
    out[row * 32ul + lane] = acc;
}

// Fused GQA 8-chunk reduction + sigmoid output gate (0-ULP identical to k_ink2_gqa_reduce + k_ink2_gate).
kernel void k_ink2_gqa_reduce_gate(device const float2 *part_ml [[buffer(0)]],
                                   device const float4 *part_o  [[buffer(1)]],
                                   device const float  *sink    [[buffer(2)]],
                                   device const float4 *bga4    [[buffer(3)]],
                                   device float4       *out     [[buffer(4)]],
                                   constant ink2_attn_args &a   [[buffer(5)]],
                                   constant int        &fast    [[buffer(6)]],
                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                   uint  lane  [[thread_index_in_simdgroup]]) {
    uint h = tgpig.x, tok = tgpig.y;
    if (h >= a.heads) return;
    ulong row = (ulong)tok * a.heads + h;
    float sk = sink[row];
    float mx = sk;
    float2 ml[8];
    for (uint c = 0; c < 8u; c++) {
        ml[c] = part_ml[row * 8ul + c];
        if (ml[c].y > 0.0f) mx = max(mx, ml[c].x);
    }
    float denom = exp(sk - mx);
    for (uint c = 0; c < 8u; c++) {
        if (ml[c].y > 0.0f) denom += ml[c].y * exp(ml[c].x - mx);
    }
    float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float4 acc = float4(0.0f);
    for (uint c = 0; c < 8u; c++) {
        if (ml[c].y > 0.0f) {
            float w = exp(ml[c].x - mx) * inv_d;
            acc += w * part_o[(row * 8ul + c) * 32ul + lane];
        }
    }
    float4 g = bga4[row * 32ul + lane];
    acc.x *= 1.0f / (1.0f + ink2_expf_eval(-g.x, fast));
    acc.y *= 1.0f / (1.0f + ink2_expf_eval(-g.y, fast));
    acc.z *= 1.0f / (1.0f + ink2_expf_eval(-g.z, fast));
    acc.w *= 1.0f / (1.0f + ink2_expf_eval(-g.w, fast));
    out[row * 32ul + lane] = acc;
}

// ---- Device Router & MoE Table Kernels ----
struct ink2_route_args {
    int E, H, K, T, want_mg, fast;
    float scale;
};

// Exact router scores (fast == 0): 32 experts x 8 tokens per 256-thread TG, ascending serial dot
kernel void k_ink2_route_scores_exact(device const float *wr [[buffer(0)]],
                                      device const float *x  [[buffer(1)]],
                                      device float       *sc [[buffer(2)]],
                                      constant ink2_route_args &a [[buffer(3)]],
                                      uint tgpig [[threadgroup_position_in_grid]],
                                      uint tid   [[thread_index_in_threadgroup]],
                                      uint lane  [[thread_index_in_simdgroup]],
                                      uint sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float rw[32][129];
    threadgroup float xs[8][128];
    int neb = (a.E + 31) / 32;
    int e0 = int(tgpig % (uint)neb) * 32;
    int t0 = int(tgpig / (uint)neb) * 8;
    int e = e0 + (int)lane, t = t0 + (int)sg;
    float l = 0.0f;
    for (int h0 = 0; h0 < a.H; h0 += 128) {
        int nh = min(128, a.H - h0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = (int)sg; r < 32; r += 8)
            for (int c = (int)lane; c < nh; c += 32)
                rw[r][c] = (e0 + r < a.E) ? wr[(ulong)(e0 + r) * (ulong)a.H + h0 + c] : 0.0f;
        for (int c = (int)lane; c < nh; c += 32)
            xs[sg][c] = (t < a.T) ? x[(ulong)t * (ulong)a.H + h0 + c] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e < a.E && t < a.T) {
            for (int c = 0; c < nh; c++) l += rw[lane][c] * xs[sg][c];
        }
    }
    if (e < a.E && t < a.T) {
        sc[(ulong)t * (ulong)a.E + e] = 1.0f / (1.0f + ink2_p_expf_exact(-l));
    }
}

// Fast T == 1 router scores (0 threadgroup SRAM, 0 barriers, 2 SGs x 2 expert rows/SG = 4 rows/TG, 0-ULP).
kernel void k_ink2_route_scores_fast_t1(device const float *wr [[buffer(0)]],
                                        device const float *x  [[buffer(1)]],
                                        device float       *sc [[buffer(2)]],
                                        constant ink2_route_args &a [[buffer(3)]],
                                        uint tgpig [[threadgroup_position_in_grid]],
                                        uint lane  [[thread_index_in_simdgroup]],
                                        uint sg    [[simdgroup_index_in_threadgroup]]) {
    int e0 = (int)tgpig * 4 + (int)sg * 2;
    if (e0 >= a.E) return;
    const bool has1 = (e0 + 1 < a.E);
    float s0 = 0.0f, s1 = 0.0f;
    if (a.H <= 4096 && (a.H & 3) == 0) {
        int n4 = a.H >> 2;
        device const packed_float4 *x4  = (device const packed_float4 *)x;
        device const packed_float4 *w40 = (device const packed_float4 *)(wr + (ulong)e0 * (ulong)a.H);
        device const packed_float4 *w41 = has1 ? (device const packed_float4 *)(wr + (ulong)(e0 + 1) * (ulong)a.H) : w40;
        for (int k = (int)lane; k < n4; k += 32) {
            float4 xv = x4[k];
            float4 w0 = w40[k];
            s0 += (w0.x * xv.x + w0.y * xv.y) + (w0.z * xv.z + w0.w * xv.w);
            if (has1) {
                float4 w1 = w41[k];
                s1 += (w1.x * xv.x + w1.y * xv.y) + (w1.z * xv.z + w1.w * xv.w);
            }
        }
    } else {
        device const float *w0 = wr + (ulong)e0 * (ulong)a.H;
        device const float *w1 = has1 ? (wr + (ulong)(e0 + 1) * (ulong)a.H) : w0;
        for (int k = (int)lane; k < a.H; k += 32) {
            float xv = x[k];
            s0 += w0[k] * xv;
            if (has1) s1 += w1[k] * xv;
        }
    }
    s0 = simd_sum(s0);
    if (lane == 0) sc[e0] = 1.0f / (1.0f + exp(-s0));
    if (has1) {
        s1 = simd_sum(s1);
        if (lane == 0) sc[e0 + 1] = 1.0f / (1.0f + exp(-s1));
    }
}

// Fast router scores (fast != 0): grid ((E + 7)/8, T, 1), 256 threads (1 SG per expert row, x[t] in SRAM)
kernel void k_ink2_route_scores_fast(device const float *wr [[buffer(0)]],
                                     device const float *x  [[buffer(1)]],
                                     device float       *sc [[buffer(2)]],
                                     constant ink2_route_args &a [[buffer(3)]],
                                     uint2 tgpig [[threadgroup_position_in_grid]],
                                     uint  tid   [[thread_index_in_threadgroup]],
                                     uint  lane  [[thread_index_in_simdgroup]],
                                     uint  sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[4096];
    int t = (int)tgpig.y;
    if (t >= a.T) return;
    bool use_smem = a.H <= 4096;
    device const float *xt = x + (ulong)t * (ulong)a.H;
    if (use_smem) {
        for (int i = (int)tid; i < a.H; i += 256) xs[i] = xt[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    int e = (int)tgpig.x * 8 + (int)sg;
    if (e >= a.E) return;
    device const float *we = wr + (ulong)e * (ulong)a.H;
    float s = 0.0f;
    if (use_smem && (a.H & 3) == 0) {
        int n4 = a.H >> 2;
        device const packed_float4 *w4 = (device const packed_float4 *)we;
        threadgroup const float4 *x4 = (threadgroup const float4 *)xs;
        for (int k = (int)lane; k < n4; k += 32) {
            float4 wv = w4[k], xv = x4[k];
            s += (wv.x * xv.x + wv.y * xv.y) + (wv.z * xv.z + wv.w * xv.w);
        }
    } else if (use_smem) {
        for (int k = (int)lane; k < a.H; k += 32) s += we[k] * xs[k];
    } else {
        for (int k = (int)lane; k < a.H; k += 32) s += we[k] * xt[k];
    }
    s = simd_sum(s);
    if (lane == 0) sc[(ulong)t * (ulong)a.E + e] = 1.0f / (1.0f + exp(-s));
}

// Top-K + weights + ascending-expert per-token slots (slot_ex[t*K + k], slot_wt[t*K + k]).
// Grid: ((T + 3)/4, 1, 1), threadgroup: (128, 1, 1) (1 SG per token).
kernel void k_ink2_route_topk_slots(device const float *sc      [[buffer(0)]],
                                    device const float *br      [[buffer(1)]],
                                    device uchar       *chosen  [[buffer(2)]],
                                    device float       *wt      [[buffer(3)]],
                                    device float       *mg      [[buffer(4)]],
                                    device int         *slot_ex [[buffer(5)]],
                                    device float       *slot_wt [[buffer(6)]],
                                    constant ink2_route_args &a [[buffer(7)]],
                                    uint tgpig [[threadgroup_position_in_grid]],
                                    uint lane  [[thread_index_in_simdgroup]],
                                    uint sg    [[simdgroup_index_in_threadgroup]]) {
    constexpr int NONE = 0x7fffffff;
    int t = (int)tgpig * 4 + (int)sg;
    if (t >= a.T) return;
    device const float *s = sc + (ulong)t * (ulong)a.E;
    device uchar *ch = chosen + (ulong)t * (ulong)a.E;
    device float *w  = wt + (ulong)t * (ulong)a.E;
    for (int e = (int)lane; e < a.E; e += 32) ch[e] = 0;
    simdgroup_barrier(mem_flags::mem_device);

    for (int k = 0; k < a.K; k++) {
        int f = NONE, bi = NONE;
        float bv = 0.0f;
        for (int e = (int)lane; e < a.E; e += 32) {
            if (ch[e]) continue;
            if (f == NONE) f = e;
            float v = s[e] + br[e];
            if (isnan(v)) continue;
            if (bi == NONE || v > bv) { bi = e; bv = v; }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            int f2  = simd_shuffle_xor(f, o);
            int bi2 = simd_shuffle_xor(bi, o);
            float bv2 = simd_shuffle_xor(bv, o);
            if (f2 < f) f = f2;
            if (bi2 != NONE && (bi == NONE || bv2 > bv || (bv2 == bv && bi2 < bi))) {
                bi = bi2;
                bv = bv2;
            }
        }
        if (f == NONE) break;
        float vf = s[f] + br[f];
        int best = isnan(vf) ? f : bi;
        if (lane == 0) ch[best] = 1;
        simdgroup_barrier(mem_flags::mem_device);
    }

    if (lane == 0) {
        float sum = 0.0f;
        for (int e = 0; e < a.E; e++) if (ch[e]) sum += s[e];
        float den = sum + 1e-20f;
        int k_out = 0;
        for (int e = 0; e < a.E; e++) {
            if (ch[e]) {
                float we = (s[e] / den) * a.scale;
                w[e] = we;
                if (k_out < a.K) {
                    slot_ex[t * a.K + k_out] = e;
                    slot_wt[t * a.K + k_out] = we;
                    k_out++;
                }
            } else {
                w[e] = 0.0f;
            }
        }
        for (; k_out < a.K; k_out++) {
            slot_ex[t * a.K + k_out] = -1;
            slot_wt[t * a.K + k_out] = 0.0f;
        }
        if (a.want_mg) {
            float lo = INFINITY, hi = -INFINITY;
            for (int e = 0; e < a.E; e++) {
                float v = s[e] + br[e];
                if (ch[e]) { if (v < lo) lo = v; }
                else if (v > hi) hi = v;
            }
            mg[t] = lo - hi;
        }
    }
}

// Host-routed slot packer (gpu_ink2_experts): converts host chosen [T][E] & wt [T][E] -> slot_ex/slot_wt.
kernel void k_ink2_host_route_slots(device const uchar *chosen  [[buffer(0)]],
                                    device const float *wt      [[buffer(1)]],
                                    device int         *slot_ex [[buffer(2)]],
                                    device float       *slot_wt [[buffer(3)]],
                                    constant ink2_route_args &a [[buffer(4)]],
                                    uint gid [[thread_position_in_grid]]) {
    int t = (int)gid;
    if (t >= a.T) return;
    device const uchar *ch = chosen + (ulong)t * (ulong)a.E;
    device const float *w  = wt + (ulong)t * (ulong)a.E;
    int k_out = 0;
    for (int e = 0; e < a.E && k_out < a.K; e++) {
        if (ch[e]) {
            slot_ex[t * a.K + k_out] = e;
            slot_wt[t * a.K + k_out] = w[e];
            k_out++;
        }
    }
    for (; k_out < a.K; k_out++) {
        slot_ex[t * a.K + k_out] = -1;
        slot_wt[t * a.K + k_out] = 0.0f;
    }
}

// Builds eoff[0..E] and colmap[0..T*K-1] for k_mpp_moe_tiles / k_mpp_moe_mm_* (1 TG of 256 threads).
kernel void k_ink2_moe_build_eoff(device const int *slot_ex [[buffer(0)]],
                                  device int       *colmap  [[buffer(1)]],
                                  device int       *eoff    [[buffer(2)]],
                                  constant int     &ne      [[buffer(3)]],
                                  constant int     &nslots  [[buffer(4)]],
                                  uint tid [[thread_position_in_threadgroup]]) {
    if (ne <= 0 || ne > 512) return;
    threadgroup atomic_int hist[513];
    for (int e = (int)tid; e < ne; e += 256)
        atomic_store_explicit(&hist[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = (int)tid; i < nslots; i += 256) {
        int ex = slot_ex[i];
        if (ex >= 0 && ex < ne)
            atomic_fetch_add_explicit(&hist[ex], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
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
    for (int i = (int)tid; i < nslots; i += 256) {
        int ex = slot_ex[i];
        if (ex >= 0 && ex < ne) {
            int pos = atomic_fetch_add_explicit(&hist[ex], 1, memory_order_relaxed);
            colmap[pos] = i;
        }
    }
}

struct ink2_swiglu_args {
    int F, in_stride, out_stride, nslots, fast;
    float gc, uc;
};

kernel void k_ink2_swiglu_slots(device const float *act [[buffer(0)]],
                                device float       *out [[buffer(1)]],
                                constant ink2_swiglu_args &a [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    int j = (int)gid.x, slot = (int)gid.y;
    if (j >= a.F || slot >= a.nslots) return;
    device const float *row = act + (ulong)slot * (ulong)a.in_stride;
    float g = row[j], u = row[a.F + j];
    float sg = ink2_tanhf_eval(g / a.gc, a.fast) * a.gc;
    float sig = 1.0f / (1.0f + ink2_expf_eval(-g, a.fast));
    float su = ink2_tanhf_eval(u / a.uc, a.fast) * a.uc;
    out[(ulong)slot * (ulong)a.out_stride + j] = sg * sig * su;
}

struct ink2_msum_args {
    int H, K, T;
};

kernel void k_ink2_moe_sum_slots(device const float *edn     [[buffer(0)]],
                                 device const float *slot_wt [[buffer(1)]],
                                 device float       *out     [[buffer(2)]],
                                 constant ink2_msum_args &a  [[buffer(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    int h = (int)gid.x, t = (int)gid.y;
    if (h >= a.H || t >= a.T) return;
    int s0 = t * a.K;
    float acc = 0.0f;
    for (int k = 0; k < a.K; k++) {
        float w = slot_wt[s0 + k];
        if (w != 0.0f) acc += w * edn[(ulong)(s0 + k) * (ulong)a.H + h];
    }
    out[(ulong)t * (ulong)a.H + h] = acc;
}
