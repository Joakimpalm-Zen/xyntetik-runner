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

// NVFP4 uses one UE4M3 scale per sixteen E2M1 values. The per-expert
// factor is applied to the completed dot by the caller.
kernel void k_mv_nvfp4(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 64;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 36;
    float s = 0;
    for (int b = 0; b < nb; b++) {
        device const uchar *blk = rw + (ulong)b * 36;
        for (int j = (int)tiisg; j < 64; j += 32) {
            int sub = j / 16, k = j % 16;
            int bits = blk[sub], exp = (bits >> 3) & 15, mant = bits & 7;
            float d = bits == 127 ? 0.0f : exp == 0 ? ldexp((float)mant, -9)
                                      : ldexp(1.0f + (float)mant / 8.0f, exp - 7);
            int packed = blk[4 + sub * 8 + k % 8];
            int code = (packed >> (k >= 8 ? 4 : 0)) & 15;
            s += d * kv_mxfp4[code] * x[b * 64 + j];
        }
    }
    MV_TAIL;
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
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x + gid.y * a.heads, pos = a.pos + gid.y;
    const uint first = ink2_first_key(pos, a.window), count = pos + 1 - first;
    const uint channel = gid.x / (a.heads / a.kv_heads) * a.dim;
    device float *logits = scores + (ulong)row * a.keys;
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
    simdgroup_barrier(mem_flags::mem_device);
    for (uint i = lane; i < a.dim; i += 32) {
        float acc = 0.0f;
        for (uint j = 0; j < count; j++) {
            device const uchar *v = values + (ulong)((first + j) % a.capacity) * a.row_bytes;
            acc += (logits[j] / sum) * ink2_ring_value(v, channel + i, a.q8);
        }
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
