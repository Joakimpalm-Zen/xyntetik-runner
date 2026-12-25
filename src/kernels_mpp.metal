// Metal 4 MPP TensorOps library (Apple10 / Apple M5+ hardware cooperative_tensor kernels).
// Compiled at runtime with MTLLanguageVersion 4.0 only when the running device
// supports both MTLGPUFamilyApple10 (1010) and MTLGPUFamilyMetal4 (5002).
// Spliced after the IQ codebook grids from kernels.metal by mpp_library() in metal_library.h.

static inline void mpp_scale_min_k4(int j, device const uchar *q,
                                    thread uchar *d, thread uchar *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j    ] >> 6) << 4);
    }
}

static inline float mpp_bf16_to_f32(ushort h) {
    return as_type<float>((uint)h << 16);
}

static inline void mpp_q3k_scales(device const uchar *s12, thread char *out16) {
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

constant int mpp_iq4nl_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

constant float mpp_mxfp4_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

constant float mpp_ue4m3_nvfp4[256] = {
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

// Fused per-column max|x| + scaled float->half activation packer.
// Packs x[col, 0..n_in) into contiguous xh[col * n_in + i] = half(x * (16384 / max|x|))
// once per unique activation matrix, shared across sibling projections and across
// every row-tile of mpp::tensor_ops::matmul2d (which wraps xh directly in device memory).
kernel void k_mpp_pack_xh(device const float *x   [[buffer(0)]],
                          device half        *xh  [[buffer(1)]],
                          device float       *xsc [[buffer(2)]],
                          constant int &n_in      [[buffer(3)]],
                          constant int &xs        [[buffer(4)]],
                          constant int &batch     [[buffer(5)]],
                          uint col   [[threadgroup_position_in_grid]],
                          uint tid   [[thread_position_in_threadgroup]],
                          uint sgitg [[simdgroup_index_in_threadgroup]],
                          uint tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    if ((int)col >= batch) return;
    device const float *xc = x + (ulong)col * (ulong)xs;
    device half        * dst = xh + (ulong)col * (ulong)n_in;
    float m = 0.0f;
    if ((n_in & 3) == 0) {
        device const packed_float4 *x4 = (device const packed_float4 *)xc;
        int n4 = n_in >> 2;
        for (int i = (int)tid; i < n4; i += 256) {
            float4 v = abs(float4(x4[i]));
            m = max(m, max(max(v.x, v.y), max(v.z, v.w)));
        }
    } else {
        for (int i = (int)tid; i < n_in; i += 256) m = max(m, fabs(xc[i]));
    }
    m = simd_max(m);
    if (tiisg == 0) red[sgitg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < 8; s++) r = max(r, red[s]);
    float sc = r > 1e-30f ? r : 1.0f;
    if (tid == 0) xsc[col] = sc;
    float inv = 16384.0f / sc;
    if ((n_in & 3) == 0) {
        device const packed_float4 *x4 = (device const packed_float4 *)xc;
        device packed_half4 *d4 = (device packed_half4 *)dst;
        int n4 = n_in >> 2;
        for (int i = (int)tid; i < n4; i += 256)
            d4[i] = half4(float4(x4[i]) * inv);
    } else {
        for (int i = (int)tid; i < n_in; i += 256)
            dst[i] = (half)(xc[i] * inv);
    }
}

// ------------------------------------------------ NK=64 dequantizer functors
// Each Deq::run(wb, w_off, row, n_in, k0, sub, dst) fills dst[0..7] (at k0 + sub)
// and dst[32..39] (at k0 + 32 + sub, guarded by k0 + 32 < n_in).
// `sub` is in {0, 8, 16, 24}, so every 8-element slice stays inside one 32-element
// block and one nibble half.

struct mpp_deq_f32 {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k, int sub, threadgroup half *d) {
        device const packed_float4 *rw = (device const packed_float4 *)((device const float *)(wb + w_off) + (ulong)row * n_in + k + sub);
        *(threadgroup half4 *)(d + 0) = half4(float4(rw[0]));
        *(threadgroup half4 *)(d + 4) = half4(float4(rw[1]));
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

struct mpp_deq_f16 {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k, int sub, threadgroup half *d) {
        device const packed_half4 *rw = (device const packed_half4 *)((device const half *)(wb + w_off) + (ulong)row * n_in + k + sub);
        *(threadgroup half4 *)(d + 0) = half4(rw[0]);
        *(threadgroup half4 *)(d + 4) = half4(rw[1]);
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

struct mpp_deq_bf16 {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k, int sub, threadgroup half *d) {
        device const ushort *rw = (device const ushort *)(wb + w_off) + (ulong)row * n_in + k + sub;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) d[j] = (half)mpp_bf16_to_f32(rw[j]);
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

struct mpp_deq_q8_0 {
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        int nb = n_in >> 5;
        device const uchar *blk0 = wb + w_off + ((ulong)row * nb + (k0 >> 5)) * 34;
        float d0 = (float)*(device const half *)blk0;
        device const packed_char4 *q0p = (device const packed_char4 *)(blk0 + 2 + sub);
        *(threadgroup half4 *)(dst + 0) = half4(d0 * float4(q0p[0]));
        *(threadgroup half4 *)(dst + 4) = half4(d0 * float4(q0p[1]));
        if (k0 + 32 < n_in) {
            device const uchar *blk1 = blk0 + 34;
            float d1 = (float)*(device const half *)blk1;
            device const packed_char4 *q1p = (device const packed_char4 *)(blk1 + 2 + sub);
            *(threadgroup half4 *)(dst + 32) = half4(d1 * float4(q1p[0]));
            *(threadgroup half4 *)(dst + 36) = half4(d1 * float4(q1p[1]));
        } else {
            *(threadgroup half4 *)(dst + 32) = half4(0.0h);
            *(threadgroup half4 *)(dst + 36) = half4(0.0h);
        }
    }
};

struct mpp_deq_q4_0 {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k, int sub, threadgroup half *dst) {
        int nb = n_in >> 5;
        device const uchar *blk = wb + w_off + ((ulong)row * nb + (k >> 5)) * 18;
        float d = (float)*(device const half *)blk;
        bool hi = sub >= 16;
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 2 + (hi ? sub - 16 : sub));
        uchar4 q0 = q4[0], q1 = q4[1];
        int4 v0 = int4(hi ? (q0 >> 4) : (q0 & 0xF)) - 8;
        int4 v1 = int4(hi ? (q1 >> 4) : (q1 & 0xF)) - 8;
        *(threadgroup half4 *)(dst + 0) = half4(d * float4(v0));
        *(threadgroup half4 *)(dst + 4) = half4(d * float4(v1));
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

struct mpp_deq_q4_1 {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k, int sub, threadgroup half *dst) {
        int nb = n_in >> 5;
        device const uchar *blk = wb + w_off + ((ulong)row * nb + (k >> 5)) * 20;
        float d = (float)*(device const half *)blk;
        float m = (float)*(device const half *)(blk + 2);
        device const uchar *q = blk + 4;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4);
            dst[j] = (half)((float)v * d + m);
        }
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

struct mpp_deq_q5_0 {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k, int sub, threadgroup half *dst) {
        int nb = n_in >> 5;
        device const uchar *blk = wb + w_off + ((ulong)row * nb + (k >> 5)) * 22;
        float d = (float)*(device const half *)blk;
        uint qh = (uint)blk[2] | ((uint)blk[3] << 8) | ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
        device const uchar *q = blk + 6;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = (lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4)) |
                    (int)(((qh >> lane) & 1u) << 4);
            dst[j] = (half)((float)(v - 16) * d);
        }
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

struct mpp_deq_q5_1 {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k, int sub, threadgroup half *dst) {
        int nb = n_in >> 5;
        device const uchar *blk = wb + w_off + ((ulong)row * nb + (k >> 5)) * 24;
        float d = (float)*(device const half *)blk;
        float m = (float)*(device const half *)(blk + 2);
        uint qh = (uint)blk[4] | ((uint)blk[5] << 8) | ((uint)blk[6] << 16) | ((uint)blk[7] << 24);
        device const uchar *q = blk + 8;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            int lane = sub + j;
            int v = (lane < 16 ? (int)(q[lane] & 0xF) : (int)(q[lane - 16] >> 4)) |
                    (int)(((qh >> lane) & 1u) << 4);
            dst[j] = (half)((float)v * d + m);
        }
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

struct mpp_deq_iq4_nl {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k, int sub, threadgroup half *dst) {
        int nb = n_in >> 5;
        device const uchar *blk = wb + w_off + ((ulong)row * nb + (k >> 5)) * 18;
        float d = (float)*(device const half *)blk;
        bool hi = sub >= 16;
        device const uchar *q = blk + 2 + (hi ? sub - 16 : sub);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            uchar by = q[j];
            dst[j] = (half)(d * (float)mpp_iq4nl_lut[hi ? (by >> 4) : (by & 0xF)]);
        }
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

struct mpp_deq_iq4_xs {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k0, int sub, threadgroup half *dst) {
        int k = k0 + sub, nsb = n_in >> 8;
        int sb = k >> 8, sbk = k & 255, ib = sbk >> 5, t0 = sbk & 31;
        device const uchar *blk = wb + w_off + ((ulong)row * nsb + sb) * 136;
        float d = (float)*(device const half *)blk;
        uint sh = (uint)blk[2] | ((uint)blk[3] << 8);
        int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        bool hi = t0 >= 16;
        device const uchar *q = blk + 8 + ib * 16 + (hi ? t0 - 16 : t0);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            uchar by = q[j];
            dst[j] = (half)(dl * (float)mpp_iq4nl_lut[hi ? (by >> 4) : (by & 0xF)]);
        }
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

struct mpp_deq_mxfp4 {
    static inline void half_step(device const uchar *wb, ulong w_off, int row, int n_in,
                                 int k, int sub, threadgroup half *dst) {
        int nb = n_in >> 5;
        device const uchar *blk = wb + w_off + ((ulong)row * nb + (k >> 5)) * 17;
        float d = ldexp(1.0f, (int)blk[0] - 127);
        bool hi = sub >= 16;
        device const uchar *q = blk + 1 + (hi ? sub - 16 : sub);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            uchar nib = hi ? (q[j] >> 4) : (q[j] & 0xF);
            dst[j] = (half)(d * mpp_mxfp4_lut[nib]);
        }
    }
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        half_step(wb, w_off, row, n_in, k0, sub, dst);
        if (k0 + 32 < n_in) half_step(wb, w_off, row, n_in, k0 + 32, sub, dst + 32);
        else { *(threadgroup half4 *)(dst + 32) = half4(0.0h); *(threadgroup half4 *)(dst + 36) = half4(0.0h); }
    }
};

// NVFP4: 64-weight block of 36 bytes: 4 UE4M3 scales (1 per 16 weights), then 32 packed E2M1 bytes.
// Layout matches k_mv_nvfp4 in kernels.metal: sub-block s in 0..3 owns 8 bytes at 4 + s*8,
// low nibbles are elements 0..7 of that 16-element sub-block and high nibbles are elements 8..15!
struct mpp_deq_nvfp4 {
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        int nb = n_in >> 6;
        device const uchar *blk = wb + w_off + ((ulong)row * nb + (k0 >> 6)) * 36;
        int sub0 = sub >> 4;             // 0 or 1 (first 32 weights)
        uint shift = (sub & 8) ? 4u : 0u; // sub % 16 == 0 -> low nibbles (0..7); sub % 16 == 8 -> high nibbles (8..15)
        float sc0 = mpp_ue4m3_nvfp4[blk[sub0]];
        float sc1 = mpp_ue4m3_nvfp4[blk[sub0 + 2]];
        device const uchar *q0 = blk + 4 + (sub0 << 3);
        device const uchar *q1 = q0 + 16;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            dst[j]      = (half)(sc0 * mpp_mxfp4_lut[(q0[j] >> shift) & 15u]);
            dst[32 + j] = (half)(sc1 * mpp_mxfp4_lut[(q1[j] >> shift) & 15u]);
        }
    }
};

struct mpp_deq_q2_K {
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        int nsb = n_in >> 8, sb = k0 >> 8, sbk = k0 & 255;
        int h = sbk >> 7, rem = sbk & 127, j64 = rem >> 6; // 0 or 1 within half
        int g = sub >> 4, l0 = sub & 15;
        device const uchar *blk = wb + w_off + ((ulong)row * nsb + sb) * 84;
        float d    = (float)*(device const half *)(blk + 80);
        float dmin = (float)*(device const half *)(blk + 82);
        uchar sc0 = blk[h * 8 + (j64 * 2 + 0) * 2 + g];
        uchar sc1 = blk[h * 8 + (j64 * 2 + 1) * 2 + g];
        float dl0 = d * (sc0 & 0xF), ml0 = dmin * (sc0 >> 4);
        float dl1 = d * (sc1 & 0xF), ml1 = dmin * (sc1 >> 4);
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + h * 32 + g * 16 + l0);
        uchar sh0 = (uchar)(4 * j64), sh1 = (uchar)(sh0 + 2);
        uchar4 qa = q4[0], qb = q4[1];
        *(threadgroup half4 *)(dst + 0)  = half4(dl0 * float4((qa >> sh0) & 3) - ml0);
        *(threadgroup half4 *)(dst + 4)  = half4(dl0 * float4((qb >> sh0) & 3) - ml0);
        *(threadgroup half4 *)(dst + 32) = half4(dl1 * float4((qa >> sh1) & 3) - ml1);
        *(threadgroup half4 *)(dst + 36) = half4(dl1 * float4((qb >> sh1) & 3) - ml1);
    }
};

struct mpp_deq_q3_K {
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        int nsb = n_in >> 8, sb = k0 >> 8, sbk = k0 & 255;
        int h = sbk >> 7, j64 = (sbk & 127) >> 6;
        int g = sub >> 4, l0 = sub & 15;
        device const uchar *blk = wb + w_off + ((ulong)row * nsb + sb) * 110;
        float d_all = (float)*(device const half *)(blk + 108);
        char sc[16];
        mpp_q3k_scales(blk + 96, sc);
        float dl0 = d_all * (float)((int)sc[h * 8 + (j64 * 2 + 0) * 2 + g] - 32);
        float dl1 = d_all * (float)((int)sc[h * 8 + (j64 * 2 + 1) * 2 + g] - 32);
        device const packed_uchar4 *hm4 = (device const packed_uchar4 *)(blk + g * 16 + l0);
        device const packed_uchar4 *q4  = (device const packed_uchar4 *)(blk + 32 + h * 32 + g * 16 + l0);
        uchar sh0 = (uchar)(4 * j64), sh1 = (uchar)(sh0 + 2);
        uchar m0  = (uchar)(1u << (h * 4 + j64 * 2)), m1 = (uchar)(m0 << 1);
        uchar4 qa = q4[0], qb = q4[1], ha = hm4[0], hb = hm4[1];
        int4 v0a = int4((qa >> sh0) & 3) - select(int4(4), int4(0), (ha & m0) != 0);
        int4 v0b = int4((qb >> sh0) & 3) - select(int4(4), int4(0), (hb & m0) != 0);
        int4 v1a = int4((qa >> sh1) & 3) - select(int4(4), int4(0), (ha & m1) != 0);
        int4 v1b = int4((qb >> sh1) & 3) - select(int4(4), int4(0), (hb & m1) != 0);
        *(threadgroup half4 *)(dst + 0)  = half4(dl0 * float4(v0a));
        *(threadgroup half4 *)(dst + 4)  = half4(dl0 * float4(v0b));
        *(threadgroup half4 *)(dst + 32) = half4(dl1 * float4(v1a));
        *(threadgroup half4 *)(dst + 36) = half4(dl1 * float4(v1b));
    }
};

struct mpp_deq_q4_K {
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        int nsb = n_in >> 8, sb = k0 >> 8, j64 = (k0 & 255) >> 6;
        device const uchar *blk = wb + w_off + ((ulong)row * nsb + sb) * 144;
        half2 dm = *(device const half2 *)blk;
        float dall = (float)dm.x, dmin = (float)dm.y;
        int soff = (j64 * 2) & 3;
        bool hi = j64 >= 2;
        device const uchar *qsc = blk + 4;
        ushort B = *(device const ushort *)(qsc + soff);
        ushort C = *(device const ushort *)(qsc + soff + 4);
        ushort A = *(device const ushort *)(qsc + soff + 8);
        ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
        ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
        float d0 = dall * (float)(sc & 0xFF), mm0 = dmin * (float)(mn & 0xFF);
        float d1 = dall * (float)(sc >> 8),   mm1 = dmin * (float)(mn >> 8);
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + j64 * 32 + sub);
        uchar4 q0 = q4[0], q1 = q4[1];
        *(threadgroup half4 *)(dst + 0)  = half4(d0 * float4(q0 & 0xF) - mm0);
        *(threadgroup half4 *)(dst + 4)  = half4(d0 * float4(q1 & 0xF) - mm0);
        *(threadgroup half4 *)(dst + 32) = half4(d1 * float4(q0 >> 4)  - mm1);
        *(threadgroup half4 *)(dst + 36) = half4(d1 * float4(q1 >> 4)  - mm1);
    }
};

struct mpp_deq_q5_K {
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        int nsb = n_in >> 8, sb = k0 >> 8, j64 = (k0 & 255) >> 6;
        device const uchar *blk = wb + w_off + ((ulong)row * nsb + sb) * 176;
        half2 dm = *(device const half2 *)blk;
        float dall = (float)dm.x, dmin = (float)dm.y;
        int soff = (j64 * 2) & 3;
        bool hi = j64 >= 2;
        device const uchar *qsc = blk + 4;
        ushort B = *(device const ushort *)(qsc + soff);
        ushort C = *(device const ushort *)(qsc + soff + 4);
        ushort A = *(device const ushort *)(qsc + soff + 8);
        ushort sc = hi ? (ushort)((A & 0x0F0F) | ((B >> 2) & 0x3030)) : (ushort)(B & 0x3F3F);
        ushort mn = hi ? (ushort)(((A >> 4) & 0x0F0F) | ((C >> 2) & 0x3030)) : (ushort)(C & 0x3F3F);
        float d0 = dall * (float)(sc & 0xFF), mm0 = dmin * (float)(mn & 0xFF);
        float d1 = dall * (float)(sc >> 8),   mm1 = dmin * (float)(mn >> 8);
        device const packed_uchar4 *q4  = (device const packed_uchar4 *)(blk + 48 + j64 * 32 + sub);
        device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(blk + 16 + sub);
        uchar u0 = (uchar)(1u << (j64 * 2)), u1 = (uchar)(2u << (j64 * 2));
        uchar4 q0 = q4[0], q1 = q4[1], h0 = qh4[0], h1 = qh4[1];
        int4 vl0 = int4(q0 & 0xF) + select(int4(0), int4(16), (h0 & u0) != 0);
        int4 vl1 = int4(q1 & 0xF) + select(int4(0), int4(16), (h1 & u0) != 0);
        *(threadgroup half4 *)(dst + 0)  = half4(d0 * float4(vl0) - mm0);
        *(threadgroup half4 *)(dst + 4)  = half4(d0 * float4(vl1) - mm0);
        int4 vh0 = int4(q0 >> 4) + select(int4(0), int4(16), (h0 & u1) != 0);
        int4 vh1 = int4(q1 >> 4) + select(int4(0), int4(16), (h1 & u1) != 0);
        *(threadgroup half4 *)(dst + 32) = half4(d1 * float4(vh0) - mm1);
        *(threadgroup half4 *)(dst + 36) = half4(d1 * float4(vh1) - mm1);
    }
};

struct mpp_deq_q6_K {
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in,
                           int k0, int sub, threadgroup half *dst) {
        int nsb = n_in >> 8, sb = k0 >> 8, rem = k0 & 255;
        int half_i = rem >> 7, pair = (rem & 127) >> 6;
        device const uchar *blk = wb + w_off + ((ulong)row * nsb + sb) * 210;
        device const uchar *ql  = blk + half_i * 64;
        device const uchar *qh  = blk + 128 + half_i * 32;
        device const char  *sc  = (device const char *)(blk + 192) + half_i * 8;
        float dall = (float)*(device const half *)(blk + 208);
        int is = (sub >> 4) & 1;
        int g0 = pair * 2, g1 = g0 + 1;
        float dsc0 = dall * (float)sc[g0 * 2 + is];
        float dsc1 = dall * (float)sc[g1 * 2 + is];
        int sh0 = g0 * 2, sh1 = g1 * 2;
        device const packed_uchar4 *qlA = (device const packed_uchar4 *)(ql + sub);
        device const packed_uchar4 *qlB = (device const packed_uchar4 *)(ql + 32 + sub);
        device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(qh + sub);
        uchar4 a0 = qlA[0], a1 = qlA[1], b0 = qlB[0], b1 = qlB[1], h0 = qh4[0], h1 = qh4[1];
        uchar4 qloA0 = pair ? (a0 >> 4) : (a0 & 0xF), qloA1 = pair ? (a1 >> 4) : (a1 & 0xF);
        uchar4 qloB0 = pair ? (b0 >> 4) : (b0 & 0xF), qloB1 = pair ? (b1 >> 4) : (b1 & 0xF);
        int4 va0 = (int4(qloA0) | (int4((h0 >> sh0) & 3) << 4)) - 32;
        int4 va1 = (int4(qloA1) | (int4((h1 >> sh0) & 3) << 4)) - 32;
        *(threadgroup half4 *)(dst + 0)  = half4(dsc0 * float4(va0));
        *(threadgroup half4 *)(dst + 4)  = half4(dsc0 * float4(va1));
        int4 vb0 = (int4(qloB0) | (int4((h0 >> sh1) & 3) << 4)) - 32;
        int4 vb1 = (int4(qloB1) | (int4((h1 >> sh1) & 3) << 4)) - 32;
        *(threadgroup half4 *)(dst + 32) = half4(dsc1 * float4(vb0));
        *(threadgroup half4 *)(dst + 36) = half4(dsc1 * float4(vb1));
    }
};

#define MPP_DEF_IQ_DEQ(STRUCT, BS, DEC) \
struct STRUCT { \
    static inline void run(device const uchar *wb, ulong w_off, int row, int n_in, \
                           int k0, int sub, threadgroup half *dst) { \
        int nsb = n_in >> 8, sb = k0 >> 8, ib0 = (k0 & 255) >> 5, l = sub >> 3; \
        device const uchar *blk = wb + w_off + ((ulong)row * nsb + sb) * BS; \
        float w0[8], w1[8]; \
        DEC(blk, ib0,     l, w0); \
        DEC(blk, ib0 + 1, l, w1); \
        *(threadgroup half4 *)(dst + 0)  = half4(w0[0], w0[1], w0[2], w0[3]); \
        *(threadgroup half4 *)(dst + 4)  = half4(w0[4], w0[5], w0[6], w0[7]); \
        *(threadgroup half4 *)(dst + 32) = half4(w1[0], w1[1], w1[2], w1[3]); \
        *(threadgroup half4 *)(dst + 36) = half4(w1[4], w1[5], w1[6], w1[7]); \
    } \
};
MPP_DEF_IQ_DEQ(mpp_deq_iq2_xxs, 66,  iq2xxs_dec8)
MPP_DEF_IQ_DEQ(mpp_deq_iq2_xs,  74,  iq2xs_dec8)
MPP_DEF_IQ_DEQ(mpp_deq_iq2_s,   82,  iq2s_dec8)
MPP_DEF_IQ_DEQ(mpp_deq_iq3_xxs, 98,  iq3xxs_dec8)
MPP_DEF_IQ_DEQ(mpp_deq_iq3_s,   110, iq3s_dec8)
MPP_DEF_IQ_DEQ(mpp_deq_iq1_s,   50,  iq1s_dec8)
MPP_DEF_IQ_DEQ(mpp_deq_iq1_m,   56,  iq1m_dec8)

// ------------------------------------------------ Dense Apple M5 TensorOps GEMM
// Measured on Apple M5:
//   - NRA=64, NRB=32, NSG=4 (128 threads, 8 KB tgmem): 29.70 TFLOPS (for n_col >= 24)
//   - NRA=32, NRB=16, NSG=2 ( 64 threads, 4 KB tgmem): 17.80 TFLOPS (for 4 <= n_col < 24)
// Avoid NRA=64, NRB=64 (register spill drops to 10.13 TFLOPS).
struct mpp_mm_args {
    int   n_in, n_out, n_col;
    ulong w_off;
    int   has_bias, y_stride;
    float w_scale;
    int   pad0;
};

template <int NRA, int NRB, int NSG, typename Deq>
static inline void mpp_mm_core(device const uchar *wb,
                               device const half  *xh,
                               device float       *y,
                               constant mpp_mm_args &a,
                               device const float *bias,
                               device const float *xsc,
                               threadgroup half   *sa,
                               uint3 tgpig,
                               ushort tiitg) {
    constexpr int NK = 64;
    constexpr int NT = NSG * 32;
    constexpr int ROWS_PER_PASS = NT / 4;
    constexpr int PASSES = NRA / ROWS_PER_PASS;

    const int ra = (int)tgpig.x * NRA;
    const int rb = (int)tgpig.y * NRB;
    if (ra >= a.n_out || rb >= a.n_col) return;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm;

    auto tA0 = tensor(sa, dextents<int32_t, 2>(NK, NRA));
    auto tB0 = tensor((device half *)xh, dextents<int32_t, 2>(a.n_in, a.n_col), array<int, 2>({1, a.n_in}));
    auto cT  = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA0), float>();

    #pragma clang loop unroll(full)
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const int sub = ((int)tiitg & 3) * 8;
    const int r_base = (int)tiitg >> 2;

    for (int k0 = 0; k0 < a.n_in; k0 += NK) {
        #pragma clang loop unroll(full)
        for (int p = 0; p < PASSES; p++) {
            int r = p * ROWS_PER_PASS + r_base;
            int row = ra + r;
            threadgroup half *dst = sa + r * NK + sub;
            if (row < a.n_out) {
                Deq::run(wb, a.w_off, row, a.n_in, k0, sub, dst);
            } else {
                *(threadgroup half4 *)(dst + 0)  = half4(0.0h);
                *(threadgroup half4 *)(dst + 4)  = half4(0.0h);
                *(threadgroup half4 *)(dst + 32) = half4(0.0h);
                *(threadgroup half4 *)(dst + 36) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int kExt = min(NK, a.n_in - k0);
        auto tAv = tensor(sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, NK}));
        auto tBv = tensor((device half *)(xh + (ulong)rb * (ulong)a.n_in + k0),
                          dextents<int32_t, 2>(kExt, a.n_col - rb), array<int, 2>({1, a.n_in}));
        mm.run(tBv, tAv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float wsc = a.w_scale * (1.0f / 16384.0f);
    #pragma clang loop unroll(full)
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            int r = ra + (int)coord[0];
            int c = rb + (int)coord[1];
            if (r < a.n_out && c < a.n_col) {
                float v = cT[i] * (xsc[c] * wsc);
                if (a.has_bias) v += bias[r];
                cT[i] = v;
            }
        }
    }

    int tileM = min(NRA, a.n_out - ra);
    int tileN = min(NRB, a.n_col - rb);
    device float *dstTile = y + (ulong)rb * (ulong)a.y_stride + ra;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, a.y_stride}));
    cT.store(tD);
}

// Zero-threadgroup-memory direct device F16 GEMM (0 barriers, 0 staging).
kernel void k_mpp_mm_f16_direct(device const uchar *wb   [[buffer(0)]],
                                device const half  *xh   [[buffer(1)]],
                                device float       *y    [[buffer(2)]],
                                constant mpp_mm_args &a  [[buffer(3)]],
                                device const float *bias [[buffer(4)]],
                                device const float *xsc  [[buffer(5)]],
                                uint3 tgpig [[threadgroup_position_in_grid]]) {
    constexpr int NRA = 64, NRB = 32;
    const int ra = (int)tgpig.x * NRA;
    const int rb = (int)tgpig.y * NRB;
    if (ra >= a.n_out || rb >= a.n_col) return;
    const int tileM = min(NRA, a.n_out - ra);
    const int tileN = min(NRB, a.n_col - rb);

    device half *ptrA = (device half *)(wb + a.w_off) + (ulong)ra * (ulong)a.n_in;
    device half *ptrB = (device half *)xh + (ulong)rb * (ulong)a.n_in;
    auto tA = tensor(ptrA, dextents<int32_t, 2>(a.n_in, tileM), array<int, 2>({1, a.n_in}));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(a.n_in, tileN), array<int, 2>({1, a.n_in}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;

    mm.run(tB, tA, cT);

    const float wsc = a.w_scale * (1.0f / 16384.0f);
    #pragma clang loop unroll(full)
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            int r = ra + (int)coord[0], c = rb + (int)coord[1];
            if (r < a.n_out && c < a.n_col) {
                float v = cT[i] * (xsc[c] * wsc);
                if (a.has_bias) v += bias[r];
                cT[i] = v;
            }
        }
    }
    device float *dstTile = y + (ulong)rb * (ulong)a.y_stride + ra;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, a.y_stride}));
    cT.store(tD);
}

kernel void k_mpp_mm128_f16_direct(device const uchar *wb   [[buffer(0)]],
                                   device const half  *xh   [[buffer(1)]],
                                   device float       *y    [[buffer(2)]],
                                   constant mpp_mm_args &a  [[buffer(3)]],
                                   device const float *bias [[buffer(4)]],
                                   device const float *xsc  [[buffer(5)]],
                                   uint3 tgpig [[threadgroup_position_in_grid]]) {
    constexpr int NRA = 32, NRB = 128;
    const int ra = (int)tgpig.x * NRA;
    const int rb = (int)tgpig.y * NRB;
    if (ra >= a.n_out || rb >= a.n_col) return;
    const int tileM = min(NRA, a.n_out - ra);
    const int tileN = min(NRB, a.n_col - rb);

    device half *ptrA = (device half *)(wb + a.w_off) + (ulong)ra * (ulong)a.n_in;
    device half *ptrB = (device half *)xh + (ulong)rb * (ulong)a.n_in;
    auto tA = tensor(ptrA, dextents<int32_t, 2>(a.n_in, tileM), array<int, 2>({1, a.n_in}));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(a.n_in, tileN), array<int, 2>({1, a.n_in}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;

    mm.run(tB, tA, cT);

    const float wsc = a.w_scale * (1.0f / 16384.0f);
    #pragma clang loop unroll(full)
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            int r = ra + (int)coord[0], c = rb + (int)coord[1];
            if (r < a.n_out && c < a.n_col) {
                float v = cT[i] * (xsc[c] * wsc);
                if (a.has_bias) v += bias[r];
                cT[i] = v;
            }
        }
    }
    device float *dstTile = y + (ulong)rb * (ulong)a.y_stride + ra;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, a.y_stride}));
    cT.store(tD);
}

#define MPP_MM_PAIR(SUFFIX, DEQ) \
kernel void k_mpp_mm128_##SUFFIX(device const uchar *wb   [[buffer(0)]], \
                                 device const half  *xh   [[buffer(1)]], \
                                 device float       *y    [[buffer(2)]], \
                                 constant mpp_mm_args &a  [[buffer(3)]], \
                                 device const float *bias [[buffer(4)]], \
                                 device const float *xsc  [[buffer(5)]], \
                                 uint3 tgpig [[threadgroup_position_in_grid]], \
                                 ushort tiitg [[thread_index_in_threadgroup]]) { \
    threadgroup half sa[32 * 64]; \
    mpp_mm_core<32, 128, 4, DEQ>(wb, xh, y, a, bias, xsc, sa, tgpig, tiitg); \
} \
kernel void k_mpp_mm_##SUFFIX(device const uchar *wb   [[buffer(0)]], \
                              device const half  *xh   [[buffer(1)]], \
                              device float       *y    [[buffer(2)]], \
                              constant mpp_mm_args &a  [[buffer(3)]], \
                              device const float *bias [[buffer(4)]], \
                              device const float *xsc  [[buffer(5)]], \
                              uint3 tgpig [[threadgroup_position_in_grid]], \
                              ushort tiitg [[thread_index_in_threadgroup]]) { \
    threadgroup half sa[64 * 64]; \
    mpp_mm_core<64, 32, 4, DEQ>(wb, xh, y, a, bias, xsc, sa, tgpig, tiitg); \
} \
kernel void k_mpp_mm16_##SUFFIX(device const uchar *wb   [[buffer(0)]], \
                                device const half  *xh   [[buffer(1)]], \
                                device float       *y    [[buffer(2)]], \
                                constant mpp_mm_args &a  [[buffer(3)]], \
                                device const float *bias [[buffer(4)]], \
                                device const float *xsc  [[buffer(5)]], \
                                uint3 tgpig [[threadgroup_position_in_grid]], \
                                ushort tiitg [[thread_index_in_threadgroup]]) { \
    threadgroup half sa[32 * 64]; \
    mpp_mm_core<32, 16, 2, DEQ>(wb, xh, y, a, bias, xsc, sa, tgpig, tiitg); \
}

MPP_MM_PAIR(f32,     mpp_deq_f32)
MPP_MM_PAIR(f16,     mpp_deq_f16)
MPP_MM_PAIR(bf16,    mpp_deq_bf16)
MPP_MM_PAIR(q8_0,    mpp_deq_q8_0)
MPP_MM_PAIR(q4_0,    mpp_deq_q4_0)
MPP_MM_PAIR(q4_1,    mpp_deq_q4_1)
MPP_MM_PAIR(q5_0,    mpp_deq_q5_0)
MPP_MM_PAIR(q5_1,    mpp_deq_q5_1)
MPP_MM_PAIR(q2_K,    mpp_deq_q2_K)
MPP_MM_PAIR(q3_K,    mpp_deq_q3_K)
MPP_MM_PAIR(q4_K,    mpp_deq_q4_K)
MPP_MM_PAIR(q5_K,    mpp_deq_q5_K)
MPP_MM_PAIR(q6_K,    mpp_deq_q6_K)
MPP_MM_PAIR(iq4_nl,  mpp_deq_iq4_nl)
MPP_MM_PAIR(iq4_xs,  mpp_deq_iq4_xs)
MPP_MM_PAIR(mxfp4,   mpp_deq_mxfp4)
MPP_MM_PAIR(nvfp4,   mpp_deq_nvfp4)
MPP_MM_PAIR(iq1_s,   mpp_deq_iq1_s)
MPP_MM_PAIR(iq1_m,   mpp_deq_iq1_m)
MPP_MM_PAIR(iq2_xxs, mpp_deq_iq2_xxs)
MPP_MM_PAIR(iq2_xs,  mpp_deq_iq2_xs)
MPP_MM_PAIR(iq2_s,   mpp_deq_iq2_s)
MPP_MM_PAIR(iq3_xxs, mpp_deq_iq3_xxs)
MPP_MM_PAIR(iq3_s,   mpp_deq_iq3_s)

// ------------------------------------------------ Grouped MoE Apple M5 TensorOps GEMM
// Compact tile builder: scans eoff[0..ne] and emits non-empty 32-column tiles
// [total_tiles, (expert, idb, nr1)_0, ...] with zero host readback.
kernel void k_mpp_moe_tiles(device const int *eoff  [[buffer(0)]],
                            device uint      *tiles [[buffer(1)]],
                            constant int     &ne    [[buffer(2)]],
                            uint tid [[thread_position_in_threadgroup]]) {
    threadgroup int tcnt[512];
    threadgroup int toff[512];
    for (int e = (int)tid; e < ne; e += 256) {
        int c = eoff[e + 1] - eoff[e];
        tcnt[e] = (c + 31) >> 5;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int run = 0;
        for (int e = 0; e < ne; e++) {
            toff[e] = run;
            run += tcnt[e];
        }
        tiles[0] = (uint)run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = (int)tid; e < ne; e += 256) {
        int cbeg = eoff[e], count = eoff[e + 1] - cbeg;
        int nt = tcnt[e], base_t = toff[e];
        for (int t = 0; t < nt; t++) {
            int off = t * 32;
            int nr1 = min(32, count - off);
            uint dst = 1u + 3u * (uint)(base_t + t);
            tiles[dst + 0] = (uint)e;
            tiles[dst + 1] = (uint)(cbeg + off);
            tiles[dst + 2] = (uint)nr1;
        }
    }
}

struct mpp_moe_args {
    int   n_in, n_out;
    ulong w_off, estride;
    int   y_stride, has_bias, bias_stride, slots_per_token;
    int   has_escale;
    float w_scale;
};

union mpp_moe_tg {
    struct { half a[64 * 64]; half b[32 * 64]; } s;
    float c[32 * 64];
};

template <typename Deq>
static inline void mpp_moe_mm_core(device const uchar *wb,
                                   device const half  *xh,
                                   device float       *y,
                                   constant mpp_moe_args &a,
                                   device const float *bias,
                                   device const int   *colmap,
                                   device const uint  *tiles,
                                   device const float *xsc,
                                   device const float *escale,
                                   threadgroup mpp_moe_tg &tg,
                                   uint3 tgpig,
                                   ushort tiitg,
                                   ushort sgitg,
                                   ushort tiisg) {
    constexpr int NR0 = 64, NR1 = 32, NR1H = 16, NK = 64;
    const int tile = (int)tgpig.x;
    if (tile >= (int)tiles[0]) return;
    const int ra = (int)tgpig.y * NR0;
    if (ra >= a.n_out) return;

    const int ex  = (int)tiles[1 + 3 * tile + 0];
    const int idb = (int)tiles[1 + 3 * tile + 1];
    const int nr1 = (int)tiles[1 + 3 * tile + 2];
    const bool has_hi = nr1 > NR1H;
    const ulong w_off_ex = a.w_off + (ulong)ex * a.estride;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NR1H, NR0, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto tA0  = tensor(tg.s.a, dextents<int32_t, 2>(NK, NR0));
    auto tB00 = tensor(tg.s.b, dextents<int32_t, 2>(NK, NR1H));
    auto cT0  = mm.template get_destination_cooperative_tensor<decltype(tB00), decltype(tA0), float>();
    auto cT1  = mm.template get_destination_cooperative_tensor<decltype(tB00), decltype(tA0), float>();

    #pragma clang loop unroll(full)
    for (short i = 0; i < cT0.get_capacity(); ++i) {
        if (cT0.is_valid_element(i)) cT0[i] = 0.0f;
        if (cT1.is_valid_element(i)) cT1[i] = 0.0f;
    }

    const int sub = ((int)tiitg & 3) * 8;
    const int r_base = (int)tiitg >> 2;
    const int max_b4 = has_hi ? (NR1 * NK / 4) : (NR1H * NK / 4);

    for (int k0 = 0; k0 < a.n_in; k0 += NK) {
        #pragma clang loop unroll(full)
        for (int p = 0; p < 2; p++) {
            int r = p * 32 + r_base;
            int row = ra + r;
            threadgroup half *dst = tg.s.a + r * NK + sub;
            if (row < a.n_out) {
                Deq::run(wb, w_off_ex, row, a.n_in, k0, sub, dst);
            } else {
                *(threadgroup half4 *)(dst + 0)  = half4(0.0h);
                *(threadgroup half4 *)(dst + 4)  = half4(0.0h);
                *(threadgroup half4 *)(dst + 32) = half4(0.0h);
                *(threadgroup half4 *)(dst + 36) = half4(0.0h);
            }
        }
        for (int idx4 = (int)tiitg; idx4 < max_b4; idx4 += 128) {
            int cc = idx4 >> 4;
            int kk = (idx4 & 15) << 2;
            if (cc < nr1 && k0 + kk < a.n_in) {
                int slot = colmap[idb + cc];
                uint xrow = a.slots_per_token ? (uint)slot / (uint)a.slots_per_token : (uint)slot;
                *(threadgroup half4 *)(tg.s.b + cc * NK + kk) =
                    *(device const packed_half4 *)(xh + (ulong)xrow * (ulong)a.n_in + k0 + kk);
            } else {
                *(threadgroup half4 *)(tg.s.b + cc * NK + kk) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int kExt = min(NK, a.n_in - k0);
        auto tAv  = tensor(tg.s.a, dextents<int32_t, 2>(kExt, NR0), array<int, 2>({1, NK}));
        auto tB0v = tensor(tg.s.b, dextents<int32_t, 2>(kExt, NR1H), array<int, 2>({1, NK}));
        mm.run(tB0v, tAv, cT0);
        if (has_hi) {
            auto tB1v = tensor(tg.s.b + NR1H * NK, dextents<int32_t, 2>(kExt, NR1H), array<int, 2>({1, NK}));
            mm.run(tB1v, tAv, cT1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC0 = tensor(tg.c, dextents<int32_t, 2>(NR0, NR1H));
    cT0.store(tC0);
    if (has_hi) {
        auto tC1 = tensor(tg.c + NR1H * NR0, dextents<int32_t, 2>(NR0, NR1H));
        cT1.store(tC1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float esc = (a.has_escale ? escale[ex] : 1.0f) * a.w_scale * (1.0f / 16384.0f);
    const int nr0 = min(NR0, a.n_out - ra);
    for (int cc = (int)sgitg; cc < nr1; cc += 4) {
        int slot = colmap[idb + cc];
        uint xrow = a.slots_per_token ? (uint)slot / (uint)a.slots_per_token : (uint)slot;
        float col_sc = xsc[xrow] * esc;
        device float *dst_row = y + (ulong)slot * (ulong)a.y_stride + ra;
        threadgroup const float *src_row = tg.c + cc * NR0;
        for (int rr = (int)tiisg; rr < nr0; rr += 32) {
            float v = src_row[rr] * col_sc;
            if (a.has_bias) v += bias[(ulong)ex * (ulong)a.bias_stride + ra + rr];
            dst_row[rr] = v;
        }
    }
}

#define MPP_MOE_MM(SUFFIX, DEQ) \
kernel void k_mpp_moe_mm_##SUFFIX(device const uchar *wb     [[buffer(0)]], \
                                  device const half  *xh     [[buffer(1)]], \
                                  device float       *y      [[buffer(2)]], \
                                  constant mpp_moe_args &a   [[buffer(3)]], \
                                  device const float *bias   [[buffer(4)]], \
                                  device const int   *colmap [[buffer(5)]], \
                                  device const uint  *tiles  [[buffer(6)]], \
                                  device const float *xsc    [[buffer(7)]], \
                                  device const float *escale [[buffer(8)]], \
                                  uint3  tgpig [[threadgroup_position_in_grid]], \
                                  ushort tiitg [[thread_index_in_threadgroup]], \
                                  ushort sgitg [[simdgroup_index_in_threadgroup]], \
                                  ushort tiisg [[thread_index_in_simdgroup]]) { \
    threadgroup mpp_moe_tg tg; \
    mpp_moe_mm_core<DEQ>(wb, xh, y, a, bias, colmap, tiles, xsc, escale, tg, tgpig, tiitg, sgitg, tiisg); \
}

MPP_MOE_MM(f32,     mpp_deq_f32)
MPP_MOE_MM(f16,     mpp_deq_f16)
MPP_MOE_MM(bf16,    mpp_deq_bf16)
MPP_MOE_MM(q8_0,    mpp_deq_q8_0)
MPP_MOE_MM(q4_0,    mpp_deq_q4_0)
MPP_MOE_MM(q4_1,    mpp_deq_q4_1)
MPP_MOE_MM(q5_0,    mpp_deq_q5_0)
MPP_MOE_MM(q5_1,    mpp_deq_q5_1)
MPP_MOE_MM(q2_K,    mpp_deq_q2_K)
MPP_MOE_MM(q3_K,    mpp_deq_q3_K)
MPP_MOE_MM(q4_K,    mpp_deq_q4_K)
MPP_MOE_MM(q5_K,    mpp_deq_q5_K)
MPP_MOE_MM(q6_K,    mpp_deq_q6_K)
MPP_MOE_MM(iq4_nl,  mpp_deq_iq4_nl)
MPP_MOE_MM(iq4_xs,  mpp_deq_iq4_xs)
MPP_MOE_MM(mxfp4,   mpp_deq_mxfp4)
MPP_MOE_MM(nvfp4,   mpp_deq_nvfp4)
MPP_MOE_MM(iq2_xxs, mpp_deq_iq2_xxs)
MPP_MOE_MM(iq2_xs,  mpp_deq_iq2_xs)
MPP_MOE_MM(iq2_s,   mpp_deq_iq2_s)
MPP_MOE_MM(iq3_xxs, mpp_deq_iq3_xxs)
MPP_MOE_MM(iq3_s,   mpp_deq_iq3_s)

// ------------------------------------------------ Apple M5 TensorOps FlashAttention
// Online-softmax FlashAttention-2 with lazy e^8 rescaling, causal & sliding-window
// block skipping, ring-KV wrap handling, attention sinks, and optional softcap.
// Eliminates att_all global score traffic completely during prefill.
struct mpp_fa_args {
    int   head_dim, n_head, n_head_kv, n_col, pos;
    ulong l_off, v_off;
    float scale, softcap;
    int   window, has_sinks, q_stride, out_stride, kv_rows, kv_limit;
};

template <int DK, int Q>
static inline void mpp_fa_core(device const float *q_all,
                               device const uchar *kc,
                               device const uchar *vc,
                               device float       *out_all,
                               constant mpp_fa_args &a,
                               device const float *sinks,
                               threadgroup half   *sq,
                               threadgroup half   *skv,
                               threadgroup float  *ss,
                               threadgroup half   *sp,
                               threadgroup float  *sr,
                               threadgroup int    *sf,
                               uint3  tgpig,
                               ushort tiisg,
                               ushort sgitg) {
    constexpr int C = 32;
    constexpr int NSG = 4;
    constexpr int NT = NSG * 32;
    constexpr int NQ = Q / NSG;

    const int h  = (int)tgpig.x;
    const int c0 = (int)tgpig.y * Q;
    if (h >= a.n_head || c0 >= a.n_col) return;
    const int nq = min(Q, a.n_col - c0);
    const int tiitg = (int)sgitg * 32 + (int)tiisg;

    const int gqa = a.n_head / a.n_head_kv;
    const int kvh = h / gqa;
    const int kv_dim = a.n_head_kv * DK;
    device const half *k_base = (device const half *)(kc + a.l_off) + kvh * DK;
    device const half *v_base = (device const half *)(vc + a.v_off) + kvh * DK;

    // Stage queries per row with dynamic outlier protection so Q never overflows half.
    float q_row_scale[NQ];
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NQ; jj++) {
        int j = jj * NSG + (int)sgitg;
        float rmax = 0.0f;
        if (j < nq) {
            device const float *qrow = q_all + (ulong)(c0 + j) * (ulong)a.q_stride + h * DK;
            for (int d = (int)tiisg; d < DK; d += 32)
                rmax = max(rmax, fabs(qrow[d]));
            rmax = simd_max(rmax);
            float qinv = rmax > 1024.0f ? (16384.0f / rmax) : 1.0f;
            q_row_scale[jj] = a.scale / qinv;
            for (int d = (int)tiisg; d < DK; d += 32)
                sq[j * DK + d] = (half)(qrow[d] * qinv);
        } else {
            q_row_scale[jj] = a.scale;
            for (int d = (int)tiisg; d < DK; d += 32)
                sq[j * DK + d] = half(0.0h);
        }
    }

    float M[NQ], S[NQ];
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NQ; jj++) {
        M[jj] = -1e30f;
        S[jj] = 0.0f;
    }

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DK, C, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor(skv, dextents<int32_t, 2>(DK, C));
    auto co  = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < co.get_capacity(); ++i)
        if (co.is_valid_element(i)) co[i] = 0.0f;

    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int pos_lo = a.pos + c0;
    const int pos_hi = pos_lo + nq - 1;
    const int t_lo   = (a.window > 0 && pos_lo - a.window + 1 > 0) ? (pos_lo - a.window + 1) : 0;
    const int tb_beg = (t_lo / C) * C;
    const int full_lo = (a.window > 0 && pos_hi - a.window + 1 > 0) ? (pos_hi - a.window + 1) : 0;

    int iter = 0;
    for (int tb = tb_beg; tb <= pos_hi; tb += C) {
        ++iter;
        const bool direct_ok = (tb + C <= pos_hi + 1) && (
                               (a.kv_rows <= 0)
                                   ? (tb + C <= a.kv_limit)
                                   : ((tb % a.kv_rows) + C <= a.kv_rows && (tb % a.kv_rows) + C <= a.kv_limit));
        const int slot0 = (a.kv_rows > 0) ? (tb % a.kv_rows) : tb;

        // 1. Q * K^T -> ss
        if (direct_ok) {
            auto tk = tensor((device half *)(k_base + (ulong)slot0 * (ulong)kv_dim),
                             dextents<int32_t, 2>(DK, C), array<int, 2>({1, kv_dim}));
            mm_qk.run(tq, tk, ts);
        } else {
            for (int idx4 = tiitg; idx4 < (C * DK) / 4; idx4 += NT) {
                int r = idx4 / (DK / 4), d4 = (idx4 % (DK / 4)) * 4;
                int t = tb + r;
                if (t <= pos_hi) {
                    int sl = (a.kv_rows > 0) ? (t % a.kv_rows) : t;
                    *(threadgroup half4 *)(skv + r * DK + d4) =
                        *(device const packed_half4 *)(k_base + (ulong)sl * (ulong)kv_dim + d4);
                } else {
                    *(threadgroup half4 *)(skv + r * DK + d4) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tk = tensor(skv, dextents<int32_t, 2>(DK, C));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online softmax with lazy e^8 rescaling
        const bool need_mask = (tb < full_lo) || (tb + C - 1 > pos_lo);
        const int kv_t = tb + (int)tiisg;

        #pragma clang loop unroll(full)
        for (int jj = 0; jj < NQ; jj++) {
            const int j = jj * NSG + (int)sgitg;
            float s = ss[j * C + (int)tiisg] * q_row_scale[jj];
            if (a.softcap > 0.0f) {
                s = a.softcap * precise::tanh(s / a.softcap);
            }
            if (need_mask) {
                int q_pos = pos_lo + min(j, nq - 1);
                bool ok = (kv_t <= q_pos) && (a.window <= 0 || kv_t >= q_pos - a.window + 1);
                if (!ok) s = -INFINITY;
            }
            float m = max(M[jj], simd_max(s));
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) sf[0] = iter;
            }
            const half p = (s == -INFINITY) ? half(0.0h) : (half)exp(s - M[jj]);
            sp[j * C + (int)tiisg] = p;
            S[jj] = S[jj] * ms + simd_sum((float)p);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O (only on iterations where at least one row moved M) and accumulate P * V
        if (sf[0] == iter) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i))
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }

        if (direct_ok) {
            auto tv = tensor((device half *)(v_base + (ulong)slot0 * (ulong)kv_dim),
                             dextents<int32_t, 2>(DK, C), array<int, 2>({1, kv_dim}));
            mm_pv.run(tp, tv, co);
        } else {
            for (int idx4 = tiitg; idx4 < (C * DK) / 4; idx4 += NT) {
                int r = idx4 / (DK / 4), d4 = (idx4 % (DK / 4)) * 4;
                int t = tb + r;
                if (t <= pos_hi) {
                    int sl = (a.kv_rows > 0) ? (t % a.kv_rows) : t;
                    *(threadgroup half4 *)(skv + r * DK + d4) =
                        *(device const packed_half4 *)(v_base + (ulong)sl * (ulong)kv_dim + d4);
                } else {
                    *(threadgroup half4 *)(skv + r * DK + d4) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tv = tensor(skv, dextents<int32_t, 2>(DK, C));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final sink adjustment + 1/S normalization
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NQ; jj++) {
        const int j = jj * NSG + (int)sgitg;
        float ms = 1.0f;
        if (a.has_sinks) {
            const float sk = sinks[h];
            const float m  = max(M[jj], sk);
            ms = exp(M[jj] - m);
            S[jj] = S[jj] * ms + exp(sk - m);
        }
        if (tiisg == 0) sr[j] = (S[jj] == 0.0f) ? 0.0f : (ms / S[jj]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i))
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
    }

    device float *pdst = out_all + (ulong)c0 * (ulong)a.out_stride + h * DK;
    auto td = tensor(pdst, dextents<int32_t, 2>(DK, nq), array<int, 2>({1, a.out_stride}));
    co.store(td);
}

#define MPP_FA_KERNEL(NAME, DK, Q) \
kernel void NAME(device const float *q_all   [[buffer(0)]], \
                 device const uchar *kc      [[buffer(1)]], \
                 device const uchar *vc      [[buffer(2)]], \
                 device float       *out_all [[buffer(3)]], \
                 constant mpp_fa_args &a     [[buffer(4)]], \
                 device const float *sinks   [[buffer(5)]], \
                 uint3  tgpig [[threadgroup_position_in_grid]], \
                 ushort tiisg [[thread_index_in_simdgroup]], \
                 ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup half  sq[(Q) * (DK)]; \
    threadgroup half  skv[32 * (DK)]; \
    threadgroup float ss[(Q) * 32]; \
    threadgroup half  sp[(Q) * 32]; \
    threadgroup float sr[Q]; \
    threadgroup int   sf[1]; \
    mpp_fa_core<DK, Q>(q_all, kc, vc, out_all, a, sinks, sq, skv, ss, sp, sr, sf, tgpig, tiisg, sgitg); \
}

MPP_FA_KERNEL(k_mpp_fa_dk64,  64,  32)
MPP_FA_KERNEL(k_mpp_fa_dk128, 128, 32)
MPP_FA_KERNEL(k_mpp_fa_dk256, 256, 16)

// =============================================================================
// 4. NemoChonk Metal 4 Fast Route (42.35 TOPS INT8 TensorOps + Coalesced GEMV)
// =============================================================================

struct nc_mpp_q8_block { float d; int sum_q; char qs[32]; };
struct nc_mpp_hot_task { int tok_idx; int pick_k; int slot; int pad; };
struct nc_mpp_hot_tile { int slot; int task0; int n_cols; int pad; };

static inline float nc_mpp_bf16(ushort h) { return as_type<float>(uint(h) << 16); }

static inline float nc_mpp_fast_expf(float x) {
    if (isnan(x)) return x;
    if (x > 88.722839f) return INFINITY;
    if (x < -103.97208f) return 0.0f;
    return exp(x);
}

static inline float nc_mpp_fast_tanhf(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    if (fabs(x) < 1e-4f) return x * (1.0f - x * x * (1.0f / 3.0f));
    float e = nc_mpp_fast_expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

static inline float nc_mpp_fast_silu(float x) { return x / (1.0f + nc_mpp_fast_expf(-x)); }
static inline float nc_mpp_fast_sigmoid(float x) { return 1.0f / (1.0f + nc_mpp_fast_expf(-x)); }
static inline float nc_mpp_fast_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return nc_mpp_fast_expf(x);
    return log(1.0f + nc_mpp_fast_expf(x));
}
static inline float nc_mpp_fast_crelu2(float x) {
    if (!(x > 0.0f)) return 0.0f;
    float c = 16.0f * nc_mpp_fast_tanhf(x * 0.0625f);
    return c > 0.0f ? c * c : 0.0f;
}

static inline char nc_mpp_round_i8(float v) {
    float a = fabs(v);
    int iv = int(a + 0.5f);
    if (float(iv) - a > 0.5f) iv--;
    if (iv > 127) iv = 127;
    return char(v < 0.0f ? -iv : iv);
}

static inline uint nc_mpp_float_to_ord(float x) {
    if (x == 0.0f) return 0x80000000u;
    uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

static inline float nc_mpp_e4m3_to_f32(uchar b) {
    uint sign = uint(b & 0x80u) << 24, em = uint(b & 0x7Fu);
    if (em == 0u) return as_type<float>(sign);
    if (em == 0x7Fu) return as_type<float>(sign | 0x7FC00000u);
    uint e = em >> 3, m = em & 7u;
    if (e == 0u) {
        int se = 1;
        while ((m & 8u) == 0u) { m <<= 1; se--; }
        return as_type<float>(sign | (uint(se + 120) << 23) | ((m & 7u) << 20));
    }
    return as_type<float>(sign | ((e + 120u) << 23) | (m << 20));
}

static inline float nc_mpp_e8m0_half(uchar e) {
    if (e == 0u) return as_type<float>(0x00200000u);
    if (e == 1u) return as_type<float>(0x00400000u);
    if (e == 255u) return as_type<float>(0x7F800000u);
    return as_type<float>(uint(e - 1u) << 23);
}

// Signed doubled E2M1 codes for int8 x int8 TensorOps & GEMV (branchless 64-bit register immediate):
// 0..7 -> {0, 1, 2, 3, 4, 6, 8, 12}, 8..15 -> {0, -1, -2, -3, -4, -6, -8, -12}
static inline int8_t nc_mpp_e2m1_val(uint c) {
    const ulong lut_lo = 0x0C08060403020100ul;
    const ulong lut_hi = 0xF4F8FAFCFDFEFF00ul;
    const ulong w = (c & 8u) ? lut_hi : lut_lo;
    return as_type<int8_t>(uchar((w >> ((c & 7u) * 8u)) & 0xFFul));
}

// 1. Parallel 1-simdgroup-per-block Q8 quantizer (8 blocks / 256-thread TG)
kernel void k_mpp_nc_quant_q8_fast(device const float *x_in        [[buffer(0)]],
                                   device nc_mpp_q8_block *xq_out  [[buffer(1)]],
                                   constant int &n_cols            [[buffer(2)]],
                                   constant int &n_rows            [[buffer(3)]],
                                   uint3 tgpig [[threadgroup_position_in_grid]],
                                   ushort tiisg [[thread_index_in_simdgroup]],
                                   ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    int blk_idx = int(tgpig.x) * 8 + int(sgitg);
    int total_blocks = n_rows * (n_cols >> 5);
    if (blk_idx >= total_blocks) return;
    float v = x_in[ulong(blk_idx) * 32ul + ulong(tiisg)];
    float amax = simd_max(fabs(v));
    float d = amax * (1.0f / 127.0f);
    float id = d != 0.0f ? (1.0f / d) : 0.0f;
    char q = nc_mpp_round_i8(v * id);
    int sq = simd_sum(int(q));
    xq_out[blk_idx].qs[tiisg] = q;
    if (tiisg == 0) {
        xq_out[blk_idx].d = d;
        xq_out[blk_idx].sum_q = sq;
    }
}

// 2. Coalesced 4-row-per-simdgroup Q8_0 x nc_q8_block GEMV (2 simdgroups = 64 threads = 8 rows/TG)
kernel void k_mpp_nc_gemv_q8_dp4a(device const uchar *W            [[buffer(0)]],
                                  device const nc_mpp_q8_block *XQ [[buffer(1)]],
                                  device float *Y                  [[buffer(2)]],
                                  constant int &n_in               [[buffer(3)]],
                                  constant int &n_out              [[buffer(4)]],
                                  constant int &T                  [[buffer(5)]],
                                  uint3 tgpig [[threadgroup_position_in_grid]],
                                  ushort tiisg [[thread_index_in_simdgroup]],
                                  ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int row0 = int(tgpig.x) * 8 + int(sgitg) * 4;
    if (row0 >= n_out || T <= 0) return;
    const int n_blocks = n_in >> 5;
    const ulong row_bytes = ulong(n_blocks) * 34ul;
    const int b_off = int(tiisg >> 2);   // 0..7 (8 blocks per simdgroup iteration)
    const int q_off = int(tiisg & 3u) * 8;

    device const uchar *wrow0 = W + ulong(row0) * row_bytes;
    device const uchar *wrow1 = (row0 + 1 < n_out) ? (wrow0 + row_bytes) : wrow0;
    device const uchar *wrow2 = (row0 + 2 < n_out) ? (wrow0 + 2ul * row_bytes) : wrow0;
    device const uchar *wrow3 = (row0 + 3 < n_out) ? (wrow0 + 3ul * row_bytes) : wrow0;

    if (T == 1) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int b = b_off; b < n_blocks; b += 8) {
            device const nc_mpp_q8_block *xb = XQ + b;
            const float xd = xb->d;
            const int4 ix0 = int4(*(device const packed_char4 *)(xb->qs + q_off));
            const int4 ix1 = int4(*(device const packed_char4 *)(xb->qs + q_off + 4));
            const ulong bo = ulong(b) * 34ul;

            device const uchar *b0 = wrow0 + bo;
            float d0 = float(*(device const half *)b0);
            int4 w0a = int4(*(device const packed_char4 *)(b0 + 2 + q_off));
            int4 w0b = int4(*(device const packed_char4 *)(b0 + 6 + q_off));
            int dot0 = w0a.x*ix0.x + w0a.y*ix0.y + w0a.z*ix0.z + w0a.w*ix0.w +
                       w0b.x*ix1.x + w0b.y*ix1.y + w0b.z*ix1.z + w0b.w*ix1.w;
            acc0 = fma(float(dot0), d0 * xd, acc0);

            device const uchar *b1 = wrow1 + bo;
            float d1 = float(*(device const half *)b1);
            int4 w1a = int4(*(device const packed_char4 *)(b1 + 2 + q_off));
            int4 w1b = int4(*(device const packed_char4 *)(b1 + 6 + q_off));
            int dot1 = w1a.x*ix0.x + w1a.y*ix0.y + w1a.z*ix0.z + w1a.w*ix0.w +
                       w1b.x*ix1.x + w1b.y*ix1.y + w1b.z*ix1.z + w1b.w*ix1.w;
            acc1 = fma(float(dot1), d1 * xd, acc1);

            device const uchar *b2 = wrow2 + bo;
            float d2 = float(*(device const half *)b2);
            int4 w2a = int4(*(device const packed_char4 *)(b2 + 2 + q_off));
            int4 w2b = int4(*(device const packed_char4 *)(b2 + 6 + q_off));
            int dot2 = w2a.x*ix0.x + w2a.y*ix0.y + w2a.z*ix0.z + w2a.w*ix0.w +
                       w2b.x*ix1.x + w2b.y*ix1.y + w2b.z*ix1.z + w2b.w*ix1.w;
            acc2 = fma(float(dot2), d2 * xd, acc2);

            device const uchar *b3 = wrow3 + bo;
            float d3 = float(*(device const half *)b3);
            int4 w3a = int4(*(device const packed_char4 *)(b3 + 2 + q_off));
            int4 w3b = int4(*(device const packed_char4 *)(b3 + 6 + q_off));
            int dot3 = w3a.x*ix0.x + w3a.y*ix0.y + w3a.z*ix0.z + w3a.w*ix0.w +
                       w3b.x*ix1.x + w3b.y*ix1.y + w3b.z*ix1.z + w3b.w*ix1.w;
            acc3 = fma(float(dot3), d3 * xd, acc3);
        }
        float s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2), s3 = simd_sum(acc3);
        if (tiisg == 0) {
            Y[row0] = s0;
            if (row0 + 1 < n_out) Y[row0 + 1] = s1;
            if (row0 + 2 < n_out) Y[row0 + 2] = s2;
            if (row0 + 3 < n_out) Y[row0 + 3] = s3;
        }
        return;
    }

    int nc = min(T, 8);
    for (int c0 = 0; c0 < nc; c0 += 2) {
        const bool has1 = (c0 + 1 < nc);
        float a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;
        float a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;
        for (int b = b_off; b < n_blocks; b += 8) {
            const ulong bo = ulong(b) * 34ul;
            device const uchar *b0 = wrow0 + bo, *b1 = wrow1 + bo, *b2 = wrow2 + bo, *b3 = wrow3 + bo;
            float d0 = float(*(device const half *)b0), d1 = float(*(device const half *)b1);
            float d2 = float(*(device const half *)b2), d3 = float(*(device const half *)b3);
            int4 w0a = int4(*(device const packed_char4 *)(b0 + 2 + q_off)), w0b = int4(*(device const packed_char4 *)(b0 + 6 + q_off));
            int4 w1a = int4(*(device const packed_char4 *)(b1 + 2 + q_off)), w1b = int4(*(device const packed_char4 *)(b1 + 6 + q_off));
            int4 w2a = int4(*(device const packed_char4 *)(b2 + 2 + q_off)), w2b = int4(*(device const packed_char4 *)(b2 + 6 + q_off));
            int4 w3a = int4(*(device const packed_char4 *)(b3 + 2 + q_off)), w3b = int4(*(device const packed_char4 *)(b3 + 6 + q_off));

            device const nc_mpp_q8_block *xb0 = XQ + ulong(c0) * ulong(n_blocks) + b;
            float xd0 = xb0->d;
            int4 x0a = int4(*(device const packed_char4 *)(xb0->qs + q_off));
            int4 x0b = int4(*(device const packed_char4 *)(xb0->qs + q_off + 4));
            a00 = fma(float(w0a.x*x0a.x+w0a.y*x0a.y+w0a.z*x0a.z+w0a.w*x0a.w+w0b.x*x0b.x+w0b.y*x0b.y+w0b.z*x0b.z+w0b.w*x0b.w), d0 * xd0, a00);
            a10 = fma(float(w1a.x*x0a.x+w1a.y*x0a.y+w1a.z*x0a.z+w1a.w*x0a.w+w1b.x*x0b.x+w1b.y*x0b.y+w1b.z*x0b.z+w1b.w*x0b.w), d1 * xd0, a10);
            a20 = fma(float(w2a.x*x0a.x+w2a.y*x0a.y+w2a.z*x0a.z+w2a.w*x0a.w+w2b.x*x0b.x+w2b.y*x0b.y+w2b.z*x0b.z+w2b.w*x0b.w), d2 * xd0, a20);
            a30 = fma(float(w3a.x*x0a.x+w3a.y*x0a.y+w3a.z*x0a.z+w3a.w*x0a.w+w3b.x*x0b.x+w3b.y*x0b.y+w3b.z*x0b.z+w3b.w*x0b.w), d3 * xd0, a30);

            if (has1) {
                device const nc_mpp_q8_block *xb1 = XQ + ulong(c0 + 1) * ulong(n_blocks) + b;
                float xd1 = xb1->d;
                int4 x1a = int4(*(device const packed_char4 *)(xb1->qs + q_off));
                int4 x1b = int4(*(device const packed_char4 *)(xb1->qs + q_off + 4));
                a01 = fma(float(w0a.x*x1a.x+w0a.y*x1a.y+w0a.z*x1a.z+w0a.w*x1a.w+w0b.x*x1b.x+w0b.y*x1b.y+w0b.z*x1b.z+w0b.w*x1b.w), d0 * xd1, a01);
                a11 = fma(float(w1a.x*x1a.x+w1a.y*x1a.y+w1a.z*x1a.z+w1a.w*x1a.w+w1b.x*x1b.x+w1b.y*x1b.y+w1b.z*x1b.z+w1b.w*x1b.w), d1 * xd1, a11);
                a21 = fma(float(w2a.x*x1a.x+w2a.y*x1a.y+w2a.z*x1a.z+w2a.w*x1a.w+w2b.x*x1b.x+w2b.y*x1b.y+w2b.z*x1b.z+w2b.w*x1b.w), d2 * xd1, a21);
                a31 = fma(float(w3a.x*x1a.x+w3a.y*x1a.y+w3a.z*x1a.z+w3a.w*x1a.w+w3b.x*x1b.x+w3b.y*x1b.y+w3b.z*x1b.z+w3b.w*x1b.w), d3 * xd1, a31);
            }
        }
        float s00 = simd_sum(a00), s10 = simd_sum(a10), s20 = simd_sum(a20), s30 = simd_sum(a30);
        if (tiisg == 0) {
            device float *y0 = Y + ulong(c0) * ulong(n_out);
            y0[row0] = s00;
            if (row0 + 1 < n_out) y0[row0 + 1] = s10;
            if (row0 + 2 < n_out) y0[row0 + 2] = s20;
            if (row0 + 3 < n_out) y0[row0 + 3] = s30;
        }
        if (has1) {
            float s01 = simd_sum(a01), s11 = simd_sum(a11), s21 = simd_sum(a21), s31 = simd_sum(a31);
            if (tiisg == 0) {
                device float *y1 = Y + ulong(c0 + 1) * ulong(n_out);
                y1[row0] = s01;
                if (row0 + 1 < n_out) y1[row0 + 1] = s11;
                if (row0 + 2 < n_out) y1[row0 + 2] = s21;
                if (row0 + 3 < n_out) y1[row0 + 3] = s31;
            }
        }
    }
}

// 3. Apple M5 42.35 TOPS INT8 TensorOps GEMM (BM=64, BN=32, BK=32, 4 simdgroups = 128 threads)
kernel void k_mpp_nc_gemm_i8_q8(device const uchar *W            [[buffer(0)]],
                                device const nc_mpp_q8_block *XQ [[buffer(1)]],
                                device float *Y                  [[buffer(2)]],
                                constant int &n_in               [[buffer(3)]],
                                constant int &n_out              [[buffer(4)]],
                                constant int &T                  [[buffer(5)]],
                                uint3 tgpig [[threadgroup_position_in_grid]],
                                ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int NRA = 64, NRB = 32, NK = 32;
    threadgroup int8_t tg_w[NRA * NK];
    threadgroup int8_t tg_x[NRB * NK];
    threadgroup float  tg_ws[NRA];
    threadgroup float  tg_xd[NRB];

    const int row0 = int(tgpig.x) * NRA;
    const int col0 = int(tgpig.y) * NRB;
    if (row0 >= n_out || col0 >= T) return;

    const int n_blocks = n_in >> 5;
    const ulong row_bytes = ulong(n_blocks) * 34ul;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_i8;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_f32;

    auto tA = tensor(tg_w, dextents<int32_t, 2>(NK, NRA));
    auto tB = tensor(tg_x, dextents<int32_t, 2>(NK, NRB));
    auto cInt = mm_i8.get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();

    threadgroup half *dummy_h = (threadgroup half *)tg_w;
    auto dA = tensor(dummy_h, dextents<int32_t, 2>(NK, NRA));
    auto dB = tensor(dummy_h, dextents<int32_t, 2>(NK, NRB));
    auto cAcc = mm_f32.get_destination_cooperative_tensor<decltype(dB), decltype(dA), float>();

    #pragma clang loop unroll(full)
    for (short i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    const int ar = int(tiitg >> 1);
    const int ah = int(tiitg & 1u);
    const int gr = row0 + ar;

    for (int b = 0; b < n_blocks; ++b) {
        threadgroup int8_t *dstA = tg_w + ar * NK + ah * 16;
        if (gr < n_out) {
            device const uchar *blk = W + ulong(gr) * row_bytes + ulong(b) * 34ul;
            if (ah == 0) tg_ws[ar] = float(*(device const half *)blk);
            device const uchar *qp = blk + 2 + ah * 16;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                *(threadgroup char4 *)(dstA + j * 4) = *(device const packed_char4 *)(qp + j * 4);
            }
        } else {
            if (ah == 0) tg_ws[ar] = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) *(threadgroup char4 *)(dstA + j * 4) = char4(0);
        }

        if (tiitg < 64) {
            const int bc = int(tiitg >> 1);
            const int bh = int(tiitg & 1u);
            const int gc = col0 + bc;
            threadgroup int8_t *dstB = tg_x + bc * NK + bh * 16;
            if (gc < T) {
                device const nc_mpp_q8_block *xb = XQ + ulong(gc) * ulong(n_blocks) + b;
                if (bh == 0) tg_xd[bc] = xb->d;
                device const char *xp = xb->qs + bh * 16;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    *(threadgroup char4 *)(dstB + j * 4) = *(device const packed_char4 *)(xp + j * 4);
                }
            } else {
                if (bh == 0) tg_xd[bc] = 0.0f;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) *(threadgroup char4 *)(dstB + j * 4) = char4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (short i = 0; i < cInt.get_capacity(); ++i) {
            if (cInt.is_valid_element(i)) cInt[i] = 0;
        }
        mm_i8.run(tB, tA, cInt);

        #pragma clang loop unroll(full)
        for (short i = 0; i < cAcc.get_capacity(); ++i) {
            if (cAcc.is_valid_element(i)) {
                auto coord = cInt.get_multidimensional_index(i);
                cAcc[i] = fma(float(cInt[i]), tg_ws[coord[0]] * tg_xd[coord[1]], cAcc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int tileM = min(NRA, n_out - row0);
    int tileN = min(NRB, T - col0);
    auto tD = tensor(Y + ulong(col0) * ulong(n_out) + row0,
                     dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, n_out}));
    cAcc.store(tD);
}

// 4. Coalesced 4-row-per-simdgroup BF16 GEMV (2 simdgroups = 64 threads = 8 rows/TG)
kernel void k_mpp_nc_gemv_bf16_fast(device const ushort *W [[buffer(0)]],
                                    device const float  *X [[buffer(1)]],
                                    device float        *Y [[buffer(2)]],
                                    constant int &n_in     [[buffer(3)]],
                                    constant int &n_out    [[buffer(4)]],
                                    constant int &T        [[buffer(5)]],
                                    uint3 tgpig [[threadgroup_position_in_grid]],
                                    ushort tiisg [[thread_index_in_simdgroup]],
                                    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int row0 = int(tgpig.x) * 8 + int(sgitg) * 4;
    if (row0 >= n_out || T <= 0) return;
    device const ushort *w0 = W + ulong(row0) * ulong(n_in);
    device const ushort *w1 = (row0 + 1 < n_out) ? (w0 + n_in) : w0;
    device const ushort *w2 = (row0 + 2 < n_out) ? (w0 + 2ul * n_in) : w0;
    device const ushort *w3 = (row0 + 3 < n_out) ? (w0 + 3ul * n_in) : w0;
    const int nc = min(T, 8);

    for (int c = 0; c < nc; ++c) {
        device const float *xc = X + ulong(c) * ulong(n_in);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int d = int(tiisg) * 8; d + 8 <= n_in; d += 256) {
            float4 x0 = *(device const float4 *)(xc + d);
            float4 x1 = *(device const float4 *)(xc + d + 4);
            uint4 u0 = *(device const uint4 *)(w0 + d);
            a0 += as_type<float>((u0.x & 0xFFFFu) << 16) * x0.x + as_type<float>(u0.x & 0xFFFF0000u) * x0.y +
                  as_type<float>((u0.y & 0xFFFFu) << 16) * x0.z + as_type<float>(u0.y & 0xFFFF0000u) * x0.w +
                  as_type<float>((u0.z & 0xFFFFu) << 16) * x1.x + as_type<float>(u0.z & 0xFFFF0000u) * x1.y +
                  as_type<float>((u0.w & 0xFFFFu) << 16) * x1.z + as_type<float>(u0.w & 0xFFFF0000u) * x1.w;
            uint4 u1 = *(device const uint4 *)(w1 + d);
            a1 += as_type<float>((u1.x & 0xFFFFu) << 16) * x0.x + as_type<float>(u1.x & 0xFFFF0000u) * x0.y +
                  as_type<float>((u1.y & 0xFFFFu) << 16) * x0.z + as_type<float>(u1.y & 0xFFFF0000u) * x0.w +
                  as_type<float>((u1.z & 0xFFFFu) << 16) * x1.x + as_type<float>(u1.z & 0xFFFF0000u) * x1.y +
                  as_type<float>((u1.w & 0xFFFFu) << 16) * x1.z + as_type<float>(u1.w & 0xFFFF0000u) * x1.w;
            uint4 u2 = *(device const uint4 *)(w2 + d);
            a2 += as_type<float>((u2.x & 0xFFFFu) << 16) * x0.x + as_type<float>(u2.x & 0xFFFF0000u) * x0.y +
                  as_type<float>((u2.y & 0xFFFFu) << 16) * x0.z + as_type<float>(u2.y & 0xFFFF0000u) * x0.w +
                  as_type<float>((u2.z & 0xFFFFu) << 16) * x1.x + as_type<float>(u2.z & 0xFFFF0000u) * x1.y +
                  as_type<float>((u2.w & 0xFFFFu) << 16) * x1.z + as_type<float>(u2.w & 0xFFFF0000u) * x1.w;
            uint4 u3 = *(device const uint4 *)(w3 + d);
            a3 += as_type<float>((u3.x & 0xFFFFu) << 16) * x0.x + as_type<float>(u3.x & 0xFFFF0000u) * x0.y +
                  as_type<float>((u3.y & 0xFFFFu) << 16) * x0.z + as_type<float>(u3.y & 0xFFFF0000u) * x0.w +
                  as_type<float>((u3.z & 0xFFFFu) << 16) * x1.x + as_type<float>(u3.z & 0xFFFF0000u) * x1.y +
                  as_type<float>((u3.w & 0xFFFFu) << 16) * x1.z + as_type<float>(u3.w & 0xFFFF0000u) * x1.w;
        }
        float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
        if (tiisg == 0) {
            device float *yc = Y + ulong(c) * ulong(n_out);
            yc[row0] = s0;
            if (row0 + 1 < n_out) yc[row0 + 1] = s1;
            if (row0 + 2 < n_out) yc[row0 + 2] = s2;
            if (row0 + 3 < n_out) yc[row0 + 3] = s3;
        }
    }
}

// 5. Exact FP32 shared-X BF16 GEMM (4 rows x 32 cols per 128-thread TG, 16 KB tgmem)
kernel void k_mpp_nc_gemm_bf16_fast(device const ushort *W [[buffer(0)]],
                                    device const float  *X [[buffer(1)]],
                                    device float        *Y [[buffer(2)]],
                                    constant int &n_in     [[buffer(3)]],
                                    constant int &n_out    [[buffer(4)]],
                                    constant int &T        [[buffer(5)]],
                                    uint3 tgpig [[threadgroup_position_in_grid]],
                                    ushort tiitg [[thread_index_in_threadgroup]],
                                    ushort tiisg [[thread_index_in_simdgroup]],
                                    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sX[32 * 128];
    const int row  = int(tgpig.x) * 4 + int(sgitg);
    const int col0 = int(tgpig.y) * 32;
    const int nc   = min(T - col0, 32);
    if (nc <= 0) return;

    float acc[32];
    #pragma clang loop unroll(full)
    for (int c = 0; c < 32; ++c) acc[c] = 0.0f;

    device const ushort *wrow = (row < n_out) ? (W + ulong(row) * ulong(n_in)) : nullptr;

    for (int k0 = 0; k0 < n_in; k0 += 128) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            int idx = int(tiitg) + i * 128; // 0..1023 float4s
            int c   = idx >> 5;             // 0..31
            int f4  = (idx & 31) * 4;       // 0..124
            float4 v = (c < nc && (k0 + f4) < n_in)
                     ? *(device const float4 *)(X + ulong(col0 + c) * ulong(n_in) + ulong(k0 + f4))
                     : float4(0.0f);
            *(threadgroup float4 *)(sX + c * 128 + f4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (wrow && (k0 + int(tiisg) * 4) < n_in) {
            int xoff = int(tiisg) * 4;
            uint2 wv = *(device const uint2 *)(wrow + k0 + xoff);
            float wf0 = as_type<float>((wv.x & 0xFFFFu) << 16);
            float wf1 = as_type<float>(wv.x & 0xFFFF0000u);
            float wf2 = as_type<float>((wv.y & 0xFFFFu) << 16);
            float wf3 = as_type<float>(wv.y & 0xFFFF0000u);
            #pragma clang loop unroll(full)
            for (int c = 0; c < 32; ++c) {
                if (c < nc) {
                    float4 xv = *(threadgroup const float4 *)(sX + c * 128 + xoff);
                    acc[c] += wf0 * xv.x + wf1 * xv.y + wf2 * xv.z + wf3 * xv.w;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < n_out) {
        #pragma clang loop unroll(full)
        for (int c = 0; c < 32; ++c) {
            if (c < nc) {
                float v = simd_sum(acc[c]);
                if (tiisg == 0) Y[ulong(col0 + c) * ulong(n_out) + ulong(row)] = v;
            }
        }
    }
}

// 6. Fast simdgroup-reduced HC Read + RMSNorm
kernel void k_mpp_nc_hc_read_fast(device const float  *H            [[buffer(0)]],
                                  device const ushort *hc_read_bf16 [[buffer(1)]],
                                  device const ushort *norm_bf16    [[buffer(2)]],
                                  device float        *x_out        [[buffer(3)]],
                                  constant float      &eps          [[buffer(4)]],
                                  constant int        &D            [[buffer(5)]],
                                  constant int        &T            [[buffer(6)]],
                                  uint3 tgpig [[threadgroup_position_in_grid]],
                                  ushort tiitg [[thread_index_in_threadgroup]],
                                  ushort tiisg [[thread_index_in_simdgroup]],
                                  ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_w[8];
    threadgroup float sm_inv;
    const int t = int(tgpig.x), tid = int(tiitg);
    if (t >= T) return;

    const float r0 = nc_mpp_bf16(hc_read_bf16[0]), r1 = nc_mpp_bf16(hc_read_bf16[1]), r2 = nc_mpp_bf16(hc_read_bf16[2]);
    device const float *H0 = H + ulong(t) * 3ul * ulong(D);
    device const float *H1 = H0 + D, *H2 = H1 + D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float u = r0 * H0[d] + r1 * H1[d] + r2 * H2[d];
        ss = fma(u, u, ss);
    }
    ss = simd_sum(ss);
    if (tiisg == 0) sm_w[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = simd_sum(tiisg < 8 ? sm_w[tiisg] : 0.0f);
        if (tiisg == 0) sm_inv = rsqrt(v / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = sm_inv;
    device float *xo = x_out + ulong(t) * ulong(D);
    for (int d = tid; d < D; d += 256) {
        float u = r0 * H0[d] + r1 * H1[d] + r2 * H2[d];
        xo[d] = (u * inv) * nc_mpp_bf16(norm_bf16[d]);
    }
}

// 7. Fast simdgroup-reduced RMSNorm
kernel void k_mpp_nc_rmsnorm_fast(device const float  *x_in      [[buffer(0)]],
                                  device const ushort *norm_bf16 [[buffer(1)]],
                                  device float        *x_out     [[buffer(2)]],
                                  constant float      &eps       [[buffer(3)]],
                                  constant int        &C         [[buffer(4)]],
                                  constant int        &T         [[buffer(5)]],
                                  uint3 tgpig [[threadgroup_position_in_grid]],
                                  ushort tiitg [[thread_index_in_threadgroup]],
                                  ushort tiisg [[thread_index_in_simdgroup]],
                                  ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_w[8];
    threadgroup float sm_inv;
    const int t = int(tgpig.x), tid = int(tiitg);
    if (t >= T) return;

    device const float *xi = x_in + ulong(t) * ulong(C);
    float ss = 0.0f;
    for (int c = tid; c < C; c += 256) {
        float v = xi[c];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (tiisg == 0) sm_w[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = simd_sum(tiisg < 8 ? sm_w[tiisg] : 0.0f);
        if (tiisg == 0) sm_inv = rsqrt(v / float(C) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = sm_inv;
    device float *xo = x_out + ulong(t) * ulong(C);
    for (int c = tid; c < C; c += 256) xo[c] = (xi[c] * inv) * nc_mpp_bf16(norm_bf16[c]);
}

// 8. Fast simdgroup-reduced LayerNorm
kernel void k_mpp_nc_layernorm_fast(device const float  *x_in   [[buffer(0)]],
                                    device const ushort *w_bf16 [[buffer(1)]],
                                    device const ushort *b_bf16 [[buffer(2)]],
                                    device float        *x_out  [[buffer(3)]],
                                    constant float      &eps    [[buffer(4)]],
                                    constant int        &C      [[buffer(5)]],
                                    constant int        &T      [[buffer(6)]],
                                    uint3 tgpig [[threadgroup_position_in_grid]],
                                    ushort tiitg [[thread_index_in_threadgroup]],
                                    ushort tiisg [[thread_index_in_simdgroup]],
                                    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_w1[8], sm_w2[8];
    threadgroup float sm_mean, sm_inv;
    const int t = int(tgpig.x), tid = int(tiitg);
    if (t >= T) return;

    device const float *xi = x_in + ulong(t) * ulong(C);
    float s1 = 0.0f;
    for (int c = tid; c < C; c += 256) s1 += xi[c];
    s1 = simd_sum(s1);
    if (tiisg == 0) sm_w1[sgitg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = simd_sum(tiisg < 8 ? sm_w1[tiisg] : 0.0f);
        if (tiisg == 0) sm_mean = v / float(C);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float mean = sm_mean;
    float s2 = 0.0f;
    for (int c = tid; c < C; c += 256) {
        float df = xi[c] - mean;
        s2 = fma(df, df, s2);
    }
    s2 = simd_sum(s2);
    if (tiisg == 0) sm_w2[sgitg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = simd_sum(tiisg < 8 ? sm_w2[tiisg] : 0.0f);
        if (tiisg == 0) sm_inv = rsqrt(v / float(C) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = sm_inv;
    device float *xo = x_out + ulong(t) * ulong(C);
    for (int c = tid; c < C; c += 256)
        xo[c] = fma((xi[c] - mean) * inv, nc_mpp_bf16(w_bf16[c]), nc_mpp_bf16(b_bf16[c]));
}

// 9. Fast clamped ReLU^2
kernel void k_mpp_nc_crelu2_fast(device const float *x_in  [[buffer(0)]],
                                 device float       *y_out [[buffer(1)]],
                                 constant int       &n     [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (int(gid) < n) y_out[gid] = nc_mpp_fast_crelu2(x_in[gid]);
}

// 10. Fast GDP Conv1d + SiLU
kernel void k_mpp_nc_gdp_conv_fast(device const float  *q_raw             [[buffer(0)]],
                                   device const float  *k_raw             [[buffer(1)]],
                                   device const float  *v_raw             [[buffer(2)]],
                                   device const ushort *conv_w_bf16       [[buffer(3)]],
                                   device uchar        *conv_ring_base    [[buffer(4)]],
                                   constant ulong      &slot_stride_bytes [[buffer(5)]],
                                   constant int        &slot_in           [[buffer(6)]],
                                   constant int        &verify_ring       [[buffer(7)]],
                                   device float        *conv_out          [[buffer(8)]],
                                   constant int        &qdim              [[buffer(9)]],
                                   constant int        &kdim              [[buffer(10)]],
                                   constant int        &vdim              [[buffer(11)]],
                                   constant int        &T                 [[buffer(12)]],
                                   constant int        &reset_state       [[buffer(13)]],
                                   uint gid [[thread_position_in_grid]]) {
    const int c = int(gid), cdim = qdim + kdim + vdim;
    if (c >= cdim) return;

    device const ushort *kw = conv_w_bf16 + ulong(c) * 4ul;
    const float w0 = nc_mpp_bf16(kw[0]), w1 = nc_mpp_bf16(kw[1]), w2 = nc_mpp_bf16(kw[2]), w3 = nc_mpp_bf16(kw[3]);

    device float *conv_in = (device float *)(conv_ring_base + ulong(slot_in) * slot_stride_bytes);
    float h0 = reset_state ? 0.0f : conv_in[c];
    float h1 = reset_state ? 0.0f : conv_in[cdim + c];
    float h2 = reset_state ? 0.0f : conv_in[2 * cdim + c];

    int src_kind = (c < qdim) ? 0 : (c < qdim + kdim ? 1 : 2);
    device const float *src_base = (src_kind == 0) ? (q_raw + c)
                                 : (src_kind == 1) ? (k_raw + (c - qdim))
                                                   : (v_raw + (c - qdim - kdim));
    ulong src_stride = (src_kind == 0) ? ulong(qdim) : (src_kind == 1 ? ulong(kdim) : ulong(vdim));

    for (int t = 0; t < T; ++t) {
        float zt = src_base[ulong(t) * src_stride];
        float acc = fma(w0, h0, w1 * h1) + fma(w2, h2, w3 * zt);
        conv_out[ulong(t) * ulong(cdim) + ulong(c)] = nc_mpp_fast_silu(acc);
        h0 = h1; h1 = h2; h2 = zt;
        if (verify_ring) {
            int dst_slot = (slot_in + 1 + t) % 5;
            device float *conv_dst = (device float *)(conv_ring_base + ulong(dst_slot) * slot_stride_bytes);
            conv_dst[c]            = h0;
            conv_dst[cdim + c]     = h1;
            conv_dst[2 * cdim + c] = h2;
        }
    }
    if (!verify_ring) {
        conv_in[c]            = h0;
        conv_in[cdim + c]     = h1;
        conv_in[2 * cdim + c] = h2;
    }
}

// 11. Fast GDP QKV L2-norm + decay/beta gates
kernel void k_mpp_nc_gdp_prep_fast(device const float  *conv_out    [[buffer(0)]],
                                   device const float  *alpha_raw   [[buffer(1)]],
                                   device const float  *beta_raw    [[buffer(2)]],
                                   device const float  *ssm_a       [[buffer(3)]],
                                   device const ushort *ssm_dt_bf16 [[buffer(4)]],
                                   device float        *q_out       [[buffer(5)]],
                                   device float        *k_out       [[buffer(6)]],
                                   device float        *v_out       [[buffer(7)]],
                                   device float        *decay_out   [[buffer(8)]],
                                   device float        *beta_out    [[buffer(9)]],
                                   constant int        &H           [[buffer(10)]],
                                   constant int        &K_qk        [[buffer(11)]],
                                   constant int        &V_dim       [[buffer(12)]],
                                   constant int        &T           [[buffer(13)]],
                                   uint3 tgpig [[threadgroup_position_in_grid]],
                                   ushort tiisg [[thread_index_in_simdgroup]]) {
    const int h = int(tgpig.x), t = int(tgpig.y), l = int(tiisg);
    if (h >= H || t >= T) return;

    const int qdim = H * K_qk, kdim = 3 * qdim, vdim = 3 * H * V_dim, cdim = qdim + kdim + vdim;
    device const float *crow = conv_out + ulong(t) * ulong(cdim);

    device const float *qsrc = crow + h * K_qk;
    device float *qdst = q_out + (ulong(t) * ulong(H) + ulong(h)) * ulong(K_qk);
    float qss = 0.0f;
    for (int p = l; p < K_qk; p += 32) { float v = qsrc[p]; qss = fma(v, v, qss); }
    qss = simd_sum(qss);
    float q_scale = rsqrt(qss + 1e-6f) * rsqrt(float(K_qk));
    for (int p = l; p < K_qk; p += 32) qdst[p] = qsrc[p] * q_scale;

    for (int u = 0; u < 3; ++u) {
        device const float *ksrc = crow + qdim + (u * H + h) * K_qk;
        device float *kdst = k_out + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * ulong(K_qk);
        float kss = 0.0f;
        for (int p = l; p < K_qk; p += 32) { float v = ksrc[p]; kss = fma(v, v, kss); }
        kss = simd_sum(kss);
        float k_scale = rsqrt(kss + 1e-6f);
        for (int p = l; p < K_qk; p += 32) kdst[p] = ksrc[p] * k_scale;
    }

    for (int u = 0; u < 3; ++u) {
        device const float *vsrc = crow + qdim + kdim + (u * H + h) * V_dim;
        device float *vdst = v_out + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * ulong(V_dim);
        for (int p = l; p < V_dim; p += 32) vdst[p] = vsrc[p];
    }

    if (l == 0) {
        float al = alpha_raw[ulong(t) * ulong(H) + ulong(h)];
        float dt = nc_mpp_bf16(ssm_dt_bf16[h]);
        float g  = ssm_a[h] * nc_mpp_fast_softplus(al + dt);
        decay_out[ulong(t) * ulong(H) + ulong(h)] = nc_mpp_fast_expf(g);
        for (int u = 0; u < 3; ++u) {
            float bl = beta_raw[ulong(t) * 3ul * ulong(H) + ulong(u * H + h)];
            beta_out[(ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)] = nc_mpp_fast_sigmoid(bl);
        }
    }
}

// 12. Fast Register-Fused Depth-3 GDP Recurrence (32 x 8 = 256 threads / head)
kernel void k_mpp_nc_gdp_recur_fast(device const float  *q                 [[buffer(0)]],
                                    device const float  *k                 [[buffer(1)]],
                                    device const float  *v                 [[buffer(2)]],
                                    device const float  *decay             [[buffer(3)]],
                                    device const float  *beta              [[buffer(4)]],
                                    device const float  *gate_raw          [[buffer(5)]],
                                    device const ushort *ssm_norm_bf16     [[buffer(6)]],
                                    device uchar        *S_ring_base       [[buffer(7)]],
                                    constant ulong      &slot_stride_bytes [[buffer(8)]],
                                    constant int        &slot_in           [[buffer(9)]],
                                    constant int        &verify_ring       [[buffer(10)]],
                                    device float        *gdp_out           [[buffer(11)]],
                                    constant float      &rms_eps           [[buffer(12)]],
                                    constant int        &H                 [[buffer(13)]],
                                    constant int        &K_qk              [[buffer(14)]],
                                    constant int        &V_dim             [[buffer(15)]],
                                    constant int        &T                 [[buffer(16)]],
                                    constant int        &reset_state       [[buffer(17)]],
                                    uint3 tgpig [[threadgroup_position_in_grid]],
                                    uint3 tpitg [[thread_position_in_threadgroup]]) {
    threadgroup float sm_oz[64];
    const int h = int(tgpig.x), l = int(tpitg.x), w = int(tpitg.y);
    if (h >= H) return;

    const int ck = K_qk >> 5;
    const ulong head_off = ulong(h) * ulong(V_dim) * ulong(K_qk);
    device float *Sh_in = (device float *)(S_ring_base + ulong(slot_in) * slot_stride_bytes) + head_off;

    float nw0 = 0.0f, nw1 = 0.0f;
    if (w == 0) {
        device const ushort *nw = ssm_norm_bf16 + h * V_dim;
        if (l < V_dim) nw0 = nc_mpp_bf16(nw[l]);
        if (l + 32 < V_dim) nw1 = nc_mpp_bf16(nw[l + 32]);
    }

    float s[8][4];
    #pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
        int uv = w * 8 + r;
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            int col = c * 32 + l;
            s[r][c] = (!reset_state && uv < V_dim && c < ck) ? Sh_in[uv * K_qk + col] : 0.0f;
        }
    }

    if (ck == 4 && V_dim == 64) {
        for (int t = 0; t < T; ++t) {
            float dec = decay[ulong(t) * ulong(H) + ulong(h)];
            #pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                s[r][0] *= dec; s[r][1] *= dec; s[r][2] *= dec; s[r][3] *= dec;
            }
            #pragma clang loop unroll(full)
            for (int u = 0; u < 3; ++u) {
                device const float *ku = k + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * 128ul;
                device const float *vu = v + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * 64ul;
                float bet = beta[(ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)];
                float k0 = ku[l], k1 = ku[32 + l], k2 = ku[64 + l], k3 = ku[96 + l];
                #pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    float pr = simd_sum(fma(s[r][0], k0, fma(s[r][1], k1, fma(s[r][2], k2, s[r][3] * k3))));
                    float err = (vu[w * 8 + r] - pr) * bet;
                    s[r][0] = fma(err, k0, s[r][0]);
                    s[r][1] = fma(err, k1, s[r][1]);
                    s[r][2] = fma(err, k2, s[r][2]);
                    s[r][3] = fma(err, k3, s[r][3]);
                }
            }
            device const float *qh = q + (ulong(t) * ulong(H) + ulong(h)) * 128ul;
            device const float *gh = gate_raw + (ulong(t) * ulong(H) + ulong(h)) * 64ul;
            float q0 = qh[l], q1 = qh[32 + l], q2 = qh[64 + l], q3 = qh[96 + l];
            #pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                float opr = simd_sum(fma(s[r][0], q0, fma(s[r][1], q1, fma(s[r][2], q2, s[r][3] * q3))));
                if (l == 0) {
                    int uv = w * 8 + r;
                    sm_oz[uv] = opr * nc_mpp_fast_silu(gh[uv]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (w == 0) {
                float v0 = sm_oz[l], v1 = sm_oz[l + 32];
                float ss = simd_sum(fma(v0, v0, v1 * v1));
                float inv = rsqrt(ss * (1.0f / 64.0f) + rms_eps);
                device float *odst = gdp_out + (ulong(t) * ulong(H) + ulong(h)) * 64ul;
                odst[l]      = (v0 * inv) * nw0;
                odst[l + 32] = (v1 * inv) * nw1;
            }
            if (verify_ring) {
                int dst_slot = (slot_in + 1 + t) % 5;
                device float *Sh_dst = (device float *)(S_ring_base + ulong(dst_slot) * slot_stride_bytes) + head_off;
                #pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    int uv = w * 8 + r;
                    Sh_dst[uv * 128 + l]      = s[r][0];
                    Sh_dst[uv * 128 + 32 + l] = s[r][1];
                    Sh_dst[uv * 128 + 64 + l] = s[r][2];
                    Sh_dst[uv * 128 + 96 + l] = s[r][3];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (int t = 0; t < T; ++t) {
            float dec = decay[ulong(t) * ulong(H) + ulong(h)];
            #pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r)
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) s[r][c] *= dec;

            for (int u = 0; u < 3; ++u) {
                device const float *ku = k + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * ulong(K_qk);
                device const float *vu = v + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * ulong(V_dim);
                float bet = beta[(ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)];
                float kj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) if (c < ck) kj[c] = ku[c * 32 + l];
                #pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    int uv = w * 8 + r;
                    if (uv < V_dim) {
                        float pr = simd_sum(s[r][0]*kj[0] + s[r][1]*kj[1] + s[r][2]*kj[2] + s[r][3]*kj[3]);
                        float err = (vu[uv] - pr) * bet;
                        #pragma clang loop unroll(full)
                        for (int c = 0; c < 4; ++c) if (c < ck) s[r][c] += err * kj[c];
                    }
                }
            }
            device const float *qh = q + (ulong(t) * ulong(H) + ulong(h)) * ulong(K_qk);
            device const float *gh = gate_raw + (ulong(t) * ulong(H) + ulong(h)) * ulong(V_dim);
            float qj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) if (c < ck) qj[c] = qh[c * 32 + l];
            #pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                int uv = w * 8 + r;
                if (uv < V_dim) {
                    float opr = simd_sum(s[r][0]*qj[0] + s[r][1]*qj[1] + s[r][2]*qj[2] + s[r][3]*qj[3]);
                    if (l == 0) sm_oz[uv] = opr * nc_mpp_fast_silu(gh[uv]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (w == 0) {
                float v0 = (l < V_dim) ? sm_oz[l] : 0.0f;
                float v1 = (l + 32 < V_dim) ? sm_oz[l + 32] : 0.0f;
                float ss = simd_sum(v0 * v0 + v1 * v1);
                float inv = rsqrt(ss / float(V_dim) + rms_eps);
                device float *odst = gdp_out + (ulong(t) * ulong(H) + ulong(h)) * ulong(V_dim);
                if (l < V_dim) odst[l] = (v0 * inv) * nw0;
                if (l + 32 < V_dim) odst[l + 32] = (v1 * inv) * nw1;
            }
            if (verify_ring) {
                int dst_slot = (slot_in + 1 + t) % 5;
                device float *Sh_dst = (device float *)(S_ring_base + ulong(dst_slot) * slot_stride_bytes) + head_off;
                #pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    int uv = w * 8 + r;
                    if (uv < V_dim) {
                        #pragma clang loop unroll(full)
                        for (int c = 0; c < 4; ++c) if (c < ck) Sh_dst[uv * K_qk + c * 32 + l] = s[r][c];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!verify_ring) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < 8; ++r) {
            int uv = w * 8 + r;
            if (uv < V_dim) {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) if (c < ck) Sh_in[uv * K_qk + c * 32 + l] = s[r][c];
            }
        }
    }
}

// 13. Fast Parallel 256-thread Top-K Router + 8-Warp Q8 Quantizer
kernel void k_mpp_nc_moe_route_fast(device const float *gate_logits [[buffer(0)]],
                                    device const float *exp_probs_b [[buffer(1)]],
                                    device const ushort *perm_layer [[buffer(2)]],
                                    device const float *z_in        [[buffer(3)]],
                                    device ushort *slots_out        [[buffer(4)]],
                                    device float *weights_out       [[buffer(5)]],
                                    device nc_mpp_q8_block *zq_out  [[buffer(6)]],
                                    constant float &routed_scale    [[buffer(7)]],
                                    constant int &E                 [[buffer(8)]],
                                    constant int &K_used            [[buffer(9)]],
                                    constant int &moe_latent        [[buffer(10)]],
                                    constant int &T                 [[buffer(11)]],
                                    uint3 tgpig [[threadgroup_position_in_grid]],
                                    ushort tiitg [[thread_index_in_threadgroup]],
                                    ushort tiisg [[thread_index_in_simdgroup]],
                                    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_score[512];
    threadgroup ulong sm_wbest[8];
    threadgroup int   sm_win[32];
    threadgroup float sm_rw[32];
    threadgroup int   sm_cur_win;

    const int t = int(tgpig.x), tid = int(tiitg), warp = int(sgitg), lane = int(tiisg);
    if (t >= T) return;

    device const float *gl = gate_logits + ulong(t) * ulong(E);
    float sc0 = -1e38f, sc1 = -1e38f, sel0 = -1e38f, sel1 = -1e38f;
    if (tid < E) {
        sc0 = nc_mpp_fast_sigmoid(gl[tid]);
        sm_score[tid] = sc0;
        sel0 = sc0 + exp_probs_b[tid];
    }
    if (tid + 256 < E) {
        sc1 = nc_mpp_fast_sigmoid(gl[tid + 256]);
        sm_score[tid + 256] = sc1;
        sel1 = sc1 + exp_probs_b[tid + 256];
    }

    ulong k0 = (tid < E) ? ((ulong(nc_mpp_float_to_ord(sel0)) << 32) | ulong(0xFFFFu - uint(tid))) : 0ul;
    ulong k1 = (tid + 256 < E) ? ((ulong(nc_mpp_float_to_ord(sel1)) << 32) | ulong(0xFFFFu - uint(tid + 256))) : 0ul;

    for (int k = 0; k < K_used; ++k) {
        ulong my_best = max(k0, k1);
        for (ushort off = 16; off > 0; off >>= 1) {
            ulong oth = as_type<ulong>(simd_shuffle_xor(as_type<uint2>(my_best), off));
            my_best = max(my_best, oth);
        }
        if (lane == 0) sm_wbest[warp] = my_best;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp == 0) {
            ulong wb = (lane < 8) ? sm_wbest[lane] : 0ul;
            for (ushort off = 4; off > 0; off >>= 1) {
                ulong oth = as_type<ulong>(simd_shuffle_xor(as_type<uint2>(wb), off));
                wb = max(wb, oth);
            }
            if (lane == 0) {
                int win_e = int(0xFFFFu - uint(wb & 0xFFFFul));
                sm_win[k] = win_e;
                sm_cur_win = win_e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int we = sm_cur_win;
        if (we == tid) k0 = 0ul;
        if (we == tid + 256) k1 = 0ul;
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_used; ++k) {
            float uw = sm_score[sm_win[k]];
            sm_rw[k] = uw;
            wsum += uw;
        }
        float inv_w = wsum > 0.0f ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < K_used; ++k) {
            slots_out[ulong(t) * ulong(K_used) + ulong(k)]   = perm_layer[sm_win[k]];
            weights_out[ulong(t) * ulong(K_used) + ulong(k)] = sm_rw[k] * inv_w;
        }
    }

    int n_blocks = moe_latent >> 5;
    device const float *zt = z_in + ulong(t) * ulong(moe_latent);
    device nc_mpp_q8_block *zqt = zq_out + ulong(t) * ulong(n_blocks);
    for (int b = warp; b < n_blocks; b += 8) {
        float v = zt[b * 32 + lane];
        float amax = simd_max(fabs(v));
        float d = amax * (1.0f / 127.0f);
        float id = d != 0.0f ? (1.0f / d) : 0.0f;
        char q = nc_mpp_round_i8(v * id);
        int sq = simd_sum(int(q));
        zqt[b].qs[lane] = q;
        if (lane == 0) {
            zqt[b].d = d;
            zqt[b].sum_q = sq;
        }
    }
}

// 14. Fast FP8 Sparse-MQA Attention (simdgroup-reduced softmax + coalesced V accumulation)
kernel void k_mpp_nc_mqa_sparse_fast(device const float *q_in            [[buffer(0)]],
                                     device const uchar *k_fp8_cache     [[buffer(1)]],
                                     device const uchar *v_fp8_cache     [[buffer(2)]],
                                     device const float *kv_scales_cache [[buffer(3)]],
                                     device const int   *sel_keys        [[buffer(4)]],
                                     device float       *attn_out        [[buffer(5)]],
                                     constant int       &n_head          [[buffer(6)]],
                                     constant int       &head_dim        [[buffer(7)]],
                                     constant int       &idx_topk        [[buffer(8)]],
                                     constant int       &pos             [[buffer(9)]],
                                     constant int       &T               [[buffer(10)]],
                                     threadgroup float  *sm_scores       [[threadgroup(0)]],
                                     uint3 tgpig [[threadgroup_position_in_grid]],
                                     ushort tiitg [[thread_index_in_threadgroup]],
                                     ushort tiisg [[thread_index_in_simdgroup]],
                                     ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_wmax[8], sm_wsum[8];
    threadgroup float sm_gmax, sm_inv_sum;
    threadgroup float sm_vhalf[128];

    const int h = int(tgpig.x), t = int(tgpig.y), tid = int(tiitg), warp = int(sgitg), lane = int(tiisg);
    if (h >= n_head || t >= T) return;

    const int seq_len = pos + t + 1;
    const bool is_sparse = seq_len > idx_topk;
    const int n_keys = is_sparse ? idx_topk : seq_len;
    const int gw = head_dim < 128 ? head_dim : 128;
    const float scale = rsqrt(float(head_dim));

    device const float *qh = q_in + (ulong(t) * ulong(n_head) + ulong(h)) * ulong(head_dim);
    device const int *tkeys = sel_keys + ulong(t) * ulong(idx_topk);

    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        int tau = is_sparse ? tkeys[i] : i;
        if (uint(tau) >= uint(seq_len)) tau = 0;
        device const uchar *kt = k_fp8_cache + ulong(tau) * ulong(head_dim);
        float ks0 = kv_scales_cache[ulong(tau) * 4ul + 0ul];
        float ks1 = kv_scales_cache[ulong(tau) * 4ul + 1ul];
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float kv = nc_mpp_e4m3_to_f32(kt[d]) * ((d >= gw) ? ks1 : ks0);
            dot = fma(qh[d], kv, dot);
        }
        dot = simd_sum(dot);
        if (lane == 0) {
            float sc = dot * scale;
            sm_scores[i] = sc;
            local_max = max(local_max, sc);
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0) {
        float gm = simd_max(lane < 8 ? sm_wmax[lane] : -1e38f);
        if (lane == 0) sm_gmax = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gm = sm_gmax;
    float psum = 0.0f;
    for (int i = tid; i < n_keys; i += 256) {
        float p = nc_mpp_fast_expf(sm_scores[i] - gm);
        sm_scores[i] = p;
        psum += p;
    }
    psum = simd_sum(psum);
    if (lane == 0) sm_wsum[warp] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0) {
        float zs = simd_sum(lane < 8 ? sm_wsum[lane] : 0.0f);
        if (lane == 0) sm_inv_sum = zs > 0.0f ? (1.0f / zs) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_z = sm_inv_sum;
    device float *odst = attn_out + (ulong(t) * ulong(n_head) + ulong(h)) * ulong(head_dim);
    if (head_dim <= 128) {
        int d = tid & 127, half_id = tid >> 7;
        float acc = 0.0f;
        if (d < head_dim) {
            int vg = (d >= gw) ? 3 : 2;
            for (int i = half_id; i < n_keys; i += 2) {
                int tau = is_sparse ? tkeys[i] : i;
                if (uint(tau) >= uint(seq_len)) tau = 0;
                float vs = kv_scales_cache[ulong(tau) * 4ul + ulong(vg)];
                float vv = nc_mpp_e4m3_to_f32(v_fp8_cache[ulong(tau) * ulong(head_dim) + ulong(d)]) * vs;
                acc = fma(sm_scores[i], vv, acc);
            }
            if (half_id == 1) sm_vhalf[d] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (half_id == 0 && d < head_dim) odst[d] = (acc + sm_vhalf[d]) * inv_z;
    } else {
        for (int d = tid; d < head_dim; d += 256) {
            int vg = (d >= gw) ? 3 : 2;
            float acc = 0.0f;
            int i = 0;
            for (; i + 3 < n_keys; i += 4) {
                int t0 = is_sparse ? tkeys[i] : i;         if (uint(t0) >= uint(seq_len)) t0 = 0;
                int t1 = is_sparse ? tkeys[i + 1] : i + 1; if (uint(t1) >= uint(seq_len)) t1 = 0;
                int t2 = is_sparse ? tkeys[i + 2] : i + 2; if (uint(t2) >= uint(seq_len)) t2 = 0;
                int t3 = is_sparse ? tkeys[i + 3] : i + 3; if (uint(t3) >= uint(seq_len)) t3 = 0;
                float v0 = nc_mpp_e4m3_to_f32(v_fp8_cache[ulong(t0) * ulong(head_dim) + ulong(d)]) * kv_scales_cache[ulong(t0) * 4ul + ulong(vg)];
                float v1 = nc_mpp_e4m3_to_f32(v_fp8_cache[ulong(t1) * ulong(head_dim) + ulong(d)]) * kv_scales_cache[ulong(t1) * 4ul + ulong(vg)];
                float v2 = nc_mpp_e4m3_to_f32(v_fp8_cache[ulong(t2) * ulong(head_dim) + ulong(d)]) * kv_scales_cache[ulong(t2) * 4ul + ulong(vg)];
                float v3 = nc_mpp_e4m3_to_f32(v_fp8_cache[ulong(t3) * ulong(head_dim) + ulong(d)]) * kv_scales_cache[ulong(t3) * 4ul + ulong(vg)];
                acc = fma(sm_scores[i], v0, fma(sm_scores[i + 1], v1, fma(sm_scores[i + 2], v2, fma(sm_scores[i + 3], v3, acc))));
            }
            for (; i < n_keys; ++i) {
                int tau = is_sparse ? tkeys[i] : i;
                if (uint(tau) >= uint(seq_len)) tau = 0;
                float vv = nc_mpp_e4m3_to_f32(v_fp8_cache[ulong(tau) * ulong(head_dim) + ulong(d)]) * kv_scales_cache[ulong(tau) * 4ul + ulong(vg)];
                acc = fma(sm_scores[i], vv, acc);
            }
            odst[d] = acc * inv_z;
        }
    }
}

static inline int nc_mpp_mxfp4_dot(device const uchar *qs16, thread const char4 *xqs) {
    int acc = 0;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        uchar4 q4 = *(device const packed_uchar4 *)(qs16 + k * 4);
        char4 xl = xqs[k], xh = xqs[4 + k];
        acc += int(nc_mpp_e2m1_val(q4.x & 0xFu)) * int(xl.x) + int(nc_mpp_e2m1_val(q4.x >> 4)) * int(xh.x);
        acc += int(nc_mpp_e2m1_val(q4.y & 0xFu)) * int(xl.y) + int(nc_mpp_e2m1_val(q4.y >> 4)) * int(xh.y);
        acc += int(nc_mpp_e2m1_val(q4.z & 0xFu)) * int(xl.z) + int(nc_mpp_e2m1_val(q4.z >> 4)) * int(xh.z);
        acc += int(nc_mpp_e2m1_val(q4.w & 0xFu)) * int(xl.w) + int(nc_mpp_e2m1_val(q4.w >> 4)) * int(xh.w);
    }
    return acc;
}

// 15. Fast 4-row-per-subwarp MXFP4 W1 + clamped ReLU^2 (64 threads = 8 subwarps x 4 rows = 32 rows/TG)
kernel void k_mpp_nc_mxfp4_w1_fast(device const uchar *w1_hot           [[buffer(0)]],
                                   device const nc_mpp_q8_block *zq     [[buffer(1)]],
                                   device const nc_mpp_hot_task *tasks  [[buffer(2)]],
                                   device float *hot_h_out              [[buffer(3)]],
                                   constant int &moe_latent             [[buffer(4)]],
                                   constant int &n_ff_exp               [[buffer(5)]],
                                   constant int &n_tasks                [[buffer(6)]],
                                   uint3 tgpig [[threadgroup_position_in_grid]],
                                   ushort tiitg [[thread_index_in_threadgroup]]) {
    const int lane8 = int(tiitg & 7u);
    const int row0  = int(tgpig.x) * 32 + int(tiitg >> 3) * 4;
    const int task_id = int(tgpig.y);
    if (row0 >= n_ff_exp || task_id >= n_tasks) return;

    const nc_mpp_hot_task tk = tasks[task_id];
    const int n_blocks = moe_latent >> 5;
    const ulong row_bytes = ulong(n_blocks) * 17ul;
    const ulong slice_bytes = ulong(n_ff_exp) * row_bytes;
    device const uchar *w0 = w1_hot + ulong(tk.slot) * slice_bytes + ulong(row0) * row_bytes;
    device const uchar *w1 = (row0 + 1 < n_ff_exp) ? (w0 + row_bytes) : w0;
    device const uchar *w2 = (row0 + 2 < n_ff_exp) ? (w0 + 2ul * row_bytes) : w0;
    device const uchar *w3 = (row0 + 3 < n_ff_exp) ? (w0 + 3ul * row_bytes) : w0;
    device const nc_mpp_q8_block *xb_row = zq + ulong(tk.tok_idx) * ulong(n_blocks);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        char4 xqs[8];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) xqs[j] = *(device const packed_char4 *)(xb_row[b].qs + j * 4);
        const float xd = xb_row[b].d;
        const ulong bo = ulong(b) * 17ul;

        device const uchar *b0 = w0 + bo;
        a0 = fma(float(nc_mpp_mxfp4_dot(b0 + 1, xqs)), nc_mpp_e8m0_half(b0[0]) * xd, a0);
        device const uchar *b1 = w1 + bo;
        a1 = fma(float(nc_mpp_mxfp4_dot(b1 + 1, xqs)), nc_mpp_e8m0_half(b1[0]) * xd, a1);
        device const uchar *b2 = w2 + bo;
        a2 = fma(float(nc_mpp_mxfp4_dot(b2 + 1, xqs)), nc_mpp_e8m0_half(b2[0]) * xd, a2);
        device const uchar *b3 = w3 + bo;
        a3 = fma(float(nc_mpp_mxfp4_dot(b3 + 1, xqs)), nc_mpp_e8m0_half(b3[0]) * xd, a3);
    }
    a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2); a0 += simd_shuffle_xor(a0, 1);
    a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2); a1 += simd_shuffle_xor(a1, 1);
    a2 += simd_shuffle_xor(a2, 4); a2 += simd_shuffle_xor(a2, 2); a2 += simd_shuffle_xor(a2, 1);
    a3 += simd_shuffle_xor(a3, 4); a3 += simd_shuffle_xor(a3, 2); a3 += simd_shuffle_xor(a3, 1);
    if (lane8 == 0) {
        device float *dst = hot_h_out + ulong(task_id) * ulong(n_ff_exp);
        dst[row0] = nc_mpp_fast_crelu2(a0);
        if (row0 + 1 < n_ff_exp) dst[row0 + 1] = nc_mpp_fast_crelu2(a1);
        if (row0 + 2 < n_ff_exp) dst[row0 + 2] = nc_mpp_fast_crelu2(a2);
        if (row0 + 3 < n_ff_exp) dst[row0 + 3] = nc_mpp_fast_crelu2(a3);
    }
}

// 16. Fast 4-row-per-subwarp MXFP4 W2 (64 threads = 8 subwarps x 4 rows = 32 rows/TG)
kernel void k_mpp_nc_mxfp4_w2_fast(device const uchar *w2_hot           [[buffer(0)]],
                                   device const nc_mpp_q8_block *hot_hq [[buffer(1)]],
                                   device const nc_mpp_hot_task *tasks  [[buffer(2)]],
                                   device float *exp_out                [[buffer(3)]],
                                   constant int &n_ff_exp               [[buffer(4)]],
                                   constant int &moe_latent             [[buffer(5)]],
                                   constant int &K_used                 [[buffer(6)]],
                                   constant int &n_tasks                [[buffer(7)]],
                                   uint3 tgpig [[threadgroup_position_in_grid]],
                                   ushort tiitg [[thread_index_in_threadgroup]]) {
    const int lane8 = int(tiitg & 7u);
    const int row0  = int(tgpig.x) * 32 + int(tiitg >> 3) * 4;
    const int task_id = int(tgpig.y);
    if (row0 >= moe_latent || task_id >= n_tasks) return;

    const nc_mpp_hot_task tk = tasks[task_id];
    const int n_blocks = n_ff_exp >> 5;
    const ulong row_bytes = ulong(n_blocks) * 17ul;
    const ulong slice_bytes = ulong(moe_latent) * row_bytes;
    device const uchar *w0 = w2_hot + ulong(tk.slot) * slice_bytes + ulong(row0) * row_bytes;
    device const uchar *w1 = (row0 + 1 < moe_latent) ? (w0 + row_bytes) : w0;
    device const uchar *w2 = (row0 + 2 < moe_latent) ? (w0 + 2ul * row_bytes) : w0;
    device const uchar *w3 = (row0 + 3 < moe_latent) ? (w0 + 3ul * row_bytes) : w0;
    device const nc_mpp_q8_block *xb_row = hot_hq + ulong(task_id) * ulong(n_blocks);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        char4 xqs[8];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) xqs[j] = *(device const packed_char4 *)(xb_row[b].qs + j * 4);
        const float xd = xb_row[b].d;
        const ulong bo = ulong(b) * 17ul;

        device const uchar *b0 = w0 + bo;
        a0 = fma(float(nc_mpp_mxfp4_dot(b0 + 1, xqs)), nc_mpp_e8m0_half(b0[0]) * xd, a0);
        device const uchar *b1 = w1 + bo;
        a1 = fma(float(nc_mpp_mxfp4_dot(b1 + 1, xqs)), nc_mpp_e8m0_half(b1[0]) * xd, a1);
        device const uchar *b2 = w2 + bo;
        a2 = fma(float(nc_mpp_mxfp4_dot(b2 + 1, xqs)), nc_mpp_e8m0_half(b2[0]) * xd, a2);
        device const uchar *b3 = w3 + bo;
        a3 = fma(float(nc_mpp_mxfp4_dot(b3 + 1, xqs)), nc_mpp_e8m0_half(b3[0]) * xd, a3);
    }
    a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2); a0 += simd_shuffle_xor(a0, 1);
    a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2); a1 += simd_shuffle_xor(a1, 1);
    a2 += simd_shuffle_xor(a2, 4); a2 += simd_shuffle_xor(a2, 2); a2 += simd_shuffle_xor(a2, 1);
    a3 += simd_shuffle_xor(a3, 4); a3 += simd_shuffle_xor(a3, 2); a3 += simd_shuffle_xor(a3, 1);
    if (lane8 == 0) {
        device float *dst = exp_out + (ulong(tk.tok_idx) * ulong(K_used) + ulong(tk.pick_k)) * ulong(moe_latent);
        dst[row0] = a0;
        if (row0 + 1 < moe_latent) dst[row0 + 1] = a1;
        if (row0 + 2 < moe_latent) dst[row0 + 2] = a2;
        if (row0 + 3 < moe_latent) dst[row0 + 3] = a3;
    }
}

// 17. Grouped Apple M5 42.35 TOPS INT8 TensorOps MXFP4 W1 (BM=64, BN=16, BK=32, 128 threads)
kernel void k_mpp_nc_mxfp4_tc_w1(device const uchar *w1_hot           [[buffer(0)]],
                                 device const nc_mpp_q8_block *zq     [[buffer(1)]],
                                 device const nc_mpp_hot_task *tasks  [[buffer(2)]],
                                 device const nc_mpp_hot_tile *tiles  [[buffer(3)]],
                                 device float *hot_h_out              [[buffer(4)]],
                                 constant int &moe_latent             [[buffer(5)]],
                                 constant int &n_ff_exp               [[buffer(6)]],
                                 constant int &n_tiles                [[buffer(7)]],
                                 uint3 tgpig [[threadgroup_position_in_grid]],
                                 ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int NRA = 64, NRB = 16, NK = 32;
    threadgroup int8_t tg_w[NRA * NK];
    threadgroup int8_t tg_x[NRB * NK];
    threadgroup float  tg_ws[NRA];
    threadgroup float  tg_xd[NRB];

    const int tile_id = int(tgpig.y);
    const int row0    = int(tgpig.x) * NRA;
    if (tile_id >= n_tiles || row0 >= n_ff_exp) return;
    const nc_mpp_hot_tile tl = tiles[tile_id];
    if (tl.n_cols <= 0) return;

    const int n_blocks = moe_latent >> 5;
    const ulong row_bytes = ulong(n_blocks) * 17ul;
    const ulong slice_bytes = ulong(n_ff_exp) * row_bytes;
    device const uchar *wslice = w1_hot + ulong(tl.slot) * slice_bytes;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_i8;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_f32;

    auto tA = tensor(tg_w, dextents<int32_t, 2>(NK, NRA));
    auto tB = tensor(tg_x, dextents<int32_t, 2>(NK, NRB));
    auto cInt = mm_i8.get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();

    threadgroup half *dummy_h = (threadgroup half *)tg_w;
    auto dA = tensor(dummy_h, dextents<int32_t, 2>(NK, NRA));
    auto dB = tensor(dummy_h, dextents<int32_t, 2>(NK, NRB));
    auto cAcc = mm_f32.get_destination_cooperative_tensor<decltype(dB), decltype(dA), float>();

    #pragma clang loop unroll(full)
    for (short i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    const int ar = int(tiitg >> 1);
    const int ah = int(tiitg & 1u);
    const int gr = row0 + ar;

    for (int b = 0; b < n_blocks; ++b) {
        threadgroup int8_t *rowW = tg_w + ar * NK;
        if (gr < n_ff_exp) {
            device const uchar *wb = wslice + ulong(gr) * row_bytes + ulong(b) * 17ul;
            if (ah == 0) tg_ws[ar] = nc_mpp_e8m0_half(wb[0]);
            device const uchar *qp = wb + 1 + ah * 8;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                uchar by = qp[j];
                rowW[ah * 8 + j]      = nc_mpp_e2m1_val(by & 0xFu);
                rowW[16 + ah * 8 + j] = nc_mpp_e2m1_val(by >> 4);
            }
        } else {
            if (ah == 0) tg_ws[ar] = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                rowW[ah * 8 + j]      = 0;
                rowW[16 + ah * 8 + j] = 0;
            }
        }

        if (tiitg < 32) {
            const int bc = int(tiitg >> 1);
            const int bh = int(tiitg & 1u);
            threadgroup int8_t *dstB = tg_x + bc * NK + bh * 16;
            if (bc < tl.n_cols) {
                int tok = tasks[tl.task0 + bc].tok_idx;
                device const nc_mpp_q8_block *xb = zq + ulong(tok) * ulong(n_blocks) + b;
                if (bh == 0) tg_xd[bc] = xb->d;
                device const char *xp = xb->qs + bh * 16;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    *(threadgroup char4 *)(dstB + j * 4) = *(device const packed_char4 *)(xp + j * 4);
            } else {
                if (bh == 0) tg_xd[bc] = 0.0f;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) *(threadgroup char4 *)(dstB + j * 4) = char4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (short i = 0; i < cInt.get_capacity(); ++i) {
            if (cInt.is_valid_element(i)) cInt[i] = 0;
        }
        mm_i8.run(tB, tA, cInt);

        #pragma clang loop unroll(full)
        for (short i = 0; i < cAcc.get_capacity(); ++i) {
            if (cAcc.is_valid_element(i)) {
                auto coord = cInt.get_multidimensional_index(i);
                cAcc[i] = fma(float(cInt[i]), tg_ws[coord[0]] * tg_xd[coord[1]], cAcc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = nc_mpp_fast_crelu2(cAcc[i]);
    }

    int tileM = min(NRA, n_ff_exp - row0);
    auto tD = tensor(hot_h_out + ulong(tl.task0) * ulong(n_ff_exp) + row0,
                     dextents<int32_t, 2>(tileM, tl.n_cols), array<int, 2>({1, n_ff_exp}));
    cAcc.store(tD);
}

// 18. Grouped Apple M5 42.35 TOPS INT8 TensorOps MXFP4 W2 (BM=64, BN=16, BK=32, 128 threads)
kernel void k_mpp_nc_mxfp4_tc_w2(device const uchar *w2_hot           [[buffer(0)]],
                                 device const nc_mpp_q8_block *hot_hq [[buffer(1)]],
                                 device const nc_mpp_hot_task *tasks  [[buffer(2)]],
                                 device const nc_mpp_hot_tile *tiles  [[buffer(3)]],
                                 device float *exp_out                [[buffer(4)]],
                                 constant int &n_ff_exp               [[buffer(5)]],
                                 constant int &moe_latent             [[buffer(6)]],
                                 constant int &K_used                 [[buffer(7)]],
                                 constant int &n_tiles                [[buffer(8)]],
                                 uint3 tgpig [[threadgroup_position_in_grid]],
                                 ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int NRA = 64, NRB = 16, NK = 32;
    threadgroup int8_t tg_w[NRA * NK];
    threadgroup int8_t tg_x[NRB * NK];
    threadgroup float  tg_ws[NRA];
    threadgroup float  tg_xd[NRB];

    const int tile_id = int(tgpig.y);
    const int row0    = int(tgpig.x) * NRA;
    if (tile_id >= n_tiles || row0 >= moe_latent) return;
    const nc_mpp_hot_tile tl = tiles[tile_id];
    if (tl.n_cols <= 0) return;

    const int n_blocks = n_ff_exp >> 5;
    const ulong row_bytes = ulong(n_blocks) * 17ul;
    const ulong slice_bytes = ulong(moe_latent) * row_bytes;
    device const uchar *wslice = w2_hot + ulong(tl.slot) * slice_bytes;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_i8;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_f32;

    auto tA = tensor(tg_w, dextents<int32_t, 2>(NK, NRA));
    auto tB = tensor(tg_x, dextents<int32_t, 2>(NK, NRB));
    auto cInt = mm_i8.get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();

    threadgroup half *dummy_h = (threadgroup half *)tg_w;
    auto dA = tensor(dummy_h, dextents<int32_t, 2>(NK, NRA));
    auto dB = tensor(dummy_h, dextents<int32_t, 2>(NK, NRB));
    auto cAcc = mm_f32.get_destination_cooperative_tensor<decltype(dB), decltype(dA), float>();

    #pragma clang loop unroll(full)
    for (short i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    const int ar = int(tiitg >> 1);
    const int ah = int(tiitg & 1u);
    const int gr = row0 + ar;

    for (int b = 0; b < n_blocks; ++b) {
        threadgroup int8_t *rowW = tg_w + ar * NK;
        if (gr < moe_latent) {
            device const uchar *wb = wslice + ulong(gr) * row_bytes + ulong(b) * 17ul;
            if (ah == 0) tg_ws[ar] = nc_mpp_e8m0_half(wb[0]);
            device const uchar *qp = wb + 1 + ah * 8;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                uchar by = qp[j];
                rowW[ah * 8 + j]      = nc_mpp_e2m1_val(by & 0xFu);
                rowW[16 + ah * 8 + j] = nc_mpp_e2m1_val(by >> 4);
            }
        } else {
            if (ah == 0) tg_ws[ar] = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                rowW[ah * 8 + j]      = 0;
                rowW[16 + ah * 8 + j] = 0;
            }
        }

        if (tiitg < 32) {
            const int bc = int(tiitg >> 1);
            const int bh = int(tiitg & 1u);
            threadgroup int8_t *dstB = tg_x + bc * NK + bh * 16;
            if (bc < tl.n_cols) {
                device const nc_mpp_q8_block *xb = hot_hq + ulong(tl.task0 + bc) * ulong(n_blocks) + b;
                if (bh == 0) tg_xd[bc] = xb->d;
                device const char *xp = xb->qs + bh * 16;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    *(threadgroup char4 *)(dstB + j * 4) = *(device const packed_char4 *)(xp + j * 4);
            } else {
                if (bh == 0) tg_xd[bc] = 0.0f;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) *(threadgroup char4 *)(dstB + j * 4) = char4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (short i = 0; i < cInt.get_capacity(); ++i) {
            if (cInt.is_valid_element(i)) cInt[i] = 0;
        }
        mm_i8.run(tB, tA, cInt);

        #pragma clang loop unroll(full)
        for (short i = 0; i < cAcc.get_capacity(); ++i) {
            if (cAcc.is_valid_element(i)) {
                auto coord = cInt.get_multidimensional_index(i);
                cAcc[i] = fma(float(cInt[i]), tg_ws[coord[0]] * tg_xd[coord[1]], cAcc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            auto coord = cAcc.get_multidimensional_index(i);
            int r = row0 + int(coord[0]);
            int c = int(coord[1]);
            if (r < moe_latent && c < tl.n_cols) {
                nc_mpp_hot_task tk = tasks[tl.task0 + c];
                ulong dst_idx = (ulong(tk.tok_idx) * ulong(K_used) + ulong(tk.pick_k)) * ulong(moe_latent) + ulong(r);
                exp_out[dst_idx] = cAcc[i];
            }
        }
    }
}

// 19. Scatter compact warm-expert outputs into exp_out
kernel void k_mpp_nc_scatter_warm(device const float  *warm_compact  [[buffer(0)]],
                                  device const ushort *warm_pick_idx [[buffer(1)]],
                                  device float        *exp_out       [[buffer(2)]],
                                  constant int        &moe_latent    [[buffer(3)]],
                                  constant int        &n_warm_picks  [[buffer(4)]],
                                  uint3 tgpig [[threadgroup_position_in_grid]],
                                  uint3 tpitg [[thread_position_in_threadgroup]],
                                  uint3 ntg   [[threads_per_threadgroup]]) {
    const int wi = int(tgpig.y);
    const int d  = int(tgpig.x * ntg.x + tpitg.x);
    if (wi >= n_warm_picks || d >= moe_latent) return;
    ulong dst_pick = ulong(warm_pick_idx[wi]);
    exp_out[dst_pick * ulong(moe_latent) + ulong(d)] = warm_compact[ulong(wi) * ulong(moe_latent) + ulong(d)];
}

// 20. Zero-sync device-side MoE task & 16-col tile builder (eliminates all 28 CPU syncs/step)
kernel void k_mpp_nc_moe_tile_dev(device const ushort    *slots     [[buffer(0)]],
                                  device nc_mpp_hot_task *out_tasks [[buffer(1)]],
                                  device nc_mpp_hot_tile *out_tiles [[buffer(2)]],
                                  constant int           &E         [[buffer(3)]],
                                  constant int           &K_used    [[buffer(4)]],
                                  constant int           &T         [[buffer(5)]],
                                  constant int           &max_tiles [[buffer(6)]],
                                  ushort tiitg [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cnt[512];
    threadgroup atomic_uint off[512];
    threadgroup uint base_off[512];
    threadgroup uint tile_off[513];

    const int tid = int(tiitg);
    const int total_picks = T * K_used;
    if (max_tiles <= 0) {
        for (int i = tid; i < total_picks; i += 256) {
            int t = i / K_used, k = i - t * K_used;
            out_tasks[i] = { t, k, int(slots[i]), 0 };
        }
        return;
    }

    for (int s = tid; s < 512; s += 256) {
        atomic_store_explicit(&cnt[s], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = tid; i < total_picks; i += 256) {
        uint sl = uint(slots[i]);
        if (sl < uint(E)) atomic_fetch_add_explicit(&cnt[sl], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint sum = 0u, tsum = 0u;
        for (int s = 0; s < E; ++s) {
            uint c = atomic_load_explicit(&cnt[s], memory_order_relaxed);
            base_off[s] = sum;
            atomic_store_explicit(&off[s], sum, memory_order_relaxed);
            tile_off[s] = tsum;
            sum  += c;
            tsum += (c + 15u) >> 4;
        }
        tile_off[E] = tsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_tiles = int(tile_off[E]);
    for (int s = tid; s < E; s += 256) {
        int c = int(atomic_load_explicit(&cnt[s], memory_order_relaxed));
        if (c > 0) {
            int b_off = int(base_off[s]);
            int t_off = int(tile_off[s]);
            for (int c0 = 0, ti = 0; c0 < c; c0 += 16, ++ti) {
                if (t_off + ti < max_tiles) {
                    int nc = min(16, c - c0);
                    out_tiles[t_off + ti] = { s, b_off + c0, nc, 0 };
                }
            }
        }
    }
    for (int ti = n_tiles + tid; ti < max_tiles; ti += 256) {
        out_tiles[ti] = { 0, 0, 0, 0 };
    }
    for (int i = tid; i < total_picks; i += 256) {
        int sl = int(slots[i]);
        if (uint(sl) < uint(E)) {
            uint pos = atomic_fetch_add_explicit(&off[sl], 1u, memory_order_relaxed);
            int t = i / K_used, k = i - t * K_used;
            out_tasks[pos] = { t, k, sl, 0 };
        }
    }
}

// =============================================================================
// 5. Inkling 2 Mini Metal 4 TensorOps Ring FlashAttention (F32 & Q8_0 KV rings)
// =============================================================================

struct mpp_ink2_fa_args {
    uint pos, T, heads, kv_heads, dim;
    uint capacity, row_bytes, window, extent, q8;
    float scale;
};

static inline void mpp_ink2_load_ring_tile(device const uchar *ring,
                                           uint capacity,
                                           uint row_bytes,
                                           uint kv_head,
                                           uint q8,
                                           int tb,
                                           int pos_hi,
                                           threadgroup half *skv,
                                           ushort tiitg) {
    constexpr int C = 32, DK = 128, NT = 128;
    for (int idx4 = (int)tiitg; idx4 < (C * DK) / 4; idx4 += NT) {
        int r = idx4 >> 5, d4 = (idx4 & 31) << 2;
        int t = tb + r;
        if (t >= 0 && t <= pos_hi) {
            uint sl = (uint)t % capacity;
            device const uchar *row = ring + (ulong)sl * (ulong)row_bytes;
            if (!q8) {
                float4 fv = *(device const packed_float4 *)((device const float *)row + kv_head * DK + (uint)d4);
                *(threadgroup half4 *)(skv + r * DK + d4) = half4(fv);
            } else {
                device const uchar *blk = row + (ulong)(kv_head * 4u + ((uint)d4 >> 5)) * 34ul;
                half d = *(device const half *)blk;
                char4 qv = *(device const packed_char4 *)(blk + 2 + ((uint)d4 & 31u));
                *(threadgroup half4 *)(skv + r * DK + d4) = half4(qv) * d;
            }
        } else {
            *(threadgroup half4 *)(skv + r * DK + d4) = half4(0.0h);
        }
    }
}

kernel void k_mpp_ink2_fa(device const float *q_all    [[buffer(0)]],
                          device const uchar *keys     [[buffer(1)]],
                          device const uchar *values   [[buffer(2)]],
                          device const float *relative [[buffer(3)]],
                          device const float *sink     [[buffer(4)]],
                          device float       *out_all  [[buffer(5)]],
                          constant mpp_ink2_fa_args &a [[buffer(6)]],
                          uint3  tgpig [[threadgroup_position_in_grid]],
                          ushort tiisg [[thread_index_in_simdgroup]],
                          ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int DK = 128, Q = 32, C = 32, NSG = 4, NQ = Q / NSG;
    threadgroup half  sq[Q * DK];
    threadgroup half  skv[C * DK];
    threadgroup float ss[Q * C];
    threadgroup half  sp[Q * C];
    threadgroup float sr[Q];
    threadgroup int   sf[1];

    const uint h = tgpig.x;
    const int c0 = (int)tgpig.y * Q;
    if (h >= a.heads || c0 >= (int)a.T) return;
    const int nq = min(Q, (int)a.T - c0);
    const uint kv_head = h / (a.heads / a.kv_heads);
    const ushort tiitg = sgitg * 32u + tiisg;
    const uint q_stride = a.heads * DK;

    float q_row_scale[NQ];
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NQ; jj++) {
        const int j = jj * NSG + (int)sgitg;
        if (j < nq) {
            device const float *qrow = q_all + (ulong)(c0 + j) * (ulong)q_stride + h * DK;
            float rmax = 0.0f;
            for (int d = (int)tiisg; d < DK; d += 32)
                rmax = max(rmax, fabs(qrow[d]));
            rmax = simd_max(rmax);
            float qinv = rmax > 1024.0f ? (16384.0f / rmax) : 1.0f;
            q_row_scale[jj] = a.scale / qinv;
            for (int d = (int)tiisg; d < DK; d += 32)
                sq[j * DK + d] = (half)(qrow[d] * qinv);
        } else {
            q_row_scale[jj] = a.scale;
            for (int d = (int)tiisg; d < DK; d += 32)
                sq[j * DK + d] = half(0.0h);
        }
    }

    float M[NQ], S[NQ];
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NQ; jj++) {
        M[jj] = -1e30f;
        S[jj] = 0.0f;
    }

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DK, C, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor(skv, dextents<int32_t, 2>(DK, C));
    auto co  = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < co.get_capacity(); ++i)
        if (co.is_valid_element(i)) co[i] = 0.0f;

    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int pos_lo = (int)a.pos + c0;
    const int pos_hi = pos_lo + nq - 1;
    const int t_lo   = (a.window > 0 && pos_lo - (int)a.window + 1 > 0) ? (pos_lo - (int)a.window + 1) : 0;
    const int tb_beg = (t_lo / C) * C;

    int iter = 0;
    for (int tb = tb_beg; tb <= pos_hi; tb += C) {
        ++iter;
        mpp_ink2_load_ring_tile(keys, a.capacity, a.row_bytes, kv_head, a.q8, tb, pos_hi, skv, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tk = tensor(skv, dextents<int32_t, 2>(DK, C));
        mm_qk.run(tq, tk, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int kv_t = tb + (int)tiisg;
        #pragma clang loop unroll(full)
        for (int jj = 0; jj < NQ; jj++) {
            const int j = jj * NSG + (int)sgitg;
            const int q_idx = min(j, nq - 1);
            const int q_pos = pos_lo + q_idx;
            const int lag = q_pos - kv_t;
            const bool ok = (kv_t >= 0) && (lag >= 0) && (a.window == 0u || (uint)lag < a.window);
            float s = -INFINITY;
            if (ok) {
                float bias = ((uint)lag < a.extent)
                    ? relative[((ulong)(c0 + q_idx) * (ulong)a.heads + (ulong)h) * (ulong)a.extent + (ulong)lag]
                    : 0.0f;
                s = ss[j * C + (int)tiisg] * q_row_scale[jj] + bias;
            }
            float m = max(M[jj], simd_max(s));
            float ms = 1.0f;
            if (m > M[jj]) {
                ms    = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) sf[0] = iter;
            }
            const half p = (s == -INFINITY) ? half(0.0h) : (half)exp(s - M[jj]);
            sp[j * C + (int)tiisg] = p;
            S[jj] = S[jj] * ms + simd_sum((float)p);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == iter) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i))
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }

        mpp_ink2_load_ring_tile(values, a.capacity, a.row_bytes, kv_head, a.q8, tb, pos_hi, skv, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tv = tensor(skv, dextents<int32_t, 2>(DK, C));
        mm_pv.run(tp, tv, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NQ; jj++) {
        const int j = jj * NSG + (int)sgitg;
        const int q_idx = min(j, nq - 1);
        const float sk = sink[(ulong)(c0 + q_idx) * (ulong)a.heads + (ulong)h];
        const float m  = max(M[jj], sk);
        const float ms = exp(M[jj] - m);
        S[jj] = S[jj] * ms + exp(sk - m);
        if (tiisg == 0) sr[j] = (S[jj] == 0.0f) ? 0.0f : (ms / S[jj]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i))
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
    }

    device float *pdst = out_all + (ulong)c0 * (ulong)q_stride + (ulong)h * DK;
    auto td = tensor(pdst, dextents<int32_t, 2>(DK, nq), array<int, 2>({1, (int)q_stride}));
    co.store(td);
}
