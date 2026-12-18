// NemoChonk-Nano-95B-A7B-Preview ("nemochonk") CUDA device kernels (sm_120).
//
// All entry points use the `nc_` prefix (never `k_`) and plain scalar/pointer
// parameters so nvcc emits portable PTX without used_bytes_mask pragmas or
// internal-linkage symbol hashes. Arithmetic on the canonical MXFP4 x Q8 path,
// clamped-ReLU^2 (portable pm_exp_d tanh), and 8-lane reductions uses explicit
// IEEE-754 round-to-nearest intrinsics (__fmul_rn / __fadd_rn / __dadd_rn /
// __dmul_rn / __ddiv_rn) so moving experts between GDDR7 VRAM (exps_hot) and
// DDR5 system RAM (exps_warm) produces bit-identical output logits.

#include <stdint.h>

typedef struct {
    float   d;
    int32_t sum_q;
    int8_t  qs[32];
} nc_q8_block_dev;

typedef struct {
    int32_t tok_idx;
    int32_t pick_k;
    int32_t slot;
    int32_t pad;
} nc_hot_task_dev;

__device__ __forceinline__ float nc_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float nc_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return __uint_as_float(sign);
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            exp--;
        }
        exp++;
        mant &= ~0x0400u;
        uint32_t fexp = (exp + (127u - 15u)) << 23;
        return __uint_as_float(sign | fexp | (mant << 13));
    }
    if (exp == 31u) {
        if (mant) return __uint_as_float(sign | 0x7FC00000u | (mant << 13));
        return __uint_as_float(sign | 0x7F800000u);
    }
    uint32_t fexp = (exp + (127u - 15u)) << 23;
    return __uint_as_float(sign | fexp | (mant << 13));
}

// 0.5f * 2^(e - 127) = 2^(e - 128), exact across normal and subnormal ranges.
__device__ __forceinline__ float nc_e8m0_half_to_f32(uint8_t e) {
    if (e == 0u)   return __uint_as_float(0x00200000u); // 2^-128
    if (e == 1u)   return __uint_as_float(0x00400000u); // 2^-127
    if (e == 255u) return __uint_as_float(0x7F800000u); // matches quants.c g_e8m0_half[255]
    return __uint_as_float(((uint32_t)(e - 1u)) << 23);
}

// Bit-identical device twin of src/pmath.h pm_ldexp2 + pm_exp_d + p_expf + p_tanhf.
__device__ __forceinline__ double nc_pm_ldexp2_d(double x, int k) {
    while (k > 1000) {
        x = __dmul_rn(x, __longlong_as_double((long long)(1000 + 1023) << 52));
        k -= 1000;
    }
    while (k < -1000) {
        x = __dmul_rn(x, __longlong_as_double((long long)(-1000 + 1023) << 52));
        k += 1000;
    }
    double s = __longlong_as_double((long long)(k + 1023) << 52);
    return __dmul_rn(x, s);
}

__device__ __forceinline__ double nc_pm_exp_d(double x) {
    if (x != x) return x;
    if (x > 709.0) return __longlong_as_double(0x7FF0000000000000LL);
    if (x < -745.0) return 0.0;
    const double ln2_hi  = 6.93147180369123816490e-01;
    const double ln2_lo  = 1.90821492927058770002e-10;
    const double inv_ln2 = 1.44269504088896338700e+00;
    double kd = __dmul_rn(x, inv_ln2);
    int k = (int)(kd >= 0.0 ? __dadd_rn(kd, 0.5) : __dsub_rn(kd, 0.5));
    double dk = (double)k;
    double r = __dsub_rn(__dsub_rn(x, __dmul_rn(dk, ln2_hi)), __dmul_rn(dk, ln2_lo));
    double p = 1.0 / 6227020800.0;
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 479001600.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 39916800.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 3628800.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 362880.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 40320.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 5040.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 720.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 120.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 24.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 6.0);
    p = __dadd_rn(__dmul_rn(p, r), 0.5);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    return nc_pm_ldexp2_d(p, k);
}

__device__ __forceinline__ float nc_p_expf(float x) {
    const double ln2_hi  = 6.93147180369123816490e-01;
    const double ln2_lo  = 1.90821492927058770002e-10;
    const double inv_ln2 = 1.44269504088896338700e+00;
    double xd = (double)x;
    double xc = xd < 89.0 ? xd : 89.0;
    xc = xc > -104.0 ? xc : -104.0;
    double kd = __dmul_rn(xc, inv_ln2);
    int k = (int)__dadd_rn(kd, kd >= 0.0 ? 0.5 : -0.5);
    double dk = (double)k;
    double r = __dsub_rn(__dsub_rn(xc, __dmul_rn(dk, ln2_hi)), __dmul_rn(dk, ln2_lo));
    double p = 1.0 / 6227020800.0;
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 479001600.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 39916800.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 3628800.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 362880.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 40320.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 5040.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 720.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 120.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 24.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 6.0);
    p = __dadd_rn(__dmul_rn(p, r), 0.5);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    double s = __longlong_as_double((long long)(k + 1023) << 52);
    float ef = __double2float_rn(__dmul_rn(p, s));
    uint32_t xb = __float_as_uint(x);
    uint32_t qb = xb | 0x00400000u;
    uint32_t eb = __float_as_uint(ef);
    uint32_t is_nan = 0u - (uint32_t)((xb & 0x7fffffffu) > 0x7f800000u);
    return __uint_as_float((qb & is_nan) | (eb & ~is_nan));
}

__device__ __forceinline__ float nc_p_tanhf(float x) {
    double xd = (double)x;
    if (xd > 20.0) return 1.0f;
    if (xd < -20.0) return -1.0f;
    if (xd < 1e-4 && xd > -1e-4) {
        double x2 = __dmul_rn(xd, xd);
        double t = __dsub_rn(1.0, __dmul_rn(x2, 1.0 / 3.0));
        return __double2float_rn(__dmul_rn(xd, t));
    }
    double e = nc_pm_exp_d(__dmul_rn(2.0, xd));
    return __double2float_rn(__ddiv_rn(__dsub_rn(e, 1.0), __dadd_rn(e, 1.0)));
}

__device__ __forceinline__ float nc_silu_f32(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, nc_p_expf(-x)));
}

__device__ __forceinline__ float nc_sigmoid_f32(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, nc_p_expf(-x)));
}

__device__ __forceinline__ float nc_softplus_f32(float x) {
    if (x > 20.0f) return x;
    double e = nc_pm_exp_d((double)x);
    // log1p(e) via double log
    double y = __dadd_rn(1.0, e);
    long long bits = __double_as_longlong(y);
    int k = (int)((bits >> 52) & 0x7FF) - 1023;
    double m = __longlong_as_double((bits & 0x000FFFFFFFFFFFFFLL) | 0x3FF0000000000000LL);
    if (m > 1.4142135623730951) {
        m = __dmul_rn(m, 0.5);
        k++;
    }
    double f = __ddiv_rn(__dsub_rn(m, 1.0), __dadd_rn(m, 1.0));
    double f2 = __dmul_rn(f, f);
    double p = 2.0 / 15.0;
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 13.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 11.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 9.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 7.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 5.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 3.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0);
    double ln_m = __dmul_rn(f, p);
    const double ln2 = 6.93147180559945309417e-01;
    return __double2float_rn(__dadd_rn(__dmul_rn((double)k, ln2), ln_m));
}

__device__ __forceinline__ float nc_clamped_relu2_val(float x) {
    if (!(x > 0.0f)) return 0.0f;
    float t = nc_p_tanhf(__fmul_rn(x, 0.0625f));
    float c = __fmul_rn(16.0f, t);
    return c > 0.0f ? __fmul_rn(c, c) : 0.0f;
}

// Round-to-nearest ties-away-from-zero matching C99 roundf on finite floats.
__device__ __forceinline__ int8_t nc_round_i8_clamped(float v) {
    float a = fabsf(v);
    int iv = (int)__fadd_rn(a, 0.5f);
    // Exact half-way check: if a + 0.5 rounded to even in float (only for large
    // floats >= 2^23, impossible here since a <= 127.5), iv is exact floor(a + 0.5).
    if (__fsub_rn((float)iv, a) > 0.5f) iv--;
    if (iv > 127) iv = 127;
    return (int8_t)(v < 0.0f ? -iv : iv);
}

__device__ __forceinline__ void nc_quantize_one_q8_block(const float *xp, nc_q8_block_dev *dst) {
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
        float av = fabsf(xp[j]);
        if (av > amax) amax = av;
    }
    float d = __fdiv_rn(amax, 127.0f);
    float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    int32_t sq = 0;
    for (int j = 0; j < 32; j++) {
        int8_t q = nc_round_i8_clamped(__fmul_rn(xp[j], id));
        dst->qs[j] = q;
        sq += (int32_t)q;
    }
    dst->d = d;
    dst->sum_q = sq;
}

// -----------------------------------------------------------------------------
// 1. Token embedding lookup -> 3-stream Wide-Residual initialization
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_embed_init_streams(
    const int32_t *tokens,
    const unsigned char *emb,
    int emb_type,
    float *H_out,
    int D,
    int T)
{
    int t = (int)blockIdx.y;
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T || d >= D) return;
    int32_t tok = tokens[t];
    float val = 0.0f;
    if (emb_type == 8) { // T_Q8_0 (34 bytes per 32 elements)
        size_t row_bytes = (size_t)(D / 32) * 34u;
        const unsigned char *blk = emb + (size_t)tok * row_bytes + (size_t)(d >> 5) * 34u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        int8_t q = (int8_t)blk[2 + (d & 31)];
        val = __fmul_rn(nc_f16_to_f32(dh), (float)q);
    } else if (emb_type == 30) { // T_BF16
        const uint16_t *row = (const uint16_t *)(emb + (size_t)tok * (size_t)D * 2u);
        val = nc_bf16_to_f32(row[d]);
    } else { // T_F32
        const float *row = (const float *)(emb + (size_t)tok * (size_t)D * 4u);
        val = row[d];
    }
    size_t base = (size_t)t * 3u * (size_t)D + (size_t)d;
    H_out[base]                  = val;
    H_out[base + (size_t)D]      = val;
    H_out[base + 2u * (size_t)D] = val;
}

// -----------------------------------------------------------------------------
// 2. Wide-Residual 3-stream read + RMSNorm, plain RMSNorm, and 3-stream write
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_hc_read_rmsnorm(
    const float *H,
    const uint16_t *hc_read_bf16,
    const uint16_t *norm_bf16,
    float *x_out,
    float eps,
    int D,
    int T)
{
    __shared__ double sm_part[256];
    __shared__ float  sm_inv;
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    float r0 = nc_bf16_to_f32(hc_read_bf16[0]);
    float r1 = nc_bf16_to_f32(hc_read_bf16[1]);
    float r2 = nc_bf16_to_f32(hc_read_bf16[2]);
    const float *H0 = H + (size_t)t * 3u * (size_t)D;
    const float *H1 = H0 + D;
    const float *H2 = H1 + D;

    double ss = 0.0;
    for (int d = tid; d < D; d += 256) {
        float u = __fadd_rn(__fadd_rn(__fmul_rn(r0, H0[d]), __fmul_rn(r1, H1[d])),
                            __fmul_rn(r2, H2[d]));
        double ud = (double)u;
        ss = __dadd_rn(ss, __dmul_rn(ud, ud));
    }
    sm_part[tid] = ss;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 256; i++) tot = __dadd_rn(tot, sm_part[i]);
        float mean_sq = __double2float_rn(__ddiv_rn(tot, (double)D));
        sm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_sq, eps)));
    }
    __syncthreads();

    float inv = sm_inv;
    float *xo = x_out + (size_t)t * (size_t)D;
    for (int d = tid; d < D; d += 256) {
        float u = __fadd_rn(__fadd_rn(__fmul_rn(r0, H0[d]), __fmul_rn(r1, H1[d])),
                            __fmul_rn(r2, H2[d]));
        xo[d] = __fmul_rn(__fmul_rn(u, inv), nc_bf16_to_f32(norm_bf16[d]));
    }
}

extern "C" __global__ void nc_rmsnorm_rows(
    const float *x_in,
    const uint16_t *norm_bf16,
    float *x_out,
    float eps,
    int C,
    int T)
{
    __shared__ double sm_part[256];
    __shared__ float  sm_inv;
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    const float *xi = x_in + (size_t)t * (size_t)C;
    double ss = 0.0;
    for (int c = tid; c < C; c += 256) {
        double vd = (double)xi[c];
        ss = __dadd_rn(ss, __dmul_rn(vd, vd));
    }
    sm_part[tid] = ss;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 256; i++) tot = __dadd_rn(tot, sm_part[i]);
        float mean_sq = __double2float_rn(__ddiv_rn(tot, (double)C));
        sm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_sq, eps)));
    }
    __syncthreads();

    float inv = sm_inv;
    float *xo = x_out + (size_t)t * (size_t)C;
    for (int c = tid; c < C; c += 256) {
        xo[c] = __fmul_rn(__fmul_rn(xi[c], inv), nc_bf16_to_f32(norm_bf16[c]));
    }
}

extern "C" __global__ void nc_hc_write(
    float *H,
    const float *delta,
    const float *hc_mix_f32,
    const uint16_t *hc_write_bf16,
    int D,
    int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = T * D;
    if (idx >= total) return;
    int t = idx / D;
    int d = idx - t * D;

    float *H0 = H + (size_t)t * 3u * (size_t)D + (size_t)d;
    float *H1 = H0 + D;
    float *H2 = H1 + D;
    float h0 = *H0, h1 = *H1, h2 = *H2;
    float del = delta[idx];

    float w0 = nc_bf16_to_f32(hc_write_bf16[0]);
    float w1 = nc_bf16_to_f32(hc_write_bf16[1]);
    float w2 = nc_bf16_to_f32(hc_write_bf16[2]);

    float m0 = __fadd_rn(__fadd_rn(__fmul_rn(hc_mix_f32[0], h0), __fmul_rn(hc_mix_f32[1], h1)),
                         __fmul_rn(hc_mix_f32[2], h2));
    float m1 = __fadd_rn(__fadd_rn(__fmul_rn(hc_mix_f32[3], h0), __fmul_rn(hc_mix_f32[4], h1)),
                         __fmul_rn(hc_mix_f32[5], h2));
    float m2 = __fadd_rn(__fadd_rn(__fmul_rn(hc_mix_f32[6], h0), __fmul_rn(hc_mix_f32[7], h1)),
                         __fmul_rn(hc_mix_f32[8], h2));

    *H0 = __fadd_rn(m0, __fmul_rn(w0, del));
    *H1 = __fadd_rn(m1, __fmul_rn(w1, del));
    *H2 = __fadd_rn(m2, __fmul_rn(w2, del));
}

extern "C" __global__ void nc_add_inplace(float *dst, const float *src, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __fadd_rn(dst[i], src[i]);
}

extern "C" __global__ void nc_clamped_relu2(const float *x_in, float *y_out, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) y_out[i] = nc_clamped_relu2_val(x_in[i]);
}

// -----------------------------------------------------------------------------
// 3. Width-invariant 8-lane IEEE-754 Q8_0 and BF16 matrix-vector / tile kernels
//    blockDim.x = 256 -> 32 rows per CTA (8 lanes per row), up to 4 cols/tile.
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_matvec_q8_0(
    const unsigned char *W,
    const float *X,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row_in_cta = (int)(threadIdx.x >> 3);
    int row = (int)blockIdx.x * 32 + row_in_cta;
    int t0 = (int)blockIdx.y * 4;
    if (row >= n_out || t0 >= T) return;

    int nc = T - t0;
    if (nc > 4) nc = 4;
    int n_blocks = n_in >> 5;
    size_t row_bytes = (size_t)n_blocks * 34u;
    const unsigned char *wrow = W + (size_t)row * row_bytes;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *blk = wrow + (size_t)b * 34u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float wd = nc_f16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(blk + 2);
        int x_off = b * 32;

        const float *x0 = X + (size_t)t0 * (size_t)n_in + x_off;
        float s0 = 0.0f;
        for (int j = 0; j < 32; j++) s0 = __fadd_rn(s0, __fmul_rn((float)qs[j], x0[j]));
        acc0 = __fadd_rn(acc0, __fmul_rn(wd, s0));

        if (nc >= 2) {
            const float *x1 = x0 + n_in;
            float s1 = 0.0f;
            for (int j = 0; j < 32; j++) s1 = __fadd_rn(s1, __fmul_rn((float)qs[j], x1[j]));
            acc1 = __fadd_rn(acc1, __fmul_rn(wd, s1));
        }
        if (nc >= 3) {
            const float *x2 = x0 + 2 * n_in;
            float s2 = 0.0f;
            for (int j = 0; j < 32; j++) s2 = __fadd_rn(s2, __fmul_rn((float)qs[j], x2[j]));
            acc2 = __fadd_rn(acc2, __fmul_rn(wd, s2));
        }
        if (nc >= 4) {
            const float *x3 = x0 + 3 * n_in;
            float s3 = 0.0f;
            for (int j = 0; j < 32; j++) s3 = __fadd_rn(s3, __fmul_rn((float)qs[j], x3[j]));
            acc3 = __fadd_rn(acc3, __fmul_rn(wd, s3));
        }
    }

    acc0 = __fadd_rn(acc0, __shfl_down_sync(0xffffffffu, acc0, 4, 8));
    acc0 = __fadd_rn(acc0, __shfl_down_sync(0xffffffffu, acc0, 2, 8));
    acc0 = __fadd_rn(acc0, __shfl_down_sync(0xffffffffu, acc0, 1, 8));
    if (lane8 == 0) Y[(size_t)t0 * (size_t)n_out + (size_t)row] = acc0;

    if (nc >= 2) {
        acc1 = __fadd_rn(acc1, __shfl_down_sync(0xffffffffu, acc1, 4, 8));
        acc1 = __fadd_rn(acc1, __shfl_down_sync(0xffffffffu, acc1, 2, 8));
        acc1 = __fadd_rn(acc1, __shfl_down_sync(0xffffffffu, acc1, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + 1) * (size_t)n_out + (size_t)row] = acc1;
    }
    if (nc >= 3) {
        acc2 = __fadd_rn(acc2, __shfl_down_sync(0xffffffffu, acc2, 4, 8));
        acc2 = __fadd_rn(acc2, __shfl_down_sync(0xffffffffu, acc2, 2, 8));
        acc2 = __fadd_rn(acc2, __shfl_down_sync(0xffffffffu, acc2, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + 2) * (size_t)n_out + (size_t)row] = acc2;
    }
    if (nc >= 4) {
        acc3 = __fadd_rn(acc3, __shfl_down_sync(0xffffffffu, acc3, 4, 8));
        acc3 = __fadd_rn(acc3, __shfl_down_sync(0xffffffffu, acc3, 2, 8));
        acc3 = __fadd_rn(acc3, __shfl_down_sync(0xffffffffu, acc3, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + 3) * (size_t)n_out + (size_t)row] = acc3;
    }
}

extern "C" __global__ void nc_matvec_bf16(
    const uint16_t *W,
    const float *X,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row_in_cta = (int)(threadIdx.x >> 3);
    int row = (int)blockIdx.x * 32 + row_in_cta;
    int t0 = (int)blockIdx.y * 4;
    if (row >= n_out || t0 >= T) return;

    int nc = T - t0;
    if (nc > 4) nc = 4;
    int n_blocks = n_in >> 5;
    const uint16_t *wrow = W + (size_t)row * (size_t)n_in;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        int x_off = b * 32;
        const uint16_t *wb = wrow + x_off;
        float wf[32];
        for (int j = 0; j < 32; j++) wf[j] = nc_bf16_to_f32(wb[j]);

        const float *x0 = X + (size_t)t0 * (size_t)n_in + x_off;
        float s0 = 0.0f;
        for (int j = 0; j < 32; j++) s0 = __fadd_rn(s0, __fmul_rn(wf[j], x0[j]));
        acc0 = __fadd_rn(acc0, s0);

        if (nc >= 2) {
            const float *x1 = x0 + n_in;
            float s1 = 0.0f;
            for (int j = 0; j < 32; j++) s1 = __fadd_rn(s1, __fmul_rn(wf[j], x1[j]));
            acc1 = __fadd_rn(acc1, s1);
        }
        if (nc >= 3) {
            const float *x2 = x0 + 2 * n_in;
            float s2 = 0.0f;
            for (int j = 0; j < 32; j++) s2 = __fadd_rn(s2, __fmul_rn(wf[j], x2[j]));
            acc2 = __fadd_rn(acc2, s2);
        }
        if (nc >= 4) {
            const float *x3 = x0 + 3 * n_in;
            float s3 = 0.0f;
            for (int j = 0; j < 32; j++) s3 = __fadd_rn(s3, __fmul_rn(wf[j], x3[j]));
            acc3 = __fadd_rn(acc3, s3);
        }
    }

    acc0 = __fadd_rn(acc0, __shfl_down_sync(0xffffffffu, acc0, 4, 8));
    acc0 = __fadd_rn(acc0, __shfl_down_sync(0xffffffffu, acc0, 2, 8));
    acc0 = __fadd_rn(acc0, __shfl_down_sync(0xffffffffu, acc0, 1, 8));
    if (lane8 == 0) Y[(size_t)t0 * (size_t)n_out + (size_t)row] = acc0;

    if (nc >= 2) {
        acc1 = __fadd_rn(acc1, __shfl_down_sync(0xffffffffu, acc1, 4, 8));
        acc1 = __fadd_rn(acc1, __shfl_down_sync(0xffffffffu, acc1, 2, 8));
        acc1 = __fadd_rn(acc1, __shfl_down_sync(0xffffffffu, acc1, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + 1) * (size_t)n_out + (size_t)row] = acc1;
    }
    if (nc >= 3) {
        acc2 = __fadd_rn(acc2, __shfl_down_sync(0xffffffffu, acc2, 4, 8));
        acc2 = __fadd_rn(acc2, __shfl_down_sync(0xffffffffu, acc2, 2, 8));
        acc2 = __fadd_rn(acc2, __shfl_down_sync(0xffffffffu, acc2, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + 2) * (size_t)n_out + (size_t)row] = acc2;
    }
    if (nc >= 4) {
        acc3 = __fadd_rn(acc3, __shfl_down_sync(0xffffffffu, acc3, 4, 8));
        acc3 = __fadd_rn(acc3, __shfl_down_sync(0xffffffffu, acc3, 2, 8));
        acc3 = __fadd_rn(acc3, __shfl_down_sync(0xffffffffu, acc3, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + 3) * (size_t)n_out + (size_t)row] = acc3;
    }
}

// -----------------------------------------------------------------------------
// 4. Depth-3 Gated DeltaProduct (GDP): causal K=4 conv1d + register-fused S_h
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_gdp_conv_silu(
    const float *q_raw,
    const float *k_raw,
    const float *v_raw,
    const uint16_t *conv_w_bf16,
    float *conv_state,
    float *conv_out,
    int qdim,
    int kdim,
    int vdim,
    int T,
    int reset_state)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int cdim = qdim + kdim + vdim;
    if (c >= cdim) return;

    const uint16_t *kw = conv_w_bf16 + (size_t)c * 4u;
    float w0 = nc_bf16_to_f32(kw[0]);
    float w1 = nc_bf16_to_f32(kw[1]);
    float w2 = nc_bf16_to_f32(kw[2]);
    float w3 = nc_bf16_to_f32(kw[3]);

    float h0 = reset_state ? 0.0f : conv_state[c];
    float h1 = reset_state ? 0.0f : conv_state[cdim + c];
    float h2 = reset_state ? 0.0f : conv_state[2 * cdim + c];

    for (int t = 0; t < T; t++) {
        float zt;
        if (c < qdim) {
            zt = q_raw[(size_t)t * (size_t)qdim + (size_t)c];
        } else if (c < qdim + kdim) {
            zt = k_raw[(size_t)t * (size_t)kdim + (size_t)(c - qdim)];
        } else {
            zt = v_raw[(size_t)t * (size_t)vdim + (size_t)(c - qdim - kdim)];
        }
        float acc = __fadd_rn(__fadd_rn(__fmul_rn(w0, h0), __fmul_rn(w1, h1)),
                              __fadd_rn(__fmul_rn(w2, h2), __fmul_rn(w3, zt)));
        conv_out[(size_t)t * (size_t)cdim + (size_t)c] = nc_silu_f32(acc);
        h0 = h1;
        h1 = h2;
        h2 = zt;
    }

    conv_state[c]          = h0;
    conv_state[cdim + c]   = h1;
    conv_state[2 * cdim + c] = h2;
}

extern "C" __global__ void nc_gdp_prep_qkv_gates(
    const float *conv_out,
    const float *alpha_raw,
    const float *beta_raw,
    const float *ssm_a,
    const uint16_t *ssm_dt_bf16,
    float *q_out,
    float *k_out,
    float *v_out,
    float *decay_out,
    float *beta_out,
    int H,
    int K_qk,
    int V_dim,
    int T)
{
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int l = (int)threadIdx.x; // 0..31 (1 warp)
    if (h >= H || t >= T) return;

    int qdim = H * K_qk;
    int kdim = 3 * qdim;
    int vdim = 3 * H * V_dim;
    int cdim = qdim + kdim + vdim;
    const float *crow = conv_out + (size_t)t * (size_t)cdim;

    // 1. L2-normalize q[t, h] and divide by sqrt(K_qk)
    const float *qsrc = crow + h * K_qk;
    float *qdst = q_out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)K_qk;
    double qss = 0.0;
    for (int p = l; p < K_qk; p += 32) {
        double v = (double)qsrc[p];
        qss = __dadd_rn(qss, __dmul_rn(v, v));
    }
    for (int off = 16; off > 0; off >>= 1)
        qss = __dadd_rn(qss, __shfl_down_sync(0xffffffffu, qss, off));
    float q_sum_sq = __double2float_rn(__shfl_sync(0xffffffffu, qss, 0));
    float q_scale = __fdiv_rn(1.0f, __fmul_rn(__fsqrt_rn(__fadd_rn(q_sum_sq, 1e-6f)),
                                              __fsqrt_rn((float)K_qk)));
    for (int p = l; p < K_qk; p += 32)
        qdst[p] = __fmul_rn(qsrc[p], q_scale);

    // 2. L2-normalize k[t, u=0..2, h]
    for (int u = 0; u < 3; u++) {
        const float *ksrc = crow + qdim + (u * H + h) * K_qk;
        float *kdst = k_out + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)K_qk;
        double kss = 0.0;
        for (int p = l; p < K_qk; p += 32) {
            double v = (double)ksrc[p];
            kss = __dadd_rn(kss, __dmul_rn(v, v));
        }
        for (int off = 16; off > 0; off >>= 1)
            kss = __dadd_rn(kss, __shfl_down_sync(0xffffffffu, kss, off));
        float k_sum_sq = __double2float_rn(__shfl_sync(0xffffffffu, kss, 0));
        float k_scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(k_sum_sq, 1e-6f)));
        for (int p = l; p < K_qk; p += 32)
            kdst[p] = __fmul_rn(ksrc[p], k_scale);
    }

    // 3. Copy v[t, u=0..2, h]
    for (int u = 0; u < 3; u++) {
        const float *vsrc = crow + qdim + kdim + (u * H + h) * V_dim;
        float *vdst = v_out + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)V_dim;
        for (int p = l; p < V_dim; p += 32)
            vdst[p] = vsrc[p];
    }

    // 4. Forget gate decay & 3 Householder step betas
    if (l == 0) {
        float al = alpha_raw[(size_t)t * (size_t)H + (size_t)h];
        float dt = nc_bf16_to_f32(ssm_dt_bf16[h]);
        float g  = __fmul_rn(ssm_a[h], nc_softplus_f32(__fadd_rn(al, dt)));
        decay_out[(size_t)t * (size_t)H + (size_t)h] = nc_p_expf(g);
        for (int u = 0; u < 3; u++) {
            float bl = beta_raw[(size_t)t * 3u * (size_t)H + (size_t)(u * H + h)];
            beta_out[((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h] = nc_sigmoid_f32(bl);
        }
    }
}

// Register-fused sm_120 GDP recurrence: holds S_h [V_dim <= 64, K_qk <= 128]
// entirely in warp registers (32 FP32 regs/thread for 64x128) across all 3
// sequential rank-1 Householder/delta updates and across all T steps, fusing
// SiLU output gating + per-head RMSNorm before writing S_h back to GDDR7 once.
extern "C" __global__ void nc_gdp_recur_fused(
    const float *q,
    const float *k,
    const float *v,
    const float *decay,
    const float *beta,
    const float *gate_raw,
    const uint16_t *ssm_norm_bf16,
    float *S_state,
    float *gdp_out,
    float rms_eps,
    int H,
    int K_qk,
    int V_dim,
    int T,
    int reset_state)
{
    __shared__ float sm_oz[64];
    __shared__ float sm_inv;

    int h = (int)blockIdx.x;
    int l = (int)threadIdx.x; // 0..31
    int w = (int)threadIdx.y; // 0..7
    if (h >= H) return;

    int ck = K_qk >> 5; // 1..4 columns of 32 per lane
    float *Sh = S_state + (size_t)h * (size_t)V_dim * (size_t)K_qk;

    float s[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int uv = w * 8 + r;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int col = c * 32 + l;
            if (!reset_state && uv < V_dim && c < ck) {
                s[r][c] = Sh[uv * K_qk + col];
            } else {
                s[r][c] = 0.0f;
            }
        }
    }

    for (int t = 0; t < T; t++) {
        float dec = decay[(size_t)t * (size_t)H + (size_t)h];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                s[r][c] = __fmul_rn(s[r][c], dec);
            }
        }

        // Three sequential generalized Householder / delta rank-1 updates in registers
        for (int u = 0; u < 3; u++) {
            const float *ku = k + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)K_qk;
            const float *vu = v + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)V_dim;
            float bet = beta[((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h];

            float kj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                if (c < ck) kj[c] = ku[c * 32 + l];
            }

            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int uv = w * 8 + r;
                if (uv < V_dim) {
                    float p = __fmul_rn(s[r][0], kj[0]);
                    if (ck > 1) p = __fadd_rn(p, __fmul_rn(s[r][1], kj[1]));
                    if (ck > 2) p = __fadd_rn(p, __fmul_rn(s[r][2], kj[2]));
                    if (ck > 3) p = __fadd_rn(p, __fmul_rn(s[r][3], kj[3]));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 16));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 8));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 4));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 2));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 1));
                    p = __shfl_sync(0xffffffffu, p, 0);

                    float err = __fmul_rn(__fsub_rn(vu[uv], p), bet);
                    s[r][0] = __fadd_rn(s[r][0], __fmul_rn(err, kj[0]));
                    if (ck > 1) s[r][1] = __fadd_rn(s[r][1], __fmul_rn(err, kj[1]));
                    if (ck > 2) s[r][2] = __fadd_rn(s[r][2], __fmul_rn(err, kj[2]));
                    if (ck > 3) s[r][3] = __fadd_rn(s[r][3], __fmul_rn(err, kj[3]));
                }
            }
        }

        // State readout o_h = S_h @ q_h, SiLU gate, and per-head RMSNorm
        const float *qh = q + ((size_t)t * (size_t)H + (size_t)h) * (size_t)K_qk;
        const float *gh = gate_raw + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;
        float qj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c < ck) qj[c] = qh[c * 32 + l];
        }

        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int uv = w * 8 + r;
            if (uv < V_dim) {
                float op = __fmul_rn(s[r][0], qj[0]);
                if (ck > 1) op = __fadd_rn(op, __fmul_rn(s[r][1], qj[1]));
                if (ck > 2) op = __fadd_rn(op, __fmul_rn(s[r][2], qj[2]));
                if (ck > 3) op = __fadd_rn(op, __fmul_rn(s[r][3], qj[3]));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 16));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 8));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 4));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 2));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 1));
                if (l == 0) {
                    sm_oz[uv] = __fmul_rn(op, nc_silu_f32(gh[uv]));
                }
            }
        }
        __syncthreads();

        if (w == 0 && l == 0) {
            double ss = 0.0;
            for (int uv = 0; uv < V_dim; uv++) {
                double vd = (double)sm_oz[uv];
                ss = __dadd_rn(ss, __dmul_rn(vd, vd));
            }
            float mean_sq = __double2float_rn(__ddiv_rn(ss, (double)V_dim));
            sm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_sq, rms_eps)));
        }
        __syncthreads();

        if (w == 0) {
            float inv = sm_inv;
            float *odst = gdp_out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;
            const uint16_t *nw = ssm_norm_bf16 + h * V_dim;
            for (int uv = l; uv < V_dim; uv += 32) {
                odst[uv] = __fmul_rn(__fmul_rn(sm_oz[uv], inv), nc_bf16_to_f32(nw[uv]));
            }
        }
        __syncthreads();
    }

    // Write S_t^{(3)} back to GDDR7 once
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int uv = w * 8 + r;
        if (uv < V_dim) {
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                if (c < ck) Sh[uv * K_qk + c * 32 + l] = s[r][c];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Dense Causal NoPE Multi-Query Attention (8 KV-bearing trunk layers)
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_mqa_store_kv(
    const float *k_in,
    const float *v_in,
    float *k_cache,
    float *v_cache,
    int head_dim,
    int pos,
    int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = T * head_dim;
    if (idx >= total) return;
    size_t dst_off = (size_t)pos * (size_t)head_dim + (size_t)idx;
    k_cache[dst_off] = k_in[idx];
    v_cache[dst_off] = v_in[idx];
}

extern "C" __global__ void nc_mqa_dense_causal(
    const float *q_in,
    const float *k_cache,
    const float *v_cache,
    float *attn_out,
    int n_head,
    int head_dim,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len = pos + t + 1;
    float scale = __fdiv_rn(1.0f, __fsqrt_rn((float)head_dim));
    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;

    // Phase 1: 8 warps compute Q.K^T * scale for tau = 0..seq_len-1
    float local_max = -1e38f;
    for (int tau = warp; tau < seq_len; tau += 8) {
        const float *kt = k_cache + (size_t)tau * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot = __fadd_rn(dot, __fmul_rn(qh[d], kt[d]));
        }
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 16));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 8));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 4));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 2));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 1));
        if (lane == 0) {
            float sc = __fmul_rn(dot, scale);
            sm_scores[tau] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (tid == 0) {
        float gm = sm_wmax[0];
        for (int w = 1; w < 8; w++) if (sm_wmax[w] > gm) gm = sm_wmax[w];
        sm_gmax = gm;
    }
    __syncthreads();

    // Phase 2: exp(score - max) and exact sequential softmax denominator
    float gm = sm_gmax;
    for (int tau = tid; tau < seq_len; tau += 256) {
        sm_scores[tau] = nc_p_expf(__fsub_rn(sm_scores[tau], gm));
    }
    __syncthreads();

    if (tid == 0) {
        double zsum = 0.0;
        for (int tau = 0; tau < seq_len; tau++) zsum = __dadd_rn(zsum, (double)sm_scores[tau]);
        sm_inv_sum = __fdiv_rn(1.0f, __double2float_rn(zsum));
    }
    __syncthreads();

    // Phase 3: Coalesced value accumulation (1 thread per head_dim element)
    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        float acc = 0.0f;
        for (int tau = 0; tau < seq_len; tau++) {
            acc = __fadd_rn(acc, __fmul_rn(sm_scores[tau], v_cache[(size_t)tau * (size_t)head_dim + (size_t)d]));
        }
        odst[d] = __fmul_rn(acc, inv_z);
    }
}

// -----------------------------------------------------------------------------
// 6. Shortcut-MoE Router + Canonical Block-32 Q8 Activation + Native MXFP4
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_moe_route_and_quant(
    const float *gate_logits,
    const float *exp_probs_b,
    const uint16_t *perm_layer,
    const float *z_in,
    uint16_t *slots_out,
    float *weights_out,
    nc_q8_block_dev *zq_out,
    float routed_scale,
    int E,
    int K_used,
    int moe_latent,
    int T)
{
    __shared__ float sm_score[512];
    __shared__ float sm_sel[512];
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x; // 0..255
    if (t >= T) return;

    const float *gl = gate_logits + (size_t)t * (size_t)E;
    for (int e = tid; e < E; e += 256) {
        float sc = nc_sigmoid_f32(gl[e]);
        sm_score[e] = sc;
        sm_sel[e] = __fadd_rn(sc, exp_probs_b ? exp_probs_b[e] : 0.0f);
    }
    __syncthreads();

    // Thread 0 performs stable descending top-K selection (exact tie-break by smaller e)
    __shared__ int   sm_win[32];
    __shared__ float sm_rw[32];
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_used; k++) {
            int best_e = -1;
            float best_v = -1e38f;
            for (int e = 0; e < E; e++) {
                float v = sm_sel[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            sm_win[k] = best_e;
            sm_sel[best_e] = -1e38f; // mark picked
            float uw = sm_score[best_e];
            sm_rw[k] = uw;
            wsum = __fadd_rn(wsum, uw);
        }
        float inv_w = wsum > 0.0f ? __fdiv_rn(routed_scale, wsum) : 0.0f;
        for (int k = 0; k < K_used; k++) {
            slots_out[(size_t)t * (size_t)K_used + (size_t)k] = perm_layer[sm_win[k]];
            weights_out[(size_t)t * (size_t)K_used + (size_t)k] = __fmul_rn(sm_rw[k], inv_w);
        }
    }

    // Parallel canonical block-32 Q8 activation quantization of z_in[t]
    int n_blocks = moe_latent >> 5;
    const float *zt = z_in + (size_t)t * (size_t)moe_latent;
    nc_q8_block_dev *zqt = zq_out + (size_t)t * (size_t)n_blocks;
    for (int b = tid; b < n_blocks; b += 256) {
        nc_quantize_one_q8_block(zt + b * 32, &zqt[b]);
    }
}

extern "C" __global__ void nc_quantize_q8_rows(
    const float *x_in,
    nc_q8_block_dev *xq_out,
    int n_cols,
    int n_rows)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n_blocks_row = n_cols >> 5;
    int total_blocks = n_rows * n_blocks_row;
    if (idx >= total_blocks) return;
    nc_quantize_one_q8_block(x_in + (size_t)idx * 32u, &xq_out[idx]);
}

// Unsigned-biased E2M1 doubled lookup in pure register immediates:
// c = 0..7  -> {12, 13, 14, 15, 16, 18, 20, 24}
// c = 8..15 -> {12, 11, 10,  9,  8,  6,  4,  0}
__device__ __forceinline__ uint32_t nc_e2m1_u8_reg(uint32_t c) {
    const uint64_t lut_lo = 0x181412100F0E0D0CULL;
    const uint64_t lut_hi = 0x00040608090A0B0CULL;
    uint64_t w = (c & 8u) ? lut_hi : lut_lo;
    return (uint32_t)((w >> ((c & 7u) * 8u)) & 0xFFu);
}

__device__ __forceinline__ int32_t nc_mxfp4_block_dot_i32(
    const unsigned char *qs16,
    const nc_q8_block_dev *xb)
{
    const int32_t *x32 = (const int32_t *)(xb->qs); // 4-byte aligned (offset 8 in 40-byte struct)
    int32_t acc = 0;
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        uint32_t b0 = qs16[4 * g + 0];
        uint32_t b1 = qs16[4 * g + 1];
        uint32_t b2 = qs16[4 * g + 2];
        uint32_t b3 = qs16[4 * g + 3];
        int32_t u_lo = (int32_t)(nc_e2m1_u8_reg(b0 & 0xFu) |
                                (nc_e2m1_u8_reg(b1 & 0xFu) << 8) |
                                (nc_e2m1_u8_reg(b2 & 0xFu) << 16) |
                                (nc_e2m1_u8_reg(b3 & 0xFu) << 24));
        int32_t u_hi = (int32_t)(nc_e2m1_u8_reg(b0 >> 4) |
                                (nc_e2m1_u8_reg(b1 >> 4) << 8) |
                                (nc_e2m1_u8_reg(b2 >> 4) << 16) |
                                (nc_e2m1_u8_reg(b3 >> 4) << 24));
        acc = __dp4a(u_lo, x32[g],     acc);
        acc = __dp4a(u_hi, x32[g + 4], acc);
    }
    return acc - 12 * xb->sum_q;
}

// Hot expert stage 1: W1_hot[slot] * zq[tok] -> clamped_relu2 -> hot_h[task]
// Exact 8-lane IEEE-754 tree reduction matching CPU AVX2 / AVX-512 bit-for-bit.
extern "C" __global__ void nc_mxfp4_hot_w1_act(
    const unsigned char *w1_hot,
    const nc_q8_block_dev *zq,
    const nc_hot_task_dev *tasks,
    float *hot_h_out,
    int moe_latent,
    int n_ff_exp,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= n_ff_exp || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = moe_latent >> 5;
    size_t row_bytes = (size_t)n_blocks * 17u;
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes;
    const unsigned char *wrow = w1_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = zq + (size_t)tk.tok_idx * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *wb = wrow + (size_t)b * 17u;
        int32_t ib = nc_mxfp4_block_dot_i32(wb + 1, &xb_row[b]);
        float sc = __fmul_rn(nc_e8m0_half_to_f32(wb[0]), xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib, sc));
    }

    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) {
        hot_h_out[(size_t)task_id * (size_t)n_ff_exp + (size_t)row] = nc_clamped_relu2_val(acc);
    }
}

// Hot expert stage 2: W2_hot[slot] * hot_hq[task] -> exp_out[tok, pick_k]
extern "C" __global__ void nc_mxfp4_hot_w2(
    const unsigned char *w2_hot,
    const nc_q8_block_dev *hot_hq,
    const nc_hot_task_dev *tasks,
    float *exp_out,
    int n_ff_exp,
    int moe_latent,
    int K_used,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= moe_latent || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = n_ff_exp >> 5;
    size_t row_bytes = (size_t)n_blocks * 17u;
    size_t slice_bytes = (size_t)moe_latent * row_bytes;
    const unsigned char *wrow = w2_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = hot_hq + (size_t)task_id * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *wb = wrow + (size_t)b * 17u;
        int32_t ib = nc_mxfp4_block_dot_i32(wb + 1, &xb_row[b]);
        float sc = __fmul_rn(nc_e8m0_half_to_f32(wb[0]), xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib, sc));
    }

    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) {
        size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)row;
        exp_out[dst_idx] = acc;
    }
}

// Deterministic top-K combination in k = 0..K_used-1 winner order
extern "C" __global__ void nc_moe_combine_topk(
    const float *exp_out,
    const float *weights,
    float *routed_lat_out,
    int K_used,
    int moe_latent,
    int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = T * moe_latent;
    if (idx >= total) return;
    int t = idx / moe_latent;
    int d = idx - t * moe_latent;

    const float *wt = weights + (size_t)t * (size_t)K_used;
    const float *et = exp_out + (size_t)t * (size_t)K_used * (size_t)moe_latent + (size_t)d;
    float acc = 0.0f;
    for (int k = 0; k < K_used; k++) {
        acc = __fadd_rn(acc, __fmul_rn(wt[k], et[(size_t)k * (size_t)moe_latent]));
    }
    routed_lat_out[idx] = acc;
}
