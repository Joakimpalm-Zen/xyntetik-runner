// moonshotai/Kimi-K3.1-Pro ("kimi") + Inferact/Kimi-K3.1-Pro-DSpark CUDA device
// kernels (sm_120).
//
// All entry points use the `km_` prefix (never `k_`, so check-ptx-roster.py
// keeps src/kernels_ptx.h separate) and plain scalar/pointer arguments.
// Uses exact portable transcendentals (`km_p_expf`, `km_p_tanhf`) matching
// `src/pmath.c` so CPU and sm_120 CUDA agree across KDA, Gated DSA, AttnRes,
// SiTU(4.0, 25.0), LatentMoE, and DSpark.

#include "kimi_e8_lut.cuh"

static __device__ __constant__ uint32_t c_km_iq3xxs_grid[256] = {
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

static __device__ __constant__ float c_km_mxfp4_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float km_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ uint16_t km_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float km_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t km_f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float km_e8m0_to_f32(uint8_t e) {
    if (e == 0u)   return __uint_as_float(0x00400000u); // 2^-127
    if (e == 255u) return __uint_as_float(0x7F800000u);
    return __uint_as_float(((uint32_t)e) << 23);
}

__device__ __forceinline__ uint16_t km_u16_le(const unsigned char *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t km_u32_le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// Bit-exact device twin of src/pmath.c
__device__ __forceinline__ double km_pm_ldexp2_d(double x, int k) {
    while (k > 1000)  { x = __dmul_rn(x, __longlong_as_double((long long)(1000 + 1023) << 52));  k -= 1000; }
    while (k < -1000) { x = __dmul_rn(x, __longlong_as_double((long long)(-1000 + 1023) << 52)); k += 1000; }
    return __dmul_rn(x, __longlong_as_double((long long)(k + 1023) << 52));
}

__device__ __forceinline__ double km_pm_exp_d(double x) {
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
    return km_pm_ldexp2_d(p, k);
}

__device__ __forceinline__ float km_p_expf(float x) {
    if (x != x) return x;
    double xd = (double)x;
    if (xd > 89.0) xd = 89.0;
    if (xd < -104.0) xd = -104.0;
    return __double2float_rn(km_pm_exp_d(xd));
}

__device__ __forceinline__ float km_p_tanhf(float x) {
    double xd = (double)x;
    if (xd > 20.0) return 1.0f;
    if (xd < -20.0) return -1.0f;
    if (xd < 1e-4 && xd > -1e-4) {
        double x2 = __dmul_rn(xd, xd);
        return __double2float_rn(__dmul_rn(xd, __dsub_rn(1.0, __dmul_rn(x2, 1.0 / 3.0))));
    }
    double e = km_pm_exp_d(__dmul_rn(2.0, xd));
    return __double2float_rn(__ddiv_rn(__dsub_rn(e, 1.0), __dadd_rn(e, 1.0)));
}

__device__ __forceinline__ float km_sigmoid_f32(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, km_p_expf(-x)));
}

__device__ __forceinline__ float km_silu_f32(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, km_p_expf(-x)));
}

__device__ __forceinline__ float km_softplus_f32(float x) {
    if (x > 20.0f) return x;
    return log1pf(km_p_expf(x));
}

// -----------------------------------------------------------------------------
// 1. RMSNorm & LayerNorm
// -----------------------------------------------------------------------------
extern "C" __global__ void km_rmsnorm_rows(
    const float *x,
    const float *w,
    float *out,
    float eps,
    int D,
    int T)
{
    __shared__ double sm[256];
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;
    const float *xr = x + (size_t)t * (size_t)D;
    float *yr = out + (size_t)t * (size_t)D;
    double ss = 0.0;
    for (int d = tid; d < D; d += 256) {
        double v = (double)xr[d];
        ss += v * v;
    }
    sm[tid] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf((float)(sm[0] / (double)D) + eps);
    for (int d = tid; d < D; d += 256)
        yr[d] = xr[d] * inv * w[d];
}

extern "C" __global__ void km_layernorm_rows(
    const float *x,
    const float *w,
    const float *b,
    float *out,
    float eps,
    int D,
    int T)
{
    __shared__ double sm_sum[128];
    __shared__ double sm_sq[128];
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;
    const float *xr = x + (size_t)t * (size_t)D;
    float *yr = out + (size_t)t * (size_t)D;
    double s1 = 0.0, s2 = 0.0;
    for (int d = tid; d < D; d += 128) {
        double v = (double)xr[d];
        s1 += v;
        s2 += v * v;
    }
    sm_sum[tid] = s1;
    sm_sq[tid]  = s2;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            sm_sum[tid] += sm_sum[tid + s];
            sm_sq[tid]  += sm_sq[tid + s];
        }
        __syncthreads();
    }
    double mean = sm_sum[0] / (double)D;
    double var  = sm_sq[0] / (double)D - mean * mean;
    if (var < 0.0) var = 0.0;
    float inv = rsqrtf((float)var + eps);
    float mf  = (float)mean;
    for (int d = tid; d < D; d += 128)
        yr[d] = (xr[d] - mf) * inv * w[d] + b[d];
}

// -----------------------------------------------------------------------------
// 2. Attention Residuals (AttnRes) softmax mixing across completed 12L blocks
// -----------------------------------------------------------------------------
extern "C" __global__ void km_attn_res_mix(
    const float *prefix,     // [T, D]
    const float *blocks,     // [T, max_blocks, D]
    int n_blocks,
    int max_blocks,
    const float *norm_w,     // [D] F32
    const void  *proj_w,     // [D] BF16 or F32
    int proj_is_bf16,
    float *out,              // [T, D]
    float eps,
    int D,
    int T)
{
    __shared__ double sm_ss[256];
    __shared__ double sm_dot[256];
    __shared__ float  sm_probs[20];
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    const float *pr = prefix + (size_t)t * (size_t)D;
    float *yr = out + (size_t)t * (size_t)D;

    if (n_blocks <= 0) {
        for (int d = tid; d < D; d += 256) yr[d] = pr[d];
        return;
    }

    int n_src = n_blocks + 1;
    float scores[20];
    for (int src = 0; src < n_src; src++) {
        const float *vr = (src < n_blocks)
                        ? (blocks + ((size_t)t * (size_t)max_blocks + (size_t)src) * (size_t)D)
                        : pr;
        double ss = 0.0, dt = 0.0;
        for (int d = tid; d < D; d += 256) {
            float v = vr[d];
            float pw = proj_is_bf16 ? km_bf16_to_f32(((const uint16_t *)proj_w)[d])
                                    : ((const float *)proj_w)[d];
            ss += (double)v * (double)v;
            dt += (double)v * (double)(norm_w[d] * pw);
        }
        sm_ss[tid]  = ss;
        sm_dot[tid] = dt;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                sm_ss[tid]  += sm_ss[tid + s];
                sm_dot[tid] += sm_dot[tid + s];
            }
            __syncthreads();
        }
        float inv = rsqrtf((float)(sm_ss[0] / (double)D) + eps);
        scores[src] = (float)sm_dot[0] * inv;
    }

    if (tid == 0) {
        float mx = scores[0];
        for (int s = 1; s < n_src; s++) if (scores[s] > mx) mx = scores[s];
        float denom = 0.0f;
        for (int s = 0; s < n_src; s++) {
            float e = km_p_expf(scores[s] - mx);
            sm_probs[s] = e;
            denom += e;
        }
        float inv_d = 1.0f / denom;
        for (int s = 0; s < n_src; s++) sm_probs[s] *= inv_d;
    }
    __syncthreads();

    for (int d = tid; d < D; d += 256) {
        float acc = 0.0f;
        for (int src = 0; src < n_blocks; src++) {
            const float *vr = blocks + ((size_t)t * (size_t)max_blocks + (size_t)src) * (size_t)D;
            acc += sm_probs[src] * vr[d];
        }
        acc += sm_probs[n_blocks] * pr[d];
        yr[d] = acc;
    }
}

// -----------------------------------------------------------------------------
// 3. SiTU(4.0, 25.0), SiLU, and Vector Add/Scale Kernels
// -----------------------------------------------------------------------------
extern "C" __global__ void km_situ_mul(
    const float *gate,
    const float *up,
    float *out,
    float beta,
    float linear_beta,
    int N)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N) return;
    float g = gate[idx];
    float u = up[idx];
    float ga = beta * km_p_tanhf(g / beta) * km_sigmoid_f32(g);
    float ua = linear_beta > 0.0f ? (linear_beta * km_p_tanhf(u / linear_beta)) : u;
    out[idx] = ga * ua;
}

extern "C" __global__ void km_silu_mul(
    const float *gate,
    const float *up,
    float *out,
    int N)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N) return;
    out[idx] = km_silu_f32(gate[idx]) * up[idx];
}

extern "C" __global__ void km_vec_add_scale(
    float *dst,
    const float *src,
    float scale,
    int N)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N) return;
    dst[idx] += scale * src[idx];
}

// -----------------------------------------------------------------------------
// 4. KDA ShortConv(K=4) + SiLU, Exact Recurrent Step, and FusedRMSNormGated
// -----------------------------------------------------------------------------
extern "C" __global__ void km_kda_conv_silu(
    const float *x_in,      // [T, D]
    float *conv_state,      // [K-1, D] rolling history (oldest at 0, newest at K-2)
    const float *conv_w,    // [D, K] (w[0] multiplies oldest x_{t-(K-1)}, w[K-1] multiplies x_t)
    float *out,             // [T, D]
    int K,
    int D,
    int T)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    const float *wd = conv_w + (size_t)d * (size_t)K;
    int hlen = (K > 1) ? (K - 1) : 0;
    if (hlen > 7) hlen = 7;
    float h[7];
    for (int hk = 0; hk < hlen; hk++)
        h[hk] = conv_state[(size_t)hk * (size_t)D + (size_t)d];

    for (int t = 0; t < T; t++) {
        float xt = x_in[(size_t)t * (size_t)D + (size_t)d];
        float acc = wd[K - 1] * xt;
        for (int hk = 0; hk < hlen; hk++)
            acc += wd[hk] * h[hk];
        for (int hk = 0; hk + 1 < hlen; hk++)
            h[hk] = h[hk + 1];
        if (hlen > 0) h[hlen - 1] = xt;
        out[(size_t)t * (size_t)D + (size_t)d] = km_silu_f32(acc);
    }
    for (int hk = 0; hk < hlen; hk++)
        conv_state[(size_t)hk * (size_t)D + (size_t)d] = h[hk];
}

extern "C" __global__ void km_kda_recur_step(
    const float *q_in,       // [T, H, D]
    const float *k_in,       // [T, H, D]
    const float *v_in,       // [T, H, D]
    const float *raw_g_in,   // [T, H, D] (f_b(f_a(x)))
    const float *raw_b_in,   // [T, H]    (b_proj(x))
    const float *dt_bias,    // [H, D]
    const float *a_log,      // [H]
    float *state,            // [H, D_v, D_k] (D_v == D_k == 128)
    float *out,              // [T, H, D]
    float lower_bound,       // -5.0f on Kimi-K3.1-Pro
    int use_lower_bound,
    int H,
    int D,
    int T)
{
    // Grid: (H), Block: (128) -> thread i owns state row S[h, i, 0..D-1]
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float seg[128];
    __shared__ float ssum[128];

    int h = (int)blockIdx.x;
    int i = (int)threadIdx.x;
    if (h >= H || i >= D) return;

    float A = km_p_expf(a_log[h]);
    float inv_sqrt_d = __fdiv_rn(1.0f, __fsqrt_rn((float)D));
    float *srow = state + ((size_t)h * (size_t)D + (size_t)i) * (size_t)D;

    // Cache S[h, i, 0..127] in registers across the T tokens of the step/verify batch!
    float sr[128];
    for (int j = 0; j < D; j++) sr[j] = srow[j];

    for (int t = 0; t < T; t++) {
        size_t base = ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
        float qi = q_in[base + i];
        float ki = k_in[base + i];
        float vi = v_in[base + i];
        float gi = raw_g_in[base + i] + dt_bias[(size_t)h * (size_t)D + (size_t)i];

        // L2-normalize q (with 1/sqrt(D)) and k (eps = 1e-6)
        ssum[i] = qi * qi;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (i < s && (i + s) < D) ssum[i] += ssum[i + s];
            __syncthreads();
        }
        sq[i] = qi * __fdiv_rn(1.0f, __fsqrt_rn(ssum[0] + 1e-6f)) * inv_sqrt_d;
        __syncthreads();

        ssum[i] = ki * ki;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (i < s && (i + s) < D) ssum[i] += ssum[i + s];
            __syncthreads();
        }
        sk[i] = ki * __fdiv_rn(1.0f, __fsqrt_rn(ssum[0] + 1e-6f));

        float gate = use_lower_bound
                   ? (lower_bound * km_sigmoid_f32(A * gi))
                   : (-A * km_softplus_f32(gi));
        seg[i] = km_p_expf(gate);
        __syncthreads();

        float beta = km_sigmoid_f32(raw_b_in[(size_t)t * (size_t)H + (size_t)h]);
        float dot_k = 0.0f;
        for (int j = 0; j < D; j++) {
            float sj = sr[j] * seg[j];
            sr[j] = sj;
            dot_k += sj * sk[j];
        }
        float corr = beta * (vi - dot_k);
        float dot_q = 0.0f;
        for (int j = 0; j < D; j++) {
            float sj = sr[j] + corr * sk[j];
            sr[j] = sj;
            dot_q += sj * sq[j];
        }
        out[base + i] = dot_q;
        __syncthreads();
    }

    for (int j = 0; j < D; j++) srow[j] = sr[j];
}

extern "C" __global__ void km_kda_rmsnorm_gated(
    const float *o_in,      // [T, H, D]
    const float *g_in,      // [T, H, D]
    const float *norm_w,    // [D]
    float *out,             // [T, H, D]
    float eps,
    int H,
    int D,
    int T)
{
    // Grid: (H, T), Block: (128)
    __shared__ double sm[128];
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    if (h >= H || t >= T || d >= D) return;
    size_t base = ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
    float ov = o_in[base + d];
    sm[d] = (double)ov * (double)ov;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (d < s && (d + s) < D) sm[d] += sm[d + s];
        __syncthreads();
    }
    float inv = __fdiv_rn(1.0f, __fsqrt_rn((float)(sm[0] / (double)D) + eps));
    out[base + d] = ov * inv * norm_w[d] * km_sigmoid_f32(g_in[base + d]);
}

// -----------------------------------------------------------------------------
// 5. Gated DSA Indexer + Absorbed NoPE MLA Sparse Attention
// -----------------------------------------------------------------------------
extern "C" __global__ void km_dsa_cache_store(
    const float *kv_c_normed,   // [T, kv_lora_rank]
    const float *k_pe_in,       // [T, qk_rope_dim]
    const float *idx_k_normed,  // [T, idx_dim] (nullable when idx_heads == 0)
    uint16_t *mla_kv_cache_f16, // [n_ctx, kv_lora_rank + qk_rope_dim]
    uint16_t *idx_k_cache_f16,  // [n_ctx, idx_dim]
    int pos_base,
    int kv_lora_rank,
    int qk_rope_dim,
    int idx_dim,
    int T)
{
    int t = (int)blockIdx.y;
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T) return;
    int pos = pos_base + t;
    int kv_tot = kv_lora_rank + qk_rope_dim;
    if (d < kv_lora_rank) {
        mla_kv_cache_f16[(size_t)pos * (size_t)kv_tot + (size_t)d] =
            km_f32_to_f16(kv_c_normed[(size_t)t * (size_t)kv_lora_rank + (size_t)d]);
    } else if (d < kv_tot) {
        int pe = d - kv_lora_rank;
        mla_kv_cache_f16[(size_t)pos * (size_t)kv_tot + (size_t)d] =
            km_f32_to_f16(k_pe_in[(size_t)t * (size_t)qk_rope_dim + (size_t)pe]);
    }
    if (idx_k_normed && idx_k_cache_f16 && d < idx_dim) {
        idx_k_cache_f16[(size_t)pos * (size_t)idx_dim + (size_t)d] =
            km_f32_to_f16(idx_k_normed[(size_t)t * (size_t)idx_dim + (size_t)d]);
    }
}

extern "C" __global__ void km_dsa_idx_score(
    const float *idx_q,         // [T, IH, ID]
    const float *idx_w,         // [T, IH]
    const uint16_t *idx_k_f16,  // [n_ctx, ID]
    float *scores_out,          // [T, max_seq]
    int pos_base,
    int max_seq,
    int IH,
    int ID,
    int T)
{
    int s = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)blockIdx.y;
    if (t >= T || s >= max_seq) return;
    int causal_lim = pos_base + t;
    if (s > causal_lim) {
        scores_out[(size_t)t * (size_t)max_seq + (size_t)s] = -1e30f;
        return;
    }
    const uint16_t *ks = idx_k_f16 + (size_t)s * (size_t)ID;
    float scale = __fdiv_rn(1.0f, __fsqrt_rn((float)IH)) * __fdiv_rn(1.0f, __fsqrt_rn((float)ID));
    float tot = 0.0f;
    for (int h = 0; h < IH; h++) {
        const float *qh = idx_q + ((size_t)t * (size_t)IH + (size_t)h) * (size_t)ID;
        float dot = 0.0f;
        for (int d = 0; d < ID; d++)
            dot += qh[d] * km_f16_to_f32(ks[d]);
        if (dot > 0.0f)
            tot += idx_w[(size_t)t * (size_t)IH + (size_t)h] * dot;
    }
    scores_out[(size_t)t * (size_t)max_seq + (size_t)s] = tot * scale;
}

extern "C" __global__ void km_dsa_mla_absorbed_ctx(
    const float *q_lat,         // [T, H, kv_lora_rank] (q_nope @ W_Kb)
    const float *q_pe,          // [T, H, qk_rope_dim]
    const uint16_t *mla_kv_f16, // [n_ctx, kv_lora_rank + qk_rope_dim]
    const int32_t *sel_idx,     // [T, topk_cap] (NULL when dense causal 0..pos_base+t)
    const int32_t *sel_cnt,     // [T]
    float *ctx_lat_out,         // [T, H, kv_lora_rank]
    float sm_scale,             // 1 / sqrt(qk_nope_dim + qk_rope_dim)
    int pos_base,
    int H,
    int kv_lora_rank,
    int qk_rope_dim,
    int topk_cap,
    int T)
{
    // Grid: (H, T), Block: (128)
    __shared__ float sm_red[128];

    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= H || t >= T) return;

    const float *ql = q_lat + ((size_t)t * (size_t)H + (size_t)h) * (size_t)kv_lora_rank;
    const float *qp = q_pe  + ((size_t)t * (size_t)H + (size_t)h) * (size_t)qk_rope_dim;
    float *cl = ctx_lat_out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)kv_lora_rank;
    int kv_tot = kv_lora_rank + qk_rope_dim;
    int n_keys = sel_idx ? sel_cnt[t] : (pos_base + t + 1);

    // Online streaming softmax in registers over kv_lora_rank (<= 512 -> 4 floats/thread)
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cur_max = -1e30f;
    float cur_sum = 0.0f;

    for (int ki = 0; ki < n_keys; ki++) {
        int pos = sel_idx ? sel_idx[(size_t)t * (size_t)topk_cap + (size_t)ki] : ki;
        const uint16_t *kr = mla_kv_f16 + (size_t)pos * (size_t)kv_tot;
        float part = 0.0f;
        for (int d = tid; d < kv_lora_rank; d += 128)
            part += ql[d] * km_f16_to_f32(kr[d]);
        for (int d = tid; d < qk_rope_dim; d += 128)
            part += qp[d] * km_f16_to_f32(kr[kv_lora_rank + d]);
        sm_red[tid] = part;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) sm_red[tid] += sm_red[tid + s];
            __syncthreads();
        }
        float logit   = sm_red[0] * sm_scale;
        float old_max = cur_max;
        float new_max = logit > old_max ? logit : old_max;
        float alpha   = km_p_expf(old_max - new_max);
        float w       = km_p_expf(logit - new_max);
        cur_max = new_max;
        cur_sum = cur_sum * alpha + w;
        for (int c = 0; c < 4; c++) {
            int d = tid + c * 128;
            if (d < kv_lora_rank)
                acc[c] = acc[c] * alpha + w * km_f16_to_f32(kr[d]);
        }
        __syncthreads();
    }

    float inv = cur_sum > 0.0f ? (1.0f / cur_sum) : 0.0f;
    for (int c = 0; c < 4; c++) {
        int d = tid + c * 128;
        if (d < kv_lora_rank) cl[d] = acc[c] * inv;
    }
}

extern "C" __global__ void km_mla_apply_gate(
    float *o_heads,       // [T, n_out]
    const float *g_raw,   // [T, n_out]
    int N)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N) return;
    o_heads[idx] *= km_sigmoid_f32(g_raw[idx]);
}

// -----------------------------------------------------------------------------
// 6. Universal Quantized FP32-Activation Matrix-Batch-Vector Kernels
//    (T_F32, T_BF16, T_Q8_0, T_Q3_K, T_Q4_K, T_Q6_K, T_MXFP4, T_IQ3_XXS)
//    1 warp (32 lanes) per output row, 4 warps/CTA (128 threads), T <= 16 rows,
//    cooperative shared-memory activation tile sX[16][32] (4x lower X traffic).
// -----------------------------------------------------------------------------
__device__ __forceinline__ void km_get_scale_min_k4(int j, const unsigned char *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4));
    }
}

__device__ __forceinline__ float km_dequant_elem_dev(const unsigned char *W, int wtype,
                                                     int n_in, int row, int col) {
    if (wtype == 0) {
        return __ldg(&((const float *)W)[(size_t)row * (size_t)n_in + (size_t)col]);
    } else if (wtype == 30) {
        return km_bf16_to_f32(__ldg(&((const uint16_t *)W)[(size_t)row * (size_t)n_in + (size_t)col]));
    } else if (wtype == 8) {
        int nb = n_in >> 5, b = col >> 5, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nb + (size_t)b) * 34u;
        return km_f16_to_f32(km_u16_le(blk)) * (float)((int8_t)__ldg(&blk[2 + l]));
    } else if (wtype == 39) {
        int nb = n_in >> 5, b = col >> 5, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nb + (size_t)b) * 17u;
        uint8_t qb = __ldg(&blk[1 + (l & 15)]);
        uint8_t nib = (l < 16) ? (qb & 0xFu) : (qb >> 4);
        return c_km_mxfp4_lut[nib] * km_e8m0_to_f32(__ldg(&blk[0]));
    } else if (wtype == 11) {
        int nsb = n_in >> 8, sb = col >> 8, ib = (col >> 5) & 7, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nsb + (size_t)sb) * 110u;
        float dall = km_f16_to_f32(km_u16_le(blk + 108));
        int half_i = ib >> 2, sub4 = ib & 3;
        uint8_t q2 = (__ldg(&blk[32 + half_i * 32 + l]) >> (2 * sub4)) & 3u;
        uint8_t hb = (__ldg(&blk[l]) >> ib) & 1u;
        int qv = (int)(q2 | (hb << 2)) - 4;
        int is = (ib << 1) + (l >> 4);
        uint8_t sc_b = (is < 8) ? (__ldg(&blk[96 + is]) & 0xFu) : (__ldg(&blk[96 + is - 8]) >> 4);
        uint8_t sc_h = (__ldg(&blk[96 + 8 + (is & 3)]) >> (2 * (is >> 2))) & 3u;
        return dall * (float)((int)(sc_b | (sc_h << 4)) - 32) * (float)qv;
    } else if (wtype == 12) {
        int nsb = n_in >> 8, sb = col >> 8, ib = (col >> 5) & 7, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nsb + (size_t)sb) * 144u;
        float dall = km_f16_to_f32(km_u16_le(blk + 0));
        float dmin = km_f16_to_f32(km_u16_le(blk + 2));
        uint8_t sc, mn;
        km_get_scale_min_k4(ib, blk + 4, &sc, &mn);
        uint8_t qb = __ldg(&blk[16 + (ib >> 1) * 32 + l]);
        uint8_t qv = (ib & 1) ? (qb >> 4) : (qb & 0xFu);
        return dall * (float)sc * (float)qv - dmin * (float)mn;
    } else if (wtype == 13) {
        int nsb = n_in >> 8, sb = col >> 8, ib = (col >> 5) & 7, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nsb + (size_t)sb) * 176u;
        float dall = km_f16_to_f32(km_u16_le(blk + 0));
        float dmin = km_f16_to_f32(km_u16_le(blk + 2));
        uint8_t sc, mn;
        km_get_scale_min_k4(ib, blk + 4, &sc, &mn);
        uint8_t qb = __ldg(&blk[48 + (ib >> 1) * 32 + l]);
        uint8_t qv = ((ib & 1) ? (qb >> 4) : (qb & 0xFu)) | (((__ldg(&blk[16 + l]) >> ib) & 1u) << 4);
        return dall * (float)sc * (float)qv - dmin * (float)mn;
    } else if (wtype == 14) {
        int nsb = n_in >> 8, sb = col >> 8, ib = (col >> 5) & 7, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nsb + (size_t)sb) * 210u;
        float dall = km_f16_to_f32(km_u16_le(blk + 208));
        int half_i = ib >> 2, sub4 = ib & 3;
        uint8_t qlb = __ldg(&blk[half_i * 64 + ((sub4 & 1) ? 32 : 0) + l]);
        uint8_t qhb = __ldg(&blk[128 + half_i * 32 + l]);
        uint8_t qlo = (sub4 >= 2) ? (qlb >> 4) : (qlb & 0xFu);
        uint8_t qhi = (qhb >> (2 * sub4)) & 3u;
        int qv = (int)(qlo | (qhi << 4)) - 32;
        int sc = (int)((int8_t)__ldg(&blk[192 + ib * 2 + (l >> 4)]));
        return dall * (float)sc * (float)qv;
    } else if (wtype == 18) {
        int nsb = n_in >> 8, sb = col >> 8, ib = (col >> 5) & 7, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nsb + (size_t)sb) * 98u;
        float d = km_f16_to_f32(km_u16_le(blk));
        uint32_t aux32 = km_u32_le(blk + 66 + ib * 4);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint8_t signs7 = (uint8_t)((aux32 >> (7 * (l >> 3))) & 0x7Fu);
        uint8_t parity = (uint8_t)(__popc((unsigned)signs7) & 1u);
        uint8_t signs8 = signs7 | (uint8_t)(parity << 7);
        float sgn = (signs8 & (1u << (l & 7))) ? -1.0f : 1.0f;
        uint32_t gw = c_km_iq3xxs_grid[__ldg(&blk[2 + 8 * ib + (l >> 2)])];
        uint8_t mag = (uint8_t)((gw >> (8 * (l & 3))) & 0xFFu);
        return db * sgn * (float)mag;
    } else if (wtype == 21) { // T_IQ3_S (110 B / 256)
        int nsb = n_in >> 8, sb = col >> 8, ib = (col >> 5) & 7, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nsb + (size_t)sb) * 110u;
        float d = km_f16_to_f32(km_u16_le(blk));
        uint8_t sc_b = __ldg(&blk[106 + (ib >> 1)]);
        int sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0xFu);
        float db = d * (float)(1 + 2 * sc4);
        int k8 = l >> 2;
        uint32_t gidx = (uint32_t)__ldg(&blk[2 + 8 * ib + k8]) |
                        (((uint32_t)(__ldg(&blk[66 + ib]) >> k8) & 1u) << 8);
        uint8_t mag = (uint8_t)((c_km_iq3s_grid[gidx] >> (8 * (l & 3))) & 0xFFu);
        float sgn = (__ldg(&blk[74 + 4 * ib + (l >> 3)]) & (1u << (l & 7))) ? -1.0f : 1.0f;
        return db * sgn * (float)mag;
    } else if (wtype == 22) { // T_IQ2_S (82 B / 256)
        int nsb = n_in >> 8, sb = col >> 8, ib = (col >> 5) & 7, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nsb + (size_t)sb) * 82u;
        float d = km_f16_to_f32(km_u16_le(blk));
        uint8_t sc_b = __ldg(&blk[74 + ib]);
        int l4 = l >> 3, j8 = l & 7;
        float dl = d * (0.5f + (float)((l4 < 2) ? (sc_b & 0xFu) : (sc_b >> 4))) * 0.25f;
        uint32_t gidx = (uint32_t)__ldg(&blk[2 + 4 * ib + l4]) |
                        (((uint32_t)__ldg(&blk[66 + ib]) << (8 - 2 * l4)) & 0x300u);
        uint8_t mag = (uint8_t)((c_km_iq2s_grid[gidx] >> (8 * j8)) & 0xFFu);
        float sgn = (__ldg(&blk[34 + 4 * ib + l4]) & (1u << j8)) ? -1.0f : 1.0f;
        return dl * sgn * (float)mag;
    } else if (wtype == 23) { // T_IQ4_XS (136 B / 256)
        int nsb = n_in >> 8, sb = col >> 8, ib = (col >> 5) & 7, l = col & 31;
        const unsigned char *blk = W + ((size_t)row * (size_t)nsb + (size_t)sb) * 136u;
        float d = km_f16_to_f32(km_u16_le(blk));
        uint16_t sh = km_u16_le(blk + 2);
        int ls = (int)(((__ldg(&blk[4 + (ib >> 1)]) >> (4 * (ib & 1))) & 0xFu) |
                       (((sh >> (2 * ib)) & 3u) << 4));
        float dl = d * (float)(ls - 32);
        uint8_t qb = __ldg(&blk[8 + 16 * ib + (l & 15)]);
        uint8_t nib = (l < 16) ? (qb & 0xFu) : (qb >> 4);
        return dl * (float)c_km_iq4nl_lut[nib];
    }
    return 0.0f;
}

// Batched GPU Gated DSA per-head Q_nope @ W_Kb[h] absorption + q_pe extraction:
// Grid: ((KVL + 31) / 32, H), Block: (128) -> dequantizes each W_Kb[h] 32x32 tile ONCE across all T tokens!
extern "C" __global__ void km_dsa_absorb_q_wkb(
    const unsigned char *W_kvb, // [H * (D_no + D_v) rows of length KVL]
    int wtype,
    const float *q_all,         // [T, H * (D_no + D_pe)]
    float *q_lat_out,           // [T, H * KVL]
    float *q_pe_out,            // [T, H * D_pe]
    int H,
    int D_no,
    int D_pe,
    int D_v,
    int KVL,
    int T)
{
    __shared__ float sW[32][33];
    int tid  = (int)threadIdx.x;
    int w    = tid >> 5;
    int lane = tid & 31;
    int col0 = (int)blockIdx.x * 32;
    int col  = col0 + lane;
    int h    = (int)blockIdx.y;
    if (h >= H) return;

    int D_qk = D_no + D_pe;
    int row_base = h * (D_no + D_v);

    // BlockIdx.x == 0 also copies q_pe[t, h, 0..D_pe-1] contiguously into q_pe_out
    if (blockIdx.x == 0 && q_pe_out && D_pe > 0) {
        for (int idx = tid; idx < T * D_pe; idx += 128) {
            int t = idx / D_pe;
            int d = idx - t * D_pe;
            q_pe_out[((size_t)t * (size_t)H + (size_t)h) * (size_t)D_pe + (size_t)d] =
                q_all[(size_t)t * (size_t)(H * D_qk) + (size_t)(h * D_qk + D_no + d)];
        }
    }

    if (col < KVL) {
        for (int t = w; t < T; t += 4)
            q_lat_out[((size_t)t * (size_t)H + (size_t)h) * (size_t)KVL + (size_t)col] = 0.0f;
    }
    __syncthreads();

    for (int i0 = 0; i0 < D_no; i0 += 32) {
        int nr = (D_no - i0 < 32) ? (D_no - i0) : 32;
        for (int r = w; r < 32; r += 4) {
            sW[r][lane] = (r < nr && col < KVL)
                        ? km_dequant_elem_dev(W_kvb, wtype, KVL, row_base + i0 + r, col)
                        : 0.0f;
        }
        __syncthreads();
        if (col < KVL) {
            for (int t = w; t < T; t += 4) {
                const float *qn = q_all + (size_t)t * (size_t)(H * D_qk) + (size_t)(h * D_qk + i0);
                float acc = 0.0f;
                for (int r = 0; r < nr; r++)
                    acc += qn[r] * sW[r][lane];
                q_lat_out[((size_t)t * (size_t)H + (size_t)h) * (size_t)KVL + (size_t)col] += acc;
            }
        }
        __syncthreads();
    }
}

// Batched GPU Gated DSA per-head ctx_lat @ W_Vb[h]^T + optional output sigmoid gate:
// Grid: ((D_v + 3) / 4, H), Block: (128) -> dequantizes W_Vb[h] ONCE across all T tokens!
extern "C" __global__ void km_dsa_proj_wvb_gated(
    const unsigned char *W_kvb, // [H * (D_no + D_v) rows of length KVL]
    int wtype,
    const float *ctx_lat,       // [T, H * KVL]
    const float *g_raw,         // [T, H * D_v] (nullable)
    float *o_heads,             // [T, H * D_v]
    int H,
    int D_no,
    int D_v,
    int KVL,
    int T,
    int use_gate)
{
    __shared__ float sV[4][128];
    int tid  = (int)threadIdx.x;
    int w    = tid >> 5;
    int lane = tid & 31;
    int j    = (int)blockIdx.x * 4 + w;
    int h    = (int)blockIdx.y;
    if (h >= H) return;

    int VO = H * D_v;
    int row = h * (D_no + D_v) + D_no + j;
    bool valid_j = (j < D_v);

    if (valid_j && lane == 0) {
        for (int t = 0; t < T; t++)
            o_heads[(size_t)t * (size_t)VO + (size_t)(h * D_v + j)] = 0.0f;
    }
    __syncthreads();

    for (int k0 = 0; k0 < KVL; k0 += 128) {
        int nk = (KVL - k0 < 128) ? (KVL - k0) : 128;
        for (int c = lane; c < 128; c += 32) {
            sV[w][c] = (valid_j && c < nk)
                     ? km_dequant_elem_dev(W_kvb, wtype, KVL, row, k0 + c)
                     : 0.0f;
        }
        __syncthreads();
        if (valid_j) {
            for (int t = 0; t < T; t++) {
                const float *cl = ctx_lat + ((size_t)t * (size_t)H + (size_t)h) * (size_t)KVL + (size_t)k0;
                float part = 0.0f;
                for (int c = lane; c < nk; c += 32)
                    part += sV[w][c] * cl[c];
                for (int off = 16; off > 0; off >>= 1)
                    part += __shfl_down_sync(0xFFFFFFFFu, part, off);
                if (lane == 0)
                    o_heads[(size_t)t * (size_t)VO + (size_t)(h * D_v + j)] += part;
            }
        }
        __syncthreads();
    }
    if (use_gate && g_raw && valid_j && lane == 0) {
        for (int t = 0; t < T; t++) {
            size_t idx = (size_t)t * (size_t)VO + (size_t)(h * D_v + j);
            o_heads[idx] *= km_sigmoid_f32(g_raw[idx]);
        }
    }
}

extern "C" __global__ void km_matvec_universal(
    const unsigned char *W,
    int wtype,
    const float *X,          // [T, x_stride]
    int x_stride,
    float *Y,                // [T, y_stride]
    int y_stride,
    int n_in,
    int n_out,
    int T,
    float beta_dst)          // 0.0f = overwrite, != 0.0f -> Y = beta_dst * Y + W*X
{
    __shared__ float sX[16][33]; // +1 pad avoids 32-way shared-memory bank conflicts across rows!

    int tid     = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int row     = (int)blockIdx.x * 4 + warp_id;
    bool valid  = (row < n_out);

    float acc[16];
    int Teff = T <= 16 ? T : 16;
    int n_load = Teff << 5;
    for (int t = 0; t < Teff; t++) acc[t] = 0.0f;

    if (wtype == 0) { // T_F32
        const float *wr = valid ? ((const float *)W + (size_t)row * (size_t)n_in) : NULL;
        for (int col0 = 0; col0 < n_in; col0 += 32) {
            for (int idx = tid; idx < n_load; idx += 128) {
                int tt = idx >> 5, cc = idx & 31;
                sX[tt][cc] = (col0 + cc < n_in)
                           ? __ldg(&X[(size_t)tt * (size_t)x_stride + (size_t)(col0 + cc)])
                           : 0.0f;
            }
            __syncthreads();
            if (valid && (col0 + lane) < n_in) {
                float w = __ldg(&wr[col0 + lane]);
                for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
            }
            __syncthreads();
        }
    } else if (wtype == 30) { // T_BF16
        const uint16_t *wr = valid ? ((const uint16_t *)W + (size_t)row * (size_t)n_in) : NULL;
        for (int col0 = 0; col0 < n_in; col0 += 32) {
            for (int idx = tid; idx < n_load; idx += 128) {
                int tt = idx >> 5, cc = idx & 31;
                sX[tt][cc] = (col0 + cc < n_in)
                           ? __ldg(&X[(size_t)tt * (size_t)x_stride + (size_t)(col0 + cc)])
                           : 0.0f;
            }
            __syncthreads();
            if (valid && (col0 + lane) < n_in) {
                float w = km_bf16_to_f32(__ldg(&wr[col0 + lane]));
                for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
            }
            __syncthreads();
        }
    } else if (wtype == 8) { // T_Q8_0 (34 B / 32)
        int nb = n_in >> 5;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nb * 34u) : NULL;
        for (int b = 0; b < nb; b++) {
            int col0 = b << 5;
            for (int idx = tid; idx < n_load; idx += 128)
                sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
            __syncthreads();
            if (valid) {
                const unsigned char *blk = wr + (size_t)b * 34u;
                float d = km_f16_to_f32(km_u16_le(blk));
                float w = d * (float)((int8_t)__ldg(&blk[2 + lane]));
                for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
            }
            __syncthreads();
        }
    } else if (wtype == 39) { // T_MXFP4 (17 B / 32, half-split [0..15 | 16..31])
        int nb = n_in >> 5;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nb * 17u) : NULL;
        for (int b = 0; b < nb; b++) {
            int col0 = b << 5;
            for (int idx = tid; idx < n_load; idx += 128)
                sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
            __syncthreads();
            if (valid) {
                const unsigned char *blk = wr + (size_t)b * 17u;
                float d = km_e8m0_to_f32(__ldg(&blk[0]));
                uint8_t qb = __ldg(&blk[1 + (lane & 15)]);
                uint8_t nib = (lane < 16) ? (qb & 0xFu) : (qb >> 4);
                float w = c_km_mxfp4_lut[nib] * d;
                for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
            }
            __syncthreads();
        }
    } else if (wtype == 11) { // T_Q3_K (110 B / 256)
        int nsb = n_in >> 8;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nsb * 110u) : NULL;
        for (int sb = 0; sb < nsb; sb++) {
            const unsigned char *blk = valid ? (wr + (size_t)sb * 110u) : NULL;
            float dall = valid ? km_f16_to_f32(km_u16_le(blk + 108)) : 0.0f;
            uint8_t hm_lane = valid ? __ldg(&blk[lane]) : 0u;
            for (int ib = 0; ib < 8; ib++) {
                int col0 = (sb << 8) + (ib << 5);
                for (int idx = tid; idx < n_load; idx += 128)
                    sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
                __syncthreads();
                if (valid) {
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
                    float w = dall * (float)sc * (float)qv;
                    for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
                }
                __syncthreads();
            }
        }
    } else if (wtype == 12) { // T_Q4_K (144 B / 256)
        int nsb = n_in >> 8;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nsb * 144u) : NULL;
        for (int sb = 0; sb < nsb; sb++) {
            const unsigned char *blk = valid ? (wr + (size_t)sb * 144u) : NULL;
            float dall = valid ? km_f16_to_f32(km_u16_le(blk + 0)) : 0.0f;
            float dmin = valid ? km_f16_to_f32(km_u16_le(blk + 2)) : 0.0f;
            for (int ib = 0; ib < 8; ib++) {
                int col0 = (sb << 8) + (ib << 5);
                for (int idx = tid; idx < n_load; idx += 128)
                    sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
                __syncthreads();
                if (valid) {
                    uint8_t sc, mn;
                    km_get_scale_min_k4(ib, blk + 4, &sc, &mn);
                    float d = dall * (float)sc;
                    float m = dmin * (float)mn;
                    uint8_t qb = __ldg(&blk[16 + (ib >> 1) * 32 + lane]);
                    uint8_t qv = (ib & 1) ? (qb >> 4) : (qb & 0xFu);
                    float w = d * (float)qv - m;
                    for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
                }
                __syncthreads();
            }
        }
    } else if (wtype == 13) { // T_Q5_K (176 B / 256)
        int nsb = n_in >> 8;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nsb * 176u) : NULL;
        for (int sb = 0; sb < nsb; sb++) {
            const unsigned char *blk = valid ? (wr + (size_t)sb * 176u) : NULL;
            float dall = valid ? km_f16_to_f32(km_u16_le(blk + 0)) : 0.0f;
            float dmin = valid ? km_f16_to_f32(km_u16_le(blk + 2)) : 0.0f;
            for (int ib = 0; ib < 8; ib++) {
                int col0 = (sb << 8) + (ib << 5);
                for (int idx = tid; idx < n_load; idx += 128)
                    sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
                __syncthreads();
                if (valid) {
                    uint8_t sc, mn;
                    km_get_scale_min_k4(ib, blk + 4, &sc, &mn);
                    float d = dall * (float)sc;
                    float m = dmin * (float)mn;
                    uint8_t qb = __ldg(&blk[48 + (ib >> 1) * 32 + lane]);
                    uint8_t qv = ((ib & 1) ? (qb >> 4) : (qb & 0xFu)) |
                                 (((__ldg(&blk[16 + lane]) >> ib) & 1u) << 4);
                    float w = d * (float)qv - m;
                    for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
                }
                __syncthreads();
            }
        }
    } else if (wtype == 14) { // T_Q6_K (210 B / 256)
        int nsb = n_in >> 8;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nsb * 210u) : NULL;
        for (int sb = 0; sb < nsb; sb++) {
            const unsigned char *blk = valid ? (wr + (size_t)sb * 210u) : NULL;
            float dall = valid ? km_f16_to_f32(km_u16_le(blk + 208)) : 0.0f;
            for (int ib = 0; ib < 8; ib++) {
                int col0 = (sb << 8) + (ib << 5);
                for (int idx = tid; idx < n_load; idx += 128)
                    sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
                __syncthreads();
                if (valid) {
                    int half_i = ib >> 2;
                    int sub4   = ib & 3;
                    uint8_t qlb = __ldg(&blk[half_i * 64 + ((sub4 & 1) ? 32 : 0) + lane]);
                    uint8_t qhb = __ldg(&blk[128 + half_i * 32 + lane]);
                    uint8_t qlo = (sub4 >= 2) ? (qlb >> 4) : (qlb & 0xFu);
                    uint8_t qhi = (qhb >> (2 * sub4)) & 3u;
                    int qv = (int)(qlo | (qhi << 4)) - 32;
                    int sc = (int)((int8_t)__ldg(&blk[192 + ib * 2 + (lane >> 4)]));
                    float w = dall * (float)sc * (float)qv;
                    for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
                }
                __syncthreads();
            }
        }
    } else if (wtype == 18) { // T_IQ3_XXS (98 B / 256)
        int nsb = n_in >> 8;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nsb * 98u) : NULL;
        int k4 = lane >> 2;   // 0..7 within 32-group
        int e4 = lane & 3;    // 0..3 within 4-tuple
        int sgrp = lane >> 3; // 0..3 8-elem sign group
        int sbit = lane & 7;  // 0..7 sign bit
        for (int sb = 0; sb < nsb; sb++) {
            const unsigned char *blk = valid ? (wr + (size_t)sb * 98u) : NULL;
            float d = valid ? km_f16_to_f32(km_u16_le(blk)) : 0.0f;
            const unsigned char *qs = valid ? (blk + 2) : NULL;
            const unsigned char *ss_ptr = valid ? (qs + 64) : NULL;
            for (int ib = 0; ib < 8; ib++) {
                int col0 = (sb << 8) + (ib << 5);
                for (int idx = tid; idx < n_load; idx += 128)
                    sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
                __syncthreads();
                if (valid) {
                    uint32_t aux32 = km_u32_le(ss_ptr + ib * 4);
                    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                    uint8_t signs7 = (uint8_t)((aux32 >> (7 * sgrp)) & 0x7Fu);
                    uint8_t parity = (uint8_t)(__popc((unsigned)signs7) & 1u);
                    uint8_t signs8 = signs7 | (uint8_t)(parity << 7);
                    float sgn = (signs8 & (1u << sbit)) ? -1.0f : 1.0f;
                    uint32_t gw = c_km_iq3xxs_grid[__ldg(&qs[8 * ib + k4])];
                    uint8_t mag = (uint8_t)((gw >> (8 * e4)) & 0xFFu);
                    float w = db * sgn * (float)mag;
                    for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
                }
                __syncthreads();
            }
        }
    } else if (wtype == 21 || wtype == 22 || wtype == 23) { // T_IQ3_S, T_IQ2_S, T_IQ4_XS
        int nb = n_in >> 5;
        for (int b = 0; b < nb; b++) {
            int col0 = b << 5;
            for (int idx = tid; idx < n_load; idx += 128)
                sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
            __syncthreads();
            if (valid) {
                float w = km_dequant_elem_dev(W, wtype, n_in, row, col0 + lane);
                for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
            }
            __syncthreads();
        }
    } else if (wtype == 251) { // KIMI_EXP_DUAL_E8 (25 B / 64 weights, Hadamard + S2 + S1 4bRatio)
        int nb = n_in >> 5;
        int n_pairs = nb >> 1;
        size_t row_b = (size_t)n_pairs * 25u + (size_t)(nb & 1) * 13u;
        const unsigned char *wr = valid ? (W + (size_t)row * row_b) : NULL;
        int m_e8 = lane >> 3; // 0..3 8D vector
        int k_e8 = lane & 7;  // 0..7 coord
        for (int b = 0; b < nb; b++) {
            int col0 = b << 5;
            uint32_t sbits = km_dual_e8_signs32_dev(b);
            for (int t = warp_id; t < Teff; t += 4) {
                float xv = __ldg(&X[(size_t)t * (size_t)x_stride + (size_t)(col0 + lane)]);
                xv *= (((sbits >> lane) & 1u) ? -1.0f : 1.0f);
                #pragma unroll
                for (int st = 1; st < 32; st <<= 1) {
                    float p = __shfl_xor_sync(0xFFFFFFFFu, xv, st);
                    xv = (lane & st) ? (p - xv) : (p + xv);
                }
                sX[t][lane] = xv * 0.17677669529663689f;
            }
            __syncthreads();
            if (valid) {
                const unsigned char *s2p;
                const unsigned char *s1p;
                uint8_t u_nib;
                if (b < (n_pairs << 1)) {
                    const unsigned char *sb = wr + (size_t)(b >> 1) * 25u;
                    int odd = b & 1;
                    s2p   = sb + (size_t)odd * 8u;
                    u_nib = odd ? (__ldg(&sb[16]) >> 4) : (__ldg(&sb[16]) & 0x0Fu);
                    s1p   = sb + 17u + (size_t)odd * 4u;
                } else {
                    const unsigned char *tb = wr + (size_t)n_pairs * 25u;
                    s2p   = tb;
                    u_nib = __ldg(&tb[8]) & 0x0Fu;
                    s1p   = tb + 9u;
                }
                float s1 = km_f16_to_f32(km_u16_le(s2p));
                float s2 = (u_nib > 0u) ? km_f16_to_f32(km_f32_to_f16(s1 * ((float)u_nib / 24.0f))) : 0.0f;
                uint16_t sym2;
                if (m_e8 == 0)      sym2 = (uint16_t)__ldg(&s2p[2]) | (((uint16_t)__ldg(&s2p[3]) & 0x0Fu) << 8);
                else if (m_e8 == 1) sym2 = ((uint16_t)__ldg(&s2p[3]) >> 4) | ((uint16_t)__ldg(&s2p[4]) << 4);
                else if (m_e8 == 2) sym2 = (uint16_t)__ldg(&s2p[5]) | (((uint16_t)__ldg(&s2p[6]) & 0x0Fu) << 8);
                else                sym2 = ((uint16_t)__ldg(&s2p[6]) >> 4) | ((uint16_t)__ldg(&s2p[7]) << 4);
                if (sym2 >= 2401u) sym2 = 0u;
                uint8_t sym1 = __ldg(&s1p[m_e8]);
                if (sym1 >= 241u) sym1 = 0u;
                uint32_t n8_2 = c_km_e8_nib8[sym2];
                uint32_t n8_1 = c_km_e8_nib8[sym1];
                float w = c_km_mxfp4_lut[(n8_2 >> (k_e8 * 4)) & 0xFu] * s1 +
                          c_km_mxfp4_lut[(n8_1 >> (k_e8 * 4)) & 0xFu] * s2;
                for (int t = 0; t < Teff; t++) acc[t] += w * sX[t][lane];
            }
            __syncthreads();
        }
    }

    if (!valid) return;
    for (int t = 0; t < Teff; t++) {
        float v = acc[t];
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            float *dst = &Y[(size_t)t * (size_t)y_stride + (size_t)row];
            *dst = (beta_dst != 0.0f) ? (beta_dst * (*dst) + v) : v;
        }
    }
}

// -----------------------------------------------------------------------------
// 6B. Lossless 12-Bit Chunked rANS Cold-Capsule Plane Decoder (SSD-LLaMA)
//     1 thread per 4096-byte chunk, 128 threads/CTA, 5 KiB shared LUT.
// -----------------------------------------------------------------------------
extern "C" __global__ void km_rans_decode_plane(
    const unsigned char *pbuf,
    uint32_t raw_len,
    uint32_t n_chunks,
    int scatter_mode, // 0 = dst[idx], 1 = dst[idx*17] (MXFP4 e), 2 = dst[(idx>>4)*17 + 1 + (idx&15)] (MXFP4 qs)
    unsigned char *dst,
    int *err_flag)
{
    __shared__ uint16_t s_freq[256];
    __shared__ uint16_t s_cum[256];
    __shared__ uint8_t  s_lut[4096];
    __shared__ uint32_t s_freq_sum;

    int tid = (int)threadIdx.x;
    for (int s = tid; s < 256; s += 128)
        s_freq[s] = km_u16_le(pbuf + (size_t)s * 2u);
    __syncthreads();

    if (tid == 0) {
        uint32_t sum = 0;
        for (int s = 0; s < 256; s++) {
            s_cum[s] = (uint16_t)sum;
            sum += (uint32_t)s_freq[s];
        }
        s_freq_sum = sum;
    }
    __syncthreads();
    if (s_freq_sum != 4096u) {
        if (tid == 0 && err_flag) atomicOr(err_flag, 1);
        return;
    }

    for (int s = tid; s < 256; s += 128) {
        uint32_t c0 = s_cum[s];
        uint32_t fs = s_freq[s];
        for (uint32_t k = 0; k < fs && (c0 + k) < 4096u; k++)
            s_lut[c0 + k] = (uint8_t)s;
    }
    __syncthreads();

    uint32_t chunk_id = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (chunk_id >= n_chunks) return;

    uint32_t hdr_chunks = km_u32_le(pbuf + 512u);
    uint32_t hdr_rawlen = km_u32_le(pbuf + 516u);
    if (hdr_chunks != n_chunks || hdr_rawlen != raw_len) {
        if (err_flag) atomicOr(err_flag, 2);
        return;
    }

    const unsigned char *coff_ptr = pbuf + 520u;
    uint32_t o0 = km_u32_le(coff_ptr + (size_t)chunk_id * 4u);
    uint32_t o1 = km_u32_le(coff_ptr + (size_t)(chunk_id + 1u) * 4u);
    if (o1 < o0 || (o1 - o0) < 4u) {
        if (err_flag) atomicOr(err_flag, 4);
        return;
    }

    size_t hdr_b = 520u + 4u * ((size_t)n_chunks + 1u);
    const unsigned char *p    = pbuf + hdr_b + o0;
    const unsigned char *pend = pbuf + hdr_b + o1;
    uint32_t x = km_u32_le(p);
    p += 4u;

    size_t s0 = (size_t)chunk_id << 12;
    size_t clen = (s0 + 4096u <= (size_t)raw_len) ? 4096u : ((size_t)raw_len - s0);

    size_t dst_off3 = 0u;
    uint32_t rem17 = 0u;
    if (scatter_mode == 3) {
        uint32_t q0 = (uint32_t)s0 / 17u;
        rem17       = (uint32_t)s0 - q0 * 17u;
        dst_off3    = (size_t)q0 * 25u + (size_t)rem17;
    }

    for (size_t i = 0; i < clen; i++) {
        uint32_t slot = x & 4095u;
        uint8_t sym = s_lut[slot];
        x = (uint32_t)s_freq[sym] * (x >> 12) + slot - (uint32_t)s_cum[sym];
        while (x < (1u << 23) && p < pend) x = (x << 8) | (uint32_t)(*p++);
        size_t idx = s0 + i;
        if (scatter_mode == 0) {
            dst[idx] = sym;
        } else if (scatter_mode == 1) {
            dst[idx * 17u] = sym;
        } else if (scatter_mode == 2) {
            dst[(idx >> 4) * 17u + 1u + (idx & 15u)] = sym;
        } else if (scatter_mode == 3) {
            dst[dst_off3] = sym;
            rem17++;
            if (rem17 == 17u) {
                rem17 = 0u;
                dst_off3 += 9u;
            } else {
                dst_off3 += 1u;
            }
        } else {
            dst[(idx >> 3) * 25u + 17u + (idx & 7u)] = sym;
        }
    }
    if (p != pend || x != (1u << 23)) {
        if (err_flag) atomicOr(err_flag, 8);
    }
}

// -----------------------------------------------------------------------------
// 7. DSpark QK-RMSNorm + NeoX RoPE + 2048-SWA GQA Causal Attention
// -----------------------------------------------------------------------------
extern "C" __global__ void km_dspark_qknorm_rope(
    float *vec,             // [T, n_heads, head_dim] in-place
    const float *norm_w,    // [head_dim]
    int pos_base,
    float rope_theta,
    float eps,
    int n_heads,
    int head_dim,
    int T)
{
    // Grid: (n_heads, T), Block: (64)
    __shared__ double sm[64];
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    if (h >= n_heads || t >= T || d >= head_dim) return;
    float *vh = vec + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    float v = vh[d];
    sm[d] = (double)v * (double)v;
    __syncthreads();
    for (int s = head_dim >> 1; s > 0; s >>= 1) {
        if (d < s) sm[d] += sm[d + s];
        __syncthreads();
    }
    float normed = v * rsqrtf((float)(sm[0] / (double)head_dim) + eps) * norm_w[d];
    vh[d] = normed;
    __syncthreads();

    int half = head_dim >> 1;
    if (d < half) {
        float freq = powf(rope_theta, -2.0f * (float)d / (float)head_dim);
        float ang  = (float)(pos_base + t) * freq;
        float cs   = cosf(ang);
        float sn   = sinf(ang);
        float x0   = vh[d];
        float x1   = vh[d + half];
        vh[d]        = x0 * cs - x1 * sn;
        vh[d + half] = x1 * cs + x0 * sn;
    }
}

extern "C" __global__ void km_dspark_swa_gqa(
    const float *Q,         // [T, n_heads, head_dim]
    const uint16_t *K_f16,  // [kv_cap, n_kv_heads, head_dim]
    const uint16_t *V_f16,  // [kv_cap, n_kv_heads, head_dim]
    float *O,               // [T, n_heads, head_dim]
    int pos_base,
    int swa_win,
    int kv_cap,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int T)
{
    // Grid: (n_heads, T), Block: (64)
    __shared__ float sm_dot[64];
    __shared__ float sm_max;
    __shared__ float sm_sum;

    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    if (h >= n_heads || t >= T || d >= head_dim) return;

    int kvh = h / (n_heads / n_kv_heads);
    int cur_pos = pos_base + t;
    int s_lo = cur_pos - swa_win + 1;
    if (s_lo < 0) s_lo = 0;
    float scale = rsqrtf((float)head_dim);

    const float *qh = Q + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    float qd = qh[d];
    float acc = 0.0f;
    if (d == 0) { sm_max = -1e30f; sm_sum = 0.0f; }
    __syncthreads();

    for (int s = s_lo; s <= cur_pos; s++) {
        int slot = s % kv_cap;
        size_t kv_off = ((size_t)slot * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
        sm_dot[d] = qd * km_f16_to_f32(K_f16[kv_off + d]);
        __syncthreads();
        for (int r = head_dim >> 1; r > 0; r >>= 1) {
            if (d < r) sm_dot[d] += sm_dot[d + r];
            __syncthreads();
        }
        float logit = sm_dot[0] * scale;
        float old_m = sm_max;
        float new_m = logit > old_m ? logit : old_m;
        float alpha = km_p_expf(old_m - new_m);
        float w = km_p_expf(logit - new_m);
        if (d == 0) {
            sm_max = new_m;
            sm_sum = sm_sum * alpha + w;
        }
        acc = acc * alpha + w * km_f16_to_f32(V_f16[kv_off + d]);
        __syncthreads();
    }

    float inv = sm_sum > 0.0f ? (1.0f / sm_sum) : 0.0f;
    O[((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim + (size_t)d] = acc * inv;
}

extern "C" __global__ void km_dspark_store_kv(
    const float *K_in,      // [T, n_kv_heads, head_dim]
    const float *V_in,      // [T, n_kv_heads, head_dim]
    uint16_t *K_f16,        // [kv_cap, n_kv_heads, head_dim]
    uint16_t *V_f16,        // [kv_cap, n_kv_heads, head_dim]
    int pos_base,
    int kv_cap,
    int row_elems,
    int T)
{
    int t = (int)blockIdx.y;
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T || i >= row_elems) return;
    int slot = (pos_base + t) % kv_cap;
    K_f16[(size_t)slot * (size_t)row_elems + (size_t)i] =
        km_f32_to_f16(K_in[(size_t)t * (size_t)row_elems + (size_t)i]);
    V_f16[(size_t)slot * (size_t)row_elems + (size_t)i] =
        km_f32_to_f16(V_in[(size_t)t * (size_t)row_elems + (size_t)i]);
}
