// Qwen4 PLE for the portable build. Keep each rounding point explicit.
#include "ple4_trace.h"

static __device__ float ple4_muladd(float a, float b, float c) {
    return __fadd_rn(__fmul_rn(a, b), c);
}

// With no weights, expand the staged token into the four residual streams.
// Otherwise one warp computes one BF16 projection row using quants.c's
// x86 accumulation lanes and hsum tree. Inputs are multiples of 32.
extern "C" __global__ void k_ple4_project(const float *frame, float *x, float *xh,
                                         const unsigned short *weights, float *out,
                                         int e, int ed, int lanes) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (!weights) {
        if (t < 4 * e) xh[t] = frame[t % e];
        if (t < e) x[t] = frame[t];
        return;
    }
    int row = t / 32, lane = t % 32;
    if (row >= 5 * e) return;
    const unsigned short *w = weights + (size_t)row * ed;
    const float *engram = frame + e;
    float sum = 0.0f;
    if (lane < lanes)
        for (int j = lane; j < ed; j += lanes)
            sum = __fmaf_rn(__uint_as_float((unsigned)w[j] << 16), engram[j], sum);
    for (int step = lanes / 2; step; step /= 2)
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, step));
    if (lane == 0) out[row] = __fadd_rn(sum, 0.0f);
}

// One block per stream. Serial reductions consume the shared rows in their
// original order. Each channel's rolling window is written to a second
// buffer so a failed forward leaves its pre-forward window intact.
extern "C" __global__ void k_ple4_apply(float *xh, const float *projection, const float *norms,
                                       const float *history, float *next, int e, float eps,
                                       float *trace) {
    __shared__ float keys[2048], queries[2048], gated[2048];
    __shared__ float kr, qr, cr, gate;
    const int c = blockIdx.x, wide = 4 * e, start = c * e, tid = threadIdx.x;
    for (int i = tid; i < e; i += blockDim.x) {
        keys[i] = projection[start + i];
        queries[i] = xh[start + i];
        if (trace) {
            trace[PLE4_RAW_KEY * wide + start + i] = keys[i];
            trace[PLE4_RAW_VALUE * wide + start + i] = projection[wide + i];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float ks = 0.0f, qs = 0.0f;
        for (int i = 0; i < e; i++) {
            ks = ple4_muladd(keys[i], keys[i], ks);
            qs = ple4_muladd(queries[i], queries[i], qs);
        }
        kr = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ks, e), eps)));
        qr = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(qs, e), eps)));
    }
    __syncthreads();
    for (int i = tid; i < e; i += blockDim.x) {
        keys[i] = __fmul_rn(__fmul_rn(keys[i], kr), norms[start + i]);
        queries[i] = __fmul_rn(__fmul_rn(queries[i], qr), norms[wide + start + i]);
        if (trace) {
            trace[PLE4_NORM_KEY * wide + start + i] = keys[i];
            trace[PLE4_NORM_QUERY * wide + start + i] = queries[i];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float dot = 0.0f;
        for (int i = 0; i < e; i++) dot = ple4_muladd(keys[i], queries[i], dot);
        dot = __fmul_rn(dot, __fdiv_rn(1.0f, __fsqrt_rn((float)e)));
        float mag = __fsqrt_rn(fabsf(dot) < 1e-6f ? 1e-6f : fabsf(dot));
        float signed_mag = __fmul_rn(dot > 0 ? 1.0f : dot < 0 ? -1.0f : 0.0f, mag);
        gate = signed_mag < -80.0f ? 0.0f : signed_mag > 80.0f ? 1.0f :
               __fdiv_rn(1.0f, __fadd_rn(1.0f, ink2_p_expf(-signed_mag)));
        if (trace) {
            float *row = trace + PLE4_TRACE_ROWS * wide + 3 * c;
            row[0] = dot;
            row[1] = signed_mag;
            row[2] = gate;
        }
    }
    __syncthreads();
    for (int i = tid; i < e; i += blockDim.x)
        gated[i] = __fmul_rn(projection[wide + i], gate);
    __syncthreads();
    if (tid == 0) {
        float ss = 0.0f;
        for (int i = 0; i < e; i++) ss = ple4_muladd(gated[i], gated[i], ss);
        cr = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, e), eps)));
    }
    __syncthreads();
    for (int i = tid; i < e; i += blockDim.x) {
        int ch = start + i;
        float normed = __fmul_rn(__fmul_rn(gated[i], cr), norms[2 * wide + ch]);
        const float *w = norms + 3 * wide + 4 * ch;
        float a = ple4_muladd(w[0], history[ch], 0.0f);
        a = ple4_muladd(w[1], history[3 * wide + ch], a);
        a = ple4_muladd(w[2], history[6 * wide + ch], a);
        a = ple4_muladd(w[3], normed, a);
        float conv = a < -80.0f ? 0.0f : __fdiv_rn(a, __fadd_rn(1.0f, ink2_p_expf(-a)));
        xh[ch] = __fadd_rn(xh[ch], __fadd_rn(gated[i], conv));
        for (int j = 0; j < 8; j++) next[j * wide + ch] = history[(j + 1) * wide + ch];
        next[8 * wide + ch] = normed;
        if (trace) {
            trace[PLE4_GATED * wide + ch] = gated[i];
            trace[PLE4_NORM_CONV * wide + ch] = normed;
            trace[PLE4_CONV * wide + ch] = a;
            trace[PLE4_SILU * wide + ch] = conv;
        }
    }
}

static __device__ __forceinline__ void ple4_sum256_pair(float a, float b, float *ws, int tid,
                                                        float &out_a, float &out_b) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, off);
        b += __shfl_xor_sync(0xffffffffu, b, off);
    }
    if ((tid & 31) == 0) {
        ws[tid >> 5] = a;
        ws[8 + (tid >> 5)] = b;
    }
    __syncthreads();
    if (tid < 32) {
        float sa = (tid < 8) ? ws[tid] : 0.0f;
        float sb = (tid < 8) ? ws[8 + tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sa += __shfl_xor_sync(0xffffffffu, sa, off);
            sb += __shfl_xor_sync(0xffffffffu, sb, off);
        }
        if (tid == 0) {
            ws[16] = sa;
            ws[17] = sb;
        }
    }
    __syncthreads();
    out_a = ws[16];
    out_b = ws[17];
    __syncthreads();
}

static __device__ __forceinline__ float ple4_sum256_one(float a, float *ws, int tid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        a += __shfl_xor_sync(0xffffffffu, a, off);
    if ((tid & 31) == 0) ws[tid >> 5] = a;
    __syncthreads();
    if (tid < 32) {
        float sa = (tid < 8) ? ws[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            sa += __shfl_xor_sync(0xffffffffu, sa, off);
        if (tid == 0) ws[16] = sa;
    }
    __syncthreads();
    float res = ws[16];
    __syncthreads();
    return res;
}

// Fast multi-token and single-token device PLE4 application (4 blocks x 256 threads,
// one block per hyper-connection stream c in 0..3). Works with projections computed
// via enc_mv of any quantization type (BF16, Q8_0, Q6_K, Q5_K, Q4_K, etc.).
extern "C" __global__ void __launch_bounds__(256)
k_ple4_apply_seq(float *xh, const float *key_proj, const float *val_proj,
                 const float *norms, const float *history, float *next,
                 int e, int tn, float eps) {
    __shared__ float ws[18];
    const int c = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int wide = 4 * e, start = c * e;
    const float inv_e = 1.0f / (float)e;
    const float inv_sqrt_e = rsqrtf((float)e);

    float h0[8], h1[8], h2[8], h3[8], h4[8], h5[8], h6[8], h7[8], h8[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = tid + k * 256;
        if (i < e) {
            int ch = start + i;
            h0[k] = history[0 * wide + ch];
            h1[k] = history[1 * wide + ch];
            h2[k] = history[2 * wide + ch];
            h3[k] = history[3 * wide + ch];
            h4[k] = history[4 * wide + ch];
            h5[k] = history[5 * wide + ch];
            h6[k] = history[6 * wide + ch];
            h7[k] = history[7 * wide + ch];
            h8[k] = history[8 * wide + ch];
        } else {
            h0[k] = h1[k] = h2[k] = h3[k] = h4[k] = h5[k] = h6[k] = h7[k] = h8[k] = 0.0f;
        }
    }

    for (int b = 0; b < tn; b++) {
        const float *kp_b = key_proj + (size_t)b * (size_t)wide + start;
        const float *vp_b = val_proj + (size_t)b * (size_t)e;
        float *xh_b = xh + (size_t)b * (size_t)wide + start;

        float kv[8], qv[8], vv[8];
        float ks_t = 0.0f, qs_t = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int i = tid + k * 256;
            if (i < e) {
                float ki = kp_b[i], qi = xh_b[i];
                kv[k] = ki;
                qv[k] = qi;
                vv[k] = vp_b[i];
                ks_t += ki * ki;
                qs_t += qi * qi;
            } else {
                kv[k] = 0.0f;
                qv[k] = 0.0f;
                vv[k] = 0.0f;
            }
        }
        float ks_all, qs_all;
        ple4_sum256_pair(ks_t, qs_t, ws, tid, ks_all, qs_all);
        float kr = rsqrtf(ks_all * inv_e + eps);
        float qr = rsqrtf(qs_all * inv_e + eps);

        float dot_t = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int i = tid + k * 256;
            if (i < e) {
                float nk = kv[k] * kr * norms[start + i];
                float nq = qv[k] * qr * norms[wide + start + i];
                dot_t += nk * nq;
            }
        }
        float dot = ple4_sum256_one(dot_t, ws, tid) * inv_sqrt_e;
        float ad = fabsf(dot);
        float mag = sqrtf(ad < 1e-6f ? 1e-6f : ad);
        float smag = (dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f)) * mag;
        float gate = smag < -80.0f ? 0.0f : (smag > 80.0f ? 1.0f : 1.0f / (1.0f + expf(-smag)));

        float gv[8];
        float ss_t = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int i = tid + k * 256;
            if (i < e) {
                float g = vv[k] * gate;
                gv[k] = g;
                ss_t += g * g;
            } else {
                gv[k] = 0.0f;
            }
        }
        float cr = rsqrtf(ple4_sum256_one(ss_t, ws, tid) * inv_e + eps);

        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int i = tid + k * 256;
            if (i < e) {
                int ch = start + i;
                float normed = gv[k] * cr * norms[2 * wide + ch];
                const float *w = norms + 3 * wide + 4 * ch;
                float a = w[0] * h0[k] + w[1] * h3[k] + w[2] * h6[k] + w[3] * normed;
                float conv = a < -80.0f ? 0.0f : a / (1.0f + expf(-a));
                xh_b[i] += gv[k] + conv;
                h0[k] = h1[k]; h1[k] = h2[k]; h2[k] = h3[k];
                h3[k] = h4[k]; h4[k] = h5[k]; h5[k] = h6[k];
                h6[k] = h7[k]; h7[k] = h8[k]; h8[k] = normed;
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = tid + k * 256;
        if (i < e) {
            int ch = start + i;
            next[0 * wide + ch] = h0[k];
            next[1 * wide + ch] = h1[k];
            next[2 * wide + ch] = h2[k];
            next[3 * wide + ch] = h3[k];
            next[4 * wide + ch] = h4[k];
            next[5 * wide + ch] = h5[k];
            next[6 * wide + ch] = h6[k];
            next[7 * wide + ch] = h7[k];
            next[8 * wide + ch] = h8[k];
        }
    }
}
