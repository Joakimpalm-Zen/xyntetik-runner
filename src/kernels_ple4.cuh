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
