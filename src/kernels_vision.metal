// Apple Metal / Apple M5 Metal 4 (mpp::tensor_ops) Vision Encoder Kernels
// Supports all four Tier-1 vision architectures:
//   1. inkling2_vision     (23L ViT, dim=1024, heads=16, hd=64,  ff=4096, patch=20, 2x2 merge -> 2304)
//   2. qwen4_moe_vision    (27L ViT, dim=1152, heads=16, hd=72,  ff=4304, patch=16, temporal=2, 2D RoPE + pos_emb, 2x2 merge -> 2048)
//   3. nemochonk (pixtral) (30L ViT, dim=2048, heads=16, hd=128, ff=6144 SwiGLU, RMSNorm, patch=14, 2D RoPE, 2x2 merge -> 3072)
//   4. muse_glimmer_vision (50L ViT, dim=1536, heads=16, hd=96,  ff=8960 GELU, patch=14, 3x window + 1x full attn, 2D RoPE + pos_emb, 2x2 merge)

#include <metal_stdlib>
#if defined(VISION_USE_MPP) && VISION_USE_MPP
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

static inline float vis_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

// Max abs error < 1.2e-7 across all finite float32 inputs
static inline float vis_erff(float x) {
    const float s = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = min(fabs(x), 4.0f);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
                       t * (-1.453152027f + t * 1.061405429f))));
    const float y = 1.0f - poly * exp(-ax * ax);
    return (fabs(x) >= 4.0f) ? s : (s * y);
}

// Activation modes:
//   0 = exact erf GELU
//   1 = tanh-approx GELU (PyTorch gelu_pytorch_tanh)
//   2 = QuickGELU (x * sigmoid(1.702 * x))
//   3 = SiLU (x * sigmoid(x))
//   4 = ReLU
//   5 = ReLU^2
static inline float vis_apply_act(float x, uint act) {
    switch (act) {
    case 0u:
        return 0.5f * x * (1.0f + vis_erff(x * 0.7071067811865475244f));
    case 1u: {
        float u = 0.79788456080286535588f * (x + 0.044715f * x * x * x);
        float e2 = exp(-2.0f * fabs(u));
        float th = ((u < 0.0f) ? -1.0f : 1.0f) * ((1.0f - e2) / (1.0f + e2));
        return 0.5f * x * (1.0f + th);
    }
    case 2u:
        return x / (1.0f + exp(-1.702f * x));
    case 3u:
        return x / (1.0f + exp(-x));
    case 4u:
        return max(x, 0.0f);
    case 5u: {
        float r = max(x, 0.0f);
        return r * r;
    }
    default:
        return x;
    }
}

static inline void vis_get_scale_min_k4(int j, device const uchar *q, thread uchar &d, thread uchar &m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = uchar((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = uchar((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

static inline ulong vis_row_bytes(uint w_type, uint n_in) {
    switch (w_type) {
    case 0u:  return ulong(n_in) * 4ul;               // T_F32
    case 1u:  return ulong(n_in) * 2ul;               // T_F16
    case 8u:  return ulong(n_in >> 5) * 34ul;         // T_Q8_0
    case 12u: return ulong(n_in >> 8) * 144ul;        // T_Q4_K
    case 13u: return ulong(n_in >> 8) * 176ul;        // T_Q5_K
    case 14u: return ulong(n_in >> 8) * 210ul;        // T_Q6_K
    case 30u: return ulong(n_in) * 2ul;               // T_BF16
    default:  return 0ul;
    }
}

// Decode 8 contiguous weights W[row, k0 + kk0 .. k0 + kk0 + 7] (k0 % 32 == 0, kk0 in {0, 8, 16, 24})
static inline void vis_deq_w8(device const uchar *wrow, uint w_type, uint n_in,
                              uint k0, uint kk0, threadgroup float *dst8) {
    switch (w_type) {
    case 0u: { // F32
        device const float *wf = (device const float *)wrow;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            uint col = k0 + kk0 + j;
            dst8[j] = (col < n_in) ? wf[col] : 0.0f;
        }
        break;
    }
    case 1u: { // F16
        device const half *wh = (device const half *)wrow;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            uint col = k0 + kk0 + j;
            dst8[j] = (col < n_in) ? float(wh[col]) : 0.0f;
        }
        break;
    }
    case 30u: { // BF16
        device const ushort *wb = (device const ushort *)wrow;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            uint col = k0 + kk0 + j;
            dst8[j] = (col < n_in) ? vis_bf16_to_f32(wb[col]) : 0.0f;
        }
        break;
    }
    case 8u: { // Q8_0 (k0 % 32 == 0)
        if (k0 >= n_in) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) dst8[j] = 0.0f;
            break;
        }
        device const uchar *blk = wrow + ulong(k0 >> 5) * 34ul;
        const float d = float(*(device const half *)blk);
        device const char *qs = (device const char *)(blk + 2 + kk0);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) dst8[j] = d * float(qs[j]);
        break;
    }
    case 12u: { // Q4_K
        if (k0 >= n_in) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) dst8[j] = 0.0f;
            break;
        }
        device const uchar *sb = wrow + ulong(k0 >> 8) * 144ul;
        const int ib = int((k0 >> 5) & 7u), jj = ib >> 1;
        const bool hi = (ib & 1) != 0;
        const float d = float(((device const half *)sb)[0]);
        const float dmin = float(((device const half *)sb)[1]);
        uchar sc = 0, mn = 0;
        vis_get_scale_min_k4(ib, sb + 4, sc, mn);
        const float ds = d * float(sc), ms = dmin * float(mn);
        device const uchar *qp = sb + 16 + jj * 32 + kk0;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            uchar q = hi ? (qp[j] >> 4) : (qp[j] & 0xFu);
            dst8[j] = fma(ds, float(q), -ms);
        }
        break;
    }
    case 13u: { // Q5_K
        if (k0 >= n_in) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) dst8[j] = 0.0f;
            break;
        }
        device const uchar *sb = wrow + ulong(k0 >> 8) * 176ul;
        const int ib = int((k0 >> 5) & 7u), jj = ib >> 1;
        const bool hi = (ib & 1) != 0;
        const uchar hm = uchar(1u << uint(ib));
        const float d = float(((device const half *)sb)[0]);
        const float dmin = float(((device const half *)sb)[1]);
        uchar sc = 0, mn = 0;
        vis_get_scale_min_k4(ib, sb + 4, sc, mn);
        const float ds = d * float(sc), ms = dmin * float(mn);
        device const uchar *qp = sb + 48 + jj * 32 + kk0;
        device const uchar *hp = sb + 16 + kk0;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            uchar q = (hi ? (qp[j] >> 4) : (qp[j] & 0xFu)) | ((hp[j] & hm) ? 16u : 0u);
            dst8[j] = fma(ds, float(q), -ms);
        }
        break;
    }
    case 14u: { // Q6_K
        if (k0 >= n_in) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) dst8[j] = 0.0f;
            break;
        }
        device const uchar *sb = wrow + ulong(k0 >> 8) * 210ul;
        const uint half_idx = (k0 >> 7) & 1u;
        const uint q_grp = (k0 & 127u) >> 5; // 0..3
        const float d = float(*(device const half *)(sb + 208));
        const float ds = d * float(char(sb[192 + half_idx * 8u + q_grp * 2u + (kk0 >> 4)]));
        device const uchar *qlp = sb + half_idx * 64u + (q_grp & 1u) * 32u + kk0;
        device const uchar *qhp = sb + 128u + half_idx * 32u + kk0;
        const uint qh_shift = 2u * q_grp;
        const bool hi = q_grp >= 2u;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            uint ql_v = hi ? uint(qlp[j] >> 4) : uint(qlp[j] & 0xFu);
            uint qh_v = (uint(qhp[j]) >> qh_shift) & 3u;
            dst8[j] = ds * float(int(ql_v | (qh_v << 4)) - 32);
        }
        break;
    }
    default:
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) dst8[j] = 0.0f;
        break;
    }
}

// =============================================================================
// 1. Universal FP32 Linear / GEMM: Y[N, n_out] = (accum ? Y : 0) + bias + w_scale * (X @ W^T)
//    Apple M5 Metal 4: pure FP32 32x32x32 mpp::tensor_ops::matmul2d
//    Metal 3 fallback: pure FP32 32x32x32 simdgroup_float8x8
// =============================================================================
struct vis_linear_args {
    uint N;
    uint n_in;
    uint n_out;
    uint x_stride;
    uint y_stride;
    uint w_type;
    uint has_bias;
    uint has_row_scale;
    uint accum;
    float w_scale;
};

kernel void k_vis_linear_f32(device const uchar *W         [[buffer(0)]],
                             device const float *X         [[buffer(1)]],
                             device const float *bias      [[buffer(2)]],
                             device const float *row_scale [[buffer(3)]],
                             device float       *Y         [[buffer(4)]],
                             constant vis_linear_args &a   [[buffer(5)]],
                             uint3  tgpig [[threadgroup_position_in_grid]],
                             ushort tiitg [[thread_index_in_threadgroup]],
                             ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u;
    threadgroup float tg_w[BM * BK];
    threadgroup float tg_x[BN * BK];

    const uint row0 = tgpig.x * BM;
    const uint col0 = tgpig.y * BN;
    if (row0 >= a.n_out || col0 >= a.N) return;

    const ulong rb = vis_row_bytes(a.w_type, a.n_in);
    const uint ld_r = uint(tiitg >> 2);         // 0..31
    const uint ld_k = uint(tiitg & 3u) * 8u;    // 0, 8, 16, 24

#if defined(VISION_USE_MPP) && VISION_USE_MPP
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            int(BN), int(BM), int(BK), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_f32;
    auto tA = tensor(tg_w, dextents<int32_t, 2>(int(BK), int(BM)));
    auto tB = tensor(tg_x, dextents<int32_t, 2>(int(BK), int(BN)));
    auto cAcc = mm_f32.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }
#else
    const uint sg_c = (uint(sgitg) >> 1) * 16u;
    const uint sg_r = (uint(sgitg) & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 2; ++ic)
        #pragma clang loop unroll(full)
        for (int ir = 0; ir < 2; ++ir)
            acc[ic][ir] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    for (uint k0 = 0u; k0 < a.n_in; k0 += BK) {
        threadgroup float *dstW = tg_w + ld_r * BK + ld_k;
        if (row0 + ld_r < a.n_out) {
            vis_deq_w8(W + ulong(row0 + ld_r) * rb, a.w_type, a.n_in, k0, ld_k, dstW);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) dstW[j] = 0.0f;
        }

        threadgroup float *dstX = tg_x + ld_r * BK + ld_k;
        if (col0 + ld_r < a.N) {
            device const float *xr = X + ulong(col0 + ld_r) * ulong(a.x_stride);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                uint col = k0 + ld_k + j;
                dstX[j] = (col < a.n_in) ? xr[col] : 0.0f;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) dstX[j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if defined(VISION_USE_MPP) && VISION_USE_MPP
        (void)sgitg;
        mm_f32.run(tB, tA, cAcc);
#else
        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_float8x8 mx[2], mw[2];
            simdgroup_load(mx[0], tg_x + (sg_c + 0u) * BK + ks, BK, ulong2(0, 0), false);
            simdgroup_load(mx[1], tg_x + (sg_c + 8u) * BK + ks, BK, ulong2(0, 0), false);
            simdgroup_load(mw[0], tg_w + (sg_r + 0u) * BK + ks, BK, ulong2(0, 0), true);
            simdgroup_load(mw[1], tg_w + (sg_r + 8u) * BK + ks, BK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], mx[0], mw[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], mx[0], mw[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], mx[1], mw[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], mx[1], mw[1], acc[1][1]);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage 32x32 output tile into tg_w[c * 32 + r] for coalesced bias/scale/residual store
#if defined(VISION_USE_MPP) && VISION_USE_MPP
    auto tOut = tensor(tg_w, dextents<int32_t, 2>(int(BM), int(BN)));
    cAcc.store(tOut);
#else
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 2; ++ic)
        #pragma clang loop unroll(full)
        for (int ir = 0; ir < 2; ++ir)
            simdgroup_store(acc[ic][ir], tg_w + (sg_c + uint(ic) * 8u) * BM + (sg_r + uint(ir) * 8u),
                            BM, ulong2(0, 0), false);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = uint(tiitg); idx < BN * BM; idx += 128u) {
        uint c = idx >> 5;
        uint r = idx & 31u;
        if (col0 + c < a.N && row0 + r < a.n_out) {
            float v = tg_w[c * BM + r] * a.w_scale;
            if (a.has_bias) v += bias[row0 + r];
            if (a.has_row_scale) v *= row_scale[row0 + r];
            device float *ydst = Y + ulong(col0 + c) * ulong(a.y_stride) + ulong(row0 + r);
            if (a.accum) {
                if (v != 0.0f) *ydst += v;
            } else {
                *ydst = v;
            }
        }
    }
}

// =============================================================================
// 1b. Transposed FP32 Linear Backward-X GEMM (Vision LoRA --train-gpu):
//     dX[N, n_in] = dY[N, n_out] @ W[n_out, n_in]
//     Apple M5 Metal 4: pure FP32 32x32x32 mpp::tensor_ops::matmul2d
//     Metal 3 fallback: pure FP32 32x32x32 simdgroup_float8x8
// =============================================================================
kernel void k_vis_linear_bwd_x_f32(device const uchar *W       [[buffer(0)]],
                                   device const float *dY      [[buffer(1)]],
                                   device float       *dX      [[buffer(2)]],
                                   constant vis_linear_args &a [[buffer(3)]],
                                   uint3  tgpig [[threadgroup_position_in_grid]],
                                   ushort tiitg [[thread_index_in_threadgroup]],
                                   ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 32u, BN = 32u, BO = 32u;
    threadgroup float tg_w[BO * BM];
    threadgroup float tg_dy[BN * BO];

    const uint k0 = tgpig.x * BM;
    const uint n0 = tgpig.y * BN;
    if (k0 >= a.n_in || n0 >= a.N) return;

    const ulong rb = vis_row_bytes(a.w_type, a.n_in);
    const uint ld_r = uint(tiitg >> 2);         // 0..31
    const uint ld_c = uint(tiitg & 3u) * 8u;    // 0, 8, 16, 24

#if defined(VISION_USE_MPP) && VISION_USE_MPP
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            int(BN), int(BM), int(BO), false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_bwd;
    auto tDY  = tensor(tg_dy, dextents<int32_t, 2>(int(BO), int(BN)));
    auto tW   = tensor(tg_w,  dextents<int32_t, 2>(int(BM), int(BO)));
    auto cAcc = mm_bwd.get_destination_cooperative_tensor<decltype(tDY), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }
#else
    const uint sg_c = (uint(sgitg) >> 1) * 16u;
    const uint sg_r = (uint(sgitg) & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 2; ++ic)
        #pragma clang loop unroll(full)
        for (int ir = 0; ir < 2; ++ir)
            acc[ic][ir] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    for (uint o0 = 0u; o0 < a.n_out; o0 += BO) {
        threadgroup float *dstW = tg_w + ld_r * BM + ld_c;
        if (o0 + ld_r < a.n_out) {
            vis_deq_w8(W + ulong(o0 + ld_r) * rb, a.w_type, a.n_in, k0, ld_c, dstW);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) dstW[j] = 0.0f;
        }

        threadgroup float *dstDY = tg_dy + ld_r * BO + ld_c;
        if (n0 + ld_r < a.N) {
            device const float *dyr = dY + ulong(n0 + ld_r) * ulong(a.y_stride);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                uint ocol = o0 + ld_c + j;
                dstDY[j] = (ocol < a.n_out) ? dyr[ocol] : 0.0f;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) dstDY[j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if defined(VISION_USE_MPP) && VISION_USE_MPP
        (void)sgitg;
        mm_bwd.run(tDY, tW, cAcc);
#else
        #pragma clang loop unroll(full)
        for (uint os = 0u; os < BO; os += 8u) {
            simdgroup_float8x8 mdy[2], mw[2];
            simdgroup_load(mdy[0], tg_dy + (sg_c + 0u) * BO + os, BO, ulong2(0, 0), false);
            simdgroup_load(mdy[1], tg_dy + (sg_c + 8u) * BO + os, BO, ulong2(0, 0), false);
            simdgroup_load(mw[0],  tg_w  + os * BM + (sg_r + 0u), BM, ulong2(0, 0), false);
            simdgroup_load(mw[1],  tg_w  + os * BM + (sg_r + 8u), BM, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(acc[0][0], mdy[0], mw[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], mdy[0], mw[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], mdy[1], mw[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], mdy[1], mw[1], acc[1][1]);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if defined(VISION_USE_MPP) && VISION_USE_MPP
    auto tOut = tensor(tg_w, dextents<int32_t, 2>(int(BM), int(BN)));
    cAcc.store(tOut);
#else
    #pragma clang loop unroll(full)
    for (int ic = 0; ic < 2; ++ic)
        #pragma clang loop unroll(full)
        for (int ir = 0; ir < 2; ++ir)
            simdgroup_store(acc[ic][ir], tg_w + (sg_c + uint(ic) * 8u) * BM + (sg_r + uint(ir) * 8u),
                            BM, ulong2(0, 0), false);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = uint(tiitg); idx < BN * BM; idx += 128u) {
        uint c = idx >> 5;
        uint r = idx & 31u;
        if (n0 + c < a.N && k0 + r < a.n_in) {
            dX[ulong(n0 + c) * ulong(a.x_stride) + ulong(k0 + r)] = tg_w[c * BM + r];
        }
    }
}

// =============================================================================
// 2. Bidirectional / Multi-Image / Windowed Vision FlashAttention (hd <= 128)
//    Supports hd in {64, 72, 96, 128} (any 1 <= hd <= 128), separate or fused QKV,
//    segment/window IDs (seg_id[q] == seg_id[k]), and per-token [seg_lo, seg_hi) bounds.
// =============================================================================
struct vis_fa_args {
    uint N;
    uint heads;
    uint kv_heads;
    uint hd;
    uint q_row_stride;
    uint kv_row_stride;
    uint out_row_stride;
    uint q_head_stride;
    uint kv_head_stride;
    uint q_off;
    uint k_off;
    uint v_off;
    uint has_seg;
    uint has_bounds;
    uint has_mask;
    uint mask_stride;
    float scale;
};

kernel void k_vis_flash_attn(device const float *q_all      [[buffer(0)]],
                             device const float *k_all      [[buffer(1)]],
                             device const float *v_all      [[buffer(2)]],
                             device const int   *seg_id     [[buffer(3)]],
                             device const int2  *seg_bounds [[buffer(4)]],
                             device const float *attn_mask  [[buffer(5)]],
                             device float       *out_all    [[buffer(6)]],
                             constant vis_fa_args &a        [[buffer(7)]],
                             uint3  tgpig [[threadgroup_position_in_grid]],
                             ushort tiisg [[thread_index_in_simdgroup]],
                             ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int Q = 32, C = 32, DK = 32, NSG = 4, NQ = Q / NSG;
    const uint h = tgpig.x;
    const int c0 = int(tgpig.y) * Q;
    if (h >= a.heads || c0 >= int(a.N) || a.hd == 0u || a.hd > 128u) return;

    const int nq = min(Q, int(a.N) - c0);
    const uint kv_h = h / (a.heads / a.kv_heads);
    const ushort tiitg = sgitg * 32u + tiisg;
    const int n_dk = int((a.hd + uint(DK) - 1u) / uint(DK)); // 1..4

    int tb_lo = 0, tb_hi = int(a.N);
    if (a.has_bounds) {
        threadgroup int tg_minmax[2];
        if (tiitg == 0u) {
            int lo = int(a.N), hi = 0;
            for (int j = 0; j < nq; ++j) {
                int2 bnd = seg_bounds[c0 + j];
                lo = min(lo, max(0, bnd.x));
                hi = max(hi, min(int(a.N), bnd.y));
            }
            tg_minmax[0] = (lo < hi) ? ((lo / C) * C) : 0;
            tg_minmax[1] = (lo < hi) ? hi : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tb_lo = tg_minmax[0];
        tb_hi = tg_minmax[1];
    }

#if defined(VISION_USE_MPP) && VISION_USE_MPP
    threadgroup float tg_a[Q * DK];
    threadgroup float tg_b[C * DK];
    threadgroup float tg_s[Q * C];
    threadgroup float tg_r[Q];
    threadgroup int   tg_rescaled[1];

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DK, C, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tA  = tensor(tg_a, dextents<int32_t, 2>(DK, Q));
    auto tB  = tensor(tg_b, dextents<int32_t, 2>(DK, C));
    auto tS  = tensor(tg_s, dextents<int32_t, 2>(C,  Q));
    auto tP  = tensor(tg_a, dextents<int32_t, 2>(C,  Q));
    auto tV  = tensor(tg_b, dextents<int32_t, 2>(DK, C));

    auto co0 = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto co1 = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto co2 = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto co3 = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < co0.get_capacity(); ++i) {
        if (co0.is_valid_element(i)) co0[i] = 0.0f;
        if (co1.is_valid_element(i)) co1[i] = 0.0f;
        if (co2.is_valid_element(i)) co2[i] = 0.0f;
        if (co3.is_valid_element(i)) co3[i] = 0.0f;
    }

    float M[NQ], S[NQ];
    int q_seg[NQ];
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NQ; ++jj) {
        int j = jj * NSG + int(sgitg);
        M[jj] = -INFINITY;
        S[jj] = 0.0f;
        q_seg[jj] = (a.has_seg && j < nq) ? seg_id[c0 + j] : 0;
    }

    if (tiitg == 0u) tg_rescaled[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int iter = 0;
    for (int tb = tb_lo; tb < tb_hi; tb += C) {
        ++iter;
        auto cS = mm_qk.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < cS.get_capacity(); ++i)
            if (cS.is_valid_element(i)) cS[i] = 0.0f;

        for (int db = 0; db < n_dk; ++db) {
            const uint d0 = uint(db * DK);
            for (uint idx = uint(tiitg); idx < uint(Q * DK); idx += 128u) {
                int r = int(idx >> 5);
                uint d = d0 + (idx & 31u);
                if (r < nq && d < a.hd) {
                    tg_a[idx] = q_all[ulong(c0 + r) * ulong(a.q_row_stride) + ulong(a.q_off) +
                                      ulong(h) * ulong(a.q_head_stride) + ulong(d)];
                } else {
                    tg_a[idx] = 0.0f;
                }
                int kr = tb + r;
                if (kr < int(a.N) && d < a.hd) {
                    tg_b[idx] = k_all[ulong(kr) * ulong(a.kv_row_stride) + ulong(a.k_off) +
                                      ulong(kv_h) * ulong(a.kv_head_stride) + ulong(d)];
                } else {
                    tg_b[idx] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm_qk.run(tA, tB, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int kv_t = tb + int(tiisg);
        const bool kv_valid = (kv_t < int(a.N));
        const int kv_seg = (a.has_seg && kv_valid) ? seg_id[kv_t] : 0;

        #pragma clang loop unroll(full)
        for (int jj = 0; jj < NQ; ++jj) {
            const int j = jj * NSG + int(sgitg);
            float s = -INFINITY;
            if (j < nq && kv_valid && (!a.has_seg || q_seg[jj] == kv_seg)) {
                s = tg_s[j * C + int(tiisg)] * a.scale;
                if (a.has_mask)
                    s += attn_mask[ulong(c0 + j) * ulong(a.mask_stride) + ulong(kv_t)];
            }
            float m_tile = simd_max(s);
            float m_new = max(M[jj], m_tile);
            float ms = 1.0f;
            if (m_new > M[jj]) {
                ms = (M[jj] == -INFINITY) ? 0.0f : exp(M[jj] - m_new);
                M[jj] = m_new;
                if (tiisg == 0u) tg_rescaled[0] = iter;
            }
            float p = (s == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(s - m_new);
            tg_a[j * C + int(tiisg)] = p;
            S[jj] = S[jj] * ms + simd_sum(p);
            if (tiisg == 0u) tg_r[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tg_rescaled[0] == iter) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < co0.get_capacity(); ++i) {
                if (co0.is_valid_element(i)) co0[i] *= tg_r[co0.get_multidimensional_index(i)[1]];
            }
            if (n_dk > 1) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < co1.get_capacity(); ++i)
                    if (co1.is_valid_element(i)) co1[i] *= tg_r[co1.get_multidimensional_index(i)[1]];
            }
            if (n_dk > 2) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < co2.get_capacity(); ++i)
                    if (co2.is_valid_element(i)) co2[i] *= tg_r[co2.get_multidimensional_index(i)[1]];
            }
            if (n_dk > 3) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < co3.get_capacity(); ++i)
                    if (co3.is_valid_element(i)) co3[i] *= tg_r[co3.get_multidimensional_index(i)[1]];
            }
        }

        for (int db = 0; db < n_dk; ++db) {
            const uint d0 = uint(db * DK);
            for (uint idx = uint(tiitg); idx < uint(C * DK); idx += 128u) {
                int kr = tb + int(idx >> 5);
                uint d = d0 + (idx & 31u);
                if (kr < int(a.N) && d < a.hd) {
                    tg_b[idx] = v_all[ulong(kr) * ulong(a.kv_row_stride) + ulong(a.v_off) +
                                      ulong(kv_h) * ulong(a.kv_head_stride) + ulong(d)];
                } else {
                    tg_b[idx] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (db == 0)      mm_pv.run(tP, tV, co0);
            else if (db == 1) mm_pv.run(tP, tV, co1);
            else if (db == 2) mm_pv.run(tP, tV, co2);
            else              mm_pv.run(tP, tV, co3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NQ; ++jj) {
        int j = jj * NSG + int(sgitg);
        if (tiisg == 0u) tg_r[j] = (S[jj] > 0.0f) ? (1.0f / S[jj]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int db = 0; db < n_dk; ++db) {
        const uint d0 = uint(db * DK);
        auto tOut = tensor(tg_b, dextents<int32_t, 2>(DK, Q));
        if (db == 0)      co0.store(tOut);
        else if (db == 1) co1.store(tOut);
        else if (db == 2) co2.store(tOut);
        else              co3.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = uint(tiitg); idx < uint(Q * DK); idx += 128u) {
            int r = int(idx >> 5);
            uint d = d0 + (idx & 31u);
            if (r < nq && d < a.hd) {
                out_all[ulong(c0 + r) * ulong(a.out_row_stride) + ulong(h) * ulong(a.hd) + ulong(d)] =
                    tg_b[idx] * tg_r[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    // Metal 3 simdgroup-parallel FP32 online-softmax FlashAttention fallback
    for (int j = int(sgitg); j < nq; j += NSG) {
        const int qt = c0 + j;
        const int qseg = a.has_seg ? seg_id[qt] : 0;
        device const float *qr = q_all + ulong(qt) * ulong(a.q_row_stride) + ulong(a.q_off) +
                                 ulong(h) * ulong(a.q_head_stride);
        float qv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float ov[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            uint d = uint(c * 32) + uint(tiisg);
            if (d < a.hd) qv[c] = qr[d];
        }
        float m_cur = -INFINITY, s_cur = 0.0f;
        int klo = tb_lo, khi = tb_hi;
        if (a.has_bounds) {
            int2 bnd = seg_bounds[qt];
            klo = max(0, bnd.x);
            khi = min(int(a.N), bnd.y);
        }
        for (int kt = klo; kt < khi; ++kt) {
            if (a.has_seg && seg_id[kt] != qseg) continue;
            device const float *kr = k_all + ulong(kt) * ulong(a.kv_row_stride) + ulong(a.k_off) +
                                     ulong(kv_h) * ulong(a.kv_head_stride);
            float dot = 0.0f;
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                uint d = uint(c * 32) + uint(tiisg);
                if (d < a.hd) dot = fma(qv[c], kr[d], dot);
            }
            float sc = simd_sum(dot) * a.scale;
            if (a.has_mask) sc += attn_mask[ulong(qt) * ulong(a.mask_stride) + ulong(kt)];
            float m_new = max(m_cur, sc);
            float ms = (m_cur == -INFINITY) ? 0.0f : exp(m_cur - m_new);
            float p = exp(sc - m_new);
            m_cur = m_new;
            s_cur = s_cur * ms + p;
            device const float *vr = v_all + ulong(kt) * ulong(a.kv_row_stride) + ulong(a.v_off) +
                                     ulong(kv_h) * ulong(a.kv_head_stride);
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                uint d = uint(c * 32) + uint(tiisg);
                if (d < a.hd) ov[c] = fma(p, vr[d], ov[c] * ms);
            }
        }
        float inv_s = (s_cur > 0.0f) ? (1.0f / s_cur) : 0.0f;
        device float *odst = out_all + ulong(qt) * ulong(a.out_row_stride) + ulong(h) * ulong(a.hd);
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            uint d = uint(c * 32) + uint(tiisg);
            if (d < a.hd) odst[d] = ov[c] * inv_s;
        }
    }
#endif
}

// =============================================================================
// 3. LayerNorm, RMSNorm & Per-Head QK-Norm
// =============================================================================
struct vis_norm_args {
    uint N;
    uint C;
    uint in_stride;
    uint out_stride;
    uint has_weight;
    uint has_bias;
    uint is_rms;
    float eps;
};

kernel void k_vis_norm_f32(device const float *x_in   [[buffer(0)]],
                           device const float *w      [[buffer(1)]],
                           device const float *b      [[buffer(2)]],
                           device float       *x_out  [[buffer(3)]],
                           constant vis_norm_args &a  [[buffer(4)]],
                           uint3  tgpig [[threadgroup_position_in_grid]],
                           ushort tiitg [[thread_index_in_threadgroup]],
                           ushort tiisg [[thread_index_in_simdgroup]],
                           ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_w[8];
    threadgroup float sm_mean, sm_inv;
    const uint row = tgpig.x;
    if (row >= a.N || a.C == 0u) return;

    device const float *xi = x_in + ulong(row) * ulong(a.in_stride);
    device float *xo = x_out + ulong(row) * ulong(a.out_stride);

    float mean = 0.0f;
    if (!a.is_rms) {
        float s1 = 0.0f;
        for (uint c = uint(tiitg); c < a.C; c += 256u) s1 += xi[c];
        s1 = simd_sum(s1);
        if (tiisg == 0u) sm_w[sgitg] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            float tot = simd_sum(tiisg < 8u ? sm_w[tiisg] : 0.0f);
            if (tiisg == 0u) sm_mean = tot / float(a.C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean = sm_mean;
    }

    float s2 = 0.0f;
    for (uint c = uint(tiitg); c < a.C; c += 256u) {
        float df = xi[c] - mean;
        s2 = fma(df, df, s2);
    }
    s2 = simd_sum(s2);
    if (tiisg == 0u) sm_w[sgitg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        float tot = simd_sum(tiisg < 8u ? sm_w[tiisg] : 0.0f);
        if (tiisg == 0u) sm_inv = rsqrt(tot / float(a.C) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm_inv;

    for (uint c = uint(tiitg); c < a.C; c += 256u) {
        float v = (xi[c] - mean) * inv;
        if (a.has_weight) v *= w[c];
        if (a.has_bias) v += b[c];
        xo[c] = v;
    }
}

struct vis_head_norm_args {
    uint N;
    uint heads;
    uint hd;
    uint row_stride;
    uint head_stride;
    uint base_off;
    uint shared_w;   // 1: w/b has length hd; 0: w/b has length heads * hd
    uint has_bias;
    uint is_rms;
    float eps;
};

kernel void k_vis_head_norm_f32(device float       *x     [[buffer(0)]],
                                device const float *w     [[buffer(1)]],
                                device const float *b     [[buffer(2)]],
                                constant vis_head_norm_args &a [[buffer(3)]],
                                uint3  tgpig [[threadgroup_position_in_grid]],
                                ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x, t = tgpig.y;
    if (h >= a.heads || t >= a.N || a.hd == 0u || a.hd > 128u) return;
    device float *xh = x + ulong(t) * ulong(a.row_stride) + ulong(a.base_off) + ulong(h) * ulong(a.head_stride);
    const uint woff = a.shared_w ? 0u : (h * a.hd);

    float mean = 0.0f;
    if (!a.is_rms) {
        float s1 = 0.0f;
        for (uint d = uint(tiisg); d < a.hd; d += 32u) s1 += xh[d];
        mean = simd_sum(s1) / float(a.hd);
    }
    float s2 = 0.0f;
    for (uint d = uint(tiisg); d < a.hd; d += 32u) {
        float df = xh[d] - mean;
        s2 = fma(df, df, s2);
    }
    float inv = rsqrt(simd_sum(s2) / float(a.hd) + a.eps);
    for (uint d = uint(tiisg); d < a.hd; d += 32u) {
        float v = ((xh[d] - mean) * inv) * w[woff + d];
        if (a.has_bias) v += b[woff + d];
        xh[d] = v;
    }
}

// =============================================================================
// 4. Universal 2D/3D Vision RoPE (in-place on separate Q/K or fused QKV)
//    rot_map[d] == 0: unrotated pass-through
//    rot_map[d] >  0: p = rot_map[d] - 1; out[d] = x[d]*cos[t,d] + x[p]*sin[t,d]
//    rot_map[d] <  0: p = -rot_map[d] - 1; out[d] = x[d]*cos[t,d] - x[p]*sin[t,d]
// =============================================================================
struct vis_rope_args {
    uint N;
    uint heads;
    uint hd;
    uint row_stride;
    uint head_stride;
    uint base_off;
};

kernel void k_vis_rope_2d(device float       *x       [[buffer(0)]],
                          device const float *cos_tab [[buffer(1)]],
                          device const float *sin_tab [[buffer(2)]],
                          device const int   *rot_map [[buffer(3)]],
                          constant vis_rope_args &a   [[buffer(4)]],
                          uint3  tgpig [[threadgroup_position_in_grid]],
                          ushort tiitg [[thread_index_in_threadgroup]]) {
    threadgroup float sm_x[128];
    const uint h = tgpig.x, t = tgpig.y;
    if (h >= a.heads || t >= a.N || a.hd == 0u || a.hd > 128u) return;

    device float *xh = x + ulong(t) * ulong(a.row_stride) + ulong(a.base_off) + ulong(h) * ulong(a.head_stride);
    device const float *ct = cos_tab + ulong(t) * ulong(a.hd);
    device const float *st = sin_tab + ulong(t) * ulong(a.hd);

    for (uint d = uint(tiitg); d < a.hd; d += 128u) sm_x[d] = xh[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = uint(tiitg); d < a.hd; d += 128u) {
        int rm = rot_map[d];
        if (rm > 0) {
            xh[d] = fma(sm_x[d], ct[d], sm_x[rm - 1] * st[d]);
        } else if (rm < 0) {
            xh[d] = fma(sm_x[d], ct[d], -sm_x[(-rm) - 1] * st[d]);
        }
    }
}

// =============================================================================
// 5. Unary & Gated Activations (GELU-erf, GELU-tanh, QuickGELU, SiLU, SwiGLU, GeGLU)
// =============================================================================
kernel void k_vis_act_unary(device const float *x_in  [[buffer(0)]],
                            device float       *y_out [[buffer(1)]],
                            constant uint      &n     [[buffer(2)]],
                            constant uint      &act   [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < n) y_out[gid] = vis_apply_act(x_in[gid], act);
}

struct vis_gated_args {
    uint N;
    uint D;
    uint gate_stride;
    uint up_stride;
    uint gate_off;
    uint up_off;
    uint elem_step; // 1 for separate/chunked [gate | up], 2 for interleaved [g0, u0, g1, u1]
    uint act;
};

kernel void k_vis_act_gated(device const float *gate_in [[buffer(0)]],
                            device const float *up_in   [[buffer(1)]],
                            device float       *y_out   [[buffer(2)]],
                            constant vis_gated_args &a  [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= a.D || t >= a.N) return;
    float g = gate_in[ulong(t) * ulong(a.gate_stride) + ulong(a.gate_off) + ulong(d * a.elem_step)];
    float u = up_in[ulong(t) * ulong(a.up_stride) + ulong(a.up_off) + ulong(d * a.elem_step)];
    y_out[ulong(t) * ulong(a.D) + ulong(d)] = vis_apply_act(g, a.act) * u;
}

// =============================================================================
// 6. Patch Extraction (2D/3D im2col), Position Embedding Add/Interp, 2x2 Merger & Window Partition
// =============================================================================
struct vis_im2col_args {
    uint C_in;        // e.g. 3
    uint T_frames;    // 1 for 2D image, >=1 for Qwen4 temporal frames
    uint H_img;
    uint W_img;
    uint pT;          // 1 for 2D Conv2d, 2 for Qwen4 temporal Conv3d
    uint pH;
    uint pW;
    uint merge_order; // 0: raster (t, py, px); 1: 2x2 merged block order (t, py/2, px/2, py%2, px%2)
};

kernel void k_vis_im2col_patch(device const float *img_cthw [[buffer(0)]], // [C_in, T_frames, H_img, W_img] or [T_frames, C_in, H_img, W_img] via t_first
                               device float       *patches  [[buffer(1)]], // [N_patches, C_in * pT * pH * pW]
                               constant vis_im2col_args &a  [[buffer(2)]],
                               constant uint      &t_first  [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint gt = a.T_frames / a.pT;
    const uint gh = a.H_img / a.pH;
    const uint gw = a.W_img / a.pW;
    const uint n_patches = gt * gh * gw;
    const uint patch_dim = a.C_in * a.pT * a.pH * a.pW;
    const uint k = gid.x, pidx = gid.y;
    if (k >= patch_dim || pidx >= n_patches) return;

    const uint spatial_per_t = gh * gw;
    const uint pt = pidx / spatial_per_t;
    const uint rem_s = pidx % spatial_per_t;
    uint py = 0u, px = 0u;
    if (a.merge_order != 0u && (gh & 1u) == 0u && (gw & 1u) == 0u) {
        uint mw = gw >> 1;
        uint blk = rem_s >> 2;
        uint sub = rem_s & 3u;
        py = (blk / mw) * 2u + (sub >> 1);
        px = (blk % mw) * 2u + (sub & 1u);
    } else {
        py = rem_s / gw;
        px = rem_s % gw;
    }

    // Weight layout [out_c, C_in, pT, pH, pW] flattened -> k = ((c * pT + dt) * pH + dy) * pW + dx
    uint tmp = k;
    const uint dx = tmp % a.pW; tmp /= a.pW;
    const uint dy = tmp % a.pH; tmp /= a.pH;
    const uint dt = tmp % a.pT; tmp /= a.pT;
    const uint c  = tmp;

    const uint tf = pt * a.pT + dt;
    const uint yf = py * a.pH + dy;
    const uint xf = px * a.pW + dx;
    ulong src_idx = t_first
        ? (((ulong(tf) * ulong(a.C_in) + ulong(c)) * ulong(a.H_img) + ulong(yf)) * ulong(a.W_img) + ulong(xf))
        : (((ulong(c) * ulong(a.T_frames) + ulong(tf)) * ulong(a.H_img) + ulong(yf)) * ulong(a.W_img) + ulong(xf));
    patches[ulong(pidx) * ulong(patch_dim) + ulong(k)] = img_cthw[src_idx];
}

struct vis_pos2d_args {
    uint gh;
    uint gw;
    uint D;
    uint base_h;
    uint base_w;
    uint align_corners;  // 0: half-pixel ((i+0.5)*base/dst - 0.5), 1: align_corners (i*(base-1)/(dst-1))
    uint merge_order;    // 0: raster, 1: 2x2 merged block order
    uint zero_pad;       // 1: zero out-of-bounds taps (F.grid_sample padding_mode="zeros")
    uint muse_swap_grid; // 1: Muse-1.5 grid_thw[:, [0, 2, 1]] (idx/gh over gw, idx%gh over gh)
};

kernel void k_vis_add_pos_emb_2d(device float       *x       [[buffer(0)]],
                                 device const float *pos_emb [[buffer(1)]],
                                 constant vis_pos2d_args &a  [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, idx = gid.y;
    const uint n_spatial = a.gh * a.gw;
    if (d >= a.D || idx >= n_spatial) return;

    uint py = 0u, px = 0u;
    uint size_y = a.gh, size_x = a.gw;
    if (a.muse_swap_grid != 0u) {
        py = idx / a.gh;
        px = idx % a.gh;
        size_y = a.gw;
        size_x = a.gh;
    } else if (a.merge_order != 0u && (a.gh & 1u) == 0u && (a.gw & 1u) == 0u) {
        uint mw = a.gw >> 1;
        uint blk = idx >> 2;
        uint sub = idx & 3u;
        py = (blk / mw) * 2u + (sub >> 1);
        px = (blk % mw) * 2u + (sub & 1u);
    } else {
        py = idx / a.gw;
        px = idx % a.gw;
    }

    float pv = 0.0f;
    if (size_y == a.base_h && size_x == a.base_w && a.zero_pad == 0u) {
        pv = pos_emb[(ulong(py) * ulong(a.base_w) + ulong(px)) * ulong(a.D) + ulong(d)];
    } else {
        float fy = (a.align_corners && size_y > 1u)
                 ? (float(py) * float(a.base_h - 1u) / float(size_y - 1u))
                 : ((float(py) + 0.5f) * float(a.base_h) / float(size_y) - 0.5f);
        float fx = (a.align_corners && size_x > 1u)
                 ? (float(px) * float(a.base_w - 1u) / float(size_x - 1u))
                 : ((float(px) + 0.5f) * float(a.base_w) / float(size_x) - 0.5f);
        float fl_y = floor(fy), fl_x = floor(fx);
        int by = int(fl_y), bx = int(fl_x);
        int ry0 = by, ry1 = by + 1;
        int rx0 = bx, rx1 = bx + 1;
        uint y0 = uint(clamp(ry0, 0, int(a.base_h) - 1));
        uint y1 = uint(clamp(ry1, 0, int(a.base_h) - 1));
        uint x0 = uint(clamp(rx0, 0, int(a.base_w) - 1));
        uint x1 = uint(clamp(rx1, 0, int(a.base_w) - 1));
        float wy1 = fy - fl_y, wy0 = 1.0f - wy1;
        float wx1 = fx - fl_x, wx0 = 1.0f - wx1;
        if (a.zero_pad != 0u) {
            if (ry0 < 0 || ry0 >= int(a.base_h)) wy0 = 0.0f;
            if (ry1 < 0 || ry1 >= int(a.base_h)) wy1 = 0.0f;
            if (rx0 < 0 || rx0 >= int(a.base_w)) wx0 = 0.0f;
            if (rx1 < 0 || rx1 >= int(a.base_w)) wx1 = 0.0f;
        }
        float v00 = pos_emb[(ulong(y0) * ulong(a.base_w) + ulong(x0)) * ulong(a.D) + ulong(d)];
        float v01 = pos_emb[(ulong(y0) * ulong(a.base_w) + ulong(x1)) * ulong(a.D) + ulong(d)];
        float v10 = pos_emb[(ulong(y1) * ulong(a.base_w) + ulong(x0)) * ulong(a.D) + ulong(d)];
        float v11 = pos_emb[(ulong(y1) * ulong(a.base_w) + ulong(x1)) * ulong(a.D) + ulong(d)];
        pv = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
    }
    x[ulong(idx) * ulong(a.D) + ulong(d)] += pv;
}

// Rearranges raster [gt, gh, gw, D] -> [gt * (gh/m) * (gw/m), m * m * D] (default m=2 -> 2x2 merge)
// c_outer:
//   0: [dy, dx, D] (standard row-major subpatch * hidden)
//   1: [D, dy, dx] (PyTorch nn.Unfold layout, e.g. Pixtral / Mistral3PatchMerger)
//   2: [dx, dy, D]
//   3: [D, dx, dy]
struct vis_merge_args {
    uint gt;
    uint gh;
    uint gw;
    uint D;
    uint m;
    uint c_outer;
};

kernel void k_vis_spatial_merge(device const float *x_in  [[buffer(0)]],
                                device float       *y_out [[buffer(1)]],
                                constant vis_merge_args &a [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    const uint mh = a.gh / a.m, mw = a.gw / a.m;
    const uint m2 = a.m * a.m;
    const uint out_tokens = a.gt * mh * mw;
    const uint out_dim = m2 * a.D;
    const uint od = gid.x, ot = gid.y;
    if (od >= out_dim || ot >= out_tokens) return;

    const uint pt = ot / (mh * mw);
    const uint rem = ot % (mh * mw);
    const uint my = rem / mw, mx = rem % mw;
    uint sub = 0u, d = 0u;
    if ((a.c_outer & 1u) == 0u) {
        sub = od / a.D;
        d   = od % a.D;
    } else {
        d   = od / m2;
        sub = od % m2;
    }
    const uint dy = ((a.c_outer & 2u) == 0u) ? (sub / a.m) : (sub % a.m);
    const uint dx = ((a.c_outer & 2u) == 0u) ? (sub % a.m) : (sub / a.m);
    const uint sy = my * a.m + dy, sx = mx * a.m + dx;
    const ulong sidx = ((ulong(pt) * ulong(a.gh) + ulong(sy)) * ulong(a.gw) + ulong(sx)) * ulong(a.D) + ulong(d);
    y_out[ulong(ot) * ulong(out_dim) + ulong(od)] = x_in[sidx];
}

// Window partition / unpartition for 2D windowed ViT blocks (e.g. muse_glimmer_vision 3x window + 1x full)
struct vis_win_args {
    uint gh;
    uint gw;
    uint D;
    uint win;
    uint nwh;
    uint nww;
};

kernel void k_vis_window_partition(device const float *x_raster [[buffer(0)]],
                                   device float       *x_win    [[buffer(1)]],
                                   constant vis_win_args &a     [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, wtok = gid.y;
    const uint total_wtok = a.nwh * a.nww * a.win * a.win;
    if (d >= a.D || wtok >= total_wtok) return;

    const uint warea = a.win * a.win;
    const uint wid = wtok / warea, sub = wtok % warea;
    const uint wy = wid / a.nww, wx = wid % a.nww;
    const uint sy = wy * a.win + (sub / a.win), sx = wx * a.win + (sub % a.win);
    float v = (sy < a.gh && sx < a.gw)
            ? x_raster[(ulong(sy) * ulong(a.gw) + ulong(sx)) * ulong(a.D) + ulong(d)]
            : 0.0f;
    x_win[ulong(wtok) * ulong(a.D) + ulong(d)] = v;
}

kernel void k_vis_window_unpartition(device const float *x_win    [[buffer(0)]],
                                     device float       *x_raster [[buffer(1)]],
                                     constant vis_win_args &a     [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, rtok = gid.y;
    const uint total_rtok = a.gh * a.gw;
    if (d >= a.D || rtok >= total_rtok) return;

    const uint sy = rtok / a.gw, sx = rtok % a.gw;
    const uint wy = sy / a.win, wx = sx / a.win;
    const uint dy = sy % a.win, dx = sx % a.win;
    const uint wtok = ((wy * a.nww + wx) * a.win + dy) * a.win + dx;
    x_raster[ulong(rtok) * ulong(a.D) + ulong(d)] = x_win[ulong(wtok) * ulong(a.D) + ulong(d)];
}

kernel void k_vis_add_inplace(device float       *dst [[buffer(0)]],
                              device const float *src [[buffer(1)]],
                              constant uint      &n   [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] += src[gid];
}

kernel void k_vis_copy_f32(device const float *src [[buffer(0)]],
                           device float       *dst [[buffer(1)]],
                           constant uint      &n   [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}
