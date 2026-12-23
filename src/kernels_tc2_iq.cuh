#ifndef RUNNER_KERNELS_TC2_IQ_CUH
#define RUNNER_KERNELS_TC2_IQ_CUH
// Shared by kernels.cu (compute_75) and kernels_sm80.cu (compute_80), moved
// out of kernels.cu verbatim. Includers define uchar, ushort16, uint and
// ulong64 and include cuda_fp16.h first.

// The codebook i-quants keep their TC stagers (tc_stage_*, one 64-element
// segment from global into shared, the same per-element values): no raw
// register prefetch, so gemm2_body stages their next buffer before the
// multiplies instead of after, overlapping the stager's reads with other
// warps' tensor work.
#define G2_DIRECT(NAME, STAGE, BLKBYTES, BLKELEMS)                                     \
struct NAME {                                                                          \
    struct raw { const uchar *rowp; int n_in; };                                       \
    enum { kDirect = 1 };                                                              \
    static __device__ __forceinline__ void load(raw &r, const uchar *rowp, int ks,     \
                                                int n_in) {                            \
        r.rowp = rowp; r.n_in = n_in; (void)ks;                                        \
    }                                                                                  \
    static __device__ __forceinline__ void store(__half *dst, const raw &r, int ks) {  \
        STAGE(dst, r.rowp, r.n_in / (BLKELEMS), ks, r.n_in);                           \
    }                                                                                  \
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) {                    \
        return (ulong64)(n_in / (BLKELEMS)) * (BLKBYTES);                              \
    }                                                                                  \
};
G2_DIRECT(G2IQ3S, tc_stage_iq3_s, 110, 256)
G2_DIRECT(G2IQ3XXS, tc_stage_iq3_xxs, 98, 256)
G2_DIRECT(G2IQ2S, tc_stage_iq2_s, 82, 256)
G2_DIRECT(G2IQ2XS, tc_stage_iq2_xs, 74, 256)
G2_DIRECT(G2IQ2XXS, tc_stage_iq2_xxs, 66, 256)
G2_DIRECT(G2IQ1S, tc_stage_iq1_s, 50, 256)
G2_DIRECT(G2IQ1M, tc_stage_iq1_m, 56, 256)
// IQ4_XS: 136-byte (8-byte aligned) block of 256 weights. Raw register prefetch
// (5 aligned uint2 loads) + __byte_perm register LUT (iq4_lut4) + 16-byte shared
// stores, producing the exact __half values of tc_stage_iq4_xs.
struct G2IQ4XS {
    struct raw { uint2 hdr, q0, q1, q2, q3; };
    enum { kDirect = 0 };
    static __device__ __forceinline__ void load(raw &r, const uchar *rowp, int ks, int n_in) {
        (void)n_in;
        const uchar *blk = rowp + (ulong64)(ks >> 8) * 136;
        r.hdr = *(const uint2 *)blk;
        const uint2 *q = (const uint2 *)(blk + 8 + ((ks >> 6) & 3) * 32);
        r.q0 = q[0]; r.q1 = q[1]; r.q2 = q[2]; r.q3 = q[3];
    }
    static __device__ __forceinline__ void store(__half *dst, const raw &r, int ks) {
        const int seg = (ks >> 6) & 3;
        unsigned short hd = (unsigned short)(r.hdr.x & 0xFFFFu);
        float d = __half2float(*(const __half *)&hd);
        uint sh = r.hdr.x >> 16, slw = r.hdr.y;
        uint qw[8] = { r.q0.x, r.q0.y, r.q1.x, r.q1.y, r.q2.x, r.q2.y, r.q3.x, r.q3.y };
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int ib = 2 * seg + h;
            int ls = (int)(((slw >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);
            #pragma unroll
            for (int v = 0; v < 2; v++) {
                uint w0 = qw[h * 4 + 2 * v], w1 = qw[h * 4 + 2 * v + 1];
                uint kl0 = iq4_lut4(w0 & 0x0F0F0F0Fu), kl1 = iq4_lut4(w1 & 0x0F0F0F0Fu);
                uint kh0 = iq4_lut4((w0 >> 4) & 0x0F0F0F0Fu), kh1 = iq4_lut4((w1 >> 4) & 0x0F0F0F0Fu);
                uint4 L, H;
                L.x = g2_pack(dl * (float)(signed char)(kl0 & 0xFFu), dl * (float)(signed char)((kl0 >> 8) & 0xFFu));
                L.y = g2_pack(dl * (float)(signed char)((kl0 >> 16) & 0xFFu), dl * (float)((int)kl0 >> 24));
                L.z = g2_pack(dl * (float)(signed char)(kl1 & 0xFFu), dl * (float)(signed char)((kl1 >> 8) & 0xFFu));
                L.w = g2_pack(dl * (float)(signed char)((kl1 >> 16) & 0xFFu), dl * (float)((int)kl1 >> 24));
                H.x = g2_pack(dl * (float)(signed char)(kh0 & 0xFFu), dl * (float)(signed char)((kh0 >> 8) & 0xFFu));
                H.y = g2_pack(dl * (float)(signed char)((kh0 >> 16) & 0xFFu), dl * (float)((int)kh0 >> 24));
                H.z = g2_pack(dl * (float)(signed char)(kh1 & 0xFFu), dl * (float)(signed char)((kh1 >> 8) & 0xFFu));
                H.w = g2_pack(dl * (float)(signed char)((kh1 >> 16) & 0xFFu), dl * (float)((int)kh1 >> 24));
                *(uint4 *)(dst + h * 32 + v * 8) = L;
                *(uint4 *)(dst + h * 32 + 16 + v * 8) = H;
            }
        }
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 256) * 136; }
};
G2_DIRECT(G2IQ4NL, tc_stage_iq4_nl, 18, 32)
#endif // RUNNER_KERNELS_TC2_IQ_CUH
