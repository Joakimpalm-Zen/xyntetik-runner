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
// IQ3_XXS: 98-byte (2-byte aligned) block of 256 weights. Raw register prefetch
// of the segment's 16 grid-index bytes, two 32-bit sign/scale words and block d,
// followed by 16-byte bank-conflict-free shared stores, bit-identical to tc_stage_iq3_xxs.
struct G2IQ3XXS {
    struct raw { uint qs[4], aux0, aux1; unsigned short d; };
    enum { kDirect = 0 };
    static __device__ __forceinline__ void load(raw &r, const uchar *rowp, int ks, int n_in) {
        (void)n_in;
        const uchar *blk = rowp + (ulong64)(ks >> 8) * 98;
        const int seg = (ks >> 6) & 3;
        r.d = *(const unsigned short *)blk;
        const unsigned short *q16 = (const unsigned short *)(blk + 2 + 16 * seg);
        #pragma unroll
        for (int u = 0; u < 4; u++)
            r.qs[u] = (uint)q16[2 * u] | ((uint)q16[2 * u + 1] << 16);
        const unsigned short *a16 = (const unsigned short *)(blk + 66 + 8 * seg);
        r.aux0 = (uint)a16[0] | ((uint)a16[1] << 16);
        r.aux1 = (uint)a16[2] | ((uint)a16[3] << 16);
    }
    static __device__ __forceinline__ void store(__half *dst, const raw &r, int ks) {
        (void)ks;
        float d = __half2float(*(const __half *)&r.d);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            uint aux = h ? r.aux1 : r.aux0;
            float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                uint qpair = (r.qs[h * 2 + (l >> 1)] >> (16 * (l & 1))) & 0xFFFFu;
                uint g1 = kiq3xxs_grid[qpair & 0xFFu];
                uint g2 = kiq3xxs_grid[qpair >> 8];
                uint signs = iq_signs7((aux >> (7 * l)) & 127u);
                uint4 V;
                V.x = g2_pack(db * iq_w4(g1, 0, signs), db * iq_w4(g1, 1, signs));
                V.y = g2_pack(db * iq_w4(g1, 2, signs), db * iq_w4(g1, 3, signs));
                V.z = g2_pack(db * iq_w4(g2, 0, signs >> 4), db * iq_w4(g2, 1, signs >> 4));
                V.w = g2_pack(db * iq_w4(g2, 2, signs >> 4), db * iq_w4(g2, 3, signs >> 4));
                *(uint4 *)(dst + h * 32 + l * 8) = V;
            }
        }
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 256) * 98; }
};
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
// IQ4_NL: two 18-byte (2-byte aligned) blocks per 64-element segment. Raw register
// prefetch + iq4_lut4 __byte_perm LUT + 16-byte shared stores, bit-identical to tc_stage_iq4_nl.
struct G2IQ4NL {
    struct raw { uint q0[4], q1[4]; unsigned short d0, d1; };
    enum { kDirect = 0 };
    static __device__ __forceinline__ void load(raw &r, const uchar *rowp, int ks, int n_in) {
        const unsigned short *b0 = (const unsigned short *)(rowp + (ulong64)(ks >> 5) * 18);
        r.d0 = b0[0];
        #pragma unroll
        for (int u = 0; u < 4; u++)
            r.q0[u] = (uint)b0[1 + 2 * u] | ((uint)b0[2 + 2 * u] << 16);
        if (ks + 32 < n_in) {
            const unsigned short *b1 = b0 + 9;
            r.d1 = b1[0];
            #pragma unroll
            for (int u = 0; u < 4; u++)
                r.q1[u] = (uint)b1[1 + 2 * u] | ((uint)b1[2 + 2 * u] << 16);
        } else {
            r.d1 = 0;
            #pragma unroll
            for (int u = 0; u < 4; u++) r.q1[u] = 0u;
        }
    }
    static __device__ __forceinline__ void store(__half *dst, const raw &r, int ks) {
        const int n_ok = ks + 32;
        (void)n_ok;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned short hd = h ? r.d1 : r.d0;
            float d = __half2float(*(const __half *)&hd);
            const uint *qw = h ? r.q1 : r.q0;
            #pragma unroll
            for (int v = 0; v < 2; v++) {
                uint w0 = qw[2 * v], w1 = qw[2 * v + 1];
                uint kl0 = iq4_lut4(w0 & 0x0F0F0F0Fu), kl1 = iq4_lut4(w1 & 0x0F0F0F0Fu);
                uint kh0 = iq4_lut4((w0 >> 4) & 0x0F0F0F0Fu), kh1 = iq4_lut4((w1 >> 4) & 0x0F0F0F0Fu);
                uint4 L, H;
                L.x = g2_pack(d * (float)(signed char)(kl0 & 0xFFu), d * (float)(signed char)((kl0 >> 8) & 0xFFu));
                L.y = g2_pack(d * (float)(signed char)((kl0 >> 16) & 0xFFu), d * (float)((int)kl0 >> 24));
                L.z = g2_pack(d * (float)(signed char)(kl1 & 0xFFu), d * (float)(signed char)((kl1 >> 8) & 0xFFu));
                L.w = g2_pack(d * (float)(signed char)((kl1 >> 16) & 0xFFu), d * (float)((int)kl1 >> 24));
                H.x = g2_pack(d * (float)(signed char)(kh0 & 0xFFu), d * (float)(signed char)((kh0 >> 8) & 0xFFu));
                H.y = g2_pack(d * (float)(signed char)((kh0 >> 16) & 0xFFu), d * (float)((int)kh0 >> 24));
                H.z = g2_pack(d * (float)(signed char)(kh1 & 0xFFu), d * (float)(signed char)((kh1 >> 8) & 0xFFu));
                H.w = g2_pack(d * (float)(signed char)((kh1 >> 16) & 0xFFu), d * (float)((int)kh1 >> 24));
                *(uint4 *)(dst + h * 32 + v * 8) = L;
                *(uint4 *)(dst + h * 32 + 16 + v * 8) = H;
            }
        }
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 32) * 18; }
};
#endif // RUNNER_KERNELS_TC2_IQ_CUH
