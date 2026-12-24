#ifndef RUNNER_KERNELS_TC2_KQ_CUH
#define RUNNER_KERNELS_TC2_KQ_CUH
// The TC2 loaders of the K-quants and legacy quants without a raw-register
// one: the codebook i-quants' direct staging (G2_DIRECT, kernels_tc2_iq.cuh)
// over the stagers of kernels_kq_stage.cuh. Include both of those first.
// Q5_K: 176-byte (16-byte aligned) block of 256 weights. Raw register prefetch
// matching G2Q4K's structure plus the 32 high-bit bytes qh[0..31], producing
// the exact __half values of tc_stage_q5_K.
struct G2Q5K {
    struct raw { uint4 q0, q1, qh0, qh1; uint ddm, s0, s1, s2; };
    enum { kDirect = 0 };
    static __device__ __forceinline__ void load(raw &r, const uchar *rowp, int ks, int n_in) {
        (void)n_in;
        const uchar *blk = rowp + (ulong64)(ks >> 8) * 176;
        r.ddm = *(const uint *)blk;
        r.s0 = *(const uint *)(blk + 4);
        r.s1 = *(const uint *)(blk + 8);
        r.s2 = *(const uint *)(blk + 12);
        const uint4 *qh = (const uint4 *)(blk + 16);
        r.qh0 = qh[0];
        r.qh1 = qh[1];
        const uint4 *q = (const uint4 *)(blk + 48 + ((ks >> 6) & 3) * 32);
        r.q0 = q[0];
        r.q1 = q[1];
    }
    static __device__ __forceinline__ void store(__half *dst, const raw &r, int ks) {
        const int seg = (ks >> 6) & 3;
        unsigned short hd = (unsigned short)(r.ddm & 0xFFFFu), hm = (unsigned short)(r.ddm >> 16);
        float dd = __half2float(*(const __half *)&hd), dmin = __half2float(*(const __half *)&hm);
        uint sg0, mg0, sg1, mg1;
        g2_scale_min_k4(2 * seg + 0, r.s0, r.s1, r.s2, &sg0, &mg0);
        g2_scale_min_k4(2 * seg + 1, r.s0, r.s1, r.s2, &sg1, &mg1);
        float dg0 = dd * (float)sg0, mm0 = dmin * (float)mg0;
        float dg1 = dd * (float)sg1, mm1 = dmin * (float)mg1;
        const int sh0 = 2 * seg, sh1 = 2 * seg + 1;
        uint qw[8]  = { r.q0.x,  r.q0.y,  r.q0.z,  r.q0.w,  r.q1.x,  r.q1.y,  r.q1.z,  r.q1.w  };
        uint qhw[8] = { r.qh0.x, r.qh0.y, r.qh0.z, r.qh0.w, r.qh1.x, r.qh1.y, r.qh1.z, r.qh1.w };
        #pragma unroll
        for (int v = 0; v < 4; v++) {
            uint h0a = ((qhw[2 * v]     >> sh0) & 0x01010101u) << 4;
            uint h0b = ((qhw[2 * v + 1] >> sh0) & 0x01010101u) << 4;
            uint h1a = ((qhw[2 * v]     >> sh1) & 0x01010101u) << 4;
            uint h1b = ((qhw[2 * v + 1] >> sh1) & 0x01010101u) << 4;
            uint lo0 = (qw[2 * v]     & 0x0F0F0F0Fu) | h0a;
            uint lo1 = (qw[2 * v + 1] & 0x0F0F0F0Fu) | h0b;
            uint hi0 = ((qw[2 * v]     >> 4) & 0x0F0F0F0Fu) | h1a;
            uint hi1 = ((qw[2 * v + 1] >> 4) & 0x0F0F0F0Fu) | h1b;
            uint4 l, h;
            l.x = g2_pack(dg0 * (float)(lo0 & 0xFFu) - mm0, dg0 * (float)((lo0 >> 8) & 0xFFu) - mm0);
            l.y = g2_pack(dg0 * (float)((lo0 >> 16) & 0xFFu) - mm0, dg0 * (float)(lo0 >> 24) - mm0);
            l.z = g2_pack(dg0 * (float)(lo1 & 0xFFu) - mm0, dg0 * (float)((lo1 >> 8) & 0xFFu) - mm0);
            l.w = g2_pack(dg0 * (float)((lo1 >> 16) & 0xFFu) - mm0, dg0 * (float)(lo1 >> 24) - mm0);
            h.x = g2_pack(dg1 * (float)(hi0 & 0xFFu) - mm1, dg1 * (float)((hi0 >> 8) & 0xFFu) - mm1);
            h.y = g2_pack(dg1 * (float)((hi0 >> 16) & 0xFFu) - mm1, dg1 * (float)(hi0 >> 24) - mm1);
            h.z = g2_pack(dg1 * (float)(hi1 & 0xFFu) - mm1, dg1 * (float)((hi1 >> 8) & 0xFFu) - mm1);
            h.w = g2_pack(dg1 * (float)((hi1 >> 16) & 0xFFu) - mm1, dg1 * (float)(hi1 >> 24) - mm1);
            *(uint4 *)(dst + v * 8) = l;
            *(uint4 *)(dst + 32 + v * 8) = h;
        }
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 256) * 176; }
};
G2_DIRECT(G2Q3K, tc_stage_q3_K, 110, 256)
// Q2_K: 84-byte (4-byte aligned) block of 256 weights. Raw register prefetch
// + 16-byte shared stores, bit-identical to q2k_stage64.
struct G2Q2K {
    struct raw { uint q[8], sc, ddm; };
    enum { kDirect = 0 };
    static __device__ __forceinline__ void load(raw &r, const uchar *rowp, int ks, int n_in) {
        (void)n_in;
        const uint *p = (const uint *)(rowp + (ulong64)(ks >> 8) * 84);
        const int seg = (ks >> 6) & 3, n = seg >> 1;
        r.ddm = p[20];
        r.sc = p[2 * n + (seg & 1)];
        #pragma unroll
        for (int i = 0; i < 8; i++) r.q[i] = p[4 + 8 * n + i];
    }
    static __device__ __forceinline__ void store(__half *dst, const raw &r, int ks) {
        const int seg = (ks >> 6) & 3;
        unsigned short hd = (unsigned short)(r.ddm & 0xFFFFu), hm = (unsigned short)(r.ddm >> 16);
        float d = __half2float(*(const __half *)&hd), dmin = __half2float(*(const __half *)&hm);
        #pragma unroll
        for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * (seg & 1) + jj, shift = 2 * j;
            const uint sc0 = (r.sc >> (16 * jj)) & 0xFFu;
            const uint sc1 = (r.sc >> (16 * jj + 8)) & 0xFFu;
            const float dl0 = d * (float)(sc0 & 0xFu), ml0 = dmin * (float)(sc0 >> 4);
            const float dl1 = d * (float)(sc1 & 0xFu), ml1 = dmin * (float)(sc1 >> 4);
            #pragma unroll
            for (int v = 0; v < 2; v++) {
                uint w0 = (r.q[2 * v] >> shift) & 0x03030303u;
                uint w1 = (r.q[2 * v + 1] >> shift) & 0x03030303u;
                uint w2 = (r.q[4 + 2 * v] >> shift) & 0x03030303u;
                uint w3 = (r.q[4 + 2 * v + 1] >> shift) & 0x03030303u;
                uint4 L, H;
                L.x = g2_pack(dl0 * (float)(w0 & 3u) - ml0, dl0 * (float)((w0 >> 8) & 3u) - ml0);
                L.y = g2_pack(dl0 * (float)((w0 >> 16) & 3u) - ml0, dl0 * (float)(w0 >> 24) - ml0);
                L.z = g2_pack(dl0 * (float)(w1 & 3u) - ml0, dl0 * (float)((w1 >> 8) & 3u) - ml0);
                L.w = g2_pack(dl0 * (float)((w1 >> 16) & 3u) - ml0, dl0 * (float)(w1 >> 24) - ml0);
                H.x = g2_pack(dl1 * (float)(w2 & 3u) - ml1, dl1 * (float)((w2 >> 8) & 3u) - ml1);
                H.y = g2_pack(dl1 * (float)((w2 >> 16) & 3u) - ml1, dl1 * (float)(w2 >> 24) - ml1);
                H.z = g2_pack(dl1 * (float)(w3 & 3u) - ml1, dl1 * (float)((w3 >> 8) & 3u) - ml1);
                H.w = g2_pack(dl1 * (float)((w3 >> 16) & 3u) - ml1, dl1 * (float)(w3 >> 24) - ml1);
                *(uint4 *)(dst + 32 * jj + v * 8) = L;
                *(uint4 *)(dst + 32 * jj + 16 + v * 8) = H;
            }
        }
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 256) * 84; }
};
G2_DIRECT(G2Q41, tc_stage_q4_1, 20, 32)
G2_DIRECT(G2Q50, tc_stage_q5_0, 22, 32)
G2_DIRECT(G2Q51, tc_stage_q5_1, 24, 32)
// NVFP4: 36-byte block of 64 weights (whole blocks only). Raw register prefetch
// (aligned 32-bit loads when 4-aligned, byte fallback otherwise) + 16-byte shared
// stores, bit-identical to nvfp4_stage64.
struct G2NV4 {
    struct raw { uint w[9]; };
    enum { kDirect = 0 };
    static __device__ __forceinline__ void load(raw &r, const uchar *rowp, int ks, int n_in) {
        (void)n_in;
        const uchar *blk = rowp + (ulong64)(ks >> 6) * 36;
        if (((ulong64)blk & 3u) == 0u) {
            const uint *p = (const uint *)blk;
            #pragma unroll
            for (int i = 0; i < 9; i++) r.w[i] = p[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 9; i++)
                r.w[i] = (uint)blk[4 * i] | ((uint)blk[4 * i + 1] << 8) |
                         ((uint)blk[4 * i + 2] << 16) | ((uint)blk[4 * i + 3] << 24);
        }
    }
    static __device__ __forceinline__ void store(__half *dst, const raw &r, int ks) {
        (void)ks;
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float d = kq_ue4m3((r.w[0] >> (8 * s)) & 0xFFu);
            uint q0 = r.w[1 + 2 * s], q1 = r.w[2 + 2 * s];
            uint4 L, H;
            L.x = g2_pack(kq_e2m1(q0 & 0xFu) * d, kq_e2m1((q0 >> 8) & 0xFu) * d);
            L.y = g2_pack(kq_e2m1((q0 >> 16) & 0xFu) * d, kq_e2m1((q0 >> 24) & 0xFu) * d);
            L.z = g2_pack(kq_e2m1(q1 & 0xFu) * d, kq_e2m1((q1 >> 8) & 0xFu) * d);
            L.w = g2_pack(kq_e2m1((q1 >> 16) & 0xFu) * d, kq_e2m1((q1 >> 24) & 0xFu) * d);
            H.x = g2_pack(kq_e2m1((q0 >> 4) & 0xFu) * d, kq_e2m1((q0 >> 12) & 0xFu) * d);
            H.y = g2_pack(kq_e2m1((q0 >> 20) & 0xFu) * d, kq_e2m1((q0 >> 28) & 0xFu) * d);
            H.z = g2_pack(kq_e2m1((q1 >> 4) & 0xFu) * d, kq_e2m1((q1 >> 12) & 0xFu) * d);
            H.w = g2_pack(kq_e2m1((q1 >> 20) & 0xFu) * d, kq_e2m1((q1 >> 28) & 0xFu) * d);
            *(uint4 *)(dst + 16 * s) = L;
            *(uint4 *)(dst + 16 * s + 8) = H;
        }
    }
    static __device__ __forceinline__ ulong64 row_bytes(int n_in) { return (ulong64)(n_in / 64) * 36; }
};
#endif // RUNNER_KERNELS_TC2_KQ_CUH
