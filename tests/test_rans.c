// Unit & CUDA parity gate for:
//   1. Lossless 12-bit static-table chunked rANS 1-plane (generic Q3_K/Q8_0)
//      and 2-plane T_MXFP4 capsules (both raw byte-identical and -0.0 -> +0.0
//      nibble-canonicalized 0-ULP vec_dot parity, multi-threaded tpool decode,
//      incompressible XNR0 raw passthrough, and malformed stream rejection).
//   2. CUDA device parity (when an sm_86+ GPU is present): gpu_nc_rans_decode_capsule
//      (nc_rans_decode_plane) and gpu_nc_matvec_sX_tiled (sX[16][33] padded shared-memory
//      multi-row activation tiling across MXFP4, Q3_K, Q8_0, BF16 for T = 1, 5, 16).
#include "rans.h"
#include "quants.h"
#include "fp16.h"
#include "tpool.h"
#include "gpu.h"
#include "test_stdout.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
    else        printf("ok: %s\n", what);
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static void test_mxfp4_two_plane_and_zero_canon(void) {
    // 4096 MXFP4 blocks = 131,072 weights = 69,632 raw bytes (18 x 4 KiB pages with header).
    // Realistic QAT MXFP4 distribution: UE8M0 exponent concentrated in {124, 125, 126}
    // and E2M1 nibbles skewed toward small magnitudes including both +0.0 (0x0) and -0.0 (0x8).
    const size_t n_rows = 128, n_in = 1024;
    const size_t n_blk  = n_rows * (n_in / 32u); // 4096 blocks
    const size_t raw_b  = n_blk * 17u;           // 69,632 bytes
    const size_t cap_b  = rans_capsule_bound(raw_b);

    uint8_t *raw     = (uint8_t *)malloc(raw_b);
    uint8_t *pkt_ex  = (uint8_t *)malloc(cap_b);
    uint8_t *pkt_can = (uint8_t *)malloc(cap_b);
    uint8_t *dec_ex  = (uint8_t *)malloc(raw_b);
    uint8_t *dec_can = (uint8_t *)malloc(raw_b);
    float   *x       = (float *)malloc(n_in * sizeof(float));
    ck(raw && pkt_ex && pkt_can && dec_ex && dec_can && x, "allocate MXFP4 rANS test buffers");
    if (!raw || !pkt_ex || !pkt_can || !dec_ex || !dec_can || !x) return;

    uint32_t rng = 0xC0FFEE11u;
    const uint8_t nib_pool[16] = { 0, 8, 0, 8, 1, 9, 1, 9, 2, 10, 2, 10, 3, 11, 4, 12 };
    for (size_t b = 0; b < n_blk; b++) {
        uint32_t r = xorshift32(&rng);
        int e_off = ((r & 7u) == 0u) ? 1 : (((r & 15u) == 1u) ? -1 : 0);
        raw[b * 17u] = (uint8_t)(125 + e_off);
        for (size_t j = 0; j < 16u; j++) {
            uint32_t r2 = xorshift32(&rng);
            uint8_t lo = nib_pool[r2 & 15u];
            uint8_t hi = nib_pool[(r2 >> 4) & 15u];
            raw[b * 17u + 1u + j] = (uint8_t)(lo | (hi << 4));
        }
    }
    for (size_t i = 0; i < n_in; i++)
        x[i] = ((int)(xorshift32(&rng) & 1023u) - 512) * (1.0f / 256.0f);

    // 1. Exact raw-nibble roundtrip (canon_mxfp4_zero = false): byte-identical including 0x8 nibbles.
    size_t sz_ex = rans_encode_capsule(raw, raw_b, T_MXFP4, false, pkt_ex, cap_b);
    ck(sz_ex >= 4096u && sz_ex < cap_b && (sz_ex & 4095u) == 0u,
       "2-plane MXFP4 rANS shrinks 4 KiB-aligned capsule below uncompressed bound");
    tpool *tp = tpool_create(4);
    ck(rans_decode_capsule_cpu(pkt_ex, sz_ex, raw_b, dec_ex, tp) &&
       memcmp(raw, dec_ex, raw_b) == 0,
       "2-plane MXFP4 rANS multi-threaded decode is byte-for-byte identical (canon=false)");

    // 2. Canonical -0.0 -> +0.0 roundtrip (canon_mxfp4_zero = true): tighter wire size + 0-ULP vec_dot!
    size_t sz_can = rans_encode_capsule(raw, raw_b, T_MXFP4, true, pkt_can, cap_b);
    rans_capsule_hdr hdr_ex, hdr_can;
    memcpy(&hdr_ex, pkt_ex, 32u);
    memcpy(&hdr_can, pkt_can, 32u);
    ck(sz_can <= sz_ex && hdr_can.comp_bytes < hdr_ex.comp_bytes,
       "canonicalizing MXFP4 -0.0 -> +0.0 strictly reduces compressed byte stream");
    ck(rans_decode_capsule_cpu(pkt_can, sz_can, raw_b, dec_can, NULL),
       "decode canonicalized 2-plane MXFP4 capsule on single thread");

    bool zero_ulp = true, any_nonzero = false;
    size_t row_b = (n_in / 32u) * 17u;
    for (size_t r = 0; r < n_rows; r++) {
        float y_ref = vec_dot(T_MXFP4, raw + r * row_b, x, (int)n_in);
        float y_can = vec_dot(T_MXFP4, dec_can + r * row_b, x, (int)n_in);
        if (y_ref != 0.0f) any_nonzero = true;
        if (memcmp(&y_ref, &y_can, sizeof(float)) != 0) { zero_ulp = false; break; }
    }
    ck(zero_ulp && any_nonzero,
       "canonicalized MXFP4 rANS capsule is non-zero and 0-ULP bit-identical in vec_dot across all 128 rows");

    // 3. Corrupt final state / offset must fail closed on CPU (isolated scratch destination
    //    so dec_can stays untainted for the CUDA parity checks below).
    uint8_t *corrupt_hdr = (uint8_t *)malloc(sz_can);
    uint8_t *corrupt_pay = (uint8_t *)malloc(sz_can);
    uint8_t *bad_dec     = (uint8_t *)malloc(raw_b);
    ck(corrupt_hdr && corrupt_pay && bad_dec, "allocate tampered capsule buffers");
    if (corrupt_hdr && corrupt_pay && bad_dec) {
        memcpy(corrupt_hdr, pkt_can, sz_can);
        corrupt_hdr[hdr_can.plane1_off + 516u] ^= 0x01u; // tamper expected plane1 raw_len
        ck(!rans_decode_capsule_cpu(corrupt_hdr, sz_can, raw_b, bad_dec, NULL),
           "tampered rANS plane length fails closed on CPU");

        memcpy(corrupt_pay, pkt_can, sz_can);
        corrupt_pay[hdr_can.comp_bytes - 1u] ^= 0xFFu; // tamper terminal stream byte
        ck(!rans_decode_capsule_cpu(corrupt_pay, sz_can, raw_b, bad_dec, NULL),
           "tampered rANS terminal stream byte fails closed on CPU");
    }

    // 4. CUDA GPU rANS decode + sX[16][33] tiled matvec parity (guarded by RUNNER_GPU_CUDA
    //    so macOS Metal test-gates-core builds skip CUDA-only checks cleanly).
#ifdef RUNNER_GPU_CUDA
    gpu_nc *g = gpu_nc_open();
    if (g) {
        int cc_maj = 0, cc_min = 0;
        ck(gpu_nc_cc(g, &cc_maj, &cc_min) && (cc_maj > 8 || (cc_maj == 8 && cc_min >= 6)),
           "gpu_nc_open loads compute_86 PTX module and reports sm_86+ capability");
        uint64_t d_pkt = 0, d_raw = 0;
        uint8_t *gpu_dec = (uint8_t *)malloc(raw_b);
        bool alloc_ok = gpu_dec && gpu_nc_alloc(g, &d_pkt, sz_can) && gpu_nc_alloc(g, &d_raw, raw_b);
        ck(alloc_ok, "allocate CUDA device buffers for rANS capsule check");
        if (alloc_ok) {
            memset(gpu_dec, 0, raw_b);
            bool gok = gpu_nc_htod(g, d_pkt, pkt_can, sz_can) &&
                       gpu_nc_rans_decode_capsule(g, pkt_can, d_pkt, sz_can, raw_b, d_raw, 0) &&
                       gpu_nc_dtoh(g, gpu_dec, d_raw, raw_b);
            ck(gok && memcmp(gpu_dec, dec_can, raw_b) == 0,
               "CUDA nc_rans_decode_plane matches CPU 2-plane MXFP4 decode byte for byte");

            // Test sX[16][33] tiled multi-row matvec across T = 1, 5, 16 on untainted d_raw / dec_can!
            enum { T_MAX = 16 };
            float *X = (float *)malloc(T_MAX * n_in * sizeof(float));
            float *Y_gpu = (float *)malloc(T_MAX * n_rows * sizeof(float));
            uint64_t d_X = 0, d_Y = 0;
            bool mv_alloc = X && Y_gpu &&
                            gpu_nc_alloc(g, &d_X, T_MAX * n_in * sizeof(float)) &&
                            gpu_nc_alloc(g, &d_Y, T_MAX * n_rows * sizeof(float));
            ck(mv_alloc, "allocate CUDA device buffers for sX[16][33] matvec check");
            if (mv_alloc) {
                // Layout/stride validation negative controls:
                ck(!gpu_nc_matvec_sX_tiled(g, d_raw, T_Q4_0, d_X, (int)n_in, d_Y, (int)n_rows, (int)n_in, (int)n_rows, 1, 0.0f, 0) &&
                   !gpu_nc_matvec_sX_tiled(g, d_raw, T_MXFP4, d_X, (int)n_in, d_Y, (int)n_rows, 30, (int)n_rows, 1, 0.0f, 0) &&
                   !gpu_nc_matvec_sX_tiled(g, d_raw, T_Q3_K, d_X, (int)n_in, d_Y, (int)n_rows, 128, (int)n_rows, 1, 0.0f, 0) &&
                   !gpu_nc_matvec_sX_tiled(g, d_raw, T_MXFP4, d_X, 64, d_Y, (int)n_rows, (int)n_in, (int)n_rows, 2, 0.0f, 0),
                   "gpu_nc_matvec_sX_tiled rejects unsupported types, unaligned K, and undersized strides");

                for (size_t i = 0; i < T_MAX * n_in; i++)
                    X[i] = ((int)(xorshift32(&rng) & 511u) - 256) * (1.0f / 128.0f);
                bool htod_ok = gpu_nc_htod(g, d_X, X, T_MAX * n_in * sizeof(float));
                ck(htod_ok, "upload multi-row activations X to CUDA device");

                const int Ts[3] = { 1, 5, 16 };
                bool mv_ok = htod_ok;
                for (int ti = 0; mv_ok && ti < 3; ti++) {
                    int T = Ts[ti];
                    if (!gpu_nc_matvec_sX_tiled(g, d_raw, T_MXFP4, d_X, (int)n_in,
                                                d_Y, (int)n_rows, (int)n_in, (int)n_rows, T, 0.0f, 0) ||
                        !gpu_nc_dtoh(g, Y_gpu, d_Y, (size_t)T * n_rows * sizeof(float))) {
                        mv_ok = false;
                        break;
                    }
                    for (int t = 0; t < T; t++) {
                        for (size_t r = 0; r < n_rows; r++) {
                            float ref = vec_dot(T_MXFP4, dec_can + r * row_b, X + (size_t)t * n_in, (int)n_in);
                            float got = Y_gpu[(size_t)t * n_rows + r];
                            if (!(fabsf(got - ref) <= 1e-3f)) mv_ok = false;
                        }
                    }
                }
                ck(mv_ok, "CUDA nc_matvec_sX_tiled (sX[16][33]) matches CPU MXFP4 vec_dot across T = 1, 5, 16");

                // Analytical hand-computed anchor (AGENTS.md Rule 3):
                // 1 row of 32 MXFP4 weights: UE8M0 e=127 (scale=1.0), every E2M1 nibble=0x2 (+1.0),
                // against X_anchor[t][0..31] = (float)(t + 1) for t = 0..4 => exact dot = 32 * (t + 1).
                {
                    uint8_t w_anc[17];
                    float x_anc[5 * 32], y_anc[5];
                    uint64_t d_wa = 0, d_xa = 0, d_ya = 0;
                    w_anc[0] = 127u;
                    memset(w_anc + 1, 0x22, 16u);
                    for (int t = 0; t < 5; t++)
                        for (int c = 0; c < 32; c++)
                            x_anc[t * 32 + c] = (float)(t + 1);
                    bool anc_ok = gpu_nc_alloc(g, &d_wa, sizeof(w_anc)) &&
                                  gpu_nc_alloc(g, &d_xa, sizeof(x_anc)) &&
                                  gpu_nc_alloc(g, &d_ya, sizeof(y_anc)) &&
                                  gpu_nc_htod(g, d_wa, w_anc, sizeof(w_anc)) &&
                                  gpu_nc_htod(g, d_xa, x_anc, sizeof(x_anc)) &&
                                  gpu_nc_matvec_sX_tiled(g, d_wa, T_MXFP4, d_xa, 32, d_ya, 1, 32, 1, 5, 0.0f, 0) &&
                                  gpu_nc_dtoh(g, y_anc, d_ya, sizeof(y_anc));
                    for (int t = 0; anc_ok && t < 5; t++)
                        if (y_anc[t] != 32.0f * (float)(t + 1)) anc_ok = false;
                    ck(anc_ok, "CUDA nc_matvec_sX_tiled matches analytical MXFP4 hand-computed anchor (32*(t+1))");
                    if (d_wa) gpu_nc_free_ptr(g, d_wa);
                    if (d_xa) gpu_nc_free_ptr(g, d_xa);
                    if (d_ya) gpu_nc_free_ptr(g, d_ya);
                }

                // Also verify T_Q3_K (110 B / 256: hmask[32], qs[64], scales[12], fp16 d[2]) across T = 5!
                const size_t q3_rows = 32, q3_in = 512, q3_nblk = q3_rows * (q3_in / 256u), q3_row_b = (q3_in / 256u) * 110u;
                uint8_t *q3_w = (uint8_t *)malloc(q3_rows * q3_row_b);
                uint64_t d_q3 = 0;
                bool q3_alloc = q3_w && gpu_nc_alloc(g, &d_q3, q3_rows * q3_row_b);
                ck(q3_alloc, "allocate CUDA device buffer for T_Q3_K sX[16][33] check");
                if (q3_alloc) {
                    for (size_t b = 0; b < q3_nblk; b++) {
                        uint8_t *blk = q3_w + b * 110u;
                        for (size_t j = 0; j < 108u; j++)
                            blk[j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
                        // IEEE754 FP16 0.25f = 0x3400 (finite, exact binary scale)
                        blk[108] = 0x00u;
                        blk[109] = 0x34u;
                    }
                    bool q3_ok = htod_ok &&
                                 gpu_nc_htod(g, d_q3, q3_w, q3_rows * q3_row_b) &&
                                 gpu_nc_matvec_sX_tiled(g, d_q3, T_Q3_K, d_X, (int)q3_in,
                                                        d_Y, (int)q3_rows, (int)q3_in, (int)q3_rows, 5, 0.0f, 0) &&
                                 gpu_nc_dtoh(g, Y_gpu, d_Y, 5u * q3_rows * sizeof(float));
                    for (int t = 0; q3_ok && t < 5; t++) {
                        for (size_t r = 0; r < q3_rows; r++) {
                            float ref = vec_dot(T_Q3_K, q3_w + r * q3_row_b, X + (size_t)t * q3_in, (int)q3_in);
                            float got = Y_gpu[(size_t)t * q3_rows + r];
                            if (!(fabsf(got - ref) <= 1e-2f)) q3_ok = false;
                        }
                    }
                    ck(q3_ok, "CUDA nc_matvec_sX_tiled (sX[16][33]) matches CPU T_Q3_K vec_dot across T = 5");
                    gpu_nc_free_ptr(g, d_q3);
                }
                free(q3_w);
            }
            if (d_X) gpu_nc_free_ptr(g, d_X);
            if (d_Y) gpu_nc_free_ptr(g, d_Y);
            free(X);
            free(Y_gpu);

            // Negative controls on CUDA (run after positive d_raw matvec checks so d_raw is never tainted):
            if (corrupt_hdr && corrupt_pay) {
                ck(gpu_nc_htod(g, d_pkt, corrupt_hdr, sz_can) &&
                   !gpu_nc_rans_decode_capsule(g, corrupt_hdr, d_pkt, sz_can, raw_b, d_raw, 0),
                   "tampered rANS inner plane length fails closed on CUDA");
                ck(gpu_nc_htod(g, d_pkt, corrupt_pay, sz_can) &&
                   !gpu_nc_rans_decode_capsule(g, corrupt_pay, d_pkt, sz_can, raw_b, d_raw, 0),
                   "tampered rANS terminal stream byte fails closed on CUDA");
            }
        }
        if (d_pkt) gpu_nc_free_ptr(g, d_pkt);
        if (d_raw) gpu_nc_free_ptr(g, d_raw);
        free(gpu_dec);
        gpu_nc_close(g);
    } else {
        printf("ok: CUDA rANS & sX[16][33] kernel check skipped (no sm_86+ CUDA device)\n");
    }
#else
    printf("ok: CUDA rANS & sX[16][33] kernel check skipped (non-CUDA build)\n");
#endif
    free(corrupt_hdr);
    free(corrupt_pay);
    free(bad_dec);

    tpool_destroy(tp);
    free(raw);
    free(pkt_ex);
    free(pkt_can);
    free(dec_ex);
    free(dec_can);
    free(x);
}

static void test_one_plane_and_raw_passthrough(void) {
    // 1-plane skewed byte stream (models Q3_K / Q8_0 scales + quants)
    const size_t len = 20000;
    const size_t cap = rans_capsule_bound(len);
    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *pkt = (uint8_t *)malloc(cap);
    uint8_t *dec = (uint8_t *)malloc(len);
    ck(src && pkt && dec, "allocate 1-plane and passthrough buffers");
    if (!src || !pkt || !dec) return;

    for (size_t i = 0; i < len; i++) src[i] = (uint8_t)((i * 7u) & 15u);
    size_t sz1 = rans_encode_capsule(src, len, T_Q3_K, false, pkt, cap);
    rans_capsule_hdr h1;
    memcpy(&h1, pkt, 32u);
    ck(sz1 < cap && h1.magic == RANS_MAGIC_COMP && h1.plane_mode == 0u,
       "1-plane generic rANS compresses low-entropy stream below raw 4 KiB bound");
    ck(rans_decode_capsule_cpu(pkt, sz1, len, dec, NULL) && memcmp(src, dec, len) == 0,
       "1-plane generic rANS decodes bit-identically");

    // Uniform high-entropy stream -> XNR0 raw passthrough fallback guarantees <= rans_capsule_bound!
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < len; i++) src[i] = (uint8_t)(xorshift32(&rng) & 0xFFu);
    size_t sz_raw = rans_encode_capsule(src, len, T_Q8_0, false, pkt, cap);
    rans_capsule_hdr hr;
    memcpy(&hr, pkt, 32u);
    ck(sz_raw == cap && hr.magic == RANS_MAGIC_RAW && hr.plane_mode == 0xFFu,
       "incompressible uniform stream selects bounded XNR0 raw passthrough");
    ck(rans_decode_capsule_cpu(pkt, sz_raw, len, dec, NULL) && memcmp(src, dec, len) == 0,
       "XNR0 raw passthrough decodes bit-identically");

    free(src);
    free(pkt);
    free(dec);
}

int main(void) {
    test_stdout_by_line();
    f16_init();
    test_mxfp4_two_plane_and_zero_canon();
    test_one_plane_and_raw_passthrough();
    return g_fail;
}
