// Milestone 3 gate test: NemoChonk W=1 + batched prefill forward pass,
// canonical block-32 Q8 activation + native MXFP4 0-ULP bit-exactness across
// C-reference, CPU AVX2/AVX-512 SIMD, and sm_120 CUDA, Depth-3 Gated
// DeltaProduct C-reference vs sm_120 register-fused CUDA vs Chunkwise WY
// prefill parity, and end-to-end --hot-experts VRAM/DDR5 invariance +
// CUDA buffer teardown check.
#include "nemochonk_model.h"
#include "test_stdout.h"
#include "compat.h"
#include "envelope.h"
#include "tokenizer.h"
#include "fitjson.h"
#include "fp16.h"
#include "gpu.h"
#include "json.h"
#include "model.h"
#include "nemochonk.h"
#include "pmath.h"
#include "quants.h"

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#ifdef RUNNER_GPU_METAL
#define NC_TEST_DEVICE "Metal"
#else
#define NC_TEST_DEVICE "sm_120 CUDA"
#endif

static uint16_t f32_to_bf16_t(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

typedef struct {
    char     name[192];
    char     dtype[8];
    int      n_dims;
    int64_t  shape[4];
    uint8_t *bytes;
    size_t   nbytes;
} st_item;

typedef struct {
    st_item *items;
    int      n, cap;
} st_bld;

static void sb_add(st_bld *b, const char *name, const char *dtype,
                   int n_dims, int64_t d0, int64_t d1, const void *src, size_t nbytes) {
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 256;
        b->items = realloc(b->items, sizeof(*b->items) * (size_t)b->cap);
        assert(b->items);
    }
    st_item *it = &b->items[b->n++];
    memset(it, 0, sizeof *it);
    snprintf(it->name, sizeof it->name, "%s", name);
    snprintf(it->dtype, sizeof it->dtype, "%s", dtype);
    it->n_dims = n_dims;
    it->shape[0] = d0;
    it->shape[1] = d1;
    it->bytes = malloc(nbytes ? nbytes : 1);
    assert(it->bytes);
    if (nbytes) memcpy(it->bytes, src, nbytes);
    it->nbytes = nbytes;
}

static void sb_add_bf16(st_bld *b, const char *name, int n_dims,
                        int64_t d0, int64_t d1, uint32_t seed, float scale) {
    size_t n = (size_t)d0 * (size_t)(n_dims >= 2 ? d1 : 1);
    uint16_t *buf = malloc(n * 2);
    assert(buf);
    uint32_t st = seed;
    for (size_t i = 0; i < n; i++) {
        st = st * 1664525u + 1013904223u;
        int32_t sv = (int32_t)(st >> 16) - 32768;
        float v = ((float)sv / 32768.0f) * scale;
        buf[i] = f32_to_bf16_t(v);
    }
    sb_add(b, name, "BF16", n_dims, d0, d1, buf, n * 2);
    free(buf);
}

static void sb_add_mxfp4(st_bld *b, const char *base, int64_t rows, int64_t cols,
                         int expert_id, int proj_id) {
    size_t nb_w = (size_t)rows * (size_t)(cols / 2);
    size_t nb_s = (size_t)rows * (size_t)(cols / 32);
    uint8_t *w = malloc(nb_w);
    uint8_t *sc = malloc(nb_s);
    assert(w && sc);
    static const uint8_t scales_ring[6] = { 121, 123, 125, 126, 127, 128 };
    for (size_t i = 0; i < nb_w; i++) {
        uint8_t c_even = (uint8_t)((i + (size_t)expert_id * 3u + (size_t)proj_id * 7u) & 0x0Fu);
        uint8_t c_odd  = (uint8_t)((i * 5u + (size_t)expert_id + 1u) & 0x0Fu);
        w[i] = (uint8_t)(c_even | (c_odd << 4));
    }
    for (size_t i = 0; i < nb_s; i++) {
        sc[i] = scales_ring[(i + (size_t)expert_id + (size_t)proj_id) % 6];
    }
    char nm[256];
    snprintf(nm, sizeof nm, "%s.weight", base);
    sb_add(b, nm, "U8", 2, rows, cols / 2, w, nb_w);
    snprintf(nm, sizeof nm, "%s.weight_scale", base);
    sb_add(b, nm, "U8", 2, rows, cols / 32, sc, nb_s);
    free(w);
    free(sc);
}

static void sb_write(const st_bld *b, const char *path) {
    size_t hcap = (size_t)b->n * 256 + 64;
    char *hdr = malloc(hcap);
    assert(hdr);
    size_t pos = 0;
    pos += (size_t)snprintf(hdr + pos, hcap - pos, "{");
    uint64_t off = 0;
    for (int i = 0; i < b->n; i++) {
        const st_item *it = &b->items[i];
        if (it->n_dims == 1) {
            pos += (size_t)snprintf(hdr + pos, hcap - pos,
                "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%lld],\"data_offsets\":[%" PRIu64 ",%" PRIu64 "]}",
                i ? "," : "", it->name, it->dtype, (long long)it->shape[0],
                off, off + (uint64_t)it->nbytes);
        } else {
            pos += (size_t)snprintf(hdr + pos, hcap - pos,
                "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%lld,%lld],\"data_offsets\":[%" PRIu64 ",%" PRIu64 "]}",
                i ? "," : "", it->name, it->dtype,
                (long long)it->shape[0], (long long)it->shape[1],
                off, off + (uint64_t)it->nbytes);
        }
        off += (uint64_t)it->nbytes;
    }
    pos += (size_t)snprintf(hdr + pos, hcap - pos, "}");
    while (pos % 8 != 0) hdr[pos++] = ' ';

    FILE *f = fopen(path, "wb");
    assert(f);
    uint64_t hlen = (uint64_t)pos;
    assert(fwrite(&hlen, 1, 8, f) == 8);
    assert(fwrite(hdr, 1, pos, f) == pos);
    for (int i = 0; i < b->n; i++) {
        assert(fwrite(b->items[i].bytes, 1, b->items[i].nbytes, f) == b->items[i].nbytes);
    }
    fclose(f);
    free(hdr);
}

static void sb_free(st_bld *b) {
    for (int i = 0; i < b->n; i++) free(b->items[i].bytes);
    free(b->items);
    memset(b, 0, sizeof *b);
}

// -----------------------------------------------------------------------------
// 1. Full-dimension (768 -> 4096 -> 768) MXFP4 x Canonical-Q8 0-ULP parity test
// -----------------------------------------------------------------------------
// Cross both sides of the eight-block VNNI loop on both expert products.
// MXFP4 0x7 and 0xf are +6 and -6 at E8M0 127. The zero Q8 vector
// must give zero even with those extreme weights in every lane.
static void test_mxfp4_host_tails(void) {
    enum { max_dim = 9 * 32, max_bytes = max_dim * 9 * 17 };
    uint8_t *up = malloc(max_bytes), *down = malloc(max_bytes);
    assert(up && down);
    float ref[max_dim], simd[max_dim];
    nc_q8_block z[9] = {0};
    for (int b = 0; b < max_dim * 9; ++b) {
        uint8_t *u = up + b * 17, *d = down + b * 17;
        u[0] = 127;
        d[0] = b % 3 == 0 ? 127 : (uint8_t)(b % 2);
        memset(u + 1, b % 2 ? 0x7f : 0xf7, 16);
        memset(d + 1, b % 2 ? 0xff : 0x77, 16);
    }
    for (int nb = 7; nb <= 9; ++nb) {
        const int in = nb * 32, mid = (16 - nb) * 32;
        for (int mode = 0; mode < 3; ++mode) {
            for (int b = 0; b < nb; ++b) {
                z[b].d = mode ? 1.0f / 127.0f : 0.0f;
                z[b].sum_q = 0;
                for (int k = 0; k < 32; ++k) {
                    int q = ((k < 16) != (b % 2)) ? 127 : -127;
                    z[b].qs[k] = !mode || (mode == 2 && !k) ? 0 : q;
                    z[b].sum_q += z[b].qs[k];
                }
            }
            nc_mxfp4_expert_ref_cpu(up, down, z, ref, in, mid);
            nc_mxfp4_expert_simd_cpu(up, down, z, simd, in, mid);
            assert(memcmp(ref, simd, (size_t)in * sizeof(float)) == 0);
            if (!mode) {
                for (int i = 0; i < in; ++i) assert(simd[i] == 0.0f);
            } else assert(simd[0] != 0.0f);
        }
    }
    free(up);
    free(down);
}

static void test_mxfp4_canonical_zero_ulp(void) {
    const int lat = 768;
    const int n_ff = 4096;
    const size_t w1_bytes = (size_t)n_ff * (size_t)(lat / 32) * 17u;
    const size_t w2_bytes = (size_t)lat * (size_t)(n_ff / 32) * 17u;

    uint8_t *w1 = malloc(w1_bytes);
    uint8_t *w2 = malloc(w2_bytes);
    float *z_in = malloc(sizeof(float) * (size_t)lat);
    nc_q8_block *zq = malloc(sizeof(nc_q8_block) * (size_t)(lat / 32));
    float *out_ref  = calloc((size_t)lat, sizeof(float));
    float *out_simd = calloc((size_t)lat, sizeof(float));
    float *out_cuda = calloc((size_t)lat, sizeof(float));
    assert(w1 && w2 && z_in && zq && out_ref && out_simd && out_cuda);

    // Include subnormal UE8M0 scales (0, 1) and realistic exponent range (119..129)
    static const uint8_t e_ring[10] = { 0, 1, 119, 121, 123, 125, 126, 127, 128, 129 };
    uint32_t rng = 0xC0FFEE11u;
    for (int r = 0; r < n_ff; r++) {
        for (int b = 0; b < lat / 32; b++) {
            uint8_t *blk = w1 + ((size_t)r * (size_t)(lat / 32) + (size_t)b) * 17u;
            blk[0] = e_ring[(r + b) % 10];
            for (int j = 0; j < 16; j++) {
                rng = rng * 1664525u + 1013904223u;
                blk[1 + j] = (uint8_t)(rng >> 24);
            }
        }
    }
    for (int r = 0; r < lat; r++) {
        for (int b = 0; b < n_ff / 32; b++) {
            uint8_t *blk = w2 + ((size_t)r * (size_t)(n_ff / 32) + (size_t)b) * 17u;
            blk[0] = e_ring[(r * 3 + b) % 10];
            for (int j = 0; j < 16; j++) {
                rng = rng * 1664525u + 1013904223u;
                blk[1 + j] = (uint8_t)(rng >> 24);
            }
        }
    }
    for (int i = 0; i < lat; i++) {
        rng = rng * 1664525u + 1013904223u;
        z_in[i] = ((float)((int32_t)(rng >> 16) - 32768) / 8192.0f);
    }

    nc_quantize_q8_cpu(z_in, zq, lat, 1);
    nc_mxfp4_expert_ref_cpu(w1, w2, zq, out_ref, lat, n_ff);
    nc_mxfp4_expert_simd_cpu(w1, w2, zq, out_simd, lat, n_ff);

    // 0-ULP bit-exact match between C reference and AVX2 / AVX-512 SIMD!
    for (int i = 0; i < lat; i++) {
        uint32_t ur, us;
        memcpy(&ur, &out_ref[i], 4);
        memcpy(&us, &out_simd[i], 4);
        if (ur != us) {
            fprintf(stderr, "FAIL: MXFP4 ref vs SIMD mismatch at %d: ref=%08x (%g) simd=%08x (%g)\n",
                    i, ur, out_ref[i], us, out_simd[i]);
            assert(ur == us);
        }
    }

    bool ran_device = nc_test_mxfp4_expert_cuda(w1, w2, zq, out_cuda, lat, n_ff);
    if (ran_device) {
        for (int i = 0; i < lat; i++) {
            uint32_t ur, uc;
            memcpy(&ur, &out_ref[i], 4);
            memcpy(&uc, &out_cuda[i], 4);
            if (ur != uc) {
                fprintf(stderr, "FAIL: MXFP4 ref vs " NC_TEST_DEVICE " mismatch at %d: ref=%08x (%g) device=%08x (%g)\n",
                        i, ur, out_ref[i], uc, out_cuda[i]);
                assert(ur == uc);
            }
        }
    }
    printf("ok: MXFP4 x canonical-Q8 768->4096->768 0-ULP parity (ref == SIMD%s)\n",
           ran_device ? " == " NC_TEST_DEVICE : ", device comparison unavailable");

    free(w1); free(w2); free(z_in); free(zq);
    free(out_ref); free(out_simd); free(out_cuda);
}

// -----------------------------------------------------------------------------
// 2. Full-head (H=24, K=128, V=64, T=24) Depth-3 GDP parity:
//    C-reference vs sm_120 register-fused CUDA (0-ULP) vs Chunkwise WY prefill
// -----------------------------------------------------------------------------
static void test_gdp_recurrence_and_wy(void) {
    const int H = 24, K = 128, V = 64, T = 24;
    const size_t s_elems = (size_t)H * (size_t)V * (size_t)K;
    const size_t o_elems = (size_t)T * (size_t)H * (size_t)V;

    float *q    = malloc(sizeof(float) * (size_t)T * (size_t)H * (size_t)K);
    float *k    = malloc(sizeof(float) * (size_t)T * 3u * (size_t)H * (size_t)K);
    float *v    = malloc(sizeof(float) * (size_t)T * 3u * (size_t)H * (size_t)V);
    float *dec  = malloc(sizeof(float) * (size_t)T * (size_t)H);
    float *bet  = malloc(sizeof(float) * (size_t)T * 3u * (size_t)H);
    float *gate = malloc(sizeof(float) * o_elems);
    uint16_t *nrm = malloc(sizeof(uint16_t) * (size_t)H * (size_t)V);

    float *S_ref  = calloc(s_elems, sizeof(float));
    float *O_ref  = calloc(o_elems, sizeof(float));
    float *S_wy   = calloc(s_elems, sizeof(float));
    float *O_wy   = calloc(o_elems, sizeof(float));
    float *S_cuda = calloc(s_elems, sizeof(float));
    float *O_cuda = calloc(o_elems, sizeof(float));
    assert(q && k && v && dec && bet && gate && nrm && S_ref && O_ref && S_wy && O_wy && S_cuda && O_cuda);

    uint32_t rng = 0x5150BEEFu;
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < H; h++) {
            float *qh = q + ((size_t)t * (size_t)H + (size_t)h) * (size_t)K;
            double qss = 0.0;
            for (int p = 0; p < K; p++) {
                rng = rng * 1664525u + 1013904223u;
                qh[p] = ((float)((int32_t)(rng >> 16) - 32768) / 32768.0f);
                qss += (double)qh[p] * (double)qh[p];
            }
            float qsc = 1.0f / (sqrtf((float)qss + 1e-6f) * sqrtf((float)K));
            for (int p = 0; p < K; p++) qh[p] *= qsc;

            rng = rng * 1664525u + 1013904223u;
            dec[t * H + h] = 0.80f + 0.19f * ((float)(rng >> 16) / 65535.0f);

            for (int u = 0; u < 3; u++) {
                float *kh = k + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)K;
                double kss = 0.0;
                for (int p = 0; p < K; p++) {
                    rng = rng * 1664525u + 1013904223u;
                    kh[p] = ((float)((int32_t)(rng >> 16) - 32768) / 32768.0f);
                    kss += (double)kh[p] * (double)kh[p];
                }
                float ksc = 1.0f / sqrtf((float)kss + 1e-6f);
                for (int p = 0; p < K; p++) kh[p] *= ksc;

                float *vh = v + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)V;
                for (int p = 0; p < V; p++) {
                    rng = rng * 1664525u + 1013904223u;
                    vh[p] = ((float)((int32_t)(rng >> 16) - 32768) / 16384.0f);
                }
                rng = rng * 1664525u + 1013904223u;
                bet[(t * 3 + u) * H + h] = 0.1f + 0.8f * ((float)(rng >> 16) / 65535.0f);
            }

            float *gh = gate + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V;
            for (int p = 0; p < V; p++) {
                rng = rng * 1664525u + 1013904223u;
                gh[p] = ((float)((int32_t)(rng >> 16) - 32768) / 16384.0f);
            }
        }
    }
    for (int i = 0; i < H * V; i++) {
        rng = rng * 1664525u + 1013904223u;
        nrm[i] = f32_to_bf16_t(0.75f + 0.5f * ((float)(rng >> 16) / 65535.0f));
    }

    nc_gdp_step_ref_cpu(q, k, v, dec, bet, gate, nrm, S_ref, O_ref, 1e-5f, H, K, V, T, true);
    nc_gdp_chunkwise_wy_cpu(q, k, v, dec, bet, gate, nrm, S_wy, O_wy, 1e-5f, H, K, V, T, 15, true);

    float max_wy_o = 0.0f, max_wy_s = 0.0f;
    for (size_t i = 0; i < o_elems; i++) {
        float df = fabsf(O_ref[i] - O_wy[i]);
        if (df > max_wy_o) max_wy_o = df;
    }
    for (size_t i = 0; i < s_elems; i++) {
        float df = fabsf(S_ref[i] - S_wy[i]);
        if (df > max_wy_s) max_wy_s = df;
    }
    assert(max_wy_o < 1e-5f && max_wy_s < 1e-5f);

    // Test sm_120 register-fused CUDA kernel in two stateful halves (T=12 then T=12)
    bool ran_device = nc_test_gdp_recur_cuda(q, k, v, dec, bet, gate, nrm, S_cuda, O_cuda, 1e-5f, H, K, V, 12, true);
    if (ran_device) {
        bool ok2 = nc_test_gdp_recur_cuda(
            q + 12 * H * K,
            k + 12 * 3 * H * K,
            v + 12 * 3 * H * V,
            dec + 12 * H,
            bet + 12 * 3 * H,
            gate + 12 * H * V,
            nrm, S_cuda, O_cuda + 12 * H * V, 1e-5f, H, K, V, 12, false);
        assert(ok2);

        // Assert 0-ULP bit-exact identity between C reference and sm_120 register-fused CUDA!
        for (size_t i = 0; i < o_elems; i++) {
            uint32_t ur, uc;
            memcpy(&ur, &O_ref[i], 4);
            memcpy(&uc, &O_cuda[i], 4);
            if (ur != uc) {
                fprintf(stderr, "O mismatch at i=%zu (t=%zu,h=%zu,v=%zu): ref=%08x (%.9g) device=%08x (%.9g) diff=%.9g\n",
                        i, i / (size_t)(H * V), (i / (size_t)V) % (size_t)H, i % (size_t)V,
                        ur, O_ref[i], uc, O_cuda[i], O_ref[i] - O_cuda[i]);
                break;
            }
        }
        for (size_t i = 0; i < s_elems; i++) {
            uint32_t ur, uc;
            memcpy(&ur, &S_ref[i], 4);
            memcpy(&uc, &S_cuda[i], 4);
            if (ur != uc) {
                fprintf(stderr, "S mismatch at i=%zu: ref=%08x (%.9g) device=%08x (%.9g) diff=%.9g\n",
                        i, ur, S_ref[i], uc, S_cuda[i], S_ref[i] - S_cuda[i]);
                break;
            }
        }
        assert(memcmp(O_ref, O_cuda, sizeof(float) * o_elems) == 0);
        assert(memcmp(S_ref, S_cuda, sizeof(float) * s_elems) == 0);
    }
    printf("ok: Depth-3 GDP H=24,K=128,V=64 parity (WY max_diff=%.2e%s)\n",
           (double)(max_wy_o > max_wy_s ? max_wy_o : max_wy_s),
           ran_device ? ", " NC_TEST_DEVICE " == C-ref 0-ULP" : "");

    free(q); free(k); free(v); free(dec); free(bet); free(gate); free(nrm);
    free(S_ref); free(O_ref); free(S_wy); free(O_wy); free(S_cuda); free(O_cuda);
}

// -----------------------------------------------------------------------------
// 3. End-to-end synthetic NemoChonk GGUF forward pass:
//    W=1 solo decode == T=16 batched keep-forward == --hot-experts {0,3,6,12,16} == --gpu off
// -----------------------------------------------------------------------------
// returns whether the engine ran on a device (model_nemochonk_cuda)
static bool run_model_arm(const char *gguf_path, int hot_exp, bool gpu_off, bool solo_steps,
                          const int32_t *toks, int n_toks, float *out_all, int n_vocab) {
    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 64;
    mp.n_batch = 16;
    mp.n_threads = 4;
    mp.gpu_mode = gpu_off ? GPU_OFF : GPU_AUTO;
    if (hot_exp >= 0) {
        mp.hot_experts = hot_exp;
        mp.hot_experts_given = true;
    }

    assert(model_load(&m, gguf_path, &mp));
#ifdef RUNNER_GPU_METAL
    if (gpu_off || model_nemochonk_cuda(&m))
        assert(m.route_fallback[0] == 0);
    else
        assert(strstr(m.route_fallback, "Metal"));
#endif
    if (!model_nemochonk_cuda(&m)) {
        assert(model_nemochonk_moe_layers(&m) == 2);
        assert(model_nemochonk_moe_host_layers(&m) == model_nemochonk_moe_layers(&m));
        assert(model_nemochonk_moe_hot_total(&m) == 0);
    } else if (hot_exp >= 0) {
        // on the device: each MoE layer's hot experts there, its warm ones on the CPU; all-hot leaves no host layer
        // and puts the whole model on the device
        const int nl = model_nemochonk_moe_layers(&m), hot = hot_exp < 16 ? hot_exp : 16;
        assert(nl == 2);
        assert(model_nemochonk_moe_hot_total(&m) == nl * hot);
        assert(model_nemochonk_moe_host_layers(&m) == (hot < 16 ? nl : 0));
        assert(model_weights_on_device(&m) == (hot == 16));
    }
    if (solo_steps) {
        for (int t = 0; t < n_toks; t++) {
            float *lg = model_forward(&m, toks[t], t);
            assert(lg != NULL);
            memcpy(out_all + (size_t)t * (size_t)n_vocab, lg, sizeof(float) * (size_t)n_vocab);
        }
    } else {
        assert(model_forward_batch_keep(&m, toks, n_toks, 0));
        for (int t = 0; t < n_toks; t++) {
            float *lg = model_spec_row_logits(&m, t);
            assert(lg != NULL);
            memcpy(out_all + (size_t)t * (size_t)n_vocab, lg, sizeof(float) * (size_t)n_vocab);
        }
    }
    const bool on_device = model_nemochonk_cuda(&m);
    model_free(&m);
    return on_device;
}

#ifdef RUNNER_GPU_METAL
// The first two squares sum to 1 + 2^-24, a binary32 midpoint. Each
// following 2^-54 rounds away in binary64. In reverse order the five
// small squares together move the sum above the midpoint. With epsilon
// one binary32 ulp at 1/256 the rounded inverse RMS values differ.
static void test_metal_norm_order(gpu_nc *g) {
    enum { D = 256, T = 2 };
    float x[3 * D * T] = {0}, out[D * T];
    uint16_t w[D], read[3] = { 0x3f80, 0, 0 };
    for (int i = 0; i < D; ++i) w[i] = 0x3f80;  // bfloat16 one
    uint64_t dx, dw, dr, dy;
    assert(gpu_nc_alloc(g, &dx, sizeof x) && gpu_nc_alloc(g, &dw, sizeof w));
    assert(gpu_nc_alloc(g, &dr, sizeof read) && gpu_nc_alloc(g, &dy, sizeof out));
    assert(gpu_nc_htod(g, dw, w, sizeof w) && gpu_nc_htod(g, dr, read, sizeof read));
    float eps = 0x1p-31f;
    int width = D, rows = T;
    void *plain[] = { &dx, &dw, &dy, &eps, &width, &rows };
    void *hc[] = { &dx, &dr, &dw, &dy, &eps, &width, &rows };
    for (int h = 0; h <= 1; ++h) {
        memset(x, 0, sizeof x);
        int end = (h ? 4 : 2) * D - 1;
        x[0] = x[end] = 1.0f;
        x[1] = x[end - 1] = 0x1p-12f;
        for (int i = 2; i < 7; ++i) x[i] = x[end - i] = 0x1p-27f;
        assert(gpu_nc_htod(g, dx, x, sizeof x));
        assert(gpu_nc_launch(g, h ? GPU_NC_K_HC_READ : GPU_NC_K_RMSNORM,
                             T, 1, 1, 256, 1, 1, 0, 0, h ? hc : plain));
        assert(gpu_nc_dtoh(g, out, dy, sizeof out));
        assert(out[0] == 16.0f && out[2 * D - 1] == 0x1.fffffcp+3f);
    }
    gpu_nc_free_ptr(g, dx);
    gpu_nc_free_ptr(g, dw);
    gpu_nc_free_ptr(g, dr);
    gpu_nc_free_ptr(g, dy);
    puts("ok: both Metal RMS reductions distinguish opposite orders at a rounding midpoint");
}

// The published router has 512 candidates, ten picks and 768 latent
// values. All sigmoid scores are 1/2 here. The bias changes selection
// alone, so a scale of ten gives each winner exactly unit weight.
static void test_metal_router(gpu_nc *g) {
    enum { E = 512, K = 10, L = 768 };
    uint16_t perm[E], slots[K];
    float logits[E] = {0}, bias[E] = {0}, z[L] = {0}, weights[K];
    nc_q8_block blocks[L / 32], expected[L / 32] = {0};
    for (int i = 0; i < E; ++i) perm[i] = (uint16_t)(E - 1 - i);
    bias[511] = 2.0f;
    bias[255] = bias[256] = 1.0f;
    z[L - 32] = 127.0f;
    z[L - 1] = -127.0f;
    expected[L / 32 - 1].d = 1.0f;
    expected[L / 32 - 1].qs[0] = 127;
    expected[L / 32 - 1].qs[31] = -127;
    uint64_t dl, db, dp, dz, ds, dw, dq;
    assert(gpu_nc_alloc(g, &dl, sizeof logits) && gpu_nc_alloc(g, &db, sizeof bias));
    assert(gpu_nc_alloc(g, &dp, sizeof perm) && gpu_nc_alloc(g, &dz, sizeof z));
    assert(gpu_nc_alloc(g, &ds, sizeof slots) && gpu_nc_alloc(g, &dw, sizeof weights));
    assert(gpu_nc_alloc(g, &dq, sizeof blocks));
    assert(gpu_nc_htod(g, dl, logits, sizeof logits) && gpu_nc_htod(g, dp, perm, sizeof perm));
    assert(gpu_nc_htod(g, dz, z, sizeof z) && gpu_nc_htod(g, db, bias, sizeof bias));
    float scale = 10.0f;
    int ne = E, k = K, width = L, rows = 1;
    const int picks[K] = { 511, 255, 256, 0, 1, 2, 3, 4, 5, 6 };
    for (int biased = 1; biased >= 0; --biased) {
        uint64_t b = biased ? db : 0;
        void *args[] = { &dl, &b, &dp, &dz, &ds, &dw, &dq, &scale, &ne, &k, &width, &rows };
        assert(gpu_nc_launch(g, GPU_NC_K_MOE_ROUTE, 1, 1, 1, 256, 1, 1, 0, 0, args));
        assert(gpu_nc_dtoh(g, slots, ds, sizeof slots) && gpu_nc_dtoh(g, weights, dw, sizeof weights));
        assert(gpu_nc_dtoh(g, blocks, dq, sizeof blocks));
        for (int i = 0; i < K; ++i) {
            assert(slots[i] == perm[biased ? picks[i] : i]);
            assert(weights[i] == 1.0f);
        }
        assert(!memcmp(blocks, expected, sizeof blocks));
    }
    const uint64_t bufs[] = { dl, db, dp, dz, ds, dw, dq };
    for (size_t i = 0; i < sizeof bufs / sizeof *bufs; ++i) gpu_nc_free_ptr(g, bufs[i]);
    puts("ok: Metal 512-way router, ties, bias, permutation and canonical Q8");
}

// Handles belong to one device context. An interior slice may reach the
// last byte of a live allocation, but cannot cross it or survive its free.
// The large expert comparison mixes normal and subnormal scales, so a flushed term can disappear
// in the sum. Isolate all 16 codes in W2, with each scale contributing to the output by itself.
static void test_metal_expert_scales(gpu_nc *g) {
    enum { ROWS = 32 };
    uint8_t w[ROWS][17] = {0};
    nc_q8_block q = { .d = 1.0f, .sum_q = 128, .qs = { [0] = 1, [31] = 127 } };
    int32_t task[4] = {0};
    uint32_t got[ROWS];
    const int twice[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int i = 0; i < ROWS; ++i) {
        w[i][0] = (uint8_t)(i / 16);
        w[i][1] = (uint8_t)(i % 16);
    }
    uint64_t dw, dq, dt, dout;
    assert(gpu_nc_alloc(g, &dw, sizeof w) && gpu_nc_alloc(g, &dq, sizeof q));
    assert(gpu_nc_alloc(g, &dt, sizeof task) && gpu_nc_alloc(g, &dout, sizeof got));
    assert(gpu_nc_htod(g, dw, w, sizeof w) && gpu_nc_htod(g, dq, &q, sizeof q));
    assert(gpu_nc_htod(g, dt, task, sizeof task));
    int width = 32, rows = ROWS, picks = 1, tasks = 1;
    void *args[] = { &dw, &dq, &dt, &dout, &width, &rows, &picks, &tasks };
    assert(gpu_nc_launch(g, GPU_NC_K_MXFP4_W2, 1, 1, 1, 256, 1, 1, 0, 0, args));
    assert(gpu_nc_dtoh(g, got, dout, sizeof got));
    for (int i = 0; i < ROWS; ++i) {
        // E8M0 0 and 1 mean 2^-127 and 2^-126. The E2M1 grid above uses half units.
        const int magnitude = twice[i & 7];
        float want = (float)((i & 8) && magnitude ? -magnitude : magnitude) * (i < 16 ? 0x1p-128f : 0x1p-127f);
        uint32_t bits;
        memcpy(&bits, &want, sizeof bits);
        assert(got[i] == bits);
    }
    gpu_nc_free_ptr(g, dw);
    gpu_nc_free_ptr(g, dq);
    gpu_nc_free_ptr(g, dt);
    gpu_nc_free_ptr(g, dout);
    puts("ok: Metal MXFP4 expert output preserves isolated E8M0 scales 0 and 1");
}

static void test_metal_buffer_lifetime(void) {
    gpu_nc *a = gpu_nc_open();
    if (!a) return;
    gpu_nc *b = gpu_nc_open();
    assert(b);
    test_metal_norm_order(a);
    test_metal_router(a);
    test_metal_expert_scales(a);
    long start = gpu_live_buffers();
    uint64_t x = 0, y = 0, z = 1;
    assert(gpu_nc_alloc(a, &x, 16) && gpu_nc_alloc(b, &y, 16));
    assert(gpu_live_buffers() == start + 2);
    uint32_t v[4] = { 11, 22, 33, 44 }, got[4] = {0};
    assert(gpu_nc_htod(a, x, v, sizeof v));
    assert(!gpu_nc_dtoh(b, got, x, sizeof got));
    assert(!gpu_nc_memset_zero(a, y, 4));
    assert(!gpu_nc_alloc(a, &z, SIZE_MAX) && z == 0);
    assert(!gpu_nc_htod(a, x + 13, v, 4));
    assert(!gpu_nc_dtoh(a, got, x + 16, 1));
    assert(!gpu_nc_dtoh(a, got, x + 1, SIZE_MAX));
    assert(!gpu_nc_dtod_async(a, x + 8, x, 9, 0));
    assert(gpu_nc_dtod_async(a, x + 4, x, 12, 1));
    assert(gpu_nc_memset_zero(a, x + 12, 4));
    assert(gpu_nc_dtoh_async(a, got, x, sizeof got, 1) && gpu_nc_sync(a));
    assert(got[0] == 11 && got[1] == 11 && got[2] == 22 && got[3] == 0);
    gpu_nc_free_ptr(a, x);
    assert(!gpu_nc_dtoh(a, got, x, 1));
    assert(gpu_nc_alloc(a, &z, 16) && z != x);
    gpu_nc_free_ptr(a, x);
    assert(gpu_live_buffers() == start + 2);
    assert(gpu_nc_htod_async(a, z, v, sizeof v, 0));
    gpu_nc_free_ptr(a, z);
    gpu_nc_close(a);
    gpu_nc_close(b);  // close owns the remaining allocation
    assert(gpu_live_buffers() == 0);
    puts("ok: Metal buffer ownership, slice bounds and teardown");
}
#endif

enum { M3_VOCAB = 128, M3_EXPERTS = 16 };

// Fit charges what the load takes (both from nemochonk_layout_compute). For each choice (the file's split, --draft
// mtp, --pcie-frac, all-hot, the trunk alone, --gpu off with the drafter), --info fit's JSON (model_nemochonk_fit_print)
// must plan the route the load took; its host runtime charge must equal the runtime's counted host allocations; on
// the device its device total (less a discrete device's driver headroom) must equal the load's layout, and on Metal
// the device bytes actually allocated across the load (gpu_nc_live_bytes) must equal it too: a buffer the load made
// that fit does not charge, or a charge with no buffer, fails here.
static void test_fit_charges_match_load(const char *path) {
    static const struct { int hot; bool mtp; float pcie; bool off; const char *what; } cfg[] = {
        { -1, false, 0.0f, false, "the file's split" },  { -1, true, 0.0f, false, "--draft mtp" },
        { -1, false, 0.5f, false, "--pcie-frac 0.5" },   { 16, false, 0.0f, false, "all-hot" },
        { 0, false, 0.0f, false, "the trunk alone" },    { -1, true, 0.0f, true, "--gpu off --draft mtp" },
        { -1, false, 0.0f, true, "--gpu off" },
    };
    uint64_t host_only[2] = {0, 0};
    for (size_t i = 0; i < sizeof cfg / sizeof *cfg; i++) {
        model_params mp;
        memset(&mp, 0, sizeof mp);
        mp.n_ctx = 64;
        mp.n_batch = 16;
        mp.n_threads = 4;
        mp.gpu_mode = cfg[i].off ? GPU_OFF : GPU_AUTO;
        mp.mtp = cfg[i].mtp;
        mp.pcie_frac = cfg[i].pcie;
        if (cfg[i].hot >= 0) {
            mp.hot_experts = cfg[i].hot;
            mp.hot_experts_given = true;
        }
        gguf_file g;
        assert(gguf_open(&g, path));
        fj w;
        fj_begin(&w, path);
        (void)model_nemochonk_fit_print(&g, path, 64, &mp, 1, &w);
        fj_finish(&w);
        assert(w.b.s && !w.b.failed);
        jv *j = json_parse(w.b.s, w.b.n);
        assert(j);
        jv *det = jv_get(jv_get(j, "detail"), "nemochonk");
        assert(det);
        const bool plan_dev = !strcmp(jv_str(jv_get(jv_get(j, "verdict"), "plan"), ""), "device");
        const bool unified = !strcmp(jv_str(jv_get(det, "memory"), ""), "unified");
        jv *plans = jv_get(j, "plans");
        const uint64_t host = (uint64_t)jv_num(jv_get(jv_get(plans, "host"), "required_host_bytes"), -1);
        assert(host > 0 && host != UINT64_MAX);
        // The CPU-only alternative has no expert split. It must cost the
        // same as --gpu off even when the selected route uses every expert on Metal.
        if (cfg[i].off) assert(host == (uint64_t)jv_num(jv_get(det, "ram_locked_total_bytes"), -1));
        uint64_t *same = &host_only[cfg[i].mtp ? 1 : 0];
        if (*same) assert(host == *same);
        *same = host;
        if (plan_dev && unified) {
            jv *device = jv_get(plans, "device");
            jv *where = jv_get(device, "placement");
            assert(!strcmp(jv_str(jv_get(where, "backend"), ""), "metal"));
            assert(jv_num(jv_get(device, "required_host_bytes"), -1) ==
                   jv_num(jv_get(det, "ram_locked_total_bytes"), -1) + jv_num(jv_get(where, "device_bytes"), -1));
        }
        const uint64_t fit_dev = (uint64_t)jv_num(jv_get(det, "vram_total_bytes"), -1);
        const uint64_t fit_host = (uint64_t)jv_num(jv_get(det, "host_runtime_bytes"), -1);
        const uint64_t shared = (uint64_t)jv_num(jv_get(det, "vram_dense_shared_bytes"), -1) +
                                (uint64_t)jv_num(jv_get(det, "vram_exps_hot_bytes"), -1) +
                                (uint64_t)jv_num(jv_get(det, "vram_mtp_bytes"), -1);
        jv_free(j);
        free(w.b.s);
        fj_begin(&w, path);
        (void)model_nemochonk_fit_print(&g, path, 64, &mp, 2, &w);
        fj_finish(&w);
        j = json_parse(w.b.s, w.b.n);
        det = jv_get(jv_get(j, "detail"), "nemochonk");
        assert(det);
        const uint64_t two_dev = (uint64_t)jv_num(jv_get(det, "vram_total_bytes"), -1);
        const uint64_t two_host = (uint64_t)jv_num(jv_get(det, "host_runtime_bytes"), -1);
        jv_free(j);
        free(w.b.s);
        gguf_close(&g);

        const long long live0 = gpu_nc_live_bytes();
        model_t m;
        memset(&m, 0, sizeof m);
        assert(model_load(&m, path, &mp));
        const long long live1 = gpu_nc_live_bytes();
        const bool dev = model_nemochonk_cuda(&m);
        const uint64_t load_dev = model_nemochonk_device_bytes(&m), opt_dev = model_nemochonk_opt_pool_bytes(&m);
        const uint64_t min_dev = load_dev >= opt_dev ? load_dev - opt_dev : load_dev;
        const uint64_t load_host = model_nemochonk_host_bytes(&m);
        if (dev != plan_dev || load_host != fit_host ||
            (dev && min_dev + (unified ? 0ULL : (224ULL << 20)) != fit_dev) ||
            (dev && live0 >= 0 && live1 >= 0 && (uint64_t)(live1 - live0) != load_dev)) {
            fprintf(stderr, "FAIL: fit vs load (%s): plan %s / route %s; host %" PRIu64 " / %" PRIu64 "; device %" PRIu64
                            " / %" PRIu64 " (opt %" PRIu64 ", allocated %lld)\n", cfg[i].what, plan_dev ? "device" : "host",
                    dev ? "device" : "host", fit_host, load_host, fit_dev, min_dev, opt_dev, live1 - live0);
            assert(0);
        }
        // A sibling adds a full private runtime and no second weight allocation.
        // Leave the first slot partway through a sequence and advance the other.
        model_t *second = calloc(1, sizeof *second);
        assert(second);
        mp.vram_sibling_slot = true;
        mp.nc_weights_from = &m;
        // An unknown file identity cannot justify sharing even at the same path.
        if (dev && i == 0) {
            assert(m.file_id_ok);
            m.file_id_ok = false;
            assert(model_load(second, path, &mp));
            assert(model_nemochonk_device_bytes(second) - model_nemochonk_opt_pool_bytes(second) == min_dev);
            if (live0 >= 0) assert(gpu_nc_live_bytes() - live1 == (long long)model_nemochonk_device_bytes(second));
            model_free(second);
            memset(second, 0, sizeof *second);
            m.file_id_ok = true;
        }
        assert(model_load(second, path, &mp));
        assert(model_nemochonk_cuda(second) == dev);
        const uint64_t extra = model_nemochonk_device_bytes(second);
        if (dev) {
            assert(shared > 0 && shared < min_dev);
            assert(extra == min_dev - shared);
            assert(two_dev == fit_dev + extra);
            if (live0 >= 0) assert(gpu_nc_live_bytes() - live1 == (long long)extra);
        }
        assert(two_host == load_host + model_nemochonk_host_bytes(second));
        model_t *first_free = i % 2 ? second : &m, *survivor = i % 2 ? &m : second;
        assert(model_forward(survivor, 7, 0));
        assert(model_forward(first_free, 7, 0));
        float *row = model_forward(first_free, 11, 1);
        float expected[M3_VOCAB];
        assert(row);
        memcpy(expected, row, sizeof expected);
        assert(model_forward(first_free, 13, 2));
        model_free(first_free);
        if (dev && live0 >= 0) assert(gpu_nc_live_bytes() == live1);
        float *actual = model_forward(survivor, 11, 1);
        assert(actual && !memcmp(actual, expected, sizeof expected));
        model_free(survivor);
        free(second);
        assert(gpu_nc_live_bytes() == live0);
    }
    printf("ok: --info fit charges what each load takes (the file's split, --draft mtp, --pcie-frac, all-hot, the "
           "trunk alone, --gpu off): route, host runtime, device total%s\n",
           gpu_nc_live_bytes() >= 0 ? " and the device bytes allocated" : "");
}

// Synthetic GDP, MQA, dense FFN, shortcut MoE and MTP blocks shared with the adapter CLI tests.
static void nc_m3_synth(const char *dir, const char *out_path) {
    const int D = 64, FF = 128, V = M3_VOCAB;
    const int H_mqa = 4, HKV = 1, HD = 32;
    const int IDX_H = 2, IDX_D = 32;
    const int GDP_H = 2, GDP_QK = 32, GDP_V = 32, GDP_K = 4;
    const int E = M3_EXPERTS, E_USED = 4, E_FF = 64, LAT = 32;

    char params_path[512], st_path[512];
    snprintf(params_path, sizeof params_path, "%s/params.json", dir);
    snprintf(st_path, sizeof st_path, "%s/consolidated.safetensors", dir);

    FILE *pf = fopen(params_path, "wb");
    assert(pf);
    fprintf(pf,
        "{\n"
        "  \"dim\": %d, \"n_layers\": 7, \"hidden_dim\": %d, \"vocab_size\": %d,\n"
        "  \"max_position_embeddings\": 2048, \"n_heads\": %d, \"n_kv_heads\": %d, \"head_dim\": %d,\n"
        "  \"norm_eps\": 1e-5, \"rope_theta\": 10000.0, \"squared_relu_tanh_clamp_scale\": 16.0,\n"
        "  \"hybrid_layer_pattern\": \"M-M*EME\",\n"
        "  \"residual\": {\"wide_residual\": {\"num_residuals\": 3, \"retention\": {\"max_forget\": 0.1}}},\n"
        "  \"moe\": {\"num_experts\": %d, \"num_experts_per_tok\": %d, \"num_shared_experts\": 1,\n"
        "            \"expert_hidden_dim\": %d, \"expert_latent_dim\": %d, \"routed_scale\": 3.16,\n"
        "            \"renorm_strategy\": \"NORMALIZED_SIGMOID\", \"router_bias_space\": \"score\", \"shortcut_moe_pos1\": true},\n"
        "  \"gdp\": {\"n_qk_heads\": %d, \"n_v_heads\": %d, \"qk_head_dim\": %d, \"v_head_dim\": %d,\n"
        "            \"conv_kernel_size\": %d, \"num_householder\": 3, \"decay\": {\"lower_bound\": null}},\n"
        "  \"dsa\": {\"n_heads\": %d, \"head_dim\": %d, \"topk\": 64, \"norm_eps\": 1e-6, \"rope_head_dim\": 0},\n"
        "  \"mtp\": {\"n_layers\": 1, \"depth\": 3, \"is_moe\": true, \"shortcut_moe\": true}\n"
        "}\n",
        D, FF, V, H_mqa, HKV, HD, E, E_USED, E_FF, LAT, GDP_H, GDP_H, GDP_QK, GDP_V, GDP_K, IDX_H, IDX_D);
    fclose(pf);

    st_bld b = { 0 };
    sb_add_bf16(&b, "tok_embeddings.weight", 2, V, D, 100, 0.4f);
    sb_add_bf16(&b, "output.weight", 2, V, D, 101, 0.4f);
    sb_add_bf16(&b, "norm.weight", 1, D, 1, 102, 1.0f);
    sb_add_bf16(&b, "wide_residual_readout.read_logit", 1, 3, 1, 103, 0.5f);

    const int gdp_subs[3] = { 0, 2, 5 };
    for (int gi = 0; gi < 3; gi++) {
        int sub = gdp_subs[gi];
        char nm[160];
        uint32_t sd = 200u + (uint32_t)sub * 30u;
        snprintf(nm, sizeof nm, "layers.%d.attention_norm.weight", sub); sb_add_bf16(&b, nm, 1, D, 1, sd+1, 1.0f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.reader.read_logit", sub); sb_add_bf16(&b, nm, 1, 3, 1, sd+2, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.writer.write_logit", sub); sb_add_bf16(&b, nm, 1, 3, 1, sd+3, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.writer.discount.retention_logit", sub); sb_add_bf16(&b, nm, 1, 3, 1, sd+4, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wq.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK, D, sd+5, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wk.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK*3, D, sd+6, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wv.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_V*3, D, sd+7, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wo_gate.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_V, D, sd+8, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wo.weight", sub); sb_add_bf16(&b, nm, 2, D, GDP_H*GDP_V, sd+9, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.q_conv1d.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK, GDP_K, sd+10, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.k_conv1d.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK*3, GDP_K, sd+11, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.v_conv1d.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_V*3, GDP_K, sd+12, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.w_decay.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H, D, sd+13, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.w_beta.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*3, D, sd+14, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.decay.A_log", sub); sb_add_bf16(&b, nm, 1, GDP_H, 1, sd+15, 0.5f);
        snprintf(nm, sizeof nm, "layers.%d.attention.decay.dt_bias", sub); sb_add_bf16(&b, nm, 1, GDP_H, 1, sd+16, 0.2f);
        snprintf(nm, sizeof nm, "layers.%d.attention.o_norm.weight", sub); sb_add_bf16(&b, nm, 1, GDP_H*GDP_V, 1, sd+17, 1.0f);
    }

    sb_add_bf16(&b, "layers.1.ffn_norm.weight", 1, D, 1, 501, 1.0f);
    sb_add_bf16(&b, "layers.1.ffn_connection.reader.read_logit", 1, 3, 1, 502, 0.5f);
    sb_add_bf16(&b, "layers.1.ffn_connection.writer.write_logit", 1, 3, 1, 503, 0.5f);
    sb_add_bf16(&b, "layers.1.ffn_connection.writer.discount.retention_logit", 1, 3, 1, 504, 0.5f);
    sb_add_bf16(&b, "layers.1.ffn.ffn.w1.weight", 2, FF, D, 505, 0.45f);
    sb_add_bf16(&b, "layers.1.ffn.ffn.w2.weight", 2, D, FF, 506, 0.45f);

    const char *mqa_pfxs[2] = { "layers.3", "mtp_layers.0" };
    for (int mi = 0; mi < 2; mi++) {
        const char *pfx = mqa_pfxs[mi];
        char nm[192];
        uint32_t sd = 700u + (uint32_t)mi * 50u;
        snprintf(nm, sizeof nm, "%s.attention_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+1, 1.0f);
        if (mi == 0) {
            snprintf(nm, sizeof nm, "%s.attention_connection.reader.read_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+2, 0.5f);
            snprintf(nm, sizeof nm, "%s.attention_connection.writer.write_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+3, 0.5f);
            snprintf(nm, sizeof nm, "%s.attention_connection.writer.discount.retention_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+4, 0.5f);
        }
        snprintf(nm, sizeof nm, "%s.attention.wq.weight", pfx); sb_add_bf16(&b, nm, 2, H_mqa*HD, D, sd+5, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wk.weight", pfx); sb_add_bf16(&b, nm, 2, HKV*HD, D, sd+6, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wv.weight", pfx); sb_add_bf16(&b, nm, 2, HKV*HD, D, sd+7, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wo.weight", pfx); sb_add_bf16(&b, nm, 2, D, H_mqa*HD, sd+8, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.q_input_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+9, 1.0f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.q_input_norm.bias", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+10, 0.1f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.k_norm.weight", pfx); sb_add_bf16(&b, nm, 1, IDX_D, 1, sd+11, 1.0f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.k_norm.bias", pfx); sb_add_bf16(&b, nm, 1, IDX_D, 1, sd+12, 0.1f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.wq_b.weight", pfx); sb_add_bf16(&b, nm, 2, IDX_H*IDX_D, D, sd+13, 0.3f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.wk.weight", pfx); sb_add_bf16(&b, nm, 2, IDX_D, D, sd+14, 0.3f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.weights_proj.weight", pfx); sb_add_bf16(&b, nm, 2, IDX_H, D, sd+15, 0.3f);
    }

    const char *moe_pfxs[3] = { "layers.3", "layers.5", "mtp_layers.0" };
    for (int mi = 0; mi < 3; mi++) {
        const char *pfx = moe_pfxs[mi];
        char nm[192];
        uint32_t sd = 900u + (uint32_t)mi * 100u;
        snprintf(nm, sizeof nm, "%s.ffn_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+1, 1.0f);
        if (mi < 2) {
            snprintf(nm, sizeof nm, "%s.ffn_connection.reader.read_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+2, 0.5f);
            snprintf(nm, sizeof nm, "%s.ffn_connection.writer.write_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+3, 0.5f);
            snprintf(nm, sizeof nm, "%s.ffn_connection.writer.discount.retention_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+4, 0.5f);
            snprintf(nm, sizeof nm, "%s.shortcut_moe_reader.read_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+5, 0.5f);
        }
        snprintf(nm, sizeof nm, "%s.shortcut_moe_pre_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+6, 1.0f);
        snprintf(nm, sizeof nm, "%s.gate.weight", pfx); sb_add_bf16(&b, nm, 2, E, D, sd+7, 0.4f);

        float rbias[16];
        for (int e = 0; e < E; e++) rbias[e] = (float)(e * 0.15f) - 1.0f;
        snprintf(nm, sizeof nm, "%s.router_biases", pfx);
        sb_add(&b, nm, "F32", 1, E, 1, rbias, sizeof(rbias));

        snprintf(nm, sizeof nm, "%s.routed_expert_down_proj.weight", pfx); sb_add_bf16(&b, nm, 2, LAT, D, sd+8, 0.35f);
        snprintf(nm, sizeof nm, "%s.routed_expert_norm.weight", pfx); sb_add_bf16(&b, nm, 1, LAT, 1, sd+9, 1.0f);
        snprintf(nm, sizeof nm, "%s.routed_expert_up_proj.weight", pfx); sb_add_bf16(&b, nm, 2, D, LAT, sd+10, 0.35f);
        snprintf(nm, sizeof nm, "%s.shared_experts.w1.weight", pfx); sb_add_bf16(&b, nm, 2, E_FF, D, sd+11, 0.35f);
        snprintf(nm, sizeof nm, "%s.shared_experts.w2.weight", pfx); sb_add_bf16(&b, nm, 2, D, E_FF, sd+12, 0.35f);
        for (int e = 0; e < E; e++) {
            snprintf(nm, sizeof nm, "%s.experts.%d.w1", pfx, e);
            sb_add_mxfp4(&b, nm, E_FF, LAT, e + mi * 17, 1);
            snprintf(nm, sizeof nm, "%s.experts.%d.w2", pfx, e);
            sb_add_mxfp4(&b, nm, LAT, E_FF, e + mi * 17, 2);
        }
    }
    sb_add_bf16(&b, "mtp_linear.weight", 2, D, 2 * D, 1300, 0.35f);
    sb_add_bf16(&b, "mtp_norm_e.weight", 1, D, 1, 1301, 1.0f);
    sb_add_bf16(&b, "mtp_norm_h.weight", 1, D, 1, 1302, 1.0f);
    sb_add_bf16(&b, "mtp_norm.weight", 1, D, 1, 1303, 1.0f);

    sb_write(&b, st_path);
    sb_free(&b);

    nemochonk_derive_opts dopts = {
        .src_path = dir,
        .out_path = out_path,
        .dense_quant = T_Q8_0,
        .gate_quant = T_BF16,
        .hot_experts = 6,
        .n_threads = 4,
        .no_mtp = false,
    };
    assert(nemochonk_derive_ingest(&dopts) == 0);
}

// the derive source nc_m3_synth wrote into dir, and dir
static void nc_m3_synth_clean(const char *dir) {
    char p[600];
    snprintf(p, sizeof p, "%s/consolidated.safetensors", dir); unlink(p);
    snprintf(p, sizeof p, "%s/params.json", dir); unlink(p);
    rmdir(dir);
}

// LoRA training on the CPU route (model_nemochonk_lora_backward), on the synthetic model with an adapter on every
// hooked projection (rank 4, B filled so every site acts):
//  1. the training forward is the inference forward: its logits equal the batched inference logits bit for bit, at
//     T = 14 (every attention dense) and T = 80 (past the indexer's top-64: the last 16 rows attend over a selection);
//  2. the backward's loss is the summed cross-entropy of those logits (in double, as computed here);
//  3. its gradient is the loss's: under RUNNER_TEST_NC_BW_EXACT (no FP8 cache, no Q8 expert inputs, the selections
//     and expert choices of the first call kept) a central difference on chosen A and B entries matches dA/dB at one
//     site of every kind: each GDP projection (the recurrence carries the early tokens' A entries across time), the
//     MQA projections (at T = 80 their keys reach the selected rows), the dense FFN and the shared expert, within
//     2e-2 of the gradient's scale; a dropped or mis-signed adjoint is off by its whole size.
static double nc_ce_sum(const float *lg, const int32_t *toks, int T, int V) {
    double tot = 0.0;
    for (int t = 0; t + 1 < T; t++) {
        const float *r = lg + (size_t)t * V;
        float mx = r[0];
        for (int j = 1; j < V; j++) if (r[j] > mx) mx = r[j];
        double sum = 0.0;
        for (int j = 0; j < V; j++) sum += exp((double)r[j] - (double)mx);
        tot += ((double)mx + log(sum)) - (double)r[toks[t + 1]];
    }
    return tot;
}

static void test_lora_training(const char *path) {
    enum { TMAX = 80, V = M3_VOCAB };
    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 128;
    mp.n_batch = 128;
    mp.n_threads = 4;
    mp.gpu_mode = GPU_OFF;
    assert(model_load(&m, path, &mp));
    assert(model_lora_train_init(&m, 4, 8.0f, 7));
    uint64_t st = 0x9E3779B97F4A7C15ull;
    int sites = 0;
    for (int l = 0; l < model_nemochonk_n_block(&m); l++)
        for (int sl = 0; sl < LW_SLOTS; sl++) {
            int cnt = 0;
            float *bp = model_lora_param(&m, l, sl, 1, &cnt);
            if (!bp) continue;
            sites++;
            for (int i = 0; i < cnt; i++) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                bp[i] = ((float)(int32_t)(uint32_t)(st >> 32) / 2147483648.0f) * 0.05f;
            }
        }
    assert(sites == 31);
    int32_t toks[TMAX];
    for (int t = 0; t < TMAX; t++) toks[t] = (int32_t)(t == 0 ? 1 : 1 + (t * 37 + 11) % (V - 1));
    float *a = malloc(sizeof(float) * TMAX * V), *b = malloc(sizeof(float) * TMAX * V);
    assert(a && b);
    static const int Ts[2] = { 14, TMAX };
    for (int ti = 0; ti < 2; ti++) {
        const int T = Ts[ti];
        assert(model_forward_batch_keep(&m, toks, T, 0));
        for (int t = 0; t < T; t++) memcpy(a + (size_t)t * V, model_spec_row_logits(&m, t), sizeof(float) * V);
        assert(model_nemochonk_train_logits(&m, toks, T, b));
        if (memcmp(a, b, sizeof(float) * (size_t)T * V) != 0) {
            fprintf(stderr, "FAIL: T=%d: the training forward's logits differ from the inference forward's\n", T);
            assert(0);
        }
        double loss = 0.0;
        model_lora_grad_zero(&m);
        assert(model_lora_backward(&m, toks, T, &loss));
        const double want = nc_ce_sum(a, toks, T, V);
        if (loss != want) {
            fprintf(stderr, "FAIL: T=%d: backward loss %.17g, cross-entropy of the logits %.17g\n", T, loss, want);
            assert(0);
        }
    }
    // the gradient against central differences, exact mode
    plat_setenv("RUNNER_TEST_NC_BW_EXACT", "1");
    // A longer window must discard all earlier choices before the first
    // layer starts caching new ones. Compare to an explicit fresh window.
    assert(model_nemochonk_train_logits(&m, toks, Ts[0], a));
    assert(model_nemochonk_train_logits(&m, toks, TMAX, a));
    model_nemochonk_bw_unfreeze(&m);
    assert(model_nemochonk_train_logits(&m, toks, TMAX, b));
    assert(memcmp(a, b, sizeof(float) * TMAX * V) == 0);
    typedef struct { int l, slot; const char *name; } nc_fd_site;
    static const nc_fd_site fd_sites[] = {
        { 0, LW_Q, "GDP attn_q" }, { 0, LW_K, "GDP attn_k" }, { 0, LW_V, "GDP attn_v" }, { 1, LW_ZGATE, "GDP attn_gate" },
        { 0, LW_ALPHA, "GDP ssm_alpha" }, { 3, LW_BETA, "GDP ssm_beta" }, { 1, LW_O, "GDP attn_output" },
        { 2, LW_Q, "MQA attn_q" }, { 2, LW_K, "MQA attn_k" }, { 2, LW_V, "MQA attn_v" }, { 2, LW_O, "MQA attn_output" },
        { 0, LW_UP, "dense ffn_up" }, { 0, LW_DOWN, "dense ffn_down" },
        { 2, LW_UP, "shared ffn_up_shexp" }, { 3, LW_DOWN, "shared ffn_down_shexp" },
    };
    double worst = 0.0;
    for (int ti = 0; ti < 2; ti++) {
        const int T = Ts[ti];
        model_nemochonk_bw_unfreeze(&m);
        double l0 = 0.0;
        model_lora_grad_zero(&m);
        assert(model_lora_backward(&m, toks, T, &l0));   // freezes the selections and expert choices
        for (size_t k = 0; k < sizeof fd_sites / sizeof *fd_sites; k++)
            for (int which = 0; which < 2; which++) {
                int cnt = 0, gcnt = 0;
                float *pp = model_lora_param(&m, fd_sites[k].l, fd_sites[k].slot, which, &cnt);
                // the gradient fresh (the differences' own calls below add into every site's buffers)
                model_lora_grad_zero(&m);
                assert(model_lora_backward(&m, toks, T, &l0));
                const float *g = model_lora_gradbuf(&m, fd_sites[k].l, fd_sites[k].slot, which, &gcnt);
                assert(pp && g && cnt == gcnt);
                double gscale = 0.0;
                for (int i = 0; i < cnt; i++) if (fabs(g[i]) > gscale) gscale = fabs(g[i]);
                float *gsave = malloc(sizeof(float) * (size_t)cnt);
                assert(gsave);
                memcpy(gsave, g, sizeof(float) * (size_t)cnt);
                for (int pick = 0; pick < 3; pick++) {
                    int i = 0;   // the largest gradient entry, then two spread ones
                    if (pick == 0) { for (int j = 1; j < cnt; j++) if (fabs(gsave[j]) > fabs(gsave[i])) i = j; }
                    else i = (int)((uint64_t)(pick * 7919 + k * 131 + which * 17) % (uint64_t)cnt);
                    const float keep = pp[i], h = 1e-2f;
                    double lp = 0.0, lm = 0.0;
                    pp[i] = keep + h;
                    assert(model_lora_backward(&m, toks, T, &lp));
                    pp[i] = keep - h;
                    assert(model_lora_backward(&m, toks, T, &lm));
                    pp[i] = keep;
                    const double fd = (lp - lm) / (2.0 * (double)h), an = gsave[i];
                    const double err = fabs(fd - an) / (gscale > 1e-6 ? gscale : 1e-6);
                    if (err > worst) worst = err;
                    if (err > 2e-2) {
                        fprintf(stderr, "FAIL: T=%d %s %s[%d]: analytic %.6g, central difference %.6g (scale %.3g)\n", T,
                                fd_sites[k].name, which ? "B" : "A", i, an, fd, gscale);
                        assert(0);
                    }
                }
                free(gsave);
            }
    }
    plat_setenv("RUNNER_TEST_NC_BW_EXACT", "0");
    model_nemochonk_bw_unfreeze(&m);
    free(a); free(b);
    model_free(&m);
    printf("ok: nemochonk LoRA training (CPU): the training forward == the inference forward and the loss == its "
           "cross-entropy at T=14 and T=80 (sparse past top-64); dA/dB == central differences at 15 sites (GDP x7, MQA "
           "x4, dense up/down, shared up/down), worst %.2e of the gradient's scale\n", worst);
}

static void test_end_to_end_hot_warm_invariance(void) {
#ifdef RUNNER_GPU_METAL
    test_metal_buffer_lifetime();
#endif
    char dir_tmpl[] = "/tmp/test-nemochonk-m3-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir);
    char out_path[512];
    snprintf(out_path, sizeof out_path, "%s/m3-synth.gguf", dir);
    nc_m3_synth(dir, out_path);
    const int V = M3_VOCAB;
    test_lora_training(out_path);

    const int n_toks = 12;
    const int32_t toks[12] = { 1, 41, 52, 63, 74, 85, 96, 107, 118, 45, 58, 79 };
    const size_t total_f = (size_t)n_toks * (size_t)V;

    // Warm up driver once before recording baseline gpu_live_buffers()
    {
        gpu_nc *warm = gpu_nc_open();
        if (warm) gpu_nc_close(warm);
    }
    long bufs_before = gpu_live_buffers();

    float *lg_base = calloc(total_f, sizeof(float));
    float *lg_arm  = calloc(total_f, sizeof(float));
    assert(lg_base && lg_arm);

    // Reference arm: default hot=6, W=1 solo decode steps
    test_fit_charges_match_load(out_path);
#ifdef RUNNER_GPU_METAL
    if (bufs_before == 0) {
        assert(!plat_setenv("RUNNER_METAL_INIT_INJECT_FAILURE", "device"));
        test_fit_charges_match_load(out_path);
        assert(!plat_setenv("RUNNER_METAL_INIT_INJECT_FAILURE", "0"));
    }
#endif
    run_model_arm(out_path, 6, false, true, toks, n_toks, lg_base, V);
    for (size_t i = 0; i < total_f; i++) assert(isfinite(lg_base[i]));

    // Arm 2: default hot=6, T=12 batched keep-forward -> MUST be 0-ULP bit-identical to W=1 solo!
    run_model_arm(out_path, 6, false, false, toks, n_toks, lg_arm, V);
    assert(memcmp(lg_base, lg_arm, sizeof(float) * total_f) == 0);

    // Arms 3..6: --hot-experts {0, 3, 12, 16} -> MUST all be 0-ULP bit-identical!
    const int hot_splits[4] = { 0, 3, 12, 16 };
    for (int s = 0; s < 4; s++) {
        run_model_arm(out_path, hot_splits[s], false, (s & 1) != 0, toks, n_toks, lg_arm, V);
        if (memcmp(lg_base, lg_arm, sizeof(float) * total_f) != 0) {
            for (size_t i = 0; i < total_f; i++) {
                if (memcmp(&lg_base[i], &lg_arm[i], 4) != 0) {
                    fprintf(stderr, "FAIL: hot=%d split differed at idx %zu: base=%g arm=%g\n",
                            hot_splits[s], i, lg_base[i], lg_arm[i]);
                    break;
                }
            }
            assert(memcmp(lg_base, lg_arm, sizeof(float) * total_f) == 0);
        }
    }

    // Arm 7: --gpu off (100% CPU multi-threaded execution) -> ALSO 0-ULP bit-identical!
    run_model_arm(out_path, 0, true, false, toks, n_toks, lg_arm, V);
    assert(memcmp(lg_base, lg_arm, sizeof(float) * total_f) == 0);

#ifdef RUNNER_GPU_METAL
    // The Metal device path: the trunk on the device and the
    // routed experts on the CPU (--hot-experts 0), solo decode and batched prefill; then 3, 6 and 16 of the 16 experts
    // hot on the device (MXFP4), the rest on the CPU.
    // Each must have run on the device and give the CPU's logits, 0 ULP.
    if (bufs_before == 0) {
        static const int dev_hot[] = { 0, 0, 3, 6, 16 };   // the trunk alone, then experts on the device too
        for (int a = 0; a < 5; a++) {
            const int solo = a == 1 || a == 3;
            const bool dev = run_model_arm(out_path, dev_hot[a], false, solo != 0, toks, n_toks, lg_arm, V);
            assert(dev);
            if (memcmp(lg_base, lg_arm, sizeof(float) * total_f) != 0) {
                size_t nd = 0;
                for (size_t i = 0; i < total_f; i++)
                    if (memcmp(&lg_base[i], &lg_arm[i], 4) != 0 && nd++ < 5)
                        fprintf(stderr, "FAIL: metal %s idx %zu (token %zu): cpu=%a metal=%a\n",
                                solo ? "solo" : "batched", i, i / (size_t)V, lg_base[i], lg_arm[i]);
                fprintf(stderr, "FAIL: metal hot=%d %s: %zu of %zu logits differ from the CPU\n", dev_hot[a],
                        solo ? "solo" : "batched", nd, total_f);
                assert(0);
            }
        }
        printf("ok: Metal device trunk (experts on the CPU) == CPU 0-ULP, solo and batched; hot experts on the "
               "device (MXFP4) at 3, 6 and 16 of 16 == CPU 0-ULP\n");

        // Device creation and an allocation after the first weight upload.
        const char *faults[] = { "device", "state" };
        for (size_t i = 0; i < sizeof faults / sizeof faults[0]; i++) {
            assert(!plat_setenv("RUNNER_METAL_INIT_INJECT_FAILURE", faults[i]));
            assert(!run_model_arm(out_path, M3_EXPERTS, false, false, toks, n_toks, lg_arm, V));
            assert(!plat_setenv("RUNNER_METAL_INIT_INJECT_FAILURE", "0"));
            assert(gpu_live_buffers() == bufs_before);
            assert(memcmp(lg_base, lg_arm, sizeof(float) * total_f) == 0);
        }
    }
#endif

    // An all-hot request with --gpu off must still count every MoE layer on the host.
    run_model_arm(out_path, M3_EXPERTS, true, true, toks, n_toks, lg_arm, V);
    assert(memcmp(lg_base, lg_arm, sizeof(float) * total_f) == 0);

    // Row-tiled warm-expert dispatch: when n_threads (12) exceeds active warm
    // expert groups (4 at T=1 with E_USED=4, E_FF=64 -> 8 32-row W1 tiles),
    // decode must fan out across > 4 pool workers instead of capping at
    // n_groups (4), while keeping 0-ULP bit-identity solo and batched.
    {
        for (int solo = 0; solo <= 1; solo++) {
            model_t mt;
            memset(&mt, 0, sizeof mt);
            model_params mpt;
            memset(&mpt, 0, sizeof mpt);
            mpt.n_ctx = 64;
            mpt.n_batch = 16;
            mpt.n_threads = 12;
            mpt.gpu_mode = GPU_OFF;
            assert(model_load(&mt, out_path, &mpt));
            if (solo) {
                for (int t = 0; t < n_toks; t++) {
                    float *lg = model_forward(&mt, toks[t], t);
                    assert(lg != NULL);
                    if (t == 0) {
                        int used_w = nc_test_warm_last_workers();
                        if (used_w <= 4) {
                            fprintf(stderr, "FAIL: T=1 warm experts capped at %d workers on 12-thread pool (expected > 4 via row tiling)\n", used_w);
                            assert(used_w > 4);
                        }
                    }
                    memcpy(lg_arm + (size_t)t * (size_t)V, lg, sizeof(float) * (size_t)V);
                }
            } else {
                assert(model_forward_batch_keep(&mt, toks, n_toks, 0));
                for (int t = 0; t < n_toks; t++) {
                    float *lg = model_spec_row_logits(&mt, t);
                    assert(lg != NULL);
                    memcpy(lg_arm + (size_t)t * (size_t)V, lg, sizeof(float) * (size_t)V);
                }
            }
            assert(memcmp(lg_base, lg_arm, sizeof(float) * total_f) == 0);
            model_free(&mt);
        }
        printf("ok: 12-thread row-tiled warm-expert dispatch wakes > n_groups workers at T=1 with 0-ULP bit-identity\n");
    }

    long bufs_after = gpu_live_buffers();
    assert(bufs_before == bufs_after);

    printf("ok: end-to-end synthetic NemoChonk forward 0-ULP invariant across W=1, T=12 batch, "
           "hot={0,3,6,12,16}, and --gpu off (live_buffers %ld -> %ld)\n",
           bufs_before, bufs_after);

    free(lg_base);
    free(lg_arm);

    char rm_path[600];
    snprintf(rm_path, sizeof rm_path, "%s.derive.json", out_path); unlink(rm_path);
    snprintf(rm_path, sizeof rm_path, "%s.README.md", out_path); unlink(rm_path);
    unlink(out_path);
    nc_m3_synth_clean(dir);
}

static void nc_m3_synth_256_nexp(const char *dir, bool two_moe, int n_exp) {
    const int D = 256, FF = 512, V = M3_VOCAB;
    const int H_mqa = 8, HKV = 1, HD = 32;
    const int IDX_H = 2, IDX_D = 32;
    const int GDP_H = 8, GDP_QK = 32, GDP_V = 32, GDP_K = 4;
    const int E = n_exp, E_USED = 4, E_FF = 256, LAT = 256;

    char params_path[512], st_path[512];
    snprintf(params_path, sizeof params_path, "%s/params.json", dir);
    snprintf(st_path, sizeof st_path, "%s/consolidated.safetensors", dir);

    FILE *pf = fopen(params_path, "wb");
    assert(pf);
    fprintf(pf,
        "{\n"
        "  \"dim\": %d, \"n_layers\": %d, \"hidden_dim\": %d, \"vocab_size\": %d,\n"
        "  \"max_position_embeddings\": 2048, \"n_heads\": %d, \"n_kv_heads\": %d, \"head_dim\": %d,\n"
        "  \"norm_eps\": 1e-5, \"rope_theta\": 10000.0, \"squared_relu_tanh_clamp_scale\": 16.0,\n"
        "  \"hybrid_layer_pattern\": \"%s\",\n"
        "  \"residual\": {\"wide_residual\": {\"num_residuals\": 3, \"retention\": {\"max_forget\": 0.1}}},\n"
        "  \"moe\": {\"num_experts\": %d, \"num_experts_per_tok\": %d, \"num_shared_experts\": 1,\n"
        "            \"expert_hidden_dim\": %d, \"expert_latent_dim\": %d, \"routed_scale\": 3.16,\n"
        "            \"renorm_strategy\": \"NORMALIZED_SIGMOID\", \"router_bias_space\": \"score\", \"shortcut_moe_pos1\": true},\n"
        "  \"gdp\": {\"n_qk_heads\": %d, \"n_v_heads\": %d, \"qk_head_dim\": %d, \"v_head_dim\": %d,\n"
        "            \"conv_kernel_size\": %d, \"num_householder\": 3, \"decay\": {\"lower_bound\": null}},\n"
        "  \"dsa\": {\"n_heads\": %d, \"head_dim\": %d, \"topk\": 64, \"norm_eps\": 1e-6, \"rope_head_dim\": 0},\n"
        "  \"mtp\": {\"n_layers\": 1, \"depth\": 3, \"is_moe\": true, \"shortcut_moe\": true}\n"
        "}\n",
        D, two_moe ? 6 : 4, FF, V, H_mqa, HKV, HD, two_moe ? "M-*EME" : "M-*E",
        E, E_USED, E_FF, LAT, GDP_H, GDP_H, GDP_QK, GDP_V, GDP_K, IDX_H, IDX_D);
    fclose(pf);

    st_bld b = { 0 };
    sb_add_bf16(&b, "tok_embeddings.weight", 2, V, D, 2100, 0.4f);
    sb_add_bf16(&b, "output.weight", 2, V, D, 2101, 0.4f);
    sb_add_bf16(&b, "norm.weight", 1, D, 1, 2102, 1.0f);
    sb_add_bf16(&b, "wide_residual_readout.read_logit", 1, 3, 1, 2103, 0.5f);

    const int gdp_subs[2] = { 0, 4 };
    const int n_gdp = two_moe ? 2 : 1;
    for (int gi = 0; gi < n_gdp; gi++) {
        int sub = gdp_subs[gi];
        char nm[160];
        uint32_t sd = 2200u + (uint32_t)gi * 120u;
        snprintf(nm, sizeof nm, "layers.%d.attention_norm.weight", sub); sb_add_bf16(&b, nm, 1, D, 1, sd+1, 1.0f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.reader.read_logit", sub); sb_add_bf16(&b, nm, 1, 3, 1, sd+2, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.writer.write_logit", sub); sb_add_bf16(&b, nm, 1, 3, 1, sd+3, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.writer.discount.retention_logit", sub); sb_add_bf16(&b, nm, 1, 3, 1, sd+4, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wq.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK, D, sd+5, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wk.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK*3, D, sd+6, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wv.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_V*3, D, sd+7, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wo_gate.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_V, D, sd+8, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wo.weight", sub); sb_add_bf16(&b, nm, 2, D, GDP_H*GDP_V, sd+9, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.q_conv1d.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK, GDP_K, sd+10, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.k_conv1d.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK*3, GDP_K, sd+11, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.v_conv1d.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_V*3, GDP_K, sd+12, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.w_decay.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H, D, sd+13, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.w_beta.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*3, D, sd+14, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.decay.A_log", sub); sb_add_bf16(&b, nm, 1, GDP_H, 1, sd+15, 0.5f);
        snprintf(nm, sizeof nm, "layers.%d.attention.decay.dt_bias", sub); sb_add_bf16(&b, nm, 1, GDP_H, 1, sd+16, 0.2f);
        snprintf(nm, sizeof nm, "layers.%d.attention.o_norm.weight", sub); sb_add_bf16(&b, nm, 1, GDP_H*GDP_V, 1, sd+17, 1.0f);
    }

    sb_add_bf16(&b, "layers.1.ffn_norm.weight", 1, D, 1, 2501, 1.0f);
    sb_add_bf16(&b, "layers.1.ffn_connection.reader.read_logit", 1, 3, 1, 2502, 0.5f);
    sb_add_bf16(&b, "layers.1.ffn_connection.writer.write_logit", 1, 3, 1, 2503, 0.5f);
    sb_add_bf16(&b, "layers.1.ffn_connection.writer.discount.retention_logit", 1, 3, 1, 2504, 0.5f);
    sb_add_bf16(&b, "layers.1.ffn.ffn.w1.weight", 2, FF, D, 2505, 0.45f);
    sb_add_bf16(&b, "layers.1.ffn.ffn.w2.weight", 2, D, FF, 2506, 0.45f);

    const char *mqa_pfxs[2] = { "layers.2", "mtp_layers.0" };
    for (int mi = 0; mi < 2; mi++) {
        const char *pfx = mqa_pfxs[mi];
        char nm[192];
        uint32_t sd = 2700u + (uint32_t)mi * 50u;
        snprintf(nm, sizeof nm, "%s.attention_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+1, 1.0f);
        if (mi == 0) {
            snprintf(nm, sizeof nm, "%s.attention_connection.reader.read_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+2, 0.5f);
            snprintf(nm, sizeof nm, "%s.attention_connection.writer.write_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+3, 0.5f);
            snprintf(nm, sizeof nm, "%s.attention_connection.writer.discount.retention_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+4, 0.5f);
        }
        snprintf(nm, sizeof nm, "%s.attention.wq.weight", pfx); sb_add_bf16(&b, nm, 2, H_mqa*HD, D, sd+5, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wk.weight", pfx); sb_add_bf16(&b, nm, 2, HKV*HD, D, sd+6, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wv.weight", pfx); sb_add_bf16(&b, nm, 2, HKV*HD, D, sd+7, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wo.weight", pfx); sb_add_bf16(&b, nm, 2, D, H_mqa*HD, sd+8, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.q_input_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+9, 1.0f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.q_input_norm.bias", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+10, 0.1f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.k_norm.weight", pfx); sb_add_bf16(&b, nm, 1, IDX_D, 1, sd+11, 1.0f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.k_norm.bias", pfx); sb_add_bf16(&b, nm, 1, IDX_D, 1, sd+12, 0.1f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.wq_b.weight", pfx); sb_add_bf16(&b, nm, 2, IDX_H*IDX_D, D, sd+13, 0.3f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.wk.weight", pfx); sb_add_bf16(&b, nm, 2, IDX_D, D, sd+14, 0.3f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.weights_proj.weight", pfx); sb_add_bf16(&b, nm, 2, IDX_H, D, sd+15, 0.3f);
    }

    const char *moe_pfxs_1[2] = { "layers.3", "mtp_layers.0" };
    const char *moe_pfxs_2[3] = { "layers.2", "layers.4", "mtp_layers.0" };
    const char *const *moe_pfxs = two_moe ? moe_pfxs_2 : moe_pfxs_1;
    const int n_moe_all = two_moe ? 3 : 2;
    for (int mi = 0; mi < n_moe_all; mi++) {
        const char *pfx = moe_pfxs[mi];
        char nm[192];
        uint32_t sd = 2900u + (uint32_t)mi * 100u;
        snprintf(nm, sizeof nm, "%s.ffn_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+1, 1.0f);
        if (mi < n_moe_all - 1) {
            snprintf(nm, sizeof nm, "%s.ffn_connection.reader.read_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+2, 0.5f);
            snprintf(nm, sizeof nm, "%s.ffn_connection.writer.write_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+3, 0.5f);
            snprintf(nm, sizeof nm, "%s.ffn_connection.writer.discount.retention_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+4, 0.5f);
            snprintf(nm, sizeof nm, "%s.shortcut_moe_reader.read_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+5, 0.5f);
        }
        snprintf(nm, sizeof nm, "%s.shortcut_moe_pre_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+6, 1.0f);
        snprintf(nm, sizeof nm, "%s.gate.weight", pfx); sb_add_bf16(&b, nm, 2, E, D, sd+7, 0.4f);

        float rbias[512];
        assert(E <= 512);
        const char *flat_b = getenv("RUNNER_TEST_NC_FLAT_BIAS");
        bool flat_bias = (E > 64) || (flat_b && !strcmp(flat_b, "1"));
        for (int e = 0; e < E; e++) rbias[e] = flat_bias ? 0.0f : ((float)(e * 0.15f) - 0.5f);
        snprintf(nm, sizeof nm, "%s.router_biases", pfx);
        sb_add(&b, nm, "F32", 1, E, 1, rbias, sizeof(float) * (size_t)E);

        snprintf(nm, sizeof nm, "%s.routed_expert_down_proj.weight", pfx); sb_add_bf16(&b, nm, 2, LAT, D, sd+8, 0.35f);
        snprintf(nm, sizeof nm, "%s.routed_expert_norm.weight", pfx); sb_add_bf16(&b, nm, 1, LAT, 1, sd+9, 1.0f);
        snprintf(nm, sizeof nm, "%s.routed_expert_up_proj.weight", pfx); sb_add_bf16(&b, nm, 2, D, LAT, sd+10, 0.35f);
        snprintf(nm, sizeof nm, "%s.shared_experts.w1.weight", pfx); sb_add_bf16(&b, nm, 2, E_FF, D, sd+11, 0.35f);
        snprintf(nm, sizeof nm, "%s.shared_experts.w2.weight", pfx); sb_add_bf16(&b, nm, 2, D, E_FF, sd+12, 0.35f);
        for (int e = 0; e < E; e++) {
            snprintf(nm, sizeof nm, "%s.experts.%d.w1", pfx, e);
            sb_add_mxfp4(&b, nm, E_FF, LAT, e + mi * 17, 1);
            snprintf(nm, sizeof nm, "%s.experts.%d.w2", pfx, e);
            sb_add_mxfp4(&b, nm, LAT, E_FF, e + mi * 17, 2);
        }
    }
    sb_add_bf16(&b, "mtp_linear.weight", 2, D, 2 * D, 3300, 0.35f);
    sb_add_bf16(&b, "mtp_norm_e.weight", 1, D, 1, 3301, 1.0f);
    sb_add_bf16(&b, "mtp_norm_h.weight", 1, D, 1, 3302, 1.0f);
    sb_add_bf16(&b, "mtp_norm.weight", 1, D, 1, 3303, 1.0f);

    sb_write(&b, st_path);
    sb_free(&b);
}

static void nc_m3_synth_256_ex(const char *dir, bool two_moe) { nc_m3_synth_256_nexp(dir, two_moe, 8); }
static void nc_m3_synth_256(const char *dir) { nc_m3_synth_256_ex(dir, false); }

static void run_mixed_arm(const char *path, int hot_exp, bool gpu_off, bool solo,
                          const int32_t *toks, int n_toks, float *out, int n_vocab) {
    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 64;
    mp.n_batch = 32;
    mp.n_threads = 4;
    mp.gpu_mode = gpu_off ? GPU_OFF : GPU_AUTO;
    if (hot_exp >= 0) {
        mp.hot_experts = hot_exp;
        mp.hot_experts_given = true;
    }
    assert(model_load(&m, path, &mp));
    if (solo) {
        for (int t = 0; t < n_toks; t++) {
            float *lg = model_forward(&m, toks[t], t);
            assert(lg != NULL);
            memcpy(out + (size_t)t * (size_t)n_vocab, lg, sizeof(float) * (size_t)n_vocab);
        }
    } else {
        assert(model_forward_batch_keep(&m, toks, n_toks, 0));
        for (int t = 0; t < n_toks; t++) {
            float *lg = model_spec_row_logits(&m, t);
            assert(lg != NULL);
            memcpy(out + (size_t)t * (size_t)n_vocab, lg, sizeof(float) * (size_t)n_vocab);
        }
    }
    model_free(&m);
}

static void nc_assert_no_partials_in_dir(const char *dir) {
    plat_dir *pd = plat_opendir(dir);
    assert(pd != NULL);
    const char *ent;
    while ((ent = plat_readdir(pd)) != NULL) {
        if (!strcmp(ent, ".") || !strcmp(ent, "..")) continue;
        assert(strstr(ent, ".partial") == NULL);
        assert(strstr(ent, ".tmp") == NULL);
        assert(strstr(ent, ".bak") == NULL);
        assert(strstr(ent, ".publish.lock") == NULL);
    }
    plat_closedir(pd);
}

typedef struct {
    nemochonk_derive_opts opts;
    pthread_mutex_t *mu;
    pthread_cond_t  *cv;
    int             *ready;
    int              rc;
} nc_par_writer;

static void *nc_par_derive_fn(void *arg) {
    nc_par_writer *w = arg;
    pthread_mutex_lock(w->mu);
    (*w->ready)++;
    pthread_cond_broadcast(w->cv);
    while (*w->ready < 2)
        pthread_cond_wait(w->cv, w->mu);
    pthread_mutex_unlock(w->mu);
    w->rc = nemochonk_derive_ingest(&w->opts);
    return NULL;
}

static void test_derive_worker_alloc_refusal(void) {
    char dir_tmpl[] = "/tmp/test-nemochonk-oom-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir);
    nc_m3_synth_256(dir);

    char out_path[512], rec_path[540], card_path[540], lic_src[540], lic_path[540];
    snprintf(out_path, sizeof out_path, "%s/intact-dest.gguf", dir);
    snprintf(rec_path, sizeof rec_path, "%s.derive.json", out_path);
    snprintf(card_path, sizeof card_path, "%s.README.md", out_path);
    snprintf(lic_src, sizeof lic_src, "%s/LICENSE.md", dir);
    snprintf(lic_path, sizeof lic_path, "%s.LICENSE.md", out_path);

    static const char sentinel[] = "KEEP-INTACT-DEST!\n";
    const size_t sent_len = sizeof(sentinel) - 1;
    {
        FILE *sf = fopen(out_path, "wb");
        assert(sf && fwrite(sentinel, 1, sent_len, sf) == sent_len && fclose(sf) == 0);
    }

    static const char *const seams[7] = {
        "mat2d", "mxfp4_tmp", "mxfp4_row", "sidecar", "rec_write", "card_write", "lock_unsupported"
    };
    static const int threads[2] = { 1, 4 };
    for (int si = 0; si < 7; si++) {
        for (int ti = 0; ti < 2; ti++) {
            assert(!plat_setenv("RUNNER_TEST_NC_DERIVE_ALLOC_FAIL", seams[si]));
            nemochonk_derive_opts dopts = {
                .src_path = dir,
                .out_path = out_path,
                .dense_quant = T_Q4_K,
                .embd_quant = T_Q6_K,
                .gate_quant = T_Q8_0,
                .warm_quant = T_IQ3_XXS,
                .hot_experts = 3,
                .n_threads = threads[ti],
                .no_mtp = false,
            };
#if defined(__x86_64__) || defined(_M_X64)
            unsigned int saved_ftz = _MM_GET_FLUSH_ZERO_MODE();
            _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
#endif
            int rc = nemochonk_derive_ingest(&dopts);
#if defined(__x86_64__) || defined(_M_X64)
            unsigned int after_ftz = _MM_GET_FLUSH_ZERO_MODE();
            _MM_SET_FLUSH_ZERO_MODE(saved_ftz);
            assert(after_ftz == _MM_FLUSH_ZERO_ON);
#endif
            assert(rc != 0);

            // Pre-existing destination must remain byte-for-byte intact and no partial tmp/sidecars left behind.
            FILE *cf = fopen(out_path, "rb");
            assert(cf != NULL);
            char buf[64] = { 0 };
            size_t got = fread(buf, 1, sizeof(buf), cf);
            fclose(cf);
            assert(got == sent_len && memcmp(buf, sentinel, sent_len) == 0);
            assert(!plat_file_readable(rec_path));
            assert(!plat_file_readable(card_path));
            nc_assert_no_partials_in_dir(dir);
        }
    }
    assert(!plat_setenv("RUNNER_TEST_NC_DERIVE_ALLOC_FAIL", ""));

    // Sidecar directory collision checks (mkdir OUT.derive.json and mkdir OUT.README.md):
    // must fail cleanly before overwriting sentinel out_path and leave the directory intact.
    for (int di = 0; di < 2; di++) {
        const char *collide = di == 0 ? rec_path : card_path;
        const char *other   = di == 0 ? card_path : rec_path;
        assert(plat_mkdir(collide, 0700) == 0);
        nemochonk_derive_opts dopts = {
            .src_path = dir,
            .out_path = out_path,
            .dense_quant = T_Q4_K,
            .embd_quant = T_Q6_K,
            .gate_quant = T_Q8_0,
            .warm_quant = T_IQ3_XXS,
            .hot_experts = 3,
            .n_threads = 2,
            .no_mtp = false,
        };
        assert(nemochonk_derive_ingest(&dopts) != 0);
        FILE *cf = fopen(out_path, "rb");
        assert(cf != NULL);
        char buf[64] = { 0 };
        size_t got = fread(buf, 1, sizeof(buf), cf);
        fclose(cf);
        assert(got == sent_len && memcmp(buf, sentinel, sent_len) == 0);
        plat_stat_t dst;
        assert(plat_stat(collide, &dst) == 0 && S_ISDIR(dst.st_mode));
        assert(!plat_file_readable(other));
        nc_assert_no_partials_in_dir(dir);
        assert(plat_rmdir(collide) == 0);
    }

    // Concurrent two-writer publication to the same destination (Q4_K vs Q5_K, with LICENSE.md):
    // exclusive partial staging + outer publish lock must keep GGUF, .derive.json, .README.md, and
    // .LICENSE.md 100% consistent with one winner and zero leftover partial/lock files.
    {
        static const char lic_body[] = "Test License Text\n";
        FILE *lf = fopen(lic_src, "wb");
        assert(lf && fwrite(lic_body, 1, sizeof(lic_body) - 1, lf) == sizeof(lic_body) - 1 && fclose(lf) == 0);

        pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t  cv = PTHREAD_COND_INITIALIZER;
        int ready = 0;
        nc_par_writer w[2];
        for (int wi = 0; wi < 2; wi++) {
            memset(&w[wi], 0, sizeof w[wi]);
            w[wi].opts = (nemochonk_derive_opts){
                .src_path = dir,
                .out_path = out_path,
                .dense_quant = wi ? T_Q5_K : T_Q4_K,
                .embd_quant = T_Q6_K,
                .gate_quant = T_Q8_0,
                .warm_quant = T_IQ3_XXS,
                .hot_experts = 3,
                .n_threads = 2,
                .no_mtp = false,
            };
            w[wi].mu = &mu;
            w[wi].cv = &cv;
            w[wi].ready = &ready;
            w[wi].rc = -1;
        }
        pthread_t th;
        assert(pthread_create(&th, NULL, nc_par_derive_fn, &w[0]) == 0);
        nc_par_derive_fn(&w[1]);
        assert(pthread_join(th, NULL) == 0);
        assert(w[0].rc == 0 && w[1].rc == 0);
        nc_assert_no_partials_in_dir(dir);

        char actual_sha[65] = "";
        assert(envelope_file_sha256(out_path, actual_sha));
        plat_stat_t ost;
        assert(plat_stat(out_path, &ost) == 0 && ost.st_size > 0);

        gguf_file wg;
        assert(gguf_open(&wg, out_path));
        gguf_tensor *wt = gguf_find_tensor(&wg, "blk.0.ffn_up.weight");
        assert(wt && (wt->type == T_Q4_K || wt->type == T_Q5_K));
        const char *win_qname = ggml_type_name(wt->type);
        gguf_close(&wg);

        FILE *rf = fopen(rec_path, "rb");
        assert(rf != NULL);
        char rbuf[16384] = { 0 };
        size_t rn = fread(rbuf, 1, sizeof(rbuf) - 1, rf);
        fclose(rf);
        jv *rj = json_parse(rbuf, rn);
        assert(rj != NULL);
        jv *rf_obj = jv_get(rj, "file");
        assert(rf_obj != NULL);
        assert(strcmp(jv_str(jv_get(rf_obj, "sha256"), ""), actual_sha) == 0);
        assert((int64_t)jv_num(jv_get(rf_obj, "bytes"), -1) == (int64_t)ost.st_size);
        jv_free(rj);

        FILE *cf = fopen(card_path, "rb");
        assert(cf != NULL);
        char cbuf[8192] = { 0 };
        size_t cn = fread(cbuf, 1, sizeof(cbuf) - 1, cf);
        fclose(cf);
        assert(cn > 0 && strstr(cbuf, actual_sha) != NULL);
        char want_dense[64];
        snprintf(want_dense, sizeof want_dense, "shared/dense matrices to `%s`", win_qname);
        assert(strstr(cbuf, want_dense) != NULL);
        assert(plat_file_readable(lic_path));

        unlink(lic_path);
        unlink(lic_src);
        unlink(rec_path);
        unlink(card_path);
    }

    unlink(out_path);
    nc_m3_synth_clean(dir);
    printf("ok: NemoChonk derive worker/sidecar alloc, directory, & two-writer concurrent publish (destination intact & consistent)\n");
}

static void test_mixed_precision_zero_ulp(void) {
    char dir_tmpl[] = "/tmp/test-nemochonk-mixed-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir);
    nc_m3_synth_256(dir);

    const int V = M3_VOCAB;
    const int n_toks = 20;
    int32_t toks[20];
    for (int t = 0; t < n_toks; t++) toks[t] = (int32_t)(t == 0 ? 1 : 2 + (t * 19 + 7) % (V - 2));
    const size_t total_f = (size_t)n_toks * (size_t)V;
    float *lg_cpu = calloc(total_f, sizeof(float));
    float *lg_arm = calloc(total_f, sizeof(float));
    assert(lg_cpu && lg_arm);

    long bufs_before = gpu_live_buffers();

    static const struct {
        int dense_q, embd_q, gate_q, warm_q, file_hot;
        const char *label;
    } recipes[3] = {
        { T_Q4_K, T_Q6_K, T_Q8_0, T_IQ3_XXS, 3, "Q4_K/Q6_K/Q8_0 + 3xMXFP4 hot + 5xIQ3_XXS warm" },
        { T_Q6_K, T_Q4_K, T_Q8_0, T_IQ3_XXS, 0, "Q6_K/Q4_K/Q8_0 + 8xIQ3_XXS homogeneous" },
        { T_Q5_K, T_Q5_K, T_Q8_0, T_IQ3_S,   0, "Q5_K/Q5_K/Q8_0 + 8xIQ3_S homogeneous" },
    };

    for (int ri = 0; ri < 3; ri++) {
        char out_path[512];
        snprintf(out_path, sizeof out_path, "%s/mixed-%d.gguf", dir, ri);
        nemochonk_derive_opts dopts = {
            .src_path = dir,
            .out_path = out_path,
            .dense_quant = recipes[ri].dense_q,
            .embd_quant = recipes[ri].embd_q,
            .gate_quant = recipes[ri].gate_q,
            .warm_quant = recipes[ri].warm_q,
            .hot_experts = recipes[ri].file_hot,
            .n_threads = 4,
            .no_mtp = false,
        };
        assert(nemochonk_derive_ingest(&dopts) == 0);

        if (recipes[ri].file_hot > 0) {
            // Heterogeneous MXFP4/IQ3_XXS bank must refuse --hot-experts > file_hot
            gguf_file g;
            assert(gguf_open(&g, out_path));
            nemochonk_shape sh;
            char why[512] = "";
            assert(nemochonk_validate_gguf_header(&g, &sh, recipes[ri].file_hot + 1, true, why, sizeof why) != 0);
            assert(strstr(why, "exceeds stored exps_hot") != NULL);
            gguf_close(&g);
        }

        // Baseline: CPU solo & batched (AVX-512 VNNI IQ3_XXS / IQ3_S + K-quant matvec)
        run_mixed_arm(out_path, 0, true, true, toks, n_toks, lg_cpu, V);
        for (size_t i = 0; i < total_f; i++) assert(isfinite(lg_cpu[i]));
        run_mixed_arm(out_path, 0, true, false, toks, n_toks, lg_arm, V);
        assert(memcmp(lg_cpu, lg_arm, sizeof(float) * total_f) == 0);

        // 0-ULP GPU reference mode (gpu_tc_force(0)): exercises GPU K-quant MV, IQ3_XXS/IQ3_S hot W1/W2,
        // and hybrid MXFP4 hot + CPU VNNI IQ3_XXS warm!
        gpu_tc_force(0);
        const int max_h = recipes[ri].file_hot > 0 ? recipes[ri].file_hot : 8;
        const int splits[3] = { 0, 2, max_h };
        for (int s = 0; s < 3; s++) {
            for (int solo = 0; solo <= 1; solo++) {
                run_mixed_arm(out_path, splits[s], false, solo != 0, toks, n_toks, lg_arm, V);
                if (memcmp(lg_cpu, lg_arm, sizeof(float) * total_f) != 0) {
                    for (size_t i = 0; i < total_f; i++) {
                        if (memcmp(&lg_cpu[i], &lg_arm[i], 4) != 0) {
                            fprintf(stderr, "FAIL: mixed[%s] ref hot=%d solo=%d idx %zu: cpu=%a gpu=%a\n",
                                    recipes[ri].label, splits[s], solo, i, lg_cpu[i], lg_arm[i]);
                            break;
                        }
                    }
                    assert(0);
                }
            }
        }
        gpu_tc_force(-1);

        // Fast GPU mode (GEMV/GEMM_Q*K_FAST + IQ3*_W1/W2_FAST + IQ3*_TC_W1/W2 at T=20)
        for (int solo = 0; solo <= 1; solo++) {
            run_mixed_arm(out_path, max_h, false, solo != 0, toks, n_toks, lg_arm, V);
            double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0;
            for (size_t i = 0; i < total_f; i++) {
                double a = lg_cpu[i], b = lg_arm[i];
                double d = fabs(a - b);
                if (d > max_diff) max_diff = d;
                dot += a * b; na += a * a; nb += b * b;
            }
            double cos_sim = dot / (sqrt(na) * sqrt(nb));
            assert(cos_sim > 0.99999 && max_diff < 5e-3);
        }

        char rm_path[600];
        snprintf(rm_path, sizeof rm_path, "%s.derive.json", out_path); unlink(rm_path);
        snprintf(rm_path, sizeof rm_path, "%s.README.md", out_path); unlink(rm_path);
        unlink(out_path);
    }

    assert(gpu_live_buffers() == bufs_before);
    free(lg_cpu);
    free(lg_arm);
    nc_m3_synth_clean(dir);
    printf("ok: mixed-precision NemoChonk (Q4_K/Q5_K/Q6_K + MXFP4/IQ3_XXS/IQ3_S): CPU == %s 0-ULP (ref) & fast/TC parity\n",
           NC_TEST_DEVICE);
}

#ifdef RUNNER_GPU_CUDA
static void test_kv_to_moe_elastic_lending(void) {
    gpu_nc *probe = gpu_nc_open();
    if (!probe) {
        printf("skip: NemoChonk KV-to-MoE elastic lending (no sm_120 CUDA device)\n");
        return;
    }
    gpu_nc_close(probe);

    char dir_tmpl[] = "/tmp/test-nemochonk-kvlend-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir);
    nc_m3_synth_256_ex(dir, true);

    char out_path[512];
    snprintf(out_path, sizeof out_path, "%s/kvlend-mixed.gguf", dir);
    nemochonk_derive_opts dopts = {
        .src_path = dir,
        .out_path = out_path,
        .dense_quant = T_Q4_K,
        .embd_quant = T_Q6_K,
        .gate_quant = T_Q8_0,
        .warm_quant = T_IQ3_XXS,
        .hot_experts = 3,
        .n_threads = 4,
        .no_mtp = false,
    };
    assert(nemochonk_derive_ingest(&dopts) == 0);

    enum { N_CTX = 80, N_TOKS = 72, V = M3_VOCAB };
    int32_t toks[N_TOKS];
    for (int t = 0; t < N_TOKS; t++) toks[t] = (int32_t)(t == 0 ? 1 : 2 + (t * 23 + 5) % (V - 2));
    const size_t total_f = (size_t)N_TOKS * (size_t)V;
    float *lg_cpu = calloc(total_f, sizeof(float));
    float *lg_gpu = calloc(total_f, sizeof(float));
    assert(lg_cpu && lg_gpu);

    const long bufs_before = gpu_live_buffers();

    // CPU reference across all 72 tokens (crosses DSA topk=64 at pos=64..71)
    {
        model_t mc = { 0 };
        model_params mp = { .n_ctx = N_CTX, .n_batch = 36, .n_threads = 4, .gpu_mode = GPU_OFF };
        assert(model_load(&mc, out_path, &mp));
        for (int t = 0; t < N_TOKS; t++) {
            float *lg = model_forward(&mc, toks[t], t);
            assert(lg != NULL);
            memcpy(lg_cpu + (size_t)t * V, lg, sizeof(float) * V);
        }
        for (size_t i = 0; i < total_f; i++) assert(isfinite(lg_cpu[i]));
        model_free(&mc);
    }

    // Read exact rung_bytes and 16-token mqa_chunk_bytes from nemochonk_layout_compute
    plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "16");
    uint64_t rung_bytes = 0, chunk_bytes = 0;
    {
        gguf_file g;
        assert(gguf_open(&g, out_path));
        nemochonk_shape sh;
        char why[512] = "";
        assert(nemochonk_validate_gguf_header(&g, &sh, -1, false, why, sizeof why) == 0);
        assert(sh.n_moe_blocks == 2 && sh.n_mqa_blocks == 1);
        nemochonk_layout L;
        nemochonk_layout_compute(&sh, N_CTX, 36, true, false, false, &L);
        assert(L.mqa_paged && L.mqa_chunk_shift == 4 && L.mqa_n_chunks == 5 && L.mqa_chunk_bytes > 0);
        chunk_bytes = L.mqa_chunk_bytes;
        for (int b = 0; b < sh.n_trunk; b++)
            if (sh.block_ffn[b] == 'E')
                rung_bytes += L.w1_warm_slice[b] + L.w2_warm_slice[b];
        assert(rung_bytes > 0);
        gguf_close(&g);
    }

    gpu_tc_force(0);   // 0-ULP reference dot arithmetic across CPU and CUDA

    // 1. Partial extra rungs (3 rungs/layer = 6 extra warm experts across 2 MoE blocks, 2 chunks slack):
    // verifies >= 2 distinct extra slots across >= 2 mixed MXFP4/IQ3_XXS MoE blocks, chunk crossings
    // (15/16/17, 31/32/33, 63/64/65 sparse), LIFO rung eviction, recurrent_mark protection & rollback
    // refill, pos=0 fresh-turn refill, and multi-chunk batched prefill 0-ULP parity.
    {
        char eb[64];
        snprintf(eb, sizeof eb, "%llu", (unsigned long long)(3 * rung_bytes + 2 * chunk_bytes));
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb);

        model_t m = { 0 };
        model_params mp = { .n_ctx = N_CTX, .n_batch = 36, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };
        assert(model_load(&m, out_path, &mp));
        assert(model_nemochonk_max_extra_hot_count(&m) == 3);
        assert(model_nemochonk_extra_hot_count(&m) == 3);
        assert(model_nemochonk_kv_vram_chunks(&m) == 1);

        for (int t = 0; t < N_TOKS; t++) {
            float *lg = model_forward(&m, toks[t], t);
            assert(lg != NULL);
            memcpy(lg_gpu + (size_t)t * V, lg, sizeof(float) * V);
            if (t == 15) {
                assert(model_nemochonk_kv_vram_chunks(&m) == 1);
                assert(model_nemochonk_extra_hot_count(&m) == 3);
            } else if (t == 31) {
                assert(model_nemochonk_kv_vram_chunks(&m) == 2);
                assert(model_nemochonk_extra_hot_count(&m) == 3);
                assert(model_nemochonk_kv_evictions(&m) == 0);
            } else if (t == 32) {
                assert(model_nemochonk_kv_vram_chunks(&m) == 3);
                assert(model_nemochonk_extra_hot_count(&m) == 2);
                assert(model_nemochonk_kv_evictions(&m) >= 1);
            }
        }
        assert(model_nemochonk_kv_vram_chunks(&m) == 5);
        assert(memcmp(lg_cpu, lg_gpu, sizeof(float) * total_f) == 0);

        // Fresh sequence at pos=0 reclaims chunks 1..4 and refills all 3 extra rungs/layer
        const long ref0 = model_nemochonk_kv_refills(&m);
        float *lg0 = model_forward(&m, toks[0], 0);
        assert(lg0 && memcmp(lg0, lg_cpu, sizeof(float) * V) == 0);
        assert(model_nemochonk_kv_vram_chunks(&m) == 1);
        assert(model_nemochonk_extra_hot_count(&m) == 3);
        assert(model_nemochonk_kv_refills(&m) > ref0);

        // Multi-chunk prefill (T=35 across 3 chunks, then T=19 into sparse top-64) + recurrent_mark protection
        memset(lg_gpu, 0, sizeof(float) * total_f);
        assert(model_forward_batch_keep(&m, toks, 18, 0));
        for (int t = 0; t < 18; t++)
            memcpy(lg_gpu + (size_t)t * V, model_spec_row_logits(&m, t), sizeof(float) * V);
        assert(model_nemochonk_kv_vram_chunks(&m) == 2 && model_nemochonk_extra_hot_count(&m) == 3);
        assert(model_recurrent_mark(&m, 18));

        // Advance past chunk 2..3 to trigger eviction while mark at pos=18 protects chunks 0..1
        assert(model_forward_batch_keep(&m, toks + 18, 35, 18));
        assert(model_nemochonk_kv_vram_chunks(&m) == 4 && model_nemochonk_extra_hot_count(&m) == 2);

        // Restore mark at pos=18: must drop chunks 2..3, keep chunks 0..1, and refill extra_hot_count back to 3!
        const long ref1 = model_nemochonk_kv_refills(&m);
        assert(model_recurrent_restore_mark(&m));
        assert(model_nemochonk_kv_vram_chunks(&m) == 2 && model_nemochonk_extra_hot_count(&m) == 3);
        assert(model_nemochonk_kv_refills(&m) > ref1);

        // Continue prefill/decode from pos=18..71 and verify 0-ULP identity vs uninterrupted CPU run
        assert(model_forward_batch_keep(&m, toks + 18, 35, 18));
        for (int t = 0; t < 35; t++)
            memcpy(lg_gpu + (size_t)(18 + t) * V, model_spec_row_logits(&m, t), sizeof(float) * V);
        assert(model_forward_batch_keep(&m, toks + 53, 19, 53));
        for (int t = 0; t < 19; t++)
            memcpy(lg_gpu + (size_t)(53 + t) * V, model_spec_row_logits(&m, t), sizeof(float) * V);
        assert(memcmp(lg_cpu, lg_gpu, sizeof(float) * total_f) == 0);

        model_free(&m);
    }

    // 2. All 5/5 warm experts transiently cached in GDDR7 (eh + ex == E == 8 at chunk 0, then evicting to 4/5
    // at chunk 1 so host VNNI h_zq seamlessly activates mid-sequence without stale DtoH):
    {
        char eb[64];
        snprintf(eb, sizeof eb, "%llu", (unsigned long long)(5 * rung_bytes + chunk_bytes));
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb);

        model_t m = { 0 };
        model_params mp = { .n_ctx = N_CTX, .n_batch = 36, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };
        assert(model_load(&m, out_path, &mp));
        assert(model_nemochonk_max_extra_hot_count(&m) == 5);
        for (int t = 0; t < N_TOKS; t++) {
            float *lg = model_forward(&m, toks[t], t);
            assert(lg != NULL);
            memcpy(lg_gpu + (size_t)t * V, lg, sizeof(float) * V);
            if (t == 0) assert(model_nemochonk_extra_hot_count(&m) == 5);
            if (t == 16) assert(model_nemochonk_extra_hot_count(&m) == 4);
        }
        assert(memcmp(lg_cpu, lg_gpu, sizeof(float) * total_f) == 0);
        model_free(&m);
    }

    // 3. Mixed GDDR7 + zero-copy pinned-host KV chunks (RUNNER_TEST_NC_MQA_PAGED_HOST=1):
    // chunks 0..1 (pos 0..31) in GDDR7, chunks 2..4 (pos 32..71) overflow to pinned host RAM,
    // and sparse top-64 attention at pos 64..71 gathers across both memory types simultaneously!
    {
        char eb[64];
        snprintf(eb, sizeof eb, "%llu", (unsigned long long)(2 * chunk_bytes));
        plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "1");
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb);

        model_t m = { 0 };
        model_params mp = { .n_ctx = N_CTX, .n_batch = 36, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };
        assert(model_load(&m, out_path, &mp));
        for (int t = 0; t < N_TOKS; t++) {
            float *lg = model_forward(&m, toks[t], t);
            assert(lg != NULL);
            memcpy(lg_gpu + (size_t)t * V, lg, sizeof(float) * V);
        }
        assert(model_nemochonk_kv_vram_chunks(&m) == 2);
        assert(model_nemochonk_kv_mapped_chunks(&m) == 5);
        assert(memcmp(lg_cpu, lg_gpu, sizeof(float) * total_f) == 0);
        model_free(&m);

        // Fast sparse kernel (nc_mqa_sparse_attn_fast_paged) over the same mixed GDDR7 + pinned-host chunks
        gpu_tc_force(-1);
        memset(&m, 0, sizeof m);
        assert(model_load(&m, out_path, &mp));
        for (int t = 0; t < N_TOKS; t++) {
            float *lg = model_forward(&m, toks[t], t);
            assert(lg != NULL);
            memcpy(lg_gpu + (size_t)t * V, lg, sizeof(float) * V);
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < total_f; i++) {
            dot += (double)lg_cpu[i] * (double)lg_gpu[i];
            na  += (double)lg_cpu[i] * (double)lg_cpu[i];
            nb  += (double)lg_gpu[i] * (double)lg_gpu[i];
        }
        assert(dot / (sqrt(na) * sqrt(nb)) > 0.99999);
        model_free(&m);
        gpu_tc_force(0);
        plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "");
    }

    // 4. Explicit --hot-experts override (0 and 2) stays authoritative (extra_hot == 0), and 2 interleaved
    // sibling slots share budget cleanly with 0-ULP bit-identity and 0 leaked buffers.
    {
        char eb[64];
        snprintf(eb, sizeof eb, "%llu", (unsigned long long)(3 * rung_bytes + 2 * chunk_bytes));
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb);

        for (int h_exp = 0; h_exp <= 2; h_exp += 2) {
            model_t mh = { 0 };
            model_params mp = { .n_ctx = N_CTX, .n_batch = 16, .n_threads = 4, .gpu_mode = GPU_AUTO,
                                .no_mtp = true, .hot_experts_given = true, .hot_experts = h_exp };
            assert(model_load(&mh, out_path, &mp));
            assert(model_nemochonk_max_extra_hot_count(&mh) == 0);
            assert(model_nemochonk_extra_hot_count(&mh) == 0);
            float *lg0 = model_forward(&mh, toks[0], 0);
            assert(lg0 && memcmp(lg0, lg_cpu, sizeof(float) * V) == 0);
            model_free(&mh);
        }

        model_t s0 = { 0 }, s1 = { 0 };
        model_params mp0 = { .n_ctx = N_CTX, .n_batch = 24, .n_threads = 4, .gpu_mode = GPU_AUTO,
                             .no_mtp = true, .n_seq = 2 };
        model_params mp1 = mp0;
        mp1.vram_sibling_slot = true;
        mp1.nc_weights_from = &s0;
        assert(model_load(&s0, out_path, &mp0));
        assert(model_load(&s1, out_path, &mp1));
        for (int t = 0; t < 40; t++) {
            float *a = model_forward(&s0, toks[t], t);
            assert(a && memcmp(a, lg_cpu + (size_t)t * V, sizeof(float) * V) == 0);
            if (t < 20) {
                float *b = model_forward(&s1, toks[t], t);
                assert(b && memcmp(b, lg_cpu + (size_t)t * V, sizeof(float) * V) == 0);
            } else if (t == 20) {
                // Reset s1 to pos=0 while s0 is mid-eviction at chunk 2!
                float *b = model_forward(&s1, toks[0], 0);
                assert(b && memcmp(b, lg_cpu, sizeof(float) * V) == 0);
            }
        }
        model_free(&s1);
        model_free(&s0);
    }

    // 5. Direct PTX parity of GPU_NC_K_MQA_SPARSE_FAST vs GPU_NC_K_MQA_SPARSE_FAST_PAGED at head_dim = 128
    // on non-associative V = (1, -1, 2^-25) + end-to-end E=64 fast TC route 0-ULP parity (RUNNER_NC_KV_LEND 0 vs 1):
    {
        gpu_tc_force(-1);
        gpu_nc *g = gpu_nc_open();
        assert(g && gpu_nc_fast_ok(g));
        int nh = 1, hd = 128, T = 1, pos = 2, top = 64, shift = 4;
        uint64_t base = 0, pt = 0, q = 0, o = 0, sel = 0, off = 0, sz = 2048;
        assert(gpu_nc_alloc(g, &base, 4352) && gpu_nc_alloc(g, &pt, 8) &&
               gpu_nc_alloc(g, &q, 512) && gpu_nc_alloc(g, &o, 512) && gpu_nc_alloc(g, &sel, 256));
        uint64_t v = base + sz, sc = v + sz;
        unsigned char fp[384];
        memset(fp, 0x38, sizeof fp);
        memset(fp + 128, 0xb8, 128);
        float scales[12] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x1p-25f, 1 }, a[128], b[128];
        assert(gpu_nc_memset_zero(g, base, 4352) && gpu_nc_memset_zero(g, q, 512) &&
               gpu_nc_htod(g, pt, &base, 8) && gpu_nc_htod(g, v, fp, sizeof fp) &&
               gpu_nc_htod(g, sc, scales, sizeof scales));
        void *ar[] = { &q, &base, &v, &sc, &sel, &o, &nh, &hd, &top, &pos, &T };
        void *ap[] = { &q, &pt, &off, &sz, &sz, &sel, &o, &nh, &hd, &top, &shift, &pos, &T };
        assert(gpu_nc_launch(g, GPU_NC_K_MQA_SPARSE_FAST, 1, 1, 1, 256, 1, 1, 320, 0, ar) &&
               gpu_nc_sync_stream(g, 0) && gpu_nc_dtoh(g, a, o, sizeof a));
        assert(gpu_nc_launch(g, GPU_NC_K_MQA_SPARSE_FAST_PAGED, 1, 1, 1, 256, 1, 1, 320, 0, ap) &&
               gpu_nc_sync_stream(g, 0) && gpu_nc_dtoh(g, b, o, sizeof b));
        assert(memcmp(a, b, sizeof a) == 0);
        gpu_nc_free_ptr(g, base); gpu_nc_free_ptr(g, pt); gpu_nc_free_ptr(g, q);
        gpu_nc_free_ptr(g, o); gpu_nc_free_ptr(g, sel);

        // Deterministic disjoint T=4 key-set overflow parity: 4*top4 = 32 unique host keys > cap4 = 16 hot slots.
        // Verifies nc_mqa_cell_fill clamps n_miss to cap_slots (sentinel canary intact), retains overflow keys
        // on the paged host path, and matches both fast and slow paged attention at 0 ULP across 2 rounds!
        {
            int nh4 = 1, hd4 = 128, T4 = 4, pos4 = 60, top4 = 8, cap4 = 16, shift4 = 4, nctx4 = 64, t_sp0 = 0;
            uint64_t c0 = 0, d_pt = 0, d_q = 0, d_oref = 0, d_ohot = 0, d_sel_ref = 0, d_sel_hot = 0;
            uint64_t d_hk = 0, d_hv = 0, d_hs = 0, d_pl = 0, d_ow = 0, d_us = 0, d_mt = 0, d_rm = 0, d_ms = 0, d_cv = 0;
            uint64_t loff = 0, k_cb = 16u * 128u, v_cb = 16u * 128u;
            size_t chunk_sz = 16u * 128u * 2u + 16u * 16u;
            assert(gpu_nc_alloc(g, &c0, 4u * chunk_sz) && gpu_nc_alloc(g, &d_pt, 32) &&
                   gpu_nc_alloc(g, &d_q, 4u * 128u * sizeof(float)) &&
                   gpu_nc_alloc(g, &d_oref, 4u * 128u * sizeof(float)) &&
                   gpu_nc_alloc(g, &d_ohot, 4u * 128u * sizeof(float)) &&
                   gpu_nc_alloc(g, &d_sel_ref, 32u * sizeof(int32_t)) &&
                   gpu_nc_alloc(g, &d_sel_hot, 32u * sizeof(int32_t)) &&
                   gpu_nc_alloc(g, &d_hk, 16u * 128u) && gpu_nc_alloc(g, &d_hv, 16u * 128u) &&
                   gpu_nc_alloc(g, &d_hs, 16u * 16u) && gpu_nc_alloc(g, &d_pl, 64u * sizeof(int32_t)) &&
                   gpu_nc_alloc(g, &d_ow, 16u * sizeof(int32_t)) && gpu_nc_alloc(g, &d_us, 16u * sizeof(int32_t)) &&
                   gpu_nc_alloc(g, &d_mt, 16u) && gpu_nc_alloc(g, &d_rm, 16u * sizeof(int32_t)) &&
                   gpu_nc_alloc(g, &d_ms, 20u * sizeof(int32_t)) && gpu_nc_alloc(g, &d_cv, 4u));
            uint64_t h_pt[4] = { c0, c0 + chunk_sz, c0 + 2u * chunk_sz, c0 + 3u * chunk_sz };
            assert(gpu_nc_htod(g, d_pt, h_pt, sizeof h_pt) && gpu_nc_memset_zero(g, d_cv, 4u));
            for (int ci = 0; ci < 4; ci++) {
                uint8_t kv_buf[16 * 128 * 2];
                float sc_buf[16 * 4];
                for (int r = 0; r < 16; r++) {
                    int row_id = ci * 16 + r;
                    for (int d = 0; d < 128; d++) {
                        kv_buf[r * 128 + d] = (uint8_t)(0x30 + ((row_id + d) & 0x0f));
                        kv_buf[16 * 128 + r * 128 + d] = (uint8_t)(0x28 + ((row_id * 3 + d) & 0x17));
                    }
                    for (int qg = 0; qg < 4; qg++) sc_buf[r * 4 + qg] = 0.25f + 0.01f * (float)(row_id + qg);
                }
                assert(gpu_nc_htod(g, h_pt[ci], kv_buf, sizeof kv_buf) &&
                       gpu_nc_htod(g, h_pt[ci] + sizeof kv_buf, sc_buf, sizeof sc_buf));
            }
            float h_q[4 * 128];
            for (int i = 0; i < 4 * 128; i++) h_q[i] = 0.05f * (float)((i % 19) - 9);
            assert(gpu_nc_htod(g, d_q, h_q, sizeof h_q));
            int32_t ff64[64];
            for (int i = 0; i < 64; i++) ff64[i] = -1;
            assert(gpu_nc_htod(g, d_pl, ff64, sizeof ff64) &&
                   gpu_nc_htod(g, d_ow, ff64, 16u * sizeof(int32_t)) &&
                   gpu_nc_memset_zero(g, d_us, 16u * sizeof(int32_t)) &&
                   gpu_nc_memset_zero(g, d_mt, 16u));

            for (int rnd = 0; rnd < 2; rnd++) {
                int32_t h_sel[32], canary[4] = { 0x77777777, 0x77777777, 0x77777777, 0x77777777 };
                for (int i = 0; i < 32; i++) h_sel[i] = rnd * 16 + i; // round 0: 0..31 (32 misses); round 1: 16..47
                assert(gpu_nc_htod(g, d_sel_ref, h_sel, sizeof h_sel) &&
                       gpu_nc_htod(g, d_sel_hot, h_sel, sizeof h_sel) &&
                       gpu_nc_htod(g, d_ms + 16u * sizeof(int32_t), canary, sizeof canary));
                void *amk[] = { &d_sel_hot, &d_cv, &t_sp0, &T4, &top4, &shift4, &nctx4, &d_pl, &d_us, &d_mt, &d_ms, &cap4 };
                void *arm[] = { &d_us, &d_mt, &d_rm, &cap4 };
                void *afl[] = { &d_hk, &d_hv, &d_hs, &d_pt, &loff, &k_cb, &v_cb, &hd4, &shift4, &nctx4, &cap4,
                                &d_pl, &d_ow, &d_us, &d_mt, &d_rm, &d_ms };
                void *asw[] = { &d_sel_hot, &d_pl, &t_sp0, &T4, &top4, &nctx4 };
                void *anx[] = { &d_us, &d_mt, &cap4 };
                assert(gpu_nc_launch(g, GPU_NC_K_MQA_CELL_MARK, 1, 1, 1, 256, 1, 1, 0, 0, amk) &&
                       gpu_nc_launch(g, GPU_NC_K_MQA_CELL_ROOM, 1, 1, 1, 256, 1, 1, 0, 0, arm) &&
                       gpu_nc_launch(g, GPU_NC_K_MQA_CELL_FILL, 16, 1, 1, 256, 1, 1, 0, 0, afl) &&
                       gpu_nc_launch(g, GPU_NC_K_MQA_CELL_SWAP, 1, 1, 1, 256, 1, 1, 0, 0, asw) &&
                       gpu_nc_launch(g, GPU_NC_K_MQA_CELL_NEXT, 1, 1, 1, 256, 1, 1, 0, 0, anx) &&
                       gpu_nc_sync_stream(g, 0));
                int32_t h_can_out[4] = { 0 }, h_swapped[32] = { 0 };
                assert(gpu_nc_dtoh(g, h_can_out, d_ms + 16u * sizeof(int32_t), sizeof h_can_out) &&
                       gpu_nc_dtoh(g, h_swapped, d_sel_hot, sizeof h_swapped));
                assert(memcmp(h_can_out, canary, sizeof canary) == 0);
                int n_hot_mapped = 0, n_paged_fallback = 0;
                for (int i = 0; i < 32; i++) {
                    if (h_swapped[i] >= nctx4) n_hot_mapped++;
                    else { assert(h_swapped[i] == h_sel[i]); n_paged_fallback++; }
                }
                assert(n_hot_mapped == 16 && n_paged_fallback == 16);

                for (int fast_k = 0; fast_k <= 1; fast_k++) {
                    float o_ref[4 * 128], o_hot[4 * 128];
                    void *ap_r[] = { &d_q, &d_pt, &loff, &k_cb, &v_cb, &d_sel_ref, &d_oref,
                                     &nh4, &hd4, &top4, &shift4, &pos4, &T4 };
                    void *ap_h[] = { &d_q, &d_pt, &loff, &k_cb, &v_cb, &d_hk, &d_hv, &d_hs, &d_sel_hot, &d_ohot,
                                     &nh4, &hd4, &top4, &shift4, &nctx4, &pos4, &T4 };
                    unsigned smem_b = fast_k ? 320u : (unsigned)((nh4 + 2 * hd4 + 64) * sizeof(float));
                    assert(gpu_nc_launch(g, fast_k ? GPU_NC_K_MQA_SPARSE_FAST_PAGED : GPU_NC_K_MQA_SPARSE_PAGED,
                                         1, 4, 1, 256, 1, 1, smem_b, 0, ap_r) &&
                           gpu_nc_launch(g, fast_k ? GPU_NC_K_MQA_SPARSE_FAST_PAGED_HOT : GPU_NC_K_MQA_SPARSE_PAGED_HOT,
                                         1, 4, 1, 256, 1, 1, smem_b, 0, ap_h) &&
                           gpu_nc_sync_stream(g, 0) &&
                           gpu_nc_dtoh(g, o_ref, d_oref, sizeof o_ref) &&
                           gpu_nc_dtoh(g, o_hot, d_ohot, sizeof o_hot));
                    assert(memcmp(o_ref, o_hot, sizeof o_ref) == 0);
                }
            }
            gpu_nc_free_ptr(g, c0); gpu_nc_free_ptr(g, d_pt); gpu_nc_free_ptr(g, d_q);
            gpu_nc_free_ptr(g, d_oref); gpu_nc_free_ptr(g, d_ohot); gpu_nc_free_ptr(g, d_sel_ref);
            gpu_nc_free_ptr(g, d_sel_hot); gpu_nc_free_ptr(g, d_hk); gpu_nc_free_ptr(g, d_hv);
            gpu_nc_free_ptr(g, d_hs); gpu_nc_free_ptr(g, d_pl); gpu_nc_free_ptr(g, d_ow);
            gpu_nc_free_ptr(g, d_us); gpu_nc_free_ptr(g, d_mt); gpu_nc_free_ptr(g, d_rm);
            gpu_nc_free_ptr(g, d_ms); gpu_nc_free_ptr(g, d_cv);
        }
        gpu_nc_close(g);

        // End-to-end E=64 fast TC route: RUNNER_NC_KV_LEND=0 vs RUNNER_NC_KV_LEND=1 across 64 solo tokens -> 0-ULP!
        gpu_tc_force(-1);
        char e64_dir_tmpl[] = "/tmp/test-nemochonk-e64-XXXXXX";
        char *e64_dir = mkdtemp(e64_dir_tmpl);
        assert(e64_dir);
        nc_m3_synth_256_nexp(e64_dir, true, 64);
        char e64_path[512];
        snprintf(e64_path, sizeof e64_path, "%s/e64.gguf", e64_dir);
        nemochonk_derive_opts eo = dopts;
        eo.src_path = e64_dir;
        eo.out_path = e64_path;
        assert(nemochonk_derive_ingest(&eo) == 0);
        float *e64_flat = calloc(64 * (size_t)V, sizeof(float));
        float *e64_page = calloc(64 * (size_t)V, sizeof(float));
        assert(e64_flat && e64_page);
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", "1");
        plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "16");
        plat_setenv("RUNNER_NC_KV_LEND", "0");
        run_mixed_arm(e64_path, 3, false, true, toks, 64, e64_flat, V);
        plat_setenv("RUNNER_NC_KV_LEND", "1");
        run_mixed_arm(e64_path, 3, false, true, toks, 64, e64_page, V);
        assert(memcmp(e64_flat, e64_page, sizeof(float) * 64 * (size_t)V) == 0);
        plat_setenv("RUNNER_NC_KV_LEND", "");

        // Wave B: E=64 fast_cuda T=4 & T=8 exact INT8 Tensor-Core MoE teams (tc_mode == 2, hot + lent banks)
        // AND Regime 2 Sparse-MQA VRAM hot-slot demand paging (RUNNER_TEST_NC_MQA_HOT=1 vs 0) -> 0-ULP!
        char e64_eb[64];
        snprintf(e64_eb, sizeof e64_eb, "%llu", (unsigned long long)(2 * rung_bytes + 4 * chunk_bytes));
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", e64_eb);
        for (int w_step = 4; w_step <= 8; w_step += 4) {
            model_t mt = { 0 };
            model_params mpt = { .n_ctx = N_CTX, .n_batch = 16, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };
            assert(model_load(&mt, e64_path, &mpt));
            assert(model_nemochonk_extra_hot_count(&mt) >= 1);
            for (int p0 = 0; p0 < 64; p0 += w_step) {
                assert(model_forward_batch_keep(&mt, toks + p0, w_step, p0));
                for (int r = 0; r < w_step; r++)
                    memcpy(e64_page + (size_t)(p0 + r) * V, model_spec_row_logits(&mt, r), sizeof(float) * V);
            }
            assert(memcmp(e64_flat, e64_page, sizeof(float) * 64 * (size_t)V) == 0);
            model_free(&mt);
        }

        plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "1");
        snprintf(e64_eb, sizeof e64_eb, "%llu", (unsigned long long)(1 * rung_bytes + 1 * chunk_bytes));
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", e64_eb);
        for (int hot_on = 0; hot_on <= 1; hot_on++) {
            plat_setenv("RUNNER_TEST_NC_MQA_HOT", hot_on ? "1" : "0");
            model_t mh = { 0 };
            model_params mph = { .n_ctx = N_CTX, .n_batch = 16, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };
            assert(model_load(&mh, e64_path, &mph));
            for (int t = 0; t < 32; t++) {
                float *lg = model_forward(&mh, toks[t], t);
                assert(lg != NULL);
                memcpy(e64_page + (size_t)t * V, lg, sizeof(float) * V);
            }
            for (int p0 = 32; p0 < 64; p0 += 4) {
                assert(model_forward_batch_keep(&mh, toks + p0, 4, p0));
                for (int r = 0; r < 4; r++)
                    memcpy(e64_page + (size_t)(p0 + r) * V, model_spec_row_logits(&mh, r), sizeof(float) * V);
            }
            assert(memcmp(e64_flat, e64_page, sizeof(float) * 64 * (size_t)V) == 0);
            // Reset to pos=0 after spilled hot-slot population and verify clean invalidation!
            float *lg0 = model_forward(&mh, toks[0], 0);
            assert(lg0 && memcmp(lg0, e64_flat, sizeof(float) * V) == 0);
            model_free(&mh);
        }
        plat_setenv("RUNNER_TEST_NC_MQA_HOT", "");
        plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "");

        free(e64_flat); free(e64_page);
        char erm[600];
        snprintf(erm, sizeof erm, "%s.derive.json", e64_path); unlink(erm);
        snprintf(erm, sizeof erm, "%s.README.md", e64_path); unlink(erm);
        unlink(e64_path);
        nc_m3_synth_clean(e64_dir);
    }

    // 6. Reserve & zero-OS-budget pool bounds:
    // - Under --reserve vram=5 and RUNNER_NC_VRAM_FLOOR_MIB=0 without test_eb override, actual device bytes stay
    //   strictly <= 5% of total VRAM AND opt_pool_bytes is capped at the fixture's 5 usable warm rungs.
    // - Under RUNNER_TEST_GPU_OS_BUDGET=1048576,1048576 (0 available OS budget), --info fit reports
    //   vram_budget_bytes == 0 and load allocates 0 opportunistic pool bytes.
    {
        size_t fr = 0, tot = 0;
        assert(gpu_mem_info(&fr, &tot) && tot > 0);
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", "");
        plat_setenv("RUNNER_NC_VRAM_FLOOR_MIB", "0");
        model_t mr = { 0 };
        model_params mpr = { .n_ctx = N_CTX, .n_batch = 36, .n_threads = 4, .gpu_mode = GPU_AUTO,
                             .no_mtp = true, .reserve_vram_pct = 5 };
        assert(model_load(&mr, out_path, &mpr));
        assert(model_nemochonk_device_bytes(&mr) <= (uint64_t)(tot / 100 * 5));
        assert(model_nemochonk_opt_pool_bytes(&mr) == 5 * rung_bytes);
        model_free(&mr);
        plat_setenv("RUNNER_NC_VRAM_FLOOR_MIB", "");

        plat_setenv("RUNNER_TEST_GPU_OS_BUDGET", "1048576,1048576");
        gguf_file gf;
        assert(gguf_open(&gf, out_path));
        fj wf;
        fj_begin(&wf, out_path);
        model_params mpf = { .n_ctx = N_CTX, .n_batch = 36, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };
        (void)model_nemochonk_fit_print(&gf, out_path, N_CTX, &mpf, 1, &wf);
        fj_finish(&wf);
        jv *jf = json_parse(wf.b.s, wf.b.n);
        jv *ndet = jv_get(jv_get(jf, "detail"), "nemochonk");
        assert(ndet && (uint64_t)jv_num(jv_get(ndet, "vram_budget_bytes"), 999) == 0);
        jv_free(jf);
        free(wf.b.s);
        gguf_close(&gf);

        model_t mz = { 0 };
        assert(model_load(&mz, out_path, &mpf));
        assert(model_nemochonk_opt_pool_bytes(&mz) == 0);
        model_free(&mz);
        plat_setenv("RUNNER_TEST_GPU_OS_BUDGET", "");
    }

    // 7. Wave 2: Dynamic per-block warm-expert Clock/frequency promotion (RUNNER_NC_WARM_PROMOTE=1 vs 0)
    // + 2-stream CPU/GPU MoE overlap -> 0-ULP bit-identity across T=1 solo and T=65 batched prefill (TC on & off):
    {
        char eb[64];
        snprintf(eb, sizeof eb, "%llu", (unsigned long long)(1 * rung_bytes + 5 * chunk_bytes));
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb);

        for (int tc_mode = 0; tc_mode < 2; tc_mode++) {
            gpu_tc_force(tc_mode == 0 ? 0 : -1);
            plat_setenv("RUNNER_NC_WARM_PROMOTE", "1");
            model_t mp_on = { 0 };
            model_params p_on = { .n_ctx = N_CTX, .n_batch = 68, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };
            assert(model_load(&mp_on, out_path, &p_on));
            assert(model_nemochonk_extra_hot_count(&mp_on) == 1);
            for (int t = 0; t < N_TOKS; t++) {
                float *lg = model_forward(&mp_on, toks[t], t);
                assert(lg != NULL);
                memcpy(lg_gpu + (size_t)t * V, lg, sizeof(float) * V);
            }
            assert(model_nemochonk_warm_promotions(&mp_on) > 0);
            assert(model_nemochonk_warm_hits(&mp_on) > 0);
            assert(model_nemochonk_warm_misses(&mp_on) > 0);
            if (tc_mode == 0) {
                assert(memcmp(lg_cpu, lg_gpu, sizeof(float) * total_f) == 0);
            }

            // Reset to pos=0 and run T=65 batched prefill crossing TC threshold T >= 64 with promoted experts active!
            float *lg_b_on = calloc(65 * (size_t)V, sizeof(float));
            float *lg_b_off = calloc(65 * (size_t)V, sizeof(float));
            assert(lg_b_on && lg_b_off);
            assert(model_forward_batch_keep(&mp_on, toks, 65, 0));
            for (int t = 0; t < 65; t++)
                memcpy(lg_b_on + (size_t)t * V, model_spec_row_logits(&mp_on, t), sizeof(float) * V);
            model_free(&mp_on);

            plat_setenv("RUNNER_NC_WARM_PROMOTE", "0");
            model_t mp_off = { 0 };
            assert(model_load(&mp_off, out_path, &p_on));
            assert(model_nemochonk_warm_promotions(&mp_off) == 0);
            assert(model_forward_batch_keep(&mp_off, toks, 65, 0));
            for (int t = 0; t < 65; t++)
                memcpy(lg_b_off + (size_t)t * V, model_spec_row_logits(&mp_off, t), sizeof(float) * V);
            model_free(&mp_off);

            assert(memcmp(lg_b_on, lg_b_off, sizeof(float) * 65 * (size_t)V) == 0);
            if (tc_mode == 0) {
                assert(memcmp(lg_b_on, lg_cpu, sizeof(float) * 65 * (size_t)V) == 0);
            }
            free(lg_b_on);
            free(lg_b_off);
        }
        gpu_tc_force(0);
        plat_setenv("RUNNER_NC_WARM_PROMOTE", "");
    }

    // 8. Wave 2: Refcounted wpool 2-slot sibling sharing with SLOT-0-CLOSED-FIRST survivor safety in BOTH
    // Regime 1 (L.mqa_host == 0, private sibling KV slab + shared wpool) and Regime 2 (shared top-down slab_taken):
    for (int regime = 1; regime <= 2; regime++) {
        char eb[64];
        if (regime == 2) {
            plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "1");
            snprintf(eb, sizeof eb, "%llu", (unsigned long long)(2 * rung_bytes + 3 * chunk_bytes));
        } else {
            plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "");
            snprintf(eb, sizeof eb, "%llu", (unsigned long long)(2 * rung_bytes + 5 * chunk_bytes));
        }
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb);

        model_t s0 = { 0 }, s1 = { 0 };
        model_params mp0 = { .n_ctx = N_CTX, .n_batch = 24, .n_threads = 4, .gpu_mode = GPU_AUTO,
                             .no_mtp = true, .n_seq = 2 };
        model_params mp1 = mp0;
        mp1.vram_sibling_slot = true;
        mp1.nc_weights_from = &s0;
        assert(model_load(&s0, out_path, &mp0));
        assert(model_load(&s1, out_path, &mp1));
        assert(model_nemochonk_extra_hot_count(&s0) >= 1);
        assert(model_nemochonk_extra_hot_count(&s1) == model_nemochonk_extra_hot_count(&s0));

        // Interleave both slots across chunk 0 -> chunk 1 -> chunk 2 (pos 0..35)
        for (int t = 0; t < 36; t++) {
            float *a = model_forward(&s0, toks[t], t);
            float *b = model_forward(&s1, toks[t], t);
            assert(a && memcmp(a, lg_cpu + (size_t)t * V, sizeof(float) * V) == 0);
            assert(b && memcmp(b, lg_cpu + (size_t)t * V, sizeof(float) * V) == 0);
        }

        // CLOSE SLOT 0 FIRST while slot 1 stays live at pos=36, then continue slot 1 through pos=71 AND reset!
        model_free(&s0);
        for (int t = 36; t < N_TOKS; t++) {
            float *b = model_forward(&s1, toks[t], t);
            assert(b && memcmp(b, lg_cpu + (size_t)t * V, sizeof(float) * V) == 0);
        }
        float *b0 = model_forward(&s1, toks[0], 0);
        assert(b0 && memcmp(b0, lg_cpu, sizeof(float) * V) == 0);
        model_free(&s1);
        plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "");
    }

    // 9. Wave 2: --info fit elastic forecast fields & model_route_json nemochonk_pool + kv_rows telemetry
    // (with static model_route_hash invariance across promotions, evictions, and refills):
    {
        char eb[64];
        snprintf(eb, sizeof eb, "%llu", (unsigned long long)(2 * rung_bytes + 2 * chunk_bytes));
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb);

        gguf_file gf;
        assert(gguf_open(&gf, out_path));
        fj wf;
        fj_begin(&wf, out_path);
        model_params mpf = { .n_ctx = N_CTX, .n_batch = 36, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };
        (void)model_nemochonk_fit_print(&gf, out_path, N_CTX, &mpf, 1, &wf);
        fj_finish(&wf);
        jv *jf = json_parse(wf.b.s, wf.b.n);
        jv *ndet = jv_get(jv_get(jf, "detail"), "nemochonk");
        assert(ndet != NULL);
        assert(jv_bool(jv_get(ndet, "mqa_kv_paged"), false) == true);
        assert((int)jv_num(jv_get(ndet, "mqa_kv_chunk_tokens"), 0) == 16);
        assert((size_t)jv_num(jv_get(ndet, "mqa_kv_chunk_bytes"), 0) == chunk_bytes);
        assert((size_t)jv_num(jv_get(ndet, "warm_rung_bytes"), 0) == rung_bytes);
        assert(jv_get(ndet, "elastic_pool_est_bytes") != NULL);
        assert(jv_get(ndet, "extra_hot_est_max_per_layer") != NULL);
        assert(jv_get(ndet, "extra_hot_est_min_per_layer") != NULL);
        assert(jv_get(ndet, "mqa_kv_gddr_ceiling_tokens") != NULL);
        jv_free(jf);
        free(wf.b.s);
        gguf_close(&gf);

        model_t mt = { 0 };
        assert(model_load(&mt, out_path, &mpf));
        uint64_t rhash0 = model_route_hash(&mt);
        char rj[4096];
        model_route_json(&mt, rj, sizeof rj);
        size_t rlen = strlen(rj);
        assert(rlen > 0 && rlen < sizeof rj);
        jv *jr0 = json_parse(rj, rlen);
        assert(jr0 != NULL);
        jv *kvr0 = jv_get(jr0, "kv_rows");
        assert(kvr0 && (int)jv_num(jv_get(kvr0, "mapped"), 0) == 16);
        assert((int)jv_num(jv_get(kvr0, "of"), 0) == N_CTX);
        assert((int)jv_num(jv_get(kvr0, "step"), 0) == 16);
        jv *np0 = jv_get(jr0, "nemochonk_pool");
        assert(np0 != NULL);
        assert((int)jv_num(jv_get(np0, "kv_chunk_tokens"), 0) == 16);
        assert((int)jv_num(jv_get(np0, "kv_vram_chunks"), 0) == 1);
        assert((int)jv_num(jv_get(np0, "extra_hot_per_layer"), -1) >= 2);
        jv_free(jr0);

        for (int t = 0; t < 40; t++) {
            float *lg = model_forward(&mt, toks[t], t);
            assert(lg != NULL);
        }
        assert(model_route_hash(&mt) == rhash0);
        model_route_json(&mt, rj, sizeof rj);
        rlen = strlen(rj);
        jv *jr1 = json_parse(rj, rlen);
        jv *kvr1 = jr1 ? jv_get(jr1, "kv_rows") : NULL;
        assert(kvr1 && (int)jv_num(jv_get(kvr1, "mapped"), 0) == 48);
        jv *np1 = jv_get(jr1, "nemochonk_pool");
        assert(np1 && (int)jv_num(jv_get(np1, "kv_evictions"), 0) >= 1);
        jv_free(jr1);
        model_free(&mt);
    }

    // 10. Wave 2: Fast-CUDA E=256 (16 rungs) TC-enabled T=1 solo + T=65 batched 0-ULP warm-promotion parity
    // AND public CLI / --info fit == runtime parity across RUNNER_NC_KV_LEND={0,1} x RUNNER_CUDA_TC={0,1}:
    {
        char dir256_tmpl[] = "/tmp/test-nemochonk-e256-XXXXXX";
        char *dir256 = mkdtemp(dir256_tmpl);
        assert(dir256);
        nc_m3_synth_256_nexp(dir256, true, 256);
        char p256[512];
        snprintf(p256, sizeof p256, "%s/e256-mixed.gguf", dir256);
        nemochonk_derive_opts d256 = {
            .src_path = dir256, .out_path = p256,
            .dense_quant = T_Q4_K, .embd_quant = T_Q6_K,
            .gate_quant = T_Q8_0, .warm_quant = T_IQ3_XXS,
            .hot_experts = 3, .n_threads = 4, .no_mtp = false,
        };
        assert(nemochonk_derive_ingest(&d256) == 0);

        uint64_t rb256 = 0, cb256 = 0;
        {
            gguf_file gf256;
            assert(gguf_open(&gf256, p256));
            nemochonk_shape sh256;
            char why256[512] = "";
            assert(nemochonk_validate_gguf_header(&gf256, &sh256, -1, false, why256, sizeof why256) == 0);
            nemochonk_layout L256;
            nemochonk_layout_compute(&sh256, N_CTX, 68, true, false, false, &L256);
            cb256 = L256.mqa_chunk_bytes;
            for (int b = 0; b < sh256.n_trunk; b++)
                if (sh256.block_ffn[b] == 'E')
                    rb256 += L256.w1_warm_slice[b] + L256.w2_warm_slice[b];
            gguf_close(&gf256);
        }

        // 10a. TC-enabled (fast_cuda=true) 16-rung promotion ON vs promotion OFF at T=1 solo & T=65 batch_keep -> 0-ULP!
        char eb256[64];
        snprintf(eb256, sizeof eb256, "%llu", (unsigned long long)(16 * rb256 + 5 * cb256));
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb256);
        gpu_tc_force(-1);

        float *s_on  = calloc(total_f, sizeof(float));
        float *s_off = calloc(total_f, sizeof(float));
        float *b_on  = calloc(65 * (size_t)V, sizeof(float));
        float *b_off = calloc(65 * (size_t)V, sizeof(float));
        assert(s_on && s_off && b_on && b_off);
        model_params mp256 = { .n_ctx = N_CTX, .n_batch = 68, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };

        for (int prom = 0; prom < 2; prom++) {
            plat_setenv("RUNNER_NC_WARM_PROMOTE", prom ? "1" : "0");
            model_t m256 = { 0 };
            assert(model_load(&m256, p256, &mp256));
            assert(model_nemochonk_extra_hot_count(&m256) == 16);
            float *sdst = prom ? s_on : s_off;
            float *bdst = prom ? b_on : b_off;
            for (int t = 0; t < N_TOKS; t++) {
                float *lg = model_forward(&m256, toks[t], t);
                assert(lg != NULL);
                memcpy(sdst + (size_t)t * V, lg, sizeof(float) * V);
            }
            if (prom) assert(model_nemochonk_warm_promotions(&m256) > 0);
            else      assert(model_nemochonk_warm_promotions(&m256) == 0);
            assert(model_forward_batch_keep(&m256, toks, 65, 0));
            for (int t = 0; t < 65; t++)
                memcpy(bdst + (size_t)t * V, model_spec_row_logits(&m256, t), sizeof(float) * V);
            model_free(&m256);
        }
        assert(memcmp(s_on, s_off, sizeof(float) * total_f) == 0);
        assert(memcmp(b_on, b_off, sizeof(float) * 65 * (size_t)V) == 0);
        free(s_on); free(s_off); free(b_on); free(b_off);
        plat_setenv("RUNNER_NC_WARM_PROMOTE", "");

        // 10b. Public controls WITHOUT test switches: --info fit and runtime agree across (KV, TC) = (0,1), (1,0), (1,1)
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", "");
        plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "");
        static const struct { const char *kv; int tc; bool expect_pool; } ctl[3] = {
            { "0", -1, false },
            { "1",  0, false },
            { "1", -1, true  },
        };
        for (int ci = 0; ci < 3; ci++) {
            plat_setenv("RUNNER_NC_KV_LEND", ctl[ci].kv);
            gpu_tc_force(ctl[ci].tc);
            gguf_file gf_c;
            assert(gguf_open(&gf_c, p256));
            fj wf_c;
            fj_begin(&wf_c, p256);
            (void)model_nemochonk_fit_print(&gf_c, p256, N_CTX, &mp256, 1, &wf_c);
            fj_finish(&wf_c);
            jv *jf_c = json_parse(wf_c.b.s, wf_c.b.n);
            jv *nd_c = jv_get(jv_get(jf_c, "detail"), "nemochonk");
            assert(nd_c != NULL);
            int fit_ex = (int)jv_num(jv_get(nd_c, "extra_hot_est_max_per_layer"), -1);
            uint64_t fit_pb = (uint64_t)jv_num(jv_get(nd_c, "elastic_pool_est_bytes"), 999);
            jv_free(jf_c);
            free(wf_c.b.s);
            gguf_close(&gf_c);

            model_t mc_rt = { 0 };
            assert(model_load(&mc_rt, p256, &mp256));
            int rt_ex = model_nemochonk_extra_hot_count(&mc_rt);
            uint64_t rt_pb = model_nemochonk_elastic_pool_bytes(&mc_rt);
            model_free(&mc_rt);

            if (!ctl[ci].expect_pool) {
                assert(fit_ex == 0 && fit_pb == 0);
                assert(rt_ex == 0 && rt_pb == 0);
            } else {
                assert(fit_ex == 253 && fit_pb > 0);
                assert(rt_ex == 253 && rt_pb > 0);
            }
        }
        plat_setenv("RUNNER_NC_KV_LEND", "");

        char rm256[600];
        snprintf(rm256, sizeof rm256, "%s.derive.json", p256); unlink(rm256);
        snprintf(rm256, sizeof rm256, "%s.README.md", p256); unlink(rm256);
        unlink(p256);
        nc_m3_synth_clean(dir256);
    }

    // 11. Sub-wave 3: Direct PTX 0-ULP parity of fused 1-CTA W1Q8_FAST (MXFP4, IQ3_XXS, IQ3_S) vs
    //     unfused W1_FAST + QUANT_Q8_FAST AND E=260 (>256 large-MoE) ex=4 (<16) dynamic warm-expert promotion 0-ULP:
    {
        gpu_tc_force(-1);
        gpu_nc *g = gpu_nc_open();
        assert(g && gpu_nc_fast_ok(g));
        int lat = 256, nff = 64, nt = 3;
        const size_t zq_b = (size_t)nt * (size_t)(lat / 32) * 40u;
        const size_t tk_b = (size_t)nt * 16u;
        const size_t h_b  = (size_t)nt * (size_t)nff * sizeof(float);
        const size_t hq_b = (size_t)nt * (size_t)(nff / 32) * 40u;
        const size_t w_max = 3u * (size_t)nff * 110u; // covers MXFP4 (17*8=136 -> wait: 256/32*17=136!), allocate 256 B/row
        const size_t w_cap = 4u * (size_t)nff * 256u;
        (void)w_max;
        uint64_t d_w = 0, d_zq = 0, d_tk = 0, d_h = 0, d_hq_ref = 0, d_hq_fus = 0;
        assert(gpu_nc_alloc(g, &d_w, w_cap) && gpu_nc_alloc(g, &d_zq, zq_b) &&
               gpu_nc_alloc(g, &d_tk, tk_b) && gpu_nc_alloc(g, &d_h, h_b) &&
               gpu_nc_alloc(g, &d_hq_ref, hq_b) && gpu_nc_alloc(g, &d_hq_fus, hq_b));

        uint8_t *hw = malloc(w_cap), *hzq = calloc(1, zq_b), *hr = malloc(hq_b), *hf = malloc(hq_b);
        assert(hw && hzq && hr && hf);
        for (size_t i = 0; i < w_cap; i++) hw[i] = (uint8_t)((i * 73u + 19u) & 0x7Fu);
        // Valid nc_q8_block rows: { float d; int32_t sum_q; int8_t qs[32]; } (40 bytes)
        for (int r = 0; r < nt * (lat / 32); r++) {
            uint8_t *blk = hzq + (size_t)r * 40u;
            float d = (r == 2) ? 0.0f : (0.0125f * (float)(1 + (r % 5)));
            memcpy(blk, &d, 4);
            int32_t sq = 0;
            for (int j = 0; j < 32; j++) {
                int8_t q = (d == 0.0f) ? 0 : (int8_t)(((r * 13 + j * 7) % 41) - 20);
                blk[8 + j] = (uint8_t)q;
                sq += q;
            }
            memcpy(blk + 4, &sq, 4);
        }
        struct { int32_t tok_idx, pick_k, slot, pad; } htk[3] = {
            { 0, 0, 0, 0 },
            { 1, 1, 2, 0 },
            { 2, 2, 1, 0 },
        };
        assert(gpu_nc_htod(g, d_w, hw, w_cap) && gpu_nc_htod(g, d_zq, hzq, zq_b) &&
               gpu_nc_htod(g, d_tk, htk, sizeof htk));

        static const struct { int kw1, kw1q; } kpairs[3] = {
            { GPU_NC_K_MXFP4_W1_FAST,  GPU_NC_K_MXFP4_W1Q8_FAST  },
            { GPU_NC_K_IQ3XXS_W1_FAST, GPU_NC_K_IQ3XXS_W1Q8_FAST },
            { GPU_NC_K_IQ3S_W1_FAST,   GPU_NC_K_IQ3S_W1Q8_FAST   },
        };
        for (int ki = 0; ki < 3; ki++) {
            assert(gpu_nc_memset_zero(g, d_hq_ref, hq_b) && gpu_nc_memset_zero(g, d_hq_fus, hq_b));
            void *a1[]  = { &d_w, &d_zq, &d_tk, &d_h, &lat, &nff, &nt };
            void *aq[]  = { &d_h, &d_hq_ref, &nff, &nt };
            void *a1q[] = { &d_w, &d_zq, &d_tk, &d_hq_fus, &lat, &nff, &nt };
            int qblks = nt * (nff >> 5);
            assert(gpu_nc_launch(g, kpairs[ki].kw1, (unsigned)(nff >> 5), (unsigned)nt, 1, 256, 1, 1, 0, 0, a1) &&
                   gpu_nc_launch(g, GPU_NC_K_QUANT_Q8_FAST, (unsigned)((qblks + 7) / 8), 1, 1, 256, 1, 1, 0, 0, aq) &&
                   gpu_nc_launch(g, kpairs[ki].kw1q, (unsigned)(nff >> 5), (unsigned)nt, 1, 256, 1, 1, 0, 0, a1q) &&
                   gpu_nc_sync_stream(g, 0) &&
                   gpu_nc_dtoh(g, hr, d_hq_ref, hq_b) &&
                   gpu_nc_dtoh(g, hf, d_hq_fus, hq_b));
            assert(memcmp(hr, hf, hq_b) == 0);
        }
        free(hw); free(hzq); free(hr); free(hf);
        gpu_nc_free_ptr(g, d_w); gpu_nc_free_ptr(g, d_zq); gpu_nc_free_ptr(g, d_tk);
        gpu_nc_free_ptr(g, d_h); gpu_nc_free_ptr(g, d_hq_ref); gpu_nc_free_ptr(g, d_hq_fus);
        gpu_nc_close(g);

        // E=260 (> 256 large-MoE) with ex=4 (< 16) dynamic warm-expert promotion -> promotions > 0 and 0-ULP!
        char dir260_tmpl[] = "/tmp/test-nemochonk-e260-XXXXXX";
        char *dir260 = mkdtemp(dir260_tmpl);
        assert(dir260);
        nc_m3_synth_256_nexp(dir260, true, 260);
        char p260[512];
        snprintf(p260, sizeof p260, "%s/e260-mixed.gguf", dir260);
        nemochonk_derive_opts d260 = {
            .src_path = dir260, .out_path = p260,
            .dense_quant = T_Q4_K, .embd_quant = T_Q6_K,
            .gate_quant = T_Q8_0, .warm_quant = T_IQ3_XXS,
            .hot_experts = 3, .n_threads = 4, .no_mtp = true,
        };
        assert(nemochonk_derive_ingest(&d260) == 0);

        uint64_t rb260 = 0, cb260 = 0;
        {
            gguf_file gf260;
            assert(gguf_open(&gf260, p260));
            nemochonk_shape sh260;
            char why260[512] = "";
            assert(nemochonk_validate_gguf_header(&gf260, &sh260, -1, true, why260, sizeof why260) == 0);
            nemochonk_layout L260;
            nemochonk_layout_compute(&sh260, N_CTX, 68, true, false, false, &L260);
            cb260 = L260.mqa_chunk_bytes;
            for (int b = 0; b < sh260.n_trunk; b++)
                if (sh260.block_ffn[b] == 'E')
                    rb260 += L260.w1_warm_slice[b] + L260.w2_warm_slice[b];
            gguf_close(&gf260);
        }
        plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "16");
        char eb260[64];
        snprintf(eb260, sizeof eb260, "%llu", (unsigned long long)(4 * rb260 + 5 * cb260));
        plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb260);
        float *s260_on  = calloc(total_f, sizeof(float));
        float *s260_off = calloc(total_f, sizeof(float));
        assert(s260_on && s260_off);
        model_params mp260 = { .n_ctx = N_CTX, .n_batch = 68, .n_threads = 4, .gpu_mode = GPU_AUTO, .no_mtp = true };
        for (int prom = 0; prom < 2; prom++) {
            plat_setenv("RUNNER_NC_WARM_PROMOTE", prom ? "1" : "0");
            model_t m260 = { 0 };
            assert(model_load(&m260, p260, &mp260));
            int ex260 = model_nemochonk_extra_hot_count(&m260);
            assert(ex260 >= 3 && ex260 < 16);
            float *sdst = prom ? s260_on : s260_off;
            for (int t = 0; t < N_TOKS; t++) {
                float *lg = model_forward(&m260, toks[t], t);
                assert(lg != NULL);
                memcpy(sdst + (size_t)t * V, lg, sizeof(float) * V);
            }
            if (prom) assert(model_nemochonk_warm_promotions(&m260) > 0);
            else      assert(model_nemochonk_warm_promotions(&m260) == 0);
            model_free(&m260);
        }
        assert(memcmp(s260_on, s260_off, sizeof(float) * total_f) == 0);
        free(s260_on); free(s260_off);
        plat_setenv("RUNNER_NC_WARM_PROMOTE", "");

        char rm260[600];
        snprintf(rm260, sizeof rm260, "%s.derive.json", p260); unlink(rm260);
        snprintf(rm260, sizeof rm260, "%s.README.md", p260); unlink(rm260);
        unlink(p260);
        nc_m3_synth_clean(dir260);
    }

    gpu_tc_force(-1);
    plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", "");
    plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "");
    assert(gpu_live_buffers() == bufs_before);

    free(lg_cpu);
    free(lg_gpu);
    char rm_path[600];
    snprintf(rm_path, sizeof rm_path, "%s.derive.json", out_path); unlink(rm_path);
    snprintf(rm_path, sizeof rm_path, "%s.README.md", out_path); unlink(rm_path);
    unlink(out_path);
    nc_m3_synth_clean(dir);
    printf("ok: NemoChonk KV-to-MoE elastic GDDR7 lending: 0-ULP across 16-tok chunk crossings, LIFO eviction, "
           "mark/reset refill, all-cached warm->host VNNI transition, mixed GDDR7+pinned-host sparse gather, "
           "--hot-experts override, and 2-slot sibling isolation (live_buffers %ld -> %ld)\n",
           bufs_before, gpu_live_buffers());
}
#endif

// Optional published-file check. Each digest covers the sequence of binary SHA-256 digests of
// the raw float32 rows, which lets the test release each batch without a 2.4 GB output file.
// The CPU baseline and the separate formatter check are in the NemoChonk compatibility report.
static int check_95b_logits(const char *backend, const char *path) {
    enum { DENSE = 2048, SPARSE = 256, N = DENSE + SPARSE, BATCH = 64, VOCAB = 262144 };
    const bool cpu = !strcmp(backend, "cpu");
    if (!cpu && strcmp(backend, "metal")) return 1;
    char digest[65];
    if (!envelope_file_sha256(path, digest) ||
        strcmp(digest, "665402a6e147818dce7bf86423c3665c0b0d7bc9fbec5b9444882eabe08d953b")) {
        fprintf(stderr, "expected the published NemoChonk 95B Q8_0 MXFP4 file\n");
        return 1;
    }

    model_params mp = { .n_ctx = N, .n_batch = BATCH, .n_threads = 6, .no_mtp = true,
                        .gpu_mode = cpu ? GPU_OFF : GPU_AUTO, .hot_experts_given = true, .hot_experts = 512 };
    if (!cpu) gpu_tc_force(0);   // the published SHA-256 digest pins the 0-ULP reference route
    model_t m = {0};
    assert(model_load(&m, path, &mp));
    assert(!strcmp(model_backend_name(&m), backend) && model_layer_count(&m) == 40 && m.n_vocab == VOCAB);
    assert(model_gpu_layer_count(&m) == (cpu ? 0 : 40));
    assert(model_nemochonk_moe_host_layers(&m) == (cpu ? 28 : 0));
    assert(model_nemochonk_moe_hot_total(&m) == (cpu ? 0 : 28 * 512));

    FILE *f = fopen("tests/fixtures/gold-corpus-2k.txt", "rb");
    assert(f);
    char text[65536];
    size_t bytes = fread(text, 1, sizeof text, f);
    assert(bytes && feof(f) && !ferror(f));
    fclose(f);
    tokenizer tok;
    assert(tokenizer_init(&tok, &m.gf));
    int32_t ids[N];
    assert(tok_encode_n(&tok, text, bytes, ids, N, true, false) == N);
    tokenizer_free(&tok);
    envelope_data_sha256(ids, sizeof ids, digest);
    assert(!strcmp(digest, "02720d44fcf432bfca5c53e15c44b9398cc3a402ba9acb854dc74e9b97ff6bd2"));

    uint8_t rows[N][32];
    for (int pos = 0; pos < N; pos += BATCH) {
        assert(model_forward_batch_keep(&m, ids + pos, BATCH, pos));
        assert(model_nemochonk_last_ok(&m));
        for (int j = 0; j < BATCH; j++) {
            const float *logits = model_spec_row_logits(&m, j);
            assert(logits);
            envelope_data_sha256_raw(logits, VOCAB * sizeof(float), rows[pos + j]);
        }
        if (pos + BATCH == DENSE || pos + BATCH == N) {
            const bool sparse = pos + BATCH == N;
            int n = sparse ? SPARSE : DENSE;
            envelope_data_sha256(rows + (sparse ? DENSE : 0), (size_t)n * sizeof rows[0], digest);
            printf("%s %s: %d rows x %d logits, digest %s\n", backend, sparse ? "sparse" : "dense", n, VOCAB, digest);
            assert(!strcmp(digest, sparse ? "bf2a2de29b9542980230d0d30c51eaa11eb75853140e7809f5ad1b5315cf8f92"
                                          : "71df5799711b74325ce3ac3e10f9c4b3fbb156e9053401365449dfc8a2ddb799"));
        }
    }
    model_free(&m);
    if (!cpu) assert(gpu_live_buffers() == 0);
    return 0;
}

// Expose both factors of each adapter gradient for the independent PyTorch
// comparison. The longer window crosses the fixture's 64-key boundary.
static int dump_adapter_grads(const char *base, const char *adapter, const char *window, const char *dest) {
    bool masked = !strcmp(window, "80-masked");
    int n = !strcmp(window, "14") ? 14 : (masked || !strcmp(window, "80")) ? 80 : 0;
    if (!n) return 1;
    model_params mp = { .gpu_mode = GPU_OFF, .n_threads = 2, .n_ctx = 128, .n_batch = 32, .lora_requests = true };
    model_t m = {0};
    if (!model_load(&m, base, &mp)) return 1;
    bool ok = m.n_vocab == 128 && model_lora_load(&m, adapter, 1.0f);
    if (ok && getenv("RUNNER_TEST_TRAIN_DEV")) {
        ok = gpu_train_init(&m);
        m.train_dev = ok;
    }
    int32_t tokens[80];
    for (int i = 0; i < n; i++) tokens[i] = 3 + (i * 7) % 124;
    double loss = 0;
    if (ok) {
        model_lora_grad_zero(&m);
        // A masked prompt still contributes to later predictions through
        // recurrent state and cached keys. Only sparse rows incur loss here.
        float weights[80] = {0};
        for (int i = 64; i < n - 1; i++) weights[i] = i % 2 ? 0.25f : 1.5f;
        ok = model_lora_backward_w(&m, tokens, n, masked ? weights : NULL, &loss);
    }
    // A device request must have exercised both directions. Otherwise
    // this comparison could silently check the CPU gradients twice.
    if (ok && m.train_dev) {
        double fw, bw, kfw, kbw;
        long nfw, nbw;
        gpu_train_prof(&m, &fw, &nfw, &bw, &nbw, &kfw, &kbw);
        fprintf(stderr, "gradient dump: %ld forward and %ld transposed device products\n", nfw, nbw);
        ok = nfw > 0 && nbw > 0;
    }
    FILE *f = ok ? fopen(dest, "wb") : NULL;
    ok = f && fwrite(&loss, sizeof loss, 1, f) == 1;
    for (int l = 0; ok && l < model_layer_count(&m); l++)
        for (int s = 0; ok && s < LW_SLOTS; s++)
            for (int side = 0; ok && side < 2; side++) {
                int count = 0;
                float *grad = model_lora_gradbuf(&m, l, s, side, &count);
                if (!grad) continue;
                int32_t header[4] = { l, s, side, count };
                ok = count > 0 && fwrite(header, sizeof header, 1, f) == 1 &&
                     fwrite(grad, sizeof *grad, (size_t)count, f) == (size_t)count;
            }
    if (f && fclose(f)) ok = false;
    model_free(&m);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    f16_init();
    if (argc == 6 && !strcmp(argv[1], "--dump-lora-grad"))
        return dump_adapter_grads(argv[2], argv[3], argv[4], argv[5]);
    if (argc == 4 && !strcmp(argv[1], "--check-95b-logits")) return check_95b_logits(argv[2], argv[3]);
    if (argc == 3 && !strcmp(argv[1], "--write-fixture")) {
        char dir_tmpl[] = "test-nemochonk-fixture-XXXXXX";
        char *dir = mkdtemp(dir_tmpl);
        assert(dir);
        nc_m3_synth(dir, argv[2]);
        nc_m3_synth_clean(dir);
        printf("wrote %s\n", argv[2]);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "--write-fixture-e64")) {
        char dir_tmpl[] = "test-nemochonk-e64-XXXXXX";
        char *dir = mkdtemp(dir_tmpl);
        assert(dir);
        plat_setenv("RUNNER_TEST_NC_FLAT_BIAS", "1");
        nc_m3_synth_256_nexp(dir, true, 64);
        plat_setenv("RUNNER_TEST_NC_FLAT_BIAS", "");
        nemochonk_derive_opts dopts = {
            .src_path = dir, .out_path = argv[2],
            .dense_quant = T_Q4_K, .embd_quant = T_Q6_K, .gate_quant = T_Q8_0,
            .warm_quant = T_IQ3_XXS, .hot_experts = 3, .n_threads = 4, .no_mtp = false,
        };
        assert(nemochonk_derive_ingest(&dopts) == 0);
        nc_m3_synth_clean(dir);
        printf("wrote %s\n", argv[2]);
        return 0;
    }

    if (argc != 1) return 1;
    test_mxfp4_host_tails();
    test_mxfp4_canonical_zero_ulp();
    test_gdp_recurrence_and_wy();
    test_end_to_end_hot_warm_invariance();
    test_derive_worker_alloc_refusal();
    test_mixed_precision_zero_ulp();
#ifdef RUNNER_GPU_CUDA
    test_kv_to_moe_elastic_lending();
#endif

    printf("test-nemochonk-m3: ALL PASSED\n");
    return 0;
}
