// Verify all 4 vision encoder families (Inkling 2, Qwen4, NemoChonk/Pixtral,
// Muse-Glimmer-1.5) against official publisher transformers 5.27.0 float32
// reference .npy fixtures across PNG/PPM decoding, preprocessing, multi-threaded
// SIMD CPU ViT+merger, CUDA resident GPU ViT+merger, and CUDA <40 MiB streaming GPU.
#include "vision.h"
#include "test_stdout.h"
#include "compat.h"
#include "npy.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *load_npy_f32(const char *path, size_t *n_elem_out) {
    FILE *f = plat_fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    npy_header h;
    char why[128] = "";
    if (!npy_read_header(f, &h, why, sizeof why) || strcmp(h.descr, "<f4") != 0 || h.fortran_order) {
        fprintf(stderr, "bad npy %s: %s (descr=%s)\n", path, why, h.descr);
        fclose(f);
        return NULL;
    }
    size_t n = 1;
    for (int i = 0; i < h.ndim; i++) n *= (size_t)h.shape[i];
    if (!npy_seek(f, h.data_offset)) { fclose(f); return NULL; }
    float *buf = malloc(n * sizeof(float));
    if (!buf || fread(buf, sizeof(float), n, f) != n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *n_elem_out = n;
    return buf;
}

static void compare_vecs(const char *label, const float *got, const float *gold, size_t n,
                         double min_cos, double max_allow_diff) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0, sum_diff = 0.0;
    for (size_t i = 0; i < n; i++) {
        double a = (double)got[i], b = (double)gold[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        double d = fabs(a - b);
        if (d > max_diff) max_diff = d;
        sum_diff += d;
    }
    double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
    double mae = sum_diff / (double)n;
    printf("  %-34s cos=%.8f  mae=%.3e  max_diff=%.3e\n", label, cos_sim, mae, max_diff);
    if (!(cos_sim >= min_cos) || !(max_diff <= max_allow_diff)) {
        fprintf(stderr, "FAIL %s: cos=%.8f (want >= %.8f), max_diff=%.3e (want <= %.3e)\n",
                label, cos_sim, min_cos, max_diff, max_allow_diff);
        if (!getenv("VISION_NO_ABORT")) exit(1);
    }
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc < 3) {
        printf("skip: test-vision-encoders (usage: %s <mmproj_dir> <gold_dir>)\n", argv[0]);
        return 0;
    }
    const char *mmproj_dir = argv[1];
    const char *gold_dir   = argv[2];

    char png_path[512], ppm_path[512], bmp_path[512], jpg_path[512], jpg_npy[512], err[256];
    snprintf(png_path, sizeof png_path, "%s/test_quad_256x192.png", gold_dir);
    snprintf(ppm_path, sizeof ppm_path, "%s/test_quad_256x192.ppm", gold_dir);
    snprintf(bmp_path, sizeof bmp_path, "%s/test_quad_256x192.bmp", gold_dir);
    snprintf(jpg_path, sizeof jpg_path, "%s/test_quad_256x192.jpg", gold_dir);
    snprintf(jpg_npy,  sizeof jpg_npy,  "%s/test_quad_256x192_jpg_rgb.npy", gold_dir);

    runner_vision_image img_png, img_ppm;
    if (!runner_vision_decode_image_file(png_path, &img_png, err, sizeof err)) {
        fprintf(stderr, "PNG decode failed: %s\n", err);
        return 1;
    }
    if (!runner_vision_decode_image_file(ppm_path, &img_ppm, err, sizeof err)) {
        fprintf(stderr, "PPM decode failed: %s\n", err);
        return 1;
    }
    if (img_png.width != 256 || img_png.height != 192 ||
        img_ppm.width != 256 || img_ppm.height != 192 ||
        memcmp(img_png.rgba, img_ppm.rgba, 256u * 192u * 4u) != 0) {
        fprintf(stderr, "FAIL: PNG vs PPM decoded RGBA mismatch!\n");
        return 1;
    }
    printf("ok: pure-C PNG and PPM decoders match 100%% byte-for-byte on 256x192 RGBA\n");

    FILE *fbmp = plat_fopen(bmp_path, "rb");
    if (fbmp) {
        fclose(fbmp);
        runner_vision_image img_bmp;
        if (!runner_vision_decode_image_file(bmp_path, &img_bmp, err, sizeof err) ||
            img_bmp.width != 256 || img_bmp.height != 192 ||
            memcmp(img_png.rgba, img_bmp.rgba, 256u * 192u * 4u) != 0) {
            fprintf(stderr, "FAIL: BMP decode mismatch (%s)\n", err);
            return 1;
        }
        runner_vision_image_free(&img_bmp);
        printf("ok: pure-C BMP decoder matches PNG 100%% byte-for-byte on 256x192 RGBA\n");
    }

    FILE *fjpg = plat_fopen(jpg_path, "rb");
    if (fjpg) {
        fclose(fjpg);
        runner_vision_image img_jpg;
        if (!runner_vision_decode_image_file(jpg_path, &img_jpg, err, sizeof err) ||
            img_jpg.width != 256 || img_jpg.height != 192) {
            fprintf(stderr, "FAIL: JPEG decode failed (%s)\n", err);
            return 1;
        }
        size_t n_jrgb = 0;
        float *gold_jrgb = load_npy_f32(jpg_npy, &n_jrgb);
        if (!gold_jrgb || n_jrgb != 256u * 192u * 3u) {
            fprintf(stderr, "FAIL: bad jpg ref npy\n");
            return 1;
        }
        int max_jdiff = 0;
        double sum_jdiff = 0.0;
        for (size_t p = 0; p < 256u * 192u; p++) {
            for (int ch = 0; ch < 3; ch++) {
                int g = (int)img_jpg.rgba[p * 4 + (size_t)ch];
                int r = (int)(gold_jrgb[p * 3 + (size_t)ch] + 0.5f);
                int d = abs(g - r);
                if (d > max_jdiff) max_jdiff = d;
                sum_jdiff += (double)d;
            }
        }
        printf("ok: pure-C JPEG decoder vs Pillow: mae=%.3f/255, max_diff=%d/255\n",
               sum_jdiff / (double)(256u * 192u * 3u), max_jdiff);
        if (max_jdiff > 3) {
            fprintf(stderr, "FAIL: JPEG decode drifted > 3 levels vs libjpeg/Pillow!\n");
            return 1;
        }
        runner_vision_image_free(&img_jpg);
        free(gold_jrgb);
    }

    static const struct {
        const char *title;
        const char *mmproj;
        const char *chw_npy;
        const char *emb_npy;
        int want_tokens, want_dim;
    } cases[4] = {
        { "Inkling-2 (inkling2v)",     "mmproj-Inkling-2-Mini-F16.gguf",                  "inkling2v_chw.npy", "inkling2v_embeds.npy", 35, 2304 },
        { "Qwen4 (qwen3vl_merger)",    "mmproj-Qwen4-35B-A3B-F16.gguf",                   "qwen3vl_chw.npy",   "qwen3vl_embeds.npy",   70, 2048 },
        { "NemoChonk (pixtral)",       "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "pixtral_chw.npy",   "pixtral_embeds.npy",   70, 3072 },
        { "Muse-1.5 (muse-glimmer)",   "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf",           "muse15_chw.npy",    "muse15_embeds.npy",    63, 6656 },
    };

    for (int c = 0; c < 4; c++) {
        char mpath[512], cpath[512], epath[512];
        snprintf(mpath, sizeof mpath, "%s/%s", mmproj_dir, cases[c].mmproj);
        snprintf(cpath, sizeof cpath, "%s/%s", gold_dir,   cases[c].chw_npy);
        snprintf(epath, sizeof epath, "%s/%s", gold_dir,   cases[c].emb_npy);

        printf("=== %s ===\n", cases[c].title);
        size_t n_chw = 0, n_emb = 0;
        float *gold_chw = load_npy_f32(cpath, &n_chw);
        float *gold_emb = load_npy_f32(epath, &n_emb);
        if (!gold_chw || !gold_emb) return 1;

        plat_setenv("RUNNER_VISION_CUDA_STREAM", "0");
        runner_vision_model *vm = runner_vision_load(mpath, 12, true, err, sizeof err);
        if (!vm) { fprintf(stderr, "load failed: %s\n", err); return 1; }

        float *got_chw = NULL;
        int oh = 0, ow = 0;
        if (!runner_vision_preprocess(vm, &img_png, &got_chw, &oh, &ow, err, sizeof err)) {
            fprintf(stderr, "preprocess failed: %s\n", err);
            return 1;
        }
        if ((size_t)3 * (size_t)oh * (size_t)ow != n_chw) {
            fprintf(stderr, "preprocess size mismatch: got 3x%dx%d vs %zu\n", oh, ow, n_chw);
            return 1;
        }
        compare_vecs("preprocess CHW vs PyTorch", got_chw, gold_chw, n_chw, 0.999999, 5e-4);

        // 1. Multi-threaded SIMD CPU ViT + merger on exact gold_chw
        runner_vision_embed emb_cpu = {0};
        if (!runner_vision_encode_chw(vm, gold_chw, oh, ow, true, &emb_cpu, err, sizeof err)) {
            fprintf(stderr, "CPU encode failed: %s\n", err);
            return 1;
        }
        if (emb_cpu.n_tokens != cases[c].want_tokens || emb_cpu.proj_dim != cases[c].want_dim) {
            fprintf(stderr, "shape mismatch: %dx%d vs %dx%d\n",
                    emb_cpu.n_tokens, emb_cpu.proj_dim, cases[c].want_tokens, cases[c].want_dim);
            return 1;
        }
        compare_vecs("SIMD CPU ViT+merger vs PyTorch", emb_cpu.data, gold_emb, n_emb, 0.99999, 5e-3);

        // 2. CUDA Resident GPU ViT + merger
        if (vm->gpu) {
            runner_vision_embed emb_gpu = {0};
            if (!runner_vision_encode_chw(vm, gold_chw, oh, ow, false, &emb_gpu, err, sizeof err)) {
                fprintf(stderr, "CUDA resident encode failed: %s\n", err);
                return 1;
            }
            compare_vecs("CUDA GPU (resident) vs PyTorch", emb_gpu.data, gold_emb, n_emb, 0.99999, 5e-3);
            compare_vecs("CUDA GPU (resident) vs SIMD CPU", emb_gpu.data, emb_cpu.data, n_emb, 0.999999, 5e-3);
            runner_vision_embed_free(&emb_gpu);
        } else {
            fprintf(stderr, "FAIL: expected CUDA GPU context to bind!\n");
            return 1;
        }
        runner_vision_free(vm);

        // 3. CUDA Low-VRAM (<40 MiB) Streaming GPU mode + End-to-End from PNG
        plat_setenv("RUNNER_VISION_CUDA_STREAM", "1");
        runner_vision_model *vm_st = runner_vision_load(mpath, 12, true, err, sizeof err);
        if (!vm_st || !vm_st->gpu) { fprintf(stderr, "CUDA stream load failed\n"); return 1; }
        runner_vision_embed emb_e2e = {0};
        if (!runner_vision_encode_image(vm_st, &img_png, &emb_e2e, err, sizeof err)) {
            fprintf(stderr, "CUDA stream e2e failed: %s\n", err);
            return 1;
        }
        compare_vecs("CUDA GPU (<40MB stream E2E PNG)", emb_e2e.data, gold_emb, n_emb, 0.99995, 2e-2);

        runner_vision_embed_free(&emb_e2e);
        runner_vision_embed_free(&emb_cpu);
        runner_vision_free(vm_st);
        free(got_chw);
        free(gold_chw);
        free(gold_emb);
    }

    runner_vision_image_free(&img_png);
    runner_vision_image_free(&img_ppm);
    printf("ALL 4 VISION ENCODER FAMILIES PASSED (PNG/PPM + Preprocess + SIMD CPU + CUDA Resident + CUDA Stream)!\n");
    return 0;
}
