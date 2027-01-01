// `runner derive` (R17.6.1): make a file from a parent, measure it against a
// named reference, and write its record and its card. docs/derive-design.md
// holds the design and the decisions it was built to.
//
// Every step is an existing mode of this binary, run as a sub-process of
// it: the file is made by `--rewrite` and scored by `--score --score-top`,
// so a derived file is made and measured exactly as those modes make and
// measure one, with their own checks and records. What lives here is the
// order of the steps, the comparison, and the two documents.
//
// The comparison is scripts/gold-logits.py's, so a parent-file number and a
// publisher-reference number mean the same thing: KL over the reference's
// top 20, both sides renormalised, the other side floored at its smallest
// listed logprob minus 2 where it does not list a reference token; top-1
// agreement by argmax; margin-qualified = the reference's top-1 to top-2 gap
// above 0.5 nats. Position pos of the window is score row
// n_special + pos - 1 (the row that predicts the token at pos).
#include "derive.h"
#include "derive_task.h"
#include "nemochonk.h"
#include "kimi.h"
#include <limits.h>
#include "compat.h"
#include "gguf.h"
#include "json.h"
#include "envelope.h"
#include "fp16.h"
#include "fpclass.h"
#include "quants.h"
#include "ref_logits.h"
#include "runner.h"
#include "tokenizer.h"
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define DERIVE_TOP 20
// the house bar, stated against the publisher's float32 model only
#define BAR_MEAN_KLD 0.05
#define BAR_MQ_TOP1 97.0

// the recipe: rewrite flags passed through as given, recorded by key
static const struct { const char *flag, *key; bool file; } RECIPE[] = {
    { "--quant", "quant", false }, { "--type-plan", "type_plan", true },
    { "--imatrix", "imatrix", true }, { "--prune-experts", "prune_experts", true },
    { "--remove-sublayer", "remove_sublayer", false }, { "--merge-lora", "merge_lora", true },
};
#define N_RECIPE (int)(sizeof RECIPE / sizeof RECIPE[0])

typedef struct {
    const char *parent, *out, *corpus, *reference_hf, *reference_logits;
    const char *task, *task_parent;
    long long ram_cap;         // --ram-cap: optional RAM cap in bytes (0 = unset)
    const char *ref_args[8];   // --reference-arg: passed to gold-logits.py as given
    const char *license;       // --license: for a parent that declares none
    const char *base_model;    // --base-model REPO[@REV]: the publisher's repository
    const char *credits[8];    // --credit TEXT: inputs the card credits
    const char *compares[8];   // --compare LABEL=GOLD.json[:SIDE][:BYTES]
    int n_compares;
    int n_credits;
    int n_ref_args;
    const char *ctx, *threads, *gpu;
    const char *recipe[N_RECIPE];   // by RECIPE index; NULL = not given
    int start, stride, count;
    bool corpus_given;
    bool type_plan_strict;
    bool protect_spine;
    bool full_vocab_kl;
    bool kld_mode_given;
    // --target-size: a plan ranked from --quant-error (sized_plan)
    long long target_size;
    const char *high, *low, *match;
    const char *mid, *ladder;      // --mid T, --ladder T1,...,Tn (R4.34.1)
    const char *rungs[8];          // the ladder, high to low: --high[,--mid],--low or --ladder
    int n_rungs;
    char ladder_buf[256];
    bool group_tensor;
    // NemoChonk safetensors checkpoint foundry ingestion options
    int hot_experts;
    bool hot_experts_given;
    bool no_mtp;
    const char *hot_profile;
    const char *gate_quant;
    const char *embd_quant;
    const char *warm_quant;
} derive_opts;

// what sized_plan decided, for the record
typedef struct {
    char *report, *plan;      // OUT.quant-error.jsonl, OUT.type-plan.json
    long long save_bytes;     // the bytes the demotions had to save
    char **demoted;           // the demoted groups, in the order they left the top rung
    const char **demoted_to;  // the rung each ended on
    int n_demoted;
    int n_skipped;            // hull steps that jumped a dominated rung
    char *skipped;            // "group from->to; ..." for the record, or NULL
    char **held;              // tensors the imatrix has no entry for, held at the top (R4.34.2)
    int n_held;
    long long held_bytes;     // what those tensors take at the top rung
    int n_protected_spine;    // non-routed spine tensors held >= q6_k by --protect-spine
    long long protected_spine_bytes;
} sized_result;

// A 95% interval for the two numbers the bar is stated on (R4.46). A mean
// over a few hundred positions with a heavy tail can sit on either side of
// the bar by chance, so the verdict is read from the interval, not the point.
typedef struct {
    bool have;                 // the reference result had per-position rows
    bool have_mq;              // and at least one margin-qualified position
    int block;                 // the bootstrap's block length, in scored positions
    double kld_lo, kld_hi, mq_lo, mq_hi;
} bar_ci;

enum { BAR_FAIL = 0, BAR_PASS = 1, BAR_NOT_DECIDED = 2 };
#define BOOT_SEED 1
#define BOOT_RESAMPLES 10000

typedef struct {
    int positions, qualified;
    double mean_kld, median_kld, max_kld, top1_pct, mq_top1_pct;
    bool have_median, have_qualified;
    bar_ci ci;
    char reference_sha[65], window_sha[65], backend[64];
    const char *reference_class;    // publisher reference only
    const char *reference_dtype;    // its arithmetic, as gold-logits reported it
} derive_measure;

static void derive_usage(FILE *f) {
    fprintf(f,
        "usage: runner derive -m PARENT.gguf -o OUT.gguf RECIPE [options]\n\n"
        "Make a file from PARENT with the rewrite path, measure it against a\n"
        "named reference, and write OUT, OUT.derive.json (the record) and\n"
        "OUT.README.md (a Hugging Face card).\n\n"
        "recipe (at least one; each is the --rewrite flag of the same name):\n"
        "  --quant TYPE  --type-plan PLAN  --imatrix FILE  --prune-experts PLAN\n"
        "  --type-plan-strict  reject declined rules or fallbacks before writing\n"
        "  --protect-spine  keep non-routed spine tensors >= q6_k (demote routed experts only below q6_k)\n"
        "  --remove-sublayer LIST  --merge-lora ADAPTER\n"
        "  --target-size BYTES --high T --low T [--mid T] [--match S] [--group block|tensor]\n"
        "  --target-size BYTES --ladder T1,T2,...,Tn [--match S] [--group block|tensor]\n"
        "                 selective precision: cost every tensor with --quant-error,\n"
        "                 demote the groups that add the least error per byte saved\n"
        "                 from T high to T low until the file fits BYTES, as\n"
        "                 scripts/type-plan-by-sensitivity.py ranks them (with\n"
        "                 --imatrix, the errors are importance-weighted). A ladder\n"
        "                 (--mid, or --ladder high to low) demotes one rung at a\n"
        "                 time: the cheapest next step down any group's lower\n"
        "                 convex hull of (bytes, error) over the ladder\n\n"
        "measurement:\n"
        "  --task-parent RECORD  reuse checked parent results from a prior derive record.\n"
        "  --task FILE    optional paired JSON task, one greedy CPU token per prompt.\n"
        "  --reference hf:DIR|logits:MANIFEST.json\n"
        "                 the publisher's model in float32, either live through\n"
        "                 scripts/gold-logits.py (hf:DIR, needs Python with torch and\n"
        "                 transformers) or streamed from pinned pre-computed reference\n"
        "                 logits (logits:MANIFEST.json, xyntetik.runner.ref-logits.v1,\n"
        "                 full rows give float64 KL, pooled top-K a lower bound only).\n"
        "                 Only eligible publisher runs get a bar verdict.\n"
        "                 Default: the parent file in Runner's arithmetic, named so\n"
        "                 on the card, with no bar verdict\n"
        "  --kld-mode top20-floor2|full-vocab-f64  with --reference: top-20 floored KL\n"
        "                 (default for hf:DIR) or exact full-vocabulary float64 KL\n"
        "  --ram-cap BYTES  fail fast before scoring if file size + streaming buffer\n"
        "                 exceeds BYTES (accepts M/MiB/G/GiB suffix)\n"
        "  --reference-arg ARG  with --reference: pass ARG to gold-logits.py as\n"
        "                 given, repeatable (--upcast-at-use, or --offload-dir DIR\n"
        "                 --max-memory GIB, for a reference too large for float32\n"
        "                 in memory)\n"
        "  --base-model REPO[@REV]  the publisher's repository (and revision): the\n"
        "                 card's base_model, and the reference's name on the card\n"
        "  --credit TEXT  credit an input on the card (repeatable), e.g. an imatrix\n"
        "  --compare LABEL=GOLD.json[:SIDE][:BYTES]  with --reference: another file's\n"
        "                 gold run with the same method, reference and window (side a or b),\n"
        "                 on the card with the paired tests (repeatable)\n"
        "  --license ID   the licence of a parent that declares no general.license\n"
        "                 (its source's terms; refused if the parent declares another)\n"
        "  --corpus FILE  the text (default tests/fixtures/gold-corpus-2k.txt)\n"
        "  --window S:T:N positions S + n*T for n < N (default 8:3:1500; the records\n"
        "                 before 1.20 used 8:15:300, the same text)\n"
        "  -c N, --context N, -t N, --gpu X  passed to the score runs (--gpu default off)\n\n"
        "nemochonk safetensors foundry (-m CHECKPOINT_DIR -o OUT.gguf):\n"
        "  --hot-experts N        hot routed experts/layer in GPU VRAM (default 60 of 512)\n"
        "  --hot-experts-profile FILE  optional JSON expert frequency table for permutation\n"
        "  --embd-quant TYPE      precision for token_embd & output (bf16|q8_0|q6_k|q5_k|q4_k)\n"
        "  --gate-quant bf16|q8_0 precision for GDP alpha/beta & Sparse-MQA indexers (bf16)\n"
        "  --warm-quant TYPE      precision for DDR5 warm experts (mxfp4|iq3_xxs|iq3_s)\n"
        "  --no-mtp               omit Depth-3 MTP block 40 from text-only build\n\n"
        "kimi (Kimi-K3.1-Pro) safetensors foundry (-m CHECKPOINT_DIR -o OUT.gguf):\n"
        "  --quant TYPE           Protected Spine precision (default q4_k; or q6_k|q8_0|bf16)\n"
        "  --embd-quant TYPE      precision for token_embd & output (auto q6_k for q4_k)\n"
        "  --gate-quant q8_0|bf16 precision for KDA gates & Gated DSA indexers (default q8_0)\n"
        "  --warm-quant TYPE      cold O_DIRECT expert bundle codec (iq3_xxs[_rans]|dual_e8[_rans]|q3_k[_rans]|mxfp4[_rans]|q4_k[_rans]|q8_0|bf16)\n"
        "  --hot-experts N        VRAM hot routed experts/layer (default 0: full 31.5 GiB spine priority)\n"
        "  --hot-experts-profile FILE|auto  KMC1 co-activation clique 1D-TSP LBA + Single-E8 tail profile, or 'auto'\n"
        "  --no-mtp               omit embedded Kimi-K3.1-Pro-DSpark speculative drafter\n"
        "  (streaming & DSpark env: RUNNER_KIMI_DSPARK_DIR, RUNNER_KIMI_STREAM_REPO, RUNNER_KIMI_SCRATCH_DIR)\n\n"
        "The parent must declare general.license: the card copies it.\n\n"
        "  runner derive --card-from OUT.derive.json [-o CARD.md]\n"
        "                 rewrite a card from its record alone (no measurement)\n\n"
        "Environment: RUNNER_GOLD_PYTHON (default python3), RUNNER_GOLD_LOGITS\n"
        "(default scripts/gold-logits.py beside this binary).\n");
}

// files shipped beside the binary, spelled in the platform's separator so
// the path joined to plat_executable_dir() (which ends in '\\' on Windows)
// is one style throughout
#ifdef _WIN32
#define BESIDE_CORPUS "tests\\fixtures\\gold-corpus-2k.txt"
#define BESIDE_GOLD   "scripts\\gold-logits.py"
#else
#define BESIDE_CORPUS "tests/fixtures/gold-corpus-2k.txt"
#define BESIDE_GOLD   "scripts/gold-logits.py"
#endif

static char *join(const char *a, const char *b) {
    size_t n = strlen(a) + strlen(b) + 1;
    char *s = malloc(n);
    if (s) snprintf(s, n, "%s%s", a, b);
    return s;
}

static char *suffixed(const char *path, const char *suffix) { return join(path, suffix); }

static bool parse_window(const char *s, derive_opts *o) {
    int a, b, c;
    char tail;
    if (sscanf(s, "%d:%d:%d%c", &a, &b, &c, &tail) != 3 || a < 1 || b < 1 || c < 1) return false;
    if ((long long)a + (long long)(c - 1) * b + 2 > 100000000LL) return false;   // 1e8 tokens
    o->start = a; o->stride = b; o->count = c;
    return true;
}

static int parse_args(int argc, char **argv, derive_opts *o) {
    memset(o, 0, sizeof *o);
    // every third position of the 4,510 tokens the earlier default, 8:15:300,
    // already read: no forward more, an interval about 2.2 times narrower.
    // Every position would have the reference hold 4,500 rows of the whole
    // vocabulary (4.7 GB for 262,144 tokens), so that is left to --window
    o->start = 8; o->stride = 3; o->count = 1500;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { derive_usage(stdout); return 0; }
        if (!strcmp(a, "--type-plan-strict")) { o->type_plan_strict = true; continue; }
        if (!strcmp(a, "--protect-spine")) { o->protect_spine = true; continue; }
        if (!strcmp(a, "--no-mtp")) { o->no_mtp = true; continue; }
        if (i + 1 >= argc) {
            fprintf(stderr, "error: runner derive: %s needs a value (runner derive --help)\n", a);
            return 1;
        }
        const char *v = argv[++i];
        int r = -1;
        for (int k = 0; k < N_RECIPE; k++) if (!strcmp(a, RECIPE[k].flag)) r = k;
        if (r >= 0) o->recipe[r] = v;
        else if (!strcmp(a, "-m")) o->parent = v;
        else if (!strcmp(a, "-o") || !strcmp(a, "--out")) o->out = v;
        else if (!strcmp(a, "--task-parent")) o->task_parent = v;
        else if (!strcmp(a, "--task")) o->task = v;
        else if (!strcmp(a, "--corpus")) o->corpus = v;
        else if (!strcmp(a, "--license")) o->license = v;
        else if (!strcmp(a, "--base-model")) o->base_model = v;
        else if (!strcmp(a, "--compare")) {
            if (o->n_compares == 8) { fprintf(stderr, "error: at most 8 --compare\n"); return 1; }
            o->compares[o->n_compares++] = v;
        }
        else if (!strcmp(a, "--credit")) {
            if (o->n_credits == 8) { fprintf(stderr, "error: at most 8 --credit\n"); return 1; }
            o->credits[o->n_credits++] = v;
        }
        else if (!strcmp(a, "--reference-arg")) {
            if (o->n_ref_args == (int)(sizeof o->ref_args / sizeof o->ref_args[0])) {
                fprintf(stderr, "error: at most 8 --reference-arg\n");
                return 1;
            }
            o->ref_args[o->n_ref_args++] = v;
        }
        else if (!strcmp(a, "-c") || !strcmp(a, "--context")) o->ctx = v;
        else if (!strcmp(a, "-t")) o->threads = v;
        else if (!strcmp(a, "--gpu")) o->gpu = v;
        else if (!strcmp(a, "--hot-experts")) {
            char *endp = NULL;
            long hv = strtol(v, &endp, 10);
            if (!endp || *endp || hv < 0 || hv > NEMOCHONK_MAX_EXPERTS) {
                fprintf(stderr, "error: --hot-experts expects an integer in 0..%d (got %s)\n",
                        NEMOCHONK_MAX_EXPERTS, v);
                return 1;
            }
            o->hot_experts = (int)hv;
            o->hot_experts_given = true;
        }
        else if (!strcmp(a, "--hot-experts-profile")) o->hot_profile = v;
        else if (!strcmp(a, "--gate-quant")) o->gate_quant = v;
        else if (!strcmp(a, "--embd-quant")) o->embd_quant = v;
        else if (!strcmp(a, "--warm-quant")) o->warm_quant = v;
        else if (!strcmp(a, "--high")) o->high = v;
        else if (!strcmp(a, "--low")) o->low = v;
        else if (!strcmp(a, "--mid")) o->mid = v;
        else if (!strcmp(a, "--ladder")) o->ladder = v;
        else if (!strcmp(a, "--match")) o->match = v;
        else if (!strcmp(a, "--group")) {
            if (strcmp(v, "block") && strcmp(v, "tensor")) {
                fprintf(stderr, "error: --group is block or tensor (got %s)\n", v);
                return 1;
            }
            o->group_tensor = !strcmp(v, "tensor");
        } else if (!strcmp(a, "--target-size")) {
            char *end;
            o->target_size = strtoll(v, &end, 10);
            if (*end || o->target_size < 1) {
                fprintf(stderr, "error: --target-size is a byte count (got %s)\n", v);
                return 1;
            }
        } else if (!strcmp(a, "--ram-cap")) {
            char *end = NULL;
            long long val = strtoll(v, &end, 10);
            long long mult = 1;
            if (end && *end) {
                if (!strcmp(end, "K") || !strcmp(end, "KiB")) mult = 1024LL;
                else if (!strcmp(end, "M") || !strcmp(end, "MiB")) mult = 1024LL * 1024LL;
                else if (!strcmp(end, "G") || !strcmp(end, "GiB")) mult = 1024LL * 1024LL * 1024LL;
                else val = 0;
            }
            if (val < 1 || val > (INT64_MAX / mult)) {
                fprintf(stderr, "error: --ram-cap expects a positive byte count (optional K/M/G/KiB/MiB/GiB suffix, got %s)\n", v);
                return 1;
            }
            o->ram_cap = val * mult;
        }
        else if (!strcmp(a, "--reference")) {
            if (!strncmp(v, "hf:", 3) && v[3]) {
                o->reference_hf = v + 3;
                o->reference_logits = NULL;
            } else if (!strncmp(v, "logits:", 7) && v[7]) {
                o->reference_logits = v + 7;
                o->reference_hf = NULL;
            } else {
                fprintf(stderr, "error: --reference takes hf:DIR or logits:MANIFEST.json\n");
                return 1;
            }
        } else if (!strcmp(a, "--kld-mode")) {
            if (!strcmp(v, "top20-floor2")) {
                o->full_vocab_kl = false;
                o->kld_mode_given = true;
            } else if (!strcmp(v, "full-vocab-f64")) {
                o->full_vocab_kl = true;
                o->kld_mode_given = true;
            } else {
                fprintf(stderr, "error: --kld-mode is top20-floor2 or full-vocab-f64 (got %s)\n", v);
                return 1;
            }
        } else if (!strcmp(a, "--window")) {
            if (!parse_window(v, o)) {
                fprintf(stderr, "error: --window is START:STRIDE:COUNT, each at least 1 "
                        "(got %s)\n", v);
                return 1;
            }
        } else {
            fprintf(stderr, "error: runner derive: unknown option %s (runner derive --help)\n", a);
            return 1;
        }
    }
    if (o->task_parent && !o->task) {
        fprintf(stderr, "error: --task-parent requires --task FILE\n");
        return 1;
    }
    if (o->n_compares && !o->reference_hf && !o->reference_logits) {
        fprintf(stderr, "error: --compare sets other files beside this one against the publisher "
                "reference and needs --reference hf:DIR or logits:MANIFEST.json\n");
        return 1;
    }
    if (o->n_ref_args && !o->reference_hf) {
        fprintf(stderr, "error: --reference-arg passes arguments to scripts/gold-logits.py and "
                "needs --reference hf:DIR\n");
        return 1;
    }
    if (o->kld_mode_given && !o->reference_hf && !o->reference_logits) {
        fprintf(stderr, "error: --kld-mode needs --reference hf:DIR or --reference logits:MANIFEST.json\n");
        return 1;
    }
    if (!o->parent || !o->out) {
        fprintf(stderr, "error: runner derive needs -m PARENT and -o OUT (runner derive --help)\n");
        return 1;
    }
    if (o->target_size) {
        // the plan is computed, and its types are the ladder: --high[,--mid],--low,
        // or --ladder T1,...,Tn (high to low)
        if (o->ladder) {
            if (o->high || o->low || o->mid) {
                fprintf(stderr, "error: give --ladder or --high/--low (with --mid), not both\n");
                return 1;
            }
            snprintf(o->ladder_buf, sizeof o->ladder_buf, "%s", o->ladder);
            for (char *tok = strtok(o->ladder_buf, ","); tok; tok = strtok(NULL, ",")) {
                if (o->n_rungs == (int)(sizeof o->rungs / sizeof o->rungs[0])) {
                    fprintf(stderr, "error: --ladder takes at most 8 types\n");
                    return 1;
                }
                o->rungs[o->n_rungs++] = tok;
            }
        } else if (o->high && o->low) {
            o->rungs[o->n_rungs++] = o->high;
            if (o->mid) o->rungs[o->n_rungs++] = o->mid;
            o->rungs[o->n_rungs++] = o->low;
        } else {
            fprintf(stderr, "error: --target-size needs --high T and --low T, the candidates' "
                    "type and the type a demoted group gets (or --ladder T1,...,Tn)\n");
            return 1;
        }
        bool distinct = o->n_rungs >= 2;
        for (int i = 0; i < o->n_rungs; i++) {
            for (int j = 0; j < i; j++) distinct &= strcmp(o->rungs[i], o->rungs[j]) != 0;
            int qt = quantize_type_from_name(o->rungs[i]);
            if (qt < 0 && !(i == 0 && qt == T_KEEP)) {
                fprintf(stderr, "error: '%s' is not a writable type (one of " QUANT_TYPE_NAMES
                        ", keep only as the top rung)\n", o->rungs[i]);
                return 1;
            }
        }
        if (!distinct) {
            fprintf(stderr, "error: a ladder is two or more different types, high to low\n");
            return 1;
        }
        o->high = o->rungs[0];
        o->low = o->rungs[o->n_rungs - 1];
        if (o->recipe[0] || o->recipe[1]) {
            fprintf(stderr, "error: --target-size writes its own type plan from --high and "
                    "--low; drop %s\n", o->recipe[0] ? "--quant" : "--type-plan");
            return 1;
        }
    } else if (o->high || o->low || o->mid || o->ladder || o->match || o->group_tensor) {
        fprintf(stderr, "error: --high, --low, --mid, --ladder, --match and --group shape "
                "--target-size's plan and need --target-size\n");
        return 1;
    }
    if (o->type_plan_strict && !o->recipe[1] && !o->target_size) {
        fprintf(stderr, "error: --type-plan-strict needs --type-plan or --target-size\n");
        return 1;
    }
    bool is_ckpt = nemochonk_derive_is_checkpoint(o->parent) ||
                   kimi_derive_is_checkpoint(o->parent);
    if (o->protect_spine && !o->target_size && !o->recipe[0] && !is_ckpt) {
        fprintf(stderr, "error: --protect-spine needs --target-size, --quant, or a checkpoint foundry parent\n");
        return 1;
    }
    if (o->protect_spine && o->recipe[0] && !is_ckpt) {
        int dq = quantize_type_from_name(o->recipe[0]);
        if (!quantize_type_is_spine_safe(dq)) {
            fprintf(stderr, "error: --protect-spine refuses --quant %s (< q6_k) across the non-routed spine; "
                    "use --target-size --high q6_k --low %s --protect-spine to demote only routed experts\n",
                    o->recipe[0], o->recipe[0]);
            return 1;
        }
    }
    bool any = o->target_size > 0 || is_ckpt;
    for (int k = 0; k < N_RECIPE; k++) any |= o->recipe[k] != NULL;
    if (!any) {
        fprintf(stderr, "error: runner derive needs a recipe (--quant, --type-plan, --imatrix, "
                "--prune-experts, --remove-sublayer, --merge-lora or --target-size): a file "
                "with no change "
                "from its parent has nothing to measure\n");
        return 1;
    }
    return -1;
}

// a sub-run of this binary; its exit status
static int run_self(const char *self, const char **args) {
    const char *argv[48];
    int n = 0;
    argv[n++] = self;
    for (; *args && n < 47; args++) argv[n++] = *args;
    argv[n] = NULL;
    return plat_spawn_wait(argv);
}

// `--score --score-top 20` of model over the window's head, into out
static bool score(const char *self, const derive_opts *o, const char *model,
                  const char *out, int n_tokens, const char *score_ref) {
    char ntok[16];
    snprintf(ntok, sizeof ntok, "%d", n_tokens);
    const char *a[28];
    int n = 0;
    a[n++] = "-m"; a[n++] = model; a[n++] = "--score"; a[n++] = "--score-top"; a[n++] = "20";
    a[n++] = "-f"; a[n++] = o->corpus; a[n++] = "--score-out"; a[n++] = out;
    a[n++] = "--score-tokens"; a[n++] = ntok;
    if (score_ref) { a[n++] = "--score-ref"; a[n++] = score_ref; }
    a[n++] = "--gpu"; a[n++] = o->gpu ? o->gpu : "off";
    // without -c the context is the window's span, so the default context
    // of a short-context model is never what limits the measurement
    a[n++] = "-c"; a[n++] = o->ctx ? o->ctx : ntok;
    if (o->threads) { a[n++] = "-t"; a[n++] = o->threads; }
    a[n] = NULL;
    int rc = run_self(self, a);
    if (rc != 0) fprintf(stderr, "error: runner derive: scoring %s failed (exit %d)\n", model, rc);
    return rc == 0;
}

static jv *read_json(const char *path) {
    size_t n = 0;
    char *s = plat_read_file(path, (size_t)1 << 30, &n);
    if (!s) { fprintf(stderr, "error: cannot read %s\n", path); return NULL; }
    jv *v = json_parse(s, n);
    free(s);
    if (!v) fprintf(stderr, "error: %s is not JSON\n", path);
    return v;
}

static bool opt_nonneg_int(jv *obj, const char *key, int hi, int *out) {
    jv *v = jv_get(obj, key);
    if (!v || v->type == J_NULL) { *out = 0; return true; }
    return jv_int_range(v, 0, hi, out);
}

// The window must lie inside the scored text: the last position's token is
// row k + last, so the score needs k + last + 1 tokens.
static bool window_fits(const derive_opts *o, jv *sc) {
    jv *toks = jv_get(sc, "tokens");
    int have = toks && toks->type == J_ARR ? toks->n : 0;
    int k = 0;
    if (!opt_nonneg_int(sc, "n_special", 1 << 20, &k)) {
        fprintf(stderr, "error: invalid n_special in score output\n");
        return false;
    }
    int64_t need = (int64_t)k + o->start + (int64_t)o->count * o->stride + 1;   // gold-logits.py's span
    if ((int64_t)have < need) {
        fprintf(stderr, "error: the window %d:%d:%d needs %lld tokens of the corpus and it "
                "gives %d; give a longer --corpus or a smaller --window\n",
                o->start, o->stride, o->count, (long long)need, have);
        return false;
    }
    return true;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// one top row as (id, logprob) pairs; false when it is not that shape
static bool row_pairs(jv *row, int *ids, double *lps, int *n) {
    if (!row || row->type != J_ARR || row->n > DERIVE_TOP * 4) return false;
    *n = 0;
    for (int i = 0; i < row->n; i++) {
        jv *p = row->items[i];
        if (!p || p->type != J_ARR || p->n != 2) return false;
        int id = 0;
        if (!p->items[0] || !jv_int_range(p->items[0], 0, INT_MAX, &id) || !p->items[1] ||
            p->items[1]->type != J_NUM || !fp_isfinite(p->items[1]->num))
            return false;
        ids[*n] = id;
        lps[(*n)++] = p->items[1]->num;
    }
    return true;
}

static double logsumexp(const double *x, int n) {
    double m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    double s = 0;
    for (int i = 0; i < n; i++) s += exp(x[i] - m);
    return m + log(s);
}

static int argmax(const double *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

// The parent-file comparison: ref and run are the two score documents.
static bool compare_scores(const derive_opts *o, jv *ref, jv *run, derive_measure *m) {
    const char *backend = jv_str(jv_get(jv_get(ref, "score_route"), "backend"), "unknown");
    snprintf(m->backend, sizeof m->backend, "%s", backend);
    jv *rt = jv_get(ref, "tokens"), *ft = jv_get(run, "tokens");
    bool same = rt && ft && rt->type == J_ARR && ft->type == J_ARR && rt->n == ft->n;
    for (int i = 0; same && i < rt->n; i++)
        same = jv_num(rt->items[i], -1) == jv_num(ft->items[i], -2);
    int k = 0, rk = 0;
    if (!same || !opt_nonneg_int(ref, "n_special", 1 << 20, &k) ||
        !opt_nonneg_int(run, "n_special", 1 << 20, &rk) || k != rk) {
        fprintf(stderr, "error: the parent and the file tokenize the corpus differently; a "
                "rewrite keeps the vocabulary, so this file is not comparable by position\n");
        return false;
    }
    jv *rtop = jv_get(ref, "top"), *ftop = jv_get(run, "top");
    if (!rtop || !ftop || rtop->type != J_ARR || ftop->type != J_ARR) {
        fprintf(stderr, "error: a score file has no top rows (--score-top)\n");
        return false;
    }
    double *kl = malloc(sizeof(double) * (size_t)o->count);
    if (!kl) return false;
    int agree = 0, qual = 0, qual_hit = 0;
    for (int n = 0; n < o->count; n++) {
        int e = k + o->start + n * o->stride - 1;
        int gid[DERIVE_TOP * 4], oid[DERIVE_TOP * 4], ng, no;
        double g[DERIVE_TOP * 4], ov[DERIVE_TOP * 4];
        if (e >= rtop->n || e >= ftop->n || !row_pairs(rtop->items[e], gid, g, &ng) ||
            !row_pairs(ftop->items[e], oid, ov, &no) || ng < 2) {
            fprintf(stderr, "error: score row %d is missing or malformed\n", e);
            free(kl);
            return false;
        }
        double floor_lp = -20.0;
        if (no) {
            floor_lp = ov[0];
            for (int j = 1; j < no; j++) if (ov[j] < floor_lp) floor_lp = ov[j];
            floor_lp -= 2.0;
        }
        double oa[DERIVE_TOP * 4];
        for (int i = 0; i < ng; i++) {
            oa[i] = floor_lp;
            for (int j = 0; j < no; j++) if (oid[j] == gid[i]) { oa[i] = ov[j]; break; }
        }
        double gz = logsumexp(g, ng), oz = logsumexp(oa, ng), d = 0;
        for (int i = 0; i < ng; i++) d += exp(g[i] - gz) * ((g[i] - gz) - (oa[i] - oz));
        kl[n] = d;
        bool hit = no > 0 && gid[argmax(g, ng)] == oid[argmax(ov, no)];
        agree += hit;
        double s[DERIVE_TOP * 4];
        memcpy(s, g, sizeof(double) * (size_t)ng);
        qsort(s, (size_t)ng, sizeof(double), cmp_double);
        if (s[ng - 1] - s[ng - 2] > 0.5) { qual++; qual_hit += hit; }
    }
    double sum = 0, mx = 0;
    for (int n = 0; n < o->count; n++) { sum += kl[n]; if (kl[n] > mx) mx = kl[n]; }
    qsort(kl, (size_t)o->count, sizeof(double), cmp_double);
    m->positions = o->count;
    m->mean_kld = sum / o->count;
    m->max_kld = mx;
    m->median_kld = o->count % 2 ? kl[o->count / 2]
                                 : 0.5 * (kl[o->count / 2 - 1] + kl[o->count / 2]);
    m->have_median = true;
    m->top1_pct = 100.0 * agree / o->count;
    m->qualified = qual;
    m->have_qualified = true;
    m->mq_top1_pct = qual ? 100.0 * qual_hit / qual : 0.0;
    free(kl);
    return true;
}

static const char *gold_python(void) {
    const char *p = getenv("RUNNER_GOLD_PYTHON");
#ifdef _WIN32
    return p && *p ? p : "python";
#else
    return p && *p ? p : "python3";
#endif
}

// The publisher reference's Python, checked before anything is made. A
// RUNNER_GOLD_LOGITS stand-in brings its own needs, so only the shipped
// script is held to torch and transformers.
static bool gold_ready(const char *script, bool shipped) {
    const char *py = gold_python();
    if (!plat_file_readable(script)) {
        fprintf(stderr, "error: --reference needs scripts/gold-logits.py (%s is not readable); "
                "set RUNNER_GOLD_LOGITS to its path\n", script);
        return false;
    }
    const char *probe[] = { py, "-c", shipped ? "import torch, transformers" : "pass", NULL };
    if (plat_spawn_wait(probe) != 0) {
        fprintf(stderr, "error: --reference hf:DIR runs the publisher's model in float32 and "
                "needs Python with torch and transformers (%s could not import them); "
                "install them with `pip install torch transformers accelerate`, or set "
                "RUNNER_GOLD_PYTHON to a Python that has them\n", py);
        return false;
    }
    return true;
}

// a finite number member of obj, or false
static bool num_of(jv *obj, const char *key, double *out) {
    jv *v = jv_get(obj, key);
    if (!v || v->type != J_NUM || !fp_isfinite(v->num)) return false;
    *out = v->num;
    return true;
}

// splitmix64: the bootstrap's one stream, so the same rows give the same
// draws on every run and every machine (the sums are floating point, so two
// compilers may differ in an interval's last digits, never in its draws)
static uint64_t boot_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// The 95% interval of mean KLD and of margin-qualified top-1 over n scored
// positions in order: a circular block bootstrap, because neighbouring
// positions of one text are not independent draws and resampling them one by
// one would call the interval narrower than it is. The block is the smallest
// b with b^3 >= n. Each of BOOT_RESAMPLES resamples draws block starts (value
// mod n) until it holds n positions, the last block cut short; both numbers
// come from the same draws. The interval is the 2.5th to the 97.5th
// percentile: sorted[R*25/1000] to sorted[ceil(R*975/1000) - 1].
// qual[i]: the reference's top two are more than 0.5 nats apart; hit[i]: a
// qualified position the file got right.
static bool bar_bootstrap(const double *kld, const unsigned char *qual, const unsigned char *hit,
                          int n, bar_ci *ci) {
    memset(ci, 0, sizeof *ci);
    if (n < 1) return false;
    // A test seam for the one way this can fail on rows that exist: memory.
    // The callers must then give no verdict; the point estimate is the
    // fallback for a result WITHOUT rows only (found by a second read: a
    // failed allocation left ci->have false, and "not decided" read "pass").
    if (getenv("RUNNER_TEST_DERIVE_INTERVAL_FAIL")) {
        fprintf(stderr, "test seam: RUNNER_TEST_DERIVE_INTERVAL_FAIL stands in for an allocation "
                "failure in the bar's interval\n");
        return false;
    }
    double *means = malloc(sizeof(double) * BOOT_RESAMPLES);
    double *mqs = malloc(sizeof(double) * BOOT_RESAMPLES);
    if (!means || !mqs) { free(means); free(mqs); return false; }
    int b = 1, nq = 0;
    while ((long long)b * b * b < n) b++;
    for (int i = 0; i < n; i++) nq += qual[i];
    uint64_t st = BOOT_SEED;
    for (int r = 0; r < BOOT_RESAMPLES; r++) {
        double sum = 0;
        long long q = 0, h = 0;
        for (int filled = 0; filled < n;) {
            int start = (int)(boot_next(&st) % (uint64_t)n);
            int len = b < n - filled ? b : n - filled;
            double blk = 0;
            for (int k = 0; k < len; k++) {
                int i = start + k < n ? start + k : start + k - n;
                blk += kld[i];
                q += qual[i];
                h += hit[i];
            }
            sum += blk;
            filled += len;
        }
        means[r] = sum / n;
        mqs[r] = q ? 100.0 * (double)h / (double)q : 0.0;
    }
    qsort(means, BOOT_RESAMPLES, sizeof(double), cmp_double);
    qsort(mqs, BOOT_RESAMPLES, sizeof(double), cmp_double);
    int lo = BOOT_RESAMPLES * 25 / 1000, hi = (BOOT_RESAMPLES * 975 + 999) / 1000 - 1;
    ci->have = true;
    ci->have_mq = nq > 0;
    ci->block = b;
    ci->kld_lo = means[lo]; ci->kld_hi = means[hi];
    ci->mq_lo = mqs[lo]; ci->mq_hi = mqs[hi];
    free(means); free(mqs);
    return true;
}

// Pass only when the whole interval is inside the bar, fail only when one of
// the two is wholly outside it, otherwise not decided. Without an interval (a
// reference result with no rows) the point estimate is all there is.
static int bar_verdict(double mean_kld, double mq_pct, const bar_ci *ci) {
    if (!ci || !ci->have)
        return mean_kld <= BAR_MEAN_KLD && mq_pct >= BAR_MQ_TOP1 ? BAR_PASS : BAR_FAIL;
    double q_lo = ci->have_mq ? ci->mq_lo : mq_pct, q_hi = ci->have_mq ? ci->mq_hi : mq_pct;
    if (ci->kld_hi <= BAR_MEAN_KLD && q_lo >= BAR_MQ_TOP1) return BAR_PASS;
    if (ci->kld_lo > BAR_MEAN_KLD || q_hi < BAR_MQ_TOP1) return BAR_FAIL;
    return BAR_NOT_DECIDED;
}

static const char *bar_verdict_name(int v) {
    return v == BAR_PASS ? "pass" : v == BAR_FAIL ? "fail" : "not_decided";
}

#define TOP_KL "reference-top20-floor2"
static void put_kl(sbuf *b, const char *method, bool eligible) {
    sb_fmt(b, ",\"kl_method\":\"%s\",\"kl_version\":1,\"kl_direction\":\"" REF_KL_DIRECTION
           "\",\"bar_eligible\":%s", method, eligible ? "true" : "false");
}

// Gold reports can share a row schema while measuring different distributions.
static bool kl_protocol(jv *sum, const char *method) {
    return !strcmp(jv_str(jv_get(sum, "kl_method"), ""), method) &&
           !strcmp(jv_str(jv_get(sum, "kl_direction"), ""), REF_KL_DIRECTION) &&
           jv_num(jv_get(sum, "kl_version"), 0) == 1 &&
           jv_bool(jv_get(sum, "bar_eligible"), false);
}

static bool same_pin(jv *a, jv *b, const char *key) {
    const char *value = jv_str(jv_get(a, key), "");
    return envelope_is_sha256_hex(value) && !strcmp(value, jv_str(jv_get(b, key), ""));
}

static bool reliable_tokens(jv *side) {
    return jv_num(jv_get(side, "id_spelling_mismatches"), 0) == 0 &&
           jv_num(jv_get(side, "dropped_gold_mass"), 0) == 0 &&
           jv_num(jv_get(side, "positions_with_dropped_mass"), 0) == 0;
}

static bool gold_read_result(const char *gold_out, derive_measure *m, bool hf) {
    jv *g = read_json(gold_out);
    if (!g) return false;
    jv *sum = jv_get(g, "summary"), *side = jv_get(jv_get(sum, "sides"), "a");
    if (!side) {
        fprintf(stderr, "error: %s has no summary.sides.a\n", gold_out);
        jv_free(g);
        return false;
    }
    if (hf) {
        const char *sha = jv_str(jv_get(sum, "reference_sha256"), "");
        const char *window = jv_str(jv_get(sum, "window_sha256"), "");
        if (!kl_protocol(sum, TOP_KL) || !reliable_tokens(side) || !envelope_is_sha256_hex(sha) || !envelope_is_sha256_hex(window) ||
            strncmp(jv_str(jv_get(sum, "reference_dtype"), ""), "float32", 7)) {
            fprintf(stderr, "error: ineligible publisher report. Check the float32 checkpoint, top-20 "
                    "KL protocol, digests, token alignment, coverage and qualifying margins.\n");
            jv_free(g);
            return false;
        }
        memcpy(m->reference_sha, sha, 65);
        memcpy(m->window_sha, window, 65);
    }
    if (!jv_int_range(jv_get(sum, "positions"), 1, INT_MAX, &m->positions))
        m->positions = 0;
    bool whole = num_of(side, "mean_kld_vs_gold", &m->mean_kld) &&
                 num_of(side, "max_kld_vs_gold", &m->max_kld) &&
                 num_of(side, "top1_agreement_pct", &m->top1_pct) &&
                 num_of(side, "margin_qualified_top1_pct", &m->mq_top1_pct);
    const char *cls = jv_str(jv_get(sum, "reference_class"), NULL);
    m->reference_class = cls ? strdup(cls) : NULL;
    const char *dt = jv_str(jv_get(sum, "reference_dtype"), NULL);
    m->reference_dtype = dt ? strdup(dt) : NULL;
    jv *rows = jv_get(g, "rows");
    if (rows && rows->type == J_ARR && rows->n) {
        if (m->positions != rows->n) {
            fprintf(stderr, "error: the reported positions do not cover the gold rows\n");
            jv_free(g);
            return false;
        }
        double *kl = malloc(sizeof(double) * (size_t)rows->n);
        unsigned char *ql = calloc((size_t)rows->n, 1), *ht = calloc((size_t)rows->n, 1);
        int nk = 0;
        m->qualified = 0;
        for (int i = 0; i < rows->n; i++) {
            double margin;
            jv *agree = jv_get(jv_get(rows->items[i], "a"), "agree");
            if (!num_of(rows->items[i], "gold_margin", &margin) || margin < 0 ||
                !agree || agree->type != J_BOOL) continue;
            bool q = margin > 0.5;
            if (q) m->qualified++;
            jv *sa = jv_get(rows->items[i], "a");
            double v;
            if (kl && ql && ht && num_of(sa, "kld", &v) && v >= -1e-9) {
                kl[nk] = v;
                ql[nk] = q;
                ht[nk++] = q && jv_bool(jv_get(sa, "agree"), false);
            }
        }
        m->have_qualified = true;
        // the interval, over the rows in the order they were scored (before
        // the sort for the median below). Rows exist, so an interval must:
        // without one there is no verdict, never the point estimate's
        bool rows_ok = kl && ql && ht;
        // every row must carry its KLD: rows that cannot be resampled are
        // not "a result without rows" (40 rows without one, beside a passing
        // summary, read as a pass with no interval)
        if (rows_ok && nk != rows->n) {
            fprintf(stderr, "error: %s has %d rows and %d of them carry a KLD for the file; "
                    "no verdict is given from incomplete rows\n", gold_out, rows->n, nk);
            free(kl); free(ql); free(ht);
            jv_free(g);
            return false;
        }
        if (rows_ok && !bar_bootstrap(kl, ql, ht, nk, &m->ci)) rows_ok = false;
        free(ql); free(ht);
        if (!rows_ok) {
            fprintf(stderr, "error: out of memory computing the bar's interval over %d positions; "
                    "no verdict is given without it\n", rows->n);
            free(kl);
            jv_free(g);
            return false;
        }
        if (kl && nk) {
            qsort(kl, (size_t)nk, sizeof(double), cmp_double);
            m->median_kld = nk % 2 ? kl[nk / 2] : 0.5 * (kl[nk / 2 - 1] + kl[nk / 2]);
            m->have_median = true;
        }
        free(kl);
    }
    jv_free(g);
    if (!whole || m->positions < 1) {
        fprintf(stderr, "error: %s does not carry the measurement\n", gold_out);
        return false;
    }
    return true;
}

static bool gold_measure(const derive_opts *o, const char *script, const char *file_score,
                         int n_special, const char *gold_out, derive_measure *m) {
    char s[16], t[16], c[16];
    snprintf(s, sizeof s, "%d", o->start);
    snprintf(t, sizeof t, "%d", o->stride);
    snprintf(c, sizeof c, "%d", o->count);
    const char *a[40];
    int n = 0;
    a[n++] = gold_python(); a[n++] = script; a[n++] = "--hf"; a[n++] = o->reference_hf;
    a[n++] = "--corpus"; a[n++] = o->corpus; a[n++] = "--score-a"; a[n++] = file_score;
    a[n++] = "--min-prefix"; a[n++] = s; a[n++] = "--stride"; a[n++] = t;
    a[n++] = "--max-positions"; a[n++] = c; a[n++] = "--top-n"; a[n++] = "20";
    a[n++] = "--out"; a[n++] = gold_out;
    if (o->threads) { a[n++] = "--threads"; a[n++] = o->threads; }
    // Runner prepended BOS to the text it scored; the reference must see the
    // same prefix even where the publisher's tokenizer adds none
    if (n_special > 0) a[n++] = "--force-bos";
    for (int i = 0; i < o->n_ref_args; i++) a[n++] = o->ref_args[i];
    a[n] = NULL;
    int rc = plat_spawn_wait(a);
    if (rc != 0) {
        fprintf(stderr, "error: the publisher reference run failed (exit %d)\n", rc);
        return false;
    }
    return gold_read_result(gold_out, m, true);
}

// A float32 storage type alone says nothing about the model that produced it.
// The manifest is a provenance declaration. Its digest binds all its side files.
static bool logits_eligible(const ref_logits_manifest *m, int qualified) {
    return !m->topk && qualified > 0 && m->ref_dtype && !strncmp(m->ref_dtype, "float32", 7) &&
           m->ref_repo && *m->ref_repo && m->ref_revision && *m->ref_revision &&
           envelope_is_sha256_hex(m->ref_weights_sha256) && *m->corpus_sha256;
}

// Build OUT.gold.json (xyntetik.runner.gold-logits.v4) from --score --score-ref's
// streaming float64 KL rows over the scoring window, then read it through the
// shared gold_read_result() bootstrap/verdict path (R4.48.8.3).
static bool logits_measure(const derive_opts *o, const ref_logits_manifest *rm,
                           jv *run_doc, const char *gold_out, derive_measure *m) {
    char method[40];
    ref_logits_method(rm, method);
    if (strcmp(method, jv_str(jv_get(run_doc, "ref_kl_method"), "")) ||
        strcmp(rm->manifest_sha256, jv_str(jv_get(run_doc, "ref_manifest_sha256"), "")) ||
        strcmp(rm->logits_sha256, jv_str(jv_get(run_doc, "ref_logits_sha256"), "")) ||
        strcmp(REF_KL_DIRECTION, jv_str(jv_get(run_doc, "ref_kl_direction"), "")) ||
        jv_num(jv_get(run_doc, "ref_kl_version"), 0) != 1) {
        fprintf(stderr, "error: reference or KL method changed during scoring\n");
        return false;
    }
    jv *rrows = jv_get(run_doc, "ref_rows");
    if (!rrows || rrows->type != J_ARR) {
        fprintf(stderr, "error: score output has no ref_rows (--score-ref)\n");
        return false;
    }
    int n_special = 0;
    if (!opt_nonneg_int(run_doc, "n_special", 1 << 20, &n_special)) {
        fprintf(stderr, "error: score output has invalid n_special\n");
        return false;
    }
    jv **picked = calloc((size_t)o->count, sizeof *picked);
    if (!picked) {
        fprintf(stderr, "error: out of memory selecting reference window rows\n");
        return false;
    }
    int cur = 0;
    double sum_kld = 0.0, max_kld = 0.0;
    int agree = 0, qual = 0, qual_hit = 0;
    for (int n = 0; n < o->count; n++) {
        int want = n_special + o->start + n * o->stride - 1;
        int rpos = -1;
        while (cur < rrows->n &&
               jv_int_range(jv_get(rrows->items[cur], "pos"), 0, INT_MAX, &rpos) &&
               rpos < want)
            cur++;
        if (cur >= rrows->n ||
            !jv_int_range(jv_get(rrows->items[cur], "pos"), 0, INT_MAX, &rpos) ||
            rpos != want) {
            fprintf(stderr, "error: reference score row for position %d is missing\n", want);
            free(picked);
            return false;
        }
        jv *row = rrows->items[cur++];
        double kld = 0.0, margin = 0.0;
        if (!num_of(row, "kld", &kld) || !num_of(row, "gold_margin", &margin)) {
            fprintf(stderr, "error: malformed ref_rows entry at position %d\n", want);
            free(picked);
            return false;
        }
        bool hit = jv_bool(jv_get(row, "agree"), false);
        picked[n] = row;
        sum_kld += kld;
        if (n == 0 || kld > max_kld) max_kld = kld;
        if (hit) agree++;
        if (margin > 0.5) {
            qual++;
            if (hit) qual_hit++;
        }
    }
    double mean_kld = sum_kld / (double)o->count;
    double top1_pct = 100.0 * (double)agree / (double)o->count;
    double mq_pct = qual > 0 ? 100.0 * (double)qual_hit / (double)qual : 100.0;

    sbuf b = {0};
    sb_lit(&b, "{\"schema_version\":\"xyntetik.runner.gold-logits.v4\",\"summary\":{");
    sb_fmt(&b, "\"positions\":%d", o->count);
    put_kl(&b, method, logits_eligible(rm, qual));
    sb_lit(&b, ",\"weights_sha256\":"); sb_str(&b, rm->ref_weights_sha256);
    sb_lit(&b, ",\"corpus_sha256\":"); sb_str(&b, rm->corpus_sha256);
    sb_lit(&b, ",\"reference_class\":"); sb_str(&b, rm->ref_class);
    sb_lit(&b, ",\"reference_dtype\":"); sb_str(&b, rm->ref_dtype);
    sb_lit(&b, ",\"manifest_sha256\":"); sb_str(&b, rm->manifest_sha256);
    sb_lit(&b, ",\"logits_sha256\":"); sb_str(&b, rm->logits_sha256);
    sb_lit(&b, ",\"producer_mode\":"); sb_str(&b, rm->ref_producer_mode);
    sb_lit(&b, ",\"sides\":{\"a\":{\"mean_kld_vs_gold\":"); sb_numj(&b, mean_kld);
    sb_lit(&b, ",\"max_kld_vs_gold\":"); sb_numj(&b, max_kld);
    sb_lit(&b, ",\"top1_agreement_pct\":"); sb_numj(&b, top1_pct);
    sb_lit(&b, ",\"margin_qualified_top1_pct\":"); sb_numj(&b, mq_pct);
    sb_lit(&b, "}}},\"rows\":[");
    for (int n = 0; n < o->count; n++) {
        jv *row = picked[n];
        int pos = 0, gtop = 0, ctop = 0;
        if (!jv_int_range(jv_get(row, "pos"), 0, INT_MAX, &pos) ||
            !jv_int_range(jv_get(row, "gold_top1"), 0, INT_MAX, &gtop) ||
            !jv_int_range(jv_get(row, "cand_top1"), 0, INT_MAX, &ctop)) {
            fprintf(stderr, "error: malformed ref_rows integers\n");
            free(picked);
            free(b.s);
            return false;
        }
        double kld = 0.0, margin = 0.0, max_abs = 0.0;
        num_of(row, "kld", &kld);
        num_of(row, "gold_margin", &margin);
        num_of(row, "max_abs", &max_abs);
        bool hit = jv_bool(jv_get(row, "agree"), false);
        sb_fmt(&b, "%s{\"pos\":%d,\"gold_margin\":", n ? "," : "", pos);
        sb_numj(&b, margin);
        sb_fmt(&b, ",\"gold_top1\":%d,\"a\":{\"kld\":", gtop);
        sb_numj(&b, kld);
        sb_fmt(&b, ",\"cand_top1\":%d,\"agree\":%s,\"max_abs\":", ctop, hit ? "true" : "false");
        sb_numj(&b, max_abs);
        sb_lit(&b, "}}");
    }
    sb_lit(&b, "]}\n");
    free(picked);
    bool wrote = false;
    if (!b.failed) {
        FILE *f = plat_fopen(gold_out, "wb");
        wrote = f && fwrite(b.s, 1, b.n, f) == b.n;
        if (f && fclose(f) != 0) wrote = false;
        if (!wrote) fprintf(stderr, "error: cannot write %s\n", gold_out);
    } else {
        fprintf(stderr, "error: out of memory writing %s\n", gold_out);
    }
    free(b.s);
    if (!wrote) return false;
    return gold_read_result(gold_out, m, false);
}

static long long file_bytes(const char *path) {
    plat_stat_t st;
    return plat_stat(path, &st) == 0 ? (long long)st.st_size : -1;
}

// A parent may be a split set: its size is every part's. Each part after the first repeats the metadata,
// so a plan made from this size overstates the single file it writes by that much, and the file comes in
// under the target.
static long long parent_bytes(const char *path) {
    uint32_t n = 1;
    char part[4096];
    if (!gguf_split_part_path(path, 0, part, sizeof part, &n)) return file_bytes(path);
    long long total = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!gguf_split_part_path(path, i, part, sizeof part, NULL)) return -1;
        long long b = file_bytes(part);
        if (b < 0) return -1;
        total += b;
    }
    return total;
}

// a YAML scalar: plain when it is a simple token, else double-quoted
static void yaml_scalar(sbuf *b, const char *s) {
    bool plain = *s != '\0';
    for (const char *c = s; *c && plain; c++)
        plain = (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') ||
                (*c >= '0' && *c <= '9') || *c == '-' || *c == '.' || *c == '_' || *c == '/';
    if (plain) { sb_lit(b, s); return; }
    sb_str(b, s);
}

static bool write_text(const char *path, const sbuf *b) {
    if (b->failed) { fprintf(stderr, "error: out of memory writing %s\n", path); return false; }
    FILE *f = plat_fopen(path, "wb");
    bool ok = f && fwrite(b->s, 1, b->n, f) == b->n;
    if (f && fclose(f) != 0) ok = false;
    if (!ok) fprintf(stderr, "error: cannot write %s\n", path);
    return ok;
}

typedef struct {
    char license[256], name[256], repo[512];
    int file_type;
    bool license_given;   // from --license: the parent declares none
} parent_meta;

// general.license (required), general.name, the first base model's repo id
// when it is a Hugging Face URL, general.file_type
static bool read_parent(const char *path, const char *given, parent_meta *p) {
    memset(p, 0, sizeof *p);
    gguf_file g;
    if (!gguf_open_header(&g, path)) {
        fprintf(stderr, "error: cannot read the parent %s\n", path);
        return false;
    }
    const char *lic = gguf_get_str(&g, "general.license", NULL);
    const char *name = gguf_get_str(&g, "general.name", NULL);
    const char *url = gguf_get_str(&g, "general.base_model.0.repo_url", NULL);
    p->file_type = (int)gguf_get_u32(&g, "general.file_type", 0xFFFFFFFFu);
    if (lic) snprintf(p->license, sizeof p->license, "%s", lic);
    if (name) snprintf(p->name, sizeof p->name, "%s", name);
    const char *hf = "https://huggingface.co/";
    if (url && !strncmp(url, hf, strlen(hf)))
        snprintf(p->repo, sizeof p->repo, "%s", url + strlen(hf));
    gguf_close(&g);
    // a declared licence is the file's; --license only fills an absent one,
    // so derive never relicenses
    if (*p->license && given && strcmp(given, p->license)) {
        fprintf(stderr, "error: the parent declares general.license %s and --license says %s; "
                "a derived file keeps its parent's license\n", p->license, given);
        return false;
    }
    if (!*p->license && given && *given) {
        snprintf(p->license, sizeof p->license, "%s", given);
        p->license_given = true;
    }
    if (!*p->license) {
        fprintf(stderr, "error: the parent declares no general.license; the card copies the "
                "parent's license, so derive will not make a file it cannot license (give the "
                "source's terms with --license ID)\n");
        return false;
    }
    return true;
}

// One costed candidate group: a block's matching tensors, or one tensor, with
// its bytes and round-trip error at every rung of the ladder (R4.34.1).
#define DERIVE_MAX_RUNGS 8
typedef struct {
    char *name;
    char **tensors;
    int n, cap;
    long long bytes[DERIVE_MAX_RUNGS];
    double err[DERIVE_MAX_RUNGS];
    int at;                   // the rung it sits on (0: the top)
    int max_rung;             // lowest rung allowed (nr - 1, or spine_max_rung under --protect-spine)
    bool is_spine;            // non-routed spine group counted in protected_spine_bytes at final rung
    bool weighted, unweighted;
    double cost;              // two rungs: added error per byte saved
    long long saved;          // two rungs: bytes at the top minus at the bottom
} dgroup;

// What sized_plan owns until it returns (R6.68.5): the groups with their names
// and tensor names (a demoted group's name moves to the result and is NULL here),
// and the held tensor names until they move to the result.
static void groups_free(dgroup *gs, int ng) {
    for (int k = 0; gs && k < ng; k++) {
        free(gs[k].name);
        for (int t = 0; t < gs[k].n; t++) free(gs[k].tensors[t]);
        free(gs[k].tensors);
    }
    free(gs);
}

static void names_free(char **v, int n) {
    for (int k = 0; v && k < n; k++) free(v[k]);
    free(v);
}

static int cmp_group(const void *a, const void *b) {
    const dgroup *x = a, *y = b;
    if (x->cost != y->cost) return x->cost < y->cost ? -1 : 1;
    return strcmp(x->name, y->name);
}

static int cmp_str(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

// a report row's {bytes, error} for one type, or false
static bool type_cost(jv *row, const char *type, double *bytes, double *err) {
    jv *t = jv_get(jv_get(row, "types"), type);
    return t && t->type == J_OBJ && num_of(t, "bytes", bytes) && num_of(t, "error", err);
}

// The group's next step down its lower convex hull from the rung it is on:
// the lower rung with the least added error per byte saved, the nearer on a
// tie (scripts/type-plan-by-sensitivity.py next_step). False when no lower
// rung saves bytes.
static bool next_step(const dgroup *g, int n_rungs, double *cost, int *to) {
    bool found = false;
    for (int j = g->at + 1; j < n_rungs; j++) {
        long long saved = g->bytes[g->at] - g->bytes[j];
        if (saved <= 0) continue;
        double c = (g->err[j] - g->err[g->at]) / (double)saved;
        if (!found || c < *cost) { *cost = c; *to = j; found = true; }
    }
    return found;
}

// A plan's rules match by substring and the first that matches wins, so a
// rule naming one demoted tensor also takes every tensor whose name holds
// that name: output.weight takes each attn_output.weight, token_embd.weight
// takes gemma-4's per_layer_token_embd.weight. Such a tensor gets a rule of
// its own, ahead of every other: its rung when it is demoted too, the top
// rung when the ranking left it there. Longest name first, so none of these
// takes another (a name cannot hold a longer one), and a tensor that holds
// one of them holds the demoted name too and is itself in the list
// (R6.68.99; scripts/type-plan-by-sensitivity.py guard_rules is the same).
typedef struct { char *name; const char *type; } plan_guard;

static int cmp_guard(const void *a, const void *b) {
    const plan_guard *x = a, *y = b;
    size_t lx = strlen(x->name), ly = strlen(y->name);
    if (lx != ly) return lx > ly ? -1 : 1;
    return strcmp(x->name, y->name);
}

// The guard rules for the report's tensors, written into b; false on a
// failed read or allocation. dem/dem_type are the demoted tensors and rungs.
static bool plan_guards(const char *report, char **dem, const char **dem_type, int n_dem,
                        const char *match, const char *top, sbuf *b, bool *first) {
    size_t len = 0;
    char *text = plat_read_file(report, 0, &len);
    if (!text) return false;
    plan_guard *gd = NULL;
    int ng = 0, cap = 0;
    bool ok = true;
    for (char *line = text, *next; ok && line && *line; line = next) {
        next = strchr(line, '\n');
        if (next) *next++ = '\0';
        if (!*line) continue;
        jv *row = json_parse(line, strlen(line));
        const char *tn = jv_str(jv_get(row, "tensor"), NULL);
        const char *type = NULL;
        bool held = false;
        for (int k = 0; tn && k < n_dem; k++) {
            if (!strcmp(dem[k], tn)) type = dem_type[k];
            else if (strstr(tn, dem[k])) held = true;
        }
        if (held) {
            if (ng == cap) {
                int ncap = cap ? cap * 2 : 16;
                plan_guard *grown = realloc(gd, sizeof *gd * (size_t)ncap);
                if (!grown) ok = false;
                else { gd = grown; cap = ncap; }
            }
            const char *keep_or_top = (match && *match && !strstr(tn, match)) ? "keep" : top;
            if (ok && (gd[ng].name = strdup(tn))) gd[ng++].type = type ? type : keep_or_top;
            else ok = false;
        }
        jv_free(row);
    }
    free(text);
    if (ok && ng) qsort(gd, (size_t)ng, sizeof *gd, cmp_guard);
    for (int k = 0; k < ng; k++) {
        if (ok) {
            sb_lit(b, *first ? "{\"match\":" : ",{\"match\":");
            sb_str(b, gd[k].name);
            sb_lit(b, ",\"type\":");
            sb_str(b, gd[k].type);
            sb_lit(b, "}");
            *first = false;
        }
        free(gd[k].name);
    }
    free(gd);
    return ok;
}

// --target-size: run --quant-error over the parent, rank the candidate
// groups as scripts/type-plan-by-sensitivity.py does (added error per saved
// byte, cheapest first, ties by name), demote until the predicted file fits,
// and write the plan. The prediction is the parent's bytes with every
// candidate at the ladder's top rung, from the report's own byte counts
// against the parent's stored tensor sizes. Two rungs (--high, --low) demote
// a group straight down, as before; more (--ladder, --mid) take the cheapest
// next step down any group's lower convex hull, one rung at a time.
static bool sized_plan(const char *self, const derive_opts *o, long long pbytes,
                       sized_result *res) {
    const int nr = o->n_rungs;
    const char *top = o->rungs[0], *bottom = o->rungs[nr - 1];
    const bool top_keep = !strcmp(top, "keep");
    res->report = suffixed(o->out, ".quant-error.jsonl");
    res->plan = suffixed(o->out, ".type-plan.json");
    if (!res->report || !res->plan) {
        fprintf(stderr, "error: runner derive: out of memory\n");
        return false;
    }
    {
        int ttop = quantize_type_from_name(top), tbot = quantize_type_from_name(bottom);
        int spine_max_rung = nr - 1;
        if (o->protect_spine) {
            if (!quantize_type_is_spine_safe(ttop)) {
                fprintf(stderr, "error: --protect-spine requires a top rung of at least q6_k "
                        "(q6_k, q8_0, bf16, f16, f32, or keep; got %s)\n", top);
                return false;
            }
            spine_max_rung = 0;
            for (int r = 1; r < nr; r++) {
                if (quantize_type_is_spine_safe(quantize_type_from_name(o->rungs[r])))
                    spine_max_rung = r;
                else
                    break;
            }
        }
        int tspine = quantize_type_from_name(o->rungs[spine_max_rung]);
        // what the lowest rung can reach is known from the header: refuse an unreachable target
        // before costing anything (the costing took 80 minutes to say so on a 27B parent)
        long long now = 0, fl = 0, at_top = 0;
        if (o->recipe[2] && !quantize_set_imatrix(o->recipe[2])) return false;
        bool known = (ttop >= 0 || ttop == T_KEEP) && tbot >= 0 && pbytes > 0 &&
                     quantize_floor_bytes_ex(o->parent, ttop, tbot, o->protect_spine ? tspine : tbot,
                                             o->match, &now, &fl) &&
                     quantize_floor_bytes_ex(o->parent, ttop, ttop, ttop, o->match, &now, &at_top);
        quantize_set_imatrix(NULL);
        if (known && pbytes - now + fl > o->target_size) {
            // as the later refusal leaves it: what would have had to be saved from the top rung
            res->save_bytes = pbytes - now + at_top - o->target_size;
            fprintf(stderr, "error: --target-size %lld is out of reach%s: with every eligible candidate at "
                    "its floor (%s) the file is about %lld bytes. Add a lower rung than %s, or raise the "
                    "target to at least that\n",
                    o->target_size, o->protect_spine ? " under --protect-spine" : "",
                    bottom, pbytes - now + fl, bottom);
            return false;
        }
    }
    char types[256];
    size_t tl = 0;
    types[0] = 0;
    for (int k = top_keep ? 1 : 0; k < nr; k++)
        tl += (size_t)snprintf(types + tl, sizeof types - tl, "%s%s", tl ? "," : "", o->rungs[k]);
    const char *a[16];
    int n = 0;
    a[n++] = "-m"; a[n++] = o->parent; a[n++] = "--quant-error"; a[n++] = res->report;
    a[n++] = "--quant"; a[n++] = types;
    if (o->recipe[2]) { a[n++] = "--imatrix"; a[n++] = o->recipe[2]; }
    if (o->threads) { a[n++] = "-t"; a[n++] = o->threads; }
    a[n] = NULL;
    int rc = run_self(self, a);
    if (rc != 0) {
        fprintf(stderr, "error: runner derive: --quant-error failed (exit %d)\n", rc);
        return false;
    }
    size_t len = 0;
    char *text = plat_read_file(res->report, 0, &len);
    gguf_file g;
    // the whole set, as the costing step read it: a header-only open stops at the named part
    if (!text || !gguf_open(&g, o->parent)) {
        fprintf(stderr, "error: cannot read %s or the parent\n", res->report);
        free(text);
        return false;
    }
    const char *match = o->match ? o->match : "";
    int spine_max_rung = nr - 1;
    if (o->protect_spine) {
        spine_max_rung = 0;
        for (int r = 1; r < nr; r++) {
            if (quantize_type_is_spine_safe(quantize_type_from_name(o->rungs[r])))
                spine_max_rung = r;
            else
                break;
        }
        // Check all non-routed spine tensors in the parent header (even outside --match)
        // so a sub-Q6_K parent spine is never silently kept or re-quantized up as "protected".
        for (uint64_t ti = 0; ti < g.n_tensors; ti++) {
            const gguf_tensor *pt = &g.tensors[ti];
            if (pt->n_dims < 2 || quantize_is_routed_expert_name(pt->name)) continue;
            if (!quantize_type_is_spine_safe(pt->type)) {
                fprintf(stderr, "error: --protect-spine refuses %s: parent already stores it as lossy %s (< q6_k)\n",
                        pt->name, ggml_type_name(pt->type));
                gguf_close(&g);
                free(text);
                return false;
            }
        }
    }
    dgroup *gs = NULL;
    int ng = 0, gcap = 0;
    char **held = NULL;    // candidates the imatrix has no entry for (R4.34.2)
    int nh = 0, hcap = 0;
    int n_prot = 0;
    long long prot_bytes = 0;
    long long delta = 0;   // all candidates at the top rung, against the parent
    long long held_bytes = 0;
    bool ok = true, oom = false;
    for (char *line = text, *next; ok && line && *line; line = next) {
        next = strchr(line, '\n');
        if (next) *next++ = '\0';
        if (!*line) continue;
        jv *row = json_parse(line, strlen(line));
        const char *tn = jv_str(jv_get(row, "tensor"), NULL);
        if (!row || !tn) { fprintf(stderr, "error: %s: a malformed line\n", res->report); ok = false; }
        else if (strstr(tn, match)) {
            double rb[DERIVE_MAX_RUNGS], re[DERIVE_MAX_RUNGS];
            gguf_tensor *t = gguf_find_tensor(&g, tn);
            int miss = -1;
            for (int k = 0; k < nr && miss < 0; k++) {
                if (top_keep && k == 0) {
                    rb[0] = t ? (double)t->nbytes : 0.0;
                    re[0] = 0.0;
                } else if (!type_cost(row, o->rungs[k], &rb[k], &re[k])) {
                    miss = k;
                } else if (top_keep && t && rb[k] >= (double)t->nbytes) {
                    // decide_type leaves a tensor at its source type rather than growing it
                    rb[k] = (double)t->nbytes;
                    re[k] = 0.0;
                }
            }
            if (miss >= 0) {
                fprintf(stderr, "error: %s has no %s entry (the type does not fit its rows, or the "
                        "report did not cost it)\n", tn, o->rungs[miss]);
                ok = false;
            } else if (!t) {
                fprintf(stderr, "error: the report names %s and the parent has no such tensor\n", tn);
                ok = false;
            } else {
                const bool is_routed = quantize_is_routed_expert_name(tn);
                if (o->protect_spine && !is_routed && !top_keep &&
                    t->type != T_F32 && t->type != T_F16 && t->type != T_BF16 &&
                    rb[0] > (double)t->nbytes) {
                    fprintf(stderr, "error: --protect-spine refuses %s: top rung %s (%lld B) would inflate "
                            "already-quantized %s (%llu B) without recovering precision; use --high keep or <= %s\n",
                            tn, top, (long long)rb[0], ggml_type_name(t->type),
                            (unsigned long long)t->nbytes, ggml_type_name(t->type));
                    ok = false;
                    jv_free(row);
                    break;
                }
                delta += (long long)rb[0] - (long long)t->nbytes;
                if (o->recipe[2] && !jv_bool(jv_get(row, "weighted"), false)) {
                    // no calibration data for this tensor (llama.cpp's imatrix
                    // leaves out output and token_embd by default): its error
                    // does not compare with the weighted ones, so it stays at
                    // the top rung, out of the ranking, and is named (R4.34.2)
                    // each growth and copy is checked: an unchecked realloc
                    // assigned over its own pointer dereferenced NULL and lost
                    // the old block (R6.68.5)
                    if (nh == hcap) {
                        int ncap = hcap ? hcap * 2 : 8;
                        char **grown = realloc(held, sizeof *held * (size_t)ncap);
                        if (!grown) { ok = false; oom = true; jv_free(row); break; }
                        held = grown;
                        hcap = ncap;
                    }
                    if (!(held[nh] = strdup(tn))) { ok = false; oom = true; jv_free(row); break; }
                    nh++;
                    held_bytes += (long long)rb[0];
                    jv_free(row);
                    continue;
                }
                if (o->protect_spine && !is_routed) {
                    n_prot++;
                    if (spine_max_rung == 0) {
                        prot_bytes += (long long)rb[0];
                        jv_free(row);
                        continue;
                    }
                }
                // the group: "blk.N" for a ^blk\.(\d+)\. name (the digits as
                // spelled), else the tensor itself; under --protect-spine a
                // mixed block splits its routed experts from its spine so each
                // obeys its own precision floor.
                char key[160];
                size_t dig = 4;
                while (!strncmp(tn, "blk.", 4) && tn[dig] >= '0' && tn[dig] <= '9') dig++;
                if (!o->group_tensor && dig > 4 && tn[dig] == '.') {
                    if (o->protect_spine)
                        snprintf(key, sizeof key, "%.*s.%s", (int)dig, tn, is_routed ? "exps" : "spine");
                    else
                        snprintf(key, sizeof key, "%.*s", (int)dig, tn);
                } else {
                    snprintf(key, sizeof key, "%s", tn);
                }
                int gi = -1;
                for (int k = 0; k < ng; k++) if (!strcmp(gs[k].name, key)) gi = k;
                if (gi < 0) {
                    if (ng == gcap) {
                        int ncap = gcap ? gcap * 2 : 64;
                        dgroup *grown = realloc(gs, sizeof *gs * (size_t)ncap);
                        if (!grown) { ok = false; oom = true; jv_free(row); break; }
                        gs = grown;
                        gcap = ncap;
                    }
                    memset(&gs[ng], 0, sizeof gs[ng]);
                    if (!(gs[ng].name = strdup(key))) { ok = false; oom = true; jv_free(row); break; }
                    gs[ng].max_rung = (o->protect_spine && !is_routed) ? spine_max_rung : (nr - 1);
                    gs[ng].is_spine = (o->protect_spine && !is_routed);
                    gi = ng++;
                }
                dgroup *d = &gs[gi];
                if (d->n == d->cap) {
                    int ncap = d->cap ? d->cap * 2 : 8;
                    char **grown = realloc(d->tensors, sizeof *d->tensors * (size_t)ncap);
                    if (!grown) { ok = false; oom = true; jv_free(row); break; }
                    d->tensors = grown;
                    d->cap = ncap;
                }
                if (!(d->tensors[d->n] = strdup(tn))) { ok = false; oom = true; jv_free(row); break; }
                d->n++;
                for (int k = 0; k < nr; k++) {
                    d->bytes[k] += (long long)rb[k];
                    d->err[k] += re[k];
                }
                if (jv_bool(jv_get(row, "weighted"), false)) d->weighted = true;
                else d->unweighted = true;
            }
        }
        jv_free(row);
    }
    gguf_close(&g);
    free(text);
    res->n_protected_spine = n_prot;
    res->protected_spine_bytes = prot_bytes;
    if (!ok || (!ng && !(o->protect_spine && n_prot > 0 && pbytes + delta <= o->target_size))) {
        if (oom)
            fprintf(stderr, "error: runner derive: out of memory reading %s\n", res->report);
        else if (ok && o->protect_spine && n_prot > 0 && !ng)
            fprintf(stderr, "error: --target-size %lld is out of reach under --protect-spine: "
                    "no routed expert candidates match '%s' and the protected spine at %s leaves %lld bytes\n",
                    o->target_size, match, top, pbytes + delta);
        else if (ok && nh)
            fprintf(stderr, "error: the imatrix has no entry for any of the %d candidate tensors; give one "
                    "that covers them or narrow --match\n", nh);
        else if (ok)
            fprintf(stderr, "error: no tensor in the --quant-error report matches '%s'\n", match);
        groups_free(gs, ng);
        names_free(held, nh);
        return false;
    }
    if (nh) qsort(held, (size_t)nh, sizeof *held, cmp_str);
    res->held = held;
    res->n_held = nh;
    res->held_bytes = held_bytes;
    bool w = false, u = false;
    for (int k = 0; k < ng; k++) { w |= gs[k].weighted; u |= gs[k].unweighted; }
    if (w && u) {
        fprintf(stderr, "error: some candidates' errors are imatrix-weighted and some are not, "
                "and the two do not compare; give an imatrix that covers them or narrow --match\n");
        groups_free(gs, ng);   // held is the result's now
        return false;
    }
    long long at_high = pbytes + delta;
    res->save_bytes = at_high > o->target_size ? at_high - o->target_size : 0;
    long long saved = 0;
    int *order = calloc((size_t)(ng ? ng : 1), sizeof *order), nd = 0;
    if (!order) {
        fprintf(stderr, "error: runner derive: out of memory ranking %d groups\n", ng);
        groups_free(gs, ng);
        return false;
    }
    char skipped[4096];
    size_t sl = 0;
    int n_skipped = 0;
    skipped[0] = 0;
    if (nr == 2) {
        // two rungs: straight down, cheapest group first (the rung-less ranking)
        for (int k = 0; k < ng; k++) {
            int mr = gs[k].max_rung;
            gs[k].saved = gs[k].bytes[0] - gs[k].bytes[mr];
            if (gs[k].saved <= 0) {
                fprintf(stderr, "error: demoting %s to %s saves no bytes\n", gs[k].name, o->rungs[mr]);
                free(order);
                groups_free(gs, ng);
                return false;
            }
            gs[k].cost = (gs[k].err[mr] - gs[k].err[0]) / (double)gs[k].saved;
        }
        qsort(gs, (size_t)ng, sizeof *gs, cmp_group);
        while (nd < ng && saved < res->save_bytes) {
            gs[nd].at = gs[nd].max_rung;
            saved += gs[nd].saved;
            order[nd] = nd;
            nd++;
        }
    } else {
        for (int k = 0; k < ng; k++) {
            double c;
            int to;
            if (!next_step(&gs[k], gs[k].max_rung + 1, &c, &to)) {
                fprintf(stderr, "error: demoting %s to %s saves no bytes\n",
                        gs[k].name, o->rungs[gs[k].max_rung]);
                free(order);
                groups_free(gs, ng);
                return false;
            }
        }
        // the cheapest next hull step over every group, ties by name, until it fits
        while (saved < res->save_bytes) {
            int best = -1, best_to = 0;
            double best_c = 0;
            for (int k = 0; k < ng; k++) {
                double c;
                int to;
                if (!next_step(&gs[k], gs[k].max_rung + 1, &c, &to)) continue;
                if (best < 0 || c < best_c || (c == best_c && strcmp(gs[k].name, gs[best].name) < 0)) {
                    best = k; best_c = c; best_to = to;
                }
            }
            if (best < 0) break;
            dgroup *d = &gs[best];
            if (d->at == 0) order[nd++] = best;
            if (best_to > d->at + 1) {
                n_skipped++;
                if (sl < sizeof skipped - 1)
                    sl += (size_t)snprintf(skipped + sl, sizeof skipped - sl, "%s%s %s->%s", sl ? "; " : "",
                                           d->name, o->rungs[d->at], o->rungs[best_to]);
            }
            saved += d->bytes[d->at] - d->bytes[best_to];
            d->at = best_to;
        }
    }
    if (saved < res->save_bytes) {
        fprintf(stderr, "error: --target-size %lld is out of reach: every candidate at %s still "
                "leaves about %lld bytes\n", o->target_size, bottom, at_high - saved);
        free(order);
        groups_free(gs, ng);
        return false;
    }
    for (int k = 0; k < ng; k++)
        if (gs[k].is_spine) res->protected_spine_bytes += gs[k].bytes[gs[k].at];
    sbuf b = {0};
    sb_lit(&b, "{\"default\":");
    sb_str(&b, *match ? "keep" : top);
    sb_lit(&b, ",\"rules\":[");
    res->demoted = calloc((size_t)(nd ? nd : 1), sizeof *res->demoted);
    res->demoted_to = calloc((size_t)(nd ? nd : 1), sizeof *res->demoted_to);
    if (!res->demoted || !res->demoted_to) {
        fprintf(stderr, "error: runner derive: out of memory writing the plan\n");
        free(res->demoted); free(res->demoted_to);
        res->demoted = NULL; res->demoted_to = NULL;
        free(b.s);
        free(order);
        groups_free(gs, ng);
        return false;
    }
    bool first = true;
    {
        // the tensors a demoted tensor's rule would take by their names
        int n_dem = 0;
        for (int k = 0; k < nd; k++) n_dem += gs[order[k]].n;
        char **dem = calloc((size_t)(n_dem ? n_dem : 1), sizeof *dem);
        const char **dem_type = calloc((size_t)(n_dem ? n_dem : 1), sizeof *dem_type);
        bool guarded = dem && dem_type;
        for (int k = 0, i = 0; guarded && k < nd; k++)
            for (int t = 0; t < gs[order[k]].n; t++, i++) {
                dem[i] = gs[order[k]].tensors[t];
                dem_type[i] = o->rungs[gs[order[k]].at];
            }
        guarded = guarded && plan_guards(res->report, dem, dem_type, n_dem, match, top, &b, &first);
        free(dem);
        free(dem_type);
        if (!guarded) {
            fprintf(stderr, "error: runner derive: cannot read %s again to write the plan\n",
                    res->report);
            free(res->demoted); free(res->demoted_to);
            res->demoted = NULL; res->demoted_to = NULL;
            free(b.s);
            free(order);
            groups_free(gs, ng);
            return false;
        }
    }
    for (int k = 0; k < nd; k++) {
        dgroup *d = &gs[order[k]];
        res->demoted[res->n_demoted] = d->name;
        d->name = NULL;   // the result owns it now
        res->demoted_to[res->n_demoted++] = o->rungs[d->at];
        qsort(d->tensors, (size_t)d->n, sizeof *d->tensors, cmp_str);
        for (int t = 0; t < d->n; t++) {
            sb_lit(&b, first ? "{\"match\":" : ",{\"match\":");
            sb_str(&b, d->tensors[t]);
            sb_lit(&b, ",\"type\":");
            sb_str(&b, o->rungs[d->at]);
            sb_lit(&b, "}");
            first = false;
        }
    }
    if (*match) {
        sb_lit(&b, first ? "{\"match\":" : ",{\"match\":");
        sb_str(&b, match);
        sb_lit(&b, ",\"type\":");
        sb_str(&b, top);
        sb_lit(&b, "}");
    }
    sb_lit(&b, "]}\n");
    bool wrote = write_text(res->plan, &b);
    free(b.s);
    free(order);
    res->n_skipped = n_skipped;
    res->skipped = n_skipped ? strdup(skipped) : NULL;
    if (n_skipped && !res->skipped) {
        // the record would say no rung was skipped
        fprintf(stderr, "error: runner derive: out of memory writing the plan\n");
        groups_free(gs, ng);
        return false;
    }
    if (nr == 2) {
        fprintf(stderr, "derive: demoted %d of %d groups to %s, saving %lld bytes\n",
                nd, ng, bottom, saved);
    } else {
        fprintf(stderr, "derive: ladder %s: demoted %d of %d groups (", types, nd, ng);
        for (int r = 1; r < nr; r++) {
            int c = 0;
            for (int k = 0; k < res->n_demoted; k++) c += !strcmp(res->demoted_to[k], o->rungs[r]);
            fprintf(stderr, "%s%s %d", r > 1 ? ", " : "", o->rungs[r], c);
        }
        fprintf(stderr, "), saving %lld bytes; %d rung(s) skipped as dominated%s%s\n", saved,
                n_skipped, n_skipped ? ": " : "", n_skipped ? skipped : "");
    }
    if (nh) {
        fprintf(stderr, "derive: no calibration data for %d tensor(s), held at %s and not ranked:", nh, top);
        for (int k = 0; k < nh; k++) fprintf(stderr, "%s %s", k ? "," : "", held[k]);
        fprintf(stderr, "\n");
    }
    groups_free(gs, ng);
    return wrote;
}

// A string member as a base name ("" when absent): the card names files, never
// host paths.
// The record is published beside the file, so it names every file by base
// name, with KEY_sha256 beside it, never by where it sat on this machine.
static void put_file(sbuf *r, const char *key, const char *path, bool comma) {
    sb_fmt(r, "%s\"%s\":", comma ? "," : "", key);
    if (!path) { sb_lit(r, "null"); return; }
    sb_str(r, plat_path_base(path));
    char sha[65];
    sb_fmt(r, ",\"%s_sha256\":", key);
    if (envelope_file_sha256(path, sha)) sb_fmt(r, "\"%s\"", sha); else sb_lit(r, "null");
}

// A directory's own name (the publisher's checkout), trailing separators aside.
static void put_dir_name(sbuf *r, const char *path) {
    char buf[1024];
    snprintf(buf, sizeof buf, "%s", path);
    size_t n = strlen(buf);
    while (n > 1 && (buf[n - 1] == '/' || buf[n - 1] == '\\')) buf[--n] = 0;
    sb_str(r, plat_path_base(buf));
}

static const char *rec_base(jv *obj, const char *key) {
    const char *v = jv_str(jv_get(obj, key), NULL);
    return v ? plat_path_base(v) : "";
}

static double rec_num(jv *obj, const char *key, double dflt) {
    double v;
    return num_of(obj, key, &v) ? v : dflt;
}

// Paired tests, ported from scripts/gold-logits.py so a card's numbers are
// the ones the script prints: McNemar's exact two-sided test on discordant
// pairs, and the normal-approximation Wilcoxon signed-rank on per-position
// differences (ties averaged, zeros dropped; fewer than 5 is no test).
static double mcnemar_exact(int b, int c) {
    int n = b + c, m = b < c ? b : c;
    if (n == 0) return 1.0;
    double tail = 0;
    for (int k = 0; k <= m; k++)
        tail += exp(lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0) - n * log(2.0));
    return tail * 2.0 < 1.0 ? tail * 2.0 : 1.0;
}

static const double *g_absd;
static int cmp_absd(const void *a, const void *b) {
    double x = fabs(g_absd[*(const int *)a]), y = fabs(g_absd[*(const int *)b]);
    return (x > y) - (x < y);
}

static bool wilcoxon_signed_rank(const double *diffs, int n_all, double *z_out, double *p_out) {
    double *d = malloc(sizeof(double) * (size_t)(n_all ? n_all : 1));
    int *ord = malloc(sizeof(int) * (size_t)(n_all ? n_all : 1));
    double *rk = malloc(sizeof(double) * (size_t)(n_all ? n_all : 1));
    int n = 0;
    bool ok = false;
    if (d && ord && rk) {
        for (int i = 0; i < n_all; i++) if (diffs[i] != 0.0) d[n++] = diffs[i];
        if (n >= 5) {
            for (int i = 0; i < n; i++) ord[i] = i;
            g_absd = d;
            qsort(ord, (size_t)n, sizeof(int), cmp_absd);
            double ties = 0;   // sum of t^3 - t over the groups of equal |difference|
            for (int i = 0; i < n;) {
                int j = i;
                while (j + 1 < n && fabs(d[ord[j + 1]]) == fabs(d[ord[i]])) j++;
                double r = (i + j) / 2.0 + 1.0, t = j - i + 1;
                for (int k = i; k <= j; k++) rk[ord[k]] = r;
                ties += t * t * t - t;
                i = j + 1;
            }
            double w = 0;
            for (int i = 0; i < n; i++) if (d[i] > 0) w += rk[i];
            // tied ranks shrink the statistic's variance; without the term a
            // set of equal differences reads less significant than it is
            double mu = n * (n + 1) / 4.0;
            double var = (double)n * (n + 1) * (2.0 * n + 1) / 24.0 - ties / 48.0;
            double sd = var > 0 ? sqrt(var) : 0;
            if (sd > 0) {
                *z_out = (w - mu) / sd;
                *p_out = erfc(fabs(*z_out) / sqrt(2.0));
                ok = true;
            }
        }
    }
    free(d); free(ord); free(rk);
    return ok;
}

// One --compare: LABEL=GOLD.json[:SIDE][:BYTES] against this file's own gold
// run, over the positions both share. Appends one JSON object to `out`.
// diffs are this file's KLD minus the other's, so z > 0 means the other file
// is closer; McNemar counts margin-qualified positions (the reference's top
// two more than 0.5 nats apart) one got right and the other wrong.
static bool compare_json(const char *ours_gold, const char *spec, sbuf *out) {
    const char *eq = strchr(spec, '=');
    if (!eq || eq == spec) {
        fprintf(stderr, "error: --compare is LABEL=GOLD.json[:SIDE][:BYTES] (got %s)\n", spec);
        return false;
    }
    char label[512], path[1024], side[4] = "a";
    long long bytes = -1;
    snprintf(label, sizeof label, "%.*s", (int)(eq - spec), spec);
    snprintf(path, sizeof path, "%s", eq + 1);
    for (int pass = 0; pass < 2; pass++) {   // trailing :BYTES, then :SIDE
        char *colon = strrchr(path, ':');
        if (!colon) break;
        const char *t = colon + 1;
        bool digits = *t != '\0';
        for (const char *q = t; *q; q++) digits &= *q >= '0' && *q <= '9';
        if (digits && bytes < 0) { bytes = atoll(t); *colon = '\0'; }
        else if (!strcmp(t, "a") || !strcmp(t, "b")) { snprintf(side, sizeof side, "%s", t); *colon = '\0'; }
        else break;
    }
    jv *og = read_json(ours_gold), *tg = read_json(path);
    jv *orows = jv_get(og, "rows"), *trows = jv_get(tg, "rows");
    if (!orows || !trows || orows->type != J_ARR || trows->type != J_ARR) {
        fprintf(stderr, "error: --compare needs gold-logits runs with per-position rows (%s, %s)\n",
                ours_gold, path);
        jv_free(og); jv_free(tg);
        return false;
    }
    jv *os = jv_get(og, "summary"), *ts = jv_get(tg, "summary");
    const char *method = jv_str(jv_get(os, "kl_method"), "");
    bool full = !strcmp(method, "full-vocab-f64");
    const char *ref_key = full ? "manifest_sha256" : "reference_sha256";
    const char *row_key = full ? "logits_sha256" : "window_sha256";
    const char *ref = jv_str(jv_get(os, ref_key), ""), *rows = jv_str(jv_get(os, row_key), "");
    char gold_sha[65];
    if ((!full && strcmp(method, TOP_KL)) || !kl_protocol(os, method) || !kl_protocol(ts, method) ||
        !same_pin(os, ts, ref_key) || !same_pin(os, ts, row_key) ||
        (full && (!same_pin(os, ts, "weights_sha256") || !same_pin(os, ts, "corpus_sha256"))) ||
        !reliable_tokens(jv_get(jv_get(ts, "sides"), side)) ||
        strcmp(jv_str(jv_get(os, "reference_dtype"), ""), jv_str(jv_get(ts, "reference_dtype"), "")) ||
        jv_num(jv_get(os, "positions"), 0) != orows->n || jv_num(jv_get(ts, "positions"), 0) != trows->n ||
        !orows->n || !envelope_file_sha256(path, gold_sha)) {
        fprintf(stderr, "error: --compare %s requires the same eligible KL method, version, direction, "
                "pinned reference and window. Regenerate unlabelled reports.\n", label);
        jv_free(og); jv_free(tg);
        return false;
    }
    int cap = orows->n, n = 0, qual = 0, b = 0, c = 0, top_o = 0, q_o = 0;
    double *diffs = malloc(sizeof(double) * (size_t)(cap ? cap : 1));
    double *tk = malloc(sizeof(double) * (size_t)(cap ? cap : 1));
    // zeroed: gcc cannot see that the bootstrap reads only the n entries the
    // loop below wrote (-Wmaybe-uninitialized; clang does not ask)
    unsigned char *tq = calloc((size_t)(cap ? cap : 1), 1), *th = calloc((size_t)(cap ? cap : 1), 1);
    if (!tq || !th) { free(diffs); diffs = NULL; }   // one refusal below for all four
    double sum_t = 0;
    int last = -1;
    for (int i = 0; diffs && tk && i < orows->n && i < trows->n; i++) {
        jv *ro = orows->items[i], *rt = trows->items[i];
        jv *so = jv_get(ro, "a"), *st = jv_get(rt, side);
        jv *aoj = jv_get(so, "agree"), *atj = jv_get(st, "agree");
        int pos, other;
        double ko, kt, mo, mt;
        if (!jv_int_range(jv_get(ro, "pos"), 0, INT_MAX, &pos) || pos <= last ||
            !jv_int(jv_get(rt, "pos"), &other) || other != pos ||
            !num_of(ro, "gold_margin", &mo) || !num_of(rt, "gold_margin", &mt) || mo != mt ||
            !num_of(so, "kld", &ko) || !num_of(st, "kld", &kt) || ko < -1e-9 || kt < -1e-9 ||
            !reliable_tokens(so) || !reliable_tokens(st) || mo < 0 ||
            !aoj || aoj->type != J_BOOL || !atj || atj->type != J_BOOL) break;
        if (full) {
            int x, y, pick;
            if (!jv_int_range(jv_get(ro, "gold_top1"), 0, INT_MAX, &x) ||
                !jv_int(jv_get(rt, "gold_top1"), &y) || x != y ||
                !jv_int_range(jv_get(st, "cand_top1"), 0, INT_MAX, &pick) || atj->b != (pick == y)) break;
        } else if (strcmp(jv_str(jv_get(ro, "gold_top1"), ""), jv_str(jv_get(rt, "gold_top1"), "")) ||
                   strcmp(jv_str(jv_get(so, "match"), ""), jv_str(jv_get(st, "match"), ""))) break;
        last = pos;
        bool ao = aoj->b, at = atj->b, mq = mo > 0.5;
        diffs[n] = ko - kt;
        tq[n] = mq;
        th[n] = mq && at;
        tk[n++] = kt;
        sum_t += kt;
        top_o += at;
        if (mq) {
            qual++;
            q_o += at;
            b += ao && !at;
            c += at && !ao;
        }
    }
    // the paired tests mean something only over the same positions: a run
    // from another window is refused rather than paired over the overlap
    if (!diffs || !tk || n != orows->n || trows->n != orows->n) {
        fprintf(stderr, "error: --compare %s: %d of this file's %d positions pair with its %d rows; "
                "the other file must be measured in the same window\n", label, n, orows->n, trows->n);
        free(diffs); free(tk); free(tq); free(th); jv_free(og); jv_free(tg);
        return false;
    }
    double z = 0, pw = 1;
    bool have_w = n && wilcoxon_signed_rank(diffs, n, &z, &pw);
    // the other file's verdict, from its own interval over the same positions
    // (before tk is sorted for the median)
    bar_ci tci = {0};
    if (n > 0 && !bar_bootstrap(tk, tq, th, n, &tci)) {
        fprintf(stderr, "error: --compare %s: out of memory computing the bar's interval over %d "
                "positions; no verdict is given without it\n", label, n);
        free(diffs); free(tk); free(tq); free(th); jv_free(og); jv_free(tg);
        return false;
    }
    double med = 0;
    if (n) {
        qsort(tk, (size_t)n, sizeof(double), cmp_double);
        med = n % 2 ? tk[n / 2] : 0.5 * (tk[n / 2 - 1] + tk[n / 2]);
    }
    double mean = n ? sum_t / n : 0, mqp = qual ? 100.0 * q_o / qual : 0;
    sb_lit(out, "{\"label\":"); sb_str(out, label);
    put_kl(out, method, true);
    sb_fmt(out, ",\"%s\":\"%s\",\"%s\":\"%s\",\"gold_sha256\":\"%s\"", ref_key, ref, row_key, rows, gold_sha);
    sb_lit(out, ",\"gold\":"); sb_str(out, plat_path_base(path));
    sb_fmt(out, ",\"side\":\"%s\",\"bytes\":", side);
    if (bytes >= 0) sb_fmt(out, "%lld", bytes); else sb_lit(out, "null");
    sb_fmt(out, ",\"positions\":%d,\"mean_kld\":", n); sb_numj(out, mean);
    sb_lit(out, ",\"median_kld\":"); sb_numj(out, med);
    sb_lit(out, ",\"top1_agreement_pct\":"); sb_numj(out, n ? 100.0 * top_o / n : 0);
    sb_lit(out, ",\"margin_qualified_top1_pct\":"); sb_numj(out, mqp);
    sb_lit(out, ",\"wilcoxon_z\":"); if (have_w) sb_numj(out, z); else sb_lit(out, "null");
    sb_lit(out, ",\"wilcoxon_p\":"); if (have_w) sb_numj(out, pw); else sb_lit(out, "null");
    sb_fmt(out, ",\"mcnemar_this_only\":%d,\"mcnemar_other_only\":%d,\"mcnemar_p\":", b, c);
    sb_numj(out, mcnemar_exact(b, c));
    int tv = bar_verdict(mean, mqp, &tci);
    sb_fmt(out, ",\"bar_verdict\":\"%s\",\"fails_bar\":%s}", bar_verdict_name(tv),
           tv == BAR_FAIL ? "true" : "false");
    free(diffs); free(tk); free(tq); free(th);
    jv_free(og); jv_free(tg);
    return n > 0;
}


// The card from a derive record alone: what the file is and is not first, the
// unflattering metric first, the reference named exactly, base names only.
// derive writes every card through here, and `runner derive --card-from REC`
// rewrites one with a newer runner's wording without measuring again.
// A file the record names, beside the record: records name files by base
// name. An older record's full path is used first while it is still there.
static const char *beside_record(const char *rec_path, const char *recorded, char *buf, size_t n) {
    if (!recorded) return NULL;
    const char *b = plat_path_base(recorded);
    FILE *f = b != recorded ? plat_fopen(recorded, "rb") : NULL;
    if (f) { fclose(f); return recorded; }
    const char *d = rec_path, *e = NULL;
    for (const char *q = rec_path; *q; q++) if (*q == '/' || *q == '\\') e = q;
    if (e) snprintf(buf, n, "%.*s/%s", (int)(e - d), d, b);
    else snprintf(buf, n, "%s", b);
    f = plat_fopen(buf, "rb");
    if (!f) return recorded;
    fclose(f);
    return buf;
}

// The text the measurement read, as the card names it: the project's own
// corpus described, any other by its name.
static void put_corpus(sbuf *c, const char *base) {
    if (!strcmp(base, "gold-corpus-2k.txt"))
        sb_lit(c, "the project's gold corpus (`gold-corpus-2k.txt`: English technical "
               "documentation with code, English prose and one Swedish passage)");
    else
        sb_fmt(c, "`%s`", base);
}

static bool card_from_record(const char *rec_path, const char *card_path,
                             const char *base_fill, const char *const *credit_fill, int n_credit_fill,
                             const char *const *cmp_fill, int n_cmp_fill) {
    jv *r = read_json(rec_path);
    if (!r) return false;
    if (strcmp(jv_str(jv_get(r, "schema_version"), ""), "xyntetik.runner.derive.v1")) {
        fprintf(stderr, "error: %s is not a runner derive record\n", rec_path);
        jv_free(r);
        return false;
    }
    jv *par = jv_get(r, "parent"), *fil = jv_get(r, "file"), *ref = jv_get(r, "reference");
    jv *meas = jv_get(r, "measurement"), *rec = jv_get(r, "recipe"), *win = jv_get(meas, "window");
    bool pooled = !strcmp(jv_str(jv_get(ref, "logits_format"), ""), "topk");
    bool pinned = pooled || !strcmp(jv_str(jv_get(r, "reference_kind"), ""), "pinned-logits");
    bool publisher = !pinned && !strcmp(jv_str(jv_get(r, "reference_kind"), ""), "publisher-float32");
    if (publisher && (jv_get(ref, "kl_direction") || jv_get(ref, "kl_version") || jv_get(ref, "bar_eligible"))) {
        bool full = jv_get(ref, "logits_manifest") != NULL;
        if (!kl_protocol(ref, full ? "full-vocab-f64" : TOP_KL) ||
            !envelope_is_sha256_hex(jv_str(jv_get(ref, full ? "manifest_sha256" : "reference_sha256"), "")) ||
            !envelope_is_sha256_hex(jv_str(jv_get(ref, full ? "logits_sha256" : "window_sha256"), ""))) {
            fprintf(stderr, "error: inconsistent KL protocol or missing reference pin in derive record\n");
            jv_free(r);
            return false;
        }
    }
    if (n_cmp_fill && !publisher) {
        fprintf(stderr, "error: --compare requires eligible publisher evidence\n");
        jv_free(r);
        return false;
    }
    const char *ob = rec_base(fil, "path"), *pb = rec_base(par, "path");
    const char *license = jv_str(jv_get(par, "license"), "");
    // the publisher's repository, REPO or REPO@REV: the record's, or one
    // --card-from gives a record that lacks it
    const char *repo = jv_str(jv_get(par, "base_model_repo"), NULL);
    if (!repo) repo = base_fill;
    char repo_id[256] = "", repo_rev[128] = "";
    if (repo) {
        const char *at = strchr(repo, '@');
        snprintf(repo_id, sizeof repo_id, "%.*s", at ? (int)(at - repo) : (int)strlen(repo), repo);
        if (at) snprintf(repo_rev, sizeof repo_rev, "%s", at + 1);
    }
    bool given = !strcmp(jv_str(jv_get(par, "license_source"), ""), "--license");
    int file_type = (int)rec_num(par, "file_type", -1);
    long long pbytes = (long long)rec_num(par, "bytes", -1), fbytes = (long long)rec_num(fil, "bytes", -1);
    int positions = (int)rec_num(meas, "positions", 0);
    double mean = rec_num(meas, "mean_kld", 0), mx = rec_num(meas, "max_kld", 0);
    double top1 = rec_num(meas, "top1_agreement_pct", 0), mqp = rec_num(meas, "margin_qualified_top1_pct", 0);
    // the verdict as the record states it; a record from before R4.46 has
    // `passes` alone and no interval
    jv *bar = jv_get(meas, "bar");
    bool passes = bar && jv_bool(jv_get(bar, "passes"), false);
    const char *verdict = jv_str(jv_get(bar, "verdict"), passes ? "pass" : "fail");
    jv *kci = jv_get(bar, "mean_kld_ci95"), *qci = jv_get(bar, "margin_qualified_top1_ci95");
    bool have_kci = kci && kci->type == J_ARR && kci->n == 2;
    bool have_qci = qci && qci->type == J_ARR && qci->n == 2;
    sbuf c = {0};
    sb_lit(&c, "---\nlicense: ");
    yaml_scalar(&c, license);
    sb_lit(&c, "\n");
    if (*repo_id) {
        sb_lit(&c, "base_model: ");
        yaml_scalar(&c, repo_id);
        sb_lit(&c, "\n");
    }
    sb_lit(&c, "tags:\n- gguf\n- runner-derive\n---\n\n");
    // what the file is and is not for first, then the weakest number, then
    // the verdict (the card rules: limits first, the unflattering metric
    // before the flattering one)
    const char *corpus = rec_base(meas, "corpus");
    char of[300];
    if (*repo_id) snprintf(of, sizeof of, " of `%s`", repo_id);
    else of[0] = '\0';
    sb_fmt(&c, "`%s` is a %.1f GB GGUF%s, made from `%s` by `runner derive`, for local inference "
           "in GGUF engines. ", ob, fbytes / 1e9, of, pb);
    if (pinned)
        sb_lit(&c, "It was measured against pinned logits on one text only: ");
    else if (publisher)
        sb_lit(&c, "It is not the publisher's model, only measured against it, and it was measured "
               "on one text only: ");
    else
        sb_lit(&c, "It was measured against the parent file in Runner's arithmetic, not the "
               "publisher's float32 model, so this card states no bar verdict, and on one text "
               "only: ");
    put_corpus(&c, corpus);
    jv *task = jv_get(r, "task");
    if (task && task->type != J_OBJ) task = NULL;
    sb_fmt(&c, ", %d positions.%s\n\n", positions, task ? "" : " No task benchmark was run.");
    sb_fmt(&c, "Weakest number first: top-1 agreement with the %s is %.2f%%",
           publisher ? "publisher's float32 model" : pinned ? "pinned logits" : "parent file", top1);
    if (top1 < 100.0)
        sb_fmt(&c, ": at about one position in %.0f the file's most likely next token differs from "
               "the reference's", 100.0 / (100.0 - top1));
    sb_lit(&c, ".\n\n");
    if (pooled)
        sb_lit(&c, "Pooled top-K KL is a lower bound on full-vocabulary KL. No bar verdict applies.\n\n");
    else if (pinned)
        sb_lit(&c, "The reference or window does not qualify for a publisher bar verdict.\n\n");
    else if (publisher) {
        // pass or fail only when the interval is clear of the bar (R4.46)
        bool undecided = !strcmp(verdict, "not_decided");
        if (undecided)
            sb_fmt(&c, "Whether this file passes the bar is not decided at %d positions: ", positions);
        else
            sb_fmt(&c, "This file %s the bar: ", !strcmp(verdict, "pass") ? "passes" : "fails");
        sb_fmt(&c, "mean KLD %.4f against the publisher's float32 model (bar %.2f", mean, BAR_MEAN_KLD);
        if (have_kci)
            sb_fmt(&c, "; 95%% interval %.4f to %.4f", jv_num(kci->items[0], 0), jv_num(kci->items[1], 0));
        sb_fmt(&c, ") and margin-qualified top-1 %.2f%% (bar %.0f%%", mqp, BAR_MQ_TOP1);
        if (have_qci)
            sb_fmt(&c, "; 95%% interval %.2f%% to %.2f%%", jv_num(qci->items[0], 0), jv_num(qci->items[1], 0));
        sb_lit(&c, ").");
        if (undecided)
            sb_lit(&c, " An interval that reaches across the bar decides nothing either way; more "
                   "positions (`--window`) narrow it.");
        else if (!have_kci)
            sb_lit(&c, " The record carries no interval for these two numbers, so the verdict is "
                   "the point estimate's.");
        sb_lit(&c, "\n\n");
    } else
        sb_fmt(&c, "Against the parent: mean KLD %.4f, max KLD %.4f.\n\n", mean, mx);
    if (task) {
        sb_fmt(&c, "## Paired task\n\n%s %s (%s), %.0f items. Compared with the parent, this file "
               "lost %.0f and gained %.0f correct answers. Both correct on %.0f and both wrong on %.0f. "
               "The parent gave %.0f valid answers and the file gave %.0f. Invalid answers count "
               "as wrong. This is descriptive only and does not affect the bar.\n\nTask SHA-256 %s.\n\n",
               jv_str(jv_get(task, "task"), ""), jv_str(jv_get(task, "version"), ""),
               jv_str(jv_get(task, "instrument"), ""), rec_num(task, "items", 0), rec_num(task, "lost", 0),
               rec_num(task, "gained", 0), rec_num(task, "both_correct", 0), rec_num(task, "both_wrong", 0),
               rec_num(task, "parent_valid", 0), rec_num(task, "file_valid", 0),
               jv_str(jv_get(task, "sha256"), ""));
        sb_fmt(&c, "Parent SHA-256 %s. Output SHA-256 %s. The record lists individual split parts.\n\n",
               jv_str(jv_get(par, "sha256"), ""), jv_str(jv_get(fil, "sha256"), ""));
    }
    // other files measured in the same window: the record's, or computed now
    // from --card-from's --compare against the record's own gold run
    jv *cmps = jv_get(r, "comparisons"), *cmp_owned = NULL;
    if (n_cmp_fill && publisher) {
        sbuf cj = {0};
        sb_lit(&cj, "[");
        char near[1200], sha[65];
        const char *own = beside_record(rec_path, jv_str(jv_get(meas, "reference_score"), ""), near, sizeof near);
        bool okc = own && envelope_file_sha256(own, sha) &&
                    !strcmp(sha, jv_str(jv_get(meas, "reference_score_sha256"), ""));
        if (!okc) fprintf(stderr, "error: --compare requires the record's original gold report (sha256)\n");
        for (int i = 0; okc && i < n_cmp_fill; i++) {
            if (i) sb_lit(&cj, ",");
            okc = compare_json(own, cmp_fill[i], &cj);
        }
        sb_lit(&cj, "]");
        if (!okc) { free(cj.s); free(c.s); jv_free(r); return false; }
        cmp_owned = cj.failed ? NULL : json_parse(cj.s, cj.n);
        free(cj.s);
        if (!cmp_owned) { free(c.s); jv_free(r); return false; }
        cmps = cmp_owned;
    }
    if (publisher && cmps && cmps->type == J_ARR && cmps->n) {
        for (int i = 0; i < cmps->n; i++) {
            jv *x = cmps->items[i];
            if (!jv_get(ref, "kl_version") && !jv_get(x, "kl_version")) continue; // historical record
            const char *method = jv_str(jv_get(ref, "kl_method"), "");
            bool full = !strcmp(method, "full-vocab-f64");
            if (!kl_protocol(x, method) ||
                !same_pin(ref, x, full ? "manifest_sha256" : "reference_sha256") ||
                !same_pin(ref, x, full ? "logits_sha256" : "window_sha256")) {
                fprintf(stderr, "error: --compare evidence differs from the original derive record\n");
                jv_free(cmp_owned); free(c.s); jv_free(r);
                return false;
            }
        }
        sb_lit(&c, "## Against other files in the same window\n\n"
               "Each file measured against the same reference at the same positions; paired "
               "tests against this file. Files closer than this one come first.\n\n");
        // three passes: closer than this file, not distinguishable, further
        for (int pass = 0; pass < 3; pass++)
            for (int i = 0; i < cmps->n; i++) {
                jv *x = cmps->items[i];
                double km = rec_num(x, "mean_kld", 0), pw = rec_num(x, "wilcoxon_p", 1);
                double xmq = rec_num(x, "margin_qualified_top1_pct", 0), pm = rec_num(x, "mcnemar_p", 1);
                double xb = rec_num(x, "bytes", -1);
                int cls = pw < 0.05 ? (km < mean ? 0 : 2) : 1;
                if (cls != pass) continue;
                char size[96] = "";
                if (xb > 0)
                    snprintf(size, sizeof size, " (%.2f GB, %.2f GB %s than this file)", xb / 1e9,
                             fabs(xb - fbytes) / 1e9, xb > fbytes ? "larger" : "smaller");
                const char *lab = jv_str(jv_get(x, "label"), "?");
                if (cls == 0)
                    sb_fmt(&c, "- %s%s is closer to the float32 model than this file on mean KLD: "
                           "%.4f against %.4f (paired Wilcoxon p %.2g).", lab, size, km, mean, pw);
                else if (cls == 1)
                    sb_fmt(&c, "- %s%s and this file are not distinguishable on mean KLD: %.4f "
                           "against %.4f (paired Wilcoxon p %.2g).", lab, size, km, mean, pw);
                else
                    sb_fmt(&c, "- This file is closer to the float32 model than %s%s on mean KLD: "
                           "%.4f against %.4f (paired Wilcoxon p %.2g).", lab, size, mean, km, pw);
                sb_fmt(&c, " Margin-qualified top-1: %.2f%% against this file's %.2f%% (%d positions "
                       "only this file got, %d only that file got; McNemar p %.2g, %s).", xmq, mqp,
                       (int)rec_num(x, "mcnemar_this_only", 0), (int)rec_num(x, "mcnemar_other_only", 0),
                       pm, pm < 0.05 ? "a difference" : "a tie");
                const char *xv = jv_str(jv_get(x, "bar_verdict"), "");
                if (!strcmp(xv, "not_decided"))
                    sb_lit(&c, " Whether that file passes the bar is not decided at these positions.");
                else if (jv_bool(jv_get(x, "fails_bar"), false)) sb_lit(&c, " That file fails the bar.");
                sb_lit(&c, "\n");
            }
        sb_lit(&c, "\n");
    }
    jv_free(cmp_owned);
    sb_lit(&c, "## Size\n\n| | bytes |\n|---|---:|\n");
    sb_fmt(&c, "| parent `%s` | %lld |\n| this file | %lld (%.1f%% of the parent) |\n\n",
           pb, pbytes, fbytes, pbytes > 0 ? 100.0 * (double)fbytes / (double)pbytes : 0.0);
    double target;
    if (num_of(rec, "target_size", &target)) {
        jv *dem = jv_get(rec, "demoted");
        int nd = dem && dem->type == J_ARR ? dem->n : 0;
        jv *lad = jv_get(rec, "ladder");
        if (lad && lad->type == J_ARR && lad->n > 2)
            sb_fmt(&c, "The recipe's target was %lld bytes: %d group%s demoted down the ladder from %s to "
                   "at most %s, one rung at a time, the steps that add the least round-trip error per "
                   "byte saved first.\n\n", (long long)target, nd, nd == 1 ? "" : "s",
                   jv_str(jv_get(rec, "high"), "?"), jv_str(jv_get(rec, "low"), "?"));
        else
            sb_fmt(&c, "The recipe's target was %lld bytes: %d group%s demoted from %s to %s, the "
                   "ones that add the least round-trip error per byte saved.\n\n", (long long)target,
                   nd, nd == 1 ? "" : "s", jv_str(jv_get(rec, "high"), "?"), jv_str(jv_get(rec, "low"), "?"));
        jv *held = jv_get(rec, "held");
        if (held && held->type == J_ARR && held->n > 0) {
            sb_fmt(&c, "%d tensor%s had no entry in the importance matrix, so %s held at %s and not ranked:",
                   held->n, held->n == 1 ? "" : "s", held->n == 1 ? "it was" : "they were",
                   jv_str(jv_get(rec, "held_at"), "?"));
            for (int k = 0; k < held->n; k++)
                sb_fmt(&c, "%s `%s`", k ? "," : "", jv_str(held->items[k], "?"));
            double hb;
            if (num_of(rec, "held_bytes", &hb) && hb > 0)
                sb_fmt(&c, ". Together they take %lld bytes (%.2f GB) of the file", (long long)hb, hb / 1e9);
            sb_lit(&c, ". Holding them is the planner's default, not evidence that they matter most.\n\n");
        }
    }
    sb_lit(&c, "## Recipe\n\n```sh\n");
    {
        // the reference by repository and revision where the record knows it,
        // not by the local folder it was read from, so a reader can reproduce it
        const char *cmd = jv_str(jv_get(r, "command"), "");
        const char *lman = jv_str(jv_get(ref, "logits_manifest"), NULL);
        char from[600];
        snprintf(from, sizeof from, " --reference hf:%s", rec_base(ref, "hf"));
        const char *hit = publisher && !lman && repo && *repo ? strstr(cmd, from) : NULL;
        if (hit) {
            sb_put(&c, cmd, (size_t)(hit - cmd));
            sb_fmt(&c, " --reference hf:%s", repo);
            sb_lit(&c, hit + strlen(from));
        } else {
            sb_lit(&c, cmd);
        }
    }
    sb_lit(&c, "\n```\n\n");
    {
        jv *parts = jv_get(par, "parts");
        if (parts && parts->type == J_ARR && parts->n > 1) {
            sb_fmt(&c, "The parent is one model in %d files; name the first with `-m` and keep the others beside it:\n\n", parts->n);
            for (int k = 0; k < parts->n; k++)
                sb_fmt(&c, "- `%s`, sha256 `%s`\n", jv_str(jv_get(parts->items[k], "path"), "?"),
                       jv_str(jv_get(parts->items[k], "sha256"), "?"));
            sb_lit(&c, "\n");
        }
    }
    sb_lit(&c, "## Fidelity\n\n"
           "| reference | positions | mean KLD | median KLD | max KLD | top-1 | margin-qualified top-1 |\n"
           "|---|---:|---:|---:|---:|---:|---:|\n");
    char med[32] = "not measured", mq[48];
    double medv;
    if (num_of(meas, "median_kld", &medv)) snprintf(med, sizeof med, "%.4f", medv);
    double qn;
    if (num_of(meas, "margin_qualified_positions", &qn))
        snprintf(mq, sizeof mq, "%.2f%% of %d", mqp, (int)qn);
    else
        snprintf(mq, sizeof mq, "%.2f%%", mqp);
    sb_fmt(&c, "| %s | %d | %.4f | %s | %.4f | %.2f%% | %s |\n\n",
           publisher ? "publisher, float32" : pinned ? "pinned logits" : "parent file, Runner", positions, mean, med, mx, top1, mq);
    const char *kl_method = jv_str(jv_get(ref, "kl_method"), NULL);
    if (kl_method && jv_num(jv_get(ref, "kl_version"), 0) == 1)
        sb_fmt(&c, "Estimator %s v1, KL(reference || candidate). ", kl_method);
    if (pooled)
        sb_lit(&c, "KL pools the probability outside the reference's top K into a single bucket. "
               "The margin uses the same 0.5 nat cutoff when K is at least two. ");
    else if (kl_method && !strcmp(kl_method, "full-vocab-f64"))
        sb_lit(&c, "KL is exact full-vocabulary float64 KL against the pinned reference logits; "
               "a position is margin-qualified when the reference's top two are more than 0.5 nats "
               "apart. ");
    else
        sb_lit(&c, "KL is over the reference's 20 most likely tokens, both sides renormalised; a "
               "position is margin-qualified when the reference's top two are more than 0.5 nats "
               "apart. ");
    sb_fmt(&c, "Positions %d + n x %d for n < %d of `%s`.\n\n## Reference\n\n",
           (int)rec_num(win, "start", 0), (int)rec_num(win, "stride", 0), (int)rec_num(win, "count", 0),
           rec_base(meas, "corpus"));
    if (pinned) {
        sb_fmt(&c, "Pinned logits, manifest SHA-256 %s.\n\n", jv_str(jv_get(ref, "manifest_sha256"), ""));
    } else if (publisher) {
        const char *lman = jv_str(jv_get(ref, "logits_manifest"), NULL);
        // the reference's arithmetic as the instrument reported it: the
        // record's, or (a record from before it carried one) the gold run's
        const char *dt = jv_str(jv_get(ref, "dtype"), NULL);
        jv *gold = NULL;
        if (!dt) {
            char near[1200];
            const char *gp = beside_record(rec_path, jv_str(jv_get(meas, "reference_score"), NULL),
                                           near, sizeof near);
            size_t n = 0;
            char *gs = gp ? plat_read_file(gp, (size_t)1 << 30, &n) : NULL;
            gold = gs ? json_parse(gs, n) : NULL;
            free(gs);
            dt = jv_str(jv_get(jv_get(gold, "summary"), "reference_dtype"), NULL);
        }
        const char *how = "in float32";
        if (dt && strstr(dt, "cast at use") && strstr(dt, "bfloat16"))
            how = "in float32 arithmetic, BF16 weights upcast at use,";
        else if (dt && strstr(dt, "cast at use"))
            how = "in float32 arithmetic, stored weights upcast at use,";
        const char *cls = jv_str(jv_get(ref, "class"), NULL);
        char name[512];
        if (*repo_id && *repo_rev) snprintf(name, sizeof name, "`%s` at `%s`", repo_id, repo_rev);
        else if (*repo_id) snprintf(name, sizeof name, "`%s`", repo_id);
        else if (lman) {
            const char *rrep = jv_str(jv_get(ref, "repo"), NULL);
            snprintf(name, sizeof name, "`%s`", rrep && *rrep ? rrep : lman);
        }
        else snprintf(name, sizeof name, "`%s`", rec_base(ref, "hf"));
        if (lman) {
            const char *lsha = jv_str(jv_get(ref, "logits_sha256"), "");
            const char *pmode = jv_str(jv_get(ref, "producer_mode"), NULL);
            sb_fmt(&c, "The publisher's model %s%s%s%s, pre-computed reference logits pinned in `%s` "
                   "(logits sha256 `%.12s`%s%s%s) and streamed in float64 by Runner. ",
                   name, cls ? " (" : "", cls ? cls : "", cls ? ")" : "", lman, lsha,
                   pmode ? ", mode `" : "", pmode ? pmode : "", pmode ? "`" : "");
        } else {
            sb_fmt(&c, "The publisher's model %s%s%s%s, run %s by scripts/gold-logits.py. ",
                   name, cls ? " (" : "", cls ? cls : "", cls ? ")" : "", how);
        }
        if (jv_get(ref, "reference_sha256"))
            sb_fmt(&c, "Checkpoint SHA-256 %s. ", jv_str(jv_get(ref, "reference_sha256"), ""));
        sb_fmt(&c, "The bar (mean KLD at most %.2f, margin-qualified top-1 at least %.0f%%) is "
                   "stated against this reference only.", BAR_MEAN_KLD, BAR_MQ_TOP1);
        sb_lit(&c, "\n\n");
        jv_free(gold);
    } else {
        bool full = file_type == 0 || file_type == 1 || file_type == 32;
        sb_fmt(&c, "The parent file `%s` (sha256 `%s`), scored by Runner (backend %s). ", pb,
               jv_str(jv_get(par, "sha256"), ""), jv_str(jv_get(ref, "backend"), "unspecified"));
        sb_lit(&c, file_type < 0 ? "The parent declares no file type, so whether this "
                                   "reference is itself quantized is not stated here. "
                 : full ? "Its weights are stored at full or half precision. "
                        : "The parent is itself quantized, so this reference is too. ");
        sb_lit(&c, "This measures what the recipe changed against the parent, not how close "
               "either is to the publisher's model; `--reference hf:DIR` measures that.\n\n");
    }
    if (given)
        sb_fmt(&c, "## License\n\n`%s`, given with `--license`: the parent file declares no "
               "`general.license`.\n\n", license);
    else
        sb_fmt(&c, "## License\n\n`%s`, copied from the parent's `general.license`.\n\n", license);
    jv *cr = jv_get(r, "credits");
    int ncr = cr && cr->type == J_ARR ? cr->n : 0;
    if (ncr || n_credit_fill) {
        sb_lit(&c, "## Credits\n\n");
        for (int i = 0; i < ncr; i++) sb_fmt(&c, "- %s\n", jv_str(cr->items[i], ""));
        if (!ncr)
            for (int i = 0; i < n_credit_fill; i++) sb_fmt(&c, "- %s\n", credit_fill[i]);
        sb_lit(&c, "\n");
    }
    sb_fmt(&c, "## Records\n\n`%s.derive.json` holds both files' sha256, the recipe, the window "
           "and the measurement; `%s.quant.json` is the rewrite's own record.\n", ob, ob);
    jv_free(r);
    bool ok = write_text(card_path, &c);
    free(c.s);
    return ok;
}

// one argument as a POSIX shell reads it: bare when it needs no quoting, else in single quotes
static void sb_shq(sbuf *b, const char *v) {
    bool bare = *v != 0;
    for (const char *c = v; *c && bare; c++)
        bare = isalnum((unsigned char)*c) || strchr("_@%+=:,./-", *c) != NULL;
    if (bare) { sb_lit(b, v); return; }
    sb_lit(b, "'");
    for (const char *c = v; *c; c++) {
        if (*c == '\'') sb_lit(b, "'\\''");
        else sb_put(b, c, 1);
    }
    sb_lit(b, "'");
}

// the recipe and the measurement's settings as `runner derive` arguments, file arguments by base
// name, so the line a card prints makes the file and scores it the same way (R4.45). -t is left out:
// it changes neither.
static void put_command(sbuf *b, const derive_opts *o) {
    if (quantize_kquant_refine_on()) sb_lit(b, "RUNNER_KQUANT_REFINE=1 ");
    if (quantize_nvfp4_imatrix_on()) sb_lit(b, "RUNNER_NVFP4_IMATRIX=1 ");
    sb_fmt(b, "runner derive -m %s -o %s", plat_path_base(o->parent), plat_path_base(o->out));
    for (int k = 0; k < N_RECIPE; k++)
        if (o->recipe[k]) sb_fmt(b, " %s %s", RECIPE[k].flag, plat_path_base(o->recipe[k]));
    if (o->type_plan_strict) sb_lit(b, " --type-plan-strict");
    if (o->protect_spine) sb_lit(b, " --protect-spine");
    if (o->target_size) {
        if (o->n_rungs > 2) {
            sb_fmt(b, " --target-size %lld --ladder ", o->target_size);
            for (int k = 0; k < o->n_rungs; k++) sb_fmt(b, "%s%s", k ? "," : "", o->rungs[k]);
        } else {
            sb_fmt(b, " --target-size %lld --high %s --low %s", o->target_size, o->high, o->low);
        }
        if (o->match) sb_fmt(b, " --match %s", o->match);
        if (o->group_tensor) sb_lit(b, " --group tensor");
    }
    if (o->license) sb_fmt(b, " --license %s", o->license);
    if (o->base_model) sb_fmt(b, " --base-model %s", o->base_model);
    if (o->task) {
        sb_lit(b, " --task "); sb_shq(b, plat_path_base(o->task));
        if (o->threads) sb_fmt(b, " -t %s", o->threads);
    }
    if (o->corpus_given) sb_fmt(b, " --corpus %s", plat_path_base(o->corpus));
    sb_fmt(b, " --window %d:%d:%d", o->start, o->stride, o->count);
    if (o->reference_hf) sb_fmt(b, " --reference hf:%s", plat_path_base(o->reference_hf));
    else if (o->reference_logits) sb_fmt(b, " --reference logits:%s", plat_path_base(o->reference_logits));
    if (o->kld_mode_given) sb_fmt(b, " --kld-mode %s", o->full_vocab_kl ? "full-vocab-f64" : "top20-floor2");
    if (o->ram_cap) sb_fmt(b, " --ram-cap %lld", o->ram_cap);
    for (int i = 0; i < o->n_ref_args; i++)
        sb_fmt(b, " --reference-arg %s", plat_path_base(o->ref_args[i]));
    for (int i = 0; i < o->n_compares; i++) {
        // LABEL=GOLD.json[:SIDE][:BYTES]: the label as given, the gold file by base name
        const char *eq = strchr(o->compares[i], '=');
        sbuf v = {0};
        if (eq) {
            sb_put(&v, o->compares[i], (size_t)(eq - o->compares[i] + 1));
            sb_lit(&v, plat_path_base(eq + 1));
        } else {
            sb_lit(&v, o->compares[i]);
        }
        sb_put(&v, "", 1);
        sb_lit(b, " --compare ");
        if (!v.failed) sb_shq(b, v.s);
        free(v.s);
    }
    for (int i = 0; i < o->n_credits; i++) { sb_lit(b, " --credit "); sb_shq(b, o->credits[i]); }
    if (o->ctx) sb_fmt(b, " -c %s", o->ctx);
    if (o->gpu) sb_fmt(b, " --gpu %s", o->gpu);
}

// `runner derive --card-from REC [-o CARD]`: the card from a record alone,
// beside it under the file's name unless -o says where
static int card_only(int argc, char **argv) {
    const char *rec = NULL, *out = NULL, *base = NULL;
    const char *credits[8], *cmps[8];
    int nc = 0, ncmp = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--card-from")) rec = argv[i + 1];
        else if (!strcmp(argv[i], "-o") || !strcmp(argv[i], "--out")) out = argv[i + 1];
        else if (!strcmp(argv[i], "--base-model")) base = argv[i + 1];
        else if (!strcmp(argv[i], "--credit") && nc < 8) credits[nc++] = argv[i + 1];
        else if (!strcmp(argv[i], "--compare") && ncmp < 8) cmps[ncmp++] = argv[i + 1];
        else {
            fprintf(stderr, "error: --card-from takes -o CARD, --base-model, --credit and --compare beside it "
                    "(got %s)\n", argv[i]);
            return 1;
        }
    }
    if (!rec || ((argc - 1) % 2)) {
        fprintf(stderr, "error: runner derive --card-from REC.derive.json [-o CARD.md]\n");
        return 1;
    }
    char *card = NULL;
    if (!out) {
        const char *suf = ".derive.json";
        size_t n = strlen(rec), k = strlen(suf);
        if (n <= k || strcmp(rec + n - k, suf)) {
            fprintf(stderr, "error: %s does not end in %s; give the card's path with -o\n", rec, suf);
            return 1;
        }
        card = malloc(n - k + sizeof ".README.md");
        if (!card) return 1;
        memcpy(card, rec, n - k);
        strcpy(card + n - k, ".README.md");
    }
    bool ok = card_from_record(rec, out ? out : card, base, credits, nc, cmps, ncmp);
    if (ok) printf("derive: card %s from %s\n", out ? out : card, rec);
    free(card);
    return ok ? 0 : 1;
}

// What one derive run holds from its first allocation to its exit: the
// options, the paths it builds beside the output, the two score documents,
// what the size plan decided and what the comparison measured. derive_main
// was one 255-line function over these as locals; its five numbered steps are
// functions over this, and derive_release frees it on every path (R6.68.33).
typedef struct {
    derive_opts o;
    derive_task *task;
    sbuf identity;
    char parent_sha[65];
    char *dir, *self, *default_corpus, *gold_script;
    char *quant_rec, *ref_score, *file_score, *gold_out, *emit_manifest, *rec_path, *card_path;
    jv *ref, *run;         // the reference's score and the file's
    sized_result sz;       // what sized_plan decided (--target-size)
    derive_measure m;      // what the comparison measured
    parent_meta pm;
    ref_logits_manifest ref_man; // pre-computed reference logits (--reference logits:)
    bool have_ref_man;
    int n_tokens;          // the window's tokens and a BOS: what the measurement reads
    sbuf r, cmd;           // the record being written, and the command it names
} derive_run;

// Before anything is made: this binary's own path, the corpus, the parent's
// metadata, the paths beside the output, and a window that fits the context.
static bool parent_identity(derive_run *d) {
    long long pbytes = parent_bytes(d->o.parent);
    if (pbytes < 0 || !envelope_file_sha256(d->o.parent, d->parent_sha)) {
        fprintf(stderr, "error: cannot hash parent\n");
        return false;
    }
    sb_lit(&d->identity, "{\"path\":"); sb_str(&d->identity, plat_path_base(d->o.parent));
    sb_fmt(&d->identity, ",\"sha256\":\"%s\",\"bytes\":%lld", d->parent_sha, pbytes);
    {
        // a split parent: every part by name, with its hash and size ("sha256" above is the named part's)
        uint32_t np = 1;
        char part[4096], sha[65];
        if (gguf_split_part_path(d->o.parent, 0, part, sizeof part, &np) && np > 1) {
            sb_lit(&d->identity, ",\"parts\":[");
            for (uint32_t i = 0; i < np; i++) {
                if (!gguf_split_part_path(d->o.parent, i, part, sizeof part, NULL) ||
                    !envelope_file_sha256(part, sha)) {
                    fprintf(stderr, "error: cannot hash part %u of the parent\n", i + 1);
                    return false;
                }
                sb_fmt(&d->identity, "%s{\"path\":", i ? "," : "");
                sb_str(&d->identity, plat_path_base(part));
                sb_fmt(&d->identity, ",\"sha256\":\"%s\",\"bytes\":%lld}", sha, file_bytes(part));
            }
            sb_lit(&d->identity, "]");
        }
    }
    return !d->identity.failed;
}

static bool task_number(const char *text, bool context, int *out) {
    *out = 0;
    if (!text) return true;
    char *end;
    long long value = strtoll(text, &end, 10), scale = 1;
    if (end == text || value < 0) return false;
    if (context && (*end == 'k' || *end == 'K')) { scale = 1024; end++; }
    else if (context && (*end == 'm' || *end == 'M')) { scale = 1048576; end++; }
    if (*end || value > INT_MAX / scale) return false;
    *out = (int)(value * scale);
    return true;
}

static bool check_parent_spine_floor(const char *parent_path) {
    gguf_file g;
    if (!gguf_open(&g, parent_path)) {
        fprintf(stderr, "error: cannot open parent %s to verify --protect-spine floor\n", parent_path);
        return false;
    }
    for (uint64_t ti = 0; ti < g.n_tensors; ti++) {
        const gguf_tensor *pt = &g.tensors[ti];
        if (pt->n_dims < 2 || quantize_is_routed_expert_name(pt->name)) continue;
        if (!quantize_type_is_spine_safe(pt->type)) {
            fprintf(stderr, "error: --protect-spine refuses %s: parent already stores it as lossy %s (< q6_k)\n",
                    pt->name, ggml_type_name(pt->type));
            gguf_close(&g);
            return false;
        }
    }
    gguf_close(&g);
    return true;
}

static bool derive_setup(derive_run *d) {
    d->dir = plat_executable_dir();
    d->self = plat_executable_path();
    if (!d->dir || !d->self) { fprintf(stderr, "error: cannot find this binary's path\n"); return false; }
    d->default_corpus = join(d->dir, BESIDE_CORPUS);
    if (!d->o.corpus) d->o.corpus = d->default_corpus;
    else d->o.corpus_given = true;
    if (!plat_file_readable(d->o.corpus)) {
        fprintf(stderr, "error: cannot read the corpus %s; give --corpus FILE\n", d->o.corpus);
        return false;
    }
    int context, threads;
    if (!task_number(d->o.ctx, true, &context) || !task_number(d->o.threads, false, &threads)) {
        fprintf(stderr, "error: expected valid -c context and -t thread count\n");
        return false;
    }
    if (d->o.task) {
        d->task = derive_task_open(d->o.task, context,
                                   threads > 0 ? threads : plat_default_thread_count());
        if (!d->task) return false;
    }
    if (!read_parent(d->o.parent, d->o.license, &d->pm)) return false;
    if (d->o.protect_spine && !check_parent_spine_floor(d->o.parent)) return false;
    const char *gold_env = getenv("RUNNER_GOLD_LOGITS");
    d->gold_script = gold_env && *gold_env ? strdup(gold_env) : join(d->dir, BESIDE_GOLD);
    if (d->o.reference_hf && !gold_ready(d->gold_script, !(gold_env && *gold_env))) return false;

    d->quant_rec = suffixed(d->o.out, ".quant.json");
    d->ref_score = suffixed(d->o.out, ".parent.score.json");
    d->file_score = suffixed(d->o.out, ".score.json");
    d->gold_out = suffixed(d->o.out, ".gold.json");
    d->emit_manifest = suffixed(d->o.out, ".ref.json");
    d->rec_path = suffixed(d->o.out, ".derive.json");
    d->card_path = suffixed(d->o.out, ".README.md");
    // the window's tokens and a BOS: everything the measurement reads
    // gold-logits.py reads its special prefix then ids[:min_prefix +
    // max_positions * stride + 1] and refuses a score file shorter than that
    // span (after its whole float32 forward), so the score runs cover it: a
    // BOS, then start + count * stride + 1 tokens of text
    d->n_tokens = 1 + d->o.start + d->o.count * d->o.stride + 1;
    if (context && context < d->n_tokens) {
        fprintf(stderr, "error: the window %d:%d:%d reads %d tokens and -c is %s; raise -c or "
                "give a smaller --window\n", d->o.start, d->o.stride, d->o.count, d->n_tokens, d->o.ctx);
        return false;
    }
    return true;
}

static bool derive_reference(derive_run *d) {
    // 1. the reference first: validate before anything is made so a bad
    //    manifest, checksum mismatch, or short corpus refuses before --rewrite
    if (d->o.reference_logits) {
        char why[512] = "";
        if (!ref_logits_load_manifest(d->o.reference_logits, true, &d->ref_man, why, sizeof why)) {
            fprintf(stderr, "error: --reference logits: %s\n", why);
            return false;
        }
        d->have_ref_man = true;
        if (d->ref_man.corpus_sha256[0]) {
            char csha[65];
            if (!envelope_file_sha256(d->o.corpus, csha)) {
                fprintf(stderr, "error: cannot hash corpus %s\n", d->o.corpus);
                return false;
            }
            if (strcmp(csha, d->ref_man.corpus_sha256) != 0) {
                fprintf(stderr, "error: corpus sha256 mismatch: manifest expects %s, %s has %s\n",
                        d->ref_man.corpus_sha256, d->o.corpus, csha);
                return false;
            }
        }
        if (!ref_logits_covers_window(&d->ref_man, d->o.start, d->o.stride, d->o.count,
                                      why, sizeof why)) {
            fprintf(stderr, "error: --reference logits: %s\n", why);
            return false;
        }
        if (d->o.kld_mode_given) {
            if (d->o.full_vocab_kl && d->ref_man.topk > 0) {
                fprintf(stderr, "error: --kld-mode full-vocab-f64 refuses pooled top-%d reference manifest\n",
                        (int)d->ref_man.topk);
                return false;
            }
            if (!d->o.full_vocab_kl) {
                fprintf(stderr, "error: --kld-mode top20-floor2 is incompatible with --reference logits: manifests\n");
                return false;
            }
        }
        if (d->o.n_compares && !logits_eligible(&d->ref_man, 1)) {
            fprintf(stderr, "error: --compare requires eligible publisher logits\n");
            return false;
        }
    }
    if (d->task) {
        if (d->o.ram_cap && parent_bytes(d->o.parent) > d->o.ram_cap) {
            fprintf(stderr, "error: --task parent exceeds --ram-cap\n");
            return false;
        }
        if (!parent_identity(d) ||
            !derive_task_parent(d->task, d->o.parent, d->self, &d->identity, d->o.task_parent)) return false;
    }
    if (!d->o.reference_logits && !d->o.reference_hf) {
        if (!score(d->self, &d->o, d->o.parent, d->ref_score, d->n_tokens, NULL) ||
            !(d->ref = read_json(d->ref_score)))
            return false;
        if (!window_fits(&d->o, d->ref)) return false;
    }
    return true;
}

static bool derive_make(derive_run *d) {
    // 2. make the file (a --target-size recipe plans its types first)
    if (d->o.target_size && !sized_plan(d->self, &d->o, parent_bytes(d->o.parent), &d->sz)) return false;
    const char *a[32];
    int n = 0;
    a[n++] = "-m"; a[n++] = d->o.parent; a[n++] = "--rewrite"; a[n++] = d->o.out;
    for (int k = 0; k < N_RECIPE; k++)
        if (d->o.recipe[k]) { a[n++] = RECIPE[k].flag; a[n++] = d->o.recipe[k]; }
    if (d->o.target_size) { a[n++] = "--type-plan"; a[n++] = d->sz.plan; }
    if (d->o.type_plan_strict) a[n++] = "--type-plan-strict";
    if (d->o.threads) { a[n++] = "-t"; a[n++] = d->o.threads; }
    a[n] = NULL;
    int rc = run_self(d->self, a);
    if (rc != 0) {
        fprintf(stderr, "error: runner derive: the rewrite failed (exit %d)\n", rc);
        // nothing was made, so nothing is left beside OUT: the parent's
        // score was only the measurement's other half
        plat_remove(d->ref_score);
        return false;
    }
    return true;
}

static bool gold_emit_ref_manifest(const derive_opts *o, const char *script,
                                   bool force_bos, const char *manifest_out) {
    char s[16], t[16], c[16];
    snprintf(s, sizeof s, "%d", o->start);
    snprintf(t, sizeof t, "%d", o->stride);
    snprintf(c, sizeof c, "%d", o->count);
    const char *a[44];
    int n = 0;
    a[n++] = gold_python(); a[n++] = script; a[n++] = "--hf"; a[n++] = o->reference_hf;
    a[n++] = "--corpus"; a[n++] = o->corpus;
    a[n++] = "--min-prefix"; a[n++] = s; a[n++] = "--stride"; a[n++] = t;
    a[n++] = "--max-positions"; a[n++] = c;
    a[n++] = "--emit-ref-manifest"; a[n++] = manifest_out;
    if (o->base_model) { a[n++] = "--repo-a"; a[n++] = o->base_model; }
    if (o->threads) { a[n++] = "--threads"; a[n++] = o->threads; }
    if (force_bos) a[n++] = "--force-bos";
    for (int i = 0; i < o->n_ref_args; i++) a[n++] = o->ref_args[i];
    a[n] = NULL;
    int rc = plat_spawn_wait(a);
    if (rc != 0) {
        fprintf(stderr, "error: the publisher reference manifest run failed (exit %d)\n", rc);
        return false;
    }
    return true;
}

static bool derive_measure_file(derive_run *d) {
    // 3. measure it
    const char *score_ref_path = d->o.reference_logits;
    if (d->o.reference_hf && d->o.full_vocab_kl) {
        gguf_file gh;
        if (!gguf_open_header(&gh, d->o.out)) {
            fprintf(stderr, "error: cannot read header of %s\n", d->o.out);
            return false;
        }
        tokenizer tok;
        memset(&tok, 0, sizeof tok);
        bool tok_ok = tokenizer_init(&tok, &gh);
        bool force_bos = tok_ok && tok.add_bos && tok.bos_id >= 0;
        if (tok_ok) tokenizer_free(&tok);
        gguf_close(&gh);
        if (!tok_ok) {
            fprintf(stderr, "error: cannot load tokenizer of %s\n", d->o.out);
            return false;
        }
        if (!gold_emit_ref_manifest(&d->o, d->gold_script, force_bos, d->emit_manifest))
            return false;
        char why[512] = "";
        if (!ref_logits_load_manifest(d->emit_manifest, true, &d->ref_man, why, sizeof why)) {
            fprintf(stderr, "error: emitted reference manifest: %s\n", why);
            return false;
        }
        d->have_ref_man = true;
        if (!ref_logits_covers_window(&d->ref_man, d->o.start, d->o.stride, d->o.count, why, sizeof why)) {
            fprintf(stderr, "error: emitted reference manifest: %s\n", why);
            return false;
        }
        score_ref_path = d->emit_manifest;
    }
    if (d->o.ram_cap > 0) {
        long long ob = file_bytes(d->o.out);
        long long extra = d->have_ref_man ? (long long)d->ref_man.n_vocab * 4LL : 0LL;
        if (ob > 0 && ob + extra > d->o.ram_cap) {
            fprintf(stderr, "error: --ram-cap %lld exceeded before scoring (%s is %lld bytes + %lld bytes ref buffer)\n",
                    d->o.ram_cap, d->o.out, ob, extra);
            return false;
        }
    }
    int score_tokens = (d->have_ref_man && d->ref_man.n_tokens < d->n_tokens)
                     ? d->ref_man.n_tokens : d->n_tokens;
    if (!score(d->self, &d->o, d->o.out, d->file_score, score_tokens, score_ref_path) ||
        !(d->run = read_json(d->file_score)))
        return false;
    if (d->o.reference_logits || (d->o.reference_hf && d->o.full_vocab_kl)) {
        if (!window_fits(&d->o, d->run)) {
            plat_remove(d->o.out);
            plat_remove(d->quant_rec);
            return false;
        }
        if (!logits_measure(&d->o, &d->ref_man, d->run, d->gold_out, &d->m))
            return false;
    } else if (d->o.reference_hf) {
        if (!window_fits(&d->o, d->run)) {
            plat_remove(d->o.out);
            plat_remove(d->quant_rec);
            return false;
        }
        int n_spec = 0;
        if (!opt_nonneg_int(d->run, "n_special", 1 << 20, &n_spec) ||
            !gold_measure(&d->o, d->gold_script, d->file_score, n_spec,
                          d->gold_out, &d->m))
            return false;
    } else if (!compare_scores(&d->o, d->ref, d->run, &d->m)) {
        return false;
    }
    jv_free(d->ref);
    jv_free(d->run);
    d->ref = d->run = NULL;
    return true;
}

static bool derive_record(derive_run *d) {
    // 4. the record
    char fsha[65];
    if ((!d->task && !parent_identity(d)) || !envelope_file_sha256(d->o.out, fsha)) {
        fprintf(stderr, "error: cannot hash the parent or the file\n");
        return false;
    }
    long long pbytes = parent_bytes(d->o.parent), fbytes = file_bytes(d->o.out);
    bool publisher = d->o.reference_hf != NULL || d->o.reference_logits != NULL;
    bool eligible = (d->o.reference_hf && !d->o.full_vocab_kl) ||
                    (d->have_ref_man && logits_eligible(&d->ref_man, d->m.qualified));
    int verdict = bar_verdict(d->m.mean_kld, d->m.mq_top1_pct, &d->m.ci);
    sb_lit(&d->r, "{\"schema_version\":\"xyntetik.runner.derive.v1\",\"runner_version\":");
    sb_str(&d->r, RUNNER_VERSION);
    sb_lit(&d->r, ",\"reference_kind\":");
    sb_str(&d->r, eligible ? "publisher-float32" : publisher ? "pinned-logits" : "parent-file");
    sb_lit(&d->r, ",\"reference\":{");
    if (d->o.reference_hf && !d->o.full_vocab_kl) {
        sb_lit(&d->r, "\"hf\":"); put_dir_name(&d->r, d->o.reference_hf);
        put_kl(&d->r, TOP_KL, true);
        sb_fmt(&d->r, ",\"reference_sha256\":\"%s\",\"window_sha256\":\"%s\"",
               d->m.reference_sha, d->m.window_sha);
        sb_lit(&d->r, ",\"class\":"); sb_str(&d->r, d->m.reference_class);
        sb_lit(&d->r, ",\"dtype\":"); sb_str(&d->r, d->m.reference_dtype);
        sb_lit(&d->r, ",\"script\":\"scripts/gold-logits.py\",\"args\":[");
        for (int i = 0; i < d->o.n_ref_args; i++) {
            if (i) sb_lit(&d->r, ",");
            sb_str(&d->r, d->o.ref_args[i]);
        }
        sb_lit(&d->r, "]");
    } else if (d->o.reference_logits || (d->o.reference_hf && d->o.full_vocab_kl)) {
        const char *man_path = d->o.reference_logits ? d->o.reference_logits : d->emit_manifest;
        if (d->o.reference_hf) {
            sb_lit(&d->r, "\"hf\":"); put_dir_name(&d->r, d->o.reference_hf);
            sb_lit(&d->r, ",");
        }
        sb_lit(&d->r, "\"logits_manifest\":"); sb_str(&d->r, plat_path_base(man_path));
        sb_fmt(&d->r, ",\"manifest_sha256\":\"%s\"", d->ref_man.manifest_sha256);
        sb_lit(&d->r, ",\"logits_file\":"); sb_str(&d->r, plat_path_base(d->ref_man.logits_path));
        sb_fmt(&d->r, ",\"logits_sha256\":\"%s\"", d->ref_man.logits_sha256);
        sb_lit(&d->r, ",\"logits_format\":"); sb_str(&d->r, d->ref_man.logits_format);
        char method[40];
        ref_logits_method(&d->ref_man, method);
        put_kl(&d->r, method, eligible);
        sb_lit(&d->r, ",\"class\":"); sb_str(&d->r, d->m.reference_class);
        sb_lit(&d->r, ",\"dtype\":"); sb_str(&d->r, d->m.reference_dtype);
        sb_lit(&d->r, ",\"repo\":"); sb_str(&d->r, d->ref_man.ref_repo);
        sb_lit(&d->r, ",\"revision\":"); sb_str(&d->r, d->ref_man.ref_revision);
        sb_lit(&d->r, ",\"producer\":"); sb_str(&d->r, d->ref_man.ref_producer);
        sb_lit(&d->r, ",\"producer_mode\":"); sb_str(&d->r, d->ref_man.ref_producer_mode);
        sb_lit(&d->r, ",\"weights_sha256\":"); sb_str(&d->r, d->ref_man.ref_weights_sha256);
        if (d->o.reference_hf) {
            sb_lit(&d->r, ",\"script\":\"scripts/gold-logits.py\",\"args\":[");
            for (int i = 0; i < d->o.n_ref_args; i++) {
                if (i) sb_lit(&d->r, ",");
                sb_str(&d->r, d->o.ref_args[i]);
            }
            sb_lit(&d->r, "]");
        }
    } else {
        sb_lit(&d->r, "\"file\":"); sb_str(&d->r, plat_path_base(d->o.parent));
        sb_fmt(&d->r, ",\"sha256\":\"%s\",\"arithmetic\":\"runner, %s\",\"backend\":",
               d->parent_sha, d->m.backend);
        sb_str(&d->r, d->m.backend);
    }
    if (!publisher) put_kl(&d->r, TOP_KL, false);
    sb_lit(&d->r, "},\"comparisons\":[");
    for (int i = 0; i < d->o.n_compares; i++) {
        if (i) sb_lit(&d->r, ",");
        if (!compare_json(d->gold_out, d->o.compares[i], &d->r)) return false;
    }
    sb_lit(&d->r, "],\"credits\":[");
    for (int i = 0; i < d->o.n_credits; i++) {
        if (i) sb_lit(&d->r, ",");
        sb_str(&d->r, d->o.credits[i]);
    }
    sb_lit(&d->r, "],\"command\":");
    put_command(&d->cmd, &d->o);
    sb_put(&d->cmd, "", 1);
    sb_str(&d->r, d->cmd.failed ? NULL : d->cmd.s);
    sb_lit(&d->r, ",\"recipe\":{");
    bool first = true;
    for (int k = 0; k < N_RECIPE; k++) {
        if (!d->o.recipe[k]) continue;
        if (RECIPE[k].file) {
            put_file(&d->r, RECIPE[k].key, d->o.recipe[k], !first);
        } else {
            sb_fmt(&d->r, "%s\"%s\":", first ? "" : ",", RECIPE[k].key);
            sb_str(&d->r, d->o.recipe[k]);
        }
        first = false;
    }
    if (d->o.type_plan_strict) {
        sb_fmt(&d->r, "%s\"type_plan_strict\":true", first ? "" : ",");
        first = false;
    }
    if (d->o.protect_spine) {
        sb_fmt(&d->r, "%s\"protect_spine\":true", first ? "" : ",");
        if (d->o.target_size)
            sb_fmt(&d->r, ",\"protected_spine_tensors\":%d,\"protected_spine_bytes\":%lld",
                   d->sz.n_protected_spine, d->sz.protected_spine_bytes);
        first = false;
    }
    if (quantize_kquant_refine_on()) {
        sb_fmt(&d->r, "%s\"kquant_refine\":true", first ? "" : ",");
        first = false;
    }
    if (quantize_nvfp4_imatrix_on()) {
        sb_fmt(&d->r, "%s\"nvfp4_imatrix\":true", first ? "" : ",");
        first = false;
    }
    if (d->o.target_size) {
        sb_fmt(&d->r, "%s\"target_size\":%lld,\"high\":", first ? "" : ",", d->o.target_size);
        sb_str(&d->r, d->o.high);
        sb_lit(&d->r, ",\"low\":"); sb_str(&d->r, d->o.low);
        sb_lit(&d->r, ",\"match\":"); sb_str(&d->r, d->o.match ? d->o.match : "");
        sb_lit(&d->r, ",\"group\":"); sb_str(&d->r, d->o.group_tensor ? "tensor" : "block");
        put_file(&d->r, "quant_error", d->sz.report, true);
        put_file(&d->r, "type_plan", d->sz.plan, true);
        sb_fmt(&d->r, ",\"save_bytes\":%lld,\"demoted\":[", d->sz.save_bytes);
        for (int k = 0; k < d->sz.n_demoted; k++) {
            if (k) sb_lit(&d->r, ",");
            sb_str(&d->r, d->sz.demoted[k]);
        }
        sb_lit(&d->r, "]");
        if (d->o.recipe[2]) {
            // the candidates the imatrix had no entry for, held at the top rung (R4.34.2)
            sb_lit(&d->r, ",\"held\":[");
            for (int k = 0; k < d->sz.n_held; k++) {
                if (k) sb_lit(&d->r, ",");
                sb_str(&d->r, d->sz.held[k]);
            }
            sb_lit(&d->r, "],\"held_at\":");
            sb_str(&d->r, d->o.rungs[0]);
            sb_fmt(&d->r, ",\"held_bytes\":%lld", d->sz.held_bytes);
        }
        if (d->o.n_rungs > 2) {
            // the ladder, where each demoted group ended, and the rungs it jumped
            sb_lit(&d->r, ",\"ladder\":[");
            for (int k = 0; k < d->o.n_rungs; k++) {
                if (k) sb_lit(&d->r, ",");
                sb_str(&d->r, d->o.rungs[k]);
            }
            sb_lit(&d->r, "],\"demoted_to\":{");
            for (int k = 0; k < d->sz.n_demoted; k++) {
                if (k) sb_lit(&d->r, ",");
                sb_str(&d->r, d->sz.demoted[k]);
                sb_lit(&d->r, ":");
                sb_str(&d->r, d->sz.demoted_to[k]);
            }
            sb_fmt(&d->r, "},\"skipped_rungs\":%d,\"skipped\":", d->sz.n_skipped);
            sb_str(&d->r, d->sz.skipped ? d->sz.skipped : "");
        }
    }
    sb_lit(&d->r, "},\"parent\":");
    sb_put(&d->r, d->identity.s, d->identity.n);
    sb_lit(&d->r, ",\"license\":");
    sb_str(&d->r, d->pm.license);
    sb_lit(&d->r, ",\"license_source\":");
    sb_str(&d->r, d->pm.license_given ? "--license" : "general.license");
    sb_lit(&d->r, ",\"base_model_repo\":");
    sb_str(&d->r, d->o.base_model ? d->o.base_model : *d->pm.repo ? d->pm.repo : NULL);
    sb_fmt(&d->r, ",\"file_type\":%d,\"name\":", d->pm.file_type);
    sb_str(&d->r, *d->pm.name ? d->pm.name : NULL);
    sb_lit(&d->r, "},\"file\":{\"path\":"); sb_str(&d->r, plat_path_base(d->o.out));
    sb_fmt(&d->r, ",\"sha256\":\"%s\",\"bytes\":%lld", fsha, fbytes);
    put_file(&d->r, "record", d->quant_rec, true);
    // The written file, not the requested plan, is the source of truth.
    gguf_file written;
    if (!gguf_open_header(&written, d->o.out)) return false;
    sb_lit(&d->r, ",\"tensor_types\":{");
    for (uint64_t i = 0; i < written.n_tensors; i++) {
        const gguf_tensor *t = &written.tensors[i];
        if (i) sb_lit(&d->r, ",");
        sb_str(&d->r, t->name);
        sb_lit(&d->r, ":");
        sb_str(&d->r, ggml_type_name(t->type));
    }
    sb_lit(&d->r, "}");
    gguf_close(&written);
    sb_lit(&d->r, "}");
    if (d->task && !derive_task_write(d->task, d->o.out, &d->r)) return false;
    sb_lit(&d->r, ",\"measurement\":{");
    put_file(&d->r, "corpus", d->o.corpus, false);
    sb_fmt(&d->r, ",\"positions\":%d,\"window\":{\"start\":%d,\"stride\":%d,\"count\":%d}",
           d->m.positions, d->o.start, d->o.stride, d->o.count);
    sb_lit(&d->r, ",\"mean_kld\":"); sb_numj(&d->r, d->m.mean_kld);
    sb_lit(&d->r, ",\"median_kld\":"); if (d->m.have_median) sb_numj(&d->r, d->m.median_kld); else sb_lit(&d->r, "null");
    sb_lit(&d->r, ",\"max_kld\":"); sb_numj(&d->r, d->m.max_kld);
    sb_lit(&d->r, ",\"top1_agreement_pct\":"); sb_numj(&d->r, d->m.top1_pct);
    sb_lit(&d->r, ",\"margin_qualified_positions\":");
    if (d->m.have_qualified) sb_fmt(&d->r, "%d", d->m.qualified); else sb_lit(&d->r, "null");
    sb_lit(&d->r, ",\"margin_qualified_top1_pct\":"); sb_numj(&d->r, d->m.mq_top1_pct);
    put_file(&d->r, "reference_score", publisher ? d->gold_out : d->ref_score, true);
    put_file(&d->r, "file_score", d->file_score, true);
    sb_lit(&d->r, ",\"bar\":");
    if (eligible) {
        // `passes` is true for a pass alone: a reader of the older field never
        // takes "not decided" for a pass
        const bar_ci *ci = &d->m.ci;
        sb_fmt(&d->r, "{\"max_mean_kld\":%g,\"min_margin_qualified_top1_pct\":%g,\"passes\":%s,"
               "\"verdict\":\"%s\",\"mean_kld_ci95\":", BAR_MEAN_KLD, BAR_MQ_TOP1,
               verdict == BAR_PASS ? "true" : "false", bar_verdict_name(verdict));
        if (ci->have) {
            sb_lit(&d->r, "["); sb_numj(&d->r, ci->kld_lo);
            sb_lit(&d->r, ","); sb_numj(&d->r, ci->kld_hi); sb_lit(&d->r, "]");
        } else sb_lit(&d->r, "null");
        sb_lit(&d->r, ",\"margin_qualified_top1_ci95\":");
        if (ci->have && ci->have_mq) {
            sb_lit(&d->r, "["); sb_numj(&d->r, ci->mq_lo);
            sb_lit(&d->r, ","); sb_numj(&d->r, ci->mq_hi); sb_lit(&d->r, "]");
        } else sb_lit(&d->r, "null");
        sb_lit(&d->r, ",\"bootstrap\":");
        if (ci->have)
            sb_fmt(&d->r, "{\"method\":\"circular block\",\"block\":%d,\"seed\":%d,\"resamples\":%d}",
                   ci->block, BOOT_SEED, BOOT_RESAMPLES);
        else sb_lit(&d->r, "null");
        sb_lit(&d->r, "}");
    } else {
        sb_lit(&d->r, "null");   // no bar verdict against the parent file
    }
    sb_lit(&d->r, "}}\n");
    if (!write_text(d->rec_path, &d->r)) return false;

    // 5. the card, written from the record just written: the record is the
    //    one source, and --card-from rewrites a card from it alone
    if (!card_from_record(d->rec_path, d->card_path, NULL, NULL, 0, NULL, 0)) return false;

    char called[96] = "";
    if (eligible && verdict == BAR_NOT_DECIDED)
        snprintf(called, sizeof called, " (the bar is not decided at %d positions)", d->m.positions);
    else if (eligible)
        snprintf(called, sizeof called, "%s", verdict == BAR_PASS ? " (passes the bar)" : " (fails the bar)");
    printf("derive: %s (%lld bytes, %.1f%% of the parent); mean KLD %.4f, top-1 %.2f%% "
           "against the %s%s; record %s, card %s\n",
           d->o.out, fbytes, pbytes > 0 ? 100.0 * (double)fbytes / (double)pbytes : 0.0,
           d->m.mean_kld, d->m.top1_pct, eligible ? "publisher's float32 model" : publisher ? "pinned logits" : "parent file",
           called,
           d->rec_path, d->card_path);
    return true;
}

// Everything the run owns, on every path. A derive has some twenty refusals
// after its first allocation and used to free only on success (R6.68.23).
static void derive_release(derive_run *d) {
    free(d->identity.s);
    derive_task_free(d->task);
    jv_free(d->ref); jv_free(d->run);
    free(d->r.s); free(d->cmd.s);
    // sized_plan's result: its two paths, the demoted groups' names, the
    // rung list and the held tensors' names are all this run's to free
    free(d->sz.report); free(d->sz.plan);
    for (int k = 0; k < d->sz.n_demoted; k++) free(d->sz.demoted[k]);
    free(d->sz.demoted); free((void *)d->sz.demoted_to); free(d->sz.skipped);
    for (int k = 0; k < d->sz.n_held; k++) free(d->sz.held[k]);
    free(d->sz.held);
    // gold_measure's two strings (strdup'd; const in the struct for readers)
    free((void *)d->m.reference_class); free((void *)d->m.reference_dtype);
    free(d->dir); free(d->self); free(d->default_corpus); free(d->gold_script);
    free(d->quant_rec); free(d->ref_score); free(d->file_score); free(d->gold_out);
    free(d->emit_manifest); free(d->rec_path); free(d->card_path);
    if (d->have_ref_man) ref_logits_manifest_free(&d->ref_man);
}

int derive_main(int argc, char **argv) {
    f16_init();
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--card-from")) return card_only(argc, argv);
    derive_run d;
    memset(&d, 0, sizeof d);
    int rc = parse_args(argc, argv, &d.o);
    if (rc >= 0) return rc;
    if (nemochonk_derive_is_checkpoint(d.o.parent)) {
        if (d.o.task) {
            fprintf(stderr, "error: --task needs a GGUF parent\n");
            return 1;
        }
        int dq = T_Q8_0;
        if (d.o.recipe[0]) {
            dq = quantize_type_from_name(d.o.recipe[0]);
            if (dq < 0) {
                fprintf(stderr, "error: unknown --quant type '%s'\n", d.o.recipe[0]);
                return 1;
            }
        }
        int gq = T_BF16;
        if (d.o.gate_quant) {
            gq = quantize_type_from_name(d.o.gate_quant);
            if (gq < 0) {
                fprintf(stderr, "error: unknown --gate-quant type '%s'\n", d.o.gate_quant);
                return 1;
            }
        }
        int eq = 0;
        if (d.o.embd_quant) {
            eq = quantize_type_from_name(d.o.embd_quant);
            if (eq < 0) {
                fprintf(stderr, "error: unknown --embd-quant type '%s'\n", d.o.embd_quant);
                return 1;
            }
        }
        int wq = T_MXFP4;
        if (d.o.warm_quant) {
            wq = !strcmp(d.o.warm_quant, "iq3_s") ? T_IQ3_S
               : quantize_type_from_name(d.o.warm_quant);
            if (wq < 0) {
                fprintf(stderr, "error: unknown --warm-quant type '%s'\n", d.o.warm_quant);
                return 1;
            }
        }
        nemochonk_derive_opts nco = {
            .src_path = d.o.parent,
            .out_path = d.o.out,
            .hot_profile_path = d.o.hot_profile,
            .license = d.o.license,
            .base_model = d.o.base_model,
            .dense_quant = dq,
            .embd_quant = eq,
            .gate_quant = gq,
            .warm_quant = wq,
            .hot_experts = d.o.hot_experts_given ? d.o.hot_experts : -1,
            .n_threads = d.o.threads ? atoi(d.o.threads) : 0,
            .no_mtp = d.o.no_mtp,
            .protect_spine = d.o.protect_spine,
        };
        return nemochonk_derive_ingest(&nco);
    }
    if (kimi_derive_is_checkpoint(d.o.parent)) {
        if (d.o.task) {
            fprintf(stderr, "error: --task needs a GGUF parent\n");
            return 1;
        }
        int dq = 0;
        if (d.o.recipe[0]) {
            bool is_mmproj_out = false;
            if (d.o.out) {
                const char *ob = plat_path_base(d.o.out);
                for (const char *p = ob; p && *p; p++) {
                    if ((p[0] == 'm' || p[0] == 'M') && (p[1] == 'm' || p[1] == 'M') &&
                        (p[2] == 'p' || p[2] == 'P') && (p[3] == 'r' || p[3] == 'R') &&
                        (p[4] == 'o' || p[4] == 'O') && (p[5] == 'j' || p[5] == 'J')) {
                        is_mmproj_out = true;
                        break;
                    }
                }
            }
            if (is_mmproj_out && (!strcmp(d.o.recipe[0], "f32") || !strcmp(d.o.recipe[0], "F32"))) {
                dq = T_F32;
            } else {
                dq = quantize_type_from_name(d.o.recipe[0]);
                if (dq < 0) {
                    fprintf(stderr, "error: unknown --quant type '%s'\n", d.o.recipe[0]);
                    return 1;
                }
            }
        }
        int gq = T_Q8_0;
        if (d.o.gate_quant) {
            gq = quantize_type_from_name(d.o.gate_quant);
            if (gq < 0) {
                fprintf(stderr, "error: unknown --gate-quant type '%s'\n", d.o.gate_quant);
                return 1;
            }
        }
        int eq = 0;
        if (d.o.embd_quant) {
            eq = quantize_type_from_name(d.o.embd_quant);
            if (eq < 0) {
                fprintf(stderr, "error: unknown --embd-quant type '%s'\n", d.o.embd_quant);
                return 1;
            }
        }
        int wq = T_IQ3_XXS;
        bool cold_rans = false;
        // Opt-in rANS cold-capsule toggle; removed once `+rans` suffix on `--warm-quant`
        // is the sole foundry spelling.
        const char *env_rans = getenv("RUNNER_KIMI_COLD_RANS");
        if (env_rans && *env_rans && strcmp(env_rans, "0") != 0) cold_rans = true;
        if (d.o.warm_quant) {
            char wbuf[64];
            snprintf(wbuf, sizeof(wbuf), "%s", d.o.warm_quant);
            size_t wlen = strlen(wbuf);
            if (wlen > 5 && (!strcmp(wbuf + wlen - 5, "_rans") || !strcmp(wbuf + wlen - 5, "+rans"))) {
                wbuf[wlen - 5] = '\0';
                cold_rans = true;
            }
            wq = (!strcmp(wbuf, "dual_e8") || !strcmp(wbuf, "e8"))
               ? KIMI_EXP_DUAL_E8
               : quantize_type_from_name(wbuf);
            if (wq < 0) {
                fprintf(stderr, "error: unknown --warm-quant type '%s'\n", d.o.warm_quant);
                return 1;
            }
        }
        kimi_derive_opts kmo = {
            .src_path = d.o.parent,
            .out_path = d.o.out,
            .hot_profile_path = d.o.hot_profile,
            .license = d.o.license,
            .base_model = d.o.base_model,
            .dense_quant = dq,
            .embd_quant = eq,
            .gate_quant = gq,
            .warm_quant = wq,
            .hot_experts = d.o.hot_experts_given ? d.o.hot_experts : -1,
            .n_threads = d.o.threads ? atoi(d.o.threads) : 0,
            .no_dspark = d.o.no_mtp,
            .cold_rans = cold_rans,
            .protect_spine = d.o.protect_spine,
            .dense_quant_given = d.o.recipe[0] != NULL,
        };
        return kimi_derive_ingest(&kmo);
    }
    bool ok = derive_setup(&d) && derive_reference(&d) && derive_make(&d) &&
              derive_measure_file(&d) && derive_record(&d);
    derive_release(&d);
    return ok ? 0 : 1;
}
