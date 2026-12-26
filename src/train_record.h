// Provenance record parsing, replay pre-flight, and unlearning splitter for
// xyntetik.runner.train.v1 records (`runner attest replay`, `runner attest unlearn`,
// and `runner --unlearn`).
#ifndef RUNNER_TRAIN_RECORD_H
#define RUNNER_TRAIN_RECORD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "json.h"

#define TRAIN_RECORD_MAX_BYTES (16u * 1024u * 1024u)

#define TRAIN_ADAM_BETA1 0.9
#define TRAIN_ADAM_BETA2 0.999
#define TRAIN_ADAM_EPS   1e-8
#define TRAIN_ADAM_WD    0.01

// R6.137: room for the longest cause line: two escaped sides (63 bytes of
// libc and 127 of version each, plus their labels) and the longest branch
// (portable, quoting all three C-library reasons), with margin. A longer line
// would end with "..." rather than be cut silently.
#define TRAIN_PLATFORM_LINE_CAP 1024

typedef struct {
    // R6.137: the C library line beside the verdict (train_record_platform_cause):
    // empty when record and host agree; escaped, so it prints as it is. Printed
    // beside a mismatch (never a gate); on VERIFIED, a stderr note only when the
    // two identities are both known and differ.
    char  platform_line[TRAIN_PLATFORM_LINE_CAP];
    int   platform_verdict;   // train_platform_verdict
    bool  is_full, want_t3_exact;
    int   want_ctx, want_eot_id, want_resumed_at;
    float want_alpha;
    char  want_out_path[512];
    char  want_out_sha[65];
    bool  has_images_sha;
    char  want_images_sha[65];
    char  base_path[4096];
    char  mmproj_path[4096];
    char  vision_lora_mode[16];
    char  data_path[4096];
    char  from_path[4096];
    char  teacher_dir[4096];
    char  eval_specs[8][8256];
    char  kill_metric[128];
    char  tmp_out[4096];
    // R17.9 step 4, attest replay --segment A..B: the record's checkpoints,
    // checked against its chain, the step-A files beside it, and the segment
    bool  segment;
    int   seg_a, seg_b, seg_every, seg_n;
    char  seg_start[4096];
    struct { int step; long long cursor; char adapter[65], optim[65]; } seg_ck[256];
} cli_replay;

typedef struct {
    const char *runner_version;
    const char *build_flavor;
    const char *build_commit;
    bool        build_dirty;
    char      **environ_list;
} train_record_host;

typedef struct {
    const char *model_path;
    const char *mmproj_path, *vision_lora_mode;
    const char *train_path, *train_out, *dpo_path;
    const char *train_teacher, *lora_path, *train_resume;
    const char *trust_key, *sign_key, *stop_file, *train_lp_path;
    const char *replay_train, *replay_data;
    const char *replay_segment;   // attest replay --segment A..B (R17.9 step 4)
    int         replay_stop_at;   // the step a segment replay stops after
    const char *unlearn_parent, *unlearn_drop, *unlearn_audit;
    const char *unlearn_parent_data, *unlearn_dropped, *unlearn_retained;
    int         unlearn_count, unlearn_distinct;
    bool        allow_same_binary, no_bos, train_eot, train_kv_f32;
    bool        train_full, train_gpu, seed_given;
    size_t      train_gpu_budget;
    int         lora_rank, train_steps, train_ctx, replay_resumed_at;
    int         save_every, lr_schedule, lr_warmup, train_batch;
    int         n_eval, kill_at;
    uint64_t    seed;
    float       lora_scale, train_lr, dpo_beta, weight_decay, lr_floor, kill_min_rel;
    const char *eval_spec[8];
    const char *kill_metric;
    struct {
        bool  kv_f32;
        float rope_base, rope_scale, yarn_factor;
    } mp;
} train_record_opts;

bool train_env_counts(const char *name, size_t n);
// R17.9 step 4b: a record's segments for attest replay --sample (bounds[0] = 0, then each checkpoint step)
bool train_record_sample_plan(const train_record_host *host, const train_record_opts *o, int *bounds, int cap,
                               int *m, char head[65], int *rc);
// R6.137: the host's C library identity, for the record's platform object and
// the replay's cause line. "glibc" and the running binary's glibc version on
// glibc, else "unknown" (nothing guessed).
void train_record_host_platform(char *libc, size_t libc_cap, char *version, size_t version_cap);
// R6.137: the platform object as JSON: `"platform":{"libc":"<libc>"}` with
// `,"libc_version":"<version>"` when version names one. The libc string is
// closed unconditionally, whatever the version is; a caller writes the rest of
// the record before and after it.
void train_record_platform_json(sbuf *rec, const char *libc, const char *version);
// R6.137: the determinism reasons that name a C-library call. ONE table keyed by
// this enum: train_determinism writes these strings into a record, and the
// replay's cause line recognizes them, by exact text, in a record's reasons.
typedef enum {
    TRAIN_CLIB_DPO,          // objective dpo: exp and log1p
    TRAIN_CLIB_KL_TEACHER,   // objective kl-to-teacher: exp and log
    TRAIN_CLIB_RECURRENT,    // recurrent layers: log1pf and erff
    TRAIN_CLIB_COUNT
} train_clib_reason;
// The reason text for r, as it is recorded; NULL out of range.
const char *train_record_c_library_reason(train_clib_reason r);
// Whether a recorded reason is one of the table's entries.
bool train_record_reason_names_c_library(const char *reason);
// R6.137: the C library verdict of a record against a host. An identity is known
// when it names a C library other than "unknown"; "unknown" (or no platform) is
// not recorded, and a difference is inferred only when both identities are known
// (and, for the version, both versions). The host's facts are parameters so a
// test can stand in for any host.
typedef enum {
    TRAIN_PLATFORM_SAME,          // both known and equal: no line
    TRAIN_PLATFORM_DIFFERS,       // both known, name or version differs
    TRAIN_PLATFORM_NOT_RECORDED,  // either side (or a version to compare) unknown
} train_platform_verdict;
// Writes the line beside the verdict into out (escaped; empty for SAME).
train_platform_verdict train_record_platform_cause(jv *rec, const char *host_libc, const char *host_version,
                                                   char *out, size_t cap);
bool train_env_is_secret(const char *name, size_t n);
bool train_record_num(jv *obj, const char *key, double min, double max, double *out);
bool train_record_int(jv *obj, const char *key, int min, int max, int *out);
bool train_record_jv_same(const jv *a, const jv *b);
bool train_record_unlearn_split(const char *data1, const char *drop, sbuf *kept, int *count,
                                int *distinct, char *why, size_t cap);
bool train_record_fail(int *rc, const char *field, const char *want, const char *got);
bool train_record_prepare(const train_record_host *host, train_record_opts *o, cli_replay *rp, int *rc);

#endif
