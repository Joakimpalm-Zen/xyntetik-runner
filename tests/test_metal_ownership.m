#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <malloc/malloc.h>

#include "../src/metal.m"

int ggml_block_size(int type) {
    (void)type;
    abort();
}

size_t ggml_type_size(int type) {
    (void)type;
    abort();
}

const char *ggml_type_name(int type) {
    (void)type;
    return "test type";
}

void dequant_row(int type, const void *src, float *dst, int n) {
    (void)type; (void)src; (void)dst; (void)n;
    abort();
}

void q8_quant_row(const float *src, void *dst, int n) {
    (void)src; (void)dst; (void)n;
    abort();
}

uint64_t gguf_mapped_size(const gguf_file *g) {
    (void)g;
    abort();
}

uint32_t gguf_map_count(const gguf_file *g) {
    (void)g;
    abort();
}

void *gguf_map_part(const gguf_file *g, uint32_t i, size_t *size) {
    (void)g; (void)i; (void)size;
    abort();
}

int gpu_plan_prefix(const uint64_t *cost, int n, int cap, uint64_t budget,
                    uint64_t *used) {
    (void)cost; (void)n; (void)cap; (void)budget; (void)used;
    abort();
}

void model_ple_prepass(model_t *m, const int32_t *tokens, int n,
                       const float *x, float *out, float *scratch) {
    (void)m; (void)tokens; (void)n; (void)x; (void)out; (void)scratch;
    abort();
}

bool model_lora_slot(const model_t *m, int layer, int slot,
                     const float **a, const float **b, int *rank,
                     float *scale, int *n_in, int *n_out) {
    (void)m; (void)layer; (void)slot; (void)a; (void)b; (void)rank;
    (void)scale; (void)n_in; (void)n_out;
    return false;   // no adapter in this fixture
}

void model_embd_transform(const model_t *m, float *row) {
    (void)m; (void)row;
    abort();
}

float model_attn_scale(const model_t *m, int l) {
    (void)m; (void)l;
    abort();   // the fixture has no layers, so attention is never reached
}

bool model_test_mtp_head_fail(void) {
    abort();   // the ownership fixture has no draft head
}

bool model_moe_replay_on(void) {
    return false;   // no RUNNER_MOE_REPLAY in this fixture
}

bool model_qsa_replay_on(void) {
    return false;
}

bool model_qsa_trace_on(void) {
    return false;
}

void model_ple4_gather_rows(model_t *m, const int32_t *tokens, int n, int pos, float *out) {
    (void)m; (void)tokens; (void)n; (void)pos; (void)out;
    abort();
}

int *model_moe_replay_table(int n_layer, int used, int *npos) {
    (void)n_layer; (void)used; (void)npos;
    abort();
}

void model_moe_replay_count(unsigned long forced, unsigned long differed,
                            unsigned long missing) {
    (void)forced; (void)differed; (void)missing;
    abort();
}

bool model_spec_verify_ok(const model_t *m) {
    (void)m;
    return false;
}

bool model_inkling2_verify_enabled(const model_t *m) {
    (void)m;
    return false;
}

bool model_inkling2_verify_enable(model_t *m) {
    (void)m;
    return false;
}

bool model_inkling2_dflash_bind(model_t *m, void **gpu_out, void **kv_out,
                                int *n_app_out, int *vocab_full_out, float *eps_out) {
    (void)m; (void)gpu_out; (void)kv_out;
    (void)n_app_out; (void)vocab_full_out; (void)eps_out;
    return false;
}

bool model_inkling2_dflash_embed(const model_t *m, int32_t id, float *dst) {
    (void)m; (void)id; (void)dst;
    return false;
}

// Every per-layer buffer table gpu_init() allocates must come back.
//
// gpu_release_state keeps THREE hand-written rosters of the same set — the
// element-release loop, the array-free list, and gpu_init's calloc block — and
// nothing links them. g->ppn was in two of the three: released element-wise,
// never freed, so every Metal model load leaked its pointer array for the
// process lifetime.
//
// A private malloc zone makes that countable without touching the allocator
// metal.m uses: free() dispatches to the owning zone, so gpu_free() releases
// these through the ordinary path while malloc_zone_statistics() sees only
// this test's blocks. n_layer is 0, so the element loop never dereferences the
// (empty) tables and what is under test is purely the array ownership.
static void check_layer_tables_freed(void) {
    malloc_zone_t *z = malloc_create_zone(0, 0);
    assert(z);
    malloc_statistics_t st;
    malloc_zone_statistics(z, &st);
    assert(st.blocks_in_use == 0);

    model_t lm = {0};
    gpu_t *lg = malloc_zone_calloc(z, 1, sizeof(*lg));
    assert(lg);
    id<MTLBuffer> **tables[] = {
        &lg->attn_norm, &lg->ffn_norm, &lg->bq, &lg->bk, &lg->bv, &lg->bo,
        &lg->qn, &lg->kn, &lg->sinks, &lg->gib, &lg->geb, &lg->ueb, &lg->deb,
        &lg->ppn, &lg->pan, &lg->pfn, &lg->gpn1, &lg->gprn2, &lg->gpn2,
        &lg->ggis, &lg->gdsc, &lg->mla_kvn, &lg->mla_kvb,
    };
    const unsigned n_tables = (unsigned)(sizeof(tables) / sizeof(*tables));
    for (unsigned i = 0; i < n_tables; i++)
        *tables[i] = malloc_zone_calloc(z, 1, sizeof(id<MTLBuffer>));

    malloc_zone_statistics(z, &st);
    assert(st.blocks_in_use == n_tables + 1);   // the tables plus gpu_t itself

    lm.gpu = lg;
    lm.gpu_owner = lg;
    gpu_free(&lm);

    malloc_zone_statistics(z, &st);
    assert(st.blocks_in_use == 0);
    malloc_destroy_zone(z);
}

@interface TestFailCB : NSObject
@property (nonatomic) MTLCommandBufferStatus status;
@property (nonatomic, retain) NSError *error;
@property (nonatomic, copy) NSString *label;
@end

@implementation TestFailCB
- (void)dealloc {
    [_error release];
    [_label release];
    [super dealloc];
}
@end

static void capture_report(const char *what, const char *action, id cb,
                           char *out, size_t cap) {
    int fds[2];
    assert(pipe(fds) == 0);   // portability: ok (macOS only: the file is built and run on Darwin alone)
    fflush(stderr);
    int saved = dup(STDERR_FILENO);
    assert(saved >= 0);
    assert(dup2(fds[1], STDERR_FILENO) >= 0);
    close(fds[1]);

    metal_report_cb_error(what, action, (id<MTLCommandBuffer>)cb);
    fflush(stderr);

    assert(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);

    size_t n = 0;
    ssize_t r;
    while (n + 1 < cap && (r = read(fds[0], out + n, cap - 1 - n)) > 0)
        n += (size_t)r;
    out[n] = '\0';
    close(fds[0]);
}

static void check_cb_error_reporting(void) {
    char buf[1024];
    TestFailCB *cb = [[TestFailCB alloc] init];
    cb.status = MTLCommandBufferStatusError;
    cb.error = [NSError errorWithDomain:@"MTLCommandBufferErrorDomain"
                                   code:2
                               userInfo:@{NSLocalizedDescriptionKey: @"host execution failed"}];
    cb.label = @"prefill-1";

    capture_report("command buffer failed", "falling back to CPU", cb, buf, sizeof buf);
    assert(strchr(buf, '\n') == strrchr(buf, '\n') && strchr(buf, '\n') != NULL);
    assert(strstr(buf, "MTLCommandBufferErrorDomain") != NULL);
    assert(strstr(buf, "2") != NULL);
    assert(strstr(buf, "host execution failed") != NULL);
    assert(strstr(buf, "prefill-1") != NULL);
    assert(strstr(buf, "falling back to CPU") != NULL);

    cb.label = nil;
    capture_report("command buffer failed", "falling back to CPU", cb, buf, sizeof buf);
    assert(strstr(buf, "MTLCommandBufferErrorDomain") != NULL);
    assert(strstr(buf, "2") != NULL);
    assert(strstr(buf, "host execution failed") != NULL);
    assert(strstr(buf, "label=") == NULL);

    model_t em = {0};
    gpu_t eg = {0};
    em.gpu = &eg;
    assert(strcmp(gpu_last_error(&em), "") == 0);
    metal_format_cb_error(eg.last_error, sizeof eg.last_error,
                          "command buffer failed", (id<MTLCommandBuffer>)cb);
    assert(strstr(gpu_last_error(&em), "command buffer failed") != NULL);
    assert(strstr(gpu_last_error(&em), "MTLCommandBufferErrorDomain code=2: host execution failed") != NULL);

    cb.status = MTLCommandBufferStatusCompleted;
    cb.error = nil;
    capture_report("command buffer failed", "falling back to CPU", cb, buf, sizeof buf);
    assert(strcmp(buf, "gpu: command buffer failed — falling back to CPU\n") == 0);
    [cb release];
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    printf("test-metal-ownership: check_layer_tables_freed\n");
    fflush(stdout);
    check_layer_tables_freed();
    printf("test-metal-ownership: check_cb_error_reporting\n");
    fflush(stdout);
    check_cb_error_reporting();
    printf("test-metal-ownership: gpu_disable/gpu_free\n");
    fflush(stdout);

    model_t m = {0};
    gpu_t *g = calloc(1, sizeof(*g));
    assert(g);

    unsigned char borrowed_k[16] = {0};
    unsigned char borrowed_v[16] = {0};
    m.gpu = g;
    m.gpu_owner = g;
    m.kv_owner = KV_OWNER_GPU_BACKEND;
    m.kcache = (f16_t *)borrowed_k;
    m.vcache = (f16_t *)borrowed_v;
    m.gpu_layers = 42;

    gpu_disable(&m);
    assert(m.gpu == NULL);
    assert(m.gpu_owner == g);
    assert(m.kv_owner == KV_OWNER_GPU_BACKEND);
    assert(m.kcache == (f16_t *)borrowed_k);
    assert(m.vcache == (f16_t *)borrowed_v);
    assert(m.gpu_layers == 0);

    gpu_disable(&m);
    assert(m.gpu == NULL);
    assert(m.gpu_owner == g);
    assert(m.kv_owner == KV_OWNER_GPU_BACKEND);

    gpu_free(&m);
    assert(m.gpu == NULL);
    assert(m.gpu_owner == NULL);
    assert(m.kv_owner == KV_OWNER_MALLOC);
    assert(m.kcache == NULL);
    assert(m.vcache == NULL);

    gpu_disable(&m);
    gpu_free(&m);
    assert(m.gpu == NULL);
    assert(m.gpu_owner == NULL);

    model_t cpu = {0};
    cpu.kv_owner = KV_OWNER_MALLOC;
    cpu.kcache = malloc(16);
    cpu.vcache = malloc(16);
    assert(cpu.kcache && cpu.vcache);
    gpu_free(&cpu);
    assert(cpu.kcache != NULL);
    assert(cpu.vcache != NULL);
    free(cpu.kcache);
    free(cpu.vcache);

    printf("test-metal-ownership: ok\n");
    return 0;
}
