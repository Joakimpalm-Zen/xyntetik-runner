// A decode microbatch owns its reference to the device data its members share
// (R3.82, PR 965's re-read).
//
//     ./test-batch-owner-asan     (make test-batch-owner-asan: ASan + UBSan)
//
// gpu_batch borrowed its lead's upload (b->sw = lead->sw) without a reference.
// A failed qwen35 microbatch step releases every member's backend
// (model_batch_decode's recovery, gpu_runtime_failure); when the members were
// the upload's last owners, the last release destroyed it and its context,
// and model_batch_free then read it through the batch (gpu_batch_free's first
// line): a heap use-after-free, reached by test-cuda-batch-q35's fault-multi.
//
// This test includes src/cuda.c and drives the batch's real host-side
// lifetime (batch_host_new, the create path's half before any driver call;
// shared_release, what a member's backend release ends in; gpu_batch_free;
// gpu_batch_release_orphaned) on an upload with no device memory, so it needs
// no driver or device. Under ASan a borrowed upload is a use-after-free and a
// reference never given back is a leak; the reference counts are checked as
// well, so a plain build still fails when the batch takes no reference.
#include "cuda.c"

static int g_fail = 0;

static void ck(int cond, const char *what) {
    printf("%s: %s\n", cond ? "ok" : "FAIL", what);
    if (!cond) g_fail = 1;
}

// one model whose backend holds the upload, as gpu_init leaves it
static gpu_weights *upload(void) {
    gpu_weights *w = calloc(1, sizeof *w);
    if (w) w->refs = 1;
    return w;
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    model_t *m = calloc(2, sizeof *m);
    gpu_t *g = calloc(2, sizeof *g);
    if (!m || !g) return 2;
    model_t *seqs[2] = { &m[0], &m[1] };

    // 1. the members release the upload while the batch lives (the recovery
    // of a failed step), then the batch is freed (model_batch_free)
    gpu_weights *w = upload();
    if (!w) return 2;
    w->refs = 2;   // two members' backends
    g[0].sw = g[1].sw = w;
    m[0].gpu = &g[0]; m[1].gpu = &g[1];
    gpu_batch *b = batch_host_new(seqs, 2, &g[0]);
    if (!b) return 2;
    ck(w->refs == 3, "the batch takes its own reference to the members' upload");
    shared_release(w); shared_release(w);
    ck(w->refs == 1, "after both members released their backends the batch still holds the upload");
    gpu_batch_free(b);   // gives the last reference back: the upload is destroyed here, once

    // 2. the lead released its backend: the batch gives its device side back
    // at once, then declines every step, and its free releases nothing twice
    w = upload();
    if (!w) return 2;
    g[0].sw = g[1].sw = w;
    m[0].gpu = &g[0]; m[1].gpu = NULL;
    b = batch_host_new(seqs, 2, &g[0]);
    if (!b) return 2;
    gpu_batch_release_orphaned(b);
    ck(b->sw == w && w->refs == 2, "a batch whose lead still has its backend keeps its device side");
    ck(!gpu_batch_is_orphaned(b), "live batch is not reported orphaned");
    m[0].gpu = NULL;
    shared_release(w);   // the lead's backend
    ck(w->refs == 1, "the lead's release leaves the batch's reference");
    gpu_batch_release_orphaned(b);   // the last reference: the upload is destroyed here
    ck(b->sw == NULL, "a batch whose lead gave up its backend releases its device side");
    ck(gpu_batch_is_orphaned(b), "released batch reports orphaned");
    {
        int idx[2] = { 0, 1 }, pos[2] = { 3, 3 };
        int32_t tok[2] = { 1, 2 };
        float *out[2] = { NULL, NULL };
        ck(!gpu_batch_decode(b, idx, tok, pos, 2, out) && !gpu_batch_failed_stepped(b),
           "a released batch declines its step without running it");
    }
    gpu_batch_release_orphaned(b);
    gpu_batch_free(b);

    // 3. a create that fails after the reference was taken (gpu_batch_create's
    // fail path frees the half-made batch): the reference comes back
    w = upload();
    if (!w) return 2;
    g[0].sw = w;
    m[0].gpu = &g[0];
    b = batch_host_new(seqs, 1, &g[0]);
    if (!b) return 2;
    gpu_batch_free(b);
    ck(w->refs == 1, "a batch freed on the partial-create path gives its reference back");
    shared_release(w);

    // Adapter generation is part of the graph's lifetime, even when the
    // model's logical adapter ID stays the same. No driver or device needed.
    w = upload();
    if (!w) return 2;
    w->refs = 2;
    g[0].sw = g[1].sw = w;
    m[0].gpu = &g[0]; m[1].gpu = &g[1];
    m[0].lora_id = m[1].lora_id = 42;
    b = batch_host_new(seqs, 2, &g[0]);
    if (!b) return 2;
    ck(batch_lora_unchanged(b, 0) && batch_lora_unchanged(b, 1),
       "the original adapter bindings are valid");
    lora_dev_release(&g[1]);
    ck(batch_lora_unchanged(b, 0) && !batch_lora_unchanged(b, 1),
       "a member's adapter release invalidates its enrollment");
    lora_dev_release(&g[0]);
    ck(!batch_lora_unchanged(b, 0),
       "lead adapter release invalidates graphs even with unchanged adapter ID");
    {
        int idx[2] = { 0, 1 }, pos[2] = { 3, 3 };
        int32_t tok[2] = { 1, 2 };
        float *out[2] = { NULL, NULL };
        ck(!batch_decode_cols_run(b, idx, tok, pos, 2, out),
           "stale adapter binding declines before any driver call");
    }
    gpu_batch_free(b);
    shared_release(w); shared_release(w);

    // 4. model_batch_create_declined carries an explicit reason (e.g. spec/MTP)
    {
        model_batch *db = model_batch_create_declined(seqs, 2, "speculative decoding (mtp) runs each stream alone");
        ck(db && !model_batch_engaged(db), "declined model_batch is not engaged");
        ck(db && strstr(model_batch_decline_reason(db), "speculative decoding (mtp)") != NULL,
           "declined model_batch preserves caller reason");
        model_batch_free(db);
    }

    // 5. R3.82.1: batch_eligible returns truthful decline reasons across every
    // flat row kind (device-free, zero driver calls).
    {
        gpu_weights *ew = upload();
        gpu_weights *ew2 = upload();
        layer_t *ly = calloc(2, sizeof *ly);
        gguf_tensor t_q4k = { .type = T_Q4_K, .n_dims = 2, .ne = {256, 256}, .scale = 1.0f };
        gguf_tensor t_q2k = { .type = T_Q2_K, .n_dims = 2, .ne = {256, 256}, .scale = 1.0f };
        gguf_tensor t_iq1m = { .type = T_IQ1_M, .n_dims = 2, .ne = {256, 256}, .scale = 1.0f };
        gguf_tensor t_scaled = { .type = T_Q4_K, .n_dims = 2, .ne = {256, 256}, .scale = 0.5f };
        if (!ew || !ew2 || !ly) return 2;
        int dummy_fn = 1;
        ew->f_rope_seq = &dummy_fn;
        ew->f_store_seq = &dummy_fn;
        ew->f_attn_dec_seq = &dummy_fn;
        ew->f_gemvb[BW_4][T_Q4_K] = &dummy_fn;
        ew->f_gemvb[BW_8][T_Q4_K] = &dummy_fn;
        // Leave T_Q2_K and T_IQ1_M without f_gemvb / f_mvb (matching CUDA today).
        for (int l = 0; l < 2; l++) {
            ly[l].wq = &t_q4k; ly[l].wk = &t_q4k; ly[l].wv = &t_q4k; ly[l].wo = &t_q4k;
            ly[l].w_gate = &t_q4k; ly[l].w_up = &t_q4k; ly[l].w_down = &t_q4k;
        }
        memset(m, 0, sizeof(*m) * 2);
        memset(g, 0, sizeof(*g) * 2);
        for (int i = 0; i < 2; i++) {
            g[i].sw = ew;
            g[i].rope_set = 0;
            m[i].gpu = &g[i];
            m[i].n_layer = 2;
            m[i].gpu_layers = 2;
            m[i].n_head = 4;
            m[i].n_head_kv = 2;
            m[i].head_dim = 64;
            m[i].output = &t_q4k;
            m[i].layers = ly;
        }
        gpu_t *lead = NULL;
        char why[256];

        ck(batch_eligible(seqs, 2, &lead, why, sizeof why) && lead == &g[0] && why[0] == '\0',
           "eligible dense model passes with empty decline reason");

        int dummy_ink = 1;
        m[0].ink2 = &dummy_ink;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "Inkling 2") != NULL,
           "Inkling 2 decline names Inkling 2");
        m[0].ink2 = NULL;

        m[0].gpu = NULL;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "no GPU offload") != NULL,
           "CPU route decline names no GPU offload");
        m[0].gpu = &g[0];

        m[0].gpu_layers = 1;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "partial GPU offload (1/2") != NULL,
           "partial offload decline names GPU/total layer counts");
        m[0].gpu_layers = 2;

        int dummy_lora = 1;
        m[0].lora = (struct lora_w *)&dummy_lora;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "LoRA") != NULL,
           "LoRA decline names missing device binding");
        m[0].lora_borrowed = true;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "borrowed LoRA") != NULL,
           "borrowed LoRA decline names unsupported binding");
        m[0].lora_borrowed = false;
        m[0].lora = NULL;

        // Even a dense-only adapter must not be dropped on an MoE model.
        m[0].lora = (struct lora_w *)&dummy_lora;
        m[0].n_expert = 4;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "LoRA adapter on MoE") != NULL,
           "adapted sparse MoE declines by name");
        m[0].moe_gemma = true;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "LoRA adapter on MoE") != NULL,
           "adapted Gemma-4 MoE declines by name");
        m[0].moe_gemma = false;
        m[0].lora = NULL;

        m[0].n_expert = 4;
        m[0].expert_gating = EXPERT_GATE_SIGMOID;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "MoE router") != NULL,
           "sigmoid/group/scale sparse routing is not admitted to the softmax kernels");
        m[0].expert_gating = EXPERT_GATE_SOFTMAX;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "fused device expert routing") != NULL,
           "sparse eager or split expert route declines explicitly");
        m[0].n_expert = 0;

        m[0].moe_gemma = true;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "fused device expert routing") != NULL,
           "Gemma-4 MoE without a fused device route declines explicitly");
        m[0].cpu_moe = true;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "host-spilled experts") != NULL,
           "Gemma-4 host-spilled experts decline explicitly");
        m[0].cpu_moe = false;
        m[0].n_embd_ple = 8;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "per-layer embeddings") != NULL,
           "Gemma-4 MoE PLE declines explicitly");
        m[0].n_embd_ple = 0;
        m[0].moe_gemma = false;

        // Driver-free admission with the separate-bank layout: ordinary
        // attention, no dense FFN tensors, all required expert kernels and
        // window scratch. Dummy handles are only tested for presence here.
        CUdeviceptr bs[2] = {0, 0};
        int index[16];
        ew->f_moe_route = ew->f_moe_actmul = ew->f_moe_gather = ew->f_moe_sum_tile = &dummy_fn;
        ew->f_moe_mv[T_Q4_K] = &dummy_fn;
        ew->gib = ew->geb = ew->ueb = ew->deb = bs;
        ew->moe_ones = 1;
        for (int i = 0; i < 2; i++) {
            g[i].moe_fused_ok = true;
            g[i].win = 64;
            g[i].h_moe_gidx = index;
            g[i].moe_gidx = g[i].moe_gath = g[i].moe_hb = g[i].moe_hb2 = 1;
            g[i].moe_eout = g[i].moe_sel = g[i].moe_selw = g[i].moe_logits = 1;
            m[i].n_expert = 4; m[i].n_expert_used = 2; m[i].n_ff_exp = 256;
            m[i].expert_gating = EXPERT_GATE_SOFTMAX;
            ly[i].is_moe = true; ly[i].n_expert = 4;
            ly[i].ffn_gate_inp = ly[i].ffn_gate_exps = ly[i].ffn_up_exps = ly[i].ffn_down_exps = &t_q4k;
            ly[i].w_gate = ly[i].w_up = ly[i].w_down = NULL;
        }
        ck(batch_eligible(seqs, 2, &lead, why, sizeof why),
           "standard fused sparse FFN admits without a dense gate/up/down");
        m[1].lora = (struct lora_w *)&dummy_lora;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "LoRA adapter on MoE") != NULL,
           "otherwise eligible standard MoE declines an adapted member by name");
        m[1].lora = NULL;
        g[1].moe_renorm = 1;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "different expert arithmetic routes"),
           "different router normalization across slots declines");
        g[1].moe_renorm = 0;
        ly[0].ffn_down_exps = &t_q2k;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "expert type lacks the solo indirect kernel"),
           "unsupported expert tensor type declines explicitly");
        ly[0].ffn_down_exps = &t_q4k;
        ly[0].w_up_shexp = &t_q4k;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strstr(why, "shared expert layout or scratch"),
           "incomplete shared expert declines before the batch can launch");
        ly[0].w_up_shexp = NULL;
        for (int i = 0; i < 2; i++) {
            m[i].n_expert = 0;
            ly[i].is_moe = false; ly[i].n_expert = 0;
            ly[i].w_gate = ly[i].w_up = ly[i].w_down = &t_q4k;
            ly[i].ffn_gate_inp = ly[i].ffn_gate_exps = ly[i].ffn_up_exps = ly[i].ffn_down_exps = NULL;
        }
        ew->gib = ew->geb = ew->ueb = ew->deb = NULL;
        ew->moe_ones = 0;

        // The existing 64-column scratch handles real Gemma's 8 picks and
        // width 8 in one pass. Larger top-k splits on whole token boundaries.
        int map[65];
        map[64] = -1;
        moe_micro_slot_map(map, 8, 8);
        bool slot_map_ok = map[64] == -1;
        for (int c = 0; c < 64; c++) slot_map_ok &= map[c] == c / 8;
        ck(slot_map_ok && moe_micro_token_chunk(64, 8) == 8,
           "eight streams times eight experts fill exactly 64 scratch rows");
        ck(moe_micro_token_chunk(64, 13) == 4 &&
           moe_micro_token_chunk(64, 64) == 1 &&
           moe_micro_token_chunk(64, 65) == 0 &&
           moe_micro_token_chunk(64, 0) == 0,
           "larger or invalid top-k respects the window scratch bound");

        // Missing twin types across multiple layers + duplicate in output: must
        // collect ALL distinct missing types (Q2_K and IQ1_M) once each.
        m[0].output = &t_q2k;
        ly[0].w_down = &t_q2k;
        ly[1].wq = &t_iq1m;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strcmp(why, "tensor types lack batched kernels: Q2_K, IQ1_M") == 0,
           "missing twin-type decline lists all distinct missing types (Q2_K, IQ1_M)");
        m[0].output = &t_q4k;
        ly[0].w_down = &t_q4k;
        ly[1].wq = &t_q4k;

        // Tensor whose type has a kernel but whose route is non-twin (scale != 1)
        ly[1].w_down = &t_scaled;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) &&
           strcmp(why, "tensor routes lack batched twins: Q4_K") == 0,
           "non-twin route decline names the tensor type");
        ly[1].w_down = &t_q4k;

        m[0].hyper_conn = true;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "hyper-connections") != NULL,
           "qwen4exp decline names hyper-connections");
        m[0].hyper_conn = false;

        m[0].deepseek2 = true;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "DeepSeek-2") != NULL,
           "deepseek2 decline names DeepSeek-2");
        m[0].deepseek2 = false;

        m[0].granite_hybrid = true;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "Mamba-2") != NULL,
           "hybrid decline names Mamba-2");
        m[0].granite_hybrid = false;

        m[0].attn_out_gate = true;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "attention output gate") != NULL,
           "attn_out_gate decline names attention output gate");
        m[0].attn_out_gate = false;

        m[0].nope_on_full = true;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "NoPE") != NULL,
           "NoPE decline names NoPE");
        m[0].nope_on_full = false;

        m[0].attn_temp_scale = 0.1f;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "attention temperature") != NULL,
           "attention temperature decline names attention temperature");
        m[0].attn_temp_scale = 0.0f;

        ly[0].w_gate = NULL;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "ungated") != NULL,
           "ungated FFN decline names ungated layer");
        ly[0].w_gate = &t_q4k;

        g[1].sw = ew2;
        ck(!batch_eligible(seqs, 2, &lead, why, sizeof why) && strstr(why, "share one device weight upload") != NULL,
           "mismatched shared upload decline names upload mismatch");
        g[1].sw = ew;

        free(ly);
        shared_release(ew);
        shared_release(ew2);
    }

    free(m); free(g);
    printf(g_fail ? "batch-owner: FAILED\n" : "batch-owner: ok\n");
    return g_fail;
}
