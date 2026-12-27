"""Every device buffer a CUDA instance allocates is freed with it.

Until 2026-10-20 gpu_ctx_free's hand-kept list missed the hyper-connection
streams, the split-K partials and the shared-expert buffers, so every qwen4exp
or shared-expert instance leaked them into the CUDA context all models on the
device share. tests/test_cuda_teardown.c measures that on a device for the
families its fixtures load; this holds the allocation and the release together
for every family, from the source alone, so a new buffer needs its free in the
same change. Source only: no device, no build.

Since R3.82.6 an instance's buffers are the rows of one table
(model_gpu_inst_rows, model.h's model_gpu_buf ids): cuda_alloc_instance
allocates each row into its gpu_t field through MGB_OFF, and gpu_ctx_free
frees every MGB_OFF field. So this holds that every row id has its field in
MGB_OFF, that both the allocation and the release go through that table, and
that a buffer still allocated by hand (cu.MemAlloc(&g->NAME, ...)) is a table
field or has a release of its own.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]

# instance buffers released by their own path rather than the table, and where
OWN_RELEASE = {
    "lora_a": ("static void lora_dev_release(gpu_t *g) {", "lora_dev_release (the adapter tables, rebound per adapter)"),
    "lora_b": ("static void lora_dev_release(gpu_t *g) {", "lora_dev_release"),
    "lora_t": ("static void lora_dev_release(gpu_t *g) {", "lora_dev_release"),
    "mrope_dev": ("static void gpu_ctx_free(model_t *m, gpu_t *g) {", "gpu_ctx_free (lazy Qwen4 3D multimodal M-RoPE position table)"),
    "head_fast_dev": ("static void gpu_ctx_free(model_t *m, gpu_t *g) {", "gpu_ctx_free (compact head readout)"),
    "suppress_dev": ("static void gpu_ctx_free(model_t *m, gpu_t *g) {", "gpu_ctx_free (suppressed token IDs)"),
    "ws_dev": ("static void gpu_ctx_free(model_t *m, gpu_t *g) {", "gpu_ctx_free (warm expert staging)"),
    "stream_w": ("static void cuda_stream_free(gpu_t *g) {", "cuda_stream_free (partial-split prefill staging buffers)"),
}


def _body(src, head):
    i = src.index(head)
    return src[i:src.index("\n}\n", i)]


def _instance_ids():
    """model.h's model_gpu_buf ids an instance allocates: those before the gate batch's rows."""
    h = (ROOT / "src/model.h").read_text()
    enum = h[h.index("typedef enum {\n    MGB_KC"):h.index("} model_gpu_buf;")]
    ids = re.findall(r"\b(MGB_[A-Z0-9_]+)\b", enum)
    return ids[:ids.index("MGB_BATCH_LOGITS")]


def _table_fields(src):
    t = src[src.index("static const size_t MGB_OFF[MGB_BATCH_LOGITS] = {"):src.index("#undef MGB_F")]
    return dict(re.findall(r"MGB_F\((MGB_[A-Z0-9_]+), (\w+)\)", t))


def test_every_instance_row_has_its_field():
    # an id with no MGB_OFF entry would be offset 0, gpu_t's first field (its
    # shared weights): the allocation would write over it and the release free it
    src = (ROOT / "src/cuda.c").read_text()
    ids, fields = _instance_ids(), _table_fields(src)
    assert len(ids) > 40, "the model_gpu_buf pattern no longer matches model.h"
    missing = [i for i in ids if i not in fields]
    assert not missing, "instance rows without a gpu_t field in MGB_OFF: " + ", ".join(missing)
    extra = sorted(set(fields) - set(ids))
    assert not extra, "MGB_OFF names ids that are not instance rows: " + ", ".join(extra)
    dup = sorted({f for f in fields.values() if list(fields.values()).count(f) > 1})
    assert not dup, "gpu_t fields two rows land in: " + ", ".join(dup)


def test_every_instance_buffer_is_freed_with_the_instance():
    src = (ROOT / "src/cuda.c").read_text()
    table = set(_table_fields(src).values())
    assert len(table) > 40, "the MGB_OFF pattern no longer matches cuda.c"
    # the allocation is the table's ...
    alloc = _body(src, "static bool cuda_alloc_instance(gpu_t *g, const model_gpu_inst_shape *S) {")
    assert "model_gpu_inst_rows(S, r)" in alloc and "cu.MemAlloc(mgb_field(g, r[i].id)" in alloc, \
        "cuda_alloc_instance no longer allocates the table's rows into their MGB_OFF fields"
    # ... and so is the release: every MGB_OFF field, V aliasing K freed once
    free_ = _body(src, "static void gpu_ctx_free(model_t *m, gpu_t *g) {")
    assert re.search(r"for \(int id = 0; id < MGB_BATCH_LOGITS; id\+\+\)", free_) and \
        "mgb_field(g, (model_gpu_buf)id)" in free_ and "cu.MemFree(p)" in free_, \
        "gpu_ctx_free no longer frees every MGB_OFF field"
    # a buffer still allocated by hand (a lazy one, a LoRA table) is a table
    # field, freed by that loop, or has a release of its own
    by_hand = set(re.findall(r"MemAlloc\(&g->(\w+)", src))
    missing = sorted(by_hand - table - set(OWN_RELEASE))
    assert not missing, ("allocated by hand but neither an MGB_OFF field nor released on its own path: %s"
                         % ", ".join(missing))
    for name, (fn_head, fn_label) in OWN_RELEASE.items():
        release = _body(src, fn_head)
        free_call = rf"cu\.MemFree\(\s*g->{re.escape(name)}(?:\[[^]]+\])?\s*\)"
        assert re.search(free_call, release), name + " is no longer released by " + fn_label


def test_every_shared_buffer_is_freed_with_the_upload():
    # the shared weights record (gpu_weights): every device pointer it
    # declares, scalar or per-layer table, is released by shared_destroy;
    # 2026-10-20 the hyper-connection gammas, the Mamba-2 tables and the MTP
    # gammas were not, nor any table's MTP slot past n_layer
    src = (ROOT / "src/cuda.c").read_text()
    i = src.index("typedef struct gpu_weights {")
    j = src.index("} gpu_weights;", i)
    fields = set()
    for line in src[i:j].splitlines():
        code = line.split("//")[0]
        if "CUdeviceptr" not in code:
            continue
        decl = code.split("CUdeviceptr", 1)[1].strip().rstrip(";")
        for name in decl.split(","):
            name = name.strip().lstrip("*").strip()
            if name.isidentifier():
                fields.add(name)
    assert len(fields) > 30, "the gpu_weights field pattern no longer matches"
    k = src.index("static void shared_destroy(gpu_weights *w) {")
    body = src[k:src.index("\n}\n", k)]
    released = {f for f in fields if "w->" + f in body}
    # the per-layer tables (R6.68.29): shared_destroy walks gpu_tables.h's
    # rows through cuda_table(), whose switch names each row's field
    if "cuda_table(w, (gpu_table)t)" in body:
        c = src.index("static CUdeviceptr **cuda_table(gpu_weights *w, gpu_table t) {")
        released |= set(re.findall(r"return &w->(\w+);", src[c:src.index("\n}\n", c)]))
    missing = sorted(fields - released)
    assert not missing, "declared in gpu_weights but never released by shared_destroy: " + ", ".join(missing)
    assert "l < w->n_tab" in body, "shared_destroy must walk every table slot, the MTP block's included"
