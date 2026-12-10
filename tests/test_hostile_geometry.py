"""Geometry metadata is untrusted input, and the forward pass indexes with it.

A GGUF's header decides loop bounds and buffer offsets long before any tensor
is read, so a value the loader accepts but the buffers cannot hold is a memory
error, not a wrong answer. These cases are all *valid* fixtures with ONE header
field rewritten to a value a hostile (or merely mis-converted) file could
carry; every one of them was a confirmed out-of-bounds access under
`make debug` before the load-time check that now refuses it.
"""
import json
import pathlib
import struct
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _sanitizer_bin():
    """The ASan/UBSan binary, or None when it is absent or older than the code.

    `make test` does not build it, so a stale one left over from an earlier
    `make debug` would be reporting on sources that no longer exist — a
    skipped check is honest, a check against the wrong binary is not.
    """
    exe = ROOT / "runner-debug"
    if not exe.exists():
        return None
    newest = max((f.stat().st_mtime for f in (ROOT / "src").iterdir()
                  if f.is_file()), default=0)
    return exe if exe.stat().st_mtime >= newest else None


def _patch_u32(src, dst, key, value):
    """Rewrite one U32-typed metadata value in place, leaving everything else.

    Rewriting rather than generating keeps the fixture generators honest: they
    emit models that are supposed to work, and the hostility belongs here.
    """
    b = bytearray(src.read_bytes())
    k = struct.pack("<Q", len(key)) + key.encode()
    i = b.find(k)
    assert i >= 0, f"{key} not found in {src}"
    j = i + len(k)
    kind = struct.unpack_from("<I", b, j)[0]
    assert kind == 4, f"{key} is type {kind}, not U32"
    struct.pack_into("<I", b, j + 4, value)
    dst.write_bytes(bytes(b))
    return dst


def _read_u32(src, key):
    """One U32-typed metadata value, found the way _patch_u32 finds it."""
    b = src.read_bytes()
    k = struct.pack("<Q", len(key)) + key.encode()
    i = b.find(k)
    assert i >= 0, f"{key} not found in {src}"
    kind, value = struct.unpack_from("<II", b, i + len(k))
    assert kind == 4, f"{key} is type {kind}, not U32"
    return value


def _fit(runner_bin, model):
    return subprocess.run(
        [runner_bin, "-m", model, "--info", "fit", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
    )


def _patch_str_value(src, dst, key, value):
    """Rewrite one STR-typed metadata value in place, same length as before.

    Same-length so nothing after it moves and the file stays structurally
    valid -- the point is the bytes, not the layout.
    """
    b = bytearray(src.read_bytes())
    k = struct.pack("<Q", len(key)) + key.encode()
    i = b.find(k)
    assert i >= 0, f"{key} not found in {src}"
    j = i + len(k)
    kind = struct.unpack_from("<I", b, j)[0]
    assert kind == 8, f"{key} is type {kind}, not STR"
    n = struct.unpack_from("<Q", b, j + 4)[0]
    assert len(value) == n, f"{key} is {n} bytes, replacement is {len(value)}"
    b[j + 12:j + 12 + n] = value
    dst.write_bytes(bytes(b))
    return dst


def _patch_length_prefixed(src, dst, old, new):
    """Replace the first length-prefixed string equal to `old`, same length.

    Reaches array ELEMENTS, which the keyed helpers above cannot: a
    vocabulary entry has no key of its own.
    """
    assert len(old) == len(new)
    b = bytearray(src.read_bytes())
    i = b.find(struct.pack("<Q", len(old)) + old)
    assert i >= 0, f"{old!r} not found in {src}"
    b[i + 8:i + 8 + len(old)] = new
    dst.write_bytes(bytes(b))
    return dst


def _rename_key(src, dst, key, new_key):
    """Rename a metadata key in place. Same length, so nothing else moves."""
    assert len(key) == len(new_key)
    b = bytearray(src.read_bytes())
    k = struct.pack("<Q", len(key)) + key.encode()
    i = b.find(k)
    assert i >= 0, f"{key} not found in {src}"
    b[i + 8:i + 8 + len(key)] = new_key.encode()
    dst.write_bytes(bytes(b))
    return dst


def _patch_tensor_type(src, dst, name, value):
    """Rewrite one tensor descriptor's ggml type, leaving its shape and data."""
    b = bytearray(src.read_bytes())
    k = struct.pack("<Q", len(name)) + name.encode()
    i = b.find(k)
    assert i >= 0, f"{name} not found in {src}"
    j = i + len(k)
    n_dims = struct.unpack_from("<I", b, j)[0]
    j += 4 + 8 * n_dims
    struct.pack_into("<I", b, j, value)
    dst.write_bytes(bytes(b))
    return dst


def _patch_ne(src, dst, name, dim, value):
    """Rewrite one dimension of a tensor descriptor, leaving its bytes alone."""
    b = bytearray(src.read_bytes())
    k = struct.pack("<Q", len(name)) + name.encode()
    i = b.find(k)
    assert i >= 0, f"{name} not found in {src}"
    j = i + len(k)
    n_dims = struct.unpack_from("<I", b, j)[0]
    assert dim < n_dims
    struct.pack_into("<Q", b, j + 4 + 8 * dim, value)
    dst.write_bytes(bytes(b))
    return dst


def _run(runner_bin, model):
    return subprocess.run(
        [runner_bin, "-m", model, "-p", "hi", "-n", "1", "-b", "1", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
    )


@pytest.mark.parametrize("untied", [False, True], ids=["tied", "untied"])
@pytest.mark.parametrize("mode", ["score", "decide"])
def test_tokenizer_ids_beyond_model_vocabulary_are_refused(
        runner_bin, tmp_path, untied, mode):
    """Tokenizer IDs must fit the logits, even when both weight tables agree.

    Four embedding/output rows with the full byte vocabulary used to load,
    then --score and --decide read past the four-float logits buffer. The
    unmodified model anchors the refusal to the malformed geometry alone.
    """
    good = tmp_path / "vocab.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py", str(good),
         *(["--granite"] if untied else [])],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_ne(good, tmp_path / "vocab-short.gguf",
                    "token_embd.weight", 1, 4)
    if untied:
        _patch_ne(bad, bad, "output.weight", 1, 4)

    request = tmp_path / "decide.jsonl"
    request.write_text(json.dumps({
        "state": "hello", "questions": [
            {"question": "choose", "options": ["yes", "no"]}],
    }) + "\n", encoding="utf-8")
    args = (["--score", "-p", "hello world"] if mode == "score"
            else ["--decide", str(request)])
    binaries = [runner_bin]
    debug_bin = _sanitizer_bin()
    if debug_bin:
        binaries.append(debug_bin)
    for binary in binaries:
        def score(model):
            return subprocess.run(
                [binary, "-m", str(model), "--gpu", "off", "-t", "2", *args],
                cwd=ROOT, capture_output=True, timeout=60)

        good_proc = score(good)
        assert good_proc.returncode == 0, good_proc.stderr.decode(errors="replace")
        proc = score(bad)
        err = proc.stderr.decode(errors="replace")
        assert proc.returncode == 1, err
        assert "tokenizer vocabulary" in err and "token_embd.weight" in err, err
        assert not proc.stdout, "refuse at load before producing any scoring output"
        assert "AddressSanitizer" not in err and "runtime error:" not in err, err


def test_weight_vocabulary_padding_remains_supported(runner_bin, tmp_path):
    """Weight tables may have unused padding rows beyond the tokenizer IDs."""
    padded = tmp_path / "vocab-padded.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py", str(padded),
         "--control", "pad00000,pad00001,pad00002,pad00003"],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    b = bytearray(padded.read_bytes())
    for key, element_type in [("tokens", 8), ("scores", 6), ("token_type", 5)]:
        name = "tokenizer.ggml." + key
        marker = struct.pack("<Q", len(name)) + name.encode()
        i = b.index(marker) + len(marker)
        assert struct.unpack_from("<II", b, i) == (9, element_type)
        n = struct.unpack_from("<Q", b, i + 8)[0]
        assert n == 3 + 256 + 4  # special IDs, byte IDs, four padding rows
        at = i + 16
        for _ in range(n - 4):
            at += (8 + struct.unpack_from("<Q", b, at)[0]
                   if element_type == 8 else 4)
        # Four eight-byte strings take 64 bytes with their length prefixes;
        # their scores/types take 16 each. Removing 96 bytes preserves GGUF's
        # 32-byte data alignment and leaves every tensor and its offset intact.
        del b[at:at + (64 if element_type == 8 else 16)]
        struct.pack_into("<Q", b, i + 8, n - 4)
    padded.write_bytes(b)
    proc = subprocess.run(
        [runner_bin, "-m", str(padded), "--score", "-p", "hello world",
         "--gpu", "off", "-t", "2"],
        cwd=ROOT, capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert json.loads(proc.stdout)["n_vocab"] == 3 + 256 + 4


def test_gemma4_rope_dims_wider_than_the_head_are_refused(runner_bin, tmp_path):
    """rope rotates pairs INSIDE a head; a wider rope dim writes past q/k.

    `rope.dimension_count_swa` is per-layer geometry the general gate never
    saw: it bounds `rope.dimension_count` against `attention.key_length`, but
    a sliding layer rotates `dimension_count_swa` dims inside a
    `key_length_swa`-wide head. With 128 rotated dims in a 16-wide head the
    last head's rope wrote 111 floats past the end of m->q (ASan:
    heap-buffer-overflow in rope_apply).
    """
    good = tmp_path / "g4h.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--gemma4-hetero", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_u32(good, tmp_path / "g4h-rope.gguf",
                     "gemma4.rope.dimension_count_swa", 128)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode != 0, "a rope dim wider than the head must be refused"
    err = proc.stderr.decode(errors="replace")
    assert "invalid gemma4 per-layer geometry" in err


def test_shared_expert_width_beyond_its_tensor_is_refused(runner_bin, tmp_path):
    """The shared-expert FFN width drove matvec but was never shape-checked.

    `expert_shared_feed_forward_length` decides how many rows of
    ffn_gate_shexp/ffn_up_shexp the FFN reads, and how long a row of
    ffn_down_shexp is. Every other projection in the layer is validated
    against the geometry it will be driven with; these three were not, so a
    width past the tensor read straight off the end of the mapping (ASan:
    SEGV in vec_dot, reached from the shared-expert matvec).
    """
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / "moe")],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    good = tmp_path / "moe.shexp.gguf"
    bad = _patch_u32(good, tmp_path / "moe-shexp-wide.gguf",
                     "llama.expert_shared_feed_forward_length", 4096)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "a shared-expert width past its tensor must be " \
                                "refused at load, not crash mid-forward"
    err = proc.stderr.decode(errors="replace")
    assert "ffn_gate_shexp" in err


def test_weight_of_an_unsupported_type_is_refused(runner_bin, tmp_path):
    """A weight the engine cannot decode must refuse, not read stale stack.

    gguf_open leaves an unsupported tensor type for its user to check ("checked
    at use time"), and need_tensor does check it — but the OPTIONAL weights
    (gemma4's V, apertus's ffn_gate, the fused expert banks) come through
    opt_tensor, which does not. dequant_block ignores a type it does not know,
    so such a weight dequantized to whatever the scratch buffer already held
    and the model produced fluent output from uninitialized memory: the exact
    "plausible but silently wrong" outcome the architecture allowlist exists
    to prevent.
    """
    good = tmp_path / "g4h.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--gemma4-hetero", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    # blk.0 is a sliding layer, so it carries the optional attn_v tensor.
    bad = _patch_tensor_type(good, tmp_path / "g4h-type.gguf",
                             "blk.0.attn_v.weight", 44)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode != 0, "a weight of an undecodable type must be refused"
    err = proc.stderr.decode(errors="replace")
    assert "unsupported type" in err


def test_qwen35_recurrent_geometry_beyond_its_tensors_is_refused(runner_bin, tmp_path):
    """The Gated DeltaNet geometry keys index tensors nothing checked.

    ssm.inner_size / state_size / group_count / time_step_rank decide the
    convolution width, the per-head fan-out and how many entries of ssm_dt and
    ssm_a the recurrence reads — and the qwen35 layer path deliberately skips
    the llama-family shape checks (its Q is fused with a gate), which left its
    tensors validated by nothing at all. Doubling the inner size and the head
    count (a pair that still satisfies the internal ratio check) read past
    ssm_dt's converted buffer: ASan heap-buffer-overflow in qwen35_linear,
    0 bytes after a 16-byte region.
    """
    good = tmp_path / "orn.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-ornith.py", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    wide = _patch_u32(good, tmp_path / "orn-inner.gguf",
                      "qwen35.ssm.inner_size", 64)
    bad = _patch_u32(wide, tmp_path / "orn-heads.gguf",
                     "qwen35.ssm.time_step_rank", 8)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "recurrent geometry past its tensors must be " \
                                "refused at load, not read past them mid-forward"
    err = proc.stderr.decode(errors="replace")
    assert "attn_qkv" in err


def test_a_norm_vector_shorter_than_its_head_is_refused(runner_bin, tmp_path):
    """Converted f32 vectors are indexed by geometry, not by their own length.

    attn_q_norm is one head_dim vector applied per head; the norm/bias vectors
    around it are read at n_embd, q_dim, kv_dim, n_head or n_expert. All of
    them were materialized with tensor_to_f32, which took whatever the file
    declared and never compared it with the count the forward pass would
    index. Declaring blk.0.attn_q_norm.weight as 4 elements instead of 16 read
    12 floats past its buffer: ASan heap-buffer-overflow in rmsnorm, from
    qk_norm.
    """
    good = tmp_path / "g4h.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--gemma4-hetero", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_ne(good, tmp_path / "g4h-qnorm.gguf",
                    "blk.0.attn_q_norm.weight", 0, 4)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "a norm vector shorter than the head it norms " \
                                "must be refused at load"
    err = proc.stderr.decode(errors="replace")
    assert "attn_q_norm" in err


def test_gemma4_moe_dense_branch_width_beyond_its_tensor_is_refused(runner_bin, tmp_path):
    """gemma-4 MoE layers run a dense FFN too, and it was validated by nothing.

    A gemma-4 MoE layer is dual-branch: routed experts PLUS a dense GELU FFN
    over the same input. The dense half's gate/up/down are the ordinary
    ffn_*.weight tensors driven at feed_forward_length — but the shape checks
    for those are guarded by `!l->is_moe`, which a gemma-4 MoE layer is not, and
    the MoE branch only validated the expert banks. A wider declared width read
    off the end of the mapping (ASan: BUS in vec_dot, from gemma_moe_ffn's
    dense matvec).
    """
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / "moe")],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    good = tmp_path / "moe.gemma4-moe.gguf"
    bad = _patch_u32(good, tmp_path / "moe-g4-ff.gguf",
                     "gemma4.feed_forward_length", 65536)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "a dense-branch width past its tensor must be " \
                                "refused at load, not crash mid-forward"
    err = proc.stderr.decode(errors="replace")
    assert "ffn_gate" in err


def test_absurd_shared_expert_count_is_refused(runner_bin, tmp_path):
    """expert_shared_count multiplies the routed width in plain int arithmetic.

    Without expert_shared_feed_forward_length the shared branch is
    expert_shared_count routed widths wide, and that product was computed as
    int * int straight from the file. UBSan on the shexp fixture with the width
    key renamed away and the count set to 2^30: "signed integer overflow: 64 *
    1073741824 cannot be represented in type 'int'". The wrapped result was 0,
    which reads as "this model has no shared expert" — so the branch was
    silently dropped and the model answered without it.
    """
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / "moe")],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    good = tmp_path / "moe.shexp.gguf"
    # rename the explicit width key so the count-times-width default is what
    # decides the shared branch's width (the afmoe shape)
    noff = _rename_key(good, tmp_path / "moe-nowidth.gguf",
                       "llama.expert_shared_feed_forward_length",
                       "llama.expert_shared_feed_forward_lengtX")
    bad = _patch_u32(noff, tmp_path / "moe-nsh.gguf",
                     "llama.expert_shared_count", 1 << 30)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "an out-of-range expert width must be refused"
    err = proc.stderr.decode(errors="replace")
    assert "shared-expert FFN width" in err


def test_per_layer_head_dim_beyond_the_ceiling_is_refused(runner_bin, tmp_path):
    """attention.key_length_swa escaped the per-axis ceiling entirely.

    The general gate bounds attention.key_length and n_head, and (since the
    expert-width fix) their product. gemma4's sliding layers take their head
    dim from key_length_swa instead, which nothing bounded: with 2^30 there,
    model_q_dim's n_head * head_dim overflowed — UBSan, "signed integer
    overflow: 4 * 1073741824 cannot be represented in type 'int'", at
    model.h:374 — and every buffer sized from it followed a wrapped value.
    """
    good = tmp_path / "g4h.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--gemma4-hetero", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_u32(good, tmp_path / "g4h-hd.gguf",
                     "gemma4.attention.key_length_swa", 1 << 30)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "a per-layer head dim past the ceiling must be refused"
    err = proc.stderr.decode(errors="replace")
    assert "invalid gemma4 per-layer geometry" in err


def test_absurd_training_context_is_refused(runner_bin, tmp_path):
    """context_length above INT_MAX became a NEGATIVE training context.

    It is read as a u32 and stored in an int, so 2^31 arrives as
    -2147483648: it then sizes the KV cache and the activation buffers (as a
    huge size_t), seeds the YaRN factor as a negative ratio, and caps the
    default window. The load did fail — with "cannot allocate buffers", which
    describes the machine rather than the file.
    """
    good = tmp_path / "m.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_u32(good, tmp_path / "m-ctx.gguf", "llama.context_length", 1 << 31)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "an unusable training context must be refused"
    err = proc.stderr.decode(errors="replace")
    assert "context_length" in err


def test_per_layer_embedding_width_overflow_is_caught_before_it_happens(
        runner_bin, tmp_path):
    """The E-series overflow guard ran one line after the multiplication.

    `int per_tok = n_layer * n_embd_ple;` came first and the
    `n_embd_ple > INT_MAX / n_layer` test second, so the overflow the test
    exists to prevent had already happened. The file was refused either way,
    which is why this asserts against the SANITIZER build: the defect is the
    undefined behavior, not the verdict.
    """
    good = tmp_path / "es.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--eseries", "2,16", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_u32(good, tmp_path / "es-ple.gguf",
                     "gemma4.embedding_length_per_layer_input", 1 << 30)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    assert _run(runner_bin, bad).returncode > 0, "the width must be refused"

    debug_bin = _sanitizer_bin()
    if not debug_bin:
        pytest.skip("sanitizer build absent or stale (make debug)")
    proc = _run(debug_bin, bad)
    err = proc.stderr.decode(errors="replace")
    assert "runtime error" not in err, err[:400]


def test_absurd_block_count_is_refused_with_a_reason(runner_bin, tmp_path):
    """block_count sizes per-layer arrays before the geometry gate sees it.

    Several architecture blocks allocate n_layer-length arrays (the SWA
    pattern, per-layer head geometry, the xIELU parameters) while the general
    gate that bounds n_layer runs after all of them. Read as a u32 into an int,
    2^31 arrives negative, and calloc(negative, ...) asks for ~2^64 bytes:
    ASan flagged the request, and the release build exited 1 having printed
    NOTHING — a load that fails must say why.
    """
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / "moe")],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    good = tmp_path / "moe.gptoss-mxfp4.gguf"
    bad = _patch_u32(good, tmp_path / "moe-blocks.gguf",
                     "gpt-oss.block_count", 1 << 31)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "an out-of-range block_count must be refused"
    err = proc.stderr.decode(errors="replace")
    assert "block_count" in err


# The other half of the same property: a VALID file must not provoke any of
# this either. The committed fixtures cover the architectures whose per-layer
# metadata is read as arrays, and the sanitizer build is where a misaligned
# load or an overflow shows up — `make debug` builds it but runs nothing, so
# without this nothing ever pointed it at a model.
SANITIZER_FIXTURES = [
    "test-moe-fixture.gemma4-moe-hetero.gguf",
    "test-moe-fixture.gemma4-moe.gguf",
    "test-moe-fixture.gptoss-mxfp4.gguf",
    "test-moe-fixture.shexpg.gguf",
    "test-g4h.gguf",
    "test-es.gguf",
]


@pytest.mark.parametrize("name", SANITIZER_FIXTURES)
def test_valid_fixtures_are_clean_under_the_sanitizers(name, tmp_path):
    debug_bin = _sanitizer_bin()
    if not debug_bin:
        pytest.skip("sanitizer build absent or stale (make debug)")
    model = ROOT / name
    if not model.exists():
        pytest.skip(f"{name} not generated (make test builds it)")
    proc = _run(debug_bin, model)
    err = proc.stderr.decode(errors="replace")
    assert "runtime error" not in err, err[:600]
    assert "AddressSanitizer" not in err, err[:600]


def test_suppress_list_is_clean_under_the_sanitizers(tmp_path):
    """tokenizer.ggml.suppress_tokens is an I32 array read element by element.

    Same alignment rule as the per-layer arrays: UBSan reported "load of
    misaligned address ... for type 'const int32_t'" three times per entry on
    the --suppress-all-but-eos fixture, which no sanitizer run had ever been
    pointed at.
    """
    debug_bin = _sanitizer_bin()
    if not debug_bin:
        pytest.skip("sanitizer build absent or stale (make debug)")
    model = tmp_path / "sup.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--suppress-all-but-eos", str(model)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    proc = _run(debug_bin, model)
    err = proc.stderr.decode(errors="replace")
    assert "runtime error" not in err, err[:600]
    assert "AddressSanitizer" not in err, err[:600]


def test_sliding_layers_without_a_window_do_not_crash(runner_bin, tmp_path):
    """"This layer slides" and "the window is 0" cannot both be true.

    The sliding-window PATTERN is a per-layer bool array while the window
    itself is a separate scalar, and the arch blocks that read the array form
    did not all gate it on the window being real. A layer marked sliding with
    no window then selected the local rope table, which rope_setup only
    allocates when there IS a window: NULL, dereferenced on the first token
    (UBSan "load of null pointer of type 'const float'"; the release build
    segfaulted, rc 139). Its attention window was empty too — first attended
    position past the last one.
    """
    good = tmp_path / "muse.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--muse-glimmer", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_u32(good, tmp_path / "muse-nowin.gguf",
                     "muse-glimmer.attention.sliding_window", 0)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    # No window means no sliding layers, which is a runnable model, not an
    # error: the file is contradictory, not unusable.
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")[-400:]


def test_expert_count_above_int_max_is_refused(runner_bin, tmp_path):
    """A count that cannot be an int must not quietly become "not a MoE".

    expert_count is read as a u32 into an int, so 2^31 arrives negative and
    `if (m->n_expert > 0)` skips the whole MoE block — while the LAYER loop
    tests `m->n_expert == 0` for the dense branch, which a negative count also
    fails. The layer then loaded neither the experts nor the dense FFN and the
    forward pass ran a matvec on a NULL tensor (UBSan: "member access within
    null pointer of type 'const gguf_tensor'"; release build rc 139).
    """
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / "moe")],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    good = tmp_path / "moe.gemma4-moe-hetero.gguf"
    bad = _patch_u32(good, tmp_path / "moe-ec.gguf", "gemma4.expert_count", 1 << 31)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "an out-of-range expert_count must be refused"
    assert "expert_count" in proc.stderr.decode(errors="replace")


def _more_used_than_experts(runner_bin, good, bad, arch, refusal):
    """expert_used_count one past expert_count: the unmodified file runs; the rewritten one is refused at load (rc 1)
    with REFUSAL naming both counts, and --info fit says it will not load, naming the same."""
    count = _read_u32(good, f"{arch}.expert_count")
    _patch_u32(good, bad, f"{arch}.expert_used_count", count + 1)
    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    err = proc.stderr.decode(errors="replace")
    assert proc.returncode == 1, (proc.returncode, err[-600:])
    assert refusal(count) in err, err[-600:]
    fit = _fit(runner_bin, bad)
    said = (fit.stdout + fit.stderr).decode(errors="replace")
    assert "WILL NOT LOAD" in said and refusal(count) in said, said[-600:]


def test_more_experts_a_token_than_the_model_has_is_refused(runner_bin, tmp_path):
    """R6.161.11: expert_used_count above expert_count asks every token for more experts than the model has; a
    top-k over the experts then finds none left to pick. The general MoE loader refuses it at load (src/model.c,
    "invalid MoE geometry"), on every family that binds through it, and so does --info fit. This holds it on the
    plain MoE fixture; 68 fixtures across nine architectures were found refused the same way when the case was
    written, with no sanitizer report."""
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / "moe")],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    _more_used_than_experts(runner_bin, tmp_path / "moe.moe4.gguf", tmp_path / "moe-used-over.gguf", "llama",
                            lambda n: f"invalid MoE geometry (experts={n} used={n + 1} ")


def test_nemotron_h_moe_picking_more_experts_than_it_has_is_refused(runner_bin, tmp_path):
    """R6.161.11: the same for Nemotron-H MoE, whose experts are configured by its own loader (src/model.c,
    "invalid nemotron_h_moe expert config")."""
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-hybrid.py", str(tmp_path / "nemo"), "--arch", "nemotron_h_moe"],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    _more_used_than_experts(runner_bin, tmp_path / "nemo.gguf", tmp_path / "nemo-used-over.gguf", "nemotron_h_moe",
                            lambda n: f"invalid nemotron_h_moe expert config (count={n} used={n + 1} ")


def test_per_layer_embedding_width_above_int_max_is_refused(runner_bin, tmp_path):
    """Same shape, worse outcome: it silently downgraded the architecture.

    embedding_length_per_layer_input above INT_MAX arrives negative, so
    `n_embd_ple > 0` is false and the E-series branch never runs: the model
    loads, ignores its per-layer embedding tensors entirely, and answers
    without them. No crash, no message — just a different model.
    """
    good = tmp_path / "es.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--eseries", "2,16", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_u32(good, tmp_path / "es-ple.gguf",
                     "gemma4.embedding_length_per_layer_input", 1 << 31)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "an out-of-range per-layer embedding must be refused"
    assert "per-layer embedding" in proc.stderr.decode(errors="replace")


@pytest.mark.parametrize("key", ["tokenizer.ggml.bos_token_id",
                                 "tokenizer.ggml.eos_token_id"])
def test_special_token_id_outside_the_vocabulary_is_refused(runner_bin, tmp_path,
                                                            key):
    """These are not labels; they are indices the engine writes through.

    bos is emitted into the token stream, the stream seeds the sampler's
    penalty window, and the penalty is `logits[tok] /= repeat_penalty` — a
    read-modify-write at an id the file chose. With bos_token_id rewritten to
    4096 against a 256-token vocabulary that lands 10 KB past the logits
    buffer (ASan: heap-buffer-overflow in sample_pick). eos travels the same
    metadata path into the stop list and the penalty exemptions.
    """
    good = tmp_path / "g4h.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--gemma4-hetero", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_u32(good, tmp_path / "g4h-specialid.gguf", key, 4096)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    proc = _run(runner_bin, bad)
    assert proc.returncode > 0, "a token id past the vocabulary must be refused"
    assert key in proc.stderr.decode(errors="replace")


def test_gemma3_sliding_pattern_of_zero_is_not_a_divisor(runner_bin, tmp_path):
    """Every other architecture clamps this period; gemma3's copy did not.

    The pattern is used as `(i + 1) % pattern`, so 0 is a division by zero —
    UBSan says so, ARM silently yields 0, and x86 raises SIGFPE, which is the
    platform CI runs.
    """
    good = tmp_path / "g3.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--arch", "gemma3", "--swa", "32,6", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_u32(good, tmp_path / "g3-p0.gguf",
                     "gemma3.attention.sliding_window_pattern", 0)

    assert _run(runner_bin, good).returncode == 0, "the unmodified fixture must run"
    assert _run(runner_bin, bad).returncode == 0, "a zero period is not fatal"
    debug_bin = _sanitizer_bin()
    if not debug_bin:
        pytest.skip("sanitizer build absent or stale (make debug)")
    err = _run(debug_bin, bad).stderr.decode(errors="replace")
    assert "division by zero" not in err, err[:400]


def test_a_large_special_token_list_does_not_cost_quadratic_time(
        runner_bin, tmp_path):
    """n_special is the FILE's choice, and the sort over it was insertion sort.

    The special list is built one entry per vocabulary token whose
    tokenizer.ggml.token_type is CONTROL or USER_DEFINED, with no cap, and it
    is ordered by token length. Two large equal-length runs in ascending
    length order are the worst case for any quadratic sort, so a GGUF that
    shapes its vocabulary that way buys n^2 comparisons at load: measured at
    1.2 s for 100k specials, 4.8 s for 200k, 11.4 s for 300k, and minutes at
    the vocabulary sizes a real download can carry. Under --serve that time is
    spent inside a model swap, so one request naming the file parks the slot
    for all of it.

    The budget is deliberately loose. This fixture took 7.5 s before the sort
    was replaced and 0.5 s after, so anything in between separates them; what
    the gate is really pinning is that the cost is not quadratic.
    """
    model = tmp_path / "specials.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--specials", "250000", str(model)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)

    started = time.monotonic()
    proc = _run(runner_bin, str(model))
    elapsed = time.monotonic() - started
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert elapsed < 5.0, f"loading 250k special tokens took {elapsed:.1f}s"


def test_qwen35_ssm_geometry_is_bounded_like_its_siblings(runner_bin, tmp_path):
    """granitehybrid and nemotron_h bound these fields; qwen35's copy did not.

    The two sibling Mamba-style gates cap ssm_inner and ssm_state at
    MDL_DIM_MAX and conv_kernel at 8. qwen35's gate checks the ratios and the
    signs and nothing else, so a file could pass it with values whose product
    overflows the plain `int` that carries them:

        conv_dim = 2 * ssm_state * ssm_groups + ssm_inner

    at state 65536, groups 1 and inner 2147352576 is exactly 2^31 -- signed
    overflow, the same UB this file already refuses elsewhere -- and a
    negative conv_dim then makes check_shape's row test vacuous, so the qkv
    and conv1d tensors are admitted at any row count at all. The ratio tests
    are satisfied by construction here (inner / time_step_rank == state), so
    only a range check can catch it.
    """
    good = tmp_path / "q35.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-ornith.py", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_u32(good, tmp_path / "q35-inner.gguf",
                     "qwen35.ssm.state_size", 65536)
    bad = _patch_u32(bad, tmp_path / "q35-inner2.gguf",
                     "qwen35.ssm.time_step_rank", 32766)
    bad = _patch_u32(bad, tmp_path / "q35-inner3.gguf",
                     "qwen35.ssm.inner_size", 2147352576)

    assert _run(runner_bin, str(good)).returncode == 0, \
        "the unmodified fixture must run"
    proc = _run(runner_bin, str(bad))
    assert proc.returncode != 0
    err = proc.stderr.decode(errors="replace")
    assert "invalid qwen35 Gated DeltaNet geometry" in err, err[:400]


def test_negative_shared_expert_width_is_refused(runner_bin, tmp_path):
    """Only the upper bound was tested, so a negative width read as "absent".

    expert_shared_feed_forward_length is read through a `(int)` cast, and
    0x80000000 becomes INT_MIN -- which is not greater than MDL_DIM_MAX, so
    the gate passed it. Every later use asks `n_ff_shexp > 0`, so the shared
    expert's three tensors were never bound and shexp_add returned
    immediately: the always-on branch of the FFN silently vanished and the
    model answered as a different architecture with nothing said. The
    nemotron_h_moe gate has tested `< 0` all along.
    """
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / "moe")],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    good = tmp_path / "moe.shexp.gguf"
    bad = _patch_u32(good, tmp_path / "moe-shexp-neg.gguf",
                     "llama.expert_shared_feed_forward_length", 0x80000000)

    assert _run(runner_bin, str(good)).returncode == 0, \
        "the unmodified fixture must run"
    proc = _run(runner_bin, str(bad))
    assert proc.returncode != 0, "a negative shared-expert width must be refused"
    assert "shared-expert FFN width" in proc.stderr.decode(errors="replace")


def test_metadata_strings_are_not_echoed_to_the_terminal_raw(runner_bin, tmp_path):
    """general.architecture is attacker bytes, and the refusal path prints it.

    An unknown architecture is refused with a message that quotes the name --
    which is the FIRST thing a hostile file reaches, before any other gate.
    The value has no length limit and no character restriction, so raw bytes
    there can retitle the terminal, clear the screen and forge output that
    reads as the runner's own.
    """
    good = tmp_path / "esc.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    # "llama" is 5 bytes; the replacement is an ESC-led CSI of the same length
    bad = _patch_str_value(good, tmp_path / "esc-arch.gguf",
                           "general.architecture", b"\x1b[2Jx")

    proc = _run(runner_bin, str(bad))
    assert proc.returncode != 0, "an unknown architecture must be refused"
    err = proc.stderr.decode(errors="replace")
    assert "unsupported architecture" in err, err[:400]
    assert "\x1b" not in err, repr(err[:200])


def test_a_vocabulary_string_with_an_embedded_nul_is_refused(runner_bin, tmp_path):
    """The scalar-string rule was never applied to array ELEMENTS.

    gguf.c refuses an embedded NUL in a scalar string because the value is
    exposed as a C string and bytes past the NUL would be invisible to every
    consumer -- so the value validated and the value on disk differ. A
    vocabulary entry has exactly that exposure: tok_raw hands it out as a C
    string and engine.c takes its strlen to feed the constrained-decoding
    machine, which then acts on fewer bytes than the file declares.
    """
    good = tmp_path / "nul.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py", str(good)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = _patch_length_prefixed(good, tmp_path / "nul-token.gguf",
                                 b"<0x41>", b"AB\x00CDE")

    assert _run(runner_bin, str(good)).returncode == 0, \
        "the unmodified fixture must run"
    assert _run(runner_bin, str(bad)).returncode != 0, \
        "a vocabulary string with an embedded NUL must be refused"


def test_the_fixture_generator_refuses_an_unknown_option(tmp_path):
    """Every unrecognised token used to become the OUTPUT filename.

    `--quant-type q8_0 out.gguf` (one word wrong) consumed the flag as a name,
    then `q8_0` as a name, then `out.gguf` as a name, and wrote an F32 fixture
    while exiting 0 and printing `wrote out.gguf`. The gate downstream then ran
    on a model that reaches no quantized kernel at all -- verbatim the
    blindness the --quant flag was added to prevent, reintroducible by a typo
    in a Makefile line nobody reads again.
    """
    out = tmp_path / "typo.gguf"
    proc = subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--quant-type", "q8_0", str(out)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    assert proc.returncode != 0
    assert not out.exists()
    assert b"unknown option" in proc.stderr

    good = tmp_path / "good.gguf"
    assert subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py",
         "--quant", "q8_0", str(good)],
        cwd=ROOT, stdout=subprocess.DEVNULL, timeout=120).returncode == 0
    assert good.exists()
