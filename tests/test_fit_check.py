"""`--fit`: what a GGUF would cost on this machine, from its header alone.

The feature exists to answer "should I download this" before the bandwidth is
spent, so the load-bearing property is that it works on a file whose data
section is ABSENT — and, just as importantly, that making it work did not
weaken the normal loader, which refuses a file whose data section does not
cover the tensors it declares. That refusal is a safety property: it is what
stops a truncated or crafted file from pointing a tensor outside the mapping.
Both halves are asserted here.
"""
import json
import os
import pathlib
import re
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "test.gguf"
sys.path.insert(0, str(ROOT / "scripts"))
from gguf_fixture import kau, ku, ks, s  # noqa: E402


def run(runner_bin, *args, env=None):
    return subprocess.run([runner_bin, *args], cwd=ROOT, timeout=180,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)


@pytest.fixture(scope="module")
def header_only(tmp_path_factory):
    """The first 1 MiB of the toy fixture: header present, data section not."""
    if not FIXTURE.exists():
        pytest.skip("test.gguf not generated")
    whole = FIXTURE.read_bytes()
    cut = tmp_path_factory.mktemp("fit") / "head.gguf"
    # Enough for the toy fixture's metadata and tensor descriptors, far less
    # than its data. If this ever stops being a truncation, the test is void.
    n = min(len(whole) - 1, 1 << 20)
    cut.write_bytes(whole[:n])
    assert cut.stat().st_size < FIXTURE.stat().st_size
    return cut


def test_fit_reports_on_a_whole_file(runner_bin):
    p = run(runner_bin, "--fit", str(FIXTURE))
    out = p.stdout.decode()
    assert p.returncode == 0, p.stderr.decode()
    assert "weights" in out and "kv cache" in out and "verdict" in out


def test_fit_works_without_a_data_section(runner_bin, header_only):
    """The whole point: an answer from a header-only download."""
    p = run(runner_bin, "--fit", str(header_only))
    assert p.returncode == 0, p.stderr.decode()
    assert "verdict" in p.stdout.decode()


def test_header_only_sizes_match_the_whole_file(runner_bin, header_only):
    """A truncated file must not report a truncated model.

    `weights` comes from the tensor descriptors, not from how many bytes are
    actually present — so a 1 MiB slice of a larger file must still report the
    larger file's size. Getting this wrong would make every truncated header
    look like it fits.
    """
    def weights(path):
        out = run(runner_bin, "--fit", str(path)).stdout.decode()
        m = re.search(r"weights\s+([\d.]+) GiB", out)
        assert m, out
        return m.group(1)

    assert weights(header_only) == weights(FIXTURE)


def test_normal_load_still_refuses_the_truncated_file(runner_bin, header_only):
    """The safety property the header-tolerant path must not have weakened.

    gguf_open() rejects a file whose data section does not cover its declared
    tensors. `--fit` reads through a SEPARATE path; if it had instead relaxed
    the shared one, this would start loading and the refusal would be gone.
    """
    p = run(runner_bin, "-m", str(header_only), "-p", "hi", "-n", "1",
            "--temp", "0")
    assert p.returncode != 0, "the loader accepted a file with no data section"
    assert b"error" in p.stderr.lower()


def test_context_changes_the_kv_line(runner_bin):
    """-c feeds the estimate, so the answer tracks how it would be run."""
    small = run(runner_bin, "--fit", str(FIXTURE), "-c", "512").stdout.decode()
    large = run(runner_bin, "--fit", str(FIXTURE), "-c", "8192").stdout.decode()
    assert "ctx 512" in small and "ctx 8192" in large
    assert small != large


def test_parallel_slots_each_pay_a_cache(runner_bin):
    """--parallel N: the weights once, a KV cache per slot, as the server's
    load bills it; the cache line is all of them and says so."""
    def kv(*extra):
        # a context long enough that the toy cache prints above 0.00 GiB
        p = run(runner_bin, "--fit", str(FIXTURE), "-c", "4000000", *extra)
        assert p.returncode == 0, p.stderr.decode()
        out = p.stdout.decode()
        w = re.search(r"weights\s+([\d.]+) GiB", out).group(1)
        return out, w, float(re.search(r"kv cache\s+([\d.]+) GiB", out).group(1))
    one, w1, k1 = kv()
    three, w3, k3 = kv("--parallel", "3")
    assert "slots" not in one and "3 (--parallel)" in three
    assert w1 == w3 and k1 > 0.5
    assert k3 == pytest.approx(3 * k1, abs=0.011)


def test_fit_does_not_fetch(runner_bin):
    """A URL is not a path, and the runner does not speak HTTP.

    Recorded as a test because "just add a download" is the obvious next
    request and the answer is deliberately no — the README documents a ranged
    read instead.
    """
    p = run(runner_bin, "--fit", "https://example.invalid/model.gguf")
    assert p.returncode != 0
    assert b"http" not in p.stdout.lower()


def test_qwen4_fused_projections_and_split_engram(runner_bin, tmp_path):
    """Exporter row order is down/inject, QKV/gate and beta/alpha.

    The fixture packs each pair by concatenating its original row bytes.
    Its scaled table stores half the original values and a scale of two.
    """
    scripts = ROOT / "scripts"
    env = {**os.environ, "QWEN4EXP_TEST_HC_BF16": "1", "QWEN4EXP_TEST_CTX": "4096",
           "QWEN4EXP_TEST_FUSED": "0", "QWEN4EXP_TEST_PLE_SCALE": "0",
           "QWEN4EXP_TEST_MTP": "1", "QWEN4EXP_TEST_METADATA_SPLIT": "0"}
    separate, fused = (tmp_path / name for name in ("separate.gguf", "fused.gguf"))
    prefix = tmp_path / "parts"
    published = {"QWEN4EXP_TEST_FUSED": "1", "QWEN4EXP_TEST_PLE_SCALE": "1"}
    for path, layout in ((separate, {}), (fused, published), (
        prefix, {**published, "QWEN4EXP_TEST_METADATA_SPLIT": "1"},
    )):
        subprocess.run([sys.executable, scripts / "make-test-qwen4exp.py", path],
                       env={**env, **layout}, check=True, timeout=30)
    part1, part2, part3 = (tmp_path / f"parts-{i:05d}-of-00003.gguf" for i in (1, 2, 3))
    table = b"per_layer_token_embd.weight"
    table_part = part3.read_bytes()
    assert struct.unpack_from("<Q", part1.read_bytes(), 8)[0] == 0
    assert table not in part2.read_bytes() and table in table_part

    fit_args = ("--info", "fit", "--gpu", "off")
    p = run(runner_bin, "-m", str(part1), *fit_args, "-c", "128")
    assert p.returncode == 0 and b"4 layers" in p.stdout, p.stdout + p.stderr
    # R22.11: the CPU route is checked for the checked geometries only; this toy is another geometry, so it is
    # gated on every route (the seam stands in for a device)
    geo_note = b"Qwen4 inference is gated for this file: its geometry is not one checked"
    assert geo_note in p.stdout, p.stdout
    seam = {**{k: v for k, v in os.environ.items() if k != "RUNNER_ALLOW_UNVERIFIED_QWEN4"},
            "RUNNER_TEST_QWEN4_DEVICE_ROUTE": "1"}
    p = run(runner_bin, "-m", str(part1), "--info", "fit", "-c", "128", env=seam)
    assert p.returncode == 0 and geo_note in p.stdout, p.stdout + p.stderr
    # the CPU route admits the sparse attention up to the longest context checked (33,215)
    p = run(runner_bin, "-m", str(part1), *fit_args, "-c", "33216")
    assert p.returncode != 0 and b"33215" in p.stdout + p.stderr

    score_args = ("--score", "-p", "one two three four", "--gpu", "off", "-c", "128")
    load_env = {k: v for k, v in os.environ.items() if k != "RUNNER_ALLOW_UNVERIFIED_QWEN4"}
    # a geometry not checked is refused without the switch on the CPU route and on the device route
    # (no --gpu off; the seam stands in for a device), and says so
    dev_args = tuple(a for a in score_args if a not in ("--gpu", "off"))
    dev_env = {**load_env, "RUNNER_TEST_QWEN4_DEVICE_ROUTE": "1"}
    refused = b"Qwen4 text export: this file's geometry is not one checked against the publisher's reference"
    for args, env in ((score_args, load_env), (dev_args, dev_env)):
        for mode in ({}, {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "0"}):
            p = run(runner_bin, "-m", str(part1), *args, env={**env, **mode})
            assert p.returncode != 0 and not p.stdout
            assert refused in p.stderr, p.stderr
    # with the switch it runs, and says the geometry is not checked
    p = run(runner_bin, "-m", str(part1), *score_args, env={**load_env, "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"})
    assert p.returncode == 0 and b"geometry is not checked" in p.stderr, p.stderr

    def score(path, allowed=False):
        override = {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"} if allowed else {}
        p = run(runner_bin, "-m", str(path), *score_args, env={**load_env, **override})
        assert p.returncode == 0, p.stderr
        out = json.loads(p.stdout)
        # Fifteen letters and four three-byte SentencePiece word markers.
        assert len(out["logprobs"]) == 27
        return out["logprobs"], out["argmax"]

    scores = score(separate)
    assert scores == score(part1, allowed=True)
    scale = b"per_layer_token_embd.scale"
    part3.write_bytes(table_part.replace(scale, b"x" + scale[1:], 1))
    assert scores[0] != score(part1, allowed=True)[0]
    part3.write_bytes(table_part.replace(table, b"x" + table[1:], 1))
    p = run(runner_bin, "-m", str(part1), *fit_args, "-c", "128")
    assert p.returncode != 0 and b"missing tensor " + table in p.stdout + p.stderr
    table_backup = part3.with_suffix(".missing")
    part3.rename(table_backup)
    p = run(runner_bin, "-m", str(part1), *fit_args, "-c", "128")
    assert p.returncode != 0 and b"missing or unreadable split GGUF part 3/3" in p.stderr
    table_backup.rename(part3)

    whole = fused.read_bytes()
    pre = "tokenizer.ggml.pre"
    reexport = whole.replace(ks(pre, "qwen4"), ks(pre, "other"), 1)
    # Protect a re-export even if one of the two structural markers is removed.
    recurrent_key = b"qwen4exp.attention.recurrent_layers"
    for raw in (reexport, reexport.replace(recurrent_key, b"x" + recurrent_key[1:], 1)):
        fused.write_bytes(raw)
        p = run(runner_bin, "-m", str(fused), *score_args, env=load_env)
        assert p.returncode != 0 and refused in p.stderr

    fused.write_bytes(whole)
    p = run(runner_bin, "-m", str(fused), *fit_args, "--mtp", "-c", "128")
    assert p.returncode == 0 and b"1 NextN/MTP block charged" in p.stdout
    mtp_args = ("--mtp", "-p", "one two", "-n", "1", "--gpu", "off", "-c", "128")
    mtp_env = {**load_env, "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}
    p = run(runner_bin, "-m", str(fused), *mtp_args, env=mtp_env)
    assert p.returncode == 0, p.stderr

    ple_key = "qwen4exp.ple.layers"
    missing_ple = whole.replace(kau(ple_key, [1]), kau("x" + ple_key[1:], [1]), 1)
    wrong_layer = whole.replace(kau(ple_key, [1]), kau(ple_key, [0]), 1)
    no_geometry = whole
    for key in ("qwen4exp.attention.indexer.head_count", "qwen4exp.attention.indexer.key_length"):
        no_geometry = no_geometry.replace(ku(key, 2 if key.endswith("count") else 8), ku(key, 0), 1)
    for raw, error in ((missing_ple, b"ple.layers is required"),
                       (wrong_layer, b"invalid qwen4exp PLE geometry"),
                       (no_geometry, b"invalid qwen4exp attention.indexer geometry")):
        fused.write_bytes(raw)
        p = run(runner_bin, "-m", str(fused), *fit_args, "-c", "128")
        assert p.returncode != 0 and error in p.stdout + p.stderr

    index = b"blk.4.indexer.q_proj.weight"
    fused.write_bytes(whole.replace(index, b"x" + index[1:], 1))
    p = run(runner_bin, "-m", str(fused), *mtp_args, env=mtp_env)
    assert p.returncode != 0 and b"missing tensor " + index in p.stdout + p.stderr

    index = b"blk.3.indexer.q_proj.weight"
    fused.write_bytes(whole.replace(index, b"x" + index[1:], 1))
    p = run(runner_bin, "-m", str(fused), *fit_args, "-c", "128")
    assert p.returncode != 0 and b"missing tensor " + index in p.stdout + p.stderr

    name = b"blk.0.attn_qkv_gate.weight"
    raw = bytearray(whole)
    rows = raw.index(name) + len(name) + 4 + 8
    struct.pack_into("<Q", raw, rows, struct.unpack_from("<Q", raw, rows)[0] - 1)
    fused.write_bytes(raw)
    p = run(runner_bin, "-m", str(fused), *fit_args, "-c", "128")
    assert p.returncode != 0 and name + b" must have shape" in p.stdout + p.stderr


def _ple_header(path, arch="gemma4", ple_width=512, ffn=True):
    """Only descriptors, never weights: 8.5 GiB of Q8_0 PLE rows.

    Absolute byte anchor: Q8_0 stores 32 values in 34 bytes. The ordinary
    tied token/output table and BF16 model projection remain in the hot set.
    Every tensor a load binds is declared (R6.68.45: the fit's plan runs the
    loader's tensor binders, dry, and refuses a header they would refuse): the
    output norm, each block's norms, attention and FFN, and for gemma4 with a
    per-layer input width its projection norm and each block's PLE gate,
    projection and norm.
    """
    kv = [ks("general.architecture", arch),
          ku(f"{arch}.block_count", 64),
          ku(f"{arch}.embedding_length", 256),
          ku(f"{arch}.embedding_length_per_layer_input", ple_width),
          ku(f"{arch}.attention.head_count", 4),
          ku(f"{arch}.attention.head_count_kv", 1),
          # what a header the loader can plan declares (R6.68.29: the fit is
          # the loader's plan): the FFN width, and the head width gemma4
          # would otherwise take as 512, not the 64 these cases price
          *([ku(f"{arch}.feed_forward_length", 1024)] if ffn else []),
          ku(f"{arch}.attention.key_length", 64),
          ku(f"{arch}.context_length", 4096)]
    E, H, KV, HD, FF = 256, 4, 1, 64, 1024
    F32, BF16 = (0, 4), (30, 2)
    tensors = [("per_layer_token_embd.weight", 32768, 262144, 8, 34 / 32),
               ("token_embd.weight", E, 262144, 8, 34 / 32),
               ("per_layer_model_proj.weight", E, 32768, *BF16),
               ("output_norm.weight", E, 1, *F32)]
    ple = arch == "gemma4" and ple_width > 0
    if ple:
        tensors.append(("per_layer_proj_norm.weight", ple_width, 1, *F32))
    for i in range(64):
        b = f"blk.{i}."
        tensors += [(b + "attn_norm.weight", E, 1, *F32), (b + "ffn_norm.weight", E, 1, *F32),
                    (b + "attn_q.weight", E, H * HD, *BF16), (b + "attn_k.weight", E, KV * HD, *BF16),
                    (b + "attn_v.weight", E, KV * HD, *BF16),
                    (b + "attn_output.weight", H * HD, E, *BF16),
                    (b + "ffn_gate.weight", E, FF, *BF16), (b + "ffn_up.weight", E, FF, *BF16),
                    (b + "ffn_down.weight", FF, E, *BF16)]
        if ple:
            tensors += [(b + "inp_gate.weight", E, ple_width, *BF16),
                        (b + "proj.weight", ple_width, E, *BF16),
                        (b + "post_norm.weight", E, 1, *F32)]
    directory, offset = b"", 0
    for name, width, rows, kind, bytes_per_value in tensors:
        dims = struct.pack("<IQ", 1, width) if rows == 1 else struct.pack("<IQQ", 2, width, rows)
        directory += s(name) + dims + struct.pack("<IQ", kind, offset)
        offset += int(width * rows * bytes_per_value)
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kv))
    head += b"".join(kv) + directory
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head)
    cold = 32768 * 262144 // 32 * 34
    return len(head) + offset, cold


def test_eseries_fit_excludes_only_the_row_gathered_table(runner_bin, tmp_path):
    path = tmp_path / "ple-header.gguf"
    total, cold = _ple_header(path)
    p = run(runner_bin, "-m", str(path), "--info", "fit", "--gpu", "off", "-c", "512")
    assert p.returncode == 0, p.stderr.decode()
    out = p.stdout.decode()
    assert path.stat().st_size < 1 << 16   # descriptors: kilobytes for 8.7 GiB of tensors
    gib = 2 ** 30
    assert re.search(rf"weights\s+{total / gib:.2f} GiB", out), out
    assert re.search(rf"hot set\s+{(total - cold) / gib:.2f} GiB", out), out
    assert re.search(rf"row-gathered\s+{cold / gib:.2f} GiB", out), out
    assert "per-layer token embedding" in out
    available = re.search(r"available RAM\s+([\d.]+) GiB", out)
    if available and float(available[1]) > 0.2:
        # Each of 64 layers owns 1 KV head of 64 f16 channels on both sides,
        # plus the CPU worker pool matvec scratch reported by --info fit.
        # Rounding the live available-RAM and printed slack costs <0.01 GiB.
        kv = 64 * 64 * 2 * 2 * 512
        scratch = re.search(r"CPU matvec scratch\s+([\d.]+) MiB", out)
        scratch_bytes = float(scratch[1]) * (2 ** 20) if scratch else 0.0
        slack = re.search(r"verdict\s+FITS[^\n]*?([\d.]+) GiB to spare", out)
        assert slack, out
        assert abs(float(available[1]) - float(slack[1])
                   - (total - cold + kv + scratch_bytes) / gib) < 0.011, out


@pytest.mark.parametrize("arch,ple_width", [("llama", 512), ("gemma4", 0)])
def test_fit_does_not_discount_an_unrecognized_ple_table(runner_bin, tmp_path, arch, ple_width):
    path = tmp_path / "not-ple.gguf"
    _ple_header(path, arch, ple_width)
    p = run(runner_bin, "-m", str(path), "--info", "fit", "--gpu", "off")
    assert p.returncode == 0, p.stderr.decode()
    assert "hot set" not in p.stdout.decode()
    assert "row-gathered" not in p.stdout.decode()


def test_a_ple_table_the_loader_refuses_is_not_priced(runner_bin, tmp_path):
    """A gemma4 header declaring a per-layer input width (256) its table does
    not carry (32768 = 64 x 512): the loader refuses the table's shape, so the
    fit does too (R6.68.45), and prices no row-gathered set for it."""
    path = tmp_path / "not-ple.gguf"
    _ple_header(path, "gemma4", 256)
    p = run(runner_bin, "-m", str(path), "--info", "fit", "--gpu", "off")
    assert p.returncode == 1, p
    out = p.stdout.decode()
    assert re.search(r"verdict\s+WILL NOT LOAD .* the loader refuses this file: tensor "
                     r"per_layer_token_embd\.weight in blk\.0 has shape \[32768,262144\], "
                     r"expected \[16384,>=262144\]", out), out
    assert "row-gathered" not in out


# R3.48: deepseek2's KV as the loader lays it out. The absorbed form, the default, keeps one row a token and layer,
# kv_lora_rank + rope wide, which V reads too; RUNNER_MLA_NAIVE=1 keeps the header's head_count_kv x key_length, K and
# V each. The fit took the header's shape whatever the form: 10.7x the absorbed cache on DeepSeek-V2-Lite's geometry.
# Anchor: make-test-model.py's declared shapes (layers, heads = head_count_kv, key_length, kv_lora_rank, rope).
MLA_SHAPES = {
    "default": ([], 2, 4, 16, 16, 8),
    "v2-lite-attention": (["--mla-wide"], 2, 16, 192, 512, 64),
}


@pytest.mark.parametrize("naive", [False, True], ids=["absorbed", "naive"])
@pytest.mark.parametrize("shape", sorted(MLA_SHAPES))
def test_fit_and_the_loader_charge_deepseek2_kv_alike(runner_bin, tmp_path, shape, naive):
    args, layers, heads, key, lora, rope = MLA_SHAPES[shape]
    model = tmp_path / "ds.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--arch", "deepseek2", *args, str(model)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    per_tok = layers * 2 * heads * key * 2 if naive else layers * (lora + rope) * 2
    env = {k: v for k, v in os.environ.items() if k != "RUNNER_MLA_NAIVE"}
    if naive:
        env["RUNNER_MLA_NAIVE"] = "1"
    big, mid = 1 << 22, 1 << 14   # the fit allocates nothing; the load does
    fit = subprocess.run([runner_bin, "--fit", str(model), "-c", str(big), "--gpu", "off"], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180, env=env)
    assert fit.returncode == 0, fit.stderr.decode(errors="replace")
    fit_gib = float(re.search(r"kv cache\s+([\d.]+) GiB", fit.stdout.decode()).group(1))
    assert abs(fit_gib - per_tok * big / (1 << 30)) <= 0.006, (shape, naive, fit_gib)
    load = subprocess.run([runner_bin, "-m", str(model), "-v", "-p", "hi", "-n", "1", "-c", str(mid), "--gpu", "off",
                           "-t", "2"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180, env=env)
    err = load.stderr.decode(errors="replace")
    assert load.returncode == 0, err[-800:]
    load_mb = float(re.search(r"kv cache\s+([\d.]+) MB", err).group(1))
    assert abs(load_mb - per_tok * mid / 1e6) <= 0.06, (shape, naive, load_mb)


# R6.68.29: --info fit is the loader's own plan of the file (model_plan), not a
# second reading of its header. Three consequences, each held here.
G4_GEOM_FIT = re.compile(r"fit: \(geometry: .*?kv f16 (\d+)")
G4_GEOM_LOAD = re.compile(r"load: \(geometry: .*?kv (\d+) per token")


def _gemma4_without_key_length(tmp_path):
    model = tmp_path / "g4-nokey.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--arch", "gemma4",
                    "--head-dim", "512", "--omit-head-keys", str(model)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return model


def test_a_gemma4_header_without_key_length_fits_at_the_loaders_head_width(runner_bin, tmp_path):
    """gemma4's loader takes a 512-wide head when attention.key_length is absent
    (bind_meta_gemma4); the fit took n_embd / n_head, 16 here, and priced 256 B of
    KV a token for a load that lays out 8,192. Anchor: make-test-model.py's shape,
    2 layers x 2 KV heads x 512 x K and V x 2 bytes."""
    model = _gemma4_without_key_length(tmp_path)
    env = dict(os.environ, RUNNER_DEBUG_VRAM="1")
    fit = subprocess.run([runner_bin, "-m", str(model), "--info", "fit", "--gpu", "off", "-c", "256"],
                         cwd=ROOT, capture_output=True, timeout=120, env=env)
    load = subprocess.run([runner_bin, "-m", str(model), "-p", "hi", "-n", "1", "--gpu", "off",
                           "-t", "1", "-c", "256"], cwd=ROOT, capture_output=True, timeout=120, env=env)
    assert fit.returncode == 0 and load.returncode == 0, (fit.stderr, load.stderr)
    fit_kv = int(G4_GEOM_FIT.search(fit.stderr.decode()).group(1))
    load_kv = int(G4_GEOM_LOAD.search(load.stderr.decode()).group(1))
    assert fit_kv == load_kv == 2 * 2 * 512 * 2 * 2, (fit_kv, load_kv)


def test_a_header_the_loader_refuses_is_the_fits_answer(runner_bin, tmp_path):
    """A header the loader cannot plan will not load, and the fit says so as its
    verdict, with the loader's own reason, and exits 1 (as for any file it cannot
    clear for a load). This one declares no FFN width."""
    path = tmp_path / "no-ffn.gguf"
    _ple_header(path, "llama", 512, ffn=False)
    p = run(runner_bin, "-m", str(path), "--info", "fit", "--gpu", "off")
    assert p.returncode == 1, p
    out = p.stdout.decode()
    assert re.search(r"verdict\s+WILL NOT LOAD .* the loader refuses this file: "
                     r"missing model hyperparameters for arch 'llama'", out), out


def test_the_plans_quiet_lines_stay_quiet_only_for_the_fit(runner_bin, tmp_path):
    """The fit plans quietly (no family notes on its output); a load of the same
    file still prints them, because only the fit's plan may be quiet."""
    model = _gemma4_without_key_length(tmp_path)
    fit = run(runner_bin, "-m", str(model), "--info", "fit", "--gpu", "off", "-c", "256")
    load = run(runner_bin, "-m", str(model), "-p", "hi", "-n", "1", "--gpu", "off", "-t", "1",
               "-c", "256")
    assert b"gemma4:" not in fit.stdout + fit.stderr
    assert b"gemma4:" in load.stderr, load.stderr


# R6.68.45: the fit's plan runs the loader's tensor binders too, dry: every
# tensor the load would find, type and shape-check, none read (the fit opens
# the header alone, and no tensor has data through that handle).
def _pair(tmp_path, gen):
    """A recurrent hybrid fixture and its `.missing-ssm_d` twin."""
    prefix = tmp_path / "h"
    subprocess.run([sys.executable, ROOT / "scripts" / gen, str(prefix)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    return tmp_path / "h.gguf", tmp_path / "h.missing-ssm_d.gguf"


@pytest.mark.parametrize("gen", ["make-test-hybrid.py", "make-test-nemotron.py"],
                         ids=["granitehybrid", "nemotron_h"])
def test_a_file_the_tensor_binders_refuse_is_the_fits_answer(runner_bin, tmp_path, gen):
    """The fit said FITS for test-hybrid-batch.missing-ssm_d and
    test-bridge-nemo.missing-ssm_d while their load refused "missing tensor
    blk.0.ssm_d": its plan ran the metadata binders and never the tensor ones.
    The verdict is now the load's refusal, in the load's own words."""
    whole, broken = _pair(tmp_path, gen)
    load = run(runner_bin, "-m", str(broken), "-p", "hi", "-n", "1", "--gpu", "off", "-t", "1",
               "-c", "64")
    assert load.returncode != 0, load
    errors = [ln for ln in load.stderr.decode().splitlines() if ln.startswith("error: ")]
    assert errors and errors[0] == "error: missing tensor blk.0.ssm_d", load.stderr
    fit = run(runner_bin, "-m", str(broken), "--info", "fit", "--gpu", "off")
    assert fit.returncode == 1, fit
    out = fit.stdout.decode()
    assert re.search(r"verdict\s+WILL NOT LOAD .* the loader refuses this file: "
                     r"missing tensor blk\.0\.ssm_d", out), out
    assert run(runner_bin, "-m", str(whole), "--info", "fit", "--gpu", "off").returncode == 0


NO_READ = {
    # bind_layer reads each block's stored output scale (0.91 + 0.02 i here)
    "gemma4-output-scale": ("make-test-model.py", ["--gemma4-hetero"]),
    # bind_deltanet_mixer dequantizes the conv taps once
    "qwen35-conv-taps": ("make-test-ornith.py", []),
    # model_clef_bind refuses decision.scales by their values
    "clef-scales": ("make-test-clef.py", []),
}


@pytest.mark.parametrize("case", sorted(NO_READ))
def test_the_fits_dry_bind_reads_no_tensor(runner_bin, tmp_path, case):
    """Each file's load reads tensor values while it binds. Through the fit's
    header-only handle every tensor's data is NULL, so a read in the dry bind
    faults; the fit answers each one, and plans the same geometry the load
    lays out."""
    gen, args = NO_READ[case]
    model = tmp_path / "m.gguf"
    subprocess.run([sys.executable, ROOT / "scripts" / gen, *args, str(model)], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL)
    env = dict(os.environ, RUNNER_DEBUG_VRAM="1")
    fit = subprocess.run([runner_bin, "-m", str(model), "--info", "fit", "--gpu", "off", "-c", "256"],
                         cwd=ROOT, capture_output=True, timeout=120, env=env)
    assert fit.returncode == 0, (fit.returncode, fit.stderr)
    assert b"WILL NOT LOAD" not in fit.stdout, fit.stdout
    load = subprocess.run([runner_bin, "-m", str(model), "-p", "hi", "-n", "1", "--gpu", "off",
                           "-t", "1", "-c", "256"], cwd=ROOT, capture_output=True, timeout=120, env=env)
    assert load.returncode == 0, load.stderr
    fit_kv = int(G4_GEOM_FIT.search(fit.stderr.decode()).group(1))
    load_kv = int(G4_GEOM_LOAD.search(load.stderr.decode()).group(1))
    assert fit_kv == load_kv, (fit_kv, load_kv)


# R6.68.50: the agent-profile check is the plan's first step. It ran in
# model_bind_weights ahead of the plan, so the fit priced a file whose profile
# the load refuses.
PROFILE_REFUSALS = {
    "unknown-feature": ["--agent-feature", "future_attention_v99"],
    "mtp-feature": ["--agent-feature", "mtp"],
    "bad-digest": ["--agent-digest", "z" * 64],
}


def _profile_model(tmp_path, flags):
    model = tmp_path / "profile.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", *flags, str(model)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return model


@pytest.mark.parametrize("case", sorted(PROFILE_REFUSALS))
def test_an_agent_profile_the_load_refuses_is_the_fits_answer(runner_bin, tmp_path, case):
    """The fit's reason is the load's first error line, word for word."""
    model = _profile_model(tmp_path, PROFILE_REFUSALS[case])
    load = run(runner_bin, "-m", str(model), "-p", "hi", "-n", "1", "--gpu", "off", "-t", "1",
               "-c", "64")
    assert load.returncode != 0, load
    errors = [ln for ln in load.stderr.decode().splitlines() if ln.startswith("error: ")]
    assert errors, load.stderr
    fit = run(runner_bin, "-m", str(model), "--info", "fit", "--gpu", "off")
    assert fit.returncode == 1, fit
    verdict = [ln for ln in fit.stdout.decode().splitlines() if "verdict" in ln]
    assert verdict and "WILL NOT LOAD" in verdict[0], fit.stdout
    reason = verdict[0].split("the loader refuses this file: ", 1)[1]
    assert errors[0] == "error: " + reason, (errors[0], reason)


def test_a_valid_agent_profile_still_fits(runner_bin, tmp_path):
    model = _profile_model(tmp_path, ["--agent-profile"])
    fit = run(runner_bin, "-m", str(model), "--info", "fit", "--gpu", "off")
    assert fit.returncode == 0, fit
    assert b"WILL NOT LOAD" not in fit.stdout


def test_a_split_expert_moe_is_priced_as_sparse(runner_bin, tmp_path):
    """R6.68.53: the legacy layout of one tensor per expert (older Mixtral
    GGUFs) is a sparse MoE to the load, whose hot set discounts its banks
    (model_hot_set_bytes). The fit found routed banks by the name
    `_exps.weight`, which that layout never has, and priced the file as dense:
    no hot set, the whole file. make-test-moe.py's moe3 routes 1 of 2 experts
    in that layout."""
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / "m")],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    p = run(runner_bin, "-m", str(tmp_path / "m.moe3.gguf"), "--info", "fit", "--gpu", "off")
    assert p.returncode == 0, p
    out = p.stdout.decode()
    assert "MoE 2 experts, 1 used" in out, out
    assert "only the routed experts a token actually uses" in out, out


# R6.68.55: qwen4exp's context cap. This build runs the sparse-attention
# indexer dense, which is exact only up to its top_k (2048 in the fixture, as
# in the real Qwen3.8-Flash-Next file). The check sat in the bind, which runs
# before any context is set, and never fired: a default load took 4096.
def _qwen4exp(tmp_path, train_ctx):
    model = tmp_path / "q.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", str(model)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, QWEN4EXP_TEST_CTX=str(train_ctx)))
    return model


def test_qwen4exp_refuses_a_context_past_its_indexer_top_k(runner_bin, tmp_path):
    model = _qwen4exp(tmp_path, 8192)
    load = run(runner_bin, "-m", str(model), "-p", "hi", "-n", "1", "--gpu", "off", "-t", "1",
               "-c", "4096")
    assert load.returncode != 0, load
    assert b"admits contexts up to 2048 tokens (asked 4096)" in load.stderr, load.stderr
    fit = run(runner_bin, "-m", str(model), "--info", "fit", "--gpu", "off", "-c", "4096")
    assert fit.returncode == 1, fit
    assert re.search(r"WILL NOT LOAD .* admits contexts up to 2048 tokens \(asked 4096\)",
                     fit.stdout.decode()), fit.stdout


def test_qwen4exp_holds_a_default_context_to_its_indexer_top_k(runner_bin, tmp_path):
    model = _qwen4exp(tmp_path, 8192)
    load = run(runner_bin, "-m", str(model), "-p", "hi", "-n", "1", "--gpu", "off", "-t", "1")
    assert load.returncode == 0, load
    assert b"| ctx 2048 |" in load.stdout + load.stderr, load.stderr
    fit = run(runner_bin, "-m", str(model), "--info", "fit", "--gpu", "off")
    assert fit.returncode == 0, fit
    assert b"at ctx 2048" in fit.stdout, fit.stdout
    assert b"Qwen4 inference is gated" not in fit.stdout


def test_a_router_past_the_device_caps_runs_on_the_cpu_and_the_fit_says_so(runner_bin, tmp_path):
    """R6.68.67: a device bank's router takes at most so many experts and picks
    a token (CUDA 512 and 256, Metal 256 and 256). Every CUDA route clamped past
    them and nothing refused, so such a model was routed among a subset of its
    experts on the device alone (the class of 2026-10-07, when the cap was 256).
    The load now runs it on the CPU and says why, and --info fit says the same
    words. make-test-moe.py's wide file routes 2 of 520."""
    gpu = json.loads(run(runner_bin, "--caps").stdout).get("gpu") or {}
    if not gpu.get("name"):
        pytest.skip("no GPU device in this build or on this machine")
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / "m")],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, MOE_TEST_WIDE="520"))
    model = tmp_path / "m.wide.gguf"
    load = run(runner_bin, "-m", str(model), "-p", "hi", "-n", "1", "-t", "1", "-c", "64")
    assert load.returncode == 0, load
    said = [ln for ln in load.stderr.decode().splitlines() if ln.startswith("gpu: this model routes")]
    assert said, load.stderr
    fit = run(runner_bin, "-m", str(model), "--info", "fit")
    assert fit.returncode == 0, fit
    marker = "present, but the load runs on the CPU: "
    lines = [ln for ln in fit.stdout.decode().splitlines() if marker in ln]
    assert lines, fit.stdout
    reason = lines[0].split(marker, 1)[1]
    assert "routes 2 of 520 experts" in reason, reason
    assert said[0].startswith("gpu: " + reason + ","), (said[0], reason)


def _wide_moe(tmp_path, name, experts, used):
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", str(tmp_path / name)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, MOE_TEST_WIDE=str(experts),
                            MOE_TEST_WIDE_USED=str(used)))
    return tmp_path / f"{name}.wide.gguf"


def test_a_router_picking_past_the_host_selection_is_refused_not_run(runner_bin, tmp_path):
    """R6.68.89: the host keeps a token's picked experts in arrays of 256.
    The MoE binder held expert_used_count to expert_count (up to 1024) only,
    so a file picking 257 loaded and the first token wrote past those arrays
    (SIGSEGV). The bind refuses it now, for every MoE binder, and --info fit
    says the same words. 256 still runs."""
    model = _wide_moe(tmp_path, "over", 258, 257)
    load = run(runner_bin, "-m", str(model), "-p", "hi", "-n", "1", "--gpu", "off",
               "-t", "1", "-c", "64")
    assert load.returncode == 1, load
    said = [ln for ln in load.stderr.decode().splitlines()
            if "picks 257 experts a token" in ln]
    assert said, load.stderr
    fit = run(runner_bin, "-m", str(model), "--info", "fit", "--gpu", "off")
    assert said[0].removeprefix("error: ") in (fit.stdout + fit.stderr).decode(), fit
    edge = _wide_moe(tmp_path, "edge", 258, 256)
    ok = run(runner_bin, "-m", str(edge), "-p", "hi", "-n", "1", "--gpu", "off",
             "-t", "1", "-c", "64")
    assert ok.returncode == 0, ok


def test_fit_reads_every_part_of_a_split_model(runner_bin, tmp_path):
    """A model published in several parts (<prefix>-00001-of-0000N.gguf) keeps
    each part's tensors in that part's own table. The fit check opened the
    first part alone, so the loader's plan looked for a tensor that lives in
    a later part and the answer was "WILL NOT LOAD ... missing tensor" for a
    file the loader takes (found 2026-11-15 on both split trunks of the
    support list, on a complete 2-part file). The header read now covers the
    whole set, as the load does."""
    if not FIXTURE.exists():
        pytest.skip("test.gguf not generated")
    prefix = tmp_path / "shards"
    subprocess.run([sys.executable, ROOT / "scripts/gguf-split.py", str(FIXTURE), str(prefix), "2"],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    parts = sorted(tmp_path.glob("shards-0000?-of-00002.gguf"))
    assert len(parts) == 2

    def report(path):
        p = run(runner_bin, "--fit", str(path), "--gpu", "off", "-c", "512")
        return p, [l for l in p.stdout.decode().splitlines()
                   if not l.startswith(("fit:", "  available RAM", "  verdict", "  parts"))]

    whole, whole_lines = report(FIXTURE)
    assert whole.returncode == 0 and len(whole_lines) >= 3, whole.stdout
    # the premise: the first part alone is not the model. Its own table must
    # lack tensors, or this test would pass on a reader of one part.
    first_alone = tmp_path / "alone.gguf"
    first_alone.write_bytes(parts[0].read_bytes())
    alone = run(runner_bin, "--fit", str(first_alone), "--gpu", "off", "-c", "512")
    assert alone.returncode != 0, "the first part alone must not read as a whole model"

    for path in parts:                       # either part names the set
        p, lines = report(path)
        assert p.returncode == 0, (p.stdout, p.stderr)
        assert b"WILL NOT LOAD" not in p.stdout
        assert lines == whole_lines          # the model, weights and cache lines of the whole file
        assert b"  parts         2 files; the sizes below are the whole set's" in p.stdout

    # a missing part is named; the answer is never given from the parts at hand
    parts[1].unlink()
    p = run(runner_bin, "--fit", str(parts[0]), "--gpu", "off", "-c", "512")
    assert p.returncode != 0 and b"part 2/2" in p.stderr, (p.stdout, p.stderr)
    assert b"verdict" not in p.stdout or b"WILL NOT LOAD" not in p.stdout


def test_fit_on_a_split_model_reads_no_tensor_data(runner_bin, tmp_path):
    """The fit check must answer before the bandwidth is spent, for a split
    model too: each part cut down to its header gives the report the whole
    files give. (A second read found that the split test above used complete
    parts, so a header read that opened the parts with their data would have
    passed it.)"""
    if not FIXTURE.exists():
        pytest.skip("test.gguf not generated")
    prefix = tmp_path / "shards"
    subprocess.run([sys.executable, ROOT / "scripts/gguf-split.py", str(FIXTURE), str(prefix), "2"],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    parts = sorted(tmp_path.glob("shards-0000?-of-00002.gguf"))
    whole = [l for l in run(runner_bin, "--fit", str(parts[0]), "--gpu", "off", "-c", "512").stdout.decode().splitlines()
             if not l.startswith(("fit:", "  available RAM", "  verdict"))]
    assert len(whole) >= 4

    def fits(path):
        return run(runner_bin, "--fit", str(path), "--gpu", "off", "-c", "512").returncode == 0

    # cut each part to the shortest prefix that still opens (its header), found by halving
    cuts = {}
    for p in parts:
        data = p.read_bytes()
        lo, hi = 0, len(data)                       # the header ends in (lo, hi]
        while hi - lo > 64:
            mid = (lo + hi) // 2
            p.write_bytes(data[:mid])
            lo, hi = (lo, mid) if fits(parts[0]) else (mid, hi)
        p.write_bytes(data[:hi])
        cuts[p.name] = (hi, len(data))
        # a real cut: most of the part, its tensor data, is gone
        assert hi < len(data) - 4096, cuts
    got = run(runner_bin, "--fit", str(parts[0]), "--gpu", "off", "-c", "512")
    assert got.returncode == 0, (got.stdout, got.stderr, cuts)
    lines = [l for l in got.stdout.decode().splitlines()
             if not l.startswith(("fit:", "  available RAM", "  verdict"))]
    assert lines == whole, cuts
    # and the loader still refuses the cut set: the header read did not weaken it
    p = run(runner_bin, "-m", str(parts[0]), "-p", "hi", "-n", "1", "--gpu", "off")
    assert p.returncode != 0
