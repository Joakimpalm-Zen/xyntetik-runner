"""NVFP4 is two-level: block scales inside the blocks AND a per-tensor F32
companion `<base>.scale` beside the weight. The block decode was verified
byte-identical against llama.cpp; what shipped wrong was never applying the
companion, so every NVFP4 weight came out too large by 1/scale (measured at
roughly 7,200x on a real file). This gate holds an absolute anchor: the same
values written as plain F32 with the companion folded in."""

import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
GEN = ROOT / "scripts" / "make-test-model.py"
PROBE = ROOT / "scripts" / "nvfp4-probe.py"


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    d = tmp_path_factory.mktemp("nvfp4")
    out = {}
    for mode in ("nvfp4", "nvfp4-dequant", "nvfp4-fork40"):
        path = d / f"{mode}.gguf"
        subprocess.run([sys.executable, GEN, path, "--quant", mode],
                       check=True, cwd=ROOT)
        out[mode] = path
    return out


def score(runner_bin, model, gpu="off"):
    r = subprocess.run([runner_bin, "-m", model, "--score", "-p",
                        "the quick brown fox jumps over the lazy dog",
                        "--gpu", gpu],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout), r.stderr


def test_companion_scale_is_applied(runner_bin, fixtures):
    nv, _ = score(runner_bin, fixtures["nvfp4"])
    f32, _ = score(runner_bin, fixtures["nvfp4-dequant"])
    assert nv["n_scored"] == f32["n_scored"] > 3
    diffs = [abs(a - b) for a, b in zip(nv["logprobs"], f32["logprobs"])]
    # block decode x companion in F32 versus dot(raw) * companion: the two
    # differ only by float reassociation, never by the 256x the companion is
    assert max(diffs) < 1e-4, max(diffs)


def _gpu_backend(runner_bin):
    caps = subprocess.run([runner_bin, "--caps"], capture_output=True,
                          text=True, timeout=30, cwd=ROOT)
    gpu = json.loads(caps.stdout).get("gpu") or {}
    return gpu.get("backend")


def test_gpu_auto_matches_the_cpu_and_says_which_path_ran(runner_bin, fixtures, tmp_path):
    """CUDA applies the companion in its matvec tails, so under --gpu auto a
    CUDA box must actually run the NVFP4 fixture on the device (gpu_layers in
    the receipt profile) and agree with the CPU run to reduction-order
    residue. Metal applies a companion only on selected recurrent and shared expert
    projections (tests/test_nemotron_metal.py), so this fixture's scaled
    attention and FFN keep the whole model on the CPU there, by name: --gpu auto
    IS the CPU run, bit for bit; the same on a box with no GPU at all. A
    silently unscaled device run would be off by 256x."""
    off, _ = score(runner_bin, fixtures["nvfp4"], gpu="off")
    auto, err = score(runner_bin, fixtures["nvfp4"], gpu="auto")
    backend = _gpu_backend(runner_bin)
    if backend == "cuda":
        rec = tmp_path / "auto.json"
        r = subprocess.run([runner_bin, "-m", fixtures["nvfp4"], "-p", "the quick",
                            "-n", "2", "--temp", "0", "--gpu", "auto", "--transcript", str(rec)],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        prof = json.loads(rec.read_bytes())["profile"]
        assert prof["gpu_layers"] > 0, "CUDA declined the NVFP4 fixture: " + r.stderr
        diffs = [abs(a - b) for a, b in zip(off["logprobs"], auto["logprobs"])]
        assert max(diffs) < 1e-3, max(diffs)
    else:
        assert off["logprobs"] == auto["logprobs"]
        if backend == "metal":
            assert auto["score_route"]["backend"] == "cpu"
            assert "carries a per-tensor scale companion" in err


def test_probe_reads_the_companion(fixtures):
    r = subprocess.run([sys.executable, PROBE, fixtures["nvfp4"]],
                       capture_output=True, text=True, check=True)
    assert ".scale = 0.00390625" in r.stdout and "plausible" in r.stdout \
        and "NOT plausible" not in r.stdout, r.stdout


def test_fork_layout_is_refused_by_name(runner_bin, fixtures):
    """At least one third-party quantizer writes ggml type 40 with fp16
    sub-block scales, 40 bytes per 64 elements, where ggml's block_nvfp4 is
    36 (UE4M3 scales). Decoded as ggml's layout every row is misaligned and
    the model answers NaN with no error (seen on a real 4B file, CPU and CUDA
    alike). The loader measures the span between tensor offsets and refuses
    the variant by name instead."""
    r = subprocess.run([runner_bin, "-m", fixtures["nvfp4-fork40"], "-p", "hi", "-n", "1",
                        "--gpu", "off"], capture_output=True, text=True, timeout=120)
    assert r.returncode != 0
    assert "40 bytes per 64" in r.stderr and "fp16 sub-block scales" in r.stderr, r.stderr
    assert "blk.0." in r.stderr, "the refusal must name the tensor"


@pytest.mark.parametrize("place", ["first", "last"])
def test_fork_layout_is_refused_wherever_its_tensor_sits(runner_bin, tmp_path, place):
    """R6.68.48: the refusal measures the span from a tensor's data to the
    next tensor's, and for the LAST tensor in the file to the file's end. The
    last case compared an address in the mapping with an offset in the file,
    so its span came out 0 and a file whose fork-layout tensor was the last
    one loaded as garbage. The same tensor, first and last, is refused."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import gguf_fixture as gf
    n = 64 * 16                       # 16 blocks: 576 bytes in ggml's layout
    fork = bytes(n // 64 * 40)        # the fork's 640
    tensors = [("blk.0.attn_q.weight", [n, 1], fork, gf.T_NVFP4),
               ("blk.0.attn_norm.weight", [8], gf.ones(8))]
    if place == "last":
        tensors.reverse()
    path = tmp_path / f"fork40-{place}.gguf"
    gf.write_gguf(path, tensors, [], announce=False)
    r = subprocess.run([runner_bin, "-m", path, "-p", "hi", "-n", "1", "--gpu", "off"], capture_output=True, text=True, timeout=120)
    assert r.returncode != 0
    assert "40 bytes per 64" in r.stderr and "blk.0.attn_q.weight" in r.stderr, r.stderr

