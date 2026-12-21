"""Muse-Glimmer-1.5 on the model side.

1.5 is the 30B's muse-glimmer architecture: the same blocks and tensor banks, 52 of them at 6656 wide. Its files
differ from the 30B's in two ways:
  * a declared context of 1,048,576 tokens, where the 30B declares 131,072;
  * Meta's INT4-Q4_K file declares three keys Unsloth's UD-Q5_K_XL and Q8_0 omit: rope.freq_base_swa (equal to the
    main base), rope.dimension_count and vocab_size (the embedding's rows).

These tests pin what that means on fixtures scaled down to keep the shape (--muse15-keys writes Meta's key set at
Meta's values):
  * Meta's key set scores exactly as Unsloth's shape does. A different SWA base moves the scores, so the identity
    is the keys being equal, not the key going unread.
  * A vocab_size the embedding contradicts is refused.
  * A 1M-token file is admitted at its declared context and still defaults to 4096. A short prompt scores the same
    with the cache sized for 1M as at 256. That is admission, not long-context numerics, which these fixtures do
    not reach and nothing here claims.
  * On Metal, at the files' own quant types (Q4_K for Meta; Q5_K, Q6_K and Q8_0 for Unsloth's mixes), an adapter on
    all seven block-zero projections serves on the device as the CPU scores it, solo and chunked, past the
    fixture's 32-token window. --train-gpu gives the CPU run's adapter byte for byte, with the same losses and every
    product on the device.
The publisher-reference fidelity of the real files is a separate, real-file check.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LONG = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree while the cat watches"


def _make(tmp_path, name, *extra):
    path = tmp_path / f"{name}.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--muse-glimmer", *extra, str(path)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return path


def _score(runner_bin, model, out, gpu="off", chunked=False, ctx=256, *extra):
    env = {**os.environ, "RUNNER_SCORE_CHUNKED": "1" if chunked else "0", "RUNNER_METAL_MM": "0"}
    p = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", gpu, "-t", "2", "-c", str(ctx),
                        *map(str, extra), "--score", "-p", LONG, "--score-out", str(out)], cwd=ROOT,
                       capture_output=True, timeout=300, env=env)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")), None)
    return json.loads(pathlib.Path(out).read_text())["logprobs"], rec, err


def test_metas_key_set_scores_as_unsloths_shape(runner_bin, tmp_path):
    plain, _, _ = _score(runner_bin, _make(tmp_path, "plain"), tmp_path / "p.json")
    keys, _, _ = _score(runner_bin, _make(tmp_path, "keys", "--muse15-keys"), tmp_path / "k.json")
    keys1m, _, _ = _score(runner_bin, _make(tmp_path, "keys1m", "--muse15-keys", "--ctx", "1048576"),
                          tmp_path / "m.json")
    assert len(plain) > 100 and keys == plain and keys1m == plain


def test_a_different_swa_base_is_read(runner_bin, tmp_path):
    # the negative control for the identity above: had freq_base_swa gone unread, these would match too
    plain, _, _ = _score(runner_bin, _make(tmp_path, "plain"), tmp_path / "p.json")
    other, _, _ = _score(runner_bin, _make(tmp_path, "swa", "--muse-swa-base", "500000"), tmp_path / "s.json")
    assert max(abs(a - b) for a, b in zip(plain, other)) > 1e-2


def test_a_vocab_size_the_embedding_contradicts_is_refused(runner_bin, tmp_path):
    bad = _make(tmp_path, "voc", "--muse-vocab-size", "260")   # the fixture's embedding has 259 rows
    p = subprocess.run([str(runner_bin), "-m", str(bad), "-p", "hi", "-n", "1", "--gpu", "off"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode != 0
    assert "muse-glimmer.vocab_size declares 260 tokens but token_embd.weight has 259 rows" in p.stderr, p.stderr
    ok = subprocess.run([str(runner_bin), "-m", str(_make(tmp_path, "keys", "--muse15-keys")), "-p", "hi", "-n", "1",
                         "--gpu", "off"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert ok.returncode == 0, ok.stderr[-800:]


def test_a_million_token_file_is_admitted_not_validated(runner_bin, tmp_path):
    m = _make(tmp_path, "keys1m", "--muse15-keys", "--ctx", "1048576")
    fit = lambda *a: subprocess.run([str(runner_bin), "--fit", str(m), *a], cwd=ROOT, capture_output=True,
                                    text=True, timeout=120)
    default, full = fit(), fit("-c", "1048576")
    assert default.returncode == 0 and "at ctx 4096" in default.stdout, default.stdout   # min(declared, 4096)
    assert full.returncode == 0 and "FITS" in full.stdout and "at ctx 1048576" in full.stdout, full.stdout
    # the cache sized for the whole declared context changes nothing a short prompt reads
    short, _, _ = _score(runner_bin, m, tmp_path / "s.json")
    whole, _, _ = _score(runner_bin, m, tmp_path / "w.json", "off", False, 1048576)
    assert whole == short


def _metal(runner_bin):
    caps = json.loads(subprocess.run([str(runner_bin), "--caps"], capture_output=True, text=True).stdout)
    return (caps.get("gpu") or {}).get("backend") == "metal"


def _wide15(runner_bin, tmp_path, quant):
    f32 = _make(tmp_path, "muse15_wide", "--wide", "--muse15-keys", "--ctx", "1048576")
    if quant == "f32":
        return f32
    out = tmp_path / f"muse15_wide_{quant}.gguf"
    p = subprocess.run([str(runner_bin), "-m", str(f32), "--quantize", str(out), "--quant", quant], cwd=ROOT,
                       capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-400:]
    return out


@pytest.mark.parametrize("quant", ["f32", "q4_k", "q5_k", "q6_k", "q8_0"])
def test_metal_serves_the_15_shape_as_the_cpu(runner_bin, tmp_path, quant):
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    m = _wide15(runner_bin, tmp_path, quant)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(m), str(tmp_path / "ad")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL, env={**os.environ, "LORA_TARGETS": "all", "LORA_ALPHA": "16"})
    ad = tmp_path / "ad.adapter.gguf"
    for chunked in (False, True):
        base, _, _ = _score(runner_bin, m, tmp_path / "b.json", "off", chunked)
        cpu, _, _ = _score(runner_bin, m, tmp_path / "c.json", "off", chunked, 256, "--lora", ad)
        dev, rec, err = _score(runner_bin, m, tmp_path / "d.json", "99", chunked, 256, "--lora", ad)
        assert rec["backend"] == "metal" and rec["gpu_layers"] == rec["layers"] and not rec["fallback"], rec
        assert len(cpu) == len(dev) == len(base) > 32   # past the fixture's 32-token window
        if chunked:
            assert rec["paths"]["keep"]["rows_max"] > 1, rec
        else:
            assert set(rec["paths"]) == {"solo"} and rec["paths"]["solo"]["rows_max"] == 1, rec
        assert "adapter on device" in err, err[-800:]
        assert max(abs(x - y) for x, y in zip(cpu, dev)) < 1e-4
        assert max(abs(x - y) for x, y in zip(base, cpu)) > 1e-2


@pytest.mark.parametrize("quant", ["q4_k", "q5_k", "q6_k", "q8_0"])
def test_metal_training_on_the_15_shape_gives_the_cpus_adapter(runner_bin, tmp_path, quant):
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    m = _wide15(runner_bin, tmp_path, quant)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the runner trains the adapter and the adapter learns the corpus. " * 4)
    runs = {}
    for arm, extra in (("cpu", ()), ("dev", ("--train-gpu",))):
        out = tmp_path / f"{arm}.gguf"
        p = subprocess.run([str(runner_bin), "train", str(corpus), "-m", str(m), "--steps", "4", "--lr", "3e-3",
                            "-s", "19", "-t", "2", "--train-ctx", "16", "--out", str(out), *extra], cwd=ROOT,
                           capture_output=True, timeout=300, env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
        err = p.stderr.decode(errors="replace")
        assert p.returncode == 0, err[-800:]
        runs[arm] = (out.read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, out)
    (ac, lc, _, _), (ad, ld, ed, od) = runs["cpu"], runs["dev"]
    assert len(ld) == 4 and ld == lc and ad == ac
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", ed)
    assert len(counts) == 4 and all(int(a) > 0 and int(b) > 0 for a, b in counts), ed[-800:]
    prod = json.loads(pathlib.Path(str(od) + ".train.json").read_text())["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] == 65 and prod["tensors_on_cpu"] == 0, prod
