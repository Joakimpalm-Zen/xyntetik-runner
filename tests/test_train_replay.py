"""R17.9(b): runner attest replay verifies .train.json runs before and after replay.

A verifier takes a training record (.train.json), validates schema, signature
(--trust-key), runner version, build compatibility (T3=1 for cpu-t3-exact, or
exact matching binary with --allow-same-binary for cpu-same-binary) and every
cited input hash before loading weights or training, then replays on the CPU
and compares the resulting artifact sha256 byte for byte.
"""
import hashlib
import json
import math
import os
import pathlib
import platform
import shutil
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS = "the runner trains the adapter and the adapter learns the corpus. " * 3


@pytest.fixture(scope="module")
def runner_bin():
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.exists():
        pytest.skip("runner binary not built")
    return exe


def _flavor(runner_bin):
    p = subprocess.run([str(runner_bin), "--version"], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, check=True, text=True, timeout=30)
    return "t3" if "(t3)" in p.stdout else "default"


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _flip_last_byte(path):
    b = bytearray(pathlib.Path(path).read_bytes())
    b[-1] ^= 1
    pathlib.Path(path).write_bytes(bytes(b))


def _write_npy(path, descr, shape, payload):
    dims = ", ".join(str(s) for s in shape)
    hdr = "{'descr': '%s', 'fortran_order': False, 'shape': (%s), }" % (descr, dims)
    hdr += " " * ((64 - (10 + len(hdr) + 1) % 64) % 64) + "\n"
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr.encode() + payload)


def _write_teacher(d, lines, k=4, pos=5, mass=0.8):
    d.mkdir(parents=True, exist_ok=True)
    ids, lps = [], []
    for l in lines:
        for p in range(pos):
            if p < len(l["completion_tokens"]):
                t = l["completion_tokens"][p]
                row = [t] + [3 + (t * (j + 3)) % 250 for j in range(k - 1)]
                w = [2.0 ** -j for j in range(k)]
                lp = [math.log(mass * x / sum(w)) for x in w]
            else:
                row, lp = [0] * k, [0.0] * k
            ids += row
            lps += lp
    shape = (len(lines), pos, k)
    _write_npy(d / "topk_idx.npy", "<i4", shape, struct.pack("<%di" % len(ids), *ids))
    _write_npy(d / "topk_logp.npy", "<f4", shape, struct.pack("<%df" % len(lps), *lps))


def _run(exe, args, cwd=ROOT):
    return subprocess.run([str(exe), *map(str, args)], cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, timeout=600)


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    d = tmp_path_factory.mktemp("replay")
    subprocess.run([sys.executable, str(ROOT / "scripts/make-test-model.py"), str(d / "base.gguf")],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    (d / "corpus.txt").write_text(CORPUS, encoding="utf-8")
    (d / "rows.jsonl").write_text(
        json.dumps({"prompt": "the runner trains", "completion": " the adapter", "weight": 1.0}) + "\n" +
        json.dumps({"prompt": "the adapter learns", "completion": " the corpus", "weight": 0.5}) + "\n",
        encoding="utf-8")
    id_rows = [
        {"prompt_tokens": [1, 5, 9], "completion_tokens": [11, 17, 23, 29, 31]},
        {"prompt_tokens": [1, 7], "completion_tokens": [13, 19, 21, 25]},
    ]
    (d / "id_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in id_rows), encoding="utf-8")
    _write_teacher(d / "teacher", id_rows)
    (d / "pairs.jsonl").write_text(
        json.dumps({"prompt": "the runner trains", "chosen": " the adapter", "rejected": " the corpus"}) + "\n" +
        json.dumps({"prompt": "the adapter learns", "chosen": " the corpus", "rejected": " the runner"}) + "\n",
        encoding="utf-8")
    return d


def _replay_flags(rec_path):
    rec = json.loads(pathlib.Path(rec_path).read_text(encoding="utf-8"))
    return ["--allow-same-binary"] if rec.get("determinism") == "cpu-same-binary" else []


def test_replay_verifies_relocated_dense_ce_and_requires_same_binary_on_default(runner_bin, fx, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(fx / "base.gguf", work / "base.gguf")
    shutil.copy(fx / "corpus.txt", work / "corpus.txt")
    out = work / "ad.gguf"
    p = _run(runner_bin, ["-m", work / "base.gguf", "--train", work / "corpus.txt",
                          "--train-steps", "4", "--lr", "3e-3", "--train-out", out, "-t", "2", "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    want_sha = _sha(out)
    rec_path = pathlib.Path(f"{out}.train.json")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))

    # Copy only record, base and data into a fresh directory (no adapter on disk)
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.copy(work / "base.gguf", moved / "base.gguf")
    shutil.copy(work / "corpus.txt", moved / "corpus.txt")
    shutil.copy(rec_path, moved / "ad.gguf.train.json")

    # R17.9: only a clean, stamped T3 build writes cpu-t3-exact; any other record replays as same-binary
    if rec["determinism"] != "cpu-t3-exact":
        assert rec["determinism"] == "cpu-same-binary"
        refused = _run(runner_bin, ["attest", "replay", moved / "ad.gguf.train.json"])
        assert refused.returncode == 2
        assert "MISMATCH determinism" in refused.stdout
        verdict = _run(runner_bin, ["attest", "replay", moved / "ad.gguf.train.json", "--allow-same-binary", "-t", "1"])
    else:
        assert _flavor(runner_bin) == "t3", rec
        verdict = _run(runner_bin, ["attest", "replay", moved / "ad.gguf.train.json", "-t", "1"])

    assert verdict.returncode == 0, verdict.stdout + verdict.stderr
    assert f"VERIFIED ad.gguf sha256 {want_sha}" in verdict.stdout
    assert not list(moved.glob("*.tmp")) and not (moved / "ad.gguf").exists()


def test_replay_covers_options_resume_dpo_teacher_and_full_weight(runner_bin, fx, tmp_path):
    d = tmp_path / "modes"
    d.mkdir()
    for name in ("base.gguf", "rows.jsonl", "id_rows.jsonl", "pairs.jsonl"):
        shutil.copy(fx / name, d / name)
    shutil.copytree(fx / "teacher", d / "teacher")

    # 1. --no-bos + --kv-f32 + --train-batch 1 + cosine schedule (tests position-mean when batch=1)
    m1 = d / "nobos-cos.gguf"
    p = _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "rows.jsonl", "--no-bos", "--train-kv-f32",
                          "--train-batch", "1", "--lr-schedule", "cosine", "--lr-warmup", "1",
                          "--train-steps", "3", "--lr", "3e-3", "--train-out", m1, "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    r = _run(runner_bin, ["attest", "replay", f"{m1}.train.json", *_replay_flags(f"{m1}.train.json")])
    assert r.returncode == 0 and f"VERIFIED nobos-cos.gguf sha256 {_sha(m1)}" in r.stdout

    # 2. Continued --lora with --lora-scale
    m2 = d / "scaled.gguf"
    p = _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "rows.jsonl", "--lora", m1, "--lora-scale", "0.5",
                          "--train-steps", "2", "--lr", "3e-3", "--train-out", m2, "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    r = _run(runner_bin, ["attest", "replay", f"{m2}.train.json", *_replay_flags(f"{m2}.train.json")])
    assert r.returncode == 0 and f"VERIFIED scaled.gguf sha256 {_sha(m2)}" in r.stdout

    # 3. Resumed checkpoint run (--save-every + --train-resume)
    ckpt = d / "ckpt.gguf"
    p = _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "rows.jsonl", "--save-every", "2",
                          "--train-steps", "2", "--lr", "3e-3", "--train-out", ckpt, "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    resumed = d / "resumed.gguf"
    p = _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "rows.jsonl", "--train-resume", f"{ckpt}.step-00002",
                          "--train-steps", "4", "--lr", "3e-3", "--train-out", resumed, "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    r = _run(runner_bin, ["attest", "replay", f"{resumed}.train.json", *_replay_flags(f"{resumed}.train.json")])
    assert r.returncode == 0 and f"VERIFIED resumed.gguf sha256 {_sha(resumed)}" in r.stdout

    # 4. --train-dpo
    dpo = d / "dpo.gguf"
    p = _run(runner_bin, ["-m", d / "base.gguf", "--train-dpo", d / "pairs.jsonl", "--dpo-beta", "0.2",
                          "--train-steps", "2", "--lr", "3e-3", "--train-out", dpo, "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    r = _run(runner_bin, ["attest", "replay", f"{dpo}.train.json", "--allow-same-binary"])
    assert r.returncode == 0 and f"VERIFIED dpo.gguf sha256 {_sha(dpo)}" in r.stdout

    # 5. --train-teacher (override dir with --teacher when files sit in subfolder)
    kd = d / "kd.gguf"
    p = _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "id_rows.jsonl", "--train-teacher", d / "teacher",
                          "--train-steps", "2", "--lr", "3e-3", "--train-out", kd, "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    r = _run(runner_bin, ["attest", "replay", f"{kd}.train.json", "--teacher", d / "teacher", "--allow-same-binary"])
    assert r.returncode == 0 and f"VERIFIED kd.gguf sha256 {_sha(kd)}" in r.stdout

    # 6. --train-full variant
    full = d / "variant.gguf"
    p = _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "rows.jsonl", "--train-full",
                          "--train-steps", "2", "--lr", "1e-3", "--train-out", full, "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    r = _run(runner_bin, ["attest", "replay", f"{full}.train.json", "--allow-same-binary"])
    assert r.returncode == 0 and f"VERIFIED variant.gguf sha256 {_sha(full)}" in r.stdout


def test_replay_enforces_signatures_preflight_and_output_mismatch(runner_bin, fx, tmp_path):
    d = tmp_path / "preflight"
    d.mkdir()
    for name in ("base.gguf", "corpus.txt", "rows.jsonl", "id_rows.jsonl"):
        shutil.copy(fx / name, d / name)
    shutil.copytree(fx / "teacher", d / "teacher")

    assert _run(runner_bin, ["attest", "keygen", d / "k1.json"]).returncode == 0
    pub1 = _run(runner_bin, ["attest", "keygen", d / "k2.json"]).stdout.strip()
    assert pub1
    pub1 = json.loads((d / "k1.json").read_text())["public_key"]
    pub2 = json.loads((d / "k2.json").read_text())["public_key"]

    ad = d / "signed.gguf"
    p = _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "corpus.txt", "--train-steps", "2",
                          "--lr", "3e-3", "--train-out", ad, "--sign-key", d / "k1.json", "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    rec_file = pathlib.Path(f"{ad}.train.json")
    flags = _replay_flags(rec_file)

    ok = _run(runner_bin, ["attest", "replay", rec_file, "--trust-key", pub1, *flags])
    assert ok.returncode == 0 and "VERIFIED" in ok.stdout

    wrong_key = _run(runner_bin, ["attest", "replay", rec_file, "--trust-key", pub2, *flags])
    assert wrong_key.returncode == 2 and "MISMATCH signature" in wrong_key.stdout

    # Mutate signed JSON -> signature fails before replay
    bad_sig = d / "bad-sig.train.json"
    bad_sig.write_text(rec_file.read_text().replace('"steps":2', '"steps":3'), encoding="utf-8")
    tampered = _run(runner_bin, ["attest", "replay", bad_sig, *flags])
    assert tampered.returncode == 2 and "MISMATCH signature" in tampered.stdout

    # Unsigned record fails --trust-key
    plain = d / "plain.gguf"
    assert _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "corpus.txt", "--train-steps", "2",
                             "--lr", "3e-3", "--train-out", plain, "--gpu", "off"]).returncode == 0
    plain_rec = pathlib.Path(f"{plain}.train.json")
    raw = json.loads(plain_rec.read_text(encoding="utf-8"))
    uns = _run(runner_bin, ["attest", "replay", plain_rec, "--trust-key", pub1, *flags])
    assert uns.returncode == 2 and "MISMATCH signature" in uns.stdout

    def check_mut(mutator, extra_args, want_prefix):
        mut = json.loads(json.dumps(raw))
        mutator(mut)
        pfile = d / "mut.train.json"
        pfile.write_text(json.dumps(mut), encoding="utf-8")
        res = _run(runner_bin, ["attest", "replay", pfile, *extra_args])
        assert res.returncode == 2 and want_prefix in res.stdout, (want_prefix, res.stdout, res.stderr)

    check_mut(lambda m: m.update({"schema_version": "xyntetik.runner.train.v99"}), flags, "MISMATCH schema_version")
    check_mut(lambda m: m.update({"determinism": "gpu-within-tolerance"}), flags, "MISMATCH determinism")
    check_mut(lambda m: m.update({"runner": "0.0.0"}), flags, "MISMATCH runner")
    check_mut(lambda m: m.update({"determinism": "cpu-t3-exact"}) or m["build"].update({"flavor": "bogus"}),
              [], "MISMATCH build.flavor")
    check_mut(lambda m: m.update({"determinism": "cpu-same-binary"}) or m["build"].update({"binary_sha256": "0" * 64}),
              ["--allow-same-binary"], "MISMATCH build.binary_sha256")
    if raw["determinism"] == "cpu-t3-exact":   # a clean, stamped T3 build (R17.9)
        check_mut(lambda m: m["build"].update({"commit": "0" * 40}), flags, "MISMATCH build.commit")
    check_mut(lambda m: m["base"].update({"sha256": "f" * 64}), flags, "MISMATCH base.sha256")
    check_mut(lambda m: m["data"].update({"sha256": "f" * 64}), flags, "MISMATCH data.sha256")
    check_mut(lambda m: m["adapter"].update({"sha256": "f" * 64}), flags, "MISMATCH adapter.sha256")

    # Resumed checkpoint optim mismatch & teacher mismatch fail pre-flight
    ckpt = d / "c.gguf"
    assert _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "rows.jsonl", "--save-every", "1",
                             "--train-steps", "1", "--lr", "3e-3", "--train-out", ckpt, "--gpu", "off"]).returncode == 0
    res2 = d / "r2.gguf"
    assert _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "rows.jsonl", "--train-resume", f"{ckpt}.step-00001",
                             "--train-steps", "2", "--lr", "3e-3", "--train-out", res2, "--gpu", "off"]).returncode == 0
    _flip_last_byte(f"{ckpt}.step-00001.optim")
    r_opt = _run(runner_bin, ["attest", "replay", f"{res2}.train.json", *_replay_flags(f"{res2}.train.json")])
    assert r_opt.returncode == 2 and "MISMATCH resume_optim_sha256" in r_opt.stdout

    kd = d / "kd2.gguf"
    assert _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "id_rows.jsonl", "--train-teacher", d / "teacher",
                             "--train-steps", "1", "--lr", "3e-3", "--train-out", kd, "--gpu", "off"]).returncode == 0
    _flip_last_byte(d / "teacher" / "topk_idx.npy")
    r_kd = _run(runner_bin, ["attest", "replay", f"{kd}.train.json", "--teacher", d / "teacher", "--allow-same-binary"])
    assert r_kd.returncode == 2 and "MISMATCH teacher.topk_idx.sha256" in r_kd.stdout

    # P2/P3 alignment: tampered fresh lora_scale or tampered cpu-t3-exact on full_weight / DPO / canon-gap fail
    check_mut(lambda m: m.update({"lora_scale": 0.5}), flags, "MISMATCH recipe")
    full = d / "full-check.gguf"
    assert _run(runner_bin, ["-m", d / "base.gguf", "--train", d / "rows.jsonl", "--train-full",
                             "--train-steps", "1", "--lr", "1e-3", "--train-out", full, "--gpu", "off"]).returncode == 0
    full_mut = json.loads(pathlib.Path(f"{full}.train.json").read_text(encoding="utf-8"))
    if raw["determinism"] == "cpu-t3-exact":   # a clean, stamped T3 build (R17.9)
        full_mut["determinism"] = "cpu-t3-exact"
        fm_path = d / "full-t3.train.json"
        fm_path.write_text(json.dumps(full_mut), encoding="utf-8")
        r_ft3 = _run(runner_bin, ["attest", "replay", fm_path])
        assert r_ft3.returncode == 2 and "MISMATCH determinism" in r_ft3.stdout
        bf16 = ROOT / "test-bf16.gguf"
        if bf16.exists():
            bf_out = d / "bf-out.gguf"
            assert _run(runner_bin, ["-m", bf16, "--train", d / "corpus.txt", "--train-steps", "1",
                                     "--lr", "3e-3", "--train-out", bf_out, "--gpu", "off"]).returncode == 0
            bf_mut = json.loads(pathlib.Path(f"{bf_out}.train.json").read_text(encoding="utf-8"))
            bf_mut["determinism"] = "cpu-t3-exact"
            bf_path = d / "bf-t3.train.json"
            bf_path.write_text(json.dumps(bf_mut), encoding="utf-8")
            r_bf = _run(runner_bin, ["attest", "replay", bf_path, "-m", bf16])
            assert r_bf.returncode == 2 and "MISMATCH determinism" in r_bf.stdout


# R17.9, the second read: the replay takes the recipe and every setting that decides the bytes from the record
# alone. A model flag or RUNNER_ switch of the caller's that differs is a refusal before training, naming the field.
def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_") and not k.startswith("XR_")}
    env.update(extra)
    return env


def _run_env(exe, args, env):
    return subprocess.run([str(exe), *map(str, args)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, timeout=600, env=env)


def _trained(runner_bin, fx, d, name, extra=(), env=None):
    shutil.copy(fx / "base.gguf", d / "base.gguf")
    shutil.copy(fx / "corpus.txt", d / "corpus.txt")
    out = d / f"{name}.gguf"
    p = _run_env(runner_bin, ["-m", d / "base.gguf", "--train", d / "corpus.txt", "--train-steps", "3", "--lr", "3e-3",
                              "--train-out", out, "-t", "2", "--gpu", "off", *extra], env or _clean_env())
    assert p.returncode == 0, p.stderr
    return pathlib.Path(f"{out}.train.json"), _sha(out)


def _same_binary(rec_file):
    rec = json.loads(pathlib.Path(rec_file).read_text(encoding="utf-8"))
    return [] if rec["determinism"] == "cpu-t3-exact" else ["--allow-same-binary"]


def test_replay_takes_the_model_overrides_from_the_record_alone(runner_bin, fx, tmp_path):
    """The P1 of the second read: a run trained with --rope-base 50000 replayed to MISMATCH from its record
    alone, and to VERIFIED with --rope-base 50000 on the replay's command line, a recipe the record did not
    hold. Now the record holds it, the replay applies it, and a caller's value that differs is refused."""
    rec, sha = _trained(runner_bin, fx, tmp_path, "rope", extra=("--rope-base", "50000"))
    alone = _run_env(runner_bin, ["attest", "replay", rec, "-t", "1", *_same_binary(rec)], _clean_env())
    assert alone.returncode == 0 and f"VERIFIED rope.gguf sha256 {sha}" in alone.stdout, alone.stdout + alone.stderr
    other = _run_env(runner_bin, ["attest", "replay", rec, "--rope-base", "40000", *_same_binary(rec)], _clean_env())
    assert other.returncode == 2 and "MISMATCH model_overrides.rope_base" in other.stdout, other.stdout + other.stderr
    assert "train:" not in other.stderr, "refused only after training"


def test_replay_takes_the_environment_from_the_record_alone(runner_bin, fx, tmp_path):
    """The P2: a byte-moving switch (RUNNER_CPU_I8_PREFILL on arm64, RUNNER_CPU_I8K on AVX2) changes a default
    build's bytes, and a same-binary replay verified only when the replayer happened to set it too. Now the record
    names it, and a replay whose RUNNER_ switches differ from the record's is refused before training, whichever
    side has one."""
    sw = "RUNNER_CPU_I8_PREFILL" if platform.machine().lower() in ("arm64", "aarch64") else "RUNNER_CPU_I8K"
    rec, sha = _trained(runner_bin, fx, tmp_path, "i8", env=_clean_env(**{sw: "1"}))
    flags = ["attest", "replay", rec, "--allow-same-binary", "-t", "1"]
    missing = _run_env(runner_bin, flags, _clean_env())
    assert missing.returncode == 2 and "MISMATCH environment" in missing.stdout, missing.stdout + missing.stderr
    assert "train:" not in missing.stderr, "refused only after training"
    same = _run_env(runner_bin, flags, _clean_env(**{sw: "1"}))
    assert same.returncode == 0 and f"VERIFIED i8.gguf sha256 {sha}" in same.stdout, same.stdout + same.stderr
    other_dir = tmp_path / "plain"
    other_dir.mkdir()
    plain, _ = _trained(runner_bin, fx, other_dir, "plain")
    added = _run_env(runner_bin, ["attest", "replay", plain, "-t", "1", *_same_binary(plain)], _clean_env(**{sw: "1"}))
    assert added.returncode == 2 and "MISMATCH environment" in added.stdout, added.stdout + added.stderr


def test_a_record_naming_a_variable_no_source_reads_is_refused(runner_bin, fx, tmp_path):
    """R6.162: a run never writes a RUNNER_ name no source reads into its record, and a record with an
    environment replays only under its own binary (it is never cpu-t3-exact), so a record naming one has been
    edited: it is refused before training, field environment, as an inert name is."""
    rec, sha = _trained(runner_bin, fx, tmp_path, "old")
    raw = json.loads(rec.read_text(encoding="utf-8"))
    raw["determinism"] = "cpu-same-binary"
    raw["environment"] = {**raw.get("environment", {}), "RUNNER_GPU": "off"}
    old = tmp_path / "old-env.train.json"
    old.write_text(json.dumps(raw), encoding="utf-8")
    r = _run_env(runner_bin, ["attest", "replay", old, "-t", "1", *_same_binary(old)], _clean_env())
    assert r.returncode == 2 and "MISMATCH environment" in r.stdout and "RUNNER_GPU not a training switch" in r.stdout, \
        r.stdout + r.stderr
    assert "train:" not in r.stderr, "refused only after training"
    raw["environment"] = {"RUNNER_TRAIN_ROWS": "1"}
    inert = tmp_path / "inert-env.train.json"
    inert.write_text(json.dumps(raw), encoding="utf-8")
    r = _run_env(runner_bin, ["attest", "replay", inert, "-t", "1", *_same_binary(inert)], _clean_env())
    assert r.returncode == 2 and "MISMATCH environment" in r.stdout, r.stdout + r.stderr


def test_replay_of_an_exact_record_refuses_a_dirty_build_on_either_side(runner_bin, fx, tmp_path):
    """A dirty build's source is not a commit: a record that says cpu-t3-exact and build.dirty true is not one a
    clean T3 run writes, and a dirty replaying binary is not the commit's. Both are refused before training."""
    if _flavor(runner_bin) != "t3":
        pytest.skip("a default build writes no cpu-t3-exact record")
    rec, _ = _trained(runner_bin, fx, tmp_path, "exact")
    raw = json.loads(rec.read_text(encoding="utf-8"))
    if raw["determinism"] != "cpu-t3-exact":
        pytest.skip("this T3 build is dirty or unstamped, so its records are not exact")
    raw["build"]["dirty"] = True
    edited = tmp_path / "dirty.train.json"
    edited.write_text(json.dumps(raw), encoding="utf-8")
    r = _run_env(runner_bin, ["attest", "replay", edited, "-m", tmp_path / "base.gguf", "--data", tmp_path / "corpus.txt"],
                 _clean_env())
    assert r.returncode == 2 and "MISMATCH build.dirty" in r.stdout, r.stdout + r.stderr
    marked = _run_env(runner_bin, ["attest", "replay", rec], _clean_env(RUNNER_TEST_BUILD_DIRTY="1"))
    assert marked.returncode == 2 and "MISMATCH build.dirty" in marked.stdout, marked.stdout + marked.stderr


def test_replay_of_an_exact_record_refuses_an_environment_or_reason(runner_bin, fx, tmp_path):
    """R17.9: a cpu-t3-exact record carries neither a training switch nor a determinism reason. Adding either
    without relabelling determinism is refused before training on field determinism."""
    if _flavor(runner_bin) != "t3":
        pytest.skip("a default build writes no cpu-t3-exact record")
    rec, _ = _trained(runner_bin, fx, tmp_path, "exact")
    raw = json.loads(rec.read_text(encoding="utf-8"))
    if raw["determinism"] != "cpu-t3-exact":
        pytest.skip("this T3 build is dirty or unstamped, so its records are not exact")
    sw = "RUNNER_CPU_I8_PREFILL" if platform.machine().lower() in ("arm64", "aarch64") else "RUNNER_CPU_I8K"
    with_env = json.loads(json.dumps(raw))
    with_env["environment"] = {sw: "1"}
    env_file = tmp_path / "exact-env.train.json"
    env_file.write_text(json.dumps(with_env), encoding="utf-8")
    r = _run_env(runner_bin, ["attest", "replay", env_file, "-t", "1"], _clean_env(**{sw: "1"}))
    assert r.returncode == 2 and "MISMATCH determinism: expected cpu-t3-exact with no switch and no reason" in r.stdout, \
        r.stdout + r.stderr
    assert "train:" not in r.stderr, "refused only after training"
    with_reason = json.loads(json.dumps(raw))
    with_reason["determinism_reasons"] = ["--train-gpu: products ran on the GPU"]
    reason_file = tmp_path / "exact-reason.train.json"
    reason_file.write_text(json.dumps(with_reason), encoding="utf-8")
    r = _run_env(runner_bin, ["attest", "replay", reason_file, "-t", "1"], _clean_env())
    assert r.returncode == 2 and "MISMATCH determinism: expected cpu-t3-exact with no switch and no reason" in r.stdout, \
        r.stdout + r.stderr
    assert "train:" not in r.stderr, "refused only after training"


def test_a_changed_data_byte_that_passes_preflight_is_a_mismatch_after_training(runner_bin, fx, tmp_path):
    """The trained live control: VERIFIED on the record as written; then one data byte flipped and the record's
    data hash edited to match, so the pre-flight passes and only training can tell. MISMATCH adapter.sha256."""
    rec, sha = _trained(runner_bin, fx, tmp_path, "live")
    ok = _run_env(runner_bin, ["attest", "replay", rec, "-t", "1", *_same_binary(rec)], _clean_env())
    assert ok.returncode == 0 and f"VERIFIED live.gguf sha256 {sha}" in ok.stdout, ok.stdout + ok.stderr
    data = bytearray((tmp_path / "corpus.txt").read_bytes())
    data[10] ^= 1
    (tmp_path / "corpus.txt").write_bytes(bytes(data))
    raw = json.loads(rec.read_text(encoding="utf-8"))
    raw["data"]["sha256"] = hashlib.sha256(bytes(data)).hexdigest()
    rec.write_text(json.dumps(raw), encoding="utf-8")
    bad = _run_env(runner_bin, ["attest", "replay", rec, "-t", "1", *_same_binary(rec)], _clean_env())
    assert bad.returncode == 2 and "MISMATCH adapter.sha256" in bad.stdout, bad.stdout + bad.stderr
    assert "train:" in bad.stderr, "the mismatch must come from training"


def test_replay_holds_the_ssm_switches_as_it_holds_the_runner_ones(runner_bin, fx, tmp_path):
    """XR_SSM_CHUNK and XR_SSM_SERIAL are read outside the RUNNER_ prefix and reach the recurrent scan's
    arithmetic; the record names them (#925). A replayer that sets one the record lacks is refused before
    training, as for a RUNNER_ switch."""
    rec, _ = _trained(runner_bin, fx, tmp_path, "plain-ssm")
    r = _run_env(runner_bin, ["attest", "replay", rec, "-t", "1", *_same_binary(rec)],
                 _clean_env(XR_SSM_SERIAL="1"))
    assert r.returncode == 2 and "MISMATCH environment" in r.stdout, r.stdout + r.stderr
    assert "train:" not in r.stderr, "refused only after training"


def test_replay_preserves_nonzero_train_seed(runner_bin, fx, tmp_path):
    """R17.10: -s N sets smp.rng and cli_resolve_inputs overwrites o->seed from smp.rng;
    cli_prepare_replay_train must copy the record's seed into smp.rng too so non-zero
    seed training records replay VERIFIED."""
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(fx / "base.gguf", work / "base.gguf")
    shutil.copy(fx / "corpus.txt", work / "corpus.txt")
    out = work / "seeded.gguf"
    p = _run(runner_bin, ["-m", work / "base.gguf", "--train", work / "corpus.txt",
                          "--train-steps", "4", "--lr", "3e-3", "-s", "7",
                          "--train-out", out, "-t", "2", "--gpu", "off"])
    assert p.returncode == 0, p.stderr
    want_sha = _sha(out)
    rec_path = pathlib.Path(f"{out}.train.json")
    assert json.loads(rec_path.read_text(encoding="utf-8"))["seed"] == 7

    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.copy(work / "base.gguf", moved / "base.gguf")
    shutil.copy(work / "corpus.txt", moved / "corpus.txt")
    shutil.copy(rec_path, moved / "seeded.gguf.train.json")
    verdict = _run(runner_bin, ["attest", "replay", moved / "seeded.gguf.train.json",
                                *_same_binary(moved / "seeded.gguf.train.json"), "-t", "1"])
    assert verdict.returncode == 0, verdict.stdout + verdict.stderr
    assert f"VERIFIED seeded.gguf sha256 {want_sha}" in verdict.stdout




def _caps_math(runner_bin):
    p = _run(runner_bin, ["--caps"])
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)["math"]


# R6.137: the record gains build.math (as --caps names it) and a top-level platform
# object (glibc with its version, else "unknown"), beside build identity. Replay refuses
# nothing for either and the schema name stays xyntetik.runner.train.v1.
def test_replay_names_platform_and_build_math_and_says_it_on_a_mismatch(runner_bin, fx, tmp_path):
    """The record gains build.math (as --caps names it) and a top-level platform object
    (glibc with its version, else "unknown"), beside build identity. Replay refuses nothing for
    them and the schema name stays xyntetik.runner.train.v1."""
    rec, sha = _trained(runner_bin, fx, tmp_path, "math")
    raw = json.loads(rec.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "xyntetik.runner.train.v1"
    assert raw["build"]["math"] == _caps_math(runner_bin), raw["build"]["math"]
    plt = raw["platform"]
    assert plt["libc"] in ("glibc", "unknown"), plt
    if plt["libc"] == "glibc":
        assert plt.get("libc_version"), plt

    ok = _run_env(runner_bin, ["attest", "replay", rec, "-t", "1", *_same_binary(rec)], _clean_env())
    assert ok.returncode == 0 and f"VERIFIED math.gguf sha256 {sha}" in ok.stdout, ok.stdout + ok.stderr
    assert "platform.libc" not in ok.stdout and "CAUSE" not in ok.stdout
    assert "platform.libc" not in ok.stderr, "no note when record and host agree"

    # A record without platform (a 1.24.0-or-older record, math also dropped):
    # "not recorded" is said only on a mismatch.
    _check_not_recorded(runner_bin, tmp_path, raw, sha, "gone", lambda r: r.pop("platform", None), drop_math=True)
    # A record whose C library is "unknown" is not recorded either: nothing is
    # inferred from it, whatever this host is.
    _check_not_recorded(runner_bin, tmp_path, raw, sha, "unknown", lambda r: r.__setitem__("platform", {"libc": "unknown"}))


def _host_libc_or_skip(raw):
    """The record this binary just wrote names this host's C library as the binary sees
    it. The version-difference cases need a known identity on both sides (glibc here);
    elsewhere they are skipped, and the unit test covers them with injected host facts."""
    plt = raw["platform"]
    if plt.get("libc") != "glibc" or not plt.get("libc_version"):
        pytest.skip(f"needs a glibc host (this binary records {plt})")
    return plt["libc_version"]


def _check_not_recorded(runner_bin, tmp_path, raw, sha, name, edit, drop_math=False):
    """VERIFIED says nothing about the platform; a mismatch says 'not recorded'."""
    rec = json.loads(json.dumps(raw))
    edit(rec)
    if drop_math:
        rec["build"].pop("math", None)
    rec_file = tmp_path / f"{name}.train.json"
    rec_file.write_text(json.dumps(rec), encoding="utf-8")
    verified = _run_env(runner_bin, ["attest", "replay", rec_file, "-t", "1", *_same_binary(rec_file)], _clean_env())
    assert verified.returncode == 0 and f"VERIFIED math.gguf sha256 {sha}" in verified.stdout, verified.stdout + verified.stderr
    assert "not recorded" not in verified.stdout and "platform.libc" not in verified.stdout
    assert "platform.libc" not in verified.stderr
    rec["adapter"]["sha256"] = "e" * 64
    rec_file.write_text(json.dumps(rec), encoding="utf-8")
    miss = _run_env(runner_bin, ["attest", "replay", rec_file, "-t", "1", *_same_binary(rec_file)], _clean_env())
    assert miss.returncode == 2 and "MISMATCH adapter.sha256" in miss.stdout, miss.stdout + miss.stderr
    assert "POSSIBLE CAUSE platform.libc: not recorded\n" in miss.stdout, miss.stdout + miss.stderr
    assert "platform.libc" not in miss.stderr


def test_replay_names_a_differing_glibc_version(runner_bin, fx, tmp_path):
    """Both identities known (glibc on both sides) and the versions differ: the cause line
    beside a mismatch, one stderr note on VERIFIED; a version missing on one side is not
    compared. glibc hosts only (the unit test covers other hosts with injected facts)."""
    rec, sha = _trained(runner_bin, fx, tmp_path, "math")
    raw = json.loads(rec.read_text(encoding="utf-8"))
    host_version = _host_libc_or_skip(raw)

    # Mismatch path: another libc_version in the record, wrong adapter sha.
    bad = json.loads(json.dumps(raw))
    bad["adapter"]["sha256"] = "f" * 64
    bad["platform"]["libc_version"] = "99.99"
    bad_file = tmp_path / "bad.train.json"
    bad_file.write_text(json.dumps(bad), encoding="utf-8")
    mis = _run_env(runner_bin, ["attest", "replay", bad_file, "-t", "1", *_same_binary(bad_file)], _clean_env())
    assert mis.returncode == 2 and "MISMATCH adapter.sha256" in mis.stdout, mis.stdout + mis.stderr
    assert f"POSSIBLE CAUSE platform.libc: recorded glibc 99.99, this host glibc {host_version}" in mis.stdout, mis.stdout + mis.stderr
    assert "POSSIBLE CAUSE" in mis.stdout
    assert "platform.libc" not in mis.stderr, "cause line is beside the MISMATCH, on stdout"

    # VERIFIED with a differing platform: one stderr note, stdout unchanged.
    same_ok = json.loads(json.dumps(raw))
    same_ok["platform"]["libc_version"] = "99.99"
    same_file = tmp_path / "same.train.json"
    same_file.write_text(json.dumps(same_ok), encoding="utf-8")
    same = _run_env(runner_bin, ["attest", "replay", same_file, "-t", "1", *_same_binary(same_file)], _clean_env())
    assert same.returncode == 0 and f"VERIFIED math.gguf sha256 {sha}" in same.stdout, same.stdout + same.stderr
    assert "platform.libc" not in same.stdout and "CAUSE" not in same.stdout
    assert f"platform.libc: recorded glibc 99.99, this host glibc {host_version}" in same.stderr

    # The record's glibc names no version: the versions are not compared, so nothing
    # is inferred: no note on VERIFIED, and the line says so beside a mismatch.
    nover = json.loads(json.dumps(raw))
    nover["platform"].pop("libc_version", None)
    nover_file = tmp_path / "nover.train.json"
    nover_file.write_text(json.dumps(nover), encoding="utf-8")
    ok2 = _run_env(runner_bin, ["attest", "replay", nover_file, "-t", "1", *_same_binary(nover_file)], _clean_env())
    assert ok2.returncode == 0 and f"VERIFIED math.gguf sha256 {sha}" in ok2.stdout, ok2.stdout + ok2.stderr
    assert "platform.libc" not in ok2.stdout and "platform.libc" not in ok2.stderr
    nover["adapter"]["sha256"] = "d" * 64
    nover_file.write_text(json.dumps(nover), encoding="utf-8")
    mis2 = _run_env(runner_bin, ["attest", "replay", nover_file, "-t", "1", *_same_binary(nover_file)], _clean_env())
    assert mis2.returncode == 2 and "MISMATCH adapter.sha256" in mis2.stdout, mis2.stdout + mis2.stderr
    assert (f"POSSIBLE CAUSE platform.libc: recorded glibc, this host glibc {host_version}; "
            "one side records no version, so the versions are not compared") in mis2.stdout, mis2.stdout


def test_replay_cause_line_comes_from_the_record_math(runner_bin, fx, tmp_path):
    """The cause line's wording is read off the record's build.math (the binary's own build
    math is the fallback for a record written before the field existed), and the portable case
    splits on whether the record's determinism reasons name a C-library call."""
    rec, sha = _trained(runner_bin, fx, tmp_path, "math")
    raw = json.loads(rec.read_text(encoding="utf-8"))
    host_version = _host_libc_or_skip(raw)

    def _bad(name, math=None, reasons=None, drop_math=False):
        flat = json.loads(json.dumps(raw))
        flat["adapter"]["sha256"] = "f" * 64
        flat["platform"]["libc_version"] = "99.99"
        if drop_math:
            flat["build"].pop("math", None)
        elif math is not None:
            flat["build"]["math"] = math
        if reasons is not None:
            flat["determinism"] = "cpu-same-binary"
            flat["determinism_reasons"] = reasons
        flat_file = tmp_path / name
        flat_file.write_text(json.dumps(flat), encoding="utf-8")
        return flat_file

    def _run(flat_file):
        return _run_env(runner_bin, ["attest", "replay", flat_file, "-t", "1", *_same_binary(flat_file)], _clean_env())

    # Branch 1: the record's build.math is "libc" (a C-library reason present too;
    # the math kind wins).
    libc_file = _bad("libc.train.json", math="libc", reasons=["objective dpo: its loss calls the C library's double exp and log1p"])
    r = _run(libc_file)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "MISMATCH adapter.sha256" in r.stdout
    assert f"POSSIBLE CAUSE platform.libc: recorded glibc 99.99, this host glibc {host_version}" in r.stdout
    assert "this build's math is the C library's, so a same-binary replay need not be byte-exact across C libraries" in r.stdout, r.stdout + r.stderr

    # Branch 2: the record's build.math is "portable" and a reason names a C-library call.
    reasons2 = ["objective dpo: its loss calls the C library's double exp and log1p",
                "recurrent layers: log1pf and erff outside pmath.h"]
    port_file = _bad("port.train.json", math="portable", reasons=reasons2)
    r = _run(port_file)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "this build's math is portable, but this record's determinism reasons name C-library calls" in r.stdout, r.stdout + r.stderr
    assert "objective dpo: its loss calls the C library's double exp and log1p" in r.stdout, r.stdout + r.stderr
    assert "recurrent layers: log1pf and erff outside pmath.h" in r.stdout, r.stdout + r.stderr

    # Branch 3: the record's build.math is "portable" and no reason names a C-library call.
    reasons3 = ["--train-gpu: products ran on the GPU"]
    plain_file = _bad("plain.train.json", math="portable", reasons=reasons3)
    r = _run(plain_file)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "this build's math is portable and the record names no C-library call, so it is not expected to matter" in r.stdout, r.stdout + r.stderr

    # Older record without build.math: the binary's own build math is the fallback.
    old_file = _bad("old.train.json", drop_math=True)
    r = _run(old_file)
    assert r.returncode == 2, r.stdout + r.stderr
    if _caps_math(runner_bin) == "libc":
        assert "this build's math is the C library's" in r.stdout, r.stdout + r.stderr
    else:
        assert "this build's math is portable" in r.stdout, r.stdout + r.stderr


def test_replay_across_the_1_24_0_boundary_is_unchanged(runner_bin, fx, tmp_path):
    """The shipped 1.24.0 binary replays a record written by the new build (same verdict it gives today), and the new build replays a record written by 1.24.0 (it refuses nothing for the missing platform; the mismatch is what a foreign binary gives today, exit 2). Also the records carry build.math and platform: the shipped old binary reads them as unknown keys and VERIFIED/MISMATCH unchanged."""
    # The released v1.24.0 binary, from the environment: XR_RELEASE_1_24_0_BIN names it (the
    # runner-linux-x86_64 asset of the v1.24.0 release). Not a RUNNER_ name, so it never counts
    # as a switch, and _clean_env keeps it from the binaries this test runs.
    released = os.environ.get("XR_RELEASE_1_24_0_BIN", "")
    if not released:
        pytest.skip("XR_RELEASE_1_24_0_BIN is unset (point it at the released v1.24.0 Linux binary)")
    shipped = pathlib.Path(released)
    if not shipped.is_file():
        pytest.skip(f"XR_RELEASE_1_24_0_BIN names no file: {shipped}")
    ver = _run_env(shipped, ["--version"], _clean_env())
    assert ver.returncode == 0 and "1.24.0" in ver.stdout, (
        f"XR_RELEASE_1_24_0_BIN must be the released v1.24.0 binary; --version says: {ver.stdout.strip()!r}")
    cur_ver = _run_env(runner_bin, ["--version"], _clean_env()).stdout.strip()
    expected_mismatch = "MISMATCH build.binary_sha256" if "1.24.0" in cur_ver else "MISMATCH runner"
    rec = _trained(runner_bin, fx, tmp_path, "cross")[0]
    host_version = json.loads(rec.read_text(encoding="utf-8"))["platform"].get("libc_version", "")

    # (a) the shipped v1.24.0 binary replays a record written by the new build
    new_rec = rec.read_text(encoding="utf-8")
    new_rec_file = tmp_path / "new.train.json"
    new_rec_file.write_text(new_rec, encoding="utf-8")
    a = _run_env(shipped, ["attest", "replay", new_rec_file, "--allow-same-binary", "-t", "1"], _clean_env())
    assert a.returncode == 2, a.stdout + a.stderr
    assert expected_mismatch in a.stdout, a.stdout
    assert "platform.libc" not in a.stdout and "not recorded" not in a.stdout
    assert "platform.libc" not in a.stderr

    # (b) the new build replays a record written by v1.24.0
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    shutil.copy(fx / "base.gguf", old_dir / "base.gguf")
    shutil.copy(fx / "corpus.txt", old_dir / "corpus.txt")
    out_old = old_dir / "old.gguf"
    p = _run_env(shipped, ["-m", old_dir / "base.gguf", "--train", old_dir / "corpus.txt", "--train-steps", "2",
                          "--lr", "3e-3", "--train-out", out_old, "-t", "2", "--gpu", "off"], _clean_env())
    assert p.returncode == 0, p.stderr
    old_sha = _sha(out_old)
    old_rec = pathlib.Path(f"{out_old}.train.json")
    assert "platform" not in json.loads(old_rec.read_text(encoding="utf-8"))
    assert "math" not in json.loads(old_rec.read_text(encoding="utf-8"))["build"]
    b = _run_env(runner_bin, ["attest", "replay", old_rec, "--allow-same-binary", "-t", "1"], _clean_env())
    assert b.returncode == 2, b.stdout + b.stderr
    assert expected_mismatch in b.stdout, b.stdout
    assert "platform.libc" not in b.stdout and "not recorded" not in b.stdout
    assert "platform.libc" not in b.stderr

    # (a') the SHIPPED v1.24.0 binary trains its own tiny record; the new fields are injected
    # (as the new build writes them) so the old binary replays them: VERIFIED, then MISMATCH
    # with a wrong adapter sha256, and NO platform line either way.
    injected = json.loads(old_rec.read_text(encoding="utf-8"))
    injected["build"]["math"] = "libc"
    injected["platform"] = {"libc": "glibc", "libc_version": host_version}
    a_ok_file = tmp_path / "a_injected.train.json"
    a_ok_file.write_text(json.dumps(injected), encoding="utf-8")
    a_ok = _run_env(shipped, ["attest", "replay", a_ok_file, "--allow-same-binary", "-t", "1"], _clean_env())
    assert a_ok.returncode == 0, a_ok.stdout + a_ok.stderr
    assert f"VERIFIED old.gguf sha256 {old_sha}" in a_ok.stdout, a_ok.stdout + a_ok.stderr
    assert "platform.libc" not in a_ok.stdout and "not recorded" not in a_ok.stdout
    assert "platform.libc" not in a_ok.stderr
    injected["adapter"]["sha256"] = "e" * 64
    a_bad_file = tmp_path / "a_bad.train.json"
    a_bad_file.write_text(json.dumps(injected), encoding="utf-8")
    a_bad = _run_env(shipped, ["attest", "replay", a_bad_file, "--allow-same-binary", "-t", "1"], _clean_env())
    assert a_bad.returncode == 2, a_bad.stdout + a_bad.stderr
    assert "MISMATCH adapter.sha256" in a_bad.stdout, a_bad.stdout
    assert "platform.libc" not in a_bad.stdout and "not recorded" not in a_bad.stdout
    assert "platform.libc" not in a_bad.stderr
