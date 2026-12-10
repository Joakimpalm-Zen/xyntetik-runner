"""Session images: suspend, resume and fork a generation (R1.3.1-.3).

`--session-out FILE` writes a generation's state to one file: the tokens so
far, the KV of every position and the recurrent fold, the sampler's knobs and
rng state, the constraint, and the next token's logits, bound by a SHA-256
trailer. `--suspend-after N` stops the step loop after N generated tokens and
images it there; `--resume FILE` continues it; `--resume FILE --fork-seed S`
continues it under a new rng seed.

The gate is byte identity: a generation run straight through to its budget
and imaged at the end, and the same generation suspended half way, resumed
and imaged at the end, must write the SAME file. The image carries no
timestamp, so anything the resume failed to restore -- a KV row, the fold,
the rng, the penalty window, the constraint's validator -- shows up as a
differing byte in the tokens, the state or the logits. The gate runs seeded
sampling with a repeat penalty, --json, --json-schema, greedy, and a Mamba-2
hybrid whose fold is recurrent state no KV row holds.

Anchors outside the runner: hashlib for the trailer and the model digest in
the header, the fixture's byte vocabulary (token t is byte t-3) for the
tokens the image records against the bytes the run printed, and `cmp`-style
byte equality of two files the runner wrote in two different processes.
"""
import hashlib
import json
import pathlib
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAGIC = b"runner.session.2"   # R3.60: v2 carries the route and the scored mark
N = 50
HALF = 25
SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}},
          "required": ["text"], "additionalProperties": False}


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    d = tmp_path_factory.mktemp("session")
    model, other = d / "model.gguf", d / "other.gguf"
    for path, extra in ((model, []), (other, ["--qk-norm"])):
        subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py",
                        str(path), *extra], check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL)
    hyb = d / "hybrid"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-hybrid.py",
                    str(hyb), "--dense"], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    schema = d / "schema.json"
    schema.write_text(json.dumps(SCHEMA))
    other_schema = d / "other-schema.json"
    other_schema.write_text(json.dumps({**SCHEMA, "required": []}))
    return {"d": d, "model": model, "other": other,
            "hybrid": hyb.with_suffix(".gguf"), "schema": schema,
            "other_schema": other_schema}


def _run(runner_bin, *args):
    r = subprocess.run([runner_bin, "-t", "2", *map(str, args)], cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    return r.returncode, r.stdout, r.stderr.decode(errors="replace")


def _image(path):
    """Parses an image by its documented layout (session.h)."""
    b = pathlib.Path(path).read_bytes()
    assert b[:16] == MAGIC
    assert hashlib.sha256(b[:-32]).digest() == b[-32:], "trailer is not the SHA-256 of the bytes"
    off = 16
    (hl,) = struct.unpack_from("<I", b, off); off += 4
    header = json.loads(b[off:off + hl]); off += hl
    (nt,) = struct.unpack_from("<I", b, off); off += 4
    tokens = list(struct.unpack_from(f"<{nt}i", b, off)); off += 4 * nt
    (sl,) = struct.unpack_from("<Q", b, off); off += 8
    state = b[off:off + sl]; off += sl
    (nv,) = struct.unpack_from("<I", b, off); off += 4
    logits = struct.unpack_from(f"<{nv}f", b, off); off += 4 * nv
    assert off == len(b) - 32, "bytes after the last section"
    return {"header": header, "tokens": tokens, "state": state, "logits": logits,
            "sha256": hashlib.sha256(b[:-32]).hexdigest()}


# (id, model key, generation args): each a generation the gate runs twice
CASES = [
    ("seeded-penalty", "model", ["-p", "hello", "-s", "7", "--temp", "0.9",
                                 "--repeat-penalty", "1.3", "--ignore-eos"]),
    ("greedy", "model", ["-p", "hello", "--temp", "0", "--ignore-eos"]),
    ("json", "model", ["-p", "hello", "-s", "3", "--temp", "0.8", "--json"]),
    # seed 6, not 5, since seeds are mixed (sample.h): under 5 the document
    # now closes at 28 tokens, before the image point, which this case needs
    # the generation to reach
    ("json-schema", "model", ["-p", "hello", "-s", "6", "--temp", "0.8",
                              "--json-schema", "{schema}"]),
    ("recurrent", "hybrid", ["-p", "hello", "-s", "5", "--temp", "0.9",
                             "--repeat-penalty", "1.2", "--ignore-eos"]),
]


def _args(fx, gen):
    return [a.format(schema=fx["schema"]) for a in gen]


def _resume_extra(gen):
    # a schema is not in the image, only its digest: the resume names it again
    return gen[gen.index("--json-schema"):gen.index("--json-schema") + 2] \
        if "--json-schema" in gen else []


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_suspend_and_resume_write_the_straight_runs_image(runner_bin, fx, case):
    name, mkey, gen = case
    model, gen = fx[mkey], _args(fx, gen)
    d = fx["d"] / name
    d.mkdir()
    rc, out_a, err = _run(runner_bin, "-m", model, "-n", N, *gen,
                          "--session-out", d / "a.img")
    assert rc == 0, err[-800:]
    rc, out_b1, err = _run(runner_bin, "-m", model, "-n", N, *gen,
                           "--suspend-after", HALF, "--session-out", d / "b1.img")
    assert rc == 0, err[-800:]
    assert f"{HALF} of {N} generated" in err
    rc, out_b2, err = _run(runner_bin, "-m", model, "--resume", d / "b1.img",
                           *_resume_extra(gen), "--session-out", d / "b2.img")
    assert rc == 0, err[-800:]

    a, b2 = (d / "a.img").read_bytes(), (d / "b2.img").read_bytes()
    assert a == b2, f"{name}: a suspended and resumed generation imaged differently"
    # what was printed agrees too: the suspended half, then the resumed half
    # (minus the newline the suspended run ends its output with, which a
    # Windows text-mode stdout writes as CRLF)
    nl = b"\r\n" if sys.platform == "win32" else b"\n"
    assert out_b1.endswith(nl)
    assert out_a == out_b1[:-len(nl)] + out_b2

    img, half = _image(d / "a.img"), _image(d / "b1.img")
    h = img["header"]
    assert h["schema_version"] == "xyntetik.runner.session.v2"   # R3.60: the route and the mark
    assert h["model"]["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert h["generated"] == N and h["max_new"] == N
    assert h["n_tokens"] == h["n_prompt"] + N == len(img["tokens"])
    assert half["header"]["generated"] == HALF
    assert half["tokens"] == img["tokens"][:len(half["tokens"])]
    assert f"sha256 {img['sha256']}" in err
    assert "timestamp" not in json.dumps(h) and "time" not in h
    # the schema's digest is the transcript's: sha256 of its compact JSON
    assert h["constraint"]["json_schema_sha256"] == (
        hashlib.sha256(json.dumps(SCHEMA, separators=(",", ":")).encode()).hexdigest()
        if "--json-schema" in gen else None)
    assert h["constraint"]["json_mode"] is ("--json" in gen)
    if mkey == "model" and "--json" not in gen and "--json-schema" not in gen:
        # the fixture's byte vocabulary: what the image says was generated is
        # what the run printed, after the echoed prompt
        want = bytes(t - 3 for t in img["tokens"][h["n_prompt"]:] if t >= 3)
        # (a Windows text-mode stdout writes every newline as CRLF)
        assert out_a.replace(b"\r\n", b"\n") == b"hello" + want + b"\n"


def test_a_chain_of_suspensions_lands_on_the_same_image(runner_bin, fx):
    d = fx["d"] / "chain"
    d.mkdir()
    gen = ["-m", fx["hybrid"], "-p", "hello", "-n", N, "-s", "9", "--temp", "1.0",
           "--repeat-penalty", "1.1", "--ignore-eos"]
    assert _run(runner_bin, *gen, "--session-out", d / "a.img")[0] == 0
    assert _run(runner_bin, *gen, "--suspend-after", 10, "--session-out", d / "s10.img")[0] == 0
    rc, _, err = _run(runner_bin, "-m", fx["hybrid"], "--resume", d / "s10.img",
                      "--suspend-after", 30, "--session-out", d / "s30.img")
    assert rc == 0 and "30 of 50 generated" in err, err[-600:]
    rc, _, err = _run(runner_bin, "-m", fx["hybrid"], "--resume", d / "s30.img",
                      "--session-out", d / "end.img")
    assert rc == 0, err[-600:]
    assert (d / "a.img").read_bytes() == (d / "end.img").read_bytes()


def test_fork_is_reproducible_and_diverges_by_seed(runner_bin, fx):
    d = fx["d"] / "fork"
    d.mkdir()
    m = fx["model"]
    gen = ["-m", m, "-p", "hello", "-n", N, "-s", "21", "--temp", "1.0", "--ignore-eos"]
    assert _run(runner_bin, *gen, "--suspend-after", HALF, "--session-out", d / "s.img")[0] == 0
    outs = {}
    for tag, extra in (("r1", []), ("r2", []), ("f11", ["--fork-seed", 11]),
                       ("f11b", ["--fork-seed", 11]), ("f12", ["--fork-seed", 12])):
        rc, out, err = _run(runner_bin, "-m", m, "--resume", d / "s.img", *extra,
                            "--session-out", d / f"{tag}.img")
        assert rc == 0, err[-600:]
        if extra:
            assert "forked" in err
        outs[tag] = out
    # a resume without a fork seed continues the image's own rng: the same
    # continuation every time, and the one the straight run would have made
    assert outs["r1"] == outs["r2"]
    assert (d / "r1.img").read_bytes() == (d / "r2.img").read_bytes()
    # a fork seed is a new, reproducible continuation of the same prefix
    assert outs["f11"] == outs["f11b"]
    assert outs["f11"] != outs["f12"] and outs["f11"] != outs["r1"]
    base = _image(d / "s.img")["tokens"]
    for tag in ("r1", "f11", "f12"):
        assert _image(d / f"{tag}.img")["tokens"][:len(base)] == base


def test_resume_refuses_what_it_cannot_continue_exactly(runner_bin, fx):
    d = fx["d"] / "refuse"
    d.mkdir()
    m = fx["model"]
    gen = ["-m", m, "-p", "hello", "-n", N, "-s", "4", "--ignore-eos"]
    assert _run(runner_bin, *gen, "--suspend-after", HALF, "--session-out", d / "s.img")[0] == 0
    good = (d / "s.img").read_bytes()

    rc, _, err = _run(runner_bin, "-m", fx["other"], "--resume", d / "s.img")
    assert rc == 1 and "not the model the image was made with" in err, err[-400:]

    for at in (20, len(good) // 2, len(good) - 40, len(good) - 1):
        t = bytearray(good)
        t[at] ^= 1
        (d / f"t{at}.img").write_bytes(bytes(t))
        rc, out, err = _run(runner_bin, "-m", m, "--resume", d / f"t{at}.img")
        assert rc == 1 and "SHA-256 trailer does not match" in err, err[-400:]
        assert out == b""

    (d / "trunc.img").write_bytes(good[:-100])
    rc, _, err = _run(runner_bin, "-m", m, "--resume", d / "trunc.img")
    assert rc == 1 and "error: session:" in err

    rc, _, err = _run(runner_bin, "-m", m, "--resume", d / "missing.img")
    assert rc == 1 and "cannot read" in err


def test_an_image_is_never_overwritten(runner_bin, fx):
    d = fx["d"] / "exists"
    d.mkdir()
    out = d / "taken.img"
    out.write_bytes(b"precious")
    rc, stdout, err = _run(runner_bin, "-m", fx["model"], "-p", "hello", "-n", 10,
                           "--suspend-after", 5, "--session-out", out)
    assert rc == 1 and "already exists" in err, err[-400:]
    assert stdout == b"", "refused after generating, not before"
    assert out.read_bytes() == b"precious"


def test_a_schema_image_resumes_only_under_its_schema(runner_bin, fx):
    d = fx["d"] / "schema-refuse"
    d.mkdir()
    m = fx["model"]
    assert _run(runner_bin, "-m", m, "-p", "hello", "-n", N, "-s", "5", "--temp",
                "0.8", "--json-schema", fx["schema"], "--suspend-after", HALF,
                "--session-out", d / "s.img")[0] == 0
    rc, _, err = _run(runner_bin, "-m", m, "--resume", d / "s.img")
    assert rc == 1 and "give --json-schema naming that schema" in err, err[-400:]
    rc, _, err = _run(runner_bin, "-m", m, "--resume", d / "s.img",
                      "--json-schema", fx["other_schema"])
    assert rc == 1 and "give --json-schema naming that schema" in err, err[-400:]

    assert _run(runner_bin, "-m", m, "-p", "hello", "-n", N, "--ignore-eos",
                "--suspend-after", HALF, "--session-out", d / "plain.img")[0] == 0
    rc, _, err = _run(runner_bin, "-m", m, "--resume", d / "plain.img",
                      "--json-schema", fx["schema"])
    assert rc == 1 and "was not generated under a schema" in err, err[-400:]


def test_a_generation_that_ends_early_writes_no_image_and_says_so(runner_bin, fx):
    d = fx["d"] / "ended"
    d.mkdir()
    # this seed samples end-of-text well inside the budget on this fixture;
    # an ended generation has nothing to resume
    rc, _, err = _run(runner_bin, "-m", fx["model"], "-p", "hello", "-n", 300,
                      "-s", "3", "--temp", "1.0", "--session-out", d / "x.img")
    assert "[end of text]" in err, "the fixture no longer ends early on this seed"
    assert rc == 1 and "ended before the image point" in err, err[-400:]
    assert not (d / "x.img").exists()


@pytest.mark.parametrize("args,why", [
    (["-p", "hi", "-n", 10, "--suspend-after", 5], "needs --session-out"),
    (["-p", "hi", "-n", 10, "--fork-seed", 3], "needs --resume"),
    (["-p", "hi", "-n", 10, "--suspend-after", 10, "--session-out", "{d}/x.img"],
     "must stop before the -n budget"),
    (["-p", "hi", "-n", -1, "--session-out", "{d}/x.img"], "finite generation budget"),
    (["-p", "hi", "-n", 10, "--session-out", "{d}/x.img", "--transcript", "{d}/t.json"],
     "one-shot runs"),
    (["-p", "hi", "-n", 10, "--session-out", "{d}/x.img", "--draft-lookup"],
     "solo step loop"),
    (["--resume", "{d}/x.img", "-p", "hi"], "give no -p"),
    (["-p", "hi", "-n", 10, "--session-out", "{d}/x.img", "--watermark", "{d}/k.json"],
     "no --watermark"),
])
def test_session_flags_refuse_combinations_they_cannot_honour(runner_bin, fx, tmp_path, args, why):
    if "--watermark" in args:
        assert _run(runner_bin, "--watermark-keygen", tmp_path / "k.json")[0] == 0
    rc, out, err = _run(runner_bin, "-m", fx["model"],
                        *[str(a).format(d=tmp_path) for a in args])
    assert rc == 1 and why in err, err[-400:]
    assert out == b""
    assert not (tmp_path / "x.img").exists()


@pytest.mark.parametrize("flag", [["-s", "5"], ["-n", "60"], ["-c", "128"], ["--kv", "f16"],
                                  ["--temp", "0.5"], ["--top-k", "3"], ["--top-p", "0.5"],
                                  ["--min-p", "0.2"], ["--repeat-penalty", "1.5"]],
                         ids=lambda f: f[0])
def test_resume_refuses_a_flag_the_image_fixes(runner_bin, fx, flag):
    d = fx["d"] / ("fixed" + flag[0])
    d.mkdir()
    m = fx["model"]
    assert _run(runner_bin, "-m", m, "-p", "hello", "-n", 20, "--ignore-eos",
                "--suspend-after", 10, "--session-out", d / "s.img")[0] == 0
    rc, out, err = _run(runner_bin, "-m", m, "--resume", d / "s.img", *flag)
    assert rc == 1 and f"{flag[0]} would change them" in err, err[-400:]
    assert out == b""
    if flag[0] == "-s":
        assert "--fork-seed" in err


def test_resume_refuses_a_constraint_the_image_was_not_made_under(runner_bin, fx):
    d = fx["d"] / "constraint"
    d.mkdir()
    m = fx["model"]
    assert _run(runner_bin, "-m", m, "-p", "hello", "-n", 20, "-s", "2",
                "--suspend-after", 10, "--session-out", d / "s.img")[0] == 0
    for flag in ("--json", "--ignore-eos"):
        rc, out, err = _run(runner_bin, "-m", m, "--resume", d / "s.img", flag)
        assert rc == 1 and f"not generated under {flag}" in err, err[-400:]


def test_a_greedy_image_does_not_carry_the_clock(runner_bin, fx):
    """An unseeded run's rng is the wall clock, and the image recorded it even
    for a greedy generation that never draws from it: two images of the same
    greedy state differed whenever the runs straddled a second, which made
    the byte-identity gate above pass or fail by timing."""
    import time
    d = fx["d"] / "clock"
    d.mkdir()
    gen = ["-p", "hello", "--temp", "0", "--ignore-eos"]
    rc, _, err = _run(runner_bin, "-m", fx["model"], "-n", N, *gen,
                      "--session-out", d / "a.img")
    assert rc == 0, err[-800:]
    time.sleep(1.1)
    rc, _, err = _run(runner_bin, "-m", fx["model"], "-n", N, *gen,
                      "--suspend-after", HALF, "--session-out", d / "b1.img")
    assert rc == 0, err[-800:]
    time.sleep(1.1)
    rc, _, err = _run(runner_bin, "-m", fx["model"], "--resume", d / "b1.img",
                      "--session-out", d / "b2.img")
    assert rc == 0, err[-800:]
    assert (d / "a.img").read_bytes() == (d / "b2.img").read_bytes()


def test_an_image_resumes_whatever_the_model_path_spelling(runner_bin, fx):
    """R1.20: the engine's model key hashed the -m path as typed, so an image
    written with a relative path was refused when resumed with the absolute
    one (and the reverse), the same file under two spellings. The key now
    names the file."""
    d = fx["d"]
    rel, ab = "model.gguf", str(fx["model"].resolve())

    def run(model, *args):
        r = subprocess.run([runner_bin, "-t", "2", "-m", model, *map(str, args)], cwd=d,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        return r.returncode, r.stderr.decode(errors="replace")

    for write, resume, tag in ((rel, ab, "r2a"), (ab, rel, "a2r")):
        img = d / f"spell-{tag}.img"
        rc, err = run(write, "-p", "hello world", "-n", N, "--temp", "0",
                      "--suspend-after", HALF, "--session-out", img)
        assert rc == 0, err[-800:]
        rc, err = run(resume, "--resume", img)
        assert rc == 0, (tag, err[-800:])


# R3.60: an image carries the arithmetic route its rows were made in and the scored mark, under a new version.
def _header(path):
    b = pathlib.Path(path).read_bytes()
    (hl,) = struct.unpack_from("<I", b, 16)
    return b[:16], json.loads(b[20:20 + hl])


def test_an_image_names_its_route_and_mark_under_a_new_version(runner_bin, fx, tmp_path):
    """A reader of runner.session.1 ignores the route and the mark and trusts the rows, so an image that carries
    them is runner.session.2 / xyntetik.runner.session.v2, which that reader refuses."""
    img = tmp_path / "a.img"
    rc, _, err = _run(runner_bin, "-m", fx["model"], "-p", "hello", "--temp", "0", "--ignore-eos", "-n", 8,
                      "--session-out", img)
    assert rc == 0, err
    magic, h = _header(img)
    assert magic == b"runner.session.2", magic
    assert h["schema_version"] == "xyntetik.runner.session.v2", h["schema_version"]
    assert isinstance(h.get("route"), str) and len(h["route"]) == 16, h.get("route")
    assert h.get("scored_from", "absent") is None, h.get("scored_from", "absent")


def test_a_resume_into_another_route_keeps_the_rows_for_that_resume_only(runner_bin, fx, tmp_path):
    """An image made at -b 1 (the decode route) resumed at -b 64 (a prefill pass): the resume continues from its
    rows, but they are not the new route's prompt rows, so the image the resume writes marks them all
    (scored_from 0) and no later request reuses them. Resumed into its own route the mark stays none."""
    a = tmp_path / "b1.img"
    rc, _, err = _run(runner_bin, "-m", fx["model"], "-p", "hello", "--temp", "0", "--ignore-eos", "-b", "1",
                      "-n", 16, "--suspend-after", 8, "--session-out", a)
    assert rc == 0, err
    for b, want in (("64", 0), ("1", None)):
        out = tmp_path / f"r{b}.img"
        rc, _, err = _run(runner_bin, "-m", fx["model"], "--resume", a, "-b", b, "--session-out", out)
        assert rc == 0, err
        assert _header(out)[1].get("scored_from", "absent") == want, (b, _header(out)[1].get("scored_from", "absent"))


def test_an_image_from_before_the_mark_still_resumes_its_rows_for_itself(runner_bin, fx, tmp_path):
    """An image written before R3.60 (runner.session.1, no route, no mark) still resumes, and its rows serve that
    resume only: the image the resume writes marks them all."""
    a = tmp_path / "new.img"
    rc, _, err = _run(runner_bin, "-m", fx["model"], "-p", "hello", "--temp", "0", "--ignore-eos", "-n", 16,
                      "--suspend-after", 8, "--session-out", a)
    assert rc == 0, err
    b = bytearray(a.read_bytes()[:-32])
    (hl,) = struct.unpack_from("<I", b, 16)
    h = json.loads(bytes(b[20:20 + hl]))
    h.pop("route", None)
    h.pop("scored_from", None)
    h["schema_version"] = "xyntetik.runner.session.v1"
    hb = json.dumps(h, separators=(",", ":")).encode()
    old = b"runner.session.1" + struct.pack("<I", len(hb)) + hb + bytes(b[20 + hl:])
    v1 = tmp_path / "v1.img"
    v1.write_bytes(old + hashlib.sha256(old).digest())
    out = tmp_path / "from-v1.img"
    rc, _, err = _run(runner_bin, "-m", fx["model"], "--resume", v1, "--session-out", out)
    assert rc == 0, err
    assert _header(out)[1].get("scored_from", "absent") == 0, _header(out)[1].get("scored_from", "absent")


@pytest.mark.parametrize(
    "label,flags",
    [
        ("temp_min", ["--temp", "0"]),
        ("temp_max", ["--temp", "3.4028234663852886e+38", "-s", "7"]),
        ("top_k_min", ["--temp", "0.8", "-s", "7", "--top-k", "0"]),
        ("top_k_max", ["--temp", "0.8", "-s", "7", "--top-k", "2147483647"]),
        ("top_p_min", ["--temp", "0.8", "-s", "7", "--top-p", "0"]),
        ("top_p_max", ["--temp", "0.8", "-s", "7", "--top-p", "1"]),
        ("min_p_min", ["--temp", "0.8", "-s", "7", "--min-p", "0"]),
        ("min_p_max", ["--temp", "0.8", "-s", "7", "--min-p", "1"]),
        ("repeat_penalty_cli_min", ["--temp", "0.8", "-s", "7", "--repeat-penalty", "1.1754943508222875e-38"]),
        ("repeat_penalty_cli_max", ["--temp", "0.8", "-s", "7", "--repeat-penalty", "3.4028234663852886e+38"]),
    ],
)
def test_accepted_sampler_extremes_write_and_resume(runner_bin, fx, tmp_path, label, flags):
    """R6.161.18: every sampler boundary accepted by the CLI writer (including
    FLT_MAX formatted with %.9g as 3.40282347e+38 and top_k INT_MAX) writes a
    session image that --resume reads back and continues byte-identically."""
    straight = tmp_path / f"{label}-straight.img"
    part = tmp_path / f"{label}-part.img"
    resumed = tmp_path / f"{label}-resumed.img"
    common = ["-m", fx["model"], "-p", "hello", "--ignore-eos", "-n", 6, *flags]
    rc_a, _, err_a = _run(runner_bin, *common, "--session-out", straight)
    assert rc_a == 0, (label, err_a)
    rc_b1, _, err_b1 = _run(runner_bin, *common, "--suspend-after", 3, "--session-out", part)
    assert rc_b1 == 0, (label, err_b1)
    rc_b2, _, err_b2 = _run(runner_bin, "-m", fx["model"], "--resume", part, "--session-out", resumed)
    assert rc_b2 == 0, (label, err_b2)
    assert straight.read_bytes() == resumed.read_bytes(), label
