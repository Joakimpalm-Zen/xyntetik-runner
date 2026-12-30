"""Speculative telemetry reports execution, not a configured draft."""

import json
import pathlib
import subprocess
import sys
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))

from harness import RunnerServer, find_runner  # noqa: E402


def _post_file(server, name):
    payload = (ROOT / "tests" / "fixtures" / name).read_bytes()
    request = urllib.request.Request(
        server.base_url + "/v1/completions", data=payload,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def test_logprobs_reports_speculation_as_not_engaged():
    """Logprob capture selects the solo walk even when --draft is loaded."""
    model = ROOT / "test.gguf"
    with RunnerServer(
        find_runner(ROOT), model, ctx=256, parallel=1,
        extra_args=["--gpu", "off", "--draft", str(model)],
    ) as server:
        plain = _post_file(server, "completion_spec.json")
        assert plain["runner_telemetry"]["speculative"] is True

        logged = _post_file(server, "completion_spec_logprobs.json")
        assert logged["choices"][0]["logprobs"]["token_logprobs"]
        assert logged["runner_telemetry"]["speculative"] is False


def _http(server, path, payload=None):
    data = b"" if path == "/unload" else (
        json.dumps(payload).encode() if payload is not None else None)
    req = urllib.request.Request(server.base_url + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)


@pytest.mark.parametrize("parallel", [1, 2])
@pytest.mark.parametrize("source", ["lookup", "mtp", "model", "refused"])
def test_capabilities_report_resident_drafting(tmp_path, parallel, source):
    """Loaded, configured heads are active; an absent or refused draft is
    not. Requests independently prove the advertised path is being driven.
    """
    model = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py",
                    "--mtp-layers", "1", str(model)], check=True,
                   stdout=subprocess.DEVNULL)
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"not a model")
    flags = {"lookup": ["--draft-lookup"], "mtp": ["--mtp"],
             "model": ["--draft", str(model)],
             "refused": ["--draft", str(bad)]}[source]
    with RunnerServer(find_runner(ROOT), model, ctx=256, parallel=parallel,
                      extra_args=["--gpu", "off", "-t", "2", *flags]) as srv:
        expected = {"requested": True, "active": source != "refused"}
        if source != "refused":
            expected["source"] = source
        caps = _http(srv, "/v1/capabilities")
        if source == "refused":
            assert caps["draft"].pop("reason", None), "refusal needs a reason"
        assert caps["draft"] == expected
        assert caps["mtp"]["consumed"] is (source == "mtp")
        payload = {"prompt": "hello there", "max_tokens": 24,
                   "temperature": 0, "seed": 1}
        for _ in range(2):
            out = _http(srv, "/v1/completions", payload)["runner_telemetry"]
            assert out["speculative"] is (source != "refused")
            if source != "refused":
                assert out["speculation"]["source"] == source
                assert out["speculation"]["rounds"] > 0
        if parallel == 1:
            assert _http(srv, "/unload")["status"] == "ok"
            idle = _http(srv, "/v1/capabilities")
            assert idle["draft"]["active"] is False
            assert "source" not in idle["draft"]
            assert idle["mtp"]["consumed"] is False
            _http(srv, "/v1/completions", payload)
            loaded = _http(srv, "/v1/capabilities")
            loaded["draft"].pop("reason", None)
            assert loaded["draft"] == expected


def test_two_slots_of_an_mtp_model_shut_down_cleanly(tmp_path):
    """The head's norm conversions are made once, in the shared bind phase,
    and every slot holds the same pointers; freeing them per slot freed them
    twice, and the abort came after every request had already been answered,
    where no server test was looking. The harness now reads the exit code of
    a stop; this test says so explicitly for the shape that crashed."""
    model = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py",
                    "--mtp-layers", "1", str(model)], check=True,
                   stdout=subprocess.DEVNULL)
    srv = RunnerServer(find_runner(ROOT), model, ctx=256, parallel=2,
                       extra_args=["--gpu", "off", "-t", "2", "--mtp"])
    srv.start()
    assert _http(srv, "/v1/capabilities")["mtp"]["consumed"] is True
    srv.stop()
    # Windows terminates rather than signals, so its exit code says nothing
    # about the shutdown path; the harness does not judge it there either.
    if sys.platform != "win32":
        assert srv.exit_code == 0, srv.exit_code


def test_spec_prof_prints_when_a_constrained_document_completes(tmp_path):
    """R3.3.10: RUNNER_SPEC_PROF=1 prints its line at every exit of the
    speculative walk. Three early returns on a completed constrained
    document (a close before a token's forward, mid-round, at a plain token)
    printed the round summary but skipped the profile, so such a run never
    reported where its time went. A schema closes the turn the moment its
    object ends (plain --json mode on this fixture writes `{}` and then runs
    on to a stop token, which leaves through the common exit and proved
    nothing: the old build printed the line there too). The model drafts for
    itself."""
    import os
    model = ROOT / "test.gguf"
    schema = tmp_path / "s.json"
    schema.write_text('{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}')
    env = dict(os.environ, RUNNER_SPEC_PROF="1")
    p = subprocess.run(
        [str(find_runner(ROOT)), "-m", str(model), "-p", "A JSON object:", "-n", "400",
         "--temp", "0", "--gpu", "off", "--json", str(schema), "--draft", str(model)],
        cwd=ROOT, env=env, capture_output=True, timeout=120)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err
    assert "a" in json.loads(p.stdout.decode(errors="replace"))
    assert "spec: " in err and "spec-prof: draft " in err, err[-800:]


def _parse_spec_line(stderr_text: str) -> dict[str, int]:
    import re
    m = re.search(
        r"spec:\s*(\d+)\s*rounds,\s*(\d+)\s*drafted,\s*(\d+)\s*accepted.*?"
        r"grammar\s*(\d+)/(\d+),\s*lookup\s*(\d+)/(\d+),\s*draft catch-up\s*(\d+)",
        stderr_text,
    )
    assert m is not None, f"missing spec summary line in:\n{stderr_text[-800:]}"
    return {
        "rounds": int(m.group(1)),
        "drafted": int(m.group(2)),
        "accepted": int(m.group(3)),
        "gr_accepted": int(m.group(4)),
        "gr_drafted": int(m.group(5)),
        "lk_accepted": int(m.group(6)),
        "lk_drafted": int(m.group(7)),
        "draft_fed": int(m.group(8)),
    }


@pytest.mark.parametrize("source", ["model", "mtp"])
@pytest.mark.parametrize("tree_mode", ["0", "1"])
def test_draft_conf_min_first_token_rule_zero_parity_and_target_identity(
    tmp_path, source, tree_mode
):
    """--draft-conf-min 0 matches omitted byte-for-byte; a threshold above the
    fixture's near-uniform softmax (~1/V) enforces the first-token rule (1 head/model
    draft per round, keeping lookup tail counts independent) while preserving
    exact greedy target output across linear and tree verification."""
    import os

    model = tmp_path / "mtp_fixture.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/make-test-model.py"), "--mtp-layers", "1", str(model)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    runner = str(find_runner(ROOT))
    draft_flags = ["--mtp", "--draft-k", "4"] if source == "mtp" else ["--draft", str(model), "--draft-k", "4"]
    env = dict(os.environ, RUNNER_SPEC_STATS="1", RUNNER_SPEC_ALWAYS="1", RUNNER_SPEC_TREE=tree_mode)

    # 1. Short prompt/horizon (< 5 tokens before completion): zero n-gram lookup hits,
    # proving the first-token rule directly (total drafted == rounds).
    short_cmd = [runner, "-m", str(model), "-p", "ab", "-n", "4", "--temp", "0", "--gpu", "off", "-t", "2"]
    short_omitted = subprocess.run(
        [*short_cmd, *draft_flags], cwd=ROOT, env=env, capture_output=True, timeout=60, check=True
    )
    short_strict = subprocess.run(
        [*short_cmd, *draft_flags, "--draft-conf-min", "0.9999"],
        cwd=ROOT, env=env, capture_output=True, timeout=60, check=True,
    )
    st_short_omitted = _parse_spec_line(short_omitted.stderr.decode(errors="replace"))
    st_short_strict = _parse_spec_line(short_strict.stderr.decode(errors="replace"))
    assert st_short_strict["lk_drafted"] == 0
    assert st_short_strict["rounds"] > 0
    assert st_short_strict["drafted"] == st_short_strict["rounds"], st_short_strict
    assert st_short_omitted["drafted"] > st_short_omitted["rounds"], st_short_omitted

    # 2. Longer horizon where hybrid 5-gram lookup tail also engages independently:
    # omitted vs --draft-conf-min 0 match identically, output matches plain greedy
    # byte-for-byte, lookup drafts stay independent, and head/model drafts equal 1/round.
    prompt = "alpha beta gamma delta epsilon zeta"
    base_cmd = [
        runner, "-m", str(model), "-p", prompt, "-n", "16",
        "--temp", "0", "--gpu", "off", "-t", "2",
    ]
    plain = subprocess.run(base_cmd, cwd=ROOT, env=env, capture_output=True, timeout=60, check=True)
    omitted = subprocess.run(
        [*base_cmd, *draft_flags], cwd=ROOT, env=env, capture_output=True, timeout=60, check=True
    )
    zero = subprocess.run(
        [*base_cmd, *draft_flags, "--draft-conf-min", "0"],
        cwd=ROOT, env=env, capture_output=True, timeout=60, check=True,
    )
    strict = subprocess.run(
        [*base_cmd, *draft_flags, "--draft-conf-min", "0.9999"],
        cwd=ROOT, env=env, capture_output=True, timeout=60, check=True,
    )

    assert omitted.stdout == plain.stdout
    assert zero.stdout == plain.stdout
    assert strict.stdout == plain.stdout

    st_omitted = _parse_spec_line(omitted.stderr.decode(errors="replace"))
    st_zero = _parse_spec_line(zero.stderr.decode(errors="replace"))
    st_strict = _parse_spec_line(strict.stderr.decode(errors="replace"))

    assert st_zero == st_omitted
    head_omitted = st_omitted["drafted"] - st_omitted["lk_drafted"] - st_omitted["gr_drafted"]
    head_strict = st_strict["drafted"] - st_strict["lk_drafted"] - st_strict["gr_drafted"]
    assert st_strict["rounds"] > 0
    assert st_strict["lk_drafted"] > 0, st_strict
    assert head_omitted > st_omitted["rounds"], st_omitted
    assert 0 < head_strict <= st_strict["rounds"], st_strict
    assert head_strict < head_omitted, (st_strict, st_omitted)


def test_draft_conf_min_persists_across_server_unload_reload(tmp_path):
    """SV.mp.draft_conf_min survives POST /unload and lazy target/draft reload."""
    model = tmp_path / "reload_mtp.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/make-test-model.py"), "--mtp-layers", "1", str(model)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    payload = {"prompt": "ab", "max_tokens": 4, "temperature": 0, "seed": 1}
    with RunnerServer(
        find_runner(ROOT),
        model,
        ctx=256,
        parallel=1,
        extra_args=["--gpu", "off", "-t", "2", "--mtp", "--draft-k", "4"],
    ) as unclamped_srv:
        unclamped = _http(unclamped_srv, "/v1/completions", payload)["runner_telemetry"]["speculation"]
        assert unclamped["drafted"] > unclamped["rounds"], unclamped

    with RunnerServer(
        find_runner(ROOT),
        model,
        ctx=256,
        parallel=1,
        extra_args=["--gpu", "off", "-t", "2", "--mtp", "--draft-k", "4", "--draft-conf-min", "0.9999"],
    ) as srv:
        first = _http(srv, "/v1/completions", payload)["runner_telemetry"]["speculation"]
        assert first["rounds"] > 0
        assert first["drafted"] == first["rounds"], first
        assert first["drafted"] < unclamped["drafted"]
        assert _http(srv, "/unload")["status"] == "ok"
        second = _http(srv, "/v1/completions", payload)["runner_telemetry"]["speculation"]
        assert second == first

