"""Family sampling defaults as a client sees them, and the diagnostics that
say what a request was served with.

The 2026-09-14 Windows report found Gemma 4 served under Gemma 3's preset,
which carried a repeat penalty of 1.10 that no Gemma generation_config has;
at the family's own temperature 1.0 that penalty turned every native tool
call into special-token soup, and the only way to see it was an A/B against
explicit request fields. Greedy gates never exercised it: at temperature 0
the penalty is bypassed by contract. So these tests run the family default
(positive temperature) with a fixed seed, and read the effective values back
from `runner_telemetry.sampling`, which is where a client can now see them.

The model is the CI fixture (random weights); the served preset is chosen by
the forced `--chat-template`, exactly as it is for a real checkpoint whose
template detects as that family. Nothing here judges output quality: the
claims are about which knobs applied and whether they were reported.
"""
import json
import pathlib
import subprocess
import sys
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))

from harness import RunnerServer, find_runner  # noqa: E402

# what the publishers' generation_config.json files say (docs/cross-family-remedy-2026-09-14.md)
PUBLISHED = {
    "gemma4":    {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "repeat_penalty": 1.0},
    "qwen38":    {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0},
    # Muse-Glimmer-1.5's generation_config.json (do_sample; no min_p, no repetition penalty)
    "muse15":    {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "repeat_penalty": 1.0},
    "granite42": {"temperature": 1.0, "top_p": 0.95, "top_k": 0,  "min_p": 0.0, "repeat_penalty": 1.0},
    # the config's repetition_penalty 1.05 is not taken: measured 0/8 vs 8/8 (sample.c)
    "qwen3-coder": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0},
    # model cards, no sampling keys in the repository's generation_config
    # (docs/serving-guidance.json)
    "qwen35":    {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0},
    "qwen35-nothink": {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0},
    "qwen36":    {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0},
    "nemotron":  {"temperature": 0.6, "top_p": 0.95, "top_k": 0,  "min_p": 0.0, "repeat_penalty": 1.0},
    "apertus":   {"temperature": 0.8, "top_p": 0.9,  "top_k": 0,  "min_p": 0.0, "repeat_penalty": 1.0},
}
TEMPLATE_FOR = {"gemma4": "gemma4-mainline", "qwen38": "qwen38", "muse15": "muse15",
                "granite42": "granite42", "qwen3-coder": "qwen3-coder",
                "qwen35": "qwen35", "qwen35-nothink": "qwen35-nothink", "qwen36": "qwen36",
                "nemotron": "nemotron", "apertus": "apertus"}
# families whose tool calls ride the generic envelope (Nemotron Nano speaks
# its own <TOOLCALL> protocol since 2026-10-09, suite R2.4.4)
NOT_NATIVE = {"apertus"}


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    m = tmp_path_factory.mktemp("sampling") / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m)],
                   check=True, stdout=subprocess.DEVNULL)
    return m


def _server(model, template, extra=()):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    return RunnerServer(exe, model, ctx=2048, parallel=1,
                        extra_args=["--gpu", "off", "-t", "2",
                                    "--chat-template", template, *extra])


def _get(server, path):
    with urllib.request.urlopen(server.base_url + path, timeout=30) as r:
        return json.load(r)


def _post(server, path, payload, stream=False):
    req = urllib.request.Request(server.base_url + path,
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        body = r.read()
    if not stream:
        return json.loads(body)
    events = []
    for line in body.decode().splitlines():
        if line.startswith("data: ") and line[6:] != "[DONE]":
            events.append(json.loads(line[6:]))
    return events


def _chat(server, model_id, **fields):
    body = {"model": model_id, "max_tokens": 48,
            "messages": [{"role": "user", "content": "Write a limerick."}]}
    body.update(fields)
    return _post(server, "/v1/chat/completions", body)


@pytest.mark.parametrize("preset", sorted(PUBLISHED))
def test_family_preset_matches_the_publisher(model, preset):
    """/v1/capabilities reports the served preset and its five values; they
    are the publisher's, repeat penalty included."""
    with _server(model, TEMPLATE_FOR[preset]) as srv:
        caps = _get(srv, "/v1/capabilities")
        s = caps["sampling"]
        assert s["preset"] == preset, s
        for k, v in PUBLISHED[preset].items():
            assert s[k] == pytest.approx(v, abs=1e-6), (preset, k, s)
        assert caps["template"] == TEMPLATE_FOR[preset], caps
        assert caps["tool_protocol"]["native"] is (preset not in NOT_NATIVE), caps


def test_gemma4_default_request_is_served_at_the_published_values(model):
    """A request with no sampling fields, at the family's positive
    temperature: the diagnostics name the preset, every value comes from it,
    and the repeat penalty is 1.0."""
    with _server(model, "gemma4-mainline") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        d = _chat(srv, mid)
        t = d["runner_telemetry"]["sampling"]
        assert t["preset"] == "gemma4", t
        for k, v in PUBLISHED["gemma4"].items():
            assert t[k] == pytest.approx(v, abs=1e-6), (k, t)
        assert set(t["source"].values()) == {"preset"}, t
        tp = d["runner_telemetry"]["tool_protocol"]
        assert tp == {"template": "gemma4-mainline", "family": "gemma4",
                      "tools": False, "constrained": False,
                      "parse_only": False}, tp


def test_penalty_is_off_by_default_and_acts_when_asked(model):
    """Fixed seed, positive temperature: the default run equals an explicit
    repeat_penalty 1.0 run token for token, and differs from an explicit
    1.1 run, so the default really is off and the knob really acts. The
    greedy control shows why greedy gates could not see this: at
    temperature 0 the penalty is bypassed, and 1.0 and 1.1 agree."""
    with _server(model, "gemma4-mainline") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        default = _chat(srv, mid, seed=7)
        explicit_off = _chat(srv, mid, seed=7, repeat_penalty=1.0)
        explicit_on = _chat(srv, mid, seed=7, repeat_penalty=1.1)
        text = lambda d: d["choices"][0]["message"]["content"]  # noqa: E731
        assert text(default) == text(explicit_off), (text(default), text(explicit_off))
        assert text(default) != text(explicit_on), text(default)
        assert default["runner_telemetry"]["sampling"]["source"]["repeat_penalty"] == "preset"
        assert explicit_on["runner_telemetry"]["sampling"]["source"]["repeat_penalty"] == "request"
        assert explicit_on["runner_telemetry"]["sampling"]["repeat_penalty"] == pytest.approx(1.1)
        assert explicit_on["runner_telemetry"]["sampling"]["seed"] == 7
        greedy_off = _chat(srv, mid, temperature=0, repeat_penalty=1.0)
        greedy_on = _chat(srv, mid, temperature=0, repeat_penalty=1.1)
        assert text(greedy_off) == text(greedy_on)


def test_request_overrides_do_not_leak_into_the_next_request(model):
    with _server(model, "gemma4-mainline") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        _chat(srv, mid, temperature=0.2, repeat_penalty=1.5, top_k=3)
        d = _chat(srv, mid)
        t = d["runner_telemetry"]["sampling"]
        for k, v in PUBLISHED["gemma4"].items():
            assert t[k] == pytest.approx(v, abs=1e-6), (k, t)
        assert set(t["source"].values()) == {"preset"}, t


def test_cli_override_is_named_as_the_source(model):
    """--repeat-penalty on the command line beats the preset and is reported
    as the cli source; a request field still beats both."""
    with _server(model, "gemma4-mainline", extra=["--repeat-penalty", "1.3"]) as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        caps = _get(srv, "/v1/capabilities")
        assert caps["sampling"]["repeat_penalty"] == pytest.approx(1.3)
        d = _chat(srv, mid)
        t = d["runner_telemetry"]["sampling"]
        assert t["repeat_penalty"] == pytest.approx(1.3) and t["source"]["repeat_penalty"] == "cli", t
        assert t["source"]["temperature"] == "preset", t
        d = _chat(srv, mid, repeat_penalty=1.0)
        t = d["runner_telemetry"]["sampling"]
        assert t["repeat_penalty"] == pytest.approx(1.0) and t["source"]["repeat_penalty"] == "request", t


def test_stream_usage_chunk_carries_the_diagnostics(model):
    with _server(model, "gemma4-mainline") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        events = _post(srv, "/v1/chat/completions", {
            "model": mid, "max_tokens": 8, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}]}, stream=True)
        usage = [e for e in events if e.get("usage")]
        assert usage, events
        t = usage[-1]["runner_telemetry"]["sampling"]
        assert t["preset"] == "gemma4" and t["repeat_penalty"] == pytest.approx(1.0), t
        assert usage[-1]["runner_telemetry"]["tool_protocol"]["template"] == "gemma4-mainline"


def test_native_tool_turn_reports_its_contract(model):
    """With tools declared the diagnostics say which contract applied: the
    XML families parse without a grammar, Qwen3-Coder is constrained."""
    with _server(model, "qwen38") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        d = _chat(srv, mid, tools=[{"type": "function", "function": {
            "name": "bash", "parameters": {"type": "object", "properties": {
                "command": {"type": "string"}}, "required": ["command"]}}}])
        tp = d["runner_telemetry"]["tool_protocol"]
        assert tp == {"template": "qwen38", "family": "qwen3_xml", "tools": True,
                      "constrained": False, "parse_only": True}, tp
        assert d["runner_telemetry"]["sampling"]["preset"] == "qwen38"
    with _server(model, "qwen3-coder") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        bash = [{"type": "function", "function": {
            "name": "bash", "parameters": {"type": "object", "properties": {
                "command": {"type": "string"}}, "required": ["command"]}}}]
        # auto: the model's free turn, parsed; required: the grammar
        d = _chat(srv, mid, tools=bash)
        tp = d["runner_telemetry"]["tool_protocol"]
        assert tp["constrained"] is False and tp["parse_only"] is True, tp
        assert d["runner_telemetry"]["sampling"]["preset"] == "qwen3-coder"
        d = _chat(srv, mid, tools=bash, tool_choice="required")
        tp = d["runner_telemetry"]["tool_protocol"]
        assert tp["constrained"] is True and tp["parse_only"] is False, tp


def test_telemetry_names_its_stage_timing_and_fault_counter(model):
    """prefill is measured over the tokens it evaluated, apart from decode;
    the page-fault number says which counter it came from."""
    with _server(model, "gemma4-mainline") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        d = _chat(srv, mid, max_tokens=8)
        t = d["runner_telemetry"]
        assert t["page_fault_counter"] in ("major", "all"), t
        tm = t["timing"]
        assert tm["prefill_tokens"] == t["prompt_eval_tokens"], (tm, t)
        assert tm["prefill_seconds"] > 0 and tm["prefill_tok_s"] > 0, tm
        # the stages before prefill are measured too, and the first visible
        # byte cannot precede the prefill that produced it
        for k in ("queue_seconds", "tokenize_seconds", "device_wait_seconds"):
            assert isinstance(tm[k], float) and tm[k] >= 0, (k, tm)
        assert tm["first_visible_seconds"] >= tm["prefill_seconds"], tm
        assert tm["first_visible_seconds"] < 60, tm
        # a second identical prompt is served from the prefix cache: nothing
        # to prefill but the trailing rows, and the timing says so
        d2 = _chat(srv, mid, max_tokens=8)
        assert d2["runner_telemetry"]["timing"]["prefill_tokens"] < tm["prefill_tokens"], d2["runner_telemetry"]


@pytest.fixture(scope="module")
def file_model(tmp_path_factory):
    """A fixture whose GGUF carries publisher sampling defaults, values no
    preset has, so a reading can only have come from the file."""
    m = tmp_path_factory.mktemp("sampling-file") / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m),
                    "--sampling", "0.37,0.81,23,0.02"],
                   check=True, stdout=subprocess.DEVNULL)
    return m


def test_the_files_sampling_keys_sit_between_preset_and_overrides(file_model):
    """R4.12.6: general.sampling.* applies when the request and the CLI say
    nothing, is named as the `file` source, and loses to both; the file's
    repeat penalty is never read, so the preset's stays."""
    with _server(file_model, "gemma4-mainline") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        caps = _get(srv, "/v1/capabilities")["sampling"]
        assert caps["preset"] == "gemma4", caps
        want = {"temperature": 0.37, "top_p": 0.81, "top_k": 23, "min_p": 0.02}
        for k, v in want.items():
            assert caps[k] == pytest.approx(v, abs=1e-6), (k, caps)
        t = _chat(srv, mid)["runner_telemetry"]["sampling"]
        for k, v in want.items():
            assert t[k] == pytest.approx(v, abs=1e-6), (k, t)
            assert t["source"][k] == "file", (k, t)
        assert t["repeat_penalty"] == pytest.approx(1.0)
        assert t["source"]["repeat_penalty"] == "preset", t
        t = _chat(srv, mid, temperature=0.9)["runner_telemetry"]["sampling"]
        assert t["temperature"] == pytest.approx(0.9) and t["source"]["temperature"] == "request"
        assert t["source"]["top_p"] == "file", t
    with _server(file_model, "gemma4-mainline", extra=["--top-p", "0.5"]) as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        t = _chat(srv, mid)["runner_telemetry"]["sampling"]
        assert t["top_p"] == pytest.approx(0.5) and t["source"]["top_p"] == "cli", t
        assert t["source"]["temperature"] == "file", t


@pytest.fixture(scope="module")
def muse15_file_model(tmp_path_factory):
    """Muse-Glimmer-1.5 as its three GGUFs declare it: general.sampling temp 1.0, top_p 0.95, top_k 64, and no
    min_p."""
    m = tmp_path_factory.mktemp("sampling-muse15") / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m), "--sampling", "1.0,0.95,64"],
                   check=True, stdout=subprocess.DEVNULL)
    return m


def test_muse15_is_served_at_its_publisher_values_with_no_min_p(muse15_file_model):
    """The file's three keys and the preset agree; the min_p the generic preset adds (0.05) is not the publisher's,
    and the request is served without it. A --min-p flag and a request field still apply, named as their source."""
    with _server(muse15_file_model, "muse15") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        caps = _get(srv, "/v1/capabilities")["sampling"]
        assert caps["preset"] == "muse15", caps
        t = _chat(srv, mid)["runner_telemetry"]["sampling"]
        want = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "repeat_penalty": 1.0}
        for k, v in want.items():
            assert t[k] == pytest.approx(v, abs=1e-6), (k, t)
        assert t["source"]["min_p"] == "preset" and t["source"]["temperature"] == "file", t
        t = _chat(srv, mid, min_p=0.1)["runner_telemetry"]["sampling"]
        assert t["min_p"] == pytest.approx(0.1) and t["source"]["min_p"] == "request", t
    with _server(muse15_file_model, "muse15", extra=["--min-p", "0.05"]) as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        t = _chat(srv, mid)["runner_telemetry"]["sampling"]
        assert t["min_p"] == pytest.approx(0.05) and t["source"]["min_p"] == "cli", t
    # Muse-Glimmer-30B publishes no sampling defaults and keeps the generic preset, min_p included
    with _server(muse15_file_model, "muse") as srv:
        caps = _get(srv, "/v1/capabilities")["sampling"]
        assert caps["preset"] == "generic" and caps["min_p"] == pytest.approx(0.05), caps


def test_a_file_without_the_keys_is_served_at_the_preset(model):
    with _server(model, "gemma4-mainline") as srv:
        mid = _get(srv, "/v1/models")["data"][0]["id"]
        t = _chat(srv, mid)["runner_telemetry"]["sampling"]
        assert "file" not in t["source"].values(), t


def test_a_server_seed_fixes_unseeded_sampling_at_any_parallel(model):
    """An unseeded sampled request draws from the server seed and its arrival
    order, not from the slot that serves it. Which idle slot takes a request
    is the scheduler's choice and depends on timing, so a stream kept per slot
    made the same requests under the same -s seed sample differently from one
    run to the next at --parallel 2 or more."""
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    prompts = ["Write a limerick.", "Name a colour.", "Count to five.",
               "Say something else.", "Write a limerick."]

    def run(parallel):
        with RunnerServer(exe, model, ctx=2048, parallel=parallel,
                          extra_args=["--gpu", "off", "-t", "2", "-s", "42",
                                      "--chat-template", "chatml"]) as srv:
            out = []
            for p in prompts:
                r = _post(srv, "/v1/chat/completions", {
                    "max_tokens": 16, "temperature": 1.0, "top_k": 0,
                    "top_p": 1.0, "messages": [{"role": "user", "content": p}]})
                out.append(r["choices"][0]["message"]["content"])
            return out

    one, two, two_again = run(1), run(2), run(2)
    assert one == two == two_again
    # the streams differ by arrival: the first and last prompts are the same
    # text, sampled under two different positions in the sequence
    assert one[0] != one[4]


def test_a_small_request_seed_does_not_pin_the_first_token(model):
    """Seeds 1, 2, 3, ... are the ones clients send. Installed raw as the
    sampler's xorshift64 state, every one of them drew 0.0 first, so the
    first sampled token was the most likely one whatever the seed; a request
    whose first token is the decision (a one-token classification) was greedy
    under every small seed. With the seed mixed, the first token varies."""
    srv_cm = _server(model, "chatml")
    with srv_cm as srv:
        firsts = set()
        for seed in range(1, 25):
            r = _post(srv, "/v1/completions", {
                "prompt": "hello", "max_tokens": 1, "temperature": 1.0,
                "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": seed})
            firsts.add(r["choices"][0]["text"])
    assert len(firsts) > 1, firsts


def test_a_small_cli_seed_does_not_pin_the_first_token(model):
    """The same for `-s`: the CLI installed its seed raw as well."""
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    firsts = set()
    for seed in range(1, 9):
        p = subprocess.run([exe, "-m", str(model), "-p", "hello", "-n", "1",
                            "--temp", "1", "--top-k", "0", "--top-p", "1",
                            "--min-p", "0", "-s", str(seed), "--gpu", "off",
                            "-t", "2"],
                           capture_output=True, check=True)
        firsts.add(p.stdout)
    assert len(firsts) > 1, firsts
