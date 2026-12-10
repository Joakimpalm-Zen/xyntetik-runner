"""The loop guard: detect a repeating reasoning turn and close it (R4.12.18).

A distilled model that starts repeating inside a reasoning turn runs to the
token limit and the turn is lost. The lab measured 6 of 9 closed-loop failures
that way on a 14B student, with 18 of 19 capped training rollouts carrying a
repeated span, and the literature says looping is universal in small and
distilled models and worst under greedy decoding (arXiv 2512.12895).

This is the detect-and-force-close half. Detection looks at the GENERATED
suffix only and, on a hit inside a reasoning turn, closes the turn through the
same path the reasoning budget uses, so the model writes its own next header
and everything downstream sees ordinary generation. Rewind-and-resample is
deliberately not here.

Driven with the scripted-reply hook, which is the only way to make a fixture
loop on purpose: the script supplies the repetition, and what is measured is
where the runner stops accepting it.
"""
import json
import pathlib
import subprocess
import sys
import urllib.error
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))

from harness import RunnerServer, find_runner  # noqa: E402

# the shape the lab measured: a short arithmetic span repeated back to back
LOOP = "28 + 5 = 28 + 5 = " * 6
OPEN_REASONING = "<|start|>assistant to=self<|message|>"
OPEN_ANSWER = "<|start|>assistant to=user<|message|>"
GUARD = {"loop_guard": True, "loop_guard_span": 4, "loop_guard_repeats": 3}


@pytest.fixture(scope="module")
def muse_model(tmp_path_factory):
    m = tmp_path_factory.mktemp("loop") / "muse.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--muse-glimmer",
                    "--control", "<|start|>,<|message|>,<|eom|>,<|eot|>", str(m)],
                   check=True, stdout=subprocess.DEVNULL)
    return m


@pytest.fixture(scope="module")
def plain_model(tmp_path_factory):
    m = tmp_path_factory.mktemp("loop") / "plain.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m)],
                   check=True, stdout=subprocess.DEVNULL)
    return m


def _serve(model, extra=()):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    return RunnerServer(exe, model, ctx=2048, parallel=1,
                        extra_args=["--gpu", "off", "-t", "2", *extra],
                        env={"RUNNER_TEST_SCRIPTED_REPLY": "1"})


@pytest.fixture(scope="module")
def muse(muse_model):
    with _serve(muse_model) as srv:
        yield srv


@pytest.fixture(scope="module")
def muse_guarded(muse_model):
    with _serve(muse_model, ["--loop-guard"]) as srv:
        yield srv


@pytest.fixture(scope="module")
def plain(plain_model):
    with _serve(plain_model) as srv:
        yield srv


@pytest.fixture(scope="module")
def muse_draft(muse_model):
    """The speculative walk (prompt-lookup drafting, no draft model)."""
    with _serve(muse_model, ["--draft-lookup"]) as srv:
        with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=30) as r:
            srv.model_id = json.load(r)["data"][0]["id"]
        yield srv


def _post(server, **body):
    payload = {"prompt": OPEN_REASONING, "max_tokens": 200, "temperature": 0,
               "runner_test_reply": LOOP}
    payload.update(body)
    req = urllib.request.Request(server.base_url + "/v1/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _guard(body):
    return body.get("runner_telemetry", {}).get("loop_guard")


def test_without_the_guard_the_loop_runs_to_the_budget(muse):
    code, body = _post(muse)
    assert code == 200, body
    assert _guard(body) is None
    assert body["choices"][0]["text"] == LOOP[:len(body["choices"][0]["text"])]
    assert len(body["choices"][0]["text"]) > 100


def test_the_guard_closes_a_repeating_reasoning_turn(muse):
    code, body = _post(muse, **GUARD)
    assert code == 200, body
    g = _guard(body)
    assert g["interventions"] == 1
    # it closed the turn rather than ending the request
    assert g["ended_turn"] is False
    # and it did so early: the unguarded run emitted the whole script
    assert len(body["choices"][0]["text"]) < 40


def test_the_guard_is_scoped_to_reasoning_by_default(muse):
    """Every measured runaway is a reasoning turn, and a repeated span in an
    ANSWER is often a legitimate table or list, so widening is a request."""
    code, body = _post(muse, prompt=OPEN_ANSWER, **GUARD)
    assert code == 200, body
    assert _guard(body)["interventions"] == 0
    assert len(body["choices"][0]["text"]) > 100


def test_widening_it_ends_the_turn_outside_reasoning(muse):
    code, body = _post(muse, prompt=OPEN_ANSWER, loop_guard_everywhere=True, **GUARD)
    assert code == 200, body
    g = _guard(body)
    assert g["interventions"] == 1 and g["ended_turn"] is True
    assert len(body["choices"][0]["text"]) < 40


def test_a_run_with_no_repetition_is_untouched(muse):
    """The guard must not fire on ordinary text, or it is worse than nothing."""
    plain_text = "the quick brown fox jumps over the lazy dog and keeps going"
    code, body = _post(muse, runner_test_reply=plain_text, **GUARD)
    assert code == 200, body
    assert _guard(body)["interventions"] == 0
    assert body["choices"][0]["text"].startswith("the quick brown fox")


def test_the_server_default_applies_and_a_request_can_turn_it_off(muse_guarded):
    code, body = _post(muse_guarded)
    assert code == 200, body
    assert _guard(body)["interventions"] == 1

    code, body = _post(muse_guarded, loop_guard=False)
    assert code == 200, body
    assert _guard(body) is None
    assert len(body["choices"][0]["text"]) > 100


# R4.12.23: each refusal names the field that broke its rule, and says whether
# it was the wrong type or out of range, as the sampling fields do (RI-5).
@pytest.mark.parametrize("bad,param,why", [
    ({"loop_guard_span": 1}, "loop_guard_span", "invalid_value"),
    ({"loop_guard_span": 500}, "loop_guard_span", "invalid_value"),
    ({"loop_guard_repeats": 1}, "loop_guard_repeats", "invalid_value"),
    ({"loop_guard_window": 4}, "loop_guard_window", "invalid_value"),
    ({"loop_guard_span": 1.5}, "loop_guard_span", "invalid_value"),
    ({"loop_guard_repeats": "3"}, "loop_guard_repeats", "invalid_type"),
    # every value in range, the window too narrow for the repetition asked for
    ({"loop_guard_span": 100, "loop_guard_repeats": 4, "loop_guard_window": 64},
     "loop_guard_window", "invalid_value"),
    ({"loop_guard_everywhere": "yes"}, "loop_guard_everywhere", "invalid_type"),
])
def test_out_of_range_settings_are_refused(muse, bad, param, why):
    code, body = _post(muse, loop_guard=True, **bad)
    assert code == 400, (bad, body)
    assert body["error"]["param"] == param, body
    assert body["error"]["code"] == why, body


def test_a_non_boolean_switch_is_refused_by_name(muse):
    code, body = _post(muse, loop_guard="on")
    assert code == 400, body
    assert body["error"]["param"] == "loop_guard", body
    assert body["error"]["code"] == "invalid_type", body


def test_a_model_with_no_reasoning_channel_refuses_the_default_scope(plain):
    """Refused rather than ignored: with no channel to watch and no widening,
    the guard could never fire, and one that silently never runs is worse
    than none at all."""
    code, body = _post(plain, prompt="hi", loop_guard=True)
    assert code == 400, body
    assert "reasoning channel" in json.dumps(body)
    assert body["error"]["param"] == "loop_guard", body
    assert body["error"]["code"] == "unsupported_parameter", body
    # widened, it works on that model
    code, body = _post(plain, prompt="hi", loop_guard=True,
                       loop_guard_everywhere=True, loop_guard_span=4,
                       loop_guard_repeats=3)
    assert code == 200, body
    assert _guard(body)["interventions"] == 1


# A model can re-enter reasoning after each forced close and loop again: the
# lab measured one task taking 5 closes and 648 thinking tokens without ever
# terminating (2026-09-26). Closing a turn forever is not a guard, it is a
# slower loop, so past the cap the request ends with finish_reason "loop".

# Shaped so a SCRIPT can survive its own forced close, which a real model does
# for free: the repetition completes, one more token fires the guard, and the
# next token the script offers is exactly the close the guard armed (the queue
# is the bare terminator once the transition sentence is empty), so generation
# continues into the next reasoning turn instead of ending on a refused token.
_SEG = "28 + 5 = " * 3 + "2"
REOPENING_LOOP = ((_SEG + "<|eom|><|start|>assistant to=self<|message|>") * 2) + _SEG
BARE_CLOSE = {"reasoning_budget_message": "", "reasoning_max_tokens": 100000}


def test_a_reopening_loop_is_capped_and_then_ends_the_turn(muse):
    code, body = _post(muse, runner_test_reply=REOPENING_LOOP,
                       loop_guard_max_closes=1, **BARE_CLOSE, **GUARD)
    assert code == 200, body
    g = _guard(body)
    assert g["max_closes"] == 1
    # the first hit closed the turn, a later one had no close left and stopped
    assert g["interventions"] >= 2 and g["ended_turn"] is True


def test_the_cap_defaults_to_three_and_is_reported(muse):
    code, body = _post(muse, **GUARD)
    assert code == 200, body
    assert _guard(body)["max_closes"] == 3


def test_a_single_loop_is_closed_not_ended_under_the_cap(muse):
    """The common case must stay a close: one runaway turn, one close, the
    turn carries on to its answer."""
    code, body = _post(muse, loop_guard_max_closes=3, **GUARD)
    assert code == 200, body
    g = _guard(body)
    assert g["interventions"] == 1 and g["ended_turn"] is False


@pytest.mark.parametrize("bad", [0, 17, 1.5])
def test_an_out_of_range_cap_is_refused(muse, bad):
    code, body = _post(muse, loop_guard=True, loop_guard_max_closes=bad)
    assert code == 400, (bad, body)
    assert body["error"]["param"] == "loop_guard_max_closes", body
    assert body["error"]["code"] == "invalid_value", body


def test_a_turn_ended_by_the_guard_does_not_claim_the_model_stopped(muse):
    """finish_reason "stop" says the model chose to end the turn. When the
    guard ends it, that is a lie, and it was the reply's value before this
    (lab, 2026-09-26). The OpenAI vocabulary is a closed set, so "loop" is
    widened to "length", the standard value for a turn cut short, and the
    reason itself rides in runner_telemetry.finish_detail exactly as
    reasoning_limit does."""
    code, body = _post(muse, prompt=OPEN_ANSWER, loop_guard_everywhere=True, **GUARD)
    assert code == 200, body
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["runner_telemetry"]["finish_detail"] == "loop"
    assert _guard(body)["ended_turn"] is True


def test_a_turn_the_guard_only_closed_reports_nothing_unusual(muse):
    """Closing a reasoning turn is not ending the request: the turn carries
    on, so the finish reason belongs to whatever really ended it."""
    code, body = _post(muse, **GUARD)
    assert code == 200, body
    assert _guard(body)["ended_turn"] is False
    assert body["runner_telemetry"].get("finish_detail") != "loop"


def test_the_speculative_walk_honours_the_guard_s_stop(muse_draft):
    """The walk detected the repetition (82 interventions reported) and
    never acted on the stop: under --draft-lookup a scripted repetition ran
    to max_tokens with ended_turn true (external review, 2026-09-27). It
    ends where the plain step ends."""
    code, body = _post(muse_draft, prompt=OPEN_ANSWER, loop_guard_everywhere=True, **GUARD)
    assert code == 200, body
    g = _guard(body)
    assert g["ended_turn"] is True
    assert len(body["choices"][0]["text"]) < 40, body["choices"][0]["text"]
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["runner_telemetry"]["finish_detail"] == "loop"


def _responses(server, stream):
    payload = {"model": server.model_id, "max_output_tokens": 200, "temperature": 0,
               "input": [{"role": "user", "content": "count"}],
               "runner_test_reply": LOOP, "loop_guard_everywhere": True, **GUARD,
               "stream": stream}
    req = urllib.request.Request(server.base_url + "/v1/responses",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode()
    if not stream:
        return json.loads(raw)
    last = None
    for line in raw.splitlines():
        if line.startswith("data: "):
            ev = json.loads(line[6:])
            if ev.get("type") in ("response.completed", "response.incomplete"):
                last = ev["response"]
    assert last is not None, raw[-500:]
    return last


def test_a_buffered_response_cut_by_the_guard_is_incomplete(muse_draft):
    """The buffered Responses body counted only "length" as cut short; the
    same guard-ended request came back status "completed" buffered and
    "incomplete" streamed, on identical text (external review, 2026-09-27).
    Both surfaces say the same thing."""
    buffered = _responses(muse_draft, stream=False)
    assert buffered["status"] == "incomplete", buffered
    assert buffered["incomplete_details"]["reason"] == "max_output_tokens"
    streamed = _responses(muse_draft, stream=True)
    assert streamed["status"] == "incomplete", streamed


def _post_chat(server, **body):
    req = urllib.request.Request(server.base_url + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.mark.parametrize("assistant_turn", [
    {"role": "assistant"},
    {"role": "assistant", "content": None},
    {"role": "assistant", "content": []},
], ids=["absent", "null", "empty-array"])
def test_loop_stopped_empty_assistant_turn_replays_without_reasoning(muse, assistant_turn):
    """R10.35: drive a chat turn to a loop-guard stop inside reasoning with no
    visible content and no tool calls, then replay that conversation as a client
    without reasoning that omits empty content (absent, null, or []) and get a
    reply."""
    code, body = _post_chat(
        muse,
        messages=[{"role": "user", "content": "solve it"}],
        max_tokens=200,
        temperature=0,
        runner_test_reply=" to=self<|message|>" + REOPENING_LOOP,
        loop_guard_max_closes=1,
        **BARE_CLOSE,
        **GUARD,
    )
    assert code == 200, body
    choice = body["choices"][0]
    assert choice["finish_reason"] == "length", body
    assert body["runner_telemetry"]["finish_detail"] == "loop", body
    assert _guard(body)["ended_turn"] is True, body
    assert choice["message"]["content"] == "", body
    assert "tool_calls" not in choice["message"], body

    # Replay without reasoning_content, spelling the empty assistant turn with
    # absent / null / [] content, followed by a new user turn.
    code2, body2 = _post_chat(
        muse,
        messages=[
            {"role": "user", "content": "solve it"},
            assistant_turn,
            {"role": "user", "content": "try again briefly"},
        ],
        max_tokens=16,
        temperature=0,
        runner_test_reply="done<|eot|>",
    )
    assert code2 == 200, (assistant_turn, body2)
    assert body2["choices"][0]["message"]["content"] == "done", body2


def test_empty_assistant_content_matches_empty_string_across_all_pinned_templates():
    """R10.35: absent, null, and [] assistant content (with no other payload)
    render byte-identically to content: \"\" on every conformance-pinned
    template family plus qwen4, while payload-bearing assistant turns keep
    their existing null/[] rendering (no-change guard)."""
    import importlib.util

    exe = ROOT / ("template-conformance-render.exe" if sys.platform == "win32"
                  else "template-conformance-render")
    if not exe.exists():
        pytest.skip("template-conformance-render not built")
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("tc_r1035", ROOT / "scripts/template-conformance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    templates = []
    for key in ["inkling2"] + [k for k in mod.FAMILIES if k != "inkling2"]:
        r = mod.FAMILIES[key].runner
        if r not in templates:
            templates.append(r)
    if "qwen4" not in templates:
        templates.append("qwen4")

    forms = [
        ("str", {"role": "assistant", "content": ""}),
        ("absent", {"role": "assistant"}),
        ("null", {"role": "assistant", "content": None}),
        ("arr", {"role": "assistant", "content": []}),
    ]
    cases = []
    for t in templates:
        for fname, msg in forms:
            cases.append({
                "id": f"{t}:{fname}",
                "template": t,
                "add_generation_prompt": True,
                "request": {"messages": [
                    {"role": "user", "content": "hi"},
                    msg,
                    {"role": "user", "content": "continue"},
                ]},
            })
    # No-change guard: reasoning_content + null/[] must keep existing rendering on muse & chatml-think
    for t in ("muse", "chatml-think"):
        for fname, extra in [("str", {"content": ""}), ("null", {"content": None}), ("arr", {"content": []})]:
            cases.append({
                "id": f"guard:{t}:{fname}",
                "template": t,
                "add_generation_prompt": True,
                "request": {"messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "reasoning_content": "thought", **extra},
                    {"role": "user", "content": "continue"},
                ]},
            })

    p = subprocess.run([str(exe)], input=json.dumps({"cases": cases}),
                       text=True, capture_output=True, check=True)
    by_id = {r["id"]: r for r in json.loads(p.stdout)["results"]}
    for t in templates:
        base = by_id[f"{t}:str"]
        assert base["error"] is None, (t, base)
        for fname in ("absent", "null", "arr"):
            got = by_id[f"{t}:{fname}"]
            assert got["error"] is None, (t, fname, got)
            assert got["prompt"] == base["prompt"], (t, fname, got["prompt"], base["prompt"])
    for t in ("muse", "chatml-think"):
        s_res = by_id[f"guard:{t}:str"]
        n_res = by_id[f"guard:{t}:null"]
        a_res = by_id[f"guard:{t}:arr"]
        assert s_res["error"] is None and n_res["error"] is None and a_res["error"] is None
        assert n_res["prompt"] == a_res["prompt"]
        assert n_res["prompt"] != s_res["prompt"], (t, "reasoning+null must not turn into reasoning+empty-string")



