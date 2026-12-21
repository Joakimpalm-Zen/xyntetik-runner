"""Messages replays an assistant turn's thought as the chat surface does for the same family.

The chat surface replays reasoning_content per family, as each template does: after the last query (Qwen 3.5,
3.6, MiniCPM-V 4.7, Mellum; Qwen3 on the last turn or where the thought is not empty), every turn unless
preserve_thinking is false (Qwen 3.8), the last assistant turn or those after the last user (LFM2). Messages
dropped every thinking block for these families, so an agent loop on Messages lost the call's thought, and a call
with no thought missed the empty block Qwen 3.5 and 3.6 write. Compared exactly through the public API: the
Messages request right after the equivalent chat request on one slot is as long and reuses every token but the
last; same-surface controls show the thought moves the Messages prompt.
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

FAMILIES = ["qwen38", "qwen36", "qwen35", "minicpmv", "mellum", "chatml-think", "lfm2-24b"]
R = "look it up in the weather service"
TOOLS_CHAT = [{"type": "function", "function": {"name": "get_weather", "description": "Weather.",
                                               "parameters": {"type": "object"}}}]
TOOLS_MSG = [{"name": "get_weather", "description": "Weather.", "input_schema": {"type": "object"}}]
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'}}
USE = {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Oslo"}}
RESULT = {"type": "tool_result", "tool_use_id": "call_1", "content": '{"temp_c": -3}'}


@pytest.fixture(scope="module")
def exe():
    e = find_runner(ROOT)
    if not pathlib.Path(e).exists():
        pytest.skip("runner not built")
    return e


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    m = tmp_path_factory.mktemp("surfthought") / "test.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m)], check=True, stdout=subprocess.DEVNULL)
    return m


class Srv:
    def __init__(self, srv):
        self.srv = srv
        with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=60) as r:
            self.name = json.loads(r.read())["data"][0]["id"]

    def post(self, path, body):
        body = dict(body, temperature=0)
        body["max_tokens" if path != "/v1/responses" else "max_output_tokens"] = 1
        if path != "/v1/chat/completions":
            body["model"] = self.name
        req = urllib.request.Request(self.srv.base_url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                doc = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise AssertionError((path, e.code, e.read()[:300]))
        u, t = doc["usage"], doc["runner_telemetry"]
        return u.get("prompt_tokens", u.get("input_tokens")), t["prompt_cached_tokens"]

    def same_prompt(self, first, second):
        n, _ = self.post(*first)
        m, cached = self.post(*second)
        return m == n and cached == n - 1, (n, m, cached)


def serve(exe, model, family):
    return RunnerServer(exe, model, ctx=2048, parallel=1,
                        extra_args=["--gpu", "off", "-t", "2", "--chat-template", family])


def chat_loop(thought, **extra):
    a = {"role": "assistant", "content": "", "tool_calls": [CALL]}
    if thought is not None:
        a["reasoning_content"] = thought
    return ("/v1/chat/completions", {"tools": TOOLS_CHAT, "messages": [
        {"role": "user", "content": "Weather in Oslo?"}, a,
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'}], **extra})


def msg_loop(thought, **extra):
    blocks = ([{"type": "thinking", "thinking": thought, "signature": "x"}] if thought is not None else []) + [USE]
    return ("/v1/messages", {"tools": TOOLS_MSG, "messages": [
        {"role": "user", "content": "Weather in Oslo?"}, {"role": "assistant", "content": blocks},
        {"role": "user", "content": [RESULT]}], **extra})


def chat_history(thought):
    a = {"role": "assistant", "content": "Blue."}
    if thought is not None:
        a["reasoning_content"] = thought
    return ("/v1/chat/completions", {"messages": [{"role": "user", "content": "What color is the sky?"}, a,
                                                  {"role": "user", "content": "Why?"}]})


def msg_history(thought):
    blocks = ([{"type": "thinking", "thinking": thought, "signature": "x"}] if thought is not None else []) + \
             [{"type": "text", "text": "Blue."}]
    return ("/v1/messages", {"messages": [{"role": "user", "content": "What color is the sky?"},
                                          {"role": "assistant", "content": blocks},
                                          {"role": "user", "content": "Why?"}]})


@pytest.mark.parametrize("family", FAMILIES)
def test_a_call_in_a_tool_loop_replays_its_thought_as_chat_does(exe, model, family):
    with serve(exe, model, family) as s:
        s = Srv(s)
        for thought in (R, None, ""):          # a thought, none (absent), an empty one
            ok, why = s.same_prompt(chat_loop(thought), msg_loop(thought))
            assert ok, (family, repr(thought), why)
        # same-surface control: the thought is in the Messages prompt
        ok, why = s.same_prompt(msg_loop(R), msg_loop(None))
        assert not ok, (family, why)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_thought_in_history_is_replayed_as_chat_does(exe, model, family):
    with serve(exe, model, family) as s:
        s = Srv(s)
        for thought in (R, None, ""):
            ok, why = s.same_prompt(chat_history(thought), msg_history(thought))
            assert ok, (family, repr(thought), why)


@pytest.mark.parametrize("family", ["qwen38", "qwen36"])
def test_explicit_preserve_thinking_false_is_read_as_chat_reads_it(exe, model, family):
    """The top-level switch, as the chat surface takes it (chat_template_kwargs.preserve_thinking stays a chat
    surface switch); false keeps only the thoughts after the last query."""
    with serve(exe, model, family) as s:
        s = Srv(s)
        chat = ("/v1/chat/completions", dict(chat_history(R)[1], preserve_thinking=False))
        msg = ("/v1/messages", dict(msg_history(R)[1], preserve_thinking=False))
        ok, why = s.same_prompt(chat, msg)
        assert ok, (family, why)


@pytest.mark.parametrize("family", ["qwen36", "qwen38", "mellum", "lfm2-24b"])
def test_split_thought_and_user_text_after_the_result(exe, model, family):
    with serve(exe, model, family) as server:
        s = Srv(server)
        for text in ("<tool_response>continued</tool_response>", "Next question?"):
            chat = chat_loop('A "quote" and a newline\nB', preserve_thinking=False)
            chat[1]["messages"].append({"role": "user", "content": text})
            msg = msg_loop('A "quote" and a newline\n', preserve_thinking=False)
            blocks = msg[1]["messages"][1]["content"]
            blocks.insert(1, {"type": "redacted_thinking", "data": "opaque"})
            blocks.insert(2, {"type": "thinking", "thinking": "B", "signature": "y"})
            msg[1]["messages"][-1]["content"].append({"type": "text", "text": text})
            ok, why = s.same_prompt(chat, msg)
            assert ok, (family, text, why)
            # Opaque redactions never enter the prompt.
            blocks.pop(1)
            ok, why = s.same_prompt(chat, msg)
            assert ok, (family, text, why)


def test_invalid_replay_inputs_are_refused(exe, model):
    with serve(exe, model, "qwen38") as server:
        s = Srv(server)
        missing_signature = msg_loop(R)
        del missing_signature[1]["messages"][1]["content"][0]["signature"]
        for req in (missing_signature, msg_loop(R, preserve_thinking="no")):
            with pytest.raises(AssertionError, match="400"):
                s.post(*req)


# ---- Responses: a reasoning item replayed before the assistant item it belongs to

TOOLS_RESP = [{"type": "function", "name": "get_weather", "description": "Weather.", "parameters": {"type": "object"}}]


def resp_reasoning(thought):
    return [] if thought is None else [{"type": "reasoning", "summary": [{"type": "summary_text", "text": thought}]}]


def resp_loop(thought, **extra):
    return ("/v1/responses", {"tools": TOOLS_RESP, "input": [
        {"type": "message", "role": "user", "content": "Weather in Oslo?"}] + resp_reasoning(thought) + [
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Oslo"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": '{"temp_c": -3}'}], **extra})


def resp_history(thought, **extra):
    return ("/v1/responses", {"input": [{"type": "message", "role": "user", "content": "What color is the sky?"}] +
            resp_reasoning(thought) + [{"type": "message", "role": "assistant", "content": "Blue."},
                                       {"type": "message", "role": "user", "content": "Why?"}], **extra})


@pytest.mark.parametrize("family", FAMILIES)
def test_responses_replays_a_reasoning_item_as_chat_does(exe, model, family):
    with serve(exe, model, family) as s:
        s = Srv(s)
        for thought in (R, None, ""):
            ok, why = s.same_prompt(chat_loop(thought), resp_loop(thought))
            assert ok, (family, "loop", repr(thought), why)
            ok, why = s.same_prompt(chat_history(thought), resp_history(thought))
            assert ok, (family, "history", repr(thought), why)
        ok, why = s.same_prompt(resp_loop(R), resp_loop(None))
        assert not ok, (family, why)


@pytest.mark.parametrize("family", ["qwen38", "qwen36"])
def test_responses_reads_preserve_thinking_false_as_chat_does(exe, model, family):
    with serve(exe, model, family) as s:
        s = Srv(s)
        chat = ("/v1/chat/completions", dict(chat_history(R)[1], preserve_thinking=False))
        ok, why = s.same_prompt(chat, resp_history(R, preserve_thinking=False))
        assert ok, (family, why)


@pytest.mark.parametrize("family", ["qwen38", "qwen36", "mellum", "minicpmv"])
def test_responses_summary_follows_its_call_and_stops_at_user_turns(exe, model, family):
    with serve(exe, model, family) as server:
        s = Srv(server)
        for suffix in ("<tool_response>continued</tool_response>", "Next question?"):
            chat = chat_loop("first\nsecond", preserve_thinking=False)
            req = resp_loop("first", preserve_thinking=False)
            # A summary before a user turn must never reach the later call.
            req[1]["input"][1]["summary"].append({"type": "summary_text", "text": "second"})
            req[1]["input"][:0] = resp_reasoning("unrelated")
            req[1]["input"].append({"role": "user", "content": [
                {"type": "input_text", "text": suffix[:5]}, {"type": "input_text", "text": suffix[5:]}]})
            chat[1]["messages"].append({"role": "user", "content": [
                {"type": "text", "text": suffix[:5]}, {"type": "text", "text": suffix[5:]}]})
            ok, why = s.same_prompt(chat, req)
            assert ok, (family, suffix, why)


# ---- Qwen4: its renderer reads each turn's own message (the encoder's segments), on every surface

@pytest.mark.parametrize("surface", ["messages", "responses"])
def test_qwen4_replays_thoughts_and_calls_as_chat_does(exe, model, surface):
    """Qwen4's encoder keeps every thought unless preserve_thinking is false (then those before the last user turn
    go) and writes a replayed call as its own segments; the chat surface does as the encoder does (the pinned encoder
    reference). Messages and Responses handed its renderer flat text, so every thought replayed empty and a
    call as data."""
    loop, history = (msg_loop, msg_history) if surface == "messages" else (resp_loop, resp_history)
    with serve(exe, model, "qwen4") as s:
        s = Srv(s)
        for thought in (R, None, ""):
            ok, why = s.same_prompt(chat_loop(thought), loop(thought))
            assert ok, (surface, "loop", repr(thought), why)
            ok, why = s.same_prompt(chat_history(thought), history(thought))
            assert ok, (surface, "history", repr(thought), why)
        chat = ("/v1/chat/completions", dict(chat_history(R)[1], preserve_thinking=False))
        other = history(R)
        ok, why = s.same_prompt(chat, (other[0], dict(other[1], preserve_thinking=False)))
        assert ok, (surface, "preserve false", why)
        ok, why = s.same_prompt(loop(R), loop(None))
        assert not ok, (surface, why)


@pytest.mark.parametrize("surface", ["messages", "responses"])
def test_qwen4_parallel_calls_and_out_of_order_results(exe, model, surface):
    second = dict(CALL, id="call_2", function=dict(CALL["function"], arguments='{"city":"Bergen"}'))
    chat = chat_loop(R)
    chat[1]["messages"][1]["tool_calls"].append(second)
    chat[1]["messages"].append({"role": "tool", "tool_call_id": "call_2", "content": "rain"})
    if surface == "messages":
        req = msg_loop(R)
        req[1]["messages"][1]["content"].append(dict(USE, id="call_2", input={"city": "Bergen"}))
        req[1]["messages"][2]["content"].insert(0, dict(RESULT, tool_use_id="call_2", content="rain"))
    else:
        req = resp_loop(R)
        items = req[1]["input"]
        items.insert(-1, dict(items[-2], call_id="call_2", arguments=second["function"]["arguments"]))
        items.insert(-1, dict(items[-1], call_id="call_2", output="rain"))
    with serve(exe, model, "qwen4") as server:
        ok, why = Srv(server).same_prompt(chat, req)
        assert ok, (surface, why)


@pytest.mark.parametrize("surface", ["messages", "responses"])
def test_qwen4_replayed_parts_keep_encoder_boundaries(exe, model, surface):
    chat = chat_history(R)
    req = msg_history(R) if surface == "messages" else resp_history(R)
    turns = req[1].get("messages") or req[1]["input"]
    for i, words in ((0, ["ex", "ample"]), (-2, ["B", "lue."]), (-1, ["Wh", "y?"])):
        parts = [{"type": "text", "text": t} for t in words]
        chat[1]["messages"][i]["content"] = parts
        m = turns[i]
        if surface == "messages":
            m["content"] = (m["content"][:1] if i == -2 else []) + parts
        else:
            m["content"] = [dict(p, type="output_text" if i == -2 else "input_text") for p in parts]
    with serve(exe, model, "qwen4") as server:
        ok, why = Srv(server).same_prompt(chat, req)
        assert ok, (surface, why)


def test_qwen4_messages_keeps_each_system_part(exe, model):
    parts = [{"type": "text", "text": t} for t in ("Use ", "metric units.")]
    chat = chat_loop(R)
    chat[1]["messages"].insert(0, {"role": "system", "content": parts})
    with serve(exe, model, "qwen4") as server:
        ok, why = Srv(server).same_prompt(chat, msg_loop(R, system=parts))
        assert ok, why
