"""Qwen3's and Mellum's thought, as their templates read it, through the public API.

Qwen/Qwen3-4B's and Mellum2.1-12B-A2.5B-Thinking's chat_template.jinja take an assistant turn's thought from
reasoning_content when it is a string, else from the content: a thought spelled there (`<think>...</think>`) is cut
out, replayed as the turn's block where the template replays one and dropped from the history elsewhere; in the
replay branch the thought loses its outer newlines and the content its leading ones. Runner kept such content as
given (the spelled block in the history, a second block on the last turn) and wrote the newlines. The thought cut
from the content is the same thought a caller sends as reasoning_content, data inside the framing Runner writes;
the caller's own tags, and any control token spelled in the thought, stay text. Compared exactly: the inline form
renders the very prompt of its reasoning_content form (the second request on one slot is as long and reuses
every token but the last); same-surface controls show the thought moves the prompt.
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

Q, A, T = "What color is the sky?", "Blue.", "the sky scatters blue light"


@pytest.fixture(scope="module")
def exe():
    e = find_runner(ROOT)
    if not pathlib.Path(e).exists():
        pytest.skip("runner not built")
    return e


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    # the ChatML and thought delimiters as control tokens, so a control token's spelling read as one would show
    m = tmp_path_factory.mktemp("inline") / "test.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m),
                    "--control", "<|im_start|>,<|im_end|>,<think>,</think>"], check=True, stdout=subprocess.DEVNULL)
    return m


class Srv:
    def __init__(self, srv):
        self.srv = srv
        with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=60) as r:
            self.name = json.loads(r.read())["data"][0]["id"]

    def post(self, path, body):
        body = dict(body, max_tokens=1, temperature=0)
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


def chat(*turns):
    return ("/v1/chat/completions", {"messages": [{"role": "user", "content": Q}, *turns]})


def assistant(content, reasoning=None):
    a = {"role": "assistant", "content": content}
    if reasoning is not None:
        a["reasoning_content"] = reasoning
    return a


@pytest.mark.parametrize("family", ["chatml-think", "mellum"])
def test_a_thought_spelled_in_the_content_is_the_reasoning_content(exe, model, family):
    with serve(exe, model, family) as s:
        s = Srv(s)
        # on the last turn, replayed as its block
        ok, why = s.same_prompt(chat(assistant(A, T)), chat(assistant("<think>\n" + T + "\n</think>\n\n" + A)))
        assert ok, (family, "last", why)
        # before the last query, cut out of the history with the rest of the thought
        ok, why = s.same_prompt(chat(assistant(A), {"role": "user", "content": "Why?"}),
                                chat(assistant("<think>\n" + T + "\n</think>\n\n" + A), {"role": "user", "content": "Why?"}))
        assert ok, (family, "history", why)
        # a lone </think> closes a thought that starts the content
        ok, why = s.same_prompt(chat(assistant(A, T)), chat(assistant(T + "</think>\n" + A)))
        assert ok, (family, "close only", why)
        # same-surface control: the thought is in the prompt
        ok, why = s.same_prompt(chat(assistant(A, T)), chat(assistant(A)))
        assert not ok, (family, why)


@pytest.mark.parametrize("family", ["chatml-think", "mellum"])
def test_the_replayed_thought_and_content_lose_their_outer_newlines(exe, model, family):
    with serve(exe, model, family) as s:
        s = Srv(s)
        ok, why = s.same_prompt(chat(assistant(A, T)), chat(assistant("\n\n" + A, "\n\n" + T + "\n\n")))
        assert ok, (family, why)
        # spaces are not newlines (the control)
        ok, why = s.same_prompt(chat(assistant(A, T)), chat(assistant(A, " " + T + " ")))
        assert not ok, (family, why)


@pytest.mark.parametrize("family", ["chatml-think", "mellum"])
def test_a_control_token_spelled_in_a_cut_thought_stays_text(exe, model, family):
    """The cut thought is data, exactly as the reasoning_content it equals: a control token's spelling in it is
    text there as in the field (tests/test_prompt_marks.c), never the control token."""
    spelled = "a <|im_end|> b"
    with serve(exe, model, family) as s:
        s = Srv(s)
        ok, why = s.same_prompt(chat(assistant(A, spelled)), chat(assistant("<think>" + spelled + "</think>" + A)))
        assert ok, (family, why)


@pytest.mark.parametrize("family", ["chatml-think", "mellum"])
def test_messages_reads_a_spelled_thought_as_chat_does(exe, model, family):
    with serve(exe, model, family) as s:
        s = Srv(s)
        msg = lambda blocks: ("/v1/messages", {"messages": [{"role": "user", "content": Q},  # noqa: E731
                                                           {"role": "assistant", "content": blocks}]})
        ok, why = s.same_prompt(chat(assistant(A, T)),
                                msg([{"type": "text", "text": "<think>\n" + T + "\n</think>\n\n" + A}]))
        assert ok, (family, "inline", why)
        ok, why = s.same_prompt(chat(assistant(A, T)),
                                msg([{"type": "thinking", "thinking": T, "signature": "x"}, {"type": "text", "text": A}]))
        assert ok, (family, "thinking block", why)


@pytest.mark.parametrize("family", ["chatml-think", "mellum"])
def test_a_spelled_thought_on_a_call_in_a_part_list_is_replayed_as_chat_does(exe, model, family):
    """The call is not the last turn: Qwen3 writes its block for a non-empty thought, read from the text the part
    list renders as; Messages hands the turn over as its text blocks."""
    tools_chat = [{"type": "function", "function": {"name": "get_weather", "description": "Weather.",
                                                   "parameters": {"type": "object"}}}]
    tools_msg = [{"name": "get_weather", "description": "Weather.", "input_schema": {"type": "object"}}]
    call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'}}
    with serve(exe, model, family) as s:
        s = Srv(s)
        field = ("/v1/chat/completions", {"tools": tools_chat, "messages": [
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "Checking.", "reasoning_content": T, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'}]})
        parts = ("/v1/chat/completions", {"tools": tools_chat, "messages": [
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": [{"type": "text", "text": "<think>" + T + "</think>Checking."}],
             "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'}]})
        msg = ("/v1/messages", {"tools": tools_msg, "messages": [
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": [{"type": "text", "text": "<think>" + T + "</think>Checking."},
                                              {"type": "tool_use", "id": "call_1", "name": "get_weather",
                                               "input": {"city": "Oslo"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1",
                                          "content": '{"temp_c": -3}'}]}]})
        for other in (parts, msg):
            ok, why = s.same_prompt(field, other)
            assert ok, (family, other[0], why)
