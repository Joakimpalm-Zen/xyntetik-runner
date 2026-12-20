"""The last query, as the Qwen 3.x templates find it (ns.last_query_index).

Qwen/Qwen3.8-Flash-Next chat_template.jinja (and Qwen 3.8-27B's) scans back for the last user turn that is not a
tool result the client sent wrapped as <tool_response>...</tool_response> (the content trimmed), and with
preserve_thinking false keeps the thought of every assistant turn after that query. Qwen 3.5, 3.6 and MiniCPM-V
4.7 apply the same test (trimmed) to every turn's block; Qwen3 and Mellum test the content untrimmed, and Qwen3
writes a block after the last query on the last turn or where the thought is not empty, so the call of an ordinary
tool loop keeps its thought. Runner used the last user turn of any kind, and Qwen3 only the last turn. Observable
through the public API: the thought's tokens in usage.prompt_tokens on the fixture model, against the same
conversation without the thought.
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

CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'}}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather.",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
WRAPPED = '<tool_response>\n{"temp_c": -3}\n</tool_response>'


def history(last, thought=True):
    call = {"role": "assistant", "content": "Checking.", "tool_calls": [CALL]}
    if thought:
        call["reasoning_content"] = "look it up in the weather service"
    return [{"role": "user", "content": "Weather in Oslo?"}, call, {"role": "user", "content": last}]


@pytest.fixture(scope="module")
def exe():
    e = find_runner(ROOT)
    if not pathlib.Path(e).exists():
        pytest.skip("runner not built")
    return e


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    m = tmp_path_factory.mktemp("lastq") / "test.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m)],
                   check=True, stdout=subprocess.DEVNULL)
    return m


def prompt_tokens(srv, messages, **extra):
    body = {"messages": messages, "tools": TOOLS, "max_tokens": 1, "temperature": 0, **extra}
    req = urllib.request.Request(srv.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())["usage"]["prompt_tokens"]
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def serve(exe, model, family):
    return RunnerServer(exe, model, ctx=2048, parallel=1,
                        extra_args=["--gpu", "off", "-t", "2", "--chat-template", family])


@pytest.mark.parametrize("last", [WRAPPED, " \n" + WRAPPED + "\u3000\n"], ids=["wrapped", "wrapped-padded"])
def test_qwen38_keeps_the_thought_before_a_wrapped_tool_result(exe, model, last):
    off = {"chat_template_kwargs": {"preserve_thinking": False}}
    with serve(exe, model, "qwen38") as srv:
        status, kept = prompt_tokens(srv, history(last), **off)
        assert status == 200, kept
        status, bare = prompt_tokens(srv, history(last, thought=False), **off)
        assert status == 200 and kept > bare, (kept, bare)


def test_qwen38_text_after_the_wrapper_is_a_query(exe, model):
    """The control: a wrapped result followed by text is a query, so the thought before it is dropped."""
    off = {"chat_template_kwargs": {"preserve_thinking": False}}
    with serve(exe, model, "qwen38") as srv:
        a = prompt_tokens(srv, history(WRAPPED + " thanks"), **off)
        b = prompt_tokens(srv, history(WRAPPED + " thanks", thought=False), **off)
        assert a[0] == 200 and a == b, (a, b)


@pytest.mark.parametrize("family", ["qwen35", "qwen36", "minicpmv", "mellum", "chatml-think"])
def test_siblings_keep_the_thought_before_a_wrapped_tool_result(exe, model, family):
    with serve(exe, model, family) as srv:
        status, kept = prompt_tokens(srv, history(WRAPPED))
        assert status == 200, kept
        status, bare = prompt_tokens(srv, history(WRAPPED, thought=False))
        assert status == 200 and kept > bare, (family, kept, bare)
        # the control: text after the wrapper is a query, and the thought before it goes
        a = prompt_tokens(srv, history(WRAPPED + " thanks"))
        b = prompt_tokens(srv, history(WRAPPED + " thanks", thought=False))
        assert a[0] == 200 and a == b, (family, a, b)


def test_qwen3_keeps_the_thought_of_a_call_in_a_tool_loop(exe, model):
    """Qwen3: a call after the last query keeps a non-empty thought though it is not the last turn; an empty one
    writes no block there (the control)."""
    def loop(reasoning):
        call = {"role": "assistant", "content": "", "tool_calls": [CALL]}
        if reasoning is not None:
            call["reasoning_content"] = reasoning
        return [{"role": "user", "content": "Weather in Oslo?"}, call,
                {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'}]
    with serve(exe, model, "chatml-think") as srv:
        status, kept = prompt_tokens(srv, loop("look it up in the weather service"))
        assert status == 200, kept
        status, bare = prompt_tokens(srv, loop(None))
        assert status == 200 and kept > bare, (kept, bare)
        assert prompt_tokens(srv, loop("")) == (200, bare)


def test_qwen3_text_parts_count_as_a_query_when_the_api_joins_them(exe, model):
    # The OpenAI surface accepts text parts, even though the publisher's
    # Qwen3 template takes a string. The API's rendered turn is the query.
    with serve(exe, model, "chatml-think") as srv:
        for text, keep in [("Another question?", False), (WRAPPED, True)]:
            parts = [{"type": "text", "text": text}]
            kept = prompt_tokens(srv, history(parts))
            bare = prompt_tokens(srv, history(parts, thought=False))
            assert kept == prompt_tokens(srv, history(text))
            assert kept[0] == bare[0] == 200
            if keep:
                assert kept[1] > bare[1]
            else:
                assert kept == bare


@pytest.mark.parametrize("family,trim", [
    ("qwen35", True), ("qwen36", True), ("minicpmv", True),
    ("mellum", False), ("chatml-think", False),
])
def test_query_whitespace_matches_each_template(exe, model, family, trim):
    padded = "\u3000\n" + WRAPPED + "\t"
    with serve(exe, model, family) as srv:
        kept = prompt_tokens(srv, history(padded))
        bare = prompt_tokens(srv, history(padded, thought=False))
        assert kept[0] == bare[0] == 200
        if trim:
            assert kept[1] > bare[1]
        else:
            assert kept == bare


def test_minicpmv_reads_a_wrapper_split_across_parts_as_a_query(exe, model):
    """MiniCPM-V 4.7 joins text parts with '\\n' before its test, so a <tool_response> wrapper split across parts
    is not whole: the turn is a query, and the thought of the call before it goes. Qwen 3.6 joins them with
    nothing between, and keeps it (the control)."""
    def conv(thought):
        h = history(WRAPPED, thought)
        h[-1]["content"] = [{"type": "text", "text": "<tool_"},
                            {"type": "text", "text": 'response>\n{"temp_c": -3}\n</tool_response>'}]
        return h
    with serve(exe, model, "minicpmv") as srv:
        a, b = prompt_tokens(srv, conv(True)), prompt_tokens(srv, conv(False))
        assert a[0] == 200 and a == b, (a, b)
    with serve(exe, model, "qwen36") as srv:
        a, b = prompt_tokens(srv, conv(True)), prompt_tokens(srv, conv(False))
        assert a[0] == 200 and b[0] == 200 and a[1] > b[1], (a, b)
