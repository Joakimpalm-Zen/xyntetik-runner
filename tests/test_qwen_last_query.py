"""The last query, as the Qwen 3.x templates find it (ns.last_query_index).

Qwen/Qwen3.8-Flash-Next chat_template.jinja (and Qwen 3.8-27B's) scans back for the last user turn that is not a
tool result the client sent wrapped as <tool_response>...</tool_response> (the content trimmed), and with
preserve_thinking false keeps the thought of every assistant turn after that query. Runner used the last user turn
of any kind, so a wrapped result dropped the thought of the call before it. Observable through the public API: the
thought's tokens in usage.prompt_tokens on the fixture model, against the same conversation without the thought.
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
