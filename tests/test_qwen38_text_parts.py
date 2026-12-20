"""Qwen 3.8's content as its template reads it: text parts joined with nothing between, every message trimmed.

Qwen/Qwen3.8-Flash-Next chat_template.jinja (and Qwen 3.8-27B's) renders a content part list with
render_content, which writes each text part's text with nothing between, and writes every message's content and
its reasoning_content `|trim` (python's str.strip()). Runner joined the parts with '\\n' and trimmed nothing, so
a client's parts gained a newline, padded text kept its padding, and a <tool_response> wrapper split across parts
did not read as a wrapper. Observable through the public API on the fixture model: usage.prompt_tokens (chat) and
usage.input_tokens (Anthropic Messages, which trims as the chat surface does) against the equivalent string.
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


def parts(*texts):
    return [{"type": "text", "text": t} for t in texts]


@pytest.fixture(scope="module")
def exe():
    e = find_runner(ROOT)
    if not pathlib.Path(e).exists():
        pytest.skip("runner not built")
    return e


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    m = tmp_path_factory.mktemp("q38parts") / "test.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m)],
                   check=True, stdout=subprocess.DEVNULL)
    return m


def post(srv, path, body):
    req = urllib.request.Request(srv.base_url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def chat_tokens(srv, messages, **extra):
    status, doc = post(srv, "/v1/chat/completions", {"messages": messages, "max_tokens": 1, "temperature": 0, **extra})
    return (status, doc["usage"]["prompt_tokens"]) if status == 200 else (status, doc)


def messages_tokens(srv, system, user):
    with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=60) as r:
        name = json.loads(r.read())["data"][0]["id"]
    status, doc = post(srv, "/v1/messages", {"model": name, "max_tokens": 1, "system": system,
                                            "messages": [{"role": "user", "content": user}]})
    return (status, doc["usage"]["input_tokens"]) if status == 200 else (status, doc)


def serve(exe, model, family):
    return RunnerServer(exe, model, ctx=2048, parallel=1,
                        extra_args=["--gpu", "off", "-t", "2", "--chat-template", family])


def test_text_parts_join_with_nothing_between(exe, model):
    with serve(exe, model, "qwen38") as srv:
        joined = chat_tokens(srv, [{"role": "user", "content": "What color is the sky?Answer briefly."}])
        assert joined[0] == 200, joined
        for role_msgs in (
                [{"role": "user", "content": parts("What color is the sky?", "Answer briefly.")}],
                [{"role": "system", "content": parts("Be ", "brief.")}, {"role": "user", "content": "Hi"}]):
            assert chat_tokens(srv, role_msgs)[0] == 200
        assert chat_tokens(srv, [{"role": "user", "content": parts("What color is the sky?", "Answer briefly.")}]) == joined
        # the control: the newline the parts no longer gain is visible to the count
        newline = chat_tokens(srv, [{"role": "user", "content": "What color is the sky?\nAnswer briefly."}])
        assert newline[0] == 200 and newline != joined, (newline, joined)


def test_every_message_is_trimmed(exe, model):
    plain = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What color is the sky?"},
             {"role": "assistant", "content": "Blue."}, {"role": "user", "content": "Why?"}]
    padded = [{"role": "system", "content": " \u3000Be brief.\n "}, {"role": "user", "content": "\n What color is the sky?\u00a0 "},
              {"role": "assistant", "content": "\t Blue.  \n"}, {"role": "user", "content": " Why?\u3000\n"}]
    with serve(exe, model, "qwen38") as srv:
        a = chat_tokens(srv, plain)
        assert a[0] == 200 and chat_tokens(srv, padded) == a, a
        m = messages_tokens(srv, "Be brief.", "What color is the sky?")
        assert m[0] == 200 and messages_tokens(srv, " \u3000Be brief.\n ", "\n What color is the sky?\u00a0 ") == m, m
    # the control: a family whose template does not trim sees the padding
    with serve(exe, model, "chatml-think") as srv:
        a, b = chat_tokens(srv, plain), chat_tokens(srv, padded)
        assert a[0] == 200 and b[0] == 200 and a != b, (a, b)


def test_a_wrapper_split_across_parts_is_a_tool_result(exe, model):
    """Joined with nothing between and trimmed, the parts are a <tool_response> block, so with preserve_thinking
    false the thought of the call before it is kept."""
    def conv(thought):
        call = {"role": "assistant", "content": "Checking.", "tool_calls": [CALL]}
        if thought:
            call["reasoning_content"] = "look it up in the weather service"
        return [{"role": "user", "content": "Weather in Oslo?"}, call,
                {"role": "user", "content": parts(" \n<tool_", 'response>\n{"temp_c": -3}\n</tool', "_response>\u3000")}]
    off = {"tools": TOOLS, "chat_template_kwargs": {"preserve_thinking": False}}
    with serve(exe, model, "qwen38") as srv:
        kept, bare = chat_tokens(srv, conv(True), **off), chat_tokens(srv, conv(False), **off)
        assert kept[0] == 200 and bare[0] == 200 and kept[1] > bare[1], (kept, bare)


@pytest.mark.parametrize("family,sep", [("qwen35", ""), ("qwen35-nothink", ""), ("qwen36", ""), ("mellum", ""),
                                        ("minicpmv", "\n")])
def test_siblings_join_text_parts_as_their_templates_do(exe, model, family, sep):
    """Qwen 3.5's and 3.6's render_content and Mellum's normalize_content join a message's text parts with nothing
    between, as Qwen 3.8's does; MiniCPM-V 4.7's joins them with '\\n' (the control: the separator the count sees)."""
    msgs = lambda content: [{"role": "user", "content": content}]  # noqa: E731
    with serve(exe, model, family) as srv:
        arr = chat_tokens(srv, msgs(parts("What color is the sky?", "Answer briefly.")))
        same = chat_tokens(srv, msgs("What color is the sky?" + sep + "Answer briefly."))
        other = chat_tokens(srv, msgs("What color is the sky?" + ("\n" if not sep else "") + "Answer briefly."))
        assert arr[0] == 200 and arr == same and arr != other, (family, arr, same, other)
