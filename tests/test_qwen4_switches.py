"""Qwen4's switches and reasoning forms through the public API, as its encoder and template read them.

Qwen/Qwen4-35B-A3B's template and encoding_qwen4.py read enable_thinking, reasoning_effort and preserve_thinking
as template variables, which clients send as chat_template_kwargs as often as at the top level; Runner refused the
kwargs form. Both places are now read, a value set differently in the two is refused (as Muse-Glimmer-1.5's
conflicting levels are), and enable_thinking must be a boolean or null, as both publisher readers require.
reasoning_content (or reasoning, when reasoning_content is absent) may be a string or a list of parts: strings as
themselves, text parts by their text, other parts as JSON (_reasoning_to_text); any other shape is refused.
Observable: usage.prompt_tokens on the fixture model, against the equivalent top-level or string form, and the
status of each refused request.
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

ASK = [{"role": "user", "content": "What color is the sky?"}]
# The lines of Qwen/Qwen4-35B-A3B's tokenizer-compat/chat_template.jinja (e45bb952) that read the three switches,
# under its own first line: the fixture model carries them as its template, so the server sees a template that
# reads each switch, as it does on a published Qwen4 file
TEMPLATE = (
    "{#- Qwen4 Jinja chat template for compatibility only. -#}\n"
    "{%- set enable_thinking = enable_thinking | default(none) -%}\n"
    "{%- set reasoning_effort = reasoning_effort | default(none) -%}\n"
    "{%- set preserve_thinking = preserve_thinking | default(true) -%}\n")


def history(**reasoning):
    turn = {"role": "assistant", "content": "Blue."}
    turn.update(reasoning)
    return [{"role": "user", "content": "What color is the sky?"}, turn, {"role": "user", "content": "Why?"}]


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    d = tmp_path_factory.mktemp("q4sw")
    m, t = d / "test.gguf", d / "qwen4.jinja"
    t.write_text(TEMPLATE, encoding="utf-8")
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m), "--chat-template-file", str(t)],
                   check=True, stdout=subprocess.DEVNULL)
    with RunnerServer(exe, m, ctx=2048, parallel=1,
                      extra_args=["--gpu", "off", "-t", "2", "--chat-template", "qwen4"]) as s:
        yield s


def tokens(srv, messages=ASK, **extra):
    body = {"messages": messages, "max_tokens": 1, "temperature": 0, **extra}
    req = urllib.request.Request(srv.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())["usage"]["prompt_tokens"]
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())["error"]["message"]


@pytest.mark.parametrize("key,value", [("enable_thinking", False), ("reasoning_effort", "off"),
                                       ("reasoning_effort", "low"), ("enable_thinking", True)])
def test_a_switch_in_chat_template_kwargs_is_the_top_level_switch(srv, key, value):
    top = tokens(srv, **{key: value})
    assert top[0] == 200, top
    assert tokens(srv, chat_template_kwargs={key: value}) == top
    # the same value in both places is one setting
    assert tokens(srv, chat_template_kwargs={key: value}, **{key: value}) == top


def test_the_switches_take_effect(srv):
    """The control: the forms above are compared with a switch that changes the prompt."""
    default = tokens(srv)
    assert default[0] == 200
    assert tokens(srv, chat_template_kwargs={"reasoning_effort": "off"})[1] != default[1]
    kept = tokens(srv, history(reasoning_content="the sky scatters blue light"))
    dropped = tokens(srv, history(reasoning_content="the sky scatters blue light"),
                     chat_template_kwargs={"preserve_thinking": False})
    assert kept[0] == dropped[0] == 200 and kept[1] > dropped[1], (kept, dropped)
    assert tokens(srv, history(reasoning_content="the sky scatters blue light"), preserve_thinking=False) == dropped


@pytest.mark.parametrize("kw,top", [
    ({"enable_thinking": False}, {"enable_thinking": True}),
    ({"reasoning_effort": "low"}, {"reasoning_effort": "xhigh"}),
    ({"preserve_thinking": False}, {"preserve_thinking": True}),
])
def test_two_places_that_disagree_are_refused(srv, kw, top):
    status, why = tokens(srv, chat_template_kwargs=kw, **top)
    key = next(iter(kw))
    assert status == 400 and "differ" in why and key in why, (status, why)


@pytest.mark.parametrize("extra,reason", [
    ({"chat_template_kwargs": {"enable_thinking": "yes"}}, "enable_thinking must be"),
    ({"enable_thinking": 1}, "enable_thinking must be"),
    ({"chat_template_kwargs": {"preserve_thinking": "no"}}, "preserve_thinking must be"),
    ({"chat_template_kwargs": {"reasoning_effort": 5}}, "reasoning_effort must be"),
    ({"chat_template_kwargs": {"reasoning_effort": "medium"}}, "reasoning_effort must be"),
    ({"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "off"}}, "conflicts"),
    # thinking off in one place, an effort in the other: the encoder's conflict, across the two places
    ({"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"}, "conflicts"),
])
def test_a_value_the_encoder_refuses_is_refused(srv, extra, reason):
    status, why = tokens(srv, **extra)
    assert status == 400 and reason in why, (status, why)


def test_reasoning_parts_read_as_the_encoder_reads_them(srv):
    as_string = tokens(srv, history(reasoning_content="first, then"))
    assert as_string[0] == 200
    assert tokens(srv, history(reasoning_content=["first, ", "then"])) == as_string
    assert tokens(srv, history(reasoning_content=[{"type": "text", "text": "first, "}, {"text": "then"}])) == as_string
    assert tokens(srv, history(reasoning=[{"type": "text", "text": "first, "}, "then"])) == as_string
    # reasoning_content present is read, even null, and reasoning is not
    assert tokens(srv, history(reasoning_content=["first, then"], reasoning="not read")) == as_string
    assert tokens(srv, history(reasoning_content=None, reasoning="not read")) == tokens(srv, history())
    # the control: the thought is in the count
    assert tokens(srv, history())[1] < as_string[1]


@pytest.mark.parametrize("reasoning", [
    {"reasoning_content": 5}, {"reasoning_content": {"type": "text", "text": "x"}}, {"reasoning_content": [1]},
    {"reasoning_content": [None]}, {"reasoning_content": [{"type": "text", "text": 5}]},
    {"reasoning_content": [{"type": 7, "text": "x"}]}, {"reasoning": 5}, {"reasoning": [["nested"]]},
])
def test_any_other_reasoning_shape_is_refused(srv, reasoning):
    status, why = tokens(srv, history(**reasoning))
    assert status == 400 and "reasoning" in why, (status, why)


def typed_request(srv, api, **kwargs):
    with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=60) as r:
        model = json.loads(r.read())["data"][0]["id"]
    body = ({"messages": ASK, "max_tokens": 1} if api == "messages"
            else {"input": ASK, "max_output_tokens": 1})
    body.update(model=model, temperature=0, **kwargs)
    req = urllib.request.Request(srv.base_url + "/v1/" + api, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())["usage"]["input_tokens"]
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())["error"]["message"]


def test_typed_surfaces_only_accept_switches_they_render(srv):
    default = typed_request(srv, "responses")
    off = typed_request(srv, "responses", chat_template_kwargs={"enable_thinking": False})
    assert default[0] == off[0] == 200 and default != off
    assert off == typed_request(srv, "responses", chat_template_kwargs={"reasoning_effort": "off"})
    assert off == typed_request(srv, "responses", reasoning_effort="off")
    for api, kw in [("responses", {"preserve_thinking": False}),
                    ("messages", {"enable_thinking": False}),
                    ("messages", {"preserve_thinking": False}),
                    ("messages", {"reasoning_effort": "off"})]:
        status, message = typed_request(srv, api, chat_template_kwargs=kw)
        assert status == 400 and next(iter(kw)) in message
