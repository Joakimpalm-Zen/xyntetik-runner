"""Muse-Glimmer-1.5's template (TMPL_MUSE15) on the served path.

scripts/template-conformance.py holds every render byte for byte and token for token against the publisher's
chat_template.jinja (meta-models/Muse-Glimmer-1.5-30B@4bc2b405); tests/test_template.c pins the parts a renderer edit
is likeliest to move. Here: a file carrying 1.5's template is served as `muse15` (and the 30B's as `muse`), and the
chat surface answers what the template refuses with a 400 that names it, before anything renders: a
reasoning_effort outside the template's four, a date kwarg that is not a string, a namespace declaration the envelope
cannot call, a media part, call arguments that are not an object. Each refusal has its accepted twin beside it.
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

CONTROL = "<|start|>,<|message|>,<|eom|>,<|eot|>"
# the markers each template is told apart by (template_detect): 1.5's carries a reasoning_effort map and a
# commentary recipient, the 30B's neither; both are otherwise the same atem and <|start|>role<|message|> framing
V15 = ("{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
       "{{- '<|start|>system<|message|>' ~ cutoff_date ~ current_date ~ deferred_render_mode ~ '<|eot|>' -}}"
       "{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor -%}"
       "<|start|>assistant to=commentary<|message|><atem:function_calls>")
V30 = ("{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor -%}"
       "<|start|>assistant to=user<|message|><atem:function_calls>")
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def _model(tmp, name, template):
    t = tmp / f"{name}.jinja"
    t.write_text(template, encoding="utf-8")
    m = tmp / f"{name}.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--muse-glimmer", "--control", CONTROL,
                    "--chat-template-file", str(t), str(m)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return m


def _tool_info(model):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    out = subprocess.run([exe, "--tool-info", "-m", str(model), "--gpu", "off"], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_each_template_is_served_as_its_own_family(tmp_path):
    v15, v30 = _tool_info(_model(tmp_path, "v15", V15)), _tool_info(_model(tmp_path, "v30", V30))
    assert v15["template"] == "muse15", v15
    assert v30["template"] == "muse", v30
    assert v15["tool_family"] == v30["tool_family"] == "atem", (v15, v30)


@pytest.fixture(scope="module")
def muse15(tmp_path_factory):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    model = _model(tmp_path_factory.mktemp("muse15"), "muse15", V15)
    with RunnerServer(exe, model, ctx=4096, parallel=1, extra_args=["--gpu", "off", "-t", "2"]) as srv:
        with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=30) as r:
            srv.model_id = json.load(r)["data"][0]["id"]
        yield srv


def _post(srv, path, **body):
    body.setdefault("model", srv.model_id)
    body.setdefault("max_tokens", 1)
    body.setdefault("temperature", 0)
    body.setdefault("messages", [{"role": "user", "content": "Hi"}])
    req = urllib.request.Request(srv.base_url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def _message(doc):
    err = doc.get("error") or {}
    return err.get("message", "") if isinstance(err, dict) else str(err)


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "", None])
def test_reasoning_effort_takes_the_templates_four(muse15, effort):
    # high is the 1.5 template's own level (256): the 30B reader refused it
    status, doc = _post(muse15, "/v1/chat/completions", reasoning_effort=effort)
    assert status == 200, doc


@pytest.mark.parametrize("effort", ["max", "minimal", "High"])
def test_reasoning_effort_outside_the_four_is_refused_in_the_templates_words(muse15, effort):
    status, doc = _post(muse15, "/v1/chat/completions", reasoning_effort=effort)
    assert status == 400 and "Expected one of: low, medium, high, xhigh" in _message(doc), (status, doc)
    status, doc = _post(muse15, "/v1/chat/completions", chat_template_kwargs={"reasoning_effort": effort})
    assert status == 400, (status, doc)


def test_dates_and_deferral_are_kwargs_of_the_chat_surface(muse15):
    ok = {"current_date": "2026-03-14", "cutoff_date": "2025-12-01", "deferred_render_mode": "tool_name_only"}
    status, doc = _post(muse15, "/v1/chat/completions", chat_template_kwargs=ok)
    assert status == 200, doc
    for key, bad in (("current_date", 20260314), ("cutoff_date", True), ("deferred_render_mode", "all")):
        status, doc = _post(muse15, "/v1/chat/completions", chat_template_kwargs={key: bad})
        assert status == 400 and key in _message(doc), (key, status, doc)
    # the template reads them, and Messages has no way to hand them to the renderer: refused, not dropped
    status, doc = _post(muse15, "/v1/messages", chat_template_kwargs={"current_date": "2026-03-14"})
    assert status == 400 and "current_date" in _message(doc), (status, doc)


def test_a_namespace_declaration_is_served_and_an_ambiguous_one_refused(muse15):
    # the template renders namespaces and the members are called as NS.MEMBER (test_muse15_serving.py has the calls)
    ns = [{"type": "namespace", "name": "files", "tools": [{"name": "read", "parameters": {"type": "object"}}]}]
    status, doc = _post(muse15, "/v1/chat/completions", tools=ns)
    assert status == 200, doc
    status, doc = _post(muse15, "/v1/chat/completions", tools=TOOLS)
    assert status == 200, doc
    bad = [{"type": "namespace", "name": "a.b", "tools": [{"name": "read"}]}]
    status, doc = _post(muse15, "/v1/chat/completions", tools=bad)
    assert status == 400 and "namespace needs a name without '.'" in _message(doc), (status, doc)


def test_what_the_renderer_cannot_write_is_a_named_400(muse15):
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'}}
    good = [{"role": "user", "content": [{"type": "text", "text": "Weather?"}]},
            {"role": "assistant", "content": "Checking.", "reasoning_content": "one call", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "-3"}]
    status, doc = _post(muse15, "/v1/chat/completions", messages=good, tools=TOOLS)
    assert status == 200, doc
    bad_call = dict(call, function={"name": "get_weather", "arguments": "[1]"})
    cases = [
        ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}],
         "only text is accepted"),   # the chat surface's own validator, ahead of the template's
        # the template's own reads, which the chat validator leaves alone: render_muse15 would refuse them
        ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning": ["x"]}],
         "messages[1].reasoning must be a string"),
        ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "recipient": 7}],
         "messages[1].recipient must be a string"),
        ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [bad_call]}],
         "arguments must be a string containing a JSON object"),   # the chat validator's, too
    ]
    for messages, words in cases:
        status, doc = _post(muse15, "/v1/chat/completions", messages=messages, tools=TOOLS)
        assert status == 400 and words in _message(doc), (words, status, doc)


def _count(srv, surface, **fields):
    """The rendered prompt's token count on one surface for one conversation ("Hi"), with the given fields."""
    if surface == "chat":
        status, doc = _post(srv, "/v1/chat/completions", **fields)
        return status, doc, (doc.get("usage") or {}).get("prompt_tokens")
    if surface == "responses":
        body = {"model": srv.model_id, "input": "Hi", "max_output_tokens": 1, **fields}
        req = urllib.request.Request(srv.base_url + "/v1/responses", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    else:
        body = {"model": srv.model_id, "max_tokens": 1, "messages": [{"role": "user", "content": "Hi"}], **fields}
        req = urllib.request.Request(srv.base_url + "/v1/messages/count_tokens", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            doc = json.load(r)
            return r.status, doc, (doc.get("usage") or {}).get("input_tokens", doc.get("input_tokens"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), None


SPELL = {"chat": lambda e: {"reasoning_effort": e},
         "responses": lambda e: {"reasoning": {"effort": e}},
         "messages": lambda e: {"output_config": {"effort": e}}}


def test_each_surfaces_effort_reaches_the_render(muse15):
    # the fixture's vocabulary is bytes, so "Reasoning strength: 8." / "32." / "256." / "512." differ in length:
    # low, medium, high and the default xhigh are N, N+1, N+2, N+2 tokens, and every surface renders the same
    counts = {}
    for surface, spell in SPELL.items():
        row = []
        for level in ("low", "medium", "high", None):
            status, doc, n = _count(muse15, surface, **(spell(level) if level else {}))
            assert status == 200 and n, (surface, level, status, doc)
            row.append(n)
        counts[surface] = row
    base = counts["chat"][0]
    assert counts["chat"] == [base, base + 1, base + 2, base + 2], counts
    assert counts["responses"] == counts["chat"] and counts["messages"] == counts["chat"], counts


@pytest.mark.parametrize("surface", ["responses", "messages"])
@pytest.mark.parametrize("level", ["max", "minimal", "", "High"])
def test_an_api_effort_outside_the_four_is_refused(muse15, surface, level):
    status, doc, _ = _count(muse15, surface, **SPELL[surface](level))
    assert status == 400 and "Expected one of: low, medium, high, xhigh" in _message(doc), (status, doc)


@pytest.mark.parametrize("surface", ["chat", "responses", "messages"])
def test_two_spellings_that_disagree_are_refused(muse15, surface):
    other = {"chat": {"chat_template_kwargs": {"reasoning_effort": "high"}},
             "responses": {"reasoning_effort": "high"}, "messages": {"reasoning_effort": "high"}}[surface]
    status, doc, _ = _count(muse15, surface, **SPELL[surface]("low"), **other)
    assert status == 400 and "ask for different reasoning efforts" in _message(doc), (status, doc)
    agree = {k: ({"reasoning_effort": "low"} if k == "chat_template_kwargs" else "low") for k in other}
    status, doc, _ = _count(muse15, surface, **SPELL[surface]("low"), **agree)
    assert status == 200, (status, doc)


@pytest.fixture(scope="module")
def muse30(tmp_path_factory):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    model = _model(tmp_path_factory.mktemp("muse30"), "muse30", V30)
    with RunnerServer(exe, model, ctx=4096, parallel=1, extra_args=["--gpu", "off", "-t", "2"]) as srv:
        with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=30) as r:
            srv.model_id = json.load(r)["data"][0]["id"]
        yield srv


def test_the_30b_surfaces_read_no_new_spelling(muse30):
    # the mapping is 1.5's alone: the 30B's Responses and Messages turns render as they did with or without it
    # (Messages: also the top-level reasoning_effort, which the 30B's own reader takes on chat and Responses
    # and its Messages turn has never applied)
    for surface, extra in (("responses", {}), ("messages", {"reasoning_effort": "low"})):
        _, _, plain = _count(muse30, surface)
        status, doc, spelled = _count(muse30, surface, **SPELL[surface]("low"), **extra)
        assert status == 200 and spelled == plain, (surface, status, doc, plain, spelled)


def test_muse15_override_is_advertised_and_selects_the_new_template(tmp_path):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    model = _model(tmp_path, "legacy", V30)
    info = subprocess.run([exe, "--tool-info", "-m", str(model), "--gpu", "off", "--chat-template", "muse15"],
                          cwd=ROOT, capture_output=True, text=True, timeout=120, check=True)
    assert json.loads(info.stdout.strip().splitlines()[-1])["template"] == "muse15"
    help_text = subprocess.run([exe, "--help"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=30, check=True).stdout
    choices = help_text.split("--chat-template ", 1)[1].split("(default:", 1)[0]
    assert "muse15" in "".join(choices.split()).split("|")
