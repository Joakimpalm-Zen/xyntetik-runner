"""Muse-Glimmer-1.5's turn on the served path: commentary, argument integrity, headers, call framing, finish reasons
and the stream's channels.

1.5's template teaches a message the 30B's never had: `to=commentary`, "user-visible intermediate updates while the
assistant will continue working, including messages sent to the user before or between tool calls". A 1.5 model
writes one before its calls. These tests dictate the model's exact stream (RUNNER_TEST_SCRIPTED_REPLY, as
test_muse_auto_toolchoice does) and read the public API, buffered and streamed:
  * with tools (the atem grammar): commentary before a call, between two calls, or before the answer is admitted.
    Its text is content (a later message's text set apart by a blank line). The call's arguments are exactly what
    the model wrote, quotes, backslashes, ampersands and angle brackets included. finish_reason is tool_calls or
    stop. No header byte reaches content or reasoning, and streamed and buffered agree.
  * without tools: the same reading of the turn (self to reasoning, every other message's text to content).
    Before this, the headers came out as content (" to=commentaryWorking on it.assistant to=userBlue.").
  * a round trip: the client replays the response as history and the server renders exactly the bytes the model
    wrote, so the next prompt begins with the first prompt plus the reply (scripts/template-conformance-render
    drives the server's own handle_chat).
  * the 30B's turn is unchanged: no commentary recipient in its grammar, its calls as before.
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
V15 = ("{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
       "{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor -%}"
       "<|start|>assistant to=commentary<|message|><atem:function_calls>")
V30 = ("{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor -%}"
       "<|start|>assistant to=user<|message|><atem:function_calls>")
TOOLS = [{"type": "function", "function": {
    "name": "save", "description": "Save text.",
    "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "n": {"type": "integer"}},
                   "required": ["text"]}}}]
# a value that a careless reader would decode, re-escape or cut: quotes, a backslash pair, an ampersand that is
# not an entity's, an angle-bracket pair and an apostrophe
VAL = 'say "hi" \\ C:\\new & <b> it\'s'
VAL2 = "second & last"


def _call(value, n):
    return ('<atem:function_calls>\n<atem:invoke name="save">\n<atem:parameter name="text">' + value +
            '</atem:parameter>\n<atem:parameter name="n">' + str(n) + '</atem:parameter>\n</atem:invoke>\n'
            '</atem:function_calls>')


NEXT = "<|eom|><|start|>assistant to="
COMMENTARY_CALL = " to=commentary<|message|>Saving now." + NEXT + "save<|message|>" + _call(VAL, 3) + "<|eot|>"
SELF_COMMENTARY_CALL = (" to=self<|message|>plan it" + NEXT + "commentary<|message|>Saving now." + NEXT +
                        "save<|message|>" + _call(VAL, 3) + "<|eot|>")
COMMENTARY_ANSWER = " to=commentary<|message|>Working on it." + NEXT + "user<|message|>Blue.<|eot|>"
TWO_CALLS = (" to=commentary<|message|>First." + NEXT + "save<|message|>" + _call(VAL, 1) + NEXT +
             "commentary<|message|>Second." + NEXT + "save<|message|>" + _call(VAL2, 2) + "<|eot|>")
DIRECT_CALL = " to=save<|message|>" + _call(VAL, 3) + "<|eot|>"


def _model(tmp, name, template):
    t = tmp / f"{name}.jinja"
    t.write_text(template, encoding="utf-8")
    m = tmp / f"{name}.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--muse-glimmer", "--control", CONTROL,
                    "--chat-template-file", str(t), str(m)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return m


def _server(tmp_path_factory, name, template):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    model = _model(tmp_path_factory.mktemp(name), name, template)
    srv = RunnerServer(exe, model, ctx=8192, parallel=1, extra_args=["--gpu", "off", "-t", "2"],
                       env={"RUNNER_TEST_SCRIPTED_REPLY": "1"})
    srv.__enter__()
    with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=30) as r:
        srv.model_id = json.load(r)["data"][0]["id"]
    return srv


@pytest.fixture(scope="module")
def muse15(tmp_path_factory):
    srv = _server(tmp_path_factory, "muse15", V15)
    yield srv
    srv.__exit__(None, None, None)


@pytest.fixture(scope="module")
def muse30(tmp_path_factory):
    srv = _server(tmp_path_factory, "muse30", V30)
    yield srv
    srv.__exit__(None, None, None)


def _body(srv, reply, tools=True, **extra):
    # the fixture's vocabulary is bytes: a reply costs about a token a byte
    b = {"model": srv.model_id, "max_tokens": 1200, "temperature": 0, "runner_test_reply": reply,
         "messages": [{"role": "user", "content": "Save it."}]}
    if tools:
        b["tools"] = TOOLS
    b.update(extra)
    return b


def _post(srv, path, body):
    req = urllib.request.Request(srv.base_url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def _buffered(srv, reply, tools=True, **extra):
    d = _post(srv, "/v1/chat/completions", _body(srv, reply, tools, **extra))
    ch = d["choices"][0]
    m = ch["message"]
    calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "calls": calls,
            "finish": ch["finish_reason"]}


def _streamed(srv, reply, tools=True, **extra):
    body = _body(srv, reply, tools, stream=True, **extra)
    req = urllib.request.Request(srv.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    content, reasoning, finish, calls = [], [], None, {}
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])["choices"][0]
            d = ch.get("delta") or {}
            if d.get("content"):
                content.append(d["content"])
            if d.get("reasoning_content"):
                reasoning.append(d["reasoning_content"])
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(tc["index"], ["", ""])
                fn = tc.get("function") or {}
                slot[0] += fn.get("name") or ""
                slot[1] += fn.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    return {"content": "".join(content), "reasoning": "".join(reasoning),
            "calls": [(n, json.loads(a)) for _, (n, a) in sorted(calls.items())], "finish": finish,
            "deltas": content + reasoning}


def _both(srv, reply, tools=True, **extra):
    b, s = _buffered(srv, reply, tools, **extra), _streamed(srv, reply, tools, **extra)
    for k in ("content", "reasoning", "calls", "finish"):
        assert b[k] == s[k], (k, b[k], s[k])
    # no header or control spelling reaches a channel, in any delta
    for piece in s["deltas"] + [b["content"], b["reasoning"]]:
        for frame in (" to=", "to=commentary", "to=user", "to=save", "<|message|>", "<|eom|>", "<|start|>",
                      "<|eot|>", "assistant to"):
            assert frame not in piece, (frame, piece)
    return b


def test_commentary_before_a_call(muse15):
    r = _both(muse15, COMMENTARY_CALL)
    assert r == {"content": "Saving now.", "reasoning": "", "calls": [("save", {"text": VAL, "n": 3})],
                 "finish": "tool_calls"}


def test_reasoning_then_commentary_then_a_call(muse15):
    r = _both(muse15, SELF_COMMENTARY_CALL)
    assert r == {"content": "Saving now.", "reasoning": "plan it", "calls": [("save", {"text": VAL, "n": 3})],
                 "finish": "tool_calls"}


def test_commentary_before_the_answer(muse15):
    r = _both(muse15, COMMENTARY_ANSWER)
    assert r == {"content": "Working on it.\n\nBlue.", "reasoning": "", "calls": [], "finish": "stop"}


def test_commentary_between_two_calls(muse15):
    r = _both(muse15, TWO_CALLS, tool_choice="required", parallel_tool_calls=True)
    assert r == {"content": "First.\n\nSecond.", "reasoning": "",
                 "calls": [("save", {"text": VAL, "n": 1}), ("save", {"text": VAL2, "n": 2})],
                 "finish": "tool_calls"}


def test_a_direct_call_is_unchanged(muse15):
    assert _both(muse15, DIRECT_CALL) == {"content": "", "reasoning": "", "calls": [("save", {"text": VAL, "n": 3})],
                                          "finish": "tool_calls"}


@pytest.mark.parametrize("reply,content,reasoning", [
    (" to=user<|message|>Blue.<|eot|>", "Blue.", ""),
    (" to=self<|message|>think" + NEXT + "user<|message|>Blue.<|eot|>", "Blue.", "think"),
    (COMMENTARY_ANSWER, "Working on it.\n\nBlue.", ""),
    (" to=self<|message|>think" + NEXT + "commentary<|message|>Working." + NEXT + "user<|message|>Blue.<|eot|>",
     "Working.\n\nBlue.", "think"),
])
def test_the_plain_turn_reads_its_messages(muse15, reply, content, reasoning):
    assert _both(muse15, reply, tools=False) == {"content": content, "reasoning": reasoning, "calls": [],
                                                 "finish": "stop"}


def _sse(srv, path, body):
    req = urllib.request.Request(srv.base_url + path, data=json.dumps({**body, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                yield json.loads(line[6:])


def _responses_view(output, output_text):
    view = []
    for o in output:
        if o["type"] == "message":
            view.append(("message", "".join(c["text"] for c in o["content"])))
        elif o["type"] == "function_call":
            view.append(("function_call", o["name"], json.loads(o["arguments"])))
        elif o["type"] == "reasoning":
            view.append(("reasoning", "".join(x["text"] for x in o.get("summary") or [])))
    return view, output_text


R_TOOLS = [{"type": "function", **TOOLS[0]["function"]}]


@pytest.mark.parametrize("reply,extra,want", [
    (COMMENTARY_CALL, {}, [("message", "Saving now."), ("function_call", "save", {"text": VAL, "n": 3})]),
    (SELF_COMMENTARY_CALL, {}, [("reasoning", "plan it"), ("message", "Saving now."),
                                ("function_call", "save", {"text": VAL, "n": 3})]),
    # commentary between calls: each run of text its own item in the turn's order (chat's one content string
    # joins them with a blank line instead)
    (TWO_CALLS, {"tool_choice": "required", "parallel_tool_calls": True},
     [("message", "First."), ("function_call", "save", {"text": VAL, "n": 1}),
      ("message", "Second."), ("function_call", "save", {"text": VAL2, "n": 2})]),
    (DIRECT_CALL, {}, [("function_call", "save", {"text": VAL, "n": 3})]),
])
def test_responses_keeps_commentary_streamed_and_buffered(muse15, reply, extra, want):
    body = {"model": muse15.model_id, "input": "Save it.", "max_output_tokens": 1200, "tools": R_TOOLS,
            "runner_test_reply": reply, **extra}
    done = [e for e in _sse(muse15, "/v1/responses", body) if e.get("type") == "response.completed"][-1]["response"]
    streamed = _responses_view(done["output"], done["output_text"])
    d = _post(muse15, "/v1/responses", body)
    buffered = _responses_view(d["output"], d["output_text"])
    text = "".join(x[1] for x in want if x[0] == "message")   # output_text: every message item's text
    assert streamed == buffered == (want, text), (streamed, buffered)


def _messages_view_buffered(d):
    return [("text", b["text"]) if b["type"] == "text" else ("tool_use", b["name"], b["input"])
            if b["type"] == "tool_use" else ("thinking", b.get("thinking", "")) for b in d["content"]], d["stop_reason"]


def _messages_view_streamed(events):
    blocks, stop = {}, None
    for e in events:
        if e["type"] == "content_block_start":
            cb = e["content_block"]
            blocks[e["index"]] = [cb["type"], cb.get("name", ""), ""]
        elif e["type"] == "content_block_delta":
            dl = e["delta"]
            blocks[e["index"]][2] += dl.get("text", "") + dl.get("partial_json", "") + dl.get("thinking", "")
        elif e["type"] == "message_delta":
            stop = e["delta"].get("stop_reason")
    view = []
    for _, (kind, name, acc) in sorted(blocks.items()):
        view.append(("tool_use", name, json.loads(acc)) if kind == "tool_use" else (kind, acc))
    return view, stop


M_TOOLS = [{"name": "save", "description": "Save text.", "input_schema": TOOLS[0]["function"]["parameters"]}]


@pytest.mark.parametrize("reply,want", [
    (COMMENTARY_CALL, [("text", "Saving now."), ("tool_use", "save", {"text": VAL, "n": 3})]),
    (SELF_COMMENTARY_CALL, [("thinking", "plan it"), ("text", "Saving now."), ("tool_use", "save", {"text": VAL, "n": 3})]),
    (DIRECT_CALL, [("tool_use", "save", {"text": VAL, "n": 3})]),
    (TWO_CALLS, [("text", "First."), ("tool_use", "save", {"text": VAL, "n": 1}),
                 ("text", "Second."), ("tool_use", "save", {"text": VAL2, "n": 2})]),
    (COMMENTARY_ANSWER, [("text", "Working on it.\n\nBlue.")]),
])
def test_messages_keeps_commentary_streamed_and_buffered(muse15, reply, want):
    body = {"model": muse15.model_id, "max_tokens": 1200, "messages": [{"role": "user", "content": "Save it."}],
            "tools": M_TOOLS, "runner_test_reply": reply}
    if reply == TWO_CALLS:
        body.update(tool_choice={"type": "any"})
    streamed = _messages_view_streamed(_sse(muse15, "/v1/messages", body))
    buffered = _messages_view_buffered(_post(muse15, "/v1/messages", body))
    stop = "end_turn" if reply == COMMENTARY_ANSWER else "tool_use"
    assert streamed == buffered == (want, stop), (streamed, buffered)


CONTROLS = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>")


def _tokens_to(reply, marker, nth=1):
    """The fixture's token count up to the middle of the nth `marker` in `reply`: its vocabulary is bytes, and each
    control is one token."""
    at = -1
    for _ in range(nth):
        at = reply.index(marker, at + 1)
    cut = at + len(marker) // 2
    prefix = reply[:cut]
    return len(prefix.encode()) - sum(prefix.count(c) * (len(c) - 1) for c in CONTROLS)


@pytest.mark.parametrize("value,content,prior", [
    (VAL, "First.", []),
    (VAL2, "First.\n\nSecond.", [("save", {"text": VAL, "n": 1})]),
])
def test_length_cut_preserves_partial_value_and_marks_incomplete(muse15, value, content, prior):
    # The schema closer finishes the open value. Preserve exactly the prefix the model wrote.
    budget = _tokens_to(TWO_CALLS, value)
    calls = prior + [("save", {"text": value[:len(value) // 2]})]
    extra = {"tool_choice": "required", "parallel_tool_calls": True, "max_tokens": budget}
    b, st = _buffered(muse15, TWO_CALLS, **extra), _streamed(muse15, TWO_CALLS, **extra)
    for r in (b, st):
        assert (r["content"], r["calls"], r["finish"]) == (content, calls, "length"), (budget, r)
    body = {"model": muse15.model_id, "input": "Save it.", "max_output_tokens": budget, "tools": R_TOOLS,
            "runner_test_reply": TWO_CALLS, "tool_choice": "required", "parallel_tool_calls": True}
    done = [e for e in _sse(muse15, "/v1/responses", body)
            if e.get("type") in ("response.completed", "response.incomplete")][-1]["response"]
    d = _post(muse15, "/v1/responses", body)
    assert d["status"] == done["status"] == "incomplete", (d["status"], done["status"])
    for doc in (d, done):
        assert doc["runner_telemetry"]["closure"]["closed"]
    streamed = _responses_view(done["output"], done["output_text"])
    buffered = _responses_view(d["output"], d["output_text"])
    assert streamed == buffered, (streamed, buffered)
    assert [x for x in buffered[0] if x[0] == "function_call"] == [("function_call",) + c for c in calls], buffered


def _render(cases):
    exe = ROOT / ("template-conformance-render.exe" if sys.platform == "win32" else "template-conformance-render")
    if not exe.exists():
        pytest.skip("make template-conformance-render first")
    p = subprocess.run([str(exe)], input=json.dumps({"cases": cases}), capture_output=True, text=True, cwd=ROOT,
                       timeout=60)
    assert p.returncode == 0, p.stderr
    out = {r["id"]: r for r in json.loads(p.stdout)["results"]}
    assert all(r.get("error") is None for r in out.values()), out
    return out


@pytest.mark.parametrize("reply", [SELF_COMMENTARY_CALL, COMMENTARY_CALL, DIRECT_CALL])
def test_the_replayed_turn_is_the_bytes_the_model_wrote(muse15, reply):
    msgs = [{"role": "user", "content": "Save it."}]
    r = _buffered(muse15, reply)
    d = _post(muse15, "/v1/chat/completions", _body(muse15, reply))
    m = d["choices"][0]["message"]
    hist = msgs + [{"role": "assistant", "content": m.get("content") or "",
                    "reasoning_content": m.get("reasoning_content"), "tool_calls": m["tool_calls"]},
                   {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "saved"}]
    base = {"model": "m", "tools": TOOLS}
    out = _render([{"id": "first", "template": "muse15", "chat_template": V15, "add_generation_prompt": True,
                    "request": {**base, "messages": msgs}},
                   {"id": "next", "template": "muse15", "chat_template": V15, "add_generation_prompt": False,
                    "request": {**base, "messages": hist}}])
    first, nxt = out["first"]["prompt"], out["next"]["prompt"]
    assert nxt.startswith(first + reply), (r, nxt[len(first):len(first) + len(reply) + 40])
    assert nxt[len(first) + len(reply):].startswith("<|start|>tool save<|message|><tool_output name=\"save\">")


def test_the_30b_turn_is_unchanged(muse30):
    # its calls as before; its grammar admits no commentary recipient, which it never had; its buffered typed
    # surfaces report a call as they did
    d = _post(muse30, "/v1/responses", {"model": muse30.model_id, "input": "Save it.", "max_output_tokens": 1200,
                                        "tools": R_TOOLS, "runner_test_reply": DIRECT_CALL})
    assert [o["type"] for o in d["output"]] == ["function_call"] and d["output_text"] == "", d["output"]
    assert _buffered(muse30, DIRECT_CALL)["calls"] == [("save", {"text": VAL, "n": 3})]
    r = _buffered(muse30, " to=self<|message|>plan it" + NEXT + "save<|message|>" + _call(VAL, 3) + "<|eot|>")
    assert r["calls"] == [("save", {"text": VAL, "n": 3})] and r["reasoning"] == "plan it", r
    assert _buffered(muse30, COMMENTARY_CALL)["finish"] == "error"


def test_reasoning_commentary_answer_cannot_trigger_a_tool(muse15):
    # The earlier grammar replaced this answer with a call containing empty arguments.
    for primed in (False, True):
        opener = "" if primed else " to=self<|message|>"
        reply = opener + "plan it" + NEXT + "commentary<|message|>Working." + NEXT + "user<|message|>Blue.<|eot|>"
        opts = {"enable_thinking": True} if primed else {}
        assert _both(muse15, reply, **opts) == {
            "content": "Working.\n\nBlue.", "reasoning": "plan it", "calls": [], "finish": "stop"}


def test_parallel_commentary_respects_the_choice_limit(muse15):
    # Native auto admits one call. A named parallel request can continue through the second message.
    named = {"type": "function", "function": {"name": "save"}}
    for choice in ("auto", named):
        reply = " to=self<|message|>plan it" + NEXT + TWO_CALLS.removeprefix(" to=")
        result = _both(muse15, reply, tool_choice=choice, parallel_tool_calls=True)
        calls = [("save", {"text": VAL, "n": 1})]
        if choice == named:
            calls.append(("save", {"text": VAL2, "n": 2}))
        assert result == {"content": "First." if choice == "auto" else "First.\n\nSecond.",
                          "reasoning": "plan it", "calls": calls, "finish": "tool_calls"}


def test_length_cut_marks_synthesized_arguments_and_keeps_the_earlier_call(muse15):
    # The byte fixture runs out during the second invocation. The schema closer supplies the missing text.
    # A caller needs both the truncation signal and provenance for that value.
    common = {"model": muse15.model_id, "runner_test_reply": TWO_CALLS, "temperature": 0}
    res = _post(muse15, "/v1/responses", dict(common, input="Save it.", max_output_tokens=355,
                                               tools=R_TOOLS, tool_choice="required", parallel_tool_calls=True))
    msg = _post(muse15, "/v1/messages", dict(common, messages=[{"role": "user", "content": "Save it."}],
                                              max_tokens=355, tools=M_TOOLS, tool_choice={"type": "any"}))
    assert res["status"] == "incomplete"
    assert msg["stop_reason"] == "max_tokens"
    for doc in (res, msg):
        closure = doc["runner_telemetry"]["closure"]
        assert closure["closed"] and closure["fields"]["synthesized"] == ["/arguments/text"]
    for items, text, tool in ((_responses_view(res["output"], res["output_text"])[0], "message", "function_call"),
                              (_messages_view_buffered(msg)[0], "text", "tool_use")):
        assert items == [(text, "First."), (tool, "save", {"text": VAL, "n": 1}),
                         (text, "Second."), (tool, "save", {"text": ""})]


# ---- namespaces (1.5 only). A plain function whose own name carries a dot, and two namespaces that share a member
# name: the full names are distinct, and nothing is split at a '.' that a declaration did not put there.
NS_CHAT = [
    {"type": "function", "function": {"name": "files.read", "description": "a plain dotted name",
                                      "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}},
    {"type": "namespace", "name": "docs", "description": "Docs.", "tools": [
        {"type": "function", "function": {"name": "read", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}}}}]},
    {"type": "namespace", "name": "mail", "defer_loading": True, "tools": [
        {"name": "read", "defer_loading": False,
         "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}]},
]
NS_RESP = [
    {"type": "function", "name": "files.read", "description": "a plain dotted name",
     "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}},
    {"type": "namespace", "name": "docs", "description": "Docs.", "tools": [
        {"type": "function", "name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]},
    {"type": "namespace", "name": "mail", "defer_loading": True, "tools": [
        {"type": "function", "name": "read", "defer_loading": False,
         "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}]},
]
NS_CASES = [("docs.read", "path", "a & <b>.txt"), ("mail.read", "id", "7"), ("files.read", "x", 'say "hi"')]


def _ns_reply(name, key, value):
    return (" to=" + name + '<|message|><atem:function_calls>\n<atem:invoke name="' + name + '">\n'
            '<atem:parameter name="' + key + '">' + value + "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
            "<|eot|>")


@pytest.mark.parametrize("name,key,value", NS_CASES)
def test_chat_calls_a_namespace_member_or_a_dotted_function_by_its_full_name(muse15, name, key, value):
    body = {"model": muse15.model_id, "max_tokens": 1200, "messages": [{"role": "user", "content": "go"}],
            "tools": NS_CHAT, "runner_test_reply": _ns_reply(name, key, value)}
    d = _post(muse15, "/v1/chat/completions", body)
    calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in d["choices"][0]["message"]["tool_calls"]]
    streamed = {}
    for e in _sse(muse15, "/v1/chat/completions", body):
        for tc in (e["choices"][0].get("delta") or {}).get("tool_calls") or []:
            slot = streamed.setdefault(tc["index"], ["", ""])
            slot[0] += (tc.get("function") or {}).get("name") or ""
            slot[1] += (tc.get("function") or {}).get("arguments") or ""
    assert calls == [(n, json.loads(a)) for n, a in streamed.values()] == [(name, {key: value})], (calls, streamed)


@pytest.mark.parametrize("name,key,value", NS_CASES)
def test_responses_reports_a_namespace_call_as_name_and_namespace(muse15, name, key, value):
    # a member of a namespace goes out as the client declared it ({"name": "read", "namespace": "docs"}); a plain
    # function keeps its own name, dot and all, with no namespace
    body = {"model": muse15.model_id, "input": "go", "max_output_tokens": 1200, "tools": NS_RESP,
            "runner_test_reply": _ns_reply(name, key, value)}
    ns, _, member = name.partition(".")
    want = [(member, ns, {key: value})] if ns in ("docs", "mail") else [(name, None, {key: value})]
    view = lambda out: [(o["name"], o.get("namespace"), json.loads(o["arguments"])) for o in out if o["type"] == "function_call"]
    events = list(_sse(muse15, "/v1/responses", body))
    done = [e for e in events if e.get("type") == "response.completed"][-1]["response"]
    assert view(_post(muse15, "/v1/responses", body)["output"]) == view(done["output"]) == want
    # the streamed items themselves, as a client accumulates them, name the namespace from the first event
    for kind in ("response.output_item.added", "response.output_item.done"):
        items = [e["item"] for e in events if e.get("type") == kind and e["item"]["type"] == "function_call"]
        assert [(i["name"], i.get("namespace")) for i in items] == [w[:2] for w in want], (kind, items)


def test_a_named_namespace_member_is_the_choice(muse15):
    body = {"model": muse15.model_id, "input": "go", "max_output_tokens": 1200, "tools": NS_RESP,
            "tool_choice": {"type": "function", "name": "read", "namespace": "mail"},
            "runner_test_reply": _ns_reply("mail.read", "id", "7")}
    out = _post(muse15, "/v1/responses", body)["output"]
    assert [(o["name"], o.get("namespace")) for o in out if o["type"] == "function_call"] == [("read", "mail")]


@pytest.mark.parametrize("tools,words", [
    (NS_CHAT + [{"type": "namespace", "name": "files", "tools": [{"name": "read"}]}], 'both named \\"files.read\\"'),
    ([{"type": "namespace", "name": "a.b", "tools": [{"name": "x"}]}], "a namespace needs a name without '.'"),
    ([{"type": "namespace", "name": "ns", "tools": [{"name": "x.y"}]}], "a function name without '.'"),
])
def test_an_ambiguous_namespace_is_refused(muse15, tools, words):
    req = urllib.request.Request(muse15.base_url + "/v1/chat/completions", data=json.dumps(
        {"model": muse15.model_id, "max_tokens": 4, "messages": [{"role": "user", "content": "go"}], "tools": tools}).encode(),
        headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=60)
    assert e.value.code == 400 and words.replace('\\"', '"') in e.value.read().decode().replace('\\"', '"')


@pytest.mark.parametrize("name,key,value", NS_CASES)
def test_a_replayed_namespace_call_is_the_bytes_the_model_wrote(muse15, name, key, value):
    reply = _ns_reply(name, key, value)
    msgs = [{"role": "user", "content": "go"}]
    body = {"model": muse15.model_id, "max_tokens": 1200, "messages": msgs, "tools": NS_CHAT, "runner_test_reply": reply}
    m = _post(muse15, "/v1/chat/completions", body)["choices"][0]["message"]
    hist = msgs + [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]},
                   {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "ok"}]
    out = _render([{"id": "first", "template": "muse15", "chat_template": V15, "add_generation_prompt": True,
                    "request": {"model": "m", "tools": NS_CHAT, "messages": msgs}},
                   {"id": "next", "template": "muse15", "chat_template": V15, "add_generation_prompt": False,
                    "request": {"model": "m", "tools": NS_CHAT, "messages": hist}}])
    first, nxt = out["first"]["prompt"], out["next"]["prompt"]
    assert '"Mail.*"' not in first and '"docs.*"' in first and '"mail.*"' in first   # the guide names both
    assert nxt.startswith(first + reply), nxt[len(first):len(first) + len(reply) + 40]
    assert nxt[len(first) + len(reply):].startswith("<|start|>tool " + name + "<|message|>")


def test_muse_30b_namespaces_are_unchanged(muse30):
    # chat still refuses a namespace declaration, and /v1/responses still flattens one to its bare members, whose
    # calls carry no namespace
    req = urllib.request.Request(muse30.base_url + "/v1/chat/completions", data=json.dumps(
        {"model": muse30.model_id, "max_tokens": 4, "messages": [{"role": "user", "content": "go"}],
         "tools": NS_CHAT[1:2]}).encode(), headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=60)
    assert e.value.code == 400 and 'tools[].type must be \\"function\\"' in e.value.read().decode()
    reply = _ns_reply("read", "path", "a.txt")
    body = {"model": muse30.model_id, "input": "go", "max_output_tokens": 1200, "tools": NS_RESP[1:2],
            "runner_test_reply": reply}
    out = _post(muse30, "/v1/responses", body)["output"]
    assert [(o["name"], "namespace" in o, json.loads(o["arguments"])) for o in out if o["type"] == "function_call"] == \
        [("read", False, {"path": "a.txt"})], out


def test_responses_preserves_namespaces_across_parallel_calls_and_commentary(muse15):
    first = _ns_reply("docs.read", "path", "a.txt").removesuffix("<|eot|>")
    second = _ns_reply("mail.read", "id", "7").removeprefix(" to=")
    reply = first + NEXT + "commentary<|message|>Checking mail." + NEXT + second
    body = {"model": muse15.model_id, "input": "go", "max_output_tokens": 1200, "tools": NS_RESP,
            "tool_choice": "required", "parallel_tool_calls": True, "runner_test_reply": reply}
    events = list(_sse(muse15, "/v1/responses", body))
    done = [e["response"] for e in events if e.get("type") == "response.completed"][-1]
    for response in (done, _post(muse15, "/v1/responses", body)):
        one, text, two = response["output"]
        assert text["type"] == "message" and text["content"][0]["text"] == "Checking mail."
        assert one["call_id"] != two["call_id"]
        assert [(c["namespace"], c["name"], json.loads(c["arguments"])) for c in (one, two)] == [
            ("docs", "read", {"path": "a.txt"}), ("mail", "read", {"id": "7"})]


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses"])
def test_a_malformed_namespace_description_is_a_request_error(muse15, endpoint):
    tools = [{"type": "namespace", "name": "docs", "description": ["wrong"], "tools": [{"name": "read"}]}]
    prompt = {"input": "go"} if endpoint == "responses" else {"messages": [{"role": "user", "content": "go"}]}
    body = dict(prompt, model=muse15.model_id, tools=tools)
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(muse15, "/v1/" + endpoint, body)
    assert err.value.code == 400
    assert "description" in err.value.read().decode()
