"""Qwen4's reasoning and tool delimiters are GGUF control tokens.

The fixture uses the publisher's delimiter names and token type 3. HTTP scripts
exercise the real token stream and the greedy CLI fixture emits R, close, A.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import MessageStream, ResponseStream, RunnerServer, find_runner  # noqa: E402

ENV = {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}
MESSAGES = [{"role": "user", "content": "Check the fruit."}]
REASON = "Check inventory."
ANSWER = "One pear."
CALL_XML = ("<tool_call>\n<function=lookup>\n<parameter=item>\npear\n"
            "</parameter>\n</function>\n</tool_call>")
FUNCTION = {"name": "lookup", "parameters": {
    "type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]}}
TOOL = {"type": "function", "function": FUNCTION}
DELIMITERS = ("<think>", "</think>", "<tool_call>", "</tool_call>")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen4-controls") / "toy.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", path],
                   check=True, stdout=subprocess.DEVNULL,
                   env={**os.environ, "QWEN4EXP_TEST_FUSED": "1",
                        "QWEN4EXP_TEST_CTX": "1024", "QWEN4EXP_TEST_CONTROL_TAGS": "1"})
    return path


@pytest.fixture(scope="module")
def server(model):
    with RunnerServer(find_runner(ROOT), model, ctx=1024, parallel=1,
                      extra_args=["--gpu", "off", "-t", "2"],
                      env={**ENV, "RUNNER_TEST_SCRIPTED_REPLY": "1"}) as srv:
        with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=30) as reply:
            srv.model_id = json.load(reply)["data"][0]["id"]
        yield srv


def post(server, route, **body):
    body.update(model=server.model_id, temperature=0)
    req = urllib.request.Request(server.base_url + route, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as reply:
        data = reply.read()
        status, headers = reply.status, reply.headers
    if not body.get("stream"):
        return json.loads(data)
    if route in ("/v1/messages", "/v1/responses"):
        stream_type = MessageStream if route == "/v1/messages" else ResponseStream
        return stream_type(route, status, headers, data, 0, 0).expect_sse()
    lines = [line[6:] for line in data.decode().splitlines() if line.startswith("data: ")]
    if route == "/v1/chat/completions":
        assert lines.pop() == "[DONE]"
    return [json.loads(line) for line in lines if line != "[DONE]"]


def chat(server, reply, **body):
    return post(server, "/v1/chat/completions", messages=MESSAGES, max_tokens=128,
                runner_test_reply=reply, **body)


def assert_no_delimiters(*texts):
    assert not any(tag in text for text in texts for tag in DELIMITERS)


def streamed_message(events):
    parts = [(k, v) for event in events for choice in event["choices"]
             for k, v in choice.get("delta", {}).items() if v and k != "role"]
    reason = "".join(v for k, v in parts if k == "reasoning_content")
    content = "".join(v for k, v in parts if k == "content")
    calls = {}
    for kind, delta in parts:
        if kind == "tool_calls":
            for call in delta:
                name, args = calls.setdefault(call["index"], ("", ""))
                fn = call["function"]
                calls[call["index"]] = (name + fn.get("name", ""), args + fn.get("arguments", ""))
    finish = [c["finish_reason"] for e in events for c in e["choices"] if c.get("finish_reason")]
    assert len(finish) == 1
    return reason, content, list(calls.values()), finish[0], [k for k, _ in parts]


@pytest.mark.parametrize("stream", [False, True])
def test_chat_splits_control_reasoning(server, stream):
    response = chat(server, REASON + "</think>" + ANSWER, stream=stream)
    if stream:
        reason, content, calls, _, order = streamed_message(response)
        assert not calls
        assert "content" in order and order.index("reasoning_content") < order.index("content"), response
    else:
        msg = response["choices"][0]["message"]
        reason, content = msg.get("reasoning_content"), msg.get("content")
        assert not msg.get("tool_calls")
    assert (reason, content) == (REASON, ANSWER), response


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("choice", ["auto", "required"])
def test_chat_parses_control_tool_markers(server, stream, choice):
    response = chat(server, REASON + "</think>" + CALL_XML, stream=stream,
                    tools=[TOOL], tool_choice=choice)
    if stream:
        reason, content, calls, finish, order = streamed_message(response)
        assert "tool_calls" in order and order.index("reasoning_content") < order.index("tool_calls"), response
    else:
        result = response["choices"][0]
        msg = result["message"]
        reason, content, finish = msg.get("reasoning_content"), msg.get("content") or "", result["finish_reason"]
        calls = [(t["function"]["name"], t["function"]["arguments"]) for t in (msg.get("tool_calls") or [])]
    assert (reason, content, finish) == (REASON, "", "tool_calls"), response
    assert [(name, json.loads(args)) for name, args in calls] == [("lookup", {"item": "pear"})]
    assert_no_delimiters(reason, content, *(args for _, args in calls))


@pytest.mark.parametrize("route", ["/v1/messages", "/v1/responses"])
@pytest.mark.parametrize("tool", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_compatible_apis(server, route, tool, stream):
    reply = REASON + "</think>" + (CALL_XML if tool else ANSWER)
    if route == "/v1/messages":
        tools = {"tools": [{"name": "lookup", "input_schema": FUNCTION["parameters"]}]} if tool else {}
        response = post(server, route, messages=MESSAGES, max_tokens=128,
                        thinking={"type": "enabled", "budget_tokens": 1024},
                        runner_test_reply=reply, stream=stream, **tools)
        if stream:
            assert response.names[-1] == "message_stop"
            blocks = response.blocks
        else:
            blocks = response["content"]
        assert [x["type"] for x in blocks] == ["thinking", "tool_use" if tool else "text"], response
        assert blocks[0]["thinking"] == REASON
        if tool:
            assert (blocks[1]["name"], blocks[1]["input"]) == ("lookup", {"item": "pear"})
        else:
            assert blocks[1]["text"] == ANSWER
    else:
        tools = {"tools": [{"type": "function", **FUNCTION}]} if tool else {}
        response = post(server, route, input=MESSAGES[0]["content"], max_output_tokens=128,
                        reasoning={"effort": "high"}, runner_test_reply=reply, stream=stream, **tools)
        if stream:
            assert response.names[-1] == "response.completed"
            items = response.payloads("response.completed")[0]["response"]["output"]
            reason = "".join(e["delta"] for e in response.payloads("response.reasoning_summary_text.delta"))
            assert reason == REASON
            if tool:
                args = "".join(e["delta"] for e in response.payloads("response.function_call_arguments.delta"))
                assert json.loads(args) == {"item": "pear"} and response.text == ""
            else:
                assert response.text == ANSWER
        else:
            items = response["output"]
        assert [x["type"] for x in items] == ["reasoning", "function_call" if tool else "message"], response
        assert items[0]["summary"][0]["text"] == REASON
        if tool:
            assert (items[1]["name"], json.loads(items[1]["arguments"])) == ("lookup", {"item": "pear"})
        else:
            assert items[1]["content"][0]["text"] == ANSWER
    assert_no_delimiters(json.dumps(blocks if route == "/v1/messages" else items))


def test_raw_completion_keeps_control_tokens_hidden(server):
    response = post(server, "/v1/completions", prompt="x", max_tokens=128, logprobs=1,
                    runner_test_reply="".join(DELIMITERS) + ANSWER)
    choice = response["choices"][0]
    assert choice["text"] == ANSWER, response
    assert "".join(choice["logprobs"]["tokens"]) == ANSWER


@pytest.mark.parametrize("fmt", [
    {"type": "json_object"},
    {"type": "json_schema", "json_schema": {"name": "answer", "strict": True,
        "schema": {"type": "object", "properties": {"answer": {"type": "string"}},
                   "required": ["answer"], "additionalProperties": False}}},
])
def test_constrained_chat_keeps_tags_out_of_payload(server, fmt):
    payload = '{"answer":"pear"}'
    response = chat(server, REASON + "</think>" + payload, response_format=fmt)
    msg = response["choices"][0]["message"]
    assert msg.get("content") == payload, response
    assert msg.get("reasoning_content") == REASON, response


def test_cli_splits_greedy_control_reasoning(model):
    reply = subprocess.run([find_runner(ROOT), "-m", model, "--gpu", "off", "-t", "2",
                            "-c", "512", "-n", "5", "--temp", "0", "-i", "--think"],
                           input="Check the fruit.\n/exit\n", text=True, capture_output=True,
                           timeout=60, env={**os.environ, **ENV}, check=True)
    assert reply.stdout == "[thinking]\nR\n[/thinking]\nA\n", (reply.stdout, reply.stderr)


def test_served_control_delimiters_replay(model, tmp_path):
    exe = find_runner(ROOT)
    with RunnerServer(exe, model, ctx=512, parallel=1, env=ENV,
                      extra_args=["--gpu", "off", "-t", "2", "--record", str(tmp_path)]) as srv:
        with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=30) as reply:
            srv.model_id = json.load(reply)["data"][0]["id"]
        response = post(srv, "/v1/chat/completions", messages=MESSAGES, max_tokens=5,
                        cache_prompt=False)
        receipt = response["runner_telemetry"]["receipt"]["file"]
    record = tmp_path / receipt
    data = json.loads(record.read_text())
    assert data["output"]["text"] == "R</think>A"
    assert data["serve"]["spell_ids"] == [261, 262]  # 259 byte-vocab entries, then the four tags
    p = subprocess.run([exe, "-m", model, "--verify", record, "--gpu", "off", "-t", "2", "-c", "512"],
                       env={**os.environ, **ENV}, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "VERIFIED" in p.stderr, (p.stdout, p.stderr)
