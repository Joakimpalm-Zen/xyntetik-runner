"""Messages and Responses join a message's text blocks as the family's template joins them.

The chat surface hands each family's renderer a message's text parts joined as its template's own reading joins
them (template_joins_parts_bare: with nothing between for LFM2, Qwen 3.5, 3.6 and 3.8 and Mellum; '\\n' for the
rest, MiniCPM-V 4.7's own join). Messages (text blocks, system blocks, tool_result content) and Responses
(input_text parts) joined with '\\n' for every family, so the same conversation reached the model as a different
prompt on those surfaces. Compared exactly through the public API: a request on Messages or Responses after the
equivalent chat request on the one slot renders the same token ids when it reuses all but the last token of the
chat prompt and is as long (runner_telemetry.prompt_cached_tokens); same-surface controls show each observable
moves.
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

A, B = "What color is the sky?", "Answer briefly."
BARE = ["qwen38", "qwen36", "qwen35", "qwen35-nothink", "mellum", "lfm2", "lfm2-8b", "lfm2-24b"]


@pytest.fixture(scope="module")
def exe():
    e = find_runner(ROOT)
    if not pathlib.Path(e).exists():
        pytest.skip("runner not built")
    return e


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    m = tmp_path_factory.mktemp("surfparts") / "test.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(m)], check=True, stdout=subprocess.DEVNULL)
    return m


class Srv:
    def __init__(self, srv):
        self.srv = srv
        with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=60) as r:
            self.name = json.loads(r.read())["data"][0]["id"]

    def post(self, path, body):
        body = dict(body)
        if path != "/v1/chat/completions":
            body["model"] = self.name
        body["max_tokens" if path != "/v1/responses" else "max_output_tokens"] = 1
        body["temperature"] = 0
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
        """Whether `second` renders the token ids `first` did: sent right after it on the one slot, it is as
        long and reuses every token but the last."""
        n, _ = self.post(*first)
        m, cached = self.post(*second)
        return m == n and cached == n - 1, (n, m, cached)


def serve(exe, model, family):
    return RunnerServer(exe, model, ctx=2048, parallel=1,
                        extra_args=["--gpu", "off", "-t", "2", "--chat-template", family])


def chat(*msgs):
    return ("/v1/chat/completions", {"messages": list(msgs)})


def text_parts(kind, *texts):
    return [{"type": kind, "text": t} for t in texts]


@pytest.mark.parametrize("family", BARE + ["minicpmv"])
def test_messages_and_responses_join_text_as_chat_does(exe, model, family):
    with serve(exe, model, family) as s:
        s = Srv(s)
        parts = chat({"role": "user", "content": text_parts("text", A, B)})
        msg = ("/v1/messages", {"messages": [{"role": "user", "content": text_parts("text", A, B)}]})
        resp = ("/v1/responses", {"input": [{"type": "message", "role": "user",
                                             "content": text_parts("input_text", A, B)}]})
        for other in (msg, resp):
            ok, why = s.same_prompt(parts, other)
            assert ok, (family, other[0], why)
        # same-surface control: the separator the template does not write is visible on Messages
        sep = "\n" if family in BARE else ""
        ok, why = s.same_prompt(msg, ("/v1/messages", {"messages": [{"role": "user", "content": A + sep + B}]}))
        assert not ok, (family, why)


@pytest.mark.parametrize("family", BARE)
def test_system_blocks_and_tool_results_join_as_chat_does(exe, model, family):
    tools_msg = [{"name": "get_weather", "description": "Weather.", "input_schema": {"type": "object"}}]
    with serve(exe, model, family) as s:
        s = Srv(s)
        ok, why = s.same_prompt(
            chat({"role": "system", "content": text_parts("text", "Be ", "brief.")}, {"role": "user", "content": A}),
            ("/v1/messages", {"system": text_parts("text", "Be ", "brief."),
                              "messages": [{"role": "user", "content": A}]}))
        assert ok, (family, "system", why)
        # a tool result's text blocks, against the same result as one string, on Messages itself (the call's
        # replayed thought block, which Messages does not yet write as chat does, is not this test's question)
        def result(content):
            return ("/v1/messages", {"tools": tools_msg, "messages": [
                {"role": "user", "content": "Weather in Oslo?"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "get_weather",
                                                   "input": {"city": "Oslo"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": content}]}]})
        ok, why = s.same_prompt(result(text_parts("text", '{"temp_c":', " -3}")), result('{"temp_c": -3}'))
        assert ok, (family, "tool_result", why)
        ok, why = s.same_prompt(result(text_parts("text", '{"temp_c":', " -3}")), result('{"temp_c":\n -3}'))
        assert not ok, (family, "tool_result control", why)
