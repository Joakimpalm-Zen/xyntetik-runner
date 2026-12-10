"""Malformed and unsupported request fields must be rejected, never ignored.

This is a project invariant, not a style preference. A request that names a
field the server does not implement, or names one it does implement with a
value it cannot use, must fail with 400. Answering 200 while quietly dropping
the field is the worst outcome available: the caller asked for guaranteed
structure, or a stop sequence, or SSE framing, and got a response that looks
successful without it.

Every case below is verified current behaviour.
"""

import re

import pytest

from harness import ProtocolError

CHAT = {"messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4, "temperature": 0}


# ------------------------------------------------------- response_format
@pytest.mark.parametrize("rf,label,contains", [
    ({"type": "json_schema"}, "json_schema-without-member", "json_schema"),
    ({"type": "json_schema", "json_schema": "nope"}, "json_schema-not-object", "json_schema"),
    ({"type": "json_schema", "json_schema": {"schema": []}}, "schema-not-object", "schema"),
    ({"type": "nonsense"}, "unknown-type", "response_format.type"),
    ({"type": ""}, "empty-type", "response_format.type"),
    ({}, "missing-type", "response_format.type"),
    ({"type": 7}, "non-string-type", "response_format.type"),
    ("json_object", "not-an-object", "response_format"),
    ([], "array", "response_format"),
])
def test_bad_response_format_is_rejected(client, rf, label, contains):
    """A response_format the server cannot honour must 400.

    ``{"type":"json_schema"}`` with no ``json_schema`` member is the headline
    case: it reads as "give me schema-constrained output" and there is no
    schema, so unconstrained 200 would be a silent lie."""
    client.expect_400(dict(CHAT, response_format=rf),
                      name=f"bad-response-format-{label}", contains=contains)


@pytest.mark.parametrize("rf", [{"type": "text"}, {"type": "json_object"}])
def test_supported_response_format_is_accepted(client, rf):
    client.chat(dict(CHAT, max_tokens=16, response_format=rf),
                name=f"good-response-format-{rf['type']}").expect_status(200)


def test_unsupported_schema_construct_is_rejected(client):
    """schema_compile rejects what it cannot enforce rather than approximating
    it — an approximated schema is an unenforced schema."""
    for schema, label in (
            ({"type": "array", "items": {"type": "string"},
              "minItems": 2, "maxItems": 1}, "impossible-bounds"),
            ({"type": []}, "type-is-array"),
            ({"type": "object", "properties": {'bad"key': {"type": "string"}}},
             "escaped-property-key"),
    ):
        client.expect_400(
            dict(CHAT, response_format={"type": "json_schema",
                                        "json_schema": {"schema": schema}}),
            name=f"bad-schema-{label}", contains="schema")


# ----------------------------------------------------- scalar parameters
def test_prompt_token_count_is_not_bounded_by_its_byte_count(client):
    """No byte count bounds a token count: the fixture's vocabulary spells a
    space as three byte-fallback tokens, so a prompt of one-letter words is
    about two tokens per byte. The prompt buffer was sized "bytes plus 16"
    and tok_encode stops silently at its capacity, so such a prompt past the
    context window was cut to fit and answered 200 instead of refused. The
    served context is 1024: 300 words are 599 bytes and about 1200 tokens."""
    prompt = " ".join("a" for _ in range(300))
    r = client.completion({"prompt": prompt, "max_tokens": 1},
                          name="prompt-longer-in-tokens-than-bytes")
    if r.status != 400:
        raise ProtocolError("a prompt past the context window was served",
                            status=r.status, usage=r.json.get("usage") if r.status == 200 else None)
    r = client.completion({"prompt": " ".join("a" for _ in range(60)), "max_tokens": 1},
                          name="prompt-longer-in-tokens-than-bytes-fits")
    r.expect_status(200)
    n = r.usage["prompt_tokens"]
    if n <= 60 * 2 - 1 + 16:
        raise ProtocolError("the prompt's token count was capped by its byte count",
                            prompt_tokens=n)


@pytest.mark.parametrize("field,value,contains", [
    ("stream", "true", "stream"),
    ("stream", 1, "stream"),
    ("stream", [], "stream"),
    ("top_k", 1e300, "top_k"),
    ("temperature", 1e300, "temperature"),
    ("top_p", 2.0, "top_p"),
    ("top_p", -1, "top_p"),
    ("min_p", 5, "min_p"),
    ("keep_alive", 1e300, "keep_alive"),
    ("top_logprobs", 999, "top_logprobs"),
    # Wrong TYPE is rejected for the same reason wrong RANGE is: a value the
    # server cannot use must not be replaced by a default the caller never
    # asked for. Several HTTP layers stringify numbers out of form or
    # env-derived config, so this is the common shape of the mistake.
    ("temperature", "hot", "temperature"),
    # RI-5: each sampling field names ITSELF. These asserted the shared
    # category word "sampling" until 2026-08-29, which told a caller sending
    # several settings nothing about which one was refused.
    ("temperature", "0.7", "temperature"),
    ("top_p", "0.9", "top_p"),
    ("top_k", True, "top_k"),
    ("min_p", [], "min_p"),
    ("repeat_penalty", "1.1", "repeat_penalty"),
    ("seed", "1234", "seed"),
    ("max_tokens", "eight", "max_tokens"),
    ("max_completion_tokens", "eight", "max_tokens"),
    ("keep_alive", "300", "keep_alive"),
    ("top_logprobs", "2", "top_logprobs"),
    ("logprobs", "true", "logprobs"),
    # A fractional value is rejected for being fractional, not for being out
    # of range -- 2.5 is inside every bound top_k has. The message has to say
    # which, or a caller goes looking for a limit they never exceeded, so the
    # substring asserted here is the rule and not just the field name.
    ("top_k", 2.5, "whole number"),
    ("seed", 1.5, "whole number"),
    # This one IS a range rejection: the seed bound is the largest double below
    # 2^64, so 2^64 itself never reaches the uint64_t cast.
    ("seed", 18446744073709551616, "seed"),
    ("max_tokens", 1.5, "max_tokens"),
    ("keep_alive", 1.5, "keep_alive"),
    ("top_logprobs", 1.5, "top_logprobs"),
])
def test_out_of_range_scalar_is_rejected(client, field, value, contains):
    payload = dict(CHAT, **{field: value})
    if field == "top_logprobs":
        payload["logprobs"] = True
    if field == "max_completion_tokens":
        # max_tokens wins when both are present, so the alias is only
        # reachable once the primary name is gone
        payload.pop("max_tokens")
    client.expect_400(payload, name=f"bad-{field}-{value!r}", contains=contains)


@pytest.mark.parametrize("field", ["temperature", "top_p", "min_p", "top_k",
                                   "seed", "repeat_penalty", "max_tokens",
                                   "max_completion_tokens", "keep_alive",
                                   "stop", "logprobs"])
def test_explicit_null_scalar_reads_as_absent(client, field):
    """The boundary of the rule above. Every mainstream OpenAI SDK serialises
    an unset optional field as ``null`` rather than omitting it, so ``null``
    must mean "absent" and take the default. Treating it as a wrong type
    would 400 on ordinary traffic from an unmodified client."""
    r = client.chat(dict(CHAT, **{field: None}), name=f"null-{field}")
    r.expect_status(200)


@pytest.mark.parametrize(("field", "value"), [
    ("n", 2),
    ("frequency_penalty", 0.5),
    ("presence_penalty", -0.5),
    ("logit_bias", {"1": 10}),
    ("user", 7),
])
def test_unsupported_completion_field_semantics_are_rejected(client, field, value):
    client.expect_400(dict(CHAT, **{field: value}), name=f"unsupported-{field}",
                      contains=field)


@pytest.mark.parametrize("field", ["cache_prompt", "prefix_cache"])
def test_cache_controls_require_booleans(client, field):
    client.expect_400(dict(CHAT, **{field: "false"}),
                      name=f"bad-{field}-type", contains=field)


def test_stream_include_usage_requires_a_boolean(client):
    client.expect_400(
        dict(CHAT, stream=True, stream_options={"include_usage": "true"}),
        name="bad-stream-include-usage-type", contains="include_usage")


@pytest.mark.parametrize("value", [-1, 21])
def test_top_logprobs_range_is_rejected(client, value):
    client.expect_400(dict(CHAT, logprobs=True, top_logprobs=value),
                      name=f"top-logprobs-{value}", contains="top_logprobs")


@pytest.mark.parametrize("stop,label", [
    ([1], "non-string-item"),
    ([""], "empty-item"),
    ("", "empty-string"),
    (["a", "b", "c", "d", "e"], "too-many"),
    ({"a": 1}, "object"),
    (7, "number"),
])
def test_malformed_stop_is_rejected(client, stop, label):
    client.expect_400(dict(CHAT, stop=stop), name=f"bad-stop-{label}",
                      contains="stop")


# ----------------------------------------------------------- body/routing
def test_invalid_json_body_is_rejected(client):
    for body, label in (
        (b"{", "truncated"),
        (b"not json", "garbage"),
        (b"[]", "array-not-object"),
        (b"", "empty"),
        (b'{"messages":[],"max_tokens":4,"max_tokens":4096}',
         "duplicate-key"),
        (b'{"messages":[],"model":1,"m\\u006fdel":2}',
         "escaped-duplicate-key"),
    ):
        r = client.post_bytes(f"bad-body-{label}", "/v1/chat/completions", body)
        if r.status == 200:
            raise ProtocolError("invalid JSON body accepted", case=label,
                                body=r.text[:200])
        r.expect_status(400)
        r.expect_error_envelope()


def test_missing_required_fields_are_rejected(client):
    client.expect_400({"max_tokens": 4}, name="chat-no-messages",
                      contains="messages")
    client.expect_400({"messages": []}, name="chat-empty-messages")
    client.expect_400({"messages": [{"role": "user"}]}, name="chat-no-content")
    client.expect_400({"max_tokens": 4}, name="completion-no-prompt",
                      contains="prompt", path="/v1/completions")
    client.expect_400({}, name="embeddings-no-input", contains="input",
                      path="/v1/embeddings")


@pytest.mark.parametrize("message,label,contains", [
    ("plain text", "item-not-object", "messages[0]"),
    ({"content": "hello"}, "missing-role", "role"),
    ({"role": 7, "content": "hello"}, "role-not-string", "role"),
    ({"role": "invented", "content": "hello"}, "unknown-role", "role"),
    ({"role": "user", "content": 12345}, "numeric-content", "content"),
    ({"role": "user", "content": {"text": "hello"}},
     "object-content", "content"),
])
def test_malformed_chat_messages_are_rejected(client, message, label, contains):
    """A malformed history turn must not be defaulted or dropped while the
    remaining conversation is answered. That changes the caller's prompt under
    a successful HTTP status."""
    client.expect_400(
        {"messages": [message, {"role": "user", "content": "retained"}],
         "max_tokens": 4, "temperature": 0},
        name=f"bad-message-{label}", contains=contains)


def test_assistant_payload_does_not_bypass_content_shape_validation(client):
    client.expect_400(
        {"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": 7,
             "reasoning_content": "thought"},
            {"role": "user", "content": "retained"},
        ], "max_tokens": 4, "temperature": 0},
        name="bad-assistant-content-with-reasoning", contains="content")


def test_reasoning_content_must_be_a_string(client):
    client.expect_400(
        {"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok", "reasoning_content": 7},
            {"role": "user", "content": "retained"},
        ], "max_tokens": 4, "temperature": 0},
        name="bad-reasoning-content-type", contains="reasoning_content")


@pytest.mark.parametrize("result,field", [
    ({"role": "tool", "content": "ok", "name": "f", "tool_call_id": 7},
     "tool_call_id"),
    ({"role": "tool", "content": "ok", "name": 7, "tool_call_id": "c1"},
     "name"),
])
def test_tool_result_attribution_fields_must_be_strings(client, result, field):
    client.expect_400(
        {"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "f", "arguments": "{}"},
            }]},
            result,
            {"role": "user", "content": "retained"},
        ], "max_tokens": 4, "temperature": 0},
        name=f"bad-tool-result-{field}", contains=field)


def test_chat_rejects_image_parts_instead_of_answering_text_only(client):
    client.expect_400({
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "text", "text": "describe this image"},
        ]}],
        "max_tokens": 4,
    }, name="chat-image-part", contains="image_url")


def _chat_body(extra):
    """A chat body with a raw JSON fragment spliced in, for values json.dumps
    cannot emit (bare Infinity, overflowing exponents)."""
    return (b'{"messages":[{"role":"user","content":"hi"}],' + extra + b"}")


def test_overflowing_exponent_in_a_sampling_param_is_rejected(client):
    """``1e400`` overflows to infinity. It must never become a sampling
    parameter, whichever guard catches it."""
    r = client.post_bytes("nonfinite-temperature", "/v1/chat/completions",
                          _chat_body(b'"temperature":1e400,"max_tokens":4'))
    if r.status == 200:
        raise ProtocolError("infinite temperature accepted", body=r.text[:200])
    r.expect_status(400)
    r.expect_error_envelope()


def test_overflowing_max_tokens_cannot_run_away(client):
    """``1e400`` overflows to infinity, and an infinite cap is refused, not
    clamped. json.c's number parser rejects it on strtod's ERANGE rather than
    with isfinite(), which -ffast-math lets a compiler fold away (clang 22
    does), and the request's own re-check uses src/fpclass.h, which no
    compiler can fold. So this is a 400 on every build; it used to be
    asserted loosely because a stock build parsed the literal as +inf and
    only the ``v > INT_MAX`` clamp stood between it and the generation loop.
    """
    r = client.post_bytes("nonfinite-max-tokens", "/v1/chat/completions",
                          _chat_body(b'"temperature":0,"max_tokens":1e400'))
    r.expect_status(400)
    r.expect_error_envelope()


def test_max_tokens_above_int_max_is_clamped_not_rejected(client):
    """Finite-but-huge is clamped to the context window (agent clients send
    absurd caps routinely); only non-finite is an error. Pinned because the
    boundary between "clamp" and "reject" is easy to move by accident."""
    r = client.chat(dict(CHAT, max_tokens=1e300), name="max-tokens-huge")
    r.expect_status(200)
    if r.usage["completion_tokens"] >= 1024:
        raise ProtocolError("huge max_tokens was not clamped to the context",
                            generated=r.usage["completion_tokens"])


def test_unknown_route_is_404_not_400(client):
    """Routing errors and validation errors must not be confused: a 400 on an
    unknown path would tell a client its request was malformed."""
    r = client.get("/v1/does-not-exist", name="unknown-route")
    r.expect_status(404)
    r.expect_error_envelope()


def test_error_bodies_are_always_json_envelopes(client, report):
    """Every rejection carries {"error":{"message","type"}}. Clients branch on
    this shape; an HTML or bare-text error page breaks them."""
    r = client.chat(dict(CHAT, response_format={"type": "nope"}),
                    name="error-envelope-fixture")
    r.expect_status(400)
    err = r.expect_error_envelope()
    if not err["message"].strip():
        raise ProtocolError("rejection carried an empty message")
    report.check_fixture("error_envelope", r.json)


def test_extra_unknown_top_level_fields_are_tolerated(client):
    """The other half of the invariant: fields OpenAI clients routinely send
    that runner does not act on (frequency_penalty, user, ...) must NOT 400.
    Rejecting those would break Cline/OpenCode-shaped traffic outright.

    The line is: a field whose *semantics runner cannot honour* is rejected; a
    field that is merely advisory is accepted."""
    r = client.chat(dict(CHAT, frequency_penalty=0, presence_penalty=0,
                         user="conformance", n=1, logit_bias={},
                         parallel_tool_calls=False, tool_choice="auto"),
                    name="advisory-fields")
    r.expect_status(200)


def test_unknown_model_is_rejected_on_single_model_server(client):
    """A single-model server still has a model contract.

    Accepting any request ``model`` value makes client routing mistakes look
    successful. Registry mode already rejects unknown names; single-model mode
    must do the same instead of silently serving the one loaded model.
    """
    r = client.chat(dict(CHAT, model="definitely-not-a-real-model"),
                    name="unknown-model-single")
    r.expect_status(404)
    err = r.expect_error_envelope("unknown model")
    assert err["param"] == "model"
    assert err["code"] == "model_not_found"


@pytest.mark.parametrize(("path", "payload"), [
    ("/v1/chat/completions", dict(CHAT, model=7)),
    ("/v1/completions", {"model": True, "prompt": "hi", "max_tokens": 4}),
    ("/v1/embeddings", {"model": {"name": "local"}, "input": "hi"}),
    ("/v1/responses", {"model": ["local"], "input": "hi",
                        "max_output_tokens": 4}),
    ("/v1/messages", {"model": 7, "max_tokens": 4,
                       "messages": [{"role": "user", "content": "hi"}]}),
])
def test_model_selector_must_be_a_string(client, path, payload):
    """A present model value must never turn into the default model merely
    because its JSON type cannot be read as a string."""
    client.expect_400(payload, name=f"bad-model-type-{path.rsplit('/', 1)[-1]}",
                      contains="model", path=path)


def test_context_overflow_is_a_typed_request_error(client):
    payload = dict(CHAT, messages=[{"role": "user", "content": "hello " * 2000}])
    r = client.chat(payload, name="context-overflow")
    r.expect_status(400)
    err = r.expect_error_envelope("context")
    assert err["param"] == "messages"
    assert err["code"] == "context_length_exceeded"


@pytest.mark.parametrize("path,payload,param,code", [
    ("/v1/completions", {"prompt": "hello " * 400, "max_tokens": 4, "temperature": 0},
     "prompt", "context_length_exceeded"),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hello " * 400}],
                              "max_tokens": 4, "temperature": 0},
     "messages", "context_length_exceeded"),
    ("/v1/messages", {"model": "test", "max_tokens": 4,
                      "messages": [{"role": "user", "content": "hello " * 400}]},
     "messages", "context_length_exceeded"),
    ("/v1/responses", {"model": "test", "max_output_tokens": 4,
                       "input": "hello " * 400},
     "input", "context_length_exceeded"),
    ("/v1/embeddings", {"input": "hello " * 400}, None, None),
    ("/v1/rerank", {"query": "hello", "documents": ["hello " * 400]}, None, None),
])
def test_context_overflow_names_token_count_and_context(client, path, payload, param, code):
    """R19.16.1: context-overflow 400s name both the prompt token count and the context size."""
    r = client.raw(f"overflow-numbers-{path.rsplit('/', 1)[-1]}", "POST", path, payload)
    r.expect_status(400)
    err = r.expect_error_envelope("context")
    if param is not None:
        assert err["param"] == param
    if code is not None:
        assert err["code"] == code
    m = re.search(r"\((\d+) tokens; the context holds (\d+)\)", err["message"])
    assert m is not None, err
    n_tok, n_ctx = int(m.group(1)), int(m.group(2))
    assert n_ctx == 1024 and n_tok > n_ctx, (n_tok, n_ctx, err)


def test_context_equality_refusal_does_not_say_exceeds(client):
    """R19.16.1: a prompt of exactly n_ctx tokens has no room to generate; the
    400 names both equal counts without contradicting itself by saying 'exceeds'."""
    def _count(text):
        body = {"model": "test", "max_tokens": 1,
                "messages": [{"role": "user", "content": text}]}
        toks = client.count_tokens(body, name="count-eq").expect_status(200).json["input_tokens"]
        return toks, body

    lo, hi = 1, 1024
    while lo < hi:
        mid = (lo + hi) // 2
        if _count("a " * mid)[0] < 1024:
            lo = mid + 1
        else:
            hi = mid
    toks, body = _count("a " * lo)
    if toks != 1024:
        toks, body = _count("a " * (lo - 1) + "a")
    assert toks == 1024, toks
    r = client.raw("overflow-equality-messages", "POST", "/v1/messages", body)
    r.expect_status(400)
    err = r.expect_error_envelope("context")
    assert err["param"] == "messages" and err["code"] == "context_length_exceeded"
    assert "(1024 tokens; the context holds 1024)" in err["message"], err
    assert "exceeds" not in err["message"], err


# --------------------------------------------------- accepted-then-ignored
#
# The class this file exists for, found again by a full-tree sweep on
# 2026-08-29. Each of these was answered 200 while the field the caller
# reached for did nothing.

def test_explicit_seed_zero_is_a_seed(client):
    """seed:0 asks for a reproducible run and gets one.

    It was first left unapplied (the engine adopted only a seed above zero,
    so two identical requests diverged) and then refused, because 0 was the
    sampler xorshift64's fixed point. Seeds are mixed before they seed the
    sampler now, and the mix is never 0, so 0 runs like any other seed: two
    identical sampled requests under it agree, and the telemetry reports it."""
    body = dict(CHAT, seed=0, temperature=0.9, max_tokens=12)
    a = client.chat(body, name="seed-zero-a")
    a.expect_status(200)
    b = client.chat(body, name="seed-zero-b")
    b.expect_status(200)
    assert a.json["choices"][0]["message"]["content"] == \
        b.json["choices"][0]["message"]["content"]
    assert a.json["runner_telemetry"]["sampling"]["seed"] == 0


@pytest.mark.parametrize("seed", [2 ** 53, 2 ** 53 + 1, 2 ** 64 - 1],
                         ids=["2^53", "2^53+1", "2^64-1"])
def test_a_seed_runs_as_sent(client, seed):
    """seed is a uint64, and the request must run the one it sent. A double
    holds every integer below 2^53 and not every one above, and the seed was
    read as one: 2**53 + 1 ran, and was reported, as 2**53 (2026-10-16
    review of fork_seed, the same read here), so two seeds the caller told
    apart sampled one stream. Python's json keeps integers exact, so the
    reported seed is the anchor."""
    r = client.chat(dict(CHAT, seed=seed, temperature=0.9), name=f"seed-{seed}")
    r.expect_status(200)
    assert r.json["runner_telemetry"]["sampling"]["seed"] == seed


def test_absent_seed_is_still_accepted(client):
    r = client.raw("seed-absent", "POST", "/v1/chat/completions", CHAT)
    r.expect_status(200)


@pytest.mark.parametrize("path,payload", [
    ("/v1/chat/completions",
     {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
      "tools": [{"type": 7, "function": {"name": "f", "parameters":
                                         {"type": "object", "properties": {}}}}]}),
    ("/v1/responses",
     {"input": "hi", "max_output_tokens": 4,
      "tools": [{"type": 7, "name": "f",
                 "parameters": {"type": "object", "properties": {}}}]}),
    ("/v1/messages",
     {"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}],
      "tools": [{"type": 7, "name": "f",
                 "input_schema": {"type": "object", "properties": {}}}]}),
])
def test_wrong_typed_tool_type_is_rejected(client, path, payload):
    """A non-string tools[].type was read as if it were absent.

    jv_str hands back the default for a wrong type as well as a missing one,
    so `"type": 7` was normalised to "function" and the declaration accepted
    on all three surfaces. Null still reads as absent, as everywhere else."""
    client.expect_400(payload, name=f"tool-type-number{path.replace('/', '-')}",
                      contains="type", path=path)


def test_wrong_typed_tool_description_is_rejected(client):
    """Same normalisation, one field over: the renderers read description with
    a "" default, so a wrong-typed one silently vanished from the prompt."""
    client.expect_400(
        dict(CHAT, tools=[{"type": "function",
                           "function": {"name": "f", "description": 7,
                                        "parameters": {"type": "object",
                                                       "properties": {}}}}]),
        name="tool-description-number", contains="description")


# ------------------------------------------- Responses tool-history shapes
@pytest.mark.parametrize("item,label,contains", [
    ({"type": "function_call_output", "call_id": "c1", "output": 7},
     "output-number", "output"),
    ({"type": "function_call_output", "call_id": "c1", "output": {"a": 1}},
     "output-object", "output"),
    ({"type": "function_call_output", "output": "ok"},
     "missing-call-id", "call_id"),
    ({"type": "function_call_output", "call_id": 7, "output": "ok"},
     "numeric-call-id", "call_id"),
])
def test_malformed_function_call_output_is_rejected(client, item, label, contains):
    """A tool result is only attributable through its call_id, and the item
    schema types `output` as a string. Both were unchecked: a number, a bool
    or an object was JSON-dumped straight into the prompt, and an absent or
    wrongly typed call_id reported for whatever the fallback found."""
    client.expect_400({"input": [{"type": "message", "role": "user",
                                  "content": "hi"}, item],
                       "max_output_tokens": 4},
                      name=f"fco-{label}", contains=contains,
                      path="/v1/responses")


def test_wrong_typed_function_call_name_is_rejected(client):
    """An absent name is deduced from a sole declared tool -- that is the
    documented attribution rule. A wrong-typed one took the same path, so a
    caller's typo came back as a successful call to whatever the one tool
    was."""
    client.expect_400(
        {"input": [{"type": "message", "role": "user", "content": "hi"},
                   {"type": "function_call", "call_id": "c1", "name": 7,
                    "arguments": "{}"}],
         "max_output_tokens": 4,
         "tools": [{"type": "function", "name": "only_one",
                    "parameters": {"type": "object", "properties": {}}}]},
        name="fc-numeric-name", contains="name", path="/v1/responses")


def test_tool_result_after_text_is_rejected(client):
    """Anthropic puts tool_result blocks first in a user message. Because a
    result becomes its own turn here, a message that put text ahead of one was
    silently REORDERED -- result first, text deferred -- and answered 200
    having been rewritten into a different conversation."""
    client.expect_400(
        {"max_tokens": 4,
         "messages": [{"role": "user", "content": "go"},
                      {"role": "assistant", "content": [
                          {"type": "tool_use", "id": "toolu_1",
                           "name": "f", "input": {}}]},
                      {"role": "user", "content": [
                          {"type": "text", "text": "before"},
                          {"type": "tool_result", "tool_use_id": "toolu_1",
                           "content": "done"}]}],
         "tools": [{"name": "f", "input_schema": {"type": "object",
                                                  "properties": {}}}]},
        name="tool-result-after-text", contains="tool_result",
        path="/v1/messages")


@pytest.mark.parametrize("budget", [512, 1.5, "1024"])
def test_thinking_budget_tokens_is_validated(client, budget):
    """budget_tokens was neither checked nor honoured. Runner cannot enforce
    it as a hard cap -- nothing makes a model stop reasoning at a token count
    -- so it stays advisory, and usage.reasoning_tokens reports what the turn
    actually spent. What it must not do is accept a malformed one."""
    client.expect_400(
        {"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}],
         "thinking": {"type": "disabled", "budget_tokens": budget}},
        name=f"thinking-budget-{budget!r}", contains="budget_tokens",
        path="/v1/messages")


def test_thinking_enabled_requires_budget_tokens(client):
    """The API defines budget_tokens as required with type "enabled". The
    code said so in a comment while checking it only when present, so
    {"type":"enabled"} alone was answered 200 (outside review, 2026-09-05)."""
    client.expect_400(
        {"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}],
         "thinking": {"type": "enabled"}},
        name="thinking-enabled-no-budget", contains="budget_tokens",
        path="/v1/messages")


@pytest.mark.parametrize("thinking", [
    {"type": "adaptive", "display": "garbage"},
    {"type": "adaptive", "display": 7},
    {"type": "disabled", "display": "omitted"},
])
def test_thinking_display_matches_the_selected_mode(client, thinking):
    client.expect_400(
        {"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}],
         "thinking": thinking},
        name=f"thinking-display-{thinking['type']}-{thinking['display']!r}",
        contains="display", path="/v1/messages")


@pytest.mark.parametrize("mode", ["adaptive", "disabled"])
def test_thinking_budget_is_only_valid_in_enabled_mode(client, mode):
    client.expect_400(
        {"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}],
         "thinking": {"type": mode, "budget_tokens": 1024}},
        name=f"thinking-budget-{mode}", contains="budget_tokens",
        path="/v1/messages")


@pytest.mark.parametrize("value", [{"type": "url", "url": "https://x"}, "x", 1])
def test_malformed_mcp_servers_is_refused_too(client, value):
    """The MCP refusal looked only at non-empty arrays; an object-shaped or
    scalar mcp_servers was silently ignored and answered 200 although the
    runtime cannot reach an MCP server in any shape."""
    client.expect_400(
        {"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}],
         "mcp_servers": value},
        name=f"mcp-servers-malformed-{type(value).__name__}", contains="mcp",
        path="/v1/messages")


# ------------------------------------------------------- sampling parameters
#
# RI-5: a caller sending several sampling settings at once cannot act on
# "numeric sampling parameter out of range". It names neither the field that
# was rejected nor the rule it broke, so the only way forward is to bisect the
# request. Each field answers for itself, with the structured `param` the
# error envelope already carries.
@pytest.mark.parametrize("field,value", [
    ("temperature", -1),
    ("top_p", 1.5),
    ("top_p", -0.1),
    ("min_p", 2),
    ("top_k", -1),
    ("repeat_penalty", 0),
])
def test_out_of_range_sampling_names_its_field(client, field, value):
    """The rejection names the offending field, not the category."""
    client.expect_400(dict(CHAT, **{field: value}),
                      name=f"sampling-range-{field}-{value}",
                      contains=field)


@pytest.mark.parametrize("field", [
    "temperature", "top_p", "min_p", "top_k", "repeat_penalty", "seed",
])
def test_wrong_typed_sampling_names_its_field(client, field):
    """A string where a number belongs is a different fault from a bad
    value, and it names the same field."""
    client.expect_400(dict(CHAT, **{field: "nope"}),
                      name=f"sampling-type-{field}",
                      contains=field)


@pytest.mark.parametrize("field", ["top_k", "seed"])
def test_fractional_integer_sampling_names_its_field(client, field):
    """top_k and seed are integer engine state. 2.5 is inside every bound
    they have, so the older shared message sent callers hunting for a limit
    they never exceeded; each names itself now."""
    client.expect_400(dict(CHAT, **{field: 2.5}),
                      name=f"sampling-whole-{field}",
                      contains=field)


def test_out_of_range_stop_token_id_is_rejected_without_undefined_behaviour(client, server):
    """``stop_token_ids`` is validated per element. The whole-number check used
    to be spelled ``v != (double)(long long)v``, which converts the value to
    ``long long`` BEFORE the vocabulary bound is applied: for 1e300 that
    conversion is undefined behaviour (UBSan: "outside the range of
    representable values of type 'long long'"). arm64 saturates and x86
    yields LLONG_MIN, so the answer happened to be 400 on both, but a
    request field must never reach undefined territory. The sanitized
    conformance leg runs this suite against ``runner-debug``, so the server
    log is read back: a runtime-error line appended by this request is the
    defect, whatever status came out."""
    log = getattr(server, "log_path", None)
    before = 0
    if log:
        try:
            before = len(open(log, "rb").read())
        except OSError:
            before = 0
    for bad in ([1e300], [-1e300], [4.6e18], [9.3e18]):
        client.expect_400(dict(CHAT, stop_token_ids=bad),
                          name=f"bad-stop-token-ids-{bad[0]!r}",
                          contains="stop_token_ids")
    if log:
        tail = open(log, "rb").read()[before:].decode("utf-8", "replace")
        assert "runtime error" not in tail, tail[:400]


@pytest.mark.parametrize("assistant_turn,label", [
    ({"role": "assistant"}, "absent"),
    ({"role": "assistant", "content": None}, "null"),
    ({"role": "assistant", "content": []}, "empty-array"),
])
def test_empty_assistant_content_forms_match_empty_string(client, assistant_turn, label):
    """R10.35: an assistant turn with no other payload whose content is absent,
    null, or [] is accepted and rendered identically to content: \"\" on both
    /v1/chat/completions and POST /v1/runner/contexts."""
    base_msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "continue"},
    ]
    alt_msgs = [
        {"role": "user", "content": "hi"},
        assistant_turn,
        {"role": "user", "content": "continue"},
    ]
    r_base = client.chat({"messages": base_msgs, "max_tokens": 4, "temperature": 0},
                         name=f"chat-empty-assistant-base-{label}").expect_status(200)
    r_alt = client.chat({"messages": alt_msgs, "max_tokens": 4, "temperature": 0},
                        name=f"chat-empty-assistant-{label}").expect_status(200)
    assert r_alt.json["usage"]["prompt_tokens"] == r_base.json["usage"]["prompt_tokens"], (
        r_base.json["usage"], r_alt.json["usage"])
    assert r_alt.json["choices"][0]["message"]["content"] == r_base.json["choices"][0]["message"]["content"]

    ctx_id = f"r1035-ctx-{label}"
    r_ctx = client.raw(f"contexts-empty-assistant-{label}", "POST",
                       "/v1/runner/contexts", {"id": ctx_id, "messages": alt_msgs})
    r_ctx.expect_status(200)
    client.raw(f"contexts-empty-assistant-del-{label}", "DELETE",
               f"/v1/runner/contexts/{ctx_id}")


@pytest.mark.parametrize("role", ["user", "system", "developer", "tool"])
@pytest.mark.parametrize("bad_msg,label", [
    ({}, "absent"),
    ({"content": None}, "null"),
    ({"content": []}, "empty-array"),
])
def test_non_assistant_empty_content_forms_remain_rejected(client, role, bad_msg, label):
    """R10.35: relaxing absent/null/[] applies only to role=assistant; every
    other role stays 400."""
    msg = dict(bad_msg, role=role)
    if role == "tool":
        msg["name"] = "f"
    client.expect_400(
        {"messages": [msg, {"role": "user", "content": "hi"}],
         "max_tokens": 4, "temperature": 0},
        name=f"chat-non-assistant-{role}-{label}", contains="content")


@pytest.mark.parametrize("bad_content,label", [
    (7, "number"),
    ({"text": "hi"}, "object"),
    (True, "bool"),
])
def test_malformed_assistant_content_types_remain_rejected(client, bad_content, label):
    client.expect_400(
        {"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": bad_content},
            {"role": "user", "content": "continue"},
        ], "max_tokens": 4, "temperature": 0},
        name=f"chat-bad-assistant-content-{label}", contains="content")

