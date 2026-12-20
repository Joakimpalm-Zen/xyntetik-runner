#!/usr/bin/env python3
"""Byte-exact conformance gate: runner's native C chat renderer vs each
family's UPSTREAM jinja chat template.

Runner renders chat templates natively in C instead of executing the model's
jinja template. That is deliberate (no jinja interpreter in the inference
path, and constrained decoding needs the framing as structure rather than as
text), but it means every family can silently DRIFT from its reference and
nothing notices -- goldens written from runner's own output only prove
self-consistency. tests/test_template.c is exactly that kind of golden. This
script supplies the missing oracle.

For each family it:
  1. loads the upstream `chat_template` (HuggingFace tokenizer_config.json /
     chat_template.jinja, or tokenizer.chat_template out of a local GGUF),
  2. renders a fixed conversation matrix through it with transformers-
     compatible jinja semantics (trim_blocks + lstrip_blocks, raise_exception,
     strftime_now, bos_token/eos_token, add_generation_prompt),
  3. renders the SAME matrix through runner's C renderer
     (render_messages_with_tools, via scripts/template-conformance-render.c),
  4. diffs byte-for-byte, and subtracts the deviations runner takes ON PURPOSE
     -- scripts/template-conformance-allowlist.json, every entry carrying a
     written reason and a source citation the harness re-verifies,
  5. subtracts the differences already KNOWN to be bugs --
     scripts/template-conformance-baseline.json, a backlog with per-entry
     status, not permission.

    make template-conformance            run the gate
    make template-conformance-refresh    re-fetch the upstream oracles first
    make template-conformance-baseline   re-record the known-difference backlog

Exit status:
    0   every selected family checked; no new drift; allowlist healthy
    1   NEW drift, drift that CHANGED SHAPE, a fixed-but-still-listed backlog
        entry, an upstream oracle that moved, or a rotted allowlist entry
    2   NOT CHECKED -- jinja2 missing, no compiler, or an oracle that could
        not be obtained. This is never reported as conformance. A gate that
        quietly checks nothing is worse than one that fails.
"""

import argparse
import datetime
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

from gguf_fixture import ks, ku, read_header, write_gguf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
ALLOWLIST = os.path.join(SCRIPTS, "template-conformance-allowlist.json")
BASELINE = os.path.join(SCRIPTS, "template-conformance-baseline.json")
HARMONY_SCRIPT = os.path.join(SCRIPTS, "template-conformance-harmony.py")
HARMONY_FIXTURE = os.path.join(SCRIPTS,
                               "template-conformance-harmony-oracle.json")

EXIT_OK, EXIT_DRIFT, EXIT_NOT_CHECKED = 0, 1, 2


# Conversations a family's own reference template REFUSES to render, so there
# is no oracle to compare against and the case asserts nothing. Declared, not
# discovered: every entry is re-verified on each run (see Family.cannot), so
# one that stops being true is reported as rot rather than quietly skipped.
#
# All five reasons are the template's own raise_exception() text, copied from
# the run that first hit them.
ALTERNATE = ("reference",
             "the template raises: 'Conversation roles must alternate "
             "user/assistant/user/assistant/...'. The family has no rendering "
             "for this conversation at all, so there is nothing to conform to")
ALTERNATE_AFTER_SYS = (
    "reference",
    "the template raises: 'After the optional system message, conversation "
    "roles must alternate user/assistant/user/assistant/...'")
NO_MID_SYSTEM_ROLE = (
    "reference",
    "the template raises 'Invalid message role': a system turn is only a role "
    "this template knows in first position")
TOOL_CALL_ID_9 = (
    "reference",
    "the template raises: 'Tool call IDs should be alphanumeric strings with "
    "length 9!'. The harness's fixture ids are `call_1`/`call_2`, which this "
    "family will not render at all")
LLAMA2_FALLBACK_ALTERNATE = (
    "runner",
    "the runner does not recognise this family's template and falls back to "
    "llama2 markup, whose renderer refuses a conversation that does not "
    "alternate. The fallback IS the finding (R4.22); these three cases "
    "cannot be compared while it stands")
NO_MID_SYSTEM = (
    "reference",
    "the template raises: 'System message must be at the beginning.'")


# --------------------------------------------------------------- families
#
# Where each family's reference template comes from. `hf` reads the model
# repo's tokenizer_config.json (falling back to chat_template.jinja); `gguf`
# reads tokenizer.chat_template straight out of a local GGUF, which is what
# src/template.c cites for the families whose HF repo is gated.

# the Mistral templates' id shape: 9 alphanumeric characters
MISTRAL_CALL_IDS = {"call_1": "callid001", "call_2": "callid002"}
MSYS_ALTERNATE = (
    "reference",
    "the template raises: 'After the optional system message, conversation "
    "roles must alternate user and assistant roles except for tool calls and "
    "results.'")
MSYS_ROLES = (
    "reference",
    "the template reads only messages[0] as a system message and raises on any "
    "later one: 'Only user, assistant and tool roles are supported, got system'")


# OLMo 3 (R4.50.2): its template reads its own function fields, never the OpenAI tool protocol, and renders a tool
# turn as nothing; the server refuses the protocol by name instead of letting the call or its result vanish.
OLMO3_CANNOT = {
    "reasoning-tool-loop": (
        "runner",
        "the case carries OpenAI tool_calls and a tool turn; the olmo3 template has no such protocol (it reads "
        "messages[].functions and .function_calls as strings and an environment role), so runner refuses the "
        "request by name rather than render the turns as nothing"),
}


# Qwen3.8-Flash-Next's own refusals (QWEN38_SWITCH_CASES), its raise_exception() text
QWEN38_SWITCH_CANNOT = {
    "effort-high": ("reference", "the template raises: 'Unexpected reasoning effort high. Supported types are "
                                 "xhigh (default), medium, and low.'"),
    "system-twice": NO_MID_SYSTEM,
}
# The two conversations Qwen3.8-Flash-Next's template refuses that the with-MTP-head set's template renders, and
# Runner renders as that template does (QWEN38_SWITCH_CASES)
QWEN38_FLASH_EXTENSIONS = {
    "developer-turn": (
        "qwen38-flash-next-gguf", "TemplateError: Unexpected message role.",
        "the publisher raises 'Unexpected message role.'; the OpenAI API's developer role is folded into the "
        "system turn, as the with-MTP-head set's template merges a leading developer turn"),
    "no-user-query-tool-loop": (
        "qwen38-flash-next-gguf", "TemplateError: No user query found in messages.",
        "the publisher raises 'No user query found in messages.'; a conversation resumed at a call is rendered "
        "with the last index as its last query, as the with-MTP-head set's template renders it"),
}
# Qwen4-35B-A3B's own refusals (QWEN4_CASES), its raise_exception() text
QWEN4_CANNOT = {
    "effort-medium": ("reference", "the template raises: 'Unexpected reasoning effort medium. Supported efforts "
                                   "are xhigh, high, low and off.'"),
    "think-on-effort-off": ("reference", "the template raises: 'Conflicting thinking settings: "
                                         "enable_thinking=true with reasoning_effort=off.'"),
    "think-off-effort-low": ("reference", "the template raises: 'Conflicting thinking settings: "
                                          "enable_thinking=false with reasoning_effort=low.'"),
    "kwargs-think-on-effort-off": ("reference", "the template raises: 'Conflicting thinking settings: "
                                                "enable_thinking=true with reasoning_effort=off.'"),
}


class Family:
    def __init__(self, runner, source, note="", tool_family=False,
                 thinking_var=None, skip=None, cannot=None,
                 oracle_tool_shape=None, call_ids=None, content_parts=False,
                 reasoning_history=False, reasoning_keys=(), hostile_args=False,
                 developer_role=False, trims_content=False, revision=None,
                 template_sha256=None, selects_itself=False, template_path=None,
                 extra_cases=None, extensions=None, strict_refusals=False, token_oracle=None):
        self.runner = runner            # --chat-template name
        self.source = source            # ("hf", repo) | ("gguf", path)
        # An ("hf", repo) reference pinned to a commit, and the sha256 its
        # template text must have there (R6.147.1.1): read at `revision`, not
        # main, and refused when the bytes differ. None keeps main.
        self.revision = revision
        self.template_sha256 = template_sha256
        # Runner tells this family apart from its siblings by the template's
        # own text (the gemma4 forms, R6.147.1.1): the run asserts that the
        # pinned reference, read as runner reads a GGUF's template, selects
        # this family's name.
        self.selects_itself = selects_itself
        # The file an ("hf", repo) reference reads its template from when it is neither tokenizer_config.json's
        # chat_template nor the top-level chat_template.jinja: Qwen4-35B-A3B publishes its compatibility template
        # as tokenizer-compat/chat_template.jinja and none at the top level.
        self.template_path = template_path
        # The family's own switches beyond the shared matrix: a function of no arguments returning more cases in
        # matrix()'s shape (reasoning efforts, preserve_thinking, result ordering, ...).
        self.extra_cases = extra_cases
        # Cases the publisher's template refuses and Runner renders ON PURPOSE, as {case: (family, why)}: the
        # named family's template (one a published file of the checkpoint carries) intends the conversation, and
        # Runner's render must equal that template's, unmodified. Every run re-verifies all three: the publisher
        # still refuses, Runner still renders, and the two renders agree. Kept apart from `cannot`, the
        # publisher's rejections, which a strict family must refuse too.
        self.extensions = extensions or {}
        # A case the publisher refuses (cannot, "reference") that Runner renders is a finding unless it is
        # declared in `extensions`: the pinned families hold Runner to the publisher's rejections.
        self.strict_refusals = strict_refusals
        # The family's TOKEN reference when it is not its template's text re-encoded: "qwen4-encoder", the
        # publisher's own encoder and tokenizer (scripts/template-conformance-qwen4-encoder.py). Its text and ids
        # are compared with Runner's on every case; where it cannot run, the tokens are NOT CHECKED (never the
        # flat re-encoding, which the template itself says does not reproduce the encoder's ids).
        self.token_oracle = token_oracle
        self.note = note
        self.tool_family = tool_family  # matrix includes the tool rows
        self.thinking_var = thinking_var
        self.skip = skip                # reason this family has no oracle
        # The family's tokenizer (R6.166) is not named here: it is the vocab-only file
        # tests/compatibility/tokenizer-sources.json pins for this family, derived from a pinned
        # published GGUF of the same checkpoint (only a tokenizer from the same family answers the
        # token question; borrowing another's would manufacture agreement from an unrelated vocab).
        # The reference template reads a content part-array itself (LFM2's
        # parse_content joins the text parts with nothing between), so the
        # content-array case hands it the array, not runner's joined string.
        self.content_parts = content_parts
        # The template trims every message's content and its reasoning
        # (`|trim`, python's str.strip()), so the matrix carries padded turns
        # (R2.4.10).
        self.trims_content = trims_content
        # The template replays a thought from the turn's reasoning_content
        # (LFM2: on the last assistant turn only), so the matrix carries
        # assistant turns with reasoning in history.
        self.reasoning_history = reasoning_history
        # The fields the template reads that thought from, in its order, when
        # it reads more than reasoning_content (LFM2.5: `message.thinking or
        # message.reasoning or message.reasoning_content`): each spelling,
        # their precedence and a non-string winner get a case of their own.
        self.reasoning_keys = reasoning_keys
        # The template spells a call's argument values itself (LFM2's
        # format_arg_value), so the matrix carries a call whose values hold
        # quotes, a backslash, a line break, a list with a quoted string, a
        # nested mapping and the three constants.
        self.hostile_args = hostile_args
        # Fixture call ids THIS reference accepts, as {fixture_id: id}: the
        # Mistral templates raise unless a tool call id is 9 alphanumeric
        # characters, so their tool rows use ids of that shape (both sides:
        # the case itself carries them, runner and reference alike).
        self.call_ids = call_ids or {}
        # How THIS reference wants tools handed to it. Runner is always fed the
        # OpenAI wire form, because that is what a client sends; only the
        # ORACLE side is reshaped, and only where the template cannot read the
        # wire form at all. None is the common case (an OpenAI-wrapped
        # tools[] and a MAPPING for tool_call.arguments -- see the call site).
        # "flat-string" is apertus: `render_tools` reads tool.name /
        # tool.description / tool.parameters straight off the item, so an
        # OpenAI-wrapped declaration raises UndefinedError; and its call block
        # is `'{"' + function.name + '": ' + function.arguments + '}'`, a
        # string concatenation that raises TypeError on a mapping. It is the
        # one family that wants the arguments STRING the wire actually carries.
        self.oracle_tool_shape = oracle_tool_shape
        # Cases this family genuinely CANNOT express, with the side that
        # refuses ("reference" = the upstream template raises, "runner" = the
        # server refuses the request) and why. Every entry is re-verified on
        # every run: a declared skip that stops refusing is reported as rot,
        # so this cannot quietly become a place to hide a case.
        self.cannot = cannot or {}
        # The template writes a `developer` message as a turn of its own
        # (template.h tmpl_renders_developer). Only those families get the
        # developer cases: everywhere else Runner folds developer into the
        # system slot, which their templates may spell or reject differently.
        self.developer_role = developer_role


FAMILIES = {
    # OLMo 2 Instruct (R4.50.10): Tulu-style turns, BOS once (written by the template), a newline after system and user
    # turns, the eos after an assistant turn. Runner detected it as zephyr until then (every turn ending with </s>).
    "olmo2": Family(
        "olmo2", ("hf", "allenai/OLMo-2-0425-1B-Instruct"),
        note="OLMo 2 Instruct; publisher revision 48d788eca847d4d7548f375ad03d3c9312f6139e"),
    # Tulu 3's template (R4.50.11): OLMo 2's turns with no BOS written (the tokenizer's, when it adds one) and the
    # FILE'S OWN eos after an assistant turn. Llama-3.1-Tulu-3 8B, 70B and 405B and OLMo-2-0325-32B-Instruct ship it
    # byte for byte; one family per vocabulary, because the eos it spells is the file's: Tulu 3's <|end_of_text|>,
    # OLMo 2's <|endoftext|>. Runner read it as zephyr until then (every turn ending with </s>).
    "tulu3": Family(
        "tulu3", ("hf", "allenai/Llama-3.1-Tulu-3-8B"),
        note="Tulu 3; publisher revision 666943798adbde0b1aff34626007e26986a3c107 (70B cfc1d855, 405B eac9accd: "
             "the same template)"),
    "tulu3-olmo2": Family(
        "tulu3-olmo2", ("hf", "allenai/OLMo-2-0325-32B-Instruct"),
        note="OLMo 2 Instruct 32B, Tulu 3's template; publisher revision 6be039a1d9a088cf7f1b835cf1f570d0eac956f8"),
    "olmo3": Family(
        "olmo3", ("hf", "allenai/Olmo-3-7B-Think"),
        note="OLMo 3 Think native fields; publisher revision d97e442d",
        reasoning_history=True, cannot=OLMO3_CANNOT),
    "olmo3-gguf": Family(
        "olmo3", ("hf-gguf", "unsloth/Olmo-3-7B-Think-GGUF"),
        note="Hub's parsed GGUF chat_template, metadata only; revision 1dcda0d5",
        reasoning_history=True, cannot=OLMO3_CANNOT),
    "inkling2": Family(
        "inkling2", ("hf", "thinkingmachines/Inkling-2-Mini"),
        note="Publisher revision b85c3cfa615fc413cc9af3379f491b963f3b586a",
        tool_family=True, content_parts=True, reasoning_history=True, hostile_args=True,
        developer_role=True,
        cannot={"developer-turn": ("reference", "publisher raises Unknown message role"),
                "developer-mid-history": ("reference", "publisher raises Unknown message role")}),
    "qwen3-coder": Family(
        "qwen3-coder", ("hf", "Qwen/Qwen3-Coder-30B-A3B-Instruct"),
        tool_family=True),
    "chatml": Family(
        "chatml", ("hf", "Qwen/Qwen2.5-7B-Instruct"),
        note="generic ChatML; Qwen2.5 is the concrete checkpoint the repo "
             "tests against (models/Qwen2.5-7B-Instruct-Q4_K_M.gguf)",
        tool_family=True),
    "chatml-think": Family(
        "chatml-think", ("hf", "Qwen/Qwen3-4B"),
        note="src/template.h cites 'Qwen/Qwen3-* tokenizer_config.json'",
        tool_family=True, thinking_var="enable_thinking"),
    # JetBrains Mellum2.1 Thinking: ChatML with Qwen3's think shape and
    # Hermes-JSON tool calls; no empty thought block on a trailing assistant
    # turn. Its own template (4849 bytes, byte-identical to
    # chat_template.jinja in the BF16 repository at 92ddae9f) is the oracle,
    # read from the publisher's GGUF.
    "mellum": Family(
        "mellum",
        ("gguf", "models/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf"),
        note="Mellum2.1-12B-A2.5B-Thinking's own template, read from the "
             "publisher's Q4_K_M",
        tool_family=True, thinking_var="enable_thinking"),
    # MiniCPM5 (openbmb): ChatML with Qwen3's think shape, read by the
    # chatml-think renderer (template_detect finds <|im_start|> and <think>
    # and none of the phrases that name a more specific family). Its own
    # template is the oracle: the tool rows tell whether its XML function
    # calls (<function name=...><param name=...>) are what the renderer
    # writes, which Qwen3's oracle cannot say.
    "minicpm5": Family(
        "minicpm5", ("hf", "openbmb/MiniCPM5-2B"),
        note="openbmb/MiniCPM5-2B chat_template.jinja at f9740005",
        tool_family=True, thinking_var="enable_thinking"),
    # Liquid LFM2 / LFM2.5: ChatML with the declarations as one `List of
    # tools: [...]` line in the system turn, the thought kept on the last
    # assistant turn only, results as their own `tool` turn, and calls as a
    # Python list between two marker tokens. Its own template is the oracle.
    "lfm2": Family(
        "lfm2", ("hf", "LiquidAI/LFM2.5-1.2B-Instruct"),
        note="LiquidAI/LFM2.5-1.2B-Instruct chat_template.jinja at 0f604ada",
        tool_family=True, content_parts=True, reasoning_history=True,
        reasoning_keys=("thinking", "reasoning", "reasoning_content"), hostile_args=True),
    # LFM2.5-8B-A1B: the earlier LFM2.5 template its GGUF carries, with string
    # arguments raw, lists as Python's str(), and the thought read from
    # `thinking` alone and kept on every assistant turn after the last user
    # turn. The GGUF's own template is the oracle (the repository's
    # chat_template.jinja is a later revision the file does not carry).
    "lfm2-8b": Family(
        "lfm2-8b", ("gguf", "models/LFM2.5-8B-A1B-Q4_K_M.gguf"),
        note="the template embedded in LiquidAI/LFM2.5-8B-A1B-GGUF at 49c14831",
        tool_family=True, content_parts=True, reasoning_history=True,
        reasoning_keys=("thinking",), hostile_args=True),
    # LFM2.5-24B-A2B: the 1.2B's template with the thought kept on every
    # assistant turn after the last user turn and the generation prompt
    # opening it. Its own template (the same bytes in its GGUF) is the
    # oracle. Its GGUF's tokenizer metadata (tokens, merges, types, pre, BOS
    # and EOS) is byte-identical to the 8B-A1B's, so either file answers the
    # token question.
    "lfm2-24b": Family(
        "lfm2-24b", ("hf", "LiquidAI/LFM2.5-24B-A2B"),
        note="LiquidAI/LFM2.5-24B-A2B chat_template.jinja at 3fcfdbfa",
        tool_family=True, content_parts=True, reasoning_history=True,
        reasoning_keys=("thinking", "reasoning", "reasoning_content"), hostile_args=True),
    # XiaomiMiMo MiMo-V2.6-Distill-Qwen-9B: ChatML joined with no newlines,
    # a thought block on every assistant turn, a kept `tool` role and
    # Qwen3-Coder's XML written compact. Its own template (byte-identical in
    # the bartowski GGUF) is the oracle.
    "mimo": Family(
        "mimo", ("hf", "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"),
        note="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B chat_template.jinja at 1f09ddcc",
        tool_family=True, thinking_var="enable_thinking"),
    # XHToken Spark X2.6 and X2.5: DeepSeek-style turn tokens with ASCII role
    # tags, an always-written system block and GLM-style <arg_key> calls.
    # The three Spark tokenizer.json files (X2.5-4B, X2.6-4B, X2.6-1.7B) are
    # byte-identical, so either GGUF answers the token question for both.
    "spark": Family(
        "spark", ("hf", "XHToken/Spark-X2.6-4B"),
        note="XHToken/Spark-X2.6-4B chat_template.jinja at d1b5f260",
        tool_family=True, thinking_var="enable_thinking"),
    "spark25": Family(
        "spark25", ("hf", "XHToken/Spark-X2.5-4B"),
        note="XHToken/Spark-X2.5-4B chat_template.jinja at 0bcb3567",
        tool_family=True, thinking_var="enable_thinking"),
    # IFM K2-Horizon: <|ifm|im_start|> turns, a think block on every
    # assistant turn, markdown tool declarations and <ifm|tool_calls> blocks.
    # The oracle is the template the GGUFs carry (the same 43,040 bytes in
    # the 0.9B and the 7B files), which is what Runner serves; the
    # repositories' chat_template.jinja is a later revision.
    "k2-horizon": Family(
        "k2-horizon", ("gguf", "models/K2-Horizon-1B-Q8_0.gguf"),
        note="the template embedded in IFM/K2-Horizon-0.9B-GGUF and "
             "IFM/K2-Horizon-7B-GGUF",
        tool_family=True, thinking_var="enable_thinking"),
    # RecursiveSI flint: GLM-style role tokens with no end-of-turn token,
    # caller text through the template's flint_text filter, tools as a
    # <|system|> turn of their own, Spark's <arg_key> calls.
    "flint": Family(
        "flint", ("hf", "RecursiveSI/flint"),
        note="RecursiveSI/flint chat_template.jinja at 2a247be0",
        tool_family=True, developer_role=True),
    "llama2": Family(
        "llama2", ("hf", "unsloth/llama-2-7b-chat"),
        note="meta-llama/Llama-2-7b-chat-hf is gated (HTTP 401); this mirror "
             "carries the identical Llama-2 template",
        cannot={"consecutive-user": ALTERNATE,
                "consecutive-assistant": ALTERNATE,
                "system-mid-history": ALTERNATE}),
    "llama3": Family(
        "llama3", ("hf", "unsloth/Llama-3.2-3B-Instruct"),
        note="meta-llama/Llama-3.2-3B-Instruct is gated (HTTP 401); this "
             "mirror carries the identical Llama-3.2 template"),
    "zephyr": Family("zephyr", ("hf", "HuggingFaceH4/zephyr-7b-beta")),
    "gemma": Family(
        "gemma", ("gguf", "models/google_gemma-3-4b-it-Q4_K_M.gguf"),
        note="google/gemma-3-4b-it is gated on HF (401); the GGUF the repo "
             "already tests against carries the same tokenizer.chat_template",
        cannot={"consecutive-user": ALTERNATE,
                "consecutive-assistant": ALTERNATE,
                "system-mid-history": ALTERNATE}),
    # e2b-q40.gguf carries NO chat template, so this row was the one family
    # the 2026-09-07 golden pass could not compare at all. Pointed at the
    # E4B file, whose template is the E-series one (18810 bytes, distinct
    # from the mainline's 18683).
    "gemma4": Family(
        "gemma4", ("gguf", "models/e4b-q4km.gguf"),
        note="src/template.h cites 'gemma-4 tokenizer.chat_template (read "
             "from the GGUF)'; byte-identical to google/gemma-4-E2B-it's "
             "chat_template.jinja on HF",
        # The reference DOES define a tool protocol, so the tool rows are
        # generated and compared. Read out of the template itself, not
        # inferred from runner: a declaration is `<|tool>` + the
        # format_function_declaration macro + `<tool|>` inside the leading
        # `<|turn>system` block; a call is
        # `<|tool_call>call:NAME{k:v,...}<tool_call|>`; a result is
        # `<|tool_response>response:NAME{k:v}<tool_response|>` emitted from
        # INSIDE the assistant turn that made the call, by the template's
        # forward-scan over the consecutive `role: tool` messages. Until
        # 2026-08-14 this family was declared without tool_family, so the
        # matrix generated no tool rows at all and the entire tool path was
        # UNMEASURED while the family reported CLEAN.
        tool_family=True,
        thinking_var="enable_thinking", selects_itself=True),
    # The gemma-4 MAINLINE revision (12B, 26B-A4B, 31B; chat_template sha
    # ae53464b, byte-identical across the three). A SECOND gemma4 oracle, not
    # a replacement: gemma4 above stays the E-series (E2B) oracle. The two
    # templates differ token-affecting-ly at exactly one site -- the mainline
    # pre-seeds an empty CLOSED thought block on the thinking-off generation
    # prompt -- so both renders must be checked or that site goes unmeasured.
    # Decision 2026-08-19: keep E2B as the E-series oracle, add this.
    # The gemma-4 tokenizer vocab is byte-identical across every checkpoint
    # (verified: 262144 tokens / 514906 merges share one hash on 12B, 26B-A4B,
    # E2B and E4B), so any of them answers the token question; the pinned
    # tokenizer file (R6.166) is the one tests/compatibility/tokenizer-sources.json
    # names, and the report names it with its sha256.
    "gemma4-mainline": Family(
        "gemma4-mainline",
        ("gguf", "models/gemma-4-12B-it-Q4_K_M.gguf"),
        note="mainline gemma-4 (12B/26B-A4B/31B share chat_template sha "
             "ae53464b); differs from the E-series (gemma4) ONLY by the "
             "pre-seeded empty thought block on the thinking-off generation "
             "prompt",
        tool_family=True,
        thinking_var="enable_thinking", selects_itself=True),
    # NVIDIA's Gemma 4 template for Nemotron 3.5 Bolt E4B (R6.147.1.1): the
    # E-series (gemma4) with an assistant turn's text written BEFORE its tool
    # calls, and the turn left open after the tool responses (the publisher's
    # fix of 2026-11-16). The reference is the publisher's own
    # chat_template.jinja at the commit that carries the fix, pinned by its
    # sha256: the GGUFs it published on 2026-12-04 (f42033d1) embed it byte
    # for byte; the ones before carry the pre-fix template (35b7d064), which
    # Runner does not reproduce.
    "gemma4-bolt": Family(
        "gemma4-bolt", ("hf", "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"),
        revision="45cdd367821cb229f1484dfa665954f738f710dc",
        template_sha256="eb6e372b1e1dbdb3782d3c264a292afb446df162d3afaed6a8d7052c570fb571",
        note="the publisher's chat_template.jinja at 45cdd367 (the GGUF at "
             "f42033d1 embeds it byte for byte); conversational_mode, a spoken "
             "system line the template adds only when asked, is not a Runner "
             "request field and is not rendered",
        tool_family=True,
        thinking_var="enable_thinking", selects_itself=True),
    "mistral": Family("mistral", ("hf", "mistralai/Mistral-7B-Instruct-v0.3"),
                      tool_family=True, call_ids=MISTRAL_CALL_IDS,
                      cannot={"consecutive-user": ALTERNATE_AFTER_SYS,
                              "consecutive-assistant": ALTERNATE_AFTER_SYS,
                              "system-mid-history": ALTERNATE_AFTER_SYS}),
    "phi3": Family("phi3", ("hf", "microsoft/Phi-3.5-mini-instruct")),
    "apertus": Family(
        "apertus", ("hf", "swiss-ai/Apertus-8B-Instruct-2509"),
        note="tests/test_template.c cites this repo's chat_template.jinja",
        # The reference DOES define a tool protocol, read out of the template
        # itself: a declaration is the `render_tools` TypeScript block inside
        # the developer turn (`'Tool Capabilities:\n' + render_tools(tools)`,
        # where no tools gives the literal `Tool Capabilities: disabled`); a
        # call is `<|tools_prefix|>[{"NAME": ARGS}]<|tools_suffix|>`; a result
        # has NO token of its own -- it is the raw output text inside a `[`,`]`
        # list appended to the still-open assistant turn. Declared without
        # tool_family until 2026-08-14, so none of it had been compared.
        tool_family=True, oracle_tool_shape="flat-string",
        cannot={"system-mid-history": NO_MID_SYSTEM_ROLE}),
    # Apertus v1.5 8B (R4.38.1): the text-only extraction's GGUFs embed
    # swiss-ai/Apertus-v1.5-8B's chat_template.jinja at 1519de0a byte for byte
    # (16,614 bytes, sha256 d23af285): 2509's with its own default system
    # message, tool outputs between <|tool_output_start|> and
    # <|tool_output_end|> (the apertus15 renderer), OpenAI-wrapped
    # declarations and calls, and media content parts.
    "apertus15": Family(
        "apertus15", ("gguf", "models/apertus-v1.5-8b-text-q8_0.gguf"),
        note="the template embedded in andreasmartin/apertus-v1.5-8b-text-Q8_0-GGUF at 2028c318, "
             "byte-identical to swiss-ai/Apertus-v1.5-8B's chat_template.jinja at 1519de0a",
        tool_family=True, thinking_var="enable_thinking", reasoning_history=True,
        cannot={"system-mid-history": NO_MID_SYSTEM_ROLE}),
    "ornith": Family(
        "ornith", ("hf", "ornith-ai/Ornith-1.0-9B"),
        note="docs/ornith-reference.md names the model; the -GGUF repo is the "
             "same checkpoint", tool_family=True, hostile_args=True,
        thinking_var="enable_thinking",
        trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    # Ornith-1.5-35B-A3B (qwen35moe, R4.27.3): ornith-ai's GGUF carries its
    # own template (7,828 bytes, sha256 f55f5293), 1.0's with qwen36's
    # argument rule and the first two system or developer messages merged;
    # the repository's chat_template.jinja lacks the merge, and its
    # tokenizer_config.json still holds Qwen3.6's. The file's own is the
    # oracle, as for lfm2-8b. It drops a mid-history system or developer turn
    # silently, which the ornith renderer refuses.
    "ornith15-35b-a3b": Family(
        "ornith", ("gguf", "models/Ornith-1.5-35B-Q8_0.gguf"),
        note="the template embedded in ornith-ai/Ornith-1.5-35B-A3B-GGUF at 12393612 "
             "(Q8_0 and Q4_K_M byte-identical)",
        tool_family=True, hostile_args=True, developer_role=True,
        thinking_var="enable_thinking",
        trims_content=True,
        cannot={c: ("runner", "the ornith renderer refuses a system or "
                    "developer turn after history has started; this file's "
                    "template renders the conversation without it (drops it "
                    "silently)")
                for c in ("system-mid-history", "developer-mid-history")}),
    "qwen38": Family(
        "qwen38", ("hf", "Qwen/Qwen3.8-27B"),
        note="Qwen 3.8's own template: reasoning-effort preamble, preserved "
             "thinking, function-XML tools; docs/granite-42-qwen38-cert-"
             "2026-09-06.md",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking",
        content_parts=True, trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    # Qwen3.8-Flash-Next (qwen4exp), pinned: the publisher's chat_template.jinja at de4b8e4d (its
    # tokenizer_config.json carries the same text). Runner reads it as qwen38: it is Qwen 3.8-27B's template less
    # the assistant-mask markers, so the two render alike, and its own switches (reasoning_effort,
    # preserve_thinking, the no-user-query and role refusals) get cases of their own (QWEN38_SWITCH_CASES). The
    # with-MTP-head GGUF set carries a template of its own (merged leading system and developer turns, 'high'
    # read as 'xhigh', no no-user-query refusal, string arguments refused): not the publisher's, so not the oracle.
    "qwen38-flash-next": Family(
        "qwen38", ("hf", "Qwen/Qwen3.8-Flash-Next"),
        revision="de4b8e4d43b917e7706784d8bb445c9af86a3540",
        template_sha256="c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
        selects_itself=True,
        note="Qwen/Qwen3.8-Flash-Next chat_template.jinja at de4b8e4d, the text of its tokenizer_config.json's "
             "chat_template",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking", reasoning_history=True,
        content_parts=True, trims_content=True,
        extra_cases=lambda: qwen38_switch_cases(), extensions=QWEN38_FLASH_EXTENSIONS, strict_refusals=True,
        cannot={"system-mid-history": NO_MID_SYSTEM, **QWEN38_SWITCH_CANNOT}),
    # Qwen4-35B-A3B (qwen4exp), pinned: the publisher's compatibility template, tokenizer-compat/chat_template.jinja
    # at e45bb952 (published with CRLF line ends; the pin is of the text transformers reads, LF, which the GGUFs
    # of ISTA-DASLab, bartowski and the recovered files carry byte for byte). Runner renders the publisher's
    # encoder (encoding_qwen4.py), which that template says it reproduces except where its header lists an
    # omission; each switch the template reads has cases of its own (QWEN4_CASES).
    "qwen4": Family(
        "qwen4", ("hf", "Qwen/Qwen4-35B-A3B"),
        template_path="tokenizer-compat/chat_template.jinja",
        revision="e45bb9529f2e6c3f4c2c91984926a3e1619f296d",
        template_sha256="fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f",
        selects_itself=True,
        note="Qwen/Qwen4-35B-A3B tokenizer-compat/chat_template.jinja at e45bb952",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking", developer_role=True,
        content_parts=True, trims_content=True, reasoning_history=True,
        reasoning_keys=("reasoning_content", "reasoning"),
        extra_cases=lambda: qwen4_cases(), cannot=QWEN4_CANNOT, strict_refusals=True, token_oracle="qwen4-encoder"),
    # The templates the GGUFs carry where they are not the publisher's, each against Runner as a SECONDARY
    # reference: the publisher's (qwen38-flash-next, qwen4) is the oracle, and these show where a file's own
    # template departs from it and what Runner does there. The with-MTP-head Flash Next set embeds a template with
    # changes of its own (leading system and developer turns merged, 'high' read as 'xhigh', no no-user-query
    # refusal, JSON-string arguments and nameless calls refused); unsloth's Qwen4 files (UD-IQ2_S at 252c8a4e,
    # UD-Q8_K_XL at 3260a77d: one template) move the assistant-mask boundary and render the publisher's text.
    "qwen38-flash-next-gguf": Family(
        "qwen38", ("gguf", "models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf"),
        template_sha256="12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce", selects_itself=True,
        note="the template embedded in the with-MTP-head Qwen3.8-Flash-Next set at edf4496e (secondary)",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking", reasoning_history=True,
        content_parts=True, trims_content=True,
        extra_cases=lambda: qwen38_switch_cases(),
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    "qwen4-unsloth-gguf": Family(
        "qwen4", ("gguf", "models/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf"),
        template_sha256="50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78", selects_itself=True,
        note="the template embedded in unsloth/Qwen4-35B-A3B-GGUF at 252c8a4e (secondary)",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking", developer_role=True,
        content_parts=True, trims_content=True, reasoning_history=True,
        reasoning_keys=("reasoning_content", "reasoning"),
        extra_cases=lambda: qwen4_cases(), cannot=QWEN4_CANNOT, token_oracle="qwen4-encoder"),
    "granite42": Family(
        "granite42", ("hf", "ibm-granite/granite-4.2-3b"),
        note="ornith's declaration text and call syntax under granite 4.2's "
             "own renderer; docs/granite-42-qwen38-cert-2026-09-06.md",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking"),
    # The publisher added the JSON schema to the system turn in 1297fd7d.
    "muse": Family(
        "muse", ("hf", "meta-models/Muse-Glimmer-30B"),
        revision="1b461a261934254dc8f8a1cdce71687c72498b50",
        template_sha256="a76e17585a2ec4f00a4a398a17c9cdf9b9d8a870d5939e21c7ea0b234b92df99",
        selects_itself=True,
        note="src/template.c cites 'the model's OWN tokenizer.chat_template, "
             "read from the official meta-models GGUF'; the publisher's chat_template.jinja at 1b461a26",
        tool_family=True),
    # Kvist keeps the older Muse template from a4e59da5 on all four GGUFs.
    "kvist": Family(
        "muse", ("hf", "Joakimpalm-Zen/Xyntetik-Kvist-14B"),
        revision="663e38461e7da153a02b6c605eeca13c7ae3295b",
        template_sha256="cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678",
        selects_itself=True,
        note="Joakimpalm-Zen/Xyntetik-Kvist-14B chat_template.jinja at 663e3846 (Muse-Glimmer-30B's at a4e59da5)",
        tool_family=True),
    # Muse-Glimmer-1.5: the publisher's chat_template.jinja, which Meta's INT4-Q4_K and Unsloth's UD-Q5_K_XL and Q8_0
    # GGUFs carry byte for byte. Its own reasoning_effort, dates, escaping, namespace and deferred tools and
    # commentary recipient, each with a case of its own below (MUSE15_CASES).
    "muse15": Family(
        "muse15", ("hf", "meta-models/Muse-Glimmer-1.5-30B"),
        revision="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        template_sha256="ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
        selects_itself=True,
        note="Muse-Glimmer-1.5's own template; publisher revision 4bc2b405",
        tool_family=True, content_parts=True, reasoning_history=True,
        reasoning_keys=("reasoning_content", "reasoning"), hostile_args=True,
        developer_role=True,
        cannot={
            "reasoning-field-nonstring": (
                "runner",
                "the template prints a non-string reasoning value as Python's repr of it "
                "(\"['not', 'text']\"); Runner refuses the message rather than invent that spelling"),
            "effort-max": (
                "reference",
                "the template raises: 'Unsupported reasoning_effort: max. Expected one of: low, "
                "medium, high, xhigh.'"),
        }),
    # ---- the golden pass, R6.7 (2026-09-07): every admitted family's own
    # publisher template, or the template embedded in the pinned file where
    # the publisher page is gated. The runner name is what template_detect
    # picks for that file (`--tool-info` names it), so a drifting row here
    # is the renderer the model is actually served with.
    "trinity": Family(
        "trinity", ("hf", "arcee-ai/Trinity-Nano-Preview"),
        note="afmoe; ChatML with its own tools section, no default system, "
             "and a blank line after each assistant header and turn",
        tool_family=True),
    "smollm2": Family(
        "chatml", ("hf", "HuggingFaceTB/SmolLM2-135M-Instruct"),
        note="the smollm pre-tokenizer family; plain ChatML"),
    "stablelm2": Family(
        "chatml", ("hf", "stabilityai/stablelm-2-1_6b-chat"),
        note="the stablelm2 pre-tokenizer family; ChatML with a default system turn"),
    "hermes4": Family(
        "hermes4", ("hf", "NousResearch/Hermes-4-14B"),
        note="ChatML with its own system turn and tools preamble; reasoning "
             "is asked for through the system prompt (`thinking`)",
        tool_family=True, thinking_var="thinking"),
    "phi4mini": Family(
        "phi4", ("hf", "microsoft/Phi-4-mini-instruct"),
        note="phi3's tags with no newlines. No tool rows: the template "
             "reads a declaration only from a `tools` STRING on the system "
             "message, ignores the `tools` argument a client's request "
             "becomes, and writes an assistant turn's content alone, so its "
             "render of a tool conversation is the conversation with the "
             "tools and the calls deleted. That is nothing to conform to; "
             "the runner declares the tools through its generic envelope"),
    "granite40h": Family(
        "granite4", ("hf", "ibm-granite/granite-4.0-h-small"),
        note="granitehybrid; the 4.0 template with its tools section",
        tool_family=True),
    "qwen35-4b": Family(
        "qwen35", ("hf", "Qwen/Qwen3.5-4B"),
        note="ornith's template with the thought block kept only on the "
             "assistant turns after the last user query",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking",
        trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    "qwen35-0.8b": Family(
        "qwen35-nothink", ("hf", "Qwen/Qwen3.5-0.8B"),
        note="the small Qwen 3.5 defaults thinking OFF in its template",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking",
        trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    # MiniCPM-V 4.7 (qwen35moe, R4.27.6): openbmb's GGUF repository at
    # cf943fbe ships two sets with byte-identical weights. The thinking/ files
    # carry the repository's chat_template.jinja at 98e79ba9 (7,249 bytes,
    # sha256 49c37bcc), Qwen 3.5-0.8B's with a thought block on every
    # assistant turn and its content parts joined with '\n'; the root files
    # carry it with the generation prompt's thinking test replaced by a
    # comment (5aaa30dc), so the block is always closed. Each file's own
    # template is the oracle, the root Q4_K_M's tokenizer for both (one
    # tokenizer, one set of weights).
    "minicpmv47": Family(
        "minicpmv", ("gguf", "models/MiniCPM-V-4_7-35B-A3B-Q4_K_M-thinking.gguf"),
        note="the template embedded in openbmb/MiniCPM-V-4.7-35B-A3B-gguf's thinking/ "
             "files at cf943fbe, byte-identical to the repository's chat_template.jinja",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking",
        content_parts=True, reasoning_history=True, trims_content=True,
        extra_cases=lambda: text_part_cases(),
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    "minicpmv47-fixed": Family(
        "minicpmv-fixed", ("gguf", "models/MiniCPM-V-4_7-35B-A3B-Q8_0.gguf"),
        note="the template embedded in openbmb/MiniCPM-V-4.7-35B-A3B-gguf's root files "
             "at cf943fbe: thinking fixed off",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking",
        content_parts=True, reasoning_history=True, trims_content=True,
        extra_cases=lambda: text_part_cases(),
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    # Cloudflare Clef-Flash (clef, on Qwen3.5-9B): the template embedded in
    # the pinned ggml-org Q4_K_M, byte-identical to chat_template.jinja in
    # Cloudflare/clef-flash at f0b7d3cd and to Qwen3.5-9B's (7756 bytes).
    "clef-flash": Family(
        "qwen35", ("gguf", "models/Clef-Flash-Q4_K_M.gguf"),
        note="Clef-Flash's own template, read from the pinned Q4_K_M; the "
             "chat path of a decision model, served on its qwen35 backbone",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking",
        trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    # Qwen3.6-35B-A3B (qwen35moe): Qwen 3.5's template with two changes, a
    # preserve_thinking switch (undefined by default, so the thought stays
    # only after the last user query) and tool-call arguments that are not
    # strings written as JSON (3.5 writes a boolean or null through Python's
    # str()). bartowski's Q4_K_M carries these bytes exactly.
    "qwen36-35b-a3b": Family(
        "qwen36", ("hf", "Qwen/Qwen3.6-35B-A3B"),
        note="Qwen/Qwen3.6-35B-A3B chat_template.jinja at 995ad96e, "
             "byte-identical in bartowski's GGUF at 5c2410d7",
        tool_family=True, thinking_var="enable_thinking", hostile_args=True,
        trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    # Qwen3.6-27B (dense): the same template bytes as the 35B-A3B's (sha256
    # e84f32a2 at Qwen/Qwen3.6-27B 6a9e13bd), its own tokenizer; the R4.29
    # gate ran this family lab-locally (23 of 23 conformant, 23 of 23
    # token-identical) and the registration is committed so the record's
    # command reproduces.
    "qwen36-27b": Family(
        "qwen36", ("hf", "Qwen/Qwen3.6-27B"),
        note="Qwen/Qwen3.6-27B chat_template.jinja at 6a9e13bd, "
             "byte-identical in ggml-org's GGUF at 1132d039",
        tool_family=True, thinking_var="enable_thinking", hostile_args=True,
        trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    # empero-ai's Qwen3.8-35B-A3B-Distill (qwen35moe, R4.27.1), a finetune of
    # Qwen3.6-35B-A3B: its GGUF carries Qwen3.6-35B-A3B's template byte for
    # byte (7,764 bytes, sha256 e84f32a2), as does empero-ai's
    # chat_template.jinja. The file's own is the oracle, as for Ornith 1.5;
    # its tokenizer reads with the qwen2 split (R4.27.5).
    "empero-qwen38-35b-a3b-distill": Family(
        "qwen36", ("gguf", "models/Qwen3.8-35B-A3B-Q6_K.gguf"),
        note="the template embedded in empero-ai/Qwen3.8-35B-A3B-Distill-GGUF at "
             "b1f9d1dc, byte-identical to empero-ai's chat_template.jinja at bcc2dbe2",
        tool_family=True, thinking_var="enable_thinking", hostile_args=True,
        trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    # InternScience's Sage-A1.5 (qwen35moe, R4.27.7), built on Qwen3.6-35B-A3B and
    # InternScience's Agents-A1: its GGUF embeds its chat_template.jinja at
    # 0e3205cf byte for byte (9,025 bytes, sha256 0080393e), Qwen3.6-35B-A3B's
    # with a `verification` switch that is off unless a request turns it on.
    # The file's own template is the oracle; Runner picks qwen36 for it.
    "sage-a1.5-qwen35moe": Family(
        "qwen36", ("gguf", "models/Sage-A1.5-Q6_K.gguf"),
        note="the template embedded in InternScience's Sage-A1.5 GGUF files, "
             "byte-identical to InternScience/Sage-A1.5's chat_template.jinja at 0e3205cf",
        tool_family=True, thinking_var="enable_thinking", hostile_args=True,
        trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    # Accio-Lab's occamy-1.0 (qwen35moe, R4.27.7), a finetune of
    # Qwen3.6-35B-A3B: its GGUF carries Qwen3.6-35B-A3B's template byte for
    # byte (7,764 bytes, sha256 e84f32a2), as does Accio-Lab's
    # chat_template.jinja at 72ca9603; its header labels the qwen2 split.
    "occamy-1.0-qwen35moe": Family(
        "qwen36", ("gguf", "models/occamy-1.0-Q4_K_M.gguf"),
        note="the template embedded in Accio-Lab/occamy-1.0-GGUF at 15027de4, "
             "byte-identical to Accio-Lab/occamy-1.0's chat_template.jinja at 72ca9603",
        tool_family=True, thinking_var="enable_thinking", hostile_args=True,
        trims_content=True,
        cannot={"system-mid-history": NO_MID_SYSTEM}),
    "deepseek2": Family(
        "deepseek2", ("hf", "deepseek-ai/DeepSeek-V2-Lite-Chat"),
        note="DeepSeek-V2-Lite-Chat's chat_template (tokenizer_config.json), "
             "byte-identical in mradermacher's GGUF at 9ee9f1f8 (R4.4.5)"),
    "lucie": Family(
        "llama3", ("hf", "OpenLLM-France/Lucie-7B-Instruct-v1.1"),
        note="llama3 framing with a leading bos and trimmed content"),
    "mistral-nemo": Family(
        "mistral-nemo", ("hf", "mistralai/Mistral-Nemo-Instruct-2407"),
        note="the publisher's current template, which the runner detects as "
             "mistral-nemo; the pinned GGUF embeds an OLDER template that "
             "detects as the v0.3 form (an artifact-freshness matter, R4.22.7)",
        tool_family=True, call_ids=MISTRAL_CALL_IDS,
        cannot={"consecutive-user": ALTERNATE_AFTER_SYS,
                "consecutive-assistant": ALTERNATE_AFTER_SYS,
                "system-mid-history": ALTERNATE_AFTER_SYS}),
    # mistral3 (Ministral 3 2512): the [SYSTEM_PROMPT] form. The oracle is the
    # template its GGUF embeds (7,753 bytes), which is what Runner serves; the
    # repository's chat_template.jinja is a later revision (it merges
    # consecutive turns and admits system turns anywhere).
    "mistral-sys": Family(
        "mistral-sys", ("gguf", "models/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"),
        note="the template embedded in mistralai/Ministral-3-3B-Instruct-2512-GGUF "
             "at eb599d40",
        tool_family=True,
        cannot={"consecutive-user": MSYS_ALTERNATE,
                "consecutive-assistant": MSYS_ALTERNATE,
                "system-mid-history": MSYS_ROLES}),
    "mistral-file": Family(
        "mistral-v1", ("gguf", "models/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf"),
        note="the template EMBEDDED in the pinned v0.3 file, written in the "
             "v0.1 form; runner now detects the file as v0.3 by its "
             "vocabulary (R4.22.7), and this row keeps the v0.1 renderer "
             "checked against a real v0.1-form template; the hf row above is "
             "the publisher's current template",
        cannot={"consecutive-user": ALTERNATE,
                "consecutive-assistant": ALTERNATE,
                "system-mid-history": ALTERNATE,
                "system+user+gen": ALTERNATE,
                "system+multiturn+gen": ALTERNATE,
                "content-array": ALTERNATE,
                "empty-user-content": ALTERNATE,
                "unicode-emoji": ALTERNATE,
                "long-content": ALTERNATE}),
    "nemotron-nano": Family(
        "nemotron", ("hf", "nvidia/NVIDIA-Nemotron-Nano-9B-v2"),
        note="its own SPECIAL_10/11/12 framing; tools still ride the "
             "generic envelope, so the tool cases stay in the backlog "
             "(R2.4.4). No thinking variable: the template's switch is "
             "`/think` and `/no_think` in the text (tests/test_template.c), "
             "and it reads no keyword, so a think-off row would compare the "
             "runner honouring the request against a reference that never "
             "saw it",
        tool_family=True),
    "nemotron-lightning": Family(
        "nemotron35", ("gguf", "models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf"),
        note="granite 4.2's template with Qwen3-Coder's nested-XML tool "
             "declarations; served as granite42 until 2026-10-09 (R4.22.5), "
             "when its four tool cases drifted at the declarations",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking"),
    # NVIDIA Nemotron 3 Nano 30B-A3B (nemotron_h_moe, R4.27.4.1): the template
    # in ggml-org's conversion (fe801509) is the publisher's chat_template.jinja
    # at bf77c317 byte for byte (10,504 bytes, sha256 ab7813c3), under the
    # renderer Runner picks for it
    "nemotron3-nano": Family(
        "nemotron35", ("gguf", "models/NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf"),
        note="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 chat_template.jinja at "
             "bf77c317, byte-identical in ggml-org's GGUF at fe801509",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking"),
    # NVIDIA Nemotron 3.5 Super-VL 120B-A12B (nemotron_h_moe with LatentMoE,
    # R4.27.4.4): the template in ggml-org's conversion (99144d1d) is the
    # publisher's chat_template.jinja at fb0ee0bc byte for byte (12,927 bytes,
    # sha256 1369e90b), under the renderer Runner picks for it
    "nemotron35-super": Family(
        "nemotron35", ("gguf", "models/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf"),
        note="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 chat_template.jinja "
             "at fb0ee0bc, byte-identical in ggml-org's GGUF at 99144d1d",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking"),
    # NVIDIA Nemotron 3.5 Bolt 74B-A9B (nemotron_h_moe with LatentMoE and
    # per-layer experts, R4.27.4.4 S2): the template in NVIDIA's own 24GB GGUF
    # (e0fecb69) is the publisher's chat_template.jinja at e09a4ced byte for
    # byte (12,514 bytes, sha256 6521afc7), under the renderer Runner picks for it
    "nemotron35-bolt": Family(
        "nemotron35", ("gguf", "models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"),
        note="nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16 chat_template.jinja "
             "at e09a4ced, byte-identical in NVIDIA's 24GB GGUF at e0fecb69",
        tool_family=True, hostile_args=True, thinking_var="enable_thinking"),
    "eurollm": Family(
        "chatml", ("gguf", "models/EuroLLM-9B-Instruct-Q4_K_M.gguf"),
        note="publisher page gated; the file's embedded template"),
    "granite": Family(
        "granite4", ("gguf", "models/granite-4.1-8b-Q4_0.gguf"),
        note="src/template.c cites 'the model's OWN tokenizer.chat_template'; "
             "the ibm-granite HF repo is gated (401)"),
    # The one family whose oracle is NOT its jinja. gpt-oss's wire format is
    # defined by the openai-harmony library and its docs/format.md; the jinja
    # in the GGUF is a reimplementation of that spec with gaps it cannot
    # close (it has no content_type field, so it can never emit
    # <|constrain|>). Comparing runner against the reimplementation reported
    # runner as drifted in three places where runner matches the spec.
    # scripts/template-conformance-harmony.py holds the mapping and the
    # evidence.
    "harmony": Family(
        "harmony", ("harmony", "openai-harmony"),
        note="the openai-harmony library (docs/format.md + encoding.rs) is "
             "the protocol's reference implementation; the GGUF's jinja is a "
             "lossy reimplementation of it",
        tool_family=True),
    "raw": Family("raw", None,
                  skip="TMPL_RAW is runner's own no-framing mode: it "
                       "concatenates message contents and has no upstream "
                       "template to conform to."),
}

# Exercise actual arrays in families whose publishers concatenate adjacent text parts.
# MiniCPM-V keeps a newline and runs the same cases as a control.
for _name in ("qwen35-4b", "qwen35-0.8b", "clef-flash", "qwen36-35b-a3b", "qwen36-27b",
              "empero-qwen38-35b-a3b-distill", "sage-a1.5-qwen35moe", "occamy-1.0-qwen35moe", "mellum"):
    FAMILIES[_name].content_parts = True
    FAMILIES[_name].extra_cases = lambda: text_part_cases()

# The GGUF-sourced families need a multi-GB local model to FETCH their oracle
# (after that the cached .jinja is enough). Anywhere without models/ -- CI,
# a fresh clone -- only this subset is checkable, and asking for the rest
# would make the gate red for a reason that has nothing to do with drift.
NETWORK_ONLY = tuple(n for n, f in FAMILIES.items()
                     if f.source and f.source[0] in ("hf", "hf-gguf"))



# ------------------------------------------------------------- the matrix

SYS = "You are a helpful assistant."
U1 = "What color is the sky?"
A1 = "Blue, because of Rayleigh scattering."
U2 = "And at sunset?"

# Non-ASCII that exercises more than "the encoder passes bytes through": a
# combining mark, an astral-plane emoji, a ZWJ sequence that must not be split,
# RTL text, CJK, and the two characters a careless JSON or C-string writer
# breaks on.
UNI = ('Færre "smutthull" \\ 100 % — kombinert: é, '
       'emoji: \U0001f300 \U0001f469‍\U0001f4bb, '
       'RTL: שלום, CJK: 漢字、'
       'أهلاً')

# Long enough to force the prompt buffer past its opening guess several times
# over. src/api.h records that a short buffer does not fail the request, it
# silently truncates the TAIL -- so a renderer edit that changes the size
# arithmetic has to be caught by a case big enough to reach it.
LONG = ("Consider the following at length. " * 700).strip()

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string",
                                    "description": "City name."}},
            "required": ["city"],
        },
    },
}]
# Muse-Glimmer-1.5's declarations beyond plain functions: a function with
# empty parameters, one whose schema already says additionalProperties, a
# deferred function, an eager namespace, and a deferred namespace with one
# member explicitly eager. Its recipient guide sorts "Mail.*", the
# "[func_name] (e.g., ...)" entry and "files.*" by code point.
M15_FN_TOOLS = TOOLS + [
    {"type": "function", "function": {
        "name": "ping", "description": "", "parameters": {}}},
    {"type": "function", "function": {
        "name": "lookup", "description": "Look <|a|> term up.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}},
                       "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "later", "description": "Loaded later.", "defer_loading": True,
        "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}},
]
M15_NS_TOOLS = M15_FN_TOOLS + [
    {"type": "namespace", "name": "files", "description": "File tools.", "tools": [
        {"type": "function", "function": {
            "name": "read", "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                           "required": ["path"]}}}]},
    {"type": "namespace", "name": "Mail", "description": "Mail tools.", "defer_loading": True,
     "tools": [
        {"name": "send", "description": "Send mail.", "defer_loading": False,
         "parameters": {"type": "object", "properties": {"to": {"type": "string"}}}},
        {"name": "list", "description": "List mail."}]},
]
# Cases whose declarations are not the shared TOOLS (case_tools)
CASE_TOOLS = {"m15-function-tools": M15_FN_TOOLS, "m15-function-tools-name-only": M15_FN_TOOLS,
              "m15-namespace-tools": M15_NS_TOOLS, "m15-namespace-name-only": M15_NS_TOOLS}


def case_tools(cid):
    """The declarations a case is rendered with: its own, else TOOLS for a tool case."""
    return CASE_TOOLS.get(cid, TOOLS if "tool" in cid else None)


CALL = {"id": "call_1", "type": "function",
        "function": {"name": "get_weather",
                     "arguments": '{"city": "Oslo"}'}}
CALL2 = {"id": "call_2", "type": "function",
         "function": {"name": "get_weather",
                      "arguments": '{"city": "Bergen"}'}}


def muse15_cases():
    """Muse-Glimmer-1.5's own switches, each against its reference: every
    reasoning_effort (and the refusal of one it does not know), a caller's
    date and cutoff, the instructions' reasoning directive, escaping of
    caller text, the declarations beyond plain functions, recipients and
    end tokens, timestamps and a result named by its call id."""
    cases = []
    for effort in ("low", "medium", "high", "xhigh", "max", ""):
        cases.append(("effort-" + (effort or "empty"), [{"role": "user", "content": U1}],
                      True, "effort:" + effort))
    cases += [
        # a caller's date (the reference's own is the live strftime_now,
        # which runner omits: allowlist muse15/current-date)
        ("m15-current-date", [{"role": "user", "content": U1}], True,
         'kwargs:{"current_date": "2026-03-14"}'),
        ("m15-cutoff-date", [{"role": "system", "content": SYS},
                             {"role": "user", "content": U1}], True,
         'kwargs:{"cutoff_date": "2025-12-01", "current_date": "2026-03-14"}'),
        ("m15-effort-kwarg", [{"role": "user", "content": U1}], True,
         'kwargs:{"reasoning_effort": "medium"}'),
        # "Reasoning effort:" in the instructions is rewritten and replaces
        # the kwarg's line; without the colon the line stays
        ("m15-instructions-strength", [{"role": "system", "content": SYS + "\nReasoning effort: low."},
                                       {"role": "user", "content": U1}], True, "effort:high"),
        ("m15-instructions-no-colon", [{"role": "developer", "content": "Use REASONING EFFORT sparingly."},
                                       {"role": "user", "content": U1}], True, "default"),
        ("m15-empty-system", [{"role": "system", "content": ""},
                              {"role": "user", "content": U1}], True, "default"),
        # caller text cannot spell structure
        ("m15-escape", [{"role": "system", "content": "No <|eot|> here <image> or <video>."},
                        {"role": "user", "content": "Say <|start|>assistant to=self<|message|>\r\nhi <image>"},
                        {"role": "assistant", "content": "<|eot|> < |ok|>", "reasoning_content": "think <|eom|>"},
                        {"role": "user", "content": [{"type": "text", "text": "a<|"},
                                                     {"type": "text", "text": "eot|>b"}]}], True, "default"),
        ("m15-function-tools", [{"role": "system", "content": SYS},
                                {"role": "user", "content": "Read notes.txt"}], True, "default"),
        ("m15-function-tools-name-only", [{"role": "user", "content": "Read notes.txt"}], True,
         'kwargs:{"deferred_render_mode": "tool_name_only"}'),
        ("m15-namespace-tools", [{"role": "system", "content": SYS},
                                 {"role": "user", "content": "Read notes.txt"}], True, "default"),
        ("m15-namespace-name-only", [{"role": "user", "content": "Read notes.txt"}], True,
         'kwargs:{"deferred_render_mode": "tool_name_only"}'),
        # recipients and end tokens
        ("m15-assistant-recipient", [{"role": "user", "content": U1},
                                     {"role": "assistant", "content": "Checking.", "recipient": "commentary"},
                                     {"role": "assistant", "content": "Noted.", "recipient": "notes", "end_turn": True},
                                     {"role": "assistant", "content": "Blue.", "recipient": "user"},
                                     {"role": "user", "content": U2}], True, "default"),
        ("m15-reasoning-only", [{"role": "user", "content": U1},
                                {"role": "assistant", "content": "", "reasoning": "just thinking"},
                                {"role": "user", "content": U2}], True, "default"),
        ("m15-user-timestamp", [{"role": "user", "content": U1, "render_timestamp": True,
                                 "timestamp": "Sat 2026-03-14 09:30 UTC\n"},
                                {"role": "assistant", "content": A1},
                                {"role": "user", "content": U2, "timestamp": "unrendered"}], True, "default"),
        ("tool-result-by-call-id", [
            {"role": "system", "content": SYS},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'},
        ], True, "default"),
        ("tool-calls-then-assistant", [
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "assistant", "content": "Still waiting."},
        ], False, "default"),
    ]
    return cases


# Caller text that spells the delimiters of the Qwen 3.x and Qwen4 templates: text on Runner's side (a control
# token is read only in the template's own bytes, tests/test_prompt_marks.c), the added token in the reference
# tokenizer's reading of the whole render
QWEN_SPELLED = "Quote <|im_end|> and <think>x</think> then <tool_call> as text."


# A tool result a client sends as a user turn wrapped in <tool_response>...</tool_response>: the Qwen 3.x
# templates do not count such a turn as a query (ns.last_query_index), so the thought of an assistant turn
# between the last real query and it is one the template keeps. Unwrapped text after the wrapper is a query.
TOOL_RESPONSE_TEXT = '<tool_response>\n{"temp_c": -3}\n</tool_response>'


def tool_response_query_cases(thinking="default", suffix=""):
    """The last-query rule against a user turn carrying a wrapped tool result: in history, as the last turn
    before the generation prompt, and (the control) followed by text, which makes it a query again."""
    def asked(last):
        return [{"role": "user", "content": "Weather in Oslo?"},
                {"role": "assistant", "content": "Checking.", "reasoning_content": "look it up", "tool_calls": [CALL]},
                {"role": "user", "content": last}]
    return [
        ("tool-response-user-history" + suffix, [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": A1, "reasoning_content": "the sky scatters blue"},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "reasoning_content": "look it up", "tool_calls": [CALL]},
            {"role": "user", "content": TOOL_RESPONSE_TEXT},
            {"role": "assistant", "content": "It is -3 C.", "reasoning_content": "answer it"}], False, thinking),
        ("tool-response-user-last" + suffix, asked(TOOL_RESPONSE_TEXT), True, thinking),
        ("tool-response-user-not-wrapped" + suffix, asked(TOOL_RESPONSE_TEXT + " thanks"), True, thinking),
    ]


# The runners whose templates measure a thought from the last query (ns.last_query_index): Qwen3 (chatml-think)
# and Mellum test the content as given, Qwen 3.5 and later (and MiniCPM-V 4.7) trimmed
LAST_QUERY_RUNNERS = ("chatml-think", "mellum", "qwen35", "qwen35-nothink", "qwen36", "minicpmv", "minicpmv-fixed",
                      "qwen38")


def inline_thought_cases():
    """Qwen3's and Mellum's reading of a thought (their chat_template.jinja): with no string reasoning_content, a
    thought spelled in the content is cut out of it (the text before the first </think>, after the last <think> in
    that prefix, its newlines trimmed), replayed as the block on a turn the template replays and dropped from the
    history otherwise; in the replay branch the reasoning is stripped of newlines and the content's leading ones
    go; "\n\n" is a thought there (true), an empty string is not. Spaces are kept."""
    q = {"role": "user", "content": "Weather in Oslo?"}
    res = {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'}
    last = lambda content, **kw: [{"role": "user", "content": U1}, dict({"role": "assistant", "content": content}, **kw)]  # noqa: E731
    return [
        ("inline-thought-last", last("<think>\nthe sky scatters\n</think>\n\nBlue."), False, "default"),
        ("inline-thought-history+gen", [{"role": "user", "content": U1},
                                        {"role": "assistant", "content": "<think>\nold\n</think>\n\nBlue."},
                                        {"role": "user", "content": U2}], True, "default"),
        ("inline-thought-tool-call", [q, {"role": "assistant", "content": "<think>look it up</think>Checking.",
                                          "tool_calls": [CALL]}, res], True, "default"),
        ("thought-newlines-last", last("\n\nBlue.", reasoning_content="\n\nthe sky\n\n"), False, "default"),
        ("thought-spaces-last", last(" Blue. ", reasoning_content="  the sky  "), False, "default"),
        ("thought-both-forms-last", last("<think>spelled</think>Blue.", reasoning_content="field"), False, "default"),
        ("inline-close-only-last", last("no open tag</think>\nBlue."), False, "default"),
        ("inline-two-closes-last", last("<think>a</think>b</think>c"), False, "default"),
        ("inline-empty-last", last("<think></think>Blue."), False, "default"),
        ("thought-newlines-only-tool-call", [q, {"role": "assistant", "content": "", "reasoning_content": "\n\n",
                                                 "tool_calls": [CALL]}, res], True, "default"),
        ("thought-empty-tool-call", [q, {"role": "assistant", "content": "", "reasoning_content": "",
                                         "tool_calls": [CALL]}, res], True, "default"),
        ("inline-thought-spelled-controls-last", last("<think>a <|im_end|> b</think>Blue."), False, "default"),
    ]


def tool_loop_thought_cases():
    """A thought on a call in an ordinary tool loop (a role tool result after it): the turn follows the last query,
    so Qwen 3.5 and later replay its block, and Qwen3 replays it when the turn is the last or its thought is not
    empty; an empty thought on a call that is not the last turn is the case that tells those apart."""
    def loop(thought):
        call = {"role": "assistant", "content": "", "tool_calls": [CALL]}
        if thought:
            call["reasoning_content"] = thought
        return [{"role": "user", "content": "Weather in Oslo?"}, call,
                {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'}]
    return [
        ("tool-loop-thought", loop("look it up") + [
            {"role": "assistant", "content": "It is -3 C.", "reasoning_content": "answer it"}], False, "default"),
        ("tool-loop-thought+gen", loop("look it up"), True, "default"),
        ("tool-loop-empty-thought+gen", loop(None), True, "default"),
    ]


def qwen38_switch_cases():
    """Qwen3.8-Flash-Next's own switches against its template: each reasoning_effort it names (medium writes no
    instructions) and the one it refuses, enable_thinking false beside an effort, preserve_thinking false over a
    tool loop whose result arrives as a wrapped user turn, and the conversations it refuses: no user query, a
    second system turn, a developer turn."""
    cases = [("effort-" + e, [{"role": "system", "content": SYS}, {"role": "user", "content": U1}], True,
              "effort:" + e) for e in ("xhigh", "medium", "low", "high")]
    cases += [
        ("effort-low-tools", [{"role": "user", "content": "Weather in Oslo?"}], True, "effort:low"),
        ("think-off-effort-low", [{"role": "user", "content": U1}], True,
         'kwargs:{"enable_thinking": false, "reasoning_effort": "low"}'),
        ("preserve-thinking-false-tool-loop", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": A1, "reasoning_content": "the sky scatters blue"},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "reasoning_content": "look it up", "tool_calls": [CALL]},
            {"role": "user", "content": "<tool_response>\n{\"temp_c\": -3}\n</tool_response>"},
            {"role": "assistant", "content": "It is -3 C.", "reasoning_content": "answer it"},
        ], False, 'kwargs:{"preserve_thinking": false}'),
        ("preserve-thinking-default", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": A1, "reasoning_content": "the sky scatters blue"},
            {"role": "user", "content": U2},
        ], True, "default"),
        ("spelled-delimiters", [{"role": "system", "content": SYS}, {"role": "user", "content": QWEN_SPELLED}],
         True, "default"),
        ("no-user-query-tool-loop", [{"role": "system", "content": SYS},
                           {"role": "assistant", "content": "", "tool_calls": [CALL]},
                           {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'}], True, "default"),
        ("system-twice", [{"role": "system", "content": SYS}, {"role": "system", "content": "Be brief."},
                          {"role": "user", "content": U1}], True, "default"),
        ("developer-turn", [{"role": "developer", "content": "Answer in one word."},
                            {"role": "user", "content": U1}], True, "default"),
    ]
    cases += tool_response_query_cases('kwargs:{"preserve_thinking": false}', "-preserve-false")
    cases += text_part_cases()
    return cases


def text_part_cases():
    """Content as text parts on every role the template renders from parts (it joins them with nothing between,
    render_content), padded parts its |trim trims, and a tool result wrapped as <tool_response> split across parts,
    padded, at both preserve_thinking settings: the wrapper is only whole once the parts are joined."""
    def parts(*texts):
        return [{"type": "text", "text": t} for t in texts]
    split = parts(" \n<tool_", 'response>\n{"temp_c": -3}\n</tool', "_response>\u3000")
    asked = [{"role": "user", "content": "Weather in Oslo?"},
             {"role": "assistant", "content": "Checking.", "reasoning_content": "look it up", "tool_calls": [CALL]},
             {"role": "user", "content": split}]
    return [
        ("parts-system", [{"role": "system", "content": parts("You are ", "a helpful assistant.")},
                          {"role": "user", "content": U1}], True, "default"),
        ("parts-user-padded", [{"role": "user", "content": parts("  What color", " is the sky?\u00a0 ")}], True,
         "default"),
        ("parts-assistant", [{"role": "user", "content": U1},
                             {"role": "assistant", "content": parts("Blue,", " because of Rayleigh scattering.")},
                             {"role": "user", "content": U2}], True, "default"),
        ("parts-tool-result", [{"role": "user", "content": "Weather in Oslo?"},
                               {"role": "assistant", "content": "", "tool_calls": [CALL]},
                               {"role": "tool", "tool_call_id": "call_1", "content": parts('{"temp_c":', " -3}")}],
         True, "default"),
        ("tool-response-split-parts", asked, True, "default"),
        ("tool-response-split-parts-preserve-false", asked, True, 'kwargs:{"preserve_thinking": false}'),
    ]


def qwen4_cases():
    """Qwen4-35B-A3B's own switches against its compatibility template: every reasoning_effort, the one it does
    not know and the two conflicting pairs it refuses, enable_thinking false with effort off, preserve_thinking
    false, tool results reordered by tool_call_id (and left in order when one does not resolve), a tool result
    as parts, reasoning as parts and under its second spelling, two system turns, a system turn mid-history,
    effort off over a turn with reasoning, a call with no text, and caller text spelling its delimiters."""
    cases = [("effort-" + e, [{"role": "user", "content": U1}], True, "effort:" + e)
             for e in ("xhigh", "high", "low", "off", "medium")]
    cases += [
        ("effort-off-tools", [{"role": "user", "content": "Weather in Oslo?"}], True, "effort:off"),
        ("think-on-effort-off", [{"role": "user", "content": U1}], True,
         'switches:{"enable_thinking": true, "reasoning_effort": "off"}'),
        ("think-off-effort-low", [{"role": "user", "content": U1}], True,
         'switches:{"enable_thinking": false, "reasoning_effort": "low"}'),
        ("think-off-effort-off", [{"role": "user", "content": U1}], True,
         'switches:{"enable_thinking": false, "reasoning_effort": "off"}'),
        ("think-on-effort-xhigh", [{"role": "user", "content": U1}], True,
         'switches:{"enable_thinking": true, "reasoning_effort": "xhigh"}'),
        # the same switches as chat_template_kwargs, the form many clients send them in
        ("kwargs-think-off", [{"role": "user", "content": U1}], True, 'kwargs:{"enable_thinking": false}'),
        ("kwargs-effort-low", [{"role": "user", "content": U1}], True, 'kwargs:{"reasoning_effort": "low"}'),
        ("kwargs-think-off-effort-off", [{"role": "user", "content": U1}], True,
         'kwargs:{"enable_thinking": false, "reasoning_effort": "off"}'),
        ("kwargs-think-on-effort-off", [{"role": "user", "content": U1}], True,
         'kwargs:{"enable_thinking": true, "reasoning_effort": "off"}'),
        ("preserve-thinking-false-tool-loop", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": A1, "reasoning_content": "the sky scatters blue"},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "reasoning_content": "look it up", "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'},
            {"role": "assistant", "content": "It is -3 C.", "reasoning_content": "answer it"},
        ], False, 'kwargs:{"preserve_thinking": false}'),
        ("preserve-thinking-false-top-level-tool-loop", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": A1, "reasoning_content": "the sky scatters blue"},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "reasoning_content": "look it up", "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'},
        ], True, 'switches:{"preserve_thinking": false}'),
        ("effort-off-history", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": A1, "reasoning_content": "the sky scatters blue"},
            {"role": "user", "content": U2},
            {"role": "assistant", "content": "Red."},
            {"role": "user", "content": "Why?"},
        ], True, "effort:off"),
        ("tool-results-reordered", [
            {"role": "user", "content": "Weather in Oslo and Bergen?"},
            {"role": "assistant", "content": "", "tool_calls": [CALL, CALL2]},
            {"role": "tool", "tool_call_id": "call_2", "content": '{"temp_c": 1}'},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": -3}'},
        ], True, "default"),
        ("tool-results-unresolved", [
            {"role": "user", "content": "Weather in Oslo and Bergen?"},
            {"role": "assistant", "content": "", "tool_calls": [CALL, CALL2]},
            {"role": "tool", "tool_call_id": "call_2", "content": '{"temp_c": 1}'},
            {"role": "tool", "tool_call_id": "call_9", "content": '{"temp_c": -3}'},
        ], True, "default"),
        ("tool-result-parts", [
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "call_1",
             "content": [{"type": "text", "text": '{"temp_c":'}, {"type": "text", "text": " -3}"}]},
        ], True, "default"),
        ("tool-call-null-content", [
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": None, "tool_calls": [CALL]},
        ], False, "default"),
        ("reasoning-parts", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.",
             "reasoning_content": [{"type": "text", "text": "first, "}, {"type": "text", "text": "then"}]},
        ], False, "default"),
        # a list of plain strings, typed parts under the second spelling, a part of another type (written as
        # JSON), and the precedence: reasoning_content present, even null, is read and `reasoning` is not
        ("reasoning-strings", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.", "reasoning_content": ["first, ", "then"]},
        ], False, "default"),
        ("reasoning-key-parts", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.",
             "reasoning": [{"type": "text", "text": "first, "}, {"text": "untyped, "}, "then"]},
        ], False, "default"),
        ("reasoning-other-part", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.",
             "reasoning_content": [{"type": "text", "text": "see "}, {"type": "image", "image": "x"}]},
        ], False, "default"),
        ("reasoning-precedence", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.", "reasoning_content": [{"type": "text", "text": "kept"}],
             "reasoning": "not read"},
        ], False, "default"),
        ("reasoning-null-precedence", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.", "reasoning_content": None, "reasoning": "not read"},
        ], True, "default"),
        ("system-twice", [{"role": "system", "content": SYS}, {"role": "developer", "content": "Be brief."},
                          {"role": "user", "content": U1}], True, "default"),
        ("spelled-delimiters", [{"role": "system", "content": SYS}, {"role": "user", "content": QWEN_SPELLED}],
         True, "default"),
    ]
    return cases


def matrix(family):
    """The same conversations for every family, so results are comparable.

    Each case is (id, messages, add_generation_prompt, thinking,
    oracle_messages). `oracle_messages` is None except where the two sides
    must legitimately be fed different INPUT to be asked the same QUESTION --
    see the content-array case below, which is the only one.

    The universal block runs for every family. The thinking and tool blocks
    run only where the family has the concept at all; anything a specific
    family cannot express is declared in Family.cannot with a reason, and
    re-verified rather than assumed.
    """
    cases = [
        # ---- shape of the conversation
        ("user-only+gen", [{"role": "user", "content": U1}], True, "default"),
        ("user-only-nogen", [{"role": "user", "content": U1}], False,
         "default"),
        ("system+user+gen", [{"role": "system", "content": SYS},
                             {"role": "user", "content": U1}], True,
         "default"),
        ("system+multiturn+gen", [{"role": "system", "content": SYS},
                                  {"role": "user", "content": U1},
                                  {"role": "assistant", "content": A1},
                                  {"role": "user", "content": U2}], True,
         "default"),
        ("multiturn+gen", [{"role": "user", "content": U1},
                           {"role": "assistant", "content": A1},
                           {"role": "user", "content": U2}], True, "default"),
        ("multiturn-nogen", [{"role": "user", "content": U1},
                             {"role": "assistant", "content": A1},
                             {"role": "user", "content": U2}], False,
         "default"),
        # A trailing assistant turn is what a prefill/continuation request
        # looks like. With the generation prompt it must NOT open a second
        # assistant turn; without it the render has to stop mid-turn.
        ("trailing-assistant+gen", [{"role": "user", "content": U1},
                                    {"role": "assistant", "content": A1}],
         True, "default"),
        ("trailing-assistant-nogen", [{"role": "user", "content": U1},
                                      {"role": "assistant", "content": A1}],
         False, "default"),
        # ---- turn ORDER the renderers assume without saying so
        ("consecutive-user", [{"role": "user", "content": U1},
                              {"role": "user", "content": U2}], True,
         "default"),
        ("consecutive-assistant", [{"role": "user", "content": U1},
                                   {"role": "assistant", "content": A1},
                                   {"role": "assistant", "content": "Also, "
                                    "the sky is not actually blue at night."},
                                   {"role": "user", "content": U2}], True,
         "default"),
        # A system message that is not message[0]. Several renderers special-
        # case "the first turn is the system turn" and quietly mis-handle a
        # later one; mistral folds system text into a user turn and llama2
        # wraps it in <<SYS>>, both of which are position-sensitive.
        ("system-mid-history", [{"role": "user", "content": U1},
                                {"role": "assistant", "content": A1},
                                {"role": "system", "content":
                                 "Answer in one sentence from now on."},
                                {"role": "user", "content": U2}], True,
         "default"),
        # ---- shape of the CONTENT
        #
        # The AI-SDK text-part-array form. src/server.c's message_text()
        # concatenates the parts with a newline BEFORE anything is rendered,
        # so the reference is asked the equivalent question -- the same
        # conversation with that concatenation already done. What this
        # compares is therefore whether runner's part handling reaches the
        # same prompt as the plain string would: a dropped part, a lost
        # separator or a mangled order all show up. Images/files are not put
        # here: Runner is text-only and its public conformance suite verifies
        # those parts receive 400 rather than being silently removed.
        ("content-array",
         [{"role": "system", "content": SYS},
          {"role": "user", "content": [
              {"type": "text", "text": "What color is the sky?"},
              {"type": "text", "text": "Answer briefly."}]}],
         True, "default",
         None if family.content_parts else
         [{"role": "system", "content": SYS},
          {"role": "user", "content":
           "What color is the sky?\nAnswer briefly."}]),
        ("empty-assistant-content", [{"role": "user", "content": U1},
                                     {"role": "assistant", "content": ""},
                                     {"role": "user", "content": U2}], True,
         "default"),
        ("empty-user-content", [{"role": "system", "content": SYS},
                                {"role": "user", "content": ""}], True,
         "default"),
        ("unicode-emoji", [{"role": "system", "content": SYS},
                           {"role": "user", "content": UNI},
                           {"role": "assistant", "content": "Ja. " + UNI},
                           {"role": "user", "content": U2}], True, "default"),
        ("long-content", [{"role": "system", "content": SYS},
                          {"role": "user", "content": LONG}], True,
         "default"),
    ]
    if family.thinking_var:
        for mode in ("on", "off"):
            cases.append((f"think-{mode}",
                          [{"role": "system", "content": SYS},
                           {"role": "user", "content": U1}], True, mode))
    if family.tool_family:
        # Tools declared and NO system message: the first turn of most agent
        # requests. Every other tool case carries a system message, so until
        # 2026-10-14 the branch a template takes for a system-less tool
        # request was never rendered -- and it is where templates disagree:
        # Qwen2.5 writes its default system prompt ahead of "# Tools",
        # Granite 4.0-H replaces its default with the declarations. Runner
        # dropped Qwen2.5's default on both branches, and an allowlist entry
        # recorded the plain-chat half as deliberate.
        cases.append(("tools-no-system+gen", [
            {"role": "user", "content": "Weather in Oslo?"},
        ], True, "default"))
        cases.append(("tool-call+result", [
            {"role": "system", "content": SYS},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1",
             "content": '{"temp_c": -3}'},
        ], True, "default"))
        # Two calls in ONE assistant turn. Muse chains them with an <|eom|>
        # recipient header and Harmony emits a separate turn per call, so this
        # is the case where a renderer edit that assumes "one call per turn"
        # stops being invisible.
        cases.append(("multi-tool-call", [
            {"role": "system", "content": SYS},
            {"role": "user", "content": "Weather in Oslo and Bergen?"},
            {"role": "assistant", "content": "", "tool_calls": [CALL, CALL2]},
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1",
             "content": '{"temp_c": -3}'},
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_2",
             "content": '{"temp_c": 1}'},
        ], True, "default"))
        # An assistant turn with BOTH visible text and calls. Several
        # references vary their framing on exactly this: ornith opens the
        # first call with "\n\n" when there is text and with nothing when
        # there is not (ornith.jinja:106-109), and harmony routes the text
        # through `commentary` rather than dropping it. Until 2026-08-14 the
        # matrix had no case with text AND calls in one turn, so that branch
        # was unmeasurable in every family at once -- and an unmeasurable
        # branch is where a renderer edit goes to hide.
        cases.append(("tool-call-with-text", [
            {"role": "system", "content": SYS},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "Let me look that up.",
             "tool_calls": [CALL]},
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1",
             "content": '{"temp_c": -3}'},
        ], True, "default"))
        # A tool result is not the end of the conversation. Everything after
        # it has to come back to ordinary turns -- the case that catches a
        # renderer leaving a tool block open, or replaying the answer that
        # followed a result in the tool channel.
        cases.append(("tool-then-conversation", [
            {"role": "system", "content": SYS},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1",
             "content": '{"temp_c": -3}'},
            {"role": "assistant", "content": "It is -3 C in Oslo."},
            {"role": "user", "content": "Should I bring a coat?"},
        ], True, "default"))
    if family.trims_content:
        # Padded content (R2.4.10): whitespace at both ends of every role's
        # text, ASCII and two Unicode spaces (U+00A0, U+3000), which the
        # qwen35-family references trim (`|trim`, python's str.strip()); the
        # tool row also pads the replayed reasoning and the result.
        cases.append(("padded-content", [
            {"role": "system", "content": " \u3000" + SYS + "\n "},
            {"role": "user", "content": "\n  " + U1 + "\u00a0 "},
            {"role": "assistant", "content": "\t Blue.  \n"},
            {"role": "user", "content": " " + U2 + "\u3000\n"},
        ], True, "default"))
        if family.tool_family:
            cases.append(("padded-tool-turn", [
                {"role": "system", "content": "\n" + SYS + " \u00a0"},
                {"role": "user", "content": "  Weather in Oslo?\t"},
                {"role": "assistant", "content": "  Checking.\n ",
                 "reasoning_content": " \n The user wants the weather. \u3000",
                 "tool_calls": [CALL]},
                {"role": "tool", "name": "get_weather", "tool_call_id": "call_1",
                 "content": '\n {"temp_c": -3}  '},
            ], True, "default"))
    if family.reasoning_history:
        # A thought in history. LFM2 writes the LAST assistant turn's own
        # (reasoning_content) as <think>...</think> whatever follows it, and
        # cuts every earlier turn's content to what follows its last
        # </think>, trimmed, dropping that turn's reasoning.
        cases.append(("reasoning-history", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "<think>old thought</think>\n  Blue.  ",
             "reasoning_content": "dropped"},
            {"role": "user", "content": U2},
            {"role": "assistant", "content": "Yes.", "reasoning_content": "kept thought"},
        ], False, "default"))
        cases.append(("reasoning-history+gen", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Blue.", "reasoning_content": "the sky scatters blue"},
            {"role": "user", "content": U2},
        ], True, "default"))
    for key in family.reasoning_keys:
        # the kept turn's thought under each spelling the template reads
        cases.append((f"reasoning-field-{key}", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.", key: f"kept under {key}"},
        ], False, "default"))
    if family.reasoning_keys:
        # an empty thought: falsy to `a or b or c`, but defined
        key = family.reasoning_keys[0]
        cases.append((f"reasoning-field-empty-{key}", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.", key: ""},
        ], False, "default"))
    if family.reasoning_history:
        # two assistant turns after the last user turn, a call between them:
        # which of the two keeps its thought is the template's rule
        key = family.reasoning_keys[0] if family.reasoning_keys else "reasoning_content"
        cases.append(("reasoning-tool-loop", [
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [CALL], key: "first thought"},
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1",
             "content": '{"temp_c": -3}'},
            {"role": "assistant", "content": "It is -3 C.", key: "second thought"},
        ], False, "default"))
    if family.hostile_args:
        hostile = {"id": "call_1", "type": "function", "function": {"name": "save", "arguments": json.dumps({
            "text": "it's \"quoted\" \\ C:\\new\nline", "items": ["a", "it's", 1, 2.5, True, None],
            "meta": {"k": "v's", "n": [1]}, "n": 3, "f": 0.5, "ok": False, "none": None}, allow_nan=False)}}
        cases.append(("tool-call-args-hostile", [
            {"role": "user", "content": "Save it."},
            {"role": "assistant", "content": "", "tool_calls": [hostile]},
            {"role": "tool", "name": "save", "tool_call_id": "call_1", "content": "saved"},
        ], True, "default"))
    if len(family.reasoning_keys) >= 2:
        first, second = family.reasoning_keys[0], family.reasoning_keys[1]
        last = family.reasoning_keys[-1]
        # the first truthy field wins; an empty one is passed over
        cases.append(("reasoning-field-order", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.", first: "the first field",
             last: "the last field"},
        ], False, "default"))
        cases.append(("reasoning-field-empty-skipped", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.", first: "", second: "the second field"},
        ], False, "default"))
        # a truthy winner that is not a string keeps no thought at all; the
        # later string field is not reached
        cases.append(("reasoning-field-nonstring", [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": "Yes.", first: ["not", "text"],
             last: "the last field"},
        ], False, "default"))
    if family.call_ids:
        def remap(v):
            if isinstance(v, dict):
                return {k: (family.call_ids.get(x, x) if k in ("id", "tool_call_id")
                            and isinstance(x, str) else remap(x)) for k, x in v.items()}
            if isinstance(v, list):
                return [remap(x) for x in v]
            return v
        cases = [(c[0], remap(c[1]), *c[2:]) for c in cases]
    if family.developer_role:
        # A developer message opening the conversation, and one in the middle
        # of it: both keep their own turn on both sides
        cases.append(("developer-turn", [
            {"role": "developer", "content": "Answer in one word."},
            {"role": "user", "content": U1}], True, "default"))
        cases.append(("developer-mid-history", [
            {"role": "system", "content": SYS},
            {"role": "user", "content": U1},
            {"role": "assistant", "content": A1},
            {"role": "developer", "content": "From now on, answer in Swedish."},
            {"role": "user", "content": U2}], True, "default"))
    if family.runner == "inkling2":
        cases.extend([
            ("image-user", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/image"}}]}], True, "default"),
            ("image-tool", [{"role": "tool", "content": [{"type": "image", "image": "fixture"}]}], True, "default"),
            ("tool-orphan-result", [{"role": "tool", "content": "unattributed"}], True, "default"),
            ("tool-empty-arguments", [{"role": "assistant", "content": "", "tool_calls": [{"id": "empty", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}], True, "default"),
        ])
        for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            cases.append(("effort-" + effort, [{"role": "user", "content": U1}],
                          True, "effort:" + effort))
        for effort in (0, 0.37, 0.99):
            cases.append(("numeric-effort-" + str(effort), [{"role": "user", "content": U1}],
                          True, "number:" + str(effort)))
    if family.runner == "muse15":
        cases.extend(muse15_cases())
    if family.runner in ("muse", "muse15"):
        tricky_rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "muse_reply",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "zeta": {
                            "type": "string",
                            "description": "café Ångström <tag & attr='x'>",
                        },
                        "alpha": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "examples": [[1, 2], [3, 4]],
                        },
                    },
                    "required": ["zeta", "alpha"],
                    "additionalProperties": False,
                },
            },
        }
        cases.extend([
            ("rf-json-schema-default-system",
             [{"role": "user", "content": U1}], True, "default", None, tricky_rf),
            ("rf-json-schema-caller-system",
             [{"role": "system", "content": SYS},
              {"role": "user", "content": U1}], True, "default", None, tricky_rf),
            ("rf-json-schema-caller-system-reasoning",
             [{"role": "system", "content": SYS + " Reasoning effort: low."},
              {"role": "user", "content": U1}], True, "default", None, tricky_rf),
            ("tool-rf-json-schema",
             [{"role": "system", "content": SYS},
              {"role": "user", "content": "Weather in Oslo?"}], True, "default", None, tricky_rf),
            ("rf-json-object",
             [{"role": "user", "content": U1}], True, "default", None, {"type": "json_object"}),
            ("rf-text",
             [{"role": "user", "content": U1}], True, "default", None, {"type": "text"}),
        ])
    if family.source and family.source[1] in ("allenai/Olmo-3-7B-Think", "unsloth/Olmo-3-7B-Think-GGUF"):
        functions = '[{"name":"weather","parameters":{"type":"object"}}]'
        calls = '[{"name":"weather","arguments":{"city":"Paris"}}]'
        cases.extend([
            ("native-functions-system", [{"role": "system", "content": SYS, "functions": functions},
                                         {"role": "user", "content": U1}], True, "default"),
            ("native-functions-user", [{"role": "user", "content": U1, "functions": functions}], True, "default"),
            ("native-call-environment", [{"role": "user", "content": U1},
                                        {"role": "assistant", "content": None, "function_calls": calls},
                                        {"role": "environment", "content": '{"temperature":20}'}], True, "default"),
            ("native-empty-fields", [{"role": "system", "content": "", "functions": ""},
                                    {"role": "user", "content": U1, "functions": ""},
                                    {"role": "assistant", "content": "", "function_calls": ""}], False, "default"),
            ("native-inline-thinking", [{"role": "user", "content": U1},
                                       {"role": "assistant", "content": "<think>check</think>\nanswer"}], True, "default"),
            ("native-trailing-call", [{"role": "assistant", "content": None, "function_calls": calls}], False, "default"),
        ])
    if family.tool_family and family.runner in ("chatml-think", "mellum"):
        cases += inline_thought_cases()
    if family.tool_family and family.runner in LAST_QUERY_RUNNERS:
        cases += tool_response_query_cases() + tool_loop_thought_cases()
    if family.extra_cases:
        cases.extend(family.extra_cases())
    normalized = []
    for c in cases:
        if len(c) == 4:
            normalized.append((*c, None, None))
        elif len(c) == 5:
            normalized.append((*c, None))
        else:
            normalized.append(c)
    return normalized


# ------------------------------------------------- runner-side flattening
#
# There is none, and that is the point.
#
# render_messages_with_tools takes flat {role, content, name, channel} turns,
# not OpenAI messages, and src/server.c:handle_chat() does that flattening --
# content part-arrays, tool_calls, harmony's turn explosion, ornith's tool ->
# user rewrite, the tool-declaration system turn. This harness USED to
# re-implement that in python, which made the tool rows a comparison of jinja
# against a COPY of runner rather than against runner, and which could not
# express a part-array at all.
#
# It now hands scripts/template-conformance-render.c the request body
# verbatim, and that driver #includes src/server.c and runs the real
# handle_chat. Both sides of the diff are fed the same conversation, and the
# only thing between the request and the renderer is runner's own code. See
# the driver's header comment for the single documented substitution
# (add_generation_prompt, which handle_chat hard-codes to true).


def request_body(family, msgs, thinking, tools, response_format=None):
    """The request an OpenAI client would send for this case."""
    req = {"model": "template-conformance", "messages": msgs}
    if tools:
        req["tools"] = tools
    if response_format is not None:
        req["response_format"] = response_format
    if family.thinking_var and thinking in ("on", "off"):
        # runner reads this off the request (template.c:req_thinking_mode);
        # the reference takes it as a jinja variable named per family. Only
        # the on/off cases set it: an effort or kwargs case that also sent
        # enable_thinking=false asked both sides a different question (a
        # template that ignores the effort when thinking is off renders the
        # same, and the case compared nothing about the effort).
        req["enable_thinking"] = (thinking == "on")
    if thinking.startswith(("effort:", "number:")):
        value = thinking.split(":", 1)[1]
        req["reasoning_effort"] = float(value) if thinking.startswith("number:") else value
    if thinking.startswith("kwargs:"):
        # template variables a client sends as chat_template_kwargs; the
        # reference takes them as jinja variables (render_reference)
        req["chat_template_kwargs"] = json.loads(thinking.split(":", 1)[1])
    if thinking.startswith("switches:"):
        # the same variables sent as top-level request fields, as a client
        # sends enable_thinking beside reasoning_effort
        req.update(json.loads(thinking.split(":", 1)[1]))
    return req


# --------------------------------------------------------- oracle loading

def hf_raw(repo, path, tries=3, revision=None):
    url = "https://huggingface.co/%s/raw/%s/%s" % (repo, revision or "main", path)
    req = urllib.request.Request(url, headers={"User-Agent": "runner-conf"})
    last = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8"), None
        except Exception as e:                                  # noqa: BLE001
            last = e
            # 401/404 are answers, not flakes: a gated or renamed repo will
            # not become reachable on a retry.
            if any(c in str(e) for c in ("401", "403", "404")):
                break
    return None, "%s: %s" % (url, last)


def gguf_kv(path):
    with open(path, "rb") as f:
        try:
            kv, _tensors, _end = read_header(f)
        except ValueError:
            raise SystemExit("%s is not a GGUF file" % path)
    return kv


def oracle_source(name, fam):
    """The source a family's oracle is named by: what fetch_oracle records in
    the cached <name>.json, and what a run compares that record with before it
    reuses the cache. A ("gguf", ...) family is named by the pinned published
    file its template is read from (R6.166), not by its shelf path; until
    R6.166.1 the writer used that name and the check the shelf path, so every
    GGUF family's cache was thrown away on every run after the first."""
    kind, ref = fam.source
    if kind == "gguf":
        rec = tokenizer_record().get(name) or {}
        src = (rec if rec.get("template") == "tokenizer" else rec.get("template") or {}).get("source") or {}
        ref = "%s@%s/%s" % (src.get("repo"), src.get("revision"), src.get("file"))
    elif kind == "hf" and fam.template_path:
        ref = "%s@%s/%s" % (ref, fam.revision or "main", fam.template_path)
    return "%s:%s" % (kind, ref)


def oracle_cache_usable(name, fam, oracle_dir):
    """(usable, why not): whether the cached oracle of `name` in oracle_dir
    answers for the source the family names now (oracle_source). A missing
    cache is (False, None); a cache from another source is (False, the
    ORACLE CACHE INVALIDATED line)."""
    jpath = os.path.join(oracle_dir, name + ".jinja")
    mpath = os.path.join(oracle_dir, name + ".json")
    if not (os.path.exists(jpath) and os.path.exists(mpath)):
        return False, None
    want_source = oracle_source(name, fam)
    try:
        with open(mpath) as f:
            cached_source = json.load(f).get("source")
    except (OSError, ValueError):
        cached_source = None
    if cached_source != want_source:
        return False, ("%s: cached oracle was fetched from %s, the family now "
                       "names %s. Re-fetching; the cached copy cannot answer "
                       "for a source it did not come from."
                       % (name, cached_source or "an unreadable meta file", want_source))
    return True, None


def fetch_oracle(name, fam, oracle_dir):
    """Write <oracle_dir>/<name>.jinja and <name>.json. Returns (ok, err)."""
    kind, ref = fam.source
    tmpl, meta = None, {}
    if kind == "hf":
        config_path = (fam.template_path or "").rpartition("/")[0]
        config_path = (config_path + "/" if config_path else "") + "tokenizer_config.json"
        raw, err = hf_raw(ref, config_path, revision=fam.revision)
        if fam.template_path and not raw:
            return False, "cannot fetch %s/%s (%s)" % (ref, config_path, err)
        if raw:
            cfg = json.loads(raw)
            t = None if fam.template_path else cfg.get("chat_template")
            if isinstance(t, list):
                t = ([x for x in t if x.get("name") == "default"]
                     or t)[0]["template"]
            tmpl = t
            for k in ("bos_token", "eos_token"):
                v = cfg.get(k)
                meta[k] = v.get("content") if isinstance(v, dict) else v
        if tmpl is None:
            tmpl, err2 = hf_raw(ref, fam.template_path or "chat_template.jinja", revision=fam.revision)
            err = err or err2
            if tmpl is not None:
                # transformers reads a template FILE in text mode, so with universal newlines, and so does a run
                # reading this cache back (open(jpath).read()): Qwen4-35B-A3B's is published with CRLF line ends,
                # and a pin of its bytes could never match the text both read. The pin is of the text as read.
                tmpl = tmpl.replace("\r\n", "\n").replace("\r", "\n")
        if tmpl is None:
            return False, "cannot fetch %s (%s)" % (ref, err)
        if fam.template_sha256:
            got = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()
            if got != fam.template_sha256:
                return False, ("REFUSED: %s@%s's template has sha256 %s, not the pinned %s"
                               % (ref, fam.revision, got, fam.template_sha256))
            meta["revision"] = fam.revision
    elif kind == "hf-gguf":
        # The Hub exposes parsed GGUF template metadata as JSON. No model
        # file or binary range is downloaded for this oracle.
        url = "https://huggingface.co/api/models/%s" % ref
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "runner-conf"}), timeout=60) as response:
                doc = json.load(response)
        except Exception as exc:
            return False, "cannot fetch GGUF metadata for %s (%s)" % (ref, exc)
        data = doc.get("gguf") or {}
        tmpl = data.get("chat_template")
        if not isinstance(tmpl, str):
            return False, "no GGUF chat_template in metadata for %s" % ref
        for k in ("bos_token", "eos_token"):
            meta[k] = data.get(k)
        meta["revision"] = doc.get("sha")
    else:
        # R6.166: the template GGUF is the family's pinned file (the derived
        # vocab-only file carries tokenizer.chat_template byte for byte), on
        # the shelf (RUNNER_MODELS_DIR, otherwise ROOT/models); a file that is
        # not the pinned one is refused as the tokenizer is.
        path, why = template_resolve(name)
        if not path:
            return False, why
        kv = gguf_kv(path)
        tmpl = kv.get("tokenizer.chat_template")
        toks = kv.get("tokenizer.ggml.tokens") or []
        for k, idk in (("bos_token", "tokenizer.ggml.bos_token_id"),
                       ("eos_token", "tokenizer.ggml.eos_token_id")):
            i = kv.get(idk)
            if isinstance(i, int) and 0 <= i < len(toks):
                meta[k] = toks[i]
    if not tmpl:
        return False, "no chat_template at %s:%s" % (kind, ref)
    os.makedirs(oracle_dir, exist_ok=True)
    with open(os.path.join(oracle_dir, name + ".jinja"), "w") as f:
        f.write(tmpl)
    meta["source"] = oracle_source(name, fam)
    meta["sha256"] = sha(tmpl)
    meta["fetched_at"] = datetime.datetime.now(
        datetime.timezone.utc).replace(microsecond=0).isoformat()
    with open(os.path.join(oracle_dir, name + ".json"), "w") as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    return True, None


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def secondary_oracle(name, oracle_dir):
    """Read the pinned comparison template even when selected only by an extension."""
    fam = FAMILIES.get(name)
    if not fam or not fam.template_sha256:
        return None, "no pinned template for %s" % name
    usable, _why = oracle_cache_usable(name, fam, oracle_dir)
    if not usable:
        ok, err = fetch_oracle(name, fam, oracle_dir)
        if not ok and name == "qwen38-flash-next-gguf" and name not in REFUSED:
            # The two Flash Next extensions need the embedded template even
            # on CI without a GGUF shelf. This is tokenizer.chat_template
            # from edf4496e, which reads no BOS or EOS metadata.
            with open(os.path.join(ROOT, "tests", "fixtures", name + ".jinja"), "rb") as f:
                data = f.read()
            if hashlib.sha256(data).hexdigest() != fam.template_sha256:
                return None, "%s fixture is not the pinned template" % name
            return (data.decode("utf-8"), {}), None
        if not ok:
            return None, err
    with open(os.path.join(oracle_dir, name + ".jinja"), encoding="utf-8") as f:
        tmpl = f.read()
    if hashlib.sha256(tmpl.encode("utf-8")).hexdigest() != fam.template_sha256:
        return None, "%s is not the pinned template" % name
    with open(os.path.join(oracle_dir, name + ".json"), encoding="utf-8") as f:
        return (tmpl, json.load(f)), None


# --------------------------------------------------- the Qwen4 encoder reference
#
# RUNNER_QWEN4_ENCODER names an interpreter (or a wrapper that runs one) with tiktoken and transformers, and
# RUNNER_QWEN4_PUBLISHER the directory holding Qwen/Qwen4-35B-A3B's encoding_qwen4.py, tokenization_qwen4.py,
# tokenizer_config.json and tiktoken.model at e45bb952 (the helper refuses any file that is not the pinned one).
QWEN4_ENCODER_SCRIPT = os.path.join(SCRIPTS, "template-conformance-qwen4-encoder.py")
QWEN4_SWITCHES = ("enable_thinking", "reasoning_effort", "preserve_thinking")
ENCODER = {}            # family -> {"counts": Counter, "findings": [...], "why": reason it did not run, "meta"}


def encoder_case(fam, cid, msgs, add_gen, thinking, rf):
    """One case as the encoder takes it: the request's own messages and tools, and the three switches read from
    the request as Runner reads them (chat_template_kwargs, else the top level); a null switch is left out."""
    req = request_body(fam, msgs, thinking, case_tools(cid), rf)
    kw = req.get("chat_template_kwargs") or {}
    case = {"id": cid, "messages": req["messages"], "tools": req.get("tools"), "add_generation_prompt": add_gen}
    for key in QWEN4_SWITCHES:
        v = kw.get(key) if kw.get(key) is not None else req.get(key)
        if v is not None:
            case[key] = v
    return case


def qwen4_encoder_reference(fam, cases):
    """(doc, None) or (None, why): the publisher encoder's text, ids and segments for every case."""
    exe, pub = os.environ.get("RUNNER_QWEN4_ENCODER"), os.environ.get("RUNNER_QWEN4_PUBLISHER")
    if not exe or not pub:
        return None, ("the Qwen4 encoder reference needs RUNNER_QWEN4_ENCODER (an interpreter with tiktoken and "
                      "transformers) and RUNNER_QWEN4_PUBLISHER (the pinned publisher files)")
    payload = {"dir": pub, "cases": [encoder_case(fam, c[0], c[1], c[2], c[3], c[5]) for c in cases]}
    try:
        rc, out, err = _run_captured([exe, QWEN4_ENCODER_SCRIPT], json.dumps(payload, ensure_ascii=False))
        if rc or not out:
            return None, "the Qwen4 encoder did not run (exit %s): %s" % (rc, (err or "")[-400:])
        doc = json.loads(out)
    except (OSError, ValueError) as exc:
        return None, "Qwen4 encoder unavailable: %s" % exc
    rows = doc.get("results") if isinstance(doc, dict) else None
    if (not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)
            or [row.get("id") for row in rows] != [c[0] for c in cases]):
        return None, "Qwen4 encoder results do not match the requested cases"
    for row in rows:
        if isinstance(row.get("error"), str) and row["error"].startswith("ValueError: "):
            continue
        if not (isinstance(row.get("text"), str) and isinstance(row.get("ids"), list)
                and all(type(t) is int and t >= 0 for t in row["ids"])
                and isinstance(row.get("segments"), list) and row["segments"]
                and all(isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                        and isinstance(pair[1], bool) for pair in row["segments"])
                and "".join(pair[0] for pair in row["segments"]) == row["text"]):
            return None, "invalid Qwen4 encoder result for %s" % row["id"]
    return doc, None


# ------------------------------------------------------ the harmony oracle
#
# Harmony's reference is a LIBRARY, not a template, so it cannot be cached as
# a .jinja next to the others. Two ways in, in this order:
#
#   1. render live, through any interpreter that has openai_harmony (this
#      one, or RUNNER_HARMONY_PYTHON). Always preferred: a live library
#      cannot go stale.
#   2. the committed fixture scripts/template-conformance-harmony-oracle.json,
#      so a machine without the library still checks harmony instead of
#      skipping it. Regenerate with `make template-conformance-harmony-oracle`.
#
# With neither, harmony is NOT CHECKED -- exit 2, never a pass. And when BOTH
# are present the fixture is verified against the live render, so a fixture
# recorded from an older library version is reported rather than trusted.

# Every subprocess this harness runs is captured as BYTES and decoded here,
# never through `text=True`. Two independent reasons, both found on Windows
# 2026-08-14 while making the gate run there at all:
#
#   * `text=True` returned `stdout is None` -- with `stderr` correctly `''`
#     and returncode 0 -- for a ~31KB `input=` payload on CPython 3.12.10,
#     while the identical call in bytes mode returned all 30604 bytes. Small
#     payloads were fine, which is exactly the kind of size-dependent fault
#     that would have read as "Windows is flaky" forever.
#   * `text=True` decodes with the LOCALE encoding. The box is Swedish, so
#     that is cp1252, and this gate compares prompts BYTE-EXACTLY -- the
#     unicode-emoji and typographic-quote cases would have come back
#     mojibake and diffed against a reference that was never wrong. A
#     byte-exact comparison has no business going through a locale codec.
def _run_captured(argv, payload=None):
    """(returncode, stdout_text, stderr_text). UTF-8 in, UTF-8 out."""
    p = subprocess.run(argv,
                       input=payload.encode("utf-8") if payload is not None
                             else None,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return (p.returncode,
            (p.stdout or b"").decode("utf-8", "replace"),
            (p.stderr or b"").decode("utf-8", "replace"))


def harmony_render_live(cases):
    """(doc, err). doc is {"library_version":..., "renders": {...}}."""
    payload = json.dumps({"cases": cases}, allow_nan=False)
    tried = []
    for py in (os.environ.get("RUNNER_HARMONY_PYTHON"), sys.executable):
        if not py:
            continue
        rc, out, errtext = _run_captured([py, HARMONY_SCRIPT], payload)
        if rc == 0:
            return json.loads(out), None
        tried.append("%s: %s" % (py, errtext.strip().splitlines()[-1]
                                 if errtext.strip() else "exit %d" % rc))
    return None, "; ".join(tried)


def _harmony_meta(doc, how):
    """The provenance a harmony render set is recorded with: its source
    (live library or committed fixture, with the library version), the
    digest of the renders, and when they were made."""
    return {"source": "%s:openai-harmony %s"
                      % (how, doc.get("library_version", "?")),
            "sha256": sha(json.dumps(doc["renders"], sort_keys=True, allow_nan=False)),
            "fetched_at": doc.get("generated_at", "live")}


def harmony_oracle(cases):
    """(renders, meta, rot, err) for the harmony family."""
    live, lerr = harmony_render_live(cases)
    fixture = None
    if os.path.exists(HARMONY_FIXTURE):
        with open(HARMONY_FIXTURE) as f:
            fixture = json.load(f)
    if live:
        rot = []
        if fixture:
            stale = [c for c, t in live["renders"].items()
                     if fixture.get("renders", {}).get(c) != t]
            if fixture.get("library_version") != live["library_version"]:
                rot.append(
                    "STALE HARMONY ORACLE: the committed fixture was recorded "
                    "from openai-harmony %s, the installed library is %s. "
                    "Regenerate: make template-conformance-harmony-oracle"
                    % (fixture.get("library_version"),
                       live["library_version"]))
            elif stale:
                rot.append(
                    "STALE HARMONY ORACLE: %d case(s) render differently from "
                    "the committed fixture (%s). The fixture is what a machine "
                    "without the library compares against, so it must not "
                    "drift. Regenerate: make template-conformance-harmony-"
                    "oracle" % (len(stale), ", ".join(sorted(stale)[:4])))
        return live["renders"], _harmony_meta(live, "lib"), rot, None
    if fixture:
        return fixture["renders"], _harmony_meta(fixture, "fixture"), [], None
    return None, None, [], (
        "the harmony oracle is the openai-harmony library, and neither the "
        "library nor the committed fixture %s is available (%s). Install it "
        "(pip install openai-harmony), point RUNNER_HARMONY_PYTHON at an "
        "interpreter that has it, or restore the fixture."
        % (os.path.relpath(HARMONY_FIXTURE, ROOT), lerr))


def harmony_cases(fam):
    """The matrix as the harmony oracle script wants it."""
    out = []
    for cid, msgs, add_gen, _thinking, omsgs, _rf in matrix(fam):
        out.append({"id": cid,
                    "messages": omsgs if omsgs is not None else msgs,
                    "add_generation_prompt": add_gen,
                    "tools": TOOLS if "tool" in cid else None})
    return out


def write_harmony_fixture():
    """Re-record the committed harmony oracle from the installed library."""
    fam = FAMILIES["harmony"]
    doc, err = harmony_render_live(harmony_cases(fam))
    if not doc:
        print("REFUSING to write the harmony oracle fixture: the "
              "openai-harmony library is not importable (%s)." % err)
        print("The fixture is a RECORDING of the library. Writing one without "
              "it would invent the oracle it is supposed to preserve.")
        return EXIT_NOT_CHECKED
    doc = {
        "_README": [
            "The HARMONY oracle, rendered from the openai-harmony library.",
            "",
            "gpt-oss's wire format is defined by that library and its",
            "docs/format.md, not by the jinja chat_template in the GGUF --",
            "the jinja is a reimplementation with gaps it cannot close (no",
            "content_type field, so it can never emit <|constrain|>).",
            "",
            "This file exists so a machine WITHOUT the library still checks",
            "harmony rather than skipping it. When the library IS installed",
            "the gate renders live and verifies this file still matches; a",
            "mismatch is reported, not accepted.",
            "",
            "Regenerate (needs the library):",
            "    make template-conformance-harmony-oracle",
            "Adding a case to the matrix requires regenerating this file, or",
            "that case reports NOT CHECKED on a machine without the library.",
        ],
        "library_version": doc["library_version"],
        "generated_by": "scripts/template-conformance.py "
                        "--write-harmony-oracle",
        "generated_at": datetime.datetime.now(
            datetime.timezone.utc).replace(microsecond=0).isoformat(),
        "renders": doc["renders"],
    }
    with open(HARMONY_FIXTURE, "w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print("wrote %s: %d cases from openai-harmony %s"
          % (os.path.relpath(HARMONY_FIXTURE, ROOT), len(doc["renders"]),
             doc["library_version"]))
    return EXIT_OK


# ------------------------------------------------------- jinja (reference)

# The callables transformers installs on its template environment, as the
# reference templates expect them: `_jinja_raise_exception`, `_jinja_tojson` with json.dumps'
# defaults, and `_jinja_strftime_now`.
def _jinja_raise_exception(message):
    # imported here: jinja_env's import is local to it, and a bare
    # TemplateError raised NameError, which lost the template's message
    from jinja2.exceptions import TemplateError
    raise TemplateError(message)


def _jinja_tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                      separators=separators, sort_keys=sort_keys, allow_nan=False)


def _jinja_strftime_now(fmt):
    return datetime.datetime.now().strftime(fmt)


def _generation_block_class():
    import jinja2.ext

    class GenerationBlock(jinja2.ext.Extension):
        """transformers' AssistantTracker without the tracking: the body
        of a {% generation %} block renders as written."""
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",),
                                           drop_needle=True)

    return GenerationBlock


def jinja_env():
    import jinja2.ext
    generation_block = _generation_block_class()
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    # transformers' _compile_jinja_template, reproduced: trim_blocks and
    # lstrip_blocks are ON there, and getting them wrong manufactures fake
    # whitespace drift in every template that indents its {% %} tags.
    # `{% generation %}` / `{% endgeneration %}` are HuggingFace's
    # assistant-masking markers (they tell a trainer which span is the
    # assistant's), parsed by transformers' AssistantTracker extension as a
    # BLOCK tag whose body renders unchanged. Being block tags, trim_blocks
    # and lstrip_blocks apply to them, so they are parsed the same way here
    # (generation_block) rather than deleted from the source: deleting them
    # joined the whitespace on both sides, which hid the blank lines Trinity
    # Nano's template writes around each assistant turn (TMPL_TRINITY) and
    # the newline after K2-Horizon's assistant header.
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[jinja2.ext.loopcontrols,
                                                    generation_block])
    env.filters["tojson"] = _jinja_tojson
    env.globals["raise_exception"] = _jinja_raise_exception
    env.globals["strftime_now"] = _jinja_strftime_now
    return env


def render_reference(env, tmpl_src, meta, msgs, add_gen, thinking,
                     thinking_var, tools, response_format=None):
    kwargs = dict(messages=msgs, add_generation_prompt=add_gen,
                  bos_token=meta.get("bos_token") or "",
                  eos_token=meta.get("eos_token") or "")
    if tools:
        kwargs["tools"] = tools
    if response_format is not None:
        kwargs["response_format"] = response_format
    if thinking_var and thinking in ("on", "off"):
        kwargs[thinking_var] = (thinking == "on")
    if thinking.startswith(("effort:", "number:")):
        value = thinking.split(":", 1)[1]
        kwargs["reasoning_effort"] = float(value) if thinking.startswith("number:") else value
    if thinking.startswith(("kwargs:", "switches:")):
        kwargs.update(json.loads(thinking.split(":", 1)[1]))
    return env.from_string(tmpl_src).render(**kwargs)


# ------------------------------------------------------------ runner side

def build_renderer():
    """Build the runner-side driver. Returns (path, err).

    Through `make`, not a hand-rolled cc line: the driver #includes
    src/server.c and therefore needs the same object set, CFLAGS and platform
    LDFLAGS the server itself is built with (Metal on macOS, winsock on
    Windows). Reproducing that here is exactly the kind of second copy of
    runner's build that this harness just finished deleting from its render
    path.
    """
    exe = "template-conformance-render"
    if sys.platform.startswith("win"):
        exe += ".exe"
    out = os.path.join(ROOT, exe)
    rc, mkout, mkerr = _run_captured(["make", "-C", ROOT, exe])
    if rc or not os.path.exists(out):
        return None, ("cannot build the runner-side renderer (make %s):\n%s%s"
                      % (exe, mkout[-2000:], mkerr[-2000:]))
    return out, None


def run_renderer(binary, payload):
    rc, out, err = _run_captured([binary], json.dumps(payload, allow_nan=False))
    if rc:
        raise SystemExit("runner renderer failed: %s" % err)
    if not out:
        # Distinguish "the driver printed nothing" from "the JSON was bad",
        # because those have completely different causes and the bare
        # json.loads TypeError named neither.
        raise SystemExit("runner renderer produced no output (exit 0). "
                         "stderr:\n%s" % (err[-2000:] or "(empty)"))
    return json.loads(out)


def render_runner(binary, cases, family=None):
    """id -> (prompt, error, prompt_ids). error is None on a successful
    render; prompt_ids are the ids the server would feed for it (prompt-mode
    encoding of the marked render), present when the case named a `gguf`."""
    # Kvist and older Muse files share a template. The server distinguishes
    # them using the model header. Network-only CI has the pinned Jinja but
    # no model, so provide the published Kvist geometry for text rendering.
    # A real header always wins. The temporary header contains no vocabulary
    # and cannot stand in for a pinned tokenizer in the token check.
    if family == "kvist" and cases and not any(c.get("gguf") for c in cases):
        geometry = {"block_count": 52, "embedding_length": 5760, "feed_forward_length": 10240,
                    "attention.head_count": 24, "attention.head_count_kv": 2,
                    "attention.key_length": 128, "attention.value_length": 128}
        kvs = [ks("general.architecture", "muse-glimmer"), ks("tokenizer.chat_template", cases[0]["chat_template"])]
        kvs.extend(ku("muse-glimmer." + k, v) for k, v in geometry.items())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "kvist.gguf")
            write_gguf(path, [], kvs, announce=False)
            doc = run_renderer(binary, {"cases": [dict(c, gguf=path) for c in cases]})
    else:
        doc = run_renderer(binary, {"cases": cases})
    return {r["id"]: (r["prompt"], r.get("error"), r.get("prompt_ids"))
            for r in doc["results"]}


# --------------------------------------------------------- the token check
#
# The gate compares TEXT, and text is not what the model reads. Whitespace
# that looks cosmetic in a diff is not cosmetic to a tokenizer: `[INST] X
# [/INST]` and `[INST] X[/INST]` are different SentencePiece sequences, and
# that difference -- one extra token per occurrence on
# Mistral-7B-Instruct-v0.3, measured on hardware -- is exactly the defect the
# first family in the fix campaign has. A text-only gate cannot tell whether a
# renderer fix changed what the model actually sees, or only how the diff
# reads.
#
# So the check is ALWAYS ON wherever it can run, rather than a mode or a
# per-family opt-in:
#
#   * a separate mode would not be running during the campaign it exists to
#     protect, and
#   * a per-family opt-in makes "nobody enabled it here" indistinguishable
#     from "it passed", which is the failure this whole script is against.
#
# It runs for any family whose pinned tokenizer file (R6.166) is on the shelf,
# needs no flag, and reports THREE states per case exactly as the text check
# does: agreed, differed, or NOT CHECKED because that file was not found (or
# was refused: not the pinned file).
# NOT CHECKED is never folded into the pass -- it is counted, printed, and
# named in the final line. `--require-tokens` promotes it to exit 2, which is
# what the per-family fix runs should use.

# R6.166: every tokenizer file a family can read is pinned to a published file (repository,
# revision, sha256, size), so an admission that rested on one can be repeated by anyone; a run
# names the file it used and that file's sha256 on the family's line.
TOKENIZER_SOURCES = os.path.join(ROOT, "tests", "compatibility", "tokenizer-sources.json")
_SHA_MEMO = {}


def tokenizer_record(path=None):
    """{family: {file, source{repo, revision, file, sha256, bytes}, derived_sha256, ...}}."""
    try:
        with open(path or TOKENIZER_SOURCES, encoding="utf-8") as f:
            return json.load(f).get("families", {})
    except FileNotFoundError:
        return {}


def tokenizer_pins(path=None):
    """{derived file name: {"sha256": its pinned sha256, ...}}: what tok_label checks a file against."""
    return {r["file"]: dict(r, sha256=r["derived_sha256"]) for r in tokenizer_record(path).values()}


ALLOW_UNPINNED = False   # --allow-unpinned: the one visible escape (R6.166)
MISSELECTED = []         # families whose pinned reference selects another family (R6.147.1.1)
SELECTED = []            # families whose pinned reference selects itself
UNPINNED = set()         # families that ran on a file that is not the pinned one
REFUSED = {}             # family -> why its tokenizer file was refused


def _pinned_file(n, rec, what):
    base = os.environ.get("RUNNER_MODELS_DIR") or os.path.join(ROOT, "models")
    p = os.path.join(base, rec["file"])
    if not os.path.exists(p):
        s = rec["source"]
        return None, ("%s not present (make it: scripts/derive-tokenizer-gguf.py --repo %s --revision %s --file %s "
                      "--out %s)" % (p, s["repo"], s["revision"], s["file"], p))
    got = file_sha256(p)
    if got != rec["derived_sha256"]:
        if not ALLOW_UNPINNED:
            return None, ("REFUSED: %s (%s) has sha256 %s, not the pinned %s (--allow-unpinned runs it, and the "
                          "result is not an admission)" % (p, what, got, rec["derived_sha256"]))
        UNPINNED.add(n)
    return p, None


def template_resolve(n):
    """(path or None, why not): the GGUF a ("gguf", ...) family's template oracle is read from: its pinned
    tokenizer file when the record says the template comes from the same source, else its own pin."""
    rec = tokenizer_record().get(n)
    t = (rec or {}).get("template")
    if not t:
        return None, "no pinned template GGUF for %s in %s" % (n, os.path.relpath(TOKENIZER_SOURCES, ROOT))
    path, why = _pinned_file(n, rec if t == "tokenizer" else t, "the template GGUF")
    if why and why.startswith("REFUSED"):
        REFUSED[n] = why
    return path, why


def tokenizer_resolve(n):
    """(path or None, why not): the family's pinned tokenizer file on the shelf. A file there whose
    sha256 is not the pinned one is REFUSED (a gate does not run on a file it cannot name), unless
    --allow-unpinned, which uses it and marks the family UNPINNED."""
    rec = tokenizer_record().get(n)
    if not rec:
        return None, "no pinned tokenizer source for %s in %s" % (n, os.path.relpath(TOKENIZER_SOURCES, ROOT))
    return _pinned_file(n, rec, "the tokenizer file")


def file_sha256(path):
    if path not in _SHA_MEMO:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _SHA_MEMO[path] = h.hexdigest()
    return _SHA_MEMO[path]


def tok_label(path, pins):
    """`tok:<file> sha256:<hash>`, and whether the file is the one the record pins."""
    name = os.path.basename(path)
    sha = file_sha256(path)
    label = "tok:%s sha256:%s" % (name, sha)
    pin = pins.get(name)
    if pin and pin.get("sha256") != sha and ALLOW_UNPINNED:
        label += " UNPINNED (pinned sha256 %s; this result is not an admission)" % pin.get("sha256")
    elif not pin:
        label += " (no pinned source in %s)" % os.path.relpath(TOKENIZER_SOURCES, ROOT)
    elif pin.get("sha256") != sha:
        label += " (NOT the pinned file: %s pins sha256 %s)" % (name, pin.get("sha256"))
    return label


def token_check(binary, jobs):
    """jobs: [(id, gguf, want_text, mine_ids)] -> id -> (verdict, detail).

    The reference side is its text encoded the way the reference tokenizer
    reads a rendered prompt (every added token recognised). The runner side
    is NOT its text re-encoded: it is the ids the server feeds, prompt-mode
    encoding of the marked render, where a control token is read only in the
    template's own bytes. Re-encoding the stripped text would compare the
    two renderers under a tokenization production never uses, and it did:
    Qwen 3.8's generation prompt passed `<think>` as three text tokens for a
    week of byte-conformant renders."""
    if not jobs:
        return {}
    payload = []
    for cid, gguf, want, _mine_ids in jobs:
        payload.append({"id": cid + " #ref", "gguf": gguf, "text": want})
    doc = run_renderer(binary, {"tokenize": payload})
    got = {t["id"]: t for t in doc["tokens"]}
    out = {}
    for cid, _g, _w, mine_ids in jobs:
        ref = got.get(cid + " #ref")
        if not ref or ref["ids"] is None or mine_ids is None:
            why = ((ref or {}).get("error")
                   or "the driver returned no prompt-mode ids for the render")
            out[cid] = ("NOT-CHECKED", why)
            continue
        a, b = ref["ids"], mine_ids
        if a == b:
            out[cid] = ("same", {"n": len(a), "delta": 0})
        else:
            out[cid] = ("differ", {"n": len(a), "delta": len(b) - len(a),
                                   "at": first_diff_at(a, b),
                                   "ref_ids": a, "mine_ids": b})
    return out


# ----------------------------------------------------------- the allowlist
#
# Deviations runner takes ON PURPOSE. Each `patch` rewrites the ORACLE text
# into what runner would legitimately produce, so what survives into the diff
# is unexplained. Loaded from JSON so the policy is one reviewable file rather
# than lambdas buried in a script, and so a citation can be re-verified.

# A TOKEN-ONLY deviation (R2.4.11): a case whose two renders are byte-identical
# but whose tokens differ ON PURPOSE. Runner reads a control token only in the
# template's own bytes, so one the CALLER spelled in its content is text
# (tests/test_prompt_marks.c), where the reference tokenizer reads it as the
# control token. It names one case and carries no patch; it is accepted only
# when token_only_verdict verifies the changed controls or caller_bpe_verdict
# verifies both exact encodings of a literal and all surrounding tokens.
TOKEN_ONLY = "token-only"
TOKEN_ONLY_CITE = "tests/test_prompt_marks.c"
# GGUF token types the reference reads in text: CONTROL and USER_DEFINED
CONTROL_TYPES = (3, 4)


class Deviation:
    def __init__(self, raw):
        self.id = raw["id"]
        self.family = raw["family"]
        self.why = raw.get("why", "")
        self.cites = [c for c in (raw.get("cite"),
                                  raw.get("corroborating_cite")) if c]
        self.kind = raw.get("kind", "text")
        self.case = raw.get("case")
        self.runner_error = raw.get("runner_error", "")
        self.caller_bpe = raw.get("caller_bpe")
        if self.caller_bpe is not None and (self.kind != TOKEN_ONLY or
                not isinstance(self.caller_bpe, dict) or
                not isinstance(self.caller_bpe.get("text"), str) or
                any(not isinstance(self.caller_bpe.get(k), list) for k in ("plain", "added"))):
            raise SystemExit("allowlist: %s: invalid caller_bpe literal or token lists" % self.id)
        if self.kind in (TOKEN_ONLY, "refusal"):
            if not self.case or "patch" in raw:
                raise SystemExit("allowlist: %s: a token-only deviation names "
                                 "one `case` and carries no `patch`" % self.id)
            self.patch_spec = None
        elif self.kind == "text":
            self.patch_spec = raw["patch"]
        else:
            raise SystemExit("allowlist: %s: unknown kind %r" % (self.id, self.kind))
        if self.kind == "refusal" and not self.runner_error:
            raise SystemExit("allowlist: %s: a refusal requires runner_error" % self.id)
        self.used = 0

    def key(self):
        return self.id.split("/", 1)[-1]


def refusal_matches(dev, oracle, refused, runner_error):
    """A refusal never substitutes for a missing oracle or an unrelated error."""
    return (isinstance(oracle, str) and refused is not None and
            refused[0] == "runner" and bool(runner_error) and
            bool(dev.runner_error) and dev.runner_error in runner_error)


def compile_patch(dev, bos):
    """Turn a declarative patch spec into (oracle_text, case_messages) ->
    oracle_text. Only a builtin reads the messages."""
    spec = dev.patch_spec
    op = spec.get("op")
    if op == "strip-bos":
        b = bos or "\0"
        return lambda s, msgs=None: s[len(b):] if s.startswith(b) else s
    if op == "drop-first-match":
        rx = re.compile(spec["pattern"],
                        re.S if spec.get("dotall") else 0)
        return lambda s, msgs=None: rx.sub("", s, count=1)
    if op == "builtin":
        fn = BUILTIN_PATCHES.get(spec["name"])
        if not fn:
            raise SystemExit("allowlist %s: unknown builtin %r"
                             % (dev.id, spec["name"]))
        return fn
    raise SystemExit("allowlist %s: unknown patch op %r" % (dev.id, op))


# harmony's generation prompt is the one deviation that is conditional on the
# rendered text rather than a fixed rewrite: runner primes the analysis
# channel only when there are NO tools (with tools it leaves the header bare
# so the constrained recipient stays reachable). "namespace functions" is how
# the harmony reference spells a tool declaration block.
def _harmony_prime_analysis(s, msgs=None):
    if s.endswith("<|start|>assistant") and "namespace functions" not in s:
        return s + "<|channel|>analysis<|message|>"
    return s


# Mistral v0.3 and Nemo fold the system text into the user turn on
# `loop.last`, so a conversation that ends in anything but a user turn (a
# tool result, a prefill) renders with the system prompt dropped. Runner
# folds it into the LAST USER turn, as mistral-common's own encoder does;
# this puts it where runner does, and only on such a case.
def _mistral_system_on_last_user(s, msgs=None):
    if not msgs or msgs[0].get("role") != "system" or msgs[-1].get("role") == "user":
        return s
    users = [m for m in msgs if m.get("role") == "user"]
    if not users or not isinstance(users[-1].get("content"), str):
        return s
    tail = users[-1]["content"] + "[/INST]"
    at = s.rfind(tail)
    if at < 0:
        return s
    return s[:at] + msgs[0]["content"] + "\n\n" + s[at:]


# Muse-Glimmer-1.5 renders strftime_now's date unless the caller names one;
# runner writes only a caller's (render_muse15). Only TODAY's line is dropped
# (or yesterday's, across midnight), so a caller's pinned date stays compared.
def _muse15_live_date(s, msgs=None):
    now = datetime.datetime.now()
    for day in (now, now - datetime.timedelta(days=1)):
        line = "\n\nCurrent date: %s." % day.strftime("%Y-%m-%d")
        if line in s:
            return s.replace(line, "", 1)
    return s


BUILTIN_PATCHES = {"harmony-prime-analysis": _harmony_prime_analysis,
                   "mistral-system-on-last-user": _mistral_system_on_last_user,
                   "muse15-live-date": _muse15_live_date}


def load_allowlist(path):
    with open(path) as f:
        doc = json.load(f)
    devs = {}
    seen = set()
    # A caller literal may recur in several conversations that share a
    # vocabulary. Keep one pair of encodings, but validate and report each
    # named family/case independently, including citations and stale entries.
    entries = list(doc["deviations"])
    for group in doc.get("caller_literals", []):
        if not isinstance(group.get("caller_bpe"), dict):
            raise SystemExit("allowlist: a caller literal needs both encodings")
        for family in group["families"]:
            for case in group["cases"]:
                entries.append(dict(group, id=f"{family}/{case}-caller-tags",
                                    kind=TOKEN_ONLY, family=family, case=case))
    token_cases = set()
    for raw in entries:
        d = Deviation(raw)
        if d.kind == TOKEN_ONLY:
            if (d.family, d.case) in token_cases:
                raise SystemExit(f"allowlist: duplicate token case {d.family}/{d.case}")
            token_cases.add((d.family, d.case))
        if d.id in seen:
            raise SystemExit("allowlist: duplicate id %s" % d.id)
        seen.add(d.id)
        devs.setdefault(d.family, []).append(d)
    return devs


def check_citations(devs, families):
    """Re-verify every citation. Returns a list of rot messages."""
    rot = []
    cache = {}
    for fam in families:
        for d in devs.get(fam, []):
            if not d.why.strip():
                rot.append("%s: no `why` -- an unexplained deviation is a bug,"
                           " not an allowlist entry" % d.id)
            if not d.cites:
                rot.append("%s: no `cite` -- an entry that cannot cite a "
                           "reason is an unfixed bug, move it to the baseline"
                           % d.id)
            if d.kind == TOKEN_ONLY and not any(
                    c.get("file") == TOKEN_ONLY_CITE for c in d.cites):
                rot.append("%s: a token-only deviation must cite %s, the rule "
                           "it rests on" % (d.id, TOKEN_ONLY_CITE))
            for c in d.cites:
                rot += check_one_citation(d.id, c, cache)
    return rot


def caller_text(msgs, join_parts=False):
    """Every string a case's messages carry (content, parts, reasoning, call
    arguments, results), joined: what the caller supplied."""
    out = []
    def walk(v):
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(msgs)
    if join_parts:
        for msg in msgs:
            parts = msg.get("content")
            if isinstance(parts, list) and all(isinstance(p, dict) and p.get("type") == "text"
                                              and isinstance(p.get("text"), str) for p in parts):
                out.append("".join(p["text"] for p in parts))
    return "\n".join(out)


def token_only_verdict(text_identical, ref_ids, mine_ids, vocab_tokens,
                       vocab_types, caller):
    """(accepted, why) for a token-only deviation. Accepted only when the
    render text is byte-identical with no patch applied and, aligning the two
    id sequences, every reference-side id in a differing span is a control
    token (vocab_types in CONTROL_TYPES) whose spelling is in `caller`, with no
    differing span empty on the reference side."""
    if not text_identical:
        return False, "the render text is not byte-identical"
    spelled = []
    ops = difflib.SequenceMatcher(None, ref_ids, mine_ids,
                                  autojunk=False).get_opcodes()
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        if i1 == i2:
            return False, ("runner ids %s at %d have no reference counterpart"
                           % (mine_ids[j1:j2], j1))
        for t in ref_ids[i1:i2]:
            if not (0 <= t < len(vocab_types)) or vocab_types[t] not in CONTROL_TYPES:
                sp = vocab_tokens[t] if 0 <= t < len(vocab_tokens) else None
                return False, ("reference id %d (%r) at %d is not a control "
                               "token" % (t, sp, i1))
            sp = vocab_tokens[t]
            if sp not in caller:
                return False, ("control token %d %r is not spelled in the "
                               "caller's content" % (t, sp))
            spelled.append(sp)
    if not spelled:
        return False, "the two token sequences agree"
    return True, ("caller-spelled %s read as text (%d reference ids)"
                  % (", ".join(sorted(set(spelled))), len(spelled)))


def caller_bpe_verdict(text_identical, ref_ids, mine_ids, vocab, types, caller, pin):
    """Check a complete caller literal where ordinary BPE merges across tag boundaries.

    Both encodings must spell that literal, and the substitution must explain
    the entire difference. Limit this proof to printable ASCII and LF in a
    byte-level BPE vocabulary. The normal token-only rule stays separate.
    """
    if not text_identical:
        return False, "the render text is not byte-identical"
    text, added, plain = pin["text"], pin["added"], pin["plain"]
    if not text or text not in caller or not all(c == "\n" or " " <= c <= "~" for c in text):
        return False, "the pinned literal is absent from caller text or outside the supported alphabet"
    if any(type(t) is not int or not 0 <= t < min(len(vocab), len(types)) for t in added + plain):
        return False, "unknown token in pinned encodings"
    if not any(types[t] in CONTROL_TYPES for t in added) or any(types[t] != 1 for t in plain):
        return False, "expected added tokens in the reference and ordinary tokens in the data"
    encoded = text.replace(" ", "Ġ").replace("\n", "Ċ")
    if any("".join(vocab[t] for t in seq) != encoded for seq in (added, plain)):
        return False, "the two pinned encodings must spell the same caller text"
    starts = [i for i in range(len(ref_ids)) if ref_ids[i:i + len(added)] == added]
    if len(starts) != 1:
        return False, "expected the pinned literal exactly once in the reference"
    i = starts[0]
    if mine_ids != ref_ids[:i] + plain + ref_ids[i + len(added):]:
        return False, "the pinned data encoding does not explain the complete token difference"
    return True, "caller literal read as plain text with its adjacent BPE merges"


_VOCAB = {}


def gguf_vocab(path):
    """(tokens, token_types) from a GGUF header, cached per path."""
    if path not in _VOCAB:
        with open(path, "rb") as f:
            kv, _t, _e = read_header(f)
        _VOCAB[path] = (kv.get("tokenizer.ggml.tokens") or [],
                        kv.get("tokenizer.ggml.token_type") or [])
    return _VOCAB[path]


def check_one_citation(did, c, cache):
    path = os.path.join(ROOT, c["file"])
    if path not in cache:
        try:
            with open(path, encoding="utf-8") as f:
                cache[path] = f.read().splitlines()
        except OSError:
            cache[path] = None
    lines = cache[path]
    if lines is None:
        return ["%s: cited file %s does not exist" % (did, c["file"])]
    m = re.match(r"^(\d+)(?:-(\d+))?$", str(c.get("lines", "")))
    if not m:
        return ["%s: cite.lines %r is not N or N-M"
                % (did, c.get("lines"))]
    lo = int(m.group(1))
    hi = int(m.group(2) or lo)
    anchor = c.get("anchor")
    if not anchor:
        return ["%s: cite has no `anchor`; a bare line number cannot be "
                "re-verified and rots on the next edit" % did]
    if lo < 1 or hi > len(lines):
        return ["%s: %s:%s is past the end of the file (%d lines)"
                % (did, c["file"], c["lines"], len(lines))]
    if anchor in "\n".join(lines[lo - 1:hi]):
        return []
    # STALE vs DEAD: say which, and where it went.
    hits = [i + 1 for i, ln in enumerate(lines) if anchor in ln]
    if hits:
        return ["STALE CITATION %s: anchor %r is no longer in %s:%s -- it is "
                "now at line %s. Update cite.lines."
                % (did, anchor, c["file"], c["lines"],
                   ",".join(map(str, hits)))]
    return ["DEAD CITATION %s: anchor %r is gone from %s entirely. The reason "
            "this deviation was allowed no longer exists in the source; "
            "re-justify it or treat the difference as a bug."
            % (did, anchor, c["file"])]


# ------------------------------------------------------------- the baseline
#
# Differences that are KNOWN BUGS. Not permission -- a backlog. Each entry
# carries a status and an excerpt so the file reads as a bug list, and a
# digest so a difference that CHANGES SHAPE is not mistaken for the one that
# was signed off.

def diff_digest(want, mine):
    return sha(_denow(want) + "\x00" + _denow(mine))


def _denow(s):
    """Neutralise today's date so a backlog entry does not expire at midnight.

    Only TODAY's date in the formats the reference templates actually use is
    substituted -- a general \\d{4}-\\d{2}-\\d{2} scrub would also hide a
    hard-coded date, which is exactly the kind of drift this gate is for.
    """
    now = datetime.datetime.now()
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %Y"):
        s = s.replace(now.strftime(fmt), "<TODAY>")
    return s


def first_diff_at(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def excerpt(s, at, width=90):
    lo = max(0, at - 20)
    return repr(s[lo:lo + width])


def load_baseline(path):
    if not os.path.exists(path):
        return {"version": 1, "oracles": {}, "known_differences": []}
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------ main

def missing_token_checks(tokens, tok_missing):
    """Report gaps before either accepting a run or writing its baseline."""
    if tok_missing:
        print("\nNOT CHECKED: --require-tokens, and %d families had no tokenizer." % len(tok_missing))
    unread = sorted(cid for cid, (verdict, _) in tokens.items() if verdict == "NOT-CHECKED")
    if unread:
        first = unread[0]
        print("\nNOT CHECKED: %d cases got no token comparison despite a local tokenizer (%s: %s)."
              % (len(unread), first, tokens[first][1]))
    return bool(tok_missing or unread)


def encoder_compare(n, fam, cases, got, results, binary, tok_gguf):
    """Runner against the Qwen4 encoder on every case: both refuse, one refuses, the text, then the ids. Returns
    the token verdicts of the cases whose text was compared with the template (cid_full -> verdict), the
    encoder's ids being the reference; where the encoder cannot run they are NOT CHECKED. A second, independent
    reading of the ids: the encoder's own segments tokenized by the family's GGUF tokenizer (data segments with
    no added token recognised), which must give the tiktoken ids."""
    import collections
    compared = {c for fn, c, v, _d in results
                if fn == n and v not in ("cannot-express", "NOT-CHECKED", "extension", "intentional-refusal")}
    doc, why = qwen4_encoder_reference(fam, cases)
    state = ENCODER.setdefault(n, {"counts": collections.Counter(), "findings": [], "why": why, "meta": None,
                                   "gguf": collections.Counter()})
    if doc is None:
        return {"%s/%s" % (n, c): ("NOT-CHECKED", why) for c in compared}
    state["meta"] = {"pins": doc.get("pins"), "versions": doc.get("versions")}
    enc = {r["id"]: r for r in doc["results"]}
    tokens = {"%s/%s" % (n, c): ("NOT-CHECKED", "no token IDs from runner or encoder")
              for c in compared}
    seg_jobs = []
    for case in cases:
        cid = case[0]
        mine, mine_err, mine_ids = got[cid]
        e = enc[cid]
        if e.get("error") and mine_err:
            status = "both refuse"
        elif e.get("error"):
            status = "encoder refuses, runner renders"
            state["findings"].append("%s/%s: the encoder refuses (%s); runner renders it" % (n, cid, e["error"]))
        elif mine_err:
            status = "runner refuses, encoder renders"
            state["findings"].append("%s/%s: runner refuses (%s); the encoder renders it" % (n, cid, mine_err))
        elif e["text"] != mine:
            at = first_diff_at(e["text"], mine)
            status = "text differs"
            state["findings"].append("%s/%s: text differs from the encoder's at byte %d: %r vs %r"
                                     % (n, cid, at, excerpt(e["text"], at), excerpt(mine, at)))
        elif e["ids"] != mine_ids:
            status = "ids differ"
            state["findings"].append("%s/%s: ids differ from the encoder's at %d (%d vs %d tokens)"
                                     % (n, cid, first_diff_at(e["ids"], mine_ids or []), len(e["ids"]),
                                        len(mine_ids or [])))
        else:
            status = "equal"
        state["counts"][status] += 1
        if cid in compared and not e.get("error") and mine_ids is not None:
            a, b = e["ids"], mine_ids
            tokens["%s/%s" % (n, cid)] = (("same", {"n": len(a), "delta": 0}) if a == b else
                                          ("differ", {"n": len(a), "delta": len(b) - len(a),
                                                      "at": first_diff_at(a, b), "ref_ids": a, "mine_ids": b}))
        if tok_gguf and not e.get("error"):
            for k, (text, special) in enumerate(e["segments"]):
                seg_jobs.append({"id": "%s#%d" % (cid, k), "gguf": tok_gguf, "text": text, "data": not special})
    if seg_jobs:
        segs = {t["id"]: t for t in run_renderer(binary, {"tokenize": seg_jobs})["tokens"]}
        for case in cases:
            e = enc.get(case[0], {})
            if e.get("error") or not tok_gguf:
                continue
            ids, bad = [], None
            for k in range(len(e["segments"])):
                t = segs.get("%s#%d" % (case[0], k)) or {}
                if t.get("ids") is None:
                    bad = t.get("error") or "no ids"
                    break
                ids += t["ids"]
            same = bad is None and ids == e["ids"]
            state["gguf"]["same" if same else "differ"] += 1
            if not same:
                state["findings"].append("%s/%s: the GGUF tokenizer on the encoder's segments %s"
                                         % (n, case[0], bad or "differs from tiktoken at %d"
                                            % first_diff_at(e["ids"], ids)))
    return tokens


def run(args):
    ENCODER.clear()
    names = args.family or list(FAMILIES)
    for n in names:
        if n not in FAMILIES:
            raise SystemExit("unknown family %r (have: %s)"
                             % (n, ", ".join(FAMILIES)))

    devs = load_allowlist(args.allowlist)
    base = load_baseline(args.baseline)
    known = {e["id"]: e for e in base.get("known_differences", [])}
    base_oracles = base.get("oracles", {})

    # ---- oracle side must actually be available, or nothing is "checked"
    not_checked = []
    try:
        env = jinja_env()
    except ImportError:
        print("NOT CHECKED: jinja2 is not installed, so no reference render "
              "could be produced.")
        print("             install it:  %s -m pip install jinja2"
              % os.path.basename(sys.executable))
        print("             (this is NOT a pass: nothing was compared)")
        return EXIT_NOT_CHECKED

    binary, err = build_renderer()
    if err:
        print("NOT CHECKED: %s" % err)
        return EXIT_NOT_CHECKED

    results = []        # (family, case, verdict, detail)
    oracle_meta = {}
    structural = []     # families with no upstream template BY DESIGN
    stale = []          # --refresh failed but a cached oracle was usable
    rot_skips = []      # Family.cannot entries that stopped being true
    rot_extra = []      # oracle-specific rot (the harmony fixture)
    selection_jobs = [] # pinned references runner must select their own family from
    rebased = []        # caches invalidated because the family's source moved
    tokens = {}         # cid_full -> (verdict, detail)
    tok_accepted = {}   # cid_full -> (deviation id, why): token-only, accounted
    tok_refused = {}    # cid_full -> (deviation id, why): token-only, refused
    tok_sources = {}    # family -> the GGUF its tokenizer came from
    tok_missing = {}    # family -> why the token check could not run
    new_drift = changed = fixed = 0
    checked = 0

    for n in names:
        fam = FAMILIES[n]
        if fam.skip:
            # Not an availability problem: there is nothing upstream to
            # conform to. Reported, but it does not make the run incomplete.
            structural.append((n, fam.skip))
            continue
        cases = matrix(fam)

        # ---- harmony: the oracle is a LIBRARY, not a cached template
        harmony_renders = None
        tmpl_src, meta = None, {}
        if fam.source[0] == "harmony":
            harmony_renders, hmeta, hrot, herr = harmony_oracle(
                harmony_cases(fam))
            if herr:
                not_checked.append((n, herr))
                continue
            oracle_meta[n] = hmeta
            rot_extra += hrot
        else:
            jpath = os.path.join(args.oracle_dir, n + ".jinja")
            mpath = os.path.join(args.oracle_dir, n + ".json")
            # The cache is keyed on the SOURCE, not just the family name.
            #
            # Without this, changing where a family's oracle comes from --
            # a different HF repo, a different GGUF, or (as happened here)
            # switching harmony from its jinja to the openai-harmony
            # library -- silently reuses the old basis, and the run goes
            # green against an oracle the configuration no longer names.
            # A cached artifact that outlives the reason it was cached is
            # the same class of bug as every other one this gate exists to
            # catch, so the mismatch invalidates rather than warns.
            cached, why_not = oracle_cache_usable(n, fam, args.oracle_dir)
            if why_not:
                rebased.append(why_not)
            if args.refresh or not cached:
                ok, ferr = fetch_oracle(n, fam, args.oracle_dir)
                if not ok and not cached:
                    not_checked.append((n, ferr))
                    continue
                if not ok:
                    # A refresh that failed with a usable cache still checks
                    # something; say loudly that the oracle may be stale
                    # rather than throwing away a comparison we can make.
                    stale.append((n, ferr))
            tmpl_src = open(jpath).read()
            if fam.template_sha256 and hashlib.sha256(tmpl_src.encode("utf-8")).hexdigest() != fam.template_sha256:
                # a cached copy answers for the pin only if it is the pinned text
                not_checked.append((n, "REFUSED: the cached oracle %s is not the pinned template %s "
                                       "(--refresh re-reads it at %s)" % (jpath, fam.template_sha256, fam.revision or oracle_source(n, fam))))
                continue
            if fam.selects_itself:
                selection_jobs.append({"id": n, "chat_template": tmpl_src})
            with open(mpath) as f:
                meta = json.load(f)
            oracle_meta[n] = {"source": meta.get("source", "?"),
                              "sha256": meta.get("sha256") or sha(tmpl_src),
                              "fetched_at": meta.get("fetched_at", "?")}

        fam_devs = devs.get(n, [])
        tok_devs = {d.case: d for d in fam_devs if d.kind == TOKEN_ONLY}
        patches = [(d, compile_patch(d, meta.get("bos_token")))
                   for d in fam_devs if d.kind == "text"]

        tok_gguf, tok_why = tokenizer_resolve(n)
        if tok_why and tok_why.startswith("REFUSED"):
            REFUSED[n] = tok_why
        # The oracle's own text goes along: the server reads a model's
        # publisher default system prompt out of its chat template, and this
        # harness drives the handlers with no model loaded.
        jobs = [{"id": cid, "template": fam.runner,
                 "chat_template": tmpl_src if fam.source else None,
                 "add_generation_prompt": add_gen,
                 "request": request_body(fam, msgs, thinking,
                                         case_tools(cid), rf),
                 **({"gguf": tok_gguf} if tok_gguf else {})}
                for cid, msgs, add_gen, thinking, _om, rf in cases]
        got = render_runner(binary, jobs, n)

        if tok_gguf:
            tok_sources[n] = tok_gguf
        else:
            tok_missing[n] = ("%s. The text comparison ran; the TOKEN comparison did not." % tok_why)
        tok_jobs = []
        tok_ctx = {}    # cid_full -> (tokenizer GGUF, the caller's text)

        for cid, msgs, add_gen, thinking, omsgs_override, rf in cases:
            cid_full = "%s/%s" % (n, cid)
            tools = case_tools(cid)
            declined = fam.cannot.get(cid)
            omsgs = omsgs_override if omsgs_override is not None else msgs
            if tools and fam.oracle_tool_shape == "flat-string":
                # apertus: declarations flattened out of the OpenAI wrapper,
                # arguments left as the wire's JSON string. Both are what its
                # template reads; feeding it the common shape raises rather
                # than rendering, which is not a conformance answer.
                tools = [t.get("function", t) for t in tools]
            elif tools:
                # Reference templates assume tool_call.arguments is a MAPPING:
                # muse raises outright on a string, harmony/qwen/granite run
                # it through |_jinja_tojson and would double-encode one. OpenAI wire
                # format is a JSON string, which is what runner is handed.
                # Parsing it for the oracle side compares the two renderers on
                # the same call rather than on an input the template rejects.
                omsgs = json.loads(json.dumps(omsgs, allow_nan=False))
                for m in omsgs:
                    for c in m.get("tool_calls") or []:
                        value = c["function"]["arguments"]
                        c["function"]["arguments"] = {} if n == "inkling2" and value == "" else json.loads(value)
            mine, mine_err, mine_ids = got[cid]

            refused = None
            want = None
            if harmony_renders is not None:
                want = harmony_renders.get(cid)
                if want is None:
                    # A case the committed fixture predates. Never silently
                    # skipped: with no library to render it live, this case
                    # was not compared, and that is exit 2.
                    refused = ("reference",
                               "no harmony oracle for this case. The library "
                               "is not installed and the committed fixture "
                               "predates the case. Regenerate: make "
                               "template-conformance-harmony-oracle")
            else:
                try:
                    want = render_reference(env, tmpl_src, meta, omsgs,
                                            add_gen, thinking,
                                            fam.thinking_var, tools, rf)
                except Exception as e:                      # noqa: BLE001
                    refused = ("reference", "%s: %s" % (type(e).__name__, e))
            if refused is None and mine_err:
                refused = ("runner", mine_err)

            # An intentional API refusal is permitted only for its named case,
            # a successfully rendered oracle and the exact documented error.
            refusal = next((d for d in fam_devs if d.kind == "refusal" and d.case == cid), None)
            if refusal and not args.raw:
                if not refusal_matches(refusal, want, refused, mine_err):
                    rot_skips.append("STALE REFUSAL %s: oracle/refusal no longer matches" % refusal.id)
                else:
                    refusal.used += 1
                results.append((n, cid, "intentional-refusal", refusal.why))
                continue

            # ---- a deliberate extension beyond the publisher (Family.extensions)
            ext = fam.extensions.get(cid)
            if ext:
                sec_name, expected_error, why = ext
                failures = len(rot_skips)
                if refused != ("reference", expected_error):
                    rot_skips.append("STALE EXTENSION %s: publisher refusal changed (%s)" % (cid_full, refused))
                elif mine_err:
                    rot_skips.append("STALE EXTENSION %s: runner refuses it (%s); declare it a publisher "
                                     "rejection in Family.cannot instead" % (cid_full, mine_err))
                else:
                    sec, sec_why = secondary_oracle(sec_name, args.oracle_dir)
                    if sec is None:
                        not_checked.append((cid_full, "extension against %s: %s" % (sec_name, sec_why)))
                        results.append((n, cid, "NOT-CHECKED", "no %s oracle" % sec_name))
                        continue
                    try:
                        sec_want = render_reference(env, sec[0], sec[1], omsgs, add_gen, thinking,
                                                    fam.thinking_var, tools, rf)
                    except Exception as e:                  # noqa: BLE001
                        sec_want = None
                        rot_skips.append("EXTENSION %s: %s's template refuses it too (%s: %s)"
                                         % (cid_full, sec_name, type(e).__name__, e))
                    if sec_want is not None and sec_want != mine:
                        at = first_diff_at(sec_want, mine)
                        rot_skips.append("EXTENSION DIFFERS %s: runner differs from %s at byte %d: %r vs %r"
                                         % (cid_full, sec_name, at, excerpt(sec_want, at), excerpt(mine, at)))
                if len(rot_skips) != failures:
                    results.append((n, cid, "invalid-extension", rot_skips[-1]))
                    continue
                results.append((n, cid, "extension", "as %s renders it: %s" % (sec_name, why)))
                continue

            # ---- a case this family genuinely cannot express
            #
            # A declared skip is re-verified, never assumed: if the side that
            # was supposed to refuse now accepts the case, the declaration is
            # stale and the gate says so rather than silently dropping a case
            # that has become checkable.
            if declined:
                want_side, why = declined
                if n == "inkling2" and want_side == "reference" and not mine_err:
                    rot_skips.append("%s: runner accepted a publisher-refused role" % cid_full)
                if fam.strict_refusals and want_side == "reference" and refused and \
                        refused[0] == "reference" and not mine_err:
                    rot_skips.append("RUNNER ACCEPTS A PUBLISHER REJECTION %s: the publisher refuses it (%s) and "
                                     "runner renders it; refuse it, or declare it in Family.extensions with the "
                                     "template that intends it" % (cid_full, why))

                if refused is None:
                    rot_skips.append(
                        "STALE SKIP %s: declared as unexpressible (%s refuses: "
                        "%s) but BOTH sides rendered it. The case is now "
                        "checkable -- delete the Family.cannot entry."
                        % (cid_full, want_side, why))
                elif refused[0] != want_side:
                    rot_skips.append(
                        "STALE SKIP %s: declared as refused by the %s side, "
                        "but it was the %s side that refused (%s). Re-check "
                        "the reason."
                        % (cid_full, want_side, refused[0], refused[1]))
                results.append((n, cid, "cannot-express",
                                "%s refuses: %s" % (want_side, why)))
                continue

            if refused is not None:
                # Not a pass and not a difference: this case was never
                # compared. If it is genuinely inexpressible for this family,
                # declare it in Family.cannot with the reason; until then it
                # keeps the run incomplete, which is exit 2.
                not_checked.append((cid_full, "%s refused: %s"
                                    % (refused[0], refused[1])))
                results.append((n, cid, "NOT-CHECKED",
                                "%s refused" % refused[0]))
                continue
            checked += 1

            applied = []
            if not args.raw:
                for d, patch in patches:
                    patched = patch(want, omsgs)
                    if patched != want:
                        applied.append(d.key())
                        d.used += 1
                        want = patched
            entry = known.get(cid_full)
            if tok_gguf and not fam.token_oracle:
                tok_jobs.append((cid_full, tok_gguf, want, mine_ids))
                tok_ctx[cid_full] = (tok_gguf, caller_text(msgs, join_parts=fam.runner in (
                    "qwen35", "qwen35-nothink", "qwen36", "qwen38", "mellum")))

            if mine == want:
                if entry and not args.write_baseline:
                    fixed += 1
                    results.append((n, cid, "FIXED",
                                    "was %s in the baseline; the backlog "
                                    "shrank -- re-record it" % entry.get(
                                        "status", "open")))
                else:
                    tag = ("ok" + (" (-%s)" % ",".join(applied)
                                   if applied else ""))
                    results.append((n, cid, "ok", tag))
                continue

            at = first_diff_at(want, mine)
            dig = diff_digest(want, mine)
            detail = {"applied": applied, "at": at, "digest": dig,
                      "reference_excerpt": excerpt(want, at),
                      "runner_excerpt": excerpt(mine, at)}
            if entry is None:
                new_drift += 1
                results.append((n, cid, "NEW-DRIFT", detail))
            elif entry.get("digest") != dig:
                changed += 1
                results.append((n, cid, "CHANGED", detail))
            else:
                detail["status"] = entry.get("status", "open")
                results.append((n, cid, "known", detail))
            if args.show:
                detail["show"] = (want, mine)

        # ---- token-level, for the cases that produced two renders
        tokens.update(token_check(binary, tok_jobs))
        if fam.token_oracle == "qwen4-encoder":
            tokens.update(encoder_compare(n, fam, cases, got, results, binary, tok_gguf))
        # ---- token-only deviations: accepted only on token_only_verdict
        texts = {"%s/%s" % (fn, c): (v, d) for fn, c, v, d in results if fn == n}
        for case_id, tdev in sorted(tok_devs.items()):
            cid_full = "%s/%s" % (n, case_id)
            if cid_full not in texts:
                if not args.raw:
                    rot_skips.append(f"UNUSED {tdev.id}: no such case {cid_full}")
                continue
            v, d = texts[cid_full]
            tv = tokens.get(cid_full)
            if v != "ok":
                tok_refused[cid_full] = (tdev.id, "the render text is not "
                                         "byte-identical (%s)" % v)
                continue
            if not tv or tv[0] != "differ":
                continue
            gguf, caller = tok_ctx[cid_full]
            vt, vty = gguf_vocab(gguf)
            inputs = (d == "ok", tv[1]["ref_ids"], tv[1]["mine_ids"], vt, vty, caller)
            if tdev.caller_bpe is None:
                ok, why = token_only_verdict(*inputs)
            else:
                ok, why = caller_bpe_verdict(*inputs, tdev.caller_bpe)
            if ok:
                tdev.used += 1
                tok_accepted[cid_full] = (tdev.id, why)
            else:
                tok_refused[cid_full] = (tdev.id, why)

    # ---- allowlist rot
    #
    # Citations are checked for every SELECTED family, oracle or not: they are
    # a static property of the tree, so CI catches a citation that rotted
    # under a family it cannot fetch. UNUSED needs an actual run, so it is
    # only asserted for families that produced results.
    rot = check_citations(devs, names)
    for n in names:
        for d in devs.get(n, []):
            if d.kind == TOKEN_ONLY:
                # unused only where the case's tokens were checked and agree
                if (tokens.get("%s/%s" % (n, d.case), ("",))[0] == "same"
                        and not args.raw):
                    rot.append("UNUSED %s: the case's tokens agree. Runner no "
                               "longer takes this deviation -- delete the "
                               "entry." % d.id)
                continue
            if n in oracle_meta and not d.used and not args.raw:
                rot.append("UNUSED %s: the patch never fired. Runner no "
                           "longer takes this deviation (or the reference "
                           "changed) -- delete the entry." % d.id)

    for n, ferr in stale:
        rot.append("STALE ORACLE %s: --refresh could not reach the upstream "
                   "template, so the comparison used the cached copy "
                   "(fetched %s). %s"
                   % (n, oracle_meta.get(n, {}).get("fetched_at", "?"), ferr))
    # A declared per-family skip that stopped being true is the same class of
    # problem as a rotted allowlist citation: the gate's own premise moved.
    # So is a committed harmony fixture that no longer matches the library.
    rot += rot_skips + rot_extra

    # ---- which family each pinned reference selects, read as runner reads it
    if selection_jobs:
        for d in run_renderer(binary, {"detect": selection_jobs}).get("detected", []):
            want = FAMILIES[d["id"]].runner
            if d["template"] == want:
                SELECTED.append(d["id"])
            else:
                MISSELECTED.append((d["id"], d["template"], want))

    # ---- upstream oracle movement
    moved = []
    for n, om in oracle_meta.items():
        was = base_oracles.get(n)
        if was and was.get("sha256") != om["sha256"]:
            moved.append("%s: upstream template changed (%s -> %s, %s). The "
                         "comparison basis moved; re-review, then re-record."
                         % (n, was.get("sha256"), om["sha256"], om["source"]))

    if args.write_baseline:
        if not_checked:
            print("REFUSING to re-record the baseline: %d families/cases were "
                  "not compared." % len(not_checked))
            for what, why in not_checked:
                print("  %-16s %s" % (what, why))
            print("A baseline written from a partial run would silently drop "
                  "the backlog of everything it could not check.")
            return EXIT_NOT_CHECKED
        if args.require_tokens and missing_token_checks(tokens, tok_missing):
            print("REFUSING to write a baseline without the required token comparisons.")
            return EXIT_NOT_CHECKED
        if any(st["findings"] or st["why"] for st in ENCODER.values()):
            print("REFUSING to write a baseline without a matching Qwen4 encoder check.")
            return EXIT_DRIFT
        if rot_skips:
            print("REFUSING to write a baseline with invalid refusal or extension declarations.")
            for problem in rot_skips:
                print(problem)
            return 1
        return write_baseline(args, results, oracle_meta, base, known,
                              set(oracle_meta), tokens)

    return report(args, results, not_checked, structural, rot, moved,
                  oracle_meta, checked, new_drift, changed, fixed,
                  tokens, tok_sources, tok_missing, known, rebased,
                  tok_accepted, tok_refused)


def token_line(tokens, cid_full):
    v = tokens.get(cid_full)
    if not v:
        return ""
    verdict, d = v
    if verdict == "same":
        return "  tokens=%d same" % d["n"]
    if verdict == "differ":
        return "  tokens %+d (ref %d, first differs at %d)" % (
            d["delta"], d["n"], d["at"])
    return "  tokens NOT-CHECKED"


def report(args, results, not_checked, structural, rot, moved, oracle_meta,
           checked, new_drift, changed, fixed, tokens, tok_sources,
           tok_missing, known, rebased, tok_accepted=None, tok_refused=None):
    tok_accepted = tok_accepted or {}
    tok_refused = tok_refused or {}
    pins = tokenizer_pins()
    for r in rebased:
        print("ORACLE CACHE INVALIDATED  %s" % r)
    per_family = {}
    tok_drift = []
    for n, cid, verdict, detail in results:
        cid_full = "%s/%s" % (n, cid)
        per_family.setdefault(n, []).append((cid, verdict, detail))
        if verdict == "ok":
            line = detail
        elif verdict in ("NEW-DRIFT", "CHANGED", "known"):
            line = "%s%s at byte %d%s" % (
                verdict,
                " [%s]" % detail["status"] if verdict == "known" else "",
                detail["at"],
                " (-%s applied)" % ",".join(detail["applied"])
                if detail["applied"] else "")
        else:
            line = "%s  %s" % (verdict, detail)
        # Identical text whose TOKENS differ would mean the tokenizer is not a
        # function of the text -- report it rather than trust the byte compare.
        if cid_full in tok_refused:
            tok_drift.append("%s: TOKEN-ONLY %s refused: %s"
                             % ((cid_full,) + tok_refused[cid_full]))
        elif cid_full in tok_accepted:
            pass
        elif verdict == "ok" and tokens.get(cid_full, ("", ))[0] == "differ":
            tok_drift.append("%s: the two renders are byte-identical but "
                             "the server would feed different tokens: a "
                             "control token the renderer wrote outside its "
                             "prompt marks (read as text), or caller text "
                             "it marked (read as a control token). See "
                             "tests/test_prompt_marks.c." % cid_full)
        # A token delta on a KNOWN difference is the number the fix campaign
        # is actually chasing, so it rides on the case line.
        line = "%s%s" % (line, token_line(tokens, cid_full)
                         if verdict != "ok" else "")
        print("  %-13s %-26s %s" % (n, cid, line))
        if isinstance(detail, dict) and detail.get("show"):
            print("      reference: %s" % repr(detail["show"][0]))
            print("      runner   : %s" % repr(detail["show"][1]))
        elif isinstance(detail, dict) and verdict in ("NEW-DRIFT", "CHANGED"):
            # a `known` entry's excerpt is already in the baseline file; only
            # the differences that need a decision get printed here.
            print("      reference: %s" % detail["reference_excerpt"])
            print("      runner   : %s" % detail["runner_excerpt"])

    print()
    for n in per_family:
        bad = [v for _c, v, _d in per_family[n]
               if v in ("NEW-DRIFT", "CHANGED", "FIXED")]
        kn = [v for _c, v, _d in per_family[n] if v == "known"]
        cant = [v for _c, v, _d in per_family[n] if v == "cannot-express"]
        state = ("CLEAN" if not bad and not kn else
                 "%d known" % len(kn) if not bad else
                 "%d NEEDS ATTENTION, %d known" % (len(bad), len(kn)))
        if cant:
            state += " (%d n/a)" % len(cant)
        refused_count = sum(v == "intentional-refusal" for _c, v, _d in per_family[n])
        if refused_count:
            state += " (%d intentional refusals)" % refused_count
        ext_count = sum(v == "extension" for _c, v, _d in per_family[n])
        if ext_count:
            state += " (%d extensions)" % ext_count
        tk = (tok_label(tok_sources[n], pins)
              if n in tok_sources else "tok:NOT-CHECKED")
        print("%-15s %-30s [%s %s] %s"
              % (n, state, oracle_meta[n]["source"], oracle_meta[n]["sha256"],
                 tk))
    for n, why in structural:
        print("%-15s %-30s %s" % (n, "no upstream oracle", why))

    known_total = sum(1 for _n, _c, v, _d in results if v == "known")
    cannot_total = sum(1 for _n, _c, v, _d in results if v == "cannot-express")
    print("\n%d cases compared, %d known-bug differences (backlog), "
          "%d new, %d changed, %d fixed-but-still-listed, "
          "%d not expressible by the family"
          % (checked, known_total, new_drift, changed, fixed, cannot_total))
    refused_total = sum(v == "intentional-refusal" for _n, _c, v, _d in results)
    if refused_total:
        print("%d intentional API refusals, not counted as comparisons" % refused_total)
    ext_total = sum(v == "extension" for _n, _c, v, _d in results)
    if ext_total:
        print("%d runner extensions beyond the publisher, each equal to the template that intends it "
              "(not counted as comparisons with the publisher)" % ext_total)

    tok_same = sum(1 for v in tokens.values() if v[0] == "same")
    tok_diff = sum(1 for v in tokens.values() if v[0] == "differ")
    tok_none = checked - tok_same - tok_diff
    print("token-level: %d cases checked (%d identical, %d differing), "
          "%d NOT CHECKED for want of a tokenizer"
          % (tok_same + tok_diff, tok_same, tok_diff, tok_none))
    if tok_accepted:
        print("\nTOKEN-ONLY DEVIATIONS ACCOUNTED (%d):" % len(tok_accepted))
        for cid_full, (did, why) in sorted(tok_accepted.items()):
            print("  %s: %s, %s" % (cid_full, did, why))
    # The number the fix campaign is chasing: how much of the backlog is
    # costing real tokens rather than only reading badly in a diff.
    costly = [(cid, d["delta"]) for cid, (v, d) in sorted(tokens.items())
              if v == "differ" and d["delta"]]
    if costly:
        print("             %d differing case(s) change the PROMPT LENGTH: %s"
              % (len(costly), ", ".join("%s %+d" % c for c in costly[:6])
                 + (" ..." if len(costly) > 6 else "")))

    bad = False
    if not_checked:
        bad = True
        print("\nNOT CHECKED (%d) -- these produced no comparison at all:"
              % len(not_checked))
        for what, why in not_checked:
            print("  %-24s %s" % (what, why))
    if tok_missing:
        print("\nTOKENS NOT CHECKED (%d families) -- the text was compared, "
              "the token sequence was NOT:" % len(tok_missing))
        for n, why in sorted(tok_missing.items()):
            print("  %-13s %s" % (n, why))
        print("  A whitespace-only text difference can still change the token "
              "sequence the model reads, so this is a real gap, not a "
              "formality. --require-tokens turns it into exit 2.")
    if tok_drift:
        bad = True
        print("\nTOKENISER DISAGREES WITH THE BYTES (%d):" % len(tok_drift))
        for t in tok_drift:
            print("  " + t)
    if rot:
        bad = True
        print("\nALLOWLIST / SKIP ROT (%d) -- scripts/template-conformance-"
              "allowlist.json and Family.cannot:" % len(rot))
        for r in rot:
            print("  " + r)
    if moved:
        bad = True
        print("\nORACLE MOVED (%d):" % len(moved))
        for m in moved:
            print("  " + m)

    # A recorded token delta that MOVED is drift the byte digest cannot see on
    # its own only when the text digest also moved -- but a delta that appears
    # or vanishes under an unchanged digest would mean the tokenizer changed
    # under us, so it is reported either way.
    tok_moved = []
    for cid_full, entry in sorted(known.items()):
        v = tokens.get(cid_full)
        if not v or v[0] != "differ" or "token_delta" not in entry:
            continue
        if entry["token_delta"] != v[1]["delta"]:
            tok_moved.append(
                "%s: recorded token delta %+d, measured %+d. The renderer's "
                "TOKEN cost changed even though the byte difference did not."
                % (cid_full, entry["token_delta"], v[1]["delta"]))
    if tok_moved:
        bad = True
        print("\nTOKEN COST MOVED (%d):" % len(tok_moved))
        for t in tok_moved:
            print("  " + t)

    enc_findings = []
    for n, st in sorted(ENCODER.items()):
        if st["why"]:
            print("\nQWEN4 ENCODER NOT RUN for %s: %s. Its tokens were NOT CHECKED." % (n, st["why"]))
            continue
        print("\nqwen4 encoder (%s): %s; GGUF tokenizer on the encoder's segments: %s; %s"
              % (n, ", ".join("%d %s" % (v, k) for k, v in sorted(st["counts"].items())),
                 ", ".join("%d %s" % (v, k) for k, v in sorted(st["gguf"].items())) or "not run",
                 json.dumps(st["meta"]["versions"], sort_keys=True)))
        enc_findings += st["findings"]
    if enc_findings:
        print("\nENCODER DISAGREES (%d):" % len(enc_findings))
        for f in enc_findings:
            print("  " + f)
    if SELECTED:
        print("\nselection: each pinned reference selects its own family: %s"
              % ", ".join(sorted(SELECTED)))
    if MISSELECTED:
        print("\nFAIL: %d pinned references select another family, so runner renders those files "
              "with the wrong template:" % len(MISSELECTED))
        for n, got, want in sorted(MISSELECTED):
            print("    %s's pinned reference selects %s, not %s" % (n, got, want))
        return EXIT_DRIFT
    if enc_findings:
        print("\nFAIL: %d disagreements with the Qwen4 publisher's encoder." % len(enc_findings))
        return EXIT_DRIFT
    if new_drift or changed or fixed:
        print("\nFAIL: %d new, %d changed, %d fixed-but-still-listed."
              % (new_drift, changed, fixed))
        print("      New/changed differences are drift: fix the renderer, or "
              "-- if the deviation is deliberate and citable -- add it to "
              "the allowlist.")
        print("      Once you have decided, re-record the backlog:")
        print("        make template-conformance-baseline")
        return EXIT_DRIFT
    if bad and (rot or moved or tok_drift or tok_moved):
        print("\nFAIL: the allowlist, the skips, the oracle pins or the token "
              "costs no longer match the tree. Nothing drifted, but the "
              "gate's own premises did.")
        return EXIT_DRIFT
    if REFUSED:
        print("\nREFUSED: %d families' tokenizer files are not the pinned ones; their token "
              "comparison did not run. This is not a pass:" % len(REFUSED))
        for n, why in sorted(REFUSED.items()):
            print("    %s: %s" % (n, why))
        return EXIT_NOT_CHECKED
    if UNPINNED:
        print("\nUNPINNED: %d families ran on tokenizer files that are not the pinned ones "
              "(--allow-unpinned): %s. This run is NOT an admission." % (len(UNPINNED), ", ".join(sorted(UNPINNED))))
        return EXIT_NOT_CHECKED
    if not_checked:
        print("\nNOT CHECKED: %d families/cases were not compared. This is "
              "not a pass." % len(not_checked))
        return EXIT_NOT_CHECKED
    if args.require_tokens and missing_token_checks(tokens, tok_missing):
        return EXIT_NOT_CHECKED
    print("\nOK: every compared case is conformant or an accounted-for "
          "deviation; %d known bugs remain in the backlog." % known_total)
    if tok_missing:
        # Named, not counted. A reader must not be able to infer token
        # conformance from a green run that never tokenized -- and mistral,
        # whose defect IS tokenization, is usually on this list.
        print("    TEXT ONLY for %d of %d families -- no tokenizer was "
              "available, so the token sequence the model reads was NOT "
              "compared for:" % (len(tok_missing), len(per_family)))
        print("      %s" % ", ".join(sorted(tok_missing)))
        print("    Those families are conformant in BYTES. Whether they are "
              "conformant in TOKENS is unmeasured here.")
    return EXIT_OK


def write_baseline(args, results, oracle_meta, old, known, ran, tokens):
    # Entries for families this run did not cover are carried over verbatim.
    # Regenerating from `--family harmony` must not delete everybody else's
    # backlog.
    entries = [e for e in old.get("known_differences", [])
               if e["id"].split("/", 1)[0] not in ran]
    for n, cid, verdict, detail in results:
        if verdict not in ("NEW-DRIFT", "CHANGED", "known"):
            continue
        cid_full = "%s/%s" % (n, cid)
        prev = known.get(cid_full, {})
        e = {
            "id": cid_full,
            "status": prev.get("status", "open"),
            "note": prev.get("note", ""),
            "digest": detail["digest"],
            "allowlist_applied": detail["applied"],
            "first_diff_at": detail["at"],
            "reference_excerpt": detail["reference_excerpt"],
            "runner_excerpt": detail["runner_excerpt"],
        }
        # What this difference COSTS the model, when a tokenizer was
        # available: the delta in prompt tokens between the reference render
        # and runner's. 0 means the difference is genuinely cosmetic; anything
        # else means the model is reading a different sequence. A recorded
        # delta that later moves is reported as TOKEN COST MOVED, so a
        # renderer edit cannot change the cost while leaving the bytes alone.
        tv = tokens.get(cid_full)
        if tv and tv[0] == "differ":
            e["token_delta"] = tv[1]["delta"]
        elif tv and tv[0] == "same":
            e["token_delta"] = 0
        elif prev.get("token_delta") is not None:
            # carried over rather than dropped: re-recording on a machine
            # without the model must not erase a measurement made on one
            # that had it.
            e["token_delta"] = prev["token_delta"]
            e["token_delta_stale"] = True
        entries.append(e)
    entries.sort(key=lambda e: e["id"])
    oracles = dict(old.get("oracles", {}))
    # fetched_at is per-run noise; the sha is the pin worth committing.
    oracles.update({n: {"source": m["source"], "sha256": m["sha256"]}
                    for n, m in oracle_meta.items()})
    doc = {
        "version": 1,
        "_README": [
            "KNOWN DIFFERENCES between runner's native C renderer and each",
            "family's REFERENCE -- its upstream jinja template, except for",
            "harmony, whose reference is the openai-harmony library (the",
            "GGUF's jinja is a lossy reimplementation of that spec; see",
            "scripts/template-conformance-harmony.py). These are BUGS",
            "AWAITING FIXES, not intentional deviations -- intentional",
            "deviations live in scripts/template-conformance-allowlist.json",
            "with a citation, and never appear here.",
            "",
            "`token_delta` is what the difference COSTS the model: the change",
            "in prompt token count, measured with the family's own tokenizer.",
            "0 means genuinely cosmetic. Absent means no tokenizer for that",
            "family was on the shelf, so the cost was NOT measured -- which is",
            "not the same as zero.",
            "",
            "This file exists so the gate is useful TODAY: it fails on NEW",
            "drift while the pre-existing backlog stays visible and counted.",
            "Every entry is a bug ticket. The file should only ever shrink.",
            "",
            "Regenerate after fixing (or after deliberately changing) a case:",
            "    make template-conformance-baseline",
            "`status` and `note` are preserved across regeneration; the",
            "digest and excerpts are recomputed.",
            "",
            "`digest` fingerprints the (reference, runner) pair, with today's",
            "date neutralised. If it moves, the difference changed SHAPE and",
            "the gate says CHANGED rather than quietly accepting a second bug",
            "hiding behind the first.",
            "",
            "`oracles` pins the sha256 of each upstream template this backlog",
            "was recorded against. If upstream moves, the gate says so.",
        ],
        "status_values": {
            "open": "a bug nobody is working on right now",
            "in-progress": "someone is actively fixing this; see `note`",
        },
        "generated_by": "scripts/template-conformance.py --write-baseline",
        "generated_at": datetime.datetime.now(
            datetime.timezone.utc).replace(microsecond=0).isoformat(),
        "oracles": dict(sorted(oracles.items())),
        "known_differences": entries,
    }
    with open(args.baseline, "w") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")
    print("wrote %s: %d known differences across %d families"
          % (os.path.relpath(args.baseline, ROOT), len(entries),
             len({e["id"].split("/")[0] for e in entries})))
    return EXIT_OK


def main():
    ap = argparse.ArgumentParser(
        description="byte-exact conformance of runner's C chat renderer "
                    "against each family's upstream jinja template")
    ap.add_argument("--refresh", action="store_true",
                    help="re-fetch the upstream oracles before comparing "
                         "(needs network, and models/ for the GGUF-sourced "
                         "families)")
    ap.add_argument("--oracle-dir",
                    default=os.path.join(ROOT, ".build", "template-oracles"),
                    help="oracle cache (gitignored; `make clean` wipes it)")
    ap.add_argument("--allowlist", default=ALLOWLIST)
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--family", action="append",
                    help="limit to these families (repeatable)")
    ap.add_argument("--network-only", action="store_true",
                    help="select only the families whose oracle is fetched "
                         "over the network, i.e. the ones checkable without "
                         "a local models/ tree")
    ap.add_argument("--show", action="store_true",
                    help="print both renders in full for differing cases")
    ap.add_argument("--raw", action="store_true",
                    help="do not subtract the allowlisted deviations")
    ap.add_argument("--write-baseline", action="store_true",
                    help="re-record the known-difference backlog")
    ap.add_argument("--write-harmony-oracle", action="store_true",
                    help="re-record scripts/template-conformance-harmony-"
                         "oracle.json from the installed openai-harmony "
                         "library (the fixture a machine without the library "
                         "compares harmony against)")
    ap.add_argument("--cites-only", action="store_true",
                    help="check only that every allowlist citation still "
                         "points at its anchor in the source: no oracle, "
                         "no tokenizer, no network. make test runs it, so an "
                         "edit that moves cited lines fails before CI does")
    ap.add_argument("--require-tokens", action="store_true",
                    help="treat missing tokenizers or unreadable token IDs as NOT "
                         "CHECKED (exit 2) instead of reporting the gap. Use "
                         "this on the family you are actively fixing: a "
                         "whitespace change that looks cosmetic in the text "
                         "diff can still change the token sequence.")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="run a family whose tokenizer file on the shelf is not the one "
                         "tests/compatibility/tokenizer-sources.json pins (refused otherwise). "
                         "The family's line says UNPINNED, the run exits 2, and its result "
                         "is not an admission; --write-baseline refuses it.")
    args = ap.parse_args()
    global ALLOW_UNPINNED
    ALLOW_UNPINNED = args.allow_unpinned
    if args.allow_unpinned and args.write_baseline:
        raise SystemExit("--write-baseline with --allow-unpinned would record a result that is not "
                         "an admission")
    if args.network_only:
        args.family = (args.family or []) + list(NETWORK_ONLY)
    if args.write_baseline and args.raw:
        raise SystemExit("--write-baseline with --raw would record the "
                         "intentional deviations as bugs")
    if args.write_harmony_oracle:
        return write_harmony_fixture()
    if args.cites_only:
        rot = check_citations(load_allowlist(args.allowlist), list(FAMILIES))
        for r in rot:
            print("  " + r)
        if rot:
            print("FAIL: %d allowlist citation(s) no longer match the tree"
                  % len(rot))
            return 1
        print("template conformance citations: every anchor is where it is cited")
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
