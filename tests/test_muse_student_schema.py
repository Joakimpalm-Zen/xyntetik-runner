"""Kvist follows its published template at 663e3846 for JSON schemas.

Muse-Glimmer-30B updated its publisher template in 1297fd7d. Older
files for both models embed the same text. Test the metadata and
override decisions through the server rendering path.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gguf_fixture as gf  # noqa: E402

KVIST = (ROOT / "tests" / "fixtures" / "xyntetik-kvist-14b-chat_template.jinja").read_text(encoding="utf-8")
STATEMENT = "the output must adhere to the following json schema"
STUDENT = {"block_count": 52, "embedding_length": 5760, "feed_forward_length": 10240, "attention.head_count": 24,
           "attention.head_count_kv": 2, "attention.key_length": 128, "attention.value_length": 128}
PARENT = dict(STUDENT, embedding_length=6656, feed_forward_length=19968, **{"attention.head_count": 32})
SCHEMA = {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object", "properties": {
    "x": {"type": "string"}}, "required": ["x"]}}}


def updated(t):
    """The student's template brought to its parent's of 1297fd7d: the render_response_format macro and its two
    calls, inserted exactly as that commit inserts them into cfc67e5f."""
    lines = t.split("\n")
    macro = [
        "{%- macro render_response_format() -%}",
        "    {#- The engine enforces response_format by sampling; the model never sees it. State it so the",
        "        model writes the answer the grammar expects. -#}",
        "    {%- if response_format is defined and response_format -%}",
        "        {%- if response_format.type == 'json_schema' -%}",
        "            {{- '\\n\\nIn your final response to the user\\'s latest message the output must adhere to the "
        "following json schema: ' + (response_format.json_schema.schema | tojson) -}}",
        "        {%- endif -%}",
        "    {%- endif -%}",
        "{%- endmacro -%}"]
    return "\n".join(lines[:86] + macro + lines[86:121] + ["    {{- render_response_format() -}}"] + lines[121:148] +
                     ["        {{- render_response_format() -}}"] + lines[148:])


def model(path, template, geometry):
    kvs = [gf.ks("general.architecture", "muse-glimmer"), gf.ks("general.name", "Checkpoint 01440"),
           gf.ks("tokenizer.ggml.model", "gpt2"), gf.kas("tokenizer.ggml.tokens", ["a", "b", "ab", "<s>"]),
           gf.kai("tokenizer.ggml.token_type", [1, 1, 1, 3]), gf.kas("tokenizer.ggml.merges", ["a b"]),
           gf.ks("tokenizer.chat_template", template)]
    kvs += [gf.ku("muse-glimmer." + k, v) for k, v in geometry.items()]
    gf.write_gguf(str(path), [("w", [8], gf.pack([0.5] * 8))], kvs, announce=False)
    return str(path)


def render(gguf, template, forced=False):
    render_bin = ROOT / ("template-conformance-render" + (".exe" if os.name == "nt" else ""))
    assert render_bin.exists(), "make test-python builds the render harness"
    case = {"id": "c", "template": "muse", "chat_template": template, "add_generation_prompt": True, "gguf": gguf,
            "forced": forced, "request": {"messages": [{"role": "user", "content": "Pick a letter."}],
                                          "response_format": SCHEMA}}
    out = subprocess.run([str(render_bin)], input=json.dumps({"cases": [case]}), capture_output=True, text=True,
                         timeout=120, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)["results"][0]
    assert r["error"] is None, r
    return r["prompt"]


def test_the_fixtures_are_the_published_templates():
    assert hashlib.sha256(KVIST.encode()).hexdigest() == \
        "cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678"
    assert hashlib.sha256(updated(KVIST).encode()).hexdigest() == \
        "a76e17585a2ec4f00a4a398a17c9cdf9b9d8a870d5939e21c7ea0b234b92df99"


def test_the_student_writes_no_schema_statement(tmp_path):
    assert STATEMENT not in render(model(tmp_path / "student.gguf", KVIST, STUDENT), KVIST)


def test_the_parent_with_the_same_template_keeps_it(tmp_path):
    assert STATEMENT in render(model(tmp_path / "parent.gguf", KVIST, PARENT), KVIST)


@pytest.mark.parametrize("change", ["block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                                    "attention.head_count_kv", "attention.key_length", "attention.value_length"])
def test_any_other_geometry_keeps_it(tmp_path, change):
    geometry = dict(STUDENT, **{change: STUDENT[change] + 1})
    assert STATEMENT in render(model(tmp_path / "other.gguf", KVIST, geometry), KVIST)


def test_the_student_with_an_updated_template_keeps_it(tmp_path):
    t = updated(KVIST)
    assert STATEMENT in render(model(tmp_path / "student-next.gguf", t, STUDENT), t)


def test_a_forced_template_keeps_it(tmp_path):
    assert STATEMENT in render(model(tmp_path / "student.gguf", KVIST, STUDENT), KVIST, forced=True)


def test_no_metadata_keeps_it():
    """Without the model's metadata (a request the server cannot tie to a model) nothing is suppressed."""
    render_bin = ROOT / ("template-conformance-render" + (".exe" if os.name == "nt" else ""))
    case = {"id": "c", "template": "muse", "chat_template": KVIST, "add_generation_prompt": True,
            "request": {"messages": [{"role": "user", "content": "Pick a letter."}], "response_format": SCHEMA}}
    out = subprocess.run([str(render_bin)], input=json.dumps({"cases": [case]}), capture_output=True, text=True,
                         timeout=120, cwd=ROOT)
    assert STATEMENT in json.loads(out.stdout)["results"][0]["prompt"]
