"""R6.166: the template-conformance tool's tokenizer files have a recorded published source, and a
run says which file it rested on.

An admission whose token-level check read a tokenizer GGUF nobody can fetch cannot be repeated. So
every file the tool can read for a family (scripts/template-conformance.py, FAMILIES' tokenizer
tuples, best first) is pinned in tests/compatibility/tokenizer-sources.json to a published file:
repository, revision, sha256 and size. A run prints, on each family's line, the file it used and
that file's sha256, and says when the file on the shelf is not the pinned one.
"""
import hashlib
import importlib.util
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("template_conformance", ROOT / "scripts" / "template-conformance.py")
tc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tc)


def test_kvist_text_only_uses_the_student_header_without_claiming_token_coverage():
    renderer = ROOT / ("template-conformance-render.exe" if sys.platform == "win32" else "template-conformance-render")
    template = (ROOT / "tests/fixtures/xyntetik-kvist-14b-chat_template.jinja").read_text(encoding="utf-8")
    schema = {"type": "json_schema", "json_schema": {"name": "obj", "schema": {"type": "object"}}}
    case = {"id": "test", "template": "muse", "chat_template": template, "add_generation_prompt": True,
            "request": {"messages": [{"role": "user", "content": "Answer."}], "response_format": schema}}
    for family in ("kvist", "muse"):
        prompt, error, ids = tc.render_runner(str(renderer), [case], family)["test"]
        assert error is None
        assert ("the output must adhere to the following json schema" in prompt) == (family == "muse")
        assert ids is None
        assert "gguf" not in case


def test_the_label_names_the_file_and_its_sha256(tmp_path):
    f = tmp_path / "Some-Model-Q4_K_M.gguf"
    f.write_bytes(b"GGUF not really")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    pins = {"Some-Model-Q4_K_M.gguf": {"sha256": sha}}
    assert tc.tok_label(str(f), pins) == f"tok:Some-Model-Q4_K_M.gguf sha256:{sha}"


def test_the_label_says_when_the_file_is_not_the_pinned_one(tmp_path):
    f = tmp_path / "Some-Model-Q4_K_M.gguf"
    f.write_bytes(b"another upload")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    label = tc.tok_label(str(f), {"Some-Model-Q4_K_M.gguf": {"sha256": "0" * 64}})
    assert label.startswith(f"tok:Some-Model-Q4_K_M.gguf sha256:{sha}"), label
    assert "NOT the pinned file" in label and "0" * 64 in label, label
    label = tc.tok_label(str(f), {})
    assert "no pinned source" in label, label


def _shelf(tmp_path, monkeypatch, content, pinned_sha):
    rec = tmp_path / "sources.json"
    rec.write_text(json.dumps({"families": {"fam": {
        "file": "fam.tokenizer.gguf", "derived_sha256": pinned_sha,
        "source": {"repo": "o/r", "revision": "a" * 40, "file": "fam.gguf", "sha256": "b" * 64, "bytes": 1}}}}))
    shelf = tmp_path / "shelf"
    shelf.mkdir()
    (shelf / "fam.tokenizer.gguf").write_bytes(content)
    monkeypatch.setattr(tc, "TOKENIZER_SOURCES", str(rec))
    monkeypatch.setenv("RUNNER_MODELS_DIR", str(shelf))
    monkeypatch.setattr(tc, "ALLOW_UNPINNED", False)
    monkeypatch.setattr(tc, "UNPINNED", set())
    tc._SHA_MEMO.clear()
    return shelf / "fam.tokenizer.gguf"


def test_the_pinned_file_is_used(tmp_path, monkeypatch):
    f = _shelf(tmp_path, monkeypatch, b"tok", hashlib.sha256(b"tok").hexdigest())
    assert tc.tokenizer_resolve("fam") == (str(f), None)


def test_a_file_that_is_not_the_pinned_one_is_refused(tmp_path, monkeypatch):
    _shelf(tmp_path, monkeypatch, b"another file", "c" * 64)
    path, why = tc.tokenizer_resolve("fam")
    assert path is None and why.startswith("REFUSED") and "c" * 64 in why, why


def test_allow_unpinned_runs_it_and_says_so(tmp_path, monkeypatch):
    f = _shelf(tmp_path, monkeypatch, b"another file", "c" * 64)
    monkeypatch.setattr(tc, "ALLOW_UNPINNED", True)
    assert tc.tokenizer_resolve("fam") == (str(f), None) and tc.UNPINNED == {"fam"}
    label = tc.tok_label(str(f), tc.tokenizer_pins())
    assert "UNPINNED" in label and "not an admission" in label, label


def test_a_missing_file_names_the_command_that_makes_it(tmp_path, monkeypatch):
    f = _shelf(tmp_path, monkeypatch, b"tok", hashlib.sha256(b"tok").hexdigest())
    f.unlink()
    path, why = tc.tokenizer_resolve("fam")
    assert path is None and "derive-tokenizer-gguf.py --repo o/r --revision " + "a" * 40 in why, why


def test_every_family_with_an_oracle_has_a_pinned_tokenizer():
    rec = json.loads((ROOT / "tests" / "compatibility" / "tokenizer-sources.json").read_text(encoding="utf-8"))
    fams = rec["families"]
    hexes = lambda s, n: isinstance(s, str) and re.fullmatch(f"[0-9a-f]{{{n}}}", s)  # noqa: E731
    assert set(fams) <= set(tc.FAMILIES), set(fams) - set(tc.FAMILIES)
    missing = [k for k, f in tc.FAMILIES.items() if k not in fams and not f.skip]
    assert not missing, f"families with an oracle and no pinned tokenizer: {missing}"
    for k, r in fams.items():
        src = r["source"]
        assert src["repo"].count("/") == 1 and src["file"].endswith(".gguf"), (k, src)
        assert hexes(src["revision"], 40) and hexes(src["sha256"], 64) and src["bytes"] > 0, (k, src)
        assert hexes(r["derived_sha256"], 64) and hexes(r["read_sha256"], 64), k
        # a split part's three split.* entries are left out of its derived file (at most 128 bytes with
        # their names; scripts/derive-tokenizer-gguf.py SPLIT_KEYS)
        split = re.search(r"-\d{5}-of-\d{5}\.gguf$", src["file"])
        assert r["read_range"][0] == 0 and r["derived_bytes"] >= r["read_range"][1] - 24 - (128 if split else 0), k
        assert r["file"].endswith(".tokenizer.gguf"), k
    for n, f in rec["former"].items():
        assert hexes(f["sha256"], 64) and "no longer published" in f["note"], n


def test_a_template_gguf_is_read_through_its_pin(tmp_path, monkeypatch):
    """A family whose template oracle comes from a GGUF reads it from its pinned tokenizer file
    (template "tokenizer") or its own pin, and a file that is not the pinned one is refused."""
    f = _shelf(tmp_path, monkeypatch, b"tok", hashlib.sha256(b"tok").hexdigest())
    rec = json.loads(pathlib.Path(tc.TOKENIZER_SOURCES).read_text())
    rec["families"]["fam"]["template"] = "tokenizer"
    pathlib.Path(tc.TOKENIZER_SOURCES).write_text(json.dumps(rec))
    monkeypatch.setattr(tc, "REFUSED", {})
    assert tc.template_resolve("fam") == (str(f), None)
    f.write_bytes(b"a different file")
    tc._SHA_MEMO.clear()
    path, why = tc.template_resolve("fam")
    assert path is None and why.startswith("REFUSED") and "template GGUF" in why and "fam" in tc.REFUSED, why
    rec["families"]["fam"].pop("template")
    pathlib.Path(tc.TOKENIZER_SOURCES).write_text(json.dumps(rec))
    assert tc.template_resolve("fam")[0] is None


def test_a_cached_gguf_oracle_is_named_as_the_cache_check_names_it(tmp_path, monkeypatch):
    """R6.166.1: fetch_oracle records a GGUF family's oracle under the pinned published file it was
    read from, and a run compares that record with oracle_source before it reuses the cache. The two
    were written apart (the pinned file against the shelf path), so every GGUF family's cached oracle
    was thrown away, "ORACLE CACHE INVALIDATED", on every run after the first."""
    _shelf(tmp_path, monkeypatch, b"tok", hashlib.sha256(b"tok").hexdigest())
    rec = json.loads(pathlib.Path(tc.TOKENIZER_SOURCES).read_text())
    rec["families"]["fam"]["template"] = "tokenizer"
    pathlib.Path(tc.TOKENIZER_SOURCES).write_text(json.dumps(rec))
    monkeypatch.setattr(tc, "gguf_kv", lambda path: {"tokenizer.chat_template": "{{ x }}",
                                                     "tokenizer.ggml.tokens": ["<s>"],
                                                     "tokenizer.ggml.bos_token_id": 0})
    fam = tc.Family("fam", ("gguf", "models/fam.gguf"))
    out = tmp_path / "oracles"
    assert tc.fetch_oracle("fam", fam, str(out)) == (True, None)
    recorded = json.loads((out / "fam.json").read_text())["source"]
    assert recorded == tc.oracle_source("fam", fam) == "gguf:o/r@%s/fam.gguf" % ("a" * 40)
    # the next run reuses it instead of re-reading
    assert tc.oracle_cache_usable("fam", fam, str(out)) == (True, None)
    # and a cache from another source is still thrown away, and says so
    other = tc.Family("fam", ("gguf", "models/fam.gguf"))
    rec["families"]["fam"]["source"]["revision"] = "c" * 40
    pathlib.Path(tc.TOKENIZER_SOURCES).write_text(json.dumps(rec))
    usable, why = tc.oracle_cache_usable("fam", other, str(out))
    assert not usable and "now names gguf:o/r@%s/fam.gguf" % ("c" * 40) in why, why
    # an hf family keeps the name it always had, so its existing caches stay valid
    assert tc.oracle_source("x", tc.Family("x", ("hf", "o/r"))) == "hf:o/r"


def test_require_tokens_counts_cases_that_got_no_ids(capsys):
    """--require-tokens is exit 2 when a case got no token comparison although its family's tokenizer
    file was found: a file the reader refuses (a split part's header, whose split.* entries name a set
    it is not part of) left every case of a family untokenized, and the run still read as a pass."""
    class Args:
        require_tokens = True
    results = [("fam", "c", "ok", "ok")]
    meta = {"fam": {"source": "hf:x", "sha256": "0" * 16}}
    common = dict(results=results, not_checked=[], structural=[], rot=[], moved=[], oracle_meta=meta, checked=1,
                  new_drift=0, changed=0, fixed=0, tok_sources={}, tok_missing={}, known={}, rebased=[])
    unread = {"fam/c": ("NOT-CHECKED", "cannot read GGUF metadata from fam.tokenizer.gguf")}
    assert tc.report(Args(), tokens=unread, **common) == tc.EXIT_NOT_CHECKED
    assert "got no token comparison" in capsys.readouterr().out
    Args.require_tokens = False
    assert tc.report(Args(), tokens=unread, **common) == tc.EXIT_OK
    Args.require_tokens = True
    assert tc.report(Args(), tokens={"fam/c": ("same", {"n": 3, "delta": 0})}, **common) == tc.EXIT_OK


def test_compat_template_uses_its_own_tokenizer_config_and_normalizes_newlines(tmp_path, monkeypatch):
    # The compatibility tokenizer and the default tokenizer live in different
    # directories in the same pinned revision. Never mix their special tokens.
    files = {
        "tokenizer_config.json": '{"eos_token":"wrong","chat_template":"wrong"}',
        "tokenizer-compat/tokenizer_config.json": '{"eos_token":"correct"}',
        "tokenizer-compat/chat_template.jinja": "line one\r\nline two",
    }

    def raw(repo, path, revision):
        assert (repo, revision) == ("o/r", "a" * 40)
        return files[path], None

    monkeypatch.setattr(tc, "hf_raw", raw)
    text = "line one\nline two"
    fam = tc.Family("qwen4", ("hf", "o/r"), revision="a" * 40,
                    template_path="tokenizer-compat/chat_template.jinja",
                    template_sha256=hashlib.sha256(text.encode()).hexdigest())
    assert tc.fetch_oracle("fam", fam, str(tmp_path)) == (True, None)
    assert (tmp_path / "fam.jinja").read_text() == text
    assert json.loads((tmp_path / "fam.json").read_text())["eos_token"] == "correct"
    files["tokenizer-compat/chat_template.jinja"] = "other"
    assert not tc.fetch_oracle("fam", fam, str(tmp_path))[0]
    assert (tmp_path / "fam.jinja").read_text() == text


def test_flash_extensions_without_a_shelf_still_check_the_embedded_template(tmp_path, monkeypatch):
    name = "qwen38-flash-next-gguf"
    monkeypatch.setenv("RUNNER_MODELS_DIR", str(tmp_path))
    (template, meta), why = tc.secondary_oracle(name, tmp_path)
    assert why is None and not meta
    assert "bos_token" not in template and "eos_token" not in template
    monkeypatch.setattr(tc.FAMILIES[name], "template_sha256", "0" * 64)
    got, why = tc.secondary_oracle(name, tmp_path)
    assert got is None and "not the pinned template" in why
    monkeypatch.setattr(tc, "REFUSED", {})
    (tmp_path / tc.tokenizer_record()[name]["file"]).write_bytes(b"wrong file")
    got, why = tc.secondary_oracle(name, tmp_path)
    assert got is None and "REFUSED" in why


def test_secondary_comparison_checks_the_actual_template_each_time(tmp_path, monkeypatch):
    name = "qwen38-flash-next-gguf"
    text = "matching template"
    monkeypatch.setattr(tc.FAMILIES[name], "template_sha256", hashlib.sha256(text.encode()).hexdigest())
    monkeypatch.setattr(tc, "oracle_cache_usable", lambda *args: (True, None))
    path = tmp_path / (name + ".jinja")
    (tmp_path / (name + ".json")).write_text("{}")
    path.write_text(text)
    assert tc.secondary_oracle(name, tmp_path) == ((text, {}), None)
    # A Jinja comment preserves every rendered byte but changes the pin.
    path.write_text(text + "{# edited #}")
    got, why = tc.secondary_oracle(name, tmp_path)
    assert got is None and "not the pinned template" in why


def test_encoder_requires_one_result_for_every_input_including_refusals(monkeypatch):
    monkeypatch.setenv("RUNNER_QWEN4_ENCODER", "python")
    monkeypatch.setenv("RUNNER_QWEN4_PUBLISHER", "local")
    fam = tc.FAMILIES["qwen4"]
    cases = tc.matrix(fam)[:2]
    items = [{"id": c[0], "error": "ValueError: refused"} for c in cases]
    for results in (items[:1], [items[0], items[0]], items + [{"id": "extra", "error": "unexpected"}]):
        monkeypatch.setattr(tc, "_run_captured", lambda *a: (0, json.dumps({"results": results}), ""))
        doc, why = tc.qwen4_encoder_reference(fam, cases)
        assert doc is None and why


def test_absent_encoder_never_substitutes_flat_ids(monkeypatch):
    monkeypatch.delenv("RUNNER_QWEN4_ENCODER", raising=False)
    monkeypatch.setattr(tc, "ENCODER", {})
    fam = tc.FAMILIES["qwen4"]
    cases = tc.matrix(fam)[:1]
    result = [("qwen4", cases[0][0], "ok", None)]
    ids = tc.encoder_compare("qwen4", fam, cases, {}, result, None, "tok.gguf")
    assert tc.missing_token_checks(ids, {})
