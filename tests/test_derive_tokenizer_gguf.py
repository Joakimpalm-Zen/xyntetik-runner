"""R6.166: scripts/derive-tokenizer-gguf.py makes a vocab-only GGUF from a pinned published GGUF.

The template-conformance token check reads a tokenizer from a GGUF's header only, so the derived
file is the source's KV metadata byte for byte with no tensors. These cases hold the script to what
the record (tests/compatibility/tokenizer-sources.json) relies on: the same source always gives the
same bytes, a source it cannot read whole or does not understand is refused with no file written,
a local copy is the source only if its whole sha256 is the pinned one, and the derived file
tokenizes as the full file does.
"""
import hashlib
import json
import os
import pathlib
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gguf_fixture as gf  # noqa: E402

SCRIPT = ROOT / "scripts" / "derive-tokenizer-gguf.py"
REV = "0" * 40


def _fixture(path, *, alignment=None, version=None):
    kvs = [gf.ks("general.architecture", "llama"), gf.ks("tokenizer.ggml.model", "gpt2"),
           gf.kas("tokenizer.ggml.tokens", ["a", "b", "ab", "<s>"]), gf.kai("tokenizer.ggml.token_type", [1, 1, 1, 3]),
           gf.kas("tokenizer.ggml.merges", ["a b"]), gf.ks("tokenizer.chat_template", "{{ messages }}")]
    if alignment is not None:
        kvs.append(gf.ku("general.alignment", alignment))
    gf.write_gguf(str(path), [("w", [8], gf.pack([0.5] * 8))], kvs, announce=False)
    if version is not None:
        b = bytearray(path.read_bytes())
        struct.pack_into("<I", b, 4, version)
        path.write_bytes(bytes(b))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _derive(src, sha, out, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), "--repo", "owner/repo", "--revision", REV, "--file",
                           src.name, "--from-file", str(src), "--sha256", sha, "--out", str(out), *extra],
                          capture_output=True, text=True, timeout=120)


def test_two_derivations_of_one_source_give_the_same_bytes(tmp_path):
    src = tmp_path / "src.gguf"
    sha = _fixture(src)
    a, b = tmp_path / "a.gguf", tmp_path / "b.gguf"
    for out in (a, b):
        p = _derive(src, sha, out)
        assert p.returncode == 0, p.stderr
    assert a.read_bytes() == b.read_bytes()
    rec = json.loads(p.stdout)
    assert rec["derived_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    assert rec["read_sha256"] == hashlib.sha256(src.read_bytes()[:rec["read_range"][1]]).hexdigest()
    # the header's KV section, byte for byte, and no tensor
    d, s = a.read_bytes(), src.read_bytes()
    assert d[:4] == b"GGUF" and struct.unpack_from("<Q", d, 8)[0] == 0
    assert d[24:24 + rec["read_range"][1] - 24] == s[24:rec["read_range"][1]]
    assert len(d) % 32 == 0


def test_a_local_copy_that_is_not_the_pinned_file_is_refused(tmp_path):
    src = tmp_path / "src.gguf"
    _fixture(src)
    out = tmp_path / "out.gguf"
    p = _derive(src, "1" * 64, out)
    assert p.returncode != 0 and "is not the pinned" in p.stderr and not out.exists()


@pytest.mark.parametrize("cut", [30, 60, 90])
def test_a_key_value_section_it_cannot_read_whole_is_refused(tmp_path, cut):
    src = tmp_path / "src.gguf"
    _fixture(src)
    src.write_bytes(src.read_bytes()[:cut])
    out = tmp_path / "out.gguf"
    p = _derive(src, hashlib.sha256(src.read_bytes()).hexdigest(), out)
    assert p.returncode != 0 and "ended inside its header" in p.stderr and not out.exists()


def test_an_alignment_or_version_it_does_not_understand_is_refused(tmp_path):
    for kw, words in (({"alignment": 3}, "not a power of two"), ({"version": 4}, "not one this script reads")):
        src = tmp_path / "src.gguf"
        sha = _fixture(src, **kw)
        out = tmp_path / "out.gguf"
        p = _derive(src, sha, out)
        assert p.returncode != 0 and words in p.stderr and not out.exists(), (kw, p.stderr)


def test_the_derived_file_reads_as_the_full_file_does(tmp_path):
    """The KEY FACT the record rests on, held for the future: the render harness the tool drives reads
    a tokenizer GGUF's header only, so a file WITH tensors and its derived vocab-only file give the
    same output. Each side runs in its own harness process and must exit 0 with a non-zero count of
    checked results (two runs that both fail the same way would diff as identical). If the harness
    ever reads a tensor, the derived side changes or fails and this test fails the day it happens."""
    render = ROOT / ("template-conformance-render" + (".exe" if os.name == "nt" else ""))
    full = ROOT / "test.gguf"
    assert render.exists() and full.exists(), "make test-python builds the render harness and test.gguf"
    assert struct.unpack_from("<Q", full.read_bytes(), 8)[0] > 0, "the source must carry tensors"
    sha = hashlib.sha256(full.read_bytes()).hexdigest()
    der = tmp_path / "test-tokenizer.gguf"
    assert _derive(full, sha, der).returncode == 0
    texts = ["Hello there, how are you?", "def f(x):\n    return x\t# tab", "Ünïcödé 日本語 🙂", ""]
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi there"}]

    def side(path):
        job = {"cases": [{"id": "render", "template": "chatml", "add_generation_prompt": True, "gguf": str(path),
                          "request": {"model": "m", "messages": msgs}}],
               "tokenize": [{"id": f"t{i}", "gguf": str(path), "text": t} for i, t in enumerate(texts)]}
        out = subprocess.run([str(render)], input=json.dumps(job), capture_output=True, text=True,
                             timeout=120, cwd=ROOT)
        assert out.returncode == 0, out.stderr
        doc = json.loads(out.stdout)
        checked = sum(1 for t in doc["tokens"] if t.get("ids") and t.get("error") is None)
        checked += sum(1 for r in doc["results"] if r.get("prompt_ids") and r.get("error") is None)
        assert checked > 0, f"{path.name}: nothing was compared"
        return doc

    a, b = side(full), side(der)
    assert a == b, (a, b)
    assert len(a["tokens"]) == len(texts) and all(t.get("error") is None for t in a["tokens"]), a["tokens"]


def test_a_split_part_derives_a_file_the_reader_opens(tmp_path):
    """Part 1 of a split set carries split.no, split.count and split.tensors.count, which declare a
    multi-part set; Runner's reader refuses a file that declares one without its parts' names, so a
    tokenizer derived from such a part with those entries kept is unreadable (every Qwen3.8-Flash-Next
    file ships split). The three entries are left out, the key count lowered by three, and every other
    entry kept byte for byte; the derived file then tokenizes as a whole file with the same keys does."""
    render = ROOT / ("template-conformance-render" + (".exe" if os.name == "nt" else ""))
    assert render.exists(), "make test-python builds the render harness"
    split = [gf.s("split.no") + struct.pack("<IH", gf.U16, 0), gf.s("split.count") + struct.pack("<IH", gf.U16, 4),
             gf.s("split.tensors.count") + struct.pack("<Ii", gf.I32, 900)]
    base = [gf.ks("general.architecture", "llama"), gf.ks("tokenizer.ggml.model", "gpt2"),
            gf.kas("tokenizer.ggml.tokens", ["a", "b", "ab", "<s>"]), gf.kai("tokenizer.ggml.token_type", [1, 1, 1, 3]),
            gf.kas("tokenizer.ggml.merges", ["a b"])]
    part, whole = tmp_path / "part-00001-of-00004.gguf", tmp_path / "whole.gguf"
    gf.write_gguf(str(part), [("w", [8], gf.pack([0.5] * 8))], base[:1] + split + base[1:], announce=False)
    gf.write_gguf(str(whole), [("w", [8], gf.pack([0.5] * 8))], base, announce=False)
    der, der_whole = tmp_path / "part.tokenizer.gguf", tmp_path / "whole.tokenizer.gguf"
    for src, out in ((part, der), (whole, der_whole)):
        p = _derive(src, hashlib.sha256(src.read_bytes()).hexdigest(), out)
        assert p.returncode == 0, p.stderr
    d = der.read_bytes()
    assert struct.unpack_from("<QQ", d, 8) == (0, len(base))
    assert b"split." not in d
    assert d == der_whole.read_bytes()   # the part's other entries, byte for byte, are the whole file's
    job = {"tokenize": [{"id": "t", "gguf": str(der), "text": "ab"}]}
    out = subprocess.run([str(render)], input=json.dumps(job), capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    tok = json.loads(out.stdout)["tokens"][0]
    assert tok["error"] is None and tok["ids"], tok


def test_a_tokenize_job_can_ask_for_the_text_as_data(tmp_path):
    """The render harness's tokenize job reads every added token in its text, as a reference tokenizer reads a
    rendered prompt; with "data": true it reads none and adds no BOS, as an encoder tokenizes a datum segment
    (Qwen4's tokenize_segment(allow_special=False), which the Qwen4 encoder reference checks segment by segment)."""
    render = ROOT / ("template-conformance-render" + (".exe" if os.name == "nt" else ""))
    assert render.exists(), "make test-python builds the render harness"
    src = tmp_path / "tok.gguf"
    gf.write_gguf(str(src), [("w", [8], gf.pack([0.5] * 8))],
                  [gf.ks("general.architecture", "llama"), gf.ks("tokenizer.ggml.model", "gpt2"),
                   gf.kas("tokenizer.ggml.tokens", ["<", "s", ">", "a", "<s>"]),
                   gf.kai("tokenizer.ggml.token_type", [1, 1, 1, 1, 3]), gf.kas("tokenizer.ggml.merges", ["a a"])],
                  announce=False)
    job = {"tokenize": [{"id": "ref", "gguf": str(src), "text": "a<s>a"},
                        {"id": "data", "gguf": str(src), "text": "a<s>a", "data": True}]}
    out = subprocess.run([str(render)], input=json.dumps(job), capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    tok = {t["id"]: t for t in json.loads(out.stdout)["tokens"]}
    assert tok["ref"]["error"] is None and tok["data"]["error"] is None, tok
    assert 4 in tok["ref"]["ids"] and 4 not in tok["data"]["ids"], tok
    assert tok["data"]["ids"] == [3, 0, 1, 2, 3], tok
