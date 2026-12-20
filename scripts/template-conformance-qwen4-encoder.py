#!/usr/bin/env python3
"""The Qwen4 publisher's own encoder as a reference for scripts/template-conformance.py.

Qwen/Qwen4-35B-A3B renders a conversation with encoding_qwen4.py (Qwen4ChatEncoder) and tokenizes each of its
segments with tokenization_qwen4.py (Qwen4Tokenizer, its tiktoken BPE): a protocol delimiter with control tokens
recognised, every datum (content, reasoning, tool schema, call body) as plain text. Its compatibility Jinja
template says a flat string cannot reproduce those ids, so the token reference for the qwen4 families is this,
not the template's text re-encoded.

Run under an interpreter that has tiktoken and transformers (template-conformance.py takes it from
RUNNER_QWEN4_ENCODER); nothing here is imported from the repository. The publisher's files are read from a
directory (RUNNER_QWEN4_PUBLISHER), each checked against its pin at Qwen/Qwen4-35B-A3B e45bb952 before anything is
imported from it; a file that is not the pinned one is refused, and nothing is rendered.

stdin : {"dir": path, "cases": [{"id", "messages", "tools", "add_generation_prompt",
         "enable_thinking", "reasoning_effort", "preserve_thinking"}, ...]}
stdout: {"pins": {file: digest}, "versions": {...},
         "results": [{"id", "text", "ids", "segments": [[text, allow_special], ...]} | {"id", "error"}]}
The messages are the request's own (the wire form Runner is handed); no case is rewritten for the encoder.
"""
import hashlib
import importlib
import json
import os
import sys
import tempfile
import types

# Qwen/Qwen4-35B-A3B at e45bb9529f2e6c3f4c2c91984926a3e1619f296d: git blob ids for the files the Hub stores
# directly, the LFS sha256 for tiktoken.model (the Hub's model record lists both)
PINS = {
    "encoding_qwen4.py": ("blob", "ab094b2bfaa3c499007664ae8722eeaac3740ed6"),
    "tokenization_qwen4.py": ("blob", "b2dbd06411f0e0de33f78b4f2e3bd649dc60f638"),
    "tokenizer_config.json": ("blob", "2b41c8b4e2d42db09607c728785cb5e2bb47b60a"),
    "tiktoken.model": ("sha256", "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"),
}
PACKAGE = "qwen4_publisher_e45bb952"


def digest(kind, data):
    if kind == "blob":
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return hashlib.sha256(data).hexdigest()


def load(source, directory):
    # Load only the bytes we checked. Sibling tokenizer files, package directories
    # and compiled Python caches must not change the pinned publisher code.
    for name, (kind, want) in PINS.items():
        path = os.path.join(source, name)
        try:
            with open(path, "rb") as f:
                data = f.read()
                got = digest(kind, data)
        except OSError as e:
            raise SystemExit("cannot read the publisher's %s: %s" % (name, e))
        if got != want:
            raise SystemExit("REFUSED: %s has %s %s, not the pinned %s" % (path, kind, got, want))
        with open(os.path.join(directory, name), "xb") as f:
            f.write(data)
    # the two modules as one package, so tokenization_qwen4's relative import of encoding_qwen4 resolves
    pkg = types.ModuleType(PACKAGE)
    pkg.__path__ = [directory]
    sys.modules[PACKAGE] = pkg
    enc = importlib.import_module(PACKAGE + ".encoding_qwen4")
    tokmod = importlib.import_module(PACKAGE + ".tokenization_qwen4")
    tok = tokmod.Qwen4Tokenizer.from_pretrained(directory, local_files_only=True)
    return enc.Qwen4ChatEncoder(tok), tok


def compare(doc, directory):
    encoder, tok = load(doc["dir"], directory)
    import tiktoken
    import transformers
    out = {"pins": {k: v[1] for k, v in PINS.items()},
           "versions": {"tiktoken": tiktoken.__version__, "transformers": transformers.__version__,
                        "python": sys.version.split()[0]},
           "results": []}
    for case in doc["cases"]:
        try:
            segs = encoder.encode(case["messages"], case.get("tools") or None,
                                  add_generation_prompt=bool(case.get("add_generation_prompt")),
                                  enable_thinking=case.get("enable_thinking"),
                                  reasoning_effort=case.get("reasoning_effort"),
                                  preserve_thinking=case.get("preserve_thinking", True))
            ids = encoder.to_tokens(segs)
            out["results"].append({"id": case["id"], "text": "".join(s.text for s in segs), "ids": ids,
                                   "segments": [[s.text, bool(s.allow_special)] for s in segs]})
        except ValueError as e:
            out["results"].append({"id": case["id"], "error": "%s: %s" % (type(e).__name__, e)})
    json.dump(out, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        compare(json.load(sys.stdin), directory)
