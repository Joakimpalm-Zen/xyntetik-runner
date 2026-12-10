"""The one real gemma-4 chat template test-template reads (R6.147.1.1), held to its sha256.

tests/test_template.c's test_gemma4_template_selection reads Google's mainline template from the copy the
repository already keeps as golden-pass evidence and asserts it selects gemma4-mainline. That assertion is only
as good as the file is Google's template, so a copy edited by hand fails here. The other gemma4 forms are
tested on synthetic templates there, and on their pinned references by scripts/template-conformance.py.
"""
import hashlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAINLINE = ROOT / "docs" / "golden-pass-evidence" / "embedded-templates" / "gemma-4-12B-it-Q4_K_M.jinja"


def test_the_mainline_evidence_file_is_googles_template():
    # gemma-4 12B / 26B-A4B / 31B's tokenizer.chat_template, byte for byte
    assert hashlib.sha256(MAINLINE.read_bytes()).hexdigest() == \
        "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
