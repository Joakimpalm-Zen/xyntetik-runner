#!/usr/bin/env python3
"""Generate the optional test-nemochonk-m2 vectors from Mistral's Tekken v15.

Use the published tekken.json, independent of the GGUF under test. The
existing C gate checks raw encoding and decoding, chat text and token IDs.
See docs/compat-reports/nemochonk-2026-12-18/README.md for reproduction.
"""

import argparse
import json
from pathlib import Path
import sys

from file_digest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
TEKKEN_SHA256 = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
ROW = "nemochonk-nano-95b-a7b-preview-q8_0-mxfp4"


def text_cases():
    # The numeric pre-tokenizer splits triples from the right.
    for n in range(1, 11):
        yield "1234567890"[:n]
    yield from (
        "a\0b", "\0", " 000 11111", "foo_foo_bar{}()+;", "\n\r\n\t   ",
        " C’est ça", "123456789012345678901234567890", " 1234 ٥٦٧٨٩",
        "한글\u0300 Å", "🇸🇪 🚀 🚲 🏞️", "Ä Ö İ ß 🫶🏿", "你在做什么？", "e\u0301",
        "[INST]literal[/INST]", "abc1234XYZ", "one?\n\nTwo", "a." * 150,
        (ROOT / "tests/fixtures/gold-corpus-2k.txt").read_text(encoding="utf-8")[:650],
    )


def chat_cases():
    manifest = json.loads((ROOT / "tests/compatibility/tier-smoke.json").read_bytes())
    prompt = manifest["rows"][ROW]["pins"]["linux-x86_64-cuda/cuda"]["spec"]["prompt"]
    return (
        [{"role": "user", "content": prompt}],
        [{"role": "system", "content": "Be concise."},
         {"role": "user", "content": "1234 12345 1048576 café 東京"}],
        [{"role": "user", "content": "One?"},
         {"role": "assistant", "content": "1"},
         {"role": "user", "content": "Two?"}],
        [{"role": "user", "content": 'Quotes "and" \\x.\n\nÖl är gott.'}],
    )


def vectors(path):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    chat = MistralTokenizer.from_file(str(path))
    tokenizer = chat.instruct_tokenizer.tokenizer
    texts = [
        {"name": str(i), "utf8_hex": text.encode("utf-8").hex(),
         "ids": tokenizer.encode(text, bos=False, eos=False)}
        for i, text in enumerate(text_cases())
    ]
    chats = []
    for i, messages in enumerate(chat_cases()):
        for effort in ("low", "high", "max", None):
            request = {"messages": messages}
            if effort is not None:
                request["reasoning_effort"] = effort
            ids = chat.encode_chat_completion(ChatCompletionRequest(**request)).tokens
            rendered = tokenizer.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
            chats.append({"name": f"{i}-{effort or 'default'}", **request,
                          "ids": ids, "rendered": rendered})
    return {"text_vectors": texts, "chat_vectors": chats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tekken", type=Path, help="NemoChonk's published tekken.json")
    args = parser.parse_args()
    if sha256_file(args.tekken) != TEKKEN_SHA256:
        parser.error("tekken.json differs from the pinned NemoChonk tokenizer")
    json.dump(vectors(args.tekken), sys.stdout)
    print()


if __name__ == "__main__":
    main()
