# Compatibility checks

Compatibility is recorded per model artifact, execution route, and API
consumer. A report must name the model hash, exact build/reference,
configuration, hardware, commands, and checks actually executed. Missing
models, devices, reference assets, or dependencies are not passes.

## Model and reference checks

`tests/compatibility/models.json` pins real GGUFs and their reference/check
parameters. Model files are not committed. The coverage inventory also
records admitted layouts with no pinned artifact or independent anchor;
being listed by `--info caps` does not certify a model automatically.

```sh
python3 scripts/compat_matrix.py --verify-files --load   --reference /path/to/llama-cli   --out tests/compatibility/out/model-load.json
```

Select the intended model/check/backend with the harness's `--help` options.
It verifies file identity before running declared load, tokenizer, greedy
reference, CPU/GPU, chat/tool, context, and performance checks. Current
release/device records live in [compat-reports/](compat-reports/) and the
[device ledger](device-evidence.json). New local output goes to
`tests/compatibility/out/`; generated output is not a regression fixture.

The publisher's float32 implementation is the primary numerical anchor.
`scripts/gold-logits.py` and the [published reference comparison](golden-pass-2026-09-07.md)
state dtype, attention implementation, device, tokenizer/model hashes, and
covered positions. llama.cpp is the wider quantization/reference oracle.
Report tie-classified divergences beside strict greedy counts, and state
where a publisher's tokenizer artifacts disagree with each other.

## Exact and tolerance routes

Exact CPU/GPU checks pin scalar/eager execution: `RUNNER_CUDA_TC=0`,
`RUNNER_MOE_EAGER=1`, and the applicable Metal matrix pin
`RUNNER_METAL_MM=0`. Build flags, compiler/libm, and cache state belong in
the record. A different build is a different numerical configuration.

Default tensor-core/matrix, fused-routing, and other reassociated paths
are held to their established type/shape/model tolerance gates. A scalar
identity result does not certify a faster route; a tolerance result does
not authorize widening the scalar identity contract. See
[performance routes](performance.md) and the manual's backend tables.

## Tokenizers and templates

Tokenizer checks use the committed 721-string corpus and immutable
publisher assets. Install the tokenizer requirements and use
`scripts/difftok.py --help` for `--capture`, `--ref-revision`, and `--ref-ids`.
A reference-ID capture can be replayed offline and refuses a different
corpus. The four pinned captures under
`tests/compatibility/tokenizer-references/` are intentional regression inputs.

An admission also compares over the publisher's whole vocabulary:
`scripts/difftok.py --vocab` encodes every model-vocabulary entry, decoded to
text, on both sides. The 721 strings never reached the whole-word cases a
BPE's merge rule decides (Llama 3.2 differed on 1 of them and on 674
vocabulary entries; [the whole-word rule](compat-reports/bpe-ignore-merges-2026-10-30/README.md)).
The compatibility matrix runs it for every row with a `tokenizer_reference`,
gates where the row declares `check_params.tokenizer.expect_vocab_divergences`
and reports the count otherwise; a new admission declares its count.

Mistral v0.3, Phi-3.5, and Salamandra gate against their published
SentencePiece models; tokenizer.json comparisons are a separate
informational column. Lucie's custom-normalizer difference remains a
separate limitation. The [SentencePiece evidence](tokenizer-spm-2026-10-03.md)
records those distinctions. Do not replace reference IDs with Runner's own
output to make a tokenizer gate pass.

`scripts/template-conformance.py --require-tokens` checks rendered prompts
against pinned publisher templates/tokenizers. Text-only checks and
accounted-for deviations do not establish token identity for every family.
Keep template baselines, allowlists, and coverage declarations deliberate.

Qwen4 tokenizes protocol markers separately from caller text. Checking
the rendered string alone can hide a change to the tokens the model reads.
Set `RUNNER_QWEN4_ENCODER` to a Python interpreter with Transformers,
tiktoken and blobfile. Set `RUNNER_QWEN4_PUBLISHER` to a directory with
`encoding_qwen4.py`, `tokenization_qwen4.py`, `tokenizer_config.json` and
`tiktoken.model` from `Qwen/Qwen4-35B-A3B` at
`e45bb9529f2e6c3f4c2c91984926a3e1619f296d`. The helper checks the four
file hashes and loads only those copies. The comparison uses the encoder's
IDs and also tokenizes each segment with the GGUF tokenizer. A missing
encoder leaves the tokens unchecked and fails `--require-tokens`.
The compatibility Jinja comes from the same revision's `tokenizer-compat`
directory. The harness reads its tokenizer settings from that directory.

```sh
python3 scripts/template-conformance.py --require-tokens \
  --family qwen4 --family qwen4-unsloth-gguf \
  --family qwen38-flash-next --family qwen38-flash-next-gguf
```

Flash Next's publisher template rejects a leading developer turn and
a tool loop without a user query. Runner supports these inputs as
extensions. The harness checks that the publisher still rejects them
and compares Runner's prompt bytes with the pinned four-part file's
template. It reports these separately from publisher matches.

The tokenizer each family reads, and the template GGUF of a family whose
oracle is a GGUF's own template, is a small vocab-only file pinned in
`tests/compatibility/tokenizer-sources.json` (R6.166): the KV metadata of a
published GGUF (repository, full revision, sha256), with no tensors, made by
`scripts/derive-tokenizer-gguf.py`. Put every pinned file on a shelf with:

```sh
python3 scripts/derive-tokenizer-gguf.py --from-record tests/compatibility/tokenizer-sources.json --shelf models
```

It reads only each file's header, by range requests on the pinned revision,
and checks every result against its pinned sha256. The tool refuses a file
that is not the pinned one; `--allow-unpinned` runs it, prints `UNPINNED` on
that family's line, exits 2 and makes the run unusable as an admission. Each
family's line names the file it used and that file's sha256.

## API and library consumers

```sh
python3 -m venv .compat-venv
.compat-venv/bin/pip install -r tests/compatibility/requirements.txt
npm ci --ignore-scripts --prefix tests/compatibility/node
.compat-venv/bin/python scripts/consumer_compat.py
```

`make compat-consumers` runs the consumer check after dependencies are
installed. The OpenAI/Anthropic Python and Node SDKs, LiteLLM, LangChain,
and separately pinned AI SDK smoke exercise real response builders/parsers.
CI must run mandatory consumer tests rather than treating missing packages
as compatibility. [CI](ci.md) documents the current execution lanes.

[Agent setup](agent-compatibility.md) describes endpoint choices and current
limits. [The agent torture matrix](agent-torture.md) checks constrained
calls, truncation, tool selection, and transport normalization with fixed
requests. Full client-loop evidence needs the installed client, not only a
replayed capture or compatible JSON shape.

## Evidence ownership

Keep current coverage dispositions and public evidence for retained claims.
The inventory in `tests/compatibility/coverage.json` names executed protocol
and client-loop records and separates PASS, FAIL, NOT RUN, and UNSUPPORTED.
`tests/test_coverage_inventory.py` and `scripts/check-evidence-paths.py`
require the referenced evidence to exist. Reference hashes, frozen labels,
and numerical fixtures remain inputs; superseded generated run output is
not part of the executable test suite.
