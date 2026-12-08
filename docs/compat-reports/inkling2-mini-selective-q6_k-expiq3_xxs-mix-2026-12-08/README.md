# Inkling 2 Mini selective Q6_K / IQ3_XXS mix: admission record (2026-12-08)

**What is not flattering, first:**
- **Runner is slower than `llama.cpp` on this file, the prompt by far the most.** On a 16 GB Linux CUDA card at `-c 102400 --kv q8 --kv-ring on -b 256`, the released Runner 1.24.0 Linux binary reads a prompt at `246.63` tok/s after a 512-token prompt and `192.85` tok/s after a 98,304-token prompt, against `llama.cpp` `b12921` (`08dc1cea9`) at `1,436.25` and `816.43`: `0.17x` and `0.24x`. It decodes at `47.30` and `34.17` tok/s against `64.19` and `45.30`: `0.74x` and `0.75x`.
- **Larger files are closer to the reference.** On the release gate's 8 held-out documents (20,792 positions, the card's comparison of 15 files), 7 larger files are better than this one in all 8 documents; the largest ratio is against our own 14.30 GB selective file, `R = 2.1288` [`2.0660`, `2.1919`] (this file's summed KL over that file's).
- **Plain top-1 and weakest windows.** Against the publisher's float32 reference on the CPU route with float32 K/V, plain top-1 is `92.92%` on raw text (`1,850/1,991`) and `95.73%` on chat (`1,906/1,991`); the weakest 64-position sliding windows read `0.09902` (raw, corpus positions `1901..1964`) and `0.08147` (chat, `1246..1309`). On chat, the opt-in CUDA route with the q8 ring reads `8%` more mean KL than the CPU route with float32 K/V (`0.02153` against `0.01994`), nearly all of it in the user turns (`0.13096` against `0.10660` on `115` positions; the `1,872` assistant positions read `0.01467` against `0.01450`).
- **All 24 `gate_up` expert stacks are 3-bit `IQ3_XXS`.** The `down` stacks of layers 20 to 23 are `IQ4_NL`.
- **Headroom at 102,400 on a 16 GB card is about 1.6 GiB idle** (see Fit). Placement under VRAM pressure from another process or a larger reserve was not measured.
- **Not rebuildable byte for byte from public material.** The importance matrix (`sha256` `780f78dd...`) is not published, and the code of stages 2 and 3 (below) is not in Runner and not public yet.
- **Session images:** with `--kv q8 --kv-ring on`, `--session-out` and `--suspend-after` are refused: the ring cache's image could not be resumed.
- **Platform scope:** measured on a Linux x86_64 host with a 16 GB CUDA card only. Not measured on Windows; `inkling2_loop` has no Metal implementation.

## File and recipe

- **Repository and file:** `Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expIQ3_XXS-mix-GGUF` at `3c4787b46a303408562c0f8c41e80e93bce96795`, `Inkling-2-Mini-selective-q6_k-expiq3_xxs-mix.gguf` (`12,224,115,776` bytes, sha256 `b854ce1bce571106f9b1423c8556b30f4e6225e35228c7266958d058ac8100a5`, the Hub's content hash for the file at that revision).
- **Parent:** `unsloth/Inkling-2-Mini-GGUF@45fd08764f2b0bf16b03a5483a80e5c7aaec8772`, `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file` (`22,867,452,896` bytes, sha256 `2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68`, the publisher's checkpoint `thinkingmachines/Inkling-2-Mini@b85c3cfa615fc413cc9af3379f491b963f3b586a` bit for bit in GGUF layout).
- **Stage 1, a Runner command:** the released Runner 1.23.0 Linux binary (`sha256` `6c6c090bc16e3a2e31ee2bc92f7edea9de0354de3e6643c6632ffddab353311a`), `--rewrite --type-plan plan.json --type-plan-strict --imatrix <imatrix.gguf>`. Type plan `plan.json` (published beside the file, sha256 `850fec88fb98a30125c0ecd3b87fc90c53385da69f599d925453c8c22d795dbb`): 174 tensors, `Q6_K` 146 (dense attention, `token_embd`, `output`), `IQ3_XXS` 24 (every `gate_up` expert stack; for the 20 stacks the parent stores in NVFP4, each expert's `.scale` folded into the block scales and the `.scale` tensor omitted), `IQ4_NL` 4 (the `down` stacks of layers 20 to 23); every other tensor as the parent stores it. Importance matrix sha256 `780f78dd61cc11f9b3df7dabedbef5d94ab718af4d3590b964a7885b726c4f07` (not published; the same matrix as the 14.30 GB file's, described in `docs/compat-reports/inkling2-mini-selective-q6_k-expnvfp4-mix-2026-12-01/README.md`). Stage 1's provenance sidecar is published beside the file (`stage1.gguf.quant.json`).
- **Stages 2 and 3, outside Runner (code not public yet):** with one recording of the parent's expert inputs (Runner's CPU route, 256 windows of text in four groups of 64, 125,695 tokens, split by window into fit and held-out halves), stage 2 refits the block scales of the 24 `IQ3_XXS` `gate_up` stacks and the 4 `IQ4_NL` `down` stacks against each expert's outputs (a least-squares solve a row, pulled toward the stock scale, rounded to fp16), and stage 3 searches the `IQ3_XXS` `gate_up` codes by greedy coordinate descent against the same output error. An expert whose held-out error is worse keeps its starting bytes. Types, layout and size do not change. The card states the settings.
- **Tensors:** 724 (the parent's 744 less the 20 folded `.scale` tensors): `F32: 354`, `BF16: 176`, `Q6_K: 146`, `IQ3_XXS: 24`, `NVFP4: 20`, `IQ4_NL: 4`.

## Byte checks against the parent and stage 1

- **Against the parent `UD-Q8_K_XL`:** GGUF header key-value entries `59/59` byte-identical, none added or removed (`tokenizer.*` and `general.*` included; `tokenizer.chat_template` `6,868` bytes, sha256 `53a9035f32559457...`, the publisher's template byte for byte). Every one of the 550 tensors that keeps the parent's name, type and shape is byte-identical to it (334 `F32`, the 20 `F32` `.scale` tensors of the `down` stacks, 176 `BF16`, and the 20 NVFP4 `down` expert stacks of layers 0 to 19).
- **Against stage 1's write:** header `59/59` and tensor order identical; `696` of `724` tensors byte-identical, and the `28` that differ are exactly the 24 `gate_up` and 4 `down` stacks stages 2 and 3 change.

## Binary of record

The released Runner 1.24.0 Linux binary, `runner-linux-x86_64` (`sha256` `16340f21080120af2674056f81fec73bb44aecf722fac6e2dd1cbbd5fa82b905`, as the `v1.24.0` release's `SHA256SUMS` lists it), built from commit `3dfd32223a2aa398c3af2c8b1a1e1a34b0583ee0` with GCC `13.3.0`, clean. Every anchor row, protocol check, fit reading, speed cell and tier-smoke cell below ran from that binary; the instrument is `scripts/gold-logits.py` as `v1.24.0` ships it.

## Numerical anchor against the publisher's float32 reference

Anchor: `thinkingmachines/Inkling-2-Mini@b85c3cfa` in float32 eager arithmetic (transformers PR #51050 at `6173a2f6`, through the dequantizing store on CPU; reference rows `ref-raw` `3bce48da...`, `ref-chat` `f6861dc1...`, the same rows as the 2026-11-22 and 2026-12-01 Inkling records), `scripts/gold-logits.py` over 1,991 positions per corpus (stride 1, top 20, token-id keyed, each score consuming the reference's 2,000 token ids) plus full-row 200,058-vocab KL over 1,999 positions. Corpora: raw, `tests/fixtures/gold-corpus-2k.txt` (sha256 `56e9fcba...`); chat, the 2026-11-22 Inkling admission record's chat corpus (sha256 `98c78169...`). Weakest windows are 64 positions, zero-based and inclusive.

Bar: mean KL `<= 0.05` AND margin-qualified top-1 `>= 97%` on every row. **PASS on all four rows.**

| corpus | route | mean KL | median KL | max KL | plain top-1 | margin-qualified top-1 | weakest 64-pos window | full-row mean KL (1,999 pos) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| raw (`56e9fcba...`) | CPU (`--gpu off`, 12 threads, `-c 4096 -b 64 --kv f32`) | `0.03263` | `0.01563` | `1.02907` | `92.92%` (`1,850/1,991`) | `98.94%` (`1,492/1,508`) | `1901..1964` (`0.09902`) | `0.02726` |
| chat (`98c78169...`) | CPU (`--gpu off`, 12 threads, `-c 4096 -b 64 --kv f32`) | `0.01994` | `0.00256` | `2.09609` | `95.73%` (`1,906/1,991`) | `99.15%` (`1,746/1,761`) | `1246..1309` (`0.08147`) | `0.02016` |
| raw (`56e9fcba...`) | CUDA opt-in (`RUNNER_INKLING2_CUDA=1`, `-c 102400 -b 256 --kv q8 --kv-ring on`, whole on the device) | `0.03267` | `0.01583` | `1.11299` | `92.97%` (`1,851/1,991`) | `99.07%` (`1,494/1,508`) | `1901..1964` (`0.09557`) | `0.02734` |
| chat (`98c78169...`) | CUDA opt-in (`RUNNER_INKLING2_CUDA=1`, `-c 102400 -b 256 --kv q8 --kv-ring on`, whole on the device) | `0.02153` | `0.00240` | `2.07008` | `95.53%` (`1,902/1,991`) | `99.09%` (`1,745/1,761`) | `1246..1309` (`0.07366`) | `0.02149` |

- **CUDA route verification:** both CUDA scores' load lines read every weight on the device (`393` tensors, `11.830 GB`, `256 MiB` kept free) and the resident prompt program at 256 positions a call; their route JSON reads `placed=W`.
- **Chat by role, CUDA q8 ring against CPU float32 K/V:** assistant `1,872` positions `0.01467` against `0.01450`; user `115` positions `0.13096` against `0.10660` (`88.5%` of the chat difference); system `4` positions `0.08773` against `0.07576`.
- **Released 1.23.0 binary:** on the CPU route every printed metric of the raw and chat rows is the same as on 1.24.0, and both full-row text receipts are byte-identical.

## Release gate and depth reads (on the file's card)

- **Sealed 8-document gate:** 8 held-out documents, 2,599 scored positions each (20,792), CPU route with float32 K/V, Runner at commit `a9944bfe`: pooled mean KL `0.01763`, plain top-1 `93.56%` (`19,453`), margin-qualified top-1 `99.42%` (`14,827/14,914`); by document, mean KL `0.01381` to `0.02386` and margin-qualified top-1 `99.32%` to `99.62%`, so the bar holds pooled and in every document. The comparison with 15 other files (7 wins, 8 not) is on the file's card.
- **Depth:** the card's "Quality by depth" table reads three texts of about 127,000 positions (code, prose, templated chat) against the parent GGUF's own output, not against the publisher's float32 reference.

## Protocol checks on this file (released 1.24.0 binary)

- **Tokenizer differential (`scripts/difftok.py` vs pinned publisher `b85c3cfa`):** `0/721` strings differ on `tests/fixtures/tokenizer-corpus.txt`; `0/1` differs on whole `tests/fixtures/gold-corpus-2k.txt`.
- **Vocab types (`scripts/check-vocab-types.py`):** `plain=199998 added_nonspecial=0 special=60 | failures=0 reports=0`.
- **Template conformance (`scripts/template-conformance.py --family inkling2 --require-tokens`, this file as tokenizer):** `CLEAN`, `37/37` cases compared with `0` differences and `37/37` token-level identical (`2` n/a developer-role cases, `2` intentional image-part refusals).
- **Tool protocol (`scripts/tool-protocol-check.py`, cases A, B, C buffered and streamed, `-c 4096`, `400` tokens, shipped generic preset):**
  - CPU default route (`--gpu off`, 12 threads): **PASS (6/6)**, all ending in `finish_reason: tool_calls` (`docs/cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expiq3_xxs-mix-cpu.json`).
  - CUDA opt-in route (`RUNNER_INKLING2_CUDA=1`, whole on the device: `393` tensors, `11.830 GB`, resident prompt program): **PASS (6/6)**, all ending in `finish_reason: tool_calls` (`docs/cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expiq3_xxs-mix-cuda.json`).
- **Session-image refusal:** with `--gpu off -c 4096 --kv q8 --kv-ring on`, both `--session-out <path>` and `--session-out <path> --suspend-after 4` exit `1` with `this model's KV layout (a tied-V cache, or a ring with a gap below its span) cannot be resumed`, and neither writes an image.

## Fit at 102,400 on a 16 GB Linux CUDA card

`--info fit` at `-c 102400 --kv q8 --kv-ring on` (batch 256): `dev free` `14.83 GiB` of `15.48 GiB`, after Runner's own context, the module and its buffers (`0.20 GiB`, `211,460,096` bytes). Out of that come the weights `11.16 GiB` (`11,983,423,488` bytes as the driver allocates them; `11.83 GB` of stored rows), the K/V rings in q8 and histories `1.79 GiB` (`1,926,365,184` bytes), the resident prompt program `0.04 GiB` (`41,023,488` bytes) and `0.25 GiB` kept free: `13.24 GiB` in all, about `1.6 GiB` to spare with the card otherwise idle. Verdict: every weight on the device, `FITS WITH --kv q8`.

## Speed (released 1.24.0 binary and `llama.cpp`, one session)

Linux x86_64 host, 16 GB CUDA card, NVIDIA driver `595.112.07`, no other job on the card. Runner: `--bench-json`, `-c 102400 --kv q8 --kv-ring on -b 256 -t 12 --draft off --temp 0`, 64 decode tokens; every run's load lines read every weight on the device and the resident prompt program. `llama.cpp` `b12921` (`08dc1cea9`): `llama-server -c 102400 -np 1 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 -ngl 999 -fit off --no-context-shift -t 12`, all 49 layers on the card, the same prompt texts, 64 generated tokens. Each figure is the mean of two runs after one discarded warm-up.

| | 512-token prompt | 98,304-token prompt |
|---|---:|---:|
| prompt, Runner 1.24.0 (tok/s) | `246.63` (`0.17x`) | `192.85` (`0.24x`) |
| prompt, `llama.cpp` (tok/s) | `1,436.25` | `816.43` |
| decode, Runner 1.24.0 (tok/s) | `47.30` (`0.74x`) | `34.17` (`0.75x`) |
| decode, `llama.cpp` (tok/s) | `64.19` | `45.30` |

## Tier-smoke pins (`linux-x86_64-cuda`, released `v1.24.0` Linux binary)

Both cells ran from `runner-linux-x86_64` (`sha256` `16340f21080120af...`, commit `3dfd3222`) on this file (`sha256` `b854ce1b...`, `-c 1024 -b 64`, `max_tokens=600`, `temperature=0`, `enable_thinking=false`, `reasoning_effort="none"`), each pinned and then compared in a second run:

- **CPU cell (`--gpu off`, 12 threads):** `match` (`25.25 s`, pinned in `30.01 s`), `622` bytes, `378` completion tokens, `finish_reason=stop`, `"Mercury"` found, `output_sha256` `334395d325053c4286812a900754775881c9c38e6df5bf5cae4cb9b784acede0`.
- **CUDA cell (`RUNNER_INKLING2_CUDA=1`, whole on the 16 GB card: `393` tensors, `11.830 GB`, `256 MiB` kept free):** `match` (`9.61 s`, pinned in `9.59 s`), `622` bytes, `378` completion tokens, `finish_reason=stop`, `"Mercury"` found, `output_sha256` `334395d325053c4286812a900754775881c9c38e6df5bf5cae4cb9b784acede0`, byte-identical to the CPU cell.
- **`--adapt-info`:** adapter serving supported; LoRA training supported on the CPU (no training run performed on this file).
