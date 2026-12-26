# Model support

This page is one list: the model files Runner validates and when each one last
passed a validation run. It is not a compatibility list and not a correctness
verdict. What loads is the
[support matrix](../MANUAL.md#support-matrix), `runner --info caps` and
`runner --info doctor`; what was measured is in the
[model evidence](model-evidence.md) and the admission documents each row
links. Every row on this page is rendered from
[`docs/model-tiers.json`](model-tiers.json), and every mark carries the Runner
version and date of the run that wrote it. Nothing is re-tested on a schedule
(policy decision 2026-10-28): a mark stands until the next validation run or
an immediate need re-runs it, and the page is the paper trail of when each
file was last validated, with which Runner.

Three rules:

- An architecture or quantization format that loaded in 1.0.0 keeps loading in
  every 1.x release ([versioning policy](versioning.md)). A listing never removes
  a path or waives a compatibility regression.
- No unmeasured configuration inherits a pass from a neighbouring row. A row is
  a claim about the file and the backends it names, nothing wider.
- A historical result is never presented as a current one: a mark names the
  version and date of its run, and an old mark stays dated.

## One list

Every validated file is on one list, by family. Validation is not on a clock:
a file is validated when the project runs a bigger validation round or has an
immediate need, not with every release, and a mark says when that last happened.
Tier 1 files receive active validation. Tier 2 files receive fixes on report
and keep their regression coverage. Earlier decisions remain in the
[transition log](#transition-log). Upcoming files await validation.

## What a row claims, and what it does not

A row records validation against stated criteria. It does not promise
that a model's answers are correct. Each row keeps three things apart:

- **Numerical correctness**, against the publisher's float32 implementation.
  Where no float32 reference is feasible, the row says "anchor: agreement with
  another engine, not fidelity" in those words.
- **Protocol correctness**: tokenizer, chat template, tool protocol and API
  surfaces, for the features the row lists. A feature not listed is not
  claimed.
- **Task quality**: benchmarks, which do not follow from the fidelity bar and
  which no row claims.

A row leads with what it does and does not claim. A row for a model that ships
a vision component Runner does not load starts with "Text path only", and an
experimental row starts with "Experimental".

A disclosed near-miss may be named here with its measured shortfall. A row
that says "not admitted" records that result without claiming support or
backend validation; it carries no gate cells. The gpt-oss publisher-file row
and the keep-30 derivative's disclosure are separate file records.

## The envelope and the evidence bar

Each row names the upstream checkpoint, the file with its sha256 and
the quantization, the features it claims, its numerical anchor, the context
tested and the known limits, what is still missing, the device class and
backend of its validation run with the version and date of the last one, a
mark per backend, the file's LoRA compatibility, and its history. A head or an adapter also names the row
it runs with.

Each file keeps one current cell per backend: a new record replaces that
backend's earlier cell and names the actual device class. The evidence
keeps earlier class comparison outcomes, and every class's pin stays in
`tests/compatibility/tier-smoke.json`. A retained pin alone is not a pass.

The LoRA compatibility is the file's own `runner --info adapter` answer,
recorded by the gate run: whether the LoRA backward admits the file
(training) and whether an adapter can be served on it, each with the refusal
sentence when not. It says the backward admits the file; it is not a claim
about the quality of training it. For a head or an adapter the answer is the
trunk's or the base's, the model the configuration trains and serves on.

The evidence bar for leaving Upcoming:

1. Numerical: `scripts/gold-logits.py` against the publisher's float32
   implementation on at least the family's smallest member where one exists;
   otherwise the row says "anchor: agreement with another engine, not
   fidelity".
2. Protocol: a tokenizer differential and chat-template conformance against
   the publisher's template, token for token
   (`scripts/template-conformance.py --require-tokens`); the tool protocol
   where the family has one.
3. Repeatable: a pinned greedy output on the named file, which a later build is
   compared against (the validation smoke below).
4. A recorded run on a real device class, written by the machine.

External hardware and community contributions count only as reproducible
records with a realistic path to revalidation.

For numerical scope and negative results, see [the fidelity method](fidelity-method.md).

## The validation run

**The validation smoke, for every file a run includes**, on the device class its row names. `scripts/tier-smoke.py` hashes the file against its row, records the
file's `--info adapter` answer, serves the file and asks it one user turn
through its own chat template, as a client would (`POST /v1/chat/completions`:
list the eight planets of the Solar System in order, temperature 0, 48
tokens, not streamed, `enable_thinking` false so a thinking family answers
within the budget; `-c 512 -b 64`), and compares the reply's content, as UTF-8
bytes, with the pin under
[`tests/compatibility/tier-smoke/`](../tests/compatibility/tier-smoke.json),
one pin per device class and backend. The reply must name "Mercury", a fact
from outside Runner, and hold at least 96 bytes, or it is never pinned, so
the comparison has something to catch. The anchors are the file's sha256 and
that fact; the pin itself only says whether this build reproduces the one
that wrote it. The one-shot `-p` is not what the smoke measures: it is a raw
prompt with no chat template, which an instruct model continues instead of
answering.

**When it runs.** Not on a schedule and not by age. The smoke, and the full
evidence bar above where a row's path changed, run in the bigger validation
runs the project starts (a release campaign, a kernel or architecture
rewrite) and on immediate need (a reported regression on a path the file
uses). A pull request does not trigger a re-run by itself. Each run writes
its Runner version and date into the row, which is the paper trail: the
[overview](#overview) shows for every file when it was last validated and
with which Runner, and an old mark stays dated rather than being re-run.

**A new admission** records the pass that admitted it: the row joins the
list, with the version, date and device
class of its validation run written by `--record`, never typed.

A release does not depend on a row's record: nothing is re-tested per release or
on a schedule, and `scripts/model-tiers.py --check` holds each row's shape.

## Run the smoke and record it

On the device class the row names, from a clean checkout of the commit being
checked and a `runner` built from it. Give every file by its path: the lab
hosts keep models in a workspace directory, not in the Hugging Face cache, and
the smoke hashes the path it is given against the row before it runs
anything.

```sh
# optional, on a host whose disk throttles: read the file once, so the
# memory-mapped load does not fault in slowly during the run
dd if=/models/Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered.gguf of=/dev/null bs=64M

# compare with the pin and write the result into the roster
python3 scripts/tier-smoke.py --row qwen3.8-27b-gsq-rco-iq3_s-recovered \
    --model /models/Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered.gguf --record

# a head or an adapter: name the file of the row it runs with, too
python3 scripts/tier-smoke.py --row qwen3.8-27b-mtp-q8_0 \
    --model /models/Qwen3.8-27B-MTP-Q8_0.gguf \
    --with-model /models/Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered.gguf --record

# every row this machine's class gates, files found by name under a directory
python3 scripts/tier-smoke.py --models /models --record
```

The device class comes from the binary's own `--info caps`, matched against
[`docs/device-evidence.json`](device-evidence.json). The backend defaults to
the row's; `--backend cpu` adds a CPU cell on a GPU host. Run that cell with
the GPU visible, since the smoke serves it with `--gpu off` itself: a GPU
hidden with `CUDA_VISIBLE_DEVICES=-1` leaves `--info caps` with no GPU, which
matches no GPU class (an empty value hides the GPU on Linux, not on Windows).
When no class matches, the refusal lists every class
with the caps fields it expected otherwise; `--device-class` names the class
outright. `--record` writes the
cell and the `--info adapter` answer into the roster and re-renders this page:
commit `docs/model-tiers.json` and this file together.

The first run on a row and backend has no pin: run it once with `--pin`
instead of `--record`, commit the pin, then run with `--record` from the clean
tree that holds it. Each run starts `runner --serve` on a free local port,
sends the one request and stops the server. A `--pin` run whose reply does
not name the fact, or is shorter than the minimum, refuses and prints the
reply with how the turn ended; give that row its own `prompt`, `n_predict` or
`request` in [`tests/compatibility/tier-smoke.json`](../tests/compatibility/tier-smoke.json)
rather than lowering the minimum. A pin is the reply's bytes as sent and the
manifest is written with LF, so a Windows host writes the same files as any
other. When a release changes generated tokens on purpose (the
[versioning policy](versioning.md) allows it), the pin mismatches. Read the
difference; then `scripts/tier-smoke.py --retire --row ID --backend B
--device-class C` removes the pin, its manifest entry and the cell that cites
it, and the row is pinned again, with the reason in the commit. A pin is never
overwritten in place.

The checks: `scripts/model-tiers.py --check` (the roster's structure),
`--docs-check` (this page against the roster) and
`--check-hub` (every file's resolve URL, built from its record, must answer 200
with the recorded sha256 and size; it needs the network, so it is run by hand).

<a id="cards-and-site"></a>
## The overview, the README, the cards and the site

The overview groups validation runs by family in alphabetical order.
Expand a family to see its models and files, when each file was last
validated and which Runner version was used. The detailed records below
follow the same order. Each family summary covers all its files for
each backend and for training. The table shows
✅ when every file is recorded, 🟨 *k of n* when k of its n files are (a
declared limit beside recorded files counts as not run), a hyphen when none
is, n/a when every file has a declared limit there, and failed when any
file recorded a failure. For Train, recorded means the LoRA backward admits
the file, and a refusal counts as a declared limit. Inside, each model's
line names it with its label (text path only, experimental), and its table
gives one row per file with its CPU, CUDA, Metal and Train cells: a
recorded gate as its version and date, `failed` with its version and date
for a recorded failure, `n/a` linked to the manual's support matrix, and a
blank cell where nobody has run the gate yet. The Train cell is the
recorded `--info adapter` answer, ✅ with its version and date or `no:` and
the refusal. The file name links to its row further down this page.

This page is the only render of the marks (2026-10-27: one rendered table,
moved here from the README the same day). Three more places link to it
instead of carrying a copy, so none can drift and nothing watches them:

- **The README.** Its "Actively validated models" section says what the
  release check is and links to the overview here.
- **The Hugging Face cards.** Every repository that holds a published row's
  file carries a `xyntetik-validated` block on its card, the last bullets
  of the card's own `xyntetik-status` block: one sentence, then one line
  per roster file of the repository naming it and linking to its row on
  this page (the row's id is the anchor). The block carries no marks or
  dates. A new published file's card gets the same block by hand, copied
  from any other card with the file name and anchor changed; nothing
  renders or pushes it.
- **xyntetik.com.** The Runner page's "Actively validated models" section
  links to the overview here and to the README's section; the landing
  page's model cards link to their Hub repositories, whose cards link here.

<!-- model-tiers:rows:begin (rendered from docs/model-tiers.json by scripts/model-tiers.py --write-docs; do not edit) -->

<a id="overview"></a>
## Validation runs at a glance

Policy decision 2026-12-21: only selected files from Inkling 2, Qwen4, NemoChonk Nano and Muse Glimmer 1.5 qualify for Tier 1.

**Tier 1 files**

- [Inkling-2-Mini-selective-q6_k-expiq3_xxs-mix.gguf](#inkling-2-mini-selective-q6_k-expiq3_xxs-mix)
- [Inkling-2-Mini-selective-q6_k-expnvfp4-mix.gguf](#inkling-2-mini-selective-q6_k-expnvfp4-mix)
- [Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf](#muse-glimmer-1.5-30b-ud-q5_k_xl)
- [NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf](#nemochonk-nano-95b-a7b-preview-q8_0-mxfp4)
- [Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf](#qwen4-35b-a3b-iq3-640k-recovered)
- [Qwen4-35B-A3B-Q2_K.gguf](#qwen4-35b-a3b-q2_k-bartowski)

✅ *version date*: recorded gate · blank: nobody has run it yet · n/a: declared limit, linked to the manual · failed *version date*: recorded failure · Train shows the model's `--info adapter` answer. For companion files the probe runs on the base model alone. Trunk only means the verdict does not cover training the draft head. A ✅ indicates LoRA eligibility. It makes no claim about training quality. Links labelled Metal show separate checks. A pass covers four LoRA updates against CPU and an adapter reload. [Repeat the checks](compat-reports/metal-training/README.md). Metal + CPU means some weight products stayed on CPU. Metal refused means both requests returned the expected error before writing an adapter. A family's line sums up every file of its models, per backend and for Train: ✅ all recorded · 🟨 *k of n*: k of its n files recorded, a declared limit beside them counted as not run · a hyphen: none run · n/a: a declared limit on every file · failed: a recorded failure on any file. For Train, recorded means the LoRA backward admits the file, and a refusal counts as a declared limit. A mark with <sup>b</sup> was recorded on borrowed hardware: dated evidence the project may use and does not depend on. Each file name links to its envelope below.

<details>
<summary><b>Apertus</b>, 2 models: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Apertus v1.5 8B (Swiss AI), a third party's text-only extraction</b></td></tr>
<tr><td><a href="#apertus-v1.5-8b-text-q8_0"><code>apertus-v1.5-8b-text-q8_0.gguf</code></a></td><td nowrap>✅ 1.17.0<br>2026-11-13</td><td nowrap>✅ 1.17.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/apertus-v1.5-8b-text-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Apertus-8B-Instruct-2509 (Swiss AI)</b></td></tr>
<tr><td><a href="#apertus-8b-instruct-2509-q4_k_m"><code>swiss-ai_Apertus-8B-Instruct-2509-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.17.0<br>2026-11-12</td><td nowrap>✅ 1.17.0<br>2026-11-12</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/apertus-8b-instruct-2509-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#apertus-8b-instruct-2509-q8_0"><code>swiss-ai_Apertus-8B-Instruct-2509-Q8_0.gguf</code></a></td><td nowrap>✅ 1.17.0<br>2026-11-12</td><td nowrap>✅ 1.17.0<br>2026-11-12</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/apertus-8b-instruct-2509-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Cloudflare Clef</b>, 3 models: CPU 🟨 2 of 7 · CUDA 🟨 3 of 7 · Metal 🟨 3 of 7 · Train 🟨 3 of 7</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Cloudflare Clef (clef, on Qwen3.8-27B)</b>, text path only</td></tr>
<tr><td><a href="#cloudflare-clef-iq3_m"><code>Cloudflare_clef-IQ3_M.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/cloudflare-clef-iq3_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Cloudflare Clef Flash (clef, on Qwen3.5-9B)</b>, text path only</td></tr>
<tr><td><a href="#cloudflare-clef-flash"><code>Clef-Flash-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/cloudflare-clef-flash.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#cloudflare-clef-flash-q8_0"><code>Clef-Flash-Q8_0.gguf</code></a></td><td nowrap>✅ 1.7.1<br>2026-10-30</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/cloudflare-clef-flash-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Cloudflare Clef IQ3_S recovered (clef, on Qwen3.8-27B)</b>, text path only</td></tr>
<tr><td><a href="#cloudflare-clef-iq3_s-recovered"><code>Clef-backbone-IQ3_S.gguf</code></a></td><td></td><td></td><td></td><td><a href="compat-reports/metal-training/cloudflare-clef-iq3_s-recovered.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#cloudflare-clef-iq3_s-recovery-qr-001b-lora"><code>clef-IQ3_S-recovery-QR-001b.lora.F16.gguf</code></a></td><td></td><td></td><td></td><td><a href="compat-reports/metal-training/cloudflare-clef-iq3_s-recovery-qr-001b-lora.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#cloudflare-clef-iq3_s-recovery-qr-001e-lora"><code>clef-IQ3_S-recovery-QR-001e.lora.F16.gguf</code></a></td><td></td><td></td><td></td><td><a href="compat-reports/metal-training/cloudflare-clef-iq3_s-recovery-qr-001e-lora.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#cloudflare-clef-iq3_s-native"><code>Clef-IQ3_S.clef.gguf</code></a></td><td></td><td></td><td></td><td><a href="compat-reports/metal-training/cloudflare-clef-iq3_s-native.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>DeepSeek-V2-Lite</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>DeepSeek-V2-Lite-Chat (DeepSeek)</b></td></tr>
<tr><td><a href="#deepseek-v2-lite-chat-q6_k"><code>DeepSeek-V2-Lite-Chat.Q6_K.gguf</code></a></td><td nowrap>✅ 1.24.0<br>2026-12-10</td><td nowrap>✅ 1.16.0<br>2026-11-11</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/deepseek-v2-lite-chat-q6_k.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#deepseek-v2-lite-chat-q8_0"><code>DeepSeek-V2-Lite-Chat.Q8_0.gguf</code></a></td><td nowrap>✅ 1.24.0<br>2026-12-10</td><td nowrap>✅ 1.16.0<br>2026-11-11</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/deepseek-v2-lite-chat-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Devstral</b>, 1 model: CPU ✅ · CUDA - · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Devstral Small 2 24B Instruct 2512 (Mistral AI)</b></td></tr>
<tr><td><a href="#devstral-small-2-24b-instruct-2512-q4_k_m"><code>Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.11.0<br>2026-11-02</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/devstral-small-2-24b-instruct-2512-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#devstral-small-2-24b-instruct-2512-q8_0"><code>Devstral-Small-2-24B-Instruct-2512-Q8_0.gguf</code></a></td><td nowrap>✅ 1.11.0<br>2026-11-02</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/devstral-small-2-24b-instruct-2512-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>flint</b>, 1 model: CPU ✅ · CUDA - · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>flint (RecursiveSI)</b></td></tr>
<tr><td><a href="#flint-int4-q4_1"><code>flint-int4-q4_1.gguf</code></a></td><td nowrap>✅ 1.7.1<br>2026-10-30</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/flint-int4-q4_1.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Gemma 3</b>, 1 model: CPU - · CUDA - · Metal - · Train -</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Gemma 3 (gemma3)</b></td></tr>
<tr><td><a href="#arch-gemma3">Gemma 3 (gemma3)</a></td><td></td><td></td><td></td><td></td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Gemma 4</b>, 6 models: CPU 🟨 3 of 6 · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Gemma 4 12B</b>, text path only</td></tr>
<tr><td><a href="#gemma-4-12b-it-qat-q4_0"><code>gemma-4-12b-it-qat-q4_0.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/gemma-4-12b-it-qat-q4_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Gemma 4 26B-A4B</b>, text path only</td></tr>
<tr><td><a href="#gemma-4-26b-a4b-it-qat-q4_0"><code>gemma-4-26B_q4_0-it.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/gemma-4-26b-a4b-it-qat-q4_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Gemma 4 31B</b>, text path only</td></tr>
<tr><td><a href="#gemma-4-31b-it-q4_0"><code>gemma-4-31B-it-Q4_0.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/gemma-4-31b-it-q4_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Gemma 4 31B, attention block 48 removed</b>, text path only</td></tr>
<tr><td><a href="#gemma-4-31b-it-attn48-removed-q4_0"><code>gemma-4-31B-it-attn48-removed-q4_0.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/gemma-4-31b-it-attn48-removed-q4_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Gemma 4 E2B</b>, text path only</td></tr>
<tr><td><a href="#gemma-4-e2b-it-q4_k_m-q4_0-mix"><code>gemma-4-E2B-it-Q4_K_M-Q4_0-mix.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/gemma-4-e2b-it-q4_k_m-q4_0-mix.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Nemotron 3.5 Bolt E4B</b>, text path only</td></tr>
<tr><td><a href="#nemotron-3.5-bolt-e4b-q4_k_m"><code>Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.24.0<br>2026-12-10</td><td nowrap>✅ 1.24.0<br>2026-12-10</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/nemotron-3.5-bolt-e4b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>gpt-oss</b>, 2 models: CPU - · CUDA - · Metal - · Train -</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>gpt-oss-20b</b></td></tr>
<tr><td><a href="#gpt-oss-20b-mxfp4"><code>gpt-oss-20b-MXFP4.gguf</code></a></td><td></td><td></td><td></td><td><a href="compat-reports/metal-training/gpt-oss-20b-mxfp4.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td colspan="5"><b>gpt-oss-20b keep-30</b></td></tr>
<tr><td><a href="#gpt-oss-20b-keep30-mxfp4"><code>gpt-oss-20b-keep30-MXFP4.gguf</code></a></td><td></td><td></td><td></td><td><a href="compat-reports/metal-training/gpt-oss-20b-keep30-mxfp4.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Granite 4</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Granite 4.0 H Micro (IBM)</b></td></tr>
<tr><td><a href="#granite-4.0-h-micro-q4_k_m-unsloth"><code>granite-4.0-h-micro-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/granite-4.0-h-micro-q4_k_m-unsloth.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#granite-4.0-h-micro-q8_0"><code>granite-4.0-h-micro-Q8_0.gguf</code></a></td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/granite-4.0-h-micro-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Granite-4.2-30B</b>, 1 model: CPU 🟨 1 of 2 · CUDA 🟨 1 of 2 · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Granite-4.2-30B</b></td></tr>
<tr><td><a href="#granite-4.2-30b-q4_k_m"><code>granite-4.2-30b-Q4_K_M.gguf</code></a></td><td></td><td nowrap>✅ 1.12.0<br>2026-11-03</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/granite-4.2-30b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#granite-4.2-30b-q8_0"><code>granite-4.2-30b-Q8_0.gguf</code></a></td><td nowrap>✅ 1.12.0<br>2026-11-04</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/granite-4.2-30b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Granite-4.2-8B</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Granite-4.2-8B</b></td></tr>
<tr><td><a href="#granite-4.2-8b-q4_k_m"><code>granite-4.2-8b-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/granite-4.2-8b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#granite-4.2-8b-q8_0"><code>granite-4.2-8b-Q8_0.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/granite-4.2-8b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Hemmingway</b>, 2 models: CPU ✅ · CUDA - · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Hemmingway-1 (HemmingwayAI)</b></td></tr>
<tr><td><a href="#hemmingway-1-q4_k_m"><code>Hemmingway-1.Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.10.0<br>2026-11-01</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/hemmingway-1-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#hemmingway-1-q8_0"><code>Hemmingway-1.Q8_0.gguf</code></a></td><td nowrap>✅ 1.10.0<br>2026-11-01</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/hemmingway-1-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Hemmingway-1.5 (HemmingwayAI)</b></td></tr>
<tr><td><a href="#hemmingway-1.5-q4_k_m"><code>HemmingwayAI_Hemmingway-1.5-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.10.0<br>2026-11-01</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/hemmingway-1.5-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#hemmingway-1.5-q8_0"><code>HemmingwayAI_Hemmingway-1.5-Q8_0.gguf</code></a></td><td nowrap>✅ 1.10.0<br>2026-11-01</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/hemmingway-1.5-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Inkling 2</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Inkling 2 Mini (Thinking Machines Lab)</b>, text path only</td></tr>
<tr><td><a href="#inkling-2-mini-selective-q6_k-expiq3_xxs-mix"><code>Inkling-2-Mini-selective-q6_k-expiq3_xxs-mix.gguf</code></a></td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25<br><a href="compat-reports/metal-training/inkling-2-mini-selective-q6_k-expiq3_xxs-mix.json">Metal + CPU passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#inkling-2-mini-selective-q6_k-expnvfp4-mix"><code>Inkling-2-Mini-selective-q6_k-expnvfp4-mix.gguf</code></a></td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25<br><a href="compat-reports/metal-training/inkling-2-mini-selective-q6_k-expnvfp4-mix.json">Metal + CPU passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#inkling-2-mini-ud-q4_k_xl"><code>Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/inkling-2-mini-ud-q4_k_xl.json">Metal + CPU passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#inkling-2-mini-ud-q8_k_xl"><code>Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/inkling-2-mini-ud-q8_k_xl.json">Metal + CPU passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>K2-Horizon</b>, 2 models: CPU ✅ · CUDA 🟨 2 of 4 · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>K2-Horizon-0.9B (IFM)</b></td></tr>
<tr><td><a href="#k2-horizon-0.9b-q4_k_m"><code>K2-Horizon-1B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/k2-horizon-0.9b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#k2-horizon-0.9b-q8_0"><code>K2-Horizon-1B-Q8_0.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/k2-horizon-0.9b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>K2-Horizon-7B (IFM)</b></td></tr>
<tr><td><a href="#k2-horizon-7b-q4_k_m"><code>K2-Horizon-7B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/k2-horizon-7b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#k2-horizon-7b-q8_0"><code>K2-Horizon-7B-Q8_0.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/k2-horizon-7b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>LFM2.5</b>, 4 models: CPU ✅ · CUDA n/a · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>LFM2.5-1.2B-Instruct (LiquidAI)</b></td></tr>
<tr><td><a href="#lfm2.5-1.2b-instruct-q4_k_m"><code>LFM2.5-1.2B-Instruct-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/lfm2.5-1.2b-instruct-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#lfm2.5-1.2b-instruct-q8_0"><code>LFM2.5-1.2B-Instruct-Q8_0.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/lfm2.5-1.2b-instruct-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>LFM2.5-24B-A2B (LiquidAI)</b></td></tr>
<tr><td><a href="#lfm2.5-24b-a2b-q4_k_m"><code>LFM2.5-24B-A2B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.8.0<br>2026-10-30</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/lfm2.5-24b-a2b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>LFM2.5-350M (LiquidAI)</b></td></tr>
<tr><td><a href="#lfm2.5-350m-q4_k_m"><code>LFM2.5-350M-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/lfm2.5-350m-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#lfm2.5-350m-q8_0"><code>LFM2.5-350M-Q8_0.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/lfm2.5-350m-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>LFM2.5-8B-A1B (LiquidAI)</b></td></tr>
<tr><td><a href="#lfm2.5-8b-a1b-q4_k_m"><code>LFM2.5-8B-A1B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/lfm2.5-8b-a1b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Mellum2.1</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Mellum2.1-12B-A2.5B-Thinking (JetBrains)</b></td></tr>
<tr><td><a href="#mellum2.1-12b-a2.5b-thinking-q4_k_m"><code>Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/mellum2.1-12b-a2.5b-thinking-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#mellum2.1-12b-a2.5b-thinking-q5_k_s"><code>Mellum2.1-12B-A2.5B-Thinking-Q5_K_S.gguf</code></a></td><td nowrap>✅ 1.12.0<br>2026-11-04</td><td nowrap>✅ 1.12.0<br>2026-11-04</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/mellum2.1-12b-a2.5b-thinking-q5_k_s.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#mellum2.1-12b-a2.5b-thinking-selective-q8_0-expq5_k"><code>Mellum2.1-12B-A2.5B-Thinking-selective-q8_0-expq5_k.gguf</code></a></td><td nowrap>✅ 1.13.0<br>2026-11-06</td><td nowrap>✅ 1.13.0<br>2026-11-06</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/mellum2.1-12b-a2.5b-thinking-selective-q8_0-expq5_k.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>MiMo</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>MiMo-V2.6-Distill-Qwen-9B (XiaomiMiMo)</b></td></tr>
<tr><td><a href="#mimo-v2.6-distill-qwen-9b-q4_k_m"><code>MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/mimo-v2.6-distill-qwen-9b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>MiniCPM-V 4.7</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>MiniCPM-V-4.7-35B-A3B (openbmb)</b>, text path only</td></tr>
<tr><td><a href="#minicpm-v-4.7-35b-a3b-q8_0"><code>MiniCPM-V-4_7-35B-A3B-Q8_0.gguf</code></a></td><td nowrap>✅ 1.14.0<br>2026-11-06</td><td nowrap>✅ 1.14.0<br>2026-11-06</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/minicpm-v-4.7-35b-a3b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>MiniCPM5</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>MiniCPM5-2B (openbmb)</b></td></tr>
<tr><td><a href="#minicpm5-2b-q4_k_m"><code>MiniCPM5-2B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/minicpm5-2b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#minicpm5-2b-q8_0"><code>MiniCPM5-2B-Q8_0.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/minicpm5-2b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Ministral 3</b>, 1 model: CPU ✅ · CUDA - · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Ministral 3 3B Instruct 2512 (Mistral AI)</b></td></tr>
<tr><td><a href="#ministral-3-3b-instruct-2512-q4_k_m"><code>Ministral-3-3B-Instruct-2512-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.10.0<br>2026-11-01</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/ministral-3-3b-instruct-2512-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#ministral-3-3b-instruct-2512-q8_0"><code>Ministral-3-3B-Instruct-2512-Q8_0.gguf</code></a></td><td nowrap>✅ 1.10.0<br>2026-11-01</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/ministral-3-3b-instruct-2512-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Mistral</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Mistral-7B-Instruct-v0.3 (Mistral AI)</b></td></tr>
<tr><td><a href="#mistral-7b-instruct-v0.3-q4_k_m"><code>Mistral-7B-Instruct-v0.3-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/mistral-7b-instruct-v0.3-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#mistral-7b-instruct-v0.3-q8_0"><code>Mistral-7B-Instruct-v0.3-Q8_0.gguf</code></a></td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/mistral-7b-instruct-v0.3-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Muse-Glimmer-1.5-30B</b>, 1 model: CPU 🟨 1 of 3 · CUDA 🟨 1 of 3 · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Muse-Glimmer-1.5-30B</b>, text path only</td></tr>
<tr><td><a href="#muse-glimmer-1.5-30b-int4-q4_k"><code>Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf</code></a></td><td></td><td></td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/muse-glimmer-1.5-30b-int4-q4_k.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#muse-glimmer-1.5-30b-q8_0"><code>Muse-Glimmer-1.5-30B-Q8_0.gguf</code></a></td><td></td><td></td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/muse-glimmer-1.5-30b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#muse-glimmer-1.5-30b-ud-q5_k_xl"><code>Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf</code></a></td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25<br><a href="compat-reports/metal-training/muse-glimmer-1.5-30b-ud-q5_k_xl.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Muse-Glimmer-30B</b>, 2 models: CPU 🟨 1 of 4 · CUDA 🟨 3 of 4 · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Muse-Glimmer-30B</b>, text path only</td></tr>
<tr><td><a href="#muse-glimmer-30b-kquant"><code>Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/muse-glimmer-30b-kquant.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>Muse-Glimmer-30B surgical</b>, text path only</td></tr>
<tr><td><a href="#muse-glimmer-30b-surgical-4p75-q4_k"><code>Muse-Glimmer-30B-surgical-4p75-Q4_K.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/muse-glimmer-30b-surgical-4p75-q4_k.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#muse-glimmer-30b-surgical-6p34-q4_k-recovered"><code>Muse-Glimmer-30B-surgical-6p34-Q4_K-recovered.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/muse-glimmer-30b-surgical-6p34-q4_k-recovered.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td><a href="#muse-glimmer-30b-surgical-6p34-q8_0"><code>Muse-Glimmer-30B-surgical-6p34-Q8_0.gguf</code></a></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/muse-glimmer-30b-surgical-6p34-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>NemoChonk Nano</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>NemoChonk Nano 95B A7B Preview (Mistral AI)</b></td></tr>
<tr><td><a href="#nemochonk-nano-95b-a7b-preview-q8_0-mxfp4"><code>NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf</code></a></td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25<br><a href="compat-reports/metal-training/nemochonk-nano-95b-a7b-preview-q8_0-mxfp4.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>NVIDIA Nemotron 3.5 Bolt</b>, 1 model: CPU ✅ · CUDA n/a · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>NVIDIA Nemotron 3.5 Bolt-74B-A9B (NVIDIA)</b></td></tr>
<tr><td><a href="#nemotron-3.5-bolt-74b-a9b-24gb"><code>NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf</code></a></td><td nowrap>✅ 1.16.0<br>2026-11-11</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/nemotron-3.5-bolt-74b-a9b-24gb.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>NVIDIA Nemotron 3.5 Lightning</b>, 2 models: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Nemotron 3.5 Lightning-30B-A3B (NVIDIA)</b></td></tr>
<tr><td><a href="#nemotron-3.5-lightning-30b-a3b-q4_0"><code>NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf</code></a></td><td nowrap>✅ 1.12.0<br>2026-11-03</td><td nowrap>✅ 1.16.0<br>2026-11-11</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/nemotron-3.5-lightning-30b-a3b-q4_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
<tr><td colspan="5"><b>NVIDIA Nemotron 3 Nano 30B-A3B (NVIDIA)</b></td></tr>
<tr><td><a href="#nemotron-3-nano-30b-a3b-q4_k_m"><code>NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.13.0<br>2026-11-05</td><td nowrap>✅ 1.16.0<br>2026-11-11</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/nemotron-3-nano-30b-a3b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>NVIDIA Nemotron 3.5 Super</b>, 1 model: CPU ✅ · CUDA n/a · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>NVIDIA Nemotron 3.5 Super VL-120B-A12B (NVIDIA)</b></td></tr>
<tr><td><a href="#nemotron-3.5-super-vl-120b-a12b-q4_0"><code>NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf</code></a></td><td nowrap>✅ 1.16.0<br>2026-11-10</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>NVIDIA Nemotron Nano 9B v2</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>NVIDIA Nemotron Nano 9B v2</b></td></tr>
<tr><td><a href="#nvidia-nemotron-nano-9b-v2-q8_0"><code>NVIDIA-Nemotron-Nano-9B-v2-Q8_0.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-19</td><td nowrap>✅ 1.26.0<br>2026-12-19<br><a href="compat-reports/metal-training/nvidia-nemotron-nano-9b-v2-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-19</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>OLMo 2 / OLMo 3</b>, 2 models: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>OLMo 2 0425 1B Instruct</b></td></tr>
<tr><td><a href="#olmo-2-0425-1b-instruct-f16"><code>OLMo-2-0425-1B-Instruct-F16.gguf</code></a></td><td nowrap>✅ 1.21.0<br>2026-11-25</td><td nowrap>✅ 1.21.0<br>2026-11-25</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/olmo-2-0425-1b-instruct-f16.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td colspan="5"><b>OLMo 3 7B Think</b></td></tr>
<tr><td><a href="#olmo-3-7b-think-q8_0"><code>Olmo-3-7B-Think-Q8_0.gguf</code></a></td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/olmo-3-7b-think-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Ornith 1.5</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Ornith-1.5-35B-A3B (ornith-ai)</b>, text path only</td></tr>
<tr><td><a href="#ornith-1.5-35b-a3b-q8_0"><code>Ornith-1.5-35B-Q8_0.gguf</code></a></td><td nowrap>✅ 1.13.0<br>2026-11-05</td><td nowrap>✅ 1.13.0<br>2026-11-05</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Phi-3</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Phi-3.5-mini-instruct (Microsoft)</b></td></tr>
<tr><td><a href="#phi-3.5-mini-instruct-q4_k_m"><code>Phi-3.5-mini-instruct-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/phi-3.5-mini-instruct-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#phi-3.5-mini-instruct-q8_0"><code>Phi-3.5-mini-instruct-Q8_0.gguf</code></a></td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/phi-3.5-mini-instruct-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Qwen 3.6</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Qwen3.6-35B-A3B (Qwen)</b></td></tr>
<tr><td><a href="#qwen3.6-35b-a3b-q4_k_m"><code>Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.13.0<br>2026-11-05</td><td nowrap>✅ 1.13.0<br>2026-11-05</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Qwen2</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Qwen2.5-1.5B-Instruct (Qwen)</b></td></tr>
<tr><td><a href="#qwen2.5-1.5b-instruct-q8_0"><code>qwen2.5-1.5b-instruct-q8_0.gguf</code></a></td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen2.5-1.5b-instruct-q8_0-bartowski"><code>Qwen2.5-1.5B-Instruct-Q8_0.gguf</code></a></td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0-bartowski.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Qwen3</b>, 4 models: CPU 🟨 3 of 5 · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Qwen3-30B-A3B selective precision</b></td></tr>
<tr><td><a href="#qwen3-30b-a3b-expq4_0-attnq8_0"><code>Qwen3-30B-A3B-expq4_0-attnq8_0.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3-30b-a3b-expq4_0-attnq8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td colspan="5"><b>Qwen3-4B</b></td></tr>
<tr><td><a href="#qwen3-4b-q4_k_m-bartowski"><code>Qwen_Qwen3-4B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3-4b-q4_k_m-bartowski.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td colspan="5"><b>Qwen3-4B Runner ToolUse</b></td></tr>
<tr><td><a href="#qwen3-4b-runner-tooluse-merged-q8_0"><code>merged-Q8_0.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3-4b-runner-tooluse-merged-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen3-4b-runner-tooluse-lora"><code>Qwen3-4B-ToolUse-LoRA.gguf</code></a></td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3-4b-runner-tooluse-lora.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td colspan="5"><b>Qwen3-Coder-30B-A3B keep-120</b></td></tr>
<tr><td><a href="#qwen3-coder-30b-a3b-instruct-keep120-q4_k_m"><code>Qwen3-Coder-30B-A3B-Instruct-keep120-Q4_K_M.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3-coder-30b-a3b-instruct-keep120-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Qwen3.6</b>, 2 models: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Qwen3.8-35B-A3B-Distill (empero-ai's finetune of Qwen3.6-35B-A3B)</b></td></tr>
<tr><td><a href="#empero-qwen3.8-35b-a3b-distill-q6_k"><code>Qwen3.8-35B-A3B-Q6_K.gguf</code></a></td><td nowrap>✅ 1.21.0<br>2026-11-21</td><td nowrap>✅ 1.21.0<br>2026-11-21</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/empero-qwen3.8-35b-a3b-distill-q6_k.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td colspan="5"><b>Sage-A1.5 (InternScience's, built on Qwen3.6-35B-A3B and Agents-A1)</b></td></tr>
<tr><td><a href="#sage-a1.5-q6_k"><code>Sage-A1.5-Q6_K.gguf</code></a></td><td nowrap>✅ 1.14.0<br>2026-11-06</td><td nowrap>✅ 1.14.0<br>2026-11-06</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/sage-a1.5-q6_k.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Qwen3.6-27B</b>, 1 model: CPU 🟨 1 of 2 · CUDA 🟨 1 of 2 · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Qwen3.6-27B</b></td></tr>
<tr><td><a href="#qwen3.6-27b-q4_k_m"><code>Qwen3.6-27B-Q4_K_M.gguf</code></a></td><td></td><td nowrap>✅ 1.12.0<br>2026-11-04</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3.6-27b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen3.6-27b-q8_0"><code>Qwen3.6-27B-Q8_0.gguf</code></a></td><td nowrap>✅ 1.12.0<br>2026-11-04</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3.6-27b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Qwen3.8</b>, 2 models: CPU 🟨 1 of 6 · CUDA 🟨 4 of 6 · Metal 🟨 5 of 6 · Train 🟨 5 of 6</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Qwen3.8-27B</b></td></tr>
<tr><td><a href="#qwen3.8-27b-gsq-rco-iq3_s-recovered"><code>Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered.gguf</code></a></td><td></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3.8-27b-gsq-rco-iq3_s-recovered.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen3.8-27b-mtp-q8_0"><code>Qwen3.8-27B-MTP-Q8_0.gguf</code></a></td><td></td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap><a href="#qwen3.8-27b-gsq-rco-iq3_s-recovered">Trunk only</a><br>✅ 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen3.8-27b-ud-q4_k_m"><code>Qwen3.8-27B-UD-Q4_K_M.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3.8-27b-ud-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td colspan="5"><b>Qwen3.8-Flash-Next</b>, experimental</td></tr>
<tr><td><a href="#qwen3.8-flash-next-gsq-rco-iq3_s"><code>Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf</code></a> (2 parts)</td><td></td><td></td><td></td><td><a href="compat-reports/metal-training/qwen3.8-flash-next-gsq-rco-iq3_s.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head"><code>Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf</code></a> (4 parts)</td><td></td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen3.8-flash-next-mtp-q8_0"><code>Qwen3.8-Flash-Next-MTP-Q8_0.gguf</code></a></td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap><a href="#qwen3.8-flash-next-gsq-rco-iq3_s">Trunk only</a><br>✅ 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Qwen4</b>, 1 model: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Qwen4-35B-A3B</b></td></tr>
<tr><td><a href="#qwen4-35b-a3b-gsq-rco-q2_k_xl"><code>Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf</code></a> (2 parts)</td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen4-35b-a3b-gsq-rco-q2_k_xl.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen4-35b-a3b-iq2_s-iq3-mix-recovered"><code>Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-v7U-00001-of-00002.gguf</code></a> (2 parts)</td><td nowrap>✅ 1.25.1<br>2026-12-14</td><td nowrap>✅ 1.25.1<br>2026-12-14</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen4-35b-a3b-iq2_s-iq3-mix-recovered.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen4-35b-a3b-iq3-640k-recovered"><code>Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf</code></a> (2 parts)</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25<br><a href="compat-reports/metal-training/qwen4-35b-a3b-iq3-640k-recovered.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen4-35b-a3b-q2_k-bartowski"><code>Qwen4-35B-A3B-Q2_K.gguf</code></a></td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25</td><td nowrap>✅ 1.29.0<br>2026-12-25<br><a href="compat-reports/metal-training/qwen4-35b-a3b-q2_k-bartowski.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen4-35b-a3b-ud-iq2_s"><code>Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf</code></a> (2 parts)</td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen4-35b-a3b-ud-iq2_s.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#qwen4-35b-a3b-ud-q8_k_xl"><code>Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf</code></a> (2 parts)</td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/qwen4-35b-a3b-ud-q8_k_xl.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>SmolLM</b>, 2 models: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>SmolLM2-1.7B-Instruct (Hugging Face)</b></td></tr>
<tr><td><a href="#smollm2-1.7b-instruct-q4_k_m"><code>SmolLM2-1.7B-Instruct-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.17.0<br>2026-11-13</td><td nowrap>✅ 1.17.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/smollm2-1.7b-instruct-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#smollm2-1.7b-instruct-q8_0"><code>SmolLM2-1.7B-Instruct-Q8_0.gguf</code></a></td><td nowrap>✅ 1.17.0<br>2026-11-13</td><td nowrap>✅ 1.17.0<br>2026-11-13</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/smollm2-1.7b-instruct-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td colspan="5"><b>SmolLM2-135M-Instruct (Hugging Face)</b></td></tr>
<tr><td><a href="#smollm2-135m-instruct-q8_0"><code>SmolLM2-135M-Instruct-Q8_0.gguf</code></a></td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.25.0<br>2026-12-12</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/smollm2-135m-instruct-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Spark</b>, 2 models: CPU ✅ · CUDA ✅ · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Spark-X2.5-4B (XHToken)</b></td></tr>
<tr><td><a href="#spark-x2.5-4b-q4_k_m"><code>Spark-X2.5-4B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/spark-x2.5-4b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td colspan="5"><b>Spark-X2.6-4B (XHToken)</b></td></tr>
<tr><td><a href="#spark-x2.6-4b-q4_k_m"><code>Spark-X2.6-4B-Q4_K_M.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/spark-x2.6-4b-q4_k_m.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>StableLM</b>, 1 model: CPU ✅ · CUDA n/a · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>StableLM 2 1.6B Chat (Stability AI)</b></td></tr>
<tr><td><a href="#stablelm-2-1.6b-chat-q8_0"><code>stablelm-2-1_6b-chat.Q8_0.gguf</code></a></td><td nowrap>✅ 1.18.0<br>2026-11-13</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/stablelm-2-1.6b-chat-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Trinity Nano</b>, 1 model: CPU ✅ · CUDA n/a · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Trinity Nano</b></td></tr>
<tr><td><a href="#trinity-nano-preview-q8_0"><code>Trinity-Nano-Preview-Q8_0.gguf</code></a></td><td nowrap>✅ 1.21.0<br>2026-11-21</td><td><a href="../MANUAL.md#support-matrix">n/a</a></td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/trinity-nano-preview-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<details>
<summary><b>Xyntetik-Kvist-14B</b>, 1 model: CPU 🟨 2 of 4 · CUDA 🟨 3 of 4 · Metal ✅ · Train ✅</summary>
<table>
<thead><tr><th>File</th><th>CPU</th><th>CUDA</th><th>Metal</th><th>Train</th></tr></thead>
<tbody>
<tr><td colspan="5"><b>Xyntetik-Kvist-14B</b></td></tr>
<tr><td><a href="#xyntetik-kvist-14b-bf16"><code>Xyntetik-Kvist-14B-BF16.gguf</code></a></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td></td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/xyntetik-kvist-14b-bf16.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#xyntetik-kvist-14b-iq4_nl-mix"><code>Xyntetik-Kvist-14B-IQ4_NL-mix.gguf</code></a></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/xyntetik-kvist-14b-iq4_nl-mix.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#xyntetik-kvist-14b-q5_0-mix"><code>Xyntetik-Kvist-14B-Q5_0-mix.gguf</code></a></td><td></td><td nowrap>✅ 1.22.0<br>2026-11-26</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/xyntetik-kvist-14b-q5_0-mix.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
<tr><td><a href="#xyntetik-kvist-14b-q8_0"><code>Xyntetik-Kvist-14B-Q8_0.gguf</code></a></td><td></td><td nowrap>✅ 1.5.1<br>2026-10-24</td><td nowrap>✅ 1.26.0<br>2026-12-20</td><td nowrap>✅ 1.26.0<br>2026-12-20<br><a href="compat-reports/metal-training/xyntetik-kvist-14b-q8_0.json">Metal passed</a> 1.26.0<br>2026-12-20</td></tr>
</tbody>
</table>
</details>

<a id="models"></a><a id="tier1"></a><a id="tier2"></a><a id="tier3"></a>
## Models

### Apertus

#### Apertus v1.5 8B (Swiss AI), a third party's text-only extraction

<a id="apertus-v1.5-8b-text-q8_0"></a>
##### `apertus-v1.5-8b-text-q8_0.gguf`

Text path only, and not the publisher's files: andreasmartin's Q8_0 of andreasmartin's text-only extraction of swiss-ai's Apertus-v1.5-8B. The publisher's model also reads images and audio; this file and Runner do not. Against the publisher's BF16 checkpoint computed in float32 it reads 0.0036 ± 0.0003 mean KLD and 100% margin-qualified top-1 over 600 positions (two windows of 300: 0.0035 and 0.0037; plain top-1 97.8%, CPU), against a bar of 0.05 and 97%.

- **File:** `apertus-v1.5-8b-text-q8_0.gguf` (sha256 `dea904ad80cd725ec89962abae464477f5d8114d1f4377514f381f7dc2ed202d`, 8,567,121,856 bytes, from [andreasmartin/apertus-v1.5-8b-text-Q8_0-GGUF](https://huggingface.co/andreasmartin/apertus-v1.5-8b-text-Q8_0-GGUF) at revision `2028c3184c0f`).
- **Upstream checkpoint:** swiss-ai/Apertus-v1.5-8B at revision `1519de0ae7f3`.
- **Quantization:** Q8_0 (andreasmartin).
- **Licence:** `apache-2.0`, as the swiss-ai/Apertus-v1.5-8B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** andreasmartin's Q8_0 (revision 2028c318) of andreasmartin's text-only extraction (andreasmartin/apertus-v1.5-8b-text, gated, not read), against swiss-ai's BF16 checkpoint at 1519de0a computed in float32 on the CPU (swiss-ai/transformers at 3797303d, 5.14.0.dev0, the publisher's Apertus1p5ForConditionalGeneration driven with text only, float32 arithmetic cast at use per decoder block, gold-logits.py, two disjoint windows of 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files from the batched prefill route): pooled 0.0036 ± 0.0003 mean KLD (SE, 600 positions; windows 0.0035 and 0.0037) / 97.8% top-1 / 100% margin-qualified (413/413). Every trunk tensor equals the publisher's within Q8_0's own error (251,561,878 of 251,683,840 blocks byte-equal to a Q8_0 of the publisher's values; the rest in near-zero special-token embedding rows, at most 1.1e-5). Colby's Q4_K_M of the same extraction was measured and not admitted: 0.1658 ± 0.0086 / 77.2% / 89.8% (371/413). Tokenizer 0/721 corpus strings and 2/128,637 vocabulary entries (<think> and </think>, which the publisher's normalizer rewrites) against the publisher's tokenizer.json; template conformance 25/25 in text and tokens against the publisher's chat_template.jinja at 1519de0a (the apertus15 renderer). Record: docs/compat-reports/apertus-v1.5-8b-text-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** This file is 8.57 GB. All 32 layers fit on a CUDA MIG slice (1g.24gb, sm_120) at context 4096. On an M5 Mac 128 GB, Metal ran all 32 layers at context 512. On the first 144 tokens of `tests/fixtures/gold-corpus-2k.txt` (`--score 5 --score-tokens 144 -c 512 -b 64`), Metal and CPU chose the same top token at all 143 positions. The largest absolute difference in log probability was below 0.002839. This file alone exceeds 8 GB. In the R8.27 CPU training test, four steps at rank 8 wrote the same adapter twice on this file (Linux, 2026-11-14). Not the publisher's files: swiss-ai publishes no GGUF of v1.5. andreasmartin extracted the text model (keeping the publisher's first 131,272 vocabulary rows) and converted this Q8_0; its trunk equals the publisher's within Q8_0's error, tensor for tensor. Colby's Q4_K_M of the same extraction was measured and not admitted (0.166 ± 0.009 mean KLD, 89.8% margin-qualified top-1); its header carries no importance matrix. The extraction gave the publisher's 200 omni special tokens (ids 131072 to 131271) output rows the publisher's model does not have, untrained and near the mean row: with sampling at temperature 1, about one generated token in 3 million is one of these invisible control tokens (measured over teacher-forced corpus text, not the model's own generations); greedy decoding does not emit them, and nothing excludes them (a request's logit_bias is refused). The publisher's tokenizer rewrites eleven spelled patterns in input text into control tokens or removes them (<think>, <thought> and <|channel|>thought followed by a line break become <|inner_prefix|>; </think>, </thought> and <channel|> become <|inner_suffix|>; <answer> and </answer> are removed; <image> and <audio> become the media tokens; whitespace after <|inner_suffix|> is removed). Runner, like any engine reading this GGUF, tokenizes them as the characters they are; a user cannot inject a control token by typing it. With no system message the publisher's default persona (which claims images and audio) is not written. Thinking (enable_thinking, the Responses API's reasoning with it, the Messages API's thinking) is split from the answer since R2.15: measured on this file, the deliberation in reasoning_content and the answer in content, a stream sending the reasoning before the answer, and a stop string applying to the answer, not the deliberation. Tool calls, JSON schema and JSON mode generate the same tokens as before R2.15 (measured); tool results are framed as the publisher's template frames them (the apertus15 renderer). Serving an adapter (--lora) is supported. CUDA serves concurrent requests one at a time because its batched forward requires a gated FFN. A system message after the conversation has started is refused, as the publisher's template refuses it. Licence: apache-2.0. Four rank-8 LoRA steps with `--train-gpu` used Metal for all 193 recorded weight tensors. The adapter matched the CPU run byte for byte. Both adapters reloaded on Metal. [Training report](compat-reports/metal-training/apertus-v1.5-8b-text-q8_0.json).
- **Still missing:** Task quality and the publisher's own multimodal checkpoint layout (an output vocabulary smaller than the input one, R4.38.2).
- **Evidence:** [docs/compat-reports/1.17.0-2026-11-13-linux-x86_64-apertus-v1.5-8b-text.json](compat-reports/1.17.0-2026-11-13-linux-x86_64-apertus-v1.5-8b-text.json), [docs/compat-reports/apertus-v1.5-8b-text-2026-11-13/README.md](compat-reports/apertus-v1.5-8b-text-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.17.0 on 2026-11-13.
- **CPU:** ✅ v1.17.0 2026-11-13 on linux-x86_64-cuda at commit `a11f45ee2c67`, output sha256 `77abae056f9fdf72`, [pin](../tests/compatibility/tier-smoke/apertus-v1.5-8b-text-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.17.0 2026-11-13 on linux-x86_64-cuda at commit `a11f45ee2c67`, output sha256 `77abae056f9fdf72`, [pin](../tests/compatibility/tier-smoke/apertus-v1.5-8b-text-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `204136bec8d4`, output sha256 `77abae056f9fdf72`, [pin](../tests/compatibility/tier-smoke/apertus-v1.5-8b-text-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Apertus-8B-Instruct-2509 (Swiss AI)

<a id="apertus-8b-instruct-2509-q4_k_m"></a>
##### `swiss-ai_Apertus-8B-Instruct-2509-Q4_K_M.gguf`

Text path, bartowski's Q4_K_M of swiss-ai's Apertus-8B-Instruct-2509, a file that sits on the fidelity bar: against the publisher's BF16 checkpoint computed in float32 it reads 0.0492 ± 0.0024 mean KLD over 600 positions (bootstrap 95% interval 0.0447 to 0.0540) against a bar of 0.05, with 98.1% margin-qualified top-1 (plain top-1 88.7%, CPU); one of its two windows of 300 reads 0.0526, over the bar; a different conversion of the same model read 0.0507 at 2,000 positions in the golden pass. The Q8_0 is the fidelity file.

- **File:** `swiss-ai_Apertus-8B-Instruct-2509-Q4_K_M.gguf` (sha256 `5901007f15aec9aabeea401cbe65559671166fc851bbdf8c26f56c2b61e9cd1d`, 5,057,885,568 bytes, from [bartowski/swiss-ai_Apertus-8B-Instruct-2509-GGUF](https://huggingface.co/bartowski/swiss-ai_Apertus-8B-Instruct-2509-GGUF) at revision `d2ffbcc459d0`).
- **Upstream checkpoint:** swiss-ai/Apertus-8B-Instruct-2509 at revision `b946d40447b2`.
- **Quantization:** Q4_K_M (bartowski, importance matrix).
- **Licence:** `apache-2.0`, as the swiss-ai/Apertus-8B-Instruct-2509 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both of bartowski's files (revision d2ffbcc4, with bartowski's importance matrix) against swiss-ai's BF16 checkpoint at b946d404 computed in float32 on the CPU (transformers 5.16.1, ApertusForCausalLM, float32 arithmetic cast at use per decoder block, gold-logits.py, two disjoint windows of 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files from the batched prefill route): Q8_0 pooled 0.0054 ± 0.0003 mean KLD (SE, 600 positions; windows 0.0050 and 0.0057) / 97.0% top-1 / 100% margin-qualified (419/419); Q4_K_M pooled 0.0492 ± 0.0024 (bootstrap 95% interval 0.0447 to 0.0540; windows 0.0459 and 0.0526) / 88.7% / 98.1% (411/419). Tokenizer 0/721 corpus strings and 0/128,635 vocabulary entries against the publisher's tokenizer.json; template conformance 20/20 in text and tokens against the publisher's chat_template.jinja at b946d404 (the apertus renderer; the template inside the GGUF is the publisher's earlier one and Runner does not render it). Record: docs/compat-reports/apertus-8b-instruct-2509-2026-11-12/README.md.
- **Context tested:** 4096.
- **Known limitations:** This file is 5.06 GB. All 32 layers fit on a CUDA MIG slice (1g.24gb, sm_120) at context 4096. On an M5 Mac 128 GB, Metal ran all 32 layers at context 512. On the first 144 tokens of `tests/fixtures/gold-corpus-2k.txt` (`--score 5 --score-tokens 144 -c 512 -b 64`), Metal and CPU chose the same top token at all 143 positions. The largest absolute difference in log probability was below 0.004273. On the 8 GB Mac tested earlier, available memory was too low and Runner used the CPU. In the R8.27 CPU training test, four steps at rank 8 wrote the same adapter twice on this file (Linux, 2026-11-14), and the adapter serves with --lora. CUDA serves concurrent requests one at a time because its batched forward requires a gated FFN. A system message after the conversation has started is refused, as the publisher's template refuses it. Not the publisher's file: bartowski's conversion, pinned by sha256 and repository revision. Licence: apache-2.0. On a turn without tools this file sometimes ends its answer with a display_answers call written as JSON text (14 of 27 replies over 9 prompts on one CUDA host, mostly on arithmetic word problems; none on 160 ordinary questions on another); Runner returns it in the content and ends the turn there, where the publisher's generation config ends generation. With enable_thinking on, the model opened no deliberation on any prompt tried, on Runner (9 prompts) or on the publisher's own stack (3), so reasoning_content is empty. Four rank-8 LoRA steps with `--train-gpu` used Metal for all 193 recorded weight tensors. The adapter matched the CPU run byte for byte. Both adapters reloaded on Metal. [Training report](compat-reports/metal-training/apertus-8b-instruct-2509-q4_k_m.json).
- **Still missing:** Task quality and the tool protocol on the real checkpoint.
- **Evidence:** [docs/compat-reports/1.17.0-2026-11-12-linux-x86_64-apertus-8b-instruct-2509.json](compat-reports/1.17.0-2026-11-12-linux-x86_64-apertus-8b-instruct-2509.json), [docs/compat-reports/apertus-8b-instruct-2509-2026-11-12/README.md](compat-reports/apertus-8b-instruct-2509-2026-11-12/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.17.0 on 2026-11-12.
- **CPU:** ✅ v1.17.0 2026-11-12 on linux-x86_64-cuda at commit `d431c97848fd`, output sha256 `5fd562b8fbeeac08`, [pin](../tests/compatibility/tier-smoke/apertus-8b-instruct-2509-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.17.0 2026-11-12 on linux-x86_64-cuda at commit `d431c97848fd`, output sha256 `5fd562b8fbeeac08`, [pin](../tests/compatibility/tier-smoke/apertus-8b-instruct-2509-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `b1ee79845c2d`, output sha256 `5fd562b8fbeeac08`, [pin](../tests/compatibility/tier-smoke/apertus-8b-instruct-2509-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="apertus-8b-instruct-2509-q8_0"></a>
##### `swiss-ai_Apertus-8B-Instruct-2509-Q8_0.gguf`

Text path, bartowski's Q8_0 of swiss-ai's Apertus-8B-Instruct-2509, the fidelity file of the two: against the publisher's BF16 checkpoint computed in float32 it reads 0.0054 ± 0.0003 mean KLD and 100% margin-qualified top-1 over 600 positions (two windows of 300: 0.0050 and 0.0057; plain top-1 97.0%, CPU), against a bar of 0.05 and 97%.

- **File:** `swiss-ai_Apertus-8B-Instruct-2509-Q8_0.gguf` (sha256 `68a9d338961e9cc47362649e703fd67b4f4eb616a16d97b9c2c458aea4e3db7a`, 8,565,372,288 bytes, from [bartowski/swiss-ai_Apertus-8B-Instruct-2509-GGUF](https://huggingface.co/bartowski/swiss-ai_Apertus-8B-Instruct-2509-GGUF) at revision `d2ffbcc459d0`).
- **Upstream checkpoint:** swiss-ai/Apertus-8B-Instruct-2509 at revision `b946d40447b2`.
- **Quantization:** Q8_0 (bartowski, importance matrix).
- **Licence:** `apache-2.0`, as the swiss-ai/Apertus-8B-Instruct-2509 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both of bartowski's files (revision d2ffbcc4, with bartowski's importance matrix) against swiss-ai's BF16 checkpoint at b946d404 computed in float32 on the CPU (transformers 5.16.1, ApertusForCausalLM, float32 arithmetic cast at use per decoder block, gold-logits.py, two disjoint windows of 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files from the batched prefill route): Q8_0 pooled 0.0054 ± 0.0003 mean KLD (SE, 600 positions; windows 0.0050 and 0.0057) / 97.0% top-1 / 100% margin-qualified (419/419); Q4_K_M pooled 0.0492 ± 0.0024 (bootstrap 95% interval 0.0447 to 0.0540; windows 0.0459 and 0.0526) / 88.7% / 98.1% (411/419). Tokenizer 0/721 corpus strings and 0/128,635 vocabulary entries against the publisher's tokenizer.json; template conformance 20/20 in text and tokens against the publisher's chat_template.jinja at b946d404 (the apertus renderer; the template inside the GGUF is the publisher's earlier one and Runner does not render it). Record: docs/compat-reports/apertus-8b-instruct-2509-2026-11-12/README.md.
- **Context tested:** 4096.
- **Known limitations:** This file is 8.57 GB. All 32 layers fit on a CUDA MIG slice (1g.24gb, sm_120) at context 4096. On an M5 Mac 128 GB, Metal ran all 32 layers at context 512. On the first 144 tokens of `tests/fixtures/gold-corpus-2k.txt` (`--score 5 --score-tokens 144 -c 512 -b 64`), Metal and CPU chose the same top token at all 143 positions. The largest absolute difference in log probability was below 0.006125. This file alone exceeds 8 GB. In the R8.27 CPU training test, four steps at rank 8 wrote the same adapter twice on this file (Linux, 2026-11-14), and the adapter serves with --lora. CUDA serves concurrent requests one at a time because its batched forward requires a gated FFN. A system message after the conversation has started is refused, as the publisher's template refuses it. Not the publisher's file: bartowski's conversion, pinned by sha256 and repository revision. Licence: apache-2.0. On a turn without tools this file sometimes ends its answer with a display_answers call written as JSON text (14 of 27 replies over 9 prompts on one CUDA host, mostly on arithmetic word problems; none on 160 ordinary questions on another); Runner returns it in the content and ends the turn there, where the publisher's generation config ends generation. With enable_thinking on, the model opened no deliberation on any prompt tried, on Runner (9 prompts) or on the publisher's own stack (3), so reasoning_content is empty. Four rank-8 LoRA steps with `--train-gpu` used Metal for all 193 recorded weight tensors. The adapter matched the CPU run byte for byte. Both adapters reloaded on Metal. [Training report](compat-reports/metal-training/apertus-8b-instruct-2509-q8_0.json).
- **Still missing:** Task quality and the tool protocol on the real checkpoint.
- **Evidence:** [docs/compat-reports/1.17.0-2026-11-12-linux-x86_64-apertus-8b-instruct-2509.json](compat-reports/1.17.0-2026-11-12-linux-x86_64-apertus-8b-instruct-2509.json), [docs/compat-reports/apertus-8b-instruct-2509-2026-11-12/README.md](compat-reports/apertus-8b-instruct-2509-2026-11-12/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.17.0 on 2026-11-12.
- **CPU:** ✅ v1.17.0 2026-11-12 on linux-x86_64-cuda at commit `d431c97848fd`, output sha256 `a519428fcee0cb91`, [pin](../tests/compatibility/tier-smoke/apertus-8b-instruct-2509-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.17.0 2026-11-12 on linux-x86_64-cuda at commit `d431c97848fd`, output sha256 `a519428fcee0cb91`, [pin](../tests/compatibility/tier-smoke/apertus-8b-instruct-2509-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `b7d9f09e6875`, output sha256 `a519428fcee0cb91`, [pin](../tests/compatibility/tier-smoke/apertus-8b-instruct-2509-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Cloudflare Clef

#### Text path only: Cloudflare Clef (clef, on Qwen3.8-27B)

<a id="cloudflare-clef-iq3_m"></a>
##### `Cloudflare_clef-IQ3_M.gguf`

Text path only: a decision model served at /v1/systemone; requests with images or videos are refused. The model card's two examples reproduce on the CPU with this file, which shows the head binds and decides; it is not a fidelity measurement of the quantized file.

- **File:** `Cloudflare_clef-IQ3_M.gguf` (sha256 `4977cdedb8784ed414ae03e17ff0ee33f1be1d6bc89370114ebcbc6c5f818975`, 13,776,408,640 bytes, from [bartowski/Cloudflare_clef-GGUF](https://huggingface.co/bartowski/Cloudflare_clef-GGUF) at revision `9d3b28af7cfe`).
- **Upstream checkpoint:** Cloudflare/clef at revision `0b331204bb13`.
- **Quantization:** IQ3_M.
- **Licence:** `apache-2.0`, as the Cloudflare/clef model card states it.
- **Features claimed:** decisions. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** The publisher's joint_schema_model.py in float32 on a small Clef (the Qwen3.5-0.8B backbone with a joint head): 15/15 input ids and spans, max |dlogit| 1.5e-4 on CUDA. Not on this checkpoint.
- **Context tested:** not recorded.
- **Known limitations:** Text only: a request with images or videos is refused. The publisher comparison covers a smaller model. This file reproduced the invoice and checkout classifications from the model card. On the 15 records in `tests/fixtures/clef-records.jsonl`, Metal and CPU agreed on all 29 decisions (maximum absolute logit difference below 0.003642). With `-c 8192 -b 64`, the Metal backbone returned identical answers and logits through `--systemone` and `/v1/systemone`, including a repeat of the first request. The float32 head runs on CPU. A fixed LoRA adapter runs on Metal with the backbone. Four rank-8 LoRA steps with `--train-gpu` used Metal for all 497 recorded weight tensors. The adapter matched the CPU run byte for byte. Both adapters reloaded on Metal. On the first two records, the Metal-trained adapter changed the decision logits and CPU and Metal agreed on all five choices. [Training report](compat-reports/metal-training/cloudflare-clef-iq3_m.json).
- **Still missing:** A float32 gold run on a released checkpoint against its BF16 GGUF; the decision surface in the per-release smoke.
- **Evidence:** [docs/clef-admission-2026-10-16.md](clef-admission-2026-10-16.md).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `a38540f4ff7fd6c7`, [pin](../tests/compatibility/tier-smoke/cloudflare-clef-iq3_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `01ac12ad7e1b`, output sha256 `a38540f4ff7fd6c7`, [pin](../tests/compatibility/tier-smoke/cloudflare-clef-iq3_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Text path only: Cloudflare Clef Flash (clef, on Qwen3.5-9B)

<a id="cloudflare-clef-flash"></a>
##### `Clef-Flash-Q4_K_M.gguf`

Text path only; ggml-org's Q4_K_M changes 3 of 29 decisions against Cloudflare's float32 reference (26 of 29 agree, max |dprob| 0.199), each where the reference's top two are within 0.066 of each other; the Q8_0 agrees on 29 of 29 and is the file for decisions that must match. A decision model served at /v1/systemone, in ggml-org's conversion of Cloudflare/clef-flash at f0b7d3cd (converter ggml-org/convert, the revision its .src_sha names; ggml-org/Clef-Flash-GGUF at 6e2a164d), as Cloudflare publishes no GGUF; requests with images or videos are refused.

- **File:** `Clef-Flash-Q4_K_M.gguf` (sha256 `eef2968c238a80d49d340430f22410ea3db9934ad1c6fdb233a503cbf9a9b54e`, 6,732,781,824 bytes, from [ggml-org/Clef-Flash-GGUF](https://huggingface.co/ggml-org/Clef-Flash-GGUF) at revision `6e2a164d70aa`).
- **Upstream checkpoint:** Cloudflare/clef-flash at revision `f0b7d3cd6529`.
- **Quantization:** Q4_K_M (ggml-org).
- **Licence:** `apache-2.0`, as the Cloudflare/clef-flash model card states it.
- **Features claimed:** decisions. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both ggml-org files against Cloudflare's own joint_schema_model.py at f0b7d3cd in float32 on the lab CPU lane (15 records, 29 questions; input ids and spans equal on every record; Runner --systemone at 686a31da, the GPU off): Q8_0 29 of 29 decisions, max |dprob| 0.012, mean 0.0027; Q4_K_M 26 of 29, max 0.199, mean 0.025, its three flips where the reference's top two are 0.020 to 0.066 apart. Record: docs/compat-reports/clef-flash-reference-2026-10-30/README.md. llama.cpp dde879bc's decision server against the same reference (decisions and probabilities only, no id, span or logit check): it answers 12 of the 29 questions (its request validation refuses the rest), Q4_K_M 10 of 12, mean |dprob| 0.031 against Runner's 0.035 on the same 12.
- **Context tested:** 4096.
- **Known limitations:** ggml-org's Q4_K_M keeps attention, the SSM projections, the output matrix and the decision head at Q8_0 and puts the feed-forward and the token embedding at Q4_K; it is not bartowski's mix of the same name. Text only: a request with images or videos is refused. Metal matched 26 of the 29 decisions in the archived publisher float32 reference (CPU, SDPA). The three differences were the same as on CPU (choice-keys/route, instructions-types/empty and long-state/worst). On the 15 records in `tests/fixtures/clef-records.jsonl`, Metal and CPU agreed on all 29 decisions (maximum absolute logit difference below 0.016739). With `-c 8192 -b 64`, the Metal backbone returned identical answers and logits through `--systemone` and `/v1/systemone`, including a repeat of the first request. The float32 head runs on CPU. A fixed LoRA adapter runs on Metal with the backbone. Four rank-8 LoRA steps with `--train-gpu` used Metal for all 249 recorded weight tensors. The adapter matched the CPU run byte for byte. Both adapters reloaded on Metal. On the first two records, the Metal-trained adapter changed the decision logits and CPU and Metal agreed on all five choices. [Training report](compat-reports/metal-training/cloudflare-clef-flash.json).
- **Still missing:** Task quality beyond the recorded decision examples.
- **Evidence:** [docs/compat-reports/clef-flash-reference-2026-10-30/README.md](compat-reports/clef-flash-reference-2026-10-30/README.md), [docs/compat-reports/clef-flash-2026-10-30/README.md](compat-reports/clef-flash-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/1.7.1-2026-10-30-windows-x86_64-clef-flash-q4_k_m.json](compat-reports/1.7.1-2026-10-30-windows-x86_64-clef-flash-q4_k_m.json).
- **Validation run:** on windows-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `0b9c736613433a3c`, [pin](../tests/compatibility/tier-smoke/cloudflare-clef-flash.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `0b9c736613433a3c`, [pin](../tests/compatibility/tier-smoke/cloudflare-clef-flash.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `9d51d5c5491a`, output sha256 `0b9c736613433a3c`, [pin](../tests/compatibility/tier-smoke/cloudflare-clef-flash.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="cloudflare-clef-flash-q8_0"></a>
##### `Clef-Flash-Q8_0.gguf`

Text path only; the fidelity file of ggml-org's two: against Cloudflare's float32 reference it picks the reference's option on 29 of 29 questions (max |dprob| 0.012). A decision model served at /v1/systemone, in ggml-org's conversion of Cloudflare/clef-flash at f0b7d3cd (converter ggml-org/convert, the revision its .src_sha names; ggml-org/Clef-Flash-GGUF at 6e2a164d), as Cloudflare publishes no GGUF; requests with images or videos are refused.

- **File:** `Clef-Flash-Q8_0.gguf` (sha256 `25f801e2a27610b0ccc0cb1558d7eda3d7a304e34e2c4a04e3079357ff7d906e`, 9,657,260,288 bytes, from [ggml-org/Clef-Flash-GGUF](https://huggingface.co/ggml-org/Clef-Flash-GGUF) at revision `6e2a164d70aa`).
- **Upstream checkpoint:** Cloudflare/clef-flash at revision `f0b7d3cd6529`.
- **Quantization:** Q8_0 (ggml-org).
- **Licence:** `apache-2.0`, as the Cloudflare/clef-flash model card states it.
- **Features claimed:** decisions. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both ggml-org files against Cloudflare's own joint_schema_model.py at f0b7d3cd in float32 on the lab CPU lane (15 records, 29 questions; input ids and spans equal on every record; Runner --systemone at 686a31da, the GPU off): Q8_0 29 of 29 decisions, max |dprob| 0.012, mean 0.0027; Q4_K_M 26 of 29, max 0.199, mean 0.025, its three flips where the reference's top two are 0.020 to 0.066 apart. Record: docs/compat-reports/clef-flash-reference-2026-10-30/README.md. llama.cpp dde879bc's decision server against the same reference (decisions and probabilities only, no id, span or logit check): it answers 12 of the 29 questions (its request validation refuses the rest), Q8_0 12 of 12, mean |dprob| 0.0121 against Runner's 0.0023 on the same 12.
- **Context tested:** 4096.
- **Known limitations:** Text only: a request with images or videos is refused. Metal matched 29 of the 29 decisions in the archived publisher float32 reference (CPU, SDPA). On the 15 records in `tests/fixtures/clef-records.jsonl`, Metal and CPU agreed on all 29 decisions (maximum absolute logit difference below 0.011716). With `-c 8192 -b 64`, the Metal backbone returned identical answers and logits through `--systemone` and `/v1/systemone`, including a repeat of the first request. The float32 head runs on CPU. A fixed LoRA adapter runs on Metal with the backbone. Four rank-8 LoRA steps with `--train-gpu` used Metal for all 249 recorded weight tensors. The adapter matched the CPU run byte for byte. Both adapters reloaded on Metal. On the first two records, the Metal-trained adapter changed the decision logits and CPU and Metal agreed on all five choices. [Training report](compat-reports/metal-training/cloudflare-clef-flash-q8_0.json).
- **Still missing:** The CPU and CUDA comparison for this file in the compatibility report.
- **Evidence:** [docs/compat-reports/clef-flash-reference-2026-10-30/README.md](compat-reports/clef-flash-reference-2026-10-30/README.md), [docs/compat-reports/clef-flash-2026-10-30/README.md](compat-reports/clef-flash-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/1.7.1-2026-10-30-linux-x86_64-clef-flash-q8_0.json](compat-reports/1.7.1-2026-10-30-linux-x86_64-clef-flash-q8_0.json).
- **Validation run:** on windows-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.7.1 2026-10-30 on linux-x86_64-cuda at commit `686a31da93e8`, output sha256 `1b3a370279fc586b`, [pin](../tests/compatibility/tier-smoke/cloudflare-clef-flash-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `1b3a370279fc586b`, [pin](../tests/compatibility/tier-smoke/cloudflare-clef-flash-q8_0.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `253ec6a8a8a5`, output sha256 `1b3a370279fc586b`, [pin](../tests/compatibility/tier-smoke/cloudflare-clef-flash-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Text path only: Cloudflare Clef IQ3_S recovered (clef, on Qwen3.8-27B)

<a id="cloudflare-clef-iq3_s-recovered"></a>
##### `Clef-backbone-IQ3_S.gguf`

Text path only: the text-only backbone of the project's Clef IQ3_S files, in Runner's qwen35 view and without Clef's joint decision head (the full decision model, served at /v1/systemone, is cloudflare-clef-iq3_s-native's file); requests with images or videos are refused. The project's own IQ3_S quantization of the Clef backbone with two recovery adapters trained on it; the house bar against the BF16 twin (mean KLD at most 0.05 and margin-qualified top-1 at least 97% on 500 held-out positions) is NOT met: the base reads 0.0879 / 94.0%, the best adapter 0.0736 / 95.6%, stated on the card with the evidence. Since R4.36 it tokenizes with Cloudflare/clef's own split (the qwen2 regex); the readings' corpus has no combining marks, so their tokens are the same under either split.

- **File:** `Clef-backbone-IQ3_S.gguf` (sha256 `dafa8752f756f21c941ffee1df6ab93fec499eaeddfea7e5ba5ba601abf747cb`, 12,419,329,216 bytes, from [Joakimpalm-Zen/Cloudflare-clef-IQ3_S-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Cloudflare-clef-IQ3_S-recovered-GGUF) at revision `9e9ce879b6cb`).
- **Upstream checkpoint:** Cloudflare/clef at revision `0b331204bb13`.
- **Quantization:** IQ3_S.
- **Licence:** `apache-2.0`, as the Cloudflare/clef model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; a new repository has no downloads yet, and the card leads with the measured shortfall.

<a id="cloudflare-clef-iq3_s-recovery-qr-001b-lora"></a>
##### `clef-IQ3_S-recovery-QR-001b.lora.F16.gguf`

Text path only: the QR-001b recovery adapter for the project's Clef IQ3_S backbone, served with --lora on that file: an adapter, not a model; the first recovery round (house reading 0.0757 / 95.6%), below the house bar, as its card states. It was trained on the ids of Cloudflare/clef's own tokenizer (the qwen2 split), which the backbone serves since R4.36; before, the backbone read text with the qwen35 split, which differs from it around combining marks.

- **File:** `clef-IQ3_S-recovery-QR-001b.lora.F16.gguf` (sha256 `2816dff4dbe0db506cf9c1b21d89f164a851f8a0b12fb253da3762a7928e1ae9`, 233,523,936 bytes, from [Joakimpalm-Zen/Cloudflare-clef-IQ3_S-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Cloudflare-clef-IQ3_S-recovered-GGUF) at revision `9e9ce879b6cb`).
- **Upstream checkpoint:** Cloudflare/clef at revision `0b331204bb13`.
- **Quantization:** adapter (F16 LoRA tensors).
- **Licence:** `apache-2.0`, as the Cloudflare/clef model card states it.
- **Runs with:** [Cloudflare Clef IQ3_S recovered (clef, on Qwen3.8-27B)](#cloudflare-clef-iq3_s-recovered), loaded beside it with `--lora`; the smoke and its pin are of that composed run.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; a new repository has no downloads yet, and the card leads with the measured shortfall.

<a id="cloudflare-clef-iq3_s-recovery-qr-001e-lora"></a>
##### `clef-IQ3_S-recovery-QR-001e.lora.F16.gguf`

Text path only: the QR-001e recovery adapter for the project's Clef IQ3_S backbone, served with --lora on that file: an adapter, not a model; the best recovery round (house reading 0.0736 / 95.6%), below the house bar, as its card states. It was trained on the ids of Cloudflare/clef's own tokenizer (the qwen2 split), which the backbone serves since R4.36; before, the backbone read text with the qwen35 split, which differs from it around combining marks.

- **File:** `clef-IQ3_S-recovery-QR-001e.lora.F16.gguf` (sha256 `67e249a6d95c20e1128f4f1ceabde9b1c311988a1154766562c5c44e56380b64`, 233,523,840 bytes, from [Joakimpalm-Zen/Cloudflare-clef-IQ3_S-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Cloudflare-clef-IQ3_S-recovered-GGUF) at revision `9e9ce879b6cb`).
- **Upstream checkpoint:** Cloudflare/clef at revision `0b331204bb13`.
- **Quantization:** adapter (F16 LoRA tensors).
- **Licence:** `apache-2.0`, as the Cloudflare/clef model card states it.
- **Runs with:** [Cloudflare Clef IQ3_S recovered (clef, on Qwen3.8-27B)](#cloudflare-clef-iq3_s-recovered), loaded beside it with `--lora`; the smoke and its pin are of that composed run.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; a new repository has no downloads yet, and the card leads with the measured shortfall.

<a id="cloudflare-clef-iq3_s-native"></a>
##### `Clef-IQ3_S.clef.gguf`

Text path only: the full Clef decision model in one file, the project's IQ3_S backbone with Cloudflare's own BF16 joint decision head unchanged, served at /v1/systemone; requests with images or videos are refused. Measured against the BF16 parent with the same head on 2,000 typed decisions: 92.25% the parent's answer (92.95% with the QR-001e adapter), none of the parent's 704 confident decisions changed with the adapter; descriptive, there is no bar for decisions, and as text the backbone does NOT meet the house bar, as its card states.

- **File:** `Clef-IQ3_S.clef.gguf` (sha256 `1e142e60b7067673971bbcbcb7af316409f530a24857770d30dae492932f0efe`, 12,675,711,328 bytes, from [Joakimpalm-Zen/Cloudflare-clef-IQ3_S-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Cloudflare-clef-IQ3_S-recovered-GGUF) at revision `0a24dd670d52`).
- **Upstream checkpoint:** Cloudflare/clef at revision `0b331204bb13`.
- **Quantization:** IQ3_S backbone, BF16 decision head.
- **Licence:** `apache-2.0`, as the Cloudflare/clef model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull, and this repository is under the download bar. Published on the owner's direct request (2026-10-28) as the full decision model of the project's Clef IQ3_S files; its card leads with the measured shortfall against the house bar and reports decisions descriptively.
- **Numerical anchor:** Against the BF16 parent as a native Clef GGUF with the same head, 2,000 decisions of LocalLLaMA/typed-decisions at 7189f46b: 92.25% same answer, accuracy 73.45% (parent 72.30%), mean total variation 0.0501; the published Runner 1.6.1 asset reproduced 50 of 50 recorded answers with max |dlogit| 3.2e-4 (the card's evidence files).

### DeepSeek-V2-Lite

#### DeepSeek-V2-Lite-Chat (DeepSeek)

<a id="deepseek-v2-lite-chat-q6_k"></a>
##### `DeepSeek-V2-Lite-Chat.Q6_K.gguf`

A third party's Q6_K (mradermacher, static), the smallest DeepSeek-V2-Lite-Chat file measured to pass the bar: against the publisher's BF16 parent computed in float32 it reads 0.0293 mean KLD and 98.61% margin-qualified top-1 on the CPU (CUDA 0.0296 / 98.61%; plain top-1 93.0%), where the same repository's Q5_K_M reads 0.0704 / 96.76% and its Q4_K_M 0.188 / 90.28%, both below the bar. 14.07 GB: 15.2 GB on the device at a 9,216-token context, a 16 GB card's fit, not a 12 GB one's. Not the publisher's file: its bytes are pinned by sha256 and repository revision.

- **File:** `DeepSeek-V2-Lite-Chat.Q6_K.gguf` (sha256 `3f634b8f08f4ef1039389e51989c77cce7f4ba22472f1493076c4f979dd417b9`, 14,066,972,416 bytes, from [mradermacher/DeepSeek-V2-Lite-Chat-GGUF](https://huggingface.co/mradermacher/DeepSeek-V2-Lite-Chat-GGUF) at revision `9ee9f1f8f39f`).
- **Upstream checkpoint:** deepseek-ai/DeepSeek-V2-Lite-Chat at revision `85864749cd61`.
- **Quantization:** Q6_K (mradermacher, static): every matrix Q6_K except the expert down tensors and the dense block's down (rows 1,408 and 10,944 wide, not multiples of 256) at Q8_0; norms and routers F32.
- **Licence:** `deepseek`, as the deepseek-ai/DeepSeek-V2-Lite-Chat model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against DeepSeek's BF16 checkpoint deepseek-ai/DeepSeek-V2-Lite-Chat at 85864749 in float32 at use on the CPU (the publisher's modeling_deepseek.py through --trust-remote-code on transformers 5.16.1, gold-logits.py --upcast-at-use, 300 positions at stride 15 over gold-corpus-2k, positions 8 to 4,493, token-id keyed, BOS forced; the Runner sides from chunked score files on main 0676f26 in the absorbed form, the default): Q8_0 0.0094 mean KLD / 96.67% top-1 / 100% margin-qualified top-1 of 216 on the CPU and 0.0096 / 96.00% / 100% on CUDA; Q6_K 0.0293 / 93.00% / 98.61% and 0.0296 / 93.00% / 98.61%; Q5_K_M 0.0704 / 88.33% / 96.76% and 0.0705 / 88.00% / 96.30%, below the bar (0.05 / 97%); Q4_K_M 0.1884 / 81.33% / 90.28% and 0.1876 / 81.67% / 90.28%, below. llama.cpp 73a43d1 on the same files reads 0.0155 / 99.54% (Q8_0), 0.0466 / 96.76% (Q6_K), 0.0861 / 96.30% (Q5_K_M) and 0.2023 / 89.35% (Q4_K_M); Runner is the closer by per-position KLD on every file (Wilcoxon p 1.2e-16, 3.2e-18, 4.7e-7, 3.2e-5). CPU against CUDA: gpu-identity's pinned-routing arm reads 1.94e-5 of the logit range (limit 1e-3), and the window cannot tell the two backends apart (p 0.54). llama.cpp misses the margin half of the bar on this file, and the multi-head latent attention form is not why: on this unsplit-kv_b file llama.cpp runs the naive form, Runner in that same form reads 0.0294 / 98.61% (not distinguishable from its absorbed form, p 0.32), and against llama.cpp in the same form Runner is the closer (p 2.4e-18, McNemar 4/0), which leaves llama.cpp's CPU arithmetic (its 8-bit activation blocks, the one difference known, not isolated here). Record: docs/compat-reports/deepseek-v2-lite-chat-2026-11-04/README.md.
- **Context tested:** 9216.
- **Known limitations:** A third party's file, not the publisher's: the pin is the sha256 and the repository revision, and the file can leave the Hub without notice. One window over one corpus, no benchmark claim, no speed row. On CUDA the multi-sequence decode microbatch declines MoE models, so concurrent sequences decode one at a time, and the model runs without CUDA graphs. The publisher's chat template has no tool protocol. Past the window's 4,493 positions the context is read only as whole-corpus perplexity (8,719 tokens at -c 9216). Metal ran all 27 layers and the routed experts in both attention modes. With CPU expert choices fixed, the mean absolute logit difference was 2.38e-05 of the logit range in absorbed mode and 1.74e-05 in naive mode (`test-gpu-identity`, limit 0.001). With independent routing, Metal and CPU agreed on the top token at 142 of 143 positions in each mode on `tests/fixtures/gold-corpus-2k.txt` (`--score 5 --score-tokens 144 -c 512 -b 64`). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 2334 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The Windows CUDA host's cells; the KV cache's size and decode past the window (R4.4.5 step e); a live tool gate (the template has none); task quality.
- **Evidence:** [docs/compat-reports/deepseek-v2-lite-chat-2026-11-04/README.md](compat-reports/deepseek-v2-lite-chat-2026-11-04/README.md).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.16.0 on 2026-11-11.
- **CPU:** ✅ v1.24.0 2026-12-10 on linux-x86_64-cuda at commit `51ecab93d32d`, output sha256 `eae8d81a35486506`, [pin](../tests/compatibility/tier-smoke/deepseek-v2-lite-chat-q6_k.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.16.0 2026-11-11 on linux-x86_64-cuda at commit `d30ae1f825af`, output sha256 `70827d501fa8dc01`, [pin](../tests/compatibility/tier-smoke/deepseek-v2-lite-chat-q6_k.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `34151b8f77ca`, output sha256 `70827d501fa8dc01`, [pin](../tests/compatibility/tier-smoke/deepseek-v2-lite-chat-q6_k.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="deepseek-v2-lite-chat-q8_0"></a>
##### `DeepSeek-V2-Lite-Chat.Q8_0.gguf`

A third party's Q8_0 (mradermacher, static), the fidelity file of DeepSeek-V2-Lite-Chat: against the publisher's BF16 parent computed in float32 it reads 0.0094 mean KLD and 100% margin-qualified top-1 on the CPU (CUDA 0.0096 / 100%), where llama.cpp reads 0.0155 / 99.54% on the same file. 16.70 GB: 17.8 GB on the device at a 9,216-token context, so a 20 or 24 GB card, not a 16 GB one. Not the publisher's file: its bytes are pinned by sha256 and repository revision.

- **File:** `DeepSeek-V2-Lite-Chat.Q8_0.gguf` (sha256 `78a1a180db56416782f71cd7e019ea3d7227cf11a918de9ca1d50f038caba0ec`, 16,702,518,016 bytes, from [mradermacher/DeepSeek-V2-Lite-Chat-GGUF](https://huggingface.co/mradermacher/DeepSeek-V2-Lite-Chat-GGUF) at revision `9ee9f1f8f39f`).
- **Upstream checkpoint:** deepseek-ai/DeepSeek-V2-Lite-Chat at revision `85864749cd61`.
- **Quantization:** Q8_0 (mradermacher, static): every matrix Q8_0, norms and routers F32.
- **Licence:** `deepseek`, as the deepseek-ai/DeepSeek-V2-Lite-Chat model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against DeepSeek's BF16 checkpoint deepseek-ai/DeepSeek-V2-Lite-Chat at 85864749 in float32 at use on the CPU (the publisher's modeling_deepseek.py through --trust-remote-code on transformers 5.16.1, gold-logits.py --upcast-at-use, 300 positions at stride 15 over gold-corpus-2k, positions 8 to 4,493, token-id keyed, BOS forced; the Runner sides from chunked score files on main 0676f26 in the absorbed form, the default): Q8_0 0.0094 mean KLD / 96.67% top-1 / 100% margin-qualified top-1 of 216 on the CPU and 0.0096 / 96.00% / 100% on CUDA; Q6_K 0.0293 / 93.00% / 98.61% and 0.0296 / 93.00% / 98.61%; Q5_K_M 0.0704 / 88.33% / 96.76% and 0.0705 / 88.00% / 96.30%, below the bar (0.05 / 97%); Q4_K_M 0.1884 / 81.33% / 90.28% and 0.1876 / 81.67% / 90.28%, below. llama.cpp 73a43d1 on the same files reads 0.0155 / 99.54% (Q8_0), 0.0466 / 96.76% (Q6_K), 0.0861 / 96.30% (Q5_K_M) and 0.2023 / 89.35% (Q4_K_M); Runner is the closer by per-position KLD on every file (Wilcoxon p 1.2e-16, 3.2e-18, 4.7e-7, 3.2e-5). CPU against CUDA: gpu-identity's pinned-routing arm reads 1.85e-5 of the logit range (limit 1e-3), and the window cannot tell the two backends apart (p 0.51). Record: docs/compat-reports/deepseek-v2-lite-chat-2026-11-04/README.md. On Metal in absorbed mode, the top token spelling matched the saved float32 reference at 289/300 positions, including all 216 with a reference margin above 0.5. It matched the saved CPU spelling at 299/300 positions. The publisher tokenizer matched the corpus token IDs after BOS (`--score-tokens 4496 -c 4608 -b 128`). This comparison uses the saved top tokens only.
- **Context tested:** 9216.
- **Known limitations:** A third party's file, not the publisher's: the pin is the sha256 and the repository revision, and the file can leave the Hub without notice. One window over one corpus, no benchmark claim, no speed row. On CUDA the multi-sequence decode microbatch declines MoE models, so concurrent sequences decode one at a time, and the model runs without CUDA graphs. The publisher's chat template has no tool protocol. Past the window's 4,493 positions the context is read only as whole-corpus perplexity (8,719 tokens at -c 9216). Pin note (R6.23): the tier-smoke reply sits on a near tie. At prompt position 6, layer 7, the sixth routed expert is 39 or 49, with gates within 2e-6, and the two picks part at the eighth generated token (" and closest planet" or " planet in the Solar System"); both texts contain "Mercury". The pins hold for the default build, gcc with -march=native on the AVX-512 host they were made on: CPU eae8d81a, CUDA cedb5bd6. The release build (gcc, -march=x86-64-v3, as v1.14.0's published Linux binary) gives cedb5bd6 on both backends, so its CPU reply differs from the CPU pin, and a clang build gives cedb5bd6 on the CPU and eae8d81a on CUDA. On this row a pin mismatch whose reply still contains "Mercury" is a build difference. Metal ran all 27 layers and the routed experts in both attention modes. With CPU expert choices fixed, the mean absolute logit difference was 1.65e-05 of the logit range in absorbed mode and 1.73e-05 in naive mode (`test-gpu-identity`, limit 0.001). With independent routing, Metal and CPU agreed on the top token at 143 of 143 positions in each mode on `tests/fixtures/gold-corpus-2k.txt` (`--score 5 --score-tokens 144 -c 512 -b 64`). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 2334 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The Windows CUDA host's cells; the KV cache's size and decode past the window (R4.4.5 step e); a live tool gate (the template has none); task quality.
- **Evidence:** [docs/compat-reports/deepseek-v2-lite-chat-2026-11-04/README.md](compat-reports/deepseek-v2-lite-chat-2026-11-04/README.md).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.16.0 on 2026-11-11.
- **CPU:** ✅ v1.24.0 2026-12-10 on linux-x86_64-cuda at commit `68fe6894186f`, output sha256 `cedb5bd6c51ecd3b`, [pin](../tests/compatibility/tier-smoke/deepseek-v2-lite-chat-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.16.0 2026-11-11 on linux-x86_64-cuda at commit `d30ae1f825af`, output sha256 `eae8d81a35486506`, [pin](../tests/compatibility/tier-smoke/deepseek-v2-lite-chat-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `5225c86d8b5a`, output sha256 `eae8d81a35486506`, [pin](../tests/compatibility/tier-smoke/deepseek-v2-lite-chat-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Devstral

#### Devstral Small 2 24B Instruct 2512 (Mistral AI)

<a id="devstral-small-2-24b-instruct-2512-q4_k_m"></a>
##### `Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf`

Text and tools, a third party's Q4_K_M of the FP8 checkpoint: against the publisher's checkpoint dequantized to float32 it reads 0.0223 mean KLD and 99.53% margin-qualified top-1 (300 positions, CPU), inside the 0.05 / 97% bar; agent-torture 100 of 100 on the CPU.

- **File:** `Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf` (sha256 `d14ba9edee1bb4c4996a726deb81e49ae81800a3216f0774634238c380aee496`, 14,334,446,752 bytes, from [unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF](https://huggingface.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF) at revision `6e458b8add42`).
- **Upstream checkpoint:** mistralai/Devstral-Small-2-24B-Instruct-2512 at revision `55c5b41e98c2`.
- **Quantization:** Q4_K_M (unsloth).
- **Licence:** `apache-2.0`, as the mistralai/Devstral-Small-2-24B-Instruct-2512 model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against Mistral AI's FP8 checkpoint dequantized exactly to float32 on the CPU (transformers' Mistral3ForConditionalGeneration driven with text only, gold-logits.py with float32_stragglers: 239 tensors the checkpoint stores in BF16 cast to float32 after the load, exact; --offload-dir; 300 positions at stride 15 over gold-corpus-2k, token-id keyed at every position, the Runner sides from chunked CPU score files): Q4_K_M 0.0223 mean KLD / 92.33% top-1 / 99.53% margin-qualified, Q8_0 0.00126 / 99.33% / 100%. ggml-org's Q8_0 scores byte-identically to unsloth's (the same tensors; the files differ in 8,800 bytes of metadata). Record: docs/compat-reports/devstral-small-2-reference-2026-11-02/README.md. On Metal, top token spellings matched the saved float32 reference at 277/300 positions, including 211/212 with a reference margin above 0.5. Metal matched the saved CPU spelling at 300/300. The publisher tokenizer matched the corpus token IDs after BOS (`--score-tokens 4496 -c 4608 -b 128`).
- **Context tested:** 9216.
- **Known limitations:** Every GGUF of this model requantizes the publisher's FP8 checkpoint, and the publisher serves it with static FP8 activations: the float32 dequantization is the reference arithmetic, not the publisher's serving arithmetic. 14 GB (Q4_K_M) and 25 GB (Q8_0) of weights; the vision tower is not loaded. Metal ran all 40 layers. Against CPU on the first 144 tokens of `tests/fixtures/gold-corpus-2k.txt`, Metal agreed on the top token at 143/143 positions. The maximum absolute log probability difference was 0.0009956. Four rank-8 LoRA updates with `--train-gpu` on the first eight text tokens (`--corpus-tokens`) used Metal for all 281 recorded weights. The losses and adapter bytes matched CPU, and both adapters reloaded on Metal. The eight reserved IDs in the default smoke sample produced a nonfinite loss or gradient on both backends.
- **Still missing:** The CUDA cell; vision (the text path only); task quality.
- **Evidence:** [docs/compat-reports/devstral-small-2-reference-2026-11-02/README.md](compat-reports/devstral-small-2-reference-2026-11-02/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.11.0 on 2026-11-02.
- **CPU:** ✅ v1.11.0 2026-11-02 on linux-x86_64-cuda at commit `537eb8c4842e`, output sha256 `f09eceb7648b6dd3`, [pin](../tests/compatibility/tier-smoke/devstral-small-2-24b-instruct-2512-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `47762b103f01`, output sha256 `f09eceb7648b6dd3`, [pin](../tests/compatibility/tier-smoke/devstral-small-2-24b-instruct-2512-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="devstral-small-2-24b-instruct-2512-q8_0"></a>
##### `Devstral-Small-2-24B-Instruct-2512-Q8_0.gguf`

Text and tools, a third party's Q8_0 of the FP8 checkpoint, the fidelity file of the two: against the publisher's checkpoint dequantized to float32 it reads 0.00126 mean KLD and 100% margin-qualified top-1 (300 positions, CPU). ggml-org's Q8_0 scores byte-identically.

- **File:** `Devstral-Small-2-24B-Instruct-2512-Q8_0.gguf` (sha256 `0760502e9228234f6cfa843f8870b8fc91c46a13664cf766c639229cccc80866`, 25,055,317,152 bytes, from [unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF](https://huggingface.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF) at revision `6e458b8add42`).
- **Upstream checkpoint:** mistralai/Devstral-Small-2-24B-Instruct-2512 at revision `55c5b41e98c2`.
- **Quantization:** Q8_0 (unsloth).
- **Licence:** `apache-2.0`, as the mistralai/Devstral-Small-2-24B-Instruct-2512 model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against Mistral AI's FP8 checkpoint dequantized exactly to float32 on the CPU (transformers' Mistral3ForConditionalGeneration driven with text only, gold-logits.py with float32_stragglers: 239 tensors the checkpoint stores in BF16 cast to float32 after the load, exact; --offload-dir; 300 positions at stride 15 over gold-corpus-2k, token-id keyed at every position, the Runner sides from chunked CPU score files): Q4_K_M 0.0223 mean KLD / 92.33% top-1 / 99.53% margin-qualified, Q8_0 0.00126 / 99.33% / 100%. ggml-org's Q8_0 scores byte-identically to unsloth's (the same tensors; the files differ in 8,800 bytes of metadata). Record: docs/compat-reports/devstral-small-2-reference-2026-11-02/README.md. On Metal, top token spellings matched the saved float32 reference at 298/300 positions, including 212/212 with a reference margin above 0.5. Metal matched the saved CPU spelling at 300/300. The publisher tokenizer matched the corpus token IDs after BOS (`--score-tokens 4496 -c 4608 -b 128`).
- **Context tested:** 9216.
- **Known limitations:** Every GGUF of this model requantizes the publisher's FP8 checkpoint, and the publisher serves it with static FP8 activations: the float32 dequantization is the reference arithmetic, not the publisher's serving arithmetic. 14 GB (Q4_K_M) and 25 GB (Q8_0) of weights; the vision tower is not loaded. Metal ran all 40 layers. Against CPU on the first 144 tokens of `tests/fixtures/gold-corpus-2k.txt`, Metal agreed on the top token at 143/143 positions. The maximum absolute log probability difference was 0.002168. Four rank-8 LoRA updates with `--train-gpu` on the first eight text tokens (`--corpus-tokens`) used Metal for all 281 recorded weights. The losses and adapter bytes matched CPU, and both adapters reloaded on Metal. In a separate batched run (`RUNNER_SCORE_CHUNKED=1`), Metal and CPU agreed at 143/143 positions with mean top-20 KLD 2.01e-05.
- **Still missing:** The CUDA cell; vision (the text path only); task quality.
- **Evidence:** [docs/compat-reports/devstral-small-2-reference-2026-11-02/README.md](compat-reports/devstral-small-2-reference-2026-11-02/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.11.0 on 2026-11-02.
- **CPU:** ✅ v1.11.0 2026-11-02 on linux-x86_64-cuda at commit `537eb8c4842e`, output sha256 `f09eceb7648b6dd3`, [pin](../tests/compatibility/tier-smoke/devstral-small-2-24b-instruct-2512-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `e0300de5e253`, output sha256 `f09eceb7648b6dd3`, [pin](../tests/compatibility/tier-smoke/devstral-small-2-24b-instruct-2512-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### flint

#### flint (RecursiveSI)

<a id="flint-int4-q4_1"></a>
##### `flint-int4-q4_1.gguf`

Text path, RecursiveSI's own Q4_1 of flint (39.8B, mixture of experts): it loads, tokenizes as the publisher's tokenizer.json does, renders the publisher's own template token for token and answers through it on CPU and Metal, and on CPU agrees with another engine on this file (0.028 mean KLD, 99.0% margin-qualified top-1, 200 positions). No float32 reference is feasible (about 160 GB), so that is agreement, not fidelity.

- **File:** `flint-int4-q4_1.gguf` (sha256 `43c07baccdba42eb7528a9630ee15699b1942c297291dc1b39a061f508ee1a4b`, 25,992,966,976 bytes, from [RecursiveSI/flint-int4-gguf](https://huggingface.co/RecursiveSI/flint-int4-gguf) at revision `9c47151036bc`).
- **Upstream checkpoint:** RecursiveSI/flint at revision `2a247be0c0ae`.
- **Quantization:** Q4_1 (publisher).
- **Licence:** `apache-2.0`, as the RecursiveSI/flint model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (no publisher float32 reference is feasible):** anchor: agreement with another engine on the publisher's file, not fidelity: Runner against mainline llama.cpp 36a0e2f on this Q4_1, both on the CPU of the lab CPU lane, 0.028 mean KLD, 90.0% top-1, 99.0% margin-qualified, 0.924 top-8 overlap over 200 raw-completion positions. A float32 reference (about 160 GB) is not feasible on any machine this project runs; the architecture's arithmetic is checked against transformers' own flint in float32 on a converted random model. Tokenizer 0/721 against the publisher's tokenizer.json at 2a247be0, template conformance 23 of 23 in text and tokens against its chat_template.jinja. Record: docs/compat-reports/flint-2026-10-30/README.md.
- **Context tested:** 4096.
- **Known limitations:** CUDA builds run Flint on CPU. The model needs 26 GB for its weights. A required or named tool choice uses the generic JSON envelope. All 49 layers ran on Metal. All 47 expert layers ran on device. With CPU routing fixed, the mean absolute logit difference was 4.82e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 141/143 positions in single-row scoring (all differing picks within 0.5 nats of the CPU choice) and 524/543 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 0.0135). In a longer run, 1,264/1,279 picks were within 0.5 nats of the CPU choice (mean top-20 KLD 0.0205), including 753/766 beyond the 513-token window. The first 30 positions past the window fell below 97% (27 exact, 28 within 0.5 nats). With CPU expert choices fixed, all 30 matched exactly and all 1,279 were within 0.5 nats. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 5920 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The CUDA path; task quality and the native tool protocol on the real checkpoint.
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-linux-x86_64-flint-int4-q4_1.json](compat-reports/1.7.1-2026-10-30-linux-x86_64-flint-int4-q4_1.json), [docs/compat-reports/flint-2026-10-30/README.md](compat-reports/flint-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.7.1 on 2026-10-30.
- **CPU:** ✅ v1.7.1 2026-10-30 on linux-x86_64-cuda at commit `f5f61a2e8d25`, output sha256 `8ce1eee2a9e1f4fc`, [pin](../tests/compatibility/tier-smoke/flint-int4-q4_1.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `645cd7d3c5c9`, output sha256 `8ce1eee2a9e1f4fc`, [pin](../tests/compatibility/tier-smoke/flint-int4-q4_1.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Gemma 3

#### Gemma 3 (gemma3)

<a id="arch-gemma3"></a>
##### Gemma 3 (gemma3)

Admitted and maintained on report: existing regression tests keep running and shared-path changes are tested with representative coverage; no file of this architecture is re-validated on every release. No file of it is validated: the publisher's Gemma 3 checkpoints are licence-gated, so there is no publisher reference to measure a file against.


### Gemma 4

#### Text path only: Gemma 4 12B

<a id="gemma-4-12b-it-qat-q4_0"></a>
##### `gemma-4-12b-it-qat-q4_0.gguf`

Text path only: Google's quantization-aware Q4_0 release, its mmproj file not loaded; the gemma4 tool protocol passes report cases A and B on CUDA, and case C (prose then call) fails on the family's own call-first format.

- **File:** `gemma-4-12b-it-qat-q4_0.gguf` (sha256 `93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b`, 6,975,879,296 bytes, from [google/gemma-4-12B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf) at revision `29d097773436`).
- **Upstream checkpoint:** google/gemma-4-12B-it.
- **Quantization:** Q4_0 (Google QAT).
- **Licence:** `apache-2.0`, as the google/gemma-4-12B-it model card states it.
- **Features claimed:** text, tools (gemma4). A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Family: gemma-4-E2B bf16 against Google's float32 reference (1.5.0 golden pass). This file: 4/6 greedy against llama.cpp (2026-08-05), agreement with another engine.
- **Context tested:** not recorded.
- **Known limitations:** No vision: the mmproj file is not loaded. All 48 layers ran on Metal. In the device identity check, the mean absolute logit difference was 0.000165 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 142/143 positions in single-row scoring (all differing picks within 0.5 nats of the CPU choice) and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 0.000212). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 329 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** nothing the audit named
- **Evidence:** [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `109c0663eb8c13c0`, [pin](../tests/compatibility/tier-smoke/gemma-4-12b-it-qat-q4_0.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `109c0663eb8c13c0`, [pin](../tests/compatibility/tier-smoke/gemma-4-12b-it-qat-q4_0.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `69f33b79ac67`, output sha256 `109c0663eb8c13c0`, [pin](../tests/compatibility/tier-smoke/gemma-4-12b-it-qat-q4_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Text path only: Gemma 4 26B-A4B

<a id="gemma-4-26b-a4b-it-qat-q4_0"></a>
##### `gemma-4-26B_q4_0-it.gguf`

Text path only: Google's quantization-aware Q4_0 release of the MoE model, its mmproj file not loaded.

- **File:** `gemma-4-26B_q4_0-it.gguf` (sha256 `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d`, 14,439,363,584 bytes, from [google/gemma-4-26B-A4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) at revision `d1c082be9cf3`).
- **Upstream checkpoint:** google/gemma-4-26B-A4B-it.
- **Quantization:** Q4_0 (Google QAT).
- **Licence:** `apache-2.0`, as the google/gemma-4-26B-A4B-it model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** The publisher's float32 model (transformers, google/gemma-4-26B-A4B-it) on chat text, 2,000 positions (2026-11-10, measured again with the reference's embedding scale fixed: first published against a reference that scaled it by 53.0 where float32 gives 53.066): this file reads mean KL 0.2144, margin-qualified top-1 90.90% on CUDA (2026-11-20, on the default expert route since R3.83 over R8.30's rope table; 0.2140 before both, a paired ratio of 1.0018 with a 95% interval of 0.9979 to 1.0069, so no difference is shown); a fresh bf16 conversion of the checkpoint reads 0.0007 and 100.00% on the CPU (0.00003 with --kv f32), so the engine tracks the reference and the file's distance is its own (QAT retraining and Q4_0 together). Raw text: 1.4648 and 0.4279 (0.0055 with --kv f32).
- **Context tested:** not recorded.
- **Known limitations:** All 30 layers ran on Metal. All 30 expert layers ran on device. With CPU routing fixed, the mean absolute logit difference was 5.02e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 141/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 0.00354). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 3006 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The tool gate on the file.
- **Evidence:** [docs/gemma4-26b-reference-2026-11-10.md](gemma4-26b-reference-2026-11-10.md), [docs/model-evidence.md](model-evidence.md), [tests/compatibility/models.json](../tests/compatibility/models.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `c697fa9c64f4a370`, [pin](../tests/compatibility/tier-smoke/gemma-4-26b-a4b-it-qat-q4_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `7e56a5a6c268`, output sha256 `c697fa9c64f4a370`, [pin](../tests/compatibility/tier-smoke/gemma-4-26b-a4b-it-qat-q4_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Text path only: Gemma 4 31B

<a id="gemma-4-31b-it-q4_0"></a>
##### `gemma-4-31B-it-Q4_0.gguf`

Text path only: ggml-org's post-training Q4_0 of Gemma 4 31B, not Google's QAT file; the existing 31B evidence is bound to this file's sha256.

- **File:** `gemma-4-31B-it-Q4_0.gguf` (sha256 `031dc1c5fa9c5a0abbf3c39c5173fb2af65f5ac2dc2a090268561d3c72dcd834`, 17,992,313,088 bytes, from [ggml-org/gemma-4-31B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF) at revision `3d47a7e680fb`).
- **Upstream checkpoint:** google/gemma-4-31B-it.
- **Quantization:** Q4_0 (ggml-org, post-training).
- **Licence:** `apache-2.0`, as the google/gemma-4-31B-it model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Family: gemma-4-E2B bf16 against Google's float32 reference (1.5.0 golden pass). This file: 5/6 greedy against llama.cpp, 64/64 token-identical against llama.cpp on Metal (2026-09-01), agreement with another engine; a float32 run on the 31B (124 GB) is feasible on the lab CPU box and owed.
- **Context tested:** not recorded.
- **Known limitations:** All 60 layers ran on Metal. In the device identity check, the mean absolute logit difference was 0.000161 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 4.25e-05). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 411 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** A float32 run or the another-engine label; the tool gate.
- **Evidence:** [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md), [docs/model-evidence.md](model-evidence.md).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `6e01ea7bc489371c`, [pin](../tests/compatibility/tier-smoke/gemma-4-31b-it-q4_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `8cca8d944481`, output sha256 `6e01ea7bc489371c`, [pin](../tests/compatibility/tier-smoke/gemma-4-31b-it-q4_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Text path only: Gemma 4 31B, attention block 48 removed

<a id="gemma-4-31b-it-attn48-removed-q4_0"></a>
##### `gemma-4-31B-it-attn48-removed-q4_0.gguf`

Text path only: Google's QAT Q4_0 of Gemma 4 31B with one attention sublayer physically removed; it tracks its parent at clean KLD 0.0223 on 44,413 held-out positions and loads only in Runner (llama.cpp refuses it by name).

- **File:** `gemma-4-31B-it-attn48-removed-q4_0.gguf` (sha256 `d7eaef9a8c05d8ad5cc63e4b37767113498b6ec6a31863519f5399f12cdb3134`, 17,576,681,600 bytes, from [Joakimpalm-Zen/gemma-4-31B-it-attn48-removed-Q4_0-GGUF](https://huggingface.co/Joakimpalm-Zen/gemma-4-31B-it-attn48-removed-Q4_0-GGUF) at revision `c704744772b4`).
- **Upstream checkpoint:** google/gemma-4-31B-it.
- **Quantization:** Q4_0 (Google QAT), one attention sublayer removed.
- **Licence:** `apache-2.0`, as the google/gemma-4-31B-it model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; 454 downloads in 30 days, under the 1,000 bar.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against its parent, Google's QAT Q4_0: clean KLD 0.0223 on 44,413 held-out positions (2026-08-30, on the identical zeroed form). Family: gemma-4-E2B bf16 against Google's float32 reference.
- **Context tested:** not recorded.
- **Known limitations:** All 60 layers ran on Metal. In the device identity check, the mean absolute logit difference was 0.000121 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 2.74e-05). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 407 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** nothing the audit named
- **Evidence:** [docs/sublayer-removal.md](sublayer-removal.md), [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `fbb8f3caf0ab7e53`, [pin](../tests/compatibility/tier-smoke/gemma-4-31b-it-attn48-removed-q4_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `1189398ec1e6`, output sha256 `fbb8f3caf0ab7e53`, [pin](../tests/compatibility/tier-smoke/gemma-4-31b-it-attn48-removed-q4_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Text path only: Gemma 4 E2B

<a id="gemma-4-e2b-it-q4_k_m-q4_0-mix"></a>
##### `gemma-4-E2B-it-Q4_K_M-Q4_0-mix.gguf`

Text path only: the smoke-test file from the quickstart; it fails the fidelity bar against its own BF16 parent (77.75% of tokens agree, mean KLD 0.286) and is a way to try Runner on an 8 GB machine, not a faithful gemma-4-E2B.

- **File:** `gemma-4-E2B-it-Q4_K_M-Q4_0-mix.gguf` (sha256 `16ffaa2ea568e7a0c9b5c6ddbd39a376879f9ac007861334974de39f4cc52e3f`, 2,631,015,904 bytes, from [Joakimpalm-Zen/gemma-4-E2B-it-Q4_0-GGUF](https://huggingface.co/Joakimpalm-Zen/gemma-4-E2B-it-Q4_0-GGUF) at revision `37c8fa438245`).
- **Upstream checkpoint:** google/gemma-4-E2B-it.
- **Quantization:** Q4_K_M/Q4_0 mix.
- **Licence:** `apache-2.0`, as the google/gemma-4-E2B-it model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; 552 downloads in 30 days, under the 1,000 bar.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Family: gemma-4-E2B bf16 against Google's float32 reference, where Runner is the closer engine (1.5.0 golden pass); that pass's served row is a different file (q4_0 throughout), not this mix.
- **Context tested:** 17600.
- **Known limitations:** All 35 layers ran on Metal. In the device identity check, the mean absolute logit difference was 2.56e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 142/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 4.82e-06). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 277 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** nothing the audit named
- **Evidence:** [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md), [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts), [docs/compat-reports/r3.6.3.1-cuda-attn-tc-wide-2026-11-03/e2b.md](compat-reports/r3.6.3.1-cuda-attn-tc-wide-2026-11-03/e2b.md).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.26.0 on 2026-12-19.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `4132fa520bc517ed`, [pin](../tests/compatibility/tier-smoke/gemma-4-e2b-it-q4_k_m-q4_0-mix.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `4132fa520bc517ed`, [pin](../tests/compatibility/tier-smoke/gemma-4-e2b-it-q4_k_m-q4_0-mix.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `6bcc05e4fcf7`, output sha256 `4132fa520bc517ed`, [pin](../tests/compatibility/tier-smoke/gemma-4-e2b-it-q4_k_m-q4_0-mix.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Text path only: Nemotron 3.5 Bolt E4B

<a id="nemotron-3.5-bolt-e4b-q4_k_m"></a>
##### `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf`

Text path only: NVIDIA's post-train of Gemma-4-E4B-it in the publisher's own Q4_K_M, admitted on the owner's request to run on the Metal laptop; it loads, tokenizes as the publisher's tokenizer.json does and answers through its chat template, and no fidelity measurement against its BF16 parent has been made.

- **File:** `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` (sha256 `813360d24b7a366bd376f6ad479d4064d33c00568a9ca69eee514832f31f6514`, 6,180,446,624 bytes, from [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) at revision `f42033d1f1cb`).
- **Upstream checkpoint:** nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 at revision `45cdd367821c`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `openmdw-1.1`, as the nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison is feasible and owed):** Family: gemma-4-E2B bf16 against Google's float32 reference (1.5.0 golden pass). This file (the publisher's replacement of 2026-12-04): publisher tokenizer agreement (0 of 721 corpus strings differ, against the BF16 repository at 45cdd367) and the smoke's chat answer at temperature 0 on each recorded cell, byte-identical across them (one output sha256); the CPU-vs-CUDA check agreed on 9 of 9 prompts, re-made on this file on 2026-12-10 on the linux-x86_64-cuda class (eager routing). No fidelity or cross-engine number.
- **Context tested:** 4096.
- **Known limitations:** This row covers text only. Runner skips the vision projector (mmproj). An earlier run on an 8 GB device with other applications open paged some of the 6.18 GB of weights from disk. All 42 layers ran on Metal. In the device identity check, the mean absolute logit difference was 3.33e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 1.52e-05). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 344 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** Fidelity against the BF16 parent (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16); the repository's DFlash drafter file (Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf), which Runner has no path for.
- **Evidence:** [docs/compat-reports/1.7.0-2026-10-28-macos-arm64-nemotron-3.5-bolt-e4b-q4_k_m.json](compat-reports/1.7.0-2026-10-28-macos-arm64-nemotron-3.5-bolt-e4b-q4_k_m.json), [docs/compat-reports/1.7.0-2026-10-29-windows-x86_64-nemotron-3.5-bolt-e4b-q4_k_m.json](compat-reports/1.7.0-2026-10-29-windows-x86_64-nemotron-3.5-bolt-e4b-q4_k_m.json), [docs/compat-reports/train-smoke-1.7.0-2026-10-29-windows-x86_64-nemotron-3.5-bolt-e4b.md](compat-reports/train-smoke-1.7.0-2026-10-29-windows-x86_64-nemotron-3.5-bolt-e4b.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.26.0 on 2026-12-19.
- **CPU:** ✅ v1.24.0 2026-12-10 on windows-x86_64-cuda at commit `3dfd32223a2a`, output sha256 `0ae60d3e43338350`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-bolt-e4b-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.24.0 2026-12-10 on windows-x86_64-cuda at commit `3dfd32223a2a`, output sha256 `0ae60d3e43338350`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-bolt-e4b-q4_k_m.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `8a1c3c6169fa`, output sha256 `0ae60d3e43338350`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-bolt-e4b-q4_k_m.macos-arm64-metal.metal.txt)
- **8 GB laptop fit (Metal, 2026-10-29, runner 1.7.0 at commit `0800f47350d5`):** one resident server at `-c 4096 -b 32 --kv q8 --mlock` on an 8 GB Apple Silicon laptop wires 3.19 GB of weights while the 2.99 GB row-gathered table stays pageable; a 262-token prompt answers in 4.0-5.1 s to the first token and decodes 128 tokens at 8.5-9.0 tok/s; the first response after 8 minutes idle took 4.7 s with `--mlock` and 24.9 s without it (the weights were evicted while idle); the laptop swaps other applications to hold the weights, and the sliding-window KV ring (`RUNNER_KV_RING=1`) saved 77 MB of cache without changing these figures; it then cost the prefix cache, which since R5.5 resumes from what the ring holds (`--kv-ring`).
- **8 GB laptop prefill (Metal, 2026-11-03, the R3.6.3.2 wide tile):** a 16K-token prefill of this file does not fit the 8 GB laptop without swap (five attempts, each stopped as other memory began to page out, the sliding-window KV ring on or off). An 8K prefill (7,902 tokens) takes 117 to 123 s of GPU time, 56.5 tok/s, against 274 s before the tile took the 512-wide global layers; a 4K prefill (3,902 tokens) reads 50.3 tok/s against 35.1.
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### gpt-oss

#### gpt-oss-20b

<a id="gpt-oss-20b-mxfp4"></a>
##### `gpt-oss-20b-MXFP4.gguf`

not admitted: 0.0949 mean KLD in the chat frame (fails the 0.05 bar); 0.0709 on raw text (undecided). Measured publisher-file conversion, with both reads against the publisher's float32 reference; no gate cells.

- **File:** `gpt-oss-20b-MXFP4.gguf` (sha256 `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`, 12,109,566,624 bytes, from [ggml-org/gpt-oss-20b-GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) at revision `41e8a94d15d6`).
- **Licence:** `apache-2.0`, as the openai/gpt-oss-20b model card states it.
- **Numerical anchor:** Against openai/gpt-oss-20b at 6cee5e81, float32 arithmetic, transformers 5.16.1, CPU: chat frame (534 positions), mean KLD 0.0949, 95% interval [0.0704, 0.1229], margin-qualified top-1 95.12% [92.99%, 97.03%], fails the 0.05 KLD bar; raw text (544 positions), 0.0709 [0.0471, 0.1001], 98.02% [96.81%, 99.05%], undecided under the interval rule. The earlier raw-text failure wording used the point-estimate bar. Both reads share main 92ef2e92's release-recipe build (binary sha256 prefix 50cca98c4747fd20), RUNNER_SCORE_CHUNKED=1, --gpu off, -c 4096. Paired on 534 shared positions, framed minus raw KLD +0.0233 [-0.0066, +0.0536], ratio 1.33 [0.93, 1.99]: no improvement in the point estimate, difference unresolved. Dense Qwen3-0.6B control in its own chat template, 540 shared positions: ratio 0.9717 [0.8418, 1.1256], both pass. llama.cpp read the same file at 0.0672 on raw text in the earlier record. [Both reads and scope](compat-reports/gpt-oss-20b-2026-11-19/README.md); [raw-text per-position record](compat-reports/gpt-oss-20b-2026-11-13/README.md).

#### gpt-oss-20b keep-30

<a id="gpt-oss-20b-keep30-mxfp4"></a>
##### `gpt-oss-20b-keep30-MXFP4.gguf`

A 32-to-30-expert derivative of gpt-oss-20b that does not pass the current fidelity bar; its card leads with the measured status and it stays published as a disclosed near-miss.

- **File:** `gpt-oss-20b-keep30-MXFP4.gguf` (sha256 `e6b884b3de28a78858097bbee25c9c503975992a2bbc8943e0ef2c4bbbc14312`, 11,472,833,184 bytes, from [Joakimpalm-Zen/gpt-oss-20b-keep30-MXFP4-GGUF](https://huggingface.co/Joakimpalm-Zen/gpt-oss-20b-keep30-MXFP4-GGUF) at revision `d6bfb80ce279`).
- **Licence:** `apache-2.0`, as the openai/gpt-oss-20b model card states it.
- **Published, with a limit:** Policy decision 2026-10-22: a published file may be Tier 2 when its card already leads with its measured shortfall.

### Granite 4

#### Granite 4.0 H Micro (IBM)

<a id="granite-4.0-h-micro-q4_k_m-unsloth"></a>
##### `granite-4.0-h-micro-Q4_K_M.gguf`

unsloth's Q4_K_M of IBM's Granite 4.0 H Micro, made with unsloth's importance matrix, a file that sits on the fidelity bar: against the publisher's BF16 checkpoint computed in float32 it reads 0.0490 ± 0.0048 mean KLD over 544 positions (bootstrap 95% interval 0.0407 to 0.0596, crossing the bar) against a bar of 0.05, with 98.28% margin-qualified top-1 (plain top-1 91.9%, CPU); one of its two windows of 272 reads 0.0553, over the bar. The Q8_0 is the fidelity file.

- **File:** `granite-4.0-h-micro-Q4_K_M.gguf` (sha256 `1f21ba20ca249f6de1b7fcc436d95bba80a11d40060532bf6eb0c6a9e54e5d28`, 1,942,564,800 bytes, from [unsloth/granite-4.0-h-micro-GGUF](https://huggingface.co/unsloth/granite-4.0-h-micro-GGUF) at revision `0577b1ba05f7`).
- **Upstream checkpoint:** ibm-granite/granite-4.0-h-micro at revision `d5f01a3ea75f`.
- **Quantization:** Q4_K_M (unsloth, importance matrix).
- **Licence:** `apache-2.0`, as the ibm-granite/granite-4.0-h-micro model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** IBM's Q8_0 (revision dc1dd258) and unsloth's Q4_K_M (revision 0577b1ba, unsloth's importance matrix) against IBM's BF16 checkpoint at d5f01a3e computed in float32 on the CPU (transformers 5.16.1, the native GraniteMoeHybridForCausalLM (no remote code), float32 arithmetic cast at use per decoder block, gold-logits.py, two windows of 272 positions at stride 15 over gold-corpus-2k from 8 and from 15, token-id keyed, Runner CPU score files of 4,096 tokens at -c 4096 from the batched prefill route): Q8_0 pooled 0.0025 ± 0.0002 mean KLD (SE, 544 positions; bootstrap 95% 0.0021 to 0.0029; windows 0.0024 and 0.0026) / 99.1% top-1 / 100% margin-qualified (408/408); unsloth Q4_K_M pooled 0.0490 ± 0.0048 (bootstrap 95% 0.0407 to 0.0596; windows 0.0426 and 0.0553) / 91.9% / 98.28% (401/408). IBM's Q4_K_M from the same IBM revision fails both bars: 0.0854 ± 0.0048 (bootstrap 0.0763 to 0.0953) / 94.85% margin-qualified. Tokenizer: 0 of 721 corpus strings and 0 of 99,474 vocabulary entries differ from IBM's tokenizer.json at d5f01a3e; template family granite40h (the template is byte-equal to granite-4.0-h-small's), conformance 21/21 in text and tokens, the publisher's default system turn included. Record: docs/compat-reports/granite-4.0-h-micro-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** IBM's own Q4_K_M, the file most people fetch, reads 0.0854 mean KLD and 94.85% margin-qualified top-1 against the publisher's float32 checkpoint and is not on the list (llama.cpp 73a43d1 reads the same file at 0.0888 and 94.97% on the first window, Runner 0.0805 and 95.48%: the loss is the file's). CPU and CUDA for this file (1.94 GB: on a CUDA MIG slice, 1g.24gb, sm_120, all 40 layers on the device). CPU and Metal support LoRA on the recurrent, attention and dense feed-forward projections. Fidelity is measured inside 4,096 tokens only. On load the file resolves to architecture granitehybrid (36 Mamba-2 and 4 attention layers), template granite4, the native qwen_json tool protocol, and the generic sampling preset. Licence: apache-2.0. All 40 layers ran on Metal. In the device identity check, the mean absolute logit difference was 4.14e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 2.38e-05). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 209 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The Windows CUDA host's cells, task quality, and a reference read above 4,096 tokens.
- **Evidence:** [docs/compat-reports/1.18.0-2026-11-13-linux-x86_64-granite-4.0-h-micro.json](compat-reports/1.18.0-2026-11-13-linux-x86_64-granite-4.0-h-micro.json), [docs/compat-reports/granite-4.0-h-micro-2026-11-13/README.md](compat-reports/granite-4.0-h-micro-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.18.0 on 2026-11-13.
- **CPU:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `c408c9575039`, output sha256 `3ad3cc773764eba1`, [pin](../tests/compatibility/tier-smoke/granite-4.0-h-micro-q4_k_m-unsloth.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `c408c9575039`, output sha256 `3ad3cc773764eba1`, [pin](../tests/compatibility/tier-smoke/granite-4.0-h-micro-q4_k_m-unsloth.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `ebfd2062ec61`, output sha256 `3ad3cc773764eba1`, [pin](../tests/compatibility/tier-smoke/granite-4.0-h-micro-q4_k_m-unsloth.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="granite-4.0-h-micro-q8_0"></a>
##### `granite-4.0-h-micro-Q8_0.gguf`

IBM's own Q8_0 of Granite 4.0 H Micro: against the publisher's BF16 checkpoint computed in float32 it reads 0.0025 ± 0.0002 mean KLD and 100% margin-qualified top-1 over 544 positions (two windows of 272: 0.0024 and 0.0026; plain top-1 99.1%, CPU), against a bar of 0.05 and 97%. IBM's Q4_K_M from the same repository is not admitted (0.0854 mean KLD); unsloth's Q4_K_M is the 4-bit row.

- **File:** `granite-4.0-h-micro-Q8_0.gguf` (sha256 `a009111abf2865b7aad1e66326a6c772cddc29bccd22898f470292068b27bb59`, 3,397,676,704 bytes, from [ibm-granite/granite-4.0-h-micro-GGUF](https://huggingface.co/ibm-granite/granite-4.0-h-micro-GGUF) at revision `dc1dd2585fac`).
- **Upstream checkpoint:** ibm-granite/granite-4.0-h-micro at revision `d5f01a3ea75f`.
- **Quantization:** Q8_0 (IBM).
- **Licence:** `apache-2.0`, as the ibm-granite/granite-4.0-h-micro model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** IBM's Q8_0 (revision dc1dd258) and unsloth's Q4_K_M (revision 0577b1ba, unsloth's importance matrix) against IBM's BF16 checkpoint at d5f01a3e computed in float32 on the CPU (transformers 5.16.1, the native GraniteMoeHybridForCausalLM (no remote code), float32 arithmetic cast at use per decoder block, gold-logits.py, two windows of 272 positions at stride 15 over gold-corpus-2k from 8 and from 15, token-id keyed, Runner CPU score files of 4,096 tokens at -c 4096 from the batched prefill route): Q8_0 pooled 0.0025 ± 0.0002 mean KLD (SE, 544 positions; bootstrap 95% 0.0021 to 0.0029; windows 0.0024 and 0.0026) / 99.1% top-1 / 100% margin-qualified (408/408); unsloth Q4_K_M pooled 0.0490 ± 0.0048 (bootstrap 95% 0.0407 to 0.0596; windows 0.0426 and 0.0553) / 91.9% / 98.28% (401/408). IBM's Q4_K_M from the same IBM revision fails both bars: 0.0854 ± 0.0048 (bootstrap 0.0763 to 0.0953) / 94.85% margin-qualified. Tokenizer: 0 of 721 corpus strings and 0 of 99,474 vocabulary entries differ from IBM's tokenizer.json at d5f01a3e; template family granite40h (the template is byte-equal to granite-4.0-h-small's), conformance 21/21 in text and tokens, the publisher's default system turn included. Record: docs/compat-reports/granite-4.0-h-micro-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** IBM's own Q4_K_M, the file most people fetch, reads 0.0854 mean KLD and 94.85% margin-qualified top-1 against the publisher's float32 checkpoint and is not on the list (llama.cpp 73a43d1 reads the same file at 0.0888 and 94.97% on the first window, Runner 0.0805 and 95.48%: the loss is the file's). CPU and CUDA for this file (3.40 GB: on a CUDA MIG slice, 1g.24gb, sm_120, all 40 layers on the device). CPU and Metal support LoRA on the recurrent, attention and dense feed-forward projections. Fidelity is measured inside 4,096 tokens only. On load the file resolves to architecture granitehybrid (36 Mamba-2 and 4 attention layers), template granite4, the native qwen_json tool protocol, and the generic sampling preset. Licence: apache-2.0. All 40 layers ran on Metal. In the device identity check, the mean absolute logit difference was 2.95e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 1.32e-05). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 209 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The Windows CUDA host's cells, task quality, and a reference read above 4,096 tokens.
- **Evidence:** [docs/compat-reports/1.18.0-2026-11-13-linux-x86_64-granite-4.0-h-micro.json](compat-reports/1.18.0-2026-11-13-linux-x86_64-granite-4.0-h-micro.json), [docs/compat-reports/granite-4.0-h-micro-2026-11-13/README.md](compat-reports/granite-4.0-h-micro-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.18.0 on 2026-11-13.
- **CPU:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `c408c9575039`, output sha256 `e2b4044cbabdc256`, [pin](../tests/compatibility/tier-smoke/granite-4.0-h-micro-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `c408c9575039`, output sha256 `e2b4044cbabdc256`, [pin](../tests/compatibility/tier-smoke/granite-4.0-h-micro-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `281876bd069a`, output sha256 `e2b4044cbabdc256`, [pin](../tests/compatibility/tier-smoke/granite-4.0-h-micro-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Granite-4.2-30B

#### Granite-4.2-30B

<a id="granite-4.2-30b-q4_k_m"></a>
##### `granite-4.2-30b-Q4_K_M.gguf`

IBM's Q4_K_M runs below the fidelity bar: against the publisher's BF16 parent in float32, mean KLD 0.139 and margin-qualified top-1 93.9% (Runner), 0.151 / 92.5% (llama.cpp), where the bar is 0.05 / 97%. The file itself is the distance: against Runner's Q8_0 it reads top-20 KL 0.111, top-1 83.7%. The fidelity file is IBM's Q8_0, row granite-4.2-30b-q8_0 (Runner 0.0041 / 99.56%, llama.cpp 0.0241 / 99.12%).

- **File:** `granite-4.2-30b-Q4_K_M.gguf` (sha256 `f299dace85d77ee0e24ca0b6720bd211b1f4cd1f65b9c0a2111e79692e29c9be`, 17,721,455,328 bytes, from [ibm-granite/granite-4.2-30b-GGUF](https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF) at revision `27b350a791e8`).
- **Upstream checkpoint:** ibm-granite/granite-4.2-30b at revision `9e668ce1c538`.
- **Quantization:** Q4_K_M (IBM).
- **Licence:** `apache-2.0`, as the ibm-granite/granite-4.2-30b model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against IBM's BF16 checkpoint ibm-granite/granite-4.2-30b in float32 at use on the CPU (transformers 5.16.1's GraniteForCausalLM, gold-logits.py --upcast-at-use, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, no BOS, the Runner sides from chunked CPU score files): Q4_K_M 0.1393 mean KLD / 83.00% top-1 / 93.86% margin-qualified, below the bar (0.05 / 97%); Q8_0 0.0041 / 97.67% / 99.56%, passing. llama.cpp 73a43d1 reads 0.1512 / 92.54% on the Q4_K_M and 0.0241 / 99.12% on the Q8_0; Runner is the closer by per-position KLD on both (p 0.0014, p 8e-35). The Q4_K_M's distance is the file's: against Runner's own Q8_0 it reads top-20 KL 0.111 with 83.7% top-1 agreement. Record: docs/compat-reports/granite-4.2-30b-2026-11-04/README.md.
- **Context tested:** 9216.
- **Known limitations:** Below the fidelity bar on both engines (the file, not the engine). Tool gate case C streamed misses on a reasoning budget at temperature 1.0 (the 400-token budget spent in reasoning, no call parsed); A, B and C buffered pass. Context past the gold window's 4,509 tokens and task quality are not measured. All 64 layers ran on Metal. In the device identity check, the mean absolute logit difference was 6.81e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 4.03e-06). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 449 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The CPU cell on this file; context past 4,509 tokens; task quality.
- **Evidence:** [docs/compat-reports/granite-4.2-30b-2026-11-04/README.md](compat-reports/granite-4.2-30b-2026-11-04/README.md).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.12.0 on 2026-11-03.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.12.0 2026-11-03 on linux-x86_64-cuda at commit `8b2729f82aec`, output sha256 `eeb1b390d202e1b0`, [pin](../tests/compatibility/tier-smoke/granite-4.2-30b-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `5e3977a6b2c4`, output sha256 `eeb1b390d202e1b0`, [pin](../tests/compatibility/tier-smoke/granite-4.2-30b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="granite-4.2-30b-q8_0"></a>
##### `granite-4.2-30b-Q8_0.gguf`

IBM's Q8_0, the fidelity file of Granite-4.2-30B: against the publisher's BF16 parent in float32, mean KLD 0.0041, margin-qualified top-1 99.56% (Runner), 0.0241 / 99.12% (llama.cpp); Runner is the closer at 270 of 300 positions. 31.1 GB of weights: larger than a 24 GB device, so its cell is the CPU.

- **File:** `granite-4.2-30b-Q8_0.gguf` (sha256 `005b0933353e9ba219b26e2667705bdb8dbc74eb50e4a4e6cb70fca108710f81`, 31,111,705,312 bytes, from [ibm-granite/granite-4.2-30b-GGUF](https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF) at revision `27b350a791e8`).
- **Upstream checkpoint:** ibm-granite/granite-4.2-30b at revision `9e668ce1c538`.
- **Quantization:** Q8_0 (IBM).
- **Licence:** `apache-2.0`, as the ibm-granite/granite-4.2-30b model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against IBM's BF16 checkpoint ibm-granite/granite-4.2-30b in float32 at use on the CPU (transformers 5.16.1's GraniteForCausalLM, gold-logits.py --upcast-at-use, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, no BOS, the Runner sides from chunked CPU score files): Q4_K_M 0.1393 mean KLD / 83.00% top-1 / 93.86% margin-qualified, below the bar (0.05 / 97%); Q8_0 0.0041 / 97.67% / 99.56%, passing. llama.cpp 73a43d1 reads 0.1512 / 92.54% on the Q4_K_M and 0.0241 / 99.12% on the Q8_0; Runner is the closer by per-position KLD on both (p 0.0014, p 8e-35). The Q4_K_M's distance is the file's: against Runner's own Q8_0 it reads top-20 KL 0.111 with 83.7% top-1 agreement. Record: docs/compat-reports/granite-4.2-30b-2026-11-04/README.md.
- **Context tested:** 9216.
- **Known limitations:** 31.1 GB of weights: on a 24 GB device it runs as a partial offload, which is not measured. The tool gate ran on the Q4_K_M sibling, not on this file. Context past the gold window's 4,509 tokens and task quality are not measured. All 64 layers ran on Metal. In the device identity check, the mean absolute logit difference was 7.7e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 142/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 6.36e-05). The differing batch choice swapped the two leading tokens (CPU gap 0.136 nats). With `RUNNER_METAL_MM=0`, all 143 batch choices matched. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 449 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The CUDA cell (a partial offload on a 24 GB device); the tool gate on this file; context past 4,509 tokens; task quality.
- **Evidence:** [docs/compat-reports/granite-4.2-30b-2026-11-04/README.md](compat-reports/granite-4.2-30b-2026-11-04/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.12.0 on 2026-11-04.
- **CPU:** ✅ v1.12.0 2026-11-04 on linux-x86_64-cuda at commit `8b2729f82aec`, output sha256 `f9609a2de500147a`, [pin](../tests/compatibility/tier-smoke/granite-4.2-30b-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `b32b312b4779`, output sha256 `f9609a2de500147a`, [pin](../tests/compatibility/tier-smoke/granite-4.2-30b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Granite-4.2-8B

#### Granite-4.2-8B

<a id="granite-4.2-8b-q4_k_m"></a>
##### `granite-4.2-8b-Q4_K_M.gguf`

IBM's official Q4_K_M of Granite 4.2 8B, text path: the granite42 tool protocol and two client loops pass on an 8 GB CUDA card; case C is open.

- **File:** `granite-4.2-8b-Q4_K_M.gguf` (sha256 `16a9369d0805f80b7377d25d87f937a90c05dc04ad79173a52001e42c9aab311`, 5,347,917,952 bytes, from [ibm-granite/granite-4.2-8b-GGUF](https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF) at revision `93f3f6a8938e`).
- **Upstream checkpoint:** ibm-granite/granite-4.2-8b.
- **Quantization:** Q4_K_M (IBM).
- **Licence:** `apache-2.0`, as the ibm-granite/granite-4.2-8b model card states it.
- **Features claimed:** text, tools (granite42). A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Family: granite-4.2-3B bf16 against IBM's float32 reference, 100% margin-qualified top-1 (1.5.0 golden pass). This file: Q4_K_M vs Q8_0 bar PASS (400 positions, mean KLD 0.0036); tokenizer 0/721, template 22/22.
- **Context tested:** not recorded.
- **Known limitations:** All 40 layers ran on Metal. In the device identity check, the mean absolute logit difference was 3.18e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 4.36e-05). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 281 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** nothing the audit named
- **Evidence:** [docs/granite-42-qwen38-cert-2026-09-06.md](granite-42-qwen38-cert-2026-09-06.md), [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/1.7.0-2026-10-29-windows-x86_64-granite-4.2-8b-q4_k_m.json](compat-reports/1.7.0-2026-10-29-windows-x86_64-granite-4.2-8b-q4_k_m.json), [docs/compat-reports/cpu_cuda/granite-4.2-8b-q4_k_m.json](compat-reports/cpu_cuda/granite-4.2-8b-q4_k_m.json).
- **Validation run:** on windows-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `ff1cd210d7a92cd2`, [pin](../tests/compatibility/tier-smoke/granite-4.2-8b-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `ff1cd210d7a92cd2`, [pin](../tests/compatibility/tier-smoke/granite-4.2-8b-q4_k_m.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `f31473a7fd4e`, output sha256 `ff1cd210d7a92cd2`, [pin](../tests/compatibility/tier-smoke/granite-4.2-8b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="granite-4.2-8b-q8_0"></a>
##### `granite-4.2-8b-Q8_0.gguf`

IBM's official Q8_0 of Granite 4.2 8B, text path: the reference sibling of the Q4_K_M row's quant bar.

- **File:** `granite-4.2-8b-Q8_0.gguf` (sha256 `fb66ad5750680c77c76b9dc095961375f14fc88ba15fd5fc084ef6e6701bad77`, 9,345,613,952 bytes, from [ibm-granite/granite-4.2-8b-GGUF](https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF) at revision `93f3f6a8938e`).
- **Upstream checkpoint:** ibm-granite/granite-4.2-8b.
- **Quantization:** Q8_0 (IBM).
- **Licence:** `apache-2.0`, as the ibm-granite/granite-4.2-8b model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Family: granite-4.2-3B bf16 against IBM's float32 reference, 100% margin-qualified top-1 (1.5.0 golden pass).
- **Context tested:** not recorded.
- **Known limitations:** All 40 layers ran on Metal. In the device identity check, the mean absolute logit difference was 4.7e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 2.4e-05). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 281 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal. A separate single-row scoring run with `--gpu 32` (32 layers on Metal, 8 on CPU) matched all 143 CPU choices.
- **Still missing:** nothing the audit named
- **Evidence:** [docs/granite-42-qwen38-cert-2026-09-06.md](granite-42-qwen38-cert-2026-09-06.md), [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `9e4082576850d0a8`, [pin](../tests/compatibility/tier-smoke/granite-4.2-8b-q8_0.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `9e4082576850d0a8`, [pin](../tests/compatibility/tier-smoke/granite-4.2-8b-q8_0.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `c1877c0ac32b`, output sha256 `9e4082576850d0a8`, [pin](../tests/compatibility/tier-smoke/granite-4.2-8b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Hemmingway

#### Hemmingway-1 (HemmingwayAI)

<a id="hemmingway-1-q4_k_m"></a>
##### `Hemmingway-1.Q4_K_M.gguf`

Text path, a third party's Q4_K_M, which fails the fidelity bar: against the publisher's BF16 weights computed in float32 it reads 0.248 mean KLD and 91.6% margin-qualified top-1 (2,000 positions), against a 0.05 / 97% bar, the same on CPU and CUDA; the Q8_0 is the fidelity file. Validation only, no Xyntetik derivative: the weights are CC-BY-NC-4.0 (non-commercial); Runner loads the file as published and nothing is redistributed or derived from it.

- **File:** `Hemmingway-1.Q4_K_M.gguf` (sha256 `d8a77565035547f39388969e1ef0e83f646f366e7bdef1e1ce63ad0b0d785dbc`, 16,810,715,360 bytes, from [mradermacher/Hemmingway-1-GGUF](https://huggingface.co/mradermacher/Hemmingway-1-GGUF) at revision `99b95619d459`).
- **Upstream checkpoint:** HemmingwayAI/Hemmingway-1 at revision `faba57469705`.
- **Quantization:** Q4_K_M (mradermacher).
- **Licence:** `cc-by-nc-4.0`, as the HemmingwayAI/Hemmingway-1 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** All four files against HemmingwayAI's BF16 weights computed in float32 on the CPU (transformers' Qwen3_5ForCausalLM, gold-logits.py --upcast-at-use, 2,000 positions at stride 1 over gold-corpus-2k, token-id keyed at every position, the Runner sides from chunked score files): Hemmingway-1 Q4_K_M 0.248 mean KLD / 84.5% top-1 / 91.6% margin-qualified (CUDA and CPU not distinguishable), Hemmingway-1 Q8_0 0.0106 / 98.15% / 99.54%, Hemmingway-1.5 Q4_K_M 0.0203 / 95.55% / 99.72% (CUDA and CPU not distinguishable), Hemmingway-1.5 Q8_0 0.0021 / 99.1% / 99.93%. Every template (two HF, four GGUF) is byte-identical to Qwen/Qwen3.8-27B's, the qwen38 conformance oracle. Record: docs/compat-reports/hemmingway-reference-2026-11-01/README.md.
- **Context tested:** 2048.
- **Known limitations:** No fidelity claim: the file fails the bar and the distance is in the file, not the arithmetic (CPU and CUDA score it alike). This conversion quantizes the Gated DeltaNet gates (ssm_alpha, ssm_beta) that Hemmingway-1.5's files keep in F32; consistent with the gap, not proven. No llama.cpp column. All 64 layers ran on Metal. In the device identity check, the mean absolute logit difference was 1.87e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 7.03e-06). Across the 2,000 archived reference positions, Metal matched the top token by decoded spelling at 1,995 positions against the saved CPU run and 1,692 against the publisher's float32 reference. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 497 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** A llama.cpp column (not measured: validation only, non-commercial); task quality.
- **Evidence:** [docs/compat-reports/hemmingway-reference-2026-11-01/README.md](compat-reports/hemmingway-reference-2026-11-01/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.10.0 on 2026-11-01.
- **CPU:** ✅ v1.10.0 2026-11-01 on linux-x86_64-cuda at commit `b09cd0bee1b2`, output sha256 `4a058fe55ddc5228`, [pin](../tests/compatibility/tier-smoke/hemmingway-1-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `49ff9a2d90b7`, output sha256 `4a058fe55ddc5228`, [pin](../tests/compatibility/tier-smoke/hemmingway-1-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="hemmingway-1-q8_0"></a>
##### `Hemmingway-1.Q8_0.gguf`

Text path, a third party's Q8_0, the fidelity file of the two: against the publisher's BF16 weights computed in float32 it reads 0.0106 mean KLD and 99.54% margin-qualified top-1 (2,000 positions, CPU). Validation only, no Xyntetik derivative: the weights are CC-BY-NC-4.0 (non-commercial); Runner loads the file as published and nothing is redistributed or derived from it.

- **File:** `Hemmingway-1.Q8_0.gguf` (sha256 `10b566343db6905215c2d635285ffb43ada05a2f9b1e8e85562c8e366fac1809`, 29,047,085,280 bytes, from [mradermacher/Hemmingway-1-GGUF](https://huggingface.co/mradermacher/Hemmingway-1-GGUF) at revision `99b95619d459`).
- **Upstream checkpoint:** HemmingwayAI/Hemmingway-1 at revision `faba57469705`.
- **Quantization:** Q8_0 (mradermacher).
- **Licence:** `cc-by-nc-4.0`, as the HemmingwayAI/Hemmingway-1 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** All four files against HemmingwayAI's BF16 weights computed in float32 on the CPU (transformers' Qwen3_5ForCausalLM, gold-logits.py --upcast-at-use, 2,000 positions at stride 1 over gold-corpus-2k, token-id keyed at every position, the Runner sides from chunked score files): Hemmingway-1 Q4_K_M 0.248 mean KLD / 84.5% top-1 / 91.6% margin-qualified (CUDA and CPU not distinguishable), Hemmingway-1 Q8_0 0.0106 / 98.15% / 99.54%, Hemmingway-1.5 Q4_K_M 0.0203 / 95.55% / 99.72% (CUDA and CPU not distinguishable), Hemmingway-1.5 Q8_0 0.0021 / 99.1% / 99.93%. Every template (two HF, four GGUF) is byte-identical to Qwen/Qwen3.8-27B's, the qwen38 conformance oracle. Record: docs/compat-reports/hemmingway-reference-2026-11-01/README.md.
- **Context tested:** 2048.
- **Known limitations:** 29 GB of weights. This conversion quantizes the Gated DeltaNet gates (ssm_alpha, ssm_beta) that Hemmingway-1.5's files keep in F32; consistent with the gap, not proven. No llama.cpp column. All 64 layers ran on Metal. In the device identity check, the mean absolute logit difference was 6.64e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 1.77e-06). Across the 2,000 archived reference positions, Metal matched the top token by decoded spelling at 2,000 positions against the saved CPU run and 1,963 against the publisher's float32 reference. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 497 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** A llama.cpp column (not measured: validation only, non-commercial); task quality.
- **Evidence:** [docs/compat-reports/hemmingway-reference-2026-11-01/README.md](compat-reports/hemmingway-reference-2026-11-01/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.10.0 on 2026-11-01.
- **CPU:** ✅ v1.10.0 2026-11-01 on linux-x86_64-cuda at commit `b09cd0bee1b2`, output sha256 `0308e3d8c0ec344d`, [pin](../tests/compatibility/tier-smoke/hemmingway-1-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `ae36420ba498`, output sha256 `0308e3d8c0ec344d`, [pin](../tests/compatibility/tier-smoke/hemmingway-1-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Hemmingway-1.5 (HemmingwayAI)

<a id="hemmingway-1.5-q4_k_m"></a>
##### `HemmingwayAI_Hemmingway-1.5-Q4_K_M.gguf`

Text path, a third party's imatrix Q4_K_M: against the publisher's BF16 weights computed in float32 it reads 0.0203 mean KLD and 99.72% margin-qualified top-1 (2,000 positions), the same on CPU and CUDA. Validation only, no Xyntetik derivative: the weights are CC-BY-NC-4.0 (non-commercial); Runner loads the file as published and nothing is redistributed or derived from it.

- **File:** `HemmingwayAI_Hemmingway-1.5-Q4_K_M.gguf` (sha256 `69b4d499e3df0b43033b9ea9f0fbd0e558975729643c670a69aef10a316c4a16`, 17,442,400,608 bytes, from [bartowski/HemmingwayAI_Hemmingway-1.5-GGUF](https://huggingface.co/bartowski/HemmingwayAI_Hemmingway-1.5-GGUF) at revision `4d91b1bc0502`).
- **Upstream checkpoint:** HemmingwayAI/Hemmingway-1.5 at revision `2f66c2569b99`.
- **Quantization:** Q4_K_M (bartowski, imatrix).
- **Licence:** `cc-by-nc-4.0`, as the HemmingwayAI/Hemmingway-1.5 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** All four files against HemmingwayAI's BF16 weights computed in float32 on the CPU (transformers' Qwen3_5ForCausalLM, gold-logits.py --upcast-at-use, 2,000 positions at stride 1 over gold-corpus-2k, token-id keyed at every position, the Runner sides from chunked score files): Hemmingway-1 Q4_K_M 0.248 mean KLD / 84.5% top-1 / 91.6% margin-qualified (CUDA and CPU not distinguishable), Hemmingway-1 Q8_0 0.0106 / 98.15% / 99.54%, Hemmingway-1.5 Q4_K_M 0.0203 / 95.55% / 99.72% (CUDA and CPU not distinguishable), Hemmingway-1.5 Q8_0 0.0021 / 99.1% / 99.93%. Every template (two HF, four GGUF) is byte-identical to Qwen/Qwen3.8-27B's, the qwen38 conformance oracle. Record: docs/compat-reports/hemmingway-reference-2026-11-01/README.md.
- **Context tested:** 2048.
- **Known limitations:** No llama.cpp column. All 64 layers ran on Metal. In the device identity check, the mean absolute logit difference was 8.19e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 3.75e-05). Across the 2,000 archived reference positions, Metal matched the top token by decoded spelling at 1,998 positions against the saved CPU run and 1,910 against the publisher's float32 reference. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 497 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** A llama.cpp column (not measured: validation only, non-commercial); task quality.
- **Evidence:** [docs/compat-reports/hemmingway-reference-2026-11-01/README.md](compat-reports/hemmingway-reference-2026-11-01/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.10.0 on 2026-11-01.
- **CPU:** ✅ v1.10.0 2026-11-01 on linux-x86_64-cuda at commit `b09cd0bee1b2`, output sha256 `25aec91724064e0a`, [pin](../tests/compatibility/tier-smoke/hemmingway-1.5-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `1e1622593b88`, output sha256 `25aec91724064e0a`, [pin](../tests/compatibility/tier-smoke/hemmingway-1.5-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="hemmingway-1.5-q8_0"></a>
##### `HemmingwayAI_Hemmingway-1.5-Q8_0.gguf`

Text path, a third party's Q8_0: against the publisher's BF16 weights computed in float32 it reads 0.0021 mean KLD and 99.93% margin-qualified top-1 (2,000 positions, CPU). Validation only, no Xyntetik derivative: the weights are CC-BY-NC-4.0 (non-commercial); Runner loads the file as published and nothing is redistributed or derived from it.

- **File:** `HemmingwayAI_Hemmingway-1.5-Q8_0.gguf` (sha256 `8b3c689c88395942c3e3caf3dac1f1d70fe16f86f490bd783bf44afa32834b4e`, 29,116,389,728 bytes, from [bartowski/HemmingwayAI_Hemmingway-1.5-GGUF](https://huggingface.co/bartowski/HemmingwayAI_Hemmingway-1.5-GGUF) at revision `4d91b1bc0502`).
- **Upstream checkpoint:** HemmingwayAI/Hemmingway-1.5 at revision `2f66c2569b99`.
- **Quantization:** Q8_0 (bartowski).
- **Licence:** `cc-by-nc-4.0`, as the HemmingwayAI/Hemmingway-1.5 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** All four files against HemmingwayAI's BF16 weights computed in float32 on the CPU (transformers' Qwen3_5ForCausalLM, gold-logits.py --upcast-at-use, 2,000 positions at stride 1 over gold-corpus-2k, token-id keyed at every position, the Runner sides from chunked score files): Hemmingway-1 Q4_K_M 0.248 mean KLD / 84.5% top-1 / 91.6% margin-qualified (CUDA and CPU not distinguishable), Hemmingway-1 Q8_0 0.0106 / 98.15% / 99.54%, Hemmingway-1.5 Q4_K_M 0.0203 / 95.55% / 99.72% (CUDA and CPU not distinguishable), Hemmingway-1.5 Q8_0 0.0021 / 99.1% / 99.93%. Every template (two HF, four GGUF) is byte-identical to Qwen/Qwen3.8-27B's, the qwen38 conformance oracle. Record: docs/compat-reports/hemmingway-reference-2026-11-01/README.md.
- **Context tested:** 2048.
- **Known limitations:** 29 GB of weights. No llama.cpp column. All 64 layers ran on Metal. In the device identity check, the mean absolute logit difference was 5.25e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 1.54e-06). Across the 2,000 archived reference positions, Metal matched the top token by decoded spelling at 1,999 positions against the saved CPU run and 1,983 against the publisher's float32 reference. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 497 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** A llama.cpp column (not measured: validation only, non-commercial); task quality.
- **Evidence:** [docs/compat-reports/hemmingway-reference-2026-11-01/README.md](compat-reports/hemmingway-reference-2026-11-01/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.10.0 on 2026-11-01.
- **CPU:** ✅ v1.10.0 2026-11-01 on linux-x86_64-cuda at commit `b09cd0bee1b2`, output sha256 `2dc9516322c964f1`, [pin](../tests/compatibility/tier-smoke/hemmingway-1.5-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `ef34c3e8616e`, output sha256 `2dc9516322c964f1`, [pin](../tests/compatibility/tier-smoke/hemmingway-1.5-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Inkling 2

#### Text path only: Inkling 2 Mini (Thinking Machines Lab)

<a id="inkling-2-mini-selective-q6_k-expiq3_xxs-mix"></a>
##### `Inkling-2-Mini-selective-q6_k-expiq3_xxs-mix.gguf`

Text path only. Selective-precision GGUF of the publisher's Inkling 2 Mini checkpoint (via unsloth's bit-exact UD-Q8_K_XL GGUF) made to run whole on a 16 GB CUDA card at a 102,400-token context with a q8 K/V ring on Linux (Runner 1.24.0+): all 128 experts kept, the publisher's NVFP4 down stacks of layers 0-19 byte for byte, all 24 gate_up stacks IQ3_XXS and the 4 tail down stacks IQ4_NL with their block scales (and the gate_up codes) refit against each expert's outputs outside Runner, and 146 dense/head matrices Q6_K using an unpublished importance matrix (sha256 780f78dd...). Against the publisher's float32 reference (1,991 positions each, top-20, Runner 1.24.0 release binary 16340f21...): CPU route (float32 K/V) reads 0.0326 mean KL / 92.92% top-1 / 98.94% margin-qualified on raw and 0.0199 / 95.73% / 99.15% on chat; opt-in CUDA route (-c 102400 -b 256, q8 ring, whole on device, resident prompt program) reads 0.0327 / 92.97% / 99.07% on raw and 0.0215 / 95.53% / 99.09% on chat. On its card's sealed 8-document gate (20,792 positions, CPU, float32 K/V) it reads 0.01763 / 93.56% / 99.42%, and the 14.30 GB selective file's summed KL is 0.47 of its own (R = 2.1288) at 14.30 GB vs 12.22 GB.

- **File:** `Inkling-2-Mini-selective-q6_k-expiq3_xxs-mix.gguf` (sha256 `b854ce1bce571106f9b1423c8556b30f4e6225e35228c7266958d058ac8100a5`, 12,224,115,776 bytes, from [Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expIQ3_XXS-mix-GGUF](https://huggingface.co/Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expIQ3_XXS-mix-GGUF) at revision `3c4787b46a30`).
- **Upstream checkpoint:** thinkingmachines/Inkling-2-Mini at revision `b85c3cfa615f`.
- **Quantization:** Three stages. Stage 1, Runner's selective rewrite on the released 1.23.0 Linux binary (sha256 6c6c090b...): --rewrite --type-plan plan.json (published, sha256 850fec88...) --type-plan-strict --imatrix (sha256 780f78dd..., not published): 146 dense attention + token_embd + output Q6_K, 24 gate_up stacks IQ3_XXS (per-expert .scale folded and omitted for the 20 the parent stores in NVFP4), 4 down stacks (blk 20-23) IQ4_NL, every other tensor as the parent stores it (20 NVFP4 down stacks blk 0-19 and their .scale, 176 BF16 incl. 144 loop gates). Stages 2-3, outside Runner (code not public yet): the block scales of the 24 IQ3_XXS gate_up and 4 IQ4_NL down stacks refit against each expert's outputs on recorded inputs, and the IQ3_XXS gate_up codes searched by greedy coordinate descent against the same output error; the other 696 of 724 tensors are stage 1's byte for byte. 724 tensors: F32 354, BF16 176, Q6_K 146, IQ3_XXS 24, NVFP4 20, IQ4_NL 4..
- **Licence:** `apache-2.0`, as the thinkingmachines/Inkling-2-Mini model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against the publisher's float32 implementation (transformers PR 51050 at 6173a2f6, eager attention, through the dequantizing store on CPU; the same reference rows as the 2026-11-22 and 2026-12-01 Inkling records), scripts/gold-logits.py as Runner 1.24.0 ships it over 1,991 positions per corpus (stride 1, top 20, token-id keyed) plus full-row 200,058-vocab KL over 1,999 positions, on the released Runner 1.24.0 Linux binary (sha256 16340f21..., commit 3dfd3222). CPU route (--gpu off, 12 threads, -c 4096 -b 64, float32 K/V): raw mean KL 0.03263 (median 0.01563, max 1.029, plain top-1 92.92% 1,850/1,991, margin-qualified 98.94% 1,492/1,508, weakest 64-pos window 0.09902 at corpus pos 1901..1964; full-row 0.02726); chat mean KL 0.01994 (median 0.00256, max 2.096, plain top-1 95.73% 1,906/1,991, margin-qualified 99.15% 1,746/1,761, weakest 64-pos window 0.08147 at 1246..1309; full-row 0.02016). Opt-in CUDA route (RUNNER_INKLING2_CUDA=1, -c 102400 -b 256, q8 K/V ring, whole on device: 393 tensors 11.830 GB, resident prompt program): raw 0.03267 (median 0.01583, max 1.113, plain top-1 92.97% 1,851/1,991, margin-qualified 99.07% 1,494/1,508, weakest window 0.09557 at 1901..1964; full-row 0.02734); chat 0.02153 (median 0.00240, max 2.070, plain top-1 95.53% 1,902/1,991, margin-qualified 99.09% 1,745/1,761, weakest window 0.07366 at 1246..1309; full-row 0.02149). Released 1.23.0 reads the same CPU rows. Sealed 8-document release gate (20,792 positions, CPU, float32 K/V, commit a9944bfe): pooled mean KL 0.01763, plain top-1 93.56%, margin-qualified 99.42%, the bar met in every document. Protocol on this file (1.24.0 release binary): difftok 0/721 (tokenizer-corpus) and 0/1 (gold-corpus-2k) against publisher b85c3cfa; check-vocab-types 0 failures; GGUF header 59/59 key-value entries byte-identical to the parent (chat_template sha256 53a9035f32559457); template-conformance --family inkling2 --require-tokens 37/37 clean and token-identical; tool-protocol-check cases A, B, C buffered and streamed PASS on both the CPU default route and the opt-in CUDA route (whole). Record: docs/compat-reports/inkling2-mini-selective-q6_k-expiq3_xxs-mix-2026-12-08/README.md.
- **Context tested:** 102400.
- **Known limitations:** Text GGUF (pair with an `inkling2v` `--mmproj` GGUF for vision). The fast CUDA route is on by default (`RUNNER_INKLING2_CUDA=0` selects CPU). The figures below are for Runner 1.24.0's released binary; the released 1.23.0 binary reads the same CPU anchor rows, and its CUDA speed is not part of this record. Raw plain top-1 is 92.92% and the weakest 64-position windows read 0.09902 (raw) and 0.08147 (chat); on chat the CUDA q8-ring row reads 8% more mean KL than the CPU float32-K/V row, 88.5% of it in the user turns. On the sealed gate 7 larger files are closer to the reference in all 8 documents, the 14.30 GB selective file by R = 2.1288. At -c 102400 --kv q8 --kv-ring on -b 256 on a 16 GB Linux card (256 MiB kept free), dev free is 14.83 GiB of 15.48 GiB (after Runner's own context and its 0.20 GiB of buffers); out of that come weights 11.16 GiB, K/V rings and histories 1.79 GiB, prompt program 0.04 GiB and 0.25 GiB kept free, 13.24 GiB in all: about 1.6 GiB to spare idle; placement under VRAM pressure was not measured. In 1.24.0 Runner was slower than llama.cpp b12921 on this file at -c 102400 with q8 K/V: prompt 0.17x after a 512-token prompt and 0.24x after 98,304 tokens, decode 0.74x and 0.75x. With --kv q8 --kv-ring on, --session-out and --suspend-after are refused: the ring cache's image could not be resumed. The importance matrix (sha256 780f78dd...) is not published and the stage 2-3 code is not public yet, so a reader cannot rebuild the file byte for byte. Not measured on Windows. Speculative decoding and shared prefix cache are unavailable. See MANUAL.md#inkling-2-mini and docs/inkling2-cuda.md. The Metal chat smoke used RUNNER_INKLING2_METAL=1 at 1,024 tokens with float32 K/V on macOS ARM64. All 24 layers used Metal for projections. The CPU handled expert routing. With independent expert routing, the mean absolute logit difference was 1.79e-07 of the logit range (limit 1e-5). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 9.99e-13). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) placed 321 dense float32 matrices on Metal and 48 expert stacks on CPU. Metal ran all 38,496 expert products using a cache of decoded weights capped at 4 GiB. The CPU recomputed 0 of 280,063,808 outputs. All four losses matched CPU and the adapters were byte-identical. Both reloaded adapters applied all LoRA updates on Metal.
- **Still missing:** Downstream task benchmarks; Windows CUDA; quality at depth against the publisher's float32 reference (the card's depth reads are against the parent GGUF).
- **Evidence:** [docs/compat-reports/inkling2-mini-selective-q6_k-expiq3_xxs-mix-2026-12-08/README.md](compat-reports/inkling2-mini-selective-q6_k-expiq3_xxs-mix-2026-12-08/README.md), [docs/cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expiq3_xxs-mix-cpu.json](cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expiq3_xxs-mix-cpu.json), [docs/cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expiq3_xxs-mix-cuda.json](cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expiq3_xxs-mix-cuda.json), [docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md](compat-reports/inkling2-qwen4-metal-2026-12-12/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.29.0 on 2026-12-25.
- **CPU:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `334395d325053c42`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-selective-q6_k-expiq3_xxs-mix.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `334395d325053c42`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-selective-q6_k-expiq3_xxs-mix.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.29.0 2026-12-25 on macos-arm64-metal at commit `ebdf759a4cd2`, output sha256 `a34e40e2dcd0e63e`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-selective-q6_k-expiq3_xxs-mix.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.29.0, 2026-12-25).
- **LoRA adapter serving:** supported (runner 1.29.0, 2026-12-25).

<a id="inkling-2-mini-selective-q6_k-expnvfp4-mix"></a>
##### `Inkling-2-Mini-selective-q6_k-expnvfp4-mix.gguf`

Text path only. Selective-precision rewrite of the publisher's Inkling 2 Mini checkpoint (via unsloth's bit-exact UD-Q8_K_XL GGUF) sized to fit a 16 GB CUDA card whole at 64K context with q8 KV rings on Linux (Runner 1.23.0+): keeps 33 of 40 NVFP4 expert stacks verbatim, re-quantizes 7 early gate_up stacks to IQ3_XXS (folded .scale), 8 tail stacks to IQ4_NL, and 146 dense/head matrices to Q6_K using an unpublished importance matrix (sha256 780f78dd...). Against the publisher's float32 reference (1,991 positions each, top-20, pre-release build ddf3f793, binary aecb5929...): opt-in CUDA route (-c 4096 -b 64, whole on device, resident prompt program; decode runs per-op device route because the resident decode step accepts NVFP4/BF16 stacks only) reads 0.00920 mean KL / 97.44% top-1 / 99.83% margin-qualified on chat and 0.01968 / 94.27% / 99.47% on raw; default fast vectorized CPU route (12 threads) reads 0.00919 / 97.44% / 99.83% on chat and 0.01968 / 94.27% / 99.47% on raw. About 2.3 times UD-Q4_K_XL's mean KL (2.28x chat, 2.25x raw) at 14.30 GB vs 17.63 GB.

- **File:** `Inkling-2-Mini-selective-q6_k-expnvfp4-mix.gguf` (sha256 `440c53de85df306dd379e896ea3c43702124fa0d7f60cd66db382b4ab40e50ae`, 14,299,713,856 bytes, from [Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expNVFP4-mix-GGUF](https://huggingface.co/Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expNVFP4-mix-GGUF) at revision `e20865264e87`).
- **Upstream checkpoint:** thinkingmachines/Inkling-2-Mini at revision `b85c3cfa615f`.
- **Quantization:** Runner's selective rewrite (--rewrite --type-plan --type-plan-strict --imatrix, commit 5bb81dec, binary 9295c1d5...): 33/40 publisher NVFP4 expert stacks kept byte for byte (20 down blk 0-19, 13 gate_up blk 5 and 8-19), 7 gate_up stacks (blk 0-4, 6-7) IQ3_XXS with per-expert .scale folded and omitted, 8 tail stacks (blk 20-23) IQ4_NL, 144 dense attention + token_embd + output Q6_K, 144 loop gates BF16 (kept); importance matrix sha256 780f78dd... (not published).
- **Licence:** `apache-2.0`, as the thinkingmachines/Inkling-2-Mini model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against the publisher's float32 implementation (transformers PR 51050 at 6173a2f6, eager attention, through the dequantizing store on CPU), scripts/gold-logits.py over 1,991 positions per corpus (stride 1, top 20, token-id keyed, scored positions starting at corpus token position 8) plus full-row 200,058-vocab KL over 1,999 positions, measured on a release-recipe build of commit ddf3f793 (sha256 aecb5929...); the 1.23.0 release pin 53d050a5 (the commit whose sources the release is built from; build sha256 cf7b531e..., release-recipe builds made on the measuring host, not the release assets) differs from it by one cleanup call on an error exit (same 64-object link line, 62 objects byte-identical, main.o differing only in CLI main's three inlined cleanup calls on session-image refusal exit, provenance.o only in the commit string; confirmation runs: chat-corpus CUDA score on release pin build cf7b531e identical to pre-release build aecb5929 for this file and both validated files, three of three). Default fast vectorized CPU route (--gpu off, 12 threads on a 12-core/24-thread host): chat mean KL 9.192e-03 (median 6.61e-04, max 1.390, plain top-1 97.44%, margin-qualified 99.83%, weakest 64-pos sliding window 4.84e-02 at corpus pos 1252..1315; full-row 9.665e-03, 1947/1999); raw mean KL 1.968e-02 (median 6.95e-03, max 0.525, plain top-1 94.27%, margin-qualified 99.47%, weakest 64-pos sliding window 6.68e-02 at corpus pos 1901..1964; full-row 1.542e-02, 1884/1999). Opt-in CUDA route (RUNNER_INKLING2_CUDA=1, -c 4096 -b 64, whole on device, resident prompt program; decode runs per-op device route): chat mean KL 9.198e-03 (median 6.61e-04, max 1.389, plain top-1 97.44%, margin-qualified 99.83%, weakest 64-pos window 4.84e-02 at corpus pos 1252..1315; full-row 9.672e-03, 1947/1999); raw mean KL 1.968e-02 (median 6.95e-03, max 0.525, plain top-1 94.27%, margin-qualified 99.47%, weakest 64-pos window 6.68e-02 at corpus pos 1901..1964; full-row 1.542e-02, 1884/1999); batched (-b 64) vs solo (-b 1) rows byte-identical (SAME, 220,864,032 B). Protocol on this file: difftok 0/721 (tokenizer-corpus) and 0/1 (gold-corpus-2k, 8,543 IDs) against publisher b85c3cfa; check-vocab-types 0 failures; GGUF tokenizer.* (12/12, chat_template sha256 53a9035f32559457) and general.* (11/11) byte-identical to parent; template-conformance --family inkling2 --require-tokens 37/37 clean and token-identical; tool-protocol-check cases A, B, C buffered and streamed PASS on both CPU default route (12 threads) and opt-in CUDA route (whole). Record: docs/compat-reports/inkling2-mini-selective-q6_k-expnvfp4-mix-2026-12-01/README.md.
- **Context tested:** 65536.
- **Known limitations:** Text GGUF (pair with an `inkling2v` `--mmproj` GGUF for vision). The fast CUDA route is on by default (`RUNNER_INKLING2_CUDA=0` selects CPU) and requires Runner 1.23.0 or later for IQ3_XXS/IQ4_NL expert kernels and the 64K residency ladder (the released 1.22.1 Linux binary, sha256 6dd59612..., loads and generates on CPU with --gpu off; on CUDA, 1.22.1 has no IQ3_XXS or IQ4_NL expert kernels and no per-stack ladder; not measured on a released 1.22.1 CUDA binary). In 1.24.0 the resident CUDA decode step accepted NVFP4 and BF16 expert stacks only (1.29.0+ supports all device expert formats). Raw plain top-1 is 94.27% and the weakest 64-position sliding windows read 6.68e-02 (raw) and 4.84e-02 (chat); mean KL is about 2.3 times UD-Q4_K_XL (17.63 GB; on that card it does not fit whole and was placed by the ladder with 4 expert stacks on the host). At -c 65536 --kv q8 --kv-ring on -b 256 on a 16 GB Linux card (256 MiB reserve), dev free is 14.77 GiB of 15.48 GiB (after Runner's own context and its 0.20 GiB of buffers); out of that come weights 13.09 GiB, K/V rings and histories 1.17 GiB, prompt program 0.04 GiB, and 0.25 GiB kept free, 14.55 GiB in all: about 0.2 GiB to spare idle. With 256 MiB held by another process (dev free 14.52 GiB), weights, rings, and the kept 0.25 GiB are 14.51 GiB, so the file is still whole by about 10 MiB and the 0.04 GiB prompt program no longer fits (-37% prompt speed, decode unchanged); a little more pressure than that (including a 512 MiB reserve on non-Linux hosts) moves an expert stack to the host, and that state was not measured. In the 1.24.0 baseline Runner was slower than llama.cpp on this file (prompt about 0.212x vs llama-bench default context; decode 0.570x at 64K like-for-like). With --kv q8 --kv-ring on, --session-out and --suspend-after are refused: the ring cache's image could not be resumed. The importance matrix (sha256 780f78dd...) is not published, so a reader cannot rebuild the file byte for byte. Not measured on Windows; Windows CUDA 12 GB device cannot hold this file. Speculative decoding and the shared prefix cache are unavailable. See MANUAL.md#inkling-2-mini and docs/inkling2-cuda.md. The Metal chat smoke used RUNNER_INKLING2_METAL=1 at 1,024 tokens with float32 K/V on macOS ARM64. All 24 layers used Metal for projections. The CPU handled expert routing. With independent expert routing, the mean absolute logit difference was 9.53e-08 of the logit range (limit 1e-5). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 1.1e-12). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) placed 321 dense float32 matrices on Metal and 48 expert stacks on CPU. Metal ran all 38,472 expert products using a cache of decoded weights capped at 4 GiB. The CPU recomputed 0 of 280,063,808 outputs. All four losses matched CPU and the adapters were byte-identical. Both reloaded adapters applied all LoRA updates on Metal.
- **Still missing:** Downstream task benchmarks; Windows CUDA.
- **Evidence:** [docs/compat-reports/inkling2-mini-selective-q6_k-expnvfp4-mix-2026-12-01/README.md](compat-reports/inkling2-mini-selective-q6_k-expnvfp4-mix-2026-12-01/README.md), [docs/cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expnvfp4-mix-cpu.json](cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expnvfp4-mix-cpu.json), [docs/cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expnvfp4-mix-cuda.json](cross-family-remedy-evidence/tool-protocol-inkling2-mini-selective-q6_k-expnvfp4-mix-cuda.json), [docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md](compat-reports/inkling2-qwen4-metal-2026-12-12/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.29.0 on 2026-12-25.
- **CPU:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `fe50eaa7d85e32c5`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-selective-q6_k-expnvfp4-mix.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `fe50eaa7d85e32c5`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-selective-q6_k-expnvfp4-mix.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.29.0 2026-12-25 on macos-arm64-metal at commit `ebdf759a4cd2`, output sha256 `20737069d50095a9`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-selective-q6_k-expnvfp4-mix.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.29.0, 2026-12-25).
- **LoRA adapter serving:** supported (runner 1.29.0, 2026-12-25).

<a id="inkling-2-mini-ud-q4_k_xl"></a>
##### `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file`

Text path only. Inkling 2 Mini with the publisher's NVFP4 experts and Q8_0 elsewhere, measured on Runner's float32 reference CPU route: against the publisher's float32 implementation 0.0042 mean KL on chat and 0.0055 on raw text (full rows, 2000 positions), first light 64 of 64; on this quantized file its own loss dominates and llama.cpp reads about the same.

- **File:** `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` (sha256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`, 17,629,760,736 bytes, from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) at revision `45fd08764f2b`).
- **Upstream checkpoint:** thinkingmachines/Inkling-2-Mini at revision `b85c3cfa615f`.
- **Quantization:** the publisher's NVFP4 experts (layers 0 to 19), Q8_0 elsewhere (unsloth's Mainline_Support layout).
- **Licence:** `apache-2.0`, as the thinkingmachines/Inkling-2-Mini model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against the same float32 reference (the R4.48 read's full rows, KL over all 200058 ids, 2000 positions): chat 0.0042 mean KL / 98.45% top-1 / 99.94% margin-qualified, raw 0.0055 / 96.80% / 99.87%, first light 64/64; llama.cpp 56eea9e4 on the same file 0.0042 / 98.40% and 0.0073 / 96.85%, first light 63/64. The 40 NVFP4 expert tensors are the publisher's (as in the exact file); the Q8_0 tensors decode through Runner's dequantizer, bit-equal to ggml's on 643074 sampled blocks. Its rows are the reference order on dequantized weights. Record: docs/compat-reports/inkling2-mini-reference-2026-11-22/README.md.
- **Context tested:** 4096.
- **Known limitations:** Text GGUF (pair with an `inkling2v` `--mmproj` GGUF for vision). The fast CUDA route is on by default (`RUNNER_INKLING2_CUDA=0` selects CPU). This file passed its CUDA smoke on linux-x86_64-cuda, on an sm_120 GPU (a 24 GB MIG slice). The available windows-x86_64-cuda recording device has 12 GB of device memory and cannot hold either Inkling file; Windows CUDA is checked on generated fixtures, not these real files. Fit may keep expert stacks on the host or select CPU. Speculative decoding and the shared prefix cache are unavailable; a rewind re-prefills. On CUDA builds, LoRA attention updates run on the device and training runs on CPU. The publisher fidelity figures are CPU reference measurements, not CUDA measurements. See MANUAL.md#inkling-2-mini and docs/inkling2-cuda.md. The Metal chat smoke used RUNNER_INKLING2_METAL=1 at 1,024 tokens with float32 K/V on macOS ARM64. All 24 layers used Metal for projections. The CPU handled expert routing. With independent expert routing, the mean absolute logit difference was 1.16e-07 of the logit range (limit 1e-5). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 1.24e-12). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) placed 321 dense float32 matrices on Metal and 48 expert stacks on CPU. Metal ran all 38,304 expert products using a cache of decoded weights capped at 4 GiB. The CPU recomputed 0 of 280,063,808 outputs. All four losses matched CPU and the adapters were byte-identical. Both reloaded adapters applied all LoRA updates on Metal.
- **Still missing:** The reasoning channel on the real weights beyond the tool gate's turns (R4.48.13's transitions pass on fixtures; the live measurements are R4.48.12's); task quality.
- **Evidence:** [docs/compat-reports/inkling2-mini-reference-2026-11-22/README.md](compat-reports/inkling2-mini-reference-2026-11-22/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/cross-family-remedy-evidence/tool-protocol-inkling2-mini-ud-q4_k_xl-lab-slice.json](cross-family-remedy-evidence/tool-protocol-inkling2-mini-ud-q4_k_xl-lab-slice.json), [docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md](compat-reports/inkling2-qwen4-metal-2026-12-12/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on linux-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `c713db472dde292f`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-ud-q4_k_xl.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on linux-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `c713db472dde292f`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-ud-q4_k_xl.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `57801880b605`, output sha256 `c713db472dde292f`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-ud-q4_k_xl.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="inkling-2-mini-ud-q8_k_xl"></a>
##### `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`

Text path only. The publisher's Inkling 2 Mini checkpoint bit for bit in llama.cpp's inkling2_loop layout, measured on Runner's float32 reference CPU route: against the publisher's float32 implementation 1.3e-06 mean KL and 100% top-1 on chat, 0.0013 and 99.4% on raw text (gold-logits, 1991 positions each), where llama.cpp on the same file reads 0.0037 and 0.0078.

- **File:** `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file` (sha256 `2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68`, 22,867,452,896 bytes, from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) at revision `45fd08764f2b`).
- **Upstream checkpoint:** thinkingmachines/Inkling-2-Mini at revision `b85c3cfa615f`.
- **Quantization:** the publisher's NVFP4 experts (layers 0 to 19) and MXFP8 as BF16 (20 to 23), BF16 elsewhere: the checkpoint bit for bit (unsloth's Mainline_Support layout).
- **Licence:** `apache-2.0`, as the thinkingmachines/Inkling-2-Mini model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** The publisher's implementation in float32 (transformers pull request 51050 at 6173a2f6, the merged model code, eager attention, through the R4.48 dequantizing store, computed alone on the CPU), gold-logits.py over 1991 positions of each corpus, token-id keyed: raw (gold-corpus-2k) 0.0013 mean KL / 99.40% top-1 / 100% margin-qualified, chat (the R4.48 read's 2000 chat ids) 1.3e-06 / 100% / 100%; llama.cpp 56eea9e4 on the same file 0.0078 / 96.89% / 99.67% and 0.0037 / 98.64% / 99.94%. The file is the publisher's checkpoint bit for bit (R4.48.5 gate (a), 744 tensors), and Runner's forward on it equals the step-1 forward on the publisher's safetensors bit for bit. Tokenizer equal to the publisher's on the whole of gold-corpus-2k (8543 ids); template conformance as R4.48.13 records it. Record: docs/compat-reports/inkling2-mini-reference-2026-11-22/README.md.
- **Context tested:** 4096.
- **Known limitations:** Text GGUF (pair with an `inkling2v` `--mmproj` GGUF for vision). The fast CUDA route is on by default (`RUNNER_INKLING2_CUDA=0` selects CPU). This file passed its CUDA smoke on linux-x86_64-cuda, on an sm_120 GPU (a 24 GB MIG slice). The available windows-x86_64-cuda recording device has 12 GB of device memory and cannot hold either Inkling file; Windows CUDA is checked on generated fixtures, not these real files. Fit may keep expert stacks on the host or select CPU. Speculative decoding and the shared prefix cache are unavailable; a rewind re-prefills. On CUDA builds, LoRA attention updates run on the device and training runs on CPU. The publisher fidelity figures are CPU reference measurements, not CUDA measurements. See MANUAL.md#inkling-2-mini and docs/inkling2-cuda.md. The Metal chat smoke used RUNNER_INKLING2_METAL=1 at 1,024 tokens with float32 K/V on macOS ARM64. All 24 layers used Metal for projections. The CPU handled expert routing. With independent expert routing, the mean absolute logit difference was 1.19e-07 of the logit range (limit 1e-5). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 7.83e-13). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) placed 321 dense float32 matrices on Metal and 48 expert stacks on CPU. Metal ran all 38,152 expert products using a cache of decoded weights capped at 4 GiB. The CPU recomputed 4 of 280,063,808 outputs. All four losses matched CPU and the adapters were byte-identical. Both reloaded adapters applied all LoRA updates on Metal.
- **Still missing:** The reasoning channel on the real weights beyond the tool gate's turns (R4.48.13's transitions pass on fixtures; the live measurements are R4.48.12's); task quality.
- **Evidence:** [docs/compat-reports/inkling2-mini-reference-2026-11-22/README.md](compat-reports/inkling2-mini-reference-2026-11-22/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/cross-family-remedy-evidence/tool-protocol-inkling2-mini-ud-q8_k_xl-lab-slice.json](cross-family-remedy-evidence/tool-protocol-inkling2-mini-ud-q8_k_xl-lab-slice.json), [docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md](compat-reports/inkling2-qwen4-metal-2026-12-12/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on linux-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `45c2a9751c8cce53`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-ud-q8_k_xl.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on linux-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `45c2a9751c8cce53`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-ud-q8_k_xl.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `57801880b605`, output sha256 `45c2a9751c8cce53`, [pin](../tests/compatibility/tier-smoke/inkling-2-mini-ud-q8_k_xl.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### K2-Horizon

#### K2-Horizon-0.9B (IFM)

<a id="k2-horizon-0.9b-q4_k_m"></a>
##### `K2-Horizon-1B-Q4_K_M.gguf`

Text path, IFM's own Q4_K_M of K2-Horizon 0.9B, which fails the fidelity bar: against the BF16 parent computed in float32 it reads 0.108 mean KLD against 0.05 (81.7% top-1, 97.1% margin-qualified, inside its 97%), and 0.098 against its own Q8_0. The Q8_0 is the fidelity file.

- **File:** `K2-Horizon-1B-Q4_K_M.gguf` (sha256 `78bff592aeba235c767c93a0bda5870d5a4a8dca21c2a2d502930dd3078c79f2`, 666,184,064 bytes, from [IFM/K2-Horizon-0.9B-GGUF](https://huggingface.co/IFM/K2-Horizon-0.9B-GGUF) at revision `118965081cf1`).
- **Upstream checkpoint:** IFM/K2-Horizon-0.9B at revision `d50881f4f8dc`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `apache-2.0`, as the IFM/K2-Horizon-0.9B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against IFM's BF16 parent computed in float32 on the CPU (the publisher's own modeling code, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from Metal score files): Q8_0 0.0037 mean KLD / 97.3% top-1 / 100% margin-qualified, Q4_K_M 0.108 / 81.7% / 97.1%; Q4_K_M against Q8_0 from the same score files 0.098 / 83.3%. Tokenizer 0/721 against the publisher's tokenizer.json at d50881f4, template conformance 23/23 in text and tokens against the template the GGUF carries, its 44-case tool-schema torture set byte for byte. Record: docs/compat-reports/k2-horizon-0.9b-reference-2026-10-30/README.md. llama.cpp dde879bc on the CPU against the same reference (token ids): 0.1174 / 82.7% / 96.1%, Runner the closer (Wilcoxon p 0.0017).
- **Context tested:** 4096.
- **Known limitations:** reasoning_effort medium and low are refused (their think blocks are not split from the answer yet); high, the default, and thinking off are served. A tool without a parameters object is refused, as the template refuses it. A required or named tool choice takes the generic JSON envelope on this family. All 28 layers ran on Metal. In the device identity check, the mean absolute logit difference was 1.62e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 142/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 1.13e-05). Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 300/300 positions against the prior Metal run and 245/300 against the publisher's float32 reference. This quantization still falls short of the published fidelity threshold. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 197 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** task quality and the native tool protocol on the real checkpoint (the parser is pinned on fixtures only).
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-macos-arm64-k2-horizon-0.9b-q4_k_m.json](compat-reports/1.7.1-2026-10-30-macos-arm64-k2-horizon-0.9b-q4_k_m.json), [docs/compat-reports/k2-horizon-0.9b-reference-2026-10-30/README.md](compat-reports/k2-horizon-0.9b-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [tests/fixtures/k2-horizon-tool-schemas.json](../tests/fixtures/k2-horizon-tool-schemas.json).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.26.0 on 2026-12-19.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `128cdfebbb63b10f`, [pin](../tests/compatibility/tier-smoke/k2-horizon-0.9b-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `128cdfebbb63b10f`, [pin](../tests/compatibility/tier-smoke/k2-horizon-0.9b-q4_k_m.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `0197d6f87d4d`, output sha256 `128cdfebbb63b10f`, [pin](../tests/compatibility/tier-smoke/k2-horizon-0.9b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="k2-horizon-0.9b-q8_0"></a>
##### `K2-Horizon-1B-Q8_0.gguf`

Text path, IFM's own Q8_0 of K2-Horizon 0.9B, the fidelity file of the publisher's two: against the BF16 parent computed in float32 it reads 0.0037 mean KLD and 97.3% top-1 (300 positions, Metal).

- **File:** `K2-Horizon-1B-Q8_0.gguf` (sha256 `741fb9ad263956c003883cb7caddeb14b4dfb9b4b67b5414ad12967e965dd547`, 1,148,614,016 bytes, from [IFM/K2-Horizon-0.9B-GGUF](https://huggingface.co/IFM/K2-Horizon-0.9B-GGUF) at revision `118965081cf1`).
- **Upstream checkpoint:** IFM/K2-Horizon-0.9B at revision `d50881f4f8dc`.
- **Quantization:** Q8_0 (publisher).
- **Licence:** `apache-2.0`, as the IFM/K2-Horizon-0.9B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against IFM's BF16 parent computed in float32 on the CPU (the publisher's own modeling code, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from Metal score files): Q8_0 0.0037 mean KLD / 97.3% top-1 / 100% margin-qualified, Q4_K_M 0.108 / 81.7% / 97.1%; Q4_K_M against Q8_0 from the same score files 0.098 / 83.3%. Tokenizer 0/721 against the publisher's tokenizer.json at d50881f4, template conformance 23/23 in text and tokens against the template the GGUF carries, its 44-case tool-schema torture set byte for byte. Record: docs/compat-reports/k2-horizon-0.9b-reference-2026-10-30/README.md. llama.cpp dde879bc on the CPU against the same reference (token ids): 0.0064 / 97.0% / 100.0%, Runner the closer (Wilcoxon p 7.3e-30).
- **Context tested:** 4096.
- **Known limitations:** reasoning_effort medium and low are refused (their think blocks are not split from the answer yet); high, the default, and thinking off are served. A tool without a parameters object is refused, as the template refuses it. A required or named tool choice takes the generic JSON envelope on this family. All 28 layers ran on Metal. In the device identity check, the mean absolute logit difference was 1.76e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 6.81e-05). Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 300/300 positions against the prior Metal run and 292/300 against the publisher's float32 reference. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 197 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** task quality and the native tool protocol on the real checkpoint (the parser is pinned on fixtures only). The publisher's Q4_K_M fails the fidelity bar (0.108); it is its own row, with that failure first.
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-macos-arm64-k2-horizon-0.9b-q8_0.json](compat-reports/1.7.1-2026-10-30-macos-arm64-k2-horizon-0.9b-q8_0.json), [docs/compat-reports/k2-horizon-0.9b-reference-2026-10-30/README.md](compat-reports/k2-horizon-0.9b-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [tests/fixtures/k2-horizon-tool-schemas.json](../tests/fixtures/k2-horizon-tool-schemas.json).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.26.0 on 2026-12-19.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `b9af23d3578b00d9`, [pin](../tests/compatibility/tier-smoke/k2-horizon-0.9b-q8_0.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `b9af23d3578b00d9`, [pin](../tests/compatibility/tier-smoke/k2-horizon-0.9b-q8_0.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `1582e15afc35`, output sha256 `b9af23d3578b00d9`, [pin](../tests/compatibility/tier-smoke/k2-horizon-0.9b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### K2-Horizon-7B (IFM)

<a id="k2-horizon-7b-q4_k_m"></a>
##### `K2-Horizon-7B-Q4_K_M.gguf`

Text path, IFM's own Q4_K_M of K2-Horizon 7B, which fails the fidelity bar: against the BF16 parent computed in float32 it reads 0.1225 mean KLD against 0.05 (84.3% top-1, 95.8% margin-qualified against 97%). The Q8_0 is the fidelity file.

- **File:** `K2-Horizon-7B-Q4_K_M.gguf` (sha256 `eb89c15a0ae9712be2ee462bf43802de14200f20f93b73da6eb68c2ebdd28e4e`, 5,592,217,984 bytes, from [IFM/K2-Horizon-7B-GGUF](https://huggingface.co/IFM/K2-Horizon-7B-GGUF) at revision `7a75dbda05e3`).
- **Upstream checkpoint:** IFM/K2-Horizon-7B at revision `4622f94a6632`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `apache-2.0`, as the IFM/K2-Horizon-7B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against IFM's BF16 parent computed in float32 on the lab CPU lane (the publisher's own modeling code, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, BOS native, the Runner sides from CPU score files at 5cc154e2): Q8_0 0.0159 mean KLD / 95.0% top-1 / 100% margin-qualified, Q4_K_M 0.1225 / 84.3% / 95.8%. Tokenizer 0/721 against the publisher's tokenizer.json at 4622f94a, template conformance as the 0.9B's (the same template). Record: docs/compat-reports/k2-horizon-7b-reference-2026-10-30/README.md. llama.cpp dde879bc on the CPU against the same reference (token ids): 0.1284 / 82.7% / 95.3%, Runner the closer (Wilcoxon p 2e-08).
- **Context tested:** 4096.
- **Known limitations:** Metal supports all four RMSNorm groups. CUDA builds use CPU inference on this file. reasoning_effort medium and low are refused (their think blocks are not split from the answer yet); high, the default, and thinking off are served. A tool without a parameters object is refused, as the template refuses it. A required or named tool choice takes the generic JSON envelope on this family. All 36 layers ran on Metal. In the device identity check, the mean absolute logit difference was 3e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 142/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 2.22e-06). Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 300/300 positions against the prior CPU run and 253/300 against the publisher's float32 reference. This quantization still falls short of the published fidelity threshold. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 253 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** Task quality and the native tool protocol on the real checkpoint.
- **Evidence:** [docs/compat-reports/k2-horizon-7b-reference-2026-10-30/README.md](compat-reports/k2-horizon-7b-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `537c65d7aee2a58d`, [pin](../tests/compatibility/tier-smoke/k2-horizon-7b-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): The 7B's grouped RMSNorm (4 groups) has no GPU form (the GPU backends implement full-width RMSNorm only); the file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `9ccbfde71a0f`, output sha256 `537c65d7aee2a58d`, [pin](../tests/compatibility/tier-smoke/k2-horizon-7b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="k2-horizon-7b-q8_0"></a>
##### `K2-Horizon-7B-Q8_0.gguf`

Text path, IFM's own Q8_0 of K2-Horizon 7B, the fidelity file of the publisher's two: against the BF16 parent computed in float32 it reads 0.0159 mean KLD and 95.0% top-1 (300 positions, CPU).

- **File:** `K2-Horizon-7B-Q8_0.gguf` (sha256 `5a98a289aba5c8c99ef05c9261287f19e8f586fd679bab45b632eb86b47809bf`, 9,573,964,160 bytes, from [IFM/K2-Horizon-7B-GGUF](https://huggingface.co/IFM/K2-Horizon-7B-GGUF) at revision `7a75dbda05e3`).
- **Upstream checkpoint:** IFM/K2-Horizon-7B at revision `4622f94a6632`.
- **Quantization:** Q8_0 (publisher).
- **Licence:** `apache-2.0`, as the IFM/K2-Horizon-7B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against IFM's BF16 parent computed in float32 on the lab CPU lane (the publisher's own modeling code, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, BOS native, the Runner sides from CPU score files at 5cc154e2): Q8_0 0.0159 mean KLD / 95.0% top-1 / 100% margin-qualified, Q4_K_M 0.1225 / 84.3% / 95.8%. Tokenizer 0/721 against the publisher's tokenizer.json at 4622f94a, template conformance as the 0.9B's (the same template). Record: docs/compat-reports/k2-horizon-7b-reference-2026-10-30/README.md. llama.cpp dde879bc on the CPU against the same reference (token ids): 0.0176 / 93.7% / 100.0%, Runner the closer (Wilcoxon p 1.6e-05).
- **Context tested:** 4096.
- **Known limitations:** Metal supports all four RMSNorm groups. CUDA builds use CPU inference on this file. reasoning_effort medium and low are refused (their think blocks are not split from the answer yet); high, the default, and thinking off are served. A tool without a parameters object is refused, as the template refuses it. A required or named tool choice takes the generic JSON envelope on this family. All 36 layers ran on Metal. In the device identity check, the mean absolute logit difference was 2.05e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 0.00014). Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 300/300 positions against the prior CPU run and 285/300 against the publisher's float32 reference. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 253 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** Task quality and the native tool protocol on the real checkpoint.
- **Evidence:** [docs/compat-reports/k2-horizon-7b-reference-2026-10-30/README.md](compat-reports/k2-horizon-7b-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `e9b3df046270dbf7`, [pin](../tests/compatibility/tier-smoke/k2-horizon-7b-q8_0.windows-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): The 7B's grouped RMSNorm (4 groups) has no GPU form (the GPU backends implement full-width RMSNorm only); the file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `19ef70d4de0e`, output sha256 `e9b3df046270dbf7`, [pin](../tests/compatibility/tier-smoke/k2-horizon-7b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### LFM2.5

#### LFM2.5-1.2B-Instruct (LiquidAI)

<a id="lfm2.5-1.2b-instruct-q4_k_m"></a>
##### `LFM2.5-1.2B-Instruct-Q4_K_M.gguf`

Text path, LiquidAI's own Q4_K_M of LFM2.5-1.2B-Instruct, which fails the fidelity bar: against the BF16 parent computed in float32 it reads 0.115 mean KLD against 0.05 (85.7% top-1, 94.7% margin-qualified against 97%), and llama.cpp on the same file reads 0.119, so the gap is the file's quantization. The Q8_0 is the fidelity file.

- **File:** `LFM2.5-1.2B-Instruct-Q4_K_M.gguf` (sha256 `b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5`, 730,895,168 bytes, from [LiquidAI/LFM2.5-1.2B-Instruct-GGUF](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF) at revision `8ed288026e23`).
- **Upstream checkpoint:** LiquidAI/LFM2.5-1.2B-Instruct at revision `0f604ada3f76`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `lfm1.0`, as the LiquidAI/LFM2.5-1.2B-Instruct model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against LiquidAI's BF16 parent computed in float32 on the CPU (transformers 5.22, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from CPU score files at d66f0f7a, the pre-rebase form of 67e75e8e): Q8_0 0.0042 mean KLD / 99.0% top-1 / 100% margin-qualified, Q4_K_M 0.115 / 85.7% / 94.7%; llama.cpp (3bb63cb) on the same Q4_K_M against the same reference 0.119 / 84.3%. Tokenizer 0/721 against the publisher's tokenizer.json at 0f604ada, template conformance 23/23 in text and tokens against the publisher's chat_template.jinja. Record: docs/compat-reports/lfm2.5-reference-2026-10-30/README.md.
- **Context tested:** 4096.
- **Known limitations:** CUDA builds run this file on CPU. A required or named tool choice takes the generic JSON envelope on this family. Licence: LFM Open License v1.0, which limits commercial use to entities with under US$10M annual revenue; the limit binds whoever runs the model. Automatic placement uses Metal. All 16 layers ran on Metal with `--gpu 99`. In the device identity check, the mean absolute logit difference was 7.95e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 0.000123). Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 300/300 positions against the prior CPU run and 257/300 against the publisher's float32 reference. This quantization still falls short of the published fidelity threshold. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 93 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal with `--gpu 99`.
- **Still missing:** Task quality and the native Python-call tool protocol on the real checkpoint (the parser is pinned on fixtures only). The publisher's QAD-Q4_0 fails the bar too (0.128) and is not a row.
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-1.2b-instruct-q4_k_m.json](compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-1.2b-instruct-q4_k_m.json), [docs/compat-reports/lfm2.5-reference-2026-10-30/README.md](compat-reports/lfm2.5-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on macos-arm64-metal, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `3bb0f080e0b57ed8`, [pin](../tests/compatibility/tier-smoke/lfm2.5-1.2b-instruct-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): lfm2 (short-convolution layers interleaved with GQA attention) has no validated CUDA path; CUDA refuses it by name and the file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `6d2f4b5502e6`, output sha256 `3bb0f080e0b57ed8`, [pin](../tests/compatibility/tier-smoke/lfm2.5-1.2b-instruct-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="lfm2.5-1.2b-instruct-q8_0"></a>
##### `LFM2.5-1.2B-Instruct-Q8_0.gguf`

Text path, LiquidAI's own Q8_0 of LFM2.5-1.2B-Instruct, the fidelity file of the publisher's two: against the BF16 parent computed in float32 it reads 0.0042 mean KLD and 99.0% top-1 (300 positions, CPU).

- **File:** `LFM2.5-1.2B-Instruct-Q8_0.gguf` (sha256 `f6b981dcb86917fa463f78a362320bd5e2dc45445df147287eedb85e5a30d26a`, 1,246,253,888 bytes, from [LiquidAI/LFM2.5-1.2B-Instruct-GGUF](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF) at revision `8ed288026e23`).
- **Upstream checkpoint:** LiquidAI/LFM2.5-1.2B-Instruct at revision `0f604ada3f76`.
- **Quantization:** Q8_0 (publisher).
- **Licence:** `lfm1.0`, as the LiquidAI/LFM2.5-1.2B-Instruct model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against LiquidAI's BF16 parent computed in float32 on the CPU (transformers 5.22, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from CPU score files at d66f0f7a, the pre-rebase form of 67e75e8e): Q8_0 0.0042 mean KLD / 99.0% top-1 / 100% margin-qualified, Q4_K_M 0.115 / 85.7% / 94.7%; llama.cpp (3bb63cb) on the same Q4_K_M against the same reference 0.119 / 84.3%. Tokenizer 0/721 against the publisher's tokenizer.json at 0f604ada, template conformance 23/23 in text and tokens against the publisher's chat_template.jinja. Record: docs/compat-reports/lfm2.5-reference-2026-10-30/README.md.
- **Context tested:** 4096.
- **Known limitations:** CUDA builds run this file on CPU. A required or named tool choice takes the generic JSON envelope on this family. Licence: LFM Open License v1.0, which limits commercial use to entities with under US$10M annual revenue; the limit binds whoever runs the model. Automatic placement uses the CPU. Request all layers with `--gpu 99` for Metal. All 16 layers ran on Metal with `--gpu 99`. In the device identity check, the mean absolute logit difference was 1e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 5.71e-05). Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 300/300 positions against the prior CPU run and 297/300 against the publisher's float32 reference. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 93 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal with `--gpu 99`.
- **Still missing:** Task quality and the native Python-call tool protocol on the real checkpoint (the parser is pinned on fixtures only).
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-1.2b-instruct-q8_0.json](compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-1.2b-instruct-q8_0.json), [docs/compat-reports/lfm2.5-reference-2026-10-30/README.md](compat-reports/lfm2.5-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on macos-arm64-metal, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `587d226ab6e1654f`, [pin](../tests/compatibility/tier-smoke/lfm2.5-1.2b-instruct-q8_0.windows-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): lfm2 (short-convolution layers interleaved with GQA attention) has no validated CUDA path; CUDA refuses it by name and the file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `0354ed732d1e`, output sha256 `587d226ab6e1654f`, [pin](../tests/compatibility/tier-smoke/lfm2.5-1.2b-instruct-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### LFM2.5-24B-A2B (LiquidAI)

<a id="lfm2.5-24b-a2b-q4_k_m"></a>
##### `LFM2.5-24B-A2B-Q4_K_M.gguf`

Text path, LiquidAI's own Q4_K_M of LFM2.5-24B-A2B, which fails the fidelity bar: against the BF16 parent with float32 arithmetic it reads 0.144 mean KLD against 0.05 (84.0% top-1, 90.5% margin-qualified against 97%). The publisher's Q8_0 is the fidelity file (0.0297, 99.1% margin-qualified).

- **File:** `LFM2.5-24B-A2B-Q4_K_M.gguf` (sha256 `d3334405b96228eb9908cdebb5c6194908f2da64282bda852afc3a3910c64e7d`, 14,526,258,464 bytes, from [LiquidAI/LFM2.5-24B-A2B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) at revision `d790f1111669`).
- **Upstream checkpoint:** LiquidAI/LFM2.5-24B-A2B at revision `3fcfdbfa1a1b`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `lfm1.0`, as the LiquidAI/LFM2.5-24B-A2B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** This file: publisher tokenizer agreement (0 of 721 corpus strings, 0 of the gold corpus's 107 passages and 0 vocabulary entries differ from the 24B's tokenizer.json at 3fcfdbfa, byte-identical to the 8B-A1B's), template conformance 32 of 32 in text and tokens against its chat_template.jinja, and a chat answer at temperature 0 on the lab CPU lane with the GPU hidden. Both publisher quantizations against LiquidAI's BF16 parent with float32 arithmetic cast at use per decoder block on the lab CPU lane (transformers 5.16.1, gold-logits.py --upcast-at-use, 40 blocks, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files at 025fd5ce): Q8_0 0.0297 mean KLD / 91.3% top-1 / 99.1% margin-qualified, Q4_K_M 0.144 / 84.0% / 90.5%. The shared lfm2moe path was cleared on the 8B-A1B (Runner on its BF16 GGUF 0.0078), so no file-or-engine check is repeated here. The lfm2moe arithmetic is also checked against transformers' float32 on a converted random model (docs/compat-reports/lfm2.5-reference-2026-10-30/README.md). Record: docs/compat-reports/lfm2.5-24b-a2b-reference-2026-10-30/README.md.
- **Context tested:** 4096.
- **Known limitations:** CUDA builds run this file on CPU. The model thinks on every turn: its generation prompt opens the thought whatever enable_thinking says. A required or named tool choice takes the generic JSON envelope on this family. Licence: LFM Open License v1.0, which limits commercial use to entities with under US$10M annual revenue; the limit binds whoever runs the model. Automatic placement uses the CPU. Request all layers with `--gpu 99` for Metal. All 40 layers ran on Metal with `--gpu 99`. All 38 expert layers ran on device. With CPU routing fixed, the mean absolute logit difference was 1.8e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 138/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 0.0163). Disabling matrix tiling (`RUNNER_METAL_MM=0`) restored 143/143 batched matches. Across 4,495 single-row predictions, 4,466 matched CPU exactly and every other choice was within 0.5 nats. The Metal chat reply matched a fresh CPU run byte for byte and differed from the saved Linux CPU reply. Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 298/300 positions against the prior CPU run and 252/300 against the publisher's float32 reference. This quantization still falls short of the published fidelity threshold. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 2734 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal with `--gpu 99`.
- **Still missing:** Task quality and the native Python-call tool protocol on the real checkpoint. The Q8_0 and the BF16 GGUF are not rows.
- **Evidence:** [docs/compat-reports/lfm2.5-24b-a2b-reference-2026-10-30/README.md](compat-reports/lfm2.5-24b-a2b-reference-2026-10-30/README.md), [docs/compat-reports/lfm2.5-reference-2026-10-30/README.md](compat-reports/lfm2.5-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.8.0 on 2026-10-30.
- **CPU:** ✅ v1.8.0 2026-10-30 on linux-x86_64-cuda at commit `025fd5ce6efc`, output sha256 `4d889e0320a92128`, [pin](../tests/compatibility/tier-smoke/lfm2.5-24b-a2b-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): lfm2moe (short-convolution layers interleaved with GQA attention, routed experts) has no validated CUDA path; CUDA refuses it by name and the file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `26095cfdff61`, output sha256 `3c046267514998e0`, [pin](../tests/compatibility/tier-smoke/lfm2.5-24b-a2b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### LFM2.5-350M (LiquidAI)

<a id="lfm2.5-350m-q4_k_m"></a>
##### `LFM2.5-350M-Q4_K_M.gguf`

Text path, LiquidAI's own Q4_K_M of LFM2.5-350M, which fails the fidelity bar: against the BF16 parent computed in float32 it reads 0.874 mean KLD against 0.05 (54.3% top-1, 61.9% margin-qualified against 97%), and llama.cpp on the same file reads 0.924, so the gap is the file's quantization. The Q8_0 is the fidelity file.

- **File:** `LFM2.5-350M-Q4_K_M.gguf` (sha256 `7e6f72643caafc9a68256686638c4d7916f2cec76d1df478d4c3ddcd95a6aed4`, 229,312,224 bytes, from [LiquidAI/LFM2.5-350M-GGUF](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF) at revision `657e078c9408`).
- **Upstream checkpoint:** LiquidAI/LFM2.5-350M at revision `9e6c6ccf47cd`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `lfm1.0`, as the LiquidAI/LFM2.5-350M model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against LiquidAI's BF16 parent computed in float32 on the CPU (transformers 5.22, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from CPU score files at d66f0f7a, the pre-rebase form of 67e75e8e): Q8_0 0.0081 mean KLD / 95.3% top-1 / 100% margin-qualified, Q4_K_M 0.874 / 54.3% / 61.9%; llama.cpp (3bb63cb) on the same Q4_K_M against the same reference 0.924 / 53.0%. Tokenizer 0/721 against the publisher's tokenizer.json, template conformance 23/23 in text and tokens against the publisher's chat_template.jinja (the 350M's is byte-identical to the 1.2B-Instruct's). Record: docs/compat-reports/lfm2.5-reference-2026-10-30/README.md.
- **Context tested:** 4096.
- **Known limitations:** Runner 1.22.0 drops the tokens "python" (id 64014) and "Mathias" (id 64011) from this file's output, and JSON mode and JSON schemas cannot produce them: LiquidAI's GGUF types both as control tokens, where the publisher's tokenizer.json has them as ordinary tokens. Releases after 1.22.0 repair this at load (R4.50.13): Runner retypes both as user-defined tokens and names them in a load line; RUNNER_TOK_REPAIR=0 keeps the file's types. Asked for the planet closest to the Sun it answers Earth, where the Q8_0 answers Mercury: the quantization's error reaches facts. CUDA builds run this file on CPU. A required or named tool choice takes the generic JSON envelope on this family. Licence: LFM Open License v1.0, which limits commercial use to entities with under US$10M annual revenue; the limit binds whoever runs the model. Automatic placement uses Metal. All 16 layers ran on Metal with `--gpu 99`. In the device identity check, the mean absolute logit difference was 1.77e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 142/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 8.81e-05). Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 300/300 positions against the prior CPU run and 163/300 against the publisher's float32 reference. This quantization still falls short of the published fidelity threshold. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 93 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal with `--gpu 99`.
- **Still missing:** Task quality and the native Python-call tool protocol on the real checkpoint (the parser is pinned on fixtures only). The publisher's QAD-Q4_0 fails the bar too (0.483) and is not a row.
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-350m-q4_k_m.json](compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-350m-q4_k_m.json), [docs/compat-reports/lfm2.5-reference-2026-10-30/README.md](compat-reports/lfm2.5-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on macos-arm64-metal, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `a3dd7b514a3e7cb8`, [pin](../tests/compatibility/tier-smoke/lfm2.5-350m-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): lfm2 (short-convolution layers interleaved with GQA attention) has no validated CUDA path; CUDA refuses it by name and the file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `3673d39db4f2`, output sha256 `a3dd7b514a3e7cb8`, [pin](../tests/compatibility/tier-smoke/lfm2.5-350m-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="lfm2.5-350m-q8_0"></a>
##### `LFM2.5-350M-Q8_0.gguf`

Text path, LiquidAI's own Q8_0 of LFM2.5-350M, the fidelity file of the publisher's two: against the BF16 parent computed in float32 it reads 0.0081 mean KLD and 95.3% top-1 (300 positions, CPU).

- **File:** `LFM2.5-350M-Q8_0.gguf` (sha256 `be036a757295e550098b85e13f6af2735d0fa73b41e1156a40c7d8e8e32a5766`, 379,217,632 bytes, from [LiquidAI/LFM2.5-350M-GGUF](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF) at revision `657e078c9408`).
- **Upstream checkpoint:** LiquidAI/LFM2.5-350M at revision `9e6c6ccf47cd`.
- **Quantization:** Q8_0 (publisher).
- **Licence:** `lfm1.0`, as the LiquidAI/LFM2.5-350M model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against LiquidAI's BF16 parent computed in float32 on the CPU (transformers 5.22, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from CPU score files at d66f0f7a, the pre-rebase form of 67e75e8e): Q8_0 0.0081 mean KLD / 95.3% top-1 / 100% margin-qualified, Q4_K_M 0.874 / 54.3% / 61.9%; llama.cpp (3bb63cb) on the same Q4_K_M against the same reference 0.924 / 53.0%. Tokenizer 0/721 against the publisher's tokenizer.json, template conformance 23/23 in text and tokens against the publisher's chat_template.jinja (the 350M's is byte-identical to the 1.2B-Instruct's). Record: docs/compat-reports/lfm2.5-reference-2026-10-30/README.md.
- **Context tested:** 4096.
- **Known limitations:** Runner 1.22.0 drops the tokens "python" (id 64014) and "Mathias" (id 64011) from this file's output, and JSON mode and JSON schemas cannot produce them: LiquidAI's GGUF types both as control tokens, where the publisher's tokenizer.json has them as ordinary tokens. Releases after 1.22.0 repair this at load (R4.50.13): Runner retypes both as user-defined tokens and names them in a load line; RUNNER_TOK_REPAIR=0 keeps the file's types. CUDA builds run this file on CPU. A required or named tool choice takes the generic JSON envelope on this family. Licence: LFM Open License v1.0, which limits commercial use to entities with under US$10M annual revenue; the limit binds whoever runs the model. Automatic placement uses the CPU. Request all layers with `--gpu 99` for Metal. All 16 layers ran on Metal with `--gpu 99`. In the device identity check, the mean absolute logit difference was 1.36e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 143/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 0.000286). Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 300/300 positions against the prior CPU run and 286/300 against the publisher's float32 reference. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 93 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal with `--gpu 99`.
- **Still missing:** Task quality and the native Python-call tool protocol on the real checkpoint (the parser is pinned on fixtures only).
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-350m-q8_0.json](compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-350m-q8_0.json), [docs/compat-reports/lfm2.5-reference-2026-10-30/README.md](compat-reports/lfm2.5-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on macos-arm64-metal, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `a3dd7b514a3e7cb8`, [pin](../tests/compatibility/tier-smoke/lfm2.5-350m-q8_0.windows-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): lfm2 (short-convolution layers interleaved with GQA attention) has no validated CUDA path; CUDA refuses it by name and the file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `f8f84d6b57b3`, output sha256 `a3dd7b514a3e7cb8`, [pin](../tests/compatibility/tier-smoke/lfm2.5-350m-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### LFM2.5-8B-A1B (LiquidAI)

<a id="lfm2.5-8b-a1b-q4_k_m"></a>
##### `LFM2.5-8B-A1B-Q4_K_M.gguf`

Text path, LiquidAI's own Q4_K_M of LFM2.5-8B-A1B, which fails the fidelity bar by far: against the BF16 parent computed in float32 it reads 0.237 mean KLD against 0.05 (75.3% top-1, 85.4% margin-qualified against 97%). The publisher's Q8_0 is the fidelity file, narrowly (0.0443, 97.6% margin-qualified); its gap is the file's quantization: Runner on the publisher's BF16 GGUF reads 0.0078, and llama.cpp on the same Q8_0 0.0572 (96.7%, outside the bar).

- **File:** `LFM2.5-8B-A1B-Q4_K_M.gguf` (sha256 `4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0`, 5,155,564,768 bytes, from [LiquidAI/LFM2.5-8B-A1B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) at revision `49c148317070`).
- **Upstream checkpoint:** LiquidAI/LFM2.5-8B-A1B at revision `5dd22602c2e9`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `lfm1.0`, as the LiquidAI/LFM2.5-8B-A1B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** This file: load, publisher tokenizer agreement (0 of 721 corpus strings, 0 of the gold corpus's 107 passages and 0 of its vocabulary entries differ from tokenizer.json at 5dd22602 with runner #479 and #482), template conformance in text and tokens against the template the GGUF carries, and a chat answer at temperature 0 on the Metal laptop's CPU. Both publisher quantizations against LiquidAI's BF16 parent computed in float32 on the lab CPU lane (transformers 5.16.1, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files at bee195dd): Q8_0 0.0443 mean KLD / 93.7% top-1 / 97.6% margin-qualified, Q4_K_M 0.237 / 75.3% / 85.4%. File or engine, against the same gold: Runner on the publisher's BF16 GGUF 0.0078 / 97.3% / 100%, llama.cpp (36a0e2f) on the same Q8_0 0.0572 / 90.0% / 96.7%. The lfm2moe arithmetic is also checked against transformers' float32 on a converted random model (docs/compat-reports/lfm2.5-reference-2026-10-30/README.md). Record: docs/compat-reports/lfm2.5-8b-a1b-reference-2026-10-30/README.md.
- **Context tested:** 4096.
- **Known limitations:** CUDA builds run this file on CPU. A required or named tool choice takes the generic JSON envelope on this family. Licence: LFM Open License v1.0, which limits commercial use to entities with under US$10M annual revenue; the limit binds whoever runs the model. Automatic placement uses the CPU. Request all layers with `--gpu 99` for Metal. All 24 layers ran on Metal with `--gpu 99`. All 22 expert layers ran on device. With CPU routing fixed, the mean absolute logit difference was 2.26e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token at 143/143 positions in single-row scoring and 141/143 in batched scoring (`RUNNER_SCORE_CHUNKED=1`, mean top-20 KLD 0.00939). With `RUNNER_METAL_MM=0`, all 143 batched choices matched. Across 4,495 single-row predictions, 4,482 matched CPU exactly and one fell outside 0.5 nats. Replaying CPU expert choices restored that prediction. On a longer batched run, 1,276/1,279 choices were within 0.5 nats with independent routing and all 1,279 with replay. Across the 300 archived reference positions, Metal matched the top token by decoded spelling at 300/300 positions against the prior CPU run and 226/300 against the publisher's float32 reference. This quantization still falls short of the published fidelity threshold. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 1106 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal with `--gpu 99`.
- **Still missing:** Task quality and the native Python-call tool protocol on the real checkpoint (the raw-string parser is pinned on fixtures only). The Q8_0 and the BF16 GGUF are not rows.
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-8b-a1b-q4_k_m.json](compat-reports/1.7.1-2026-10-30-macos-arm64-lfm2.5-8b-a1b-q4_k_m.json), [docs/compat-reports/lfm2.5-8b-a1b-reference-2026-10-30/README.md](compat-reports/lfm2.5-8b-a1b-reference-2026-10-30/README.md), [docs/compat-reports/lfm2.5-reference-2026-10-30/README.md](compat-reports/lfm2.5-reference-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on macos-arm64-metal, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on macos-arm64-metal at commit `a616bb8ecbea`, output sha256 `ccd198d40f5a19d5`, [pin](../tests/compatibility/tier-smoke/lfm2.5-8b-a1b-q4_k_m.macos-arm64-metal.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): lfm2moe (short-convolution layers interleaved with GQA attention, routed experts) has no validated CUDA path; CUDA refuses it by name and the file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `a6ee96444d19`, output sha256 `ccd198d40f5a19d5`, [pin](../tests/compatibility/tier-smoke/lfm2.5-8b-a1b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Mellum2.1

#### Mellum2.1-12B-A2.5B-Thinking (JetBrains)

<a id="mellum2.1-12b-a2.5b-thinking-q4_k_m"></a>
##### `Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf`

Text path, JetBrains' own Q4_K_M. Publisher Q4_K_M against the publisher's BF16 parent: mean KLD 0.128, top-1 85.7% (Runner), 0.131 / 85.9% (llama.cpp); the file fails the 0.05 bar on both engines and the gap grows with depth. Against the publisher Q8_0 it fails the quant bar too (mean KLD 0.131, top-1 80.0%, 400 positions). The publisher's Q8_0 (12.9 GB, Runner vs the parent 0.0187 / 94.3%) passes, and so does bartowski's Q5_K_S (8.96 GB, 0.0289 / 98.33% margin-qualified, 2026-11-04, the row below); the publisher's MXFP4_MOE file is untested.

- **File:** `Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf` (sha256 `ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755`, 8,071,295,264 bytes, from [JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF) at revision `4159d684ffdb`).
- **Upstream checkpoint:** JetBrains/Mellum2.1-12B-A2.5B-Thinking at revision `92ddae9fc766`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `apache-2.0`, as the JetBrains/Mellum2.1-12B-A2.5B-Thinking model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** This file against the BF16 parent computed in float32 (transformers' own mellum code, 300 positions to 7,420 tokens, token-id keyed): Runner 0.1282 mean KLD / 85.7% top-1 / 93.7% margin-qualified, llama.cpp b11748 0.1305 / 85.9% / 94.0% (298 scored), about 0.08 in words 0-750 and 0.16 past 2,000; Runner vs llama.cpp on this file 0.0177. Q8_0 against the parent: Runner 0.0187 / 94.3% / 100%, llama.cpp 0.0234 / 93.6% / 100%. Q4_K_M vs Q8_0 bar FAIL (400 positions, 0.131, 80.0%); tokenizer 0/721, template 23/23, a needle retrieved at 3,568 tokens. Record: shade research/evaluation/mellum-parity-2026-10-29 (README.md, reference/README.md, windows-q4/README.md).
- **Context tested:** not recorded.
- **Known limitations:** No fidelity claim for Q4_K_M: it fails the 0.05 bar against the BF16 parent on both engines, and the gap is the file, not the engine. The passing files are the publisher's Q8_0 (12.9 GB) and bartowski's Q5_K_S (8.96 GB, a third-party file, its own row); the publisher's MXFP4_MOE file is untested. CUDA MoE on the scalar route; tensor-core and grouped routes not measured for this family. The 8.07 GB file does not load resident on an 8 GB machine, and on an 8 GB card it runs as a layer split. All 28 expert layers ran on Metal, including the 14 layers with Q5_0 expert output weights. With CPU routing fixed, the mean absolute logit difference was 3.83e-05 of the logit range (limit 0.001). With independent routing on `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 4474/4,509 predictions. 4,509 were within 0.5 nats (mean top-20 KLD 0.00104). After the 1,024-token sliding window, 3,485/3,485 were within 0.5 nats. Batched scoring (`RUNNER_SCORE_CHUNKED=1`) matched 141/143 top tokens exactly (mean top-20 KLD 0.00477). Grouped and ungrouped expert execution on Metal agreed on all 24 test predictions. The chat reply matched the saved CPU and CUDA replies byte for byte. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 2466 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The Q8_0 cells (12.9 GB is not servable on the Windows CUDA host's 16 GB beside its other work).
- **Evidence:** [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/1.7.0-2026-10-29-windows-x86_64-mellum2.1-12b-a2.5b-thinking-q4_k_m.json](compat-reports/1.7.0-2026-10-29-windows-x86_64-mellum2.1-12b-a2.5b-thinking-q4_k_m.json), [docs/compat-reports/cpu_cuda/mellum2.1-12b-a2.5b-thinking-q4_k_m.json](compat-reports/cpu_cuda/mellum2.1-12b-a2.5b-thinking-q4_k_m.json).
- **Validation run:** on windows-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `d419bee5d375409e`, [pin](../tests/compatibility/tier-smoke/mellum2.1-12b-a2.5b-thinking-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `d419bee5d375409e`, [pin](../tests/compatibility/tier-smoke/mellum2.1-12b-a2.5b-thinking-q4_k_m.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `14819d357356`, output sha256 `d419bee5d375409e`, [pin](../tests/compatibility/tier-smoke/mellum2.1-12b-a2.5b-thinking-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="mellum2.1-12b-a2.5b-thinking-q5_k_s"></a>
##### `Mellum2.1-12B-A2.5B-Thinking-Q5_K_S.gguf`

Text path, a third party's Q5_K_S (bartowski, with an importance matrix), the smallest Mellum 2.1 file measured to pass the bar: against the publisher's BF16 parent computed in float32 it reads 0.0289 mean KLD and 98.33% margin-qualified top-1 (plain top-1 93.0%, worst position 0.476, its first 750 positions at 0.0497, 300 positions), where the publisher's own Q4_K_M reads 0.1172 / 92.89%. 8.96 GB: a 16 GB Apple Silicon machine or a 12 GB card, not an 8 GB one. Not the publisher's file: its bytes are pinned by sha256 and repository revision.

- **File:** `Mellum2.1-12B-A2.5B-Thinking-Q5_K_S.gguf` (sha256 `9fe81c18e6628a918757a356614abb4590b5c415a8281272fae3298eafb678c1`, 8,963,422,944 bytes, from [bartowski/Mellum2.1-12B-A2.5B-Thinking-GGUF](https://huggingface.co/bartowski/Mellum2.1-12B-A2.5B-Thinking-GGUF) at revision `355e97042763`).
- **Upstream checkpoint:** JetBrains/Mellum2.1-12B-A2.5B-Thinking at revision `92ddae9fc766`.
- **Quantization:** Q5_K_S (bartowski, importance matrix calibration-v6): expert gate and up Q5_K, expert down Q5_1, attention, embeddings and output Q8_0 (eleven middle-layer attn_q at Q6_K or Q5_K), routers F32.
- **Licence:** `apache-2.0`, as the JetBrains/Mellum2.1-12B-A2.5B-Thinking model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** This file against the BF16 parent computed in float32 (transformers' own mellum code, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, positions 8 to 4,493, token-id keyed, no special prefix; Runner main 7567c948 on the Linux CUDA host's MIG slice): 0.0289 mean KLD / 93.0% top-1 / 98.33% margin-qualified top-1 of 239, median 0.0126, worst position 0.476; by depth 0.0497 (8 to 749), 0.0282 (750 to 1,999), 0.0230 (2,000 to 4,493). In the same window the publisher's Q4_K_M reads 0.1172 / 88.67% / 92.89%, bartowski's own Q4_K_M (8.82 GB) 0.0533 / 92.33% / 97.07% (fails the KLD half by 0.0033), Ninnix96's Q5K-Q5_0 (8.98 GB) 0.0376 / 90.67% / 97.49% (passes), and the BF16 parent GGUF 0.0025 / 99.0% / 100%. The header declares general.license apache-2.0, architecture mellum, 28 blocks, 64 experts, 8 used; sha256 checked against the Hub's LFS record. Record: docs/compat-reports/mellum2.1-q5-band-2026-11-04/README.md.
- **Context tested:** not recorded.
- **Known limitations:** A third party's file, not the publisher's: the pin is the sha256 and the repository revision, and the file can leave the Hub without notice. Plain top-1 93.0%; the first 750 positions sit at the bar's edge (0.0497). One window over one corpus, no benchmark claim, no speed row. The tool protocol's live gate has not run on this file (template conformance is the family's, 23/23). CUDA MoE on the scalar route; tensor-core and grouped routes not measured for this family. 8.96 GB does not load resident on an 8 GB machine; on an 8 GB card it runs as a layer split. All 28 expert layers ran on Metal, including the 28 layers with Q5_1 expert output weights. With CPU routing fixed, the mean absolute logit difference was 5.65e-05 of the logit range (limit 0.001). With independent routing on `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 4473/4,509 predictions. 4,509 were within 0.5 nats (mean top-20 KLD 0.000907). After the 1,024-token sliding window, 3,485/3,485 were within 0.5 nats. Batched scoring (`RUNNER_SCORE_CHUNKED=1`) matched 142/143 top tokens exactly (mean top-20 KLD 0.00264). Grouped and ungrouped expert execution on Metal agreed on all 24 test predictions. The chat reply matched the saved CPU and CUDA replies byte for byte. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 2457 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The Windows CUDA host's cells; the CPU-vs-CUDA check and the live tool gate on this file; an llama.cpp column in the same window.
- **Evidence:** [docs/compat-reports/mellum2.1-q5-band-2026-11-04/README.md](compat-reports/mellum2.1-q5-band-2026-11-04/README.md), [docs/compat-reports/cpu_cuda/mellum2.1-12b-a2.5b-thinking-q4_k_m.json](compat-reports/cpu_cuda/mellum2.1-12b-a2.5b-thinking-q4_k_m.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.12.0 on 2026-11-04.
- **CPU:** ✅ v1.12.0 2026-11-04 on linux-x86_64-cuda at commit `253f1342dd8f`, output sha256 `e3eeabfa48cf4a6f`, [pin](../tests/compatibility/tier-smoke/mellum2.1-12b-a2.5b-thinking-q5_k_s.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.12.0 2026-11-04 on linux-x86_64-cuda at commit `5019687ca8d0`, output sha256 `e3eeabfa48cf4a6f`, [pin](../tests/compatibility/tier-smoke/mellum2.1-12b-a2.5b-thinking-q5_k_s.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `38af9ad4355c`, output sha256 `e3eeabfa48cf4a6f`, [pin](../tests/compatibility/tier-smoke/mellum2.1-12b-a2.5b-thinking-q5_k_s.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="mellum2.1-12b-a2.5b-thinking-selective-q8_0-expq5_k"></a>
##### `Mellum2.1-12B-A2.5B-Thinking-selective-q8_0-expq5_k.gguf`

Text path, the project's own rewrite of JetBrains' BF16 parent, published by the project: Runner's --rewrite with a type plan (Q8_0 throughout, the expert gate and up projections Q5_K, the 896-wide expert down projections Q5_1, routers kept). Against the publisher's BF16 parent computed in float32 it reads 0.0293 mean KLD and 98.74% margin-qualified top-1 (plain top-1 94.0%, its first 750 positions at 0.0419, 300 positions), beside bartowski's Q5_K_S at 0.0289 / 98.33%. 8.99 GB: a 16 GB Apple Silicon machine or a 12 GB card, not an 8 GB one.

- **File:** `Mellum2.1-12B-A2.5B-Thinking-selective-q8_0-expq5_k.gguf` (sha256 `8a1458812a81e61229018184968ae954f0f943d31ad8c8cc8144326d73b76af6`, 8,994,830,528 bytes, from [Joakimpalm-Zen/Mellum2.1-12B-A2.5B-Thinking-selective-Q8_0-expQ5_K-GGUF](https://huggingface.co/Joakimpalm-Zen/Mellum2.1-12B-A2.5B-Thinking-selective-Q8_0-expQ5_K-GGUF) at revision `4941f110e427`).
- **Upstream checkpoint:** JetBrains/Mellum2.1-12B-A2.5B-Thinking at revision `92ddae9fc766`.
- **Quantization:** Runner's selective rewrite (R4.33, --rewrite --type-plan): Q8_0 by default, expert gate and up Q5_K, expert down Q5_1 (896 wide, too narrow for Q5_K's 256-wide block), routers F32 (kept); no importance matrix.
- **Licence:** `apache-2.0`, as the JetBrains/Mellum2.1-12B-A2.5B-Thinking model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; a new repository (published 2026-11-05) has no downloads yet.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** This file against the BF16 parent computed in float32 (transformers' own mellum code, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, positions 8 to 4,493, token-id keyed, no special prefix; Runner scored on the Linux CUDA host's MIG slice): 0.0293 mean KLD / 94.0% top-1 / 98.74% margin-qualified top-1 of 239, median 0.0126, worst position 0.437; by depth 0.0419 (8 to 749), 0.0325 (750 to 1,999), 0.0239 (2,000 to 4,493). In the same window bartowski's Q5_K_S reads 0.0289 / 93.0% / 98.33% and the publisher's Q4_K_M 0.1172 / 88.67% / 92.89%. The header declares general.license apache-2.0, architecture mellum, 28 blocks, 64 experts, 8 used; 339 tensors, each of the plan's type; the template is byte-identical to the publisher's; sha256 checked against the Hub's LFS record. Record: docs/compat-reports/mellum2.1-rewrite-q5-2026-11-05/README.md.
- **Context tested:** not recorded.
- **Known limitations:** One window over one corpus, no benchmark claim, no speed row. Plain top-1 94.0%; the first window (positions 8 to 749) reads 0.0419. Written without an importance matrix, and 31.4 MB larger than bartowski's Q5_K_S for 0.0004 more mean KLD. The header's general.name reads "Ckpt Mem" (a conversion artifact, kept so the pinned bytes stay as published; the card says so). The tool protocol's live gate has not run on this file (template conformance is the family's, 23/23, and the file's template is the publisher's byte for byte). CUDA MoE on the scalar route; tensor-core and grouped routes not measured for this family. 8.99 GB does not load resident on an 8 GB machine; on an 8 GB card it runs as a layer split. All 28 expert layers ran on Metal, including the 28 layers with Q5_1 expert output weights. With CPU routing fixed, the mean absolute logit difference was 7.86e-05 of the logit range (limit 0.001). With independent routing on `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 4470/4,509 predictions. 4,509 were within 0.5 nats (mean top-20 KLD 0.0012). After the 1,024-token sliding window, 3,485/3,485 were within 0.5 nats. Batched scoring (`RUNNER_SCORE_CHUNKED=1`) matched 141/143 top tokens exactly (mean top-20 KLD 0.00305). Grouped and ungrouped expert execution on Metal agreed on all 24 test predictions. The chat reply matched the saved CPU and CUDA replies byte for byte. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 2448 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal.
- **Still missing:** The Windows CUDA host's cells; the CPU-vs-CUDA check and the live tool gate on this file; an llama.cpp column in the same window.
- **Evidence:** [docs/compat-reports/mellum2.1-rewrite-q5-2026-11-05/README.md](compat-reports/mellum2.1-rewrite-q5-2026-11-05/README.md).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.13.0 on 2026-11-06.
- **CPU:** ✅ v1.13.0 2026-11-06 on linux-x86_64-cuda at commit `0abf82f1063a`, output sha256 `b08f1e191fceca66`, [pin](../tests/compatibility/tier-smoke/mellum2.1-12b-a2.5b-thinking-selective-q8_0-expq5_k.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.13.0 2026-11-06 on linux-x86_64-cuda at commit `0abf82f1063a`, output sha256 `b08f1e191fceca66`, [pin](../tests/compatibility/tier-smoke/mellum2.1-12b-a2.5b-thinking-selective-q8_0-expq5_k.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `8e36a17e9f7e`, output sha256 `b08f1e191fceca66`, [pin](../tests/compatibility/tier-smoke/mellum2.1-12b-a2.5b-thinking-selective-q8_0-expq5_k.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### MiMo

#### MiMo-V2.6-Distill-Qwen-9B (XiaomiMiMo)

<a id="mimo-v2.6-distill-qwen-9b-q4_k_m"></a>
##### `MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf`

Text path, bartowski's Q4_K_M of XiaomiMiMo's Qwen3.5-9B distill, which fails the fidelity bar: against the BF16 checkpoint computed in float32 it reads 0.0717 mean KLD against 0.05 (91.7% top-1, 98.2% margin-qualified, inside its 97%), and 0.064 against its own Q8_0. The same build reads the Q8_0 at 0.0075, the fidelity file. It loads, tokenizes as the publisher's tokenizer.json does, renders the publisher's own template token for token and answers through it on the CPU.

- **File:** `MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf` (sha256 `4bca6f18c73f72270c7a20c2ea2bea581de8246e318714277120369d34048c81`, 5,841,049,120 bytes, from [bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF) at revision `4371da10c84f`).
- **Upstream checkpoint:** XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B at revision `1f09ddcc1a0e`.
- **Quantization:** Q4_K_M (bartowski).
- **Licence:** `mit`, as the XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** This file: load, publisher tokenizer agreement (0 of 721 corpus strings differ from tokenizer.json at 1f09ddcc, read with the qwen2 split the publisher's tokenizer uses), template conformance 23 of 23 in text and tokens against the publisher's chat_template.jinja (the GGUF carries it byte for byte), and a chat answer at temperature 0 on the Metal laptop's CPU. Both bartowski files against XiaomiMiMo's BF16 checkpoint computed in float32 on the lab CPU lane (transformers 5.16.1, gold-logits.py at fcd461ef, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from CPU score files at f5b25f0a): Q4_K_M 0.0717 mean KLD / 91.7% top-1 / 98.2% margin-qualified, FAIL on the mean; Q8_0 0.0075 / 99.0% / 100%. Quant bar against the Q8_0 from the same score files: 0.064 mean KLD (median 0.022), 92.0% top-1, 97.7% margin-qualified, FAIL on the mean. No cross-engine number. Record: docs/compat-reports/mimo-v2.6-distill-qwen-9b-2026-10-29/README.md.
- **Context tested:** 4096.
- **Known limitations:** The 5.84 GB file needs room for all 32 layers on Metal. A machine with insufficient device memory uses CPU. No vision: the mmproj file is not loaded. A required or named tool choice takes the generic JSON envelope on this family. All 32 layers ran on Metal. In the device identity check, the mean absolute logit difference was 4.36e-06 of the logit range (limit 0.001). Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions on `tests/fixtures/gold-corpus-2k.txt` (batched mean top-20 KLD 5.73e-05). At the archived reference positions, Metal matched the top token by decoded spelling at 275/300 positions against the publisher's float32 reference and 300/300 against the archived CPU run. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 249 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** A Q8_0 row (the fidelity file, measured here, with no device record yet).
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-29-macos-arm64-mimo-v2.6-distill-qwen-9b-q4_k_m.json](compat-reports/1.7.1-2026-10-29-macos-arm64-mimo-v2.6-distill-qwen-9b-q4_k_m.json), [docs/compat-reports/mimo-v2.6-distill-qwen-9b-2026-10-29/README.md](compat-reports/mimo-v2.6-distill-qwen-9b-2026-10-29/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on macos-arm64-metal, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `eea4d971ebfaa42d`, [pin](../tests/compatibility/tier-smoke/mimo-v2.6-distill-qwen-9b-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `eea4d971ebfaa42d`, [pin](../tests/compatibility/tier-smoke/mimo-v2.6-distill-qwen-9b-q4_k_m.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `5d1e106a1e28`, output sha256 `eea4d971ebfaa42d`, [pin](../tests/compatibility/tier-smoke/mimo-v2.6-distill-qwen-9b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### MiniCPM-V 4.7

#### Text path only: MiniCPM-V-4.7-35B-A3B (openbmb)

<a id="minicpm-v-4.7-35b-a3b-q8_0"></a>
##### `MiniCPM-V-4_7-35B-A3B-Q8_0.gguf`

Text path only (the vision projector is not loaded): openbmb's own Q8_0 of MiniCPM-V-4.7-35B-A3B, the GGUF repository's root file (thinking fixed off, openbmb's recommended default), which passes the fidelity bar: against openbmb's BF16 parent's language model computed in float32 it reads 0.0088 mean KLD and 100.0% margin-qualified top-1 (bars 0.05 and 97%, 300 positions, CPU). The publisher's Q4_K_M misses (0.0594 and 95.4%).

- **File:** `MiniCPM-V-4_7-35B-A3B-Q8_0.gguf` (sha256 `851fdec9d87d689342c3df04e509de4565ac3a96a226f06e7b12af651311b5ef`, 36,902,368,928 bytes, from [openbmb/MiniCPM-V-4.7-35B-A3B-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) at revision `cf943fbe32f8`).
- **Upstream checkpoint:** openbmb/MiniCPM-V-4.7-35B-A3B at revision `98e79ba972b5`.
- **Quantization:** Q8_0 (openbmb).
- **Licence:** `apache-2.0`, as the openbmb/MiniCPM-V-4.7-35B-A3B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** openbmb's files against the BF16 parent at 98e79ba9 computed in float32 on the CPU (transformers 5.16.1, Qwen3_5MoeForCausalLM on the checkpoint's language-model weights through its own text_config, as transformers has no class for minicpmv4_7; float32 arithmetic cast at use per decoder block, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files): Q8_0 0.0088 mean KLD / 96.0% top-1 / 100.0% margin-qualified (median 0.0027); Q4_K_M 0.0594 / 88.3% / 95.4%. Tokenizer 0/721 corpus strings and 0/247,091 vocabulary entries against openbmb's tokenizer.json, which uses the qwen2 split (R4.27.5); template conformance against the file's own template under minicpmv-fixed (R4.27.6), the reasoning-history case accounted as a token-only deviation. Record: docs/compat-reports/minicpm-v-4.7-35b-a3b-2026-11-06/README.md.
- **Context tested:** 4096.
- **Known limitations:** On a CUDA MIG slice (1g.24gb, sm_120), the fitted split placed 26 of 40 blocks on the device. Text only: the vision tower and merger are not loaded, and image or video content is refused. The root files' template fixes thinking off (openbmb: not trained as a reasoning model), so enable_thinking has no effect on this file, as in llama.cpp; the thinking/ files carry the repository's template (minicpmv) and are not this row. The fidelity reference is transformers' Qwen3.5-MoE text model on the checkpoint's language-model weights: MiniCPM-V's own modeling code (not in transformers 5.16.1, not in the repository) was not run. The tokenizer reads with the qwen2 split by R4.27.5's rule, keyed on general.name 35a3_hf_v47_0923; a requant that rewrites it reads the qwen35 split. The publisher's Q4_K_M (0.0594) misses the bar. Licence: apache-2.0. All 40 layers ran on Metal. With expert choices fixed to the CPU's, the mean absolute logit difference was 2.28e-06 of the logit range (limit 0.001). Metal matched the CPU top token on 143/143 single-row and 140/143 batched predictions on `tests/fixtures/gold-corpus-2k.txt` (batched mean top-20 KLD 0.00178). At the archived reference positions, Metal matched the top token by decoded spelling at 287/300 positions against the publisher's float32 reference and 299/300 against the archived CPU run. All 241 positions with a publisher margin above 0.5 nats agreed. At the single mismatch with the archived CPU run (position 1,883), current CPU and Metal both chose the underscore. Across 4,495 predictions on the same corpus, 4,474 matched CPU. At prediction 948, Metal preferred a different token by 0.699 nats. The other 20 differences were within 0.5 nats. Replaying CPU routing for the first 979 predictions changed 14 of 313,280 expert slots and restored all 979 CPU choices. Against llama.cpp b344b48 on CPU, 139/143 Metal predictions matched exactly and 143/143 agreed within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 4207 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal. The resumed steps used 4,162 weights on Metal. They selected 15 fewer distinct layer-expert pairs than the full run, each with three projections. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The Windows CUDA host's cells; the thinking/ files (another template, minicpmv); the vision path; task quality and the tool protocol on the real checkpoint.
- **Evidence:** [docs/compat-reports/minicpm-v-4.7-35b-a3b-2026-11-06/README.md](compat-reports/minicpm-v-4.7-35b-a3b-2026-11-06/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.14.0 on 2026-11-06.
- **CPU:** ✅ v1.14.0 2026-11-06 on linux-x86_64-cuda at commit `eb145de05e82`, output sha256 `6041f75317b6c6c9`, [pin](../tests/compatibility/tier-smoke/minicpm-v-4.7-35b-a3b-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.14.0 2026-11-06 on linux-x86_64-cuda at commit `eb145de05e82`, output sha256 `6041f75317b6c6c9`, [pin](../tests/compatibility/tier-smoke/minicpm-v-4.7-35b-a3b-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `c2e0d525f4d7`, output sha256 `6041f75317b6c6c9`, [pin](../tests/compatibility/tier-smoke/minicpm-v-4.7-35b-a3b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### MiniCPM5

#### MiniCPM5-2B (openbmb)

<a id="minicpm5-2b-q4_k_m"></a>
##### `MiniCPM5-2B-Q4_K_M.gguf`

Text path, the publisher's Q4_K_M, which fails the fidelity bar: against the publisher's BF16 parent computed in float32 it reads 0.102 mean KLD and 86.0% top-1 (300 positions, Metal), against a 0.05 bar; the Q8_0 is the fidelity file.

- **File:** `MiniCPM5-2B-Q4_K_M.gguf` (sha256 `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`, 1,561,318,368 bytes, from [openbmb/MiniCPM5-2B-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) at revision `2079a22f3bea`).
- **Upstream checkpoint:** openbmb/MiniCPM5-2B at revision `f97400052a43`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `apache-2.0`, as the openbmb/MiniCPM5-2B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against openbmb's BF16 parent computed in float32 on the CPU (transformers' own llama code, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from Metal score files): Q8_0 0.0033 mean KLD / 98.0% top-1 / 100% margin-qualified, Q4_K_M 0.102 / 86.0% / 94.6%; Q4_K_M against Q8_0 from the same score files 0.098 / 85.3%. Tokenizer 0/721 against the publisher's tokenizer.json at f9740005, template conformance 23/23 in text and tokens. Record: docs/compat-reports/minicpm5-2b-reference-2026-10-29/README.md. llama.cpp dde879bc on the CPU against the same reference (token ids): 0.1079 / 84.7% / 93.7%, Runner the closer (Wilcoxon p 2.3e-06).
- **Context tested:** 4096.
- **Known limitations:** No fidelity claim: the file fails the 0.05 bar against its parent on Runner, and the gap is the file's quantization, not the arithmetic (the Q8_0 of the same parent reads 0.0033 on the same build). A required or named tool choice takes the generic JSON envelope on this family. The default Metal chat reply matches the CUDA reference. At token five Metal favors `smallest` and CPU favors `closest`, each by less than 0.004 nats. With `RUNNER_METAL_MM=0`, Metal reproduces the CPU reply. All 42 layers ran on Metal. In the device identity check, the mean absolute logit difference was 2.54e-05 of the logit range (limit 0.001). Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions on `tests/fixtures/gold-corpus-2k.txt` (batched mean top-20 KLD 3.06e-05). At the archived reference positions, Metal matched the top token by decoded spelling at 258/300 positions against the publisher's float32 reference and 300/300 against the archived Metal run. For the cross-engine check, Runner's score input included a leading BOS token that llama.cpp omitted by default. Both engines received the same token IDs including BOS. Tiled and scalar Metal prefill agreed on all 64 teacher-forced top tokens. Against llama.cpp b344b48 on CPU, 136/143 Metal predictions matched exactly and 141/143 agreed within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 295 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** A direct CPU versus CUDA score comparison, task quality and the native tool protocol on the real checkpoint.
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-29-macos-arm64-minicpm5-2b-q4_k_m.json](compat-reports/1.7.1-2026-10-29-macos-arm64-minicpm5-2b-q4_k_m.json), [docs/compat-reports/minicpm5-2b-reference-2026-10-29/README.md](compat-reports/minicpm5-2b-reference-2026-10-29/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.26.0 on 2026-12-19.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `16ee8166ecb8972e`, [pin](../tests/compatibility/tier-smoke/minicpm5-2b-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `4ed9b06a2b3a14c9`, [pin](../tests/compatibility/tier-smoke/minicpm5-2b-q4_k_m.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `8f34f98dbe07`, output sha256 `4ed9b06a2b3a14c9`, [pin](../tests/compatibility/tier-smoke/minicpm5-2b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="minicpm5-2b-q8_0"></a>
##### `MiniCPM5-2B-Q8_0.gguf`

Text path, the publisher's Q8_0, the fidelity file of the two: against the publisher's BF16 parent computed in float32 it reads 0.0033 mean KLD and 98.0% top-1 (300 positions, Metal).

- **File:** `MiniCPM5-2B-Q8_0.gguf` (sha256 `c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078`, 2,679,710,688 bytes, from [openbmb/MiniCPM5-2B-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) at revision `2079a22f3bea`).
- **Upstream checkpoint:** openbmb/MiniCPM5-2B at revision `f97400052a43`.
- **Quantization:** Q8_0 (publisher).
- **Licence:** `apache-2.0`, as the openbmb/MiniCPM5-2B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both publisher files against openbmb's BF16 parent computed in float32 on the CPU (transformers' own llama code, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from Metal score files): Q8_0 0.0033 mean KLD / 98.0% top-1 / 100% margin-qualified, Q4_K_M 0.102 / 86.0% / 94.6%; Q4_K_M against Q8_0 from the same score files 0.098 / 85.3%. Tokenizer 0/721 against the publisher's tokenizer.json at f9740005, template conformance 23/23 in text and tokens. Record: docs/compat-reports/minicpm5-2b-reference-2026-10-29/README.md. llama.cpp dde879bc on the CPU against the same reference (token ids): 0.0050 / 98.0% / 100.0%, Runner the closer (Wilcoxon p 1e-26).
- **Context tested:** 4096.
- **Known limitations:** 2.68 GB of weights page from disk on an 8 GB machine with other applications open. A required or named tool choice takes the generic JSON envelope on this family. All 42 layers ran on Metal. In the device identity check, the mean absolute logit difference was 1.93e-05 of the logit range (limit 0.001). Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions on `tests/fixtures/gold-corpus-2k.txt` (batched mean top-20 KLD 4.9e-05). At the archived reference positions, Metal matched the top token by decoded spelling at 294/300 positions against the publisher's float32 reference and 300/300 against the archived Metal run. For the cross-engine check, Runner's score input included a leading BOS token that llama.cpp omitted by default. Both engines received the same token IDs including BOS. Tiled and scalar Metal prefill agreed on all 64 teacher-forced top tokens. Against llama.cpp b344b48 on CPU, 138/143 Metal predictions matched exactly and 143/143 agreed within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 295 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** A direct CPU versus CUDA score comparison, task quality and the native tool protocol on the real checkpoint.
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-29-macos-arm64-minicpm5-2b-q8_0.json](compat-reports/1.7.1-2026-10-29-macos-arm64-minicpm5-2b-q8_0.json), [docs/compat-reports/minicpm5-2b-reference-2026-10-29/README.md](compat-reports/minicpm5-2b-reference-2026-10-29/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.26.0 on 2026-12-19.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `d163df7b65c07bae`, [pin](../tests/compatibility/tier-smoke/minicpm5-2b-q8_0.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `d163df7b65c07bae`, [pin](../tests/compatibility/tier-smoke/minicpm5-2b-q8_0.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `6f0a6d587e0a`, output sha256 `d163df7b65c07bae`, [pin](../tests/compatibility/tier-smoke/minicpm5-2b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Ministral 3

#### Ministral 3 3B Instruct 2512 (Mistral AI)

<a id="ministral-3-3b-instruct-2512-q4_k_m"></a>
##### `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf`

Text path, the publisher's own Q4_K_M, which fails the fidelity bar: against Mistral AI's BF16 weights computed in float32 it reads 0.0623 mean KLD (bar 0.05) with 99.52% margin-qualified top-1 (bar 97%) over 300 positions. A 3B model at four bits missing the mean-KLD bar is the expected shape; the Q8_0 is the fidelity file.

- **File:** `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf` (sha256 `9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8`, 2,147,023,008 bytes, from [mistralai/Ministral-3-3B-Instruct-2512-GGUF](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF) at revision `eb599d408350`).
- **Upstream checkpoint:** mistralai/Ministral-3-3B-Instruct-2512 at revision `b35d4dfe56c1`.
- **Quantization:** Q4_K_M (Mistral AI).
- **Licence:** `apache-2.0`, as the mistralai/Ministral-3-3B-Instruct-2512 model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both files against Mistral AI's BF16 weights computed in float32 on the CPU (transformers' Mistral3ForConditionalGeneration driven with text only, gold-logits.py --upcast-at-use --force-bos, 300 positions at stride 15 over gold-corpus-2k, token-id keyed at every position, the Runner sides from chunked CPU score files): Q4_K_M 0.0623 mean KLD / 92.0% top-1 / 99.52% margin-qualified, Q8_0 0.0174 / 94.33% / 100%; the Q8_0 is the closer by the per-position KLD (Wilcoxon p 3e-50). Record: docs/compat-reports/ministral-3-3b-reference-2026-11-01/README.md.
- **Context tested:** 4510.
- **Known limitations:** No fidelity claim: the file fails the mean-KLD bar. The vision tower is not loaded. All 26 layers ran on Metal. In the device identity check, the mean absolute logit difference was 1.15e-05 of the logit range (limit 0.001). Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions on `tests/fixtures/gold-corpus-2k.txt` (batched mean top-20 KLD 4.15e-05). At the archived reference positions, Metal matched the top token by decoded spelling at 276/300 positions against the publisher's float32 reference and 300/300 against the archived CPU run. Against llama.cpp b344b48 on CPU, 134/143 Metal predictions matched exactly and 142/143 agreed within 0.5 nats on both sides. Tiled and scalar Metal prefill agreed at all 64 teacher-forced positions. At position 105, llama.cpp preferred a different token by 1.37 nats. Runner on CPU and Metal chose the same token. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 183 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** A CUDA result, vision and task quality. The text path was tested.
- **Evidence:** [docs/compat-reports/ministral-3-3b-reference-2026-11-01/README.md](compat-reports/ministral-3-3b-reference-2026-11-01/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.10.0 on 2026-11-01.
- **CPU:** ✅ v1.10.0 2026-11-01 on linux-x86_64-cuda at commit `ec6d3cf7ea80`, output sha256 `41226f9a1a421d54`, [pin](../tests/compatibility/tier-smoke/ministral-3-3b-instruct-2512-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `fe3bd9e593bc`, output sha256 `41226f9a1a421d54`, [pin](../tests/compatibility/tier-smoke/ministral-3-3b-instruct-2512-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="ministral-3-3b-instruct-2512-q8_0"></a>
##### `Ministral-3-3B-Instruct-2512-Q8_0.gguf`

Text path and native tool calls ([TOOL_CALLS]name[ARGS]{json}), the publisher's own Q8_0: against Mistral AI's BF16 weights computed in float32 it reads 0.0174 mean KLD and 100% margin-qualified top-1 over 300 positions, inside the 0.05 / 97% bar.

- **File:** `Ministral-3-3B-Instruct-2512-Q8_0.gguf` (sha256 `8c2b72eb5861304fcfd5e82f1eddd6efa4115737f4239fd216a028a8852413ef`, 3,652,204,704 bytes, from [mistralai/Ministral-3-3B-Instruct-2512-GGUF](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF) at revision `eb599d408350`).
- **Upstream checkpoint:** mistralai/Ministral-3-3B-Instruct-2512 at revision `b35d4dfe56c1`.
- **Quantization:** Q8_0 (Mistral AI).
- **Licence:** `apache-2.0`, as the mistralai/Ministral-3-3B-Instruct-2512 model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both files against Mistral AI's BF16 weights computed in float32 on the CPU (transformers' Mistral3ForConditionalGeneration driven with text only, gold-logits.py --upcast-at-use --force-bos, 300 positions at stride 15 over gold-corpus-2k, token-id keyed at every position, the Runner sides from chunked CPU score files): Q4_K_M 0.0623 mean KLD / 92.0% top-1 / 99.52% margin-qualified, Q8_0 0.0174 / 94.33% / 100%; the Q8_0 is the closer by the per-position KLD (Wilcoxon p 3e-50). Record: docs/compat-reports/ministral-3-3b-reference-2026-11-01/README.md. Long window on the Q8_0 (the corpus three times, 246 positions from 15,000 to 19,980 at stride 20, across 16,384 where the attention temperature first departs from 1): 0.0061 mean KLD, 100% top-1 (0.0157 below 16,384, 0.0026 above).
- **Context tested:** 20002.
- **Known limitations:** The vision tower is not loaded. All 26 layers ran on Metal. In the device identity check, the mean absolute logit difference was 1.09e-05 of the logit range (limit 0.001). Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions on `tests/fixtures/gold-corpus-2k.txt` (batched mean top-20 KLD 4.55e-05). At the archived reference positions, Metal matched the top token by decoded spelling at 283/300 positions against the publisher's float32 reference and 300/300 against the archived CPU run. Against llama.cpp b344b48 on CPU, 140/143 Metal predictions matched exactly and 143/143 agreed within 0.5 nats on both sides. Tiled and scalar Metal prefill agreed at all 64 teacher-forced positions. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 183 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** A CUDA result, vision and task quality. The text path was tested.
- **Evidence:** [docs/compat-reports/ministral-3-3b-reference-2026-11-01/README.md](compat-reports/ministral-3-3b-reference-2026-11-01/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.10.0 on 2026-11-01.
- **CPU:** ✅ v1.10.0 2026-11-01 on linux-x86_64-cuda at commit `ec6d3cf7ea80`, output sha256 `475e3b127117e24f`, [pin](../tests/compatibility/tier-smoke/ministral-3-3b-instruct-2512-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `85064c4a167f`, output sha256 `475e3b127117e24f`, [pin](../tests/compatibility/tier-smoke/ministral-3-3b-instruct-2512-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Mistral

#### Mistral-7B-Instruct-v0.3 (Mistral AI)

<a id="mistral-7b-instruct-v0.3-q4_k_m"></a>
##### `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf`

bartowski's Q4_K_M of Mistral AI's Mistral-7B-Instruct-v0.3: against the publisher's BF16 checkpoint computed in float32 it reads 0.0219 ± 0.0013 mean KLD (bootstrap 95% interval 0.0193 to 0.0245) and 99.23% margin-qualified top-1 over 543 positions (two windows: 0.0222 and 0.0216; plain top-1 93.7%, CPU), against a bar of 0.05 and 97%. The Q8_0 is the fidelity file.

- **File:** `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf` (sha256 `1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6`, 4,372,812,000 bytes, from [bartowski/Mistral-7B-Instruct-v0.3-GGUF](https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF) at revision `61fd4167fff3`).
- **Upstream checkpoint:** mistralai/Mistral-7B-Instruct-v0.3 at revision `c170c708c41d`.
- **Quantization:** Q4_K_M (bartowski, importance matrix).
- **Licence:** `apache-2.0`, as the mistralai/Mistral-7B-Instruct-v0.3 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both of bartowski's files (revision 61fd4167, with bartowski's importance matrix) against Mistral AI's BF16 checkpoint at c170c708 computed in float32 on the CPU (transformers 5.16.1, the native MistralForCausalLM on the HF-format shards (no remote code), float32 arithmetic cast at use per decoder block, gold-logits.py, two windows at stride 15 over gold-corpus-2k from 8 (272 positions) and from 15 (271: with the BOS the 4,096-token file ends one short), token-id keyed with 0 mismatches, Runner CPU score files of 4,096 tokens at -c 4096 from the batched prefill route): Q8_0 pooled 0.0011 ± 0.0002 mean KLD (SE, 543 positions; bootstrap 95% 0.0009 to 0.0014; windows 0.0015 and 0.0008) / 98.5% top-1 / 100% margin-qualified (391/391); Q4_K_M pooled 0.0219 ± 0.0013 (bootstrap 95% 0.0193 to 0.0245; windows 0.0222 and 0.0216) / 93.7% / 99.23% (388/391). lmstudio-community/Mistral-7B-Instruct-v0.3-GGUF carries byte-identical files (the same LFS sha256), so this measurement covers both repositories. Tokenizer: 0 of 721 corpus strings differ from Mistral AI's SentencePiece model at c170c708 (the gated reference); against the repository's tokenizer.json 44 of 721 differ, 40 of them strings that begin with whitespace, where tokenizer.json drops or shifts one leading space (informational, as R6.2.2 found). Template family mistral, conformance 18/18 in text and tokens against the publisher's current template (3 cases not expressible by the family); the file embeds an older v0.1-form template, which Runner does not serve (it detects v0.3 by the vocabulary). Record: docs/compat-reports/mistral-7b-instruct-v0.3-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** On a CUDA MIG slice (1g.24gb, sm_120), all 32 layers of the 4.37 GB file fit on the device. Fidelity is measured inside 4,096 tokens only (the trained context is 32,768). On load the file resolves to architecture llama, template mistral, the native mistral_json tool protocol ([AVAILABLE_TOOLS], [TOOL_CALLS]), and the mistral sampling preset. Licence: apache-2.0. All 32 layers ran on Metal. In the device identity check, the mean absolute logit difference was 1.16e-05 of the logit range (limit 0.001). Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions on `tests/fixtures/gold-corpus-2k.txt` (batched mean top-20 KLD 1.84e-06). In window 1, Metal matched the top token by decoded spelling at 253/272 positions against the publisher's float32 reference and 272/272 against the archived CPU run. In window 2, Metal matched the top token by decoded spelling at 255/271 positions against the publisher's float32 reference and 270/271 against the archived CPU run. Against llama.cpp b344b48 on CPU, 140/143 Metal predictions matched exactly and 143/143 agreed within 0.5 nats on both sides. After the leading BOS, all 4,095 input IDs matched the publisher's `tokenizer.json` at c170c708. In the corpus this tokenizer treats the literal `[INST]` as one token, while raw SentencePiece splits it into three. At position 210 in the second window, both current CPU and Metal preferred ` and` over the archived ` guide` by less than 0.001 nats. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 225 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The Windows CUDA host's cells, task quality, and a reference read above 4,096 tokens.
- **Evidence:** [docs/compat-reports/1.18.0-2026-11-13-linux-x86_64-mistral-7b-instruct-v0.3.json](compat-reports/1.18.0-2026-11-13-linux-x86_64-mistral-7b-instruct-v0.3.json), [docs/compat-reports/mistral-7b-instruct-v0.3-2026-11-13/README.md](compat-reports/mistral-7b-instruct-v0.3-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.18.0 on 2026-11-13.
- **CPU:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `5ac478c6e111`, output sha256 `23d8e0c094691cbe`, [pin](../tests/compatibility/tier-smoke/mistral-7b-instruct-v0.3-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `5ac478c6e111`, output sha256 `23d8e0c094691cbe`, [pin](../tests/compatibility/tier-smoke/mistral-7b-instruct-v0.3-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `813130c24866`, output sha256 `23d8e0c094691cbe`, [pin](../tests/compatibility/tier-smoke/mistral-7b-instruct-v0.3-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="mistral-7b-instruct-v0.3-q8_0"></a>
##### `Mistral-7B-Instruct-v0.3-Q8_0.gguf`

bartowski's Q8_0 of Mistral AI's Mistral-7B-Instruct-v0.3, the fidelity file of the two: against the publisher's BF16 checkpoint computed in float32 it reads 0.0011 ± 0.0002 mean KLD and 100% margin-qualified top-1 over 543 positions (two windows: 0.0015 and 0.0008; plain top-1 98.5%, CPU), against a bar of 0.05 and 97%.

- **File:** `Mistral-7B-Instruct-v0.3-Q8_0.gguf` (sha256 `404857e776114baada71a08ebd3bba79d721ec7fca99705e7e7b892ae8bc583f`, 7,702,565,088 bytes, from [bartowski/Mistral-7B-Instruct-v0.3-GGUF](https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF) at revision `61fd4167fff3`).
- **Upstream checkpoint:** mistralai/Mistral-7B-Instruct-v0.3 at revision `c170c708c41d`.
- **Quantization:** Q8_0 (bartowski, importance matrix recorded; Q8_0 does not use it).
- **Licence:** `apache-2.0`, as the mistralai/Mistral-7B-Instruct-v0.3 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Both of bartowski's files (revision 61fd4167, with bartowski's importance matrix) against Mistral AI's BF16 checkpoint at c170c708 computed in float32 on the CPU (transformers 5.16.1, the native MistralForCausalLM on the HF-format shards (no remote code), float32 arithmetic cast at use per decoder block, gold-logits.py, two windows at stride 15 over gold-corpus-2k from 8 (272 positions) and from 15 (271: with the BOS the 4,096-token file ends one short), token-id keyed with 0 mismatches, Runner CPU score files of 4,096 tokens at -c 4096 from the batched prefill route): Q8_0 pooled 0.0011 ± 0.0002 mean KLD (SE, 543 positions; bootstrap 95% 0.0009 to 0.0014; windows 0.0015 and 0.0008) / 98.5% top-1 / 100% margin-qualified (391/391); Q4_K_M pooled 0.0219 ± 0.0013 (bootstrap 95% 0.0193 to 0.0245; windows 0.0222 and 0.0216) / 93.7% / 99.23% (388/391). lmstudio-community/Mistral-7B-Instruct-v0.3-GGUF carries byte-identical files (the same LFS sha256), so this measurement covers both repositories. Tokenizer: 0 of 721 corpus strings differ from Mistral AI's SentencePiece model at c170c708 (the gated reference); against the repository's tokenizer.json 44 of 721 differ, 40 of them strings that begin with whitespace, where tokenizer.json drops or shifts one leading space (informational, as R6.2.2 found). Template family mistral, conformance 18/18 in text and tokens against the publisher's current template (3 cases not expressible by the family); the file embeds an older v0.1-form template, which Runner does not serve (it detects v0.3 by the vocabulary). Record: docs/compat-reports/mistral-7b-instruct-v0.3-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** On a CUDA MIG slice (1g.24gb, sm_120), all 32 layers of the 7.70 GB file fit on the device. Fidelity is measured inside 4,096 tokens only (the trained context is 32,768). On load the file resolves to architecture llama, template mistral, the native mistral_json tool protocol ([AVAILABLE_TOOLS], [TOOL_CALLS]), and the mistral sampling preset. Licence: apache-2.0. All 32 layers ran on Metal. In the device identity check, the mean absolute logit difference was 1.13e-05 of the logit range (limit 0.001). Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions on `tests/fixtures/gold-corpus-2k.txt` (batched mean top-20 KLD 3.01e-05). In window 1, Metal matched the top token by decoded spelling at 267/272 positions against the publisher's float32 reference and 272/272 against the archived CPU run. In window 2, Metal matched the top token by decoded spelling at 268/271 positions against the publisher's float32 reference and 271/271 against the archived CPU run. Against llama.cpp b344b48 on CPU, 141/143 Metal predictions matched exactly and 143/143 agreed within 0.5 nats on both sides. After the leading BOS, all 4,095 input IDs matched the publisher's `tokenizer.json` at c170c708. In the corpus this tokenizer treats the literal `[INST]` as one token, while raw SentencePiece splits it into three. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 225 recorded weights. The adapter matched CPU byte for byte. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The Windows CUDA host's cells, task quality, and a reference read above 4,096 tokens.
- **Evidence:** [docs/compat-reports/1.18.0-2026-11-13-linux-x86_64-mistral-7b-instruct-v0.3.json](compat-reports/1.18.0-2026-11-13-linux-x86_64-mistral-7b-instruct-v0.3.json), [docs/compat-reports/mistral-7b-instruct-v0.3-2026-11-13/README.md](compat-reports/mistral-7b-instruct-v0.3-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.18.0 on 2026-11-13.
- **CPU:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `5ac478c6e111`, output sha256 `e3c8beb867a29369`, [pin](../tests/compatibility/tier-smoke/mistral-7b-instruct-v0.3-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `5ac478c6e111`, output sha256 `e3c8beb867a29369`, [pin](../tests/compatibility/tier-smoke/mistral-7b-instruct-v0.3-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `7401489d6cb9`, output sha256 `e3c8beb867a29369`, [pin](../tests/compatibility/tier-smoke/mistral-7b-instruct-v0.3-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### Muse-Glimmer-1.5-30B

#### Text path only: Muse-Glimmer-1.5-30B

<a id="muse-glimmer-1.5-30b-int4-q4_k"></a>
##### `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`

Text path only. The quantization missed the publisher fidelity bar on both CPU and Metal. Text generation, native atem calls and LoRA on Metal.

- **File:** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (sha256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`, 15,686,273,440 bytes, from [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) at revision `916bf4e6737f`).
- **Upstream checkpoint:** meta-models/Muse-Glimmer-1.5-30B at revision `4bc2b4050e6e`.
- **Quantization:** INT4-Q4_K (Meta).
- **Licence:** `apache-2.0`, as the meta-models/Muse-Glimmer-1.5-30B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** The quantization missed the publisher fidelity bar on both CPU and Metal. Meta's weights at 4bc2b4050e6e were scored in float32 on CPU using Transformers 5.16.1 with eager attention. The comparison used the top 20 token IDs at 300 positions in gold-corpus-2k, starting at 8 with stride 12. Single-row Metal gave mean KLD 0.055403, 271/300 matching top tokens and 230/232 matching where the reference margin exceeded 0.5 nats. Batched Metal gave mean KLD 0.055436, 271/300 matching top tokens and 230/232 matching where the reference margin exceeded 0.5 nats. Over the final 100 positions, beyond the 2,048-token sliding window, mean KLD was 0.045068 and 0.045069, respectively. CPU (0.055406) and Metal with `RUNNER_METAL_MM=0` (0.055405) also exceeded the 0.05 mean KLD limit on the same 300 positions.
- **Context tested:** not recorded.
- **Known limitations:** Text only. The tokenizer matched Meta on 721 corpus strings and 198,172 decodable vocabulary entries. The vocabulary comparison omits 1,828 partial UTF-8 entries. The pinned 1.5 template agreed on bytes and tokens in 59 supported cases, including namespaces, after accounting for the BOS and date conventions. The Metal tool-protocol check used the served preset and a 400-token limit. Cases A, B and C passed in buffered and streaming modes. Metal ran all 52 blocks. Mean absolute logit error was 5.33e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 2.74e-06). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 139/143 positions exactly and 143/143 within 0.5 nats on both sides. Single-row and batched Metal agreed on 3606/3,609 top tokens, including 1561/1,561 after the sliding window. Mean and maximum absolute differences in target log probability were 0.002516 and 2.4716 nats. The INT4 peak was at target 1,950 counting BOS as index zero. There the CPU and single-row Metal agreed within 0.01 nat. With `RUNNER_METAL_MM=0`, all 3,609 Metal top tokens agreed and the maximum difference fell to 0.008292 nat. At the peak, the default batched target log probability was closer to Meta’s float32 value. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 417 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** CUDA validation, vision, numerical checks at the full declared context and downstream task quality.
- **Evidence:** [docs/compat-reports/metal-training/muse-glimmer-1.5-30b-int4-q4_k/gold-metal.json](compat-reports/metal-training/muse-glimmer-1.5-30b-int4-q4_k/gold-metal.json), [docs/compat-reports/metal-training/muse-glimmer-1.5-30b/reference.json](compat-reports/metal-training/muse-glimmer-1.5-30b/reference.json), [docs/compat-reports/metal-training/muse-glimmer-1.5-30b-int4-q4_k.json](compat-reports/metal-training/muse-glimmer-1.5-30b-int4-q4_k.json).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.26.0 on 2026-12-20.
- **CPU:** ☐ not run
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `bcc9294a3325`, output sha256 `88566affb5c7c5f2`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-1.5-30b-int4-q4_k.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="muse-glimmer-1.5-30b-q8_0"></a>
##### `Muse-Glimmer-1.5-30B-Q8_0.gguf`

Text path only. Text generation, native atem calls and LoRA on Metal.

- **File:** `Muse-Glimmer-1.5-30B-Q8_0.gguf` (sha256 `3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f`, 29,612,982,336 bytes, from [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) at revision `ed6648bec621`).
- **Upstream checkpoint:** meta-models/Muse-Glimmer-1.5-30B at revision `4bc2b4050e6e`.
- **Quantization:** Q8_0 (Unsloth).
- **Licence:** `apache-2.0`, as the meta-models/Muse-Glimmer-1.5-30B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Meta's weights at 4bc2b4050e6e were scored in float32 on CPU using Transformers 5.16.1 with eager attention. The comparison used the top 20 token IDs at 300 positions in gold-corpus-2k, starting at 8 with stride 12. Single-row Metal gave mean KLD 0.0012549, 299/300 matching top tokens and 232/232 matching where the reference margin exceeded 0.5 nats. Batched Metal gave mean KLD 0.0011659, 300/300 matching top tokens and 232/232 matching where the reference margin exceeded 0.5 nats. Over the final 100 positions, beyond the 2,048-token sliding window, mean KLD was 0.0010354 and 0.0010562, respectively.
- **Context tested:** not recorded.
- **Known limitations:** Text only. The tokenizer matched Meta on 721 corpus strings and 198,172 decodable vocabulary entries. The vocabulary comparison omits 1,828 partial UTF-8 entries. The pinned 1.5 template agreed on bytes and tokens in 59 supported cases, including namespaces, after accounting for the BOS and date conventions. The Metal tool-protocol check used the served preset and a 400-token limit. Cases A, B and C passed in buffered and streaming modes. Metal ran all 52 blocks. Mean absolute logit error was 4.37e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 9.82e-06). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 141/143 positions exactly and 143/143 within 0.5 nats on both sides. Single-row and batched Metal agreed on 3608/3,609 top tokens, including 1561/1,561 after the sliding window. Mean and maximum absolute differences in target log probability were 0.001135 and 0.079809 nats. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 417 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** CUDA validation, vision, numerical checks at the full declared context and downstream task quality.
- **Evidence:** [docs/compat-reports/metal-training/muse-glimmer-1.5-30b-q8_0/gold-metal.json](compat-reports/metal-training/muse-glimmer-1.5-30b-q8_0/gold-metal.json), [docs/compat-reports/metal-training/muse-glimmer-1.5-30b/reference.json](compat-reports/metal-training/muse-glimmer-1.5-30b/reference.json), [docs/compat-reports/metal-training/muse-glimmer-1.5-30b-q8_0.json](compat-reports/metal-training/muse-glimmer-1.5-30b-q8_0.json).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.26.0 on 2026-12-20.
- **CPU:** ☐ not run
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `d315845f855e`, output sha256 `264d9f5d321b3341`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-1.5-30b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="muse-glimmer-1.5-30b-ud-q5_k_xl"></a>
##### `Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf`

Text path only. Text generation, native atem calls and LoRA on Metal.

- **File:** `Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf` (sha256 `875403b2b9fa8764ad62953b323f196814361ef3067f50e645f329f31869cb54`, 21,777,060,128 bytes, from [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) at revision `ed6648bec621`).
- **Upstream checkpoint:** meta-models/Muse-Glimmer-1.5-30B at revision `4bc2b4050e6e`.
- **Quantization:** UD-Q5_K_XL (Unsloth).
- **Licence:** `apache-2.0`, as the meta-models/Muse-Glimmer-1.5-30B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Meta's weights at 4bc2b4050e6e were scored in float32 on CPU using Transformers 5.16.1 with eager attention. The comparison used the top 20 token IDs at 300 positions in gold-corpus-2k, starting at 8 with stride 12. Single-row Metal gave mean KLD 0.0039725, 292/300 matching top tokens and 232/232 matching where the reference margin exceeded 0.5 nats. Batched Metal gave mean KLD 0.0039362, 292/300 matching top tokens and 232/232 matching where the reference margin exceeded 0.5 nats. Over the final 100 positions, beyond the 2,048-token sliding window, mean KLD was 0.0029251 and 0.0028668, respectively.
- **Context tested:** not recorded.
- **Known limitations:** Text only. The tokenizer matched Meta on 721 corpus strings and 198,172 decodable vocabulary entries. The vocabulary comparison omits 1,828 partial UTF-8 entries. The pinned 1.5 template agreed on bytes and tokens in 59 supported cases, including namespaces, after accounting for the BOS and date conventions. The Metal tool-protocol check used the served preset and a 400-token limit. Cases A, B and C passed in buffered and streaming modes. Metal ran all 52 blocks. Mean absolute logit error was 4.64e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 1.08e-05). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 141/143 positions exactly and 143/143 within 0.5 nats on both sides. Single-row and batched Metal agreed on 3608/3,609 top tokens, including 1561/1,561 after the sliding window. Mean and maximum absolute differences in target log probability were 0.001074 and 0.048257 nats. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 417 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** CUDA validation, vision, numerical checks at the full declared context and downstream task quality.
- **Evidence:** [docs/compat-reports/metal-training/muse-glimmer-1.5-30b-ud-q5_k_xl/gold-metal.json](compat-reports/metal-training/muse-glimmer-1.5-30b-ud-q5_k_xl/gold-metal.json), [docs/compat-reports/metal-training/muse-glimmer-1.5-30b/reference.json](compat-reports/metal-training/muse-glimmer-1.5-30b/reference.json), [docs/compat-reports/metal-training/muse-glimmer-1.5-30b-ud-q5_k_xl.json](compat-reports/metal-training/muse-glimmer-1.5-30b-ud-q5_k_xl.json).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.29.0 on 2026-12-25.
- **CPU:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `da37b52d6e9a9f88`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-1.5-30b-ud-q5_k_xl.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `da37b52d6e9a9f88`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-1.5-30b-ud-q5_k_xl.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.29.0 2026-12-25 on macos-arm64-metal at commit `ebdf759a4cd2`, output sha256 `da37b52d6e9a9f88`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-1.5-30b-ud-q5_k_xl.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.29.0, 2026-12-25).
- **LoRA adapter serving:** supported (runner 1.29.0, 2026-12-25).

### Muse-Glimmer-30B

#### Text path only: Muse-Glimmer-30B

<a id="muse-glimmer-30b-kquant"></a>
##### `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`

Text path only: Meta's own Q4_K_M, which passes the fidelity bar against the BF16 parent; the vision encoder is outside the admitted path.

- **File:** `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` (sha256 `4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e`, 16,756,683,904 bytes, from [meta-models/Muse-Glimmer-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF) at revision `b44f1072cf75`).
- **Upstream checkpoint:** meta-models/Muse-Glimmer-30B.
- **Quantization:** Q4_K_M (Meta).
- **Licence:** `apache-2.0`, as the meta-models/Muse-Glimmer-30B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (no publisher float32 reference is feasible):** anchor: agreement with another engine, not fidelity. The only member is 30B (120 GB in float32); the bar is measured against the BF16 parent (quant frontier report, 2026-08-20) and greedy against llama.cpp b10353.
- **Context tested:** not recorded.
- **Known limitations:** Text only. Runner omits the vision encoder. Metal ran all 52 layers. Mean absolute logit error was 8.7e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 1.8e-05). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 142/143 positions exactly and 143/143 within 0.5 nats on both sides. Over 2,176 batched predictions, 2,172 matched CPU exactly and 2,176 agreed within 0.5 nats. Beyond the 2,048-token local attention window, 128/128 matched exactly (mean top-20 KLD 1.53e-05). With default sampling, the live Metal server passed 4/6 native atem tool protocol checks (cases A, B and C in buffered and streaming mode). In case C, which asks for prose followed by a call, both modes stopped after the prose. At temperature zero, CPU and Metal returned identical calls without the requested prose. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 417 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Tool task quality and a pinned chat response on CPU.
- **Evidence:** [docs/model-evidence.md](model-evidence.md), [tests/compatibility/models.json](../tests/compatibility/models.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `bfe1008c84ebfae4`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-30b-kquant.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `b65b6983b38a`, output sha256 `bfe1008c84ebfae4`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-30b-kquant.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### Text path only: Muse-Glimmer-30B surgical

<a id="muse-glimmer-30b-surgical-4p75-q4_k"></a>
##### `Muse-Glimmer-30B-surgical-4p75-Q4_K.gguf`

Text path only: Muse-Glimmer-30B with 4.75% of the decoder removed and healed, at Q4_K; it passes the bar against the unmodified BF16 parent on a held-out split.

- **File:** `Muse-Glimmer-30B-surgical-4p75-Q4_K.gguf` (sha256 `103aa117dfce88974bd78e03ee6ca6601c720f01a1ec24ee1cfd0e5fe2f77ce6`, 15,686,266,304 bytes, from [Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-Q4_K-GGUF](https://huggingface.co/Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-Q4_K-GGUF) at revision `38f6284ec919`).
- **Upstream checkpoint:** meta-models/Muse-Glimmer-30B.
- **Quantization:** Q4_K.
- **Licence:** `apache-2.0`, as the meta-models/Muse-Glimmer-30B model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; 298 downloads in 30 days, under the 1,000 bar.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (no publisher float32 reference is feasible):** anchor: agreement with another engine, not fidelity. The family's only member is 30B (120 GB in float32). Against the unmodified BF16 parent: 97.74% / 0.04810 on a held-out split.
- **Context tested:** not recorded.
- **Known limitations:** Text only. Runner omits the vision encoder. Metal ran all 52 layers. Mean absolute logit error was 4.61e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 7.12e-05). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 141/143 positions exactly and 143/143 within 0.5 nats on both sides. Over 2,176 batched predictions, 2,176 matched CPU exactly and 2,176 agreed within 0.5 nats. Beyond the 2,048-token local attention window, 128/128 matched exactly (mean top-20 KLD 6.54e-07). With default sampling, the live Metal server passed 4/6 native atem tool protocol checks (cases A, B and C in buffered and streaming mode). In case C, both modes made the call and omitted the requested introductory prose. At temperature zero, CPU and Metal returned identical calls without the requested prose. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 417 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Tool task quality and a pinned chat response on CPU.
- **Evidence:** [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `9d806b71f48e1049`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-30b-surgical-4p75-q4_k.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `6957bc543cdd`, output sha256 `9d806b71f48e1049`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-30b-surgical-4p75-q4_k.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="muse-glimmer-30b-surgical-6p34-q4_k-recovered"></a>
##### `Muse-Glimmer-30B-surgical-6p34-Q4_K-recovered.gguf`

Text path only: the 6.34% surgical Muse-Glimmer-30B at Q4_K with retrained scales; it passes the bar (0.04949, 97.90%) where plain Q4_K of the same model fails it (0.05815).

- **File:** `Muse-Glimmer-30B-surgical-6p34-Q4_K-recovered.gguf` (sha256 `12a429483b18aefcfd9cdc41afb156f339d610be0fdd66fdaf5391e9df1cbb19`, 15,686,266,304 bytes, from [Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-6p34-Q4_K-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-6p34-Q4_K-recovered-GGUF) at revision `164d823e32a3`).
- **Upstream checkpoint:** meta-models/Muse-Glimmer-30B.
- **Quantization:** Q4_K, recovered scales.
- **Licence:** `apache-2.0`, as the meta-models/Muse-Glimmer-30B model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; 292 downloads in 30 days, under the 1,000 bar.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (no publisher float32 reference is feasible):** anchor: agreement with another engine, not fidelity. The family's only member is 30B (120 GB in float32). Against the unmodified BF16 parent: mean KLD 0.04949, margin-qualified top-1 97.90%.
- **Context tested:** not recorded.
- **Known limitations:** Text only. Runner omits the vision encoder. Metal ran all 52 layers. Mean absolute logit error was 6.98e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 5.81e-05). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 141/143 positions exactly and 143/143 within 0.5 nats on both sides. Over 2,176 batched predictions, 2,175 matched CPU exactly and 2,176 agreed within 0.5 nats. Beyond the 2,048-token local attention window, 127/128 matched exactly and 128/128 agreed within 0.5 nats (mean top-20 KLD 7.49e-07). With default sampling, the live Metal server passed 4/6 native atem tool protocol checks (cases A, B and C in buffered and streaming mode). In case C, the buffered reply omitted the requested prose and the streamed reply stopped without making a call. At temperature zero, CPU and Metal returned identical prose without a call in both modes. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 417 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Tool task quality and a pinned chat response on CPU.
- **Evidence:** [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `80e114dfae593916`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-30b-surgical-6p34-q4_k-recovered.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `9178e4d3355d`, output sha256 `80e114dfae593916`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-30b-surgical-6p34-q4_k-recovered.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

<a id="muse-glimmer-30b-surgical-6p34-q8_0"></a>
##### `Muse-Glimmer-30B-surgical-6p34-Q8_0.gguf`

Text path only: Muse-Glimmer-30B with 6.34% of the decoder removed (the FFN sublayers of layers 4, 7, 9 and 48), at Q8_0; it passes the bar against the unmodified BF16 parent on a held-out split.

- **File:** `Muse-Glimmer-30B-surgical-6p34-Q8_0.gguf` (sha256 `d7bb5c6f3b7170160322c684f338c0db630ea24ab09b896a6c97c8c415f58d4d`, 29,612,961,216 bytes, from [Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-Q8_0-GGUF](https://huggingface.co/Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-Q8_0-GGUF) at revision `e95fcd1a298c`).
- **Upstream checkpoint:** meta-models/Muse-Glimmer-30B.
- **Quantization:** Q8_0.
- **Licence:** `apache-2.0`, as the meta-models/Muse-Glimmer-30B model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; 339 downloads in 30 days, under the 1,000 bar.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (no publisher float32 reference is feasible):** anchor: agreement with another engine, not fidelity. The family's only member is 30B (120 GB in float32). Against the unmodified BF16 parent: 98.34% / 0.03883 on a held-out split.
- **Context tested:** not recorded.
- **Known limitations:** Text only. Runner omits the vision encoder. Metal ran all 52 layers. Mean absolute logit error was 3.88e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 5.49e-07). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 141/143 positions exactly and 143/143 within 0.5 nats on both sides. Over 2,176 batched predictions, 2,175 matched CPU exactly and 2,176 agreed within 0.5 nats. Beyond the 2,048-token local attention window, 128/128 matched exactly (mean top-20 KLD 5.7e-07). With default sampling, the live Metal server passed 4/6 native atem tool protocol checks (cases A, B and C in buffered and streaming mode). In case C, the buffered reply stopped without making a call and the streamed reply omitted the requested prose. At temperature zero, CPU and Metal returned identical calls without the requested prose. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 417 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Tool task quality and a pinned chat response on CUDA.
- **Evidence:** [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `3b2c21c82306`, output sha256 `40a1110e1716fb3d`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-30b-surgical-6p34-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `266600cd8837`, output sha256 `40a1110e1716fb3d`, [pin](../tests/compatibility/tier-smoke/muse-glimmer-30b-surgical-6p34-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### NemoChonk Nano

#### NemoChonk Nano 95B A7B Preview (Mistral AI)

<a id="nemochonk-nano-95b-a7b-preview-q8_0-mxfp4"></a>
##### `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf`

Single-stream text generation on CPU and supported CUDA GPUs, with the routed experts split between the GPU and host memory. On a 16 GB RTX 5060 Ti with a 64 GB host, one session reached 262,144 tokens and retrieved three planted values.

- **File:** `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` (sha256 `665402a6e147818dce7bf86423c3665c0b0d7bc9fbec5b9444882eabe08d953b`, 55,111,639,040 bytes, from [Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-GGUF](https://huggingface.co/Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-GGUF) at revision `c9f422c4295c`).
- **Upstream checkpoint:** mistralai/NemoChonk-Nano-95B-A7B-Preview at revision `9cd610c3f4de`.
- **Quantization:** Q8_0 matrices and MXFP4 routed experts.
- **Licence:** `mistral-5-ecosystem-open-weight-license`, as the mistralai/NemoChonk-Nano-95B-A7B-Preview model card states it.
- **Features claimed:** text, reasoning, mtp. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison is feasible and owed):** A development build before the 1.26.0 release against an independent CPU float32 PyTorch implementation that read the publisher's checkpoint shards: 1,976 of 2,047 top predictions agreed on a 2,048-token sample, with mean KLD 0.003425. This is agreement with an independent implementation and not the publisher's code. The publisher's float32 comparison is owed.
- **Context tested:** 262144.
- **Known limitations:** The text GGUF omits vision weights; pass a companion Pixtral `--mmproj` GGUF for multimodal vision. One stream at a time. The tested CUDA placement needs roughly 40 GiB of host memory beside a 16 GB GPU. Drafting was slower on average on the eight prompts measured. On Metal, the default places 60 of 512 routed experts per layer on the device. With `--hot-experts 512`, all 40 blocks and all 14,336 routed experts ran on Metal. All 603,979,776 logits across 2,304 positions matched CPU byte for byte, including 256 positions of sparse attention. With the built-in drafter, CPU and Metal reproduced the 354-token greedy response and accepted 203 of 453 proposed tokens. Four rank-8 LoRA steps used Metal for all 3,087 recorded weights. The losses and adapter bytes matched CPU. Resuming on Metal from the CPU checkpoint at step two reproduced the same adapter. Both adapters changed scores when reloaded on Metal.
- **Still missing:** The publisher's float32 comparison, a second engine, Windows, and quality across the full context window.
- **Evidence:** [docs/compat-reports/nemochonk-2026-12-18/README.md](compat-reports/nemochonk-2026-12-18/README.md), [MANUAL.md#support-matrix](../MANUAL.md#support-matrix).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.29.0 on 2026-12-25.
- **CPU:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `731fb5792e53f4f7`, [pin](../tests/compatibility/tier-smoke/nemochonk-nano-95b-a7b-preview-q8_0-mxfp4.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `75bcab6c8176c848`, [pin](../tests/compatibility/tier-smoke/nemochonk-nano-95b-a7b-preview-q8_0-mxfp4.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.29.0 2026-12-25 on macos-arm64-metal at commit `ebdf759a4cd2`, output sha256 `3310c36c1351c93a`, [pin](../tests/compatibility/tier-smoke/nemochonk-nano-95b-a7b-preview-q8_0-mxfp4.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.29.0, 2026-12-25).
- **LoRA adapter serving:** supported (runner 1.29.0, 2026-12-25).

### NVIDIA Nemotron 3.5 Bolt

#### NVIDIA Nemotron 3.5 Bolt-74B-A9B (NVIDIA)

<a id="nemotron-3.5-bolt-74b-a9b-24gb"></a>
##### `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`

Text path only (the vision projector is not loaded), NVIDIA's own 24GB GGUF of Nemotron 3.5 Bolt-74B-A9B (the experts at IQ2_XXS, the Mamba-2 projections at NVFP4), CPU only: Runner agrees with llama.cpp 36a0e2f on the same bytes at 0.0072 mean KLD and 100.00% margin-qualified top-1 (bars 0.05 and 97%, 300 positions). Agreement, not fidelity: the 149.8 GB BF16 parent cannot be held in float32 on the lab host, so no publisher reference was read.

- **File:** `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` (sha256 `91d63363e782c8a3d5f4be42816eba8e0d42dd2530bd07a7d0d2dc440599af75`, 22,018,326,528 bytes, from [nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF) at revision `e0fecb69cb3e`).
- **Upstream checkpoint:** nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16 at revision `e09a4cedb178`.
- **Quantization:** NVIDIA's 24GB GGUF: routed and shared experts IQ2_XXS, Mamba-2 projections NVFP4 with per-tensor scales, attention, latent projections, embeddings and head Q8_0.
- **Licence:** `openmdw-1.1`, as the nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (no publisher float32 reference is feasible):** anchor: agreement with another engine, not fidelity. Runner against llama.cpp 36a0e2f (llama-server, CPU, flash attention off) on the same held bytes, kld-compare-raw.py over gold-corpus-2k, 300 positions at stride 15, top-20: mean KLD 0.0072 (median 0.0026, p99 0.066, max 0.163) / 96.33% top-1 / 100.00% margin-qualified (the 11 picks that differ are inside the 0.5-nat tie band); one further position failed to score and is outside the 300. No float32 reference: NVIDIA's BF16 parent is 149.8 GB, about 300 GB in float32. Tokenizer 0/721 corpus strings and 0/128,635 vocabulary entries against its tokenizer.json at e09a4ced; template conformance 24/24 in text and tokens (the file's template is the repository's chat_template.jinja byte for byte). Record: docs/compat-reports/nemotron-3.5-bolt-74b-a9b-2026-11-11/README.md.
- **Context tested:** 4096.
- **Known limitations:** 22.0 GB of weights. The 24 GB CUDA placement in the file name is unavailable. CUDA falls back to CPU for LatentMoE. The CPU prompt pass is slow in this release: a cold 4,470-word prompt took 494.6 s where llama.cpp took 65.9 s on the same 40 shared CPUs (one request each, the K-agree timing probe; R3.57). Text only: the vision projector NVIDIA ships beside it is not loaded. Licence: openmdw-1.1. Metal ran all 88 blocks, including routing and the experts. Mean absolute logit error was 1.21e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 0.000293). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 143/143 positions exactly and 143/143 within 0.5 nats on both sides. Across 4,509 batched predictions on the same IDs, Metal matched CPU on 4,457 exactly and 4,507 within 0.5 nats (mean top-20 KLD 0.00232). Against llama.cpp, Metal matched 4,366 exactly and 4,504 within 0.5 nats (mean KLD 0.00553). Runner on CPU matched 4,507 within that margin. With `RUNNER_METAL_MM=0 RUNNER_METAL_MOE_MM=0`, Metal matched CPU on 4,465 exactly and 4,509 within 0.5 nats. With the default kernels, replaying CPU expert choices changed 2,055 of 1,623,240 selections and gave 4,509 exact matches and 4,509/4,509 within 0.5 nats. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 3,795 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. The count includes two matrices for each of the 1,741 distinct layer and expert pairs selected across the four CPU steps. The adapter covered all 112 Mamba-2 and attention projections. The expert blocks stayed frozen. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** A publisher float32 reference, CUDA offload, the tool protocol and task quality on the real checkpoint.
- **Evidence:** [docs/compat-reports/nemotron-3.5-bolt-74b-a9b-2026-11-11/README.md](compat-reports/nemotron-3.5-bolt-74b-a9b-2026-11-11/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.16.0 on 2026-11-11.
- **CPU:** ✅ v1.16.0 2026-11-11 on linux-x86_64-cuda at commit `f2e40988b13a`, output sha256 `79e9b26efc84e844`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-bolt-74b-a9b-24gb.linux-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): LatentMoE (the routed experts at width 1,024 between ffn_latent_down and ffn_latent_up) has no device path: cuda_admit says "LatentMoE (experts at width 1024 between ffn_latent_down and ffn_latent_up) has no device path, running on CPU". The per-layer expert widths (1,536 to 2,560) and the router (sigmoid gating with a selection bias) have no device path either. The file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `ea6b71d2a583`, output sha256 `79e9b26efc84e844`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-bolt-74b-a9b-24gb.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### NVIDIA Nemotron 3.5 Lightning

#### Nemotron 3.5 Lightning-30B-A3B (NVIDIA)

<a id="nemotron-3.5-lightning-30b-a3b-q4_0"></a>
##### `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf`

Text and tools, the publisher's own Q4_0: against the publisher's BF16 checkpoint in float32 at use (transformers 5.16.1 at the model's declared dt limit) it reads 0.0476 mean KLD and 97.62% margin-qualified top-1 (300 positions, CPU), inside the 0.05 / 97% bar by a narrow margin; the Q8_0 reads 0.0146 / 99.05% and is the fidelity file. Runner computed this architecture wrong until 2026-11-03 (a softmax router where the publisher's is a sigmoid, fixed in runner #575); every number here is from the fixed build. On CUDA the trunk runs on the device and the experts and their routing on the host, by default since R3.43a.2 (the router has no device kernel).

- **File:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf` (sha256 `61f87e75974e4b535dcdf9aad056541a9514f1dfa4538b463b081d19b7a00e3c`, 18,898,091,584 bytes, from [ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) at revision `8cd082170ed3`).
- **Upstream checkpoint:** nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 at revision `a9904d24bcc1`.
- **Quantization:** Q4_0 (ggml-org).
- **Licence:** `openmdw-1.1`, as the nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal batched scoring at `d702ffffe0d5` matched the archived NVIDIA float32 top-token spelling at 266/300 positions and 205/210 with a reference margin above 0.5 nats. The CPU matched 268/300 and 205/210. All 4,510 input IDs matched the publisher tokenizer. Of five high-margin misses on each backend, four were shared. Metal alone missed position 458 and CPU alone missed 4,463. The archived rows retain top-token spellings and margins, so these counts do not measure Metal KLD. Against NVIDIA's BF16 checkpoint in float32 at use on the CPU (transformers 5.16.1's NemotronH, gold-logits.py --upcast-at-use, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from solo CPU score files), at the model's declared time_step_limit (0, inf): Q4_0 0.0476 mean KLD / 89.33% top-1 / 97.62% margin-qualified; Q8_0 0.0146 / 92.33% / 99.05%; the BF16 GGUF 0.0055 / 96.33% / 100%. A second column records the transformers mixer's dt clamp at time_step_min (0.246 on the BF16 file, 0.252 on the Q8_0), which reads an initialisation range as a limit; the declared limit predicts the corpus better (PPL 17.05 against 18.66). llama.cpp 73a43d1 reads 0.0499 / 99.05% on the Q4_0 and 0.0173 / 100% on the Q8_0; Runner is the closer by per-position KLD on both (p 0.011, 0.006). Record: docs/compat-reports/nemotron-3.5-lightning-30b-a3b-2026-11-03/README.md.
- **Context tested:** 9216.
- **Known limitations:** 19 GB for Q4_0 and 34 GB for Q8_0. CUDA runs Mamba-2 and attention on the device and routes and evaluates the experts on CPU. Tool gate C fails buffered (no prose beside the call). Near-tie expert flips grow with sequence position in this 128-expert router (the R3.25.1 effect), so long-range agreement with any reference is bounded by routing, not arithmetic. Metal ran all 52 blocks, including routing and the experts. Mean absolute logit error was 2.71e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 0.000459). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 139/143 positions exactly and 143/143 within 0.5 nats on both sides. Across 4,509 batched predictions on the same IDs, Metal matched CPU on 4,405 exactly and 4,504 within 0.5 nats (mean top-20 KLD 0.00382). Against llama.cpp, Metal matched 4,289 exactly and 4,482 within 0.5 nats (mean KLD 0.014). Runner on CPU matched 4,482 within that margin. With `RUNNER_METAL_MM=0 RUNNER_METAL_MOE_MM=0`, Metal matched CPU on 4,491 exactly and 4,509 within 0.5 nats. With the default kernels, replaying CPU expert choices changed 1,245 of 622,242 selections and gave 4,503 exact matches and 4,509/4,509 within 0.5 nats. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 1,474 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. The count includes two matrices for each of the 667 distinct layer and expert pairs selected across the four CPU steps. The adapter covered all 70 Mamba-2 and attention projections. The expert blocks stayed frozen. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Full CUDA offload, context past 4,509 tokens and task quality.
- **Evidence:** [docs/compat-reports/nemotron-3.5-lightning-30b-a3b-2026-11-03/README.md](compat-reports/nemotron-3.5-lightning-30b-a3b-2026-11-03/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.12.0 on 2026-11-03.
- **CPU:** ✅ v1.12.0 2026-11-03 on linux-x86_64-cuda at commit `590bab5b9ee6`, output sha256 `4635ac8b266740e8`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-lightning-30b-a3b-q4_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.16.0 2026-11-11 on linux-x86_64-cuda at commit `2b360e03a56c`, output sha256 `4635ac8b266740e8`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-lightning-30b-a3b-q4_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `a549467b2a61`, output sha256 `4635ac8b266740e8`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-lightning-30b-a3b-q4_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

#### NVIDIA Nemotron 3 Nano 30B-A3B (NVIDIA)

<a id="nemotron-3-nano-30b-a3b-q4_k_m"></a>
##### `NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf`

Text path, ggml-org's automatic conversion (NVIDIA publishes no GGUF) of NVIDIA's Nemotron 3 Nano 30B-A3B at Q4_K_M, on the CPU, and on CUDA with its experts on the host: against NVIDIA's BF16 parent computed in float32 at the model's declared dt limit it reads 0.0222 mean KLD and 99.50% margin-qualified top-1 (bars 0.05 and 97%, 300 positions); with the reference's configured clamp it reads 0.137.

- **File:** `NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf` (sha256 `0f111a0d49777a2a0178758b1aee14e5365c495987499401ef3ebe87754322a8`, 22,421,827,488 bytes, from [ggml-org/NVIDIA-Nemotron-3-Nano-30B-A3B-GGUF](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3-Nano-30B-A3B-GGUF) at revision `fe801509a580`).
- **Upstream checkpoint:** nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 at revision `bf77c3174f68`.
- **Quantization:** Q4_K_M (ggml-org's automatic conversion).
- **Licence:** `nvidia-nemotron-open-model-license`, as the nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal batched scoring at `d702ffffe0d5` matched the archived NVIDIA float32 top-token spelling at 281/300 positions and 201/202 with a reference margin above 0.5 nats. The CPU matched 281/300 and 201/202. All 4,510 input IDs matched the publisher tokenizer. Both missed position 1,823 in the high-margin subset. The archived rows retain top-token spellings and margins, so these counts do not measure Metal KLD. Against NVIDIA's BF16 checkpoint at bf77c317 in float32 at use on the CPU (transformers 5.16.1's NemotronH, gold-logits.py --upcast-at-use, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files), at the declared time_step_limit (0, inf): Q4_K_M 0.0222 mean KLD / 93.67% top-1 / 99.50% margin-qualified (median 0.0116); the configured clamp at time_step_min 0.001 reads 0.1366 / 94.53%. llama.cpp 73a43d1 on the same file reads 0.0243 (Runner the closer, Wilcoxon p 8.7e-4). Tokenizer 0/721 corpus strings and 0/128,635 vocabulary entries; template conformance 24/24 in text and tokens (the file's template is the repository's chat_template.jinja). Record: docs/compat-reports/nemotron-3-nano-30b-a3b-2026-11-05/README.md.
- **Context tested:** 4096.
- **Known limitations:** 22.4 GB of weights. CUDA runs Mamba-2 and attention on the device and routes and evaluates the experts on CPU. A third-party conversion (ggml-org's automatic converter, revision not declared). Tool gate: case B fails buffered and streamed and case C fails buffered, each on finish_reason length before a parsed call. Licence: NVIDIA's nemotron open model licence. Metal ran all 52 blocks, including routing and the experts. Mean absolute logit error was 1.68e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 0.000422). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 139/143 positions exactly and 143/143 within 0.5 nats on both sides. Across 4,509 batched predictions on the same IDs, Metal matched CPU on 4,424 exactly and 4,509 within 0.5 nats (mean top-20 KLD 0.0029). Against llama.cpp, Metal matched 4,354 exactly and 4,506 within 0.5 nats (mean KLD 0.00761). Runner on CPU matched 4,504 within that margin. With `RUNNER_METAL_MM=0 RUNNER_METAL_MOE_MM=0`, Metal matched CPU on 4,505 exactly and 4,509 within 0.5 nats. With the default kernels, replaying CPU expert choices changed 873 of 622,242 selections and gave 4,503 exact matches and 4,509/4,509 within 0.5 nats. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 1,368 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. The count includes two matrices for each of the 614 distinct layer and expert pairs selected across the four CPU steps. The adapter covered all 70 Mamba-2 and attention projections. The expert blocks stayed frozen. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Full CUDA offload, tool protocol cases B and C, and task quality on the real checkpoint.
- **Evidence:** [docs/compat-reports/nemotron-3-nano-30b-a3b-2026-11-05/README.md](compat-reports/nemotron-3-nano-30b-a3b-2026-11-05/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.13.0 on 2026-11-05.
- **CPU:** ✅ v1.13.0 2026-11-05 on linux-x86_64-cuda at commit `05c140d8dd59`, output sha256 `3c6bc9926d90f3ce`, [pin](../tests/compatibility/tier-smoke/nemotron-3-nano-30b-a3b-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.16.0 2026-11-11 on linux-x86_64-cuda at commit `2b360e03a56c`, output sha256 `3c6bc9926d90f3ce`, [pin](../tests/compatibility/tier-smoke/nemotron-3-nano-30b-a3b-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `d71e9a59ee44`, output sha256 `3c6bc9926d90f3ce`, [pin](../tests/compatibility/tier-smoke/nemotron-3-nano-30b-a3b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### NVIDIA Nemotron 3.5 Super

#### NVIDIA Nemotron 3.5 Super VL-120B-A12B (NVIDIA)

<a id="nemotron-3.5-super-vl-120b-a12b-q4_0"></a>
##### `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf`

Text path only. CPU and Metal run ggml-org's Q4_0 conversion of NVIDIA Nemotron 3.5 Super VL-120B-A12B. CPU and Metal both passed with NVIDIA’s declared time-step limits and both missed the thresholds with the floor used by stock Transformers 5.16.1. Using NVIDIA's declared time-step limits over 300 positions, Metal gave mean KLD 0.034345, 237/242 margin-qualified matches and CPU gave mean KLD 0.033313, 237/242 margin-qualified matches. With the stock Transformers floor, Metal gave mean KLD 0.18779, 218/233 margin-qualified matches and CPU gave mean KLD 0.18622, 220/233 margin-qualified matches.

- **File:** `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf` (sha256 `502276c53b8e0173bfdabf3c06071631197eadd8beef44d0e69d1fba36d15e72`, 71,933,775,840 bytes, from [ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF) at revision `99144d1d7a31`).
- **Upstream checkpoint:** nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 at revision `fb0ee0bc6b3f`.
- **Quantization:** Q4_0 (ggml-org's automatic conversion).
- **Licence:** `openmdw-1.1`, as the nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** NVIDIA's BF16 text checkpoint at fb0ee0bc in float32 on CPU, eager attention and experts with Transformers 5.16.1. Using NVIDIA's declared time-step limits over 300 positions, Metal gave mean KLD 0.034345, 237/242 margin-qualified matches and CPU gave mean KLD 0.033313, 237/242 margin-qualified matches. With the stock Transformers floor, Metal gave mean KLD 0.18779, 218/233 margin-qualified matches and CPU gave mean KLD 0.18622, 220/233 margin-qualified matches. Using NVIDIA's declared time-step limits over 4,509 positions, Metal gave mean KLD 0.037995, 3,460/3,517 margin-qualified matches and CPU gave mean KLD 0.038363, 3,464/3,517 margin-qualified matches. With the stock Transformers floor, Metal gave mean KLD 0.17079, 3,228/3,490 margin-qualified matches and CPU gave mean KLD 0.17169, 3,210/3,490 margin-qualified matches. The margin threshold was 0.5 nats. The 300-position sample used stride 15, and the longer comparison includes every prediction from the same input. The header's layout matches the parent's llm_config at fb0ee0bc; tokenizer 0/721 corpus strings and 0/128,635 vocabulary entries against its tokenizer.json; template conformance 24/24 in text and tokens (the file's template is the repository's chat_template.jinja byte for byte). Record: docs/compat-reports/nemotron-3.5-super-vl-120b-a12b-2026-11-10/README.md.
- **Context tested:** 4096.
- **Known limitations:** 71.9 GB of weights. CUDA falls back to CPU for LatentMoE. The CPU prompt pass is slow in this release: the 8,103-token gold corpus as one prompt took 655.8 s and 717.0 s in two runs at the default -b 64 (about 12 tokens/s), and 321.6 s to 360.4 s at -b 512, where llama.cpp took 60.3 s on the same 40 shared CPUs; the routed experts are 82% of it at -b 64 (R3.57). A third-party conversion (ggml-org's automatic converter). Text only: the vision tower and the MTP head ggml-org ships beside it are not loaded. Licence: openmdw-1.1. Metal ran all 88 blocks, including routing and the experts. Mean absolute logit error was 4.64e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 141/143 batched predictions (batched mean top-20 KLD 0.00124). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 139/143 positions exactly and 143/143 within 0.5 nats on both sides. Across 4,509 batched predictions on the same IDs, Metal matched CPU on 4,390 exactly and 4,503 within 0.5 nats (mean top-20 KLD 0.00535). Against llama.cpp, Metal matched 4,335 exactly and 4,501 within 0.5 nats (mean KLD 0.00782). Runner on CPU matched 4,503 within that margin. With the default kernels, replaying CPU expert choices changed 19,877 of 3,967,920 selections and gave 4,505 exact matches and 4,509/4,509 within 0.5 nats. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 8,475 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. This includes two matrices for each of the 4,081 distinct layer and expert pairs selected across the four CPU steps. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** CUDA offload, the tool protocol and task quality on the real checkpoint.
- **Evidence:** [docs/compat-reports/nemotron-3.5-super-vl-120b-a12b-2026-11-10/README.md](compat-reports/nemotron-3.5-super-vl-120b-a12b-2026-11-10/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/gold-declared-300.json](compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/gold-declared-300.json), [docs/compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/gold-declared-4509.json](compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/gold-declared-4509.json), [docs/compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/gold-stock-300.json](compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/gold-stock-300.json), [docs/compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/gold-stock-4509.json](compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/gold-stock-4509.json), [docs/compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/README.md](compat-reports/metal-training/nemotron-3.5-super-vl-120b-a12b-q4_0/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.16.0 on 2026-11-10.
- **CPU:** ✅ v1.16.0 2026-11-10 on linux-x86_64-cuda at commit `d6cd7413a56a`, output sha256 `01849dbc15d898cf`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-super-vl-120b-a12b-q4_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): LatentMoE (the routed experts at width 1,024 between ffn_latent_down and ffn_latent_up) has no device path: cuda_admit says "LatentMoE (experts at width 1024 between ffn_latent_down and ffn_latent_up) has no device path, running on CPU", and the router (sigmoid gating with a selection bias) has no device kernel either. The file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `d7f41d0bf2fd`, output sha256 `01849dbc15d898cf`, [pin](../tests/compatibility/tier-smoke/nemotron-3.5-super-vl-120b-a12b-q4_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### NVIDIA Nemotron Nano 9B v2

#### NVIDIA Nemotron Nano 9B v2

<a id="nvidia-nemotron-nano-9b-v2-q8_0"></a>
##### `NVIDIA-Nemotron-Nano-9B-v2-Q8_0.gguf`

A plain Q8_0 of NVIDIA's Nemotron-Nano-9B-v2 (Mamba-2 hybrid), text path: 100% margin-qualified top-1 against NVIDIA's float32 reference at Q8_0 over 100 positions; the 2,000-position rerun did not finish.

- **File:** `NVIDIA-Nemotron-Nano-9B-v2-Q8_0.gguf` (sha256 `d3224286484df1ae79c2b74d2a0913e1bbb5a364b0dd7c1061c95fa97ee608d7`, 9,458,093,632 bytes, from [Joakimpalm-Zen/NVIDIA-Nemotron-Nano-9B-v2-Q8_0-GGUF](https://huggingface.co/Joakimpalm-Zen/NVIDIA-Nemotron-Nano-9B-v2-Q8_0-GGUF) at revision `3b6a1cf5035f`).
- **Upstream checkpoint:** nvidia/NVIDIA-Nemotron-Nano-9B-v2.
- **Quantization:** Q8_0.
- **Licence:** `nvidia-open-model-license`, as the nvidia/NVIDIA-Nemotron-Nano-9B-v2 model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; 496 downloads in 30 days, under the 1,000 bar.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** NVIDIA's float32 reference (golden pass 2026-09-07, 100 positions): margin-qualified top-1 100% at bf16 and Q8_0; Runner's mean KL 0.0041 at Q8_0 against llama.cpp's 0.0054. CPU and CUDA greedy byte-identical on this file.
- **Context tested:** not recorded.
- **Known limitations:** Metal ran all 56 blocks. Mean absolute logit error was 2.44e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 6.26e-07). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 141/143 positions exactly and 143/143 within 0.5 nats on both sides. On a longer run Metal and CPU agreed on all 2,000 batched top tokens (mean top-20 KLD 4.16e-05). The publisher float32 comparison covers 100 positions. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 121 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The tool protocol and a 2,000-position rerun against publisher float32 weights.
- **Evidence:** [docs/golden-pass-2026-09-07.md](golden-pass-2026-09-07.md).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `e23a8c77690649fb`, [pin](../tests/compatibility/tier-smoke/nvidia-nemotron-nano-9b-v2-q8_0.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `e23a8c77690649fb`, [pin](../tests/compatibility/tier-smoke/nvidia-nemotron-nano-9b-v2-q8_0.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-19 on macos-arm64-metal at commit `5f138778d8bf`, output sha256 `e23a8c77690649fb`, [pin](../tests/compatibility/tier-smoke/nvidia-nemotron-nano-9b-v2-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-19).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-19).

### OLMo 2 / OLMo 3

#### OLMo 2 0425 1B Instruct

<a id="olmo-2-0425-1b-instruct-f16"></a>
##### `OLMo-2-0425-1B-Instruct-F16.gguf`

Against its own publisher float32 reference Runner reads 1.0642e-04 mean KL and 100% margin-qualified top-1; llama.cpp on the same Instruct F16 file reads 1.1261e-04 and 100%, with overlapping 95% intervals. Native template conformance is 16/16 in text and tokens. CPU LoRA training is supported; GPU training is refused.

- **File:** `OLMo-2-0425-1B-Instruct-F16.gguf` (sha256 `376249dff02917a8cf5ea413d2bfdf2802f10f7d92973d95a6f28b2204ac4eab`, 2,973,652,128 bytes, from [allenai/OLMo-2-0425-1B-Instruct-GGUF](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF) at revision `62f8c1995384`).
- **Upstream checkpoint:** allenai/OLMo-2-0425-1B-Instruct at revision `48d788eca847`.
- **Quantization:** F16.
- **Licence:** `apache-2.0`, as the allenai/OLMo-2-0425-1B-Instruct model card states it.
- **Features claimed:** text, adapters. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against Olmo2ForCausalLM in float32 on CPU (Transformers 046bdb8c, sdpa attention, `scripts/gold-logits.py`, top 20 on 2,000 positions at stride 2), Metal single-row scoring gave mean KLD 8.2321e-05 and 2,000/2,000 matching top tokens. Metal batched scoring gave mean KLD 0.00012169 and 2,000/2,000 matching top tokens. Both routes matched all 1,351 where the reference margin exceeded 0.5 nats. Both passed the original 95% bootstrap interval check. Publisher's reference: allenai/OLMo-2-0425-1B-Instruct at 48d788eca847d4d7548f375ad03d3c9312f6139e, float32 checkpoint loaded in float32 (no tensors cast), transformers-main 046bdb8 (5.24.0.dev0), torch 2.14.0+cpu, CPU with 16 threads. Runner f3ff8e84 CPU, default f16 KV: mean KL 1.0642e-04 [6.1904e-05, 1.5615e-04], plain top-1 100%, margin-qualified 100%. Second read: llama.cpp 56eea9e4 on this exact Instruct F16 file, mean KL 1.1261e-04 [6.6509e-05, 1.6433e-04], plain top-1 100%, margin-qualified 100%. Both read 2000 gold-corpus-2k positions at stride 2, context 4096. The 95% intervals overlap, satisfying the predeclared bar. The llama.cpp read matches 2000/2000 positions by token id, with 10 spelling mismatches and no dropped mass. OLMo 2 Instruct template conformance: 16/16 cases in text and tokens (R4.50.10). Record: docs/compat-reports/olmo2-admission-2026-11-24/README.md#olmo-2-instruct.
- **Context tested:** 4096.
- **Known limitations:** LoRA training on Metal uses the CPU for attention. CUDA training remains unavailable. Compact KV CPU/Metal identity is gated below batch 8 and in decode; at wider direct-model batches fp4 KV can amplify different product sums across backends. This is not a task-quality claim. OLMo 3 refuses a non-default YaRN attn_factor and either model refuses experts. Its native template offers no OpenAI tool protocol; those requests are refused by name. Metal ran all 16 blocks. Mean absolute logit error was 2.2e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 1.26e-06). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 143/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`, f32 KV rows) used Metal for all 113 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Task quality and live modern tool use are not claimed.
- **Evidence:** [docs/compat-reports/1.21.0-2026-11-25-linux-x86_64-olmo2.json](compat-reports/1.21.0-2026-11-25-linux-x86_64-olmo2.json), [docs/compat-reports/olmo2-admission-2026-11-24/README.md](compat-reports/olmo2-admission-2026-11-24/README.md), [docs/compat-reports/olmo2-admission-2026-11-24/reference-records/olmo2-1b-instruct/gold-metal.json](compat-reports/olmo2-admission-2026-11-24/reference-records/olmo2-1b-instruct/gold-metal.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.21.0 on 2026-11-25.
- **CPU:** ✅ v1.21.0 2026-11-25 on linux-x86_64-cuda at commit `4020cee507f6`, output sha256 `5ede65273868fbf7`, [pin](../tests/compatibility/tier-smoke/olmo-2-0425-1b-instruct-f16.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.21.0 2026-11-25 on linux-x86_64-cuda at commit `4020cee507f6`, output sha256 `5ede65273868fbf7`, [pin](../tests/compatibility/tier-smoke/olmo-2-0425-1b-instruct-f16.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `e7fa2a3327f3`, output sha256 `5ede65273868fbf7`, [pin](../tests/compatibility/tier-smoke/olmo-2-0425-1b-instruct-f16.macos-arm64-metal.metal.txt)
- **CPU attempt (macos-arm64-metal, 2026-11-25):** the unchanged 1,800-second request timed out under paging after 324 generated tokens at 0.2 tok/s and 50,540,623 page-ins. The loader reported 3.0 GB of weights against 1.5 GB available RAM. No CPU pin, comparison or cell was produced; the Metal result is not inherited.
- **CPU retry (macos-arm64-metal):** after RAM was freed, the unchanged request passed its own pin and clean-rebuild byte comparison. Earlier timeout evidence remains separate. System-wide memory free percentage: 57% Free + inactive before the pin: 138399 pages of 16384 bytes.
- **Earlier Windows comparison (windows-x86_64-cuda):** the clean release-recipe ed21a886 build on an sm_120 GPU reproduced this file's committed reply bytes, and the tool recorded pass. The smoke stores no route trace; this is not TC-prefill byte-identity evidence. The current CUDA cell is the later linux-x86_64-cuda record.
- **Latest CPU/CUDA records (linux-x86_64-cuda):** both release-recipe comparisons on clean 4020cee5 matched their own pins under taskset -c 0-15, with no TC force-off. The roster stores one latest record per backend; earlier class pins remain in the manifest and their passed comparisons are listed in the evidence.
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

#### OLMo 3 7B Think

<a id="olmo-3-7b-think-q8_0"></a>
##### `Olmo-3-7B-Think-Q8_0.gguf`

The 7B file exceeds the owned 8 GB macos-arm64-metal device; Metal is a declared file/hardware limit. Against the publisher's float32 reference Runner reads 1.3671e-03 mean KL and 100% margin-qualified top-1; llama.cpp on the same file reads 9.1434e-02 and 95.77%, but it applies this file's YaRN attention factor twice (ggml-org/llama.cpp#33191); with that corrected it reads 2.397744e-03 against Runner's 1.290873e-03. CPU LoRA training is supported; GPU training is refused.

- **File:** `Olmo-3-7B-Think-Q8_0.gguf` (sha256 `3a4d7dda5778c299fe30bac76f5300beb283b48c6cc12b01c36c71310cefcf08`, 7,759,251,584 bytes, from [unsloth/Olmo-3-7B-Think-GGUF](https://huggingface.co/unsloth/Olmo-3-7B-Think-GGUF) at revision `1dcda0d5e447`).
- **Upstream checkpoint:** allenai/Olmo-3-7B-Think at revision `d97e442d7cc6`.
- **Quantization:** Q8_0.
- **Licence:** `apache-2.0`, as the allenai/Olmo-3-7B-Think model card states it.
- **Features claimed:** text, adapters, reasoning. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against Olmo3ForCausalLM in float32 on CPU (Transformers 046bdb8c, sdpa attention, `scripts/gold-logits.py`, top 20 on 2,000 positions at stride 2), Metal single-row scoring gave mean KLD 0.0013693 and 1,971/2,000 matching top tokens. Metal batched scoring gave mean KLD 0.0013659 and 1,972/2,000 matching top tokens. Both routes matched all 1,370 where the reference margin exceeded 0.5 nats. Both passed the original 95% bootstrap interval check. Publisher's reference: allenai/Olmo-3-7B-Think at d97e442d7cc678210054dbcc9b440894d62c89a4, BF16, upcast to float32 at use, transformers-main 046bdb8 (5.24.0.dev0), CPU. Runner mean KL 1.3671e-03 [1.1975e-03, 1.5472e-03], plain top-1 98.55%, margin-qualified 100%. Second read: llama.cpp 56eea9e4 on this same GGUF and positions, mean KL 9.1434e-02 [8.5543e-02, 9.8364e-02], plain top-1 85.25%, margin-qualified 95.77%. llama.cpp reads this file's rope.scaling.attn_factor (1.2079, written by llama.cpp's converter from its #16015 to #18013) as a multiplier on top of YaRN's own magnitude, so its full-attention logits are 1.4591x the publisher's (ggml-org/llama.cpp#33191). Corrected with --override-kv olmo2.rope.scaling.attn_factor=float:1.0, llama.cpp b12640 (CUDA, windows-x86_64-cuda: a 12 GB sm_120 GPU) reads 2.397744e-03 mean KL against Runner v1.22.0's 1.290873e-03 (CPU), over 4,000 positions of gold-corpus-2k (8 to 4007) against the same checkpoint in float32 (transformers 5.16.1), 2026-11-27. Default KV f16, gold-corpus-2k, 2000 scored positions at stride 2, context 4096. Admission requires 100% margin-qualified top-1 and no wholly worse separated KL interval than llama.cpp. Record: docs/compat-reports/olmo2-admission-2026-11-24/README.md.
- **Context tested:** 4096.
- **Known limitations:** Runner never shows U+FFFD, the replacement character (id 5809), in this file's output, and JSON mode and JSON schemas cannot produce it: unsloth's GGUF types the token as a control token, where the publisher's tokenizer.json has it as a normal token, and text that holds the character is tokenized differently from the publisher's tokenizer. Runner does not repair it: the file also rewrote the token's string, which the load-time repair of mis-typed tokens (R4.50.13) does not cover. unsloth's BF16 and UD-Q4_K_XL of this model carry the same defect; bartowski's GGUFs of it type the token as a normal token. LoRA training on Metal uses the CPU for attention. CUDA training remains unavailable. Compact KV CPU/Metal identity is gated below batch 8 and in decode; at wider direct-model batches fp4 KV can amplify different product sums across backends. This is not a task-quality claim. OLMo 3 refuses a non-default YaRN attn_factor and either model refuses experts. Modern OpenAI tools, tool_calls and tool-role messages are refused by name; its native template fields are rendered without translating them into a tool protocol. The short-prompt smoke stores no route trace, so matching reply bytes do not establish TC-prefill byte identity. CPU/CUDA identity on this file is a margin-qualified pass: 8 of 9 prompts exact at 128 tokens, and one near tie inside the dense band (R4.25). Metal ran all 32 blocks. Mean absolute logit error was 1.34e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 2.41e-06). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 142/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`, f32 KV rows) used Metal for all 225 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Task quality and live modern tool use are not claimed.
- **Evidence:** [docs/compat-reports/1.21.0-2026-11-25-linux-x86_64-olmo2.json](compat-reports/1.21.0-2026-11-25-linux-x86_64-olmo2.json), [docs/compat-reports/olmo2-admission-2026-11-24/README.md](compat-reports/olmo2-admission-2026-11-24/README.md), [docs/compat-reports/olmo2-admission-2026-11-24/reference-records/olmo3-7b-think/gold-metal.json](compat-reports/olmo2-admission-2026-11-24/reference-records/olmo3-7b-think/gold-metal.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.25.0 on 2026-12-12.
- **CPU:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `89360cee1c4ce4b6`, [pin](../tests/compatibility/tier-smoke/olmo-3-7b-think-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `89360cee1c4ce4b6`, [pin](../tests/compatibility/tier-smoke/olmo-3-7b-think-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `9af7617fde85`, output sha256 `89360cee1c4ce4b6`, [pin](../tests/compatibility/tier-smoke/olmo-3-7b-think-q8_0.macos-arm64-metal.metal.txt)
- **Chat smoke request:** the initial 600-token linux-x86_64-cuda CPU/CUDA attempts reached the cap with empty content and wrote no pin. The fixed rerun uses max_tokens 3072, context 4096, the same greedy prompt and fact/length guards, and no ignored thinking flag. Pin and comparison on that class both use taskset -c 0-15; no per-backend request tuning.
- **Earlier Windows comparison (windows-x86_64-cuda):** the clean release-recipe ed21a886 build on an sm_120 GPU reproduced this file's committed reply bytes, and the tool recorded pass. The smoke stores no route trace; this is not TC-prefill byte-identity evidence. The current CUDA cell is the later linux-x86_64-cuda record.
- **Latest CPU/CUDA records (linux-x86_64-cuda):** both release-recipe comparisons on clean 4020cee5 matched their own pins under taskset -c 0-15, with no TC force-off. The roster stores one latest record per backend; earlier class pins remain in the manifest and their passed comparisons are listed in the evidence.
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Ornith 1.5

#### Text path only: Ornith-1.5-35B-A3B (ornith-ai)

<a id="ornith-1.5-35b-a3b-q8_0"></a>
##### `Ornith-1.5-35B-Q8_0.gguf`

Text path only. Fidelity limitation on Ornith-1.5-35B-A3B Q8_0. Both Metal scoring modes and batched CPU exceeded the mean KLD limit against the publisher in float32 over 2,000 positions. The backend marks cover the pinned reply. The original 300-position CPU result passed narrowly.

- **File:** `Ornith-1.5-35B-Q8_0.gguf` (sha256 `de46c4baf4b4dd85ea438bb0f757f21c38841a353506579979bba114311658c3`, 37,802,149,280 bytes, from [ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) at revision `12393612fd4f`).
- **Upstream checkpoint:** ornith-ai/Ornith-1.5-35B-A3B at revision `10fbf86fed7e`.
- **Quantization:** Q8_0 (ornith-ai).
- **Licence:** `mit`, as the ornith-ai/Ornith-1.5-35B-A3B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** The extended float32 comparison failed. Over 2,000 positions at stride 2, mean top-20 KLD was 0.07487 on Metal single-row, 0.07405 batched and 0.07721 on batched CPU (limit 0.05). Top-token matches where the publisher margin exceeded 0.5 nats were 1,548, 1,544 and 1,549 of 1,594 respectively (floor 97%). Both default Metal routes also missed at least one limit on the original 300-position sample. With the publisher's expert choices forced, batched Metal gave 0.00251 mean KLD and 239/239 qualified matches on that sample. This diagnostic required the reference model. Earlier measurements follow. ornith-ai's files against the BF16 parent at 10fbf86f computed in float32 on the CPU (transformers 5.16.1, float32 arithmetic cast at use per decoder block, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files): Q8_0 0.0484 mean KLD / 91.3% top-1 / 97.5% margin-qualified (median 0.0154); Q6_K 0.1033 / 89.0% / 95.8%; Q4_K_M 0.1710 / 83.7% / 92.1%. llama.cpp 36a0e2f on the Q6_K reads 0.1191 with the same spikes (position 338: 5.47 against Runner's 4.69). Tokenizer 0/721 corpus strings and 0/247,091 vocabulary entries against the parent's tokenizer.json; template conformance 24/24 in text and tokens against the file's own template. Record: docs/compat-reports/ornith-1.5-35b-a3b-2026-11-05/README.md.
- **Context tested:** 4096.
- **Known limitations:** The Q8_0 file falls outside the publisher fidelity limits on both CPU and Metal. The chat check and LoRA checks pass independently. CPU, CUDA and Metal for this file (37.8 GB: on a CUDA MIG slice, 1g.24gb, sm_120, the fitted split places part of it on the device). Text only: the vision projector ornith-ai ships beside it is not loaded. The publisher's K-quant files (Q4_K_M, Q6_K) are below the bar on both Runner and llama.cpp, with error spikes at the same positions; the 64 tensors they share at Q6_K (output.weight, 21 ffn_down_exps, 21 ffn_down_shexp, 14 attn_qkv, 7 attn_v) are the suspects, not yet isolated. A system or developer message after the conversation has started is refused, where the file's template drops it silently. ornith-ai's own BF16 GGUF reads 0.026 mean KLD against the same parent (a clean conversion sits near 0), so about half the Q8_0's distance is in the publisher's conversion or the weights it came from; no source revision is declared. Licence: MIT. Metal ran all 40 blocks, including routing and the experts. Mean absolute logit error divided by the mean logit range was 0.00129 with independent routing and 9.17e-06 with the CPU choices fixed (pinned limit 0.001). The device chose different experts in 7/30,400 slots. On 4,509 batched predictions, Metal matched CPU on 4,238 top tokens (4,431 within 0.5 nats, mean KLD 0.037132). Replaying CPU routing changed 3,252 of 1,442,880 expert choices and restored all 4,509 top tokens (mean KLD 4.2359e-05). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 139/143 batched predictions (batched mean top-20 KLD 0.00451). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 134/143 positions exactly and 138/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 4,474 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** A Q8_0 result within both publisher limits over the extended window. The Windows CUDA host's cells; which of the K-quant files' 64 shared Q6_K tensors carries their spikes, and where the BF16 GGUF departs from the parent; task quality and the tool protocol on the real checkpoint.
- **Evidence:** [docs/compat-reports/ornith-1.5-35b-a3b-2026-11-05/README.md](compat-reports/ornith-1.5-35b-a3b-2026-11-05/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/gold-metal-2000.json](compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/gold-metal-2000.json), [docs/compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/gold-controls-2000.json](compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/gold-controls-2000.json), [docs/compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/gold-metal.json](compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/gold-metal.json), [docs/compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/gold-controls.json](compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/gold-controls.json), [docs/compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/README.md](compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.13.0 on 2026-11-05.
- **CPU:** ✅ v1.13.0 2026-11-05 on linux-x86_64-cuda at commit `b3e877035c6c`, output sha256 `aec461cf4146ea46`, [pin](../tests/compatibility/tier-smoke/ornith-1.5-35b-a3b-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.13.0 2026-11-05 on linux-x86_64-cuda at commit `b3e877035c6c`, output sha256 `aec461cf4146ea46`, [pin](../tests/compatibility/tier-smoke/ornith-1.5-35b-a3b-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `2177a008f33e`, output sha256 `aec461cf4146ea46`, [pin](../tests/compatibility/tier-smoke/ornith-1.5-35b-a3b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Phi-3

#### Phi-3.5-mini-instruct (Microsoft)

<a id="phi-3.5-mini-instruct-q4_k_m"></a>
##### `Phi-3.5-mini-instruct-Q4_K_M.gguf`

bartowski's Q4_K_M of Microsoft's Phi-3.5-mini-instruct: against the publisher's BF16 checkpoint computed in float32 it reads 0.0423 ± 0.0025 mean KLD (bootstrap 95% interval 0.0375 to 0.0474) and 98.97% margin-qualified top-1 over 544 positions inside the original 4,096-token context (two windows of 272: 0.0424 and 0.0421; plain top-1 91.4%, CPU), against a bar of 0.05 and 97%. Answers changed against the unquantized file on GSM8K (660 items): 9.85% (lost 35, gained 30). That reading covers one task and two families of about 4B parameters (Phi-3.5-mini and Qwen3.5-4B), its reference is the same checkpoint as a BF16 file run by Runner (1.19.0, CUDA, temperature 0) rather than computed in float32, an answer counts as changed when it is right on one file and wrong on the other, and accuracy alone can point the other way, which is why lost and gained are both shown. With every sequence on the long-context factors (llama.cpp, and CUDA before R4.40.2) a context above 4,096 tokens reads markedly worse (measured on the Q8_0); on the CPU, the Apple GPU and CUDA the factors follow the sequence and a text within 4,096 tokens reads as at -c 4096. The Q8_0 is the fidelity file.

- **File:** `Phi-3.5-mini-instruct-Q4_K_M.gguf` (sha256 `e4165e3a71af97f1b4820da61079826d8752a2088e313af0c7d346796c38eff5`, 2,393,232,672 bytes, from [bartowski/Phi-3.5-mini-instruct-GGUF](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF) at revision `6d70da17e749`).
- **Upstream checkpoint:** microsoft/Phi-3.5-mini-instruct at revision `2fe192450127`.
- **Quantization:** Q4_K_M (bartowski, importance matrix).
- **Licence:** `mit`, as the microsoft/Phi-3.5-mini-instruct model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against Phi3ForCausalLM in float32 on CPU (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, `scripts/gold-logits.py`, top 20, stride 15, two windows from positions 8 and 15). Single-row scoring gave mean KLD 0.042204, 497/544 matching top tokens and 385/389 matches with reference margin above 0.5 nats. Batched scoring gave mean KLD 0.042205, 498/544 matching top tokens and 386/389 matches with reference margin above 0.5 nats. Past 4,096 tokens, a separate window started at position 4,300. Both Metal routes and batched CPU (mean KLD 0.076352) missed the same five high-margin predictions. Single-row scoring gave mean KLD 0.076311, 96/114 matching top tokens and 79/84 matches with reference margin above 0.5 nats. Batched scoring gave mean KLD 0.076355, 97/114 matching top tokens and 79/84 matches with reference margin above 0.5 nats. Both of bartowski's files (revision 6d70da17, with bartowski's importance matrix) against Microsoft's BF16 checkpoint at 2fe19245 computed in float32 on the CPU (transformers 5.16.1, the native Phi3ForCausalLM (no remote code), float32 arithmetic cast at use per decoder block, gold-logits.py, two windows of 272 positions at stride 15 over gold-corpus-2k from 8 and from 15, inside the original 4,096-token context so both sides use LongRoPE's short factors, token-id keyed, Runner CPU score files of 4,096 tokens at -c 4096 from the batched prefill route): Q8_0 pooled 0.0038 ± 0.0003 mean KLD (SE, 544 positions; windows 0.0042 and 0.0033) / 98.5% top-1 / 100% margin-qualified (389/389); Q4_K_M pooled 0.0423 ± 0.0025 (bootstrap 95% 0.0375 to 0.0474; windows 0.0424 and 0.0421) / 91.4% / 98.97% (385/389). LongRoPE's two factor sets: the publisher's reference uses the short factors until the sequence itself passes 4,096 tokens and the long ones for a longer sequence. Measured with the long factors applied from the first token, which is what CUDA did before R4.40.2 with a context above 4,096 and what llama.cpp does: on the same 272 positions of a 4,096-token text the Q8_0 reads 0.0042 mean KLD at -c 4096 (short factors) and 0.2052 at -c 8192 (long factors); llama.cpp 73a43d1 reads 0.0073 and 0.2071. On the CPU and the Apple GPU the set follows the sequence (R4.40.1): on the Q4_K_M at -c 4608 a 1,186-token text scores bit for bit as at -c 4096 (the engine before the change differed at 1,182 of 1,185 positions, 0.61 mean absolute log-probability), and a 4,343-token text scores bit for bit as the long factors alone score it; Apple GPU, Runner against itself, record docs/compat-reports/phi-3.5-mini-instruct-longrope-2026-11-13/per-sequence-2026-11-14.md. Runner's default context, 4,096, uses the short factors. Tokenizer: 0 of 721 corpus strings differ from Microsoft's tokenizer.json at 2fe19245; template family phi3, conformance 16/16 in text and tokens against the publisher's chat template. Record: docs/compat-reports/phi-3.5-mini-instruct-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** Use Q8_0 for longer inputs. On a 6,200-token text, Q4_K_M exceeded the 0.05 mean KLD limit and missed the 97% margin-qualified floor beyond 4,096 tokens on both CPU and Metal. Applying the model's long-context position factors from the first token, as llama.cpp does and as CUDA did before R4.40.2, reads about fifty times further from the publisher's with a context over 4,096 (0.205 against 0.004 mean KLD on the same text, measured on the CPU while it did the same); the publisher's code applies them only once a sequence passes 4,096 tokens. On the CPU, the Apple GPU and CUDA the factors follow the sequence, as in the publisher's code; a reply that grows past 4,096 tokens pauses once while the conversation is computed again with the long factors. CPU, CUDA and Metal for this file (2.39 GB: on a CUDA MIG slice, 1g.24gb, sm_120, all 32 layers on the device). LongRoPE's two factor sets: the publisher's reference uses the short factors until the sequence itself passes 4,096 tokens and the long ones for a longer sequence. Measured with the long factors applied from the first token, which is what CUDA did with a context above 4,096 before R4.40.2 and what llama.cpp does: on the same 272 positions of a 4,096-token text the Q8_0 reads 0.0042 mean KLD at -c 4096 (short factors) and 0.2052 at -c 8192 (long factors); llama.cpp 73a43d1 reads 0.0073 and 0.2071. On CUDA the set follows the sequence too (R4.40.2): on an RTX 5070 host this file at -c 8192 scores a 317-token text bit for bit as at -c 4096 and an 8,051-token text bit for bit as the long factors alone score it (Runner against itself), and several slots of it share one device microbatch with each column on its own set (R4.40.3; four short requests at once, --parallel 4 -c 8192 --kv q8: 348.6 tok/s aggregate, where main read 351.5 with every slot on the long set). On the CPU and the Apple GPU the set follows the sequence (R4.40.1): on the Q4_K_M at -c 4608 a 1,186-token text scores bit for bit as at -c 4096 (the engine before the change differed at 1,182 of 1,185 positions, 0.61 mean absolute log-probability), and a 4,343-token text scores bit for bit as the long factors alone score it; Apple GPU, Runner against itself, record docs/compat-reports/phi-3.5-mini-instruct-longrope-2026-11-13/per-sequence-2026-11-14.md. Runner's default context, 4,096, uses the short factors. On load the file resolves to architecture phi3, template phi3, sampling preset phi3, and the generic tool protocol (Runner has no native tool format for this model). Licence: mit. Metal ran all 32 blocks. Mean absolute logit error was 2.47e-05 of the logit range (limit 0.001). With LongRoPE, single-row Metal matched the CPU top token on 114/114 sampled long positions and 6,195/6,199 overall (all within 0.5 nats). With LongRoPE, batched Metal matched the CPU top token on 113/114 sampled long positions and 6,189/6,199 overall (all within 0.5 nats). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 142/143 batched predictions (batched mean top-20 KLD 2.7e-06). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 132/143 positions exactly and 138/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 225 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The Windows CUDA host's cells and task quality.
- **Evidence:** [docs/compat-reports/1.18.0-2026-11-13-linux-x86_64-phi-3.5-mini-instruct.json](compat-reports/1.18.0-2026-11-13-linux-x86_64-phi-3.5-mini-instruct.json), [docs/compat-reports/phi-3.5-mini-instruct-2026-11-13/README.md](compat-reports/phi-3.5-mini-instruct-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/phi-3.5-mini-instruct/gold-long-cpu.json](compat-reports/metal-training/phi-3.5-mini-instruct/gold-long-cpu.json), [docs/compat-reports/metal-training/phi-3.5-mini-instruct-q4_k_m/gold-metal.json](compat-reports/metal-training/phi-3.5-mini-instruct-q4_k_m/gold-metal.json), [docs/compat-reports/metal-training/phi-3.5-mini-instruct-q4_k_m/gold-metal-15.json](compat-reports/metal-training/phi-3.5-mini-instruct-q4_k_m/gold-metal-15.json), [docs/compat-reports/metal-training/phi-3.5-mini-instruct-q4_k_m/gold-metal-long.json](compat-reports/metal-training/phi-3.5-mini-instruct-q4_k_m/gold-metal-long.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.18.0 on 2026-11-13.
- **CPU:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `e39220e6c656`, output sha256 `429ec866a5f47afc`, [pin](../tests/compatibility/tier-smoke/phi-3.5-mini-instruct-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `e39220e6c656`, output sha256 `429ec866a5f47afc`, [pin](../tests/compatibility/tier-smoke/phi-3.5-mini-instruct-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `d7831f44582d`, output sha256 `429ec866a5f47afc`, [pin](../tests/compatibility/tier-smoke/phi-3.5-mini-instruct-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="phi-3.5-mini-instruct-q8_0"></a>
##### `Phi-3.5-mini-instruct-Q8_0.gguf`

bartowski's Q8_0 of Microsoft's Phi-3.5-mini-instruct, the fidelity file of the two: against the publisher's BF16 checkpoint computed in float32 it reads 0.0038 ± 0.0003 mean KLD and 100% margin-qualified top-1 over 544 positions inside the original 4,096-token context (two windows of 272: 0.0042 and 0.0033; plain top-1 98.5%, CPU), against a bar of 0.05 and 97%. With every sequence on the long-context factors (llama.cpp, and CUDA before R4.40.2) a context above 4,096 tokens reads markedly worse (0.205 at -c 8192); on the CPU, the Apple GPU and CUDA the factors follow the sequence and a text within 4,096 tokens reads as at -c 4096.

- **File:** `Phi-3.5-mini-instruct-Q8_0.gguf` (sha256 `76fbf02f6fe92af57dbd818409bc8a0240026f1f3609bb405c3be94c973fb823`, 4,061,222,688 bytes, from [bartowski/Phi-3.5-mini-instruct-GGUF](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF) at revision `6d70da17e749`).
- **Upstream checkpoint:** microsoft/Phi-3.5-mini-instruct at revision `2fe192450127`.
- **Quantization:** Q8_0 (bartowski, importance matrix recorded; Q8_0 does not use it).
- **Licence:** `mit`, as the microsoft/Phi-3.5-mini-instruct model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against Phi3ForCausalLM in float32 on CPU (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, `scripts/gold-logits.py`, top 20, stride 15, two windows from positions 8 and 15). Single-row scoring gave mean KLD 0.003753, 536/544 matching top tokens and 389/389 matches with reference margin above 0.5 nats. Batched scoring gave mean KLD 0.003689, 536/544 matching top tokens and 389/389 matches with reference margin above 0.5 nats. Past 4,096 tokens, a separate window started at position 4,300. Batched CPU also matched all high-margin predictions (mean KLD 0.0045305). Single-row scoring gave mean KLD 0.0045085, 113/114 matching top tokens and 84/84 matches with reference margin above 0.5 nats. Batched scoring gave mean KLD 0.0047379, 113/114 matching top tokens and 84/84 matches with reference margin above 0.5 nats. Both of bartowski's files (revision 6d70da17, with bartowski's importance matrix) against Microsoft's BF16 checkpoint at 2fe19245 computed in float32 on the CPU (transformers 5.16.1, the native Phi3ForCausalLM (no remote code), float32 arithmetic cast at use per decoder block, gold-logits.py, two windows of 272 positions at stride 15 over gold-corpus-2k from 8 and from 15, inside the original 4,096-token context so both sides use LongRoPE's short factors, token-id keyed, Runner CPU score files of 4,096 tokens at -c 4096 from the batched prefill route): Q8_0 pooled 0.0038 ± 0.0003 mean KLD (SE, 544 positions; windows 0.0042 and 0.0033) / 98.5% top-1 / 100% margin-qualified (389/389); Q4_K_M pooled 0.0423 ± 0.0025 (bootstrap 95% 0.0375 to 0.0474; windows 0.0424 and 0.0421) / 91.4% / 98.97% (385/389). LongRoPE's two factor sets: the publisher's reference uses the short factors until the sequence itself passes 4,096 tokens and the long ones for a longer sequence. Measured with the long factors applied from the first token, which is what CUDA did before R4.40.2 with a context above 4,096 and what llama.cpp does: on the same 272 positions of a 4,096-token text the Q8_0 reads 0.0042 mean KLD at -c 4096 (short factors) and 0.2052 at -c 8192 (long factors); llama.cpp 73a43d1 reads 0.0073 and 0.2071. On the CPU and the Apple GPU the set follows the sequence (R4.40.1): on the Q4_K_M at -c 4608 a 1,186-token text scores bit for bit as at -c 4096 (the engine before the change differed at 1,182 of 1,185 positions, 0.61 mean absolute log-probability), and a 4,343-token text scores bit for bit as the long factors alone score it; Apple GPU, Runner against itself, record docs/compat-reports/phi-3.5-mini-instruct-longrope-2026-11-13/per-sequence-2026-11-14.md. Runner's default context, 4,096, uses the short factors. Tokenizer: 0 of 721 corpus strings differ from Microsoft's tokenizer.json at 2fe19245; template family phi3, conformance 16/16 in text and tokens against the publisher's chat template. Record: docs/compat-reports/phi-3.5-mini-instruct-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** Applying the model's long-context position factors from the first token, as llama.cpp does and as CUDA did before R4.40.2, reads about fifty times further from the publisher's with a context over 4,096 (0.205 against 0.004 mean KLD on the same text, measured on the CPU while it did the same); the publisher's code applies them only once a sequence passes 4,096 tokens. On the CPU, the Apple GPU and CUDA the factors follow the sequence, as in the publisher's code; a reply that grows past 4,096 tokens pauses once while the conversation is computed again with the long factors. CPU, CUDA and Metal for this file (4.06 GB: on a CUDA MIG slice, 1g.24gb, sm_120, all 32 layers on the device). LongRoPE's two factor sets: the publisher's reference uses the short factors until the sequence itself passes 4,096 tokens and the long ones for a longer sequence. Measured with the long factors applied from the first token, which is what CUDA did with a context above 4,096 before R4.40.2 and what llama.cpp does: on the same 272 positions of a 4,096-token text the Q8_0 reads 0.0042 mean KLD at -c 4096 (short factors) and 0.2052 at -c 8192 (long factors); llama.cpp 73a43d1 reads 0.0073 and 0.2071. On the CPU and the Apple GPU the set follows the sequence (R4.40.1): on the Q4_K_M at -c 4608 a 1,186-token text scores bit for bit as at -c 4096 (the engine before the change differed at 1,182 of 1,185 positions, 0.61 mean absolute log-probability), and a 4,343-token text scores bit for bit as the long factors alone score it; Apple GPU, Runner against itself, record docs/compat-reports/phi-3.5-mini-instruct-longrope-2026-11-13/per-sequence-2026-11-14.md. Runner's default context, 4,096, uses the short factors. On load the file resolves to architecture phi3, template phi3, sampling preset phi3, and the generic tool protocol (Runner has no native tool format for this model). Licence: mit. Metal ran all 32 blocks. Mean absolute logit error was 2.06e-05 of the logit range (limit 0.001). With LongRoPE, single-row Metal matched the CPU top token on 114/114 sampled long positions and 6,197/6,199 overall (all within 0.5 nats). With LongRoPE, batched Metal matched the CPU top token on 114/114 sampled long positions and 6,196/6,199 overall (all within 0.5 nats). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 4.23e-05). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 139/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 225 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The Windows CUDA host's cells and task quality.
- **Evidence:** [docs/compat-reports/1.18.0-2026-11-13-linux-x86_64-phi-3.5-mini-instruct.json](compat-reports/1.18.0-2026-11-13-linux-x86_64-phi-3.5-mini-instruct.json), [docs/compat-reports/phi-3.5-mini-instruct-2026-11-13/README.md](compat-reports/phi-3.5-mini-instruct-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/phi-3.5-mini-instruct/gold-long-cpu.json](compat-reports/metal-training/phi-3.5-mini-instruct/gold-long-cpu.json), [docs/compat-reports/metal-training/phi-3.5-mini-instruct-q8_0/gold-metal.json](compat-reports/metal-training/phi-3.5-mini-instruct-q8_0/gold-metal.json), [docs/compat-reports/metal-training/phi-3.5-mini-instruct-q8_0/gold-metal-15.json](compat-reports/metal-training/phi-3.5-mini-instruct-q8_0/gold-metal-15.json), [docs/compat-reports/metal-training/phi-3.5-mini-instruct-q8_0/gold-metal-long.json](compat-reports/metal-training/phi-3.5-mini-instruct-q8_0/gold-metal-long.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.18.0 on 2026-11-13.
- **CPU:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `e39220e6c656`, output sha256 `2365a83ecbfb5eb4`, [pin](../tests/compatibility/tier-smoke/phi-3.5-mini-instruct-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `e39220e6c656`, output sha256 `2365a83ecbfb5eb4`, [pin](../tests/compatibility/tier-smoke/phi-3.5-mini-instruct-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `cf7957994f59`, output sha256 `2365a83ecbfb5eb4`, [pin](../tests/compatibility/tier-smoke/phi-3.5-mini-instruct-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Qwen 3.6

#### Qwen3.6-35B-A3B (Qwen)

<a id="qwen3.6-35b-a3b-q4_k_m"></a>
##### `Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf`

Text only. On bartowski’s Q4_K_M, single-row Metal passed the original 300-position publisher check and batched Metal missed the KLD limit. On 2,000 positions both Metal modes and batched CPU exceeded that limit.

- **File:** `Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf` (sha256 `b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772`, 22,285,080,192 bytes, from [bartowski/Qwen_Qwen3.6-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF) at revision `5c2410d71524`).
- **Upstream checkpoint:** Qwen/Qwen3.6-35B-A3B at revision `995ad96eacd9`.
- **Quantization:** Q4_K_M (bartowski).
- **Licence:** `apache-2.0`, as the Qwen/Qwen3.6-35B-A3B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** New comparison against Qwen’s BF16 checkpoint at 995ad96e in CPU float32 with Transformers 5.16.1 and SDPA. Over the original 300 positions, single-row Metal met both thresholds (mean KLD 0.045569, 209/214 high-margin matches). Batched Metal missed on divergence (0.09656, 209/214). Over 2,000 positions single-row Metal, batched Metal and batched CPU all exceeded the 0.05 limit (mean KLD 0.072603, 0.075996 and 0.07265 respectively). Replaying the publisher’s expert selections on Metal gave 0.0397718 on that sample. This diagnostic uses information unavailable to independent generation. Earlier comparison follows. Both bartowski files against Qwen's BF16 parent at 995ad96e computed in float32 on the CPU (transformers 5.16.1 Qwen3_5MoeForCausalLM, float32 arithmetic cast at use per decoder block, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from CPU score files at a9eaca5f): Q4_K_M 0.0475 mean KLD / 89.0% top-1 / 97.2% margin-qualified, Q8_0 0.0349 / 94.7% / 99.1%. Tokenizer 0/721 corpus strings and 0/247,091 vocabulary entries against Qwen's tokenizer.json, template conformance 23/23 in text and tokens against the file's own chat_template.jinja (the repository's bytes). Record: docs/compat-reports/qwen3.6-35b-a3b-reference-2026-10-31/README.md.
- **Context tested:** 4096.
- **Known limitations:** CPU, CUDA and Metal for this file (CUDA since R4.27 A2, measured on a CUDA MIG slice, 1g.24gb, sm_120, with all 40 blocks on the device: its tier-smoke output is byte-identical to the CPU's). Text only: the vision tower Qwen ships beside it is not loaded. --mtp drafts from the file's NextN head with output unchanged, but is slower than plain decoding on the CPU (20.1 against 26.4 tok/s). Licence: Apache-2.0. Metal ran all 40 blocks, including routing and the experts. Mean absolute logit error divided by the mean logit range was 4.01e-06 with independent routing and 4.01e-06 with the CPU choices fixed (pinned limit 0.001). The device chose different experts in 0/30,400 slots. On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 0.00154). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 139/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 4,210 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The Windows CUDA host's cells (not run: no CUDA consumer host); task quality and the tool protocol on the real checkpoint (the parser is pinned on fixtures only).
- **Evidence:** [docs/compat-reports/qwen35moe-cuda-2026-11-05/README.md](compat-reports/qwen35moe-cuda-2026-11-05/README.md), [docs/compat-reports/qwen3.6-35b-a3b-reference-2026-10-31/README.md](compat-reports/qwen3.6-35b-a3b-reference-2026-10-31/README.md), [docs/compat-reports/qwen35moe-toy-2026-10-30/README.md](compat-reports/qwen35moe-toy-2026-10-30/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/gold-metal.json](compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/gold-metal.json), [docs/compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/gold-controls.json](compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/gold-controls.json), [docs/compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/gold-metal-2000.json](compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/gold-metal-2000.json), [docs/compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/gold-controls-2000.json](compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/gold-controls-2000.json), [docs/compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/README.md](compat-reports/metal-training/qwen3.6-35b-a3b-q4_k_m/README.md).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.13.0 on 2026-11-05.
- **CPU:** ✅ v1.13.0 2026-11-05 on linux-x86_64-cuda at commit `88dd8f7963ba`, output sha256 `f3a25e63edc8ebf7`, [pin](../tests/compatibility/tier-smoke/qwen3.6-35b-a3b-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.13.0 2026-11-05 on linux-x86_64-cuda at commit `88dd8f7963ba`, output sha256 `f3a25e63edc8ebf7`, [pin](../tests/compatibility/tier-smoke/qwen3.6-35b-a3b-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `2eb029a72442`, output sha256 `f3a25e63edc8ebf7`, [pin](../tests/compatibility/tier-smoke/qwen3.6-35b-a3b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Qwen2

#### Qwen2.5-1.5B-Instruct (Qwen)

<a id="qwen2.5-1.5b-instruct-q8_0"></a>
##### `qwen2.5-1.5b-instruct-q8_0.gguf`

The publisher's own q8_0 of Qwen2.5-1.5B-Instruct reads 0.030 mean KLD, nine times bartowski's Q8_0 on the same checkpoint: the publisher folded a per-channel rescaling of the layer norms into the projections before quantizing; in exact arithmetic the same model, but the rescaled weights quantize worse. Against the publisher's BF16 checkpoint computed in float32: 0.0297 ± 0.0012 mean KLD and 99.75% margin-qualified top-1 over 600 positions (two windows of 300: 0.0307 and 0.0287; plain top-1 91.7%, CPU), against a bar of 0.05 and 97%. llama.cpp reads the same file at 0.0324 on window 1 against Runner's 0.0307, so it is the file, not the engine. bartowski's Q8_0 is the fidelity file.

- **File:** `qwen2.5-1.5b-instruct-q8_0.gguf` (sha256 `d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8`, 1,894,532,128 bytes, from [Qwen/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) at revision `91cad51170dc`).
- **Upstream checkpoint:** Qwen/Qwen2.5-1.5B-Instruct at revision `989aa7980e4c`.
- **Quantization:** Q8_0 (the publisher's, no importance matrix).
- **Licence:** `apache-2.0`, as the Qwen/Qwen2.5-1.5B-Instruct model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against Qwen2ForCausalLM in float32 on CPU (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, `scripts/gold-logits.py`, top 20, stride 15, two windows from positions 8 and 15). Single-row scoring gave mean KLD 0.029601, 550/600 matching top tokens and 393/394 matches with reference margin above 0.5 nats. Batched scoring gave mean KLD 0.029588, 550/600 matching top tokens and 393/394 matches with reference margin above 0.5 nats. The publisher's q8_0 (Qwen/Qwen2.5-1.5B-Instruct-GGUF at 91cad511) against Qwen's BF16 checkpoint at 989aa798 computed in float32 on the CPU (transformers 5.16.1, float32 arithmetic cast at use per decoder block, gold-logits.py, two windows of 300 positions at stride 15 over gold-corpus-2k from 8 and from 15, token-id keyed, Runner CPU score files from the batched prefill route): pooled 0.0297 ± 0.0012 mean KLD (SE, 600 positions; windows 0.0307 and 0.0287) / 91.7% top-1 / 99.75% margin-qualified (393/394); llama.cpp 73a43d1 on window 1: 0.0324 / 100%. The publisher's GGUF differs from the checkpoint it is converted from: each layer norm is the checkpoint's times a per-channel factor (mean 1.54 to 1.74 in layers 0, 10 and 27) and q_proj is divided by it, the product equal to the checkpoint's within 0.4 to 0.6% (Q8_0's error), and the file carries an untied output.weight (339 tensors against 338); consistent with an equalization pass before quantizing. In exact arithmetic the same model, the rescaled weights quantize worse: a Q8_0 converted here from the checkpoint with llama.cpp's converter reads 0.0033 (its BF16 0.00011), and bartowski's Q8_0 is byte-identical to that conversion in all 338 tensors. Measured and not admitted: the publisher's q4_k_m (0.0798 ± 0.0036, 96.95% margin-qualified; llama.cpp 0.0931 on window 1) and bartowski's Q4_K_M with its importance matrix (0.0516 ± 0.0025, 97.97%; 73% of bootstrap resamples over 0.05). Tokenizer pre qwen2: 0 of 721 corpus strings and 0 of 150,186 vocabulary entries differ from Qwen's tokenizer.json at 989aa798 (the same tokenizer files as Qwen2.5-7B-Instruct's); template family chatml, conformance 21/21 in text and tokens against the publisher's chat template, the same template as Qwen2.5-7B-Instruct's. Record: docs/compat-reports/qwen2.5-1.5b-instruct-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** CPU, CUDA and Metal for this file (1.89 GB: on a CUDA MIG slice, 1g.24gb, sm_120, all 28 layers on the device; on Metal the pinned reply is byte for byte the CPU's and CUDA's). It reads nine times the KLD of bartowski's Q8_0 of the same checkpoint: the publisher's GGUF carries a rescaling folded into the weights before quantizing. Measured and not admitted: the publisher's q4_k_m (0.0798 ± 0.0036, 96.95% margin-qualified; llama.cpp 0.0931 on window 1) and bartowski's Q4_K_M with its importance matrix (0.0516 ± 0.0025, 97.97%; 73% of bootstrap resamples over 0.05). On load the file resolves to architecture qwen2, tokenizer pre qwen2, template chatml, tool family qwen_json and sampling preset qwen2.5 (temperature 0.7, top_p 0.8, top_k 20, repeat_penalty 1.05). Tool calls use the chatml family's Qwen JSON protocol. Licence: apache-2.0. Metal ran all 28 blocks. Mean absolute logit error was 2.43e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 2.55e-05). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 136/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 197 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The Windows CUDA host's cells, and task quality.
- **Evidence:** [docs/compat-reports/1.18.0-2026-11-13-linux-x86_64-qwen2.5-1.5b-instruct.json](compat-reports/1.18.0-2026-11-13-linux-x86_64-qwen2.5-1.5b-instruct.json), [docs/compat-reports/qwen2.5-1.5b-instruct-2026-11-13/README.md](compat-reports/qwen2.5-1.5b-instruct-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0/gold-metal.json](compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0/gold-metal.json), [docs/compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0/gold-metal-15.json](compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0/gold-metal-15.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.18.0 on 2026-11-13.
- **CPU:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `c00c19c496da`, output sha256 `0308e3d8c0ec344d`, [pin](../tests/compatibility/tier-smoke/qwen2.5-1.5b-instruct-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `c00c19c496da`, output sha256 `0308e3d8c0ec344d`, [pin](../tests/compatibility/tier-smoke/qwen2.5-1.5b-instruct-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `06bd3fe65d01`, output sha256 `0308e3d8c0ec344d`, [pin](../tests/compatibility/tier-smoke/qwen2.5-1.5b-instruct-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="qwen2.5-1.5b-instruct-q8_0-bartowski"></a>
##### `Qwen2.5-1.5B-Instruct-Q8_0.gguf`

bartowski's Q8_0 of Qwen's Qwen2.5-1.5B-Instruct, the fidelity file of the model: against the publisher's BF16 checkpoint computed in float32 it reads 0.0033 ± 0.0003 mean KLD and 100% margin-qualified top-1 over 600 positions (two windows of 300: 0.0032 and 0.0034; plain top-1 98.3%, CPU), against a bar of 0.05 and 97%. Its tensors are byte for byte a Q8_0 converted from the checkpoint with llama.cpp's own converter.

- **File:** `Qwen2.5-1.5B-Instruct-Q8_0.gguf` (sha256 `7185d306cf45956c8c017cd0d3b05ecc6bc18b3ea8eb5c240dce40e87563db7f`, 1,646,573,312 bytes, from [bartowski/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF) at revision `9eadc66189c7`).
- **Upstream checkpoint:** Qwen/Qwen2.5-1.5B-Instruct at revision `989aa7980e4c`.
- **Quantization:** Q8_0 (bartowski, importance matrix recorded; Q8_0 does not use it).
- **Licence:** `apache-2.0`, as the Qwen/Qwen2.5-1.5B-Instruct model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against Qwen2ForCausalLM in float32 on CPU (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, `scripts/gold-logits.py`, top 20, stride 15, two windows from positions 8 and 15). Single-row scoring gave mean KLD 0.0032935, 589/600 matching top tokens and 394/394 matches with reference margin above 0.5 nats. Batched scoring gave mean KLD 0.0033722, 590/600 matching top tokens and 394/394 matches with reference margin above 0.5 nats. bartowski's Q8_0 (revision 9eadc661) against Qwen's BF16 checkpoint at 989aa798 computed in float32 on the CPU (transformers 5.16.1, float32 arithmetic cast at use per decoder block, gold-logits.py, two windows of 300 positions at stride 15 over gold-corpus-2k from 8 and from 15, token-id keyed, Runner CPU score files from the batched prefill route): pooled 0.0033 ± 0.0003 mean KLD (SE, 600 positions; windows 0.0032 and 0.0034) / 98.3% top-1 / 100% margin-qualified (394/394). The publisher's own q8_0 reads 0.0297 ± 0.0012. The publisher's GGUF differs from the checkpoint it is converted from: each layer norm is the checkpoint's times a per-channel factor (mean 1.54 to 1.74 in layers 0, 10 and 27) and q_proj is divided by it, the product equal to the checkpoint's within 0.4 to 0.6% (Q8_0's error), and the file carries an untied output.weight (339 tensors against 338); consistent with an equalization pass before quantizing. In exact arithmetic the same model, the rescaled weights quantize worse: a Q8_0 converted here from the checkpoint with llama.cpp's converter reads 0.0033 (its BF16 0.00011), and bartowski's Q8_0 is byte-identical to that conversion in all 338 tensors. Measured and not admitted: the publisher's q4_k_m (0.0798 ± 0.0036, 96.95% margin-qualified; llama.cpp 0.0931 on window 1) and bartowski's Q4_K_M with its importance matrix (0.0516 ± 0.0025, 97.97%; 73% of bootstrap resamples over 0.05). Tokenizer pre qwen2: 0 of 721 corpus strings and 0 of 150,186 vocabulary entries differ from Qwen's tokenizer.json at 989aa798 (the same tokenizer files as Qwen2.5-7B-Instruct's); template family chatml, conformance 21/21 in text and tokens against the publisher's chat template, the same template as Qwen2.5-7B-Instruct's. Record: docs/compat-reports/qwen2.5-1.5b-instruct-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** CPU, CUDA and Metal for this file (1.65 GB: on a CUDA MIG slice, 1g.24gb, sm_120, all 28 layers on the device; on Metal the pinned reply is byte for byte the CUDA pin's, and the CPU's differs from both after about 30 tokens). The publisher's own Q8_0 reads nine times this file's KLD. Measured and not admitted: the publisher's q4_k_m (0.0798 ± 0.0036, 96.95% margin-qualified; llama.cpp 0.0931 on window 1) and bartowski's Q4_K_M with its importance matrix (0.0516 ± 0.0025, 97.97%; 73% of bootstrap resamples over 0.05). On load the file resolves to architecture qwen2, tokenizer pre qwen2, template chatml, tool family qwen_json and sampling preset qwen2.5 (temperature 0.7, top_p 0.8, top_k 20, repeat_penalty 1.05). Tool calls use the chatml family's Qwen JSON protocol. Licence: apache-2.0. Metal ran all 28 blocks. Mean absolute logit error was 1.99e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 141/143 batched predictions (batched mean top-20 KLD 0.000152). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 141/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 197 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The Windows CUDA host's cells, and task quality.
- **Evidence:** [docs/compat-reports/1.18.0-2026-11-13-linux-x86_64-qwen2.5-1.5b-instruct.json](compat-reports/1.18.0-2026-11-13-linux-x86_64-qwen2.5-1.5b-instruct.json), [docs/compat-reports/qwen2.5-1.5b-instruct-2026-11-13/README.md](compat-reports/qwen2.5-1.5b-instruct-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0-bartowski/gold-metal.json](compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0-bartowski/gold-metal.json), [docs/compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0-bartowski/gold-metal-15.json](compat-reports/metal-training/qwen2.5-1.5b-instruct-q8_0-bartowski/gold-metal-15.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.18.0 on 2026-11-13.
- **CPU:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `c00c19c496da`, output sha256 `c4a53e20abfcc374`, [pin](../tests/compatibility/tier-smoke/qwen2.5-1.5b-instruct-q8_0-bartowski.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `c00c19c496da`, output sha256 `e82cf0278213cd80`, [pin](../tests/compatibility/tier-smoke/qwen2.5-1.5b-instruct-q8_0-bartowski.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `34fa7ca98b54`, output sha256 `e82cf0278213cd80`, [pin](../tests/compatibility/tier-smoke/qwen2.5-1.5b-instruct-q8_0-bartowski.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Qwen3

#### Qwen3-30B-A3B selective precision

<a id="qwen3-30b-a3b-expq4_0-attnq8_0"></a>
##### `Qwen3-30B-A3B-expq4_0-attnq8_0.gguf`

Qwen3-30B-A3B with attention Q8_0 and experts Q4_0, text path: against Qwen's float32 reference over 2,000 positions it reads mean KLD 0.0279 and 98.82% margin-qualified top-1, passing the bar where the official Q4_K_M fails.

- **File:** `Qwen3-30B-A3B-expq4_0-attnq8_0.gguf` (sha256 `df02efa815a74e6207f9e01f2d38272c1e2718bb23aec544709a02a2c7d5b206`, 17,988,417,024 bytes, from [Joakimpalm-Zen/Qwen3-30B-A3B-selective-attnQ8_0-expQ4_0-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen3-30B-A3B-selective-attnQ8_0-expQ4_0-GGUF) at revision `6cdb710bcd55`).
- **Upstream checkpoint:** Qwen/Qwen3-30B-A3B.
- **Quantization:** Q8_0 attention / Q4_0 experts.
- **Licence:** `apache-2.0`, as the Qwen/Qwen3-30B-A3B model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; 760 downloads in 30 days, under the 1,000 bar.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against Qwen/Qwen3-30B-A3B at ad44e777bcd1 (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, float32 on CPU, `scripts/gold-logits.py`, top 20, 2,000 positions from 8 at stride 2 on gold-corpus-2k). Single-row scoring gave mean KLD 0.027343, 1,857/2,000 matching top tokens and 1,508/1,524 matches with a reference margin above 0.5 nats. Batched scoring gave mean KLD 0.027487, 1,853/2,000 matching top tokens and 1,508/1,524 matches with a reference margin above 0.5 nats. Against the archived float32 top-token spellings at the same revision, both Metal routes matched 1,501/1,519 high-margin predictions. Against Qwen/Qwen3-30B-A3B at ad44e777, BF16 weights upcast at use with float32 arithmetic on the CPU (gold-logits.py --upcast-at-use, 2026-11-02, 2,000 positions at stride 2 over gold-corpus-2k, token-id matched; Runner solo CPU --score --score-top 20 at 2c54cf27): this file reads mean KLD 0.0279, 93.00% top-1 and 98.82% margin-qualified top-1. The official Q4_K_M in the same window reads 0.0909 mean KLD and 94.80% margin-qualified top-1. Historical Q8_0-relative comparison, recorded in the 2026-08-15 report (400 positions): 99.50% margin-qualified top-1 and mean KLD 0.0345; a different reference and window, not the current anchor.
- **Context tested:** not recorded.
- **Known limitations:** Metal ran all 48 blocks. Mean absolute logit error divided by the mean logit range was 0.000373 with independent routing and 1.29e-05 with the CPU choices fixed (pinned limit 0.001). The device chose different experts in 22/36,480 slots. On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 0.000318). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 138/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 4,747 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** nothing the audit named
- **Evidence:** [docs/compat-reports/qwen3-30b-a3b-derive-2026-11-02/README.md](compat-reports/qwen3-30b-a3b-derive-2026-11-02/README.md), [tests/compatibility/models.json](../tests/compatibility/models.json), [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts), [docs/compat-reports/metal-training/qwen3-30b-a3b-expq4_0-attnq8_0/gold-metal.json](compat-reports/metal-training/qwen3-30b-a3b-expq4_0-attnq8_0/gold-metal.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `9c80990c12a550f6`, [pin](../tests/compatibility/tier-smoke/qwen3-30b-a3b-expq4_0-attnq8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `96cbfc1b2c19`, output sha256 `9c80990c12a550f6`, [pin](../tests/compatibility/tier-smoke/qwen3-30b-a3b-expq4_0-attnq8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

#### Qwen3-4B

<a id="qwen3-4b-q4_k_m-bartowski"></a>
##### `Qwen_Qwen3-4B-Q4_K_M.gguf`

Below the float32 fidelity bar in both Metal scoring modes and the batched CPU control. This is the Q4_K_M base named on the published Qwen3-4B tool-use adapter card. Release checks exercise it with the adapter.

- **File:** `Qwen_Qwen3-4B-Q4_K_M.gguf` (sha256 `fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3`, 2,497,280,960 bytes, from [bartowski/Qwen_Qwen3-4B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3-4B-GGUF) at revision `cb76885dc66d`).
- **Upstream checkpoint:** Qwen/Qwen3-4B at revision `1cfa9a720891`.
- **Quantization:** Q4_K_M (bartowski).
- **Licence:** `apache-2.0`, as the Qwen/Qwen3-4B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal missed the publisher fidelity bar (mean KLD at most 0.05 and margin-qualified top-1 at least 97%) with single-row and batched scoring. The reference was Qwen/Qwen3-4B at 1cfa9a720891 (Transformers 5.16.1, SDPA, BF16 weights cast at use, float32 on CPU, `scripts/gold-logits.py`, top 20, 2,000 positions from 8 at stride 2 on gold-corpus-2k). Single-row scoring gave mean KLD 0.051659, 1,776/2,000 matching top tokens and 1,477/1,541 matches with a reference margin above 0.5 nats. Batched scoring gave mean KLD 0.051626, 1,776/2,000 matching top tokens and 1,477/1,541 matches with a reference margin above 0.5 nats. On the 29 held-out prompts from Joakimpalm-Zen/Qwen3-4B-ToolUse-LoRA-training-record at 199ae554eef5 (data/eval.jsonl, raw completions at temperature 0, up to 64 tokens, no tools executed), the extracted JSON matched the expected calls for 20/29 Metal and 20/29 CPU replies. Scoring the entire text as JSON gave 0/29 and 0/29 respectively. The two backends returned identical bytes on 29/29. Replies hit the token limit in 29/29 Metal and 29/29 CPU cases. Batched CPU gave mean KLD 0.051659 and 1,477/1,541 high-margin matches. Batched Metal with dense prefill GEMM disabled (`RUNNER_METAL_MM=0`) gave mean KLD 0.051652 and 1,477/1,541 high-margin matches.
- **Context tested:** 4096.
- **Known limitations:** The extracted-call score counts matching JSON objects even when the reply continues. All 29 base-model Metal completions reached the 64-token limit. The earlier 8 GB run paged weights from disk with other applications open. Metal ran all 36 blocks. The mean absolute logit difference from CPU was 2.95e-05 of the mean logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 142/143 batched predictions (batched mean top-20 KLD 1.26e-06). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 136/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 253 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** CUDA cell.
- **Evidence:** [docs/compat-reports/1.7.0-2026-10-28-macos-arm64-qwen3-4b-q4_k_m-bartowski.json](compat-reports/1.7.0-2026-10-28-macos-arm64-qwen3-4b-q4_k_m-bartowski.json), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/qwen3-4b-q4_k_m-bartowski/gold-metal.json](compat-reports/metal-training/qwen3-4b-q4_k_m-bartowski/gold-metal.json), [docs/compat-reports/metal-training/qwen3-4b-q4_k_m-bartowski/gold-controls.json](compat-reports/metal-training/qwen3-4b-q4_k_m-bartowski/gold-controls.json).
- **Validation run:** on macos-arm64-metal, metal backend; last run 1.26.0 on 2026-12-20.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `95be9f33ca7dbafb`, [pin](../tests/compatibility/tier-smoke/qwen3-4b-q4_k_m-bartowski.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `95be9f33ca7dbafb`, [pin](../tests/compatibility/tier-smoke/qwen3-4b-q4_k_m-bartowski.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `b85029932aec`, output sha256 `95be9f33ca7dbafb`, [pin](../tests/compatibility/tier-smoke/qwen3-4b-q4_k_m-bartowski.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

#### Qwen3-4B Runner ToolUse

<a id="qwen3-4b-runner-tooluse-merged-q8_0"></a>
##### `merged-Q8_0.gguf`

The Qwen3-4B tool-use adapter merged into its Q4_K_M base and saved as Q8_0 missed both float32 fidelity thresholds on Metal. The tool-use client loop passed on CUDA.

- **File:** `merged-Q8_0.gguf` (sha256 `b9d21e525d91b20a1fc3437cf34c7ecfa03afda722d960b95bcfd113f2b7ea02`, 4,280,405,440 bytes, from [Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M](https://huggingface.co/Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M) in `merged/` at revision `5902b309ee51`).
- **Upstream checkpoint:** Qwen/Qwen3-4B.
- **Quantization:** Q8_0.
- **Licence:** `apache-2.0`, as the Qwen/Qwen3-4B model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; 639 downloads in 30 days, under the 1,000 bar.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal missed the fidelity bar against the reconstructed adapted parent (mean KLD at most 0.05 and margin-qualified top-1 at least 97%) with single-row and batched scoring. The reference used Qwen/Qwen3-4B at 1cfa9a720891 (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, float32 on CPU, `scripts/gold-logits.py`, top 20, 2,000 positions from 8 at stride 2 on gold-corpus-2k). For this reconstructed reference, the published rank-8 adapter was applied to the unquantized Qwen parent in float32. Each of the 252 attention and MLP projections adds 2 × B(A(x)) before the next operation. Runner reproduced the published Q8_0 merge byte for byte from the Q4_K_M base and this adapter. To isolate the merge step, the Q8_0 file was compared with the same base serving the adapter on Metal. Over 4,095 predictions, single-row and batched scoring matched 4,042 and 4,049 top tokens respectively. All other picks were within 0.5 nats of the live adapter’s best token. Mean top-20 KLD was 0.001094 and 0.001086 respectively (scripts/kld-compare-raw.py). Against the reconstructed parent, single-row scoring gave mean KLD 0.050511, 1,789/2,000 matching top tokens and 1,474/1,522 matches with a reference margin above 0.5 nats. Batched scoring gave mean KLD 0.050491, 1,788/2,000 matching top tokens and 1,473/1,522 matches with a reference margin above 0.5 nats. On the 29 held-out prompts from the tool-use training record at 199ae554eef5 (data/eval.jsonl, raw completions at temperature 0, up to 64 tokens, no tools executed), the extracted JSON matched the expected calls for 29/29 Metal and 29/29 CPU replies. Scoring the entire text as JSON gave 0/29 and 0/29 respectively. The two backends returned identical bytes on 29/29. Replies hit the token limit in 29/29 Metal and 29/29 CPU cases. The merged and live-adapter Metal replies matched byte for byte on all 29 prompts. Batched CPU gave mean KLD 0.050521 and 1,474/1,522 high-margin matches. Batched Metal with dense prefill GEMM disabled (`RUNNER_METAL_MM=0`) gave mean KLD 0.050516 and 1,474/1,522 high-margin matches.
- **Context tested:** not recorded.
- **Known limitations:** The Q8_0 merge includes quantization of the original Q4_K_M base. The fidelity comparison uses an unquantized parent with the adapter applied. The held-out check scores the extracted call even if generation continues. Metal ran all 36 blocks. The mean absolute logit difference from CPU was 2.16e-05 of the mean logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 5.09e-06). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 142/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 253 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** nothing the audit named
- **Evidence:** [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md), [docs/adaptation-engine.md](adaptation-engine.md), [docs/compat-reports/metal-training/qwen3-4b-runner-tooluse-merged-q8_0/gold-metal.json](compat-reports/metal-training/qwen3-4b-runner-tooluse-merged-q8_0/gold-metal.json), [docs/compat-reports/metal-training/qwen3-4b-runner-tooluse-merged-q8_0/gold-controls.json](compat-reports/metal-training/qwen3-4b-runner-tooluse-merged-q8_0/gold-controls.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `aa1a1647a3e4b534`, [pin](../tests/compatibility/tier-smoke/qwen3-4b-runner-tooluse-merged-q8_0.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `aa1a1647a3e4b534`, [pin](../tests/compatibility/tier-smoke/qwen3-4b-runner-tooluse-merged-q8_0.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `f98d9d7ff8b1`, output sha256 `aa1a1647a3e4b534`, [pin](../tests/compatibility/tier-smoke/qwen3-4b-runner-tooluse-merged-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="qwen3-4b-runner-tooluse-lora"></a>
##### `Qwen3-4B-ToolUse-LoRA.gguf`

The separate Qwen3-4B tool-use adapter on its Q4_K_M base met the mean KLD threshold and fell short of the required 97% high-margin agreement on CPU and Metal (96.91%).

- **File:** `Qwen3-4B-ToolUse-LoRA.gguf` (sha256 `ea38f80c33d381c9aa62c874920d2fa058dd307e7186e9b7c347d782f35b88e4`, 66,094,752 bytes, from [Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M](https://huggingface.co/Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M) at revision `5902b309ee51`).
- **Upstream checkpoint:** Qwen/Qwen3-4B.
- **Quantization:** adapter (F32/F16 LoRA tensors).
- **Licence:** `apache-2.0`, as the Qwen/Qwen3-4B model card states it.
- **Runs with:** [Qwen3-4B](#qwen3-4b-q4_k_m-bartowski), loaded beside it with `--lora`; the smoke and its pin are of that composed run.
- **Published, with a limit:** Outside the four families selected for active validation. Compatibility and prior results are retained.
- **Features claimed:** adapters. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal missed the fidelity bar against the reconstructed adapted parent (mean KLD at most 0.05 and margin-qualified top-1 at least 97%) with single-row and batched scoring. The reference used Qwen/Qwen3-4B at 1cfa9a720891 (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, float32 on CPU, `scripts/gold-logits.py`, top 20, 2,000 positions from 8 at stride 2 on gold-corpus-2k). For this reconstructed reference, the published rank-8 adapter was applied to the unquantized Qwen parent in float32. Each of the 252 attention and MLP projections adds 2 × B(A(x)) before the next operation. Runner reproduced the published Q8_0 merge byte for byte from the Q4_K_M base and this adapter. To isolate the merge step, the Q8_0 file was compared with the same base serving the adapter on Metal. Over 4,095 predictions, single-row and batched scoring matched 4,042 and 4,049 top tokens respectively. All other picks were within 0.5 nats of the live adapter’s best token. Mean top-20 KLD was 0.001094 and 0.001086 respectively (scripts/kld-compare-raw.py). Against the reconstructed parent, single-row scoring gave mean KLD 0.049976, 1,785/2,000 matching top tokens and 1,475/1,522 matches with a reference margin above 0.5 nats. Batched scoring gave mean KLD 0.049974, 1,786/2,000 matching top tokens and 1,475/1,522 matches with a reference margin above 0.5 nats. On the 29 held-out prompts from the tool-use training record at 199ae554eef5 (data/eval.jsonl, raw completions at temperature 0, up to 64 tokens, no tools executed), the extracted JSON matched the expected calls for 29/29 Metal and 29/29 CPU replies. Scoring the entire text as JSON gave 0/29 and 0/29 respectively. The two backends returned identical bytes on 29/29. Replies hit the token limit in 29/29 Metal and 29/29 CPU cases. The merged and live-adapter Metal replies matched byte for byte on all 29 prompts. Batched CPU gave mean KLD 0.049973 and 1,475/1,522 high-margin matches. Batched Metal with dense prefill GEMM disabled (`RUNNER_METAL_MM=0`) gave mean KLD 0.049974 and 1,475/1,522 high-margin matches.
- **Context tested:** 512.
- **Known limitations:** The Q8_0 merge includes quantization of the original Q4_K_M base. The fidelity comparison uses an unquantized parent with the adapter applied. The held-out check scores the extracted call even if generation continues. Metal ran all 36 blocks. The mean absolute logit difference from CPU was 2.37e-05 of the mean logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 1.78e-05). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 140/143 positions exactly and 143/143 within 0.5 nats on both sides. Training continued the published adapter with `--initial-adapter`. Both its initial effect and the subsequent update changed scores. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 253 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** nothing the audit named
- **Evidence:** [docs/adaptation-engine.md](adaptation-engine.md), [docs/lora.md](lora.md), [tests/compatibility/tier-smoke/qwen3-4b-runner-tooluse-lora.macos-arm64-metal.metal.txt](../tests/compatibility/tier-smoke/qwen3-4b-runner-tooluse-lora.macos-arm64-metal.metal.txt), [docs/compat-reports/metal-training/qwen3-4b-runner-tooluse-lora/gold-metal.json](compat-reports/metal-training/qwen3-4b-runner-tooluse-lora/gold-metal.json), [docs/compat-reports/metal-training/qwen3-4b-runner-tooluse-lora/gold-controls.json](compat-reports/metal-training/qwen3-4b-runner-tooluse-lora/gold-controls.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.25.0 on 2026-12-12.
- **CPU:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `9a878ce06241ebaa`, [pin](../tests/compatibility/tier-smoke/qwen3-4b-runner-tooluse-lora.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `9a878ce06241ebaa`, [pin](../tests/compatibility/tier-smoke/qwen3-4b-runner-tooluse-lora.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `94d64395b51f`, output sha256 `9a878ce06241ebaa`, [pin](../tests/compatibility/tier-smoke/qwen3-4b-runner-tooluse-lora.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

#### Qwen3-Coder-30B-A3B keep-120

<a id="qwen3-coder-30b-a3b-instruct-keep120-q4_k_m"></a>
##### `Qwen3-Coder-30B-A3B-Instruct-keep120-Q4_K_M.gguf`

An expert-pruned Qwen3-Coder-30B-A3B (120 of 128 experts kept) at Q4_K_M, text path: it passes the original and the current fidelity bar against its unpruned Q4_K_M parent.

- **File:** `Qwen3-Coder-30B-A3B-Instruct-keep120-Q4_K_M.gguf` (sha256 `3ac8568224a15ea49db6affdd195ba48e8b2d7c6325c7849b9829381e89163a1`, 17,531,967,808 bytes, from [Joakimpalm-Zen/Qwen3-Coder-30B-A3B-Instruct-keep120-Q4_K_M-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen3-Coder-30B-A3B-Instruct-keep120-Q4_K_M-GGUF) at revision `3fd968c75417`).
- **Upstream checkpoint:** Qwen/Qwen3-Coder-30B-A3B-Instruct.
- **Quantization:** Q4_K_M, 120 experts.
- **Licence:** `apache-2.0`, as the Qwen/Qwen3-Coder-30B-A3B-Instruct model card states it.
- **Published, with a limit:** Policy decision 2026-10-27: Tier 1 follows pull; 813 downloads in 30 days, under the 1,000 bar.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against Qwen/Qwen3-Coder-30B-A3B-Instruct at b2cff646eb4b (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, float32 on CPU, `scripts/gold-logits.py`, top 20, 2,000 positions from 8 at stride 2 on gold-corpus-2k). The reference retains all 128 experts. Differences include both pruning and quantization. Single-row scoring gave mean KLD 0.026267, 1,856/2,000 matching top tokens and 1,492/1,501 matches with a reference margin above 0.5 nats. Batched scoring gave mean KLD 0.025805, 1,855/2,000 matching top tokens and 1,491/1,501 matches with a reference margin above 0.5 nats. On this pruned file both CPU and Metal passed the five HTTP checks from tests/test_qwen3_coder_tools.py using the detected template. The checks cover call structure and streaming, including truncation handling. On Metal, the requested text and count in a save_note call matched in required and auto mode. On CPU, the requested text and count in a save_note call matched in required and auto mode. Batched CPU gave mean KLD 0.026072 and 1,493/1,501 high-margin matches. Batched Metal with dense and expert prefill GEMMs disabled (`RUNNER_METAL_MM=0 RUNNER_METAL_MOE_MM=0`) gave mean KLD 0.026091 and 1,491/1,501 high-margin matches. For a second float32 reference, the published keep-120 plan at 3fd968c75417 selected rows in Qwen’s unquantized router and both expert banks before scoring. All 5,760 router rows matched the GGUF exactly. Single-row Metal against that pruned reference gave mean KLD 0.025803 and 1,482/1,489 high-margin matches. Batched Metal against that pruned reference gave mean KLD 0.025443 and 1,481/1,489 high-margin matches. The earlier comparison used an unpruned quantized parent.
- **Context tested:** not recorded.
- **Known limitations:** Metal ran all 48 blocks. Mean absolute logit error divided by the mean logit range was 0.00153 with independent routing and 1.1e-05 with the CPU choices fixed (pinned limit 0.001). The device chose different experts in 17/36,480 slots. On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 142/143 single-row and 140/143 batched predictions (batched mean top-20 KLD 0.00129). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 134/143 positions exactly and 142/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 4,549 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** nothing the audit named
- **Evidence:** [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts), [docs/compat-reports/metal-training/qwen3-coder-30b-a3b-instruct-keep120-q4_k_m/gold-metal.json](compat-reports/metal-training/qwen3-coder-30b-a3b-instruct-keep120-q4_k_m/gold-metal.json), [docs/compat-reports/metal-training/qwen3-coder-30b-a3b-instruct-keep120-q4_k_m/gold-controls.json](compat-reports/metal-training/qwen3-coder-30b-a3b-instruct-keep120-q4_k_m/gold-controls.json), [docs/compat-reports/metal-training/qwen3-coder-30b-a3b-instruct-keep120-q4_k_m/gold-keep120.json](compat-reports/metal-training/qwen3-coder-30b-a3b-instruct-keep120-q4_k_m/gold-keep120.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `f049d30f2e67e4a9`, [pin](../tests/compatibility/tier-smoke/qwen3-coder-30b-a3b-instruct-keep120-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `df5dd88edbfa`, output sha256 `f049d30f2e67e4a9`, [pin](../tests/compatibility/tier-smoke/qwen3-coder-30b-a3b-instruct-keep120-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Qwen3.6

#### Qwen3.8-35B-A3B-Distill (empero-ai's finetune of Qwen3.6-35B-A3B)

<a id="empero-qwen3.8-35b-a3b-distill-q6_k"></a>
##### `Qwen3.8-35B-A3B-Q6_K.gguf`

Text path only (the vision projector is not loaded): empero-ai's Q6_K of its Qwen3.8-35B-A3B-Distill, a finetune of Qwen3.6-35B-A3B and not a Qwen release, which passes the fidelity bar: against empero-ai's BF16 parent computed in float32 it reads 0.0336 mean KLD and 98.6% margin-qualified top-1 (bars 0.05 and 97%, 300 positions, CPU). The publisher's Q4_K_M and Q5_K_M miss (0.128 and 0.051).

- **File:** `Qwen3.8-35B-A3B-Q6_K.gguf` (sha256 `0bb743311ee5d58eeeeff67d42d0e62a52347539e825ceb320d1a2178003f47b`, 29,208,731,296 bytes, from [empero-ai/Qwen3.8-35B-A3B-Distill-GGUF](https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill-GGUF) at revision `b1f9d1dcc3de`).
- **Upstream checkpoint:** empero-ai/Qwen3.8-35B-A3B-Distill at revision `bcc2dbe2f21b`.
- **Quantization:** Q6_K (empero-ai).
- **Licence:** `apache-2.0`, as the empero-ai/Qwen3.8-35B-A3B-Distill model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against empero-ai/Qwen3.8-35B-A3B-Distill at bcc2dbe2f21b, computed in float32 on CPU (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, top 20 by token ID, 300 positions from 8 at stride 15 on gold-corpus-2k), single-row Metal gave mean KLD 0.033394, 275/300 matching top tokens and 219/222 matching where the reference margin exceeded 0.5 nats. Batched Metal gave mean KLD 0.03732, 276/300 matching top tokens and 219/222 matching where the reference margin exceeded 0.5 nats. Single-row Metal matched 219/222 high-margin top-token spellings in the archived reference. Batched Metal matched 219/222 high-margin top-token spellings in the archived reference. Batched CPU gave mean KLD 0.033607 and 219/222 high-margin matches. Batched Metal with dense and expert prefill GEMMs disabled gave mean KLD 0.033327 and 219/222 high-margin matches. In the first 100 samples, the respective mean KLDs for single-row Metal, batched Metal, batched CPU and batched Metal without those GEMMs were 0.055223, 0.06533, 0.055265, 0.055235. High-margin matches out of 69 were 66, 66, 66, 66. All four configurations missed the same three high-margin tokens at positions 353, 1,133 and 1,403. empero-ai's files against the BF16 parent at bcc2dbe2 computed in float32 on the CPU (transformers 5.16.1, float32 arithmetic cast at use per decoder block, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files): Q6_K 0.0336 mean KLD / 91.7% top-1 / 98.6% margin-qualified; Q5_K_M 0.0508 / 89.3% / 95.5%; Q4_K_M 0.1278 / 85.0% / 94.6%. Tokenizer 0/721 corpus strings and 0/247,091 vocabulary entries against the publisher's tokenizer.json, which uses the qwen2 split (R4.27.5); template conformance 23/23 in text and tokens against the file's own template, which is Qwen3.6-35B-A3B's byte for byte. Record: docs/compat-reports/empero-qwen3.8-35b-a3b-distill-2026-11-06/README.md.
- **Context tested:** 4096.
- **Known limitations:** CPU, CUDA and Metal for this file (29.2 GB: on a CUDA MIG slice, 1g.24gb, sm_120, the fitted split places 34 of 40 blocks on the device). A partial split runs some layers on the CPU, where compiler codegen changes the last bits, and that flips a greedy choice only where the prompt meets a near-tie. Text only: the vision projector empero-ai ships beside it is not loaded. A finetune, not a Qwen release: empero-ai's off-policy distillation (SFT on teacher traces) of Qwen3.6-35B-A3B; the name is the publisher's. Its tokenizer reads with the qwen2 split by R4.27.5's rule, keyed on header fields empero-ai's converter wrote (general.name "Ours", the empero-ai tag, the base model's URL); a requant that rewrites them reads the qwen35 split. The publisher's Q4_K_M (0.128) and Q5_K_M (0.051) miss the bar; its Q4_K_M reads 2.7x the base's Q4_K_M by the same method (bartowski's, 0.0475), not examined further. A system message after the conversation has started is refused, as the template refuses it. Licence: apache-2.0. The Metal tool-protocol check used the served preset and a 400-token limit. Cases A, B and C passed in buffered and streaming modes. With the embedded head enabled, Metal accepted 21 of 22 proposals at draft width 2. A 32-token greedy run produced identical output on CPU and Metal, including after an injected draft failure. A two-layer offload request kept the head on CPU. Metal ran all 40 blocks, including routing and the experts. Mean absolute logit error divided by the mean logit range was 0.00062 with independent routing and 4.03e-06 with the CPU choices fixed (pinned limit 0.001). The device chose different experts in 12/30,400 slots. On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 142/143 batched predictions (batched mean top-20 KLD 0.000103). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 139/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 4,282 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Windows CUDA results and task quality on the real checkpoint.
- **Evidence:** [docs/compat-reports/empero-qwen3.8-35b-a3b-distill-2026-11-06/README.md](compat-reports/empero-qwen3.8-35b-a3b-distill-2026-11-06/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/empero-qwen3.8-35b-a3b-distill-q6_k/gold-metal.json](compat-reports/metal-training/empero-qwen3.8-35b-a3b-distill-q6_k/gold-metal.json), [docs/compat-reports/metal-training/empero-qwen3.8-35b-a3b-distill-q6_k/gold-controls.json](compat-reports/metal-training/empero-qwen3.8-35b-a3b-distill-q6_k/gold-controls.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.21.0 on 2026-11-21.
- **CPU:** ✅ v1.21.0 2026-11-21 on linux-x86_64-cuda at commit `7b0d9e4cd938`, output sha256 `4ac464a064329c34`, [pin](../tests/compatibility/tier-smoke/empero-qwen3.8-35b-a3b-distill-q6_k.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.21.0 2026-11-21 on linux-x86_64-cuda at commit `7b0d9e4cd938`, output sha256 `f3a25e63edc8ebf7`, [pin](../tests/compatibility/tier-smoke/empero-qwen3.8-35b-a3b-distill-q6_k.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `8c38fff0b288`, output sha256 `f3a25e63edc8ebf7`, [pin](../tests/compatibility/tier-smoke/empero-qwen3.8-35b-a3b-distill-q6_k.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

#### Sage-A1.5 (InternScience's, built on Qwen3.6-35B-A3B and Agents-A1)

<a id="sage-a1.5-q6_k"></a>
##### `Sage-A1.5-Q6_K.gguf`

Text path only (the vision projector is not loaded): InternScience's Q6_K of its Sage-A1.5, which its publisher built on Qwen3.6-35B-A3B and InternScience's Agents-A1 and which is not a Qwen release, passes the fidelity bar: against InternScience's BF16 parent computed in float32 it reads 0.0395 mean KLD and 97.9% margin-qualified top-1 (bars 0.05 and 97%, 300 positions, CPU). The publisher's Q4_K_M misses (0.145).

- **File:** `Sage-A1.5-Q6_K.gguf` (sha256 `6862a4df34d209fc83d454f491460a4ebac23d1778c563b3266acf81bcd2397e`, 29,208,731,872 bytes, from [InternScience/Sage-A1.5-Q6_K-GGUF](https://huggingface.co/InternScience/Sage-A1.5-Q6_K-GGUF) at revision `8dfbf093a3e2`).
- **Upstream checkpoint:** InternScience/Sage-A1.5 at revision `0e3205cf441c`.
- **Quantization:** Q6_K (InternScience).
- **Licence:** `apache-2.0`, as the InternScience/Sage-A1.5 model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against InternScience/Sage-A1.5 at 0e3205cf441c, computed in float32 on CPU (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, top 20 by token ID, 300 positions from 8 at stride 15 on gold-corpus-2k), single-row Metal gave mean KLD 0.038679, 286/300 matching top tokens and 234/238 matching where the reference margin exceeded 0.5 nats. Batched Metal gave mean KLD 0.037774, 289/300 matching top tokens and 235/238 matching where the reference margin exceeded 0.5 nats. Single-row Metal matched 235/239 high-margin top-token spellings in the archived reference. Batched Metal matched 236/239 high-margin top-token spellings in the archived reference. Batched CPU gave mean KLD 0.03899 and 234/238 high-margin matches. Batched Metal with dense and expert prefill GEMMs disabled gave mean KLD 0.038019 and 234/238 high-margin matches. In the final 100 samples, the respective mean KLDs for single-row Metal, batched Metal, batched CPU and batched Metal without those GEMMs were 0.051953, 0.042936, 0.052422, 0.051651. High-margin matches out of 79 were 77, 77, 77, 77. InternScience's files against the BF16 parent at 0e3205cf computed in float32 on the CPU (transformers 5.16.1, float32 arithmetic cast at use per decoder block, gold-logits.py, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, Runner CPU score files): Q6_K 0.0395 mean KLD / 95.3% top-1 / 97.9% margin-qualified; Q4_K_M 0.1445 / 84.3% / 92.5%. Tokenizer 0/721 corpus strings and 0/247,091 vocabulary entries against the publisher's tokenizer.json (the qwen35 split, as its header labels it); template conformance 25/25 in text and tokens against the file's own template, Qwen3.6-35B-A3B's with a verification switch. Record: docs/compat-reports/sage-a1.5-2026-11-06/README.md.
- **Context tested:** 4096.
- **Known limitations:** CPU, CUDA and Metal for this file (29.2 GB: on a CUDA MIG slice, 1g.24gb, sm_120, the fitted split places 34 of 40 blocks on the device). Text only: the vision projector InternScience ships beside it is not loaded. Not a Qwen release: InternScience's Sage-A1.5, built by its publisher on Qwen3.6-35B-A3B and InternScience's Agents-A1 (both apache-2.0); the GGUF's internal name is "Agents A1.5". The template's verification switch (chat_template_kwargs verification) is not served: such a request does not get the verification trigger the template appends to the system message. The file carries Qwen's NextN predictor block, consumed only with --mtp. The publisher's Q4_K_M (0.145) misses the bar. A system message after the conversation has started is refused, as the template refuses it. Licence: apache-2.0. The Metal tool-protocol check used the served preset and a 400-token limit. The buffered prose-then-call case reached the token limit without a parsed call. The other five checks passed. At temperature zero, the same case passed with automatic tool selection on CPU and Metal in both modes. Requiring the tool produced a call without the requested prose on both backends. With the embedded head enabled, Metal accepted 18 of 26 proposals at draft width 2. A 32-token greedy run produced identical output on CPU and Metal, including after an injected draft failure. A two-layer offload request kept the head on CPU. Metal ran all 40 blocks, including routing and the experts. Mean absolute logit error divided by the mean logit range was 3.06e-06 with independent routing and 3.12e-06 with the CPU choices fixed (pinned limit 0.001). The device chose different experts in 6/30,400 slots. On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 142/143 batched predictions (batched mean top-20 KLD 0.000391). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 138/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 4,222 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** Windows CUDA results and task quality on the real checkpoint.
- **Evidence:** [docs/compat-reports/sage-a1.5-2026-11-06/README.md](compat-reports/sage-a1.5-2026-11-06/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/sage-a1.5-q6_k/gold-metal.json](compat-reports/metal-training/sage-a1.5-q6_k/gold-metal.json), [docs/compat-reports/metal-training/sage-a1.5-q6_k/gold-controls.json](compat-reports/metal-training/sage-a1.5-q6_k/gold-controls.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.14.0 on 2026-11-06.
- **CPU:** ✅ v1.14.0 2026-11-06 on linux-x86_64-cuda at commit `e11ffcaddcb4`, output sha256 `0341fe4d30b107df`, [pin](../tests/compatibility/tier-smoke/sage-a1.5-q6_k.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.14.0 2026-11-06 on linux-x86_64-cuda at commit `e11ffcaddcb4`, output sha256 `0341fe4d30b107df`, [pin](../tests/compatibility/tier-smoke/sage-a1.5-q6_k.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `bc3e8ce1ffe4`, output sha256 `0341fe4d30b107df`, [pin](../tests/compatibility/tier-smoke/sage-a1.5-q6_k.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Qwen3.6-27B

#### Qwen3.6-27B

<a id="qwen3.6-27b-q4_k_m"></a>
##### `Qwen3.6-27B-Q4_K_M.gguf`

Metal missed the publisher fidelity bar in single-row and batched scoring. ggml-org's Q4_K_M (a third-party conversion, llama.cpp b15ca93; no publisher GGUF exists) runs below the fidelity bar: against Qwen's BF16 parent in float32, mean KLD 0.129 and margin-qualified top-1 95.9% (Runner), 0.154 / 93.8% (llama.cpp), where the bar is 0.05 / 97%, and the gap grows with depth. The file itself is the distance: against Runner's Q8_0 it reads top-20 KL 0.101, top-1 89.3%. The fidelity file is ggml-org's Q8_0, row qwen3.6-27b-q8_0 (Runner 0.0273 / 99.59%).

- **File:** `Qwen3.6-27B-Q4_K_M.gguf` (sha256 `65b753ea835627f7b511143c6ceb976525c7f21f5df8c664bc0a9c23d1c49921`, 19,095,766,304 bytes, from [ggml-org/Qwen3.6-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF) at revision `1132d03976d8`).
- **Upstream checkpoint:** Qwen/Qwen3.6-27B at revision `6a9e13bd6fc8`.
- **Quantization:** Q4_K_M (ggml-org).
- **Licence:** `apache-2.0`, as the Qwen/Qwen3.6-27B model card states it.
- **Features claimed:** text, tools. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal missed the publisher fidelity bar in single-row and batched scoring. Against Qwen/Qwen3.6-27B at 6a9e13bd6fc8, computed in float32 on CPU (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, top 20 by token ID, 300 positions from 8 at stride 15 on gold-corpus-2k), single-row Metal gave mean KLD 0.12878, 268/300 matching top tokens and 231/241 matching where the reference margin exceeded 0.5 nats. Batched Metal gave mean KLD 0.1285, 269/300 matching top tokens and 232/241 matching where the reference margin exceeded 0.5 nats. Single-row Metal matched 231/241 high-margin top-token spellings in the archived reference. Batched Metal matched 232/241 high-margin top-token spellings in the archived reference. Over the final 100 positions the respective mean KLDs were 0.15145 and 0.15083. Batched CPU gave mean KLD 0.1288 and 231/241 high-margin matches. Batched Metal with dense and expert prefill GEMMs disabled gave mean KLD 0.12878 and 231/241 high-margin matches. In the first 100 samples, the respective mean KLDs for single-row Metal, batched Metal, batched CPU and batched Metal without those GEMMs were 0.093837, 0.093873, 0.093817, 0.093824. High-margin matches out of 80 were 78, 78, 78, 78. In the middle 100 samples, the respective mean KLDs for single-row Metal, batched Metal, batched CPU and batched Metal without those GEMMs were 0.14107, 0.1408, 0.14111, 0.14107. High-margin matches out of 80 were 76, 76, 76, 76. In the final 100 samples, the respective mean KLDs for single-row Metal, batched Metal, batched CPU and batched Metal without those GEMMs were 0.15145, 0.15083, 0.15147, 0.15145. High-margin matches out of 81 were 77, 78, 77, 77. All four configurations missed the same nine high-margin tokens. Only batched Metal with the default prefill kernels matched the publisher at position 3,338. Against Qwen's BF16 checkpoint Qwen/Qwen3.6-27B in float32 at use on the CPU (transformers 5.16.1's Qwen3_5ForCausalLM, gold-logits.py --upcast-at-use, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, no special prefix, the Runner sides from chunked CPU score files; the Gated DeltaNet cross-chunk check of row 1 passes on 5.16.1): Q4_K_M 0.1288 mean KLD / 89.33% top-1 / 95.85% margin-qualified, below the bar (0.05 / 97%) and growing with depth; Q8_0 0.0273 / 98.00% / 99.59%, passing (one reference near-tie at position 1,238 carries most of the mean: without it 0.0082). llama.cpp 73a43d1 reads 0.1539 / 93.78% on the Q4_K_M and 0.0626 / 98.34% on the Q8_0, both below the bar; Runner is the closer by per-position KLD on both (p 0.0008, p 1.9e-24). The files are ggml-org's conversions (llama.cpp b15ca93), no publisher GGUF exists. Record: docs/compat-reports/qwen3.6-27b-2026-11-04/README.md.
- **Context tested:** 9216.
- **Known limitations:** Below the fidelity bar on both engines (the file, not the engine), worst past position 2,000 (0.156 on Runner). A third party's conversion with --no-mtp: the MTP and dflash heads and the vision mmproj files are not in the row. Tool gate case C streamed misses on a reasoning budget at temperature 1.0 (the qwen36 preset; no call parsed); A, B and C buffered pass. The RUNNER_CUDA_ATTN_TC_WIDE route (#574) is not measured on this head_dim-256 model. Context past the gold window's 4,509 tokens and task quality are not measured. The Metal tool-protocol check used the served preset and a 400-token limit. The streamed prose-then-call case reached the token limit without a parsed call. The other five checks passed. At temperature zero, the same case passed with automatic tool selection on CPU and Metal in both modes. Requiring the tool produced a call without the requested prose on both backends. Metal ran all 64 blocks. Mean absolute logit error was 1.02e-05 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 1.33e-05). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 141/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 497 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The CPU cell on this file; the #574 wide-head route on this model; the MTP head, dflash and vision; context past 4,509 tokens; task quality.
- **Evidence:** [docs/compat-reports/qwen3.6-27b-2026-11-04/README.md](compat-reports/qwen3.6-27b-2026-11-04/README.md), [docs/compat-reports/metal-training/qwen3.6-27b-q4_k_m/gold-metal.json](compat-reports/metal-training/qwen3.6-27b-q4_k_m/gold-metal.json), [docs/compat-reports/metal-training/qwen3.6-27b-q4_k_m/gold-controls.json](compat-reports/metal-training/qwen3.6-27b-q4_k_m/gold-controls.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.12.0 on 2026-11-04.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.12.0 2026-11-04 on linux-x86_64-cuda at commit `7567c9486df7`, output sha256 `877a19216b6da899`, [pin](../tests/compatibility/tier-smoke/qwen3.6-27b-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `628d4178c3fa`, output sha256 `877a19216b6da899`, [pin](../tests/compatibility/tier-smoke/qwen3.6-27b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="qwen3.6-27b-q8_0"></a>
##### `Qwen3.6-27B-Q8_0.gguf`

ggml-org's Q8_0 (a third-party conversion, llama.cpp b15ca93; no publisher GGUF exists), the fidelity file of Qwen3.6-27B: against Qwen's BF16 parent in float32, mean KLD 0.0273 and margin-qualified top-1 99.59% (Runner; one reference near-tie carries most of the mean, 0.0082 without it); llama.cpp reads 0.0626 / 98.34%, above the bar; Runner is the closer at 239 of 300 positions. 28.6 GB of weights: larger than a 24 GB device, so its cell is the CPU.

- **File:** `Qwen3.6-27B-Q8_0.gguf` (sha256 `73f8260284708ed78ae266df672288b6ad1f2c73ec7ffeb7514b5cecdba646c9`, 28,595,762,464 bytes, from [ggml-org/Qwen3.6-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF) at revision `1132d03976d8`).
- **Upstream checkpoint:** Qwen/Qwen3.6-27B at revision `6a9e13bd6fc8`.
- **Quantization:** Q8_0 (ggml-org).
- **Licence:** `apache-2.0`, as the Qwen/Qwen3.6-27B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Against Qwen/Qwen3.6-27B at 6a9e13bd6fc8, computed in float32 on CPU (Transformers 5.16.1, sdpa attention, BF16 weights cast at use, top 20 by token ID, 300 positions from 8 at stride 15 on gold-corpus-2k), single-row Metal gave mean KLD 0.027271, 294/300 matching top tokens and 240/241 matching where the reference margin exceeded 0.5 nats. Batched Metal gave mean KLD 0.027408, 294/300 matching top tokens and 240/241 matching where the reference margin exceeded 0.5 nats. Single-row Metal matched 240/241 high-margin top-token spellings in the archived reference. Batched Metal matched 240/241 high-margin top-token spellings in the archived reference. Over the final 100 positions the respective mean KLDs were 0.0069844 and 0.0068981. Batched CPU gave mean KLD 0.027275 and 240/241 high-margin matches. Batched Metal with dense and expert prefill GEMMs disabled gave mean KLD 0.02725 and 240/241 high-margin matches. In the first 100 samples, the respective mean KLDs for single-row Metal, batched Metal, batched CPU and batched Metal without those GEMMs were 0.06743, 0.067419, 0.067445, 0.067369. High-margin matches out of 80 were 79, 79, 79, 79. Position 1,238 alone accounted for more than half of the first 100 samples' total KLD in each run (5.707 to 5.744 nats at that position). The publisher margin was 0.405 nats there. The only high-margin miss in all four runs was position 428. Against Qwen's BF16 checkpoint Qwen/Qwen3.6-27B in float32 at use on the CPU (transformers 5.16.1's Qwen3_5ForCausalLM, gold-logits.py --upcast-at-use, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, no special prefix, the Runner sides from chunked CPU score files; the Gated DeltaNet cross-chunk check of row 1 passes on 5.16.1): Q4_K_M 0.1288 mean KLD / 89.33% top-1 / 95.85% margin-qualified, below the bar (0.05 / 97%) and growing with depth; Q8_0 0.0273 / 98.00% / 99.59%, passing (one reference near-tie at position 1,238 carries most of the mean: without it 0.0082). llama.cpp 73a43d1 reads 0.1539 / 93.78% on the Q4_K_M and 0.0626 / 98.34% on the Q8_0, both below the bar; Runner is the closer by per-position KLD on both (p 0.0008, p 1.9e-24). The files are ggml-org's conversions (llama.cpp b15ca93), no publisher GGUF exists. Record: docs/compat-reports/qwen3.6-27b-2026-11-04/README.md.
- **Context tested:** 9216.
- **Known limitations:** 28.6 GB of weights: on a 24 GB device it runs as a partial offload, which is not measured. A third party's conversion with --no-mtp: the MTP and dflash heads and the vision mmproj files are not in the row. Context past the gold window's 4,509 tokens and task quality are not measured. The Metal tool-protocol check used the served preset and a 400-token limit. Cases A, B and C passed in buffered and streaming modes. Metal ran all 64 blocks. Mean absolute logit error was 9.85e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 3.39e-07). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 141/143 positions exactly and 143/143 within 0.5 nats on both sides. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 497 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** The CUDA cell (a partial offload on a 24 GB device); the MTP head, dflash and vision; context past 4,509 tokens; task quality.
- **Evidence:** [docs/compat-reports/qwen3.6-27b-2026-11-04/README.md](compat-reports/qwen3.6-27b-2026-11-04/README.md), [docs/compat-reports/metal-training/qwen3.6-27b-q8_0/gold-metal.json](compat-reports/metal-training/qwen3.6-27b-q8_0/gold-metal.json), [docs/compat-reports/metal-training/qwen3.6-27b-q8_0/gold-controls.json](compat-reports/metal-training/qwen3.6-27b-q8_0/gold-controls.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.12.0 on 2026-11-04.
- **CPU:** ✅ v1.12.0 2026-11-04 on linux-x86_64-cuda at commit `7567c9486df7`, output sha256 `877a19216b6da899`, [pin](../tests/compatibility/tier-smoke/qwen3.6-27b-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `378655bd528c`, output sha256 `877a19216b6da899`, [pin](../tests/compatibility/tier-smoke/qwen3.6-27b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Qwen3.8

#### Qwen3.8-27B

<a id="qwen3.8-27b-gsq-rco-iq3_s-recovered"></a>
##### `Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered.gguf`

Reads 0.41 mean KLD against Qwen's float32 reference, 8x the bar; a learned derivative, not a faithful quantization. ISTA-DASLab's GSQ-RCO IQ3_S of Qwen3.8-27B (codes and scales fitted on calibration data) with every quantised block's fp16 scales retrained against the BF16 parent, text path: it predicts the reference corpus better than its parent (perplexity 21.54 against 73.29) and reads closer to the parent than the unmodified source file.

- **File:** `Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered.gguf` (sha256 `873df48dd3ecf205f73c29716e80fbe766e4202ef4ed394b2c24607a8628458f`, 11,771,546,784 bytes, from [Joakimpalm-Zen/Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered-GGUF) at revision `7b10f923a7f7`).
- **Upstream checkpoint:** Qwen/Qwen3.8-27B at revision `1d4bf0f2ff60`.
- **Quantization:** IQ3_S codebook mix, recovered scales.
- **Licence:** `apache-2.0`, as the Qwen/Qwen3.8-27B model card states it.
- **Published, with a limit:** Owner decision 2026-11-04 (R4.32): outside the fidelity bar against the publisher's float32 reference (0.41 mean KLD); maintained on report.
- **Features claimed:** text, tools (qwen38). A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** On the same 300 gold-corpus-2k positions (start 8, stride 15, top 20 by token ID), single-row Metal, batched Metal, batched CPU and batched Metal with prefill GEMMs disabled all missed the publisher fidelity targets. Mean KLDs were 0.41244, 0.4117, 0.41246 and 0.41245. Of 234 positions above a 0.5-nat reference margin, the four runs matched 200, 199, 200 and 200 respectively. Batched Metal reproduced all 300 archived predictions for the recovered file. Single-row Metal reproduced 299. Against Qwen/Qwen3.8-27B@1d4bf0f2 in float32: mean KLD 0.4119, margin-qualified top-1 85.04% in the house window and 0.4084 / 86.12% at positions 4000-5999 (the unmodified source file: 0.5616 / 82.48% and 0.4718 / 86.36%; Wilcoxon on KLD p 1.7e-10 and 0.0017); corpus perplexity 21.54, source 53.48, parent 73.29. A fresh BF16 GGUF of the parent reads 0.00002 / 100%. Beneath it, the earlier anchor: against the project's BF16 GGUF on 500 short Wikitext-2 prefixes, 0.0450 KLD and 97.80% margin-qualified top-1 (plain top-1 87.20%).
- **Context tested:** not recorded.
- **Known limitations:** Outside the fidelity bar against the publisher's float32 reference (mean KLD 0.41 against a bar of 0.05; margin-qualified top-1 85-86% against 97%). A learned derivative fitted on calibration data: its perplexity on the reference corpus is below the parent's. The 500-prefix anchor does not describe longer or other text. The Metal tool-protocol check used the served preset and a 400-token limit. Cases A, B and C passed in buffered and streaming modes. Metal ran all 64 blocks. Mean absolute logit error was 6.81e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 2.25e-06). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 143/143 positions exactly and 143/143 within 0.5 nats on both sides. Over 4,509 predictions on the same corpus, single-row Metal, batched Metal and batched Metal without prefill GEMMs agreed with batched CPU on 4,509, 4,503 and 4,509 top tokens respectively. Every disagreement was within 0.5 nats on both sides. The largest absolute change in target log probability for default batched Metal was 0.7437 nats at position 4,282. Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 497 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** A CPU row on the file.
- **Evidence:** [docs/compat-reports/r4.32-qwen38-iq3s-reference-2026-11-04/README.md](compat-reports/r4.32-qwen38-iq3s-reference-2026-11-04/README.md), [docs/granite-42-qwen38-cert-2026-09-06.md](granite-42-qwen38-cert-2026-09-06.md), [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/qwen3.8-27b-gsq-rco-iq3_s-recovered/gold-metal.json](compat-reports/metal-training/qwen3.8-27b-gsq-rco-iq3_s-recovered/gold-metal.json), [docs/compat-reports/metal-training/qwen3.8-27b-gsq-rco-iq3_s-recovered/gold-controls.json](compat-reports/metal-training/qwen3.8-27b-gsq-rco-iq3_s-recovered/gold-controls.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `6bc726d37ed11e94`, [pin](../tests/compatibility/tier-smoke/qwen3.8-27b-gsq-rco-iq3_s-recovered.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `6f307ee2f1a0`, output sha256 `6bc726d37ed11e94`, [pin](../tests/compatibility/tier-smoke/qwen3.8-27b-gsq-rco-iq3_s-recovered.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="qwen3.8-27b-mtp-q8_0"></a>
##### `Qwen3.8-27B-MTP-Q8_0.gguf`

The NextN/MTP predictor head for Qwen3.8-27B, loaded with --draft mtp:FILE beside a trunk: it only proposes tokens, so the text is the trunk's own greedy output; it is a speed feature, not a model.

- **File:** `Qwen3.8-27B-MTP-Q8_0.gguf` (sha256 `89e31f13400bac27b888f10bab02ff4d8da1f8610fa078dc32f9f3f0d2b6f6c9`, 3,164,006,784 bytes, from [Joakimpalm-Zen/Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered-GGUF) at revision `7b10f923a7f7`).
- **Upstream checkpoint:** Qwen/Qwen3.8-27B.
- **Quantization:** Q8_0.
- **Licence:** `apache-2.0`, as the Qwen/Qwen3.8-27B model card states it.
- **Runs with:** [Qwen3.8-27B](#qwen3.8-27b-gsq-rco-iq3_s-recovered), loaded beside it with `--draft mtp:FILE`; the smoke and its pin are of that composed run.
- **Published, with a limit:** Outside the four families selected for active validation. Compatibility and prior results are retained.
- **Features claimed:** mtp. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** The trunk's greedy output is the reference: the head proposes, the trunk's verify walk decides, so greedy text with and without the head is the same.
- **Context tested:** not recorded.
- **Known limitations:** This head proposes tokens for the recovered IQ3_S trunk. The trunk's published fidelity limits still apply. In a 32-token greedy check at draft width 2, Metal accepted 19 of 26 proposals. Plain decoding, CPU and Metal drafting, and a run with one injected head failure produced identical text. A partial layer request ran the head on CPU. LoRA applies to the trunk only.
- **Still missing:** nothing the audit named
- **Evidence:** [MANUAL.md#placement-and-memory](../MANUAL.md#placement-and-memory).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.25.0 on 2026-12-12.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `6bc726d37ed11e94`, [pin](../tests/compatibility/tier-smoke/qwen3.8-27b-mtp-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `f0dfe52ea9aa`, output sha256 `6bc726d37ed11e94`, [pin](../tests/compatibility/tier-smoke/qwen3.8-27b-mtp-q8_0.macos-arm64-metal.metal.txt)
- **Trunk LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **Trunk LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="qwen3.8-27b-ud-q4_k_m"></a>
##### `Qwen3.8-27B-UD-Q4_K_M.gguf`

Unsloth’s dynamic Q4_K_M of Qwen3.8-27B passed the earlier text comparison against the Q8_0 sibling. Both CPU and Metal missed the direct publisher fidelity target on the longer sample. CUDA measurements on this architecture used other quantizations.

- **File:** `Qwen3.8-27B-UD-Q4_K_M.gguf` (sha256 `322e194ff79741c7baa497c240f677f54b201b0efab44ca8e50f122b39123482`, 16,464,440,224 bytes, from [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) at revision `4ca720788d1e`).
- **Upstream checkpoint:** Qwen/Qwen3.8-27B.
- **Quantization:** UD-Q4_K_M (with 4 IQ3_S tensors).
- **Licence:** `apache-2.0`, as the Qwen/Qwen3.8-27B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** On gold-corpus-2k, single-row Metal, batched Metal, batched CPU and batched Metal without prefill GEMMs all missed the publisher fidelity targets. Against Qwen/Qwen3.8-27B@1d4bf0f2 in float32 on CPU (300 samples from position 8 at stride 15, top 20 by token ID), mean KLDs were 0.20586, 0.20492, 0.20602 and 0.20606 respectively. Each run matched 272/300 predictions and 224/234 with a reference margin above 0.5 nats. All four missed the same ten high-margin positions. Positions 2,243, 3,068 and 4,298 account for 50.3% of the single-row KLD total. On the same file and token IDs, CPU llama.cpp b344b48 (256-token batches) matched single-row Metal on 279/300 top predictions, 285/300 within 0.5 nats on both sides. Of the three largest outliers, the two engines agreed only at 3,068. Family: Qwen3.5-0.8B bf16 against Qwen's float32 reference, 100% margin-qualified top-1 (1.5.0 golden pass). This file: UD-Q4_K_M vs Q8_0 bar PASS (100 positions, mean KLD 0.0016, top-1 100%); tokenizer 0/721, template 21/21.
- **Context tested:** not recorded.
- **Known limitations:** The Metal tool-protocol check used the served preset and a 400-token limit. Cases A, B and C passed in buffered and streaming modes. With the embedded head enabled, Metal accepted 19 of 26 proposals at draft width 2. A 32-token greedy run produced identical output on CPU and Metal, including after an injected draft failure. A two-layer offload request kept the head on CPU. Metal ran all 64 blocks. Mean absolute logit error was 8.84e-06 of the logit range (limit 0.001). On `tests/fixtures/gold-corpus-2k.txt`, Metal matched the CPU top token on 143/143 single-row and 143/143 batched predictions (batched mean top-20 KLD 9.84e-07). Using the same token IDs, Metal agreed with llama.cpp b344b48 on CPU at 138/143 positions exactly and 143/143 within 0.5 nats on both sides. Over 4,509 predictions on the same corpus, single-row Metal, batched Metal and batched Metal without prefill GEMMs agreed with batched CPU on 4,508, 4,503 and 4,508 top tokens respectively. Only position 507 exceeded the 0.5-nat disagreement margin. Batched Metal picked `0` at both batch sizes 16 and 64, moving the target log probability by 10.2 nats relative to batched CPU. CPU, single-row Metal and `RUNNER_METAL_MM=0` picked `core`. A separate publisher check at positions 496–527 and CPU llama.cpp both picked `8` there (publisher margin 0.469 nats). Four rank-8 LoRA steps (`--train-gpu`, `--corpus-tokens`) used Metal for all 497 recorded weights. The losses and adapter bytes matched CPU. Both adapters reloaded on Metal. A CPU checkpoint saved after step two also resumed on Metal and reproduced the final adapter bytes.
- **Still missing:** A CPU row on the file.
- **Evidence:** [docs/granite-42-qwen38-cert-2026-09-06.md](granite-42-qwen38-cert-2026-09-06.md), [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md), [docs/compat-reports/metal-training/qwen3.8-27b-ud-q4_k_m/gold-metal.json](compat-reports/metal-training/qwen3.8-27b-ud-q4_k_m/gold-metal.json), [docs/compat-reports/metal-training/qwen3.8-27b-ud-q4_k_m/gold-controls.json](compat-reports/metal-training/qwen3.8-27b-ud-q4_k_m/gold-controls.json), [docs/compat-reports/metal-training/qwen3.8-27b-ud-q4_k_m/gold-position-507.json](compat-reports/metal-training/qwen3.8-27b-ud-q4_k_m/gold-position-507.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `44ffbc5ccee57adc`, [pin](../tests/compatibility/tier-smoke/qwen3.8-27b-ud-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `0b7f124e65ed`, output sha256 `44ffbc5ccee57adc`, [pin](../tests/compatibility/tier-smoke/qwen3.8-27b-ud-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

#### Experimental: Qwen3.8-Flash-Next

<a id="qwen3.8-flash-next-gsq-rco-iq3_s"></a>
##### `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (2 parts)

Experimental: ISTA-DASLab's IQ3_S trunk of Qwen3.8-Flash-Next, the file the published MTP head was built for and the one the qwen4exp admission evidence measured; maintained on report, and run on every release only as that head's trunk in its composed smoke.

- **File:** `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (sha256 `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`, 54,817,524,224 bytes, from [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) in `IQ3_S/` at revision `ed59f92082b1`); `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` (sha256 `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`, 28,800,138,432 bytes, from [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) in `IQ3_S/` at revision `ed59f92082b1`).
- **Licence:** `qwen-community-1.0`, as the Qwen/Qwen3.8-Flash-Next model card states it.

<a id="qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head"></a>
##### `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf` (4 parts)

Experimental: part 2 of this 4-part set was republished on 2026-12-08 with metadata that agrees with part 1, its tensor bytes unchanged; releases 1.22.0 to 1.24.0 refused the earlier part 2 (`split GGUF part 2/4 is from another set`). On the CPU, Runner 1.24.0 loads the published set and answers the pinned 48-token request with the same 223 bytes (sha256 `d10ba25da7047454`), with and without `--mtp`, as the 2-part trunk ([qwen3.8-flash-next-gsq-rco-iq3_s](#qwen3.8-flash-next-gsq-rco-iq3_s)) with the standalone head ([qwen3.8-flash-next-mtp-q8_0](#qwen3.8-flash-next-mtp-q8_0), `--mtp-file`) gives on the same build. The four-part file also reproduces these 223 bytes on opt-in Metal. Its publisher fidelity check missed both targets on CPU and Metal.

- **File:** `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf` (sha256 `522632bbb6f2c353621762be5bd48b270b1ff9fe60a9630bd47d5ef097aa0fa2`, 26,481,462,400 bytes, from [Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF) in `trunk-with-head/` at revision `edf4496e9248`); `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00002-of-00004.gguf` (sha256 `1bf19aeb071d34889f4a2a0b176fe7be85f2d3dafcb7192a4f5414a94af6e337`, 28,347,013,600 bytes, from [Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF) in `trunk-with-head/` at revision `edf4496e9248`); `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00003-of-00004.gguf` (sha256 `53ada4d2c3f2e189ce209520ecad0ae9649028b19e6bb9a55a021613b204e93b`, 28,800,138,432 bytes, from [Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF) in `trunk-with-head/` at revision `edf4496e9248`); `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00004-of-00004.gguf` (sha256 `3a8c77474c82c5e81212ef3c5ef2330e75413cc60241d600fcfd87e4e2143b66`, 2,803,798,784 bytes, from [Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF) in `trunk-with-head/` at revision `edf4496e9248`).
- **Upstream checkpoint:** Qwen/Qwen3.8-Flash-Next.
- **Quantization:** IQ3_S codebook mix with the MTP head (4 parts).
- **Licence:** `qwen-community-1.0`, as the Qwen/Qwen3.8-Flash-Next model card states it.
- **Published, with a limit:** Outside the four families selected for active validation. Compatibility and prior results are retained.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Publisher float32 smoke comparison against `Qwen/Qwen3.8-Flash-Next@de4b8e4d` using `scripts/qwen4-reference.py` on CPU (Transformers 5.27.0, eager, full vocabulary). On the first 1,024 tokens of gold-corpus-2k, CPU and ordered Metal each scored 827/1,023 top tokens correctly against the reference, with mean KLD 0.194235 and 701/792 (88.51%) agreement above a 0.5-nat margin. This missed the joint targets of at most 0.05 mean KLD and at least 97% high-margin agreement.
- **Context tested:** 2048.
- **Known limitations:** Text only. This GSQ-RCO IQ3_S derivative defaults to CPU. Enable Metal explicitly. With `RUNNER_QWEN4_METAL=1` and `RUNNER_QWEN4_METAL_CPU_ORDER=1` at context 2,048, Metal matched CPU top tokens and reported target log probabilities at all 143 and 1,023 positions, comparing single-row and batched runs separately. Metal ran projections, attention scores and values, and the DeltaNet recurrence. Softmax and DeltaNet gates used the host. Without CPU ordering, single-row Metal agreed with CPU on 138/143 top tokens (maximum target log probability difference 1.2378 nats) and with llama.cpp `b344b48` on 130/143 (139/143 within 0.5 nats on both sides). The embedded MTP head matched CPU text, with 12 of 24 proposals accepted and all 26 head runs using Metal for products and attention. Four rank-8 LoRA updates with `--train-gpu` placed all 5,963 tracked weight tensors on Metal. Losses and adapter bytes matched CPU, including a restart on Metal from the second CPU checkpoint step. The reloaded adapter ran on Metal with no host adapter calls.
- **Still missing:** Full-context Metal validation and publisher fidelity within the stated targets.
- **Evidence:** [docs/qwen4exp-admission-evidence/README.md](qwen4exp-admission-evidence/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head/ordered-short.json](compat-reports/metal-training/qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head/ordered-short.json), [docs/compat-reports/metal-training/qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head/ordered-publisher.json](compat-reports/metal-training/qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head/ordered-publisher.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.25.0 on 2026-12-12.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `d10ba25da7047454`, [pin](../tests/compatibility/tier-smoke/qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `4aec87a4b4ee`, output sha256 `d10ba25da7047454`, [pin](../tests/compatibility/tier-smoke/qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="qwen3.8-flash-next-mtp-q8_0"></a>
##### `Qwen3.8-Flash-Next-MTP-Q8_0.gguf`

Experimental: the NextN/MTP head for Qwen3.8-Flash-Next as a companion file for --draft mtp:FILE, built from the publisher's BF16 checkpoint for ISTA-DASLab's IQ3_S trunk, whose qwen4exp architecture is admitted with its publisher float32 comparison still unmeasured; no gate has run on it.

- **File:** `Qwen3.8-Flash-Next-MTP-Q8_0.gguf` (sha256 `cd2f837a63f0b6ea1d951976e161fc40648932ffaf59194aed3557175638000b`, 4,165,605,056 bytes, from [Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF) at revision `c104e6579031`).
- **Upstream checkpoint:** Qwen/Qwen3.8-Flash-Next.
- **Quantization:** Q8_0.
- **Licence:** `qwen-community-1.0`, as the Qwen/Qwen3.8-Flash-Next model card states it.
- **Runs with:** [Qwen3.8-Flash-Next](#qwen3.8-flash-next-gsq-rco-iq3_s), loaded beside it with `--draft mtp:FILE`; the smoke and its pin are of that composed run.
- **Published, with a limit:** Outside the four families selected for active validation. Compatibility and prior results are retained.
- **Features claimed:** mtp. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison is feasible and owed):** The trunk's greedy output is the reference: the head proposes and the trunk decides. The trunk itself is experimental (see the trunk row).
- **Context tested:** not recorded.
- **Known limitations:** Use the two-part trunk with this companion. The four-part export already carries a head. With `RUNNER_QWEN4_METAL=1`, Metal ran all 2,093 head projections and 24 attention calls in a 32-token greedy check at draft width 2. The trunk accepted 20 of 24 proposals. Plain decoding, CPU and Metal drafting, and a run with one injected head failure produced identical text. LoRA verdicts refer to the trunk.
- **Still missing:** The trunk's comparison with the publisher's float32 model is still outstanding.
- **Evidence:** [MANUAL.md#placement-and-memory](../MANUAL.md#placement-and-memory).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.25.0 on 2026-12-12.
- **CPU:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `d10ba25da7047454`, [pin](../tests/compatibility/tier-smoke/qwen3.8-flash-next-mtp-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): --draft mtp decoding on CUDA needs the whole trunk on the device; the IQ3_S trunk this head runs with holds 18 of 48 layers on a 24 GB device, and the partial split refuses with an error naming --gpu off (Linux CUDA host, 2026-10-25, runner f960e470). The head is smoked on the CPU path of the same class.
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `4f9dd08743f1`, output sha256 `d10ba25da7047454`, [pin](../tests/compatibility/tier-smoke/qwen3.8-flash-next-mtp-q8_0.macos-arm64-metal.metal.txt)
- **Trunk LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **Trunk LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Qwen4

#### Qwen4-35B-A3B

<a id="qwen4-35b-a3b-gsq-rco-q2_k_xl"></a>
##### `Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf` (2 parts)

Reads 0.1636 mean KLD on raw text, 0.1456 on chat, and 0.0642 at 32K depth against Qwen's float32 reference (outside the 0.05 bar). ISTA-DASLab's GSQ-RCO-Q2_K_XL of Qwen4-35B-A3B (2 parts, 40.96 GB BF16 n-gram table in host RAM), text path: fits 40/40 layers on 16 GB CUDA beside 48-64 GB host RAM.

- **File:** `Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf` (sha256 `a8b4b6a39d44fb17547b1fecf2882d59cd9b49de3c2c67ac666c2cbccfc28de8`, 14,462,927,136 bytes, from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) at revision `5ad37d0645bf`); `Qwen4-35B-A3B-ngram-BF16.gguf` (sha256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`, 40,960,917,696 bytes, from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) in `ngram/` at revision `5ad37d0645bf`).
- **Upstream checkpoint:** Qwen/Qwen4-35B-A3B at revision `e45bb9529f2e`.
- **Quantization:** GSQ-RCO-Q2_K_XL (2 parts, BF16 n-gram table).
- **Licence:** `apache-2.0`, as the Qwen/Qwen4-35B-A3B model card states it.
- **Features claimed:** text, reasoning, tools (qwen4). A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Publisher float32 smoke comparison against `Qwen/Qwen4-35B-A3B@e45bb952` using `scripts/qwen4-reference.py` on CPU (Transformers 5.27.0, eager, full vocabulary). On the first 1,024 tokens of gold-corpus-2k, CPU and ordered Metal each scored 831/1,023 top tokens correctly against the reference, with mean KLD 0.177321 and 695/765 (90.85%) agreement above a 0.5-nat margin. This missed the joint targets of at most 0.05 mean KLD and at least 97% high-margin agreement. Family: Qwen/Qwen4-35B-A3B@e45bb952 lossless BF16 GGUF against the publisher's float32 reference (Transformers 5.27.0): 9.3e-12 mean KLD on gold raw and 3.7e-12 on gold chat on CUDA; tokenizer 0/14,219, chat template 0/465. This file (40/40 CUDA, f16 KV): gold raw 0.1636 KLD (91.81% margin>=0.5 top-1), gold chat 0.1456 (92.87%), 32K depth 0.0642 (96.79%).
- **Context tested:** 33215.
- **Known limitations:** Outside the fidelity bar against Qwen's float32 reference (0.1636 raw / 0.1456 chat / 0.0642 depth against 0.05). Its 40.96 GB BF16 n-gram table stays in host RAM (32.6 GiB hot set at 33K f16, 38.8 GiB at 1M fp4), requiring 48-64 GB system RAM beside a 16 GB GPU. Text path only. The Metal chat smoke used RUNNER_QWEN4_METAL=1 at 512 tokens on macOS ARM64. The published n-gram part must be accessible under the standard second-shard filename. With `RUNNER_QWEN4_METAL=1` and `RUNNER_QWEN4_METAL_CPU_ORDER=1` at context 4,096, Metal matched CPU top tokens and reported target log probabilities at all 143 and 1,023 positions, comparing single-row and batched runs separately. Metal ran projections, attention scores and values, and the DeltaNet recurrence. Softmax and DeltaNet gates used the host. Without CPU ordering, single-row Metal agreed with CPU on 143/143 top tokens (maximum target log probability difference 0.00025749 nats) and with llama.cpp `b344b48` on 129/143 (140/143 within 0.5 nats on both sides). Four rank-8 LoRA updates with `--train-gpu` placed all 4,366 tracked weight tensors on Metal. Losses and adapter bytes matched CPU, including a restart on Metal from the second CPU checkpoint step. The reloaded adapter ran on Metal with no host adapter calls.
- **Still missing:** Fidelity within the 0.05 house bar.
- **Evidence:** [MANUAL.md#support-matrix](../MANUAL.md#support-matrix), [CHANGELOG.md](../CHANGELOG.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md](compat-reports/inkling2-qwen4-metal-2026-12-12/README.md), [docs/compat-reports/metal-training/qwen4-35b-a3b-gsq-rco-q2_k_xl/ordered-short.json](compat-reports/metal-training/qwen4-35b-a3b-gsq-rco-q2_k_xl/ordered-short.json), [docs/compat-reports/metal-training/qwen4-35b-a3b-gsq-rco-q2_k_xl/ordered-publisher.json](compat-reports/metal-training/qwen4-35b-a3b-gsq-rco-q2_k_xl/ordered-publisher.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.25.0 on 2026-12-12.
- **CPU:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `75c49fb50a052cc6`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-gsq-rco-q2_k_xl.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `75c49fb50a052cc6`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-gsq-rco-q2_k_xl.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `979bde095035`, output sha256 `75c49fb50a052cc6`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-gsq-rco-q2_k_xl.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="qwen4-35b-a3b-iq2_s-iq3-mix-recovered"></a>
##### `Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-v7U-00001-of-00002.gguf` (2 parts)

v7U uses recovered scales with a mix of IQ2_S and IQ3 routed experts. Runner placed 40/40 layers on a 16 GB RTX 5060 Ti at 1,048,576 configured positions with paged FP4 KV. The longest scored stream had 32,773 predictions.

- **File:** `Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-v7U-00001-of-00002.gguf` (sha256 `fdfae3ee54a3d70be3dcdf737edb51c127ffef7b7ccfae964c5ffbed6c486a87`, 14,805,024,160 bytes, from [Joakimpalm-Zen/Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-GGUF) at revision `f6d9c8b7d221`); `Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-v7U-00002-of-00002.gguf` (sha256 `7100755fc8dac119eb427c3e1be61f3bfb08b61ffe9dd835505dd7d0c93fc739`, 21,771,435,840 bytes, from [Joakimpalm-Zen/Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-GGUF) at revision `f6d9c8b7d221`).
- **Upstream checkpoint:** Qwen/Qwen4-35B-A3B at revision `e45bb9529f2e`.
- **Quantization:** v7U IQ2_S and IQ3 (2 parts, Q8_0 host embedding table).
- **Licence:** `apache-2.0`, as the Qwen/Qwen4-35B-A3B model card states it.
- **Published, with a limit:** This new research build is outside the release roster selected on 2026-12-08. The card reports the shortfall against the publisher's float32 reference.
- **Features claimed:** text, reasoning, tools (qwen4). A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Publisher float32 smoke comparison against `Qwen/Qwen4-35B-A3B@e45bb952` using `scripts/qwen4-reference.py` on CPU (Transformers 5.27.0, eager, full vocabulary). On the first 1,024 tokens of gold-corpus-2k, CPU and ordered Metal each scored 855/1,023 top tokens correctly against the reference, with mean KLD 0.134162 and 713/765 (93.20%) agreement above a 0.5-nat margin. This missed the joint targets of at most 0.05 mean KLD and at least 97% high-margin agreement. Runner 1.25.0, CUDA, F16 KV against Qwen's float32 reference. Mean KLD on raw text, chat and 32K code was 0.12783, 0.12149 and 0.05344, respectively. The code comparison uses the reference top 256 plus a tail bucket.
- **Context tested:** 32774.
- **Known limitations:** Text only. Keep both parts together. The default cap is 33,215 tokens. The 1,048,576 setting requires RUNNER_QWEN4_CTX_CAP=1048576. Full-window quality remains untested. With `RUNNER_QWEN4_METAL=1` and `RUNNER_QWEN4_METAL_CPU_ORDER=1` at context 4,096, Metal matched CPU top tokens and reported target log probabilities at all 143 and 1,023 positions, comparing single-row and batched runs separately. Metal ran projections, attention scores and values, and the DeltaNet recurrence. Softmax and DeltaNet gates used the host. Without CPU ordering, single-row Metal agreed with CPU on 143/143 top tokens (maximum target log probability difference 0.00026035 nats) and with llama.cpp `b344b48` on 134/143 (140/143 within 0.5 nats on both sides). Four rank-8 LoRA updates with `--train-gpu` placed all 4,459 tracked weight tensors on Metal. Losses and adapter bytes matched CPU, including a restart on Metal from the second CPU checkpoint step. The reloaded adapter ran on Metal with no host adapter calls.
- **Still missing:** No scored window met both fidelity targets.
- **Evidence:** [docs/compat-reports/qwen4-recovered-2026-12-14/README.md](compat-reports/qwen4-recovered-2026-12-14/README.md), [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts), [docs/compat-reports/metal-training/qwen4-35b-a3b-iq2_s-iq3-mix-recovered/ordered-short.json](compat-reports/metal-training/qwen4-35b-a3b-iq2_s-iq3-mix-recovered/ordered-short.json), [docs/compat-reports/metal-training/qwen4-35b-a3b-iq2_s-iq3-mix-recovered/ordered-publisher.json](compat-reports/metal-training/qwen4-35b-a3b-iq2_s-iq3-mix-recovered/ordered-publisher.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.25.1 on 2026-12-14.
- **CPU:** ✅ v1.25.1 2026-12-14 on linux-x86_64-cuda at commit `8f9a6a248722`, output sha256 `4eba743c59edf11f`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-iq2_s-iq3-mix-recovered.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.25.1 2026-12-14 on linux-x86_64-cuda at commit `8f9a6a248722`, output sha256 `4eba743c59edf11f`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-iq2_s-iq3-mix-recovered.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `b70de515a8e3`, output sha256 `4eba743c59edf11f`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-iq2_s-iq3-mix-recovered.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="qwen4-35b-a3b-iq3-640k-recovered"></a>
##### `Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf` (2 parts)

v9A uses recovered scales with IQ3_XXS and IQ3_S routed experts. Runner placed 40/40 layers on a 16 GB RTX 5060 Ti at 640,000 configured positions with paged FP4 KV. The longest scored stream had 32,773 predictions.

- **File:** `Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf` (sha256 `87f5deaf395d6a09380e16627cb57ee4d9668d4f2ba01f3ec276ae2c47c7cf7a`, 15,308,340,640 bytes, from [Joakimpalm-Zen/Qwen4-35B-A3B-IQ3-640K-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ3-640K-recovered-GGUF) at revision `f39b0a945e15`); `Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00002-of-00002.gguf` (sha256 `7100755fc8dac119eb427c3e1be61f3bfb08b61ffe9dd835505dd7d0c93fc739`, 21,771,435,840 bytes, from [Joakimpalm-Zen/Qwen4-35B-A3B-IQ3-640K-recovered-GGUF](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ3-640K-recovered-GGUF) at revision `f39b0a945e15`).
- **Upstream checkpoint:** Qwen/Qwen4-35B-A3B at revision `e45bb9529f2e`.
- **Quantization:** v9A IQ3_XXS and IQ3_S (2 parts, Q8_0 host embedding table).
- **Licence:** `apache-2.0`, as the Qwen/Qwen4-35B-A3B model card states it.
- **Features claimed:** text, reasoning, tools (qwen4). A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Publisher float32 smoke comparison against `Qwen/Qwen4-35B-A3B@e45bb952` using `scripts/qwen4-reference.py` on CPU (Transformers 5.27.0, eager, full vocabulary). On the first 1,024 tokens of gold-corpus-2k, CPU and ordered Metal each scored 869/1,023 top tokens correctly against the reference, with mean KLD 0.117170 and 722/765 (94.38%) agreement above a 0.5-nat margin. This missed the joint targets of at most 0.05 mean KLD and at least 97% high-margin agreement. Runner 1.25.0, CUDA, F16 KV against Qwen's float32 reference. Mean KLD on raw text, chat and 32K code was 0.11874, 0.11582 and 0.04844, respectively. The code comparison uses the reference top 256 plus a tail bucket.
- **Context tested:** 32774.
- **Known limitations:** Text only. Keep both parts together. The default cap is 33,215 tokens. The 640,000 setting requires RUNNER_QWEN4_CTX_CAP=1048576. Full-window quality remains untested. With `RUNNER_QWEN4_METAL=1` and `RUNNER_QWEN4_METAL_CPU_ORDER=1` at context 4,096, Metal matched CPU top tokens and reported target log probabilities at all 143 and 1,023 positions, comparing single-row and batched runs separately. Metal ran projections, attention scores and values, and the DeltaNet recurrence. Softmax and DeltaNet gates used the host. Without CPU ordering, single-row Metal agreed with CPU on 143/143 top tokens (maximum target log probability difference 0.00027848 nats) and with llama.cpp `b344b48` on 127/143 (137/143 within 0.5 nats on both sides). Four rank-8 LoRA updates with `--train-gpu` placed all 4,336 tracked weight tensors on Metal. Losses and adapter bytes matched CPU, including a restart on Metal from the second CPU checkpoint step. The reloaded adapter ran on Metal with no host adapter calls.
- **Still missing:** Only the 32K code window with F16 KV met both fidelity targets.
- **Evidence:** [docs/compat-reports/qwen4-recovered-2026-12-14/README.md](compat-reports/qwen4-recovered-2026-12-14/README.md), [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts), [docs/compat-reports/metal-training/qwen4-35b-a3b-iq3-640k-recovered/ordered-short.json](compat-reports/metal-training/qwen4-35b-a3b-iq3-640k-recovered/ordered-short.json), [docs/compat-reports/metal-training/qwen4-35b-a3b-iq3-640k-recovered/ordered-publisher.json](compat-reports/metal-training/qwen4-35b-a3b-iq3-640k-recovered/ordered-publisher.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.29.0 on 2026-12-25.
- **CPU:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `4adabaca0163deaf`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-iq3-640k-recovered.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `4adabaca0163deaf`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-iq3-640k-recovered.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.29.0 2026-12-25 on macos-arm64-metal at commit `ebdf759a4cd2`, output sha256 `c59fd7161b6280d6`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-iq3-640k-recovered.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.29.0, 2026-12-25).
- **LoRA adapter serving:** supported (runner 1.29.0, 2026-12-25).

<a id="qwen4-35b-a3b-q2_k-bartowski"></a>
##### `Qwen4-35B-A3B-Q2_K.gguf`

Reads 0.2292 mean KLD on raw text, 0.2330 on chat, and 0.0870 at 32K depth against Qwen's float32 reference (outside the 0.05 bar). Bartowski's single-file Q2_K of Qwen4-35B-A3B (Q4_0 n-gram table), text path: fits 40/40 layers on 16 GB CUDA at 33,215 tokens and 1M paged context.

- **File:** `Qwen4-35B-A3B-Q2_K.gguf` (sha256 `0a98f11243e76e070c462fd51d9abec300c39e03c13f0cb3010ae990b6d35bb9`, 26,324,848,928 bytes, from [bartowski/Qwen4-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) at revision `beca70cfdea2`).
- **Upstream checkpoint:** Qwen/Qwen4-35B-A3B at revision `e45bb9529f2e`.
- **Quantization:** Q2_K (single file, Q4_0 n-gram table).
- **Licence:** `apache-2.0`, as the Qwen/Qwen4-35B-A3B model card states it.
- **Features claimed:** text, reasoning, tools (qwen4). A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Publisher float32 smoke comparison against `Qwen/Qwen4-35B-A3B@e45bb952` using `scripts/qwen4-reference.py` on CPU (Transformers 5.27.0, eager, full vocabulary). On the first 1,024 tokens of gold-corpus-2k, CPU and ordered Metal each scored 803/1,023 top tokens correctly against the reference, with mean KLD 0.243940 and 681/765 (89.02%) agreement above a 0.5-nat margin. This missed the joint targets of at most 0.05 mean KLD and at least 97% high-margin agreement. Family: Qwen/Qwen4-35B-A3B@e45bb952 lossless BF16 GGUF against the publisher's float32 reference (Transformers 5.27.0): 9.3e-12 mean KLD on gold raw and 3.7e-12 on gold chat on CUDA; tokenizer 0/14,219, chat template 0/465. This file (40/40 CUDA, f16 KV): gold raw 0.2292 KLD (89.45% margin>=0.5 top-1), gold chat 0.2330 (90.21%), 32K depth 0.0870 (95.87%).
- **Context tested:** 33215.
- **Known limitations:** Outside the fidelity bar against Qwen's float32 reference (0.2292 raw / 0.2330 chat / 0.0870 depth against 0.05; margin>=0.5 top-1 89.5-90.2% on gold vs 97%). Text path only; default context cap is 33,215 tokens. The Metal chat smoke used RUNNER_QWEN4_METAL=1 at 512 tokens on macOS ARM64. With `RUNNER_QWEN4_METAL=1` and `RUNNER_QWEN4_METAL_CPU_ORDER=1` at context 4,096, Metal matched CPU top tokens and reported target log probabilities at all 143 and 1,023 positions, comparing single-row and batched runs separately. Metal ran projections, attention scores and values, and the DeltaNet recurrence. Softmax and DeltaNet gates used the host. Without CPU ordering, single-row Metal agreed with CPU on 143/143 top tokens (maximum target log probability difference 0.00027561 nats) and with llama.cpp `b344b48` on 130/143 (139/143 within 0.5 nats on both sides). Four rank-8 LoRA updates with `--train-gpu` placed all 4,390 tracked weight tensors on Metal. Losses and adapter bytes matched CPU, including a restart on Metal from the second CPU checkpoint step. The reloaded adapter ran on Metal with no host adapter calls.
- **Still missing:** Fidelity within the 0.05 house bar.
- **Evidence:** [MANUAL.md#support-matrix](../MANUAL.md#support-matrix), [CHANGELOG.md](../CHANGELOG.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md](compat-reports/inkling2-qwen4-metal-2026-12-12/README.md), [docs/compat-reports/metal-training/qwen4-35b-a3b-q2_k-bartowski/ordered-short.json](compat-reports/metal-training/qwen4-35b-a3b-q2_k-bartowski/ordered-short.json), [docs/compat-reports/metal-training/qwen4-35b-a3b-q2_k-bartowski/ordered-publisher.json](compat-reports/metal-training/qwen4-35b-a3b-q2_k-bartowski/ordered-publisher.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.29.0 on 2026-12-25.
- **CPU:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `89e097d2a9cb27e9`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-q2_k-bartowski.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.29.0 2026-12-25 on linux-x86_64-cuda at commit `ebdf759a4cd2`, output sha256 `03f033c6389f9545`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-q2_k-bartowski.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.29.0 2026-12-25 on macos-arm64-metal at commit `ebdf759a4cd2`, output sha256 `58adcdfed8f9c04a`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-q2_k-bartowski.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.29.0, 2026-12-25).
- **LoRA adapter serving:** supported (runner 1.29.0, 2026-12-25).

<a id="qwen4-35b-a3b-ud-iq2_s"></a>
##### `Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf` (2 parts)

Reads 0.1286 mean KLD on raw text, 0.1238 on chat, and 0.0545 at 32K depth against Qwen's float32 reference (outside the 0.05 bar). Unsloth's dynamic UD-IQ2_S of Qwen4-35B-A3B (2 parts, IQ4_NL n-gram table), text path: fits 40/40 layers on 16 GB CUDA at 33,215 tokens (resident QSA) and 1M context (paged QSA).

- **File:** `Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf` (sha256 `b3564a9210e118b22a3062d741ab28a8e1038f6a94ae9b8e0ae3217cb368f8c4`, 14,020,075,616 bytes, from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) in `UD-IQ2_S/` at revision `252c8a4e6592`); `Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf` (sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`, 11,520,258,240 bytes, from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) in `UD-IQ2_S/` at revision `252c8a4e6592`).
- **Upstream checkpoint:** Qwen/Qwen4-35B-A3B at revision `e45bb9529f2e`.
- **Quantization:** UD-IQ2_S (2 parts, IQ4_NL n-gram table).
- **Licence:** `apache-2.0`, as the Qwen/Qwen4-35B-A3B model card states it.
- **Features claimed:** text, reasoning, tools (qwen4). A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Publisher float32 smoke comparison against `Qwen/Qwen4-35B-A3B@e45bb952` using `scripts/qwen4-reference.py` on CPU (Transformers 5.27.0, eager, full vocabulary). On the first 1,024 tokens of gold-corpus-2k, CPU and ordered Metal each scored 870/1,023 top tokens correctly against the reference, with mean KLD 0.141585 and 715/765 (93.46%) agreement above a 0.5-nat margin. This missed the joint targets of at most 0.05 mean KLD and at least 97% high-margin agreement. Family: Qwen/Qwen4-35B-A3B@e45bb952 lossless BF16 GGUF against the publisher's float32 reference (Transformers 5.27.0): 9.3e-12 mean KLD on gold raw (1,999 rows, 100% top-1) and 3.7e-12 on gold chat (1,881 rows, 100% top-1) on CUDA; 5.2e-11 / 6.6e-11 on 33K depth; tokenizer 0/14,219, chat template 0/465. This file (40/40 CUDA, f16 KV, Runner 1.25.0): gold raw 0.1286 KLD (94.05% margin>=0.5 top-1), gold chat 0.1238 (92.74%), 32K depth 0.0545 (97.16%).
- **Context tested:** 33215.
- **Known limitations:** Outside the fidelity bar against Qwen's float32 reference (0.1286 raw / 0.1238 chat / 0.0545 depth against a bar of 0.05; margin>=0.5 top-1 92.7-94.1% on gold vs 97%). Text path only; default context cap is 33,215 tokens (1M paged QSA requires RUNNER_QWEN4_CTX_CAP=1048576). The Metal chat smoke used RUNNER_QWEN4_METAL=1 at 512 tokens on macOS ARM64. With `RUNNER_QWEN4_METAL=1` and `RUNNER_QWEN4_METAL_CPU_ORDER=1` at context 4,096, Metal matched CPU top tokens and reported target log probabilities at all 143 and 1,023 positions, comparing single-row and batched runs separately. Metal ran projections, attention scores and values, and the DeltaNet recurrence. Softmax and DeltaNet gates used the host. Without CPU ordering, single-row Metal agreed with CPU on 143/143 top tokens (maximum target log probability difference 0.00015354 nats) and with llama.cpp `b344b48` on 131/143 (138/143 within 0.5 nats on both sides). Without CPU ordering, the batched route exceeded the 0.25-nat limit on the short sample. Four rank-8 LoRA updates with `--train-gpu` placed all 4,336 tracked weight tensors on Metal. Losses and adapter bytes matched CPU, including a restart on Metal from the second CPU checkpoint step. The reloaded adapter ran on Metal with no host adapter calls.
- **Still missing:** Fidelity within the 0.05 house bar (requires higher-precision quantization).
- **Evidence:** [MANUAL.md#support-matrix](../MANUAL.md#support-matrix), [CHANGELOG.md](../CHANGELOG.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md](compat-reports/inkling2-qwen4-metal-2026-12-12/README.md), [docs/compat-reports/metal-training/qwen4-35b-a3b-ud-iq2_s/ordered-short.json](compat-reports/metal-training/qwen4-35b-a3b-ud-iq2_s/ordered-short.json), [docs/compat-reports/metal-training/qwen4-35b-a3b-ud-iq2_s/ordered-publisher.json](compat-reports/metal-training/qwen4-35b-a3b-ud-iq2_s/ordered-publisher.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.25.0 on 2026-12-12.
- **CPU:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `7541daa7f1e31109`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-ud-iq2_s.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `70d0f6f607240cd8`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-ud-iq2_s.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `979bde095035`, output sha256 `7541daa7f1e31109`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-ud-iq2_s.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="qwen4-35b-a3b-ud-q8_k_xl"></a>
##### `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` (2 parts)

Unsloth's dynamic UD-Q8_K_XL of Qwen4-35B-A3B (2 parts, 62.29 GB), text path: passes the fidelity bar against Qwen's float32 reference on all three suites (gold raw 0.0212 KLD / 98.99% margin>=0.5 top-1, gold chat 0.0128 / 99.33%, 32K depth 0.0080 / 99.76%). Runs on CPU and hybrid CUDA (15/40 layers on 16 GB CUDA at 33,215 tokens).

- **File:** `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` (sha256 `30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8`, 40,530,169,952 bytes, from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) in `UD-Q8_K_XL/` at revision `3260a77d6f04`); `Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` (sha256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`, 21,760,487,616 bytes, from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) in `UD-Q8_K_XL/` at revision `3260a77d6f04`).
- **Upstream checkpoint:** Qwen/Qwen4-35B-A3B at revision `e45bb9529f2e`.
- **Quantization:** UD-Q8_K_XL (2 parts).
- **Licence:** `apache-2.0`, as the Qwen/Qwen4-35B-A3B model card states it.
- **Features claimed:** text, reasoning, tools (qwen4). A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Publisher float32 smoke comparison against `Qwen/Qwen4-35B-A3B@e45bb952` using `scripts/qwen4-reference.py` on CPU (Transformers 5.27.0, eager, full vocabulary). On the first 1,024 tokens of gold-corpus-2k, CPU and ordered Metal each scored 950/1,023 top tokens correctly against the reference, with mean KLD 0.022796 and 757/765 (98.95%) agreement above a 0.5-nat margin. This met the joint targets of at most 0.05 mean KLD and at least 97% high-margin agreement. Family: Qwen/Qwen4-35B-A3B@e45bb952 lossless BF16 GGUF against the publisher's float32 reference (Transformers 5.27.0): 9.3e-12 mean KLD on gold raw (1,999 rows, 100% top-1) and 3.7e-12 on gold chat (1,881 rows, 100% top-1) on CUDA; 5.2e-11 / 6.6e-11 on 33K depth; tokenizer 0/14,219, chat template 0/465. This file (Runner 1.25.0, --gpu auto, f16 KV): gold raw 0.0212 KLD (98.99% margin>=0.5 top-1), gold chat 0.0128 (99.33%), 32K depth 0.0080 (99.76%).
- **Context tested:** 33215.
- **Known limitations:** Text path only; default context cap is 33,215 tokens. On a 16 GB CUDA card, auto-split offloads 15/40 layers to VRAM with remaining layers in host RAM. The Metal chat smoke used RUNNER_QWEN4_METAL=1 at 512 tokens on macOS ARM64. With `RUNNER_QWEN4_METAL=1` and `RUNNER_QWEN4_METAL_CPU_ORDER=1` at context 4,096, Metal matched CPU top tokens and reported target log probabilities at all 143 and 1,023 positions, comparing single-row and batched runs separately. Metal ran projections, attention scores and values, and the DeltaNet recurrence. Softmax and DeltaNet gates used the host. Without CPU ordering, single-row Metal agreed with CPU on 143/143 top tokens (maximum target log probability difference 0.079929 nats) and with llama.cpp `b344b48` on 133/143 (138/143 within 0.5 nats on both sides). Four rank-8 LoRA updates with `--train-gpu` placed all 4,390 tracked weight tensors on Metal. Losses and adapter bytes matched CPU, including a restart on Metal from the second CPU checkpoint step. The reloaded adapter ran on Metal with no host adapter calls. Ordered Metal also scored 33,214 positions at the 33,215-token cap on a source-code sample, including sparse attention. All log probabilities were finite. The CPU check covered the first 256 predictions and matched each reported log probability and top token. This tests execution depth only.
- **Still missing:** Publisher fidelity at the full 33,215-token context on Metal.
- **Evidence:** [MANUAL.md#support-matrix](../MANUAL.md#support-matrix), [CHANGELOG.md](../CHANGELOG.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md](compat-reports/inkling2-qwen4-metal-2026-12-12/README.md), [docs/compat-reports/metal-training/qwen4-35b-a3b-ud-q8_k_xl/ordered-short.json](compat-reports/metal-training/qwen4-35b-a3b-ud-q8_k_xl/ordered-short.json), [docs/compat-reports/metal-training/qwen4-35b-a3b-ud-q8_k_xl/ordered-publisher.json](compat-reports/metal-training/qwen4-35b-a3b-ud-q8_k_xl/ordered-publisher.json), [docs/compat-reports/metal-training/qwen4-35b-a3b-ud-q8_k_xl/depth.json](compat-reports/metal-training/qwen4-35b-a3b-ud-q8_k_xl/depth.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.25.0 on 2026-12-12.
- **CPU:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `5b3c0a149e68d310`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-ud-q8_k_xl.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `5b3c0a149e68d310`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-ud-q8_k_xl.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `979bde095035`, output sha256 `5b3c0a149e68d310`, [pin](../tests/compatibility/tier-smoke/qwen4-35b-a3b-ud-q8_k_xl.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### SmolLM

#### SmolLM2-1.7B-Instruct (Hugging Face)

<a id="smollm2-1.7b-instruct-q4_k_m"></a>
##### `SmolLM2-1.7B-Instruct-Q4_K_M.gguf`

bartowski's Q4_K_M of HuggingFaceTB's SmolLM2-1.7B-Instruct, a file that sits on the fidelity bar: against the publisher's BF16 checkpoint computed in float32 it reads 0.0494 ± 0.0023 mean KLD over 595 positions (bootstrap 95% interval 0.0450 to 0.0542, 39% of resamples over the bar) against a bar of 0.05, with 98.6% margin-qualified top-1 (plain top-1 89.6%, CPU); its two windows read 0.0493 and 0.0495. The publisher's own q4_k_m, with no importance matrix, reads 0.102. The Q8_0 is the fidelity file.

- **File:** `SmolLM2-1.7B-Instruct-Q4_K_M.gguf` (sha256 `77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7`, 1,055,609,824 bytes, from [bartowski/SmolLM2-1.7B-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF) at revision `1f03464768bf`).
- **Upstream checkpoint:** HuggingFaceTB/SmolLM2-1.7B-Instruct at revision `31b70e2e869a`.
- **Quantization:** Q4_K_M (bartowski, importance matrix).
- **Licence:** `apache-2.0`, as the HuggingFaceTB/SmolLM2-1.7B-Instruct model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against the publisher's BF16 checkpoint computed in float32 on CPU (Transformers 4.57.1, SDPA, upcast per block). Two 300-position windows of gold-corpus-2k at stride 15, starting at 8 and 15, used token IDs and the top 20 predictions. Single-row Metal scored 0.049379 mean KLD and 426/432 high-margin matches. Batched Metal scored 0.049391 mean KLD and 426/432 high-margin matches. Both met the 0.05 and 97% targets with a 0.5-nat margin. Both of bartowski's files (revision 1f034647, with bartowski's importance matrix) against HuggingFaceTB's BF16 checkpoint at 31b70e2e computed in float32 on the CPU (transformers 4.57.1 (5.16.1 reads this tokenizer without its Digits pre-tokenizer, 8,911 corpus tokens against the file's 8,909; 4.57.1 reads it as written), float32 arithmetic cast at use per decoder block, gold-logits.py, two windows at stride 15 over gold-corpus-2k from 8 and from 15, token-id keyed, Runner CPU score files from the batched prefill route): Q8_0 pooled 0.0041 ± 0.0003 mean KLD (SE, 595 positions; windows 0.0038 and 0.0045) / 97.6% top-1 / 100% margin-qualified (427/427); Q4_K_M pooled 0.0494 ± 0.0023 (bootstrap 95% interval 0.0450 to 0.0542; windows 0.0493 and 0.0495) / 89.6% / 98.6% (421/427). The publisher's own q4_k_m (HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF at 2d4a76a3, no importance matrix) was measured and not admitted: 0.1021 ± 0.0047 / 84.7% / 94.38% (403/427); llama.cpp 73a43d1 reads it at 0.1248 against Runner's 0.1032 on the same 300 positions. Tokenizer pre smollm (digits one by one): 0 of 721 corpus strings and 0 of 48,821 vocabulary entries differ from HuggingFaceTB's tokenizer.json; template family chatml (smollm2), conformance 16/16 in text and tokens against the publisher's chat template, which the 135M and 1.7B checkpoints carry byte for byte. Record: docs/compat-reports/smollm2-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** CPU, CUDA and Metal for this file (1.06 GB: on a CUDA MIG slice, 1g.24gb, sm_120, all 24 layers on the device; on Metal, an Apple M1, where the pinned reply is byte for byte the CPU's and CUDA's). It sits on the fidelity bar (0.0494 ± 0.0023 against 0.05); the Q8_0 is the fidelity file. The publisher's own q4_k_m of this model was measured and not admitted (0.102 mean KLD). On load the file resolves to architecture llama, tokenizer pre smollm, template chatml, tool family qwen_json and sampling preset smollm2 (temperature 0.2, top_p 0.9, repeat_penalty 1.1, chosen by general.name). Tool calls use Runner's generic JSON protocol; the publisher's template declares no tool format. Licence: apache-2.0. Metal ran 24/24 layers and matched CPU top tokens at 143/143 single-row and 143/143 batched positions. All were within 0.5 nats. The identity test measured 2.83e-05 mean absolute logit difference relative to range (limit 0.001). On the same IDs, CPU llama.cpp `b344b48` matched 135/143 single-row top tokens, 142/143 within 0.5 nats on both sides. As a control, llama.cpp expanded the same quantized weights to float32 and matched 143/143. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 169 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores.
- **Still missing:** The Windows CUDA host's cells, and task quality.
- **Evidence:** [docs/compat-reports/1.17.0-2026-11-13-linux-x86_64-smollm2.json](compat-reports/1.17.0-2026-11-13-linux-x86_64-smollm2.json), [docs/compat-reports/smollm2-2026-11-13/README.md](compat-reports/smollm2-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/smollm2-1.7b-instruct-q4_k_m/gold-metal-8.json](compat-reports/metal-training/smollm2-1.7b-instruct-q4_k_m/gold-metal-8.json), [docs/compat-reports/metal-training/smollm2-1.7b-instruct-q4_k_m/gold-metal-15.json](compat-reports/metal-training/smollm2-1.7b-instruct-q4_k_m/gold-metal-15.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.17.0 on 2026-11-13.
- **CPU:** ✅ v1.17.0 2026-11-13 on linux-x86_64-cuda at commit `4934c3590189`, output sha256 `96763253eb55a9bb`, [pin](../tests/compatibility/tier-smoke/smollm2-1.7b-instruct-q4_k_m.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.17.0 2026-11-13 on linux-x86_64-cuda at commit `4934c3590189`, output sha256 `96763253eb55a9bb`, [pin](../tests/compatibility/tier-smoke/smollm2-1.7b-instruct-q4_k_m.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `0c5c44af5665`, output sha256 `96763253eb55a9bb`, [pin](../tests/compatibility/tier-smoke/smollm2-1.7b-instruct-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="smollm2-1.7b-instruct-q8_0"></a>
##### `SmolLM2-1.7B-Instruct-Q8_0.gguf`

bartowski's Q8_0 of HuggingFaceTB's SmolLM2-1.7B-Instruct, the fidelity file of the 1.7B: against the publisher's BF16 checkpoint computed in float32 it reads 0.0041 ± 0.0003 mean KLD and 100% margin-qualified top-1 over 595 positions (two windows: 0.0038 and 0.0045; plain top-1 97.6%, CPU), against a bar of 0.05 and 97%. The publisher's own GGUF of this model (a q4_k_m) was measured and not admitted: 0.102 mean KLD.

- **File:** `SmolLM2-1.7B-Instruct-Q8_0.gguf` (sha256 `0c6e8955788b1253f418c354a4bdc4cf507b8cfe49c48bb10c7c58ae713cfa2a`, 1,820,414,944 bytes, from [bartowski/SmolLM2-1.7B-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF) at revision `1f03464768bf`).
- **Upstream checkpoint:** HuggingFaceTB/SmolLM2-1.7B-Instruct at revision `31b70e2e869a`.
- **Quantization:** Q8_0 (bartowski, importance matrix recorded; Q8_0 does not use it).
- **Licence:** `apache-2.0`, as the HuggingFaceTB/SmolLM2-1.7B-Instruct model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against the publisher's BF16 checkpoint computed in float32 on CPU (Transformers 4.57.1, SDPA, upcast per block). Two 300-position windows of gold-corpus-2k at stride 15, starting at 8 and 15, used token IDs and the top 20 predictions. Single-row Metal scored 0.004281 mean KLD and 432/432 high-margin matches. Batched Metal scored 0.004078 mean KLD and 432/432 high-margin matches. Both met the 0.05 and 97% targets with a 0.5-nat margin. bartowski's Q8_0 (revision 1f034647) against HuggingFaceTB's BF16 checkpoint at 31b70e2e computed in float32 on the CPU (transformers 4.57.1 (5.16.1 reads this tokenizer without its Digits pre-tokenizer, 8,911 corpus tokens against the file's 8,909; 4.57.1 reads it as written), float32 arithmetic cast at use per decoder block, gold-logits.py, two windows at stride 15 over gold-corpus-2k from 8 and from 15, token-id keyed, Runner CPU score files from the batched prefill route): pooled 0.0041 ± 0.0003 mean KLD (SE, 595 positions; windows 0.0038 and 0.0045) / 97.6% top-1 / 100% margin-qualified (427/427). The publisher's own GGUF (HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF at 2d4a76a3, a q4_k_m with no importance matrix) was measured and not admitted: 0.1021 ± 0.0047, 94.38% margin-qualified (403/427); llama.cpp 73a43d1 reads the same file at 0.1248 against Runner's 0.1032 on the same 300 positions, so the error is the file's. Tokenizer pre smollm (digits one by one): 0 of 721 corpus strings and 0 of 48,821 vocabulary entries differ from HuggingFaceTB's tokenizer.json; template family chatml (smollm2), conformance 16/16 in text and tokens against the publisher's chat template, which the 135M and 1.7B checkpoints carry byte for byte. Record: docs/compat-reports/smollm2-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** CPU, CUDA and Metal for this file (1.82 GB: on a CUDA MIG slice, 1g.24gb, sm_120, all 24 layers on the device; on Metal, an Apple M1, where the pinned reply is byte for byte the CPU's and CUDA's). The publisher's own GGUF of this model, a q4_k_m, was measured and not admitted (0.102 mean KLD, also 0.125 on llama.cpp). On load the file resolves to architecture llama, tokenizer pre smollm, template chatml, tool family qwen_json and sampling preset smollm2 (temperature 0.2, top_p 0.9, repeat_penalty 1.1, chosen by general.name). Tool calls use Runner's generic JSON protocol; the publisher's template declares no tool format. Licence: apache-2.0. Metal ran 24/24 layers and matched CPU top tokens at 143/143 single-row and 143/143 batched positions. All were within 0.5 nats. The identity test measured 2.43e-05 mean absolute logit difference relative to range (limit 0.001). On the same IDs, CPU llama.cpp `b344b48` matched 137/143 single-row top tokens, 142/143 within 0.5 nats on both sides. As a control, llama.cpp expanded the same quantized weights to float32 and matched 143/143. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 169 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores.
- **Still missing:** The Windows CUDA host's cells, and task quality.
- **Evidence:** [docs/compat-reports/1.17.0-2026-11-13-linux-x86_64-smollm2.json](compat-reports/1.17.0-2026-11-13-linux-x86_64-smollm2.json), [docs/compat-reports/smollm2-2026-11-13/README.md](compat-reports/smollm2-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/smollm2-1.7b-instruct-q8_0/gold-metal-8.json](compat-reports/metal-training/smollm2-1.7b-instruct-q8_0/gold-metal-8.json), [docs/compat-reports/metal-training/smollm2-1.7b-instruct-q8_0/gold-metal-15.json](compat-reports/metal-training/smollm2-1.7b-instruct-q8_0/gold-metal-15.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.17.0 on 2026-11-13.
- **CPU:** ✅ v1.17.0 2026-11-13 on linux-x86_64-cuda at commit `4934c3590189`, output sha256 `3891fd01d65ae478`, [pin](../tests/compatibility/tier-smoke/smollm2-1.7b-instruct-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.17.0 2026-11-13 on linux-x86_64-cuda at commit `4934c3590189`, output sha256 `3891fd01d65ae478`, [pin](../tests/compatibility/tier-smoke/smollm2-1.7b-instruct-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `bf68c196877b`, output sha256 `3891fd01d65ae478`, [pin](../tests/compatibility/tier-smoke/smollm2-1.7b-instruct-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

#### SmolLM2-135M-Instruct (Hugging Face)

<a id="smollm2-135m-instruct-q8_0"></a>
##### `SmolLM2-135M-Instruct-Q8_0.gguf`

bartowski's Q8_0 of HuggingFaceTB's SmolLM2-135M-Instruct, the file the CI anchors, the sanitizer default and the demos run: against the publisher's BF16 checkpoint computed in float32 it reads 0.0074 ± 0.0005 mean KLD and 100% margin-qualified top-1 over 595 positions (two windows: 0.0071 and 0.0077; plain top-1 98.5%, CPU), against a bar of 0.05 and 97%.

- **File:** `SmolLM2-135M-Instruct-Q8_0.gguf` (sha256 `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`, 144,811,360 bytes, from [bartowski/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) at revision `09816acd5d99`).
- **Upstream checkpoint:** HuggingFaceTB/SmolLM2-135M-Instruct at revision `12fd25f77366`.
- **Quantization:** Q8_0 (bartowski, importance matrix recorded; Q8_0 does not use it).
- **Licence:** `apache-2.0`, as the HuggingFaceTB/SmolLM2-135M-Instruct model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against the publisher's BF16 checkpoint computed in float32 on CPU (Transformers 4.57.1, SDPA, upcast per block). Two 300-position windows of gold-corpus-2k at stride 15, starting at 8 and 15, used token IDs and the top 20 predictions. Single-row Metal scored 0.007408 mean KLD and 395/395 high-margin matches. Batched Metal scored 0.007457 mean KLD and 395/395 high-margin matches. Both met the 0.05 and 97% targets with a 0.5-nat margin. bartowski's Q8_0 (revision 09816acd) against HuggingFaceTB's BF16 checkpoint at 12fd25f7 computed in float32 on the CPU (transformers 4.57.1 (5.16.1 reads this tokenizer without its Digits pre-tokenizer, 8,911 corpus tokens against the file's 8,909; 4.57.1 reads it as written), float32 arithmetic cast at use per decoder block, gold-logits.py, two windows at stride 15 over gold-corpus-2k from 8 and from 15, token-id keyed, Runner CPU score files from the batched prefill route): pooled 0.0074 ± 0.0005 mean KLD (SE, 595 positions; windows 0.0071 and 0.0077) / 98.5% top-1 / 100% margin-qualified (392/392). The September golden pass read the same file at 0.0080 over 1,983 positions. unsloth's Q8_0 (revision 9e6855bc) carries the same tensor data, 272 of 272 tensors byte-equal; only the metadata differs. bartowski's Q4_K_M of the same repository was measured and not admitted: 0.0623 ± 0.0030, bootstrap 95% wholly over 0.05, 97.96% margin-qualified (384/392). Tokenizer pre smollm (digits one by one): 0 of 721 corpus strings and 0 of 48,821 vocabulary entries differ from HuggingFaceTB's tokenizer.json; template family chatml (smollm2), conformance 16/16 in text and tokens against the publisher's chat template, which the 135M and 1.7B checkpoints carry byte for byte. Record: docs/compat-reports/smollm2-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** CPU, CUDA and Metal for this file (145 MB: on a CUDA MIG slice, 1g.24gb, sm_120, all 30 layers on the device; on Metal, an Apple M1, where the pinned reply is byte for byte the CPU's and CUDA's). bartowski's Q4_K_M of this model (0.062 mean KLD) was measured and not admitted. On load the file resolves to architecture llama, tokenizer pre smollm, template chatml, tool family qwen_json and sampling preset smollm2 (temperature 0.2, top_p 0.9, repeat_penalty 1.1, chosen by general.name). Tool calls use Runner's generic JSON protocol; the publisher's template declares no tool format. Licence: apache-2.0. The three SmolLM2 rows are the validated files of the llama architecture, which SmolLM2 uses; no Llama-named file is validated, because the publisher's Llama 3.2 checkpoints are licence-gated. Metal ran 30/30 layers and matched CPU top tokens at 143/143 single-row and 142/143 batched positions. All were within 0.5 nats. The identity test measured 6.84e-05 mean absolute logit difference relative to range (limit 0.001). On the same IDs, CPU llama.cpp `b344b48` matched 138/143 single-row top tokens, 143/143 within 0.5 nats on both sides. As a control, llama.cpp expanded the same quantized weights to float32 and matched 143/143. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 211 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores.
- **Still missing:** The Windows CUDA host's cells, and task quality.
- **Evidence:** [docs/compat-reports/1.17.0-2026-11-13-linux-x86_64-smollm2.json](compat-reports/1.17.0-2026-11-13-linux-x86_64-smollm2.json), [docs/compat-reports/smollm2-2026-11-13/README.md](compat-reports/smollm2-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/smollm2-135m-instruct-q8_0/gold-metal-8.json](compat-reports/metal-training/smollm2-135m-instruct-q8_0/gold-metal-8.json), [docs/compat-reports/metal-training/smollm2-135m-instruct-q8_0/gold-metal-15.json](compat-reports/metal-training/smollm2-135m-instruct-q8_0/gold-metal-15.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.25.0 on 2026-12-12.
- **CPU:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `5f570ac872a4e4f3`, [pin](../tests/compatibility/tier-smoke/smollm2-135m-instruct-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.25.0 2026-12-12 on linux-x86_64-cuda at commit `1e784770ff35`, output sha256 `5f570ac872a4e4f3`, [pin](../tests/compatibility/tier-smoke/smollm2-135m-instruct-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `8ab3ea609021`, output sha256 `5f570ac872a4e4f3`, [pin](../tests/compatibility/tier-smoke/smollm2-135m-instruct-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Spark

#### Spark-X2.5-4B (XHToken)

<a id="spark-x2.5-4b-q4_k_m"></a>
##### `Spark-X2.5-4B-Q4_K_M.gguf`

Text path, XHToken's own Q4_K_M of Spark X2.5 4B, which fails the fidelity bar: against the BF16 checkpoint computed in float32 it reads 0.1136 mean KLD against 0.05 (87.0% top-1, 95.6% margin-qualified, under its 97%). The same build reads XHToken's Q8_0 at 0.0044, the fidelity file. It loads, tokenizes as the publisher's tokenizer.json does, renders the publisher's own template token for token and answers through it on the CPU.

- **File:** `Spark-X2.5-4B-Q4_K_M.gguf` (sha256 `adfcfa19a4ed6a5985da8bf565fe15f8e1a7e131d79bae2d19d48d1c40109428`, 2,600,224,352 bytes, from [XHToken/Spark-X2.5-4B-GGUF](https://huggingface.co/XHToken/Spark-X2.5-4B-GGUF) at revision `9826e0be84e6`).
- **Upstream checkpoint:** XHToken/Spark-X2.5-4B at revision `0bcb35678590`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `apache-2.0`, as the XHToken/Spark-X2.5-4B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against the publisher's BF16 checkpoint computed in float32 on CPU (Transformers 4.57.1, Spark2_5ForCausalLM, eager attention). The 300 positions on gold-corpus-2k at stride 15, starting at 8, used token IDs and the top 20 predictions. Single-row Metal scored 0.113685 mean KLD and 219/229 high-margin matches. Batched Metal scored 0.113663 mean KLD and 219/229 high-margin matches. Both missed the 0.05 and 97% targets with a 0.5-nat margin. This file: load, publisher tokenizer agreement (0 of 721 corpus strings differ from tokenizer.json, identical across X2.5 and X2.6), template conformance 23 of 23 in text and tokens against the publisher's chat_template.jinja, and a chat answer at temperature 0 on the Metal laptop's CPU. The architecture is checked against llama.cpp on the X2.6 1.7B Q8_0 (the family's smallest member): 0.0065 mean KLD, 96.0% top-1, 100% margin-qualified over 200 raw-completion positions on the CPU; agreement with another engine, not fidelity. Both XHToken files (the GGUF repository at 9826e0be) against XHToken's BF16 checkpoint at 0bcb3567 computed in float32 on the lab CPU lane (the publisher's modeling code, transformers 4.57.1, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from CPU score files): Q4_K_M 0.1136 mean KLD / 87.0% top-1 / 95.6% margin-qualified, FAIL; Q8_0 0.0044 / 98.7% / 100%. Record: docs/compat-reports/spark-2026-10-30/README.md. llama.cpp dde879bc on the CPU against the same reference (token ids): Q4_K_M 0.1177 / 87.0% / 95.2%, Q8_0 0.0065, Runner the closer on both (Wilcoxon p 0.00083 and 6.3e-21).
- **Context tested:** 4096.
- **Known limitations:** On Metal the exact GELU computes erf by Abramowitz and Stegun 7.1.26 (absolute error at most 1.5e-7; Metal has no erf), where the CPU and CUDA use erff. A required or named tool choice takes the generic JSON envelope on this family. Metal ran 36/36 layers and matched CPU top tokens at 143/143 single-row and 143/143 batched positions. All were within 0.5 nats. The identity test measured 3.69e-05 mean absolute logit difference relative to range (limit 0.001). On the same IDs, CPU llama.cpp `b344b48` matched 134/143 single-row top tokens, 142/143 within 0.5 nats on both sides. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 289 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores. Tokenization matched on 721 strings. Nine token-type reports remain for publisher added tokens.
- **Still missing:** A Q8_0 row (the fidelity file, measured here, with no device record yet).
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-macos-arm64-spark-x2.5-4b-q4_k_m.json](compat-reports/1.7.1-2026-10-30-macos-arm64-spark-x2.5-4b-q4_k_m.json), [docs/compat-reports/spark-2026-10-30/README.md](compat-reports/spark-2026-10-30/README.md), [docs/compat-reports/spark2_5-gpu-2026-10-30/README.md](compat-reports/spark2_5-gpu-2026-10-30/README.md), [docs/compat-reports/spark-2026-10-30/gold-logits-cpu-x2.5-q8-q4.json](compat-reports/spark-2026-10-30/gold-logits-cpu-x2.5-q8-q4.json), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/spark-x2.5-4b-q4_k_m/gold-metal-8.json](compat-reports/metal-training/spark-x2.5-4b-q4_k_m/gold-metal-8.json).
- **Validation run:** on macos-arm64-metal, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `b872096a90ef40b7`, [pin](../tests/compatibility/tier-smoke/spark-x2.5-4b-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `b872096a90ef40b7`, [pin](../tests/compatibility/tier-smoke/spark-x2.5-4b-q4_k_m.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `b46fe08ad65b`, output sha256 `b872096a90ef40b7`, [pin](../tests/compatibility/tier-smoke/spark-x2.5-4b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

#### Spark-X2.6-4B (XHToken)

<a id="spark-x2.6-4b-q4_k_m"></a>
##### `Spark-X2.6-4B-Q4_K_M.gguf`

Text path, XHToken's own Q4_K_M of Spark X2.6 4B, which fails the fidelity bar: against the BF16 checkpoint computed in float32 it reads 0.113 mean KLD against 0.05 (87.0% top-1, 93.6% margin-qualified, under its 97%). The same build reads XHToken's Q8_0 at 0.0132, the fidelity file. It loads, tokenizes as the publisher's tokenizer.json does, renders the publisher's own template token for token and answers through it on the CPU.

- **File:** `Spark-X2.6-4B-Q4_K_M.gguf` (sha256 `91cb2811aebb47ac916aa619d27d4cdd7f4143106b7917accb8ead4cd7f5cbd9`, 3,543,441,312 bytes, from [XHToken/Spark-X2.6-4B-GGUF](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF) at revision `0e8aa39a3406`).
- **Upstream checkpoint:** XHToken/Spark-X2.6-4B at revision `d1b5f2607110`.
- **Quantization:** Q4_K_M (publisher).
- **Licence:** `apache-2.0`, as the XHToken/Spark-X2.6-4B model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against the publisher's BF16 checkpoint computed in float32 on CPU (Transformers 4.57.1, Spark2_5ForCausalLM, eager attention). The 300 positions on gold-corpus-2k at stride 15, starting at 8, used token IDs and the top 20 predictions. Single-row Metal scored 0.113002 mean KLD and 221/236 high-margin matches. Batched Metal scored 0.113005 mean KLD and 221/236 high-margin matches. Both missed the 0.05 and 97% targets with a 0.5-nat margin. This file: load, publisher tokenizer agreement (0 of 721 corpus strings differ from tokenizer.json, identical across X2.5 and X2.6), template conformance 23 of 23 in text and tokens against the publisher's chat_template.jinja, and a chat answer at temperature 0 on the Metal laptop's CPU. The architecture is checked against llama.cpp on the X2.6 1.7B Q8_0 (the family's smallest member): 0.0065 mean KLD, 96.0% top-1, 100% margin-qualified over 200 raw-completion positions on the CPU; agreement with another engine, not fidelity. Both XHToken files (the GGUF repository at 0e8aa39a) against XHToken's BF16 checkpoint at d1b5f260 computed in float32 on the lab CPU lane (the publisher's modeling code, transformers 4.57.1, 300 positions at stride 15 over gold-corpus-2k, token-id keyed, the Runner sides from CPU score files): Q4_K_M 0.113 mean KLD / 87.0% top-1 / 93.6% margin-qualified, FAIL; Q8_0 0.0132 / 98.7% / 100%. Record: docs/compat-reports/spark-2026-10-30/README.md. llama.cpp dde879bc on the CPU against the same reference (token ids): Q4_K_M 0.123 / 85.0% / 91.5%, not distinguishable from Runner per position (Wilcoxon p 0.074); Q8_0 0.0086 against Runner's 0.0132, one position (the file's Q8_0 tips a massive activation there, R4.28) carrying Runner's mean.
- **Context tested:** 4096.
- **Known limitations:** On Metal the exact GELU computes erf by Abramowitz and Stegun 7.1.26 (absolute error at most 1.5e-7; Metal has no erf), where the CPU and CUDA use erff. A required or named tool choice takes the generic JSON envelope on this family. Metal ran 36/36 layers and matched CPU top tokens at 143/143 single-row and 142/143 batched positions. All were within 0.5 nats. The identity test measured 2.61e-05 mean absolute logit difference relative to range (limit 0.001). On the same IDs, CPU llama.cpp `b344b48` matched 142/143 single-row top tokens, 143/143 within 0.5 nats on both sides. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 289 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores. Tokenization matched on 721 strings. Nine token-type reports remain for publisher added tokens. The embedded and publisher template texts differ. Both matched all 23 rendering and token checks.
- **Still missing:** A Q8_0 row (the fidelity file, measured here, with no device record yet).
- **Evidence:** [docs/compat-reports/1.7.1-2026-10-30-macos-arm64-spark-x2.6-4b-q4_k_m.json](compat-reports/1.7.1-2026-10-30-macos-arm64-spark-x2.6-4b-q4_k_m.json), [docs/compat-reports/spark-2026-10-30/README.md](compat-reports/spark-2026-10-30/README.md), [docs/compat-reports/spark2_5-gpu-2026-10-30/README.md](compat-reports/spark2_5-gpu-2026-10-30/README.md), [docs/compat-reports/spark-2026-10-30/gold-logits-cpu-x2.6-q8-q4.json](compat-reports/spark-2026-10-30/gold-logits-cpu-x2.6-q8-q4.json), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/spark-x2.6-4b-q4_k_m/gold-metal-8.json](compat-reports/metal-training/spark-x2.6-4b-q4_k_m/gold-metal-8.json).
- **Validation run:** on macos-arm64-metal, cpu backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `42a4c173422d4070`, [pin](../tests/compatibility/tier-smoke/spark-x2.6-4b-q4_k_m.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `42a4c173422d4070`, [pin](../tests/compatibility/tier-smoke/spark-x2.6-4b-q4_k_m.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `a7a4d2bac396`, output sha256 `42a4c173422d4070`, [pin](../tests/compatibility/tier-smoke/spark-x2.6-4b-q4_k_m.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### StableLM

#### StableLM 2 1.6B Chat (Stability AI)

<a id="stablelm-2-1.6b-chat-q8_0"></a>
##### `stablelm-2-1_6b-chat.Q8_0.gguf`

mradermacher's Q8_0 of Stability AI's StableLM 2 1.6B Chat, under the Stability AI Non-Commercial Research Community License (not for commercial use), runs on CPU and Metal. Against the publisher's float32 checkpoint it reads 0.0041 ± 0.0003 mean KLD and 100% margin-qualified top-1 over 544 positions inside the model's 4,096-token context (two windows of 272: 0.0043 and 0.0039; plain top-1 98.2%, CPU), against a bar of 0.05 and 97%.

- **File:** `stablelm-2-1_6b-chat.Q8_0.gguf` (sha256 `70fa97127815cffc3e5dd004976c8986fca1011c74bb8fd581c784cdc00b9760`, 1,751,882,848 bytes, from [mradermacher/stablelm-2-1_6b-chat-GGUF](https://huggingface.co/mradermacher/stablelm-2-1_6b-chat-GGUF) at revision `037d59f734d3`).
- **Upstream checkpoint:** stabilityai/stablelm-2-1_6b-chat at revision `f3fe67057c27`.
- **Quantization:** Q8_0 (mradermacher).
- **Licence:** `stability-ai-non-commercial-research-community`, as the stabilityai/stablelm-2-1_6b-chat model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against the publisher's checkpoint computed in float32 on CPU (Transformers 5.16.1, SDPA). Two 272-position windows of gold-corpus-2k at stride 15, starting at 8 and 15, used token IDs and the top 20 predictions. Single-row Metal scored 0.004183 mean KLD and 380/380 high-margin matches. Batched Metal scored 0.003994 mean KLD and 380/380 high-margin matches. Both met the 0.05 and 97% targets with a 0.5-nat margin. mradermacher's Q8_0 (revision 037d59f7, the plain repository) against Stability AI's float32 checkpoint at f3fe6705 on the CPU (transformers 5.16.1, gold-logits.py, two windows of 272 positions at stride 15 over gold-corpus-2k from 8 and from 15, inside the model's trained 4,096-token context, token-id keyed, Runner CPU score files of 4,096 tokens from the batched prefill route): pooled 0.0041 ± 0.0003 mean KLD (SE, 544 positions; windows 0.0043 and 0.0039) / 98.2% top-1 / 100% margin-qualified (380/380). Measured and not admitted: mradermacher's Q4_K_M of the same repository (0.1114 ± 0.0077 mean KLD, 93.95% margin-qualified) and mradermacher's i1 Q4_K_M with an importance matrix (0.0662 ± 0.0037, 97.37%; the KLD point estimate is over 0.05). Tokenizer pre stablelm2: 0 of 721 corpus strings and 0 of 99,474 vocabulary entries differ from the publisher's tokenizer.json at f3fe6705; template family chatml (stablelm2), conformance 16/16 in text and tokens against the publisher's chat template, including its default system turn ('You are a helpful assistant.'), which Runner writes since R4.39.3. The publisher's own GGUF exists only for the 12B chat model (stabilityai/stablelm-2-12b-chat-GGUF), not this size. Record: docs/compat-reports/stablelm-2-1.6b-chat-2026-11-13/README.md.
- **Context tested:** 4096.
- **Known limitations:** The CUDA build still uses the CPU for this architecture. The model's trained context is 4,096 tokens; a larger -c applies YaRN. Measured and not admitted: mradermacher's Q4_K_M of the same repository (0.1114 ± 0.0077 mean KLD, 93.95% margin-qualified) and mradermacher's i1 Q4_K_M with an importance matrix (0.0662 ± 0.0037, 97.37%; the KLD point estimate is over 0.05). On load the file resolves to architecture stablelm, tokenizer pre stablelm2, template chatml, tool family qwen_json and the generic sampling preset (there is no StableLM preset). Licence: the Stability AI Non-Commercial Research Community License (the model card says 'other' and ships the licence text). Metal ran 24/24 layers and matched CPU top tokens at 143/143 single-row and 142/143 batched positions. All were within 0.5 nats. The identity test measured 1.89e-05 mean absolute logit difference relative to range (limit 0.001). On the same IDs, CPU llama.cpp `b344b48` matched 139/143 single-row top tokens, 143/143 within 0.5 nats on both sides. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 169 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores. The saved reply lists the Sun before Mercury. The smoke checks repeatable bytes and the presence of Mercury, without grading the list.
- **Still missing:** CUDA device inference, the Windows CUDA host's cells, and task quality.
- **Evidence:** [docs/compat-reports/1.18.0-2026-11-13-linux-x86_64-stablelm-2-1.6b-chat.json](compat-reports/1.18.0-2026-11-13-linux-x86_64-stablelm-2-1.6b-chat.json), [docs/compat-reports/stablelm-2-1.6b-chat-2026-11-13/README.md](compat-reports/stablelm-2-1.6b-chat-2026-11-13/README.md), [tests/compatibility/coverage.json](../tests/compatibility/coverage.json), [docs/compat-reports/metal-training/stablelm-2-1.6b-chat-q8_0/gold-metal-8.json](compat-reports/metal-training/stablelm-2-1.6b-chat-q8_0/gold-metal-8.json), [docs/compat-reports/metal-training/stablelm-2-1.6b-chat-q8_0/gold-metal-15.json](compat-reports/metal-training/stablelm-2-1.6b-chat-q8_0/gold-metal-15.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.18.0 on 2026-11-13.
- **CPU:** ✅ v1.18.0 2026-11-13 on linux-x86_64-cuda at commit `dacf399efb1f`, output sha256 `c29a76cd7b0c4413`, [pin](../tests/compatibility/tier-smoke/stablelm-2-1.6b-chat-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): stablelm normalises with LayerNorm and the GPU backends implement RMSNorm only, so a CUDA build serves this model on the CPU (the architecture table's cpu_only rule, src/arch.h; the load says so).
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `0bcbd5621c37`, output sha256 `c29a76cd7b0c4413`, [pin](../tests/compatibility/tier-smoke/stablelm-2-1.6b-chat-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Trinity Nano

#### Trinity Nano

<a id="trinity-nano-preview-q8_0"></a>
##### `Trinity-Nano-Preview-Q8_0.gguf`

Arcee's Q8_0 of Trinity Nano Preview runs on CPU and Metal for text, with LoRA training and serving.

- **File:** `Trinity-Nano-Preview-Q8_0.gguf` (sha256 `5fcc2428c325e8b2035d280ff28c4c659ea240ce317a9536f230acfc352b79d1`, 6,531,428,640 bytes, from [arcee-ai/Trinity-Nano-Preview-GGUF](https://huggingface.co/arcee-ai/Trinity-Nano-Preview-GGUF) at revision `2aa08593b792`).
- **Upstream checkpoint:** arcee-ai/Trinity-Nano-Preview.
- **Quantization:** Q8_0.
- **Licence:** `openmdw-1.1`, as the arcee-ai/Trinity-Nano-Preview model card states it.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (a publisher float32 comparison exists):** Metal against Arcee's checkpoint at e2ef4a3b computed in float32 on CPU (Transformers 5.16.1, SDPA). Two 272-position windows of gold-corpus-2k at stride 15, starting at 8 and 15, used token IDs and the top 20 predictions. Transformers prepended BOS (ID 0), which the GGUF omits on raw text. The Metal comparison used the reference IDs including BOS. Single-row Metal scored 0.029828 mean KLD and 385/387 high-margin matches. Batched Metal scored 0.030165 mean KLD and 385/387 high-margin matches. Both met the 0.05 and 97% targets with a 0.5-nat margin. This file against Arcee's float32 reference (1.5.0 golden pass, 2,000 positions): margin-qualified top-1 97.43%, mean KL 0.0626 (llama.cpp 97.80%, 0.0610); at bf16 both engines sit about 0.045 of mean KL from the publisher, a shared reproduction gap not yet explained.
- **Context tested:** 4608.
- **Known limitations:** The short sample uses the file's normal tokenization. The publisher comparison explicitly supplies the reference token IDs. For the separate 143-position raw-text check without BOS, Metal ran 56/56 layers and matched CPU top tokens at 142/143 single-row and 138/143 batched positions. All were within 0.5 nats. The identity test measured 2.32e-05 mean absolute logit difference relative to range (limit 0.001). On the same IDs, CPU llama.cpp `b344b48` matched 128/143 single-row top tokens, 138/143 within 0.5 nats on both sides. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 7238 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores.
- **Still missing:** Full-window validation and a CUDA device route.
- **Evidence:** [docs/golden-pass-2026-10-22.md](golden-pass-2026-10-22.md), [docs/model-evidence.md](model-evidence.md), [docs/compat-reports/metal-training/trinity-nano-preview-q8_0/gold-metal-8.json](compat-reports/metal-training/trinity-nano-preview-q8_0/gold-metal-8.json), [docs/compat-reports/metal-training/trinity-nano-preview-q8_0/gold-metal-15.json](compat-reports/metal-training/trinity-nano-preview-q8_0/gold-metal-15.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.21.0 on 2026-11-21.
- **CPU:** ✅ v1.21.0 2026-11-21 on linux-x86_64-cuda at commit `7b0d9e4cd938`, output sha256 `dd5cc4932b696923`, [pin](../tests/compatibility/tier-smoke/trinity-nano-preview-q8_0.linux-x86_64-cuda.cpu.txt)
- **CUDA:** [n/a](../MANUAL.md#support-matrix): afmoe (gated attention with sparse MoE) has no CUDA path; CUDA refuses it and the file runs on the CPU.
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `101e27db191c`, output sha256 `b26e284a3452dbba`, [pin](../tests/compatibility/tier-smoke/trinity-nano-preview-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

### Xyntetik-Kvist-14B

#### Xyntetik-Kvist-14B

<a id="xyntetik-kvist-14b-bf16"></a>
##### `Xyntetik-Kvist-14B-BF16.gguf`

Built for one job, tool-calling agent loops on this runner from a 24 GB card, and not a drop-in replacement for Muse-Glimmer-30B or any general-purpose model: a dense 14B student distilled from Muse-Glimmer-30B, this is its BF16 file.

- **File:** `Xyntetik-Kvist-14B-BF16.gguf` (sha256 `daf422db9d0853d53ec8abb8fe9cd3f1e33ea53dffe7cca476225fbe1bc5d5c6`, 28,903,141,184 bytes, from [Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF) at revision `e6f66cdda4c5`).
- **Upstream checkpoint:** Joakimpalm-Zen/Xyntetik-Kvist-14B.
- **Quantization:** BF16.
- **Licence:** `apache-2.0`, as the Joakimpalm-Zen/Xyntetik-Kvist-14B model card states it.
- **Published, with a limit:** Owner decision 2026-12-08: the four Kvist-14B files move to Tier 2 in the roster for the next release and stay published.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (this project is the publisher and its BF16 file is the reference):** Metal against the publisher's BF16 checkpoint at `663e3846` in float32 on CPU (Transformers 5.16.1, MuseGlimmerForConditionalGeneration, eager attention). Both routes used the same 3,610 gold-corpus-2k token IDs including BOS, grading the top 20 predictions at 300 positions starting at 8 with stride 12. Single-row Metal scored 5.08698e-08 mean KLD and 175/175 high-margin matches. Batched Metal scored 8.36197e-08 mean KLD and 175/175 high-margin matches. Both met the joint targets of at most 0.05 mean KLD and at least 97% agreement above a 0.5-nat margin. This project is the publisher: the BF16 file is the reference. The release gate was task-level (five arms, 57 of 60 held-out tasks where the parent solves 60), not a fidelity bar.
- **Context tested:** 4096.
- **Known limitations:** Metal ran 52/52 layers and matched CPU top tokens at 143/143 single-row and 143/143 batched positions. All were within 0.5 nats. The identity test measured 5.14e-06 mean absolute logit difference relative to range (limit 0.001). On the same IDs including BOS, CPU llama.cpp `b344b48` matched 143/143 single-row top tokens, 143/143 within 0.5 nats on both sides. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 417 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores. In Chat Completions and Responses a JSON schema constrained the answer without changing the 61-token prompt. All 27 Kvist template cases matched the published text and token IDs under the documented BOS and date rules. Tokenization matched on 721 strings and 198,172 decodable vocabulary entries. The vocabulary comparison omits partial UTF-8 fragments.
- **Still missing:** Longer-context Metal validation and a task-level Metal evaluation.
- **Evidence:** [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts), [docs/compat-reports/metal-training/xyntetik-kvist-14b-bf16/gold-metal-8.json](compat-reports/metal-training/xyntetik-kvist-14b-bf16/gold-metal-8.json).
- **Validation run:** on linux-x86_64-cuda, cpu backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `3b2c21c82306`, output sha256 `c89c26e516c5d4dd`, [pin](../tests/compatibility/tier-smoke/xyntetik-kvist-14b-bf16.linux-x86_64-cuda.cpu.txt)
- **CUDA:** ☐ not run
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `fabacbabde01`, output sha256 `c89c26e516c5d4dd`, [pin](../tests/compatibility/tier-smoke/xyntetik-kvist-14b-bf16.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="xyntetik-kvist-14b-iq4_nl-mix"></a>
##### `Xyntetik-Kvist-14B-IQ4_NL-mix.gguf`

Built for one job, tool-calling agent loops on this runner from a 24 GB card, and not a drop-in replacement for Muse-Glimmer-30B or any general-purpose model: a dense 14B student distilled from Muse-Glimmer-30B, this is its IQ4_NL mix file.

- **File:** `Xyntetik-Kvist-14B-IQ4_NL-mix.gguf` (sha256 `c74b27a5a39c894c4d1a1a2ae140de0cee125fc5cc9a7c96db9b7355bf8709a3`, 7,612,384,384 bytes, from [Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF) at revision `e6f66cdda4c5`).
- **Upstream checkpoint:** Joakimpalm-Zen/Xyntetik-Kvist-14B.
- **Quantization:** IQ4_NL mix.
- **Licence:** `apache-2.0`, as the Joakimpalm-Zen/Xyntetik-Kvist-14B model card states it.
- **Published, with a limit:** Owner decision 2026-12-08: the four Kvist-14B files move to Tier 2 in the roster for the next release and stay published.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (this project is the publisher and its BF16 file is the reference):** Metal against the publisher's BF16 checkpoint at `663e3846` in float32 on CPU (Transformers 5.16.1, MuseGlimmerForConditionalGeneration, eager attention). Both routes used the same 3,610 gold-corpus-2k token IDs including BOS, grading the top 20 predictions at 300 positions starting at 8 with stride 12. Single-row Metal scored 0.0225092 mean KLD and 175/175 high-margin matches. Batched Metal scored 0.0225078 mean KLD and 175/175 high-margin matches. Both met the joint targets of at most 0.05 mean KLD and at least 97% agreement above a 0.5-nat margin. This project is the publisher: the BF16 file is the reference. The release gate was task-level (five arms, 57 of 60 held-out tasks where the parent solves 60), not a fidelity bar.
- **Context tested:** 4096.
- **Known limitations:** Metal ran 52/52 layers and matched CPU top tokens at 143/143 single-row and 143/143 batched positions. All were within 0.5 nats. The identity test measured 5.43e-06 mean absolute logit difference relative to range (limit 0.001). On the same IDs including BOS, CPU llama.cpp `b344b48` matched 142/143 single-row top tokens, 143/143 within 0.5 nats on both sides. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 417 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores. In Chat Completions and Responses a JSON schema constrained the answer without changing the 61-token prompt. All 27 Kvist template cases matched the published text and token IDs under the documented BOS and date rules. Tokenization matched on 721 strings and 198,172 decodable vocabulary entries. The vocabulary comparison omits partial UTF-8 fragments.
- **Still missing:** Longer-context Metal validation and a task-level Metal evaluation.
- **Evidence:** [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts), [docs/compat-reports/metal-training/xyntetik-kvist-14b-iq4_nl-mix/gold-metal-8.json](compat-reports/metal-training/xyntetik-kvist-14b-iq4_nl-mix/gold-metal-8.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `c89c26e516c5d4dd`, [pin](../tests/compatibility/tier-smoke/xyntetik-kvist-14b-iq4_nl-mix.windows-x86_64-cuda.cpu.txt)
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `c89c26e516c5d4dd`, [pin](../tests/compatibility/tier-smoke/xyntetik-kvist-14b-iq4_nl-mix.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `520c5a53f305`, output sha256 `c89c26e516c5d4dd`, [pin](../tests/compatibility/tier-smoke/xyntetik-kvist-14b-iq4_nl-mix.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="xyntetik-kvist-14b-q5_0-mix"></a>
##### `Xyntetik-Kvist-14B-Q5_0-mix.gguf`

Built for one job, tool-calling agent loops on this runner from a 24 GB card, and not a drop-in replacement for Muse-Glimmer-30B or any general-purpose model: a dense 14B student distilled from Muse-Glimmer-30B, this is its Q5_0 mix file.

- **File:** `Xyntetik-Kvist-14B-Q5_0-mix.gguf` (sha256 `37af54b4cef4445bbbf23e8fbf0ceec8dc9b01b38dab0dc7f9e2bd2fd79f3a56`, 10,295,023,424 bytes, from [Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF) at revision `e6f66cdda4c5`).
- **Upstream checkpoint:** Joakimpalm-Zen/Xyntetik-Kvist-14B.
- **Quantization:** Q5_0 mix.
- **Licence:** `apache-2.0`, as the Joakimpalm-Zen/Xyntetik-Kvist-14B model card states it.
- **Published, with a limit:** Owner decision 2026-12-08: the four Kvist-14B files move to Tier 2 in the roster for the next release and stay published.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (this project is the publisher and its BF16 file is the reference):** Metal against the publisher's BF16 checkpoint at `663e3846` in float32 on CPU (Transformers 5.16.1, MuseGlimmerForConditionalGeneration, eager attention). Both routes used the same 3,610 gold-corpus-2k token IDs including BOS, grading the top 20 predictions at 300 positions starting at 8 with stride 12. Single-row Metal scored 0.00951062 mean KLD and 175/175 high-margin matches. Batched Metal scored 0.00951051 mean KLD and 175/175 high-margin matches. Both met the joint targets of at most 0.05 mean KLD and at least 97% agreement above a 0.5-nat margin. This project is the publisher: the BF16 file is the reference. The release gate was task-level (five arms, 57 of 60 held-out tasks where the parent solves 60), not a fidelity bar.
- **Context tested:** 4096.
- **Known limitations:** Metal ran 52/52 layers and matched CPU top tokens at 143/143 single-row and 143/143 batched positions. All were within 0.5 nats. The identity test measured 7.27e-06 mean absolute logit difference relative to range (limit 0.001). On the same IDs including BOS, CPU llama.cpp `b344b48` matched 143/143 single-row top tokens, 143/143 within 0.5 nats on both sides. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 417 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores. In Chat Completions and Responses a JSON schema constrained the answer without changing the 61-token prompt. All 27 Kvist template cases matched the published text and token IDs under the documented BOS and date rules. Tokenization matched on 721 strings and 198,172 decodable vocabulary entries. The vocabulary comparison omits partial UTF-8 fragments.
- **Still missing:** Longer-context Metal validation and a task-level Metal evaluation.
- **Evidence:** [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts), [docs/compat-reports/metal-training/xyntetik-kvist-14b-q5_0-mix/gold-metal-8.json](compat-reports/metal-training/xyntetik-kvist-14b-q5_0-mix/gold-metal-8.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.22.0 on 2026-11-26.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.22.0 2026-11-26 on windows-x86_64-cuda at commit `a616bb8ecbea`, output sha256 `c89c26e516c5d4dd`, [pin](../tests/compatibility/tier-smoke/xyntetik-kvist-14b-q5_0-mix.windows-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `38830aa56e5c`, output sha256 `c89c26e516c5d4dd`, [pin](../tests/compatibility/tier-smoke/xyntetik-kvist-14b-q5_0-mix.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="xyntetik-kvist-14b-q8_0"></a>
##### `Xyntetik-Kvist-14B-Q8_0.gguf`

Built for one job, tool-calling agent loops on this runner from a 24 GB card, and not a drop-in replacement for Muse-Glimmer-30B or any general-purpose model: a dense 14B student distilled from Muse-Glimmer-30B, this is its Q8_0 file.

- **File:** `Xyntetik-Kvist-14B-Q8_0.gguf` (sha256 `cdb73543a6fc22f7faa5bbab0176ab2d5b1b590b46870d2d22f2a2510caaacb6`, 15,363,224,384 bytes, from [Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF) at revision `e6f66cdda4c5`).
- **Upstream checkpoint:** Joakimpalm-Zen/Xyntetik-Kvist-14B.
- **Quantization:** Q8_0.
- **Licence:** `apache-2.0`, as the Joakimpalm-Zen/Xyntetik-Kvist-14B model card states it.
- **Published, with a limit:** Owner decision 2026-12-08: the four Kvist-14B files move to Tier 2 in the roster for the next release and stay published.
- **Features claimed:** text. A feature not listed is not claimed.
- **Numerical anchor (this project is the publisher and its BF16 file is the reference):** Metal against the publisher's BF16 checkpoint at `663e3846` in float32 on CPU (Transformers 5.16.1, MuseGlimmerForConditionalGeneration, eager attention). Both routes used the same 3,610 gold-corpus-2k token IDs including BOS, grading the top 20 predictions at 300 positions starting at 8 with stride 12. Single-row Metal scored 0.00139962 mean KLD and 175/175 high-margin matches. Batched Metal scored 0.00145747 mean KLD and 175/175 high-margin matches. Both met the joint targets of at most 0.05 mean KLD and at least 97% agreement above a 0.5-nat margin. This project is the publisher: the BF16 file is the reference. The release gate was task-level (five arms, 57 of 60 held-out tasks where the parent solves 60), not a fidelity bar.
- **Context tested:** 4096.
- **Known limitations:** Metal ran 52/52 layers and matched CPU top tokens at 143/143 single-row and 143/143 batched positions. All were within 0.5 nats. The identity test measured 4.95e-06 mean absolute logit difference relative to range (limit 0.001). On the same IDs including BOS, CPU llama.cpp `b344b48` matched 142/143 single-row top tokens, 143/143 within 0.5 nats on both sides. Four rank-8 LoRA updates with `--train-gpu` used Metal for all 417 tracked weights. CPU and Metal losses and adapter bytes matched, including a restart on Metal from the CPU checkpoint at step two. The adapter reloaded on Metal and changed the scores. In Chat Completions and Responses a JSON schema constrained the answer without changing the 61-token prompt. All 27 Kvist template cases matched the published text and token IDs under the documented BOS and date rules. Tokenization matched on 721 strings and 198,172 decodable vocabulary entries. The vocabulary comparison omits partial UTF-8 fragments.
- **Still missing:** Longer-context Metal validation and a task-level Metal evaluation.
- **Evidence:** [MANUAL.md#published-artifacts](../MANUAL.md#published-artifacts), [docs/compat-reports/metal-training/xyntetik-kvist-14b-q8_0/gold-metal-8.json](compat-reports/metal-training/xyntetik-kvist-14b-q8_0/gold-metal-8.json).
- **Validation run:** on linux-x86_64-cuda, cuda backend; last run 1.5.1 on 2026-10-24.
- **CPU:** ☐ not run
- **CUDA:** ✅ v1.5.1 2026-10-24 on linux-x86_64-cuda at commit `a3a741236eb0`, output sha256 `c89c26e516c5d4dd`, [pin](../tests/compatibility/tier-smoke/xyntetik-kvist-14b-q8_0.linux-x86_64-cuda.cuda.txt)
- **Metal:** ✅ v1.26.0 2026-12-20 on macos-arm64-metal at commit `62a8dcbd6141`, output sha256 `c89c26e516c5d4dd`, [pin](../tests/compatibility/tier-smoke/xyntetik-kvist-14b-q8_0.macos-arm64-metal.metal.txt)
- **LoRA training:** supported (runner 1.26.0, 2026-12-20).
- **LoRA adapter serving:** supported (runner 1.26.0, 2026-12-20).

<a id="upcoming"></a>
## Upcoming, planned and not supported yet

### Kolibri-1 (Aleph Alpha, 78B)

<a id="kolibri-1"></a>
#### Kolibri-1 (Aleph Alpha, 78B)

Not admitted: a new architecture.

- **Numerical anchor:** anchor: agreement with another engine, not fidelity. A float32 reference is not feasible.
- **Missing:** Read the model code first, then an admission; 78B at Q4 is about 45 GB, the lab CPU box only.

### occamy-1.0 (Accio-Lab's finetune of Qwen3.6-35B-A3B)

<a id="occamy-1.0"></a>
#### occamy-1.0 (Accio-Lab's finetune of Qwen3.6-35B-A3B)

Text path only: Accio-Lab's finetune of Qwen3.6-35B-A3B, not a Qwen release. None of the publisher's K-quant files passes the fidelity bar against Accio-Lab's BF16 parent computed in float32: Q8_0 0.0590 mean KLD and 98.7% margin-qualified top-1, Q6_K 0.0836 and 95.4%, Q5_K_M 0.0970 and 95.8%, Q4_K_M 0.258 and 85.7% (bars 0.05 and 97%, 300 positions, CPU; R4.27.7).

- **Numerical anchor:** anchor: the publisher's files against its BF16 parent in float32, all below the bar (record).
- **Missing:** A file that passes the bar. The publisher's GGUF files (Accio-Lab/occamy-1.0-GGUF at 15027de4) read 1.7x (Q8_0) to 5.4x (Q4_K_M) the base Qwen3.6-35B-A3B's files by the same method, with the Q5_K_M and Q6_K near one level; where that distance comes from is not yet read (a conversion of the parent by the lab would separate the publisher's files from the engine). The tokenizer (0/721, 0/247,091 against the publisher's tokenizer.json, the qwen2 split its header labels) and the template (25/25 in text and tokens, Qwen3.6-35B-A3B's bytes) pass; record: docs/compat-reports/occamy-1.0-2026-11-06/README.md.

<a id="exempt"></a>
## Published, not a Runner model file

- [Joakimpalm-Zen/Xyntetik-Kvist-14B](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B): Training weights in safetensors, not a Runner model file; the GGUF files are rows.
- [Joakimpalm-Zen/Xyntetik-Kvist-14B-research-checkpoints](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B-research-checkpoints): Weights to resume the training from, not a Runner model file.
- [Joakimpalm-Zen/Xyntetik-Blad-Genesis-0.7M](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Blad-Genesis-0.7M): A toy-scale research artifact with no GGUF, not a Runner model (the manual says so).
- [Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M](https://huggingface.co/Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M) (`study/`): Research adapters from the training study, not served artifacts.
- [Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF) (`evidence/`): The importance matrix behind the IQ4_NL mix, evidence and not a model file.

<a id="transition-log"></a>
## Transition log

Changes in validation scope, oldest first. Last validated release is the Runner version of the newest passing gate the roster had recorded on the row when it moved; none recorded means the roster held no gate for it then, which is every row at the 2026-10-22 migration.

| Effective | Row | Tier | Reason | Last validated release |
|---|---|---|---|---|
| 2026-10-22 | [Cloudflare Clef (clef, on Qwen3.8-27B), `Cloudflare_clef-IQ3_M.gguf`](#cloudflare-clef-iq3_m) | Tier 1, actively validated | Migration: on the owner's Tier 1 roster (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Qwen3.8-27B, `Qwen3.8-27B-UD-Q4_K_M.gguf`](#qwen3.8-27b-ud-q4_k_m) | Tier 1, actively validated | Migration: on the owner's Tier 1 roster (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Gemma 4 12B, `gemma-4-12b-it-qat-q4_0.gguf`](#gemma-4-12b-it-qat-q4_0) | Tier 1, actively validated | Migration: on the owner's Tier 1 roster (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Gemma 4 26B-A4B, `gemma-4-26B_q4_0-it.gguf`](#gemma-4-26b-a4b-it-qat-q4_0) | Tier 1, actively validated | Migration: on the owner's Tier 1 roster (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Gemma 4 31B, `gemma-4-31B-it-Q4_0.gguf`](#gemma-4-31b-it-q4_0) | Tier 1, actively validated | Migration: on the owner's Tier 1 roster (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Muse-Glimmer-30B, `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`](#muse-glimmer-30b-kquant) | Tier 1, actively validated | Migration: on the owner's Tier 1 roster (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Granite-4.2-8B, `granite-4.2-8b-Q4_K_M.gguf`](#granite-4.2-8b-q4_k_m) | Tier 1, actively validated | Migration: on the owner's Tier 1 roster (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Granite-4.2-8B, `granite-4.2-8b-Q8_0.gguf`](#granite-4.2-8b-q8_0) | Tier 1, actively validated | Migration: on the owner's Tier 1 roster (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Trinity Nano, `Trinity-Nano-Preview-Q8_0.gguf`](#trinity-nano-preview-q8_0) | Tier 1, actively validated | Migration: policy decision 2026-10-22, Tier 1 as the pinned afmoe file (the manual's 8 GB recommendation and a 1.5.0 golden-pass row). | none recorded |
| 2026-10-22 | [Qwen3.8-27B, `Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered.gguf`](#qwen3.8-27b-gsq-rco-iq3_s-recovered) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Qwen3.8-27B, `Qwen3.8-27B-MTP-Q8_0.gguf`](#qwen3.8-27b-mtp-q8_0) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Xyntetik-Kvist-14B, `Xyntetik-Kvist-14B-BF16.gguf`](#xyntetik-kvist-14b-bf16) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Xyntetik-Kvist-14B, `Xyntetik-Kvist-14B-Q8_0.gguf`](#xyntetik-kvist-14b-q8_0) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Xyntetik-Kvist-14B, `Xyntetik-Kvist-14B-Q5_0-mix.gguf`](#xyntetik-kvist-14b-q5_0-mix) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Xyntetik-Kvist-14B, `Xyntetik-Kvist-14B-IQ4_NL-mix.gguf`](#xyntetik-kvist-14b-iq4_nl-mix) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Qwen3-30B-A3B selective precision, `Qwen3-30B-A3B-expq4_0-attnq8_0.gguf`](#qwen3-30b-a3b-expq4_0-attnq8_0) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Qwen3-Coder-30B-A3B keep-120, `Qwen3-Coder-30B-A3B-Instruct-keep120-Q4_K_M.gguf`](#qwen3-coder-30b-a3b-instruct-keep120-q4_k_m) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Gemma 4 E2B, `gemma-4-E2B-it-Q4_K_M-Q4_0-mix.gguf`](#gemma-4-e2b-it-q4_k_m-q4_0-mix) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [NVIDIA Nemotron Nano 9B v2, `NVIDIA-Nemotron-Nano-9B-v2-Q8_0.gguf`](#nvidia-nemotron-nano-9b-v2-q8_0) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Gemma 4 31B, attention block 48 removed, `gemma-4-31B-it-attn48-removed-q4_0.gguf`](#gemma-4-31b-it-attn48-removed-q4_0) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Muse-Glimmer-30B surgical, `Muse-Glimmer-30B-surgical-4p75-Q4_K.gguf`](#muse-glimmer-30b-surgical-4p75-q4_k) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Muse-Glimmer-30B surgical, `Muse-Glimmer-30B-surgical-6p34-Q8_0.gguf`](#muse-glimmer-30b-surgical-6p34-q8_0) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Muse-Glimmer-30B surgical, `Muse-Glimmer-30B-surgical-6p34-Q4_K-recovered.gguf`](#muse-glimmer-30b-surgical-6p34-q4_k-recovered) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Qwen3-4B Runner ToolUse, `merged-Q8_0.gguf`](#qwen3-4b-runner-tooluse-merged-q8_0) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Qwen3-4B Runner ToolUse, `Qwen3-4B-ToolUse-LoRA.gguf`](#qwen3-4b-runner-tooluse-lora) | Tier 1, actively validated | Migration: published under the maintainer's Hugging Face account, Tier 1 by policy decision 1. | none recorded |
| 2026-10-22 | [Qwen3.8-Flash-Next, `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf`](#qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head) | Tier 1, actively validated | Migration: published file, Tier 1 by policy decision 1; policy decision 2026-10-22: stays Tier 1 with 'experimental' first. | none recorded |
| 2026-10-22 | [Qwen3.8-Flash-Next, `Qwen3.8-Flash-Next-MTP-Q8_0.gguf`](#qwen3.8-flash-next-mtp-q8_0) | Tier 1, actively validated | Migration: published file, Tier 1 by policy decision 1; policy decision 2026-10-22: stays Tier 1 with 'experimental' first. | none recorded |
| 2026-10-22 | [gpt-oss-20b keep-30, `gpt-oss-20b-keep30-MXFP4.gguf`](#gpt-oss-20b-keep30-mxfp4) | Tier 2, maintained on report | Migration: policy decision 2026-10-22, Tier 2 with its near-miss disclosure; it stays published. | none recorded |
| 2026-10-22 | [Qwen3-4B, `Qwen_Qwen3-4B-Q4_K_M.gguf`](#qwen3-4b-q4_k_m-bartowski) | Tier 2, maintained on report | Migration: the base of a Tier 1 adapter, added 2026-10-23 so the adapter's smoke can run; not on the owner's Tier 1 roster. | none recorded |
| 2026-10-22 | [Qwen3.8-Flash-Next, `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`](#qwen3.8-flash-next-gsq-rco-iq3_s) | Tier 2, maintained on report | Migration: the trunk of a Tier 1 MTP head, added 2026-10-23 so the head's smoke can run; not on the owner's Tier 1 roster. | none recorded |
| 2026-10-22 | [Gemma 3 (gemma3)](#arch-gemma3) | Tier 2, maintained on report | Migration: an admitted architecture with no Tier 1 file (audit 2026-10-22, section C). | none recorded |
| 2026-10-22 | [Qwen3.8-35B-A3B-Distill (empero-ai's finetune of Qwen3.6-35B-A3B), `Qwen3.8-35B-A3B-Q6_K.gguf`](#empero-qwen3.8-35b-a3b-distill-q6_k) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Ornith-1.5-35B-A3B (ornith-ai), `Ornith-1.5-35B-Q8_0.gguf`](#ornith-1.5-35b-a3b-q8_0) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [MiniCPM-V-4.7-35B-A3B (openbmb), `MiniCPM-V-4_7-35B-A3B-Q8_0.gguf`](#minicpm-v-4.7-35b-a3b-q8_0) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Granite-4.2-30B, `granite-4.2-30b-Q4_K_M.gguf`](#granite-4.2-30b-q4_k_m) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Granite-4.2-30B, `granite-4.2-30b-Q8_0.gguf`](#granite-4.2-30b-q8_0) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Nemotron 3.5 Lightning-30B-A3B (NVIDIA), `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf`](#nemotron-3.5-lightning-30b-a3b-q4_0) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Qwen3.6-27B, `Qwen3.6-27B-Q4_K_M.gguf`](#qwen3.6-27b-q4_k_m) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Qwen3.6-27B, `Qwen3.6-27B-Q8_0.gguf`](#qwen3.6-27b-q8_0) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Cloudflare Clef Flash (clef, on Qwen3.5-9B), `Clef-Flash-Q4_K_M.gguf`](#cloudflare-clef-flash) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [NVIDIA Nemotron 3 Nano 30B-A3B (NVIDIA), `NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf`](#nemotron-3-nano-30b-a3b-q4_k_m) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [NVIDIA Nemotron 3.5 Bolt-74B-A9B (NVIDIA), `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`](#nemotron-3.5-bolt-74b-a9b-24gb) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [NVIDIA Nemotron 3.5 Super VL-120B-A12B (NVIDIA), `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf`](#nemotron-3.5-super-vl-120b-a12b-q4_0) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Kolibri-1 (Aleph Alpha, 78B)](#kolibri-1) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-22 | [Mellum2.1-12B-A2.5B-Thinking (JetBrains), `Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf`](#mellum2.1-12b-a2.5b-thinking-q4_k_m) | Upcoming, planned admission | Migration: on the owner's roster; the envelope is not complete (audit 2026-10-22). | none recorded |
| 2026-10-27 | [Cloudflare Clef (clef, on Qwen3.8-27B), `Cloudflare_clef-IQ3_M.gguf`](#cloudflare-clef-iq3_m) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; this is its publisher's file and the repository's downloads are the publisher's. Maintained on report; its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Qwen3.8-27B, `Qwen3.8-27B-UD-Q4_K_M.gguf`](#qwen3.8-27b-ud-q4_k_m) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; this is its publisher's file and the repository's downloads are the publisher's. Maintained on report; its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Gemma 4 12B, `gemma-4-12b-it-qat-q4_0.gguf`](#gemma-4-12b-it-qat-q4_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; this is its publisher's file and the repository's downloads are the publisher's. Maintained on report; its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Gemma 4 26B-A4B, `gemma-4-26B_q4_0-it.gguf`](#gemma-4-26b-a4b-it-qat-q4_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; this is its publisher's file and the repository's downloads are the publisher's. Maintained on report; its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Gemma 4 31B, `gemma-4-31B-it-Q4_0.gguf`](#gemma-4-31b-it-q4_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; this is its publisher's file and the repository's downloads are the publisher's. Maintained on report; its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Muse-Glimmer-30B, `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`](#muse-glimmer-30b-kquant) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; this is its publisher's file and the repository's downloads are the publisher's. Maintained on report; its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Granite-4.2-8B, `granite-4.2-8b-Q4_K_M.gguf`](#granite-4.2-8b-q4_k_m) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; this is its publisher's file and the repository's downloads are the publisher's. Maintained on report; its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Granite-4.2-8B, `granite-4.2-8b-Q8_0.gguf`](#granite-4.2-8b-q8_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; this is its publisher's file and the repository's downloads are the publisher's. Maintained on report; its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Trinity Nano, `Trinity-Nano-Preview-Q8_0.gguf`](#trinity-nano-preview-q8_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; this is its publisher's file and the repository's downloads are the publisher's. Maintained on report; its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Qwen3-30B-A3B selective precision, `Qwen3-30B-A3B-expq4_0-attnq8_0.gguf`](#qwen3-30b-a3b-expq4_0-attnq8_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 760 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Qwen3-Coder-30B-A3B keep-120, `Qwen3-Coder-30B-A3B-Instruct-keep120-Q4_K_M.gguf`](#qwen3-coder-30b-a3b-instruct-keep120-q4_k_m) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 813 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Gemma 4 E2B, `gemma-4-E2B-it-Q4_K_M-Q4_0-mix.gguf`](#gemma-4-e2b-it-q4_k_m-q4_0-mix) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 552 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [NVIDIA Nemotron Nano 9B v2, `NVIDIA-Nemotron-Nano-9B-v2-Q8_0.gguf`](#nvidia-nemotron-nano-9b-v2-q8_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 496 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Gemma 4 31B, attention block 48 removed, `gemma-4-31B-it-attn48-removed-q4_0.gguf`](#gemma-4-31b-it-attn48-removed-q4_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 454 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Muse-Glimmer-30B surgical, `Muse-Glimmer-30B-surgical-4p75-Q4_K.gguf`](#muse-glimmer-30b-surgical-4p75-q4_k) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 298 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Muse-Glimmer-30B surgical, `Muse-Glimmer-30B-surgical-6p34-Q8_0.gguf`](#muse-glimmer-30b-surgical-6p34-q8_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 339 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Muse-Glimmer-30B surgical, `Muse-Glimmer-30B-surgical-6p34-Q4_K-recovered.gguf`](#muse-glimmer-30b-surgical-6p34-q4_k-recovered) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 292 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Qwen3-4B Runner ToolUse, `merged-Q8_0.gguf`](#qwen3-4b-runner-tooluse-merged-q8_0) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 639 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Qwen3-4B Runner ToolUse, `Qwen3-4B-ToolUse-LoRA.gguf`](#qwen3-4b-runner-tooluse-lora) | Tier 2, maintained on report | Policy decision 2026-10-27: Tier 1 follows pull; the repository showed 639 downloads in the 30 days to 2026-10-27, under the 1,000 bar. Maintained on report; it stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-10-27 | [Cloudflare Clef IQ3_S recovered (clef, on Qwen3.8-27B), `Clef-backbone-IQ3_S.gguf`](#cloudflare-clef-iq3_s-recovered) | Tier 2, maintained on report | Admitted 2026-10-27 at Tier 2 (policy decision 2026-10-27: Tier 1 follows pull, and a new repository has no downloads yet). The card leads with the measured shortfall against the house bar. | none recorded |
| 2026-10-27 | [Cloudflare Clef IQ3_S recovered (clef, on Qwen3.8-27B), `clef-IQ3_S-recovery-QR-001e.lora.F16.gguf`](#cloudflare-clef-iq3_s-recovery-qr-001e-lora) | Tier 2, maintained on report | Admitted 2026-10-27 at Tier 2 (policy decision 2026-10-27: Tier 1 follows pull, and a new repository has no downloads yet). The card leads with the measured shortfall against the house bar. | none recorded |
| 2026-10-27 | [Cloudflare Clef IQ3_S recovered (clef, on Qwen3.8-27B), `clef-IQ3_S-recovery-QR-001b.lora.F16.gguf`](#cloudflare-clef-iq3_s-recovery-qr-001b-lora) | Tier 2, maintained on report | Admitted 2026-10-27 at Tier 2 (policy decision 2026-10-27: Tier 1 follows pull, and a new repository has no downloads yet). The card leads with the measured shortfall against the house bar. | none recorded |
| 2026-10-28 | [Nemotron 3.5 Bolt E4B, `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf`](#nemotron-3.5-bolt-e4b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-28 at Tier 2 on the owner's request (policy decision 2026-10-27: Tier 1 follows pull; this is the publisher's file and its downloads are the publisher's). Maintained on report, with the admitting run recorded. | none recorded |
| 2026-10-28 | [Cloudflare Clef IQ3_S recovered (clef, on Qwen3.8-27B), `Clef-IQ3_S.clef.gguf`](#cloudflare-clef-iq3_s-native) | Tier 2, maintained on report | Admitted 2026-10-28 at Tier 2 on the owner's direct request (the head added to the 2026-10-27 repository; policy decision 2026-10-27: Tier 1 follows pull, and the repository is under the bar). The card leads with the measured shortfall against the house bar and reports decisions descriptively. | none recorded |
| 2026-10-29 | [Nemotron 3.5 Bolt E4B, `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf`](#nemotron-3.5-bolt-e4b-q4_k_m) | Tier 1, actively validated | Owner decision 2026-10-29: promoted to Tier 1 for active validation (the publisher's file; the 2026-10-27 pull rule yields to the owner's call). The admitting Metal, CUDA and CPU cells and the train smoke stand as the record; the BF16-parent fidelity measurement is still owed. | 1.7.0 |
| 2026-10-29 | [Mellum2.1-12B-A2.5B-Thinking (JetBrains), `Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf`](#mellum2.1-12b-a2.5b-thinking-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-29 at Tier 2 (policy decision 2026-10-27: Tier 1 follows pull; this is the publisher's file and its downloads are the publisher's). The BF16-parent result is stated first; maintained on report, with the admitting run recorded. | none recorded |
| 2026-10-29 | [Mellum2.1-12B-A2.5B-Thinking (JetBrains), `Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf`](#mellum2.1-12b-a2.5b-thinking-q4_k_m) | Tier 1, actively validated | Owner decision 2026-10-29: promoted to Tier 1 for active validation (the publisher's file; the 2026-10-27 pull rule yields to the owner's call). The admitting CPU and CUDA cells stand as the record; the row keeps its fidelity reading (the Q4_K_M fails the bar against the BF16 parent, Q8_0 is the fidelity file); the Metal row and the Q8_0 cells are still owed. | 1.7.0 |
| 2026-10-29 | [MiniCPM5-2B (openbmb), `MiniCPM5-2B-Q8_0.gguf`](#minicpm5-2b-q8_0) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the first of nine; the files did not tokenize as the publisher's tokenizer does until the minicpm5 pre-tokenizer rule, the BOS rule and the minicpm5 template family landed. | none recorded |
| 2026-10-29 | [MiniCPM5-2B (openbmb), `MiniCPM5-2B-Q8_0.gguf`](#minicpm5-2b-q8_0) | Tier 2, maintained on report | Admitted 2026-10-29 at Tier 2 with the admitting Metal and CPU cells and a float32 reference measurement (policy 2026-10-27: Tier 1 follows pull or the owner's call). Maintained on report. | none recorded |
| 2026-10-29 | [MiniCPM5-2B (openbmb), `MiniCPM5-2B-Q4_K_M.gguf`](#minicpm5-2b-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the first of nine; the files did not tokenize as the publisher's tokenizer does until the minicpm5 pre-tokenizer rule, the BOS rule and the minicpm5 template family landed. | none recorded |
| 2026-10-29 | [MiniCPM5-2B (openbmb), `MiniCPM5-2B-Q4_K_M.gguf`](#minicpm5-2b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-29 at Tier 2 with the admitting Metal and CPU cells and a float32 reference measurement (policy 2026-10-27: Tier 1 follows pull or the owner's call). Maintained on report. | none recorded |
| 2026-10-29 | [MiMo-V2.6-Distill-Qwen-9B (XiaomiMiMo), `MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf`](#mimo-v2.6-distill-qwen-9b-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the second of nine; the file rendered as Qwen3-Coder's template and tokenized combining marks differently from the publisher's tokenizer until the mimo template family and the qwen2 split landed. | none recorded |
| 2026-10-29 | [MiMo-V2.6-Distill-Qwen-9B (XiaomiMiMo), `MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf`](#mimo-v2.6-distill-qwen-9b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-29 at Tier 2 with the admitting CPU cell from the Metal laptop and a float32 reference measurement (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-10-30 | [Cloudflare Clef Flash (clef, on Qwen3.5-9B), `Clef-Flash-Q4_K_M.gguf`](#cloudflare-clef-flash) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the Windows CUDA host's CPU and CUDA cells, the tokenizer and template checks; the float32 reference is owed (policy 2026-10-27: Tier 1 follows pull or the owner's call). Maintained on report. | none recorded |
| 2026-10-30 | [Cloudflare Clef Flash (clef, on Qwen3.5-9B), `Clef-Flash-Q8_0.gguf`](#cloudflare-clef-flash-q8_0) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the Windows CUDA host's CUDA cell (a layer split, --gpu 28 of 32), and the tokenizer and template checks of the Q4_K_M, which shares its vocabulary and template; the float32 reference is owed (policy 2026-10-27: Tier 1 follows pull or the owner's call). Maintained on report. | none recorded |
| 2026-10-30 | [LFM2.5-1.2B-Instruct (LiquidAI), `LFM2.5-1.2B-Instruct-Q8_0.gguf`](#lfm2.5-1.2b-instruct-q8_0) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29 (LFM2.5-24B-A2B); scope decided 2026-10-30 to admit the shared architecture through the dense 1.2B-Instruct first. The files did not load until the lfm2 architecture, its tokenizer rule and the lfm2 template family landed. | none recorded |
| 2026-10-30 | [LFM2.5-1.2B-Instruct (LiquidAI), `LFM2.5-1.2B-Instruct-Q8_0.gguf`](#lfm2.5-1.2b-instruct-q8_0) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell and a float32 reference measurement (policy 2026-10-27: Tier 1 follows pull or the owner's call). Maintained on report. | none recorded |
| 2026-10-30 | [LFM2.5-1.2B-Instruct (LiquidAI), `LFM2.5-1.2B-Instruct-Q4_K_M.gguf`](#lfm2.5-1.2b-instruct-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29 (LFM2.5-24B-A2B); scope decided 2026-10-30 to admit the shared architecture through the dense 1.2B-Instruct first. The files did not load until the lfm2 architecture, its tokenizer rule and the lfm2 template family landed. | none recorded |
| 2026-10-30 | [LFM2.5-1.2B-Instruct (LiquidAI), `LFM2.5-1.2B-Instruct-Q4_K_M.gguf`](#lfm2.5-1.2b-instruct-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell and a float32 reference measurement (policy 2026-10-27: Tier 1 follows pull or the owner's call). Maintained on report. | none recorded |
| 2026-10-30 | [LFM2.5-350M (LiquidAI), `LFM2.5-350M-Q8_0.gguf`](#lfm2.5-350m-q8_0) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29 (LFM2.5-24B-A2B); scope decided 2026-10-30 to admit the shared architecture through the dense 1.2B-Instruct first; the 350M follows as its own row. The files did not load until the lfm2 architecture, its tokenizer rule and the lfm2 template family landed. | none recorded |
| 2026-10-30 | [LFM2.5-350M (LiquidAI), `LFM2.5-350M-Q8_0.gguf`](#lfm2.5-350m-q8_0) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell and a float32 reference measurement (policy 2026-10-27: Tier 1 follows pull or the owner's call). Maintained on report. | none recorded |
| 2026-10-30 | [LFM2.5-350M (LiquidAI), `LFM2.5-350M-Q4_K_M.gguf`](#lfm2.5-350m-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29 (LFM2.5-24B-A2B); scope decided 2026-10-30 to admit the shared architecture through the dense 1.2B-Instruct first; the 350M follows as its own row. The files did not load until the lfm2 architecture, its tokenizer rule and the lfm2 template family landed. | none recorded |
| 2026-10-30 | [LFM2.5-350M (LiquidAI), `LFM2.5-350M-Q4_K_M.gguf`](#lfm2.5-350m-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell and a float32 reference measurement (policy 2026-10-27: Tier 1 follows pull or the owner's call). Maintained on report. | none recorded |
| 2026-10-30 | [LFM2.5-8B-A1B (LiquidAI), `LFM2.5-8B-A1B-Q4_K_M.gguf`](#lfm2.5-8b-a1b-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29 (the LFM2.5 family, after the dense 1.2B and 350M): the file loaded once lfm2moe was in, but rendered with the 1.2B's template rules, which its own earlier template revision does not follow. | none recorded |
| 2026-10-30 | [LFM2.5-8B-A1B (LiquidAI), `LFM2.5-8B-A1B-Q4_K_M.gguf`](#lfm2.5-8b-a1b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell from the Metal laptop (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-10-30 | [LFM2.5-24B-A2B (LiquidAI), `LFM2.5-24B-A2B-Q4_K_M.gguf`](#lfm2.5-24b-a2b-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the LFM2.5-24B-A2B item: the lfm2moe architecture is admitted with the 8B-A1B; its GGUF carries a third LFM2.5 template revision, implemented first. | none recorded |
| 2026-10-30 | [LFM2.5-24B-A2B (LiquidAI), `LFM2.5-24B-A2B-Q4_K_M.gguf`](#lfm2.5-24b-a2b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell from the lab CPU lane (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-10-30 | [Spark-X2.6-4B (XHToken), `Spark-X2.6-4B-Q4_K_M.gguf`](#spark-x2.6-4b-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the third item: a new architecture (spark2_5), its tokenizer rule and its chat templates, implemented before validation. | none recorded |
| 2026-10-30 | [Spark-X2.6-4B (XHToken), `Spark-X2.6-4B-Q4_K_M.gguf`](#spark-x2.6-4b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell from the Metal laptop (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-10-30 | [Spark-X2.5-4B (XHToken), `Spark-X2.5-4B-Q4_K_M.gguf`](#spark-x2.5-4b-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the third item: a new architecture (spark2_5), its tokenizer rule and its chat templates, implemented before validation. | none recorded |
| 2026-10-30 | [Spark-X2.5-4B (XHToken), `Spark-X2.5-4B-Q4_K_M.gguf`](#spark-x2.5-4b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell from the Metal laptop (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-10-30 | [K2-Horizon-0.9B (IFM), `K2-Horizon-1B-Q8_0.gguf`](#k2-horizon-0.9b-q8_0) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the fourth item: a new architecture (k2-horizon), its tokenizer rule and its chat template, implemented before validation. | none recorded |
| 2026-10-30 | [K2-Horizon-0.9B (IFM), `K2-Horizon-1B-Q8_0.gguf`](#k2-horizon-0.9b-q8_0) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting cells from the Metal laptop (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-10-30 | [K2-Horizon-0.9B (IFM), `K2-Horizon-1B-Q4_K_M.gguf`](#k2-horizon-0.9b-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the fourth item: a new architecture (k2-horizon), its tokenizer rule and its chat template, implemented before validation. | none recorded |
| 2026-10-30 | [K2-Horizon-0.9B (IFM), `K2-Horizon-1B-Q4_K_M.gguf`](#k2-horizon-0.9b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting cells from the Metal laptop (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-10-30 | [K2-Horizon-7B (IFM), `K2-Horizon-7B-Q8_0.gguf`](#k2-horizon-7b-q8_0) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the fourth item: the 7B member, which carries the grouped RMSNorm the 0.9B does not. | none recorded |
| 2026-10-30 | [K2-Horizon-7B (IFM), `K2-Horizon-7B-Q8_0.gguf`](#k2-horizon-7b-q8_0) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell from the lab CPU lane and a float32 reference measurement (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-10-30 | [K2-Horizon-7B (IFM), `K2-Horizon-7B-Q4_K_M.gguf`](#k2-horizon-7b-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the fourth item: the 7B member, which carries the grouped RMSNorm the 0.9B does not. | none recorded |
| 2026-10-30 | [K2-Horizon-7B (IFM), `K2-Horizon-7B-Q4_K_M.gguf`](#k2-horizon-7b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell from the lab CPU lane and a float32 reference measurement (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-10-30 | [flint (RecursiveSI), `flint-int4-q4_1.gguf`](#flint-int4-q4_1) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the fifth item: a new architecture (flint), its tokenizer rule and its chat template, implemented before validation. | none recorded |
| 2026-10-30 | [flint (RecursiveSI), `flint-int4-q4_1.gguf`](#flint-int4-q4_1) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell from the lab CPU lane (policy 2026-10-27); no float32 reference is feasible, so the anchor is agreement with another engine. Maintained on report. | none recorded |
| 2026-10-30 | [Qwen3.6-35B-A3B (Qwen), `Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf`](#qwen3.6-35b-a3b-q4_k_m) | Upcoming, planned admission | Owner's Hub-search validation queue of 2026-10-29, the qwen35moe items (Qwen3.6-35B-A3B first, by downloads): the files did not load until the qwen35moe architecture and Qwen 3.6's template landed. | none recorded |
| 2026-10-30 | [Qwen3.6-35B-A3B (Qwen), `Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf`](#qwen3.6-35b-a3b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-10-30 at Tier 2 with the admitting CPU cell from the lab CPU lane (policy 2026-10-27). Maintained on report. | none recorded |
| 2026-11-01 | [Hemmingway-1 (HemmingwayAI), `Hemmingway-1.Q4_K_M.gguf`](#hemmingway-1-q4_k_m) | Tier 2, maintained on report | Owner's Hub-search validation queue of 2026-10-29 (R4.27), validation only under CC-BY-NC-4.0: admitted 2026-11-01 at Tier 2 with a CPU cell and a float32 reference measurement. Maintained on report. | none recorded |
| 2026-11-01 | [Hemmingway-1 (HemmingwayAI), `Hemmingway-1.Q8_0.gguf`](#hemmingway-1-q8_0) | Tier 2, maintained on report | Owner's Hub-search validation queue of 2026-10-29 (R4.27), validation only under CC-BY-NC-4.0: admitted 2026-11-01 at Tier 2 with a CPU cell and a float32 reference measurement. Maintained on report. | none recorded |
| 2026-11-01 | [Hemmingway-1.5 (HemmingwayAI), `HemmingwayAI_Hemmingway-1.5-Q4_K_M.gguf`](#hemmingway-1.5-q4_k_m) | Tier 2, maintained on report | Owner's Hub-search validation queue of 2026-10-29 (R4.27), validation only under CC-BY-NC-4.0: admitted 2026-11-01 at Tier 2 with a CPU cell and a float32 reference measurement. Maintained on report. | none recorded |
| 2026-11-01 | [Hemmingway-1.5 (HemmingwayAI), `HemmingwayAI_Hemmingway-1.5-Q8_0.gguf`](#hemmingway-1.5-q8_0) | Tier 2, maintained on report | Owner's Hub-search validation queue of 2026-10-29 (R4.27), validation only under CC-BY-NC-4.0: admitted 2026-11-01 at Tier 2 with a CPU cell and a float32 reference measurement. Maintained on report. | none recorded |
| 2026-11-01 | [Ministral 3 3B Instruct 2512 (Mistral AI), `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf`](#ministral-3-3b-instruct-2512-q4_k_m) | Tier 2, maintained on report | R4.4 admission of the mistral3 architecture: admitted 2026-11-01 at Tier 2 with a CPU cell and a float32 reference measurement. Maintained on report. | none recorded |
| 2026-11-01 | [Ministral 3 3B Instruct 2512 (Mistral AI), `Ministral-3-3B-Instruct-2512-Q8_0.gguf`](#ministral-3-3b-instruct-2512-q8_0) | Tier 2, maintained on report | R4.4 admission of the mistral3 architecture: admitted 2026-11-01 at Tier 2 with a CPU cell and a float32 reference measurement. Maintained on report. | none recorded |
| 2026-11-02 | [Devstral Small 2 24B Instruct 2512 (Mistral AI), `Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf`](#devstral-small-2-24b-instruct-2512-q4_k_m) | Tier 2, maintained on report | R4.4.4: Devstral certified with the tool-calling axis, admitted 2026-11-02 at Tier 2 with a CPU cell, a float32 reference measurement and the agent-torture suite. Maintained on report. | none recorded |
| 2026-11-02 | [Devstral Small 2 24B Instruct 2512 (Mistral AI), `Devstral-Small-2-24B-Instruct-2512-Q8_0.gguf`](#devstral-small-2-24b-instruct-2512-q8_0) | Tier 2, maintained on report | R4.4.4: Devstral certified with the tool-calling axis, admitted 2026-11-02 at Tier 2 with a CPU cell, a float32 reference measurement and the agent-torture suite. Maintained on report. | none recorded |
| 2026-11-03 | [Nemotron 3.5 Lightning-30B-A3B (NVIDIA), `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf`](#nemotron-3.5-lightning-30b-a3b-q4_0) | Tier 2, maintained on report | R4.29 gate run, admitted 2026-11-03 at Tier 2 with a CPU cell on the Linux CUDA host, a float32 reference measurement on the publisher's BF16 checkpoint, the tokenizer differential, template conformance and the tool gate, all on the fixed build (runner #575). Maintained on report; Tier 1 is the owner's call. | none recorded |
| 2026-11-04 | [Qwen3.8-27B, `Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered.gguf`](#qwen3.8-27b-gsq-rco-iq3_s-recovered) | Tier 2, maintained on report | Owner decision 2026-11-04 (R4.32): the float32 reference read of 2026-11-04 puts the file at 0.41 mean KLD against Qwen's reference, where the card's 0.0450 was a BF16-GGUF-anchored measurement. Maintained on report; it stays published and its records stay as dated evidence. | 1.7.1 |
| 2026-11-04 | [Granite-4.2-30B, `granite-4.2-30b-Q4_K_M.gguf`](#granite-4.2-30b-q4_k_m) | Tier 2, maintained on report | R4.29 gate run, admitted 2026-11-04 at Tier 2: IBM's file pinned by sha256, the tokenizer differential, template conformance, the tool gate, a float32 reference measurement on the publisher's BF16 checkpoint and one backend cell on the Linux CUDA host. Maintained on report; Tier 1 is the owner's call. | none recorded |
| 2026-11-04 | [Granite-4.2-30B, `granite-4.2-30b-Q8_0.gguf`](#granite-4.2-30b-q8_0) | Tier 2, maintained on report | R4.29 gate run, admitted 2026-11-04 at Tier 2: IBM's file pinned by sha256, the tokenizer differential, template conformance, the tool gate, a float32 reference measurement on the publisher's BF16 checkpoint and one backend cell on the Linux CUDA host. Maintained on report; Tier 1 is the owner's call. | none recorded |
| 2026-11-04 | [Qwen3.6-27B, `Qwen3.6-27B-Q4_K_M.gguf`](#qwen3.6-27b-q4_k_m) | Tier 2, maintained on report | R4.29 gate run, admitted 2026-11-04 at Tier 2: ggml-org's conversion pinned by sha256 (no publisher GGUF exists), the tokenizer differential, template conformance, the tool gate, a float32 reference measurement on the publisher's BF16 checkpoint and one backend cell on the Linux CUDA host. Maintained on report; Tier 1 is the owner's call. | none recorded |
| 2026-11-04 | [Qwen3.6-27B, `Qwen3.6-27B-Q8_0.gguf`](#qwen3.6-27b-q8_0) | Tier 2, maintained on report | R4.29 gate run, admitted 2026-11-04 at Tier 2: ggml-org's conversion pinned by sha256 (no publisher GGUF exists), the tokenizer differential, template conformance, the tool gate, a float32 reference measurement on the publisher's BF16 checkpoint and one backend cell on the Linux CUDA host. Maintained on report; Tier 1 is the owner's call. | none recorded |
| 2026-11-04 | [Mellum2.1-12B-A2.5B-Thinking (JetBrains), `Mellum2.1-12B-A2.5B-Thinking-Q5_K_S.gguf`](#mellum2.1-12b-a2.5b-thinking-q5_k_s) | Tier 2, maintained on report | Owner decision 2026-11-04: admitted at Tier 2 as the recommended sub-10 GB file of the Mellum2.1 row after the 2026-11-04 scoring study found it the smallest file to pass the bar against the float32 reference (policy decision 2026-10-27: Tier 1 follows pull or the owner's call; a third party's file is maintained on report). The float32 measurement is the admitting evidence; the Linux CUDA host's cells are recorded as the smoke runs. | none recorded |
| 2026-11-04 | [DeepSeek-V2-Lite-Chat (DeepSeek), `DeepSeek-V2-Lite-Chat.Q8_0.gguf`](#deepseek-v2-lite-chat-q8_0) | Tier 2, maintained on report | R4.4.5 step (d), the certification of the deepseek2 admission, admitted 2026-11-04 at Tier 2 (the coordinator's rows): the file pinned by sha256 and repository revision, the tokenizer differential, template conformance, a float32 reference measurement on the publisher's BF16 checkpoint with a llama.cpp column, gpu-identity on the CPU against CUDA, the compatibility checks and the Linux CUDA host's CPU and CUDA cells. The licence (DeepSeek's model licence) was ruled eligible by the coordinator. Maintained on report; Tier 1 is the owner's call. | none recorded |
| 2026-11-04 | [DeepSeek-V2-Lite-Chat (DeepSeek), `DeepSeek-V2-Lite-Chat.Q6_K.gguf`](#deepseek-v2-lite-chat-q6_k) | Tier 2, maintained on report | R4.4.5 step (d), the certification of the deepseek2 admission, admitted 2026-11-04 at Tier 2 (the coordinator's rows): the file pinned by sha256 and repository revision, the tokenizer differential, template conformance, a float32 reference measurement on the publisher's BF16 checkpoint with a llama.cpp column, gpu-identity on the CPU against CUDA, the compatibility checks and the Linux CUDA host's CPU and CUDA cells. The licence (DeepSeek's model licence) was ruled eligible by the coordinator. Maintained on report; Tier 1 is the owner's call. | none recorded |
| 2026-11-05 | [Ornith-1.5-35B-A3B (ornith-ai), `Ornith-1.5-35B-Q8_0.gguf`](#ornith-1.5-35b-a3b-q8_0) | Tier 2, maintained on report | Admitted 2026-11-05 at Tier 2 with the admitting CPU cell from the lab CPU lane (R4.27.3). Maintained on report. | none recorded |
| 2026-11-05 | [NVIDIA Nemotron 3 Nano 30B-A3B (NVIDIA), `NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf`](#nemotron-3-nano-30b-a3b-q4_k_m) | Tier 2, maintained on report | Admitted 2026-11-05 at Tier 2 with the admitting CPU cell from the lab CPU lane (R4.27.4.1). Maintained on report. | none recorded |
| 2026-11-06 | [Qwen3.8-35B-A3B-Distill (empero-ai's finetune of Qwen3.6-35B-A3B), `Qwen3.8-35B-A3B-Q6_K.gguf`](#empero-qwen3.8-35b-a3b-distill-q6_k) | Tier 2, maintained on report | Admitted 2026-11-06 at Tier 2 with the admitting CPU and CUDA cells from the lab lanes (R4.27.1), as empero-ai's finetune of Qwen3.6-35B-A3B; the Upcoming qwen3.8-35b-a3b row it replaces named a Qwen model that Qwen has not released. Maintained on report. | none recorded |
| 2026-11-06 | [Sage-A1.5 (InternScience's, built on Qwen3.6-35B-A3B and Agents-A1), `Sage-A1.5-Q6_K.gguf`](#sage-a1.5-q6_k) | Tier 2, maintained on report | Admitted 2026-11-06 at Tier 2 with the admitting CPU and CUDA cells from the lab lanes (R4.27.7), as InternScience's Sage-A1.5, built on Qwen3.6-35B-A3B and Agents-A1. Maintained on report. | none recorded |
| 2026-11-06 | [MiniCPM-V-4.7-35B-A3B (openbmb), `MiniCPM-V-4_7-35B-A3B-Q8_0.gguf`](#minicpm-v-4.7-35b-a3b-q8_0) | Tier 2, maintained on report | Admitted 2026-11-06 at Tier 2 with the admitting CPU and CUDA cells from the lab lanes (R4.27.2), on openbmb's root Q8_0 after its tokenizer (R4.27.5) and template (R4.27.6) were read as the publisher's. Maintained on report. | none recorded |
| 2026-11-06 | [Mellum2.1-12B-A2.5B-Thinking (JetBrains), `Mellum2.1-12B-A2.5B-Thinking-selective-q8_0-expq5_k.gguf`](#mellum2.1-12b-a2.5b-thinking-selective-q8_0-expq5_k) | Tier 2, maintained on report | R4.33.4: admitted at Tier 2 on R4.33's float32 measurement of these bytes, the file the project published on 2026-11-05; the Linux CUDA host's cells are recorded as the smoke runs. | none recorded |
| 2026-11-06 | [occamy-1.0 (Accio-Lab's finetune of Qwen3.6-35B-A3B)](#occamy-1.0) | Upcoming, planned admission | Measured 2026-11-06 (R4.27.7): no publisher file passes the fidelity bar against the publisher's own parent in float32; listed Upcoming with the reason, by the coordinator's ruling. | none recorded |
| 2026-11-10 | [NVIDIA Nemotron 3.5 Super VL-120B-A12B (NVIDIA), `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf`](#nemotron-3.5-super-vl-120b-a12b-q4_0) | Tier 2, maintained on report | Admitted 2026-11-10 at Tier 2 with the admitting CPU cell from the lab CPU lane (R4.27.4.4), on agreement with llama.cpp on the same bytes: the parent cannot be held in float32. Maintained on report. | none recorded |
| 2026-11-11 | [NVIDIA Nemotron 3.5 Bolt-74B-A9B (NVIDIA), `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`](#nemotron-3.5-bolt-74b-a9b-24gb) | Tier 2, maintained on report | Joins the roster 2026-11-11 with the admitting CPU cell from the lab CPU lane (R4.27.4.4 S2), on agreement with llama.cpp on the same bytes: the parent cannot be held in float32. Maintained on report. | none recorded |
| 2026-11-12 | [Apertus-8B-Instruct-2509 (Swiss AI), `swiss-ai_Apertus-8B-Instruct-2509-Q8_0.gguf`](#apertus-8b-instruct-2509-q8_0) | Tier 2, maintained on report | Joins the roster 2026-11-12 with the admitting CPU and CUDA cells from the lab lanes (R4.38) and a float32 reference measurement against the publisher's checkpoint; a user asked for Apertus. Maintained on report. | none recorded |
| 2026-11-12 | [Apertus-8B-Instruct-2509 (Swiss AI), `swiss-ai_Apertus-8B-Instruct-2509-Q4_K_M.gguf`](#apertus-8b-instruct-2509-q4_k_m) | Tier 2, maintained on report | Joins the roster 2026-11-12 with the admitting CPU and CUDA cells from the lab lanes (R4.38) and a float32 reference measurement against the publisher's checkpoint; a user asked for Apertus. Maintained on report. | none recorded |
| 2026-11-13 | [Mistral-7B-Instruct-v0.3 (Mistral AI), `Mistral-7B-Instruct-v0.3-Q8_0.gguf`](#mistral-7b-instruct-v0.3-q8_0) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.8) and a float32 reference measurement against the publisher's checkpoint, so the Mistral family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [Mistral-7B-Instruct-v0.3 (Mistral AI), `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf`](#mistral-7b-instruct-v0.3-q4_k_m) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.8) and a float32 reference measurement against the publisher's checkpoint, so the Mistral family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [SmolLM2-135M-Instruct (Hugging Face), `SmolLM2-135M-Instruct-Q8_0.gguf`](#smollm2-135m-instruct-q8_0) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.1) and a float32 reference measurement against the publisher's checkpoint, so the SmolLM family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [SmolLM2-1.7B-Instruct (Hugging Face), `SmolLM2-1.7B-Instruct-Q8_0.gguf`](#smollm2-1.7b-instruct-q8_0) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.1) and a float32 reference measurement against the publisher's checkpoint, so the SmolLM family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [SmolLM2-1.7B-Instruct (Hugging Face), `SmolLM2-1.7B-Instruct-Q4_K_M.gguf`](#smollm2-1.7b-instruct-q4_k_m) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.1) and a float32 reference measurement against the publisher's checkpoint, so the SmolLM family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [StableLM 2 1.6B Chat (Stability AI), `stablelm-2-1_6b-chat.Q8_0.gguf`](#stablelm-2-1.6b-chat-q8_0) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU cell from the lab lanes (R4.39.3) and a float32 reference measurement against the publisher's checkpoint, so the StableLM family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [Qwen2.5-1.5B-Instruct (Qwen), `Qwen2.5-1.5B-Instruct-Q8_0.gguf`](#qwen2.5-1.5b-instruct-q8_0-bartowski) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.2) and a float32 reference measurement against the publisher's checkpoint, so the Qwen2 family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [Qwen2.5-1.5B-Instruct (Qwen), `qwen2.5-1.5b-instruct-q8_0.gguf`](#qwen2.5-1.5b-instruct-q8_0) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.2) and a float32 reference measurement against the publisher's checkpoint, so the Qwen2 family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [Phi-3.5-mini-instruct (Microsoft), `Phi-3.5-mini-instruct-Q8_0.gguf`](#phi-3.5-mini-instruct-q8_0) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.5) and a float32 reference measurement against the publisher's checkpoint, so the Phi-3 family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [Phi-3.5-mini-instruct (Microsoft), `Phi-3.5-mini-instruct-Q4_K_M.gguf`](#phi-3.5-mini-instruct-q4_k_m) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.5) and a float32 reference measurement against the publisher's checkpoint, so the Phi-3 family has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [Apertus v1.5 8B (Swiss AI), a third party's text-only extraction, `apertus-v1.5-8b-text-q8_0.gguf`](#apertus-v1.5-8b-text-q8_0) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.38.1) and a float32 reference measurement against the publisher's checkpoint; Apertus v1.5 after 2509, at the owner's request. Maintained on report. | none recorded |
| 2026-11-13 | [Granite 4.0 H Micro (IBM), `granite-4.0-h-micro-Q8_0.gguf`](#granite-4.0-h-micro-q8_0) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.7) and a float32 reference measurement against the publisher's checkpoint, so the Granite 4 h-series has a file with cells. Maintained on report. | none recorded |
| 2026-11-13 | [Granite 4.0 H Micro (IBM), `granite-4.0-h-micro-Q4_K_M.gguf`](#granite-4.0-h-micro-q4_k_m-unsloth) | Tier 2, maintained on report | Joins the roster 2026-11-13 with the admitting CPU and CUDA cells from the lab lanes (R4.39.7) and a float32 reference measurement against the publisher's checkpoint, so the Granite 4 h-series has a file with cells. Maintained on report. | none recorded |
| 2026-11-19 | [gpt-oss-20b, `gpt-oss-20b-MXFP4.gguf`](#gpt-oss-20b-mxfp4) | Tier 2, maintained on report | Measured and not admitted: the chat-frame KLD interval is wholly above 0.05; the raw-text interval straddles it. Listed as a disclosed shortfall, with no gate cells. | none recorded |
| 2026-11-23 | [Inkling 2 Mini (Thinking Machines Lab), `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`](#inkling-2-mini-ud-q8_k_xl) | Tier 2, maintained on report | Admitted with R4.48.6 on the owner's decision of 2026-11-22 to validate the community's exact file instead of building a converter: the fidelity anchor, the loader's gates and the smoke on linux-x86_64-cuda (CPU cell). | none recorded |
| 2026-11-23 | [Inkling 2 Mini (Thinking Machines Lab), `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file`](#inkling-2-mini-ud-q4_k_xl) | Tier 2, maintained on report | Admitted with R4.48.6 on the owner's decision of 2026-11-22 to validate the community's exact file instead of building a converter: the fidelity anchor, the loader's gates and the smoke on linux-x86_64-cuda (CPU cell). | none recorded |
| 2026-11-24 | [OLMo 3 7B Think, `Olmo-3-7B-Think-Q8_0.gguf`](#olmo-3-7b-think-q8_0) | Tier 2, maintained on report | R4.50.6: publisher float32 admission bar passed on this exact file, with llama.cpp as the second read; backend smoke cells remain unrecorded until their scheduled runs. | none recorded |
| 2026-11-25 | [OLMo 2 0425 1B Instruct, `OLMo-2-0425-1B-Instruct-F16.gguf`](#olmo-2-0425-1b-instruct-f16) | Tier 2, maintained on report | R4.50.6.1: this exact Instruct F16 file passes its own publisher float32 bar; R4.50.10 provides native template conformance. Replaces the base-file validation row; the base evidence is disclosed separately. Backend smoke recordings are still pending. | none recorded |
| 2026-12-01 | [Inkling 2 Mini (Thinking Machines Lab), `Inkling-2-Mini-selective-q6_k-expnvfp4-mix.gguf`](#inkling-2-mini-selective-q6_k-expnvfp4-mix) | Tier 2, maintained on report | Admitted at Tier 2 with Runner 1.23.0 on the float32 anchor (both CPU default and opt-in CUDA routes), protocol gates (difftok, check-vocab-types, template-conformance, tool-protocol CPU and CUDA), and linux-x86_64-cuda CPU + CUDA tier-smoke cells; Tier 1 follows pull (policy decision 2026-10-27). | none recorded |
| 2026-12-08 | [Qwen3.8-Flash-Next, `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf`](#qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head) | Tier 2, maintained on report | Owner decision 2026-12-08 (R23): releases 1.22.0 to 1.24.0 refuse the published 4-part set, because part 2's general.name and block count are the trunk-only set's. The row is Tier 2 until a republished part 2 passes a real load with a release binary, and then returns to Tier 1. It stays published and its records stay as dated evidence. | 1.5.1 |
| 2026-12-08 | [Qwen3.8-Flash-Next, `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf`](#qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head) | Tier 1, actively validated | Owner decision 2026-12-08: back to Tier 1. Part 2 was republished on 2026-12-08 with metadata that agrees with part 1 and its tensor bytes unchanged (from byte 10,985,696 to the end, identical to the earlier part 2). With the published files at this revision, Runner 1.24.0 on the CPU loads the set as one 4-part set and answers the pinned 48-token request with output sha256 d10ba25da7047454, byte-identical to the 2-part trunk with the standalone head on the same build; with --mtp it drafts from the head inside the set and the text is the same. | 1.24.0 |
| 2026-12-08 | [Inkling 2 Mini (Thinking Machines Lab), `Inkling-2-Mini-selective-q6_k-expiq3_xxs-mix.gguf`](#inkling-2-mini-selective-q6_k-expiq3_xxs-mix) | Tier 2, maintained on report | Admitted at Tier 2 with Runner 1.24.0 on the float32 anchor (CPU float32 K/V and opt-in CUDA q8-ring routes), protocol gates (difftok, check-vocab-types, template-conformance, tool-protocol CPU and CUDA), and linux-x86_64-cuda CPU + CUDA tier-smoke cells on the released 1.24.0 Linux binary; Tier 1 follows pull (policy decision 2026-10-27). | none recorded |
| 2026-12-09 | [Xyntetik-Kvist-14B, `Xyntetik-Kvist-14B-BF16.gguf`](#xyntetik-kvist-14b-bf16) | Tier 2, maintained on report | Owner decision 2026-12-08: moves to Tier 2 in the roster for the next release; it stays published. | 1.5.1 |
| 2026-12-09 | [Xyntetik-Kvist-14B, `Xyntetik-Kvist-14B-Q8_0.gguf`](#xyntetik-kvist-14b-q8_0) | Tier 2, maintained on report | Owner decision 2026-12-08: moves to Tier 2 in the roster for the next release; it stays published. | 1.5.1 |
| 2026-12-09 | [Xyntetik-Kvist-14B, `Xyntetik-Kvist-14B-Q5_0-mix.gguf`](#xyntetik-kvist-14b-q5_0-mix) | Tier 2, maintained on report | Owner decision 2026-12-08: moves to Tier 2 in the roster for the next release; it stays published. | 1.22.0 |
| 2026-12-09 | [Xyntetik-Kvist-14B, `Xyntetik-Kvist-14B-IQ4_NL-mix.gguf`](#xyntetik-kvist-14b-iq4_nl-mix) | Tier 2, maintained on report | Owner decision 2026-12-08: moves to Tier 2 in the roster for the next release; it stays published. | 1.22.0 |
| 2026-12-09 | [Qwen3-4B Runner ToolUse, `Qwen3-4B-ToolUse-LoRA.gguf`](#qwen3-4b-runner-tooluse-lora) | Tier 1, actively validated | Owner decision 2026-12-08: in the Tier 1 roster for the next release. The pass that admits it: the linux-x86_64-cuda CPU tier-smoke cell recorded at 1.24.0 on 2026-12-09, run with its base file. | none recorded |
| 2026-12-09 | [Qwen3-4B, `Qwen_Qwen3-4B-Q4_K_M.gguf`](#qwen3-4b-q4_k_m-bartowski) | Tier 1, actively validated | Owner decision 2026-12-08: in the Tier 1 roster for the next release. The pass that admits it: the macos-arm64-metal Metal tier-smoke cell recorded at 1.22.0 on 2026-11-26. | none recorded |
| 2026-12-09 | [SmolLM2-135M-Instruct (Hugging Face), `SmolLM2-135M-Instruct-Q8_0.gguf`](#smollm2-135m-instruct-q8_0) | Tier 1, actively validated | Owner decision 2026-12-08: in the Tier 1 roster for the next release. The pass that admits it: the linux-x86_64-cuda CPU and CUDA tier-smoke cells recorded at 1.24.0 on 2026-12-09. | none recorded |
| 2026-12-09 | [Inkling 2 Mini (Thinking Machines Lab), `Inkling-2-Mini-selective-q6_k-expnvfp4-mix.gguf`](#inkling-2-mini-selective-q6_k-expnvfp4-mix) | Tier 1, actively validated | Owner decision 2026-12-08: in the Tier 1 roster for the next release. The pass that admits it: the linux-x86_64-cuda CPU and CUDA tier-smoke cells recorded at 1.24.0 on 2026-12-09. | none recorded |
| 2026-12-09 | [Inkling 2 Mini (Thinking Machines Lab), `Inkling-2-Mini-selective-q6_k-expiq3_xxs-mix.gguf`](#inkling-2-mini-selective-q6_k-expiq3_xxs-mix) | Tier 1, actively validated | Owner decision 2026-12-08: in the Tier 1 roster for the next release. The pass that admits it: the linux-x86_64-cuda CPU and CUDA tier-smoke cells recorded at 1.24.0 on 2026-12-09. | none recorded |
| 2026-12-09 | [OLMo 3 7B Think, `Olmo-3-7B-Think-Q8_0.gguf`](#olmo-3-7b-think-q8_0) | Tier 1, actively validated | Owner decision 2026-12-08: in the Tier 1 roster for the next release. The pass that admits it: the linux-x86_64-cuda CPU and CUDA tier-smoke cells recorded at 1.24.0 on 2026-12-09. | none recorded |
| 2026-12-10 | [Nemotron 3.5 Bolt E4B, `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf`](#nemotron-3.5-bolt-e4b-q4_k_m) | Tier 1, actively validated | Re-pinned: on 2026-12-04 the publisher replaced the file and the repository's history, and the BF16 repository's. Revision 1db54d5b (sha256 c8af2b8aea10a690, 6,180,446,208 bytes) is no longer served; the row pins revision f42033d1 (sha256 813360d24b7a366b, 6,180,446,624 bytes), whose 720 tensors are byte-identical to the earlier file's and whose chat template carries the publisher's fix for tool-call turns. Runner renders this model with its built-in Gemma 4 template, so what it sends the model is unchanged. The earlier file's cells (windows-x86_64-cuda cpu (1.22.0, 2026-11-26), windows-x86_64-cuda cuda (1.22.0, 2026-11-26), macos-arm64-metal metal (1.22.0, 2026-11-26); output sha256 0ae60d3e43338350) are its history; every cell is recorded again for this file. | 1.24.0 |
| 2026-12-12 | [Qwen4-35B-A3B, `Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf`](#qwen4-35b-a3b-ud-iq2_s) | Tier 2, maintained on report | Added as Tier 2 with Runner 1.25.0 CPU and CUDA validation pins and measured float32 KLD disclosure (outside the 0.05 house bar). | 1.25.0 |
| 2026-12-12 | [Qwen4-35B-A3B, `Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf`](#qwen4-35b-a3b-gsq-rco-q2_k_xl) | Tier 2, maintained on report | Added as Tier 2 with Runner 1.25.0 CPU and CUDA validation pins and measured float32 KLD disclosure (outside the 0.05 house bar). | 1.25.0 |
| 2026-12-12 | [Qwen4-35B-A3B, `Qwen4-35B-A3B-Q2_K.gguf`](#qwen4-35b-a3b-q2_k-bartowski) | Tier 2, maintained on report | Added as Tier 2 with Runner 1.25.0 CPU and CUDA validation pins and measured float32 KLD disclosure (outside the 0.05 house bar). | 1.25.0 |
| 2026-12-12 | [Qwen4-35B-A3B, `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`](#qwen4-35b-a3b-ud-q8_k_xl) | Tier 2, maintained on report | Added as Tier 2 with Runner 1.25.0 CPU and CUDA validation pins: passes the float32 fidelity bar on all three suites (0.0212 raw / 0.0128 chat / 0.0080 depth). | 1.25.0 |
| 2026-12-14 | [Qwen4-35B-A3B, `Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-v7U-00001-of-00002.gguf`](#qwen4-35b-a3b-iq2_s-iq3-mix-recovered) | Tier 2, maintained on report | Added the two-part v7U research build with separate capacity and fidelity results. | 1.25.1 |
| 2026-12-14 | [Qwen4-35B-A3B, `Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf`](#qwen4-35b-a3b-iq3-640k-recovered) | Tier 2, maintained on report | Added the two-part v9A research build with separate capacity and fidelity results. | 1.25.1 |
| 2026-12-18 | [NemoChonk Nano 95B A7B Preview (Mistral AI), `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf`](#nemochonk-nano-95b-a7b-preview-q8_0-mxfp4) | Tier 2, maintained on report | Added with Runner 1.26.0, the first release that loads the file. | none recorded |
| 2026-12-20 | [Muse-Glimmer-1.5-30B, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`](#muse-glimmer-1.5-30b-int4-q4_k) | Tier 2, maintained on report | Requested text checkpoint. Maintained on report. | none recorded |
| 2026-12-20 | [Muse-Glimmer-1.5-30B, `Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf`](#muse-glimmer-1.5-30b-ud-q5_k_xl) | Tier 2, maintained on report | Requested text checkpoint. Maintained on report. | none recorded |
| 2026-12-20 | [Muse-Glimmer-1.5-30B, `Muse-Glimmer-1.5-30B-Q8_0.gguf`](#muse-glimmer-1.5-30b-q8_0) | Tier 2, maintained on report | Requested text checkpoint. Maintained on report. | none recorded |
| 2026-12-21 | [Nemotron 3.5 Bolt E4B, `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf`](#nemotron-3.5-bolt-e4b-q4_k_m) | Tier 2, maintained on report | Outside the four families selected for active validation. Compatibility and prior results are retained. | 1.26.0 |
| 2026-12-21 | [Qwen3.8-27B, `Qwen3.8-27B-MTP-Q8_0.gguf`](#qwen3.8-27b-mtp-q8_0) | Tier 2, maintained on report | Outside the four families selected for active validation. Compatibility and prior results are retained. | 1.26.0 |
| 2026-12-21 | [Qwen3-4B Runner ToolUse, `Qwen3-4B-ToolUse-LoRA.gguf`](#qwen3-4b-runner-tooluse-lora) | Tier 2, maintained on report | Outside the four families selected for active validation. Compatibility and prior results are retained. | 1.26.0 |
| 2026-12-21 | [Qwen3.8-Flash-Next, `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf`](#qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head) | Tier 2, maintained on report | Outside the four families selected for active validation. Compatibility and prior results are retained. | 1.26.0 |
| 2026-12-21 | [Qwen3.8-Flash-Next, `Qwen3.8-Flash-Next-MTP-Q8_0.gguf`](#qwen3.8-flash-next-mtp-q8_0) | Tier 2, maintained on report | Outside the four families selected for active validation. Compatibility and prior results are retained. | 1.26.0 |
| 2026-12-21 | [Qwen3-4B, `Qwen_Qwen3-4B-Q4_K_M.gguf`](#qwen3-4b-q4_k_m-bartowski) | Tier 2, maintained on report | Outside the four families selected for active validation. Compatibility and prior results are retained. | 1.26.0 |
| 2026-12-21 | [SmolLM2-135M-Instruct (Hugging Face), `SmolLM2-135M-Instruct-Q8_0.gguf`](#smollm2-135m-instruct-q8_0) | Tier 2, maintained on report | Outside the four families selected for active validation. Compatibility and prior results are retained. | 1.26.0 |
| 2026-12-21 | [Mellum2.1-12B-A2.5B-Thinking (JetBrains), `Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf`](#mellum2.1-12b-a2.5b-thinking-q4_k_m) | Tier 2, maintained on report | Outside the four families selected for active validation. Compatibility and prior results are retained. | 1.26.0 |
| 2026-12-21 | [NemoChonk Nano 95B A7B Preview (Mistral AI), `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf`](#nemochonk-nano-95b-a7b-preview-q8_0-mxfp4) | Tier 1, actively validated | Selected for active CPU, CUDA and Metal validation. | 1.26.0 |
| 2026-12-21 | [OLMo 3 7B Think, `Olmo-3-7B-Think-Q8_0.gguf`](#olmo-3-7b-think-q8_0) | Tier 2, maintained on report | Outside the four families selected for active validation. Compatibility and prior results are retained. | 1.26.0 |
| 2026-12-21 | [Qwen4-35B-A3B, `Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf`](#qwen4-35b-a3b-iq3-640k-recovered) | Tier 1, actively validated | Selected for active CPU, CUDA and Metal validation. | 1.26.0 |
| 2026-12-21 | [Qwen4-35B-A3B, `Qwen4-35B-A3B-Q2_K.gguf`](#qwen4-35b-a3b-q2_k-bartowski) | Tier 1, actively validated | Selected for active CPU, CUDA and Metal validation. | 1.26.0 |
| 2026-12-21 | [Muse-Glimmer-1.5-30B, `Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf`](#muse-glimmer-1.5-30b-ud-q5_k_xl) | Tier 1, actively validated | Selected for active CPU, CUDA and Metal validation. | 1.26.0 |

<!-- model-tiers:rows:end -->
