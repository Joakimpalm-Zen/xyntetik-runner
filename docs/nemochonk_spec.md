# NemoChonk-Nano-95B-A7B-Preview (`nemochonk`) Architecture & Tensor Specification

Ground-truth specification for native `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano Preview) foundry ingestion (`runner derive`, `--info fit`) and C/CUDA (`sm_120`) + CPU (`AVX2`/`AVX-512`) inference in `xyntetik-runner`.

Primary anchors verified directly against checkpoint headers and reference source:
1. `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`params.json`, `tekken.json`, `consolidated.safetensors.index.json`, and JSON headers of `consolidated-00001-of-00004.safetensors` through `consolidated-00004-of-00004.safetensors`, revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`).
2. Mistral's reference engine `mistral/Mistral5-NemoChonk-Preview` (`vllm/models/mistral/mistral_large5/nvidia/{model,gdp,moe,mlp,wide_residual,sparse_mqa,sparse_mqa_fp8_cache,sparse_mqa_triton,indexer,mtp}.py`, `vllm/models/mistral/common/layer_pattern.py`, `rust/src/parser/src/{reasoning,tool}/mistral.rs`).
3. `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`README.md`, `nemochonk-bf16.patch`, and `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf` header).
4. `ggml-org/llama.cpp` PR `#35028` (`14e7c7ad`) and PR `#35025` (`ea376968`, `conversion/nemochonk.py`, `conversion/base.py`, `src/models/nemochonk.cpp`, `models/templates/mistralai-NemoChonk-Nano-95B-A7B-Preview.jinja`).

---

## 1. Global Hyperparameters & 72-Sublayer Schedule Bitmap

### 1.1 Core Model Constants (`params.json`)

| Parameter | `params.json` Key | Value | GGUF KV Key |
| :--- | :--- | :--- | :--- |
| Architecture identifier | - | `nemochonk` | `general.architecture` |
| Sublayer count (raw Megatron) | `n_layers` | `72` | - |
| Fused decoder block count (trunk) | derived from `hybrid_layer_pattern` | `40` (`+1` MTP = `41`) | `nemochonk.block_count` (`40`), `nemochonk.nextn_predict_layers` (`1`) |
| Hidden size ($d_{\text{model}}$) | `dim` | `3072` | `nemochonk.embedding_length` |
| Dense FFN intermediate size | `hidden_dim` | `12288` (`4` blocks, `0` elsewhere) | `nemochonk.feed_forward_length[40]` |
| Vocabulary size | `vocab_size` | `262144` | `nemochonk.vocab_size` |
| Tied embeddings | `tied_embeddings` | `false` | - |
| Max context length | `max_position_embeddings` | `1048576` (`1M`) | `nemochonk.context_length` |
| Trunk RMSNorm $\epsilon$ | `norm_eps` | `1e-5` | `nemochonk.attention.layer_norm_rms_epsilon` |
| Indexer LayerNorm $\epsilon$ | `dsa.norm_eps` | `1e-6` | `nemochonk.attention.layer_norm_epsilon` |
| Positional encoding | `nope`, `dsa.rope_head_dim` | `"nope"`, `0` (strictly NoPE; `rope_theta = 10000.0` unused) | `nemochonk.rope.freq_base` |
| Wide-residual stream count | `residual.wide_residual.num_residuals` | `3` | `nemochonk.hyper_connection.count` |
| Wide-residual max forget | `residual.wide_residual.retention.max_forget` | `0.1` | baked into diagonal `hc_*_mix` in GGUF |
| FFN & MoE activation | `ffn_type`, `squared_relu_tanh_clamp_scale` | `"squared_relu"`, `16.0` | implicit in `nemochonk` (`relu_clamp = 16.0`) |
| Unembedding logits precision | `unemb_logits_in_fp32` | `true` | - |
| Routed expert count ($E$) | `moe.num_experts` | `512` | `nemochonk.expert_count` |
| Active routed experts ($K$) | `moe.num_experts_per_tok` | `10` | `nemochonk.expert_used_count` |
| Shared expert count | `moe.num_shared_experts` | `1` | `nemochonk.expert_shared_count` |
| Expert intermediate size | `moe.expert_hidden_dim` | `4096` | `nemochonk.expert_feed_forward_length[40]` |
| Routed MoE latent size ($d_{\text{lat}}$) | `moe.expert_latent_dim` | `768` | `nemochonk.moe_latent_size` |
| Routed weight scaling ($s_{\text{route}}$) | `moe.routed_scale` | `3.16` | `nemochonk.expert_weights_scale` |
| Router scoring & bias space | `moe.renorm_strategy`, `moe.router_bias_space` | `"NORMALIZED_SIGMOID"`, `"score"` | `nemochonk.expert_gating_func = 2`, `nemochonk.expert_weights_norm = true`, `nemochonk.router_bias_space = "score"` |
| Shortcut MoE pre-mixer read | `moe.shortcut_moe_pos1` | `true` | presence of `blk.{b}.hc_moe_read.weight` + `ffn_pre_exp_norm.weight` |
| GDP heads & dims | `gdp.{n_qk_heads,n_v_heads,qk_head_dim,v_head_dim}` | `24, 24, 128, 64` (`d_inner = 1536`) | `nemochonk.ssm.{group_count=24,time_step_rank=24,state_size=128,inner_size=1536}` |
| GDP conv kernel & Householder depth | `gdp.{conv_kernel_size,num_householder}` | `4`, `3` | `nemochonk.ssm.conv_kernel = 4` (depth `3` fixed for `nemochonk`) |
| Sparse-MQA heads & dim | `n_heads`, `n_kv_heads`, `head_dim` | `16`, `1`, `256` | `nemochonk.attention.{head_count=16,head_count_kv[40],key_length=256,value_length=256}` |
| DSA lightning indexer | `dsa.{n_heads,head_dim,topk,fp8_indexer,fp8_kv_cache}` | `4`, `128`, `2048`, `true`, `true` | `nemochonk.attention.indexer.{head_count=4,key_length=128,top_k=2048}` |
| MTP speculative drafter | `mtp.{n_layers,depth,norm_strategy,is_moe,shortcut_moe}` | `1`, `3`, `"megatron"`, `true`, `true` | `nemochonk.nextn_predict_layers = 1` (block index `40`) |

### 1.2 Exact 72-Sublayer Pattern & Bitmaps

The 72-character `hybrid_layer_pattern` is:

```text
Index 00..35: M - M - M * E M E M E M * E M E M E M E M * E M E M E M E M * E M E M E
Index 36..71: M E M * E M E M E M E M * E M E M E M E M * E M E M E M * E M E M - M -
Full string : M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

Sublayer counts and exact 0-based sublayer index sets ($72 = 32 + 8 + 4 + 28$):
- **`M` (`GDP`, 32 sublayers)**: `{0, 2, 4, 7, 9, 11, 14, 16, 18, 20, 23, 25, 27, 29, 32, 34, 36, 38, 41, 43, 45, 47, 50, 52, 54, 56, 59, 61, 63, 66, 68, 70}`
  - Low 64-bit mask (`s = 0..63`): `0xaa95_4aa9_54aa_9495ULL`
  - High 8-bit mask (`s = 64..71`): `0x54U`
- **`*` (`SparseMQA`, 8 sublayers)**: `{5, 12, 21, 30, 39, 48, 57, 64}` (matches the 8 `"full"` entries in `dsa.sharing`)
  - Low 64-bit mask (`s = 0..63`): `0x0201_0080_4020_1020ULL`
  - High 8-bit mask (`s = 64..71`): `0x01U`
- **`-` (`DenseFFN`, 4 sublayers)**: `{1, 3, 69, 71}`
  - Low 64-bit mask (`s = 0..63`): `0x0000_0000_0000_000aULL`
  - High 8-bit mask (`s = 64..71`): `0xa0U`
- **`E` (`ShortcutMoE`, 28 sublayers)**: `{6, 8, 10, 13, 15, 17, 19, 22, 24, 26, 28, 31, 33, 35, 37, 40, 42, 44, 46, 49, 51, 53, 55, 58, 60, 62, 65, 67}`
  - Low 64-bit mask (`s = 0..63`): `0x556a_b556_ab55_6b40ULL`
  - High 8-bit mask (`s = 64..71`): `0x0aU`

Bitwise partition check:
- `(0xaa954aa954aa9495 | 0x0201008040201020 | 0x000000000000000a | 0x556ab556ab556b40) == 0xffff_ffff_ffff_ffffULL` (pairwise disjoint).
- `(0x54 | 0x01 | 0xa0 | 0x0a) == 0xffU` (pairwise disjoint).

### 1.3 Grouping of 72 Sublayers into 40 Trunk Blocks (+ Block 40 MTP)

Parsing `re.findall(r"[M*][-E]?", hybrid_layer_pattern)` pairs each sequence mixer (`M` or `*`) with an immediately following channel mixer (`-` or `E`), if present. Eight `M` sublayers (`s in {4, 11, 20, 29, 38, 47, 56, 63}`, immediately preceding each `*` sublayer) have no FFN (`M` alone). This yields **40 trunk decoder blocks** (`b = 0..39`) plus **block 40** (`*E`, single-stream MTP drafter):

| Block `b` | Pattern | Mixer Sublayer `s_mix` | FFN Sublayer `s_ffn` | Raw Safetensors `layers.{s}` Storage Rule | `head_count_kv[b]` | `feed_forward_length[b]` | `expert_feed_forward_length[b]` |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `0` | `M-` | `0` (`GDP`) | `1` (`DenseFFN`) | Mixer in `layers.0.*`, FFN in `layers.1.*` | `0` | `12288` | `0` |
| `1` | `M-` | `2` (`GDP`) | `3` (`DenseFFN`) | Mixer in `layers.2.*`, FFN in `layers.3.*` | `0` | `12288` | `0` |
| `2` | `M` | `4` (`GDP`) | none | Mixer in `layers.4.*` | `0` | `0` | `0` |
| `3` | `*E` | `5` (`SparseMQA`) | `6` (`ShortcutMoE`) | Both Mixer and MoE in `layers.5.*` (`layers.6` empty) | `1` | `0` | `4096` |
| `4` | `ME` | `7` (`GDP`) | `8` (`ShortcutMoE`) | Both Mixer and MoE in `layers.7.*` (`layers.8` empty) | `0` | `0` | `4096` |
| `5` | `ME` | `9` (`GDP`) | `10` (`ShortcutMoE`) | Both Mixer and MoE in `layers.9.*` (`layers.10` empty) | `0` | `0` | `4096` |
| `6` | `M` | `11` (`GDP`) | none | Mixer in `layers.11.*` | `0` | `0` | `0` |
| `7` | `*E` | `12` (`SparseMQA`) | `13` (`ShortcutMoE`) | Both Mixer and MoE in `layers.12.*` (`layers.13` empty) | `1` | `0` | `4096` |
| `8` | `ME` | `14` (`GDP`) | `15` (`ShortcutMoE`) | Both Mixer and MoE in `layers.14.*` (`layers.15` empty) | `0` | `0` | `4096` |
| `9` | `ME` | `16` (`GDP`) | `17` (`ShortcutMoE`) | Both Mixer and MoE in `layers.16.*` (`layers.17` empty) | `0` | `0` | `4096` |
| `10` | `ME` | `18` (`GDP`) | `19` (`ShortcutMoE`) | Both Mixer and MoE in `layers.18.*` (`layers.19` empty) | `0` | `0` | `4096` |
| `11` | `M` | `20` (`GDP`) | none | Mixer in `layers.20.*` | `0` | `0` | `0` |
| `12` | `*E` | `21` (`SparseMQA`) | `22` (`ShortcutMoE`) | Both Mixer and MoE in `layers.21.*` (`layers.22` empty) | `1` | `0` | `4096` |
| `13` | `ME` | `23` (`GDP`) | `24` (`ShortcutMoE`) | Both Mixer and MoE in `layers.23.*` (`layers.24` empty) | `0` | `0` | `4096` |
| `14` | `ME` | `25` (`GDP`) | `26` (`ShortcutMoE`) | Both Mixer and MoE in `layers.25.*` (`layers.26` empty) | `0` | `0` | `4096` |
| `15` | `ME` | `27` (`GDP`) | `28` (`ShortcutMoE`) | Both Mixer and MoE in `layers.27.*` (`layers.28` empty) | `0` | `0` | `4096` |
| `16` | `M` | `29` (`GDP`) | none | Mixer in `layers.29.*` | `0` | `0` | `0` |
| `17` | `*E` | `30` (`SparseMQA`) | `31` (`ShortcutMoE`) | Both Mixer and MoE in `layers.30.*` (`layers.31` empty) | `1` | `0` | `4096` |
| `18` | `ME` | `32` (`GDP`) | `33` (`ShortcutMoE`) | Both Mixer and MoE in `layers.32.*` (`layers.33` empty) | `0` | `0` | `4096` |
| `19` | `ME` | `34` (`GDP`) | `35` (`ShortcutMoE`) | Both Mixer and MoE in `layers.34.*` (`layers.35` empty) | `0` | `0` | `4096` |
| `20` | `ME` | `36` (`GDP`) | `37` (`ShortcutMoE`) | Both Mixer and MoE in `layers.36.*` (`layers.37` empty) | `0` | `0` | `4096` |
| `21` | `M` | `38` (`GDP`) | none | Mixer in `layers.38.*` | `0` | `0` | `0` |
| `22` | `*E` | `39` (`SparseMQA`) | `40` (`ShortcutMoE`) | Both Mixer and MoE in `layers.39.*` (`layers.40` empty) | `1` | `0` | `4096` |
| `23` | `ME` | `41` (`GDP`) | `42` (`ShortcutMoE`) | Both Mixer and MoE in `layers.41.*` (`layers.42` empty) | `0` | `0` | `4096` |
| `24` | `ME` | `43` (`GDP`) | `44` (`ShortcutMoE`) | Both Mixer and MoE in `layers.43.*` (`layers.44` empty) | `0` | `0` | `4096` |
| `25` | `ME` | `45` (`GDP`) | `46` (`ShortcutMoE`) | Both Mixer and MoE in `layers.45.*` (`layers.46` empty) | `0` | `0` | `4096` |
| `26` | `M` | `47` (`GDP`) | none | Mixer in `layers.47.*` | `0` | `0` | `0` |
| `27` | `*E` | `48` (`SparseMQA`) | `49` (`ShortcutMoE`) | Both Mixer and MoE in `layers.48.*` (`layers.49` empty) | `1` | `0` | `4096` |
| `28` | `ME` | `50` (`GDP`) | `51` (`ShortcutMoE`) | Both Mixer and MoE in `layers.50.*` (`layers.51` empty) | `0` | `0` | `4096` |
| `29` | `ME` | `52` (`GDP`) | `53` (`ShortcutMoE`) | Both Mixer and MoE in `layers.52.*` (`layers.53` empty) | `0` | `0` | `4096` |
| `30` | `ME` | `54` (`GDP`) | `55` (`ShortcutMoE`) | Both Mixer and MoE in `layers.54.*` (`layers.55` empty) | `0` | `0` | `4096` |
| `31` | `M` | `56` (`GDP`) | none | Mixer in `layers.56.*` | `0` | `0` | `0` |
| `32` | `*E` | `57` (`SparseMQA`) | `58` (`ShortcutMoE`) | Both Mixer and MoE in `layers.57.*` (`layers.58` empty) | `1` | `0` | `4096` |
| `33` | `ME` | `59` (`GDP`) | `60` (`ShortcutMoE`) | Both Mixer and MoE in `layers.59.*` (`layers.60` empty) | `0` | `0` | `4096` |
| `34` | `ME` | `61` (`GDP`) | `62` (`ShortcutMoE`) | Both Mixer and MoE in `layers.61.*` (`layers.62` empty) | `0` | `0` | `4096` |
| `35` | `M` | `63` (`GDP`) | none | Mixer in `layers.63.*` | `0` | `0` | `0` |
| `36` | `*E` | `64` (`SparseMQA`) | `65` (`ShortcutMoE`) | Both Mixer and MoE in `layers.64.*` (`layers.65` empty) | `1` | `0` | `4096` |
| `37` | `ME` | `66` (`GDP`) | `67` (`ShortcutMoE`) | Both Mixer and MoE in `layers.66.*` (`layers.67` empty) | `0` | `0` | `4096` |
| `38` | `M-` | `68` (`GDP`) | `69` (`DenseFFN`) | Mixer in `layers.68.*`, FFN in `layers.69.*` | `0` | `12288` | `0` |
| `39` | `M-` | `70` (`GDP`) | `71` (`DenseFFN`) | Mixer in `layers.70.*`, FFN in `layers.71.*` | `0` | `12288` | `0` |
| `40` (MTP) | `*E` (1-stream) | `mtp_layers.0` (`SparseMQA`) | `mtp_layers.0` (`ShortcutMoE`) | `mtp_linear`, `mtp_norm{,_e,_h}`, `mtp_layers.0.*` | `1` | `0` | `4096` |

Because Megatron stores Shortcut-MoE parameters on `s_mix` (`layers.5.*`, `layers.7.*`, ...) while storing Dense-FFN parameters on `s_ffn` (`layers.1.*`, `layers.3.*`, `layers.69.*`, `layers.71.*`), mapping every raw `layers.{s}.<rest>` tensor via `block_id[s]` (`s_mix` and `s_ffn` sharing the same `b`) maps all `44` populated `layers.{s}` indices cleanly into blocks `0..39` with zero name collisions.

---

## 2. Complete Tensor Inventory, Shapes & Foundry Precision Plan

### 2.1 Master Tensor Accounting (`60,861` Raw Safetensors Tensors)

Across the 4 raw shards (`consolidated-00001-of-00004.safetensors`: `19,285`, `00002`: `22,578`, `00003`: `16,962`, `00004`: `2,036`), all **`60,861`** raw tensors (`1,328` `BF16`, `141` `F32`, `59,392` `U8`; `63.284 GB` / `58.938 GiB`) partition with zero remainder as follows:

| Category | Raw Safetensors Count | Raw Bytes (GiB) | Foundry Action (`runner derive`) | Output GGUF Tensor Count |
| :--- | ---: | ---: | :--- | ---: |
| Trunk non-expert text tensors | `1,056` | `9.2953` | Concatenate `32 x {q,k,v}_conv1d` (`96 -> 32`, `-64`); quantize eligible 2D matrices to `Q8_0`; keep norms/routers/1D in `BF16`/`F32` | **`992`** |
| Trunk routed experts (`14,336` layer-expert pairs $\times 2$ proj $\times$ `{weight, weight_scale}`) | `57,344` (`28,672` + `28,672`) | `44.6250` | Lossless bit-repack (`repack_mxfp4_blocks`) into stacked 3D `T_MXFP4` (`block_mxfp4`, `17 B / 32 weights`, `4.25 bpw`) | **`56`** (`28 x 2`) |
| Trunk companion MXFP8 scales (`*.qscale_weight`, `F32`) | `104` | `0.1436` | **Skip** when reading `BF16` weights directly (see Section 2.4) | `0` |
| Vision & multimodal adapter tensors | `276` | `3.1099` | **Strip** for text-only `.gguf` / `.xrgguf` builds | `0` |
| MTP non-expert text tensors (`mtp_*`) | `25` | `0.1458` | Keep norms/router/small gates in `BF16`/`F32`; quantize large 2D matrices to `Q8_0` | **`25`** |
| MTP routed experts (`512` experts $\times 2$ proj $\times$ `{weight, weight_scale}`) | `2,048` (`1,024` + `1,024`) | `1.5938` | Lossless bit-repack into stacked 3D `T_MXFP4` on block `40` | **`2`** (`1 x 2`) |
| MTP companion MXFP8 scales (`mtp_*.qscale_weight`, `F32`) | `8` | `0.0117` | **Skip** when reading `BF16` weights directly | `0` |
| **Total** | **`60,861`** | **`58.9251`** | Text-only Trunk (`1,048` tensors) + MTP (`27` tensors) | **`1,075`** (`1,048` trunk-only) |

### 2.2 Vision & Multimodal Tensors Stripped (`276` Tensors)

Text-only builds strip every tensor matching any of these four prefixes (`276` tensors, `3,339,231,232` bytes):
1. `vision_encoder.*` (`272` tensors: 30-layer Pixtral vision transformer, `hidden_size = 2048`, `intermediate_size = 6144`, `16` heads, `patch_size = 14`).
2. `pre_mm_projector_norm.weight` (`1` tensor, `BF16`, `[2048]`).
3. `patch_merger.merging_layer.weight` (`1` tensor, `BF16`, `[2048, 8192]`).
4. `vision_language_adapter.w_in.weight` (`BF16`, `[3072, 2048]`) and `vision_language_adapter.w_out.weight` (`BF16`, `[3072, 3072]`) (`2` tensors).

### 2.3 Complete Text & MTP Tensor Specification Table

Note on dimension order: raw `.safetensors` shapes below are PyTorch `[out_features, in_features]` (row-major); GGUF `ne` dimensions are `[ne0 = in_features, ne1 = out_features, ne2 = n_expert]`.

#### A. Top-Level Trunk Tensors (`4` Tensors)

| Raw `.safetensors` Name | Raw Dtype & Shape | GGUF Name | GGUF Shape `[ne0, ne1]` | Conversion Transform | Foundry Dtype |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tok_embeddings.weight` | `BF16 [262144, 3072]` | `token_embd.weight` | `[3072, 262144]` | identity | `Q8_0` |
| `output.weight` | `BF16 [262144, 3072]` | `output.weight` | `[3072, 262144]` | identity | `Q8_0` |
| `norm.weight` | `BF16 [3072]` | `output_norm.weight` | `[3072]` | identity | `F32` or `BF16` |
| `wide_residual_readout.read_logit` | `BF16 [3]` | `hc_head_read.weight` | `[3]` | $\sigma(x)$ in FP32 | `F32` or `BF16` |

#### B. Per-Block Wide-Residual & Norm Tensors (Trunk Blocks `b = 0..39`)

| Raw `.safetensors` Name (`s = s_mix` or `s_ffn`) | Count | Raw Dtype & Shape | GGUF Name (`b = 0..39`) | GGUF Shape | Conversion Transform | Foundry Dtype |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `layers.{s_mix}.attention_norm.weight` | `40` | `BF16 [3072]` | `blk.{b}.attn_norm.weight` | `[3072]` | identity | `BF16` / `F32` |
| `layers.{s_mix}.attention_connection.reader.read_logit` | `40` | `BF16 [3]` | `blk.{b}.hc_attn_read.weight` | `[3]` | $\sigma(x)$ | `BF16` / `F32` |
| `layers.{s_mix}.attention_connection.writer.write_logit` | `40` | `BF16 [3]` | `blk.{b}.hc_attn_write.weight` | `[3]` | $2\sigma(x)$ | `BF16` / `F32` |
| `layers.{s_mix}.attention_connection.writer.discount.retention_logit` | `40` | `BF16 [3]` | `blk.{b}.hc_attn_mix.weight` | `[3, 3]` | $\operatorname{diag}(1 - 0.1\sigma(-x))$ | `F32` |
| `layers.{s_f}.ffn_norm.weight` (`s_f = s_ffn` on `M-`, `s_mix` on `*E`/`ME`) | `32` | `BF16 [3072]` | `blk.{b}.ffn_norm.weight` | `[3072]` | identity | `BF16` / `F32` |
| `layers.{s_f}.ffn_connection.reader.read_logit` | `32` | `BF16 [3]` | `blk.{b}.hc_ffn_read.weight` | `[3]` | $\sigma(x)$ | `BF16` / `F32` |
| `layers.{s_f}.ffn_connection.writer.write_logit` | `32` | `BF16 [3]` | `blk.{b}.hc_ffn_write.weight` | `[3]` | $2\sigma(x)$ | `BF16` / `F32` |
| `layers.{s_f}.ffn_connection.writer.discount.retention_logit` | `32` | `BF16 [3]` | `blk.{b}.hc_ffn_mix.weight` | `[3, 3]` | $\operatorname{diag}(1 - 0.1\sigma(-x))$ | `F32` |
| `layers.{s_mix}.shortcut_moe_reader.read_logit` (MoE blocks only) | `28` | `BF16 [3]` | `blk.{b}.hc_moe_read.weight` | `[3]` | $\sigma(x)$ | `BF16` / `F32` |
| `layers.{s_mix}.shortcut_moe_pre_norm.weight` (MoE blocks only) | `28` | `BF16 [3072]` | `blk.{b}.ffn_pre_exp_norm.weight` | `[3072]` | identity | `BF16` / `F32` |

#### C. Depth-3 Gated DeltaProduct (`GDP`, `M`) Tensors (`32` Blocks)

| Raw `.safetensors` Name (`s = s_mix`) | Count | Raw Dtype & Shape | GGUF Name | GGUF Shape | Conversion Transform | Foundry Dtype |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `layers.{s}.attention.wq.weight` | `32` | `BF16 [3072, 3072]` | `blk.{b}.attn_q.weight` | `[3072, 3072]` | identity | `Q8_0` |
| `layers.{s}.attention.wk.weight` | `32` | `BF16 [9216, 3072]` | `blk.{b}.attn_k.weight` | `[3072, 9216]` | GGUF transposes `(24, 3, 128) -> (3, 24, 128)` | `Q8_0` |
| `layers.{s}.attention.wv.weight` | `32` | `BF16 [4608, 3072]` | `blk.{b}.attn_v.weight` | `[3072, 4608]` | GGUF transposes `(24, 3, 64) -> (3, 24, 64)` | `Q8_0` |
| `layers.{s}.attention.wo_gate.weight` | `32` | `BF16 [1536, 3072]` | `blk.{b}.attn_gate.weight` | `[3072, 1536]` | identity | `Q8_0` |
| `layers.{s}.attention.wo.weight` | `32` | `BF16 [3072, 1536]` | `blk.{b}.attn_output.weight` | `[1536, 3072]` | identity | `Q8_0` |
| `layers.{s}.attention.{q,k,v}_conv1d.weight` (`3` raw tensors) | `96` (`32x3`) | `BF16 [3072,4]`, `[9216,4]`, `[4608,4]` | `blk.{b}.ssm_conv1d.weight` (`32` tensors) | `[4, 16896]` | concat `[q; reorder(k); reorder(v)]` | `BF16` |
| `layers.{s}.attention.w_decay.weight` | `32` | `BF16 [24, 3072]` | `blk.{b}.ssm_alpha.weight` | `[3072, 24]` | identity | `BF16` or `Q8_0` ($\ge 8$-bit) |
| `layers.{s}.attention.w_beta.weight` | `32` | `BF16 [72, 3072]` | `blk.{b}.ssm_beta.weight` | `[3072, 72]` | GGUF transposes `(24, 3, 1) -> (3, 24, 1)` | `BF16` or `Q8_0` ($\ge 8$-bit) |
| `layers.{s}.attention.decay.A_log` | `32` | `BF16 [24]` | `blk.{b}.ssm_a` | `[24]` | $-\exp(A_{\text{log}})$ | `F32` / `BF16` |
| `layers.{s}.attention.decay.dt_bias` | `32` | `BF16 [24]` | `blk.{b}.ssm_dt.bias` | `[24]` | identity | `F32` / `BF16` |
| `layers.{s}.attention.o_norm.weight` | `32` | `BF16 [1536]` | `blk.{b}.ssm_norm.weight` | `[1536]` | identity | `BF16` / `F32` |

#### D. Sparse-MQA & DSA Lightning Indexer (`*`) Tensors (`8` Trunk Blocks + `1` MTP Block)

| Raw `.safetensors` Name (`{p} = layers.{s_mix}` or `mtp_layers.0`) | Trunk (`+MTP`) | Raw Dtype & Shape | Companion `.qscale_weight` | GGUF Name (`b` or `40`) | GGUF Shape | Foundry Dtype |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `{p}.attention.wq.weight` | `8 (+1)` | `BF16 [4096, 3072]` | `F32 [4096, 96]` (skip) | `blk.{b}.attn_q.weight` | `[3072, 4096]` | `Q8_0` |
| `{p}.attention.wk.weight` | `8 (+1)` | `BF16 [256, 3072]` | `F32 [256, 96]` (skip) | `blk.{b}.attn_k.weight` | `[3072, 256]` | `Q8_0` |
| `{p}.attention.wv.weight` | `8 (+1)` | `BF16 [256, 3072]` | `F32 [256, 96]` (skip) | `blk.{b}.attn_v.weight` | `[3072, 256]` | `Q8_0` |
| `{p}.attention.wo.weight` | `8 (+1)` | `BF16 [3072, 4096]` | `F32 [3072, 128]` (skip) | `blk.{b}.attn_output.weight` | `[4096, 3072]` | `Q8_0` |
| `{p}.attention.indexer.q_input_norm.weight` | `8 (+1)` | `BF16 [3072]` | none | `blk.{b}.indexer.q_norm.weight` | `[3072]` | `BF16` / `F32` |
| `{p}.attention.indexer.q_input_norm.bias` | `8 (+1)` | `BF16 [3072]` | none | `blk.{b}.indexer.q_norm.bias` | `[3072]` | `BF16` / `F32` |
| `{p}.attention.indexer.k_norm.weight` | `8 (+1)` | `BF16 [128]` | none | `blk.{b}.indexer.k_norm.weight` | `[128]` | `BF16` / `F32` |
| `{p}.attention.indexer.k_norm.bias` | `8 (+1)` | `BF16 [128]` | none | `blk.{b}.indexer.k_norm.bias` | `[128]` | `BF16` / `F32` |
| `{p}.attention.indexer.wq_b.weight` | `8 (+1)` | `BF16 [512, 3072]` | `F32 [512, 96]` (skip) | `blk.{b}.indexer.attn_q_b.weight` | `[3072, 512]` | `BF16` or `Q8_0` ($\ge 8$-bit) |
| `{p}.attention.indexer.wk.weight` | `8 (+1)` | `BF16 [128, 3072]` | none | `blk.{b}.indexer.attn_k.weight` | `[3072, 128]` | `BF16` or `Q8_0` ($\ge 8$-bit) |
| `{p}.attention.indexer.weights_proj.weight` | `8 (+1)` | `BF16 [4, 3072]` | none | `blk.{b}.indexer.proj.weight` | `[3072, 4]` | `BF16` or `Q8_0` ($\ge 8$-bit) |

#### E. Dense Clamped-ReLU² FFN (`-`) Tensors (`4` Trunk Blocks: `b in {0, 1, 38, 39}`)

| Raw `.safetensors` Name (`s in {1, 3, 69, 71}`) | Count | Raw Dtype & Shape | Companion `.qscale_weight` | GGUF Name | GGUF Shape | Foundry Dtype |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `layers.{s}.ffn.ffn.w1.weight` | `4` | `BF16 [12288, 3072]` | `F32 [12288, 96]` (skip) | `blk.{b}.ffn_up.weight` | `[3072, 12288]` | `Q8_0` |
| `layers.{s}.ffn.ffn.w2.weight` | `4` | `BF16 [3072, 12288]` | `F32 [3072, 384]` (skip) | `blk.{b}.ffn_down.weight` | `[12288, 3072]` | `Q8_0` |

#### F. Shortcut Latent MoE (`E`) Tensors (`28` Trunk Blocks + `1` MTP Block)

| Raw `.safetensors` Name (`{p} = layers.{s_mix}` or `mtp_layers.0`) | Trunk (`+MTP`) | Raw Dtype & Shape | Companion Scale | GGUF Name (`b` or `40`) | GGUF Shape `[ne0, ne1, ne2]` | Foundry Dtype |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `{p}.gate.weight` | `28 (+1)` | `BF16 [512, 3072]` | none | `blk.{b}.ffn_gate_inp.weight` | `[3072, 512]` | `BF16` (router never quantized) |
| `{p}.router_biases` | `28 (+1)` | `F32 [512]` | none | `blk.{b}.exp_probs_b.bias` | `[512]` | `F32` |
| `{p}.routed_expert_down_proj.weight` | `28 (+1)` | `BF16 [768, 3072]` | none | `blk.{b}.ffn_latent_down.weight` | `[3072, 768]` | `Q8_0` |
| `{p}.routed_expert_norm.weight` | `28 (+1)` | `BF16 [768]` | none | `blk.{b}.ffn_routed_norm.weight` | `[768]` | `BF16` / `F32` |
| `{p}.routed_expert_up_proj.weight` | `28 (+1)` | `BF16 [3072, 768]` | none | `blk.{b}.ffn_latent_up.weight` | `[768, 3072]` | `Q8_0` |
| `{p}.shared_experts.w1.weight` | `28 (+1)` | `BF16 [4096, 3072]` | `F32 [4096, 96]` (skip) | `blk.{b}.ffn_up_shexp.weight` | `[3072, 4096]` | `Q8_0` |
| `{p}.shared_experts.w2.weight` | `28 (+1)` | `BF16 [3072, 4096]` | `F32 [3072, 128]` (skip) | `blk.{b}.ffn_down_shexp.weight` | `[4096, 3072]` | `Q8_0` |
| `{p}.experts.{0..511}.w1.weight` + `.weight_scale` | `14,336 (+512)` pairs | `U8 [4096, 384]` + `U8 [4096, 24]` | `UE8M0` per 32 | `blk.{b}.ffn_up_exps.weight` | `[768, 4096, 512]` | **`T_MXFP4`** (native lossless repack) |
| `{p}.experts.{0..511}.w2.weight` + `.weight_scale` | `14,336 (+512)` pairs | `U8 [768, 2048]` + `U8 [768, 128]` | `UE8M0` per 32 | `blk.{b}.ffn_down_exps.weight` | `[4096, 768, 512]` | **`T_MXFP4`** (native lossless repack) |

#### G. MTP-Specific Projection & Norm Tensors (`4` Tensors on Block `40`, plus `21` + `2` above)

| Raw `.safetensors` Name | Raw Dtype & Shape | Companion `.qscale_weight` | GGUF Name | GGUF Shape | Foundry Dtype |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `mtp_norm_e.weight` | `BF16 [3072]` | none | `blk.40.nextn.enorm.weight` | `[3072]` | `BF16` / `F32` |
| `mtp_norm_h.weight` | `BF16 [3072]` | none | `blk.40.nextn.hnorm.weight` | `[3072]` | `BF16` / `F32` |
| `mtp_linear.weight` | `BF16 [3072, 6144]` | `F32 [3072, 192]` (skip) | `blk.40.nextn.eh_proj.weight` | `[6144, 3072]` | `Q8_0` |
| `mtp_norm.weight` | `BF16 [3072]` | none | `blk.40.nextn.shared_head.norm.weight` | `[3072]` | `BF16` / `F32` |

*(Plus `mtp_layers.0.attention_norm.weight` `[3072]`, `mtp_layers.0.ffn_norm.weight` `[3072]`, `mtp_layers.0.shortcut_moe_pre_norm.weight` `[3072]`, `11` Sparse-MQA + Indexer tensors, and `7` non-expert + `2` stacked `T_MXFP4` MoE tensors = `25` non-expert + `2` stacked expert tensors on block `40`; embeddings and LM head are shared with `token_embd.weight` and `output.weight`.)*

#### Exact Reconciliation of `314` vs `402` Trunk `Q8_0` Matrices

In the `992` trunk non-expert tensors:
- `430` tensors are 2D `BF16` matrices whose inner dimension is divisible by `32` (`526` raw 2D `BF16` matrices minus `96` `{q,k,v}_conv1d` `[C, 4]` filters merged into `32` `ssm_conv1d` `[4, 16896]` tensors).
- Excluding the `28` `gate.weight` routers (`BF16`) leaves **`402`** 2D matrices (the `402` `Q8_0` count in `AtomicChat`'s `MXFP4_MOE` GGUF).
- Separating out the `88` small gate/indexer projections (`32` `w_decay` `[24, 3072]`, `32` `w_beta` `[72, 3072]`, and `8 x 3 = 24` `indexer.{wq_b, wk, weights_proj}`) leaves **`314` bulk shared/dense 2D matrices**:
  - `2` (`tok_embeddings`, `output`)
  - `32 x 5 = 160` (`GDP` `wq, wk, wv, wo_gate, wo`)
  - `8 x 4 = 32` (`SparseMQA` `wq, wk, wv, wo`)
  - `4 x 2 = 8` (`DenseFFN` `w1, w2`)
  - `28 x 2 = 56` (`ShortcutMoE` `routed_expert_down_proj, routed_expert_up_proj`)
  - `28 x 2 = 56` (`ShortcutMoE` `shared_experts.w1, shared_experts.w2`)
  - Sum: $2 + 160 + 32 + 8 + 56 + 56 = \mathbf{314}$ bulk `Q8_0` matrices.
- The `88` GDP `alpha`/`beta` + Sparse-MQA indexer matrices total only `25.26M` parameters (`48.19 MiB` in `BF16` vs `25.67 MiB` in `Q8_0`), so `runner derive` keeps them in `BF16` (or `Q8_0`, never below 8-bit), while `model.c` accepts either `BF16` or `Q8_0`.

### 2.4 Companion `.qscale_weight` Semantics & Native `MXFP4` Bit Repacking

1. **Why `.qscale_weight` must be skipped when reading `BF16` matrices**:
   - The `112` `*.qscale_weight` tensors (`104` trunk + `8` MTP) are `F32` positive powers of two (`(bits & 0x807fffff) == 0`, biased exponent `e8m0 in [1, 254]`, shape `[M, K/32]`).
   - In Mistral's `model.py` (`quantize_weight_to_mxfp8`), `weight` (`BF16`) already holds the **true unscaled weight values**; on H100/B200 MXFP8 deployments, `vLLM` divides `weight / qscale_weight` at load time to quantize `BF16 -> FP8_E4M3`.
   - Note on reference divergence (`AGENTS.md` Section 3): `mistral/Mistral5-NemoChonk-Preview` rounds those `112` matrices to the `FP8_E4M3` grid (`qweight = clamp(weight / scale, -448, 448).to(e4m3)`, as mirrored in `llama.cpp` PR `#35025` `_fp8_round`), whereas `AtomicChat/nemochonk-bf16.patch` skips `.qscale_weight` and quantizes the true `BF16` weights directly to `Q8_0` (avoiding double quantization `BF16 -> E4M3 -> Q8_0`, and never multiplying `BF16` by `qscale_weight`). `runner derive` skips `.qscale_weight` on `BF16` inputs so true weight magnitudes are preserved and quantized once cleanly to `Q8_0`.
2. **Lossless `MXFP4` bit repacking (`safetensors` -> `block_mxfp4` / `T_MXFP4 = 39`)**:
   - Raw checkpoint stores `packed` (`U8 [rows, cols/2]`) with element `2j` in the low nibble (`src[j] & 0x0F`) and element `2j + 1` in the high nibble (`(src[j] >> 4) & 0x0F`), alongside `scale` (`U8 [rows, cols/32]`, raw `UE8M0` biased exponent `e`).
   - `xyntetik-runner`'s `block_mxfp4` (`17` bytes per 32-weight block: `uint8_t e; uint8_t qs[16];`) stores `e = scale_byte` and **half-split nibbles** `qs[j] = code[j] | (code[j + 16] << 4)` for `j = 0..15`.
   - Both formats use the identical 16-entry OCP `E2M1` code order (doubled in `kvalues_mxfp4_i8`: `{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}` paired with `g_e8m0_half[e] = 2^(e - 128)` so `kvalues_mxfp4_i8[c] * g_e8m0_half[e] == e2m1(c) * 2^(e - 127)` bit-for-bit). Repacking is pure bit movement with zero rounding error.

---

## 3. Exact Depth-3 Gated DeltaProduct (`GDP`) Equations

For each of the 32 `GDP` (`M`) sublayers, given normed wide-residual input $u_t \in \mathbb{R}^{3072}$ (`head_count` $H = 24$, $d_k = 128$, $d_v = 64$, Householder depth $R = 3$, conv kernel $K_c = 4$):

1. **Input Projections**:
   $$q^{\text{raw}}_t = W_q u_t \in \mathbb{R}^{3072}, \quad k^{\text{raw}}_t = W_k u_t \in \mathbb{R}^{9216}, \quad v^{\text{raw}}_t = W_v u_t \in \mathbb{R}^{4608}, \quad z_t = W_{o\_\text{gate}} u_t \in \mathbb{R}^{1536}$$
   *(Ordering note: in raw `.safetensors`, $k^{\text{raw}}_t$, $v^{\text{raw}}_t$, and $W_\beta u_t$ are head-major `[H=24, R=3, dim]`; in GGUF converted by `nemochonk.py`, `_reorder_updates` transposes them to update-major `[R=3, H=24, dim]`. Either layout is canonical once matched by its loader.)*

2. **Causal Short Depthwise Convolution ($K_c = 4$) + SiLU**:
   Concatenate $x^{\text{qkv}}_t = [q^{\text{raw}}_t;\; k^{\text{raw}}_t;\; v^{\text{raw}}_t] \in \mathbb{R}^{16896}$. Using the 3-step conv history $(x^{\text{qkv}}_{t-3}, x^{\text{qkv}}_{t-2}, x^{\text{qkv}}_{t-1})$ (zero-initialized at sequence start):
   $$\tilde{x}^{\text{qkv}}_t = \operatorname{SiLU}\!\left(\sum_{m=0}^{3} C_{:, m} \odot x^{\text{qkv}}_{t - 3 + m}\right), \qquad \operatorname{SiLU}(y) = \frac{y}{1 + e^{-y}}$$
   Split $\tilde{x}^{\text{qkv}}_t$ back into $\tilde{q}_{t,h} \in \mathbb{R}^{128}$, $\tilde{k}_{t,h,j} \in \mathbb{R}^{128}$, and $\tilde{v}_{t,h,j} \in \mathbb{R}^{64}$ for $h \in \{0..23\}$, $j \in \{0, 1, 2\}$.

3. **Query/Key L2 Normalization ($\epsilon_{\text{L2}} = 10^{-6}$) & Query Scaling**:
   $$\hat{q}_{t,h} = \frac{1}{\sqrt{128}} \cdot \frac{\tilde{q}_{t,h}}{\sqrt{\|\tilde{q}_{t,h}\|_2^2 + 10^{-6}}}, \qquad \hat{k}_{t,h,j} = \frac{\tilde{k}_{t,h,j}}{\sqrt{\|\tilde{k}_{t,h,j}\|_2^2 + 10^{-6}}}$$

4. **Log-Decay $g_{t,h}$ & Depth-3 Update Strengths $\beta_{t,h,j} \in (0, 1)$ (FP32)**:
   $$g_{t,h} = -\exp(A_{\text{log}, h}) \cdot \log\!\left(1 + \exp\!\left((W_{\text{decay}} u_t)_h + b_{\text{dt}, h}\right)\right) \le 0, \qquad \gamma_{t,h} = \exp(g_{t,h}) \in (0, 1]$$
   $$\beta_{t,h,j} = \sigma\!\left((W_\beta u_t)_{h, j}\right) = \frac{1}{1 + \exp(-(W_\beta u_t)_{h, j})} \in (0, 1), \quad j \in \{0, 1, 2\}$$
   *(Note: Mistral's trained GDP uses FP32 $\sigma(\cdot) \in (0, 1)$, NOT $2\sigma(\cdot) \in (0, 2)$. Computing $\sigma$ in FP32 is mandatory because BF16 rounds $\beta > 0.998$ to $1.0$.)*

5. **Depth-3 Sequential DeltaProduct Recurrence on FP32 State $S_{t-1, h} \in \mathbb{R}^{64 \times 128}$**:
   Decay is applied **once** prior to update $j = 0$ (updates $j = 1, 2$ have unit retention), and state readout occurs **once** after update $j = 2$:
   $$S^{(0)} = \gamma_{t,h}\, S_{t-1, h}$$
   $$\text{For } j = 0, 1, 2: \qquad \delta_j = \beta_{t,h,j}\!\left(\tilde{v}_{t,h,j} - S^{(j)} \hat{k}_{t,h,j}\right) \in \mathbb{R}^{64}, \qquad S^{(j+1)} = S^{(j)} + \delta_j\, \hat{k}_{t,h,j}^\top$$
   $$S_{t,h} = S^{(3)}, \qquad o_{t,h} = S_{t,h}\, \hat{q}_{t,h} \in \mathbb{R}^{64}$$
   On `sm_120` decode ($W = 1$ and $W = 4$ MTP verify), one warp/CTA tile per `(head, v_tile)` holds $S^{(j)}$ in registers across all three rank-1 updates before writing $S_{t,h}$ back to GDDR7. During prefill, the $3T$ expanded steps (`g_exp = [g_t, 0, 0]`, `q_exp = [0, 0, q_t]`) execute via 64-step chunkwise `WY` representation.

6. **Post-Gate Per-Head Grouped RMSNorm (`norm_before_gate = False`, $\epsilon = 10^{-5}$) & Output Projection**:
   $$y_{t,h} = o_{t,h} \odot \operatorname{SiLU}(z_{t,h}) \in \mathbb{R}^{64}, \qquad \tilde{y}_{t,h} = \frac{y_{t,h}}{\sqrt{\frac{1}{64}\|y_{t,h}\|_2^2 + 10^{-5}}} \odot w_{o\_\text{norm}, h}$$
   $$\text{out}_t = W_o\, \operatorname{concat}_{h=0}^{23}(\tilde{y}_{t,h}) \in \mathbb{R}^{3072}$$

---

## 4. Exact 3-Stream Wide-Residual & `ShortcutMoE` Wiring

### 4.1 3-Stream Wide-Residual (`num_residuals = 3`, `max_forget = 0.1`)

Let $R \in \mathbb{R}^{3 \times 3072}$ denote a token's three parallel residual streams:
1. **Initialization (`wide_embedding = false`)**:
   $R^{(0)}_{s, :} = \text{tok\_embeddings}[\text{token\_id}]$ for $s \in \{0, 1, 2\}$.
2. **Stream Read + RMSNorm (`WideResidualReadout.read_normed`)**:
   Given `read_logit` $r \in \mathbb{R}^3$ and RMSNorm weight $\gamma \in \mathbb{R}^{3072}$ ($\epsilon = 10^{-5}$):
   $$\alpha_s = \sigma(r_s) \in (0, 1), \qquad m = \sum_{s=0}^{2} \alpha_s R_{s, :}, \qquad \operatorname{Read}(R; r, \gamma) = \frac{m}{\sqrt{\frac{1}{3072}\|m\|_2^2 + 10^{-5}}} \odot \gamma$$
3. **Stream Write with Diagonal Retention (`WideResidualConnection.write`)**:
   Given `write_logit` $w \in \mathbb{R}^3$, `retention_logit` $\rho \in \mathbb{R}^3$, and sublayer output $\Delta \in \mathbb{R}^{3072}$:
   $$\omega_s = 2\sigma(w_s) \in (0, 2), \qquad \lambda_s = 1 - 0.1\,\sigma(-\rho_s) \in (0.9, 1.0)$$
   $$R'_{s, :} = \lambda_s R_{s, :} + \omega_s \Delta \qquad (s \in \{0, 1, 2\})$$
4. **Trunk Final Readout**:
   $h_{\text{final}} = \operatorname{Read}(R^{(40)};\; r_{\text{head}},\; \gamma_{\text{norm}}) \in \mathbb{R}^{3072}$, feeding both `logits = output.weight @ h_final` (accumulated in FP32) and the MTP drafter's `h` input.

### 4.2 Block Execution Order & `ShortcutMoE` Parallel Branch (`shortcut_moe_pos1 = true`)

In any trunk block $b \in \{0..39\}$ entering with 3-stream state $R$:
1. **Concurrent Entry Reads** (before the sequence mixer updates $R$):
   - $u_{\text{mix}} = \operatorname{Read}(R;\; r_{\text{attn}, b},\; \gamma_{\text{attn\_norm}, b}) \in \mathbb{R}^{3072}$
   - If block $b$ has `ShortcutMoE` (`E`):
     $u_{\text{short}} = \operatorname{Read}(R;\; r_{\text{moe}, b},\; \gamma_{\text{shortcut\_pre\_norm}, b}) \in \mathbb{R}^{3072}$
     **Key scheduling property**: Because $u_{\text{short}}$ depends strictly on the *pre-mixer* streams $R$ (and NOT on the output of `GDP` or `SparseMQA`), router scoring (`gate`), latent down-projection (`routed_expert_down_proj`), canonical activation quantization, and CPU `AVX2`/`AVX-512` `exps_warm` expert execution can launch **immediately in parallel** with the GPU `GDP` or `SparseMQA` sequence mixer.
2. **Sequence Mixer & First Stream Write**:
   - $\Delta_{\text{mix}} = \operatorname{Mixer}_b(u_{\text{mix}})$ (`GDP` or `SparseMQA`)
   - $R^{\text{mid}} = \operatorname{Write}(R;\; \Delta_{\text{mix}},\; w_{\text{attn}, b},\; \rho_{\text{attn}, b})$
3. **Channel Mixer (`DenseFFN` or `ShortcutMoE`) & Second Stream Write**:
   - If block $b$ has no FFN (`M` alone): $R^{\text{next}} = R^{\text{mid}}$.
   - Else read post-mixer stream: $u_{\text{ffn}} = \operatorname{Read}(R^{\text{mid}};\; r_{\text{ffn}, b},\; \gamma_{\text{ffn\_norm}, b}) \in \mathbb{R}^{3072}$.
   - **Tanh-clamped squared ReLU activation** (used identically by `DenseFFN`, `shared_experts`, and all 512 routed experts):
     $$\phi(x) = \left(\max\!\left(0,\; \operatorname{round}_{\text{act}}\!\left(16.0 \cdot \tanh\!\left(\frac{x}{16.0}\right)\right)\right)\right)^2$$
   - If `DenseFFN` (`-`):
     $\Delta_{\text{ffn}} = W_2\,\phi(W_1 u_{\text{ffn}})$ (`3072 -> 12288 -> 3072`).
   - If `ShortcutMoE` (`E`):
     - **Router (`NORMALIZED_SIGMOID`, `"score"` bias space, FP32)**:
       $$\ell = W_{\text{gate}} u_{\text{short}} \in \mathbb{R}^{512}, \qquad s_e = \sigma(\ell_e), \qquad k_e = s_e + b_{\text{router}, e}$$
       Select top $K = 10$ expert indices $\mathcal{T} = \operatorname{argtop}_{10}(k)$ (ties broken toward lower expert index), then normalize the **unbiased** sigmoid scores $s_e$:
       $$\tilde{w}_e = 3.16 \cdot \frac{s_e}{\sum_{j \in \mathcal{T}} s_j} \qquad (e \in \mathcal{T})$$
     - **Latent Routed Branch (`3072 -> 768 -> [10 x 4096] -> 768 -> 3072`)**:
       $$z_{\text{in}} = W_{\text{lat\_down}} u_{\text{short}} \in \mathbb{R}^{768}$$
       $$z_{\text{agg}} = \sum_{e \in \mathcal{T}} \tilde{w}_e\, W_{2, e}\,\phi(W_{1, e} z_{\text{in}}) \in \mathbb{R}^{768}$$
       $$\Delta_{\text{routed}} = W_{\text{lat\_up}}\, \operatorname{RMSNorm}(z_{\text{agg}};\; \gamma_{\text{routed\_norm}}, 10^{-5}) \in \mathbb{R}^{3072}$$
     - **Shared Expert Branch (`3072 -> 4096 -> 3072`, reads post-mixer $u_{\text{ffn}}$)**:
       $$\Delta_{\text{shared}} = W_{2, \text{sh}}\,\phi(W_{1, \text{sh}} u_{\text{ffn}}) \in \mathbb{R}^{3072}$$
     - **Combined Update**: $\Delta_{\text{ffn}} = \Delta_{\text{shared}} + \Delta_{\text{routed}}$.
   - $R^{\text{next}} = \operatorname{Write}(R^{\text{mid}};\; \Delta_{\text{ffn}},\; w_{\text{ffn}, b},\; \rho_{\text{ffn}, b})$.

### 4.3 Single-Stream MTP Block (`b = 40`, `depth = 3`)

Block `40` uses a single `3072`-dim residual stream (`norm_strategy = "megatron"`, `shortcut_moe = true`):
1. Given token embedding $e_d = \text{tok\_embeddings}[y_d]$ and previous hidden state $h_d \in \mathbb{R}^{3072}$ ($h_1 = h_{\text{final}}$ from trunk; $h_{d+1} = h^{\text{mtp}}_d$ for $d \in \{1, 2\}$):
   $$x_0 = W_{\text{mtp\_linear}}\, \operatorname{concat}\!\left(\operatorname{RMSNorm}(e_d, \gamma_{\text{mtp\_norm\_e}}),\; \operatorname{RMSNorm}(h_d, \gamma_{\text{mtp\_norm\_h}})\right) \in \mathbb{R}^{3072}$$
2. Attention sublayer: $x_1 = x_0 + \operatorname{SparseMQA}_{40}(\operatorname{RMSNorm}(x_0, \gamma_{\text{attn\_norm}, 40}))$.
3. Shortcut-MoE sublayer:
   - $u_{\text{short}} = \operatorname{RMSNorm}(x_0, \gamma_{\text{shortcut\_pre\_norm}, 40})$ (reads pre-attention $x_0$!)
   - $u_{\text{ffn}} = \operatorname{RMSNorm}(x_1, \gamma_{\text{ffn\_norm}, 40})$ (reads post-attention $x_1$)
   - $x_2 = x_1 + \Delta_{\text{shared}}(u_{\text{ffn}}) + \Delta_{\text{routed}}(u_{\text{short}})$.
4. Output state & shared LM head:
   $$h^{\text{mtp}}_d = \operatorname{RMSNorm}(x_2, \gamma_{\text{mtp\_norm}}), \qquad \text{logits}^{\text{mtp}}_d = W_{\text{output}}\, h^{\text{mtp}}_d$$

---

## 5. Exact Sparse-MQA & DSA Lightning Indexer Specification

### 5.1 MQA Geometry & Strict NoPE (`rope_dim = 0`)

Each of the 8 trunk `*` sublayers (blocks `{3, 7, 12, 17, 22, 27, 32, 36}`) and MTP block `40` runs **NoPE Multi-Query Attention**:
- `n_heads = 16`, `n_kv_heads = 1`, `head_dim = v_head_dim = 256`, softmax scale $\tau = 1/\sqrt{256} = 0.0625$.
- `rope_dim = 0` (`params.json`: `"nope": "nope"`, `"dsa.rope_head_dim": 0`, `"dsa.match_nope": true`, `"mtp.nope": "nope"`): **no rotary positional embedding is applied to $Q$, $K$, $iq$, or $ik$**. Causal positional structure is carried by the 32 interleaved causal `conv1d + GDP` blocks and causal masking ($s \le t$).

### 5.2 DSA Lightning Indexer (`n_heads = 4`, `head_dim = 128`, `top_k = 2048`, `page_size = 64`)

Given normed sublayer input $u_t \in \mathbb{R}^{3072}$:
1. **Indexer Queries, Keys & Head Weights**:
   - Standard **LayerNorm** (mean + variance, weight AND bias, $\epsilon = 10^{-6}$):
     $$iq_t = \operatorname{reshape}_{(4, 128)}\!\left(W_{q\_b}\, \operatorname{LayerNorm}(u_t;\; w_{q\_\text{norm}}, b_{q\_\text{norm}}, 10^{-6})\right) \in \mathbb{R}^{4 \times 128}$$
     $$ik_t = \operatorname{LayerNorm}(W_{k, \text{idx}} u_t;\; w_{k\_\text{norm}}, b_{k\_\text{norm}}, 10^{-6}) \in \mathbb{R}^{128}$$
     $$iw_t = \frac{1}{\sqrt{4 \times 128}}\, (W_{\text{weights\_proj}} u_t) = \frac{1}{\sqrt{512}}\, (W_{\text{weights\_proj}} u_t) \in \mathbb{R}^{4}$$
2. **FP8 Indexer Key Cache (`dsa.fp8_indexer = true`)**:
   - Each token's $ik_t \in \mathbb{R}^{128}$ is quantized with an upward-rounded power-of-2 `UE8M0` scale $s_{k,t} = 2^{\lceil \log_2(\max(\|ik_t\|_\infty, 10^{-10}) / 448) \rceil}$ into `128` `FP8_E4M3` bytes plus `4` scale bytes = **`132` bytes/token/layer**.
   - Query heads $iq_{t,h}$ are likewise quantized to `FP8_E4M3` with `UE8M0` scale $s_{q,t,h}$ folded into $\widetilde{iw}_{t,h} = iw_{t,h} \cdot s_{q,t,h}$.
3. **Causal Lightning Score & Top-$K$ Selection (`top_k = 2048`, `block_size = MultipleOf(64)`)**:
   - When sequence length $L \le 2048$ (including the M3 `2,048`-context gate): every causal token $0 \le s \le t$ is within `top_k = 2048`, so `ik_t` is written to the indexer cache and MQA runs dense causal attention directly with zero approximation.
   - When $L > 2048$: for every causal position $0 \le s \le t$,
     $$\text{score}(t, s) = \sum_{h=0}^{3} iw_{t,h} \cdot \operatorname{ReLU}\!\left(\langle iq_{t,h},\; ik_s \rangle\right)$$
     Select $\mathcal{S}_t = \operatorname{argtop}_{2048}(\{\text{score}(t, s) : 0 \le s \le t\})$ (`int32[2048]`, `-1` padded, 64-token page-aligned storage), and gather those `2,048` `[K | V]` rows into online-softmax MQA.

### 5.3 Per-Token Cache Layouts (`10.16 KiB/tok` BF16 vs `5.16 KiB/tok` FP8) & 16 GB + 64 GB Budget

1. **BF16 KV + FP8 Indexer Layout (`10.16 KiB/tok` across 9 attention layers)**:
   - Per layer: `256` `BF16` $K$ (`512 B`) + `256` `BF16` $V$ (`512 B`) + `132 B` `FP8` $ik$ = `1,156 B/tok/layer`.
   - Across all `9` attention+indexer layers (`8` trunk + `1` MTP): $9 \times 1,156 = 10,404\text{ B/tok} = \mathbf{10.1602\text{ KiB/tok}}$ (`8` trunk layers alone with `BF16` $ik$ = $8 \times (1024 + 256) = 10,240\text{ B/tok} = 10.00\text{ KiB/tok}$).
2. **FP8 (`fp8_ds_mla`) KV + FP8 Indexer Static Arena Layout (`dsa.fp8_kv_cache = true`)**:
   - Each KV row is **`528` bytes**: `[K_e4m3 (256 B) | V_e4m3 (256 B) | sk0, sk1, sv0, sv1 (4 x FP32 = 16 B)]`, where each 128-element half has an exact power-of-2 scale `((uint32(amax / 448.0f) + 0x7fffff) & 0x7f800000)`. Factoring `sk0, sk1, sv0, sv1` out of the two 128-wide dot products keeps `BF16`/`FP8` Tensor Core matmuls exact without per-element dequantization.
   - Per trunk `*` layer: `528 B` (KV) + `132 B` (Indexer) = **`660 B/tok/layer`** (`5,280 B/tok = 5.15625 KiB/tok` across 8 trunk layers).
   - At `--context 262144` (`256K` static startup arena):
     - `8` trunk Sparse-MQA + Indexer caches: $8 \times 660 \times 262,144 = 1,384,120,320\text{ B} = \mathbf{1.2891\text{ GiB}}$.
     - `1` MTP Sparse-MQA + Indexer cache: `0.1611 GiB` (`FP8` KV) or `0.2822 GiB` (`BF16` KV per `mtp.dsa.fp8_kv_cache = false`).
     - `32` GDP 5-slot speculative rollback rings (`S_ring[5]` FP32 `24 x 64 x 128` = `786,432 B/slot` + `conv_ring[5]` BF16 `16,896 x 3` = `101,376 B/slot`): $32 \times 5 \times 887,808 = 142,049,280\text{ B} = \mathbf{0.1323\text{ GiB}}$.
     - **Total 256K Context + Recurrent Arena**: **`1.421 GiB` (trunk) / `1.582 - 1.704 GiB` (with MTP)**.

3. **Target Workstation Memory Budget (NVIDIA RTX 5060 Ti 16 GB `sm_120` + 64 GB DDR5)**:

| Tier & Component | Precision | Exact Footprint | Placement |
| :--- | :--- | ---: | :--- |
| Embeddings + LM head (`2 x 262144 x 3072`) | `Q8_0` | `1.6016 GiB` | GPU VRAM |
| 32 GDP + 8 Sparse-MQA + 4 DenseFFN + 28 Shared Experts + Latent Down/Up + Norms/Routers | `Q8_0` bulk (`312` mats) + `BF16`/`F32` gates, indexers, conv1d, routers, norms | `4.8120 GiB` | GPU VRAM |
| MTP non-expert weights + hot subset of MTP routed experts (`blk.40`) | `Q8_0` + `BF16` + `T_MXFP4` | `0.48 - 1.10 GiB` | GPU VRAM (cold MTP experts in DDR5) |
| Static 256K Sparse-MQA Arena + 32 5-slot GDP Rollback Rings | `FP8_E4M3` + `UE8M0` + `FP32` GDP `S` | `1.5825 GiB` | GPU VRAM |
| Hot Routed Experts `exps_hot` (`56` of `512` experts/layer = `10.94%`, `1,568` layer-experts) | Native `T_MXFP4` (`3.1875 MiB`/expert pair) | `4.8809 GiB` | GPU VRAM |
| Compute scratch & PCIe 5.0 x8 double-buffered async DMA staging | `BF16` / `FP32` / `T_MXFP4` | `0.4500 GiB` | GPU VRAM |
| **Total Resident GPU VRAM** | - | **`13.81 - 14.43 GiB`** (`< 15.0 GiB` gate) | **16 GB GDDR7 (`15.93 GiB` total)** |
| Warm Routed Experts `exps_warm` (`456` of `512` trunk experts/layer + warm MTP experts) | Native `T_MXFP4` (`mlock` striped) | **`39.74 - 40.85 GiB`** (`< 41.0 GiB` gate) | **64 GB DDR5 (`> 18 GiB` free for OS/tools)** |

---

## 6. `tekken.json` (`n4-v6` / Tekken `v15`), Prompt Envelope, Sampler & Canonical MoE Receipt Invariant

### 6.1 Vocabulary Layout & `tekken-num3` Pre-Tokenizer (`tekken.json`)

- **Version**: `"v15"` (`n4-v6`), `default_vocab_size = 262,144`, `default_num_special_tokens = 1,000`.
- **Token ID Mapping**:
  - `IDs 0..999`: `special_tokens[0..999]` (`28` assigned control/delimiter tokens below + `972` reserved `<SPECIAL_N>` placeholders at ranks `20..23`, `26..31`, `38..999`).
  - `IDs 1000..262143`: `vocab[0..261143]` (`token_id = 1000 + vocab_rank`), with `532,391` BPE merges.
- **Pre-Tokenizer Regex (`tokenizer.ggml.pre = "tekken-num3"`)**:
  ```regex
  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
  Unlike Tekken `v3`/`v7` (single-digit splitting), `v15` (`tekken-num3`) splits digit runs into **right-aligned 3-digit groups** (`"1234"` -> `"1"`, `"234"`; `"12345"` -> `"12"`, `"345"`; `"1048576"` -> `"1"`, `"048"`, `"576"`).

### 6.2 Complete Defined Special Token ID Table (`IDs 0..37`)

| Token ID | Exact `token_str` | `is_control` | Role in `nemochonk` (`v15`) |
| ---: | :--- | :---: | :--- |
| `0` | `<unk>` | `true` | Unknown token |
| `1` | `<s>` | `true` | Beginning of sequence (`BOS`, always prepended once) |
| `2` | `</s>` | `true` | End of assistant turn (`EOS` / stop token) |
| `3` | `[INST]` | `true` | User message open |
| `4` | `[/INST]` | `true` | User message close |
| `5` | `[AVAILABLE_TOOLS]` | `true` | Tool schema JSON array open |
| `6` | `[/AVAILABLE_TOOLS]` | `true` | Tool schema JSON array close |
| `7` | `[TOOL_RESULTS]` | `true` | Tool execution result open |
| `8` | `[/TOOL_RESULTS]` | `true` | Tool execution result close |
| `9` | `[TOOL_CALLS]` | `true` | Assistant tool call prefix (one per tool call) |
| `10` | `[IMG]` | `true` | Image patch placeholder (`vision_encoder.image_token_id`) |
| `11` | `<pad>` | `true` | Padding token |
| `12` | `[IMG_BREAK]` | `true` | Image row break (`vision_encoder.image_break_token_id`) |
| `13` | `[IMG_END]` | `true` | Image end (`vision_encoder.image_end_token_id`) |
| `14` | `[PREFIX]` | `true` | FIM prefix marker |
| `15` | `[MIDDLE]` | `true` | FIM middle marker |
| `16` | `[SUFFIX]` | `true` | FIM suffix marker |
| `17` | `[SYSTEM_PROMPT]` | `true` | System message open |
| `18` | `[/SYSTEM_PROMPT]` | `true` | System message close |
| `19` | `[TOOL_CONTENT]` | `true` | Legacy v11 tool content marker |
| `24` | `[AUDIO]` | `true` | Reserved audio placeholder |
| `25` | `[BEGIN_AUDIO]` | `true` | Reserved audio start |
| `32` | `[ARGS]` | `true` | Separator between tool `name` and JSON `arguments` |
| `33` | `[CALL_ID]` | `true` | Optional tool call ID separator (accepted by parser, omitted by v15 template) |
| `34` | `[THINK]` | `false` | Reasoning trace open delimiter (`MistralReasoningParser`; note `is_control = false`) |
| `35` | `[/THINK]` | `false` | Reasoning trace close delimiter (`MistralReasoningParser`; note `is_control = false`) |
| `36` | `[MODEL_SETTINGS]` | `true` | Per-request model settings JSON open |
| `37` | `[/MODEL_SETTINGS]` | `true` | Per-request model settings JSON close |

### 6.3 Exact `v15` Prompt Wire Format & `reasoning_effort` Override

Mistral's `tekken.json` `model_settings_builder` declares `reasoning_effort` enum `{"low", "high", "max"}` with **`default: "high"`** (note: `AtomicChat`'s embedded GGUF template in PR `#35028` defaulted to `"low"`, whereas Mistral's official `model_settings_builder` and PR `#35025` `mistralai-NemoChonk-Nano-95B-A7B-Preview.jinja` default to `"high"`). `xyntetik-runner` exposes `--reasoning-effort {low|high|max}` (default `high`) and per-request `"reasoning_effort"` in `runner serve`, always overriding `"low"` template defaults unless explicitly requested:

```text
<s>[SYSTEM_PROMPT]{system_text}[/SYSTEM_PROMPT][AVAILABLE_TOOLS]{tools_json}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]{user_1}[/INST][THINK]{thought_1}[/THINK]{answer_1}[TOOL_CALLS]{tool_name}[ARGS]{args_json}</s>[TOOL_RESULTS]{tool_output}[/TOOL_RESULTS][THINK]...
```

Exact formatting invariants:
- `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` and `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` are omitted when absent; `[MODEL_SETTINGS]{"reasoning_effort": "<level>"}[/MODEL_SETTINGS]` is **always** emitted immediately before the first turn, with exact single space after `":"` (`{"reasoning_effort": "high"}`).
- `[THINK]` (`34`) and `[/THINK]` (`35`) wrap reasoning chunks inside assistant messages; when streaming or returning completions, text between `[THINK]` and `[/THINK]` routes to `reasoning_content` / `reasoning` and never leaks raw markers into `content`.
- Assistant tool calls emit `[TOOL_CALLS]` (`9`) + `<function_name>` + `[ARGS]` (`32`) + `<compact_or_raw_json_object>` (default `{}` when empty), with `</s>` (`2`) closing the assistant turn.

### 6.4 Calibrated Sampler Order & Verifiable `Ed25519` MoE Receipt Invariant

1. **Sampler Order (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`)**:
   Compute FP32 logits $z \in \mathbb{R}^{262144}$ from `output.weight`. Prior to temperature scaling (or equivalently on unscaled softmax probabilities when $T = 1.0$, and **before** temperature division when $T \ne 1.0$ per Mistral calibration): compute $p_{\max} = \max_v \operatorname{softmax}(z)_v$, mask every token with $\operatorname{softmax}(z)_v < \text{min\_p} \cdot p_{\max}$ to $-\infty$, apply temperature scaling $z_v / T$, apply `top_p` nucleus filter, renormalize in FP32, and sample.
2. **Placement-Invariant MoE Dot Product (`Ed25519` Replay Receipts)**:
   Before dispatching a token's `768`-dim latent vector $z_{\text{in}}$ (and the `4096`-dim intermediate vector $\phi(W_{1,e} z_{\text{in}})$) to any routed expert $e \in \mathcal{T}$, quantize the activation vector once into a **single canonical block-32 buffer** (`Q8_1` or `MXFP8` `E4M3` + `UE8M0`, 32 elements/block). Both `sm_120` CUDA kernels (`exps_hot` and PCIe-streamed experts) and CPU `AVX2`/`AVX-512` workers (`exps_warm`, using `vpshufb` 16-byte `kvalues_mxfp4_i8` lookup + exact integer dot product per 32-element block scaled once by `d_w * d_x` in fixed block order `b = 0..B-1`) accumulate in the **identical fixed tree/linear block order**, and the 10 expert outputs sum in canonical router-rank order $k = 0..9$. Changing `--gpu-layers`, `exps_hot` capacity, or `--pcie-frac` therefore produces bit-identical logits, tokens, and `Ed25519` replay receipts.
