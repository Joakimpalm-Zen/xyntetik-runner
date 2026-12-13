- Add opt-in Metal text inference for Inkling 2 Mini and Qwen4 on macOS 15
  or later. Metal runs weight products and attention for both families,
  plus the DeltaNet recurrence for Qwen4. The Qwen4 route accepts split
  trunks and companion MTP heads. All four published Inkling 2 Mini
  files passed the macOS ARM64 chat smoke. See the [model roster](docs/model-support.md#overview)
  for validated files and the [support matrix](MANUAL.md#support-matrix) for limits.
