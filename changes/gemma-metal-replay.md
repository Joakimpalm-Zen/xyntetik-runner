- **Known issue on Metal with Gemma 4 E-series Q4_0 and LoRA.**
  On a synthetic model, the standard 96-token check passed, but the
  extended 248-token replay test failed in all five runs. A key-cache
  value differed by 81 ULP before storage, above the 64 ULP limit
  measured at the row maximum.
  Both values rounded to the same FP16 value. The test stopped before
  comparing the final replay logits. In separate CPU and Metal checks
  with the same adapter, the top token matched at all 247 positions
  and the 23-token greedy continuation was byte-identical.
