- `--prune-experts` now quantizes kept rows in rank-3 expert banks across
  the workers selected by `-t N`. The output GGUF is byte-identical to a
  single-threaded rewrite.
