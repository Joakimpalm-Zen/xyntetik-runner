- **A `qwen4exp` file whose rope dimension exceeds its indexer key length is refused by name at load and in `--info fit` (R22).**
  It would otherwise index past the indexer's buffer. No published file has that shape.
