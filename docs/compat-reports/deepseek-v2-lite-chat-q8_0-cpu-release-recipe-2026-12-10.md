# DeepSeek-V2-Lite Chat Q8_0: the Linux CPU tier-smoke cell, made again under the release recipe (R6.147.3)

The cell `deepseek-v2-lite-chat-q8_0`, class `linux-x86_64-cuda`, backend `cpu`, had a committed pin (`eae8d81a`)
that came from a local build of `0676f263`, and no release ever gave it. Its pin is now `cedb5bd6`, made from equal
runs of the release-recipe build of main `68fe6894`.

**The binary.** `runner-linux-x86_64` from the `linux-compatibility-candidate` artifact of
`.github/workflows/linux-candidate.yml` ("Linux compatibility candidate"), built at commit
`68fe6894186f56acf06c1741f66fc3c682b47141`; sha256
`7ec04aeda394e7d703e68aa1a62af9a690fc481c55acfa01fe0372d03982a15f`. Its `BUILD-INFO.txt`:

```
commit:     68fe6894186f56acf06c1741f66fc3c682b47141
runner-os:  ubuntu-24.04
compiler:   gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
cflags:     -O3 -ffast-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter -march=x86-64-v3
```

That is the release recipe (`.github/workflows/release.yml` builds Linux on ubuntu-24.04 with these flags).

**The file.** `DeepSeek-V2-Lite-Chat.Q8_0.gguf` from `mradermacher/DeepSeek-V2-Lite-Chat-GGUF` at
`9ee9f1f8f39f673e1022e176d586aef4228f630d`, sha256
`78a1a180db56416782f71cd7e019ea3d7227cf11a918de9ca1d50f038caba0ec`.

**The host.** Linux x86-64, 24 logical CPUs (12 threads by default); an RTX 5060 Ti-class card. The cell serves with
`--gpu off`, as every CPU cell does.

**Classification against published releases.**
- `v1.12.0` (`runner-linux-x86_64`, sha256
  `5d648c8b79223b1df6647fce53a5c5ef96ee981ea74abc9fc3dcc473c902b36d`, tag commit `ffdacca7`): does not support
  `deepseek2` (`deepseek2` is absent from `--caps`). The old pin's `0676f263` was a pre-`v1.13.0` local AVX-512
  build (`-march=native`, 40 threads) made on `2026-11-04` while `src/runner.h` still carried `1.12.0`.
- `v1.13.0` (`runner-linux-x86_64`, sha256
  `9521cc3492c2ca1c1c2a3208ccec83410889fa87933426574f82f5b590ace344`, tag commit `d0b0672f`, gcc 13.3.0,
  `-march=x86-64-v3`): the first release supporting `deepseek2`. Two runs on this cell both gave
  `cedb5bd6c51ecd3bb00508d0cdd2a3a597daf376df178903db8bd59aec8505a1` (194 bytes, 48 tokens, finish `length`, fact
  `Mercury` found).
- `v1.24.0` (`runner-linux-x86_64`, sha256
  `16340f21080120af2674056f81fec73bb44aecf722fac6e2dd1cbbd5fa82b905`, tag commit `3dfd3222`): also gives
  `cedb5bd6c51ecd3bb00508d0cdd2a3a597daf376df178903db8bd59aec8505a1`.

No released Linux binary ever produced `eae8d81a`; the old pin was a local build's bytes, not a release binary's.

**The runs**, `scripts/tier-smoke.py` with the `68fe6894` release-recipe binary (`7ec04aed`), each giving the same
reply, sha256 `cedb5bd6c51ecd3bb00508d0cdd2a3a597daf376df178903db8bd59aec8505a1` (194 bytes, 48 tokens, finish
`length`, fact `Mercury` found):
1. compare against the old pin `eae8d81a` (card hidden, `--device-class linux-x86_64-cuda`): mismatch;
2. `--pin`, after retiring `eae8d81a` (card hidden, `--device-class linux-x86_64-cuda`);
3. compare against the new pin `cedb5bd6` (card hidden, `--device-class linux-x86_64-cuda`): match;
4. `--record` with the card visible (no `--device-class` override, recording `gpu_backend: "cuda"` / `NVIDIA GeForce RTX 5060 Ti`): match, writing the roster cell in `docs/model-tiers.json` and updating `docs/model-support.md`.
