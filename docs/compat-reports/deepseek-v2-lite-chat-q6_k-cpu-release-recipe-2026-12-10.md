# DeepSeek-V2-Lite Chat Q6_K: the Linux CPU tier-smoke cell, made again under the release recipe (R8.34)

The cell `deepseek-v2-lite-chat-q6_k`, class `linux-x86_64-cuda`, backend `cpu`, moved with R8.34 (the attention
scale computed as a strict build computes it) under the release build. Its pin is now the reply below, made from
equal runs of that build.

**The binary.** `runner-linux-x86_64` from the `linux-compatibility-candidate` artifact of
`.github/workflows/linux-candidate.yml` ("Linux compatibility candidate"), built at commit
`51ecab93d32dff123679500eb72365368568c5af`; sha256 `6b2ae86acc7e71c5606506daa8ed6b359ba8936e9b72b34759f9b07a17d66a9a`.
Its `BUILD-INFO.txt`:

```
commit:     51ecab93d32dff123679500eb72365368568c5af
runner-os:  ubuntu-24.04
compiler:   gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
cflags:     -O3 -ffast-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter -march=x86-64-v3
```

That is the release recipe (`.github/workflows/release.yml` builds Linux on ubuntu-24.04 with these flags).

**The file.** `DeepSeek-V2-Lite-Chat.Q6_K.gguf` from `mradermacher/DeepSeek-V2-Lite-Chat-GGUF` at
`9ee9f1f8f39f673e1022e176d586aef4228f630d`, sha256 `3f634b8f08f4ef1039389e51989c77cce7f4ba22472f1493076c4f979dd417b9`.

**The host.** Linux x86-64, 24 logical CPUs (12 threads by default); an RTX 5060 Ti-class card. The cell serves with
`--gpu off`, as every CPU cell does.

**The runs**, `scripts/tier-smoke.py` with that binary, each giving the same reply, sha256
`eae8d81a354865063f6edb2a6e83c627b6c4b6d7f8c8749e5fac353dca7b294b` (185 bytes, 48 tokens, finish `length`):
1. the compare against the old pin `70827d50` (made by 1.21.0): a mismatch;
2. `--pin`, after the old pin was retired;
3. `--record`, with the card hidden (`--device-class linux-x86_64-cuda`);
4. `--record` again with the card visible, which is the roster cell's record.

**The base.** The same workflow's binary at the base, main `a1e476e9`, sha256
`25a5d42c7f859e8089e84927e0e7766987564054f7ece6c0ac066e309966eb2d` (the same compiler and flags), gives the old pin
`70827d50` on this cell. The move is this change's. The other seven Linux cells of the four R8.34 rows were run with
both binaries: six give their pins at the base and at the head. The seventh, DeepSeek-V2-Lite Chat Q8_0 on the CPU,
gives `cedb5bd6` at the base, at the head, at main and with the released 1.24.0 binary, against its pin `eae8d81a`
(made by 1.12.0). That pin is not the release build's bytes, and it is followed separately.

**Why this cell.** Its greedy reply sits near a tie: a last-bit difference of the compiler alone flips it (the same
source and flags give `70827d50` under gcc 13.3 and `eae8d81a` under gcc 15.2). R8.34 changes MLA's attention scale
by one last bit, and under the release compiler that flips the cell the same way.
