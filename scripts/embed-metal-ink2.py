#!/usr/bin/env python3
"""Embed src/kernels_ink2.metal (Inkling 2's Metal library, R4.48.71) into src/kernels_metal_ink2.h.

The same form as scripts/embed-metal.py: a C string literal and the source's SHA-256, so a test can prove the binary
carries the current kernels. EMBED_OUT redirects the output (scripts/check-generated.py's drift check).
"""
import hashlib
import os

src = os.path.join(os.path.dirname(__file__), "..", "src", "kernels_ink2.metal")
dst = os.environ.get("EMBED_OUT") or os.path.join(os.path.dirname(__file__), "..", "src", "kernels_metal_ink2.h")

with open(src, encoding="utf-8") as f:
    text = f.read()          # text mode: CRLF is normalised, so the hash is the same on every checkout
lines = text.split("\n")
sha = hashlib.sha256(text.encode("utf-8")).hexdigest()

out = ["// Generated from kernels_ink2.metal by scripts/embed-metal-ink2.py — do not edit.",
       "static const char *k_metal_ink2_src ="]
for ln in lines:
    esc = ln.replace("\\", "\\\\").replace('"', '\\"')
    out.append(f'    "{esc}\\n"')
out.append(";")
out.append("// SHA-256 of kernels_ink2.metal as embedded above.")
out.append(f'static const char *k_metal_ink2_sha = "{sha}";')

with open(dst, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(out) + "\n")
print(f"wrote {dst}")
