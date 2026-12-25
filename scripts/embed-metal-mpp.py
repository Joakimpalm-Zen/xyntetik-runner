#!/usr/bin/env python3
"""Embed src/kernels_mpp.metal (Metal 4 MPP TensorOps library) into src/kernels_metal_mpp.h.

The same form as scripts/embed-metal.py: a C string literal and the source's SHA-256, so a test can prove the binary
carries the current kernels. EMBED_OUT redirects the output (scripts/check-generated.py's drift check).
"""
import hashlib
import os

src = os.path.join(os.path.dirname(__file__), "..", "src", "kernels_mpp.metal")
dst = os.environ.get("EMBED_OUT") or os.path.join(os.path.dirname(__file__), "..", "src", "kernels_metal_mpp.h")

with open(src, encoding="utf-8") as f:
    text = f.read()          # text mode: CRLF is normalised, so the hash is the same on every checkout
lines = text.splitlines(keepends=True)
sha = hashlib.sha256(text.encode("utf-8")).hexdigest()

out = ["// Generated from kernels_mpp.metal by scripts/embed-metal-mpp.py — do not edit.",
       "static const char *k_metal_mpp_src ="]
for ln in lines:
    esc = ln.replace("\\", "\\\\").replace('"', '\\"')
    esc = esc.replace("\n", "\\n")
    out.append(f'    "{esc}"')
out.append(";")
out.append("// SHA-256 of kernels_mpp.metal as embedded above.")
out.append(f'static const char *k_metal_mpp_sha = "{sha}";')

with open(dst, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(out) + "\n")
print(f"wrote {dst}")
