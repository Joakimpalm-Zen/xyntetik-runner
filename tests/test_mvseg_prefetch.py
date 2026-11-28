"""R4.48.48: the segment kernels of A0's expert stacks, k_mvseg_iq3_xxs (gate_up) and k_mvseg_nvfp4 (down), ask L2 for
their rows before they read them: `prefetch.global.L2` (PTX ISA 2.0, any sm_20+ target, inside the compute_75 module's
pinned .version 7.8). The embedded PTX (src/kernels_ptx.h, as make ptx writes it) is the record of what runs, so the
test reads it: both entries carry the instruction, and no other entry does (the prefetch is these two kernels' alone).
A prefetch moves no value; gate (k) of make test-inkling2-cuda holds the two kernels' sums to the per-expert launches
bit for bit, A0's IQ3_XXS + NVFP4 stacks at the real widths included.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ptx_entry_compare", ROOT / "scripts" / "ptx-entry-compare.py")
pec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pec)

WANT = {"k_mvseg_iq3_xxs", "k_mvseg_nvfp4"}


def _entries():
    entries, _ = pec.split_entries(pec.embedded_text(ROOT / "src" / "kernels_ptx.h"))
    return dict(entries)


def test_the_segment_kernels_of_a0s_stacks_prefetch_their_rows_to_l2():
    e = _entries()
    for name in sorted(WANT):
        assert name in e, f"{name} is not in src/kernels_ptx.h"
        assert "prefetch.global.L2" in e[name], f"{name} carries no prefetch.global.L2"


def test_no_other_kernel_prefetches():
    others = sorted(n for n, body in _entries().items() if n not in WANT and "prefetch.global.L2" in body)
    assert not others, f"prefetch.global.L2 outside {sorted(WANT)}: {others}"
