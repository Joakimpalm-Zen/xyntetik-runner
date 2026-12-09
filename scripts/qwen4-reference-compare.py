#!/usr/bin/env python3
"""Compare two completed Qwen4 reference runs made under the same settings.

Accept bit identity or a small difference after the first chunk. The first
changed trace layer must have numeric evidence within 2e-6 for cutoff gaps
and two ULPs for kept scores. The remaining rows must have mean pooled KLD
at most 0.02 and at least 95% top-1 agreement.

Rows and layers in the JSON are zero-based. ULP distances refer to the
stored values. Pooled KLD normalizes both rows and uses the intersection of
their top lists, with all remaining probability in a single bucket.
"""

import argparse
import json
from pathlib import Path

import numpy as np


TOP_FILES = ("top-ids.i32", "top-logprobs.f32", "tail-logmass.f32")
REQUIRED_SETTINGS = ("threads", "dtype_mode", "torch_version", "transformers_commit",
                     "torch_cpu_capability", "dispatch_environment")


def row_layout(run, meta):
    layout = {
        "top-ids.i32": ("i4", meta["top_k"], None),
        "top-logprobs.f32": ("f4", meta["top_k"], None),
        "tail-logmass.f32": ("f4", 1, None),
    }
    for layer in meta["trace_layers"]["routed-experts"]:
        layout[f"experts-{layer:02}.i32"] = ("i4", meta["experts_per_row"], layer)
        layout[f"expert-gap-{layer:02}.f32"] = ("f4", 1, layer)
    for layer in meta["trace_layers"]["selected-groups"]:
        layout[f"groups-{layer:02}.i32"] = ("i4", meta["selected_groups_per_row"], layer)
        layout[f"group-gap-{layer:02}.f32"] = ("f4", 1, layer)
        kept = f"group-kept-{layer:02}.f32"
        if kept in meta["files"] or (run / kept).exists():
            layout[kept] = ("f4", 1, layer)
    for name, kind in (("logits.f32", "f4"), ("logits.bf16", "u2")):
        if name in meta["files"] or (run / name).exists():
            layout[name] = (kind, meta["vocab_size"], None)
    return layout


def rows(path, kind, shape):
    dtype = np.dtype("<" + kind)
    if min(shape) <= 0 or path.stat().st_size != shape[0] * shape[1] * dtype.itemsize:
        raise ValueError(f"{path}: unexpected row file size")
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


def first_difference(name, a, b, layer):
    uint = np.dtype(f"<u{a.itemsize}")
    av, bv = a.view(uint), b.view(uint)
    # Compare exact bits, including masked NaNs. Bound scratch for dense logits.
    block = max(1, (4 << 20) // (a.shape[1] * a.itemsize))
    for start in range(0, len(a), block):
        different = av[start:start + block] != bv[start:start + block]
        if not different.any():
            continue
        row, column = (int(i) for i in np.unravel_index(different.argmax(), different.shape))
        row += start
        result = {"file": name, "row": row, "layer": layer, "column": column}
        left, right = a[row, column], b[row, column]
        if name.endswith(".bf16"):
            left, right = (np.array(int(bits) << 16, dtype="<u4").view("<f4") for bits in (left, right))
        if name.endswith((".f32", ".bf16")):
            if np.isfinite(left) and np.isfinite(right):
                sign = 1 << (8 * a.itemsize - 1)

                def ordered(bits):
                    bits = int(bits)
                    return sign - (bits ^ sign) if bits & sign else sign + bits

                result.update(left=float(left), right=float(right), abs_delta=abs(float(left) - float(right)),
                              ulps=abs(ordered(av[row, column]) - ordered(bv[row, column])))
            else:
                result.update(left=str(left), right=str(right), abs_delta=None, ulps=None)
        else:
            result.update(left=int(left), right=int(right))
        return result
    return None


def spread(a, b, start):
    """Normalize each row and pool all mass outside the two top lists' intersection."""
    ids, lp, tail = TOP_FILES
    kl, disagreements = 0.0, 0
    max_kl, max_row = -float("inf"), start
    for row in range(start, len(a[ids])):
        ai, bi = a[ids][row], b[ids][row]
        _, ia, ib = np.intersect1d(ai, bi, assume_unique=True, return_indices=True)
        disagreements += int(ai[0] != bi[0])
        pools = []
        for side, kept in ((a, ia), (b, ib)):
            logs = side[lp][row].astype(np.float64)
            rest = np.ones(logs.shape, dtype=bool)
            rest[kept] = False
            other = np.logaddexp.reduce(logs[rest], initial=float(side[tail][row, 0]))
            pool = np.append(logs[kept], other)
            pools.append(pool - np.logaddexp.reduce(pool))
        p, q = pools
        nonzero = np.isfinite(p)
        row_kl = float(np.sum(np.exp(p[nonzero]) * (p[nonzero] - q[nonzero])))
        kl += row_kl
        if row_kl > max_kl:
            max_kl, max_row = row_kl, row
    count = len(a[ids]) - start
    return {"rows": count, "mean_pooled_kld_left_to_right": kl / count if np.isfinite(kl) else None,
            "max_pooled_kld_left_to_right": max_kl if np.isfinite(max_kl) else None,
            "max_pooled_kld_row": max_row, "top1_agreement": (count - disagreements) / count,
            "top1_disagreements": disagreements}


def compare(left, right):
    a_meta, b_meta = (json.loads((run / "reference.json").read_text()) for run in (left, right))
    for key in REQUIRED_SETTINGS:
        if a_meta.get(key) is None or b_meta.get(key) is None:
            raise ValueError(f"run sidecar missing {key}")
        if a_meta[key] != b_meta[key]:
            raise ValueError(f"run sidecars disagree on {key}")
    for key in ("schema", "input_sha256", "checkpoint_manifest_sha256", "config_sha256", "positions",
                "chunk_length", "vocab_size", "top_k", "logits_dtype", "experts_per_row",
                "selected_groups_per_row", "trace_layers", "top_row_normalisation"):
        if a_meta.get(key) != b_meta.get(key):
            raise ValueError(f"run sidecars disagree on {key}")
    layout = row_layout(left, a_meta)
    if layout != row_layout(right, b_meta):
        raise ValueError("runs have different row file layouts")
    a, b = {}, {}
    differences = []
    for name, (kind, width, layer) in layout.items():
        shape = (a_meta["positions"], width)
        left_rows, right_rows = rows(left / name, kind, shape), rows(right / name, kind, shape)
        delta = first_difference(name, left_rows, right_rows, layer)
        if delta is not None:
            differences.append(delta)
        if name in TOP_FILES:
            a[name], b[name] = left_rows, right_rows
    if not differences:
        return {"result": "bit_identical", "first_chunk_bit_identical": True, "files_compared": len(layout)}

    first_row = min(d["row"] for d in differences)
    initial = [d for d in differences if d["row"] == first_row]
    layers = [d["layer"] for d in initial if d["layer"] is not None]
    first_layer = min(layers, default=None)
    cutoff = [d for d in initial if d["layer"] is not None and d["layer"] == first_layer and "ulps" in d]
    # Both gaps are subtractions. Their absolute change is in score units.
    small = bool(cutoff) and all(d["ulps"] is not None and (
        d["abs_delta"] <= 2e-6 if d["file"].startswith(("expert-gap-", "group-gap-")) else d["ulps"] <= 2
    ) for d in cutoff)
    first_chunk = first_row >= min(a_meta["chunk_length"], a_meta["positions"])
    stats = spread(a, b, first_row)
    mean_kld = stats["mean_pooled_kld_left_to_right"]
    accepted = first_chunk and small and mean_kld is not None and mean_kld <= 2e-2 and stats["top1_agreement"] >= .95
    first = {"row": first_row, "layer": first_layer, "files": initial}
    if first_layer is None:
        first["note"] = "No trace witnesses the first difference."
    return {
        "result": "within_registered_spread" if accepted else "review",
        "files_compared": len(layout),
        "first_chunk_bit_identical": first_chunk,
        "first_difference": first,
        "first_difference_within_last_bit_rule": small,
        "from_first_difference": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="reference directory for the left side of KLD")
    parser.add_argument("right", type=Path, help="second reference directory")
    args = parser.parse_args()
    try:
        report = compare(args.left, args.right)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    return int(report["result"] == "review")


if __name__ == "__main__":
    raise SystemExit(main())
