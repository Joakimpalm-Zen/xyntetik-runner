#!/usr/bin/env python3
"""Compare four LoRA updates on CPU and Metal, then reload both adapters.

  python3 scripts/metal-train-smoke.py --model FILE --row ROW_ID

For a base GGUF, name the first part of a split set. Every part is checked.
For a LoRA companion, give its row ID, its base as --model and the published
adapter as --initial-adapter. Each arm starts from that adapter with a fresh
optimizer. Omit --row on generated fixtures. With --expect-refusal, check
both requests against the advertised reason.
For NemoChonk each reload requests all routed experts on the device.
A training report names which products ran on device and where the adapter served.
A pass with mixed placement means that both directions used Metal at every
step but some weights stayed on CPU. The decision head, optimizer and
other host work do not count as weight products. CPU agreement is a
regression check. The independent numerical anchors
for the individual products and gradients live in test_train_gpu.c and
test_lora_grad.c. This measures neither model quality nor training speed.
"""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from file_digest import sha256_file
from gguf_fixture import get_u32, read_header_typed

ROOT = Path(__file__).resolve().parents[1]
IDS = [21, 31, 41, 51, 61, 71, 81, 91]
COUNTS = re.compile(r"device: mm [0-9.]+s/(\d+) .*?mvt [0-9.]+s/(\d+)")


def require(ok, why):
    if not ok:
        raise SystemExit(why)


def run(cmd, profile=False):
    env = os.environ.copy()
    env.pop("RUNNER_TRAIN_GPU", None)
    if profile:
        env["RUNNER_TRAIN_PROF"] = "1"
    p = subprocess.run(cmd, capture_output=True, env=env, timeout=3600)
    err = p.stderr.decode("utf-8", "replace")
    require(p.returncode == 0, err[-2000:] or f"runner exited {p.returncode}")
    return p.stdout, err


def train(runner, model, base_sha, data, arm, *, initial, rank, kv_f32=False):
    adapter = data.parent / (arm + ".gguf")
    args = [runner, "train", data, "-m", model, "--steps", "4", "--ctx", "16",
            "--lora-rank", str(rank), "-s", "19", "--out", adapter]
    if initial:
        args.extend(["--lora", initial])
    if kv_f32:
        args.append("--train-kv-f32")
    if arm == "metal":
        args.append("--train-gpu")
    raw, err = run(args, profile=True)
    steps = [json.loads(line) for line in raw.splitlines() if line]
    require(len(steps) == 4 and all(0 < s["grad_norm_max"] < math.inf and
            0 <= s["loss"] < math.inf for s in steps), f"{arm}: invalid losses or gradients")
    rec = json.loads(Path(str(adapter) + ".train.json").read_bytes())
    require(rec["base"]["sha256"] == base_sha and rec["data"]["sha256"] == sha256_file(data)
            and rec["adapter"]["sha256"] == sha256_file(adapter), f"{arm}: digest mismatch")
    require(rec["steps"] == 4 and rec["lora_rank"] == rank and rec["seed"] == 19,
            f"{arm}: training recipe changed")
    if arm == "cpu":
        require(not rec.get("products", {}).get("tensors_on_device") and not COUNTS.search(err),
                "CPU baseline used device products")
    return [s["loss"] for s in steps], adapter, rec, COUNTS.findall(err)


def check_nemochonk_products(prod, counts):
    """Match the run totals to the forward and transpose counts from every window."""
    nc = prod.get("nemochonk", {})
    require(nc.get("adapter_deltas") == "cpu" and prod.get("tensors_on_cpu") == prod.get("cpu_bytes") == 0,
            "NemoChonk requires every selected base weight on Metal")
    for col, direction in enumerate(("forward", "transposed")):
        calls = 0
        for kind in (direction, "expert_" + direction):
            device = nc.get(kind + "_device_calls")
            require(type(device) is int and device > 0 and nc.get(kind + "_host_calls") == 0,
                    f"NemoChonk needs all {kind} products on Metal")
            calls += device
        require(sum(int(pair[col]) for pair in counts) == calls,
                f"NemoChonk {direction} receipt disagrees with profiled calls")
    return nc


def check_nemochonk_adapter(route, adapter, chunk):
    """Match the device counts to the saved factors and actual forward count."""
    with adapter.open("rb") as f:
        _, tensors, _ = read_header_typed(f)
    ranks = [dims[1] for name, dims, *_ in tensors if name.endswith(".weight.lora_a")]
    pairs = len(ranks)
    require(pairs > 0 and len(tensors) == pairs * 2, "invalid NemoChonk adapter")
    size = 4 * (sum(x * y for _, (x, y), *_ in tensors) + chunk * max(ranks))
    forwards = sum(path["forwards"] for path in route["paths"].values())
    match = re.search(r"\blora=dev:(\d+),host:(\d+),pairs:(\d+),bytes:(\d+)\b", route.get("backend_detail") or "")
    require(forwards > 0 and match and tuple(map(int, match.groups())) == (pairs * forwards, 0, pairs, size),
            "incomplete NemoChonk adapter placement or device calls")
    return pairs


def check_qwen4_adapter(route, adapter):
    """The host graph delegates the low-rank updates to Metal once per forward."""
    with adapter.open("rb") as f:
        _, tensors, _ = read_header_typed(f)
    pairs = sum(name.endswith(".weight.lora_a") for name, *_ in tensors)
    require(pairs > 0 and len(tensors) == pairs * 2, "invalid Qwen4 adapter")
    size = 4 * sum(x * y for _, (x, y), *_ in tensors)
    forwards = sum(path["forwards"] for path in route["paths"].values())
    detail = route.get("backend_detail") or ""
    match = re.search(r"\blora=dev:(\d+),host:(\d+),pairs:(\d+),bytes:(\d+),fail:(\d+)\b", detail)
    require(route["backend"] == "metal" and "metal-projections" in detail and forwards > 0 and match
            and tuple(map(int, match.groups())) == (pairs * forwards, 0, pairs, size, 0),
            "incomplete Qwen4 adapter placement or device calls")


def score(runner, model, ids, tokens, adapter, *, zero=False, layers=None, hot=None, qwen4=False):
    batch = 64
    cmd = [runner, "-m", model, "--gpu", str(layers) if layers else "auto", "--score", "5",
           "--score-ids", ids, "-c", "512", "-b", str(batch)]
    if hot is not None:
        cmd.extend(["--hot-experts", str(hot)])
    cmd.extend(["--lora", adapter])
    if zero:
        cmd.extend(["--lora-scale", "0"])
    raw, err = run(cmd)
    doc = json.loads(raw)
    lp = doc["logprobs"]
    require(doc["tokens"] == tokens and len(lp) == len(tokens) - 1
            and all(math.isfinite(x) and x <= 0 for x in lp), "invalid score output")
    backend = doc["score_route"]["backend"]
    if qwen4:
        check_qwen4_adapter(doc["score_route"], adapter)
    if layers or hot is not None:
        prefix = "score: route "
        routes = [json.loads(line[len(prefix):]) for line in err.splitlines() if line.startswith(prefix)]
        require(len(routes) == 1, "expected one detailed reload route")
        route = routes[0]
        require(backend == route["backend"] == "metal" and not route["fallback"]
                and route["gpu_layers"] == route["layers"] > 0 and not route["experts_on_host"],
                "explicit placement requires a full Metal reload")
        if hot is not None:
            require(route["moe_layers"] > 0 and route["moe_hot"] == hot * route["moe_layers"],
                    "NemoChonk requires every routed expert on Metal")
            require(route["backend_detail"] == doc["score_route"]["backend_detail"],
                    "inconsistent NemoChonk adapter route")
            check_nemochonk_adapter(route, adapter, batch)
    elif backend != "metal":
        require(backend == "cpu" and "adapter is not on the metal backend" in err,
                "unexpected fallback during scoring")
    return backend, lp, doc["score_route"].get("backend_detail") or ""


def gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def corpus_tokens(runner, model):
    """Use ordinary text when the fixed fixture IDs are reserved tokens."""
    raw, _ = run([runner, "-m", model, "--score", "5", "--gpu", "off", "-c", "512",
                  "--score-tokens", "16", "-f", ROOT / "tests" / "fixtures" / "gold-corpus-2k.txt"])
    doc = json.loads(raw)
    start = doc["n_special"]
    tokens = doc["tokens"][start:start + 8]
    require(len(tokens) == 8, "expected eight corpus tokens after the special prefix")
    return tokens


def write_data(tmp, tokens=IDS):
    data = tmp / "data.jsonl"
    data.write_text(json.dumps({"prompt_tokens": tokens[:3], "completion_tokens": tokens[3:]}) + "\n",
                    encoding="utf-8")
    return data


def verify(args, base_sha, tmp, architecture):
    tokens = corpus_tokens(args.runner, args.model) if args.corpus_tokens else IDS
    data = write_data(tmp, tokens)
    ids = tmp / "ids.json"
    ids.write_text(json.dumps(tokens), encoding="utf-8")
    runner, model = args.runner, args.model
    kv_f32 = architecture == "olmo2"
    initial, rank = args.initial_adapter, 8
    if initial:
        with initial.open("rb") as f:
            _, tensors, _ = read_header_typed(f)
        ranks = {dims[1] for name, dims, *_ in tensors if name.endswith(".weight.lora_a") and len(dims) == 2}
        require(len(ranks) == 1 and min(ranks) > 0, "expected a single positive adapter rank")
        rank = ranks.pop()
    cpu, ca, cr, _ = train(runner, model, base_sha, data, "cpu", initial=initial, rank=rank, kv_f32=kv_f32)
    metal, ma, mr, counts = train(runner, model, base_sha, data, "metal", initial=initial, rank=rank, kv_f32=kv_f32)
    require(mr["determinism"] == "gpu-within-tolerance", "unexpected replay class")
    prod = mr.get("products", {})
    require(prod.get("device") == "metal" and prod["tensors_on_device"] > 0
            and prod["device_bytes"] > 0 and len(counts) == 4 and all(int(f) > 0 and int(b) > 0 for f, b in counts),
            "missing Metal forward or backward products")
    details = {}
    if kv_f32:
        require(cr.get("kv_cache") == mr.get("kv_cache") == "f32",
                "OLMo training requires f32 KV rows in both receipts")
        details["kv_cache"] = "f32"
    if architecture == "inkling2_loop":
        ink = prod.get("inkling2", {})
        require(ink.get("route") == "reference", "missing Inkling 2 placement record")
        require(ink.get("failed_calls") == 0, "Inkling 2 recovered a failed Metal product")
        require(ink.get("expert_failed_calls") == 0 and ink.get("experts_device_off") is False,
                "Inkling 2 recovered a failed Metal product")
        require(ink.get("experts") == "device" and ink["expert_device_calls"] > 0
                and ink["expert_host_calls"] == 0 and ink["expert_uploads"] > 0
                and 0 <= ink["expert_evictions"] < ink["expert_uploads"]
                and 0 < ink["expert_device_bytes_peak"] <= ink["expert_device_bytes_cap"],
                "Inkling 2 expert products did not all run on Metal within the cache limit")
        require(0 <= ink["guard_host_outputs"] < ink["device_outputs"], "no retained Metal outputs")
        require(ink["matrices_on_device"] == prod["tensors_on_device"]
                and ink["expert_stacks_on_cpu"] + ink["matrices"] - ink["matrices_on_device"]
                == prod["tensors_on_cpu"], "inconsistent Inkling 2 product counts")
        require(cpu == metal and cr["adapter"]["sha256"] == mr["adapter"]["sha256"],
                "Inkling 2 requires byte-identical adapters and equal losses")
        details["inkling2"] = ink
    require(cr["build"] == mr["build"] and cr["kv_cache"] == mr["kv_cache"],
            "build or KV cache changed between runs")
    layers = args.reload_gpu_layers
    if layers:
        details["reload_gpu_layers"] = layers
    hot = None
    if architecture == "nemochonk":
        details["nemochonk"] = check_nemochonk_products(prod, counts)
        with model.open("rb") as f:
            kv, _, _ = read_header_typed(f)
        hot = get_u32(kv, "nemochonk.expert_count", 0)
        require(hot > 0, "missing NemoChonk expert count")
        details["reload_hot_experts"] = hot
    reload_options = dict(layers=layers, hot=hot, qwen4=architecture == "qwen4exp")
    cb, c, cpu_route = score(runner, model, ids, tokens, ca, **reload_options)
    mb, m, metal_route = score(runner, model, ids, tokens, ma, **reload_options)
    if architecture in ("inkling2_loop", "nemochonk", "qwen4exp"):
        # A Metal backbone alone cannot identify where the low-rank updates ran.
        # Inspect both live reloads. Inkling skips these products at scale zero.
        calls = []
        for backend, route in ((cb, cpu_route), (mb, metal_route)):
            match = re.search(r"\blora=dev:(\d+),host:(\d+)\b", route)
            require(backend == "metal" and match and int(match[1]) > 0 and int(match[2]) == 0,
                    f"{architecture} adapter deltas did not all run on Metal")
            calls.append(int(match[1]))
        require(calls[0] == calls[1], f"{architecture} adapter reload counts differ")
        details.update(adapter_device_calls=calls[0], adapter_host_calls=0)
    if architecture == "nemochonk":
        require(cpu == metal and cr["adapter"]["sha256"] == mr["adapter"]["sha256"] and c == m,
                "NemoChonk needs identical losses, adapter bytes and reloaded scores")
        details["adapter_device_pairs"] = int(re.search(r"\bpairs:(\d+)", metal_route)[1])
    if architecture == "qwen4exp":
        require(cpu_route == metal_route, "Qwen4 adapter reloads differed in placement")
        details["adapter_device_pairs"] = int(re.search(r"\bpairs:(\d+)", metal_route)[1])
        details["adapter_device_bytes"] = int(re.search(r"\bbytes:(\d+)", metal_route)[1])
    # Keep the adapter's load path, device and cache geometry in the control.
    # Plain deepseek2 inference uses absorbed MLA and changes scores even at zero delta.
    bb, base, _ = score(runner, model, ids, tokens, ma, zero=True, **reload_options)
    require(mb == cb == bb and gap(c, base) > 0 and gap(m, base) > 0,
            "adapter reload changed backend or had no effect")
    if initial:
        digest = args.initial_sha
        require(sha256_file(initial) == digest and all(
            rec.get("from_adapter", {}).get("sha256") == digest and rec["adapter"]["sha256"] != digest
            for rec in (cr, mr)), "training did not continue the supplied adapter")
        ib, before, _ = score(runner, model, ids, tokens, initial, **reload_options)
        effect = gap(before, base)
        update = min(gap(before, c), gap(before, m))
        require(ib == mb == "metal" and effect > 0 and update > 0, "missing initial adapter or training effect")
        details.update(initial_adapter_sha256=digest, initial_rank=rank, initial_adapter_effect=effect,
                       update_effect=update)
    delta = max(abs(a - b) / max(abs(a), 1e-6) for a, b in zip(cpu, metal))
    return dict(row=args.row, token_ids=tokens, status="pass" if delta <= 1e-4 else "mismatch",
                runner=mr["runner"], build=mr["build"], model_sha256=base_sha,
                adapter_sha256=mr["adapter"]["sha256"],
                cpu_adapter_sha256=cr["adapter"]["sha256"], device=prod["device"],
                weight_placement="mixed" if prod["tensors_on_cpu"] else "metal",
                tensors_on_device=prod["tensors_on_device"], tensors_on_cpu=prod["tensors_on_cpu"],
                min_mm_calls=min(int(f) for f, _ in counts), min_mvt_calls=min(int(b) for _, b in counts),
                loss_cpu=cpu, loss_metal=metal, max_relative_loss_delta=delta,
                adapter_backend=mb, adapter_effect=gap(m, base), adapter_score_delta=gap(c, m), **details)


def verify_refusal(args, sha, tmp, row):
    caps = json.loads(run([args.runner, "--info", "caps"])[0])
    require((caps.get("gpu") or {}).get("backend") == "metal", "expected a usable Metal device")
    info = json.loads(run([args.runner, "--info", "adapter", "-m", args.model])[0])
    training = info["training"]
    reason = training["reason"]
    require(training["supported"] is False and reason, "expected a training refusal")
    if row and row.get("lora"):
        recorded = row["lora"]["training"]
        require(recorded["supported"] is False and recorded["reason"] == reason,
                "refusal differs from the roster")
    data = write_data(tmp)
    requests = []
    for arm in ("cpu", "metal"):
        out = tmp / arm
        out.mkdir()
        cmd = [args.runner, "train", data, "-m", args.model, "--steps", "1",
               "--ctx", "16", "--out", out / "adapter.gguf"]
        if arm == "metal":
            cmd.append("--train-gpu")
        env = os.environ.copy()
        env.pop("RUNNER_TRAIN_GPU", None)
        p = subprocess.run(cmd, capture_output=True, env=env, timeout=3600)
        err = p.stderr.decode("utf-8", "replace")
        require(p.returncode > 0 and not p.stdout and not any(out.iterdir())
                and any(line.startswith("error:") and reason in line for line in err.splitlines()),
                f"{arm}: expected refusal without an adapter: {reason}")
        requests.append(arm)
    return dict(row=args.row, status="refused", runner=caps["version"],
                binary_sha256=sha256_file(args.runner), model_sha256=sha,
                refused_requests=requests, reason=reason)


def model_digests(model, row):
    """Hash the siblings Runner opens, including any symlinked sidecar."""
    first = sha256_file(model)
    if row:
        require(first == row["files"][0]["sha256"], "model sha256 differs from the roster")
    with model.open("rb") as f:
        kv, _, _ = read_header_typed(f)
    count = max(1, get_u32(kv, "split.count", 1))
    require(count <= 10000 and (not row or count == len(row["files"])),
            "invalid GGUF part count or part count differs from the roster")
    hashes = [first]
    if count > 1:
        suffix = f"-00001-of-{count:05d}.gguf"
        require(get_u32(kv, "split.no", -1) == 0 and model.name.endswith(suffix),
                "name the first part of a split GGUF")
        prefix = model.name[:-len(suffix)]
        for i in range(2, count + 1):
            part = model.with_name(f"{prefix}-{i:05d}-of-{count:05d}.gguf")
            require(part.is_file(), f"missing GGUF part {i}")
            hashes.append(sha256_file(part))
            if row:
                require(hashes[-1] == row["files"][i - 1]["sha256"],
                        f"GGUF part {i} sha256 differs from the roster")
    return hashes, kv["general.architecture"][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--initial-adapter", type=Path, help="continue this LoRA adapter on both backends")
    parser.add_argument("--row", help="check the file against docs/model-tiers.json")
    parser.add_argument("--runner", type=Path, default=ROOT / ("runner.exe" if os.name == "nt" else "runner"))
    parser.add_argument("--reload-gpu-layers", type=int, metavar="N",
                        help="request --gpu N for all adapter scores and require a full Metal reload")
    recipe = parser.add_mutually_exclusive_group()
    recipe.add_argument("--corpus-tokens", action="store_true",
                        help="train on the first eight text tokens from gold-corpus-2k")
    recipe.add_argument("--expect-refusal", action="store_true",
                        help="verify that CPU and Metal requests both refuse this architecture")
    args = parser.parse_args()
    if args.reload_gpu_layers is not None:
        require(args.reload_gpu_layers > 0 and not args.expect_refusal,
                "--reload-gpu-layers requires a positive count and a training run")
    args.runner = args.runner.resolve()
    row = None
    if args.initial_adapter:
        require(not args.expect_refusal, "an initial adapter requires a training run")
        args.initial_sha = sha256_file(args.initial_adapter)
    if args.row:
        rows = json.loads((ROOT / "docs/model-tiers.json").read_bytes())["rows"]
        row = next((r for r in rows if r["id"] == args.row), None)
        if args.initial_adapter:
            target = (row or {}).get("runs_with") or {}
            require(target.get("as") == "lora" and len(row["files"]) == 1, "expected a LoRA companion row")
            require(args.initial_sha == row["files"][0]["sha256"], "adapter sha256 differs from the roster")
            row = next((r for r in rows if r["id"] == target["row"]), None)
        require(row and not row.get("runs_with") and row.get("files"),
                "expected one standalone base model row")
    digests, architecture = model_digests(args.model, row)
    sha = digests[0]
    with tempfile.TemporaryDirectory() as tmp:
        if args.expect_refusal:
            report = verify_refusal(args, sha, Path(tmp), row)
        else:
            report = verify(args, sha, Path(tmp), architecture)
    if len(digests) > 1:
        report["part_sha256"] = digests
    report["date"] = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] != ("refused" if args.expect_refusal else "pass"))


if __name__ == "__main__":
    sys.exit(main())
