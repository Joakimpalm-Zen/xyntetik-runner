#!/usr/bin/env python3
"""Verify one Qwen4-family file (qwen4exp: Qwen4-35B-A3B exports, Qwen3.8-Flash-Next) on Metal's products route.

  python3 scripts/qwen4-metal-check.py --model FILE [--row ROW] [--prompt-file TEXT] [--context N]
      [--mtp | --mtp-file HEAD] [--score-ref MANIFEST] [--lora ADAPTER] [--train] --out RECORD.json
  python3 scripts/qwen4-metal-check.py --self-test

For a split set, name the first part. Every Metal arm asks for the route explicitly (RUNNER_QWEN4_METAL=1: Flash
Next's default stays the CPU); every CPU arm runs --gpu off. Every score run, on either backend, must return a full
document (one finite log-probability and one argmax per scored position, every token) and must have taken its mode's
path: solo, one row a forward; chunked (RUNNER_SCORE_CHUNKED=1), the batched keep path with more than one row a
forward and no solo forward. Every Metal score run must start the route, run products, attention and the DeltaNet
recurrence on the device and leave none of that work to the host (host_projections and host_qwen4_attention 0, which
this runner must report). CPU-order runs compute DeltaNet gates and attention softmax on the host. Each has a separate counter
and must agree with the requested mode. The checks, each recorded with its measurements:

  binding    the file's parts (every part of a split set, as runner opens them) hashed; with --row, their count,
             order, bytes and digests are docs/model-tiers.json's for that row, and the first part's name. A later
             part may be runner's numbered name for a file the row names otherwise; the record keeps both names
  provenance the runner's own account of its build (a short server run's /v1/runner/provenance): its commit, a clean
             tree (--allow-dirty-build records a dirty one instead of failing), and its binary digest against the
             binary's bytes
  route      both Metal score runs (solo and chunked): the device work above, on the device alone
  score      the four score runs' documents and paths, and Metal against the CPU in each mode: the same tokens, the
             largest and mean |difference| of the log-probabilities within --max-delta and --mean-delta, argmax
             agreement at least --min-argmax-agreement
  fit        --info fit's qwen4_metal_workspace_bytes against what the load allocates (RUNNER_DEBUG_VRAM), at one
             and at two slots
  reference  with --score-ref, both backends against the manifest's rows (Metal on the device alone): rows, mean
             and largest KL, top-1, margin>0.5 top-1, digests; --ref-mean-kld and --ref-margin-top1 are the bars.
             This is the fidelity headline: CPU agreement is a regression bound, the publisher's rows the anchor
  offload    --cpu-moe: the experts named on the host and their products counted there, while products, attention
             and the recurrence still run on the device; the score within bounds of the CPU's
  draft      with --mtp or --mtp-file: greedy text with drafts equals the text without; the head ran, its products
             and attention on the device, none on the host, no run failed
  adapter    with --lora: --info adapter names Metal; the adapted Metal run applied its deltas on the device and none
             on the host (backend_detail's lora=dev:N,host:0,...,fail:0), with the route's device work; its score
             within bounds of the CPU's
  training   with --train: scripts/metal-train-smoke.py, every weight on the device, the CPU's adapter bytes and
             losses exactly

The record holds counts, digests, deltas, and the gate's and each command's arguments with every path reduced to its
file name: no device name, host name or path. Exit 0 when every check that ran passed.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = "Qwen4 Metal projections active"
WORKSPACE = re.compile(r"Qwen4 Metal workspace: (\d+) bytes per slot")
HEAD = re.compile(r"mtp-head: Qwen4 products route: (\d+) runs, (\d+) failed; projections (\d+) on Metal, (\d+) on "
                  r"the host; block attention (\d+) on Metal, (\d+) on the host")
SPEC = re.compile(r"^spec: (\d+) rounds, (\d+) drafted, (\d+) accepted", re.M)
LORA = re.compile(r"lora=dev:(\d+),host:(\d+),pairs:(\d+),bytes:(\d+),fail:(\d+)")
SPLIT = re.compile(r"-00001-of-(\d{5})\.gguf$")
# the caller's environment, less what the arms decide themselves
OWNED = ("RUNNER_QWEN4_METAL", "RUNNER_QWEN4_METAL_CPU_ORDER", "RUNNER_SCORE_CHUNKED", "RUNNER_DEBUG_VRAM", "RUNNER_DEBUG_ROUTE", "RUNNER_MTP_DUMP")
DEVICE_WORK = ("metal_projections", "metal_qwen4_attention", "metal_qwen4_deltanet")
# an absolute path where a token starts (the text's start, or after a space or a separator), a drive letter included
ABSOLUTE = re.compile(r"(?:^|(?<=[\s=:,'\"]))(?:[A-Za-z]:)?[\\/][^\s'\",:;=]+")
TOKEN = re.compile(r"[^\s'\",:;=]+")


def scrub(text):
    """A string with every absolute path, and every relative one that names an existing file, reduced to its file
    name: records carry no paths."""
    text = ABSOLUTE.sub(lambda m: re.split(r"[\\/]", m.group(0))[-1], str(text))   # either separator
    return TOKEN.sub(lambda m: Path(m.group(0)).name if "/" in m.group(0) and Path(m.group(0)).exists()
                     else m.group(0), text)


class CheckFailed(Exception):
    def __init__(self, why, cmd=None):
        super().__init__(why)
        self.cmd = cmd


def kernels(route):
    k = (route or {}).get("kernels") or {}
    fields = (*DEVICE_WORK, "host_projections", "host_qwen4_attention", "host_qwen4_dn_gates",
              "metal_qwen4_attention_exact", "host_qwen4_attn_softmax", "host_qwen4_attn_softmax_qsa")
    return {key: k.get(key) for key in fields}


def document_problems(doc):
    """A score document must cover every scored position: one finite log-probability and one argmax each."""
    problems = []
    n = doc.get("n_scored")
    logprobs, argmax, tokens = doc.get("logprobs"), doc.get("argmax"), doc.get("tokens")
    if type(n) is not int or n <= 0:
        problems.append("no scored positions")
    elif type(doc.get("n_tokens")) is not int or doc["n_tokens"] != n + 1:
        problems.append("expected one score per next-token transition")
    if not isinstance(logprobs, list) or len(logprobs) != n:
        problems.append("the log-probabilities do not cover every scored position")
    elif not all(type(v) in (int, float) and math.isfinite(v) for v in logprobs):
        problems.append("a log-probability is not finite")
    if not isinstance(argmax, list) or len(argmax) != n:
        problems.append("the argmax does not cover every scored position")
    if not isinstance(tokens, list) or len(tokens) != doc.get("n_tokens"):
        problems.append("the tokens do not match n_tokens")
    for field in ("tokens", "argmax"):
        ids = doc.get(field)
        if isinstance(ids, list) and any(type(i) is not int or i < 0 for i in ids):
            problems.append(f"{field} contains an invalid token ID")
    return problems


def mode_problems(route, chunked):
    """Solo: the solo path alone, one row a forward. Chunked: no solo forward, and more than one row a forward."""
    paths = (route or {}).get("paths") or {}
    rows = [p.get("rows_max", 0) for p in paths.values()]
    if chunked:
        ok = bool(paths) and "solo" not in paths and max(rows) > 1
    else:
        ok = set(paths) == {"solo"} and paths["solo"].get("rows_max") == 1 and paths["solo"].get("forwards", 0) > 0
    return [] if ok else [f"the {'chunked' if chunked else 'solo'} run took the paths {json.dumps(paths)}"]


def device_problems(route, err, host=False, ordered=False):
    """A Metal run: the route started, its device work ran, and the host's share is zero (or, host=True, not)."""
    k = kernels(route)
    problems = [] if ACTIVE in err else ["the route did not start"]
    if (route or {}).get("backend") != "metal":
        problems.append(f"the backend was {(route or {}).get('backend')}")
    problems += [f"no {key}" for key in DEVICE_WORK if not (k[key] or 0) > 0]
    exact, softmax, sparse = (k["metal_qwen4_attention_exact"], k["host_qwen4_attn_softmax"],
                              k["host_qwen4_attn_softmax_qsa"])
    if ordered:
        if (not all(type(v) is int for v in (exact, softmax, sparse)) or
                exact != k["metal_qwen4_attention"] or not 0 < exact <= softmax or not 0 <= sparse <= softmax):
            problems.append("CPU-order attention requires device tiles and separate host softmax counts")
    elif any(v is not None and v != 0 for v in (exact, softmax, sparse)):
        problems.append("unexpected CPU-order attention on the default route")
    gates = k["host_qwen4_dn_gates"]
    if type(gates) is not int or gates < 0 or (gates > 0) != ordered:
        problems.append(f"host_qwen4_dn_gates {gates} for CPU order {ordered}")
    if k["host_projections"] is None or k["host_qwen4_attention"] is None:
        problems.append("this runner does not report the route's host share")
    else:
        if host != (k["host_projections"] > 0):
            problems.append(f"host_projections {k['host_projections']}")
        if k["host_qwen4_attention"] != 0:
            problems.append(f"host_qwen4_attention {k['host_qwen4_attention']}")
    return problems


def cpu_problems(route):
    k = kernels(route)
    problems = [] if (route or {}).get("backend") == "cpu" else [f"the backend was {(route or {}).get('backend')}"]
    return problems + ([f"{key} on a CPU run" for key in DEVICE_WORK if k[key]])


def compare(metal, cpu):
    """Metal's document against the CPU's, position for position; None where either is incomplete."""
    if document_problems(metal) or document_problems(cpu):
        return None
    if metal["tokens"] != cpu["tokens"] or metal["n_scored"] != cpu["n_scored"]:
        return {"same_tokens": False}
    # document_problems has held both to n_scored entries: the pairs below cover every position
    deltas = [abs(a - b) for a, b in zip(metal["logprobs"], cpu["logprobs"])]
    agree = [a == b for a, b in zip(metal["argmax"], cpu["argmax"])]
    return {"same_tokens": True, "positions": len(deltas), "max_delta": max(deltas), "mean_delta": sum(deltas) / len(deltas),
            "argmax_agreement": sum(agree) / len(agree),
            "sum_logprob_metal": sum(metal["logprobs"]), "sum_logprob_cpu": sum(cpu["logprobs"])}


def within(c, bounds):
    return (c is not None and c.get("same_tokens") and c["max_delta"] <= bounds["max_delta"]
            and c["mean_delta"] <= bounds["mean_delta"] and c["argmax_agreement"] >= bounds["min_argmax_agreement"])


def model_parts(model):
    """The parts of a split set (its first part named), or the one file."""
    m = SPLIT.search(model.name)
    if not m:
        return [model]
    count = int(m.group(1))
    stem = model.name[:m.start()]
    return [model.with_name(f"{stem}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


class Gate:
    def __init__(self, args):
        self.args = args
        self.env = dict(item.split("=", 1) for item in args.env)
        self.base = {k: v for k, v in os.environ.items() if k not in OWNED}
        self.base.update(self.env)
        self.ordered = self.env.get("RUNNER_QWEN4_METAL_CPU_ORDER") in ("1", "check")
        self.bounds = {"max_delta": args.max_delta, "mean_delta": args.mean_delta,
                       "min_argmax_agreement": args.min_argmax_agreement}
        self.checks = {}
        self.cache = {}

    def run(self, argv, metal, extra_env=None, timeout=None):
        env = dict(self.base)
        if metal:
            env["RUNNER_QWEN4_METAL"] = "1"
        env.update(extra_env or {})
        env.update(self.env)   # an explicit --env setting wins over the arm's own (a negative test can turn things off)
        cmd = [str(self.args.runner), "-m", str(self.args.model), *map(str, argv)]
        if not metal:
            cmd += ["--gpu", "off"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=timeout or self.args.timeout, env=env)
        return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace"), cmd

    @staticmethod
    def shown(cmd):
        return [scrub(a) for a in cmd[1:]]

    def text(self):
        a = self.args
        return ["-f", a.prompt_file] if a.prompt_file else ["-p", a.prompt]

    def common(self):
        a = self.args
        out = ["-c", a.context, "-t", a.threads] + (["-b", a.batch] if a.batch else [])
        return [str(x) for x in out]

    def score(self, metal, chunked=False, extra=(), extra_env=None):
        """One score run: its document, route record, problems (document and path) and command. Cached by its
        arguments, so arms share the runs they have in common."""
        key = (metal, chunked, tuple(map(str, extra)), tuple(sorted((extra_env or {}).items())))
        if key in self.cache:
            return self.cache[key]
        env = dict(extra_env or {})
        if chunked:
            env["RUNNER_SCORE_CHUNKED"] = "1"
        rc, out, err, cmd = self.run(["--score", *self.text(), *self.common(), *extra], metal, env)
        if rc != 0:
            raise CheckFailed(f"{'Metal' if metal else 'CPU'} --score exited {rc}", self.shown(cmd))
        doc = json.loads(out)
        route = next((json.loads(line[len("score: route "):]) for line in err.splitlines()
                      if line.startswith("score: route ")), None)
        problems = document_problems(doc) + mode_problems(route, chunked)
        self.cache[key] = (doc, route, err, cmd, problems)
        return self.cache[key]

    def record(self, name, problems, **values):
        self.checks[name] = {"pass": not problems, "problems": problems, **values}


def binding(model, row):
    """(problems, files): the parts runner opens, each hashed, held to a docs/model-tiers.json row (None: no row).

    Runner opens the named first part and its numbered siblings, a link followed to the bytes it reads, so those are
    what is hashed. The first part is the one file the caller names: it goes by the row's name as well as its digest.
    A later part goes by position, bytes and digest: its numbered name may be a local name for a file the publisher
    ships under another (Qwen4-35B-A3B GSQ-RCO's second part is ngram/Qwen4-35B-A3B-ngram-BF16.gguf), and the record
    then carries the row's name beside it. The count and the order are the row's."""
    parts = model_parts(model)
    if not parts:
        return ["a split set must have a positive part count"], []
    files = [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for p in parts if p.is_file()]
    problems = [] if len(files) == len(parts) else [f"{len(parts) - len(files)} of {len(parts)} parts are missing"]
    if row is None:
        return problems, files
    want = row.get("files") or []
    head = "the parts' names or digests are not the row's"
    if len(want) != len(parts):
        problems.append(f"{head}: the row lists {len(want)} parts, the set has {len(parts)}")
        return problems, files
    if len(files) != len(parts):
        return problems, files
    if files[0]["name"] != want[0].get("name"):
        problems.append(f"{head}: the first part is {files[0]['name']}, the row's is {want[0].get('name')}")
    digests = [f["sha256"] for f in want]
    if sorted(digests) == sorted(f["sha256"] for f in files) and digests != [f["sha256"] for f in files]:
        problems.append(f"{head}: the parts are the row's files in another order")
    else:
        for i, (got, w) in enumerate(zip(files, want), 1):
            if got["sha256"] != w.get("sha256"):
                problems.append(f"{head}: part {i} ({got['name']}) is not the row's {w.get('name')}: its digest "
                                f"differs")
    for i, (got, w) in enumerate(zip(files, want), 1):
        if got["bytes"] != w.get("bytes"):
            problems.append(f"{head}: part {i} has {got['bytes']} bytes, the row's {w.get('bytes')}")
        if i > 1 and got["name"] != w.get("name"):
            got["row_name"] = w.get("name")
    return problems, files


def check_binding(g):
    row = None
    problems = []
    if g.args.row:
        rows = json.loads((ROOT / "docs/model-tiers.json").read_text())["rows"]
        row = next((r for r in rows if r.get("id") == g.args.row), None)
        if row is None:
            problems.append(f"docs/model-tiers.json has no row {g.args.row}")
    found, files = binding(g.args.model, row)
    g.record("binding", problems + found, row=g.args.row, files=files)


def check_provenance(g):
    """The runner's own account of its build, from a short server run (no model work: --gpu off)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(g.base)
    cmd = [str(g.args.runner), "-m", str(g.args.model), "--serve", "--port", str(port), "-c", "128", "-t", "1",
           "--gpu", "off"]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    doc = None
    try:
        deadline = time.monotonic() + g.args.timeout
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/runner/provenance", timeout=5) as r:
                    doc = json.load(r)
                break
            except OSError:
                time.sleep(0.2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if doc is None:
        raise CheckFailed("the runner's provenance endpoint did not answer", g.shown(cmd))
    build = doc.get("build") or {}
    keep = {k: build.get(k) for k in ("commit", "dirty", "binary_sha256", "compiler", "os", "arch", "flavor")}
    binary = sha256(g.args.runner)
    problems = []
    if not keep["commit"]:
        problems.append("the build names no commit")
    if keep["dirty"] is not False and not g.args.allow_dirty_build:
        problems.append("the build's tree was not clean")
    if keep["binary_sha256"] != binary:
        problems.append("the runner's binary is not the one it reports")
    g.record("provenance", problems, version=doc.get("version"), build=keep, binary_sha256=binary,
             dirty_allowed=g.args.allow_dirty_build)


def check_route_and_score(g):
    """The four score runs: Metal and the CPU, solo and chunked. route: the Metal runs' device work, on the device
    alone. score: every run's document and path, the CPU runs on the CPU, Metal against the CPU in each mode."""
    runs = {(m, c): g.score(m, c, extra_env={"RUNNER_DEBUG_VRAM": "1"} if m and not c else None)
            for m in (True, False) for c in (False, True)}
    route_problems, score_problems, arms = [], [], []
    for (m, c), (doc, route, err, cmd, problems) in runs.items():
        label = f"{'metal' if m else 'cpu'}-{'chunked' if c else 'solo'}"
        arms.append({"label": label, "paths": (route or {}).get("paths"), "kernels": kernels(route)})
        score_problems += [f"{label}: {p}" for p in problems]
        if m:
            route_problems += [f"{label}: {p}" for p in device_problems(route, err, ordered=g.ordered)]
        else:
            score_problems += [f"{label}: {p}" for p in cpu_problems(route)]
    modes = {("chunked" if c else "solo"): compare(runs[(True, c)][0], runs[(False, c)][0]) for c in (False, True)}
    score_problems += [f"{mode}: Metal against the CPU is outside its bounds" for mode, c in modes.items()
                       if not within(c, g.bounds)]
    g.record("route", route_problems, arms=[a for a in arms if a["label"].startswith("metal")])
    g.record("score", score_problems, modes=modes, bounds=g.bounds, arms=arms)
    match = WORKSPACE.search(runs[(True, False)][2])
    return int(match.group(1)) if match else None


def reference_summary(doc):
    """A --score-ref document's rows, summarised: the mean and largest KL, top-1 agreement over every row and over
    the rows whose reference margin exceeds 0.5 (the campaign's margin-qualified top-1)."""
    rows = doc.get("ref_rows") or []
    kld = [r["kld"] for r in rows]
    wide = [r for r in rows if r.get("gold_margin", 0) > 0.5]
    return {"rows": len(rows), "mean_kld": sum(kld) / len(kld) if kld else None, "max_kld": max(kld, default=None),
            "top1": sum(r["agree"] for r in rows) / len(rows) if rows else None,
            "margin_rows": len(wide), "margin_top1": sum(r["agree"] for r in wide) / len(wide) if wide else None,
            "method": doc.get("ref_kl_method"), "version": doc.get("ref_kl_version"),
            "direction": doc.get("ref_kl_direction"), "manifest_sha256": doc.get("ref_manifest_sha256"),
            "logits_sha256": doc.get("ref_logits_sha256")}


def reference_problems(metal, cpu, manifest_sha256):
    """Both scores must measure the same transitions against the requested reference."""
    if metal.get("tokens") != cpu.get("tokens"):
        return ["the reference runs scored different tokens"]
    if metal.get("ref_manifest_sha256") != manifest_sha256 or cpu.get("ref_manifest_sha256") != manifest_sha256:
        return ["the reference manifest digest differs from the requested file"]
    if not re.fullmatch(r"[a-f0-9]{64}", metal.get("ref_logits_sha256") or "") or not metal.get("ref_kl_method"):
        return ["missing reference digest or KL method"]
    if any(d.get("ref_kl_version") != 1 or d.get("ref_kl_direction") != "reference||candidate"
           or not re.fullmatch(r"(full-vocab|pooled-top[1-9]\d*)-f64", d.get("ref_kl_method") or "")
           for d in (metal, cpu)):
        return ["unsupported reference KL estimator, version or direction"]
    if any(metal.get(k) != cpu.get(k) for k in ("ref_logits_sha256", "ref_kl_method")):
        return ["different reference logits or KL methods"]
    for doc in (metal, cpu):
        rows = doc.get("ref_rows") or []
        if not rows or len(rows) != doc.get("n_scored") or len(rows) != len(doc.get("argmax") or []):
            return ["the reference rows do not cover every scored position on both backends"]
        for pos, r in enumerate(rows):
            if r.get("pos") != pos or r.get("cand_top1") != doc["argmax"][pos]:
                return [f"reference position or candidate differs from the score at {pos}"]
            gold = r.get("gold_top1")
            if type(gold) is not int or gold < 0 or r.get("agree") is not (gold == r["cand_top1"]):
                return [f"inconsistent reference top token at {pos}"]
            # Accumulating the KL in binary64 can leave a tiny negative residual at equality.
            if not (math.isfinite(r["kld"]) and r["kld"] >= -1e-10
                    and math.isfinite(r["gold_margin"]) and r["gold_margin"] >= 0):
                return [f"invalid reference KL or margin at {pos}"]
    for a, b in zip(metal["ref_rows"], cpu["ref_rows"]):
        if a["gold_top1"] != b["gold_top1"] or a["gold_margin"] != b["gold_margin"]:
            return [f"the reference token or margin changed at {a['pos']}"]
    return []


def check_reference(g):
    extra = ["--score-ref", g.args.score_ref]
    m_run, c_run = g.score(True, extra=extra), g.score(False, extra=extra)
    m, c = reference_summary(m_run[0]), reference_summary(c_run[0])
    a = g.args
    problems = [f"metal: {p}" for p in m_run[4] + device_problems(m_run[1], m_run[2], ordered=g.ordered)]
    problems += [f"cpu: {p}" for p in c_run[4] + cpu_problems(c_run[1])]
    problems += reference_problems(m_run[0], c_run[0], sha256(a.score_ref))
    if any(v is None or not math.isfinite(v) for v in (m["mean_kld"], c["mean_kld"])):
        problems.append("a reference KL is missing or not finite")
    if a.ref_mean_kld is not None and not (m["mean_kld"] is not None and m["mean_kld"] <= a.ref_mean_kld):
        problems.append(f"Metal's mean KL {m['mean_kld']} is above {a.ref_mean_kld}")
    if a.ref_margin_top1 is not None and not ((m["margin_top1"] or 0) >= a.ref_margin_top1):
        problems.append(f"Metal's margin>0.5 top-1 {m['margin_top1']} is below {a.ref_margin_top1}")
    g.record("reference", problems, metal=m, cpu=c, kernels=kernels(m_run[1]),
             bars={"mean_kld": a.ref_mean_kld, "margin_top1": a.ref_margin_top1}, command=g.shown(m_run[3]))


def check_offload(g):
    run = g.score(True, extra=["--cpu-moe"])
    cpu = g.score(False)
    doc, route, err, cmd, problems = run
    problems = list(problems) + device_problems(route, err, host=True, ordered=g.ordered)
    if not (route or {}).get("experts_on_host", 0) > 0:
        problems.append("no experts on the host")
    c = compare(doc, cpu[0])
    if not within(c, g.bounds):
        problems.append("Metal against the CPU is outside its bounds")
    g.record("offload", problems, experts_on_host=(route or {}).get("experts_on_host"), kernels=kernels(route),
             paths=(route or {}).get("paths"), score=c, command=g.shown(cmd))


def check_fit(g, allocated):
    rows, problems = [], [] if allocated is not None else ["the load reported no workspace (RUNNER_DEBUG_VRAM)"]
    for slots in (1, 2):
        rc, out, err, cmd = g.run(["--info", "fit", "--format", "json", *g.common(), "--parallel", slots], True)
        if rc != 0:
            raise CheckFailed(f"--info fit exited {rc}", g.shown(cmd))
        est = json.loads(out)["estimate"]
        rows.append({"slots": slots, "fit_bytes": est.get("qwen4_metal_workspace_bytes"),
                     "allocated_per_slot": allocated, "command": g.shown(cmd)})
        if allocated is not None and rows[-1]["fit_bytes"] != allocated * slots:
            problems.append(f"{slots} slot(s): the fit charges {rows[-1]['fit_bytes']}, the load allocates "
                            f"{allocated} a slot")
    g.record("fit", problems, rows=rows)


def check_draft(g):
    draft = ["--draft", "mtp"] if g.args.mtp else ["--draft", f"mtp:{g.args.mtp_file}"]
    gen = [*g.text(), "-n", str(g.args.draft_tokens), "--temp", "0", *g.common()]
    rc, plain, err, _ = g.run(gen, True)
    rc2, got, err2, cmd = g.run([*gen, *draft, "--draft-k", "2"], True)
    head, spec = HEAD.search(err2), SPEC.search(err2)
    values = dict(zip(("runs", "failed", "metal_projections", "host_projections", "metal_attention",
                       "host_attention"), map(int, head.groups()))) if head else None
    problems = [] if rc == rc2 == 0 else [f"a run exited {rc}/{rc2}"]
    if ACTIVE not in err2:
        problems.append("the route did not start")
    if plain != got:
        problems.append("the drafts changed the text")
    if values is None:
        problems.append("the run reported no head")
    else:
        problems += [f"head {k} {values[k]}" for k in ("runs", "metal_projections", "metal_attention") if values[k] <= 0]
        problems += [f"head {k} {values[k]}" for k in ("failed", "host_projections", "host_attention") if values[k]]
    if spec is None or int(spec.group(2)) <= 0:
        problems.append("nothing was drafted")
    g.record("draft", problems, same_text=plain == got, head=values,
             spec=dict(zip(("rounds", "drafted", "accepted"), map(int, spec.groups()))) if spec else None,
             command=g.shown(cmd))


def check_adapter(g):
    rc, out, err, cmd = g.run(["--info", "adapter", "--lora", g.args.lora], True)
    info = json.loads(out) if rc == 0 else {}
    named = (info.get("adapter_serving") or {}).get("device_kernels")
    run = g.score(True, extra=["--lora", g.args.lora])
    cpu = g.score(False, extra=["--lora", g.args.lora])
    doc, route, err2, _, problems = run
    problems = list(problems) + device_problems(route, err2, ordered=g.ordered) + [f"cpu: {p}" for p in cpu[4] + cpu_problems(cpu[1])]
    if named != "metal":
        problems.append(f"--info adapter names {named}")
    lora = LORA.search((route or {}).get("backend_detail") or "")
    deltas = dict(zip(("dev", "host", "pairs", "bytes", "fail"), map(int, lora.groups()))) if lora else None
    if deltas is None:
        problems.append("the route reported no adapter deltas")
    else:
        problems += [f"adapter {k} {deltas[k]}" for k in ("dev", "pairs") if deltas[k] <= 0]
        problems += [f"adapter {k} {deltas[k]}" for k in ("host", "fail") if deltas[k]]
    c = compare(doc, cpu[0])
    if not within(c, g.bounds):
        problems.append("Metal against the CPU is outside its bounds")
    g.record("adapter", problems, device_kernels=named, deltas=deltas, kernels=kernels(route), score=c,
             command=g.shown(cmd))


def check_training(g):
    env = dict(g.base)
    env["RUNNER_QWEN4_METAL"] = "1"
    env.update(g.env)
    cmd = [sys.executable, str(ROOT / "scripts" / "metal-train-smoke.py"), "--model", str(g.args.model),
           "--runner", str(g.args.runner)]
    if g.args.row:
        cmd += ["--row", g.args.row]
    if g.args.train_corpus_tokens:
        cmd += ["--corpus-tokens"]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=g.args.timeout * 4, env=env)
    try:
        report = json.loads(p.stdout.decode())
    except ValueError:
        report = {"status": "error"}
    keep = ("status", "device", "weight_placement", "tensors_on_device", "tensors_on_cpu", "min_mm_calls",
            "min_mvt_calls", "loss_cpu", "loss_metal", "max_relative_loss_delta", "adapter_sha256",
            "cpu_adapter_sha256", "adapter_backend", "adapter_score_delta", "adapter_device_calls",
            "adapter_device_pairs", "adapter_host_calls", "model_sha256")
    r = {k: report[k] for k in keep if k in report}
    problems = [] if p.returncode == 0 and r.get("status") == "pass" else [f"metal-train-smoke: {r.get('status')}"]
    if not (r.get("tensors_on_device") or 0) > 0 or r.get("tensors_on_cpu") != 0:
        problems.append(f"weights on the CPU: {r.get('tensors_on_cpu')} of "
                        f"{(r.get('tensors_on_device') or 0) + (r.get('tensors_on_cpu') or 0)}")
    if not r.get("adapter_sha256") or r.get("adapter_sha256") != r.get("cpu_adapter_sha256"):
        problems.append("the Metal adapter's bytes are not the CPU's")
    if not r.get("loss_cpu") or r.get("loss_cpu") != r.get("loss_metal"):
        problems.append("the Metal losses are not the CPU's")
    if r.get("adapter_host_calls"):
        problems.append(f"adapter_host_calls {r['adapter_host_calls']}")
    g.record("training", problems, report=r, command=[Path(cmd[1]).name, *Gate.shown(cmd)[1:]])


def self_test():
    """The checks that read no runner: a document's coverage, the paths, the comparison, the scrubbing."""
    good = {"n_tokens": 3, "n_scored": 2, "tokens": [1, 2, 3], "logprobs": [-1.0, -2.0], "argmax": [4, 5]}
    assert document_problems(good) == []
    assert document_problems(dict(good, logprobs=[-1.0])), "a truncated document"
    assert document_problems(dict(good, n_scored=0, logprobs=[], argmax=[])), "an empty document"
    assert document_problems(dict(good, logprobs=[-1.0, float("nan")])), "a NaN"
    assert document_problems(dict(good, argmax=[4])), "a truncated argmax"
    for invalid in (dict(n_scored=1, logprobs=[-1.0], argmax=[4]), dict(argmax=[None, 5]),
                    dict(tokens=[1, 2, math.inf]), dict(logprobs=[True, -2.0]), dict(argmax=[-1, 5])):
        partial = dict(good, **invalid)
        assert compare(partial, partial) is None, "two malformed documents must never corroborate each other"
    # Runner emits a row per prediction, starting at position zero. gold-logits.py
    # excludes a margin of exactly half a nat from the high-margin denominator.
    rows = [dict(pos=0, kld=0.1, gold_margin=0.5, gold_top1=2, cand_top1=4, agree=False),
            dict(pos=1, kld=0.2, gold_margin=0.75, gold_top1=5, cand_top1=5, agree=True)]
    ref = dict(good, ref_rows=rows, ref_kl_method="full-vocab-f64",
               ref_kl_direction="reference||candidate", ref_kl_version=1,
               ref_manifest_sha256="a" * 64, ref_logits_sha256="b" * 64)
    assert reference_summary(ref)["margin_top1"] == 1.0
    assert not reference_problems(ref, ref, "a" * 64)
    for invalid in (dict(pos=0), dict(agree=False), dict(cand_top1=4), dict(gold_margin=math.nan),
                    dict(gold_top1=4, agree=False), dict(kld=-1.0)):
        assert reference_problems(ref, dict(ref, ref_rows=[rows[0], dict(rows[1], **invalid)]), "a" * 64)
    assert reference_problems(ref, dict(ref, ref_logits_sha256="c" * 64), "a" * 64)
    assert reference_problems(ref, ref, "c" * 64)
    for wrong in (dict(ref_kl_direction="candidate||reference"), dict(ref_kl_version=2),
                  dict(ref_kl_method="unknown")):
        other = dict(ref, **wrong)
        assert reference_problems(other, other, "a" * 64)
    assert compare(good, dict(good, logprobs=[-1.0])) is None, "no comparison of an incomplete document"
    assert compare(good, dict(good, tokens=[1, 2, 4])) == {"same_tokens": False}
    c = compare(good, dict(good, logprobs=[-1.5, -2.0], argmax=[4, 6]))
    assert c["max_delta"] == 0.5 and c["mean_delta"] == 0.25 and c["argmax_agreement"] == 0.5
    bounds = {"max_delta": 1, "mean_delta": 1, "min_argmax_agreement": 0.75}
    assert not within(c, bounds) and within(c, dict(bounds, min_argmax_agreement=0.5))
    solo = {"paths": {"solo": {"forwards": 9, "rows_max": 1}}}
    keep = {"paths": {"keep": {"forwards": 2, "rows_max": 8}}}
    assert mode_problems(solo, False) == [] and mode_problems(keep, True) == []
    assert mode_problems(keep, False) and mode_problems(solo, True)
    assert mode_problems({"paths": {"keep": {"forwards": 9, "rows_max": 1}}}, True), "a chunked run one row a forward"
    assert mode_problems({"paths": {"keep": {"forwards": 1, "rows_max": 8}, "solo": {"forwards": 1, "rows_max": 1}}},
                         True), "a chunked run with a solo forward"
    route = {"backend": "metal", "kernels": {"metal_projections": 5, "metal_qwen4_attention": 1,
                                             "metal_qwen4_deltanet": 1, "host_projections": 0,
                                             "host_qwen4_attention": 0, "host_qwen4_dn_gates": 0}}
    assert device_problems(route, ACTIVE) == []
    assert device_problems(route, ACTIVE, ordered=True)
    order = {"backend": "metal", "kernels": dict(route["kernels"], host_qwen4_dn_gates=48,
                                                      metal_qwen4_attention_exact=1, host_qwen4_attn_softmax=16,
                                                      host_qwen4_attn_softmax_qsa=8)}
    assert device_problems(order, ACTIVE, ordered=True) == [] and device_problems(order, ACTIVE)
    for key, bad in (("metal_qwen4_attention_exact", 2), ("host_qwen4_attn_softmax", None),
                     ("host_qwen4_attn_softmax_qsa", 17), ("host_qwen4_attn_softmax_qsa", -1)):
        assert device_problems({"backend": "metal", "kernels": {**order["kernels"], key: bad}}, ACTIVE, ordered=True)
    for gates in (None, -1, True):
        incomplete = {"backend": "metal", "kernels": dict(route["kernels"], host_qwen4_dn_gates=gates)}
        assert device_problems(incomplete, ACTIVE, ordered=True) and device_problems(incomplete, ACTIVE)
    assert device_problems(route, "") == ["the route did not start"]
    assert device_problems({"backend": "metal", "kernels": dict(route["kernels"], host_projections=None)}, ACTIVE)
    assert device_problems(route, ACTIVE, host=True) == ["host_projections 0"]
    assert scrub("KEY=/a/b/c.gguf") == "KEY=c.gguf" and scrub("mtp:/a/b/head.gguf") == "mtp:head.gguf"
    assert scrub("/a/b/c d/e/f") == "c d/e/f" and scrub("-p") == "-p" and scrub("and/or both") == "and/or both"
    assert scrub("C:\\x\\y.gguf") == "y.gguf" and scrub("KEY=C:/x/y.gguf") == "KEY=y.gguf"
    assert model_parts(Path("/m/x-00001-of-00003.gguf"))[2].name == "x-00003-of-00003.gguf"
    assert model_parts(Path("/m/x.gguf")) == [Path("/m/x.gguf")]
    assert LORA.search("f32 lora=dev:7,host:0,pairs:2,bytes:64,fail:0").groups() == ("7", "0", "2", "64", "0")
    print("qwen4-metal-check self-test: passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="check the gate's own reading of records, no runner")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--runner", type=Path, default=ROOT / "runner")
    parser.add_argument("--out", type=Path, help="the JSON record to write (a new file)")
    parser.add_argument("--row", help="the file's docs/model-tiers.json row: its parts' digests, and the training arm's")
    text = parser.add_mutually_exclusive_group()
    text.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog. " * 4)
    text.add_argument("--prompt-file", type=Path)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--threads", type=int, default=4)
    head = parser.add_mutually_exclusive_group()
    head.add_argument("--mtp", action="store_true", help="draft from the file's own head")
    head.add_argument("--mtp-file", type=Path, help="draft from this companion head")
    parser.add_argument("--draft-tokens", type=int, default=24)
    parser.add_argument("--score-ref", type=Path, help="a --score-ref manifest: the publisher's reference rows")
    parser.add_argument("--ref-mean-kld", type=float, help="with --score-ref: Metal's mean KL must be at most this")
    parser.add_argument("--ref-margin-top1", type=float,
                        help="with --score-ref: Metal's margin>0.5 top-1 rate must be at least this")
    parser.add_argument("--lora", type=Path, help="an adapter to serve on both backends")
    parser.add_argument("--train", action="store_true", help="run scripts/metal-train-smoke.py on the file")
    parser.add_argument("--train-corpus-tokens", action="store_true",
                        help="train on gold-corpus-2k's first eight text tokens (metal-train-smoke --corpus-tokens)")
    parser.add_argument("--no-offload", action="store_true", help="skip the --cpu-moe arm")
    parser.add_argument("--max-delta", type=float, default=0.25, help="largest |Metal - CPU| log-probability")
    parser.add_argument("--mean-delta", type=float, default=0.02, help="mean |Metal - CPU| log-probability")
    parser.add_argument("--min-argmax-agreement", type=float, default=0.99,
                        help="least share of positions whose Metal and CPU argmax agree")
    parser.add_argument("--allow-dirty-build", action="store_true",
                        help="record a runner built from a tree with changes instead of failing its provenance")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                        help="set in every arm's environment, over the arm's own settings (fixtures and tests)")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds for each runner command")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.model or not args.out:
        parser.error("--model and --out are required")
    if args.out.exists():
        parser.error(f"{args.out.name} exists: the record is a new file")
    if any("=" not in item for item in args.env):
        parser.error("--env takes KEY=VALUE")
    g = Gate(args)
    steps = [("binding", lambda: check_binding(g)), ("provenance", lambda: check_provenance(g)),
             ("route+score", lambda: check_fit(g, check_route_and_score(g)))]
    if args.score_ref:
        steps.append(("reference", lambda: check_reference(g)))
    if not args.no_offload:
        steps.append(("offload", lambda: check_offload(g)))
    if args.mtp or args.mtp_file:
        steps.append(("draft", lambda: check_draft(g)))
    if args.lora:
        steps.append(("adapter", lambda: check_adapter(g)))
    if args.train:
        steps.append(("training", lambda: check_training(g)))
    for name, step in steps:
        try:
            step()
        except subprocess.TimeoutExpired as e:
            # TimeoutExpired carries the original command, including local paths.
            g.record(name, [f"timed out after {e.timeout} seconds"])
        except (CheckFailed, ValueError, OSError) as e:
            g.record(name, [scrub(str(e))[:600]], command=getattr(e, "cmd", None))
    record = {
        "schema": "xyntetik.qwen4-metal-check.v2",
        "model": args.model.name,
        "invocation": [scrub(a) for a in sys.argv[1:]],
        "route": "products (RUNNER_QWEN4_METAL=1)",
        "checks": g.checks,
        "status": "pass" if g.checks and all(c["pass"] for c in g.checks.values()) else "fail",
    }
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": record["status"], "checks": {k: v["pass"] for k, v in g.checks.items()}}))
    return 0 if record["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
