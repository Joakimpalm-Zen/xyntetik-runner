#!/usr/bin/env python3
"""Evaluation as a recorded step (R17.2): the result travels with the file.

An evaluation writes `<model>.eval.<kind>.json` beside the model it judged:
the model and every other input by sha256 (linking the lineage record that
made each one, as the rewrite, merge and training records do), the method
and its settings, the measured numbers, the thresholds the caller set and
whether they passed. `--sign-key` signs it in place (`runner --sign-record`).
`runner --lineage` shows a file's evaluations beside its chain, and
`runner --require-eval KIND` refuses to load a model without a passing one.

One kind:

  fidelity  the model against a reference over a text corpus, through
            scripts/kld-compare-raw.py: mean KL, top-1 agreement (plain and
            margin-qualified), top-8 overlap, positions.

      eval-record.py fidelity --model q.gguf --reference ref.gguf \\
          --corpus text.txt [--max-positions 200] [--max-mean-kld 0.05] \\
          [--min-top1 95] [--sign-key key.json] [--runner ./runner]

Exit 0 when the record is written and every threshold set passed, 1 when a
threshold failed (the record is still written, with "pass": false), 2 on an
error (no record written).
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

from file_digest import sha256_file
from server_probe import low_free_port

SCHEMA = "xyntetik.runner.eval.v1"
ROOT = pathlib.Path(__file__).resolve().parents[1]
SIDECARS = (".quant.json", ".merge.json", ".train.json", ".context.json")


def sidecar(path):
    """The lineage record a step wrote beside PATH, newest first (as the runner looks)."""
    found = [path + s for s in SIDECARS if os.path.exists(path + s)]
    return max(found, key=os.path.getmtime) if found else None


def file_entry(path):
    """A file by base name and sha256: the record is published beside the
    file, so it never says where a file sat on this machine."""
    e = {"path": os.path.basename(str(path)), "sha256": sha256_file(path)}
    rec = sidecar(str(path))
    if rec:
        e["record"] = {"path": os.path.basename(rec), "sha256": sha256_file(rec)}
    return e


def runner_version(runner):
    try:
        p = subprocess.run([runner, "--version"], capture_output=True, text=True, timeout=30)
        return p.stdout.strip().split()[-1] if p.returncode == 0 and p.stdout.strip() else None
    except OSError:
        return None


def judge(checks):
    """checks: list of (name, ok or None). pass is None when no threshold was set."""
    set_ = [(n, ok) for n, ok in checks if ok is not None]
    return (all(ok for _, ok in set_) if set_ else None), {n: ok for n, ok in set_}


def write_record(model, kind, rec, sign_key, runner):
    out = str(model) + f".eval.{kind}.json"
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, allow_nan=False)
        f.write("\n")
    os.replace(tmp, out)
    if sign_key:
        p = subprocess.run([runner, "--sign-record", out, "--sign-key", sign_key],
                           capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            print(f"error: signing {out} failed: {p.stderr.strip()}", file=sys.stderr)
            return None
    return out


def fidelity(args):
    with tempfile.TemporaryDirectory() as td:
        res_path = os.path.join(td, "kld.json")
        # ports of this evaluation's own: the comparison's two defaults are
        # fixed, so a second evaluation at the same time collided with the first
        port_a = low_free_port()
        port_b = low_free_port(avoid=(port_a,))
        cmd = [sys.executable, str(ROOT / "scripts" / "kld-compare-raw.py"),
               "--model-a", args.model, "--model-b", args.reference,
               "--runner", args.runner, "--corpus", args.corpus,
               "--port-a", str(port_a), "--port-b", str(port_b), "--retry-ports",
               "--max-positions", str(args.max_positions), "--out", res_path]
        if args.threads:
            cmd += ["--threads", str(args.threads)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if not os.path.exists(res_path):
            print(f"error: kld-compare-raw.py produced no result:\n{p.stderr[-2000:]}",
                  file=sys.stderr)
            return 2
        kld = json.load(open(res_path))
    if kld.get("mean_kld") is None:
        print("error: no positions scored", file=sys.stderr)
        return 2
    reference, corpus = file_entry(args.reference), file_entry(args.corpus)
    protocol = {"kl_method": "union-top20-spelling-floor1", "kl_version": 1,
                "kl_direction": "candidate||reference", "bar_eligible": False}
    if (any(kld.get(k) != v for k, v in protocol.items())
            or kld.get("reference_sha256") != reference["sha256"]
            or kld.get("corpus_sha256") != corpus["sha256"]):
        print("error: unexpected fidelity estimator or reference", file=sys.stderr)
        return 2
    metrics = {k: kld.get(k) for k in (
        "positions_scored", "positions_failed", "mean_kld", "top1_agreement_pct",
        "top1_margin_qualified_pct", "mean_top8_overlap", "tie_band_nats")}
    ok, detail = judge([
        ("max_mean_kld", None if args.max_mean_kld is None
         else metrics["mean_kld"] <= args.max_mean_kld),
        ("min_top1_pct", None if args.min_top1 is None
         else metrics["top1_agreement_pct"] >= args.min_top1),
    ])
    rec = {
        "schema_version": SCHEMA, "kind": "fidelity",
        "runner": runner_version(args.runner),
        "subject": file_entry(args.model),
        "reference": reference,
        "corpus": corpus,
        "method": {**protocol, "tool": "scripts/kld-compare-raw.py",
                   "tool_schema": kld.get("schema_version"),
                   "max_positions": args.max_positions},
        "metrics": metrics,
        "thresholds": {"max_mean_kld": args.max_mean_kld, "min_top1_pct": args.min_top1},
        "checks": detail, "pass": ok,
    }
    out = write_record(args.model, "fidelity", rec, args.sign_key, args.runner)
    if not out:
        return 2
    print(json.dumps({"record": out, "metrics": metrics, "pass": ok}, indent=1, allow_nan=False))
    return 1 if ok is False else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    exe = "runner.exe" if sys.platform == "win32" else "runner"
    sp = sub.add_parser("fidelity")
    sp.add_argument("--model", required=True, help="the file under evaluation")
    sp.add_argument("--runner", default=str(ROOT / exe))
    sp.add_argument("--sign-key", default=None, help="sign the record in place")
    sp.add_argument("--reference", required=True)
    sp.add_argument("--corpus", required=True)
    sp.add_argument("--max-positions", type=int, default=200)
    sp.add_argument("--threads", type=int, default=0)
    sp.add_argument("--max-mean-kld", type=float, default=None)
    sp.add_argument("--min-top1", type=float, default=None,
                    help="minimum top-1 agreement, percent")
    args = ap.parse_args(argv)
    return fidelity(args)


if __name__ == "__main__":
    sys.exit(main())
