#!/usr/bin/env python3
"""R4.48.53.1 (L2): the squeeze test for the Inkling CUDA route, on a CUDA host with the card to itself.

Once a file is loaded, nothing another program does to the card's memory may take Runner's memory away or leave Runner
needing a restart. The test, for one file:

  1. The plain run: a server of two slots loads the file (RUNNER_INKLING2_CUDA=1) and serves the scenario: a prompt
     of about 512 tokens and its decode; a long generation on one slot with a request on the other beside it; a rewind
     (a prompt sharing the first one's start). The server's own device memory is read after the load and after the
     scenario (nvidia-smi, per process).
  2. The squeezed run: the same server loads the file again; then a second process takes the card's remaining free
     memory, in halving chunks down to 64 KiB, until the driver refuses it, and keeps asking for 1 MiB more every
     second while Runner serves the same scenario.

PASS: every answer of the squeezed run equals the plain run's, byte for byte; the server log has no allocation failure,
no device failure and no fallback; the server is up at the end; the second process was refused (and was never given
memory back while Runner served); Runner's device memory after the scenario equals its memory after the load.

The squeezer holds the memory at most --hold seconds (a failsafe), and releases it as soon as the run ends.

usage: inkling2-squeeze.py RUNNER MODEL [--ctx 65536] [--out DIR] [--extra "--kv q8 --kv-ring on -b 256"]
"""

import argparse
import ctypes
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SENTENCES = [
    "The river turns west below the old mill, where the water slows and the reeds grow thick along both banks.",
    "In the town above it, the market opens at dawn and closes when the bell in the square rings twelve.",
    "Merchants bring wool from the hills, salt from the coast and iron from the mines beyond the northern pass.",
    "Each spring the bridge is inspected, its stones counted, and any that have cracked are cut out and replaced.",
]
BASE = " ".join(f"{i + 1}. {SENTENCES[i % len(SENTENCES)]}" for i in range(20))


# ---- the squeezer: a second process that takes the card's free memory until the driver refuses it ----

def squeeze(hold_s):
    cu = ctypes.CDLL("libcuda.so.1")
    ctx, dev = ctypes.c_void_p(), ctypes.c_int()
    assert cu.cuInit(0) == 0 and cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
    assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
    held, total, chunk, last_err = [], 0, 1 << 30, 0
    while chunk >= 64 << 10:
        p = ctypes.c_uint64()
        r = cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(chunk))
        if r == 0:
            held.append(p)
            total += chunk
        else:
            last_err = r
            chunk //= 2
    free_b, tot_b = ctypes.c_size_t(), ctypes.c_size_t()
    cu.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(tot_b))
    print(json.dumps({"event": "full", "taken": total, "refused_with": last_err, "free_after": free_b.value}),
          flush=True)
    got_more, tries, t_end = 0, 0, time.time() + hold_s
    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), stop.set()), daemon=True).start()
    while not stop.is_set() and time.time() < t_end:
        p = ctypes.c_uint64()
        tries += 1
        if cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(1 << 20)) == 0:
            held.append(p)
            got_more += 1 << 20
        stop.wait(1.0)
    print(json.dumps({"event": "released", "retries": tries, "given_later": got_more,
                      "failsafe": not stop.is_set()}), flush=True)
    for p in held:
        cu.cuMemFree_v2(p)
    cu.cuCtxDestroy_v2(ctx)


# ---- the server and the scenario ----

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def answer(code, body):
    if code != 200:
        return {"code": code, "error": body.get("error", {})}
    c = body["choices"][0]
    u = body.get("usage", {})
    return {"code": code, "text": c["text"], "finish": c["finish_reason"], "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "cached": u.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "reuse": body.get("runner_telemetry", {}).get("prompt_reuse")}


def proc_mib(pid):
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        p, m = [x.strip() for x in line.split(",")]
        if p == str(pid):
            return int(m)
    return None


def card_free_mib():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


def start_server(runner, model, ctx, extra, log):
    port = free_port()
    env = dict(os.environ, RUNNER_INKLING2_CUDA="1")
    argv = [runner, "-m", model, "-c", str(ctx), "--parallel", "2", "--serve", "--port", str(port), "--no-tray",
            *shlex.split(extra)]
    f = open(log, "wb")
    p = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 900:
        if p.poll() is not None:
            raise SystemExit(f"the server exited at load: {Path(log).read_text(errors='replace')[-2000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as h:
                if h.status == 200:
                    return p, port, time.time() - t0
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(1)
    p.kill()
    raise SystemExit("the server did not come up in 900 s")


def scenario(port):
    out = {}
    out["prompt and decode"] = answer(*post(port, {"prompt": BASE + " Summarize the town.", "max_tokens": 64,
                                                   "temperature": 0}))
    long_res = {}
    th = threading.Thread(target=lambda: long_res.update(r=post(port, {"prompt": BASE + " Tell the river's story.",
                                                                       "max_tokens": 1024, "temperature": 0,
                                                                       "ignore_eos": True})))
    th.start()
    time.sleep(3)
    out["the other slot"] = answer(*post(port, {"prompt": BASE + " List the goods.", "max_tokens": 64,
                                                "temperature": 0}))
    th.join()
    out["long generation"] = answer(*long_res["r"])
    out["rewind"] = answer(*post(port, {"prompt": BASE + " Describe the bridge.", "max_tokens": 64,
                                        "temperature": 0}))
    return out


BAD = re.compile(r"error:|failed on the device|running on the CPU|out of memory|could not be put|refus", re.I)


def run(args, squeezed):
    tag = "squeezed" if squeezed else "plain"
    log = args.out / f"server-{tag}.log"
    rec = {"run": tag, "card_free_before_mib": card_free_mib()}
    srv, port, load_s = start_server(args.runner, args.model, args.ctx, args.extra, log)
    sq = None
    try:
        rec["load_s"] = round(load_s, 1)
        rec["runner_mib_after_load"] = proc_mib(srv.pid)
        rec["card_free_after_load_mib"] = card_free_mib()
        if squeezed:
            sq = subprocess.Popen([sys.executable, __file__, "--squeezer", "--hold", str(args.hold)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            rec["squeezer"] = json.loads(sq.stdout.readline())
            rec["card_free_squeezed_mib"] = card_free_mib()
        t0 = time.time()
        rec["answers"] = scenario(port)
        rec["serve_s"] = round(time.time() - t0, 1)
        rec["runner_mib_after_scenario"] = proc_mib(srv.pid)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as h:
                rec["health"] = h.status
        except (urllib.error.URLError, OSError) as e:
            rec["health"] = str(e)
        rec["alive"] = srv.poll() is None
    finally:
        if sq:
            try:
                sq.stdin.write("release\n")
                sq.stdin.flush()
            except OSError:
                pass
            rec["squeezer_end"] = json.loads(sq.stdout.readline() or "{}")
            sq.wait(timeout=60)
        os.killpg(srv.pid, signal.SIGTERM)
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
    text = log.read_text(errors="replace")
    rec["load_line"] = next((ln for ln in text.splitlines() if ln.startswith("inkling2_loop: the weights on CUDA")), None)
    rec["bad_lines"] = [ln for ln in text.splitlines() if BAD.search(ln)]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runner", nargs="?")
    ap.add_argument("model", nargs="?")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--extra", default="--kv q8 --kv-ring on -b 256")
    ap.add_argument("--out", type=Path, default=Path("squeeze-out"))
    ap.add_argument("--hold", type=int, default=900, help="the squeezer's failsafe: release after this many seconds")
    ap.add_argument("--squeezer", action="store_true")
    ap.add_argument("--plain-only", action="store_true", help="the plain run alone: no second process")
    a = ap.parse_args()
    if a.squeezer:
        return squeeze(a.hold)
    a.out.mkdir(parents=True, exist_ok=True)
    plain = run(a, False)
    if a.plain_only:
        (a.out / "result.json").write_text(json.dumps({"model": a.model, "ctx": a.ctx, "extra": a.extra, "plain": plain},
                                                      indent=1))
        grew = plain["runner_mib_after_scenario"] != plain["runner_mib_after_load"]
        print(f"plain run: Runner {plain['runner_mib_after_load']} MiB after the load, "
              f"{plain['runner_mib_after_scenario']} after the scenario ({'GREW' if grew else 'unchanged'}); "
              f"card free after the load {plain['card_free_after_load_mib']} MiB")
        return 1 if grew else 0
    sq = run(a, True)
    checks = {
        "answers byte-identical to the plain run": sq["answers"] == plain["answers"],
        "every answer 200": all(v["code"] == 200 for v in sq["answers"].values()),
        "the rewind ran (the slot's history left after its first token)":
            sq["answers"]["rewind"].get("reuse") not in (None, "none", "extended", "mismatch"),
        "no failure or fallback line in the squeezed log beyond the plain run's":
            not (set(sq["bad_lines"]) - set(plain["bad_lines"])),
        "the server up at the end": sq["alive"] and sq["health"] == 200,
        "the second process was refused (out of memory)": sq["squeezer"]["refused_with"] == 2,
        "the second process got no memory back while Runner served": sq["squeezer_end"].get("given_later") == 0,
        "the second process held the card through the whole scenario (its failsafe did not fire)":
            sq["squeezer_end"].get("failsafe") is False,
        "Runner's device memory unchanged by serving": sq["runner_mib_after_scenario"] == sq["runner_mib_after_load"],
        "the same in the plain run": plain["runner_mib_after_scenario"] == plain["runner_mib_after_load"],
    }
    result = {"model": a.model, "ctx": a.ctx, "extra": a.extra, "plain": plain, "squeezed": sq, "checks": checks,
              "PASS": all(checks.values())}
    (a.out / "result.json").write_text(json.dumps(result, indent=1))
    for k, v in checks.items():
        print(("ok    " if v else "FAIL  ") + k)
    print("PASS" if result["PASS"] else "FAIL")
    return 0 if result["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
