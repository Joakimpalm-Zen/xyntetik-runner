#!/usr/bin/env python3
"""A stand-in for the runner binary in tests/test_tier_smoke.py.

It answers the calls scripts/tier-smoke.py makes, in the real binary's
shapes: `--caps` (one JSON object), `-m FILE --adapt-info` (one JSON line),
and `-m FILE --serve --port P` (GET /health, POST /v1/chat/completions; the
backend banner on stderr unless `--gpu off`; exit 0 on SIGTERM).

The reply's content is FAKE_RUNNER_TEXT, or a default answer that names
Mercury. FAKE_RUNNER_REASONING adds a separate reasoning_content channel.
With --lora the content is marked, as an adapter changes the text;
--mtp-file changes nothing, as a draft head only proposes tokens.
FAKE_RUNNER_FALLBACK=1 makes a GPU run decline the model and run on the
CPU, as a Metal build does for a layout it has no kernel for.
FAKE_RUNNER_REQUEST_LOG names a file each chat request body is appended to.
FAKE_RUNNER_CAPS names a JSON file answered for --caps instead of the
default Metal host's document. GET /v1/runner/provenance answers BUILD, or
404 with FAKE_RUNNER_NO_PROVENANCE=1, as a runner older than the route does.
FAKE_RUNNER_START_DELAY delays the loopback bind by that many seconds.
The fake also answers POST /v1/completions for the microbatch readiness test.
"""

import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
import socketserver

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "conformance"))
from _process import listening_banner  # noqa: E402


class LoopbackServer(HTTPServer):
    """HTTPServer whose bind skips the reverse lookup of its own address.

    HTTPServer.server_bind names the server with socket.getfqdn, which on a
    hosted macOS runner stalls about 35 s per server: the tier-smoke file
    alone cost 18 of the macOS suite's 51 minutes on the 1.7.0 merge run,
    32 s on Windows. A fake that answers on the loopback needs no name.
    """

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name = "127.0.0.1"
        self.server_port = self.server_address[1]

argv = sys.argv[1:]
DEFAULT = ("Here they are, in order from the Sun:\n\n1. Mercury: the smallest planet "
           "and the closest to the Sun.\n2. Venus: the hottest planet.")
# the real binary hashes itself and names its compiler (src/provenance.c)
BUILD = {"binary_sha256": "ab" * 32, "compiler": "13.3.0"}

if "--caps" in argv:
    if os.environ.get("FAKE_RUNNER_CAPS"):
        with open(os.environ["FAKE_RUNNER_CAPS"], encoding="utf-8") as f:
            print(json.dumps(json.load(f)))
        sys.exit(0)
    print(json.dumps({"version": "9.8.7", "os": "macos", "arch": "arm64",
                      "cpu_cores": 8,
                      "gpu": {"backend": "metal", "name": "Fake M"}}))
    sys.exit(0)

if "--adapt-info" in argv:
    print(json.dumps({"architecture": "llama",
                      "adapter_serving": {"supported": True, "reason": None,
                                          "device_kernels": "metal"},
                      "training": {"supported": True, "reason": None,
                                   "host": "cpu"}}))
    sys.exit(0)

if "--serve" in argv:
    port = int(argv[argv.index("--port") + 1])
    gpu_off = "--gpu" in argv and argv[argv.index("--gpu") + 1] == "off"
    if os.environ.get("FAKE_RUNNER_NEMOCHONK"):
        # the family's own load summary: it names where the model runs, on the host route as well, and the
        # family prints no generic backend line
        where = "cpu" if gpu_off else os.environ["FAKE_RUNNER_NEMOCHONK"]
        # the file's default split (60 of 512 hot per layer) unless the backend says every expert is the device's
        hot = 0 if where == "cpu" else 60 if "+cpu(warm)" in where else 512
        placed = int(os.environ.get("FAKE_RUNNER_NC_PLACED", 28 * hot))
        print("nemochonk: 40 trunk blocks (32 GDP, 8 MQA, 4 DenseFFN, 28 Shortcut-MoE), "
              f"backend={where}, hot={hot}/512 experts, -c 512 -b 64 -t 12, routed experts: {placed} on the device, "
              f"{28 * (512 - hot)} on the CPU (28 MoE layers x 512)", file=sys.stderr, flush=True)
    if not gpu_off:
        if os.environ.get("FAKE_RUNNER_FALLBACK"):
            print("gpu: this model's MoE router has no Metal kernel - using CPU",
                  file=sys.stderr, flush=True)
        elif os.environ.get("FAKE_RUNNER_INKLING2"):
            inkling_backend = next((name for name in ("CUDA", "METAL")
                                    if os.environ.get(f"RUNNER_INKLING2_{name}") == "1"), None)
            if not inkling_backend:
                if os.environ.get("FAKE_RUNNER_CAPS"):
                    with open(os.environ["FAKE_RUNNER_CAPS"], encoding="utf-8") as cf:
                        b = (json.load(cf).get("gpu") or {}).get("backend", "").upper()
                    if b in ("CUDA", "METAL") and os.environ.get(f"RUNNER_INKLING2_{b}") in (None, ""):
                        inkling_backend = b
                elif os.environ.get("RUNNER_INKLING2_METAL") in (None, ""):
                    inkling_backend = "METAL"
            if inkling_backend:
                name = inkling_backend.title() if inkling_backend == "METAL" else inkling_backend
                print(f"inkling2_loop: the weights on {name} (Fake GPU): 12 tensors, 0.001 GB, their stored rows; "
                      "their products on the device", file=sys.stderr, flush=True)
            else:
                print("note: inkling2_loop runs on the CPU", file=sys.stderr, flush=True)
        elif os.environ.get("FAKE_RUNNER_NEMOCHONK"):
            pass  # its one line is printed below, with --gpu off too
        elif os.environ.get("FAKE_RUNNER_QWEN4"):
            if os.environ.get("RUNNER_QWEN4_METAL", "1") == "1":
                recurrence = os.environ["FAKE_RUNNER_QWEN4"]
                banner = ("gpu: Qwen4 Metal projections active; Metal attention and "
                          f"{recurrence} DeltaNet recurrence")
                if os.environ.get("FAKE_RUNNER_CRLF"):
                    sys.stderr.buffer.write((banner + "\r\n").encode())
                    sys.stderr.buffer.flush()
                else:
                    print(banner, file=sys.stderr, flush=True)
        else:
            print("gpu: Metal backend on Fake M (zero-copy weights)",
                  file=sys.stderr, flush=True)
    # the serving form of the load line (the one-shot prints "| 4 threads |")
    print("loaded fake | llama | 2 layers | ctx 512 | 4 threads (divided across "
          "slots) | 0.01s", file=sys.stderr, flush=True)
    lora = "--lora" in argv

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif (self.path == "/v1/runner/provenance"
                  and os.environ.get("FAKE_RUNNER_NO_PROVENANCE") != "1"):
                build = dict(BUILD)
                if os.environ.get("FAKE_RUNNER_NO_BUILD_SHA") == "1":
                    build["binary_sha256"] = None
                elif os.environ.get("FAKE_RUNNER_BUILD_SHA"):
                    build["binary_sha256"] = os.environ["FAKE_RUNNER_BUILD_SHA"]
                if os.environ.get("FAKE_RUNNER_NO_COMPILER") == "1":
                    build["compiler"] = ""
                elif os.environ.get("FAKE_RUNNER_COMPILER"):
                    build["compiler"] = os.environ["FAKE_RUNNER_COMPILER"]
                if os.environ.get("FAKE_RUNNER_COMMENT"):
                    build["comment"] = os.environ["FAKE_RUNNER_COMMENT"]
                if os.environ.get("FAKE_RUNNER_NO_FLAGS") != "1":
                    build["flags"] = os.environ.get("FAKE_RUNNER_FLAGS", "-O3 -mcpu=apple-m1")
                # the commit the binary was built from, as a stamped build
                # reports it (R6.67): FAKE_RUNNER_COMMIT, and FAKE_RUNNER_DIRTY=1
                # for a build whose tracked files differed from that commit
                if os.environ.get("FAKE_RUNNER_COMMIT"):
                    build["commit"] = os.environ["FAKE_RUNNER_COMMIT"]
                    build["dirty"] = os.environ.get("FAKE_RUNNER_DIRTY") == "1"
                self._send(200, {"object": "runner.provenance", "build": build})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if log := os.environ.get("FAKE_RUNNER_FALLBACK_LOG"):
                with open(log, "w", encoding="utf-8") as f:
                    f.write(os.environ.get("RUNNER_GPU_FALLBACK", "unset"))
            if message := os.environ.get("FAKE_RUNNER_RUNTIME_FALLBACK"):
                print("gpu: test failure" + message, file=sys.stderr, flush=True)
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            log = os.environ.get("FAKE_RUNNER_REQUEST_LOG")
            if log:
                with open(log, "ab") as f:
                    f.write(raw + b"\n")
            if self.path == "/v1/completions":
                self._send(200, {"choices": [{"text": os.environ.get("FAKE_RUNNER_TEXT", DEFAULT)}]})
                return
            if self.path != "/v1/chat/completions":
                self._send(404, {"error": "not found"})
                return
            req = json.loads(raw)
            text = os.environ.get("FAKE_RUNNER_TEXT", DEFAULT)
            if lora:
                text += " (adapter applied)"
            message = {"role": "assistant", "content": text}
            if "FAKE_RUNNER_REASONING" in os.environ:
                message["reasoning_content"] = os.environ["FAKE_RUNNER_REASONING"]
            self._send(200, {"object": "chat.completion",
                             "choices": [{"index": 0, "finish_reason": "length",
                                          "message": message}],
                             "usage": {"prompt_tokens": 30,
                                       "completion_tokens": req.get("max_tokens")}})

        def log_message(self, *a):
            pass

    if delay := os.environ.get("FAKE_RUNNER_START_DELAY"):
        time.sleep(float(delay))
    server = LoopbackServer(("127.0.0.1", port), Handler)
    print(listening_banner(port), file=sys.stderr, flush=True)

    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    # Windows: the harness asks a server to stop with CTRL_BREAK, which Python
    # raises as SIGBREAK; unhandled, Windows ends the process with 0xC000013A
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, stop)
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
    sys.exit(0)

print("fake runner: unexpected arguments %r" % (argv,), file=sys.stderr)
sys.exit(2)
