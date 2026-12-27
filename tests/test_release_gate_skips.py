"""The release gate's skip allowlist (R6.152.8): its format, the C log scan and the root pytest hook.

Under the release gate a skip fails unless tests/release-gate-skips.txt names it for this platform with its
reason, and an entry for this platform that matches nothing fails too. These tests run the mechanism on
throwaway inputs: a hand-written allowlist, a synthetic make log, and a test file run under the hook through
its allowlist seam (RUNNER_RELEASE_GATE_ALLOWLIST). The committed allowlist itself is checked to parse.
"""
import os
import pathlib
import json
import re
import subprocess
import sys
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release_gate_skips as gate  # noqa: E402


def test_the_committed_allowlist_parses():
    entries = gate.load()
    assert all(e["reason"].startswith(("platform:", "design:")) for e in entries)


@pytest.mark.parametrize("line, words", [
    ("pytest | linux | tests/x.py::t | no device", "kind \\| where"),
    ("unit | linux | tests/x.py::t | no device | design: why", "kind"),
    ("pytest | any | tests/x.py::t | no device | design: why", "platform"),
    ("pytest | plan9 | tests/x.py::t | no device | design: why", "platform"),
    ("pytest | linux:tpu | tests/x.py::t | no device | design: why", "platform"),
    ("pytest | linux | tests/x.py::t | no device | because", "reason starts with"),
    ("pytest | linux | tests/x.py::t | no device | design:", "reason starts with"),
    ("pytest | linux | tests/x.py::t |  | design: why", "empty subject or skip text"),
])
def test_a_malformed_entry_names_its_line(line, words):
    with pytest.raises(gate.AllowlistError, match=r"x:1: .*" + words):
        gate.parse(line, "x")


def test_where_reads_os_and_device():
    e = gate.parse("pytest | linux:cuda, darwin | t | why | platform: why")[0]
    assert gate.applies(e, "linux", "cuda") and gate.applies(e, "darwin", "metal")
    assert not gate.applies(e, "linux", "none") and not gate.applies(e, "win32", "cuda")


def test_an_entry_matches_the_test_and_its_skip_text():
    entries = gate.parse("pytest | linux | tests/t_metal.py::* | no Metal device | platform: Metal is macOS's")
    assert gate.match(entries, "tests/t_metal.py::test_a", "no Metal device")
    # a new case in the listed file that skips for another reason is not covered
    assert gate.match(entries, "tests/t_metal.py::test_new", "fixture missing") is None


def test_a_test_skipped_on_every_release_platform_cannot_be_listed():
    entries = gate.parse(textwrap.dedent("""\
        pytest | linux:cuda, win32:cuda | tests/t.py::test_a | why | platform: not here
        pytest | darwin:metal | tests/t.py::test_a | why | platform: nor here
        pytest | linux:cuda | tests/t.py::test_b | why | platform: runs on the other two
        """))
    problems = gate.check_list(entries)
    assert len(problems) == 1 and "tests/t.py::test_a" in problems[0], problems
    assert "darwin:metal (a release platform)" == gate.platform_note("darwin", "metal")
    assert "NOT a release platform" in gate.platform_note("linux", "none")


# this host's OS, every device: the hook's own device reading is not what these tests are about
HERE = gate.platform_os()

LOG = textwrap.dedent("""\
    ./test-kv-tol test.gguf
      q8-cpu       skipped (asked kv_q8=1, got kv_q8=0)
    kv-tol: test.gguf | 192 tokens
      q8 cpu gate        : skipped (q8 unavailable)
    kv-tol: ok
    ./test-kv-tol .build\\617602834\\test-kv-lazy-h32.gguf
    kv-tol: ok
    RUNNER_METAL_MVG=0 ./test-mv-tol.exe test-q4k.gguf --batch 2
    mv-tol: ok (skipped)
    python -m pytest -q tests/test_x.py
    3 passed, 2 skipped in 0.1s
    SKIPPED [1] tests/test_x.py:4: no device
    """)


def test_a_skip_line_is_keyed_by_the_command_above_it():
    assert gate.c_skips(LOG) == [
        ("./test-kv-tol test.gguf", "q8-cpu skipped (asked kv_q8=1, got kv_q8=0)"),
        ("./test-kv-tol test.gguf", "q8 cpu gate : skipped (q8 unavailable)"),
        # the build hash and .exe normalised away, pytest's own lines left to the pytest hook
        ("RUNNER_METAL_MVG=0 ./test-mv-tol test-q4k.gguf --batch 2", "mv-tol: ok (skipped)"),
    ]


def test_inkling_expert_arithmetic_comparison_is_not_a_skipped_gate():
    passed = ("train-gpu metal inkling2 experts: rows and every-term chains byte-equal "
              "(32 skip/no-skip differences seen), identity slots, a two-slot bound, "
              "a failed call kept dx and turned them off")
    skipped = "train-gpu metal inkling2 experts: SKIP (no device)"
    assert gate.c_skips("./test-train-gpu\n" + passed + "\n" + skipped + "\n") == [
        ("./test-train-gpu", skipped),
    ]


def test_generated_ptx_skip_is_keyed_by_its_script():
    log = """./test-inkling2-cuda-bin
ok: Inkling 2 CUDA check
/path/to/venv/bin/python scripts/check-generated.py
ok: src/kernels_metal.h matches its source
skip: src/kernels.ptx is not present; src/kernels_ptx.h target is checked separately
"""
    assert gate.c_skips(log) == [
        ("scripts/check-generated.py",
         "skip: src/kernels.ptx is not present; src/kernels_ptx.h target is checked separately"),
    ]


def test_nested_hybrid_metal_skips_are_keyed_by_their_targets():
    log = """./test-attn-bw
/usr/bin/make --no-print-directory test-metal-qwen4 PYTHON="python3"
qwen4 metal: SKIP (Metal-only backend)
make.exe --no-print-directory test-inkling2-metal PYTHON="python3"
quantize: test-inkling2-wide-f32.gguf -> test-inkling2-wide-q6k.gguf
inkling2 metal: SKIP (Metal-only backend)
make --no-print-directory test-vision-lora-metal PYTHON="python3"
test-vision-lora-metal: skipped (not a Metal build)
make --no-print-directory test-metal-dflash PYTHON="python3"
dflash metal: SKIP (Metal-only backend)
make.exe --no-print-directory test-metal-mamba2 PYTHON="python3"
test-metal-mamba2 skipped: macOS-only backend
"""
    assert gate.c_skips(log) == [
        ("test-metal-qwen4", "qwen4 metal: SKIP (Metal-only backend)"),
        ("test-inkling2-metal", "inkling2 metal: SKIP (Metal-only backend)"),
        ("test-vision-lora-metal", "test-vision-lora-metal: skipped (not a Metal build)"),
        ("test-metal-dflash", "dflash metal: SKIP (Metal-only backend)"),
        ("./test-attn-bw", "test-metal-mamba2 skipped: macOS-only backend"),
    ]


def test_vision_lora_and_dflash_metal_skips_are_cuda_only():
    entries = gate.load()
    for target, message in (
        ("test-vision-lora-metal", "test-vision-lora-metal: skipped (not a Metal build)"),
        ("test-metal-dflash", "dflash metal: SKIP (Metal-only backend)"),
    ):
        for system in ("linux", "win32"):
            cuda = gate.for_platform(entries, "c", system, "cuda")
            assert gate.match(cuda, target, message)
            assert not gate.match(cuda, target, message + " after a device error")
        metal = gate.for_platform(entries, "c", "darwin", "metal")
        assert not gate.match(metal, target, message)


def test_cuda_vmm_device_skip_is_metal_only():
    entries = gate.load()
    command = "./test-cuda-vmm-bin .build/2666039867/test-vmm-moe256-q8.gguf"
    message = "skip: test-cuda-vmm (no CUDA VMM device available)"
    subject, reason = gate.c_skips(command + "\n" + message)[0]
    assert gate.match(gate.for_platform(entries, "c", "darwin", "metal"), subject, reason)
    for system in ("linux", "win32"):
        assert not gate.match(gate.for_platform(entries, "c", system, "cuda"), subject, reason)


def test_the_c_check_fails_an_unlisted_line_and_an_unmatched_entry():
    entries = gate.parse(textwrap.dedent("""\
        c | darwin | ./test-kv-tol test.gguf | q8* | design: test.gguf's heads are 16 wide
        c | linux | *test-mv-tol* | mv-tol: ok (skipped) | platform: the fast route is Metal's
        c | darwin | ./test-tc-tol test.gguf | * | design: an entry nothing matches
        """))
    problems = gate.check_c_log(LOG, entries, "darwin", "metal")
    assert any("no allowlist entry" in p and "mv-tol: ok (skipped)" in p for p in problems), problems
    assert any("matched no skip line" in p and "test-tc-tol" in p for p in problems), problems
    assert not any("q8" in p for p in problems), problems   # both q8 lines are listed
    linux = gate.check_c_log(LOG, entries, "linux", "cuda")
    assert sum("no allowlist entry" in p for p in linux) == 2 and not any("matched no" in p for p in linux), linux


SAMPLE = textwrap.dedent("""\
    import pytest

    def test_listed():
        pytest.skip("listed reason")

    def test_unlisted():
        pytest.skip("nobody argued for this")

    @pytest.mark.xfail(reason="known")
    def test_xfail():
        assert False

    def test_passes():
        pass
    """)


def _run(tmp_path, allowlist, gate_on=True):
    (tmp_path / "test_sample.py").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "allow.txt").write_text(allowlist, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
    if gate_on:
        env["RUNNER_RELEASE_GATE"] = "1"
        env["RUNNER_RELEASE_GATE_ALLOWLIST"] = str(tmp_path / "allow.txt")
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
                           "test_sample.py"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)


def test_the_hook_fails_an_unlisted_skip_and_keeps_a_listed_one(tmp_path):
    p = _run(tmp_path, f"pytest | {HERE} | test_sample.py::test_listed | listed reason | design: the listed case\n"
                       # the right test with another skip text: not covered
                       f"pytest | {HERE} | test_sample.py::test_unlisted | another reason | design: not this skip\n")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "1 failed" in p.stdout and "1 skipped" in p.stdout and "1 xfailed" in p.stdout, p.stdout
    assert "release gate: skipped on" in p.stdout and "nobody argued for this" in p.stdout, p.stdout
    assert re.search(r"release gate on \S+.*: 1 passed, 1 skipped-listed, 1 skipped-unlisted", p.stdout), p.stdout


def test_without_the_gate_a_skip_is_a_skip(tmp_path):
    p = _run(tmp_path, "", gate_on=False)
    assert p.returncode == 0 and "2 skipped" in p.stdout, p.stdout + p.stderr


def test_an_entry_that_matches_no_test_of_a_collected_file_fails(tmp_path):
    p = _run(tmp_path, f"pytest | {HERE} | test_sample.py::test_listed | listed reason | design: the listed case\n"
                       f"pytest | {HERE} | test_sample.py::test_unlisted | nobody argued for this | design: listed too\n"
                       f"pytest | {HERE} | test_sample.py::test_gone | gone | design: a test that was removed\n"
                       f"pytest | {HERE} | test_other.py::test_elsewhere | elsewhere | design: a file not collected\n")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "matches no collected test" in p.stderr and "test_gone" in p.stderr, p.stderr
    assert "test_elsewhere" not in p.stderr, p.stderr
    assert not re.search(r"\b\d+ failed", p.stdout.splitlines()[-1]), p.stdout   # the two listed skips stay skips


MODSKIP = 'import pytest\n\npytest.importorskip("no_such_module_r6152_8")\n\n\ndef test_never_runs():\n    pass\n'


def _run_modskip(tmp_path, allowlist):
    (tmp_path / "test_modskip.py").write_text(MODSKIP, encoding="utf-8")
    (tmp_path / "allow.txt").write_text(allowlist, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
    env["RUNNER_RELEASE_GATE"] = "1"
    env["RUNNER_RELEASE_GATE_ALLOWLIST"] = str(tmp_path / "allow.txt")
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
                           "test_modskip.py"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)


def test_a_module_skipped_at_collection_is_held_to_the_list(tmp_path):
    """A whole file skipped while it is collected (importorskip, a module-level skip) never reaches a
    test's report; it is a skip all the same, and the gate fails it unless the list names the file."""
    p = _run_modskip(tmp_path, "")
    assert p.returncode == 1, p.stdout + p.stderr
    assert "release gate: test_modskip.py was skipped while it was collected" in p.stderr, p.stderr
    assert re.search(r"release gate on \S+.*: 0 passed, 0 skipped-listed, 1 skipped-unlisted", p.stdout), p.stdout
    p = _run_modskip(tmp_path, f"pytest | {HERE} | test_modskip.py | could not import 'no_such_module_r6152_8'* | "
                               "design: a module the test needs\n")
    assert p.returncode == 5, p.stdout + p.stderr   # pytest's own "no test ran", not the gate's 1
    assert re.search(r"release gate on \S+.*: 0 passed, 1 skipped-listed, 0 skipped-unlisted", p.stdout), p.stdout


@pytest.mark.parametrize("reason, ok", [
    ("platform: the case is a CUDA host's; runs on linux:cuda", True),
    ("platform: the case is a CUDA host's", False),                 # no platform named that runs it
    ("platform: runs on darwin:metal", False),                      # the entry's own platform
    ("platform: runs on freebsd:none", False),                      # not a release platform
])
def test_a_deselection_names_the_platform_that_runs_the_test(reason, ok):
    """A test this platform deselects (-k, --deselect) is listed like a skip, with the
    skip text `deselected`, and its reason names the release platform that does run it."""
    line = f"pytest | darwin:metal | tests/test_x.py::test_y | deselected | {reason}\n"
    if ok:
        assert gate.parse(line)[0]["text"] == "deselected"
    else:
        with pytest.raises(gate.AllowlistError, match="deselect"):
            gate.parse(line)


def _run_deselect(tmp_path, allowlist):
    (tmp_path / "test_sample.py").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "allow.txt").write_text(allowlist, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
    env["RUNNER_RELEASE_GATE"] = "1"
    env["RUNNER_RELEASE_GATE_ALLOWLIST"] = str(tmp_path / "allow.txt")
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
                           "test_sample.py", "--deselect", "test_sample.py::test_passes"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)


def test_a_deselected_test_is_held_to_the_list(tmp_path):
    listed = (f"pytest | {HERE} | test_sample.py::test_listed | listed reason | design: the listed case\n"
              f"pytest | {HERE} | test_sample.py::test_unlisted | nobody argued for this | design: listed too\n")
    p = _run_deselect(tmp_path, listed)
    assert p.returncode == 1, p.stdout + p.stderr
    assert "release gate: test_sample.py::test_passes was deselected" in p.stderr, p.stderr
    other = next(rp for rp in gate.RELEASE_PLATFORMS if not rp.startswith(HERE))
    p = _run_deselect(tmp_path, listed + f"pytest | {HERE} | test_sample.py::test_passes | deselected | "
                                          f"design: a sample; runs on {other}\n")
    assert p.returncode == 0, p.stdout + p.stderr
    assert re.search(r"release gate on \S+.*: 0 passed, 3 skipped-listed, 0 skipped-unlisted", p.stdout), p.stdout


def test_the_record_holds_every_skip_the_gate_judged(tmp_path):
    """RUNNER_RELEASE_GATE_RECORD=FILE appends one JSON line per skip the gate judged, in every pytest
    session of a run (make's own pytest steps too), so a platform's list can be built from one run."""
    rec = tmp_path / "record.jsonl"
    (tmp_path / "test_sample.py").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "test_modskip.py").write_text(MODSKIP, encoding="utf-8")
    (tmp_path / "allow.txt").write_text(f"pytest | {HERE} | test_sample.py::test_listed | listed reason | "
                                        "design: the listed case\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
    env.update(RUNNER_RELEASE_GATE="1", RUNNER_RELEASE_GATE_ALLOWLIST=str(tmp_path / "allow.txt"),
               RUNNER_RELEASE_GATE_RECORD=str(rec))
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
                    "test_sample.py", "test_modskip.py", "--deselect", "test_sample.py::test_passes"],
                   cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    got = {(r["subject"], r["text"], r["listed"]) for r in map(json.loads, rec.read_text().splitlines())}
    assert ("test_sample.py::test_listed", "listed reason", True) in got, got
    assert ("test_sample.py::test_unlisted", "nobody argued for this", False) in got, got
    assert ("test_sample.py::test_passes", "deselected", False) in got, got
    assert any(s == "test_modskip.py" and t.startswith("could not import") and not l for s, t, l in got), got
    # the record's platform is the key `<os>:<device>`, on a release platform or not (platform_note is
    # display text: its first word kept a comma on a host that is not one, "linux:none,", the hosted CI's)
    assert {r["platform"] for r in map(json.loads, rec.read_text().splitlines())} == {
        f"{gate.platform_os()}:{gate.platform_device()}"}


def test_the_c_scan_leaves_pytest_failure_output_to_the_pytest_hook():
    """A gated pytest step inside a C target fails with the hook's own words ("release gate: skipped
    on ...", pytest's FAILED/E lines); the C scan read them as skip lines of the command above."""
    log = ("./test-metal-ownership\n"
           "FAILED tests/test_moe.py::test_partial_expert_counts_are_reported - release gate: skipped on\n"
           "E   release gate: skipped on darwin:metal without an entry in tests/release-gate-skips.txt (x)\n"
           "release gate: skipped on darwin:metal without an entry in tests/release-gate-skips.txt (x)\n"
           "skip: a real skip line\n")
    assert [line for _, line in gate.c_skips(log)] == ["skip: a real skip line"]


def test_the_record_mode_records_and_changes_no_result(tmp_path):
    """RUNNER_RELEASE_GATE=record is the collection pass a platform's list is built from: every skip is
    recorded, and nothing fails for it (a gated make stops at its first failing step)."""
    rec = tmp_path / "record.jsonl"
    (tmp_path / "test_sample.py").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "allow.txt").write_text("", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
    env.update(RUNNER_RELEASE_GATE="record", RUNNER_RELEASE_GATE_ALLOWLIST=str(tmp_path / "allow.txt"),
               RUNNER_RELEASE_GATE_RECORD=str(rec))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
                        "test_sample.py"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "2 skipped" in p.stdout, p.stdout + p.stderr
    assert len(rec.read_text().splitlines()) == 2


@pytest.mark.parametrize("reason, ok", [
    ("design: test.gguf's heads are 16 wide; test-q4k, test-q40 and the head-32 line run this arm", True),
    ("design: gate 17 compares a recurrent state, and this file has none; the test-prefill-rec-* files run it", True),
    ("design: gate 17 compares a recurrent state, and this file has none", False),   # where does it run?
])
def test_a_c_entry_on_every_release_platform_names_where_the_arm_runs(reason, ok):
    """A C skip on every release platform is a design entry for one file or case; it must say which
    file or command does run that arm (`... test-<name> ... run(s) ...`), or the arm may run nowhere."""
    where = ", ".join(gate.RELEASE_PLATFORMS)
    line = f"c | {where} | ./test-kv-tol test.gguf | q8 tolerance gate : skipped | {reason}\n"
    if ok:
        assert gate.parse(line)[0]["kind"] == "c"
    else:
        with pytest.raises(gate.AllowlistError, match="every release platform"):
            gate.parse(line)
    # on fewer platforms the reason is free
    gate.parse(f"c | darwin:metal | ./test-kv-tol test.gguf | q8 tolerance gate : skipped | {reason}\n")


def test_an_unreadable_runner_is_an_error_not_no_device(tmp_path, monkeypatch):
    """R6.152.8: an explicit --runner that does not exist, cannot be run, or whose --caps cannot be read
    is an error; "none" is only what the binary itself reports. It returned "none" for each, and a
    relative `--runner ./runner` graded a CUDA host as linux:none: every one of its 66 skip lines was
    then held to no entry of its own."""
    monkeypatch.chdir(tmp_path)
    text = tmp_path / "not-a-runner.txt"
    text.write_text("not a program\n")
    for runner in ("./no-such-runner", str(text), sys.executable):   # missing, not runnable, --caps fails
        with pytest.raises(gate.RunnerUnreadable):
            gate.platform_device(runner)
    log = tmp_path / "gates.log"
    log.write_text("./test-x\nskipped: something\n")
    assert gate.main(["--c-log", str(log), "--runner", "./no-such-runner"]) == 2


def test_a_relative_runner_is_the_file_it_names(monkeypatch):
    """`--runner ./runner` reads that file's --caps, whatever the PATH holds: the device it reports,
    or "none" only when it reports none."""
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.is_file():
        pytest.skip("needs the runner binary (make runner)")
    caps = json.loads(subprocess.run([str(exe), "--caps"], capture_output=True, timeout=60).stdout)
    want = (caps.get("gpu") or {}).get("backend") or "none"
    monkeypatch.chdir(ROOT)
    assert gate.platform_device("./" + exe.name) == want
    assert gate.platform_device(exe.name) == want


FAILED_TAILS = [
    # make stopped (or, under -k, went on) after a failed recipe: test-python-deps, root-pytest
    "make: *** [test-python-deps] Error 1",
    "make[1]: *** [Makefile:5212: test-python] Error 2",
    "/usr/bin/make: *** [test] Error 2",
    # ci-run.py's status line for a pytest step that failed or timed out
    "root-pytest: 412.07s, exit 1, timeout=False",
    "root-pytest: 2400.00s, exit -9, timeout=True",
    # pytest's own words: a failed or errored test, the hook's usage error, a crash, an interrupted run
    "FAILED tests/test_moe.py::test_counts - release gate: skipped on linux:cuda without an entry",
    "ERROR tests/test_x.py - ModuleNotFoundError: No module named 'pytest_timeout'",
    "ERROR: release gate: ./runner: no runner binary there to read the device from",
    "INTERNALERROR> Traceback (most recent call last):",
    "Interrupted: 1 error during collection",
    "==== 1 failed, 3923 passed, 254 skipped in 889.60s (0:14:49) ====",
    "2 errors in 0.31s",
]


@pytest.mark.parametrize("tail", FAILED_TAILS)
def test_the_c_check_fails_a_log_that_shows_a_failed_step(tail, monkeypatch, tmp_path):
    """R6.152.8, an independent review: test-gates-core ran to its end, every C skip line listed, and then
    test-python failed. The checklist's `make ... | tee` returned tee's 0 and the C check, which
    left pytest's failure lines to the pytest hook, passed too. The C check now fails a log that
    shows a failed step."""
    monkeypatch.setattr(gate, "platform_os", lambda: "darwin")
    monkeypatch.setattr(gate, "platform_device", lambda runner=None: "metal")
    allow = tmp_path / "allow.txt"
    allow.write_text("c | darwin:metal | ./test-kv-tol test.gguf | q8 cpu gate : skipped (q8 unavailable) "
                     "| platform: q8 is off here\n", encoding="utf-8")
    head = "./test-kv-tol test.gguf\nq8 cpu gate : skipped (q8 unavailable)\nkv-tol: ok\n"
    log = tmp_path / "gates.log"
    log.write_text(head, encoding="utf-8")
    assert gate.main(["--c-log", str(log), "--allowlist", str(allow)]) == 0     # the step that passed
    log.write_text(head + tail + "\n", encoding="utf-8")
    assert gate.main(["--c-log", str(log), "--allowlist", str(allow)]) == 1, tail
    assert any(tail in p for p in gate.check_c_log(log.read_text(), gate.load(allow), "darwin", "metal"))


@pytest.mark.parametrize("line", [
    "make: *** [test-x] Error 1 (ignored)",               # a `-` recipe line: make goes on, by design
    "root-pytest: 876.69s, exit 0, timeout=False",
    "3958 passed, 254 skipped, 44 subtests passed in 889.60s (0:14:49)",
    "check-fuzz: 0 failed, 12 ok",
])
def test_a_passing_step_is_not_a_failed_one(line):
    assert gate.c_failures(line + "\n") == []


def test_the_checklist_gate_pipelines_keep_makes_exit_status():
    """R6.152.8, an independent review: without pipefail, `make ... | tee LOG` exits with tee's status, 0 whatever make
    did. Every gate pipeline in the release checklist sets pipefail first, in the same block."""
    doc = (ROOT / "docs" / "release-checklist.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```(?:sh|bash)?\n(.*?)```", doc, re.S)
    gated = [b for b in blocks if re.search(r"RUNNER_RELEASE_GATE=1 make\b.*\| *tee\b", b)]
    assert len(gated) == 2, gated     # the macOS step and the CUDA step
    for b in gated:
        tee = re.search(r"RUNNER_RELEASE_GATE=1 make\b.*\| *tee\b", b).start()
        assert "set -o pipefail" in b[:tee], b


@pytest.mark.parametrize("platform", ["msys", "cygwin", "freebsd14", "aix"])
def test_an_unknown_os_is_an_error_not_linux(platform, monkeypatch, tmp_path):
    """R6.152.8, an independent review: MSYS2's /usr/bin/python3 reports sys.platform "msys" on a Windows host, and
    platform_os() read every platform it did not know as linux: a Windows host was then judged by
    linux:cuda's entries. An OS the gate does not know is an error."""
    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(gate.PlatformUnknown, match=platform):
        gate.platform_os()
    log = tmp_path / "gates.log"
    log.write_text("./test-x\nkv-tol: ok\n")
    assert gate.main(["--c-log", str(log)]) == 2


@pytest.mark.parametrize("platform, want", [("linux", "linux"), ("darwin", "darwin"), ("win32", "win32")])
def test_the_known_oses(platform, want, monkeypatch):
    monkeypatch.setattr(sys, "platform", platform)
    assert gate.platform_os() == want


def test_the_plugin_ends_the_run_on_an_unknown_os(monkeypatch):
    sys.path.insert(0, str(ROOT / "tests"))
    import release_gate_plugin as plugin
    monkeypatch.setenv("RUNNER_RELEASE_GATE", "1")
    monkeypatch.setattr(sys, "platform", "msys")
    monkeypatch.setattr(plugin, "_STATE", dict(plugin._STATE))
    with pytest.raises(pytest.UsageError, match=r"^release gate: .*msys"):
        plugin.pytest_configure(None)


def test_the_plugin_ends_the_run_when_there_is_no_runner_to_read(tmp_path, monkeypatch):
    """The pytest hook's other caller of platform_device: with no runner binary it raised inside the
    hook. It ends the session with the reason (pytest.UsageError, no traceback), never judging the run
    by the "none" platform's entries as it used to."""
    sys.path.insert(0, str(ROOT / "tests"))
    import release_gate_plugin as plugin
    monkeypatch.setenv("RUNNER_RELEASE_GATE", "1")
    monkeypatch.setattr(plugin.gate, "ROOT", tmp_path)          # a tree with no runner binary
    monkeypatch.setattr(plugin, "_STATE", dict(plugin._STATE))
    with pytest.raises(pytest.UsageError, match=r"^release gate: .*no runner binary there to read the device from"):
        plugin.pytest_configure(None)


# ---------------------------------------------------------------- R6.152.10


def test_python_tests_loads_the_release_gate_plugin(tmp_path):
    """Advisor #4: python/tests/ runs inside `make test-python`, so its conftest loads
    release_gate_plugin and anchors nodeids to `python/tests/...`."""
    allow = tmp_path / "allow.txt"
    allow.write_text("", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "python" / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["RUNNER_RELEASE_GATE"] = "1"
    env["RUNNER_RELEASE_GATE_ALLOWLIST"] = str(allow)
    # Deselect one case in python/tests/test_update_check.py (works on every OS):
    # before R6.152.10, python/tests never loaded the plugin and exited 0.
    p = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "python/tests/test_update_check.py", "-k", "not test_update_check_does_not_exist_sentinel_x"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert "release gate on " in p.stdout, p.stdout

    # Deselect every case in python/tests/test_update_check.py via -k:
    # before R6.152.10, python/tests never loaded the plugin and exited without gate failure.
    p3 = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "python/tests/test_update_check.py", "-k", "nonexistent_filter_r6152_10"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )
    assert p3.returncode == 1, p3.stdout + p3.stderr
    assert "release gate: python/tests/test_update_check.py::" in p3.stderr, p3.stderr


def test_check_list_joins_wildcards_hierarchy_deselections_and_c_entries():
    """Advisor #6: check_list joins pytest subjects by pattern/hierarchy coverage, verifies
    deselections' `runs on` target does not also skip the test, catches cross-line C skips
    across all release platforms, and checks C `; test-<name>` references against Makefile."""
    # Wildcard + exact across all three release platforms
    e_wild = gate.parse(textwrap.dedent("""\
        pytest | linux:cuda, win32:cuda | tests/test_x.py::* | why | platform: not cuda
        pytest | darwin:metal | tests/test_x.py::test_y | why | platform: not metal
    """))
    p_wild = gate.check_list(e_wild)
    assert any("tests/test_x.py::test_y" in p and "[1, 2]" in p for p in p_wild), p_wild

    # Module-level + item-level across all three release platforms
    e_mod = gate.parse(textwrap.dedent("""\
        pytest | linux:cuda, win32:cuda | tests/test_x.py | no mod | platform: not cuda
        pytest | darwin:metal | tests/test_x.py::test_y | why | platform: not metal
    """))
    p_mod = gate.check_list(e_mod)
    assert any("tests/test_x.py::test_y" in p and "[1, 2]" in p for p in p_mod), p_mod

    # Class-level + method-level across all three release platforms
    e_cls = gate.parse(textwrap.dedent("""\
        pytest | linux:cuda, win32:cuda | tests/test_x.py::TestC | no cls | platform: not cuda
        pytest | darwin:metal | tests/test_x.py::TestC::test_m | why | platform: not metal
    """))
    p_cls = gate.check_list(e_cls)
    assert any("tests/test_x.py::TestC::test_m" in p and "[1, 2]" in p for p in p_cls), p_cls

    # Deselection claiming `runs on darwin:metal` while darwin:metal skips it via wildcard
    e_des = gate.parse(textwrap.dedent("""\
        pytest | linux:cuda | tests/test_x.py::test_y | deselected | platform: not linux; runs on darwin:metal
        pytest | darwin:metal | tests/test_x.py::* | why | platform: not metal
    """))
    p_des = gate.check_list(e_des)
    assert any("claims" in p or "claiming `runs on darwin:metal`" in p for p in p_des), p_des

    # C gate split across 2 lines covering all 3 release platforms without `; test-<name> runs`
    e_csplit = gate.parse(textwrap.dedent("""\
        c | linux:cuda, win32:cuda | ./test-foo | skipped | platform: not cuda
        c | darwin:metal | ./test-foo | skipped | platform: not metal
    """))
    p_csplit = gate.check_list(e_csplit)
    assert any("C gate ./test-foo" in p and "[1, 2]" in p for p in p_csplit), p_csplit

    # C gate on all 3 release platforms citing a nonexistent target/fixture
    e_cbad = gate.parse(
        "c | linux:cuda, win32:cuda, darwin:metal | ./test-foo | skipped | "
        "design: skipped here; test-nonexistent runs it\n"
    )
    p_cbad = gate.check_list(e_cbad)
    assert any("test-nonexistent" in p for p in p_cbad), p_cbad

    # C gate citing a real Makefile fixture passes
    e_cok = gate.parse(
        "c | linux:cuda, win32:cuda, darwin:metal | ./test-kv-tol | skipped | "
        "design: test.gguf heads are 16 wide; test-q4k runs it\n"
    )
    assert gate.check_list(e_cok) == []


def test_expected_suite_files_and_check_collected_catch_missing_files(tmp_path):
    """Advisor #7: RUNNER_RELEASE_GATE_EXPECT_FILES / SUITE fails when any expected test file
    was never collected, and `release_gate_skips.py --check-collected` verifies full suite
    collection across sessions."""
    (tmp_path / "test_a.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (tmp_path / "test_b.py").write_text("def test_ok2():\n    assert True\n", encoding="utf-8")
    (tmp_path / "allow.txt").write_text("", encoding="utf-8")
    col = tmp_path / "collected.txt"
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
    env.update(
        RUNNER_RELEASE_GATE="1",
        RUNNER_RELEASE_GATE_ALLOWLIST=str(tmp_path / "allow.txt"),
        RUNNER_RELEASE_GATE_EXPECT_FILES="test_a.py,test_b.py",
        RUNNER_RELEASE_GATE_COLLECTED=str(col),
    )
    p_miss = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
         "test_a.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert p_miss.returncode == 1, p_miss.stdout + p_miss.stderr
    assert "expected test file was never collected" in p_miss.stderr and "test_b.py" in p_miss.stderr, p_miss.stderr
    assert col.read_text(encoding="utf-8").splitlines() == ["test_a.py"]

    p_ok = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
         "test_a.py", "test_b.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert p_ok.returncode == 0, p_ok.stdout + p_ok.stderr

    # check_collected catches both uncollected expected files and allowlist entries for uncollected files
    entries = gate.parse(f"pytest | {HERE} | test_b.py::test_skip | why | design: example\n")
    probs = gate.check_collected({"test_a.py"}, entries, HERE, "cuda", expected_files={"test_a.py", "test_b.py"})
    assert any("expected test file was never collected" in p and "test_b.py" in p for p in probs), probs
    assert any("uncollected file" in p and "test_b.py::test_skip" in p for p in probs), probs
    assert gate.check_collected({"test_a.py", "test_b.py"}, entries, HERE, "cuda",
                                expected_files={"test_a.py", "test_b.py"}) == []

    # Real Makefile suite parsing finds both root and python suites
    root_files = gate.expected_suite_files("root")
    py_files = gate.expected_suite_files("python")
    assert "tests/test_release_gate_skips.py" in root_files and len(root_files) > 200
    assert "python/tests/test_client.py" in py_files


def test_never_run_xfails_are_judged_as_skips(tmp_path):
    """Advisor #9: `@pytest.mark.xfail(run=False)` and imperative `pytest.xfail(...)` never run
    assertions and are failed under RUNNER_RELEASE_GATE=1 unless allowlisted; an executed
    `@pytest.mark.xfail` whose body fails an assertion stays xfailed."""
    (tmp_path / "test_xf.py").write_text(textwrap.dedent("""\
        import pytest

        @pytest.mark.xfail(run=False, reason="not run")
        def test_notrun():
            assert True

        def test_imperative():
            pytest.xfail("imperative xfail")

        @pytest.mark.xfail(reason="executed xfail")
        def test_ran_and_failed():
            assert False
    """), encoding="utf-8")
    (tmp_path / "allow.txt").write_text("", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
    env.update(RUNNER_RELEASE_GATE="1", RUNNER_RELEASE_GATE_ALLOWLIST=str(tmp_path / "allow.txt"))
    p = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
         "test_xf.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert p.returncode == 1, p.stdout + p.stderr
    assert "1 failed" in p.stdout and "1 error" in p.stdout and "1 xfailed" in p.stdout, p.stdout
    assert re.search(r"release gate on \S+.*: 0 passed, 0 skipped-listed, 2 skipped-unlisted", p.stdout), p.stdout


def test_package_level_collection_skip_is_judged(tmp_path):
    """Advisor #9: a `pytest.Package` (Directory subclass, not Module) skipped during collection
    is judged like a module-level collection skip."""
    (tmp_path / "allow.txt").write_text("", encoding="utf-8")
    (tmp_path / "test_ok.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    pkg = tmp_path / "subpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "test_sub.py").write_text("def test_sub():\n    assert False\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text(textwrap.dedent("""\
        import pytest

        def pytest_collect_file(file_path, parent):
            if file_path.name == "test_sub.py":
                pytest.skip("package-level collect skip")
    """), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
    env.update(RUNNER_RELEASE_GATE="1", RUNNER_RELEASE_GATE_ALLOWLIST=str(tmp_path / "allow.txt"))
    p = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
         "test_ok.py", "subpkg"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert p.returncode == 1, p.stdout + p.stderr
    assert "release gate: subpkg was skipped while it was collected" in p.stderr, p.stderr
    assert re.search(r"release gate on \S+.*: 1 passed, 0 skipped-listed, 1 skipped-unlisted", p.stdout), p.stdout


def test_four_early_return_sites_use_skip_not_return():
    """Advisor #9: the four precondition-return test sites now call pytest.skip instead of
    silently returning and reporting pass."""
    import ast
    targets = [
        ("tests/test_metal_memory.py", "test_this_process_returns_its_memory_across_unload"),
        ("tests/test_kv_ring.py", "test_ring_gpu_contract_matches_the_backend"),
        ("tests/test_caps.py", "test_gpu_quant_report_matches_backend_support"),
        ("tests/test_server_banner.py", "test_startup_banner_lists_every_public_route"),
    ]
    for rel, fn_name in targets:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        bare_returns = [
            n.lineno for n in ast.walk(fn)
            if isinstance(n, ast.Return) and n.value is None
        ]
        assert not bare_returns, f"{rel}::{fn_name} still has bare return at lines {bare_returns}"


def test_xdist_worker_state_reaches_controller(tmp_path, monkeypatch):
    """Advisor #14: worker gate state (collection skips, deselections, stale entries, expected
    files, counts, and records) transfers via workeroutput -> pytest_testnodedown to the
    controller. Exercises the hook transfer directly everywhere, and also runs live
    `pytest -n 2 --dist loadfile` when pytest-xdist is installed."""
    import importlib.util
    import types

    sys.path.insert(0, str(ROOT / "tests"))
    import release_gate_plugin as plugin

    # 1. Direct worker -> controller merge test (runs even without pytest-xdist installed)
    rec = tmp_path / "rec.jsonl"
    monkeypatch.setenv("RUNNER_RELEASE_GATE", "1")
    monkeypatch.setenv("RUNNER_RELEASE_GATE_RECORD", str(rec))
    state = plugin._empty_state()
    state.update(
        on=True, enforce=True, is_controller=True, os=HERE, device="cuda",
        entries=gate.parse(f"pytest | {HERE} | test_a.py::test_gone | gone | design: removed\n"
                           f"pytest | {HERE} | test_a.py::test_s | ok | design: listed\n"),
        expected_files={"test_a.py", "test_b.py"},
    )
    monkeypatch.setattr(plugin, "_STATE", state)

    # Simulate two workers that both saw the same collection skip & deselection, split tests,
    # and neither collected test_b.py.
    w1 = types.SimpleNamespace(workeroutput={"release_gate": {
        "collected": ["test_a.py::test_ok", "test_a.py::test_s", "test_modskip.py"],
        "collected_files": ["test_a.py", "test_modskip.py"],
        "used": [2],
        "passed": 1,
        "test_listed": 1,
        "test_unlisted": 0,
        "collect_listed": [],
        "unlisted_files": [["test_modskip.py", "missing mod"]],
        "test_records": [{"platform": f"{HERE}:cuda", "subject": "test_a.py::test_s", "text": "ok", "listed": True}],
        "collect_records": [{"platform": f"{HERE}:cuda", "subject": "test_modskip.py", "text": "missing mod", "listed": False}],
    }})
    w2 = types.SimpleNamespace(workeroutput={"release_gate": {
        "collected": ["test_a.py::test_ok", "test_a.py::test_s", "test_modskip.py"],
        "collected_files": ["test_a.py", "test_modskip.py"],
        "used": [],
        "passed": 1,
        "test_listed": 0,
        "test_unlisted": 0,
        "collect_listed": [],
        "unlisted_files": [["test_modskip.py", "missing mod"]],
        "test_records": [],
        "collect_records": [{"platform": f"{HERE}:cuda", "subject": "test_modskip.py", "text": "missing mod", "listed": False}],
    }})
    plugin.pytest_testnodedown(w1, None)
    plugin.pytest_testnodedown(w2, None)
    session = types.SimpleNamespace(exitstatus=0, config=types.SimpleNamespace())
    plugin.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 1
    assert state["passed"] == 2 and state["test_listed"] == 1
    assert state["unlisted_files"] == [("test_modskip.py", "missing mod")]
    # Collect record deduplicated across both workers (1 test record + 1 collect record)
    assert len(rec.read_text(encoding="utf-8").splitlines()) == 2

    # 2. Live pytest-xdist subprocess proof when pytest-xdist is installed (CI & xdist envs)
    if importlib.util.find_spec("xdist") is not None:
        (tmp_path / "allow.txt").write_text("", encoding="utf-8")
        (tmp_path / "test_pass.py").write_text("def test_one(): pass\ndef test_two(): pass\n", encoding="utf-8")
        (tmp_path / "test_modskip.py").write_text(
            'import pytest\npytest.importorskip("no_such_module_xdist_r6152_10")\ndef test_x(): pass\n',
            encoding="utf-8",
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
        env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
        env.update(RUNNER_RELEASE_GATE="1", RUNNER_RELEASE_GATE_ALLOWLIST=str(tmp_path / "allow.txt"))
        p_mod = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-n", "2", "--dist", "loadfile",
             "-p", "release_gate_plugin", "-p", "no:cacheprovider", "test_pass.py", "test_modskip.py"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
        )
        assert p_mod.returncode == 1, p_mod.stdout + p_mod.stderr
        assert "2 passed, 0 skipped-listed, 1 skipped-unlisted" in p_mod.stdout, p_mod.stdout
        assert "test_modskip.py was skipped while it was collected" in p_mod.stderr, p_mod.stderr

        p_des = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-n", "2", "--dist", "loadfile",
             "-p", "release_gate_plugin", "-p", "no:cacheprovider",
             "test_pass.py", "--deselect", "test_pass.py::test_two"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
        )
        assert p_des.returncode == 1, p_des.stdout + p_des.stderr
        assert "1 passed, 0 skipped-listed, 1 skipped-unlisted" in p_des.stdout, p_des.stdout

        (tmp_path / "allow_stale.txt").write_text(
            f"pytest | {HERE} | test_pass.py::test_gone | gone | design: removed\n", encoding="utf-8",
        )
        env["RUNNER_RELEASE_GATE_ALLOWLIST"] = str(tmp_path / "allow_stale.txt")
        p_stale = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-n", "2", "--dist", "loadfile",
             "-p", "release_gate_plugin", "-p", "no:cacheprovider", "test_pass.py"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
        )
        assert p_stale.returncode == 1, p_stale.stdout + p_stale.stderr
        assert "matches no collected test" in p_stale.stderr and "test_pass.py::test_gone" in p_stale.stderr, p_stale.stderr


def test_norm_preserves_escaped_backslash_in_param_id(tmp_path):
    """R6.152.10: _norm() must normalize path separators before '::' only, preserving
    escaped backslashes (e.g. '\\n') inside parametrized test IDs."""
    (tmp_path / "test_param_bs.py").write_text(
        'import pytest\n'
        '@pytest.mark.parametrize("spec", ["0 0\\n0 1\\n1 2\\n"])\n'
        'def test_with_newline_param(spec):\n'
        '    pytest.skip("needs a CUDA device")\n',
        encoding="utf-8",
    )
    # fnmatch escapes '[' as '[[]', and the param ID carries literal '\n' as pytest formats it
    (tmp_path / "allow.txt").write_text(
        f"pytest | {HERE} | test_param_bs.py::test_with_newline_param[[]0 0\\n0 1\\n1 2\\n] | "
        f"needs a CUDA device | platform: synthetic escaped-backslash param ID case\n",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_RELEASE_GATE")}
    env["PYTHONPATH"] = str(ROOT / "tests") + os.pathsep + env.get("PYTHONPATH", "")
    env.update(RUNNER_RELEASE_GATE="1", RUNNER_RELEASE_GATE_ALLOWLIST=str(tmp_path / "allow.txt"))
    p = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "release_gate_plugin", "-p", "no:cacheprovider",
         "test_param_bs.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert "0 passed, 1 skipped-listed, 0 skipped-unlisted" in p.stdout, p.stdout
    assert "matches no collected test" not in p.stderr, p.stderr


def test_c_skips_ignores_junit_json_summary_lines():
    log = (
        "./test-attn-bw\n"
        '.build/ci/client-python.xml {"tests": 56, "skipped": 1, "failed": 0}\n'
        '.build/ci/moe.xml {"tests": 29, "skipped": 0, "failed": 0}\n'
    )
    assert gate.c_skips(log) == []
