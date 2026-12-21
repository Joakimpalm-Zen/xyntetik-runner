"""Build/gate contracts that must not silently turn a red run green."""
import ast
import os
import re
import pathlib
import shutil
import subprocess
import json
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from _nested_make import nested_make_env  # noqa: E402

# The classes below read the Makefile through `make` itself. A Windows shell
# outside MSYS2 (plain Git Bash, cmd) has no make on PATH, where these used to
# fail with FileNotFoundError; CI runs them from MSYS2, which has it (R1.23).
needs_make = unittest.skipUnless(
    shutil.which("make"), "needs GNU make on PATH (on Windows, MSYS2's "
    "C:/msys64/usr/bin/make.exe: run from the MSYS2 shell)")


@needs_make
class WarningPolicy(unittest.TestCase):
    def environment(self, mode):
        # R6.161.8: tests/_nested_make.py's environment (no make flags, no build configuration), CI on top in ci mode
        return nested_make_env(**({"CI": "true"} if mode == "ci" else {}))

    def probe(self, command, mode):
        compiler = next((c for c in ("cc", "gcc", "clang") if shutil.which(c)), None)
        if compiler is None:
            self.skipTest("needs a C compiler")
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            source = root / "warning.c"
            source.write_text('#warning R6_56_deliberate_warning\nint warning_fixture;\n')
            rules = root / "probe.mk"
            rules.write_text('.PHONY: warning-policy-probe\nwarning-policy-probe:\n\t'
                             + command + ' -c "' + source.as_posix() + '" -o "'
                             + (root / 'warning.o').as_posix() + '"\n')
            p = subprocess.run(["make", "-s", "-f", "Makefile", "-f", str(rules),
                                "warning-policy-probe", "CC=" + compiler,
                                "CFLAGS=-O0", "PYTHON=" + sys.executable]
                               + (["STRICT=1"] if mode == "strict" else []), cwd=ROOT,
                               env=self.environment(mode), capture_output=True, text=True)
            if mode == "plain":
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertTrue((root / "warning.o").exists())
            else:
                self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertFalse((root / "warning.o").exists())
            self.assertIn("R6_56_deliberate_warning", p.stderr)

    def test_hand_written_test_flags_follow_the_warning_mode(self):
        for mode in ("plain", "strict", "ci"):
            with self.subTest(mode=mode):
                self.probe("$(CC) -O0 -std=gnu11 -Wall", mode)

    def test_command_line_cflags_follow_the_warning_mode(self):
        for mode in ("plain", "strict", "ci"):
            with self.subTest(mode=mode):
                self.probe("$(CC) $(CFLAGS)", mode)

    def test_fuzzer_flags_follow_the_warning_mode(self):
        if not shutil.which("clang"):
            self.skipTest("libFuzzer compiler is not installed on this toolchain")
        for mode in ("plain", "strict", "ci"):
            with self.subTest(mode=mode):
                self.probe("$(FUZZ_CLANG) $(filter-out $(FUZZ_INSTRUMENTATION),$(FUZZ_FLAGS))",
                           mode)

    def test_recursive_make_keeps_the_same_compiler_identity(self):
        for mode in ("plain", "strict", "ci"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                rules = pathlib.Path(td) / "identity.mk"
                rules.write_text('.PHONY: warning-identity warning-child\n'
                                 'warning-identity:\n\t@echo "$(CC)"\n'
                                 '\t@$(MAKE) --no-print-directory -s -f Makefile -f "'
                                 + rules.as_posix() + '" warning-child\n'
                                 'warning-child:\n\t@echo "$(CC)"\n')
                p = subprocess.run(["make", "--no-print-directory", "-s", "-f", "Makefile",
                                    "-f", str(rules), "warning-identity",
                                    "CC=cc", "PYTHON=" + sys.executable]
                                   + (["STRICT=1"] if mode == "strict" else []), cwd=ROOT,
                                   env=self.environment(mode), capture_output=True, text=True,
                                   check=True)
                lines = p.stdout.strip().splitlines()
                self.assertEqual(len(lines), 2, p.stdout)
                self.assertEqual(lines[0], lines[1])
                self.assertEqual(lines[0].split().count("-Werror"), 0 if mode == "plain" else 1)


@needs_make
class SanitizerBuild(unittest.TestCase):
    def test_debug_instruments_transformations_and_aborts_on_ub(self):
        p = subprocess.run(["make", "-Bn", "debug"], cwd=ROOT, env=nested_make_env(),
                           capture_output=True, text=True, check=True)
        line = next(x for x in p.stdout.replace("\\\n", " ").splitlines() if " -o runner-debug " in x)
        self.assertIn("-fno-sanitize-recover=undefined", line)
        self.assertIn("-fno-omit-frame-pointer", line)
        self.assertIn("src/quantize.c", line)
        self.assertNotIn("quantize.o", line)
        self.assertNotIn("quants.o", line)


# R6.161.17: the synthetic trees' one workflow step, the roster's root: what it names is reached, so each tree's
# targets run as they did before the roster asked what runs; a tree that wants a target unreached leaves it out
_ROSTER_WORKFLOW = "  targets: probe\n      - run: make test test-python test-beta test-forgotten test-own\n"

class CommandGate(unittest.TestCase):
    def test_roster_refuses_an_empty_root_inventory(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for d in ("scripts", "tests/fuzz", ".github/workflows"):
                (root / d).mkdir(parents=True)
            script = root / "scripts/check-ci-roster.py"
            script.write_bytes((ROOT / "scripts/check-ci-roster.py").read_bytes())
            (root / "tests/fuzz/fuzz_probe.c").write_text("")
            (root / "Makefile").write_text("FUZZ_TARGETS = probe\n")
            (root / ".github/workflows/ci.yml").write_text(_ROSTER_WORKFLOW)
            result = subprocess.run([sys.executable, str(script)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)

    def test_roster_catches_an_unwired_test_and_duplicate_fuzz_group(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for d in ("scripts", "tests/fuzz", ".github/workflows"):
                (root / d).mkdir(parents=True)
            script = root / "scripts/check-ci-roster.py"
            script.write_bytes((ROOT / "scripts/check-ci-roster.py").read_bytes())
            (root / "tests/test_new.py").write_text("")
            (root / "tests/fuzz/fuzz_probe.c").write_text("")
            workflow = root / ".github/workflows/ci.yml"
            workflow.write_text(_ROSTER_WORKFLOW)
            make = root / "Makefile"
            make.write_text("FUZZ_TARGETS = probe\n# tests/test_new.py is not an execution entry\n")
            def run():
                return subprocess.run([sys.executable, str(script)], capture_output=True).returncode
            self.assertNotEqual(run(), 0)
            make.write_text("FUZZ_TARGETS = probe\ntest:\n\tpython -m pytest tests/test_new.py\n")
            self.assertEqual(run(), 0)
            workflow.write_text("  targets: probe probe\n")
            self.assertNotEqual(run(), 0)

    def _roster_tree(self, td, make_text):
        root = pathlib.Path(td)
        for d in ("scripts", "tests/fuzz", ".github/workflows"):
            (root / d).mkdir(parents=True)
        script = root / "scripts/check-ci-roster.py"
        script.write_bytes((ROOT / "scripts/check-ci-roster.py").read_bytes())
        for name in ("test_a.py", "test_lane.py", "test_own.py"):
            (root / "tests" / name).write_text("")
        (root / "tests/fuzz/fuzz_probe.c").write_text("")
        (root / ".github/workflows/ci.yml").write_text(_ROSTER_WORKFLOW)
        (root / "Makefile").write_text("FUZZ_TARGETS = probe\n" + make_text)
        p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def test_roster_wants_exact_membership_of_the_two_root_lists(self):
        """A root test named only on another lane's line is not in the root batch: the check must refuse it
        (#938's tests/test_build_math.py ran on the Metal lane alone). And a file in ROOT_PYTEST_EXCLUDE must be
        named by a target that runs it, or the exclusion is a way to run nothing."""
        lists = ("ROOT_PYTEST_TESTS = \\\n    tests/test_a.py\n\n"
                 "ROOT_PYTEST_EXCLUDE = \\\n    tests/test_own.py\n\n"
                 "test:\n\tpython -m pytest $(ROOT_PYTEST_TESTS)\n")
        own = "test-own:\n\tpython -m pytest tests/test_own.py\n"
        lane = "test-lane:\n\tpython -m pytest tests/test_kv.py tests/test_lane.py\n"
        with tempfile.TemporaryDirectory() as td:   # named only on another lane's line
            rc, out = self._roster_tree(td, lists + own + lane)
            self.assertNotEqual(rc, 0, out)
            self.assertIn("tests/test_lane.py", out)
        with tempfile.TemporaryDirectory() as td:   # the live control: in a list, it passes
            rc, out = self._roster_tree(td, lists.replace("tests/test_a.py\n", "tests/test_a.py \\\n"
                                                          "    tests/test_lane.py\n") + own)
            self.assertEqual(rc, 0, out)
        with tempfile.TemporaryDirectory() as td:   # excluded, and no target runs it
            rc, out = self._roster_tree(td, lists.replace("tests/test_a.py\n", "tests/test_a.py \\\n"
                                                          "    tests/test_lane.py\n"))
            self.assertNotEqual(rc, 0, out)
            self.assertIn("tests/test_own.py", out)

    def _reach_tree(self, td, make_text, workflow, script_edit=None):
        """A tree for R6.161.17's rules: its own workflow line and Makefile, test_a.py collected by the root suite,
        test_own.py excluded from it."""
        root = pathlib.Path(td)
        for d in ("scripts", "tests/fuzz", ".github/workflows"):
            (root / d).mkdir(parents=True, exist_ok=True)
        src = (ROOT / "scripts/check-ci-roster.py").read_text()
        (root / "scripts/check-ci-roster.py").write_text(script_edit(src) if script_edit else src)
        for name in ("test_a.py", "test_own.py"):
            (root / "tests" / name).write_text("")
        (root / "tests/fuzz/fuzz_probe.c").write_text("")
        (root / ".github/workflows/ci.yml").write_text("  targets: probe\n" + workflow)
        (root / "Makefile").write_text("FUZZ_TARGETS = probe\nROOT_PYTEST_TESTS = \\\n    tests/test_a.py\n"
                                       "ROOT_PYTEST_EXCLUDE = \\\n    tests/test_own.py\n"
                                       "test-python:\n\tpython -m pytest $(ROOT_PYTEST_TESTS)\n" + make_text)
        p = subprocess.run([sys.executable, str(root / "scripts/check-ci-roster.py")], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def test_roster_holds_that_a_named_file_runs_only_through_a_reached_target(self):
        """R6.161.17: tests/test_weight_io_bench.py was excluded from the root suite as run by its own target, which
        nothing called. A file runs when a target that runs it is REACHED: named by a workflow step or a CUDA gate
        step, or a prerequisite of one, or called through $(MAKE) by one."""
        own = "test-own:\n\tpython -m pytest tests/test_own.py\n"
        step = "      - run: make test-python\n"
        with tempfile.TemporaryDirectory() as td:   # named in a recipe that nothing reaches: run by nothing
            rc, out = self._reach_tree(td, own, step)
            self.assertNotEqual(rc, 0, out)
            self.assertIn("tests/test_own.py is run by nothing", out)
            self.assertIn("test-own runs pytest and no workflow step", out)
        for how, make_text, wf in (
                ("a workflow step names it", own, "      - run: make test-python test-own\n"),
                ("a reached target's prerequisite", own + "gates: test-own\n", "      - run: make test-python gates\n"),
                ("a reached recipe's $(MAKE)", own + "gates:\n\t$(MAKE) --no-print-directory test-own\n",
                 "      - run: make test-python gates\n")):
            with tempfile.TemporaryDirectory() as td:
                rc, out = self._reach_tree(td, make_text, wf)
                self.assertEqual(rc, 0, f"{how}: {out}")
        with tempfile.TemporaryDirectory() as td:   # a CUDA gate step
            (pathlib.Path(td) / "scripts").mkdir(parents=True)
            (pathlib.Path(td) / "scripts/cuda-gate.sh").write_text('DEVICE_STEPS="own:test-own"\n')
            rc, out = self._reach_tree(td, own, step)
            self.assertEqual(rc, 0, out)

    def test_roster_holds_that_an_uncalled_pytest_target_is_a_shortcut_of_root_files(self):
        """R6.161.17: a target that runs pytest and that nothing reaches is a shortcut: listed in PYTEST_SHORTCUTS,
        every file it runs collected by the root suite. One that runs a file the root suite does not collect is not
        a shortcut, listed or not; and the root suite must itself be run by a reached target."""
        step = "      - run: make test-python test-own\n"
        own = "test-own:\n\tpython -m pytest tests/test_own.py\n"
        alone = "test-a-alone:\n\tpython -m pytest tests/test_a.py\n"
        with tempfile.TemporaryDirectory() as td:
            rc, out = self._reach_tree(td, own + alone, step)
            self.assertNotEqual(rc, 0, out)
            self.assertIn("test-a-alone runs pytest and no workflow step", out)
        with tempfile.TemporaryDirectory() as td:
            rc, out = self._reach_tree(td, own + alone + "PYTEST_SHORTCUTS = test-a-alone\n", step)
            self.assertEqual(rc, 0, out)
        with tempfile.TemporaryDirectory() as td:   # a "shortcut" for a file the root suite does not collect
            rc, out = self._reach_tree(td, own + "test-own-alone:\n\tpython -m pytest tests/test_own.py\n"
                                       "PYTEST_SHORTCUTS = test-own-alone\n", step)
            self.assertNotEqual(rc, 0, out)
            self.assertIn("test-own-alone is a pytest shortcut, but the root suite does not collect tests/test_own.py", out)
        with tempfile.TemporaryDirectory() as td:   # the root suite's own target unreached
            rc, out = self._reach_tree(td, own, "      - run: make test-own\n")
            self.assertNotEqual(rc, 0, out)
            self.assertIn("no reached target runs $(ROOT_PYTEST_TESTS)", out)

    def test_roster_takes_a_file_run_by_nothing_only_with_its_reason(self):
        """R6.161.17: a file nothing runs is allowed only in NOT_RUN, with the reason."""
        step = "      - run: make test-python\n"
        def with_not_run(entry):
            return lambda src: src.replace("NOT_RUN = {}", "NOT_RUN = {%s}" % entry, 1)
        with tempfile.TemporaryDirectory() as td:
            rc, out = self._reach_tree(td, "", step, with_not_run('"tests/test_own.py": "measures a disk"'))
            self.assertEqual(rc, 0, out)
        with tempfile.TemporaryDirectory() as td:
            rc, out = self._reach_tree(td, "", step, with_not_run('"tests/test_own.py": " "'))
            self.assertNotEqual(rc, 0, out)
            self.assertIn("NOT_RUN lists tests/test_own.py without a reason", out)

    def test_roster_catches_a_device_target_no_lane_runs(self):
        """A test-cuda-* target outside cuda-gate.sh's DEVICE_STEPS, or a
        test-metal-* target test-metal does not call, is a gate nothing runs;
        DEVICE_OPT_IN is the only other place it may be, and a lane may not
        name a target the Makefile lacks."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for d in ("scripts", "tests/fuzz", ".github/workflows"):
                (root / d).mkdir(parents=True)
            script = root / "scripts/check-ci-roster.py"
            script.write_bytes((ROOT / "scripts/check-ci-roster.py").read_bytes())
            (root / "tests/fuzz/fuzz_probe.c").write_text("")
            (root / "tests/test_new.py").write_text("")
            (root / ".github/workflows/ci.yml").write_text(_ROSTER_WORKFLOW)
            gate = root / "scripts/cuda-gate.sh"
            make = root / "Makefile"
            base = ("FUZZ_TARGETS = probe\ntest:\n\tpython -m pytest tests/test_new.py\n"
                    "test-cuda-a:\n\ttrue\ntest-metal-b:\n\ttrue\n")
            def run(makefile, steps):
                make.write_text(makefile)
                gate.write_text('DEVICE_STEPS="%s"\n' % steps)
                return subprocess.run([sys.executable, str(script)], capture_output=True).returncode
            metal = "test-metal:\n\t$(MAKE) --no-print-directory test-metal-b\n"
            self.assertEqual(run(base + metal, "a:test-cuda-a"), 0)
            self.assertNotEqual(run(base + metal, ""), 0)          # cuda target unrun
            self.assertNotEqual(run(base + "test-metal:\n\ttrue\n", "a:test-cuda-a"), 0)
            self.assertEqual(run(base + "DEVICE_OPT_IN = test-metal-b\n", "a:test-cuda-a"), 0)
            self.assertNotEqual(run(base + metal, "a:test-cuda-a z:test-cuda-typo"), 0)

    def test_roster_catches_a_cuda_only_pytest_file_no_gate_step_runs(self):
        """R6.144: a tests/test_inkling2*.py file that skips for want of a CUDA
        device runs only in a CUDA gate step; outside every step's recipe (its
        variables expanded) nothing runs it, so the roster names it. A file
        whose skips name no device is not held to this."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for d in ("scripts", "tests/fuzz", ".github/workflows"):
                (root / d).mkdir(parents=True)
            script = root / "scripts/check-ci-roster.py"
            script.write_bytes((ROOT / "scripts/check-ci-roster.py").read_bytes())
            (root / "tests/fuzz/fuzz_probe.c").write_text("")
            (root / ".github/workflows/ci.yml").write_text(_ROSTER_WORKFLOW)
            (root / "tests/test_inkling2_dev.py").write_text(
                'import pytest\n\n\ndef test_x():\n    pytest.skip("no CUDA device " + "here")\n')
            (root / "tests/test_inkling2_host.py").write_text(
                'import pytest\n\n\ndef test_y():\n    pytest.skip("runner not built")\n')
            (root / "scripts/cuda-gate.sh").write_text('DEVICE_STEPS="p:test-cuda-p"\n')
            make = root / "Makefile"
            base = ("FUZZ_TARGETS = probe\ntest:\n\tpython -m pytest tests/test_inkling2_dev.py "
                    "tests/test_inkling2_host.py\n")
            def run(rest):
                make.write_text(base + rest)
                return subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
            ok = run("CUDA_FILES = tests/test_inkling2_dev.py\ntest-cuda-p:\n\tpython -m pytest $(CUDA_FILES)\n")
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            bad = run("test-cuda-p:\n\ttrue\n")
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("tests/test_inkling2_dev.py", bad.stderr)
            self.assertNotIn("tests/test_inkling2_host.py", bad.stderr)

    def test_roster_catches_a_forgotten_root_test_not_in_list_or_exclusions(self):
        """Every tests/test_*.py at tests/ root must be in ROOT_PYTEST_TESTS or
        ROOT_PYTEST_EXCLUDE, one per line and sorted, not merely mentioned elsewhere."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for d in ("scripts", "tests/fuzz", ".github/workflows"):
                (root / d).mkdir(parents=True)
            script = root / "scripts/check-ci-roster.py"
            script.write_bytes((ROOT / "scripts/check-ci-roster.py").read_bytes())
            (root / "tests/fuzz/fuzz_probe.c").write_text("")
            (root / ".github/workflows/ci.yml").write_text(_ROSTER_WORKFLOW)
            for name in ("test_alpha.py", "test_beta.py", "test_forgotten.py"):
                (root / "tests" / name).write_text("")
            make = root / "Makefile"

            def run(body):
                make.write_text(body)
                return subprocess.run([sys.executable, str(script)], capture_output=True, text=True)

            forgotten_body = (
                "FUZZ_TARGETS = probe\n"
                "ROOT_PYTEST_TESTS = \\\n"
                "    tests/test_alpha.py\n"
                "ROOT_PYTEST_EXCLUDE = \\\n"
                "    tests/test_beta.py\n"
                "test-python:\n\t$(PYTHON) -m pytest $(ROOT_PYTEST_TESTS)\n"
                "test-beta:\n\t$(PYTHON) -m pytest tests/test_beta.py\n"
                "test-forgotten:\n\t$(PYTHON) -m pytest tests/test_forgotten.py\n"
            )
            r = run(forgotten_body)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("tests/test_forgotten.py", r.stdout + r.stderr)

            in_list_body = (
                "FUZZ_TARGETS = probe\n"
                "ROOT_PYTEST_TESTS = \\\n"
                "    tests/test_alpha.py \\\n"
                "    tests/test_forgotten.py\n"
                "ROOT_PYTEST_EXCLUDE = \\\n"
                "    tests/test_beta.py\n"
                "test-python:\n\t$(PYTHON) -m pytest $(ROOT_PYTEST_TESTS)\n"
                "test-beta:\n\t$(PYTHON) -m pytest tests/test_beta.py\n"
            )
            r = run(in_list_body)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

            in_exclude_body = (
                "FUZZ_TARGETS = probe\n"
                "ROOT_PYTEST_TESTS = \\\n"
                "    tests/test_alpha.py\n"
                "ROOT_PYTEST_EXCLUDE = \\\n"
                "    tests/test_beta.py \\\n"
                "    tests/test_forgotten.py\n"
                "test-python:\n\t$(PYTHON) -m pytest $(ROOT_PYTEST_TESTS)\n"
                "test-beta:\n\t$(PYTHON) -m pytest tests/test_beta.py\n"
                "test-forgotten:\n\t$(PYTHON) -m pytest tests/test_forgotten.py\n"
            )
            r = run(in_exclude_body)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

            unsorted_body = (
                "FUZZ_TARGETS = probe\n"
                "ROOT_PYTEST_TESTS = \\\n"
                "    tests/test_forgotten.py \\\n"
                "    tests/test_alpha.py\n"
                "ROOT_PYTEST_EXCLUDE = \\\n"
                "    tests/test_beta.py\n"
                "test-python:\n\t$(PYTHON) -m pytest $(ROOT_PYTEST_TESTS)\n"
                "test-beta:\n\t$(PYTHON) -m pytest tests/test_beta.py\n"
            )
            self.assertNotEqual(run(unsorted_body).returncode, 0)

            same_line_body = (
                "FUZZ_TARGETS = probe\n"
                "ROOT_PYTEST_TESTS = \\\n"
                "    tests/test_alpha.py tests/test_forgotten.py\n"
                "ROOT_PYTEST_EXCLUDE = \\\n"
                "    tests/test_beta.py\n"
                "test-python:\n\t$(PYTHON) -m pytest $(ROOT_PYTEST_TESTS)\n"
                "test-beta:\n\t$(PYTHON) -m pytest tests/test_beta.py\n"
            )
            self.assertNotEqual(run(same_line_body).returncode, 0)

            overlap_body = (
                "FUZZ_TARGETS = probe\n"
                "ROOT_PYTEST_TESTS = \\\n"
                "    tests/test_alpha.py \\\n"
                "    tests/test_beta.py \\\n"
                "    tests/test_forgotten.py\n"
                "ROOT_PYTEST_EXCLUDE = \\\n"
                "    tests/test_beta.py\n"
                "test-python:\n\t$(PYTHON) -m pytest $(ROOT_PYTEST_TESTS)\n"
                "test-beta:\n\t$(PYTHON) -m pytest tests/test_beta.py\n"
            )
            self.assertNotEqual(run(overlap_body).returncode, 0)

            stale_body = (
                "FUZZ_TARGETS = probe\n"
                "ROOT_PYTEST_TESTS = \\\n"
                "    tests/test_alpha.py \\\n"
                "    tests/test_forgotten.py \\\n"
                "    tests/test_nonexistent.py\n"
                "ROOT_PYTEST_EXCLUDE = \\\n"
                "    tests/test_beta.py\n"
                "test-python:\n\t$(PYTHON) -m pytest $(ROOT_PYTEST_TESTS)\n"
                "test-beta:\n\t$(PYTHON) -m pytest tests/test_beta.py\n"
            )
            self.assertNotEqual(run(stale_body).returncode, 0)

    def test_makefile_root_pytest_list_is_one_per_line_and_sorted(self):
        make = (ROOT / "Makefile").read_text()
        for var in ("ROOT_PYTEST_TESTS", "ROOT_PYTEST_EXCLUDE"):
            self.assertRegex(make, rf"(?m)^{var}\s*=\s*\\\s*$")
        self.assertIn("$(ROOT_PYTEST_TESTS)", make)

    def test_fpclass_check_refuses_a_raw_class_test(self):
        """A raw isnan()/isfinite() in a -ffast-math unit is refused (clang
        22 folds them under -ffinite-math-only); the helper, the exempt
        no-fast-math units, comments and strings are not."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "scripts").mkdir()
            (root / "src").mkdir()
            script = root / "scripts/check-fpclass.py"
            script.write_bytes((ROOT / "scripts/check-fpclass.py").read_bytes())
            def run(body, name="a.c"):
                for p in (root / "src").iterdir():
                    p.unlink()
                (root / "src" / name).write_text(body)
                return subprocess.run([sys.executable, str(script)], capture_output=True).returncode
            self.assertNotEqual(run("int f(double x) { return isnan(x); }\n"), 0)
            self.assertNotEqual(run("int f(float x) { return __builtin_isfinite(x); }\n"), 0)
            self.assertEqual(run("int f(double x) { return fp_isnan(x); }\n"), 0)
            self.assertEqual(run("// isnan(x) folds\nconst char *s = \"isfinite(\";\n"), 0)
            self.assertEqual(run("int f(double x) { return isnan(x); }\n", "quants.c"), 0)

    def test_fpclass_check_refuses_an_unguarded_sigmoid(self):
        """1/(1+expf(-x)) and x/(1+expf(-x)) return NaN below about -88 on
        x86-64 under -ffast-math (src/act.h), so an unguarded one is refused;
        the helper, a cutoff guard on the line or the two above, the sign
        split, comments and strings are not."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "scripts").mkdir()
            (root / "src").mkdir()
            script = root / "scripts/check-fpclass.py"
            script.write_bytes((ROOT / "scripts/check-fpclass.py").read_bytes())
            def run(body, name="a.c"):
                for p in (root / "src").iterdir():
                    p.unlink()
                (root / "src" / name).write_text(body)
                return subprocess.run([sys.executable, str(script)], capture_output=True).returncode
            self.assertNotEqual(run("float f(float x) { return 1.0f / (1.0f + expf(-x)); }\n"), 0)
            self.assertNotEqual(run("float f(float x) { return x / (1.0f + expf(-x)); }\n"), 0)
            self.assertEqual(run("float f(float x) { return x < -80.0f ? 0.0f : x / (1.0f + expf(-x)); }\n"), 0)
            self.assertEqual(run("float f(float g) {\n    if (g < -80.0f) return 0.0f;\n"
                                 "    return 1.0f / (1.0f + expf(-g));\n}\n"), 0)
            self.assertEqual(run("double f(double x) {\n    return x >= 0 ? 1.0 / (1.0 + exp(-x))\n"
                                 "                  : exp(x) / (1.0 + exp(x));\n}\n"), 0)
            self.assertEqual(run("// 1/(1+expf(-x))\nconst char *s = \"x / (1.0f + expf(-x))\";\n"), 0)
            self.assertEqual(run("static inline float s(float x) { return 1.0f / (1.0f + expf(-x)); }\n",
                                 "act.h"), 0)

    def test_failed_command_keeps_its_status_and_timing(self):
        with tempfile.TemporaryDirectory() as td:
            p = subprocess.run([sys.executable, str(ROOT / "scripts/ci-run.py"),
                                "--out", td, "failure", "--", sys.executable,
                                "-c", "raise SystemExit(7)"], capture_output=True)
            self.assertEqual(p.returncode, 7)
            record = json.loads((pathlib.Path(td) / "failure.json").read_text())
            self.assertEqual(record["exit_code"], 7)
            self.assertFalse(record["timed_out"])
            self.assertGreater(record["seconds"], 0)

    def test_ptx_source_check_without_nvcc_fails_in_one_line(self):
        # a machine without the toolkit: a named failure, not a traceback
        with tempfile.TemporaryDirectory() as td:
            missing = str(pathlib.Path(td) / "nvcc")
            p = subprocess.run([sys.executable, str(ROOT / "scripts/check-ptx-source.py"),
                                "--nvcc", missing], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not found", p.stderr)
        self.assertNotIn("Traceback", p.stderr)

    def test_timeout_is_a_failure_with_a_record(self):
        with tempfile.TemporaryDirectory() as td:
            p = subprocess.run([sys.executable, str(ROOT / "scripts/ci-run.py"),
                                "--out", td, "--timeout", "0.1", "timeout", "--",
                                sys.executable, "-c", "import time; time.sleep(30)"],
                               capture_output=True, timeout=10)
            self.assertEqual(p.returncode, 124)
            self.assertTrue(json.loads((pathlib.Path(td) / "timeout.json").read_text())["timed_out"])

    def test_required_suite_cannot_pass_empty_skipped_or_failed(self):
        with tempfile.TemporaryDirectory() as td:
            xml = pathlib.Path(td) / "tests.xml"
            for body, expected in [("", 1), ('<testcase><skipped/></testcase>', 1),
                                   ('<testcase><failure/></testcase>', 1),
                                   ('<testcase/>', 0)]:
                xml.write_text('<testsuite>' + body + '</testsuite>')
                p = subprocess.run([sys.executable, str(ROOT / "scripts/check-junit.py"),
                                    "--no-skips", str(xml)], capture_output=True)
                self.assertEqual(p.returncode, expected, body)

    def test_a_device_lane_rejects_only_skips_for_want_of_the_device(self):
        """test-cuda-gated: on a CUDA host a case skipped for want of CUDA did
        not run, while a skip for something else (or one the lane allows)
        does not make the device lane fail."""
        with tempfile.TemporaryDirectory() as td:
            xml = pathlib.Path(td) / "cuda.xml"
            def run(reason):
                xml.write_text('<testsuite><testcase name="a"/><testcase name="b">'
                               '<skipped message="%s"/></testcase></testsuite>' % reason)
                return subprocess.run([sys.executable, str(ROOT / "scripts/check-junit.py"),
                                       "--no-skips-matching", "(?i)cuda|device|gpu",
                                       "--allow-skip", "CUDA runtime is available",
                                       str(xml)], capture_output=True).returncode
            self.assertEqual(run("no CUDA device"), 1)
            self.assertEqual(run("--cpu-moe placement is CUDA-side"), 1)
            self.assertEqual(run("openssl not available"), 0)
            self.assertEqual(run("CUDA runtime is available"), 0)

    def test_a_device_lane_reads_the_reason_and_not_the_file_name(self):
        """pytest writes a skip's location before its reason
        ("tests/test_gpu_declines.py:101: the Metal backend's init"), and the
        lane's pattern was searched in all of it: a Metal-only case in a file
        with "gpu" in its name failed the CUDA gate of a release, though its
        reason names no device the lane has (1.18.0, the first gate to see
        that test). The reason is what is matched, whatever the file is called."""
        with tempfile.TemporaryDirectory() as td:
            xml = pathlib.Path(td) / "cuda.xml"
            def run(where, reason):
                xml.write_text('<testsuite><testcase name="a"/><testcase name="b">'
                               '<skipped type="pytest.skip" message="%s">%s:101: %s</skipped>'
                               '</testcase></testsuite>' % (reason, where, reason))
                return subprocess.run([sys.executable, str(ROOT / "scripts/check-junit.py"),
                                       "--no-skips-matching", "(?i)cuda|device|gpu",
                                       "--allow-skip", "CUDA runtime is available",
                                       str(xml)], capture_output=True).returncode
            for where in ("/w/tests/test_gpu_declines.py", "C:\\w\\tests\\test_cuda_fit.py"):
                self.assertEqual(run(where, "the Metal backend&apos;s init"), 0, where)
                self.assertEqual(run(where, "no CUDA device"), 1, where)
                self.assertEqual(run(where, "CUDA runtime is available"), 0, where)
            self.assertEqual(run("/w/tests/test_plain.py", "no CUDA device"), 1)

    def test_a_metal_only_skip_in_the_cuda_lane_names_no_device_the_lane_has(self):
        """test-cuda-gated fails on a skip whose reason matches its pattern,
        and "Metal device not available" matches on "device": a Metal-only
        case added to a file of the lane (the Apertus xIELU kernel's, R3.59)
        failed the CUDA gate though every CUDA case passed. A Mac never takes
        that skip, so only the lane saw it. Here every skip of the lane's
        files that a host without Metal takes is read on any host."""
        import ast
        make = (ROOT / "Makefile").read_text()
        files = re.search(r"^CUDA_GATED_TESTS = ((?:.*\\\n)*.*)$", make, re.M).group(1).split()
        files = [f for f in files if f != "\\"]
        self.assertIn("tests/test_apertus.py", files)
        lane = re.search(r"^test-cuda-gated:.*\n(?:\t.*\n)*?\t.*--no-skips-matching '([^']+)'", make, re.M).group(1)
        bad = []
        for f in files:
            for node in ast.walk(ast.parse((ROOT / f).read_text())):
                if not isinstance(node, ast.If):
                    continue
                cond = ast.unparse(node.test).lower()
                # "!= metal" is the skip a CUDA host takes; "== metal" (a
                # CUDA-only case stepping aside on a Mac) never runs there.
                if "metal" not in cond or "cuda" in cond or not ("!=" in cond or "not in" in cond):
                    continue
                for st in node.body:
                    call = getattr(st, "value", None)
                    if (isinstance(st, ast.Expr) and isinstance(call, ast.Call)
                            and ast.unparse(call.func) == "pytest.skip" and call.args
                            and isinstance(call.args[0], ast.Constant)
                            and re.search(lane, str(call.args[0].value))):
                        bad.append("%s:%d: %s" % (f, st.lineno, call.args[0].value))
        self.assertEqual(bad, [], "the CUDA lane reads these Metal-only skips as a skipped device test")


class ShutdownGate(unittest.TestCase):
    def test_forced_kill_is_not_a_clean_shutdown(self):
        sys.path.insert(0, str(ROOT / "tests/conformance"))
        from _process import RunnerServer
        from _errors import TransportError
        class HungProcess:
            returncode = None
            def poll(self): return None
            def send_signal(self, sig): pass
            def wait(self, timeout):
                if self.returncode is None:
                    raise subprocess.TimeoutExpired("test-server", timeout)
                return self.returncode
            def kill(self): self.returncode = -9
        server = RunnerServer("unused", "unused")
        server.proc = HungProcess()
        server.sample_rss = lambda: None
        with self.assertRaises(TransportError):
            server.stop(strict=True)


class DeviceHarnessPins(unittest.TestCase):
    """Every harness that compares or certifies runner output computed on a
    device sets RUNNER_GPU_FALLBACK=fail: without it a device fault part-way
    through a run (the Q3_K decode fault of 2026-10-20) finishes the run on the
    CPU and the harness records host rows under the device's name."""
    HARNESSES = ("compare_llamacpp.py", "reference_compare.py", "compat_matrix.py",
                 "cpu_cuda_check.py", "cpu_cuda_delta.py", "kld-compare-raw.py")

    def test_device_harnesses_refuse_a_mid_run_fallback(self):
        for name in self.HARNESSES:
            src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            self.assertRegex(src, r"RUNNER_GPU_FALLBACK[\"']?\]?\s*[=:]\s*[\"']fail[\"']",
                             f"{name} does not pin RUNNER_GPU_FALLBACK=fail")

    def test_the_engine_reads_the_switch_at_its_one_release_site(self):
        src = (ROOT / "src" / "model.c").read_text(encoding="utf-8")
        self.assertIn('getenv("RUNNER_GPU_FALLBACK")', src)
        self.assertEqual(src.count("gpu_disable(m);"), 1,
                         "a second runtime release site must go through gpu_runtime_failure")


class NestedMakeEnvironment(unittest.TestCase):
    """R6.161.8: a make a test runs takes its environment from tests/_nested_make.py. `make T3=1 test-python` handed
    T3=1 to every make a test started (in MAKEFLAGS, and as an environment variable, since make exports a variable
    given on its command line), and a test whose environment kept either planned or built the T3 configuration where
    it meant another: the t3 job's whole root pytest failed on PlatformDetection's Windows build with
    PORTABLE_MATH=0."""

    CALLS = {"run", "call", "check_call", "check_output", "Popen"}

    @staticmethod
    def _runs_make(call, values):
        """A command whose first word is make: a list literal, its left side when lists are added, or a name
        assigned one of those in the same scope."""
        cmd = call.args[0] if call.args else None
        for _ in range(8):
            if isinstance(cmd, ast.Name) and cmd.id in values:
                cmd = values[cmd.id]
            elif isinstance(cmd, ast.BinOp):
                cmd = cmd.left
            else:
                break
        if not isinstance(cmd, (ast.List, ast.Tuple)) or not cmd.elts:
            return False
        head = cmd.elts[0]
        if isinstance(head, ast.Constant) and isinstance(head.value, str):
            return os.path.basename(head.value) in ("make", "gmake", "make.exe")
        name = head.id if isinstance(head, ast.Name) else head.attr if isinstance(head, ast.Attribute) else ""
        return "make" in name.lower()

    @staticmethod
    def _string_runs_make(node, values):
        """A shell command string (a literal, an f-string or a sum of strings, or a name assigned one) that runs make:
        make or gmake as a word at the start or after ; & | ( or a space."""
        for _ in range(8):
            if isinstance(node, ast.Name) and node.id in values:
                node = values[node.id]
            else:
                break
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        elif isinstance(node, (ast.JoinedStr, ast.BinOp)):
            text = ast.unparse(node)
        else:
            return False
        return re.search(r"(^|[;&|(\s'\"])g?make(\s|$)", text.strip()) is not None

    def offenders(self, root):
        """Every call under root that runs make with an environment not from nested_make_env(): a subprocess call
        (a list command, or a string with shell=True) with no env=, or one that is neither a call of it, a name
        assigned from one in the same function, nor a call of a function in the same file that returns one; and every
        os.system or os.popen that runs make, which cannot be given an environment at all."""
        found = set()
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            exempt = [(f.lineno, f.end_lineno) for f in funcs if f.name == "raw_make_live_control"
                      and path.name == "test_ci_contracts.py"]
            helpers = {f.name for f in funcs if any(isinstance(r, ast.Return) and r.value is not None
                                                    and "nested_make_env(" in ast.unparse(r.value)
                                                    for r in ast.walk(f))}
            for scope in [tree, *funcs]:
                named = {t.id for a in ast.walk(scope) if isinstance(a, ast.Assign)
                         and "nested_make_env(" in ast.unparse(a.value) for t in a.targets if isinstance(t, ast.Name)}
                values = {t.id: a.value for a in ast.walk(scope) if isinstance(a, ast.Assign)
                          for t in a.targets if isinstance(t, ast.Name)}
                for call in (n for n in ast.walk(scope) if isinstance(n, ast.Call)):
                    f = call.func
                    mod = f.value.id if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else None
                    if mod == "os" and f.attr in ("system", "popen") and call.args \
                            and self._string_runs_make(call.args[0], values):
                        found.add(f"{path.relative_to(root.parent).as_posix()}:{call.lineno}")
                        continue
                    is_sub = mod == "subprocess" and f.attr in self.CALLS
                    runs = is_sub and call.args and (self._runs_make(call, values)
                                                     or self._string_runs_make(call.args[0], values))
                    if not runs:
                        continue
                    if any(a <= call.lineno <= b for a, b in exempt):
                        continue
                    env = next((k.value for k in call.keywords if k.arg == "env"), None)
                    ok = env is not None and (
                        "nested_make_env(" in ast.unparse(env)
                        or (isinstance(env, ast.Name) and env.id in named)
                        or (isinstance(env, ast.Call) and (getattr(env.func, "attr", None) in helpers
                                                           or getattr(env.func, "id", None) in helpers)))
                    if not ok:
                        found.add(f"{path.relative_to(root.parent).as_posix()}:{call.lineno}")
        return sorted(found)

    @staticmethod
    def raw_make_live_control(env):
        """The one make a test runs with a raw environment, on purpose: the live control that shows the leak. The
        check passes over this function by name and nothing else."""
        return subprocess.run(["make", "-Bn", "--no-print-directory", "runner"], cwd=ROOT, env=env,
                              capture_output=True, text=True)

    def test_every_make_a_test_runs_takes_the_nested_make_environment(self):
        self.assertEqual(self.offenders(ROOT / "tests"), [])

    def test_the_check_sees_a_raw_environment(self):
        """The live control: the shapes it must refuse (the ones today's tests had: env omitted, os.environ minus one
        name; and the string forms, shell=True, os.system and os.popen, which no test uses today) and the ones it must
        accept, a make-test script and cmake included."""
        with tempfile.TemporaryDirectory() as td:
            t = pathlib.Path(td) / "tests"
            t.mkdir()
            shapes = [
                "import os, subprocess",
                "from _nested_make import nested_make_env",
                "def omitted():",
                "    subprocess.run(['make', '-n'])  # refused",
                "def minus_os():",
                "    env = {k: v for k, v in os.environ.items() if k != 'OS'}",
                "    subprocess.run(['make', '-Bn', 'runner'], env=env)  # refused",
                "def variable(make_cmd):",
                "    subprocess.run([make_cmd, '-n'], env=os.environ)  # refused",
                "def added(mode):",
                "    subprocess.run(['make', '-s'] + (['STRICT=1'] if mode else []), env=dict(os.environ))  # refused",
                "def held():",
                "    cmd = ['make', '-n']",
                "    subprocess.run(cmd)  # refused",
                "def shell_string():",
                "    subprocess.run('make -n runner', shell=True)  # refused",
                "def shell_fstring(t):",
                "    subprocess.check_output(f'cd {t} && make -s', shell=True, env=os.environ)  # refused",
                "def system():",
                "    os.system('make -Bn runner')  # refused",
                "def popen():",
                "    os.popen('gmake -n').read()  # refused",
                "def direct():",
                "    subprocess.run(['make', '-n'], env=nested_make_env())",
                "def assigned():",
                "    env = nested_make_env(CI='true')",
                "    env['PATH'] = '/x'",
                "    subprocess.run(['make', '-n'], env=env)",
                "def helper():",
                "    return nested_make_env(drop=('OS',))",
                "def through_helper():",
                "    subprocess.run(['make', '-n'], env=helper())",
                "def shell_ok():",
                "    subprocess.run('make -n', shell=True, env=nested_make_env())",
                "def not_make():",
                "    subprocess.run(['cc', '--version'])",
                "    subprocess.run('python3 scripts/make-test-model.py x.gguf', shell=True)",
                "    os.system('cmake --version')",
            ]
            (t / "test_shapes.py").write_text("\n".join(shapes) + "\n", encoding="utf-8")
            want = sorted(f"tests/test_shapes.py:{i}" for i, line in enumerate(shapes, 1) if line.endswith("# refused"))
            self.assertEqual(len(want), 9)
            self.assertEqual(self.offenders(t), want)

    @unittest.skipIf(os.name == "nt", "the Windows job's make plans the Windows build; the leak is the same")
    def test_a_leaked_configuration_does_not_reach_a_nested_make(self):
        """What make T3=1 hands a recipe (T3=1 exported, and in MAKEFLAGS) plans a T3 build in a nested make that
        keeps it, and the default build through nested_make_env()."""
        leaked = {**os.environ, "T3": "1", "MAKEFLAGS": " -- T3=1", "MAKEOVERRIDES": "${-*-command-variables-*-}",
                  "MAKELEVEL": "1"}

        def model_line(p):
            self.assertEqual(p.returncode, 0, p.stderr[-800:])
            return next(x for x in p.stdout.replace("\\\n", " ").splitlines() if " -c src/model.c " in x).split()
        self.assertIn("-DRUNNER_T3_BUILD", model_line(self.raw_make_live_control(leaked)))
        self.assertNotIn("-DRUNNER_T3_BUILD", model_line(subprocess.run(
            ["make", "-Bn", "--no-print-directory", "runner"], cwd=ROOT, env=nested_make_env(leaked),
            capture_output=True, text=True)))
        self.assertNotIn("T3", nested_make_env(leaked))
        self.assertNotIn("MAKEFLAGS", nested_make_env(leaked))
        self.assertEqual(nested_make_env(leaked, CI="true")["CI"], "true")


class HostedT3Skips(unittest.TestCase):
    """The t3 job runs its test files with --no-skips on hosted runners, which
    have neither CUDA nor Metal, so every case there that skips for want of one must
    be deselected by t3's -k: a CUDA-only case added to test_transcript.py
    (b72a553b) without that kept t3 red for a day."""

    def test_device_only_cases_are_deselected(self):
        import ast
        import re
        wf = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        m = re.search(r"(tests/test_transcript\.py tests/test_train\.py "
                      r"tests/test_session_images\.py(?: tests/test_\w+\.py)*) \\\s*\n\s*-k \"([^\"]+)\"", wf)
        self.assertIsNotNone(m, "t3's pytest line moved: update this test with it")
        terms = re.findall(r"not (\S+)", m.group(2))
        for f in m.group(1).split():
            tree = ast.parse((ROOT / f).read_text(encoding="utf-8"))
            for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)
                       and n.name.startswith("test_")):
                skips = [
                    str(c.args[0].value) for c in ast.walk(fn)
                    if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "skip"
                    and c.args and isinstance(c.args[0], ast.Constant)
                ]
                for device in ("CUDA", "Metal"):
                    if any(device in reason for reason in skips):
                        self.assertTrue(any(t in fn.name for t in terms),
                                        f"{f}::{fn.name} skips without {device} but t3's -k keeps it")

    def test_metal_training_runs_with_no_skips_on_macos(self):
        wf = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        job = wf.split("  macos-suite:", 1)[1].split("\n  pr-gate:", 1)[0]
        self.assertIn("test-nemochonk-m3-bin", job.split("- name: Metal pytest files", 1)[0])
        self.assertIn("tests/test_train.py -k 'test_train_gpu_on_metal_ or test_metal_'", job)
        self.assertIn("check-junit.py --no-skips .build/ci/metal-training.xml", job)
        self.assertIn("metal-qwen4-lora.xml tests/test_qwen4_lora_metal.py", job)
        self.assertIn("check-junit.py --no-skips .build/ci/metal-qwen4-lora.xml", job)

    def test_sanitizer_and_t3_only_files_are_wired_with_no_skips(self):
        """R6.152.3: every file holding sanitizer-only or T3-only tests is run
        in a CI job that builds that flavor and checks --no-skips."""
        wf = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("tests/test_hostile_geometry.py", wf)
        self.assertIn("check-junit.py --no-skips .build/ci/sanitized-geometry.xml", wf)
        for path in ("tests/test_canon_gaps.py", "tests/test_train_segments.py",
                     "tests/test_train_replay.py"):
            self.assertIn(path, wf)
        self.assertIn("check-junit.py --no-skips .build/ci/t3.xml", wf)

    def test_t3_runs_the_whole_root_pytest(self):
        """R6.161.8: the t3 job runs the whole root pytest in its own T3 build, so a T3-only failure in any file is
        seen on a pull request: tests/test_hostile_records.py's non-hex binary_sha256 case failed on T3 builds only,
        and no file the job ran held it."""
        wf = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        job = wf.split("\n  t3:\n", 1)[1].split("\n  # ", 1)[0]
        self.assertIn("make T3=1 test-python PYTHON=.venv/bin/python PYTEST_WORKERS=auto", job)


# The bash on PATH, which is the one the scheduled task runs the nightly
# with. A bare "bash" is not that on Windows: CreateProcess looks in System32
# before PATH and finds WSL's launcher, which cannot see C:/ paths (the
# Windows run of these tests once failed on exactly that). Paths go to it in
# forward-slash form, which MSYS2's bash reads and its sourced env file keeps.
BASH = shutil.which("bash") or "bash"


class ScheduledEntryPoints(unittest.TestCase):
    """Scripts a lab host's scheduler runs from a copy of this repository.
    Nothing in the repository calls them, so a sweep for uncited files once
    removed cuda-nightly.sh and the nightly failed at startup for a week; the
    consumer (the Windows CUDA host's scheduled task, docs/ci.md) is the
    anchor this test stands in for."""

    def test_cuda_nightly_is_present_and_executable(self):
        p = ROOT / "scripts/cuda-nightly.sh"
        self.assertTrue(p.is_file(), "the scheduled nightly runs scripts/cuda-nightly.sh")
        # NTFS keeps no mode bits (Python reports none for a .sh there); the
        # Windows host runs the script through bash, so the bit is checked
        # where a filesystem has one
        if sys.platform != "win32":
            self.assertTrue(p.stat().st_mode & 0o111, "the nightly copy is run with bash, keep it executable")
        subprocess.run([BASH, "-n", p.as_posix()], check=True)

    def test_cuda_nightly_without_base_dir_is_a_usage_error(self):
        r = subprocess.run([BASH, (ROOT / "scripts/cuda-nightly.sh").as_posix()],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("usage", r.stderr)

    def test_cuda_nightly_skips_a_held_lock_before_touching_the_checkout(self):
        # a lock whose first number is a live pid (this test's own) means
        # another user of the box is running: log a skip, exit 0, no git
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            lock = base / "box-gpu.lock"
            lock.write_text(f"{__import__('os').getpid()} held by the test\n")
            (base / "cuda-nightly.env").write_text(
                f"NIGHTLY_SKIP_LOCKS={lock.as_posix()}\nNIGHTLY_SRC={(base / 'no-checkout').as_posix()}\n")
            # on Windows, the minimal PATH a bare MSYS2 bash can start with:
            # no Windows directory on it, so the script must still find the
            # lock's (Windows) pid alive
            env = dict(os.environ)
            if sys.platform == "win32":
                env["PATH"] = str(pathlib.Path(BASH).parent)
            r = subprocess.run([BASH, (ROOT / "scripts/cuda-nightly.sh").as_posix(), base.as_posix()],
                               capture_output=True, text=True, timeout=60, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            hist = (base / "history.log").read_text()
            self.assertIn("skip:", hist)
            self.assertIn(lock.as_posix(), hist)
            self.assertFalse((base / "logs/fetch.log").exists())


class _CudaGateCopy:
    """Runs a copy of cuda-gate.sh from a scratch directory, so a box's own
    env file beside the checkout's copy is never read."""

    SETTINGS = ("GATE_MODEL", "GATE_PYTHON")

    @staticmethod
    def as_evidence(path):
        """The temp directory as the summary records it: from ~ when it is
        under the home directory the gate runs with (this test's own)."""
        home = os.path.expanduser("~").replace("\\", "/").rstrip("/")
        p = path.replace("\\", "/")
        if home and (p.lower() == home.lower() or p.lower().startswith(home.lower() + "/")):
            return "~" + p[len(home):]
        return path

    def run_gate(self, env_file=None, prepare=None, bash_args=()):
        """prepare(base) makes what a case needs in the scratch directory and
        returns environment changes (None removes a variable); the summary
        JSON the run wrote is kept in self.summary."""
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            (base / "scripts").mkdir()
            (base / "build").mkdir()
            gate = base / "scripts/cuda-gate.sh"
            shutil.copyfile(ROOT / "scripts/cuda-gate.sh", gate)
            env_path = base / "scripts/cuda-gate.env"
            if env_file is not None:
                env_path.write_bytes(env_file(base).encode())
            env = {k: v for k, v in os.environ.items()
                   if not k.upper().startswith("GATE_") and k.upper() not in self.SETTINGS}
            for name, value in (prepare(base) if prepare else {}).items():
                for k in [k for k in env if k.upper() == name.upper()]:
                    del env[k]
                if value is not None:
                    env[name] = value
            r = subprocess.run([BASH, *bash_args, gate.as_posix(), (base / "build").as_posix(),
                                (base / "out").as_posix()],
                               capture_output=True, text=True, timeout=60, env=env)
            self.summary = [json.loads(f.read_text(encoding="utf-8"))
                            for f in sorted((base / "out").glob("cuda-gate-*.json"))]
        return r, base.as_posix(), env_path.as_posix()


class CudaGateExplainsNotRun(_CudaGateCopy, unittest.TestCase):
    """cuda-gate.sh takes its settings from the environment and from
    cuda-gate.env beside the script (or the file GATE_ENV names). On the
    Windows CUDA host variables exported in a Git Bash shell did not reach
    the MSYS2 bash the gate ran under, and the gate said only "no model for
    the cpu-cuda step (set GATE_MODEL)". A gate that cannot run for want of
    a setting names the env file it looked for, whether it loaded it, which
    settings it has, and the shell that ran it."""

    def test_no_env_file_names_it_and_the_missing_settings(self):
        r, _, env_path = self.run_gate()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        out = r.stdout
        self.assertIn("env file: %s (not found)" % env_path, out)
        self.assertIn("GATE_MODEL is not set", out)
        self.assertNotIn("RUNNER_LLAMA_CPP_BIN", out)
        self.assertNotIn("RUNNER_IQ_FIXTURES", out)
        for name in ("GATE_MODEL", "GATE_PYTHON"):
            self.assertRegex(out, r"settings:.* %s unset" % name)
        self.assertRegex(out, r"shell: \S*bash")
        self.assertIn("result: not-run", out)

    def test_a_loaded_env_file_with_a_missing_model_says_both(self):
        r, base, env_path = self.run_gate(lambda b: "GATE_MODEL=%s/no-such-model.gguf\n" % b.as_posix())
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        out = r.stdout
        model = base + "/no-such-model.gguf"
        self.assertIn("env file: %s (found and loaded)" % env_path, out)
        self.assertIn("GATE_MODEL %s does not exist" % model, out)
        self.assertRegex(out, r"settings:.* GATE_MODEL=%s" % re.escape(model))
        self.assertNotIn("GATE_MODEL is not set", out)

    @unittest.skipIf(os.name == "nt", "whether MSYS2's bash keeps the carriage return is its own")
    def test_a_crlf_env_file_is_named(self):
        r, _, _ = self.run_gate(lambda b: "GATE_MODEL=%s/m.gguf\r\n" % b.as_posix())
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("carriage return", r.stdout)


PYTHON = pathlib.Path(sys.executable).as_posix()


class CudaGateRefusesADegradedLaunch(_CudaGateCopy, unittest.TestCase):
    r"""On the Windows CUDA host a tool shell started MSYS2 bash with almost
    none of the Windows environment: no USERNAME, no TEMP or TMP. Python's
    tempfile fell back to C:\Windows\Temp (its last resort there is
    %SystemRoot%\Temp), getpass.getuser() raised (pytest's directory became
    pytest-of-unknown), and the gate ran about 27 times slower than under a
    login shell on the same host (iquants 1,607 s against 59 s), with two
    20-second subprocess timeouts that were not hangs. Before its first step
    the gate asks its own python for the temp directory and the user, refuses
    (not-run, exit 2) a degraded answer, naming each check, the values it saw
    and the remedy, and records what it saw in its summary JSON.
    GATE_ALLOW_DEGRADED_ENV=1 makes each refusal a warning. An empty user
    variable alone is a warning, not a refusal: a Linux container without
    USER still has a user python resolves, and only a gate with no user name
    at all (the variable empty and getuser() raising) is refused.

    Python's own fallback is the anchor of the POSIX case: tempfile skips a
    directory it cannot write to without a word (a read-only TMPDIR resolves
    to /tmp), so the check compares the directory the environment names with
    the one python uses."""

    @unittest.skipIf(os.name == "nt", "NTFS keeps no mode bits: a read-only TMPDIR is a POSIX fixture")
    def test_a_tmpdir_python_cannot_write_is_refused(self):
        def prepare(base):
            ro = base / "read-only"
            ro.mkdir()
            ro.chmod(0o555)
            if os.access(ro, os.W_OK):
                self.skipTest("this user writes to a read-only directory (root)")
            return {"TMPDIR": ro.as_posix(), "USER": "gate", "GATE_PYTHON": PYTHON}
        r, base, _ = self.run_gate(prepare=prepare)
        out = r.stdout
        self.assertEqual(r.returncode, 2, out + r.stderr)
        self.assertIn("not run: temp directory: TMPDIR=%s/read-only is missing or not writable"
                      % base, out)
        self.assertRegex(out, r"launch environment: temp directory /\S+, user \S+")
        self.assertIn("remedy: launch from a login shell", out)
        self.assertIn("result: not-run", out)
        self.assertEqual(self.summary[0]["env"]["degraded"], ["temp directory"])

    # every name getpass.getuser() reads before it asks the passwd database
    NO_USER = {"USER": None, "USERNAME": None, "LOGNAME": None, "LNAME": None}

    def no_passwd_entry(self, base):
        """A stand-in python: the gate's python with a sitecustomize that
        makes the passwd lookup fail, as for a container uid with no entry,
        so getuser() raises once the variables are gone. Returns the
        PYTHONPATH entry."""
        d = base / "no-passwd"
        d.mkdir(exist_ok=True)
        (d / "sitecustomize.py").write_text(
            "import pwd\n"
            "def _no_entry(uid):\n"
            "    raise KeyError('getpwuid(): uid not found: %d' % uid)\n"
            "pwd.getpwuid = _no_entry\n")
        return d.as_posix()

    def ready(self, base, **extra):
        """Everything the preflight asks for, so the next check after it (the
        stand-in runner's --caps) is where a run that goes on stops."""
        runner = base / "build/runner"
        runner.write_text("#!/bin/sh\necho '{\"gpu\": null}'\n")
        runner.chmod(0o755)
        (base / "m.gguf").write_bytes(b"")
        (base / "stand-in").mkdir()
        (base / "stand-in/pytest.py").write_text("")  # the preflight only imports it
        (base / "tmp").mkdir()
        env = {"GATE_PYTHON": PYTHON, "GATE_MODEL": (base / "m.gguf").as_posix(),
               "TMPDIR": (base / "tmp").as_posix(),
               "PYTHONPATH": (base / "stand-in").as_posix()}
        env.update(extra)
        return env

    @unittest.skipIf(os.name == "nt", "on Windows getuser() has nothing else to read once USERNAME is gone")
    def test_an_empty_user_variable_that_python_resolves_warns_and_goes_on(self):
        import pwd
        name = pwd.getpwuid(os.getuid()).pw_name  # the passwd database, not the gate
        r, _, _ = self.run_gate(prepare=lambda b: self.ready(b, **self.NO_USER))
        out = r.stdout
        self.assertEqual(r.returncode, 2, out + r.stderr)  # no CUDA here: --caps stops it
        self.assertIn("warning: user name: USER is empty, python's getpass.getuser() resolves %s"
                      % name, out)
        self.assertNotIn("not run: user name", out)
        self.assertIn("caps reports no CUDA device", out)
        env = self.summary[0]["env"]
        self.assertIs(env["user_resolved"], True)
        self.assertNotIn(name, {seg for v in env.values() if isinstance(v, str) for seg in re.split(r"[\\/]", v)})  # evidence names no login: no path segment is it
        self.assertEqual(env["degraded"], [])
        self.assertEqual(env["warned"], ["user name"])

    @unittest.skipIf(os.name == "nt", "the stand-in runner is a POSIX script")
    def test_a_temp_directory_under_home_is_recorded_from_tilde(self):
        """The summary is committed as evidence: a TMPDIR under the home
        directory (a login name in its path) is written from ~, and no part
        of the home path reaches the record. Found on a second machine whose
        TMPDIR sat inside its user's home folder."""
        def prepare(base):
            home = base / "home-of-someone"
            (home / "t").mkdir(parents=True)
            return self.ready(base, HOME=home.as_posix(), TMPDIR=(home / "t").as_posix())
        r, base, _ = self.run_gate(prepare=prepare)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)  # no CUDA here: --caps stops it
        self.assertIn("caps reports no CUDA device", r.stdout)
        self.assertEqual(self.summary[0]["env"]["tempdir"], "~/t")
        self.assertNotIn("home-of-someone", json.dumps(self.summary[0]))

    def account_home(self, base, home):
        """A stand-in python: the gate's python with a sitecustomize that
        gives the account the home directory home in the passwd database, as
        on a machine whose account home is not HOME. Returns the PYTHONPATH
        entry."""
        d = base / "moved-passwd"
        d.mkdir(exist_ok=True)
        (d / "sitecustomize.py").write_text(
            "import pwd\n"
            "_real = pwd.getpwuid\n"
            "def _moved(uid):\n"
            "    e = _real(uid)\n"
            "    return pwd.struct_passwd((e.pw_name, e.pw_passwd, e.pw_uid, e.pw_gid,\n"
            "                              e.pw_gecos, %r, e.pw_shell))\n"
            "pwd.getpwuid = _moved\n" % home.as_posix())
        return d.as_posix()

    @unittest.skipIf(os.name == "nt", "the passwd database is POSIX")
    def test_a_temp_directory_under_the_account_home_is_recorded_from_tilde_when_home_is_elsewhere(self):
        """HOME need not be the account's home: a launch that points HOME at
        another folder can still have its TMPDIR under the account's home
        folder, and the record must not name it. Found on a test Mac
        whose HOME pointed into a scratch folder below the account's home."""
        def prepare(base):
            acct = base / "account-of-someone"
            (acct / "t").mkdir(parents=True)
            (base / "elsewhere").mkdir()
            env = self.ready(base, HOME=(base / "elsewhere").as_posix(),
                             TMPDIR=(acct / "t").as_posix())
            env["PYTHONPATH"] += os.pathsep + self.account_home(base, acct)
            return env
        r, base, _ = self.run_gate(prepare=prepare)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)  # no CUDA here: --caps stops it
        self.assertIn("caps reports no CUDA device", r.stdout)
        self.assertEqual(self.summary[0]["env"]["tempdir"], "~/t")
        self.assertNotIn("account-of-someone", json.dumps(self.summary[0]))

    def test_no_user_name_at_all_is_refused(self):
        var = "USERNAME" if os.name == "nt" else "USER"
        def prepare(base):
            env = dict(self.NO_USER, GATE_PYTHON=PYTHON)
            if os.name != "nt":  # Windows python has no passwd database to fall back on
                env["PYTHONPATH"] = self.no_passwd_entry(base)
            return env
        r, _, _ = self.run_gate(prepare=prepare)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("not run: user name: %s is empty and python's getpass.getuser() raises ("
                      % var, r.stdout)
        self.assertIn("remedy: launch from a login shell", r.stdout)
        self.assertIn("user name", self.summary[0]["env"]["degraded"])
        self.assertIs(self.summary[0]["env"]["user_resolved"], False)

    @unittest.skipIf(os.name == "nt", "the stand-in runner is a POSIX script")
    def test_the_escape_hatch_warns_and_goes_on_to_the_next_check(self):
        def prepare(base, **extra):
            env = self.ready(base, **self.NO_USER, **extra)
            env["PYTHONPATH"] += os.pathsep + self.no_passwd_entry(base)
            return env
        r, _, _ = self.run_gate(prepare=prepare)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("not run: user name: USER is empty and python's getpass.getuser() raises",
                      r.stdout)
        self.assertNotIn("caps reports", r.stdout)
        r, base, _ = self.run_gate(prepare=lambda b: prepare(b, GATE_ALLOW_DEGRADED_ENV="1"))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("warning: user name: USER is empty and python's getpass.getuser() raises",
                      r.stdout)
        self.assertNotIn("not run: user name", r.stdout)
        self.assertIn("caps reports no CUDA device", r.stdout)
        env = self.summary[0]["env"]
        self.assertEqual(env["degraded"], ["user name"])
        self.assertEqual(env["tempdir"], self.as_evidence(base + "/tmp"))
        self.assertRegex(env["shell"], r"bash")
        self.assertIs(env["login_shell"], False)

    @unittest.skipIf(os.name == "nt", "stubs uname with a POSIX script; "
                     "on Windows the real uname takes this branch")
    def test_the_windows_branch(self):
        r"""The Windows directory comes from SYSTEMROOT, compared without
        regard to case or slash direction (C:\WINDOWS against python's
        C:\Windows\Temp on the host), and MSYS2 needs MSYSTEM, and HOME
        unless the shell is a login shell. The uname strings are the
        platforms' own (PlatformDetection)."""
        def prepare(base, **extra):
            stub = base / "bin/uname"
            stub.parent.mkdir()
            stub.write_text("#!/bin/sh\necho MSYS_NT-10.0-19045\n")
            stub.chmod(0o755)
            (base / "Windows/Temp").mkdir(parents=True)
            (base / "tmp").mkdir()
            env = {"PATH": (base / "bin").as_posix() + os.pathsep + os.environ["PATH"],
                   "SYSTEMROOT": (base / "WINDOWS").as_posix().replace("/", "\\").upper(),
                   "TMPDIR": (base / "Windows/Temp").as_posix(), "TEMP": None, "TMP": None,
                   "USERNAME": None, "MSYSTEM": None, "HOME": None, "GATE_PYTHON": PYTHON}
            env.update(extra)
            return env
        r, base, _ = self.run_gate(prepare=prepare)
        out = r.stdout
        self.assertEqual(r.returncode, 2, out + r.stderr)
        root = (base + "/WINDOWS").replace("/", "\\").upper()
        self.assertIn("not run: temp directory: %s/Windows/Temp is under the Windows directory %s"
                      % (base, root), out)
        # USER is still set, so python resolves a name: a warning only
        self.assertIn("warning: user name: USERNAME is empty, python's getpass.getuser() resolves", out)
        self.assertIn("not run: MSYS2 shell: MSYSTEM is not set", out)
        self.assertIn("not run: MSYS2 shell: not a login shell and HOME is not set", out)
        self.assertIn("MSYSTEM unset", out)
        self.assertIn(r"remedy: launch from a login shell (PowerShell: "
                      r"C:\msys64\usr\bin\bash.exe -lc '...') or set TEMP/TMP and USERNAME", out)
        self.assertEqual(self.summary[0]["class"], "windows-x86_64-cuda")
        self.assertEqual(self.summary[0]["env"]["degraded"], ["temp directory", "MSYS2 shell"])
        self.assertEqual(self.summary[0]["env"]["warned"], ["user name"])
        for case, home, args in (("HOME set", True, ()),
                                 ("a login shell without HOME", False, ("--noprofile", "-l"))):
            with self.subTest(case):
                r, _, _ = self.run_gate(prepare=lambda b: prepare(
                    b, TMPDIR=(b / "tmp").as_posix(), MSYSTEM="UCRT64", USERNAME="gate",
                    HOME=b.as_posix() if home else None), bash_args=args)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertNotIn("launch environment", r.stdout)
                self.assertNotIn("remedy", r.stdout)
                self.assertEqual(self.summary[0]["env"]["degraded"], [])
                self.assertEqual(self.summary[0]["env"]["warned"], [])
                self.assertEqual(self.summary[0]["env"]["msystem"], "UCRT64")
                self.assertIs(self.summary[0]["env"]["login_shell"], bool(args))


@needs_make
class NoLlamaCppInGates(unittest.TestCase):
    """Runner stands alone: no build, test, or release gate may depend on
    llama.cpp (R6.159 / R6.152.1). Fixtures come from Runner's own quantizer
    or self-contained fixture generators, never llama-quantize or llama-imatrix,
    and neither scripts/cuda-gate.sh nor docs/release-checklist.md nor
    tests/test_iquants.py may read RUNNER_LLAMA_CPP_BIN or RUNNER_IQ_FIXTURES."""

    GATE_TARGETS = ("test-cuda-tc-kq", "test-cuda-moe-legacy",
                    "test-cuda-batch-identity", "test-cuda-spec-identity",
                    "test-cuda-iquants", "test-metal-iquants")
    FORBIDDEN = ("RUNNER_LLAMA_CPP_BIN", "RUNNER_IQ_FIXTURES",
                 "LLAMA_QUANTIZE", "llama-quantize", "llama-imatrix")

    def test_gate_targets_never_invoke_llama_cpp(self):
        p = subprocess.run(["make", "-n", "--no-print-directory", *self.GATE_TARGETS],
                           cwd=ROOT, env=nested_make_env(), capture_output=True, text=True, check=True)
        for token in (*self.FORBIDDEN, "not exercised"):
            self.assertNotIn(token, p.stdout)

    def test_makefile_cuda_gate_checklist_and_iquants_are_standalone(self):
        for rel in ("Makefile", "scripts/cuda-gate.sh",
                    "docs/release-checklist.md", "tests/test_iquants.py"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            for token in self.FORBIDDEN:
                self.assertNotIn(token, text, f"{rel} still references {token}")
        iq_text = (ROOT / "tests/test_iquants.py").read_text(encoding="utf-8")
        self.assertNotIn("llama-server", iq_text)


@needs_make
class PlatformDetection(unittest.TestCase):
    """The Windows branch is chosen from the shell the build runs in, not
    from an environment variable a minimal shell may not carry. A bash.exe
    started directly on the Windows CUDA host had no OS variable, took the
    POSIX branch, and failed linking `.build/.../runner` (no .exe) against
    -ldl, which MinGW does not have.

    The uname strings are the platforms' own (the absolute anchor): the MSYS2
    runtime prints MSYS_NT-<ver> with MSYSTEM unset and MINGW64_NT-<ver> or
    MINGW32_NT-<ver> under any other MSYSTEM (UCRT64 and CLANG64 included),
    Git for Windows prints MINGW64_NT-<ver>, Cygwin CYGWIN_NT-<ver>, and the
    busybox-w32 uname of w64devkit prints Windows_NT."""

    WINDOWS_UNAMES = ("MINGW64_NT-10.0-19045", "MINGW32_NT-10.0-19045",
                      "MSYS_NT-10.0-19045", "CYGWIN_NT-10.0-19045",
                      "Windows_NT")

    def make_n(self, target, uname=None, args=()):
        # R6.161.8: no make flags and no build configuration from the caller, and no OS: the stubbed uname is the platform
        env = nested_make_env(drop=("OS",))
        with tempfile.TemporaryDirectory() as td:
            if uname is not None:
                stub = pathlib.Path(td) / "uname"
                stub.write_text("#!/bin/sh\necho '%s'\n" % uname)
                stub.chmod(0o755)
                env["PATH"] = td + os.pathsep + env["PATH"]
            p = subprocess.run(["make", "-Bn", target, *args], cwd=ROOT, env=env,
                               capture_output=True, text=True, check=True)
        return p.stdout.replace("\\\n", " ").splitlines()

    def runner_link(self, uname=None, args=()):
        lines = self.make_n("runner", uname, args)
        # the line that links the executable itself, not one that merely
        # names a runner file (windres reads src/runner.rc on Windows)
        return next(x for x in lines
                    if re.search(r" -o \.build/[0-9]+/runner(\.exe)?( |$)", x))

    def assert_windows(self, line):
        self.assertRegex(line, r" -o \.build/[0-9]+/runner\.exe ")
        self.assertIn("-lws2_32", line)
        self.assertNotIn("-ldl", line.split())
        # the UTF-8 application manifest (src/runner.rc): without it the C
        # runtime reads a non-ASCII -p prompt in the ANSI code page
        self.assertRegex(line, r"\.build/[0-9]+/win_manifest\.o ")

    def assert_posix(self, line):
        self.assertRegex(line, r" -o \.build/[0-9]+/runner ")
        self.assertNotIn("-lws2_32", line)

    @unittest.skipIf(os.name == "nt", "stubs uname with a POSIX script; "
                     "the Windows job runs the real-uname case below")
    def test_windows_uname_selects_windows_without_os_variable(self):
        for uname in self.WINDOWS_UNAMES:
            with self.subTest(uname=uname):
                self.assert_windows(self.runner_link(uname))
                tsan = next(x for x in self.make_n("test-decide-race-gpu", uname)
                            if "-o test-decide-race-gpu-bin" in x)
                self.assertNotIn("-fsanitize=thread", tsan)

    # R6.85: the release's own command-line CFLAGS (.github/workflows/release.yml)
    RELEASE_CFLAGS = "CFLAGS=-O3 -ffast-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter -march=x86-64-v3"

    def model_compile(self, uname, args=()):
        return next(x for x in self.make_n("runner", uname, args) if " -c src/model.c " in x).split()

    def assert_portable(self, words, portable):
        has = "-DRUNNER_PORTABLE_MATH" in words and "src/pmath.h" in words
        self.assertEqual(has, portable, " ".join(words))

    @unittest.skipIf(os.name == "nt", "stubs uname with a POSIX script")
    def test_a_windows_default_build_takes_the_portable_math(self):
        """R6.85: the Windows C runtime's expf and logf differ in their last bits between ucrtbase versions, so
        one runner.exe gave two hosts two replies. A Windows build takes src/pmath.h's functions by default, also
        when a release sets CFLAGS on make's command line; PORTABLE_MATH=0 opts out. Linux and macOS keep the C
        library's (the live control: the same check sees the define when it is given by hand)."""
        win = self.WINDOWS_UNAMES[0]
        self.assert_portable(self.model_compile(win), True)
        self.assert_portable(self.model_compile(win, [self.RELEASE_CFLAGS]), True)
        self.assert_portable(self.model_compile(win, ["PORTABLE_MATH=0"]), False)
        self.assert_portable(self.model_compile(win, [self.RELEASE_CFLAGS, "PORTABLE_MATH=0"]), False)
        for uname in ("Linux", "Darwin"):
            with self.subTest(uname=uname):
                self.assert_portable(self.model_compile(uname), False)
                self.assert_portable(self.model_compile(uname, [self.RELEASE_CFLAGS]), False)
                self.assert_portable(self.model_compile(uname, [self.RELEASE_CFLAGS + " -DRUNNER_PORTABLE_MATH"]),
                                     True)

    @unittest.skipIf(os.name == "nt", "a Windows default build is portable: make test's own run is this case")
    def test_the_sampler_check_reads_a_portable_default_builds_digest(self):
        """R6.85: on Windows the default build is portable, so test_sample_nan's default binary names itself
        "portable" in its digest line. scripts/check-sample-nan.sh read only "digest default:", found nothing and
        failed every Windows run. Run here with PORTABLE_MATH=1, as a Windows default is built; the plain run (the
        default build named "default") is make test's own."""
        p = subprocess.run(["make", "test-sample-nan", "PORTABLE_MATH=1", "PYTHON=" + sys.executable], cwd=ROOT,
                           env=nested_make_env(), capture_output=True, text=True, timeout=900)
        self.assertEqual(p.returncode, 0, (p.stdout + p.stderr)[-800:])
        self.assertIn("sample-nan: ok", p.stdout)

    @unittest.skipIf(os.name == "nt", "stubs uname with a POSIX script")
    def test_posix_uname_keeps_its_branch(self):
        linux = self.runner_link("Linux")
        self.assert_posix(linux)
        self.assertIn("-ldl", linux.split())
        darwin = self.runner_link("Darwin")
        self.assert_posix(darwin)
        self.assertIn("Metal", darwin)
        self.assertNotIn("-ldl", darwin.split())

    @unittest.skipIf(os.name == "nt", "stubs uname with a POSIX script")
    def test_posix_links_no_manifest(self):
        for uname in ("Linux", "Darwin"):
            with self.subTest(uname=uname):
                self.assertNotIn("win_manifest", self.runner_link(uname))

    @unittest.skipIf(os.name == "nt", "stubs uname with a POSIX script")
    def test_a_missing_windres_stops_the_build_with_a_reason(self):
        """A runner.exe without the manifest builds and runs, and misreads
        every non-ASCII prompt, so the missing tool is an error that says
        what it costs, never a silent fallback."""
        uname = self.WINDOWS_UNAMES[0]
        obj = next(w for x in self.make_n("runner", uname) for w in x.split()
                   if w.endswith("/win_manifest.o"))
        env = nested_make_env(drop=("OS",))
        with tempfile.TemporaryDirectory() as td:
            stub = pathlib.Path(td) / "uname"
            stub.write_text("#!/bin/sh\necho '%s'\n" % uname)
            stub.chmod(0o755)
            env["PATH"] = td + os.pathsep + env["PATH"]
            p = subprocess.run(["make", "-B", obj, "WINDRES=definitely-not-windres"],
                               cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("'definitely-not-windres' not found", p.stderr)
        self.assertIn("UTF-8 manifest", p.stderr)
        self.assertFalse((ROOT / obj).exists())

    @unittest.skipIf(os.name == "nt", "stubs uname with a POSIX script")
    def test_os_windows_nt_still_selects_windows(self):
        # mingw32-make from cmd.exe has no uname; Windows sets OS there
        self.assert_windows(self.runner_link("Linux", ["OS=Windows_NT"]))

    @unittest.skipUnless(os.name == "nt", "the real-platform half of the "
                         "stubbed cases above; runs in the Windows job")
    def test_real_windows_shell_without_os_variable(self):
        self.assert_windows(self.runner_link())




class PlatformCoreSelection(unittest.TestCase):
    def classify(self, paths):
        p = subprocess.run([sys.executable, str(ROOT / 'scripts/ci-gates-core.py'),
                            '--nul-stdin'], input='\0'.join(paths).encode(),
                           capture_output=True, check=True)
        return p.stdout.decode().strip()

    def test_the_windows_regression_and_core_sources_select_the_gate(self):
        for path in ('tests/test_full_grad.c', 'src/model.c', 'src/model.h',
                     'Makefile', 'scripts/make-test-model.py',
                     '.github/workflows/ci.yml', 'tests/fixtures/quant-golden/data.bin'):
            with self.subTest(path=path):
                self.assertEqual(self.classify([path]), 'true')

    def test_prose_only_and_python_client_changes_keep_the_fast_path(self):
        self.assertEqual(self.classify(['docs/changelog-archive.md', 'CHANGELOG.md',
                                       'README.md', 'site/pages/index.html']), 'false')
        self.assertEqual(self.classify(['python/src/xyntetik_runner/client.py']), 'false')
        self.assertEqual(self.classify(['tests/test_decide.py']), 'false')
        self.assertEqual(self.classify([]), 'false')

    def test_a_core_path_in_a_mixed_diff_cannot_hide_behind_docs(self):
        self.assertEqual(self.classify(['docs/report.md', 'tests/test_full_grad.c']), 'true')
        self.assertEqual(self.classify(['tests/new_core_gate.c', 'docs/report.md']), 'true')

    def test_the_selected_windows_suite_blocks_the_required_pr_gate(self):
        workflow = (ROOT / '.github/workflows/ci.yml').read_text()
        windows = workflow.split('\n  windows-suite:\n', 1)[1].split('\n  thread-sanitizer:', 1)[0]
        self.assertIn("github.event_name == 'pull_request'", windows)
        self.assertIn("needs.changes.outputs.gates_core == 'true'", windows)
        self.assertIn('fromJSON', windows)
        # R6.68.47: a pull request that is not prose alone runs the Python
        # part; one that touches a core path runs gates-core beside it
        self.assertIn("needs.changes.outputs.engine == 'true'", windows)
        self.assertIn("""'["gates-core","python"]' || '["python"]'""", windows)
        self.assertNotIn("""'pull_request' && '["gates-core"]'""", windows)
        gate = workflow.split('\n  pr-gate:\n', 1)[1]
        self.assertIn('windows-suite', gate.split('\n    if:', 1)[0])




class ReverseProxySelection(unittest.TestCase):
    def classify(self, paths):
        p = subprocess.run([sys.executable, str(ROOT / 'scripts/ci-gates-core.py'),
                            '--scope', 'reverse-proxy', '--nul-stdin'],
                           input='\0'.join(paths).encode(), capture_output=True, check=True)
        return p.stdout.decode().strip()

    def test_recipe_inputs_select_the_proxy_smoke(self):
        for path in ('examples/reverse-proxy/compose.yaml', 'examples/reverse-proxy/Caddyfile',
                     'examples/reverse-proxy/start.sh', 'docs/reverse-proxy.md',
                     'scripts/test-reverse-proxy.py'):
            with self.subTest(path=path):
                self.assertEqual(self.classify([path]), 'true')

    def test_unrelated_docs_and_c_only_diffs_skip_the_proxy(self):
        for paths in (['README.md', 'docs/report.md'], ['src/model.c'],
                      ['tests/test_full_grad.c'], ['.github/workflows/metadata.yml'], []):
            with self.subTest(paths=paths):
                self.assertEqual(self.classify(paths), 'false')

    def test_recipe_docs_select_it_even_without_engine_changes(self):
        self.assertEqual(self.classify(['docs/reverse-proxy.md']), 'true')
        workflow = (ROOT / '.github/workflows/ci.yml').read_text()
        job = workflow.split('\n  reverse-proxy:\n', 1)[1].split('\n  thread-sanitizer:', 1)[0]
        self.assertIn("needs.changes.outputs.reverse_proxy == 'true'", job)
        self.assertNotIn("needs.changes.outputs.engine == 'true'", job)


class ExternalAnchorContracts(unittest.TestCase):
    """R6.152.5: keep the model-signing anchors in CI `anchors` (--no-skips),
    the Clef-only LoRA cases free of dead qwen35 skips, and the v1.24.0 replay
    boundary step named in the release checklist."""

    def test_ci_anchors_runs_both_model_signing_suites_without_skips(self):
        make = (ROOT / "Makefile").read_text(encoding="utf-8")
        anchor_block = make.split("ANCHOR_TESTS =", 1)[1].split("test-anchors:", 1)[0]
        self.assertIn("tests/test_sign_model.py", anchor_block)
        self.assertIn("tests/test_oms.py", anchor_block)
        target = make.split("test-anchors:", 1)[1].split(".PHONY: test-anchors", 1)[0]
        self.assertIn("check-junit.py --no-skips-matching '.'", target)
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        job = workflow.split("\n  anchors:\n", 1)[1].split("\n  windows-suite:\n", 1)[0]
        self.assertIn("model-signing", job)
        self.assertIn("test-anchors", job)

    def test_clef_lora_cases_do_not_self_skip_on_qwen35(self):
        src = (ROOT / "tests/test_lora_qwen35.py").read_text(encoding="utf-8")
        self.assertNotIn("the clef fixture carries this case", src)

    def test_release_checklist_names_v1_24_0_replay_boundary_step(self):
        doc = (ROOT / "docs/release-checklist.md").read_text(encoding="utf-8")
        self.assertIn("XR_RELEASE_1_24_0_BIN", doc)
        self.assertIn("test_replay_across_the_1_24_0_boundary_is_unchanged", doc)
        self.assertIn("16340f21080120af2674056f81fec73bb44aecf722fac6e2dd1cbbd5fa82b905", doc)


class PmathOneCopyContract(unittest.TestCase):
    """R6.164: portable math bodies live ONLY in strict objects (src/pmath.c and
    the five strict Inkling objects); fast-math files see declarations only,
    requesting bodies under __FAST_MATH__ is a compile-time error, and a
    fast-math object carrying a pmath body fails check-pmath-one-copy.py."""

    def test_makefile_wires_strict_pmath_object_and_gates_into_make_test(self):
        make = (ROOT / "Makefile").read_text(encoding="utf-8")
        pmath_strict_flags = make.split("PMATH_STRICT_FLAGS =", 1)[1].splitlines()[0]
        pmath_strict_defs = make.split("PMATH_STRICT_DEFS =", 1)[1].splitlines()[0]
        pmath_strict = make.split("PMATH_STRICT =", 1)[1].splitlines()[0]
        pmath_cflags = make.split("PMATH_CFLAGS =", 1)[1].splitlines()[0]
        self.assertIn("PMATH_OBJ = $(OBJDIR)/pmath.o", make)
        self.assertIn("-fno-fast-math -ffp-contract=off", pmath_strict_flags)
        self.assertIn("-DRUNNER_PMATH_STRICT_BODIES", pmath_strict_defs)
        self.assertIn("-DRUNNER_PMATH_IMPL", pmath_strict_defs)
        self.assertIn("$(PMATH_STRICT_FLAGS)", pmath_strict)
        self.assertIn("$(PMATH_STRICT_DEFS)", pmath_strict)
        self.assertIn("$(PMATH_STRICT_FLAGS)", pmath_cflags)
        self.assertIn("$(PMATH_STRICT_DEFS)", pmath_cflags)
        self.assertIn("-DRUNNER_PMATH_STRICT_BODIES", make.split("INKLING2_CFLAGS =", 1)[1].splitlines()[0])
        self.assertIn("test-pmath-one-copy", make)
        self.assertIn("$(TEST_PMATH_GATE)", make)
        self.assertIn("scripts/check-pmath-one-copy.py", make)

    def test_every_pmath_compile_recipe_uses_pmath_strict(self):
        make = (ROOT / "Makefile").read_text(encoding="utf-8")
        # Every Makefile recipe compiling src/pmath.c (including cross-riscv64's loop)
        # must expand $(PMATH_STRICT) or $(PMATH_CFLAGS) rather than hand-copying defines.
        compile_lines = [
            (lineno, ln.strip())
            for lineno, ln in enumerate(make.splitlines(), 1)
            if ln.startswith("\t")
            and "src/pmath.c" in ln
            and ("-c src/pmath.c" in ln or '"$$f" = "src/pmath.c"' in ln)
            and "grep --" not in ln
        ]
        self.assertGreaterEqual(len(compile_lines), 7, f"expected >=7 pmath.c compile recipes, found {compile_lines}")
        for lineno, ln in compile_lines:
            self.assertTrue(
                "$(PMATH_STRICT)" in ln or "$(PMATH_CFLAGS)" in ln,
                f"Makefile:{lineno} compiles src/pmath.c without $(PMATH_STRICT)/$(PMATH_CFLAGS): {ln}",
            )
            self.assertNotIn(
                "-DRUNNER_PMATH_STRICT_BODIES",
                ln,
                f"Makefile:{lineno} hand-copies -DRUNNER_PMATH_STRICT_BODIES instead of $(PMATH_STRICT): {ln}",
            )
            self.assertNotIn(
                "-DRUNNER_PMATH_IMPL",
                ln,
                f"Makefile:{lineno} hand-copies -DRUNNER_PMATH_IMPL instead of $(PMATH_STRICT): {ln}",
            )

    def test_pmath_header_refuses_strict_bodies_under_fast_math(self):
        import shutil
        import tempfile
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        self.assertIsNotNone(cc, "no C compiler found on PATH")
        with tempfile.TemporaryDirectory() as td:
            out_o = pathlib.Path(td) / "probe.o"
            p = subprocess.run(
                [cc, "-O3", "-ffast-math", "-DRUNNER_PMATH_STRICT_BODIES",
                 "-I", str(ROOT / "src"), "-x", "c", "-c", "-", "-o", str(out_o)],
                input='#include "pmath.h"\nint r6164_probe(void){return 0;}\n',
                capture_output=True, text=True,
            )
            self.assertNotEqual(p.returncode, 0, "pmath.h must reject -ffast-math + RUNNER_PMATH_STRICT_BODIES")
            self.assertIn("strict pmath bodies", p.stderr)

    def _checker(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("check_pmath_one_copy", ROOT / "scripts/check-pmath-one-copy.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_the_live_control_passes_on_the_real_pmath_object(self):
        """The strict pmath.o this host's compiler builds passes on its own. AArch64 clang builds pmath's
        doubles from MOVZ/MOVK immediates, so no eight-byte copy of ln2_hi exists in the object and the
        byte search alone failed every Apple Silicon `make test` (R6.164.1)."""
        import shutil
        import tempfile
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        nm = shutil.which("nm")
        if not cc or not nm:
            self.skipTest("cc or nm unavailable")
        with tempfile.TemporaryDirectory() as td:
            pmath_o = pathlib.Path(td) / "pmath.o"
            subprocess.run(
                [cc, "-O3", "-fno-fast-math", "-ffp-contract=off", "-fno-trapping-math",
                 "-DRUNNER_PMATH_STRICT_BODIES", "-DRUNNER_PMATH_IMPL", "-std=gnu11",
                 "-I", str(ROOT / "src"), "-c", str(ROOT / "src/pmath.c"), "-o", str(pmath_o)],
                check=True, capture_output=True, text=True,
            )
            r = subprocess.run(
                [sys.executable, str(ROOT / "scripts/check-pmath-one-copy.py"),
                 "--nm", nm, "--cc", cc, "--pmath-obj", str(pmath_o), "--", str(pmath_o)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("unfolded Cody-Waite reductions", r.stdout)

    @staticmethod
    def _fake_objdump(td, name, text, rc=0):
        """A stand-in disassembler that prints `text` and exits `rc`: a Python script run by this
        interpreter, so it runs on Windows as on Linux and macOS (a #!/bin/sh file does not)."""
        out = pathlib.Path(td) / (name + ".txt")
        out.write_text(text)
        fake = pathlib.Path(td) / (name + ".py")
        fake.write_text("import sys\nsys.stdout.write(open(%r).read())\nsys.exit(%d)\n" % (str(out), rc))
        return [sys.executable, str(fake)]

    def test_a_blind_disassembler_is_an_error_not_an_empty_result(self):
        """The object decides whether its disassembly is needed: an AArch64 object (here a bare Mach-O
        arm64 header and an ELF aarch64 one, no toolchain needed) whose disassembler exits non-zero,
        prints nothing or is not on PATH FAILS the constant search with a line naming the object,
        where an empty set would have read as "no constant built here" (R6.164.1). An x86-64 object
        is read by its bytes alone and needs no disassembler."""
        mod = self._checker()
        with tempfile.TemporaryDirectory() as td:
            macho = pathlib.Path(td) / "arm64-macho.o"
            macho.write_bytes(b"\xcf\xfa\xed\xfe" + (0x0100000C).to_bytes(4, "little") + bytes(56))
            elf = pathlib.Path(td) / "aarch64-elf.o"
            elf.write_bytes(b"\x7fELF\x02\x01\x01" + bytes(11) + (183).to_bytes(2, "little") + bytes(44))
            cases = {
                "exits 1": self._fake_objdump(td, "fails", "", rc=1),
                "prints nothing": self._fake_objdump(td, "silent", ""),
                "not on PATH": [str(pathlib.Path(td) / "no-such-objdump")],
            }
            for obj in (macho, elf):
                self.assertEqual(mod.object_machine(obj), "aarch64", obj.name)
                for what, cmd in cases.items():
                    consts, how, err = mod.read_constants(obj, cmd)
                    self.assertEqual((consts, how), (set(), "disassembly"), what)
                    self.assertTrue(err and str(obj) in err and "could not read" in err, f"{obj.name}, {what}: {err}")
            x86 = pathlib.Path(td) / "x86-64-macho.o"
            x86.write_bytes(b"\xcf\xfa\xed\xfe" + (0x01000007).to_bytes(4, "little") + bytes(56))
            self.assertEqual(mod.read_constants(x86, cases["not on PATH"]), (set(), "bytes", None))
            other = pathlib.Path(td) / "unknown.o"
            other.write_bytes(bytes(64))
            self.assertIn("no machine this check knows", mod.read_constants(other, cases["exits 1"])[2])

    def test_aarch64_immediates_are_read_as_the_doubles_they_build(self):
        """The constant search reads a register's MOVZ/MOVN/MOVK run back into its 64-bit value, in both
        disassemblers' spelling, on any host (the disassembly is canned, so an x86-64 CI job checks the
        AArch64 reading too). The values are the published IEEE-754 bits of each constant."""
        mod = self._checker()
        llvm = (
            "0000000000000478 <_p_expf>:\n"
            "     478: d2bfdc09     \tmov\tx9, #0xfee00000         ; =4276092928\n"
            "     47c: f2c5c849     \tmovk\tx9, #0x2e42, lsl #32\n"
            "     480: 9e670121     \tfmov\td1, x9\n"   # an unrelated line between the halves
            "     484: f2e7fcc9     \tmovk\tx9, #0x3fe6, lsl #48\n"
            "     488: d2878ec8     \tmov\tx8, #0x3c76             ; =15478\n"
            "     48c: f2a6af28     \tmovk\tx8, #0x3579, lsl #16\n"
            "     490: f2c73de8     \tmovk\tx8, #0x39ef, lsl #32\n"
            "     494: f2e7bd48     \tmovk\tx8, #0x3dea, lsl #48\n"
            "0000000000000500 <_p_sinf>:\n"
            "     500: f2e7f248     \tmovk\tx8, #0x3f92, lsl #48\n"   # x8 does not carry into a new function
        )
        gnu = (
            "0000000000000000 <p_cosf>:\n"
            "   0:\td28b8a00 \tmov\tx0, #0x2d18                \t// #11544\n"
            "   4:\tf2a88840 \tmovk\tx0, #0x5444, lsl #16\n"
            "   8:\tf2c43f60 \tmovk\tx0, #0x21fb, lsl #32\n"
            "   c:\tf2e7f320 \tmovk\tx0, #0x3ff9, lsl #48\n"
            "  10:\t92800000 \tmov\tx1, #0xffffffffffffffff    \t// #-1\n"
        )
        with tempfile.TemporaryDirectory() as td:
            seen = []
            for i, text in enumerate((llvm, gnu)):
                values, err = mod.immediate_doubles(self._fake_objdump(td, "d%d" % i, text), pathlib.Path(td) / "x.o")
                self.assertIsNone(err)
                seen.append(values)
        llvm_values, gnu_values = seen
        self.assertIn(0x3FE62E42FEE00000, llvm_values)          # ln2_hi
        self.assertIn(0x3DEA39EF35793C76, llvm_values)          # ln2_lo
        self.assertNotIn(0x3F923DEA39EF3C76, llvm_values)       # x8's halves stay in their function
        self.assertIn(0x3FF921FB54442D18, gnu_values)           # pio2_hi
        self.assertIn(0xFFFFFFFFFFFFFFFF, gnu_values)
        empty = pathlib.Path(tempfile.mkdtemp()) / "empty.o"
        empty.write_bytes(b"")
        self.assertEqual(mod.find_pmath_constants(empty, llvm_values), {"ln2_hi", "ln2_lo"})

    def test_one_copy_check_rejects_fast_math_object_with_pmath_body(self):
        import shutil
        import tempfile
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        nm = shutil.which("nm")
        if not cc or not nm:
            self.skipTest("cc or nm unavailable")
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            pmath_o = td / "pmath.o"
            bad_o = td / "bad_fastmath.o"
            subprocess.run(
                [cc, "-O3", "-fno-fast-math", "-ffp-contract=off", "-fno-trapping-math",
                 "-DRUNNER_PMATH_STRICT_BODIES", "-DRUNNER_PMATH_IMPL", "-std=gnu11",
                 "-I", str(ROOT / "src"), "-c", str(ROOT / "src/pmath.c"), "-o", str(pmath_o)],
                check=True, capture_output=True, text=True,
            )
            # Red probe: a fast-math object containing an inlined Cody-Waite exp body
            bad_src = (
                "double r6164_bad_exp(double x) {\n"
                "  const double ln2_hi = 6.93147180369123816490e-01;\n"
                "  const double ln2_lo = 1.90821492927058770002e-10;\n"
                "  const double inv_ln2 = 1.44269504088896338700e+00;\n"
                "  double kd = x * inv_ln2;\n"
                "  int k = (int)(kd >= 0 ? kd + 0.5 : kd - 0.5);\n"
                "  double r = (x - (double)k * ln2_hi) - (double)k * ln2_lo;\n"
                "  return ((0.5 * r + 1.0) * r + 1.0);\n"
                "}\n"
            )
            subprocess.run(
                [cc, "-O3", "-ffast-math", "-std=gnu11", "-x", "c", "-c", "-", "-o", str(bad_o)],
                input=bad_src, check=True, capture_output=True, text=True,
            )
            # 1) As a non-strict object: must fail
            r1 = subprocess.run(
                [sys.executable, str(ROOT / "scripts/check-pmath-one-copy.py"),
                 "--nm", nm, "--cc", cc, "--pmath-obj", str(pmath_o), "--", str(pmath_o), str(bad_o)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r1.returncode, 0, f"non-strict fast-math body must fail: {r1.stdout}\n{r1.stderr}")
            self.assertIn("outside strict objects", r1.stderr)
            # 2) Even if listed as --strict-obj: must fail on folded reduction or fused double op
            r2 = subprocess.run(
                [sys.executable, str(ROOT / "scripts/check-pmath-one-copy.py"),
                 "--nm", nm, "--cc", cc, "--pmath-obj", str(pmath_o),
                 "--strict-obj", str(bad_o), "--", str(pmath_o), str(bad_o)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r2.returncode, 0, f"fast-math body listed as strict must fail: {r2.stdout}\n{r2.stderr}")
            self.assertTrue(
                "folded" in r2.stderr or "fused double" in r2.stderr,
                f"expected folded/fused-double diagnostic, got: {r2.stderr}",
            )


@needs_make
class GateShellKeepsGoing(unittest.TestCase):
    """R6.161.6: a gate target built as one chained recipe ran nothing after its first red line, even
    under `make -k`. Through scripts/gate-shell.sh, make -k runs every gate after a failure and the
    target still fails, naming each failed gate; a plain make still stops at the first one."""

    RECIPE = (
        "SHELL := ./gate-shell.sh\n"
        "export GATE_FAILURES := failures\n"
        "gates:\n"
        "\t@: > \"$$GATE_FAILURES\"\n"
        "\techo first >> ran.txt\n"
        "\techo second >> ran.txt; exit 3\n"
        "\techo third >> ran.txt\n"
        "\t@sh ./gate-summary.sh \"$$GATE_FAILURES\" gates\n"
    )

    def run_make(self, extra):
        with tempfile.TemporaryDirectory(prefix="gate test ") as td:
            td = pathlib.Path(td)
            ran = td / "ran.txt"
            mk = td / "gates.mk"
            # GNU make and sh both parse the recipe. Keep native Windows
            # drive letters, backslashes and spaces out of both parsers.
            for script in ("gate-shell.sh", "gate-summary.sh"):
                shutil.copy2(ROOT / "scripts" / script, td / script)
            mk.write_text(self.RECIPE)
            # a nested make takes only the flags this test gives it, never the calling make's (R6.161.8)
            p = subprocess.run(["make", "-f", mk.name, *extra, "gates"], cwd=td, env=nested_make_env(),
                               capture_output=True, text=True)
            return p, (ran.read_text().split() if ran.exists() else [])

    def test_make_k_runs_every_gate_after_a_failure_and_still_fails(self):
        p, ran = self.run_make(["-k"])
        self.assertEqual(ran, ["first", "second", "third"], p.stdout + p.stderr)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("gate summary: 1 gate(s) failed in gates under make -k:", p.stdout)
        self.assertIn("FAILED (exit 3): echo second", p.stdout)

    def test_a_plain_make_still_stops_at_the_first_failure(self):
        p, ran = self.run_make([])
        self.assertEqual(ran, ["first", "second"], p.stdout + p.stderr)
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("gate summary", p.stdout)

    # MAKEFLAGS as GNU make spells it (3.81 is macOS's, 4.4 Linux's and MSYS2's), at the top level and
    # in a sub-make started with --no-print-directory, and whether it holds -k. A `k` in an option's
    # argument (an include directory, -I/some/kit) is not -k.
    KEEP_GOING = [
        ("k", True), (" --no-print-directory -k", True), ("k --no-print-directory", True),      # 3.81, 4.4
        ("kI /some/kit", True), (" --no-print-directory -kI /some/kit", True),                 # 3.81
        ("k -I/some/kit --no-print-directory", True), ("ks -j2 --jobserver-auth=fifo:/tmp/x", True),
        ("sk --jobserver-fds=3,4 -j", True),
        ("I /some/kit", False), (" --no-print-directory -I /some/kit", False),                 # 3.81
        ("I /some/kit -i", False), ("sI kit", False), ("I kit", False),
        (" -I/some/kit", False), (" -Ikit --no-print-directory", False), ("s -Ikit", False),   # 4.4
        ("i -I/some/kit", False), ("", False), ("n", False), ("ks -S", False),
        ("-- KIT=1", False), ("k -- KIT=1", True),
    ]

    def test_only_the_option_clusters_say_keep_going(self):
        """Oracle's case: a word of MAKEFLAGS that is an option's argument (`-I/some/kit`) is not -k.
        A plain make started with one would have recorded a failing gate and run on."""
        with tempfile.TemporaryDirectory() as tmp:
            failures = pathlib.Path(tmp) / "failures"
            for flags, keep in self.KEEP_GOING:
                failures.write_text("")
                env = dict(os.environ, MAKEFLAGS=flags, GATE_FAILURES=str(failures))
                p = subprocess.run(["sh", str(ROOT / "scripts/gate-shell.sh"), "-c", "exit 3"], env=env,
                                   capture_output=True, text=True)
                self.assertEqual((p.returncode, bool(failures.read_text())), (0, True) if keep else (3, False),
                                 f"MAKEFLAGS={flags!r}: keep-going is {keep}")

    def test_the_chained_gate_targets_use_the_gate_shell(self):
        make = (ROOT / "Makefile").read_text(encoding="utf-8")
        for target in ("test-gates-core-run", "test-gates-batch-run", "test-gates", "test-metal", "test"):
            self.assertIn("%s: SHELL := $(GATE_SHELL)" % target, make)
            self.assertIn('sh scripts/gate-summary.sh "$$GATE_FAILURES" %s' % target.replace("-run", ""), make)


class RootBinariesRelinkOnAConfigurationSwitch(unittest.TestCase):
    """R6.161.7: every test binary a rule compiles and links into the repository root (`$(CC) ... -o $@`)
    is in ROOT_TEST_BINS, the list that depends on the configuration stamp. One left out keeps a binary
    from another configuration after a switch of T3, PORTABLE_MATH, STRICT, CC or CFLAGS: make calls it
    up to date, and a gate runs the wrong build. test-makefile-sane checks the relink itself."""

    RULE = re.compile(r"^((?:\$\([A-Z0-9_]+\)|[A-Za-z][\w.+-]*)(?:\s+(?:\$\([A-Z0-9_]+\)|[A-Za-z][\w.+-]*))*)\s*:(?![=:])")

    def _linked_rule_targets(self, lines):
        out, i = [], 0
        while i < len(lines):
            m = self.RULE.match(lines[i])
            if not m:
                i += 1
                continue
            j = i + 1
            while lines[j - 1].endswith("\\"):
                j += 1
            recipe = []
            while j < len(lines) and (lines[j].startswith("\t") or not lines[j].strip()):
                if lines[j].startswith("\t"):
                    recipe.append(lines[j])
                j += 1
            body = "\n".join(recipe)
            if re.search(r"\$\((CC|CXX|NVCC)\)", body) and re.search(r'-o "?\$@', body):
                out += m.group(1).split()
            i = j
        return out

    def test_every_root_link_rule_is_in_root_test_bins(self):
        make = (ROOT / "Makefile").read_text(encoding="utf-8")
        listed_src = make.split("\nROOT_TEST_BINS = ", 1)[1]
        listed = set()
        for line in listed_src.splitlines():
            listed.update(line.replace("\\", " ").split())
            if not line.rstrip().endswith("\\"):
                break
        # object-directory targets (*_OBJ, and those expanding under $(OBJDIR)) are keyed by configuration
        linked = {t for t in self._linked_rule_targets(make.splitlines()) if not t.endswith("_OBJ)")}
        self.assertGreaterEqual(len(linked), 150, "the link rules were not found")
        self.assertEqual(sorted(linked - listed), [], "root link rules missing from ROOT_TEST_BINS")
        self.assertIn("$(foreach b,$(ROOT_TEST_BINS),$(if $(findstring /,$(b)),,$(b))): $(CONFIG_STAMP) $(CONFIG_SWITCH)", make)


class BuildStamp(unittest.TestCase):
    """R6.67: a binary states the commit it was built from. The stamp was
    given to provenance.o alone, so the binaries made from $(SRC) in one
    command, the sanitized runner-debug among them, said commit null, and the
    daily sanitized suite went red on the test that reads it (2026-11-13, the
    first scheduled run after the stamp merged)."""

    def test_every_binary_built_from_the_sources_takes_the_stamp(self):
        make = (ROOT / "Makefile").read_text(encoding="utf-8")
        whole = [line for line in make.splitlines()
                 if line.startswith("\t") and re.search(r"\$\((SAN_)?SRC\) -o ", line)]
        self.assertGreaterEqual(len(whole), 4, "the whole-source recipes were not found")
        for line in whole:
            self.assertIn("$(BUILD_STAMP)", line, line.strip())
        # and each is rebuilt when the commit moves, as provenance.o is
        for target in ("runner-no-write-timeout", "runner-sigpipe-default",
                       "runner-turn-guard", "debug"):
            rule = re.search(r"^%s:.*$" % re.escape(target), make, re.M)
            self.assertIsNotNone(rule, target)
            self.assertIn("$(OBJDIR)/build-commit.stamp", rule.group(0), target)


class RunnerBinaryName(unittest.TestCase):
    """A test that looks for `runner` without `.exe` skips as "not built" on
    Windows for ever: twelve certify-envelope tests and one truncation test
    never ran there (R6.68.13), and the skip reason they printed was false.
    Every test that resolves the built binary names both spellings."""

    # test_cuda_act_probe.py writes the path into a report as text and never
    # executes it; this file holds the pattern's own examples
    TEXT_ONLY = {"test_cuda_act_probe.py", "test_ci_contracts.py"}
    BARE = re.compile(r'''(ROOT\s*/\s*"runner"(?!\s*/)|join\(ROOT,\s*"runner"\))''')

    def test_no_test_resolves_the_binary_without_its_windows_name(self):
        bad = []
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            if path.name in self.TEXT_ONLY:
                continue
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if self.BARE.search(line) and "runner.exe" not in line:
                    bad.append(f"{path.name}:{n}: {line.strip()}")
        self.assertEqual(bad, [], "name runner.exe on win32 as tests/conftest.py does")

    def test_the_pattern_catches_the_three_spellings_it_was_written_for(self):
        for line in ('RUNNER = os.path.join(ROOT, "runner")',
                     '    exe = ROOT / "runner"',
                     'exe = os.environ.get("RUNNER_EXE") or str(ROOT / "runner")'):
            self.assertTrue(self.BARE.search(line), line)
        for line in ('exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")',
                     'p = ROOT / "runner" / "python"'):
            self.assertFalse(self.BARE.search(line) and "runner.exe" not in line, line)


class NoEmptyCudaVisibleDevices(unittest.TestCase):
    """An empty CUDA_VISIBLE_DEVICES hides the CUDA card on Linux and not on
    Windows, where the driver reads the empty value as unset (R6.152.8.1): a
    test copied with it ran with the device visible there and failed for a
    reason it did not name. The no-device environment comes from
    tests/_no_device.py (-1, which hides the card on both); --gpu off is the
    runner's own word for it. No test, script, tool, workflow, Makefile line
    or checklist line sets the variable empty again.

    The scan covers what runs, or tells someone to run, today: tests/,
    scripts/, tools/, .github/, the Makefile and docs/release-checklist.md.
    The committed records of past runs (docs/golden-pass-evidence/ and the
    docs/*-evidence/ directories) are left as they ran and are outside it."""

    SCAN_DIRS = ("tests", "scripts", "tools", ".github")
    SCAN_FILES = ("Makefile", "docs/release-checklist.md")
    SUFFIXES = {".py", ".sh", ".ps1", ".bat", ".cmd", ".txt", ".md", ".yml", ".yaml", ".mk", ".json", ".toml", ""}
    SELF = {"tests/test_ci_contracts.py"}   # the pattern's own examples, below
    # the shell and Make spelling (= then a space, a line continuation or the end of the line), the quoted empty
    # value after = or : (Python keywords and dicts, PowerShell, YAML), and a quoted empty second argument
    # (os.environ.setdefault, putenv)
    EMPTY = re.compile(r'''CUDA_VISIBLE_DEVICES(?:=(?=[ \t]|\\|$)|["']?\]?\s*[:=]\s*(?:""|'')(?![\w"'])'''
                       r'''|["']\s*,\s*(?:""|'')\s*\))''')

    def _files(self):
        paths = [ROOT / f for f in self.SCAN_FILES]
        for d in self.SCAN_DIRS:
            paths += [p for p in sorted((ROOT / d).rglob("*")) if p.is_file() and p.suffix in self.SUFFIXES]
        for p in paths:
            rel = p.relative_to(ROOT).as_posix()
            if rel in self.SELF or p.stat().st_size > 4 << 20:
                continue
            try:
                yield rel, p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue   # a binary fixture

    def test_nothing_sets_cuda_visible_devices_empty(self):
        bad = [f"{rel}:{n}: {line.strip()}" for rel, text in self._files()
               for n, line in enumerate(text.splitlines(), 1) if self.EMPTY.search(line)]
        self.assertEqual(bad, [], "hide the CUDA card with tests/_no_device.py (CUDA_VISIBLE_DEVICES=-1) or "
                                  "--gpu off: an empty value hides nothing on Windows")

    def test_the_scan_reads_the_files_it_names(self):
        seen = {rel for rel, _ in self._files()}
        for rel in ("Makefile", "docs/release-checklist.md", "tests/_no_device.py", "scripts/ci-pr-sanitized.py",
                    "tests/test_fit_json.py"):
            self.assertIn(rel, seen)

    def test_the_pattern_catches_the_spellings_it_was_written_for(self):
        v = "CUDA_VISIBLE_DEVICES"
        for line in (f'{v}= RUNNER_ALLOW_UNVERIFIED_QWEN4=1 ./runner \\', f'export {v}=', f'SAN = {v}= X=8 \\',
                     f'set {v}=', f'    {v}="",', f'    return {{**env, "{v}": "", **(extra or {{}})}}',
                     f'env = dict(os.environ, {v}="")', f'env["{v}"] = ""', f"env['{v}'] = ''",
                     f"$env:{v} = ''", f'      {v}: ""', f'{v}="" HF_HUB_OFFLINE=1 pytest',
                     f'os.environ.setdefault("{v}", "")', f'run(exe, m, {v}="", RUNNER_X=1)'):
            self.assertTrue(self.EMPTY.search(line), line)
        for line in (f'{v}=-1 HF_HUB_OFFLINE=1 pytest', f'env={{"{v}": None}}', f'"{v}", "CUDA_DEVICE_ORDER",',
                     f'{v}=<your GPU or MIG device>', f"lines.append(f\"{v} is {{os.environ['{v}']!r}}\")",
                     f'if "{v}" in os.environ:', f'{v}=0 ./test-gpu-identity', f'no_device = {{"{v}": "-1"}}'):
            self.assertFalse(self.EMPTY.search(line), line)


class EveryPytestRunRefusesAFixtureNotGenerated(unittest.TestCase):
    """R6.161.12: a case that skips because its fixture was "not generated" passes as a skip wherever its pytest run
    is not followed by a JUnit check that refuses it. test-cuda-gated let four tests/test_train.py cases through that
    way on a fresh tree, the class's third instance (test-python's root pytest and the fit test's declared list were
    the first two, R6.161.9). So every pytest run in the Makefile's recipes and in the workflows' run steps
    (scripts/conformance.sh runs pytest with its caller's arguments, so its calls count) writes its own JUnit record,
    and a check-junit call after it reads that record with options that refuse such a skip. What is tested is the
    rule, not a spelling: the call's own options are run against a record holding one "not generated" skip, so
    --no-skips, '.', or any pattern that matches the reason all hold, and a pattern that does not, fails."""

    RUN = re.compile(r"-m pytest\b|scripts/conformance\.sh\b")
    JUNIT = re.compile(r"--junitxml[= ](\S+)")
    DIRECTIVE = re.compile(r"^(?:ifeq|ifneq|ifdef|ifndef|else|endif)\b")

    @staticmethod
    def _logical(lines):
        """(first line number, text) per logical line, joining backslash continuations."""
        out, cur, start = [], None, None
        for n, line in lines:
            if cur is None:
                cur, start = line, n
            else:
                cur += " " + line.strip()
            if cur.rstrip().endswith("\\"):
                cur = cur.rstrip()[:-1]
                continue
            out.append((start, cur))
            cur = None
        if cur is not None:
            out.append((start, cur))
        return out

    def _makefile_runs(self):
        """Each recipe as (name, logical lines): a rule's tab lines, through the conditionals, comments and blank
        lines between them, up to the next line that is none of those."""
        lines = (ROOT / "Makefile").read_text(encoding="utf-8").split("\n")
        blocks, cur = [], None
        for n, line in enumerate(lines, 1):
            if line.startswith("\t"):
                if cur is None:
                    cur = ("Makefile:%d" % n, [])
                    blocks.append(cur)
                cur[1].append((n, line))
            elif not line.strip() or line.startswith("#") or self.DIRECTIVE.match(line):
                continue
            else:
                cur = None
        return [(name, self._logical(body)) for name, body in blocks]

    def _workflow_runs(self):
        """Each workflow job as (name, logical lines of its run steps, in order)."""
        jobs = []
        for wf in sorted((ROOT / ".github/workflows").glob("*.yml")):
            lines = wf.read_text(encoding="utf-8").split("\n")
            in_jobs, job, i = False, None, 0
            while i < len(lines):
                line = lines[i]
                if re.match(r"^jobs:\s*$", line):
                    in_jobs = True
                m = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
                if in_jobs and m:
                    job = ("%s:%s" % (wf.name, m.group(1)), [])
                    jobs.append(job)
                m = re.match(r"^(\s+)(?:- )?run:\s*(.*)$", line)
                if job and m:
                    indent, value = len(m.group(1)), m.group(2).strip()
                    body = []
                    if value in ("|", "|-", ">", ">-"):
                        j = i + 1
                        while j < len(lines) and (not lines[j].strip()
                                                  or len(lines[j]) - len(lines[j].lstrip()) > indent):
                            body.append((j + 1, lines[j]))
                            j += 1
                        i = j - 1
                    else:
                        body.append((i + 1, value))
                    job[1].extend(self._logical(body))
                i += 1
        return jobs

    @staticmethod
    def _options(text):
        """check-junit.py's options on a logical line, up to the shell's next ; && or ||, without record paths."""
        import shlex
        rest = text.split("check-junit.py", 1)[1]
        lex = shlex.shlex(rest, posix=True, punctuation_chars=";&|")
        lex.whitespace_split = True
        opts = []
        for tok in lex:
            if tok in (";", "&&", "||", "&", "|"):
                break
            if not tok.endswith(".xml"):
                opts.append(tok)
        return opts

    @staticmethod
    def _stops_at_a_failed_run(before, rest):
        """A run and its check on one shell line: the line's status is its last command's, so a failed run must
        stop the line, by 'set -e' before the run or by '&&' between the run and the check."""
        if re.search(r"(?:^|[;\s@])set -e\b", before):
            return True
        between = rest[:rest.index("check-junit.py")]
        seps = re.findall(r"&&|\|\||;", between)
        return bool(seps) and seps[-1] == "&&"

    def _refuses(self, opts):
        with tempfile.TemporaryDirectory() as td:
            xml = pathlib.Path(td) / "r.xml"
            def run(body):
                xml.write_text("<testsuite><testcase name='a'/>%s</testsuite>" % body)
                return subprocess.run([sys.executable, str(ROOT / "scripts/check-junit.py"), *opts, str(xml)],
                                      capture_output=True).returncode
            clean = run("")
            skip = run("<testcase name='b'><skipped message='fixture test-x.gguf not generated (see the test "
                       "target)'/></testcase>")
            return clean == 0 and skip == 1

    def _check(self, units):
        problems, paths = [], {}
        for unit, logical in units:
            for k, (n, text) in enumerate(logical):
                if not self.RUN.search(text) or text.lstrip().startswith("#"):
                    continue
                m = self.JUNIT.search(text)
                if not m:
                    problems.append("%s line %d: a pytest run writes no JUnit record" % (unit, n))
                    continue
                path = m.group(1).strip("'\"")
                paths.setdefault(unit.split(":")[0] if unit.startswith("Makefile") else unit, []).append(
                    (path, "%s line %d" % (unit, n)))
                # the rest of the run's own logical line (a shell block joined by continuations), then the lines after
                rest = text[m.end():]
                checks = [t for t in [rest] + [t for _, t in logical[k + 1:]] if "check-junit.py" in t and path in t]
                if "check-junit.py" in rest and path in rest and not self._stops_at_a_failed_run(text[:m.start()],
                                                                                              rest):
                    problems.append("%s line %d: the run and its check share one shell line joined by ';' with no "
                                    "'set -e' before the run, so a failed run is hidden by a check that passes"
                                    % (unit, n))
                if not checks:
                    problems.append("%s line %d: nothing checks %s after the run" % (unit, n, path))
                elif not any(self._refuses(self._options(t)) for t in checks):
                    problems.append("%s line %d: the check of %s lets a 'not generated' skip pass" % (unit, n, path))
        for where, seen in paths.items():
            names = [p for p, _ in seen]
            for p, at in seen:
                if names.count(p) > 1:
                    problems.append("%s: %s is written by more than one pytest run, so a check reads only the "
                                    "last" % (at, p))
        return problems

    def test_every_makefile_pytest_run_refuses_a_fixture_not_generated(self):
        units = self._makefile_runs()
        self.assertGreaterEqual(sum(1 for _, lg in units for _, t in lg if self.RUN.search(t)), 20)
        self.assertEqual(self._check(units), [])

    def test_every_workflow_pytest_run_refuses_a_fixture_not_generated(self):
        units = self._workflow_runs()
        self.assertGreaterEqual(sum(1 for _, lg in units for _, t in lg if self.RUN.search(t)), 12)
        self.assertEqual(self._check(units), [])

    def test_the_check_reads_the_reason_the_way_the_lanes_need(self):
        """The rule's own probe: --no-skips and the CUDA lane's pattern refuse the skip; a device-only pattern,
        test-cuda-gated's before R6.161.12, lets it pass."""
        self.assertTrue(self._refuses(["--no-skips"]))
        self.assertTrue(self._refuses(["--no-skips-matching", "(?i)cuda|device|gpu|not generated",
                                       "--allow-skip", "CUDA runtime is available"]))
        self.assertFalse(self._refuses(["--no-skips-matching", "(?i)cuda|device|gpu",
                                        "--allow-skip", "CUDA runtime is available"]))

    def test_a_check_never_hides_a_failed_run(self):
        """The shapes: a run and its check on separate recipe lines (make stops at the failed run), on one line under
        'set -e', or joined by '&&', hold; on one line joined by ';' with neither, the line's status is the check's,
        so a failed run would be hidden, and the contract names it."""
        ck = "$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/x.xml"
        run = "$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/x.xml tests/test_x.py"
        def problems(lines):
            return self._check([("Makefile:1", self._logical(list(enumerate(lines, 1))))])
        self.assertEqual(problems(["\t" + run, "\t" + ck]), [])
        self.assertEqual(problems(["\t@set -e; \\", "\tif true; then \\", "\t  %s; \\" % run,
                                   "\t  %s; \\" % ck, "\tfi"]), [])
        self.assertEqual(problems(["\t%s && %s" % (run, ck)]), [])
        bad = problems(["\t@if true; then \\", "\t  %s; \\" % run, "\t  %s; \\" % ck, "\tfi"])
        self.assertEqual(len(bad), 1, bad)
        self.assertIn("a failed run is hidden", bad[0])

    def test_the_cuda_gate_builds_the_fixtures_its_tests_open(self):
        """test-cuda-gated's tests open test.gguf, test-q8.gguf and test-bf16.gguf from the tree root
        (test_train.py, the spec and draft cases); the gate builds them, so a fresh tree runs them."""
        make = (ROOT / "Makefile").read_text(encoding="utf-8")
        m = re.search(r"^CUDA_GATED_FIXTURES = (.*)$", make, re.M)
        self.assertIsNotNone(m, "the Makefile names no CUDA_GATED_FIXTURES for test-cuda-gated to build")
        fixtures = m.group(1).split()
        self.assertTrue({"test.gguf", "test-q8.gguf", "test-bf16.gguf"} <= set(fixtures), fixtures)
        self.assertRegex(make, r"(?m)^test-cuda-gated: .*\$\(CUDA_GATED_FIXTURES\)")

if __name__ == "__main__":
    unittest.main()


class TestStdoutByLine(unittest.TestCase):
    """R6.152.8: every test main sets its stdout's buffering first, through tests/test_stdout.h, so a gate
    log captured with 2>&1 has each stdout line whole: block-buffered into a pipe, test-populate's stdout
    was cut mid-line by a stderr report, the same way on every run, and the release gate's scan of the log
    could not match the report."""

    def test_every_test_main_calls_the_helper_first(self):
        files = sorted(list((ROOT / "tests").glob("*.c")) + list((ROOT / "tests").glob("*.m"))
                       + [ROOT / "scripts" / "template-conformance-render.c"])
        mains, bad = 0, []
        for f in files:
            src = f.read_text(encoding="utf-8")
            for m in re.finditer(r"^int main\s*\([^{]*\{", src, re.M | re.S):
                mains += 1
                if not re.match(r"\s*test_stdout_by_line\(\);", src[m.end():]):
                    bad.append(f"{f.relative_to(ROOT)}:{src.count(chr(10), 0, m.start()) + 1}")
        self.assertGreaterEqual(mains, 150, "the test mains were not found")
        self.assertEqual(bad, [], "a test main that does not call test_stdout_by_line() first")

    def test_the_helper_is_line_buffered_and_unbuffered_on_windows(self):
        h = (ROOT / "tests" / "test_stdout.h").read_text(encoding="utf-8")
        # Windows' C runtime treats _IOLBF as full buffering, so line buffering there is no buffering
        self.assertRegex(h, r"#ifdef _WIN32\s+setvbuf\(stdout, NULL, _IONBF, 0\);\s+#else\s+"
                            r"setvbuf\(stdout, NULL, _IOLBF, 0\);")



class TestSanitizedSharding(unittest.TestCase):
    """Issue #1164: suite-sanitized shards the root pytest list across two parallel
    jobs by file so each shard finishes comfortably within SAN_PYTEST_TIMEOUT while
    running 100% of root+client tests under tests/sanitizer_reports.py."""

    @staticmethod
    def _load_plugin():
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "sanitizer_reports_under_test", ROOT / "tests" / "sanitizer_reports.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_parse_shard_valid_and_invalid(self):
        mod = self._load_plugin()
        self.assertEqual(mod.parse_shard("1/2"), (1, 2))
        self.assertEqual(mod.parse_shard("2/2"), (2, 2))
        self.assertEqual(mod.parse_shard("1/1"), (1, 1))
        for bad in ("", "0/2", "3/2", "1/0", "abc", "1/2/3", "-1/2"):
            with self.assertRaises(ValueError, msg=bad):
                mod.parse_shard(bad)

    def test_shard_paths_partitions_every_root_test_file_once(self):
        mod = self._load_plugin()
        make = (ROOT / "Makefile").read_text(encoding="utf-8")
        m = re.search(r"^ROOT_PYTEST_TESTS\s*=\s*\\\n((?:[ \t]+[^\n]+\n)+)", make, re.M)
        self.assertIsNotNone(m)
        files = [tok for line in m.group(1).splitlines()
                 for tok in line.replace("\\", "").split() if tok]
        self.assertGreater(len(files), 100)
        s1 = mod.shard_paths(files, 1, 2)
        s2 = mod.shard_paths(files, 2, 2)
        self.assertEqual(s1 & s2, set())
        self.assertEqual(s1 | s2, set(files))
        self.assertLessEqual(abs(len(s1) - len(s2)), 1)

    def test_collection_hook_keeps_files_whole_and_complete(self):
        mod = self._load_plugin()
        class FakeItem:
            def __init__(self, path, name):
                self.path = path
                self.name = name
        class FakeHook:
            def __init__(self):
                self.deselected = []
            def pytest_deselected(self, items):
                self.deselected.extend(items)
        class FakeConfig:
            def __init__(self, shard):
                self._shard = shard
                self.hook = FakeHook()
            def getoption(self, name, default=None):
                return self._shard if name == "sanitizer_shard" else default
        base = [
            FakeItem(ROOT / "tests" / "test_a.py", "a1"),
            FakeItem(ROOT / "tests" / "test_a.py", "a2"),
            FakeItem(ROOT / "tests" / "test_b.py", "b1"),
            FakeItem(ROOT / "tests" / "test_c.py", "c1"),
            FakeItem(ROOT / "tests" / "test_c.py", "c2"),
            FakeItem(ROOT / "tests" / "test_d.py", "d1"),
        ]
        items1, cfg1 = list(base), FakeConfig("1/2")
        items2, cfg2 = list(base), FakeConfig("2/2")
        mod.pytest_collection_modifyitems(None, cfg1, items1)
        mod.pytest_collection_modifyitems(None, cfg2, items2)
        names1 = [x.name for x in items1]
        names2 = [x.name for x in items2]
        self.assertEqual(names1, ["a1", "a2", "c1", "c2"])
        self.assertEqual(names2, ["b1", "d1"])
        self.assertEqual([x.name for x in cfg1.hook.deselected], ["b1", "d1"])
        self.assertEqual([x.name for x in cfg2.hook.deselected], ["a1", "a2", "c1", "c2"])

    def test_workflow_shards_suite_sanitized_in_two_with_unique_artifacts(self):
        wf = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        job = wf.split("\n  suite-sanitized:\n", 1)[1].split("\n  # ", 1)[0]
        self.assertIn("name: suite-sanitized-${{ matrix.shard }}", job)
        self.assertIn("fail-fast: false", job)
        self.assertIn("shard: [1, 2]", job)
        self.assertIn("SAN_PYTEST_SHARD=${{ matrix.shard }}/2", job)
        self.assertIn("suite-sanitized-${{ matrix.shard }} -- make", job)
        self.assertIn("name: ci-reports-${{ github.job }}-${{ matrix.shard }}-${{ runner.os }}", job)
        make = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("-p sanitizer_reports $(SAN_PYTEST_SHARD_ARG)", make)
