#!/usr/bin/env python3
"""Release artifact consistency gate.

This is intentionally narrow: it checks the files that are packaged or directly
drive release packaging. Historical reports may mention older versions; the
packaged README and workflow comments must not drift.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
# What counts as a RELEASE STRING in these files.
#
# This required the `-alpha` suffix, which v0.2.0 retired -- so from that
# release on it matched nothing anywhere in the tree and the three checks built
# on it (README, workflow, current docs) were vacuous. Found with
# .github/workflows/release.yml carrying `git tag v0.2.0` against a 0.3.0 tree,
# in the exact file the workflow scan targets, green.
#
# A bare dotted triple cannot be the pattern: this tree cites competitor
# versions (vLLM 0.27.1, Ollama 0.32.14), tool versions (Docker 29.1.3) and
# loopback addresses, and none of those are drift. So a release string is one
# of four unambiguous spellings -- the retired -alpha form, a `v`-prefixed tag
# spelling, a version this project names as its own, or the banner's
# "Version `X.Y.Z`" (MANUAL's copy of that banner said 1.6.0 through six
# releases because no alternative read it).
RELEASE_STRING_RE = re.compile(
    r"(?<![\w.\-])(v?\d+\.\d+\.\d+-alpha)(?![\w.\-])"
    r"|(?<![\w.\-])(v\d+\.\d+\.\d+)(?![\w.\-])"
    r"|\b[Rr]unner:?[ \t]+`?(v?\d+\.\d+\.\d+(?:-alpha)?)(?![\w.\-])"
    r"|\bVersion[ \t]+`?(v?\d+\.\d+\.\d+)(?![\w.\-])")


def fail(msg):
    print(f"release-check: {msg}", file=sys.stderr)
    return False


def binary_version(binary):
    proc = subprocess.run([str(Path(binary).resolve()), "--version"], text=True,
                          capture_output=True, timeout=20)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"{binary} --version failed")
    return proc.stdout.strip()


def stale_release_strings(text, version, tag):
    stale = set()
    for match in RELEASE_STRING_RE.finditer(text):
        s = (match.group(1) or match.group(2) or match.group(3)
             or match.group(4))
        if s not in {version, tag}:
            stale.add(s)
    return sorted(stale)


def read(path):
    return Path(path).read_text(encoding="utf-8")


def python_version_for_release(version):
    """Translate Runner's alpha spelling to its PEP 440 package spelling."""
    if version.endswith("-alpha"):
        return version[:-len("-alpha")] + "a0"
    return version


def pyproject_version(path):
    match = re.search(r'^version\s*=\s*"([^"]+)"\s*$', read(path), re.M)
    if not match:
        raise ValueError(f"no project version found in {path}")
    return match.group(1)


# Strings that name PRIVATE repositories. This repo is public: an evidence
# doc that cites a private path or commit leaks internal topology (found in
# the wild by the 2026-08-24 review — docs published from a measurement
# session carried suite paths for a week). The class-level fix is this scan;
# the instance-level fixes were commit d9557b3.
#
# Names alone were not enough (review 2026-09-08): a document can describe
# the private repositories without naming either, as an assessment written for
# the shadow-mode work did. The markers below also match their internals: the
# suite's package and crate paths and its Python module names, and the
# research ledgers and archive paths of the model project. Plan IDs (R12.1,
# R8.7.2, ...) are NOT markers: an ID is opaque, and the public docs cite them
# on purpose. A mechanical scan is a backstop; a reader is the decision.
_SUITE_PACKAGES = ("thane", "forge", "clu", "coder", "foundation",
                   "interpreter", "knowledge", "loadout", "platform-core",
                   "ramp", "runner-control", "toolbox", "tower", "validator",
                   "vault")
_SUITE_CRATES = ("agent-runtime", "audit", "code-workflows", "contracts",
                 "migration", "policy", "projections", "runner-control",
                 "suite-core", "tools", "vault")
_SHADE_LEDGERS = ("BLACKWELL_INVENTORY", "MODELS_PROVENANCE",
                  "ACTIVE_RUNS_PROVENANCE", "SHADOW_EXTRACTION_NARRATIVES",
                  "TRACKS_ED_WORKORDER", "RESEARCH_STATE")
# Fixed strings, not one alternation: git grep matches a fixed-string set in
# one pass, where the same set as a case-insensitive regex took five times as
# long over the tree.
PRIVATE_MARKERS = (
    ("xyntetik-suite", "xyntetik-shade")
    + tuple("packages/" + p for p in _SUITE_PACKAGES)
    + tuple("xyntetik_" + p.replace("-", "_") for p in _SUITE_PACKAGES)
    + tuple("crates/" + c for c in _SUITE_CRATES)
    + ("research/archive/suite", "research/archive/runner-branches")
    + _SHADE_LEDGERS)


def private_reference_scan():
    try:
        proc = subprocess.run(
            ["git", "grep", "-l", "-i", "-F"]
            + [a for m in PRIVATE_MARKERS for a in ("-e", m)]
            + ["--", ":!scripts/check-release.py"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        # no git on PATH (the Windows msys CI python): the same tree is
        # scanned by the Linux/macOS jobs of the same release, so skipping
        # here loses nothing — but say so rather than pass silently
        print("release-check: note: git unavailable, private-reference "
              "scan skipped on this job (covered by sibling jobs)")
        return True
    except subprocess.TimeoutExpired:
        # A hung scan is not a skippable scan: unlike a missing git, a hang
        # can hit every sibling job identically, so nothing else covers it.
        return fail("private-reference scan timed out after 60s")
    except OSError as e:
        # PermissionError and friends are NOT "git unavailable": they can
        # afflict all jobs at once (repo permissions), so the sibling-job
        # argument does not apply and the gate fails closed.
        return fail(f"private-reference scan could not run: {e}")
    if proc.returncode not in (0, 1):
        detail = proc.stderr.strip() or f"git grep exited {proc.returncode}"
        return fail(f"private-reference scan failed: {detail}")
    hits = [l for l in proc.stdout.splitlines() if l.strip()]
    if hits:
        return fail("private-repo references in public tree: "
                    + ", ".join(hits))
    return True


# A home directory inside committed evidence names the machine and the user
# that produced it, not the model (R6.2.x: 281 evidence files carried the
# lab's and the owner's paths until 2026-10-02). The harnesses now write
# relative paths; this keeps a new report from bringing them back. Scratch
# directories under /tmp are not homes and are not matched.
HOME_PATH_RE = (r"(^|[^A-Za-z0-9._-])(/home|/Users)/[A-Za-z0-9._-]+/"
                r"|[A-Za-z]:\\+Users\\+|[A-Za-z]:/Users/")


def home_path_scan():
    try:
        proc = subprocess.run(
            ["git", "grep", "-l", "-E", HOME_PATH_RE, "--", "docs", "site",
             "README.md", "MANUAL.md", "python/README.md"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        print("release-check: note: git unavailable, home-path scan skipped "
              "on this job (covered by sibling jobs)")
        return True
    except (subprocess.TimeoutExpired, OSError) as e:
        return fail(f"home-path scan could not run: {e}")
    if proc.returncode not in (0, 1):
        return fail("home-path scan failed: "
                    + (proc.stderr.strip() or f"git grep exited {proc.returncode}"))
    hits = [l for l in proc.stdout.splitlines() if l.strip()]
    if hits:
        return fail("home-directory paths in public evidence: "
                    + ", ".join(hits[:10])
                    + (f" and {len(hits) - 10} more" if len(hits) > 10 else ""))
    return True


# R6.7.8: the measure that flatters the engine is published last. A table
# that reports a mean KL must report the margin-qualified top-1 beside it
# (the 2026-09-07 golden pass found that mean KL alone ranked engines by
# noise at near-ties). Matched on the header row of every markdown and HTML
# table in the public text; a column named "margin", "qualified", "mq" or
# "v2 top-1" satisfies it, including one that says "not measured".
_KL_HEADER = re.compile(r"\bKLD?\b|mean[ -]KL", re.I)
_MQ_HEADER = re.compile(r"margin|qualified|\bmq\b|v2 top-1", re.I)


def kl_tables_without_margin(text, html=False):
    """Header rows of tables in `text` that carry a KL column and no
    margin-qualified column."""
    bad = []
    if html:
        for m in re.finditer(r"<tr>(.*?)</tr>", text, re.S):
            row = m.group(1)
            if "<th" not in row:
                continue
            heads = " | ".join(re.sub(r"<[^>]+>", "", h)
                               for h in re.findall(r"<th[^>]*>.*?</th>", row, re.S))
            if _KL_HEADER.search(heads) and not _MQ_HEADER.search(heads):
                bad.append(heads.strip())
        return bad
    lines = text.split("\n")
    for i, line in enumerate(lines[:-1]):
        if (line.lstrip().startswith("|") and
                re.match(r"\s*\|[-:| ]+\|\s*$", lines[i + 1]) and
                _KL_HEADER.search(line) and not _MQ_HEADER.search(line)):
            bad.append(line.strip())
    return bad


def kl_table_scan():
    paths = [ROOT / "README.md", ROOT / "MANUAL.md"] + sorted((ROOT / "docs").rglob("*.md")) \
        + sorted((ROOT / "site" / "pages").glob("*.html"))
    hits = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for head in kl_tables_without_margin(text, html=path.suffix == ".html"):
            hits.append(f"{path.relative_to(ROOT)}: {head[:80]}")
    if hits:
        return fail("tables report mean KL without a margin-qualified column: "
                    + "; ".join(hits))
    return True


# The three tree scans read this checkout, not the release under test, so
# their verdict is kept for as long as the tree they read stands: main()
# calls check() once, and the test module calls it twenty-eight times. On the
# hosted Windows runner each round of the two git greps took about sixteen
# seconds under four pytest workers (that one test file was 628 of the root
# pytest's 1378 case-seconds and all of its 647 s wall), against a second on
# the Mac. The scan functions stay uncached: the failure-mode tests call them
# directly.
_tree_scan = None  # (tree_state(), verdict) of the last scan round


def tree_state(root=ROOT):
    """What the tree scans read, as a comparable key: the checkout, its HEAD,
    and every path git sees as changed or untracked (ignored paths are not
    scanned either), each with its size and mtime so a second edit of the
    same file is a new state. None when git cannot answer: nothing is cached
    then, every check() scans."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                              capture_output=True, text=True, timeout=60)
        status = subprocess.run(["git", "status", "--porcelain", "-z", "-uall",
                                 "--no-renames"], cwd=root,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if head.returncode != 0 or status.returncode != 0:
        return None
    entries = []
    for entry in status.stdout.split("\0"):
        if not entry:
            continue
        try:
            st = (Path(root) / entry[3:]).stat()
            entries.append((entry, st.st_size, st.st_mtime_ns))
        except OSError:
            entries.append((entry, None, None))
    return (str(root), head.stdout.strip(), tuple(entries))


def tree_scans():
    global _tree_scan
    state = tree_state()
    if state is not None and _tree_scan is not None and _tree_scan[0] == state:
        return _tree_scan[1]
    verdict = all([kl_table_scan(), private_reference_scan(), home_path_scan()])
    _tree_scan = None if state is None else (state, verdict)
    return verdict


def check(args):
    ok = True
    ok &= tree_scans()
    version = args.tag[1:] if args.tag.startswith("v") else args.tag
    expected_binary = f"runner {version}"

    got = binary_version(args.binary)
    if got != expected_binary:
        ok &= fail(f"binary version {got!r} does not match tag {args.tag!r}")

    readme = read(args.readme)
    # Since 2026-10-06 the README is the short front page and MANUAL.md, in
    # the same directory, is the reference it used to contain. The banner
    # stays a README claim; the version example, the stale-string scan and
    # the Hugging Face parity read both, so moving a line between the two
    # files neither hides it from this gate nor fails it.
    manual_path = getattr(args, "manual", None) or Path(args.readme).parent / "MANUAL.md"
    manual = read(manual_path) if Path(manual_path).is_file() else ""
    # v0.2.0 retired the -alpha suffix: the README banner said "Pre-1.0"
    # with the exact version; older tags keep the alpha phrasing. From 1.0.0
    # the banner names the release and the versioning policy it is held to.
    if (f"Version `{version}`" not in readme and
            f"Pre-1.0 (`{version}`)" not in readme and
            f"Public alpha (`{version}`)" not in readme):
        ok &= fail(f"README does not identify the {version} banner")
    if f"./runner --version   # -> runner {version}" not in readme + manual:
        ok &= fail("README version-output example is not in sync")
    # R4.48.61: the eighth pin, the README's "Published release" line, names this release. The stale scan's forms
    # never matched that line, so an old version there passed
    if f"> **Published release: {version}.**" not in readme:
        ok &= fail(f"README's Published release line does not name {version}")
    for stale in stale_release_strings(readme, version, args.tag):
        ok &= fail(f"README contains stale release string {stale!r}")
    for stale in stale_release_strings(manual, version, args.tag):
        ok &= fail(f"MANUAL.md contains stale release string {stale!r}")

    changelog = read(args.changelog)
    if not re.search(rf"^## v?{re.escape(version)}\b", changelog, re.M):
        ok &= fail(f"CHANGELOG has no section for {version}")
    # R6.21: entries wait in changes/ until the release folds them in; one left
    # behind would be missing from this release's notes
    pending = sorted(p.name for p in (Path(args.changelog).parent / "changes").glob("*.md")
                     if p.name != "README.md")
    if pending:
        ok &= fail(f"changes/ still holds {len(pending)} unfolded changelog "
                   f"entr{'y' if len(pending) == 1 else 'ies'} ({', '.join(pending)}): "
                   "run python3 scripts/changelog-entries.py fold --write")
    ok &= site_parity(readme + "\n" + manual, getattr(args, "site_pages", None))

    build_info = read(args.build_info)
    build_lines = build_info.splitlines()
    if build_lines[:1] != [expected_binary]:
        ok &= fail("BUILD-INFO first line does not match binary version")
    if f"tag:        {args.tag}" not in build_lines:
        ok &= fail("BUILD-INFO tag line is inconsistent")
    if f"commit:     {args.commit}" not in build_lines:
        ok &= fail("BUILD-INFO commit line is inconsistent")

    expected_python = python_version_for_release(version)
    try:
        got_python = pyproject_version(args.python_pyproject)
    except (OSError, ValueError) as exc:
        ok &= fail(f"cannot read Python package version: {exc}")
    else:
        if got_python != expected_python:
            ok &= fail(
                f"Python package version {got_python!r} does not match "
                f"release {version!r} ({expected_python!r})"
            )

    # Naming a workflow that is not there means it moved or was renamed, which
    # is the one answer this gate must never give quietly -- the same call the
    # compat-report block below makes, in the same words: skipping on a missing
    # file turns the check into no check.
    release_workflow = args.release_workflow
    if not release_workflow.exists():
        ok &= fail(f"release workflow {release_workflow} does not exist")
    else:
        workflow = release_workflow.read_text(encoding="utf-8")
        for stale in stale_release_strings(workflow, version, args.tag):
            ok &= fail(f"release workflow contains stale release string {stale!r}")

    for path in args.current_docs:
        for stale in stale_release_strings(read(path), version, args.tag):
            ok &= fail(f"current document {path} contains stale release string {stale!r}")

    # A compatibility ledger nobody publishes is a private spreadsheet. The
    # reports have existed since 2026-08-13; this makes producing one part of
    # cutting a release instead of part of remembering to. The gate only
    # asks that a dated report for THIS version exists — what it contains is
    # the manifest's business, and a report whose checks did not run says so
    # itself (RNR-007).
    # Not passing a directory at all means "do not ask for a report" and
    # releases fine. Naming one that is not there means the ledger moved or
    # was deleted, which is the one answer this gate must never give quietly:
    # skipping on a missing directory turns the check into no check.
    if args.compat_reports:
        stem = f"{version}-"
        reports = (sorted(args.compat_reports.iterdir())
                   if args.compat_reports.is_dir() else [])
        mine = [p for p in reports
                if p.name.startswith(stem) and p.suffix == ".json"]
        if not mine:
            ok &= fail(
                f"no compat report for {version} in {args.compat_reports} "
                f"(expected {stem}<date>.json — run scripts/compat_matrix.py "
                f"on a box that has the pinned models and commit the report)"
            )
        # v0.4.5 shipped with a report that existed and measured nothing:
        # 25 models, every check `not_executed`, because the release box had
        # 2 of the 25 files. Existence is not evidence. A release needs at
        # least one report for its version in which at least one check
        # actually ran; `not_executed` rows stay honest, they just cannot be
        # the whole ledger.
        elif executed_checks(mine) == 0:
            ok &= fail(
                f"compat report(s) for {version} executed no check at all "
                f"({', '.join(p.name for p in mine)}): every row is "
                f"not_executed or the file is not a matrix report — run "
                f"scripts/compat_matrix.py --execute-checks on a box that "
                f"has the pinned models"
            )

    # The device classes CI cannot reach. Three platforms build in CI and the
    # suite runs on hosted machines with no GPU; nothing there can say when a
    # claimed device last ran the gates, and nothing was watching when the
    # Windows suite went nineteen days and eight failures. This refuses a tag
    # while an owned class the README claims is stale, failing, or has never
    # been recorded, the same refusal shape as the README/site parity check,
    # for the same reason: a claim nobody re-verifies decays into a wrong one.
    # A borrowed class is reported too; only a recorded failure on it refuses.
    if args.device_evidence:
        if not args.device_evidence.exists():
            ok &= fail(f"device evidence ledger {args.device_evidence} does not "
                       f"exist (it is the record of what CI cannot check)")
        else:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "device-evidence.py"),
                 "--check", "--json", str(args.device_evidence)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode != 0:
                ok &= fail("device evidence is not current:\n" +
                           proc.stdout.rstrip())
            # R6.44: the full CUDA gate for THIS version, as the compat
            # report is asked for it. release-cuda-gate.py's smoke and probe
            # cannot see a device target gone red: R3.56's check was red from
            # 2026-11-04 to 2026-11-10 and no release gate in between ran it.
            ok &= full_cuda_gate_recorded(args.device_evidence, version,
                                          getattr(args, "evidence_root", None) or ROOT)

    # R6.147.3: the Tier 1 model files (docs/model-tiers.json). A row with no
    # recorded pass on the backend its smoke names (on owned hardware), or a
    # recorded failure on any backend, refuses the tag; a record's age never
    # refuses (policy decision 2026-10-28), and a missing record on borrowed
    # hardware never refuses (policy.gate).
    tiers = getattr(args, "model_tiers", None)
    if tiers:
        if not tiers.exists():
            ok &= fail(f"model tier roster {tiers} does not exist (it is the "
                       f"record of every file's last validation run)")
        else:
            cmd = [sys.executable, str(ROOT / "scripts" / "model-tiers.py"),
                   "--gate", "--json", str(tiers)]
            if args.device_evidence:
                cmd += ["--device-evidence", str(args.device_evidence)]
            if getattr(args, "tiers_today", None):
                cmd += ["--today", args.tiers_today]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
            if proc.returncode != 0:
                ok &= fail("Tier 1 model files are not recorded as passing:\n" +
                           proc.stdout.rstrip())

    return ok


def full_cuda_gate_recorded(ledger, version, root):
    """A CUDA class whose last_verified row names this version, was written
    by scripts/cuda-gate.sh and passed, with the gate's summary committed at
    its evidence path and agreeing with it (cuda-gate.v2, pass, same commit)."""
    try:
        classes = json.loads(Path(ledger).read_text(encoding="utf-8"))["classes"]
    except (OSError, ValueError, KeyError) as e:
        return fail(f"device evidence ledger {ledger} is unreadable: {e}")
    cuda = []
    for c in classes:
        lv = c.get("last_verified") or {}
        caps = lv.get("caps") or {}
        if caps.get("gpu_backend") != "cuda":
            continue
        cuda.append(c.get("id"))
        if (caps.get("version") != version or lv.get("result") != "pass"
                or "scripts/cuda-gate.sh" not in (lv.get("ran") or "")):
            continue
        ev = lv.get("evidence")
        if not ev:
            return fail(f"{c.get('id')}: the full CUDA gate for {version} is recorded "
                        f"without its summary (last_verified.evidence)")
        try:
            summary = json.loads((Path(root) / ev).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return fail(f"{c.get('id')}: the full CUDA gate summary {ev} is missing "
                        f"or unreadable")
        if (summary.get("schema") != "xyntetik.runner.cuda-gate.v2"
                or summary.get("result") != "pass"
                or summary.get("commit") != lv.get("commit")):
            return fail(f"{c.get('id')}: the summary {ev} does not record the row's pass "
                        f"(schema {summary.get('schema')}, result {summary.get('result')}, "
                        f"commit {summary.get('commit')} against {lv.get('commit')})")
        return True
    return fail(
        f"no full CUDA gate recorded for {version} (CUDA classes in the ledger: "
        f"{', '.join(map(str, cuda)) or 'none'}): run scripts/cuda-gate.sh on the pin with "
        f"tools/release-make first on PATH, then commit its summary and the class's "
        f"last_verified row (docs/release-checklist.md, step 4)")


HF_REPO = re.compile(r"https://huggingface\.co/(?:datasets/)?Joakimpalm-Zen/([A-Za-z0-9._-]+)")


def hf_repos(text):
    """Repository names linked from `text`: Model repositories in the absolute
    or the site's `{{hf}}/<name>` spelling, and Dataset repositories (the
    evidence reports since 2026-09-15) in the `datasets/` or `{{hfd}}/<name>`
    spelling. Both kinds count, so a report that moved to Datasets stays
    under the README/site parity rule."""
    names = set(HF_REPO.findall(text))
    names |= set(re.findall(r"\{\{hfd?\}\}/([A-Za-z0-9._-]+)", text))
    return names


def site_parity(readme, site_pages):
    """README and xyntetik.com must link the same Hugging Face repositories.

    The site is built from this repository but its artifact ledger is
    hand-written, so a card published (or retired) with a README entry and no
    site entry, or the reverse, is the drift this catches. Returns False on a
    mismatch, naming the repositories on one side only.
    """
    if site_pages is None or not Path(site_pages).is_dir():
        return True
    in_site = set()
    for page in sorted(Path(site_pages).glob("*.html")):
        in_site |= hf_repos(read(page))
    in_readme = hf_repos(readme)
    ok = True
    for name in sorted(in_readme - in_site):
        ok &= fail(f"Hugging Face repository {name} is linked from README but not from the site")
    for name in sorted(in_site - in_readme):
        ok &= fail(f"Hugging Face repository {name} is linked from the site but not from README")
    return ok


def executed_checks(reports):
    """How many checks across these compat reports actually ran."""
    n = 0
    for path in reports:
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for model in (doc.get("models") or []) if isinstance(doc, dict) else []:
            for check in (model.get("checks") or {}).values():
                if isinstance(check, dict) and \
                        check.get("status") not in (None, "not_executed"):
                    n += 1
    return n


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--manual", type=Path, default=None,
                        help="the reference manual; default MANUAL.md beside "
                             "--readme, and absent is allowed")
    parser.add_argument("--changelog", type=Path, default=ROOT / "CHANGELOG.md")
    parser.add_argument("--build-info", type=Path, required=True)
    parser.add_argument("--release-workflow", type=Path,
                        default=ROOT / ".github/workflows/release.yml")
    parser.add_argument("--python-pyproject", type=Path,
                        default=ROOT / "python/pyproject.toml")
    parser.add_argument("--compat-reports", type=Path,
                        default=ROOT / "docs" / "compat-reports",
                        help="directory of dated per-release compatibility "
                             "reports; the release must ship one for its own "
                             "version")
    parser.add_argument("--device-evidence", type=Path,
                        default=ROOT / "docs" / "device-evidence.json",
                        help="the ledger of when each claimed device class "
                             "last ran the gates; a release is refused while "
                             "one is stale, because CI cannot see them")
    parser.add_argument("--model-tiers", type=Path,
                        default=ROOT / "docs" / "model-tiers.json",
                        help="the support roster; a release is refused while a "
                             "Tier 1 row lacks a pass on owned hardware or "
                             "carries a failure on any backend (R6.147.3)")
    parser.add_argument("--tiers-today", default=None,
                        help="the UTC date (YYYY-MM-DD) the tier gate measures "
                             "ages from (tests); default the UTC clock")
    parser.add_argument("--commit", required=True,
                        help="commit SHA expected in BUILD-INFO.txt")
    parser.add_argument("--site-pages", type=Path, default=ROOT / "site" / "pages",
                        help="xyntetik.com page sources; README and the site "
                             "must link the same Hugging Face repositories")
    # No default here: argparse APPENDS to one, so a caller passing
    # --current-doc to NARROW the scan silently widened it instead -- and if
    # any of the three built-ins were ever deleted from the tree, the widened
    # scan raised FileNotFoundError from read() rather than reporting it.
    parser.add_argument(
        "--current-doc", dest="current_docs", type=Path, action="append",
        help="current (non-historical) document that may not contain stale "
             "versions; repeatable, and REPLACES the built-in set",
    )
    args = parser.parse_args(argv)
    if args.current_docs is None:
        args.current_docs = [ROOT / "SECURITY.md", ROOT / "CONTRIBUTING.md",
                             ROOT / "docs/moe-support.md"]
    return 0 if check(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
