#!/usr/bin/env python3
"""The model support roster: which files Runner validates, and when each one
last passed a validation run on each backend.

A tier is a maintenance and validation commitment, not a compatibility list:
the support matrix, `--info caps` and `--info doctor` say what loads, and the evidence
documents say what was measured. This file says which of those
configurations the project validates, and it carries the Runner version and
date of each file's last validation run per backend so docs/model-support.md
can show the paper trail without anybody typing it. A record is not re-run on
a schedule or by age (policy decision 2026-10-28): validation runs happen in
the bigger validation runs the owner starts and on immediate need, and a new
admission records the pass that admitted it.

Rows are one per model FILE (a sharded set is one file with several parts).
Every Tier 1 and Tier 2 row names its `family`, the display name
docs/model-support.md lists its model under beside its sibling models.
A Tier 1 row's backend cell is one of exactly three things:

  * a recorded gate: written by `--record` from a smoke run's result file,
    naming the Runner version, the day, the device class, the commit, the
    machine's own `--info caps` fingerprint and the digest of the output it
    compared;
  * a declared limit: the backend has no path for this file, with the
    support-matrix link that says so;
  * null: nobody ran the gate. Never a pass, and never inferred from a
    neighbouring file or backend.

The same run records the file's `--info adapter` answer (policy decision 6):
whether the LoRA backward admits the file and whether an adapter can be
served on it, each with the refusal sentence when not. A row's
`transitions` is its tier history, newest last; the transition log in
docs/model-support.md is rendered from it.

    scripts/model-tiers.py --check
    scripts/model-tiers.py --record ROW --result smoke-result.json
    scripts/model-tiers.py --write-docs     # re-render docs/model-support.md and src/model_roster.h
    scripts/model-tiers.py --docs-check     # fail when either differs from the render
    scripts/model-tiers.py --check-hub      # every file's resolve URL, against the Hub
    scripts/model-tiers.py --record-resident ROW --head FILE   # the hot set, from runner --fit

src/model_roster.h is the snapshot of this roster that runner recommend
(--info recommend) reads when no --roster is given: the fields it reads, for
every row that names files. A file whose token table is read by row (a Gemma
E-series file) keeps only its hot set resident; `resident_bytes` records that
hot set from `runner --fit` on the file or its first 16 MiB. Every other file
counts its whole size.

A file's `name` is its bare file name, which a local models folder holds it
under. A file in a folder of its repository also carries `path`, the name with
that folder; a resolve URL is built from `path` when there is one. `--check`
holds the shape of a path offline, and `--check-hub`, which needs the network
and so is not part of `--check`, proves each URL: a HEAD at the pinned revision
must end in 200 with the sha256 and size the record names.

docs/model-support.md is the only render: it opens with the validation runs
at a glance (one block per family, Tier 1 then Tier 2, then the Upcoming
models) and continues with every row's envelope. The README, a published file's Hugging Face card and
the site link there (a row's id is the anchor) instead of carrying a copy of
its marks, so none can drift and nothing watches them (2026-10-27).

"""

import argparse
import datetime
import html
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "tests", "compatibility", "tier-smoke.json")
PIN_BUILD_MANDATORY_FROM = "2026-12-10"
PIN_FULL_BUILD_FROM = "2026-12-11"
PIN_PROVENANCE = ("release binary", "release-recipe build", "local build", "unknown")
NEW_PIN_PROVENANCE = ("release binary", "release-recipe build", "local build")

ROSTER = os.path.join(ROOT, "docs", "model-tiers.json")
DEVICE_EVIDENCE = os.path.join(ROOT, "docs", "device-evidence.json")
# runner recommend's snapshot of this roster (R10.25), embedded in the binary
ROSTER_HEADER = os.path.join(ROOT, "src", "model_roster.h")
ROSTER_BEGIN = ("/* model-roster:begin (rendered from docs/model-tiers.json by "
                "scripts/model-tiers.py --write-docs; do not edit) */")
ROSTER_END = "/* model-roster:end */"
SCHEMA = "xyntetik.runner.model-tiers.v1"
RESULT_SCHEMA = "xyntetik.runner.tier-smoke-result.v1"

TIERS = ("tier1", "tier2", "tier3", "upcoming")
BACKENDS = ("cpu", "cuda", "metal")
# Section 4 of the workorder: a feature not listed is not claimed. A feature
# may name its protocol after a colon (tools:qwen38).
FEATURES = ("text", "tools", "structured_output", "reasoning", "vision",
            "adapters", "mtp", "draft", "embeddings", "decisions")
# How the row's numbers relate to the publisher's float32 implementation.
#   measured    a float32 comparison exists on this checkpoint or on the
#               family's smallest member (the anchor text says which);
#   owed        feasible and not run yet;
#   infeasible  no float32 reference fits the hardware this project has;
#   self        this project is the publisher and its BF16 file is the
#               reference.
FP32_REFERENCE = ("measured", "owed", "infeasible", "self")
# What the file is, and how a companion is loaded beside the row it runs
# with: an MTP head as `-m TRUNK --draft mtp:HEAD`, an adapter as
# `-m BASE --lora ADAPTER`. A model file runs on its own.
FILE_KINDS = {"model": None, "mtp-head": "mtp-file", "adapter": "lora"}
ANOTHER_ENGINE = "anchor: agreement with another engine, not fidelity"
# where every declared limit points: the manual's support matrix, the one
# place a reader checks what a backend lacks; other evidence for a limit
# belongs in the row's envelope
MATRIX_LINK = "MANUAL.md#support-matrix"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

SUPPORT_DOC = "docs/model-support.md"
DOC = os.path.join(ROOT, "docs", "model-support.md")
DOC_BEGIN = ("<!-- model-tiers:rows:begin (rendered from docs/model-tiers.json by "
             "scripts/model-tiers.py --write-docs; do not edit) -->")
DOC_END = "<!-- model-tiers:rows:end -->"
TIER_NAMES = {"tier1": "Tier 1, actively validated", "tier2": "Tier 2, maintained on report",
              "tier3": "Tier 3, unmaintained", "upcoming": "Upcoming, planned admission"}
FP32_WORDS = {
    "measured": "a publisher float32 comparison exists",
    "owed": "a publisher float32 comparison is feasible and owed",
    "infeasible": "no publisher float32 reference is feasible",
    "self": "this project is the publisher and its BF16 file is the reference",
}


def load(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: schema is {doc.get('schema')!r}, expected {SCHEMA!r}")
    return doc


def save(doc, path):
    # LF on every host: a text-mode write on Windows would make it CRLF
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")


def device_classes(devices):
    """Device class id -> its `expect` block, from the device ledger."""
    return {c["id"]: c.get("expect") or {} for c in devices.get("classes", [])}


def borrowed_classes(devices=None):
    """The ids of the device classes the project does not own (ownership
    "borrowed" in the device ledger: lent with no terms, usable while there,
    never depended on). Their records are dated evidence like any other;
    their age never refuses a tag, a recorded failure on them does. With no
    ledger given, the committed one."""
    if devices is None:
        with open(DEVICE_EVIDENCE, encoding="utf-8") as f:
            devices = json.load(f)
    return frozenset(c["id"] for c in devices.get("classes", [])
                     if c.get("ownership") == "borrowed")


def cell_borrowed(cell, borrowed):
    """Whether a backend cell is a gate recorded on borrowed hardware."""
    return bool(cell) and cell.get("kind") == "gate" and cell.get("device_class") in borrowed


def _date(s):
    try:
        datetime.date.fromisoformat(s)
        return True
    except (TypeError, ValueError):
        return False


def _text(v):
    return isinstance(v, str) and v.strip() != ""


def first_word(text):
    """The leading run of letters: "Experimental: the..." starts with the
    word Experimental, which a whitespace split would read as
    "Experimental:"."""
    m = re.match(r"[A-Za-z]+", text or "")
    return m.group(0) if m else ""


def _repo_path_exists(p):
    if p.startswith(("http://", "https://")):
        return True
    return os.path.exists(os.path.join(ROOT, p.split("#", 1)[0]))


def _build_errors(where, build, require_block=False, require_full=False):
    """Validate a build provenance block on a gate cell or manifest pin (R6.147.3)."""
    if build is None:
        if require_block or require_full:
            return [f"{where}: build block is mandatory (binary_sha256, compiler, flags, release_asset)"]
        return []
    if (not isinstance(build, dict)
            or not SHA256_RE.match(str(build.get("binary_sha256", "")))
            or not _text(build.get("compiler"))):
        return [f"{where}: build is the binary's sha256 and compiler, not {build!r}"]
    errs = []
    for k in ("flags", "math", "os", "arch", "flavor", "release_tag"):
        if k in build and not _text(build.get(k)):
            errs.append(f"{where}: build.{k} must be a non-empty string")
    if "release_asset" in build and not isinstance(build.get("release_asset"), bool):
        errs.append(f"{where}: build.release_asset must be true or false")
    if "provenance" in build and build.get("provenance") not in NEW_PIN_PROVENANCE:
        errs.append(f"{where}: build.provenance must be one of {list(NEW_PIN_PROVENANCE)}")
    if "release_asset" in build and "provenance" in build:
        if isinstance(build["release_asset"], bool) and build["provenance"] in NEW_PIN_PROVENANCE:
            if build["release_asset"] != (build["provenance"] == "release binary"):
                errs.append(f"{where}: build.release_asset ({build['release_asset']}) "
                            f"disagrees with build.provenance ({build['provenance']!r})")
    if require_full:
        if not _text(build.get("flags")):
            errs.append(f"{where}: build.flags is mandatory for new pins")
        if not isinstance(build.get("release_asset"), bool):
            errs.append(f"{where}: build.release_asset (true/false) is mandatory for new pins")
        if build.get("provenance") not in NEW_PIN_PROVENANCE:
            errs.append(f"{where}: build.provenance is mandatory for new pins")
    bi = build.get("build_info")
    if bi is not None and (not isinstance(bi, dict)
                           or any(not _text(k) or not _text(v) for k, v in bi.items())):
        errs.append(f"{where}: build.build_info must be a map of non-empty strings")
    return errs


def _cell_errors(where, cell, classes):
    if cell is None:
        return []
    if not isinstance(cell, dict) or cell.get("kind") not in ("gate", "limit"):
        return [f"{where}: a cell is null, a gate or a limit, not {cell!r}"]
    if cell["kind"] == "limit":
        bad = [k for k in ("reason", "matrix") if not _text(cell.get(k))]
        if bad:
            return [f"{where}: a declared limit needs {', '.join(bad)}"]
        if cell["matrix"] != MATRIX_LINK:
            return [f"{where}: a declared limit's matrix is {MATRIX_LINK!r}, not "
                    f"{cell['matrix']!r}; other evidence goes in the envelope"]
        return []
    errs = []
    if not VERSION_RE.match(str(cell.get("runner_version", ""))):
        errs.append(f"{where}: runner_version {cell.get('runner_version')!r}")
    if not _date(cell.get("date")):
        errs.append(f"{where}: date {cell.get('date')!r}")
    if cell.get("device_class") not in classes:
        errs.append(f"{where}: device_class {cell.get('device_class')!r} is not "
                    f"a class in docs/device-evidence.json")
    if cell.get("result") not in ("pass", "fail"):
        errs.append(f"{where}: result {cell.get('result')!r}")
    if cell.get("commit") is not None and not COMMIT_RE.match(str(cell["commit"])):
        errs.append(f"{where}: commit {cell.get('commit')!r}")
    if not SHA256_RE.match(str(cell.get("output_sha256", ""))):
        errs.append(f"{where}: output_sha256")
    if not isinstance(cell.get("caps"), dict):
        errs.append(f"{where}: caps fingerprint missing")
    if not _text(cell.get("ran")):
        errs.append(f"{where}: ran")
    if not _text(cell.get("evidence")) or not _repo_path_exists(cell["evidence"]):
        errs.append(f"{where}: evidence {cell.get('evidence')!r} does not exist")
    errs += _build_errors(where, cell.get("build"), require_full=False)
    return errs


def validate_manifest(manifest, build_from=PIN_BUILD_MANDATORY_FROM,
                      full_from=PIN_FULL_BUILD_FROM):
    """Validate pin build provenance across tests/compatibility/tier-smoke.json (R6.147.3).

    Every new pin (date >= build_from) must carry a build block (binary_sha256,
    compiler). Every pin from full_from onward must also carry flags,
    release_asset (true for a published release asset, false for a build of a
    commit), and provenance. Any pin carrying a provenance field is validated
    for consistency with its build block."""
    errs = []
    for rid, body in sorted((manifest.get("rows") or {}).items()):
        for cell_key, pin in sorted((body.get("pins") or {}).items()):
            where = f"pin {rid} {cell_key}"
            pinned = pin.get("pinned") or {}
            day = pinned.get("date")
            if not _date(day):
                errs.append(f"{where}: pinned.date {day!r}")
                continue
            need_block = day >= build_from
            need_full = day >= full_from
            build = pinned.get("build")
            errs += _build_errors(where, build, require_block=need_block,
                                  require_full=need_full)
            prov = pinned.get("provenance")
            if cell_key.startswith("linux-") or need_full or prov is not None:
                if prov not in PIN_PROVENANCE:
                    errs.append(f"{where}: pinned.provenance must be one of {list(PIN_PROVENANCE)}, got {prov!r}")
                elif prov == "unknown":
                    if need_block:
                        errs.append(f"{where}: new pin from {build_from} cannot have provenance 'unknown'")
                    if build is not None:
                        errs.append(f"{where}: provenance 'unknown' conflicts with a recorded build block")
                else:
                    if not isinstance(build, dict) or not SHA256_RE.match(str(build.get("binary_sha256", ""))):
                        errs.append(f"{where}: provenance {prov!r} requires build.binary_sha256")
                    elif "provenance" in build and build["provenance"] != prov:
                        errs.append(f"{where}: pinned.provenance ({prov!r}) disagrees with build.provenance ({build['provenance']!r})")
    return errs


METAL_TRAINING = {"pass": "Metal passed", "mixed": "Metal + CPU passed", "refused": "Metal refused"}


def _metal_training_errors(where, run):
    if run is None:
        return []
    if (not isinstance(run, dict) or not isinstance(run.get("status"), str)
            or run["status"] not in METAL_TRAINING
            or not VERSION_RE.match(str(run.get("runner_version", "")))
            or not _date(run.get("date"))):
        return [f"{where}: metal_training needs a result, runner_version and date"]
    return []


def _lora_errors(where, lora):
    if lora is None:
        return []
    if not isinstance(lora, dict):
        return [f"{where}: lora is null or a recorded --info adapter answer"]
    errs = []
    for half in ("training", "adapter_serving"):
        h = lora.get(half)
        if not isinstance(h, dict) or not isinstance(h.get("supported"), bool):
            errs.append(f"{where}: lora.{half}.supported must be true or false")
            continue
        if h["supported"] and h.get("reason") is not None:
            errs.append(f"{where}: lora.{half} is supported and carries a reason")
        if not h["supported"] and not _text(h.get("reason")):
            errs.append(f"{where}: lora.{half} is refused without its reason")
    if not VERSION_RE.match(str(lora.get("runner_version", ""))):
        errs.append(f"{where}: lora.runner_version {lora.get('runner_version')!r}")
    if not _date(lora.get("date")):
        errs.append(f"{where}: lora.date {lora.get('date')!r}")
    return errs


def _file_errors(where, files):
    if not isinstance(files, list) or not files:
        return [f"{where}: a file row names its files"]
    errs = []
    for i, f in enumerate(files):
        if not _text(f.get("name")):
            errs.append(f"{where}: files[{i}].name")
        if not SHA256_RE.match(str(f.get("sha256", ""))):
            errs.append(f"{where}: files[{i}].sha256 must be 64 lowercase hex")
        if not isinstance(f.get("bytes"), int) or f["bytes"] <= 0:
            errs.append(f"{where}: files[{i}].bytes")
        if "path" in f and not _path_ok(f):
            errs.append(f"{where}: files[{i}].path must be the name in a folder of the file's repo")
        # the fit report's hot set, for a file whose token table is read by row
        # (--record-resident); what runner recommend counts as resident
        if "resident_bytes" in f and not (
                isinstance(f["resident_bytes"], int) and isinstance(f.get("bytes"), int)
                and 0 < f["resident_bytes"] <= f["bytes"]):
            errs.append(f"{where}: files[{i}].resident_bytes must be a byte count no larger "
                        f"than the file")
    return errs


def _path_ok(f):
    parts = str(f["path"]).split("/")
    return (bool(f.get("repo")) and len(parts) > 1 and parts[-1] == f.get("name")
            and not any(p in ("", ".", "..") or "\\" in p for p in parts))


def resolve_url(f):
    """The file at its pinned revision, built from the record alone."""
    path = urllib.parse.quote(f.get("path", f["name"]))
    return f"https://huggingface.co/{f['repo']}/resolve/{f.get('revision') or 'main'}/{path}"


def hub_head(url):
    """(status, sha256, bytes) of a HEAD on `url`, following the redirect to
    the storage host. The Hub names the LFS object only on that redirect."""
    linked = {}

    class Keep(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            linked.setdefault("sha256", (headers.get("X-Linked-Etag") or "").strip('"') or None)
            size = headers.get("X-Linked-Size")
            linked.setdefault("bytes", int(size) if size else None)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "xyntetik-roster-check"})
    try:
        with urllib.request.build_opener(Keep).open(req, timeout=60) as r:
            status = r.status
    except urllib.error.HTTPError as e:
        status = e.code
    return status, linked.get("sha256"), linked.get("bytes")


def check_hub(doc, head=hub_head):
    """What differs between each file's record and what the Hub serves."""
    bad = []
    for row in doc["rows"]:
        for f in row.get("files") or []:
            where = f"{row['id']}: {f['name']}"
            if not f.get("repo"):
                bad.append(f"{where}: no repo to resolve it in")
                continue
            url = resolve_url(f)
            try:
                status, sha, size = head(url)
            except OSError as e:
                bad.append(f"{where}: {url}: {e}")
                continue
            if status != 200:
                bad.append(f"{where}: {url} answered {status}")
                continue
            if sha != f["sha256"]:
                bad.append(f"{where}: the Hub serves sha256 {sha}, the row names {f['sha256']}")
            if size != f["bytes"]:
                bad.append(f"{where}: the Hub serves {size} bytes, the row names {f['bytes']}")
    return bad


def validate(doc, devices):
    """Every structural error in the roster, as a list of sentences."""
    classes = device_classes(devices)
    errs = []
    policy = doc.get("policy") or {}
    if str(policy.get("admission") or "").startswith("Policy decision") and not admission_decision(doc):
        errs.append("policy.admission leads with a decision the page cannot show: one sentence, "
                    "'Policy decision YYYY-MM-DD: ...', ending in a full stop")
    if list(policy.get("backends") or []) != list(BACKENDS):
        errs.append(f"policy.backends must be {list(BACKENDS)}")
    for e in doc.get("exempt") or []:
        if not (_text(e.get("repo")) and _text(e.get("reason"))):
            errs.append(f"exempt entry {e!r} needs repo and reason")
    seen = set()
    by_id = {r.get("id"): r for r in doc.get("rows") or []}
    for row in doc.get("rows") or []:
        rid = row.get("id")
        where = f"row {rid!r}"
        if not isinstance(rid, str) or not ID_RE.match(rid):
            errs.append(f"{where}: id must match {ID_RE.pattern}")
        if rid in seen:
            errs.append(f"{where}: duplicate id")
        seen.add(rid)
        tier = row.get("tier")
        if tier not in TIERS:
            errs.append(f"{where}: tier {tier!r} is not one of {TIERS}")
            continue
        for k in ("model", "claim", "architecture"):
            if not _text(row.get(k)):
                errs.append(f"{where}: {k}")
        # docs/model-support.md lists a row's model under its
        # family; an Upcoming row is listed by its model alone
        if tier in ("tier1", "tier2") and not _text(row.get("family")):
            errs.append(f"{where}: a {tier} row names its family")
        elif "family" in row and not _text(row["family"]):
            errs.append(f"{where}: family is a display name, not {row['family']!r}")
        claim = row.get("claim") or ""
        # policy decision 4 and section 3: the qualifier is the first thing
        # a reader sees, never a footnote
        if row.get("experimental") and first_word(claim) != "Experimental":
            errs.append(f"{where}: an experimental row's claim starts with 'Experimental'")
        if row.get("vision_upstream") and not claim.startswith("Text path only"):
            errs.append(f"{where}: a vision model's claim starts with 'Text path only'")
        # R4.16: the weights' licence beside the file, as the publisher's model
        # card states it (the Hub's `license`, or its `license_name` when that
        # is `other`), and the repository it was read from. A re-packer's tag
        # does not change the parent's terms, so `from` names the parent. The
        # attribute is surfaced for the reader to filter on, never a filter.
        lic = row.get("licence")
        if lic is not None and not (isinstance(lic, dict) and _text(lic.get("id"))
                                    and _text(lic.get("from"))):
            errs.append(f"{where}: licence is {{id, from}}, both non-empty")
        elif lic is None and row.get("files"):
            errs.append(f"{where}: a row with a file states its licence")
        # the row's history of tiers, newest last: the transition log is
        # rendered from it, so a move appends and the earlier entries stay
        ts = row.get("transitions")
        if not isinstance(ts, list) or not ts:
            errs.append(f"{where}: transitions lists the row's tier history, newest last")
            ts = []
        for i, t in enumerate(ts):
            if t.get("tier") not in TIERS:
                errs.append(f"{where}: transitions[{i}].tier {t.get('tier')!r}")
            if not _date(t.get("effective")):
                errs.append(f"{where}: transitions[{i}].effective {t.get('effective')!r}")
            elif i and _date(ts[i - 1].get("effective")) and \
                    t["effective"] < ts[i - 1]["effective"]:
                errs.append(f"{where}: transitions are in date order, newest last")
            if not _text(t.get("reason")):
                errs.append(f"{where}: transitions[{i}].reason")
            lvr = t.get("last_validated_release")
            if lvr is not None and not VERSION_RE.match(str(lvr)):
                errs.append(f"{where}: transitions[{i}].last_validated_release {lvr!r}")
        if ts and ts[-1].get("tier") != tier:
            errs.append(f"{where}: the latest transition leads to {ts[-1].get('tier')!r}, "
                        f"not to the row's tier {tier!r}")
        # policy decision 1: a published file is Tier 1 unless the exception
        # is decided and written down (gpt-oss-20b-keep30, 2026-10-22)
        if row.get("published") and tier != "tier1" and \
                not _text(row.get("published_exception")):
            errs.append(f"{where}: a published file below Tier 1 needs a "
                        f"published_exception")
        if "files" in row:
            errs += _file_errors(where, row["files"])
        kind = row.get("file_kind", "model")
        rw = row.get("runs_with")
        if kind not in FILE_KINDS:
            errs.append(f"{where}: file_kind {kind!r} is not one of {list(FILE_KINDS)}")
        elif kind == "model" and rw is not None:
            errs.append(f"{where}: a model file runs on its own and names no runs_with")
        elif kind != "model" and rw is None and tier == "tier1":
            errs.append(f"{where}: a {kind} file does not run on its own, and without "
                        f"runs_with the per-release smoke cannot run it")
        elif kind != "model" and rw is not None:
            target = by_id.get((rw or {}).get("row"))
            if (rw or {}).get("as") != FILE_KINDS[kind]:
                errs.append(f"{where}: runs_with.as is {FILE_KINDS[kind]!r} for a {kind}")
            if target is None or not target.get("files"):
                errs.append(f"{where}: runs_with names {(rw or {}).get('row')!r}, not a "
                            f"row with files")
            elif target.get("file_kind", "model") != "model":
                errs.append(f"{where}: runs_with names another companion; a companion "
                            f"runs with a model file")
            elif tier == "tier1":
                b = (row.get("smoke") or {}).get("backend")
                if ((target.get("backends") or {}).get(b) or {}).get("kind") == "limit":
                    errs.append(f"{where}: runs_with {target['id']} has a declared limit "
                                f"on {b}, the backend this row's smoke runs on")
        errs += _lora_errors(where, row.get("lora"))
        errs += _metal_training_errors(where, row.get("metal_training"))
        backends = row.get("backends")
        if backends is not None:
            if not isinstance(backends, dict) or sorted(backends) != sorted(BACKENDS):
                errs.append(f"{where}: backends has exactly {list(BACKENDS)}")
                backends = {}
            for b in BACKENDS:
                errs += _cell_errors(f"{where} {b}", backends.get(b), classes)
            if tier == "upcoming" and any(
                    (c or {}).get("kind") == "gate" for c in backends.values()):
                errs.append(f"{where}: an Upcoming row carries no gate; promote it first")
        if tier == "upcoming" and not _text(row.get("missing")):
            errs.append(f"{where}: an Upcoming row says what is missing")
        if tier != "tier1":
            continue
        # Tier 1: the envelope of section 4 and the smoke of section 5
        if "files" not in row:
            errs += _file_errors(where, None)
        if backends is None:
            errs.append(f"{where}: a Tier 1 row has backends cpu, cuda and metal")
            backends = {}
        if "lora" not in row:
            errs.append(f"{where}: a Tier 1 row has a lora field (null until recorded)")
        smoke = row.get("smoke") or {}
        if smoke.get("device_class") not in classes:
            errs.append(f"{where}: smoke.device_class {smoke.get('device_class')!r} "
                        f"is not a class in docs/device-evidence.json")
        if smoke.get("backend") not in BACKENDS:
            errs.append(f"{where}: smoke.backend {smoke.get('backend')!r}")
        elif (backends.get(smoke["backend"]) or {}).get("kind") == "limit":
            errs.append(f"{where}: the smoke backend {smoke['backend']} is a "
                        f"declared limit for this file")
        env = row.get("envelope") or {}
        feats = env.get("features")
        if not isinstance(feats, list) or not feats:
            errs.append(f"{where}: envelope.features lists what is claimed")
        else:
            for ft in feats:
                if str(ft).split(":", 1)[0] not in FEATURES:
                    errs.append(f"{where}: feature {ft!r} is not one of {FEATURES}")
        ref = env.get("fp32_reference")
        if ref not in FP32_REFERENCE:
            errs.append(f"{where}: envelope.fp32_reference {ref!r}")
        if not _text(env.get("anchor")):
            errs.append(f"{where}: envelope.anchor")
        elif ref == "infeasible" and ANOTHER_ENGINE not in env["anchor"]:
            errs.append(f"{where}: no float32 reference is feasible, so the "
                        f"anchor says '{ANOTHER_ENGINE}'")
        ev = env.get("evidence")
        if not isinstance(ev, list) or not ev:
            errs.append(f"{where}: envelope.evidence links the evidence")
        else:
            for p in ev:
                if not _text(p) or not _repo_path_exists(p):
                    errs.append(f"{where}: evidence {p!r} does not exist")
    # a model is listed once, so all of its rows sit under one family
    families = {}
    for row in doc.get("rows") or []:
        if _text(row.get("model")) and _text(row.get("family")):
            families.setdefault(row["model"], set()).add(row["family"])
    for model, fams in sorted(families.items()):
        if len(fams) > 1:
            errs.append(f"model {model!r}: its rows name the families {sorted(fams)}; "
                        f"a model is listed under one family")
    return errs


RELEASE_RECIPE_PROVENANCE = ("release binary", "release-recipe build")


def cell_provenance(cell):
    """(provenance_category, maker_description) for a recorded gate cell (R6.147.3)."""
    b = (cell or {}).get("build")
    if not isinstance(b, dict) or not b.get("binary_sha256"):
        return ("unknown",
                f"unknown (no build block; {cell.get('runner_version')} on {cell.get('date')})")
    prov = b.get("provenance")
    sha12 = str(b["binary_sha256"])[:12]
    comp = b.get("compiler") or "unknown"
    if prov in RELEASE_RECIPE_PROVENANCE:
        tag = f" {b['release_tag']}" if b.get("release_tag") else ""
        return (prov, f"{prov}{tag}, compiler {comp}, binary {sha12}")
    label = prov or "local build (unverified)"
    return ("local build", f"{label}, compiler {comp}, binary {sha12}")


def unverified_linux_tier1_cells(doc):
    """Return [(row_id, backend, maker_description), ...] for every Tier 1 row's
    recorded Linux gate cell whose provenance is not 'release binary' or
    'release-recipe build' (R6.147.3, Decision 1)."""
    out = []
    for row in doc.get("rows") or []:
        if row.get("tier") != "tier1":
            continue
        cells = row.get("backends") or {}
        for b in BACKENDS:
            cell = cells.get(b)
            if not isinstance(cell, dict) or cell.get("kind") != "gate":
                continue
            if not str(cell.get("device_class") or "").startswith("linux-"):
                continue
            prov, maker = cell_provenance(cell)
            if prov not in RELEASE_RECIPE_PROVENANCE:
                out.append((row["id"], b, maker))
    return out


def gate(doc, now, out=None, borrowed=None):
    """Report every Tier 1 row; return the ids of those the release gate
    refuses: no recorded pass on the backend the row's smoke names (owned
    hardware), a recorded failure on any backend, or a recorded pass on a Linux
    class whose provenance is not 'release binary' or 'release-recipe build'
    (R6.147.3, Decision 1).

    A record's age is printed for the paper trail and never refuses (policy
    decision 2026-10-28). A missing record on borrowed hardware never refuses;
    a recorded failure or an unverified Linux cell refuses on any class."""
    out = out or sys.stdout
    if borrowed is None:
        borrowed = borrowed_classes()
    rows = [r for r in doc["rows"] if r["tier"] == "tier1"]
    width = max((len(r["id"]) for r in rows), default=0)
    bad = []
    for row in rows:
        smoke = row["smoke"]
        where = f"{smoke['device_class']} {smoke['backend']}"
        cells = row.get("backends") or {}
        cell = cells.get(smoke["backend"])
        failing = sorted(b for b, c in cells.items()
                         if (c or {}).get("kind") == "gate" and c.get("result") != "pass")
        unverified = []
        for b in BACKENDS:
            c = cells.get(b)
            if (isinstance(c, dict) and c.get("kind") == "gate"
                    and str(c.get("device_class") or "").startswith("linux-")):
                prov, maker = cell_provenance(c)
                if prov not in RELEASE_RECIPE_PROVENANCE:
                    unverified.append(f"{b}: {maker}")
        if failing:
            state, detail = "FAILING", "recorded failure on " + ", ".join(failing)
        elif unverified:
            state, detail = "LOCAL", "Linux cell(s) not from a release-recipe binary: " + "; ".join(unverified)
        elif (cell or {}).get("kind") != "gate":
            state, detail = "NEVER", f"no validation run recorded for {smoke['backend']} (the row names {where})"
        else:
            days = (now - datetime.date.fromisoformat(cell["date"])).days
            detail = "%s on %s, %s on %s, %d day%s ago" % (
                smoke["backend"], cell["device_class"], cell["runner_version"],
                cell["date"], days, "" if days == 1 else "s")
            state = "ok"
        lent = smoke["device_class"] in borrowed
        if lent and state not in ("FAILING", "LOCAL"):
            detail += ", borrowed hardware: dated evidence, its absence does not gate"
        print(f"{state:<7} {row['id']:<{width}}  {detail}", file=out)
        if state in ("FAILING", "LOCAL") or (state != "ok" and not lent):
            bad.append(row["id"])
    return bad


def record(doc, row_id, res, devices):
    """Write one smoke run's result into its row: the backend cell and the
    file's --info adapter answer. Refuses anything that would make the roster
    say something no machine said."""
    if res.get("schema") != RESULT_SCHEMA:
        raise SystemExit(f"result schema is {res.get('schema')!r}, expected {RESULT_SCHEMA!r}")
    if res.get("row") != row_id:
        raise SystemExit(f"the result is for row {res.get('row')!r}, not {row_id!r}")
    rows = {r["id"]: r for r in doc["rows"]}
    row = rows.get(row_id)
    if row is None:
        raise SystemExit(f"unknown row {row_id!r}")
    if row["tier"] not in ("tier1", "tier2"):
        # the smoke runs every Tier 1 file and any Tier 2 file a run includes
        # (docs/model-support.md, "The validation run"); a Tier 2 admission
        # records the pass that admitted it the same way, as dated evidence
        # that gates no release
        raise SystemExit(f"{row_id} is {row['tier']}: only a Tier 1 or Tier 2 row "
                         f"records a validation run")
    backend = res.get("backend")
    if backend not in BACKENDS:
        raise SystemExit(f"backend {backend!r} is not one of {BACKENDS}")
    if (row["backends"].get(backend) or {}).get("kind") == "limit":
        raise SystemExit(f"{row_id}: {backend} is a declared limit for this file, "
                         f"not a gate to record")
    if res.get("status") not in ("match", "mismatch"):
        # a pinning run wrote the pin and compared nothing
        raise SystemExit(f"status {res.get('status')!r}: only a run compared "
                         f"against an existing pin is a gate")
    want = [f["sha256"] for f in row["files"]]
    got = [f.get("sha256") for f in res.get("files") or []]
    if got != want:
        raise SystemExit(f"{row_id}: the run hashed {got}, the row names sha256 {want}")
    rw = row.get("runs_with")
    if rw:
        # a companion's run is the named row's file plus this one: both must
        # be the bytes their rows name
        base = rows.get(rw["row"]) or {}
        w = res.get("with") or {}
        want_w = [f["sha256"] for f in base.get("files") or []]
        got_w = [f.get("sha256") for f in w.get("files") or []]
        if w.get("row") != rw["row"] or got_w != want_w:
            raise SystemExit(f"{row_id} runs with {rw['row']}: the run used "
                             f"{w.get('row')!r} with sha256 {got_w}, the roster names "
                             f"{want_w}")
    classes = device_classes(devices)
    dc = res.get("device_class")
    if dc not in classes:
        raise SystemExit(f"device class {dc!r} is not in docs/device-evidence.json")
    caps = res.get("caps") or {}
    expect = classes[dc]
    wrong = [f"{k} is {caps.get(k)!r}, expected {expect[k]!r}"
             for k in ("os", "arch") if k in expect and caps.get(k) != expect[k]]
    if backend != "cpu" and caps.get("gpu_backend") != backend:
        wrong.append(f"gpu_backend is {caps.get('gpu_backend')!r}, expected {backend!r}")
    if wrong:
        raise SystemExit(f"refusing to record {row_id} on {dc}: the caps came from "
                         f"the wrong machine ({', '.join(wrong)})")
    # the banner is the backend's own statement that it took the model; a
    # GPU build that fell back prints none, and its output is a CPU result
    banner = res.get("banner")
    if backend == "cpu" and banner:
        raise SystemExit(f"a cpu cell needs a run with no GPU backend banner, got {banner!r}")
    if backend != "cpu" and not banner:
        raise SystemExit(f"a {backend} cell needs the backend banner of a run that offloaded")
    if not VERSION_RE.match(str(caps.get("version", ""))):
        raise SystemExit(f"caps version {caps.get('version')!r}")
    day = str(res.get("generated_utc", ""))[:10]
    if not _date(day):
        raise SystemExit(f"generated_utc {res.get('generated_utc')!r}")
    found = bool((res.get("expect") or {}).get("found"))
    row["backends"][backend] = {
        "kind": "gate",
        "runner_version": caps["version"],
        "date": day,
        "device_class": dc,
        "result": "pass" if res["status"] == "match" and found else "fail",
        "commit": res.get("commit"),
        "caps": caps,
        "output_sha256": (res.get("output") or {}).get("sha256"),
        "ran": res.get("ran"),
        "evidence": (res.get("pin") or {}).get("path"),
    }
    if res.get("build"):
        # which binary wrote the output: a pin compared on a partial split
        # holds only for the compiler that made it (R6.46)
        row["backends"][backend]["build"] = dict(res["build"])
    info = res.get("adapt_info")
    if not isinstance(info, dict):
        raise SystemExit("the result carries no --info adapter answer")
    row["lora"] = {
        "training": {"supported": info["training"]["supported"],
                     "reason": info["training"]["reason"]},
        "adapter_serving": {"supported": info["adapter_serving"]["supported"],
                            "reason": info["adapter_serving"]["reason"]},
        "runner_version": caps["version"],
        "date": day,
    }
    return row


# --- the README table ---------------------------------------------------------

def mark_parts(cell):
    """A backend cell's mark as (text, link): exactly one of a recorded gate
    with its version and date, a declared limit with the support-matrix path
    it links to, or not run. docs/model-support.md renders these in full
    in each row's envelope; its overview tables write the same states
    compactly (overview_mark)."""
    if cell is None:
        return "☐ not run", None
    if cell["kind"] == "limit":
        return "n/a", cell["matrix"]
    if cell["result"] == "pass":
        return f"✅ v{cell['runner_version']} {cell['date']}", None
    # a recorded failure refuses the next tag; until then it is shown as one
    return f"failed v{cell['runner_version']} {cell['date']}", None


def _mark(cell, base=""):
    """The mark in Markdown; `base` makes the limit's link absolute for a
    page that does not live in this repository."""
    text, link = mark_parts(cell)
    return f"[{text}]({base}{link})" if link else text



def _qualifiers(rows):
    pre = ["Experimental"] if any(r.get("experimental") for r in rows) else []
    return pre + (["Text path only"] if any(r.get("vision_upstream") for r in rows) else [])


def _qualified(rows, name):
    """The qualifier a model leads with, then its name."""
    return ": ".join(_qualifiers(rows) + [name])


def _model_groups(rows):
    """Rows grouped by model, groups sorted by model name, files within a
    group sorted by file name: the render does not depend on insertion order."""
    groups = {}
    for r in rows:
        groups.setdefault(r["model"], []).append(r)
    for rs in groups.values():
        rs.sort(key=_file_key)
    return sorted(groups.items(), key=lambda kv: (kv[0].casefold(), kv[0]))


def _file_key(row):
    """A row's place among its model's files: by file name, then id."""
    name = ((row.get("files") or [{}])[0]).get("name") or row["id"]
    return (name.casefold(), row["id"])



def family_of(row):
    """The family a row is listed under: its `family`, or for a row that
    names none (an Upcoming row) its model."""
    return row.get("family") or row["model"]


def _family_groups(rows):
    """Rows grouped by family, the families in alphabetical order so a reader
    can find one, each family's models as _model_groups sorts them."""
    fams = {}
    for r in rows:
        fams.setdefault(family_of(r), []).append(r)
    return [(fam, _model_groups(fams[fam]))
            for fam in sorted(fams, key=lambda f: (f.casefold(), f))]


def families(doc, tier):
    """The families the overview lists for a tier: one (family, models) per
    family in alphabetical order, its models as (qualifiers, model, rows)
    sorted by name, each with its files sorted by name."""
    return [(fam, [(_qualifiers(rs), model, rs) for model, rs in groups])
            for fam, groups in _family_groups(
                [r for r in doc["rows"] if r["tier"] == tier])]


def listed_families(doc):
    """The one list: every family with a validated row, whatever its dormant
    `tier` field says (tiers were retired 2026-11-07), only Upcoming apart."""
    return [(fam, [(_qualifiers(rs), model, rs) for model, rs in groups])
            for fam, groups in _family_groups(
                [r for r in doc["rows"] if r["tier"] != "upcoming"])]


def tier1_families(doc):
    """The Tier 1 families, the ones every surface lists (the site)."""
    return families(doc, "tier1")


def tier1_groups(doc):
    """The models every surface lists (the overview, the site): one
    (qualifiers, model, rows) per Tier 1 model, family by family in the
    overview's order."""
    return [g for _, models in tier1_families(doc) for g in models]


def upcoming_names(doc):
    """Upcoming models as names, in alphabetical order, a vision model marked
    text path only."""
    names = []
    for r in doc["rows"]:
        if r["tier"] == "upcoming":
            n = r["model"] + (" (text path only)" if r.get("vision_upstream") else "")
            if n not in names:
                names.append(n)
    return sorted(names, key=lambda n: (n.casefold(), n))


OVERVIEW_LABELS = ("CPU", "CUDA", "Metal")
NONE_RUN = "-"
PARTIAL = "🟨"
OVERVIEW_LEGEND = (
    "✅ *version date*: recorded gate · blank: nobody has run it yet · n/a: declared "
    "limit, linked to the manual · failed *version date*: recorded failure · Train shows "
    "the model's `--info adapter` answer. For companion files the probe runs on the base "
    "model alone. Trunk only means the verdict does not cover training the draft head. "
    "A ✅ indicates LoRA eligibility. It makes no claim about training quality. "
    "Links labelled Metal show separate checks. "
    "A pass covers four LoRA updates against CPU and an adapter reload. "
    "[Repeat the checks](compat-reports/metal-training/README.md). "
    "Metal + CPU means some weight products stayed on CPU. Metal refused means both "
    "requests returned the expected error before writing an adapter. "
    "A family's line sums up every file of its "
    "models, per backend and for Train: ✅ all recorded · "
    f"{PARTIAL} *k of n*: k of its n files recorded, a declared limit beside them "
    "counted as not run · a hyphen: none run · n/a: a declared limit on every file · "
    "failed: a recorded failure on any file. For Train, recorded means the LoRA "
    "backward admits the file, and a refusal counts as a declared limit. A mark "
    "with <sup>b</sup> was recorded on borrowed hardware: dated evidence the project "
    "may use and does not depend on. Each file name links to its envelope below.")


def _esc(text):
    return html.escape(text, quote=False)


def overview_mark(cell, borrowed=frozenset()):
    """A backend cell of the overview's file table, as its <td>: the states of
    mark_parts, compact. A recorded gate is its version over its date in a
    cell that does not wrap (GitHub's table layout otherwise splits a date
    at its hyphens when a neighbour claims the width), not run is a blank
    cell, a declared limit is n/a linked to the matrix. A gate recorded on
    borrowed hardware carries a superscript b after its version."""
    if cell is None:
        return "<td></td>"
    if cell["kind"] == "limit":
        return f'<td><a href="{html.escape(_from_docs(cell["matrix"]))}">n/a</a></td>'
    word = "✅" if cell["result"] == "pass" else "failed"
    lent = "<sup>b</sup>" if cell_borrowed(cell, borrowed) else ""
    return f"<td nowrap>{word} {cell['runner_version']}{lent}<br>{cell['date']}</td>"


def overview_train(lora, run=None, row_id=None, trunk_id=None):
    """Keep the dated eligibility answer independent of a device training run."""
    lines = []
    nowrap = ""
    if lora is not None:
        if trunk_id is not None:
            lines.append(f'<a href="#{html.escape(trunk_id)}">Trunk only</a>'
                         if trunk_id else "Trunk only")
        t = lora["training"]
        if t["supported"]:
            nowrap = " nowrap"
            lines.append(f"✅ {lora['runner_version']}<br>{lora['date']}")
        else:
            lines.append(f"no: {_esc(t['reason'])}")
    if run is not None:
        label = METAL_TRAINING[run["status"]]
        href = f"compat-reports/metal-training/{row_id}.json"
        lines.append(f'<a href="{href}">{label}</a> {run["runner_version"]}<br>{run["date"]}')
    return f"<td{nowrap}>" + "<br>".join(lines) + "</td>"


def _overview_file(row):
    """The File cell: the name linked to its envelope further down the page,
    a sharded set by its first part; a row without a file (a Tier 2 model
    admitted on report) by its model name."""
    files = row.get("files") or []
    if not files:
        return f'<td><a href="#{html.escape(row["id"])}">{_esc(row["model"])}</a></td>'
    parts = f" ({len(files)} parts)" if len(files) > 1 else ""
    return (f'<td><a href="#{html.escape(row["id"])}">'
            f"<code>{_esc(files[0]['name'])}</code></a>{parts}</td>")


def _cell_state(cell):
    """A backend cell as a family line counts it: "ok" for a recorded pass,
    "fail", "limit", or None when nobody ran it."""
    if cell is None:
        return None
    if cell["kind"] == "limit":
        return "limit"
    return "ok" if cell["result"] == "pass" else "fail"


def _train_state(lora):
    """A Train answer as a family line counts it: a file the LoRA backward
    admits is recorded, a refusal is the engine's declared limit."""
    if lora is None:
        return None
    return "ok" if lora["training"]["supported"] else "limit"


def family_mark(states):
    """One backend's (or Train's) mark over a family's files, from each
    file's state: n/a when every file has the limit, failed when any
    recorded a failure, ✅ when every file is recorded, NONE_RUN when none
    is, and PARTIAL with k of n otherwise. n counts every file, so a limit
    beside recorded files counts as not run."""
    if all(s == "limit" for s in states):
        return "n/a"
    if "fail" in states:
        return "failed"
    k, n = states.count("ok"), len(states)
    if k == n:
        return "✅"
    return f"{PARTIAL} {k} of {n}" if k else NONE_RUN


def _family_summary(family, models):
    """A family block's summary line, plain text: the bold family name, how
    many models it holds, and a mark per backend and for Train over every
    file of those models. It is HTML (GitHub renders no markdown inside
    <summary>), so the name is escaped and bold is <b>."""
    rows = [r for _, _, rs in models for r in rs]
    marks = [f"{label} {family_mark([_cell_state((r.get('backends') or {}).get(b)) for r in rows])}"
             for b, label in zip(BACKENDS, OVERVIEW_LABELS)]
    marks.append("Train " + family_mark([_train_state(r.get("lora")) for r in rows]))
    n = len(models)
    return (f"<summary><b>{_esc(family)}</b>, {n} model{'' if n == 1 else 's'}: "
            + " · ".join(marks) + "</summary>")


def _model_heading(quals, model, width):
    """A model's row in its family's table, above that model's files: the
    bold name, then its label in plain words, across every column."""
    label = "".join(", " + q[0].lower() + q[1:] for q in quals)
    return f'<tr><td colspan="{width}"><b>{_esc(model)}</b>{_esc(label)}</td></tr>'


ADMISSION_DECISION_RE = re.compile(r"^(Policy decision \d{4}-\d{2}-\d{2}: [^.]+\.)(?: |$)")


def admission_decision(doc):
    """The dated decision the roster's admission policy leads with, when it
    leads with one (policy decision 2026-12-08: the owner names the Tier 1
    roster for the next release). docs/model-support.md shows that sentence
    once, at the head of its overview, so the page states it beside the Tier 2
    rows' own "Tier 1 follows pull" notes. None when the admission text leads
    with the standing rule. One sentence, ending in a full stop."""
    m = ADMISSION_DECISION_RE.match((doc.get("policy") or {}).get("admission") or "")
    return m.group(1) if m else None


def render_overview(doc, borrowed=None):
    """The validation runs at a glance, the opening of docs/model-support.md's
    rendered block (render_doc). Until 2026-10-27 this was the README's
    block; the README now says what the check is and links here. Since
    2026-10-28 it lists Tier 2 the same way under Tier 1, so one table holds
    the version and date of every file's last validation run.

    The legend, then one collapsed <details> block per family, in
    alphabetical order: its summary line names the family, counts its models
    and gives a mark per backend and for Train over all their files;
    inside, one table for the family: each model's row (its name and its
    label in plain words) and under it one row per roster file of that
    model, run or not, the file name linked to its envelope. A file's marks are dated evidence. A quant the
    matrix admits outside the roster is the matrix's claim, not this list's.
    Upcoming models follow as one line of names, in alphabetical order.

    A block is plain HTML, one line per file: GitHub's markdown passes an
    HTML block through until a blank line, so none may fall inside one, and
    only an HTML cell can be kept from wrapping.
    """
    if borrowed is None:
        borrowed = borrowed_classes()
    columns = ("File",) + OVERVIEW_LABELS + ("Train",)
    head = "".join(f"<th>{h}</th>" for h in columns)
    lines = [OVERVIEW_LEGEND, ""]
    for family, models in listed_families(doc):
        lines += ["<details>", _family_summary(family, models), "<table>",
                  f"<thead><tr>{head}</tr></thead>", "<tbody>"]
        for quals, model, rows in models:
            lines.append(_model_heading(quals, model, len(columns)))
            for r in rows:
                cells = [_overview_file(r)] + [overview_mark((r.get("backends") or {}).get(b),
                                                             borrowed) for b in BACKENDS]
                trunk = None
                if r.get("file_kind") == "mtp-head":
                    # A Tier 2 head may lack a named trunk.
                    trunk = (r.get("runs_with") or {}).get("row", "")
                cells.append(overview_train(r.get("lora"), r.get("metal_training"), r["id"], trunk))
                lines.append("<tr>" + "".join(cells) + "</tr>")
        lines += ["</tbody>", "</table>", "</details>", ""]
    lines += ["**Upcoming** (planned, not supported yet): "
              + ", ".join(upcoming_names(doc)) + "."]
    return "\n".join(lines)


# --- docs/model-support.md ------------------------------------------------------

def _from_docs(path):
    """A repository path as a link from docs/model-support.md."""
    if path.startswith(("http://", "https://")):
        return path
    return path[len("docs/"):] if path.startswith("docs/") else "../" + path


def _cell_detail(cell, borrowed=frozenset()):
    if cell is None:
        return "☐ not run"
    if cell["kind"] == "limit":
        return f"[n/a]({_from_docs(cell['matrix'])}): {cell['reason']}"
    pin = cell["evidence"]
    lent = " (borrowed hardware)" if cell_borrowed(cell, borrowed) else ""
    return (f"{_mark(cell)} on {cell['device_class']}{lent} at commit "
            f"`{(cell.get('commit') or 'unknown')[:12]}`, output sha256 "
            f"`{cell['output_sha256'][:16]}`, [pin]({_from_docs(pin)})")


def _lora_detail(lora, trunk=False):
    prefix = "Trunk LoRA" if trunk else "LoRA"
    if lora is None:
        return [f"- **{prefix}:** ☐ not run (no gate has recorded the model's `--info adapter` answer)."]
    out = []
    for half, label in (("training", "training"), ("adapter_serving", "adapter serving")):
        h = lora[half]
        mark = "supported" if h["supported"] else "no: " + h["reason"]
        out.append(f"- **{prefix} {label}:** {mark} (runner {lora['runner_version']}, "
                   f"{lora['date']}).")
    return out


def _files(row):
    out = []
    for f in row.get("files") or []:
        where = ""
        if f.get("repo"):
            where = f", from [{f['repo']}](https://huggingface.co/{f['repo']})"
            if f.get("path"):
                where += f" in `{f['path'].rsplit('/', 1)[0]}/`"
            if f.get("revision"):
                where += f" at revision `{f['revision'][:12]}`"
        size = f", {f['bytes']:,} bytes" if f.get("bytes") else ""
        out.append(f"`{f['name']}` (sha256 `{f['sha256']}`{size}{where})")
    return out


def _row_doc(row, by_id, level=4, borrowed=frozenset()):
    files = row.get("files") or []
    title = f"`{files[0]['name']}`" + (f" ({len(files)} parts)" if len(files) > 1 else "") \
        if files else row["model"]
    lines = [f'<a id="{row["id"]}"></a>', f"{'#' * level} {title}", "", row["claim"], ""]
    if files:
        lines.append("- **File:** " + "; ".join(_files(row)) + ".")
    up = row.get("upstream")
    if up:
        rev = f" at revision `{up['revision'][:12]}`" if up.get("revision") else ""
        lines.append(f"- **Upstream checkpoint:** {up['checkpoint']}{rev}.")
    if row.get("quantization"):
        lines.append(f"- **Quantization:** {row['quantization']}.")
    lic = row.get("licence")
    if lic:
        lines.append(f"- **Licence:** `{lic['id']}`, as the {lic['from']} model card states it.")
    rw = row.get("runs_with")
    if rw:
        flag = {"mtp-file": "--draft mtp:FILE", "lora": "--lora"}[rw["as"]]
        base = by_id.get(rw["row"], {})
        lines.append(f"- **Runs with:** [{base.get('model', rw['row'])}](#{rw['row']}), "
                     f"loaded beside it with `{flag}`; the smoke and its pin are of "
                     f"that composed run.")
    if row.get("published_exception"):
        lines.append(f"- **Published, with a limit:** {row['published_exception']}")
    env = row.get("envelope")
    if env:
        feats = ", ".join(f.replace(":", " (") + (")" if ":" in f else "")
                          for f in env["features"])
        lines.append(f"- **Features claimed:** {feats}. A feature not listed is not claimed.")
        lines.append(f"- **Numerical anchor ({FP32_WORDS[env['fp32_reference']]}):** "
                     f"{env['anchor']}")
        lines.append(f"- **Context tested:** {env.get('context') or 'not recorded'}.")
        if env.get("limitations"):
            lines.append(f"- **Known limitations:** {env['limitations']}")
        lines.append(f"- **Still missing:** {env.get('missing') or 'nothing the audit named'}")
        ev = ", ".join(f"[{e}]({_from_docs(e)})" for e in env["evidence"])
        lines.append(f"- **Evidence:** {ev}.")
    elif row.get("anchor"):
        lines.append(f"- **Numerical anchor:** {row['anchor']}")
    if row.get("missing"):
        lines.append(f"- **Missing:** {row['missing']}")
    if row.get("smoke"):
        sm = row["smoke"]
        lent = (" (borrowed hardware: dated evidence, its absence does not hold a release)"
                if sm["device_class"] in borrowed else "")
        cell = (row.get("backends") or {}).get(sm["backend"])
        last = (f"last run {cell['runner_version']} on {cell['date']}"
                if (cell or {}).get("kind") == "gate" else "no run recorded yet")
        lines.append(f"- **Validation run:** on {sm['device_class']}{lent}, "
                     f"{sm['backend']} backend; {last}.")
    if row.get("backends"):
        for b in BACKENDS:
            lines.append(f"- **{b.upper() if b != 'metal' else 'Metal'}:** "
                         f"{_cell_detail(row['backends'].get(b), borrowed)}")
    # Dated measurements beside the cells (a deployment's fit, a resume time):
    # evidence a reader acts on that no gate cell records. Each is one bullet.
    for m in row.get("measurements") or []:
        lines.append(f"- {m}")
    if row["tier"] == "tier1" or row.get("lora") is not None:
        lines += _lora_detail(row.get("lora"), row.get("file_kind") == "mtp-head")
    lines.append("")
    return lines


def render_doc(doc, borrowed=None):
    """The block between DOC_BEGIN and DOC_END: the validation runs at a
    glance (render_overview), then every row's envelope by family and model
    (Upcoming models on their own), the exempt
    repositories, and the transition log."""
    if borrowed is None:
        borrowed = borrowed_classes()
    by_id = {r["id"]: r for r in doc["rows"]}
    # a blank line on each side keeps the marker's HTML comment apart from
    # the legend; the <details> blocks are HTML, so no blank line falls
    # inside one
    lines = ["", "", '<a id="overview"></a>', "## Validation runs at a glance", ""]
    decision = admission_decision(doc)
    if decision:
        lines += [decision, ""]
    lines += [render_overview(doc, borrowed), ""]
    # the anchors old links name stay, on the one list
    lines += ['<a id="models"></a><a id="tier1"></a><a id="tier2"></a><a id="tier3"></a>',
              "## Models", ""]
    # the overview's grouping: families and models by name
    for family, groups in _family_groups([r for r in doc["rows"] if r["tier"] != "upcoming"]):
        lines += [f"### {family}", ""]
        for model, rs in groups:
            lines += [f"#### {_qualified(rs, model)}", ""]
            for r in rs:
                lines += _row_doc(r, by_id, level=5, borrowed=borrowed)
    lines += ['<a id="upcoming"></a>', "## Upcoming, planned and not supported yet", ""]
    groups = {}
    for r in doc["rows"]:
        if r["tier"] == "upcoming":
            groups.setdefault(r["model"], []).append(r)
    if not groups:
        lines += ["No members.", ""]
    for model, rs in sorted(groups.items(), key=lambda kv: (kv[0].casefold(), kv[0])):
        lines += [f"### {_qualified(rs, model)}", ""]
        for r in rs:
            lines += _row_doc(r, by_id, borrowed=borrowed)
    lines += ['<a id="exempt"></a>', "## Published, not a Runner model file", ""]
    for e in doc.get("exempt") or []:
        path = f" (`{e['path']}`)" if e.get("path") else ""
        lines.append(f"- [{e['repo']}](https://huggingface.co/{e['repo']}){path}: {e['reason']}")
    lines += ["", '<a id="transition-log"></a>', "## Transition log", "",
              "The record from when tiers applied (retired 2026-11-07), oldest first. Last validated release is "
              "the Runner version of the newest passing gate the roster had recorded on "
              "the row when it moved; none recorded means the roster held no gate for it "
              "then, which is every row at the 2026-10-22 migration.", "",
              "| Effective | Row | Tier | Reason | Last validated release |",
              "|---|---|---|---|---|"]
    entries = []
    for i, r in enumerate(doc["rows"]):
        name = (r.get("files") or [{"name": r["model"]}])[0]["name"]
        for j, t in enumerate(r["transitions"]):
            entries.append((t["effective"], i, j, f"[{r['model']}, `{name}`](#{r['id']})"
                            if r.get("files") else f"[{r['model']}](#{r['id']})", t))
    for eff, _, _, label, t in sorted(entries, key=lambda e: e[:3]):
        lvr = t.get("last_validated_release") or "none recorded"
        reason = t["reason"].replace("|", "\\|")
        lines.append(f"| {eff} | {label} | {TIER_NAMES[t['tier']]} | {reason} | {lvr} |")
    lines += ["", ""]
    return "\n".join(lines)


def roster_snapshot(doc):
    """The fields runner recommend reads, for every row that names files (R10.25)."""
    rows = []
    for r in doc["rows"]:
        if not r.get("files"):
            continue
        row = {"id": r["id"], "tier": r.get("tier")}
        env = r.get("envelope")
        if env:
            row["envelope"] = {k: env[k] for k in ("features", "fp32_reference", "anchor")
                               if k in env}
        row["files"] = [{k: f[k] for k in ("repo", "name", "path", "bytes", "resident_bytes")
                         if k in f} for f in r["files"]]
        rows.append(row)
    return {"schema": doc.get("schema"), "rows": rows}


def _c_literal(text):
    # byte-escaped: octal for anything outside printable ASCII (an octal escape
    # stops after three digits, so the byte after it can never extend it), and
    # for "?", so no "??x" trigraph can form
    out = []
    for b in text.encode("utf-8"):
        c = chr(b)
        if c in '"\\':
            out.append("\\" + c)
        elif 0x20 <= b < 0x7f and c != "?":
            out.append(c)
        else:
            out.append("\\%03o" % b)
    return "".join(out)


def render_roster_header(doc):
    """src/model_roster.h's block: the snapshot as C string literals, one row a line."""
    snap = roster_snapshot(doc)
    head = json.dumps({"schema": snap["schema"], "rows": []}, separators=(",", ":"))
    lines = ['"' + _c_literal(head[:-2]) + '"']
    for i, row in enumerate(snap["rows"]):
        text = ("," if i else "") + json.dumps(row, separators=(",", ":"), ensure_ascii=False)
        lines.append('"' + _c_literal(text) + '"')
    lines.append('"]}"')
    return "\n" + "\n".join(lines) + "\n"


def _blocks(doc, borrowed=None):
    """(path, begin, end, rendered text) for every rendered block."""
    if borrowed is None:
        borrowed = borrowed_classes()
    return [(DOC, DOC_BEGIN, DOC_END, render_doc(doc, borrowed)),
            (ROSTER_HEADER, ROSTER_BEGIN, ROSTER_END, render_roster_header(doc))]


def _replace_block(text, begin, end, body, path):
    if text.count(begin) != 1 or text.count(end) != 1:
        raise SystemExit(f"{path}: expected one {begin!r} and one {end!r}")
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    return head + begin + body + end + tail


def docs_drift(doc, borrowed=None):
    """The files whose rendered block differs from the roster's render."""
    bad = []
    for path, begin, end, body in _blocks(doc, borrowed):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if _replace_block(text, begin, end, body, path) != text:
            bad.append(os.path.relpath(path, ROOT))
    return bad


def write_docs(doc, borrowed=None):
    """Re-render every block from the roster (after a --record or --retire)."""
    for path, begin, end, body in _blocks(doc, borrowed):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        new = _replace_block(text, begin, end, body, path)
        if new != text:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(new)


def resident_from_fit(report):
    """The hot set in bytes from a `runner --fit` report on a file whose token
    table is read by row, else None: such a file keeps only its hot set
    resident, and every other file its whole size (Dojo's rule, R10.25)."""
    if not re.search(r"^ *row-gathered ", report, re.M):
        return None
    m = re.search(r"^ *hot set +([0-9.]+) GiB", report, re.M)
    return int(round(float(m.group(1)) * (1 << 30))) if m else None


def record_resident(doc, row_id, head, runner):
    """Write the fit report's hot set into ROW's file (its first part)."""
    import subprocess
    row = next((r for r in doc["rows"] if r["id"] == row_id), None)
    if not row or not row.get("files"):
        raise SystemExit(f"--record-resident: no row {row_id} with files")
    p = subprocess.run([runner, "--fit", head], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=120)
    if p.returncode != 0:
        raise SystemExit(f"--record-resident: runner --fit {head} failed:\n"
                         + p.stderr.decode(errors="replace"))
    hot = resident_from_fit(p.stdout.decode(errors="replace"))
    if hot is None:
        raise SystemExit(f"--record-resident: {head} reads no table by row; the whole "
                         f"file stays resident and there is nothing to record")
    row["files"][0]["resident_bytes"] = hot
    return hot


def is_committed_roster(path):
    """Only the repository's own roster drives the repository's docs."""
    return os.path.abspath(path) == os.path.abspath(ROSTER)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=ROSTER)
    ap.add_argument("--device-evidence", default=DEVICE_EVIDENCE)
    ap.add_argument("--manifest", default=None,
                    help="tier-smoke manifest to check pin build provenance against "
                         "(default: tests/compatibility/tier-smoke.json when checking the committed roster)")
    ap.add_argument("--check", action="store_true",
                    help="validate the roster's structure and pin build provenance (no clock involved)")
    ap.add_argument("--gate", action="store_true",
                    help="release gate: fail while a Tier 1 row lacks a pass on its smoke backend "
                         "(owned hardware) or carries a failure on any backend")
    ap.add_argument("--today", default=None,
                    help="UTC date (YYYY-MM-DD) for --gate's age reporting (default: today)")
    ap.add_argument("--check-hub", action="store_true",
                    help="HEAD every file's resolve URL (needs the network)")
    ap.add_argument("--record", metavar="ROW",
                    help="write a smoke run's result into ROW")
    ap.add_argument("--result", help="the result file scripts/tier-smoke.py wrote")
    ap.add_argument("--write-docs", action="store_true",
                    help="re-render docs/model-support.md from the roster")
    ap.add_argument("--docs-check", action="store_true",
                    help="fail when docs/model-support.md differs from the render")
    ap.add_argument("--record-resident", metavar="ROW",
                    help="write the hot set of `runner --fit HEAD` into ROW's file, for a "
                         "file whose token table is read by row (runner recommend)")
    ap.add_argument("--head", help="the file, or its first 16 MiB, for --record-resident")
    ap.add_argument("--runner", default=os.path.join(ROOT, "runner"),
                    help="the runner binary --record-resident asks (default ./runner)")
    args = ap.parse_args()

    doc = load(args.json)
    with open(args.device_evidence, encoding="utf-8") as f:
        devices = json.load(f)
    if args.record_resident:
        if not args.head:
            raise SystemExit("--record-resident needs --head FILE")
        hot = record_resident(doc, args.record_resident, args.head, args.runner)
        errs = validate(doc, devices)
        if errs:
            raise SystemExit("refusing to write a roster that does not validate:\n"
                             + "\n".join(errs))
        save(doc, args.json)
        if is_committed_roster(args.json):
            write_docs(doc, borrowed_classes(devices))
        print(f"recorded {args.record_resident}: {hot} bytes resident (the hot set)")
        return 0
    if args.record:
        if not args.result:
            raise SystemExit("--record needs --result FILE")
        with open(args.result, encoding="utf-8") as f:
            res = json.load(f)
        row = record(doc, args.record, res, devices)
        errs = validate(doc, devices)
        if errs:
            raise SystemExit("refusing to write a roster that does not validate:\n"
                             + "\n".join(errs))
        save(doc, args.json)
        if is_committed_roster(args.json):
            write_docs(doc, borrowed_classes(devices))
        cell = row["backends"][res["backend"]]
        print(f"recorded {args.record} {res['backend']}: {cell['result']} at "
              f"{cell['runner_version']} on {cell['date']} ({cell['device_class']})")
        return 0
    errs = validate(doc, devices)
    manifest_path = args.manifest
    if manifest_path is None and is_committed_roster(args.json) and os.path.isfile(MANIFEST):
        manifest_path = MANIFEST
    if manifest_path and (args.check or not (args.gate or args.write_docs or args.docs_check or args.check_hub)):
        with open(manifest_path, encoding="utf-8") as f:
            errs += validate_manifest(json.load(f))
    for e in errs:
        print(e, file=sys.stderr)
    if errs:
        print(f"\n{args.json}: {len(errs)} error(s)", file=sys.stderr)
        return 1
    if args.gate:
        now = (datetime.date.fromisoformat(args.today) if args.today
               else datetime.datetime.now(datetime.timezone.utc).date())
        bad = gate(doc, now, borrowed=borrowed_classes(devices))
        return 1 if bad else 0
    if args.write_docs or args.docs_check:
        errs = validate(doc, devices)
        if errs:
            raise SystemExit("the roster does not validate:\n" + "\n".join(errs))
        if args.write_docs:
            write_docs(doc, borrowed_classes(devices))
            return 0
        bad = docs_drift(doc, borrowed_classes(devices))
        for b in bad:
            print(f"{b}: the rendered block differs from docs/model-tiers.json; "
                  f"run scripts/model-tiers.py --write-docs", file=sys.stderr)
        return 1 if bad else 0
    if args.check_hub:
        bad = check_hub(doc)
        for b in bad:
            print(b, file=sys.stderr)
        total = sum(len(r.get("files") or []) for r in doc["rows"])
        print(f"hub: {total - len(bad)} of {total} files as recorded" if bad else
              f"hub ok: {total} files resolve at their revision with the recorded sha256 and bytes")
        return 1 if bad else 0
    rows = doc["rows"]
    counts = {t: sum(1 for r in rows if r["tier"] == t) for t in TIERS}
    print("roster ok: " + ", ".join(f"{counts[t]} {t}" for t in TIERS))
    unverified = unverified_linux_tier1_cells(doc)
    if unverified:
        print(f"note: {len(unverified)} Linux Tier 1 cell(s) lack release-recipe provenance "
              f"(reported only by --check; --gate / check-release.py refuses a tag until re-made):")
        for rid, b, maker in unverified:
            print(f"  - {rid} {b}: {maker}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
