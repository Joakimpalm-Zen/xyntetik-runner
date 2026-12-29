"""The fidelity index (R7.21): every measured side of every gold-logits report, pass or fail.

scripts/fidelity-index.py reads the gold-logits.v4 reports under docs/compat-reports and
renders docs/fidelity-index.md and the site's /fidelity/ page. Nothing on them is typed
but the join from a report side to its file, and only for reports written before
gold-logits.py recorded the file itself. A side is identified by its own "file" record,
else by the join, else by a .gguf name that appears once in the roster; otherwise it is
listed as "file not identified", never dropped. The verdict is computed from the
numbers against the bar (mean KLD at most 0.05 and margin-qualified top-1 at least 97%,
docs/fidelity-method.md). Failing rows come first.
"""
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fidelity-index.py"


def _side(model, kld, mq, **extra):
    return {"endpoint": "x.score.json", "model": model, "mean_kld_vs_gold": kld,
            "max_kld_vs_gold": kld * 10, "top1_agreement_pct": mq, "margin_qualified_top1_pct": mq,
            **extra}


def _report(path, hf, sides, positions=300):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": "xyntetik.runner.gold-logits.v4",
                                "summary": {"positions": positions, "hf": hf,
                                            "kl_method": "reference-top20-floor2", "kl_version": 1,
                                            "kl_direction": "reference||candidate", "bar_eligible": True,
                                            "reference_sha256": "a" * 64, "window_sha256": "b" * 64,
                                            "corpus": "tests/fixtures/gold-corpus-2k.txt",
                                            "sides": sides}, "rows": []}), encoding="utf-8")


def _fixture(tmp_path):
    reports = tmp_path / "reports"
    own = {"repo": "pub/own-GGUF", "name": "Own-Q4_K_M.gguf", "sha256": "aa" * 32}
    _report(reports / "one" / "gold.json", "Pub/Model@1234abcd", {
        "a": _side("Own-Q4_K_M.gguf", 0.01, 99.0, file=own),     # its own record
        "b": _side("score file", 0.08, 99.0)})                   # unidentified, fails on KLD
    _report(reports / "two" / "gold.json", "Pub/Model@1234abcd", {
        "a": _side("Joined-Q8_0.gguf", 0.02, 95.0),              # the join; fails on top-1
        "b": _side("Roster-Q6_K.gguf", 0.05, 97.0)})             # the roster; on the bar: passes
    _report(reports / "three" / "other.json", "Pub/Model@1234abcd", {"a": _side("x", 0.0, 100.0)})
    (reports / "three" / "other.json").write_text(json.dumps({"schema_version": "something.else"}))
    (reports / "two" / "README.md").write_text(
        "# two\n\n- `third/joined-GGUF`:\n  - Q8_0 `Joined-Q8_0.gguf`, sha256\n    `" + "cc" * 32 + "`\n")
    join = tmp_path / "join.json"
    join.write_text(json.dumps({"schema_version": "xyntetik.runner.fidelity-join.v1", "sides": {
        "two/gold.json#a": {"repo": "third/joined-GGUF", "name": "Joined-Q8_0.gguf",
                            "sha256": "cc" * 32, "evidence": "README.md:3-5"}}}))
    roster = tmp_path / "roster.json"
    roster.write_text(json.dumps({"rows": [{"id": "r", "files": [
        {"name": "Roster-Q6_K.gguf", "repo": "rost/er-GGUF", "sha256": "bb" * 32}]}]}))
    return reports, join, roster


def _run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=120)


def _render(tmp_path):
    reports, join, roster = _fixture(tmp_path)
    out = tmp_path / "out"
    r = _run("--write", "--reports", reports, "--join", join, "--roster", roster, "--out", out)
    assert r.returncode == 0, r.stderr
    return out, (reports, join, roster)


def test_every_side_is_a_row_failures_first_and_the_unidentified_counted(tmp_path):
    out, _ = _render(tmp_path)
    md = (out / "docs" / "fidelity-index.md").read_text()
    assert "4 measured sides in 2 reports: 2 pass, 2 fail; the file of 1 is not identified" in md, md[:600]
    rows = [l for l in md.splitlines() if l.startswith("| ") and ("pass" in l or "fail" in l)]
    assert len(rows) == 4, rows
    verdicts = [("fail" if "| fail |" in l else "pass") for l in rows]
    assert verdicts == ["fail", "fail", "pass", "pass"], rows
    assert any("file not identified" in l and "score file" in l for l in rows), rows
    assert any("third/joined-GGUF" in l and "Joined-Q8_0.gguf" in l for l in rows), rows
    assert any("rost/er-GGUF" in l and "Roster-Q6_K.gguf" in l and "| pass |" in l for l in rows), rows
    assert any("pub/own-GGUF" in l and "| pass |" in l for l in rows), rows
    assert all("Pub/Model@1234abcd" in l for l in rows), rows


def test_the_site_page_carries_the_same_rows(tmp_path):
    out, _ = _render(tmp_path)
    page = (out / "site" / "pages" / "fidelity.html").read_text()
    assert page.startswith("<!--meta") and "path: /fidelity/" in page
    assert page.count("<tr class=\"fail\">") == 2 and page.count("<tr class=\"pass\">") == 2
    assert "file not identified" in page


def test_check_catches_a_page_edited_away_from_its_render(tmp_path):
    out, (reports, join, roster) = _render(tmp_path)
    md = out / "docs" / "fidelity-index.md"
    md.write_text(md.read_text().replace("| fail |", "| pass |", 1))
    r = _run("--check", "--reports", reports, "--join", join, "--roster", roster, "--out", out)
    assert r.returncode == 1 and "fidelity-index.md" in r.stderr


def test_a_join_entry_for_a_side_that_does_not_exist_is_refused(tmp_path):
    reports, join, roster = _fixture(tmp_path)
    j = json.loads(join.read_text())
    j["sides"]["gone/gold.json#a"] = {"repo": "x/y", "name": "Y.gguf"}
    join.write_text(json.dumps(j))
    r = _run("--write", "--reports", reports, "--join", join, "--roster", roster, "--out", tmp_path / "o")
    assert r.returncode != 0 and "gone/gold.json#a" in r.stderr


def test_the_committed_index_is_its_render():
    r = _run("--check")
    assert r.returncode == 0, r.stderr


def test_gold_logits_records_the_file_it_measured(tmp_path):
    spec = importlib.util.spec_from_file_location("gold_logits", ROOT / "scripts" / "gold-logits.py")
    gl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gl)
    f = tmp_path / "Some-Q4_K_M.gguf"
    f.write_bytes(b"GGUF" + bytes(range(256)) * 9)
    rec = gl.side_file(str(f), "owner/Some-GGUF")
    assert rec == {"repo": "owner/Some-GGUF", "name": "Some-Q4_K_M.gguf",
                   "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}


def test_a_roster_name_pinned_twice_identifies_nothing(tmp_path):
    """Two roster entries of one repo and file name with different sha256 pins:
    a side identified only by that name could have measured either, so it stays
    "file not identified" rather than taking the first pin."""
    reports, join, roster = _fixture(tmp_path)
    r = json.loads(roster.read_text())
    r["rows"].append({"id": "r2", "files": [
        {"name": "Roster-Q6_K.gguf", "repo": "rost/er-GGUF", "sha256": "ee" * 32}]})
    roster.write_text(json.dumps(r))
    out = tmp_path / "out"
    res = _run("--write", "--reports", reports, "--join", join, "--roster", roster, "--out", out)
    assert res.returncode == 0, res.stderr
    md = (out / "docs" / "fidelity-index.md").read_text()
    assert "rost/er-GGUF" not in md, md
    assert "file not identified (the report calls it Roster-Q6_K.gguf)" in md, md

# R7.21.2: which engine served an HTTP side, as the server says itself.

import contextlib  # noqa: E402
import http.server  # noqa: E402
import threading  # noqa: E402


def _gold_module():
    spec = importlib.util.spec_from_file_location("gold_logits", ROOT / "scripts" / "gold-logits.py")
    gl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gl)
    return gl


@contextlib.contextmanager
def _stand_in(routes, server_header):
    class H(http.server.BaseHTTPRequestHandler):
        def version_string(self):
            return server_header

        def do_GET(self):
            body = routes.get(self.path)
            self.send_response(200 if body is not None else 404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body if body is not None else {"error": "no"}).encode())

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_an_endpoint_says_which_engine_it_is():
    gl = _gold_module()
    with _stand_in({"/v1/capabilities": {"object": "runner.capabilities", "version": "1.18.0"}}, "x") as ep:
        assert gl.endpoint_engine(ep) == {"name": "runner", "version": "1.18.0", "from": "/v1/capabilities"}
    with _stand_in({"/props": {"build_info": "b10353-abcdef0"}}, "llama.cpp") as ep:
        assert gl.endpoint_engine(ep) == {"name": "llama.cpp", "version": "b10353-abcdef0", "from": "/props"}
    # a Server header is not an engine: a proxy answering 404 on both paths
    # with "Server: nginx" forwards to an engine it does not name
    with _stand_in({}, "nginx") as ep:
        assert gl.endpoint_engine(ep) == {"name": "unknown", "version": None, "from": None,
                                          "server_header": "nginx"}
    assert gl.endpoint_engine("http://127.0.0.1:9") == {"name": "unknown", "version": None, "from": None}


def test_the_index_reads_a_sides_engine(tmp_path):
    reports, join, roster = _fixture(tmp_path)
    rep = reports / "two" / "gold.json"
    d = json.loads(rep.read_text())
    d["summary"]["sides"]["a"]["engine"] = {"name": "llama.cpp", "version": "b10353-abcdef0", "from": "/props"}
    rep.write_text(json.dumps(d))
    out = tmp_path / "out"
    r = _run("--write", "--reports", reports, "--join", join, "--roster", roster, "--out", out)
    assert r.returncode == 0, r.stderr
    md = (out / "docs" / "fidelity-index.md").read_text()
    assert any("Joined-Q8_0.gguf" in l and "| llama.cpp b10353-abcdef0 |" in l for l in md.splitlines()), md



# R7.21.1: a join entry cites the lines of its own report folder that say which
# file the side scored, and the script holds the entry to them.

def _join_with(tmp_path, **entry):
    reports, join, roster = _fixture(tmp_path)
    j = json.loads(join.read_text())
    j["sides"]["two/gold.json#a"].update(entry)
    join.write_text(json.dumps(j))
    return _run("--write", "--reports", reports, "--join", join, "--roster", roster, "--out", tmp_path / "o")


def test_a_join_entry_must_cite_its_folder(tmp_path):
    r = _join_with(tmp_path, evidence=None)
    assert r.returncode != 0 and "two/gold.json#a" in r.stderr and "evidence" in r.stderr


def test_a_join_entry_must_match_the_lines_it_cites(tmp_path):
    for bad in ({"name": "Other-Q8_0.gguf"}, {"sha256": "dd" * 32}, {"repo": "else/where-GGUF"},
                {"evidence": "README.md:1-2"}, {"evidence": "MISSING.md:3"}):
        r = _join_with(tmp_path, **bad)
        assert r.returncode != 0 and "two/gold.json#a" in r.stderr, (bad, r.stderr)


def test_the_committed_join_is_held_to_its_evidence():
    # the committed join passes the same checks: --check runs them
    j = json.loads((ROOT / "docs" / "fidelity-index.json").read_text())
    assert all(e.get("evidence") for e in j["sides"].values())
    assert _run("--check").returncode == 0



def test_a_broken_probe_answer_is_unknown_and_never_aborts():
    """A probe whose Content-Length exceeds its body raises IncompleteRead from
    read(); the probe runs after the measurement, so any failure of it is
    "unknown", never an exception out of endpoint_engine."""
    gl = _gold_module()

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b'{"object":')
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        got = gl.endpoint_engine(f"http://127.0.0.1:{srv.server_address[1]}")
    finally:
        srv.shutdown()
        srv.server_close()
    assert got["name"] == "unknown" and got["version"] is None, got


def test_evidence_ties_name_and_sha_to_one_row_with_whole_tokens(tmp_path):
    """One README row names a file and its sha256 (the same line, or the lines
    a list item or table row wraps onto); the repo is a whole token in the
    cited lines. A name paired with another row's sha256, a sha256 prefix, or
    a repo or name that only contains the cited text are refused."""
    readme = ("# r\n\n- `third/joined-GGUF` at abc:\n"
              "  - Q8_0 `Joined-Q8_0.gguf`, sha256\n    `" + "c8" * 32 + "`;\n"
              "  - Q4_K_M `Joined-Q4_K_M.gguf`, sha256\n    `" + "c4" * 32 + "`.\n")
    good = {"repo": "third/joined-GGUF", "name": "Joined-Q4_K_M.gguf", "sha256": "c4" * 32,
            "evidence": "README.md:3-7"}
    cases = [({}, True),
             ({"sha256": "c8" * 32}, False),                   # the other row's sha256
             ({"sha256": "c4" * 4}, False),                    # a prefix is not a sha256
             ({"repo": "third/joined"}, False),                # a part of the repo id
             ({"name": "Joined-Q4_K_M.gg"}, False)]            # a part of the file name
    for i, (change, ok) in enumerate(cases):
        d = tmp_path / f"case{i}"
        d.mkdir()
        reports, join, roster = _fixture(d)
        (reports / "two" / "README.md").write_text(readme)
        j = json.loads(join.read_text())
        j["sides"]["two/gold.json#a"] = {**good, **change}
        join.write_text(json.dumps(j))
        r = _run("--write", "--reports", reports, "--join", join, "--roster", roster,
                 "--out", reports.parent / "o")
        assert (r.returncode == 0) == ok, (change, r.stderr[-400:])


def test_score_reports_distinguish_backends_controls_and_adapters(tmp_path):
    reports, join, roster = _fixture(tmp_path)
    rep = reports / "two" / "gold.json"
    d = json.loads(rep.read_text())
    a, b = d["summary"]["sides"].values()
    a["engine"] = dict(name="runner", backend="metal", scoring="single-row")
    a["adapter_sha256"] = "ee" * 32
    b["engine"] = dict(name="runner", backend="cpu", scoring="batched")
    rep.write_text(json.dumps(d))
    rep = reports / "one" / "gold.json"
    d = json.loads(rep.read_text())
    d["summary"]["sides"]["a"]["engine"] = dict(name="runner", backend="metal",
                                                scoring="batched, both MM paths disabled")
    rep.write_text(json.dumps(d))
    out = tmp_path / "out"
    r = _run("--write", "--reports", reports, "--join", join, "--roster", roster, "--out", out)
    assert r.returncode == 0, r.stderr
    for name in ("docs/fidelity-index.md", "site/pages/fidelity.html"):
        text = (out / name).read_text()
        assert "runner (Metal, single-row, LoRA eeeeeeee)" in text
        assert "runner (CPU, batched)" in text
        assert "runner (Metal, batched, matrix-vector only)" in text


def test_metal_gold_scores_identify_the_measured_base_file():
    rows = json.loads((ROOT / "docs/model-tiers.json").read_bytes())["rows"]
    by_id = {row["id"]: row for row in rows}
    directory = ROOT / "docs/compat-reports/metal-training"
    missing = []
    for path in directory.glob("*/gold*.json"):
        report = json.loads(path.read_bytes())
        row = by_id.get(path.parent.name)
        if row and row.get("runs_with"):
            row = by_id[row["runs_with"]["row"]]
        for side, result in report["summary"]["sides"].items():
            identity = result.get("file")
            if not identity:
                missing.append((path.name, path.parent.name, side))
            elif row:
                assert any(all(identity[field] == f[field] for field in ("repo", "name", "sha256"))
                           for f in row["files"]), (path, side)
    assert not missing, missing


def test_pooled_lower_bound_never_becomes_a_pass(tmp_path):
    reports, join, roster = _fixture(tmp_path)
    path = reports / "pool.json"
    _report(path, "pinned", {"a": _side("pooled", 0.001, 100)})
    doc = json.loads(path.read_text())
    doc["summary"].update(kl_method="pooled-top16-f64", kl_version=1,
                          kl_direction="reference||candidate", bar_eligible=False)
    path.write_text(json.dumps(doc))
    out = tmp_path / "out"
    p = _run("--write", "--reports", reports, "--join", join, "--roster", roster, "--out", out)
    assert p.returncode == 0
    md = (out / "docs" / "fidelity-index.md").read_text()
    assert "| unrated |" in md and "pooled-top16-f64" in md
    assert "2 pass, 2 fail, 1 unrated" in md
