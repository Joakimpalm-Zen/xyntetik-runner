"""R4.48.57: a session image this model's --resume would refuse is never written.

1.22.0 and 1.22.1 wrote an image for an inkling2_loop model (--session-out, rc 0) that --resume then refused ("this
model's KV layout (a tied-V cache, or a ring with a gap below its span) cannot be resumed"), and the server's sessions
endpoint handed one out the same way. The manual says such a model cannot be imaged. One predicate
(model_state_resumable) now decides it for every side:
- --session-out and --suspend-after refuse at the start, with the sentence --resume prints;
- the server's POST /v1/runner/sessions refuses with 409 (session_unsupported), as its prefix cache does for these
  models;
- --resume keeps refusing with that sentence.
A model whose image resumes (the house test model) is unchanged: it writes its image and resumes it.
"""

import json
import pathlib
import subprocess
import sys
import urllib.error
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "conformance"))

from harness import RunnerServer  # noqa: E402
from inkling2_tiny import _kvs, _tensors, _write  # noqa: E402

SENTENCE = ("this model's KV layout (inkling2_loop's own cache, a ring with a gap below its span, or a "
            "sparse-attention index the image does not carry) cannot be resumed")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("ink2img") / "tiny.gguf", _kvs(), _tensors())


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    out = tmp_path_factory.mktemp("plainimg") / "m.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(out)], check=True,
                   stdout=subprocess.DEVNULL)
    return out


def _run(runner_bin, *args):
    return subprocess.run([str(runner_bin), *map(str, args)], capture_output=True, encoding="utf-8",
                          errors="replace", timeout=300)


@pytest.mark.parametrize("extra", [[], ["--suspend-after", "2"]], ids=["session-out", "suspend-after"])
def test_an_image_resume_would_refuse_is_never_written(runner_bin, tiny, tmp_path, extra):
    img = tmp_path / "x.session"
    r = _run(runner_bin, "-m", tiny, "--gpu", "off", "-c", "256", "-p", "hello there", "-n", "6", "--temp", "0",
             "--ignore-eos", "--session-out", img, *extra)
    assert r.returncode == 1, (r.returncode, r.stderr[-1500:])
    assert SENTENCE in r.stderr, r.stderr[-1500:]
    assert not img.exists(), "an image --resume refuses was written"


def test_the_test_only_writer_changes_only_the_save(runner_bin, tiny, tmp_path, monkeypatch):
    """TEST-ONLY RUNNER_TEST_SESSION_WRITE_UNRESUMABLE=1 changes only whether the save writes: the image it writes (as
    1.22.0 and 1.22.1 did) is one --resume refuses, with the switch set and without it."""
    img = tmp_path / "legacy.session"
    monkeypatch.setenv("RUNNER_TEST_SESSION_WRITE_UNRESUMABLE", "1")
    r = _run(runner_bin, "-m", tiny, "--gpu", "off", "-c", "256", "-p", "hello there", "-n", "6", "--temp", "0",
             "--ignore-eos", "--session-out", img, "--suspend-after", "2")
    assert r.returncode == 0 and img.exists(), r.stderr[-1500:]
    for switch in ("1", None):
        if switch is None:
            monkeypatch.delenv("RUNNER_TEST_SESSION_WRITE_UNRESUMABLE")
        res = _run(runner_bin, "-m", tiny, "--gpu", "off", "--resume", img)
        assert res.returncode == 1 and SENTENCE in res.stderr, (switch, res.returncode, res.stderr[-1500:])


def test_an_image_that_resumes_is_still_written(runner_bin, plain, tmp_path):
    img = tmp_path / "ok.session"
    r = _run(runner_bin, "-m", plain, "--gpu", "off", "-c", "256", "-p", "hello there", "-n", "6", "--temp", "0",
             "--ignore-eos", "--session-out", img, "--suspend-after", "2")
    assert r.returncode == 0 and img.exists(), r.stderr[-1500:]
    r2 = _run(runner_bin, "-m", plain, "--gpu", "off", "--resume", img)
    assert r2.returncode == 0, r2.stderr[-1500:]


def _post(srv, path, body):
    req = urllib.request.Request(srv.base_url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_the_server_hands_out_no_image_its_resume_refuses(runner_bin, tiny, tmp_path):
    with RunnerServer(str(runner_bin), tiny, ctx=256,
                      extra_args=["--gpu", "off", "-t", "2", "--sessions", str(tmp_path / "s")]) as srv:
        code, a = _post(srv, "/v1/runner/sessions", {"prompt": "hello there", "max_tokens": 8, "suspend_after": 2,
                                                     "temperature": 0, "ignore_eos": True})
        assert code == 409, (code, a)
        assert a["error"]["code"] == "session_unsupported" and SENTENCE in a["error"]["message"], a
    assert not list((tmp_path / "s").glob("*.session")) if (tmp_path / "s").exists() else True
