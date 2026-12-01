"""R4.48.59: give up the least, on a CUDA host.

When every weight on the device does not fit, the expert stacks go to the host one at a time in a fixed order until
the rest fits; --cpu-moe's placement only when every stack would have to go. The order (oracle's O1): the stacks
outside the loop (its layers from the file's header) before those in it, the larger first, then the later layer,
gate_up before down. A placement with a stack on the host runs no resident step, and its fit counts no step bytes.

TEST-ONLY RUNNER_INKLING2_CUDA_TEST_FREE caps the free figure the fit reads, so the shortfalls are forced: one stack,
several, every stack. The placements are read by tensor list (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_PLACEMENT), and
--info fit and the load line say how many stacks went and why.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_tiny  # noqa: E402
from inkling2_tiny import _kvs, _tensors, _write  # noqa: E402

CTX = 512
# the tiny file: 4 layers, the loop over layers 1 and 2 (its header's loop.start / loop.end), NVFP4 stacks whose
# gate_up holds twice a down's rows. The ladder's order on it, by name:
ORDER = ["model.layers.3.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.gate_up_proj",
         "model.layers.3.mlp.experts.down_proj", "model.layers.0.mlp.experts.down_proj",
         "model.layers.2.mlp.experts.gate_up_proj", "model.layers.1.mlp.experts.gate_up_proj",
         "model.layers.2.mlp.experts.down_proj", "model.layers.1.mlp.experts.down_proj"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    assert (inkling2_tiny.N_BLOCK, inkling2_tiny.LOOP_START, inkling2_tiny.LOOP_END) == (4, 1, 3)
    d = tmp_path_factory.mktemp("ink2ladder")
    return _write(d / "tiny.gguf", _kvs(), _tensors())


def _env(**extra):
    e = dict(os.environ, RUNNER_INKLING2_CUDA="1")
    e.pop("RUNNER_INKLING2_ROUTE", None)
    for k in ("RUNNER_INKLING2_CUDA_TEST_FREE", "RUNNER_INKLING2_CUDA_TEST_PLACEMENT",
              "RUNNER_INKLING2_CUDA_TEST_HOST_VIEWS", "RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV"):
        e.pop(k, None)
    e.update({k: v for k, v in extra.items() if v is not None})
    return e


def _fit(runner_bin, model, free=None, extra_args=()):
    out = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", str(CTX), "-b", "16", "--kv", "q8",
                          *extra_args, "--info", "fit"], capture_output=True, encoding="utf-8", errors="replace",
                         env=_env(RUNNER_INKLING2_CUDA_TEST_FREE=None if free is None else str(free)), timeout=600).stdout
    if "CUDA route:" not in out:
        pytest.skip("no CUDA device here: the device fit is a CUDA host's")
    f = {}
    for k in ("dev weights", "dev small", "dev slots", "dev kept"):
        m = re.search(re.escape(k) + r"\s+[0-9.]+ GiB \((\d+) bytes", out)
        assert m, (k, out)
        f[k] = int(m.group(1))
    m = re.search(r"; (\d+) expert stacks on the host by the ladder", out)
    f["ladder"] = int(m.group(1)) if m else 0
    f["cpu-moe"] = "the expert stacks on the host (--cpu-moe)" in out
    f["whole"] = "CUDA route: every weight on the device" in out
    return f, out


def _placement(runner_bin, model, path, free=None):
    r = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", str(CTX), "-b", "16", "--kv", "q8",
                        "-p", "hello", "-n", "1", "--temp", "0"], capture_output=True, encoding="utf-8", errors="replace",
                       env=_env(RUNNER_INKLING2_CUDA_TEST_PLACEMENT=str(path),
                                RUNNER_INKLING2_CUDA_TEST_FREE=None if free is None else str(free)), timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return path.read_text().split(), r.stderr


def test_the_ladder_leaves_one_stack_then_several_in_its_order(runner_bin, tiny):
    """Short of one byte: the first stack of the order goes to the host and nothing else moves. Short of one byte
    more than that stack frees: the second too; then the third. Each placement, read by tensor list, is the whole
    placement's views less exactly those stacks; --info fit and the load line say how many and why."""
    whole, out = _fit(runner_bin, tiny)
    assert whole["whole"] and whole["ladder"] == 0, out
    w0 = whole["dev weights"]
    base0 = w0 + whole["dev small"] + whole["dev slots"] + whole["dev kept"]
    every, _ = _placement(runner_bin, tiny, tiny.parent / "place-whole.txt")
    assert all(s in every for s in ORDER), every
    one, out1 = _fit(runner_bin, tiny, free=base0 - 1)
    assert one["ladder"] == 1 and not one["cpu-moe"], out1
    assert "the ladder leaves the stacks outside the loop first, the larger first" in out1, out1
    assert "a smaller context (-c) or chunk (-b) that frees as much puts every weight on the device" in out1, out1
    assert "dev prompt    none (the ladder left some of its expert stacks on the host)" in out1, out1
    # the rest's terms with a stack on the host: no resident step, so the ladder's own small and slot bytes
    base_l = w0 + one["dev small"] + one["dev slots"] + one["dev kept"]
    freed = [0]
    for n in (1, 2, 3):
        free = base_l - freed[-1] - 1
        f, o = _fit(runner_bin, tiny, free=free)
        assert f["ladder"] == n and not f["cpu-moe"], (n, o)
        freed.append(w0 - f["dev weights"])
        views, err = _placement(runner_bin, tiny, tiny.parent / f"place-{n}.txt", free=free)
        assert views == [v for v in every if v not in ORDER[:n]], (n, views)
        assert f"{n} expert stacks stay on the host by the ladder (outside the loop first, the larger first" in err, err[-2000:]
    assert freed[1] < freed[2] < freed[3], freed


def test_the_ladder_exhausted_is_cpu_moe(runner_bin, tiny):
    """When only every stack on the host would fit, the placement is --cpu-moe's, and the fit says so (not the
    ladder's)."""
    whole, _ = _fit(runner_bin, tiny)
    cm, out_cm = _fit(runner_bin, tiny, extra_args=("--cpu-moe",))
    assert cm["cpu-moe"], out_cm
    # --cpu-moe's own terms: the room it needs exactly; every stack but the last of the order does not fit in it
    free = cm["dev weights"] + cm["dev small"] + cm["dev slots"] + cm["dev kept"]
    f, out = _fit(runner_bin, tiny, free=free)
    assert f["cpu-moe"] and f["ladder"] == 0 and f["dev weights"] == cm["dev weights"], out
    assert whole["dev weights"] > cm["dev weights"]
