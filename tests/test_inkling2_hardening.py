"""R4.48.6: the inkling2_loop loader refuses a malformed file with a sentence, as the other loaders do.

A tiny but complete inkling2_loop GGUF is written here (4 layers, a loop of 3 passes over layers 1 and 2, NVFP4 expert
stacks with their per-expert .scale, every small tensor F32, a byte-level vocabulary so the tokenizer loads). It must
load and answer; then each damaged copy must be refused, naming what is wrong:
  - the tensor data cut short (the GGUF reader refuses it before the loader sees a tensor);
  - a .scale with the wrong number of values;
  - a loop key missing;
  - an NVFP4 expert stack without its .scale;
  - an NVFP4 tensor where the loader takes only a float or a dequantizable type (a dense one).
R4.48.58: each integer the header declares is range-checked where it is read, so a value outside its range is refused
by name before any size is computed from it (the fuzzer's find was 2 * expert_feed_forward_length overflowing an int).
"""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling2_tiny import *  # noqa: E402,F401,F403  (the tiny file's constants, for the tests that import this module)
from inkling2_tiny import ARR, E, I32, N_BLOCK, U32, VOCAB, _kvs, _tensors, _write  # noqa: E402

A = "inkling2_loop."
INT_MAX = 2**31 - 1


def _run(runner_bin, model, *args):
    return subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "off", "-t", "2", "-c", "64", *args],
                          capture_output=True, text=True, errors="replace", timeout=600)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("inkling2")
    return d, _write(d / "tiny.gguf", _kvs(), _tensors())


def test_the_tiny_file_loads_and_answers(runner_bin, tiny):
    _, good = tiny
    r = _run(runner_bin, good, "-p", "hello", "-n", "3", "--temp", "0")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "inkling2_loop: 4 layers, 8 applications" in r.stderr


def test_the_load_line_prints_the_requested_thread_count(runner_bin, tiny):
    """R4.48.18: CLI load line prints the thread count the forward will use (model_inkling2_threads), not 0."""
    _, good = tiny
    r = _run(runner_bin, good, "-p", "hello", "-n", "1", "--temp", "0")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "| 2 threads |" in r.stderr, r.stderr[-2000:]


@pytest.mark.parametrize("case,make,sentence", [
    ("truncated", lambda d: _write(d / "cut.gguf", _kvs(), _tensors(), cut=4096), "a truncated or incomplete download"),
    ("scale shape", lambda d: _write(d / "scale.gguf", _kvs(), _tensors(scale_len=E - 1)), "must be F32 with 4 values"),
    ("loop key", lambda d: _write(d / "loop.gguf", _kvs(drop="inkling2_loop.loop.count"), _tensors()), "loop.count"),
    ("nvfp4 without scale", lambda d: _write(d / "noscale.gguf", _kvs(), _tensors(no_scale_layer=2)),
     "is NVFP4 but the file has no blk.2.ffn_down_exps.scale"),
    ("nvfp4 dense", lambda d: _write(d / "dense.gguf", _kvs(), _tensors(dense_nvfp4=True)),
     "blk.0.attn_q.weight is type 40, which this loader does not decode"),
    ("used > expert", lambda d: _write(d / "used_high.gguf", _kvs(used=E + 1), _tensors()),
     f"expert_used_count {E + 1} is outside 1..{E}"),
    ("used == 0", lambda d: _write(d / "used_zero.gguf", _kvs(used=0), _tensors()),
     f"expert_used_count 0 is outside 1..{E}"),
])
def test_a_malformed_file_is_refused_with_a_sentence(runner_bin, tiny, case, make, sentence):
    d, _ = tiny
    bad = make(d)
    r = _run(runner_bin, bad, "-p", "hello", "-n", "1")
    assert r.returncode != 0, (case, r.stderr[-1000:])
    assert sentence in r.stderr, (case, r.stderr[-1500:])


def _kvs_with(changes):
    """The tiny file's metadata with some keys' (type, value) replaced; every key named must be in the file."""
    kv = _kvs()
    assert set(changes) <= {k for k, _, _ in kv}, set(changes) - {k for k, _, _ in kv}
    return [(k, *changes[k]) if k in changes else (k, t, v) for k, t, v in kv]


@pytest.mark.parametrize("case,changes,sentence", [
    # the fuzzer's find: 2 * ff overflowed an int in the expert stacks' check
    ("ff past the cap", {A + "expert_feed_forward_length": (U32, 2097152064)},
     "expert_feed_forward_length 2097152064 is outside 1..16384"),
    # a U32 past INT_MAX was narrowed to a negative int (-8192 here): the file loaded
    ("u32 past INT_MAX", {A + "attention.log_scale_floor": (U32, 2**32 - 8192)},
     f"{A}attention.log_scale_floor is {2**32 - 8192}, outside 0..{INT_MAX}"),
    # a negative I32 was taken as a negative size: the file loaded and its forward failed
    ("negative i32", {A + "attention.sliding_window": (I32, -1)},
     f"{A}attention.sliding_window is -1, outside 0..{INT_MAX}"),
    # (passes - 1) * (end - start) overflowed an int, the count of applications wrapped under its cap, and the
    # schedule was written past its end: the load crashed
    ("loop passes past the cap", {A + "loop.count": (U32, INT_MAX)}, f"{INT_MAX} loop passes (at most 256)"),
    # passes under their own cap whose applications are not: the count, in 64 bits, is refused before any write
    ("applications past the cap", {A + "loop.count": (U32, 256)}, f"{4 + 255 * 2} applications (at most 256)"),
    ("hidden 0", {A + "embedding_length": (U32, 0)}, "embedding_length 0 is outside 1..16384"),
    ("hidden past the cap", {A + "embedding_length": (U32, 16385)}, "embedding_length 16385 is outside 1..16384"),
    ("ff 0", {A + "expert_feed_forward_length": (U32, 0)}, "expert_feed_forward_length 0 is outside 1..16384"),
    ("vocab past the cap", {A + "vocab_size": (U32, 2**21 + 1)}, f"vocab_size {2**21 + 1} is outside 1..{2**21}"),
    ("unpadded past vocab", {A + "vocab_size_unpadded": (U32, VOCAB + 1)},
     f"vocab_size_unpadded {VOCAB + 1} is outside 1..{VOCAB} (vocab_size)"),
    ("window 0", {A + "attention.sliding_window": (U32, 0)}, f"attention.sliding_window 0 is outside 1..{2**20}"),
    ("extent past the cap", {A + "attention.relative_extent": (U32, 2**20 + 1)},
     f"attention.relative_extent {2**20 + 1} is outside 1..{2**20}"),
    ("conv taps past the cap", {A + "shortconv.l_cache": (U32, 65)}, "shortconv.l_cache 65 is outside 1..64"),
    ("log floor 0", {A + "attention.log_scale_floor": (U32, 0)}, f"attention.log_scale_floor 0 is outside 1..{INT_MAX}"),
    ("experts past the cap", {A + "expert_count": (U32, 4097)}, "expert_count 4097 is outside 1..4096"),
    ("gate rank 0", {A + "loop.gate_rank": (U32, 0)}, "loop.gate_rank 0 is outside 1..16384"),
    ("head count 0", {A + "attention.head_count": (ARR, (I32, [0] * N_BLOCK))},
     "layer 0's attention.head_count 0 is outside 1..1024"),
    ("negative kv heads", {A + "attention.head_count_kv": (ARR, (I32, [-1] * N_BLOCK))},
     "layer 0's attention.head_count_kv -1 is outside 1..1024"),
])
def test_a_header_value_out_of_range_is_refused_by_name(runner_bin, tiny, case, changes, sentence):
    d, _ = tiny
    bad = _write(d / f"range-{case.replace(' ', '-')}.gguf", _kvs_with(changes), _tensors())
    r = _run(runner_bin, bad, "-p", "hello", "-n", "1")
    assert r.returncode == 1, (case, r.returncode, r.stderr[-1000:])
    assert sentence in r.stderr, (case, r.stderr[-1500:])


def test_the_fuzz_find_is_refused_by_name(runner_bin):
    """The fuzzer's input itself, committed as a seed of the inkling_open fuzzer (which stops on it under UBSan before
    the fix): a normal build refused it only because the stack it then looked for is missing; now its
    expert_feed_forward_length is refused first."""
    seed = Path(__file__).resolve().parent / "fuzz" / "corpus" / "inkling_open" / "ff-overflow-c7527f22.gguf"
    r = _run(runner_bin, seed, "-p", "hello", "-n", "1")
    assert r.returncode == 1, (r.returncode, r.stderr[-1000:])
    assert "expert_feed_forward_length 2097152064 is outside 1..16384" in r.stderr, r.stderr[-1500:]


def test_the_expert_cache_line_is_a_budget_capped_at_every_expert_decoded(runner_bin, tiny):
    """R4.48.17: the expert cache holds at most every expert decoded (the tiny file's: 4 blocks x 4 experts x (2 x 64 x
    64 + 64 x 64) floats, 786432 bytes), so --info fit and the load line print the budget capped there, not the
    4 GiB default as a size; fit's total counts the capped figure."""
    import os
    import re
    _, good = tiny
    # the expert cache is the reference route's (R4.48.15/19: the fast route keeps none, tests/test_inkling2_fast.py)
    env = dict(os.environ, RUNNER_INKLING2_ROUTE="reference")
    r = subprocess.run([str(runner_bin), "-m", str(good), "--info", "fit", "-c", "64", "--gpu", "off"],
                       capture_output=True, text=True, errors="replace", timeout=300, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "expert cache  up to 0.00 GiB (the budget, RUNNER_INKLING2_EXPERT_CACHE)" in r.stdout, r.stdout
    total = re.search(r"total\s+([0-9.]+) GiB", r.stdout)
    assert total and float(total.group(1)) < 0.01, r.stdout
    r = subprocess.run([str(runner_bin), "-m", str(good), "--gpu", "off", "-t", "2", "-c", "64", "-p", "hello", "-n", "1",
                        "--temp", "0"], capture_output=True, text=True, errors="replace", timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "expert cache up to 0.00 GiB (the budget, RUNNER_INKLING2_EXPERT_CACHE)" in r.stderr, r.stderr[-2000:]


def test_score_keep_all_matches_solo_and_rows_dump(runner_bin, tiny):
    """--score (keep_all) and RUNNER_INKLING2_ROWS still compute and emit every row identically to -b 1."""
    import json
    import os
    d, good = tiny
    prompt = "hello world, inkling2_loop score check!"
    r_batched = _run(runner_bin, good, "--score", "1", "-b", "8", "-p", prompt)
    assert r_batched.returncode == 0, r_batched.stderr[-2000:]
    r_solo = _run(runner_bin, good, "--score", "1", "-b", "1", "-p", prompt)
    assert r_solo.returncode == 0, r_solo.stderr[-2000:]
    j_batched = json.loads(r_batched.stdout)
    j_solo = json.loads(r_solo.stdout)
    assert j_batched["logprobs"] == j_solo["logprobs"]
    assert j_batched["top1"] == j_solo["top1"]
    assert j_batched["top"] == j_solo["top"]
    rows_file = d / "rows.f32"
    env = dict(os.environ, RUNNER_INKLING2_ROWS=str(rows_file))
    r_dump = subprocess.run([str(runner_bin), "-m", str(good), "--gpu", "off", "-t", "2", "-c", "64",
                             "-b", "8", "--score", "1", "-p", prompt],
                            capture_output=True, text=True, errors="replace", timeout=600, env=env)
    assert r_dump.returncode == 0, r_dump.stderr[-2000:]
    assert rows_file.exists() and rows_file.stat().st_size == len(j_batched["logprobs"]) * VUSED * 4
    r_gen = subprocess.run([str(runner_bin), "-m", str(good), "--gpu", "off", "-t", "2", "-c", "64",
                            "-b", "8", "-p", prompt, "-n", "1", "--temp", "0"],
                           capture_output=True, text=True, errors="replace", timeout=600)
    assert r_gen.returncode == 0, r_gen.stderr[-2000:]
    r_gen_dump = subprocess.run([str(runner_bin), "-m", str(good), "--gpu", "off", "-t", "2", "-c", "64",
                                 "-b", "8", "-p", prompt, "-n", "1", "--temp", "0"],
                                capture_output=True, text=True, errors="replace", timeout=600, env=env)
    assert r_gen_dump.returncode == 0, r_gen_dump.stderr[-2000:]
    assert r_gen.stdout == r_gen_dump.stdout


def test_default_batch_256_in_fit_and_score_split(runner_bin, tiny):
    """Default chunk is 256 (clamped to -c) in --info fit, and --score on >256 tokens matches at -b 256 and -b 1."""
    import json
    import re
    _, good = tiny
    r_384 = subprocess.run([str(runner_bin), "-m", str(good), "--info", "fit", "-c", "384", "--gpu", "off"],
                           capture_output=True, text=True, errors="replace", timeout=300)
    assert r_384.returncode == 0, r_384.stdout + r_384.stderr
    assert re.search(r"context\s+384\b.*batch 256\b", r_384.stdout), r_384.stdout
    r_128 = subprocess.run([str(runner_bin), "-m", str(good), "--info", "fit", "-c", "128", "--gpu", "off"],
                           capture_output=True, text=True, errors="replace", timeout=300)
    assert r_128.returncode == 0, r_128.stdout + r_128.stderr
    assert re.search(r"context\s+128\b.*batch 128\b", r_128.stdout), r_128.stdout

    prompt = "abcdefg " * 35  # 280 ASCII bytes -> 280 tokens in byte-level vocab, > 256 chunk boundary
    r_256 = subprocess.run([str(runner_bin), "-m", str(good), "--gpu", "off", "-t", "2", "-c", "384",
                            "-b", "256", "--score", "1", "-p", prompt],
                           capture_output=True, text=True, errors="replace", timeout=600)
    assert r_256.returncode == 0, r_256.stderr[-2000:]
    r_1 = subprocess.run([str(runner_bin), "-m", str(good), "--gpu", "off", "-t", "2", "-c", "384",
                          "-b", "1", "--score", "1", "-p", prompt],
                         capture_output=True, text=True, errors="replace", timeout=600)
    assert r_1.returncode == 0, r_1.stderr[-2000:]
    j_256 = json.loads(r_256.stdout)
    j_1 = json.loads(r_1.stdout)
    assert len(j_256["logprobs"]) > 256, len(j_256["logprobs"])
    assert j_256["logprobs"] == j_1["logprobs"]
    assert j_256["top1"] == j_1["top1"]
    assert j_256["top"] == j_1["top"]
