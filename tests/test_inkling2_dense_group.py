"""One-position attention keeps its rows when the independent products share a launch."""
import os
import re
import subprocess

import pytest

from inkling2_tiny import _kvs, _tensors, _write


@pytest.mark.parametrize("kv", ["f32", "q8"])
def test_dense_group_matches_solo(runner_bin, tmp_path, kv):
    model = _write(tmp_path / "dense-bf16.gguf", _kvs(ctx=512), _tensors(dense="bf16"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_INKLING2_")}
    env.update(RUNNER_INKLING2_CUDA="1", RUNNER_INKLING2_CUDA_TEST_DENSE_COUNTS="1")

    def run(tag, extra):
        rows = tmp_path / f"{tag}.f32"
        result = subprocess.run(
            [str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", "512", "-b", "8",
             "--kv", kv, "-t", "2", "-p", "the river bends west below the mill. " * 8,
             "-n", "16", "--temp", "0", "--no-tray"],
            env={**env, **extra, "RUNNER_INKLING2_ROWS": str(rows)},
            capture_output=True, timeout=600,
        )
        assert result.returncode == 0, result.stderr[-2500:]
        return result, rows

    # R4.48.64.22.6: grouping is on by default; "0" turns it off and says so once at load
    grouped, grouped_rows = run("grouped", {})
    if b"the weights on CUDA" not in grouped.stderr:
        pytest.skip("CUDA device unavailable for grouped attention products")
    solo, solo_rows = run("solo", {"RUNNER_INKLING2_CUDA_DENSE_GROUP": "0"})
    notice = b"RUNNER_INKLING2_CUDA_DENSE_GROUP=0: independent decode projections not grouped"
    assert notice in solo.stderr
    assert notice not in grouped.stderr
    pattern = rb"attention dense applications (\d+), grouped (\d+), launches (\d+)"
    counts = [re.findall(pattern, result.stderr) for result in (grouped, solo)]
    assert all(len(entry) == 1 for entry in counts), (grouped.stderr, solo.stderr)
    (apps, groups, launches), (solo_apps, solo_groups, solo_launches) = [
        tuple(map(int, entry[0])) for entry in counts
    ]
    assert apps == solo_apps and apps > 0
    assert (groups, launches) == (apps, 2 * apps)
    assert (solo_groups, solo_launches) == (0, 6 * apps)
    assert grouped_rows.stat().st_size >= 264 * 4 * 16
    assert grouped_rows.read_bytes() == solo_rows.read_bytes()
    assert grouped.stdout == solo.stdout
