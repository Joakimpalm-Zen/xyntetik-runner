"""Architecture admission is an allowlist (RNR-004).

Tensor-name compatibility is not proof of mathematical compatibility, so an
unknown `general.architecture` must be refused rather than run through
llama-style math (which would emit plausible but silently wrong output). The
only escape is an explicit, clearly-labelled opt-in.
"""
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _make_model(path, arch):
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py", "--arch", arch, str(path)],
        check=True, cwd=ROOT,
    )


def test_unknown_arch_is_refused(runner_bin, tmp_path):
    model = tmp_path / "mystery.gguf"
    _make_model(model, "mystery")
    proc = subprocess.run(
        [runner_bin, "-m", model, "-p", "hi", "-n", "1", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
    )
    assert proc.returncode != 0, "an unknown architecture must not load by default"
    err = proc.stderr.decode(errors="replace")
    assert "unsupported architecture 'mystery'" in err
    assert "refusing" in err


def test_opt_in_bypasses_admission_with_a_loud_warning(runner_bin, tmp_path):
    model = tmp_path / "mystery.gguf"
    _make_model(model, "mystery")
    proc = subprocess.run(
        [runner_bin, "-m", model, "-p", "hi", "-n", "1", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
        env={**__import__("os").environ, "RUNNER_ALLOW_UNKNOWN_ARCH": "1"},
    )
    # The opt-in gets past admission (the "mystery.*" geometry keys exist, so it
    # actually loads and runs); what matters is the refusal is gone and the
    # warning is unmistakable.
    err = proc.stderr.decode(errors="replace")
    assert "is UNSUPPORTED" in err
    assert "silently wrong" in err
    assert "refusing" not in err


def test_a_rotated_basis_file_is_refused(runner_bin, tmp_path):
    """Prism ML's ternary Bonsai files declare a Hadamard-rotated weight
    basis (prism.hadamard.*) on an admitted architecture and, for the Q2_0
    packing, an ordinary type. Without the runtime rotation the file loaded
    and answered with garbage at exit 0 (Ternary-Bonsai-2-2B-Q2_0.gguf,
    2026-10-29); the declaration must refuse the file, naming why."""
    model = tmp_path / "rotated.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py",
                    "--arch", "llama", "--prism-hadamard", str(model)],
                   check=True, cwd=ROOT)
    proc = subprocess.run(
        [runner_bin, "-m", model, "-p", "hi", "-n", "1", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
    )
    assert proc.returncode != 0, "a rotated-basis file must not load"
    err = proc.stderr.decode(errors="replace")
    assert "Hadamard-rotated basis" in err and "prism.hadamard." in err
    assert "refused" in err
    assert proc.stdout == b"", "nothing may be generated before the refusal"


def test_known_arch_still_loads(runner_bin, tmp_path):
    model = tmp_path / "llama.gguf"
    _make_model(model, "llama")
    proc = subprocess.run(
        [runner_bin, "-m", model, "-p", "hi", "-n", "1", "--gpu", "off", "--temp", "0"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")


# ---------------------------------------------------------------- gate audit
#
# The golden pass of 2026-09-07 found the runner numerically wrong on
# `stablelm`: it normalises with LayerNorm and the runner was applying
# RMSNorm, and its `stablelm2` pre-tokenizer had no row so a third of the
# corpus tokenized differently. Neither defect was exotic. Both would have
# been caught on the first day by the checks this repository already runs.
#
# They survived because `stablelm` was named in the admission allowlist and
# in the README's architecture table while having NO row in
# tests/compatibility/models.json. No pinned file means no tokenizer
# differential, no greedy reference, no device identity check: the
# architecture was claimed and never gated.
#
# This test makes that structural gap visible instead of leaving it to be
# rediscovered. An architecture the runner admits either has a manifest row
# or is listed below with the reason it does not.

# Architectures admitted by name but deliberately not pinned, each with the
# reason. Shrinking this list is the work; adding to it needs a reason that
# survives being read out loud.
ARCH_GATE_EXEMPTIONS = {
    # Experimental admission (R4.26.1). The toy fixture test-qwen4exp.gguf
    # exercises the loader and the CPU forward in `make test`; the pinned
    # real file (83 GB, two parts) is admitted to the manifest with the
    # anchor runs in R4.26.3, and this entry goes with it.
    "qwen4exp": "experimental; fixture-gated only until the R4.26.3 anchor",
    # Inkling 2 Mini (R4.48.6). The tiny file tests/test_inkling2_hardening.py writes exercises the loader and the
    # engine in `make test`; the real files' rows (the exact NVFP4 file and UD-Q4_K_XL) join the manifest with their
    # tier-smoke pins in the same item, and this entry goes with them.
    "inkling2_loop": "admission in progress (R4.48.6); fixture-gated by tests/test_inkling2_hardening.py until its pins",
    # Kimi-K3.1-Pro ("kimi", KDA + Gated DSA + 896-expert LatentMoE + embedded DSpark). Fixture-gated against an
    # independent float64 PyTorch reference by tests/test_kimi_reference.py and tests/test_kimi.c while the 25-shard
    # selective Q6_K/IQ3_XXS/DSpark release is finalized for pinning.
    "kimi": "admission in progress; fixture-gated by tests/test_kimi_reference.py and tests/test_kimi.c until its 25-shard release pin",
}

# Architectures that LOAD before their admission (arch.h's pending column): --caps lists them apart, under
# architectures_pending, and no count, support row or coverage disposition claims them. Each names the gate that
# holds it meanwhile; its admission moves it out of here and into the manifest.
ARCH_PENDING = {}


def _admitted_architectures(runner_bin):
    """What model_load admits, as the binary publishes it (--caps lists the
    admitted rows of src/arch.h)."""
    import json
    p = subprocess.run([runner_bin, "--caps"], cwd=ROOT, capture_output=True, timeout=20)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    return json.loads(p.stdout)["architectures"]


def test_olmo2_is_admitted_after_the_publisher_reference_gate(runner_bin):
    import json
    p = subprocess.run([runner_bin, "--caps"], cwd=ROOT, capture_output=True, timeout=20)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    caps = json.loads(p.stdout)
    assert "olmo2" in caps["architectures"], caps["architectures"]
    assert "olmo2" not in {a["name"] for a in caps["architectures_pending"]}


def _manifest_architectures():
    import json
    man = json.loads((ROOT / "tests/compatibility/models.json").read_text())
    return {row["architecture"] for row in man["models"]}


def test_every_admitted_architecture_is_gated_or_named_as_ungated(runner_bin):
    """No architecture is claimed in silence.

    Either a pinned file exercises it, or it appears in ARCH_GATE_EXEMPTIONS
    with the reason. A new architecture added to the admitted rows of src/arch.h
    without either fails here, which is the check `stablelm` never had.
    """
    admitted = _admitted_architectures(runner_bin)
    gated = _manifest_architectures()
    unaccounted = [a for a in admitted
                   if a not in gated and a not in ARCH_GATE_EXEMPTIONS]
    assert not unaccounted, (
        "these architectures are admitted (a row of src/arch.h) but have "
        "no row in tests/compatibility/models.json and no entry in "
        "ARCH_GATE_EXEMPTIONS: " + ", ".join(unaccounted) + ". Pin a file for "
        "each, or add it to the exemption map with the reason it is safe.")


def test_every_pending_architecture_is_named_with_its_gate(runner_bin):
    """A family that loads before its admission is listed apart, never in the admitted list, and each is named
    here with the gate that holds it."""
    import json
    p = subprocess.run([runner_bin, "--caps"], cwd=ROOT, capture_output=True, timeout=20)
    caps = json.loads(p.stdout)
    pending = {a["name"] for a in caps["architectures_pending"]}
    assert pending == set(ARCH_PENDING), (sorted(pending), sorted(ARCH_PENDING))
    assert not pending & set(caps["architectures"]), pending & set(caps["architectures"])
    assert not pending & _manifest_architectures(), "a pinned file means it is admitted: move it out of pending"
    assert all(a["why"] for a in caps["architectures_pending"]), caps["architectures_pending"]


def test_exemption_list_does_not_outlive_its_reason():
    """An exemption for an architecture that later got a pinned file is stale."""
    gated = _manifest_architectures()
    stale = sorted(gated & set(ARCH_GATE_EXEMPTIONS))
    assert not stale, (
        "these architectures now have a manifest row, so their entry in "
        "ARCH_GATE_EXEMPTIONS is stale and should be deleted: "
        + ", ".join(stale))


# Architecture names no published file declares, removed from src/arch.h
# (R4.39.10, R4.39.13). Each was read on the Hub on 2026-11-14: of the 500
# most-downloaded GGUF repositories matching the name, none declares it, and
# llama.cpp has no such architecture either. SmolLM2 and Mistral v0.1 to v0.3
# convert to "llama", which they always ran as.
RETIRED_ARCH_NAMES = {
    "mistral": "0 of 500 Mistral GGUF repos (441 llama, 35 mistral3, 12 mistral4, 6 mistral-large4)",
    "smollm": "0 of 500 SmolLM GGUF repos (426 llama, 70 smollm3)",
}


@pytest.mark.parametrize("arch", sorted(RETIRED_ARCH_NAMES))
def test_a_retired_architecture_name_is_refused(runner_bin, tmp_path, arch):
    assert arch not in _admitted_architectures(runner_bin), RETIRED_ARCH_NAMES[arch]
    model = tmp_path / f"{arch}.gguf"
    _make_model(model, arch)
    proc = subprocess.run(
        [runner_bin, "-m", model, "-p", "hi", "-n", "1", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
    )
    assert proc.returncode != 0, f"{arch}: {RETIRED_ARCH_NAMES[arch]}"
    assert f"unsupported architecture '{arch}'" in proc.stderr.decode(errors="replace")


def _tensor_core_trusted_architectures():
    """The names cuda.c's tensor-core prefill trusts outright (tc_default_takes)."""
    import re
    src = (ROOT / "src" / "cuda.c").read_text(encoding="utf-8")
    m = re.search(r"static const char \*archs\[\] = \{(.*?)\};", src, re.S)
    assert m, "the trusted-architecture list moved: update this reader"
    return re.findall(r'"([^"]+)"', m.group(1))


def test_every_tensor_core_trusted_architecture_is_admitted(runner_bin):
    """A route list keyed on a name the loader refuses is dead: no model can
    ever carry it. "mistral" and "smollm" sat in this list for that reason."""
    trusted = _tensor_core_trusted_architectures()
    assert len(trusted) > 5, trusted
    dead = sorted(set(trusted) - set(_admitted_architectures(runner_bin)))
    assert not dead, f"trusted for the tensor cores but not admitted: {dead}"


def test_every_exemption_names_an_admitted_architecture(runner_bin):
    """An exemption for an architecture the loader no longer admits is stale."""
    gone = sorted(set(ARCH_GATE_EXEMPTIONS) - set(_admitted_architectures(runner_bin)))
    assert not gone, f"exempted but not admitted, so the entry should go: {gone}"
