"""Regression tests for opt-in offline quantization surgery switches:
RUNNER_NVFP4_IMATRIX=1 and RUNNER_KQUANT_REFINE=1.

Verifies:
1. Default (unset) and explicit =0 produce byte-identical outputs and preserve
   NVFP4's unweighted default contract (imatrix_weighted_type(T_NVFP4) == false).
2. RUNNER_KQUANT_REFINE=1 strictly lowers imatrix-weighted reconstruction MSE on
   Q4_K and Q5_K while preserving exact GGUF byte size and -t 1 == -t 4 determinism.
3. RUNNER_NVFP4_IMATRIX=1 activates imatrix-weighted UE4M3 block-scale selection
   on NVFP4, strictly lowers weighted MSE, preserves exact GGUF byte size and outer
   .scale companions, and keeps -t 1 == -t 4 byte-identical.
"""
import hashlib
import json
import os
import pathlib
import random
import struct
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import find_runner  # noqa: E402

T_F32 = 0
T_BF16 = 30
U32 = 4
STR = 8


def _s(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _write_gguf(path: pathlib.Path, kvs, tensors) -> pathlib.Path:
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, val in kvs:
        out += _s(k) + struct.pack("<I", vt)
        out += _s(val) if vt == STR else struct.pack("<I", val)
    meta, blobs, off = bytearray(), bytearray(), 0
    for name, dims, tt, raw in tensors:
        pad = (-off) % 32
        off += pad
        blobs += b"\0" * pad + raw
        meta += _s(name) + struct.pack("<I", len(dims))
        for d in dims:
            meta += struct.pack("<Q", d)
        meta += struct.pack("<IQ", tt, off)
        off += len(raw)
    out += meta
    out += b"\0" * ((-len(out)) % 32)
    path.write_bytes(bytes(out) + bytes(blobs))
    return path


def _write_imatrix(path: pathlib.Path, name: str, cols: int, vals) -> pathlib.Path:
    kvs = [("general.architecture", STR, "imatrix"), ("general.alignment", U32, 32)]
    tensors = [
        (f"{name}.in_sum2", [cols], T_F32, struct.pack(f"<{cols}f", *vals)),
        (f"{name}.counts", [1], T_F32, struct.pack("<f", 1.0)),
    ]
    return _write_gguf(path, kvs, tensors)


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _qerr_entry(exe: pathlib.Path, src: pathlib.Path, imx: pathlib.Path, qtype: str, out_j: pathlib.Path, env) -> dict:
    subprocess.run(
        [str(exe), "-m", str(src), "--quant-error", str(out_j), "--quant", qtype, "--imatrix", str(imx), "-t", "2"],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for line in out_j.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("tensor") == "blk.0.ffn_gate.weight":
            return row
    raise AssertionError("blk.0.ffn_gate.weight missing from --quant-error report")


def test_kquant_refine_and_nvfp4_imatrix_opt_in_and_deterministic(tmp_path):
    exe = pathlib.Path(find_runner(ROOT))
    assert exe.exists(), "build runner first"

    cols, rows = 256, 32
    rng = random.Random(20261227)
    bf16_raw = bytearray()
    for _ in range(rows * cols):
        # Heavy-tailed distribution with occasional sub-block outliers so both
        # K-quant sub-block scale/min refinement and NVFP4 weighted UE4M3 scale
        # selection have genuine room to improve weighted MSE.
        v = rng.gauss(0.0, 0.20) * (4.5 if rng.random() < 0.08 else 1.0)
        (u,) = struct.unpack("<I", struct.pack("<f", v))
        u += 0x7FFF + ((u >> 16) & 1)
        bf16_raw += struct.pack("<H", (u >> 16) & 0xFFFF)

    src_bf = _write_gguf(
        tmp_path / "src_bf16.gguf",
        [("general.architecture", STR, "llama"), ("general.alignment", U32, 32)],
        [
            ("output_norm.weight", [cols], T_F32, struct.pack(f"<{cols}f", *([1.0] * cols))),
            ("blk.0.ffn_gate.weight", [cols, rows], T_BF16, bytes(bf16_raw)),
        ],
    )
    # Skewed column importances within every 16- and 32-element sub-block.
    imp = [100.0 if (c % 16) < 4 else (10.0 if (c % 16) < 8 else 0.25) for c in range(cols)]
    imx = _write_imatrix(tmp_path / "imx.gguf", "blk.0.ffn_gate.weight", cols, imp)

    base_env = {k: v for k, v in os.environ.items() if k not in ("RUNNER_KQUANT_REFINE", "RUNNER_NVFP4_IMATRIX")}

    # 1. RUNNER_KQUANT_REFINE on Q4_K and Q5_K:
    for qtype in ("q4_k", "q5_k"):
        p_def = tmp_path / f"{qtype}_def.gguf"
        p_off = tmp_path / f"{qtype}_off.gguf"
        p_r_t1 = tmp_path / f"{qtype}_r_t1.gguf"
        p_r_t4 = tmp_path / f"{qtype}_r_t4.gguf"

        for dst, thr, extra in [
            (p_def, "2", {}),
            (p_off, "2", {"RUNNER_KQUANT_REFINE": "0"}),
            (p_r_t1, "1", {"RUNNER_KQUANT_REFINE": "1"}),
            (p_r_t4, "4", {"RUNNER_KQUANT_REFINE": "1"}),
        ]:
            subprocess.run(
                [str(exe), "-m", str(src_bf), "--quantize", str(dst), "--quant", qtype, "--imatrix", str(imx), "-t", thr],
                check=True,
                env={**base_env, **extra},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        assert _sha256(p_def) == _sha256(p_off)
        assert p_r_t1.stat().st_size == p_def.stat().st_size
        assert _sha256(p_r_t1) == _sha256(p_r_t4)
        assert _sha256(p_r_t1) != _sha256(p_def)

        e_def = _qerr_entry(exe, src_bf, imx, qtype, tmp_path / f"qe_{qtype}_def.jsonl", base_env)
        e_ref = _qerr_entry(
            exe, src_bf, imx, qtype, tmp_path / f"qe_{qtype}_ref.jsonl", {**base_env, "RUNNER_KQUANT_REFINE": "1"}
        )
        assert e_def["weighted"] is True and e_ref["weighted"] is True
        assert e_ref["types"][qtype]["error"] < e_def["types"][qtype]["error"]

    # 2. RUNNER_NVFP4_IMATRIX on NVFP4:
    nv_unw = tmp_path / "nv_unw.gguf"
    nv_def = tmp_path / "nv_def.gguf"
    nv_off = tmp_path / "nv_off.gguf"
    nv_w_t1 = tmp_path / "nv_w_t1.gguf"
    nv_w_t4 = tmp_path / "nv_w_t4.gguf"

    subprocess.run(
        [str(exe), "-m", str(src_bf), "--quantize", str(nv_unw), "--quant", "nvfp4", "-t", "2"],
        check=True,
        env=base_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for dst, thr, extra in [
        (nv_def, "2", {}),
        (nv_off, "2", {"RUNNER_NVFP4_IMATRIX": "0"}),
        (nv_w_t1, "1", {"RUNNER_NVFP4_IMATRIX": "1"}),
        (nv_w_t4, "4", {"RUNNER_NVFP4_IMATRIX": "1"}),
    ]:
        subprocess.run(
            [str(exe), "-m", str(src_bf), "--quantize", str(dst), "--quant", "nvfp4", "--imatrix", str(imx), "-t", thr],
            check=True,
            env={**base_env, **extra},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    assert _sha256(nv_def) == _sha256(nv_unw), "default NVFP4 must stay unweighted when RUNNER_NVFP4_IMATRIX is unset"
    assert _sha256(nv_off) == _sha256(nv_unw)
    assert nv_w_t1.stat().st_size == nv_def.stat().st_size
    assert _sha256(nv_w_t1) == _sha256(nv_w_t4)
    assert _sha256(nv_w_t1) != _sha256(nv_def)

    e_nv_def = _qerr_entry(exe, src_bf, imx, "nvfp4", tmp_path / "qe_nv_def.jsonl", base_env)
    e_nv_imx = _qerr_entry(
        exe, src_bf, imx, "nvfp4", tmp_path / "qe_nv_imx.jsonl", {**base_env, "RUNNER_NVFP4_IMATRIX": "1"}
    )
    assert e_nv_def["weighted"] is True and e_nv_imx["weighted"] is True
    assert e_nv_imx["types"]["nvfp4"]["bytes"] == e_nv_def["types"]["nvfp4"]["bytes"]
    assert e_nv_imx["types"]["nvfp4"]["error"] < e_nv_def["types"]["nvfp4"]["error"]
