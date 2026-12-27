"""Regression tests for opt-in offline quantization surgery switches:
RUNNER_NVFP4_IMATRIX=1 and RUNNER_KQUANT_REFINE=1.

Verifies:
1. Default (unset) and explicit =0 produce byte-identical outputs and preserve
   NVFP4's unweighted default contract (imatrix_weighted_type(T_NVFP4) == false).
2. RUNNER_KQUANT_REFINE=1 strictly lowers imatrix-weighted reconstruction MSE on
   Q4_K and Q5_K while preserving exact GGUF byte size and -t 1 == -t 4 determinism.
3. RUNNER_NVFP4_IMATRIX=1 activates imatrix-weighted UE4M3 block-scale selection
   on NVFP4, strictly lowers weighted MSE (including sparse zero-weight imatrix
   columns), preserves exact GGUF byte size and outer .scale companions, and keeps
   -t 1 == -t 4 byte-identical.
4. Provenance sidecars (.quant.json, .derive.json, and derive model cards) record
   active kquant_refine and nvfp4_imatrix controls.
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

    # 3. Provenance sidecars (.quant.json) record enabled controls only when active:
    q4_def_rec = json.loads(pathlib.Path(str(tmp_path / "q4_k_def.gguf") + ".quant.json").read_text(encoding="utf-8"))
    q4_ref_rec = json.loads(pathlib.Path(str(tmp_path / "q4_k_r_t1.gguf") + ".quant.json").read_text(encoding="utf-8"))
    nv_def_rec = json.loads(pathlib.Path(str(nv_def) + ".quant.json").read_text(encoding="utf-8"))
    nv_imx_rec = json.loads(pathlib.Path(str(nv_w_t1) + ".quant.json").read_text(encoding="utf-8"))
    assert "kquant_refine" not in q4_def_rec and "nvfp4_imatrix" not in q4_def_rec
    assert q4_ref_rec.get("kquant_refine") is True and "nvfp4_imatrix" not in q4_ref_rec
    assert "nvfp4_imatrix" not in nv_def_rec
    assert nv_imx_rec.get("nvfp4_imatrix") is True

    # 4. Sparse zero-weight imatrix columns ([0.01, 0, ..., 0] per 16-col sub-block) and
    #    multi-tensor Q4_K / Q5_K objective monotonicity (0 regressions across 64 distinct tensors):
    nt_multi = 64
    m_tensors = [("output_norm.weight", [cols], T_F32, struct.pack(f"<{cols}f", *([1.0] * cols)))]
    im_sparse = []
    im_skew = []
    sparse_w = [0.01 if (c % 16) == 0 else 0.0 for c in range(cols)]
    for seed in range(nt_multi):
        rs = random.Random(1000 + seed)
        tname = f"blk.{seed}.ffn_gate.weight"
        vals = [rs.gauss(0.0, 0.20) * (4.5 if rs.random() < 0.08 else 1.0) for _ in range(2 * cols)]
        m_tensors.append((tname, [cols, 2], T_F32, struct.pack(f"<{len(vals)}f", *vals)))
        im_sparse.extend(
            [
                (f"{tname}.in_sum2", [cols], T_F32, struct.pack(f"<{cols}f", *sparse_w)),
                (f"{tname}.counts", [1], T_F32, struct.pack("<f", 1.0)),
            ]
        )
        im_skew.extend(
            [
                (f"{tname}.in_sum2", [cols], T_F32, struct.pack(f"<{cols}f", *imp)),
                (f"{tname}.counts", [1], T_F32, struct.pack("<f", 1.0)),
            ]
        )

    src_m = _write_gguf(
        tmp_path / "multi.gguf",
        [("general.architecture", STR, "llama"), ("general.alignment", U32, 32)],
        m_tensors,
    )
    imx_sparse = _write_gguf(
        tmp_path / "imx_sparse.gguf",
        [("general.architecture", STR, "imatrix"), ("general.alignment", U32, 32)],
        im_sparse,
    )
    imx_skew = _write_gguf(
        tmp_path / "imx_skew.gguf",
        [("general.architecture", STR, "imatrix"), ("general.alignment", U32, 32)],
        im_skew,
    )

    def _all_errors(imx_p, qt, extra_env):
        out_p = tmp_path / f"multi_{qt}_{len(extra_env)}.jsonl"
        subprocess.run(
            [str(exe), "-m", str(src_m), "--quant-error", str(out_p), "--quant", qt, "--imatrix", str(imx_p), "-t", "2"],
            check=True,
            env={**base_env, **extra_env},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return {
            r["tensor"]: r["types"][qt]["error"]
            for r in (json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines())
            if "tensor" in r
        }

    nv0 = _all_errors(imx_sparse, "nvfp4", {})
    nv1 = _all_errors(imx_sparse, "nvfp4", {"RUNNER_NVFP4_IMATRIX": "1"})
    assert len(nv1) == nt_multi
    assert all(nv1[k] <= nv0[k] + 1e-15 for k in nv0), "RUNNER_NVFP4_IMATRIX=1 must never worsen sparse-weight MSE"
    assert sum(nv1.values()) < sum(nv0.values())

    for qt in ("q4_k", "q5_k"):
        k0 = _all_errors(imx_skew, qt, {})
        k1 = _all_errors(imx_skew, qt, {"RUNNER_KQUANT_REFINE": "1"})
        assert len(k1) == nt_multi
        assert all(k1[k] <= k0[k] + 1e-15 for k in k0), f"RUNNER_KQUANT_REFINE=1 regressed tensor on {qt}"
        assert sum(k1.values()) < sum(k0.values())

    # 5. runner derive provenance (.derive.json and .README.md) records active writer switches:
    tiny = tmp_path / "tiny_derive.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-model.py"), str(tiny), "--license", "apache-2.0"],
        check=True,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    corpus = tmp_path / "corpus.txt"
    corpus.write_text((ROOT / "tests" / "fixtures" / "gold-corpus-2k.txt").read_text(encoding="utf-8")[:600], encoding="utf-8")
    drv_out = tmp_path / "derived_q40.gguf"
    subprocess.run(
        [
            str(exe),
            "derive",
            "-m",
            str(tiny),
            "-o",
            str(drv_out),
            "--quant",
            "q4_0",
            "--corpus",
            str(corpus),
            "--window",
            "8:4:10",
            "-c",
            "256",
            "--gpu",
            "off",
            "-t",
            "2",
        ],
        check=True,
        cwd=ROOT,
        env={**base_env, "RUNNER_KQUANT_REFINE": "1", "RUNNER_NVFP4_IMATRIX": "1"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    drec = json.loads(pathlib.Path(str(drv_out) + ".derive.json").read_text(encoding="utf-8"))
    dcard = pathlib.Path(str(drv_out) + ".README.md").read_text(encoding="utf-8")
    assert drec["recipe"].get("kquant_refine") is True
    assert drec["recipe"].get("nvfp4_imatrix") is True
    assert "RUNNER_KQUANT_REFINE=1 RUNNER_NVFP4_IMATRIX=1 runner derive " in drec["command"]
    assert "RUNNER_KQUANT_REFINE=1 RUNNER_NVFP4_IMATRIX=1 runner derive " in dcard
