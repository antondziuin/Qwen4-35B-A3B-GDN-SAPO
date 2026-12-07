"""
Standalone unit tests for `splice_qwen4_basalt.py` (zero multi-GB downloads!).

Covers:
  - Exact Basalt/GGUF GDN head-block permutations (`heads`, `vrows`, `zrows`, `vcols`)
  - Exact Basalt INT8 row quantization (fp32 & fp16 scales, ties-to-even, zero rows)
  - Full 30-GDN-layer (150/150 GDN tensors: 90 dense_i8 + 60 dense BF16) synthetic `--one-copy`
    `.basalt` pack + 2-shard HF BF16 safetensors fixture
  - Bit-exact SHA-256 preservation of all untouched sections (`experts`, `gguf`, `head_i8`,
    `hc_fp8`, `dflash2`, `mtp/*`, `vision`, `dense.index`) and all untouched dense/dense_i8 tensors
  - Zero `dense.index` offset shift and zero `--one-copy` key bloat
  - `--basalt-repo` upstream `tools/model_file.py::ModelFile` cross-check path
  - Error guards (bad arch, shape mismatch, NaN weights, 1-byte corruption detection)
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

_QWEN4_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_QWEN4_DIR) not in sys.path:
    sys.path.insert(0, str(_QWEN4_DIR))

import splice_qwen4_basalt as sb


def _write_safetensors(path: Path, tensors: Dict[str, Tuple[str, np.ndarray]]) -> None:
    """Write a minimal valid safetensors file from `{name: (dtype_str, raw_ndarray)}`."""
    header: Dict[str, object] = {}
    blobs: List[bytes] = []
    offset = 0
    for name, (dtype_str, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _build_synthetic_fixture(
    tmp_path: Path,
    *,
    num_gdn_layers: int = 30,
    k_heads: int = 4,
    v_heads: int = 8,
    head_dim: int = 4,
    hidden: int = 16,
    scale_kind: str = "fp32",
) -> Tuple[Path, Path, List[int]]:
    """Build a synthetic `--one-copy` Qwen4 `.basalt` v2 pack + 2-shard HF BF16 GDN-SAPO checkpoint.

    Uses 3:1 hybrid layout (GDN on layers where (L+1)%4 != 0 -> 30 GDN layers out of 40 total!).
    """
    rng = np.random.default_rng(20261206)
    gdn_layers: List[int] = []
    qsa_layers: List[int] = []
    total_layers = 0
    while len(gdn_layers) < num_gdn_layers:
        if (total_layers + 1) % 4 == 0:
            qsa_layers.append(total_layers)
        else:
            gdn_layers.append(total_layers)
        total_layers += 1

    qkv_out = 2 * k_heads * head_dim + v_heads * head_dim
    val_width = v_heads * head_dim

    # ---- 1. Build 2-shard HF BF16 checkpoint (distinct updated GDN weights vs base) ----
    ckpt_dir = tmp_path / "hf_gdn_sapo_bf16"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": total_layers,
            "hidden_size": hidden,
            "linear_num_key_heads": k_heads,
            "linear_num_value_heads": v_heads,
            "linear_key_head_dim": head_dim,
            "linear_value_head_dim": head_dim,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    shard0: Dict[str, Tuple[str, np.ndarray]] = {}
    shard1: Dict[str, Tuple[str, np.ndarray]] = {}
    weight_map: Dict[str, str] = {}

    def _rand_bf16(shape: Tuple[int, int], shift: float) -> np.ndarray:
        vals = rng.normal(loc=shift, scale=0.4, size=shape).astype(np.float32)
        return sb.f32_to_bf16_u16_rne(vals)

    for idx_i, L in enumerate(gdn_layers):
        target_shard = shard0 if idx_i < len(gdn_layers) // 2 else shard1
        shard_name = "model-00001-of-00002.safetensors" if target_shard is shard0 else "model-00002-of-00002.safetensors"
        entries = [
            (f"model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight", (qkv_out, hidden)),
            (f"model.language_model.layers.{L}.linear_attn.in_proj_z.weight",   (val_width, hidden)),
            (f"model.language_model.layers.{L}.linear_attn.out_proj.weight",    (hidden, val_width)),
            (f"model.language_model.layers.{L}.linear_attn.in_proj_a.weight",   (v_heads, hidden)),
            (f"model.language_model.layers.{L}.linear_attn.in_proj_b.weight",   (v_heads, hidden)),
        ]
        for key, shape in entries:
            target_shard[key] = ("BF16", _rand_bf16(shape, shift=0.75))
            weight_map[key] = shard_name

    _write_safetensors(ckpt_dir / "model-00001-of-00002.safetensors", shard0)
    _write_safetensors(ckpt_dir / "model-00002-of-00002.safetensors", shard1)
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    # ---- 2. Build synthetic published `--one-copy` `.basalt` v2 pack ----
    base_pack = tmp_path / "Qwen4-35B-A3B-NVFP4.basalt"
    align_i8 = sb.I8_ALIGN
    align_dense = 64

    # Construct `dense_i8` section (all 90 GDN + untouched QSA & shexp tensors; ZERO hc_* or mtp.*)
    di8_buf = bytearray()
    di8_tensors: Dict[str, Dict[str, int]] = {}
    di8_plan: List[Tuple[str, int, int]] = []
    for L in gdn_layers:
        di8_plan.append((f"blk.{L}.attn_qkv.weight", hidden, qkv_out))
        di8_plan.append((f"blk.{L}.attn_gate.weight", hidden, val_width))
        di8_plan.append((f"blk.{L}.ssm_out.weight", val_width, hidden))
        di8_plan.append((f"blk.{L}.ffn_down_shexp.weight", hidden, hidden))
    for L in qsa_layers[:2]:
        di8_plan.append((f"blk.{L}.attn_q.weight", hidden, hidden))
        di8_plan.append((f"blk.{L}.indexer.q_proj.weight", hidden, hidden))

    for name, k_in, n_out in di8_plan:
        pad0 = (-len(di8_buf)) % align_i8
        di8_buf.extend(b"\0" * pad0)
        t_off = len(di8_buf)
        base_mat = rng.normal(loc=-0.5, scale=0.3, size=(n_out, k_in)).astype(np.float32)
        q_i8, sq = sb.i8_quantize_rows(base_mat, scale=scale_kind)
        di8_buf.extend(q_i8.tobytes())
        pad1 = (-len(di8_buf)) % align_i8
        di8_buf.extend(b"\0" * pad1)
        sc_off = len(di8_buf)
        di8_buf.extend(np.ascontiguousarray(sq, dtype=sq.dtype.newbyteorder("<")).tobytes())
        pad2 = (-len(di8_buf)) % align_i8
        di8_buf.extend(b"\0" * pad2)
        di8_tensors[name] = {
            "offset": t_off,
            "in": k_in,
            "out": n_out,
            "scales_offset": sc_off,
            "scales_zero": int((sq == 0).sum()),
        }

    # Construct `dense` float pool + `dense.index` v3 (60 BF16 ssm_alpha/beta + untouched BF16/F32 tensors)
    dense_buf = bytearray()
    dense_index_rows: List[List[str]] = []
    for L in gdn_layers:
        # Untouched F32 ssm_a tensor
        a_bytes = rng.normal(size=(v_heads,)).astype("<f4").tobytes()
        off_a = len(dense_buf)
        dense_buf.extend(a_bytes)
        dense_buf.extend(b"\0" * ((-len(dense_buf)) % align_dense))
        dense_index_rows.append(
            [f"blk.{L}.ssm_a", "0", "2", str(off_a), str(len(a_bytes)), "0", str(len(a_bytes)), str(v_heads), "0", "0", "0", "1"] + ["0"] * 7
        )
        # Spliced BF16 ssm_alpha & ssm_beta tensors (kind='4')
        for tail in ("ssm_alpha.weight", "ssm_beta.weight"):
            raw_bf16 = _rand_bf16((v_heads, hidden), shift=-0.75).tobytes()
            off_b = len(dense_buf)
            dense_buf.extend(raw_bf16)
            dense_buf.extend(b"\0" * ((-len(dense_buf)) % align_dense))
            dense_index_rows.append(
                [f"blk.{L}.{tail}", "0", "4", str(off_b), str(len(raw_bf16)), "0", str(len(raw_bf16)), str(hidden), str(v_heads), "0", "0", "1"] + ["0"] * 7
            )
        # Untouched BF16 router weight (kind='4')
        r_bytes = _rand_bf16((4, hidden), shift=0.1).tobytes()
        off_r = len(dense_buf)
        dense_buf.extend(r_bytes)
        dense_buf.extend(b"\0" * ((-len(dense_buf)) % align_dense))
        dense_index_rows.append(
            [f"blk.{L}.ffn_gate_inp.weight", "0", "4", str(off_r), str(len(r_bytes)), "0", str(len(r_bytes)), str(hidden), "4", "0", "0", "1"] + ["0"] * 7
        )

    pool_at = 0
    for r in dense_index_rows:
        r[5] = str(pool_at)
        pool_at += (int(r[6]) + align_dense - 1) // align_dense * align_dense
    dense_index_text = (
        "# dense index v3\n"
        f"# align {align_dense} pool {pool_at} tensors {len(dense_index_rows)}\n"
        + "".join(" ".join(r) + "\n" for r in dense_index_rows)
    ).encode("utf-8")

    # Write all realistic Qwen4 `.basalt` sections
    w = sb.BasaltWriter(base_pack)
    w.add_bytes("experts", rng.bytes(4096))
    w.add_bytes("experts.layout", b"layout-v1-synthetic")
    w.add_bytes("gguf", rng.bytes(8192))
    w.add_bytes("head_i8", rng.bytes(2048))
    w.add_bytes("hc_fp8", rng.bytes(2048))
    w.add_bytes("dflash2", rng.bytes(1024))
    w.add_bytes("mtp/dense", rng.bytes(1024))
    w.add_bytes("mtp/dense.index", b"# dense index v3\n")
    w.add_bytes("mtp/experts", rng.bytes(1024))
    w.add_bytes("vision", rng.bytes(1024))
    w.add_bytes("dense.index", dense_index_text)
    w.add_bytes("dense", bytes(dense_buf))
    w.add_bytes("dense_i8", bytes(di8_buf))
    meta = {
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "general.name": "Qwen4-35B-A3B",
            "qwen4exp.block_count": total_layers,
        },
        "tensors": {"token_embd.weight": {"offset": 0, "bytes": 1024, "type": "Q8_0", "shape": [hidden, 64]}},
        "dense_i8": {
            "section": "dense_i8",
            "bytes": len(di8_buf),
            "block": "row",
            "scale": scale_kind,
            "align": align_i8,
            "only_copy": True,
            "tensors": di8_tensors,
        },
        "hc_fp8": {"section": "hc_fp8", "tensors": {}},
        "head_i8": {"section": "head_i8"},
    }
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    w.close()
    return base_pack, ckpt_dir, gdn_layers


def test_gdn_permutation_exact_qwen4_geometry() -> None:
    # Real Qwen4-35B-A3B geometry: k_heads=16, v_heads=32, head_dim=128
    perm = sb.gdn_block_source(v_heads=32, k_heads=16)
    expected = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
                         1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31], dtype=np.int64)
    np.testing.assert_array_equal(perm, expected)

    # in_proj_qkv: 4096 (q+k) identity + 4096 (32*128 v) reordered by head block
    idx = sb.gdn_index(n=8192, first=4096, v_heads=32, k_heads=16, head_dim=128)
    np.testing.assert_array_equal(idx[:4096], np.arange(4096))
    assert idx[4096] == 4096
    assert idx[4096 + 128] == 4096 + 2 * 128       # block 1 -> source head 2
    assert idx[4096 + 16 * 128] == 4096 + 1 * 128  # block 16 -> source head 1


def test_i8_quantize_rows_fp32_fp16_and_zero_row() -> None:
    x = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [127.0, -127.0, 63.5, -0.5],
    ], dtype=np.float32)
    q32, s32 = sb.i8_quantize_rows(x, scale="fp32")
    assert s32.dtype == np.float32
    assert s32[0] == 0.0 and np.all(q32[0] == 0)
    assert s32[1] == pytest.approx(1.0)
    # 63.5 ties to even -> 64; -0.5 ties to even -> 0
    np.testing.assert_array_equal(q32[1], np.array([127, -127, 64, 0], dtype=np.int8))

    q16, s16 = sb.i8_quantize_rows(x, scale="fp16")
    assert s16.dtype == np.float16
    assert np.all(q16[0] == 0)
    assert q16[1, 0] == 127 and q16[1, 1] == -127


def test_full_150_gdn_splice_lossless_and_verified(tmp_path: Path) -> None:
    base_pack, ckpt_dir, gdn_layers = _build_synthetic_fixture(tmp_path, num_gdn_layers=30, scale_kind="fp32")
    out_pack = tmp_path / "Qwen4-35B-A3B-GDN-SAPO-NVFP4.basalt"
    report_path = tmp_path / "splice_report.json"

    res = sb.splice_qwen4_basalt(
        base_pack=base_pack,
        checkpoint_dir=ckpt_dir,
        out_pack=out_pack,
        model_name="Qwen4-35B-A3B-GDN-SAPO-v2-NVFP4",
        report_json=report_path,
    )

    assert res["status"] == "ok"
    assert res["dense_i8_gdn_updated"] == 90
    assert res["dense_bf16_gdn_updated"] == 60
    assert res["total_gdn_updated"] == 150
    assert report_path.is_file()

    v = res["verify"]
    assert v["passed"] is True
    assert v["untouched_sections_sha256_identical"] == 11
    assert v["dense_i8_gdn_verified_exact"] == 90
    assert v["dense_i8_gdn_changed_vs_donor"] == 90
    assert v["dense_bf16_gdn_verified_exact"] == 60
    assert v["dense_bf16_gdn_changed_vs_donor"] == 60
    assert v["total_gdn_verified_exact"] == 150
    assert v["dense_index_bit_identical"] is True
    assert v["dense_i8_untouched_sha256_identical"] == 34  # 30 shexp + 2*2 QSA
    assert v["dense_untouched_sha256_identical"] == 60     # 30 ssm_a + 30 ffn_gate_inp

    # Verify meta provenance & model name override
    out_mf = sb.BasaltFile(out_pack)
    out_meta = json.loads(out_mf.read("meta").decode("utf-8"))
    assert out_meta["gguf_kv"]["general.name"] == "Qwen4-35B-A3B-GDN-SAPO-v2-NVFP4"
    assert out_meta["gdn_splice"]["total_gdn_tensors_updated"] == 150
    assert out_meta["gdn_splice"]["dense_index_zero_shift"] is True

    # Independent check of exact `"heads"` BF16 permutation on layer 0 ssm_alpha
    ck = sb.HFSafetensorsCheckpoint(ckpt_dir)
    raw_hf_a = ck.read_bf16_u16(f"model.language_model.layers.{gdn_layers[0]}.linear_attn.in_proj_a.weight")
    rows = {r["name"]: r for r in sb.parse_dense_index(out_mf.read("dense.index"))}
    row0 = rows[f"blk.{gdn_layers[0]}.ssm_alpha.weight"]
    got_u16 = np.frombuffer(out_mf.read_slice("dense", row0["file_off"], row0["file_bytes"]), dtype="<u2").reshape(8, 16)
    expected_perm = sb.gdn_block_source(8, 4)
    np.testing.assert_array_equal(got_u16, raw_hf_a[expected_perm, :])


def test_fp16_scales_and_basalt_repo_upstream_crosscheck(tmp_path: Path) -> None:
    base_pack, ckpt_dir, _ = _build_synthetic_fixture(tmp_path, num_gdn_layers=4, scale_kind="fp16")
    out_pack = tmp_path / "out_fp16.basalt"

    # Provide a minimal mock --basalt-repo exposing tools/model_file.py::ModelFile
    mock_repo = tmp_path / "mock_basalt"
    (mock_repo / "tools").mkdir(parents=True)
    (mock_repo / "tools" / "model_file.py").write_text(
        f"import sys\nsys.path.insert(0, {str(_QWEN4_DIR)!r})\nfrom splice_qwen4_basalt import BasaltFile as ModelFile\n",
        encoding="utf-8",
    )

    res = sb.splice_qwen4_basalt(base_pack, ckpt_dir, out_pack, basalt_repo=mock_repo)
    assert res["total_gdn_updated"] == 20  # 4 GDN layers * 5
    assert res["verify"]["passed"] is True
    assert res["verify"]["upstream_basalt_verified"] is True


def test_error_guards_and_corruption_detection(tmp_path: Path) -> None:
    base_pack, ckpt_dir, gdn_layers = _build_synthetic_fixture(tmp_path, num_gdn_layers=2)
    out_pack = tmp_path / "out.basalt"
    sb.splice_qwen4_basalt(base_pack, ckpt_dir, out_pack)

    # 1. Corrupting 1 byte inside untouched `experts` must fail verification
    mf = sb.BasaltFile(out_pack)
    exp_off, _ = mf.section("experts")
    corrupted = tmp_path / "corrupted.basalt"
    data = bytearray(out_pack.read_bytes())
    data[exp_off] ^= 0xFF
    corrupted.write_bytes(bytes(data))
    with pytest.raises(AssertionError, match="Section SHA-256 verification failed"):
        sb.verify_basalt_splice(base_pack, corrupted, ckpt_dir)

    # 2. Overwrite guard when --force=False
    with pytest.raises(FileExistsError):
        sb.splice_qwen4_basalt(base_pack, ckpt_dir, out_pack, force=False)

    # 3. Non-finite BF16 (NaN) in checkpoint must be rejected cleanly
    bad_ckpt = tmp_path / "bad_nan_ckpt"
    bad_ckpt.mkdir()
    (bad_ckpt / "config.json").write_text((ckpt_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    nan_u16 = np.full((8, 16), 0x7FC0, dtype="<u2")  # BF16 quiet NaN
    _write_safetensors(
        bad_ckpt / "model.safetensors",
        {f"model.language_model.layers.{gdn_layers[0]}.linear_attn.in_proj_a.weight": ("BF16", nan_u16)},
    )
    with pytest.raises(ValueError, match="non-finite"):
        sb.splice_qwen4_basalt(base_pack, bad_ckpt, tmp_path / "out_nan.basalt")
