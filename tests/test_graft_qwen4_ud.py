"""Unit & real-donor smoke tests for `graft_qwen4_ud.py` (Surgical Tensor & 3D Expert-Slab Graft)."""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

_DEFAULT_LLAMA_DIR = Path(
    os.environ.get(
        "LLAMA_CPP_DIR",
        "./llama.cpp",
    )
)
_GGUF_PY_DIR = _DEFAULT_LLAMA_DIR / "gguf-py"
if _GGUF_PY_DIR.is_dir() and str(_GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY_DIR))

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gguf  # type: ignore  # noqa: E402
from gguf.quants import quant_shape_to_byte_shape  # noqa: E402

import graft_qwen4_ud as gr  # noqa: E402
from qwen4_abliteration_math import (  # noqa: E402
    RECIPE_SCHEMA_VERSION,
    build_qwen4_layer_lambdas,
    save_qwen4_abliteration_recipe,
)




def _make_raw_tensor(
    np_elem_shape: Tuple[int, ...],
    qtype: gguf.GGMLQuantizationType,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a valid byte-exact synthetic tensor array for any GGML quant type or F32/BF16."""
    if qtype == gguf.GGMLQuantizationType.F32:
        return rng.standard_normal(np_elem_shape).astype(np.float32)
    if qtype == gguf.GGMLQuantizationType.F16:
        return rng.standard_normal(np_elem_shape).astype(np.float16)
    byte_shape = quant_shape_to_byte_shape(np_elem_shape, qtype)
    return rng.integers(0, 256, size=byte_shape, dtype=np.uint8)


def _write_synthetic_gguf(
    path: Path,
    tensors: List[Tuple[str, Tuple[int, ...], gguf.GGMLQuantizationType, np.ndarray]],
    *,
    alignment: int = 32,
    split_total_tensors: int | None = None,
) -> None:
    """Write a synthetic GGUF v3 file with rich KV metadata (incl. empty string, arrays, alignment, split.*)."""
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    if alignment != 32:
        w.add_custom_alignment(alignment)
    else:
        w.add_custom_alignment(32)
    w.add_key_value("general.name", "synthetic-qwen4-ud-iq2_m", gguf.GGUFValueType.STRING)
    w.add_key_value("custom.empty_note", "", gguf.GGUFValueType.STRING)
    w.add_key_value("qwen4exp.block_count", 40, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.expert_count", 16, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.test_flag", True, gguf.GGUFValueType.BOOL)
    w.add_key_value("qwen4exp.test_float", 1.25, gguf.GGUFValueType.FLOAT32)
    w.add_key_value("qwen4exp.int_arr", [1, 2, 3, 5, 8], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.INT32)
    w.add_key_value(
        "tokenizer.ggml.tokens",
        ["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.STRING,
    )
    w.add_uint16("split.no", 0)
    w.add_uint16("split.count", 2)
    w.add_int32("split.tensors.count", int(split_total_tensors if split_total_tensors is not None else len(tensors) + 1))

    for name, _elem_shape, qtype, arr in tensors:
        w.add_tensor_info(name, tuple(int(x) for x in arr.shape), arr.dtype, int(arr.nbytes), raw_dtype=qtype)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _name, _elem_shape, _qtype, arr in tensors:
        w.write_tensor_data(arr.view(np.uint8))
    w.close()


def _build_donor_and_source_pair(
    tmp_dir: Path,
    *,
    alignment: int = 32,
    corrupt_source_iq2_xs: bool = False,
    mismatch_3d_dtype: bool = False,
) -> Tuple[Path, Path, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Create realistic tiny Qwen4 donor & source GGUFs covering GDN, full-attn, 3D MoE, and blk.40."""
    Q = gguf.GGMLQuantizationType
    rng_d = np.random.default_rng(101)
    rng_s = np.random.default_rng(202)

    # Element shapes in NumPy C-order (reversed from GGML ne!):
    #   2D: (rows, cols) where cols % 256 == 0 for K/I-quants
    #   3D: (E=16, D=8, M=256) -> GGML ne = [256, 8, 16]
    specs_donor: List[Tuple[str, Tuple[int, ...], gguf.GGMLQuantizationType]] = [
        # Active blk.0 (GDN, outside recipe)
        ("blk.0.attn_norm.weight", (256,), Q.F32),
        ("blk.0.attn_qkv_gate.weight", (8, 256), Q.Q4_K),
        ("blk.0.ssm_beta_alpha.weight", (4, 256), Q.Q8_0),
        ("blk.0.ssm_out.weight", (8, 256), Q.Q6_K),
        ("blk.0.hc_attn_up.weight", (4, 256), Q.Q6_K),
        ("blk.0.ffn_gate_exps.weight", (16, 8, 256), Q.IQ2_S),
        ("blk.0.ffn_down_exps.weight", (16, 8, 256), Q.IQ3_XXS),
        # Active blk.5 (GDN, INSIDE recipe!)
        ("blk.5.attn_qkv_gate.weight", (8, 256), Q.Q4_K),
        ("blk.5.ssm_beta_alpha.weight", (4, 256), Q.Q8_0),
        ("blk.5.ssm_out.weight", (8, 256), Q.Q6_K),
        ("blk.5.ffn_down_shexp.weight", (8, 256), Q.Q5_K),
        ("blk.5.ffn_down_exps.weight", (16, 8, 256), Q.IQ3_XXS),
        # Active blk.7 (Full-Attn, INSIDE recipe!)
        ("blk.7.attn_output.weight", (8, 256), Q.Q8_0),
        ("blk.7.indexer.q_proj.weight", (4, 256), Q.BF16),
        ("blk.7.ffn_down_shexp.weight", (8, 256), Q.Q5_K),
        ("blk.7.ffn_down_exps.weight", (16, 8, 256), Q.IQ3_S),
        # Active blk.10 (GDN, OUTSIDE recipe -> lam=0!)
        ("blk.10.attn_qkv_gate.weight", (8, 256), Q.Q4_K),
        ("blk.10.ssm_beta_alpha.weight", (4, 256), Q.Q8_0),
        ("blk.10.ssm_out.weight", (8, 256), Q.Q6_K),
        ("blk.10.ffn_down_shexp.weight", (8, 256), Q.Q5_K),
        ("blk.10.ffn_down_exps.weight", (16, 8, 256), Q.IQ3_S),
        # Unused NextN/MTP blk.40 (Q4_K MoE -> Q2_K; Q8_0 attn -> Q4_K; F32 norm stays F32!)
        ("blk.40.attn_norm.weight", (256,), Q.F32),
        ("blk.40.attn_output.weight", (8, 256), Q.Q8_0),
        ("blk.40.ffn_down_exps.weight", (16, 8, 256), Q.Q4_K),
        ("blk.40.ffn_gate_exps.weight", (16, 8, 256), Q.Q4_K),
        ("blk.40.ffn_up_exps.weight", (16, 8, 256), Q.Q4_K),
        # Output head
        ("output.weight", (16, 256), Q.Q5_K),
    ]

    donor_list = []
    source_list = []
    donor_arrays: Dict[str, np.ndarray] = {}
    source_arrays: Dict[str, np.ndarray] = {}

    for name, shape, d_qt in specs_donor:
        arr_d = _make_raw_tensor(shape, d_qt, rng_d)
        s_qt = d_qt
        if name in ("blk.40.ffn_down_exps.weight", "blk.40.ffn_gate_exps.weight", "blk.40.ffn_up_exps.weight"):
            s_qt = Q.Q2_K
        elif name == "blk.40.attn_output.weight":
            s_qt = Q.Q4_K
        if corrupt_source_iq2_xs and name == "blk.0.ssm_out.weight":
            s_qt = Q.IQ2_XS
        if mismatch_3d_dtype and name == "blk.7.ffn_down_exps.weight":
            s_qt = Q.IQ3_XXS

        arr_s = _make_raw_tensor(shape, s_qt, rng_s)
        donor_list.append((name, shape, d_qt, arr_d))
        source_list.append((name, shape, s_qt, arr_s))
        donor_arrays[name] = arr_d
        source_arrays[name] = arr_s

    donor_path = tmp_dir / "donor_ud_iq2_m-00001-of-00002.gguf"
    source_path = tmp_dir / "source_modified.gguf"
    _write_synthetic_gguf(donor_path, donor_list, alignment=alignment)
    _write_synthetic_gguf(source_path, source_list, alignment=alignment)
    return donor_path, source_path, donor_arrays, source_arrays


def _write_synthetic_recipe(path: Path) -> Path:
    lambdas = build_qwen4_layer_lambdas(
        num_layers=12,
        layer_start=5,
        layer_peak=6,
        layer_end=8,
        w_gdn_out=1.45,
        w_full_attn=1.38,
        w_shared_mlp=0.10,
        w_moe_down=1.42,
    )
    bases = {l: torch.nn.functional.normalize(torch.randn(8, 1), dim=0) for l in range(12)}
    selected_experts = {
        5: [1, 4, 9, 14],
        7: [0, 3, 7, 15],
        10: [2, 5, 11],  # layer 10 has lambda == 0 -> must NOT be spliced!
    }
    recipe = {
        "schema_version": RECIPE_SCHEMA_VERSION,
        "model_id": "synthetic-qwen4",
        "round_bf16_after_lora": True,
        "norm_mode": "col_norm",
        "rank": 1,
        "use_biprojection": False,
        "params": {
            "layer_start": 5,
            "layer_peak": 6,
            "layer_end": 8,
            "w_gdn_out": 1.45,
            "w_full_attn": 1.38,
            "w_shared_mlp": 0.10,
            "w_moe_down": 1.42,
            "top_k_experts": 4,
            "norm_mode": "col_norm",
        },
        "layer_bases": bases,
        "layer_lambdas": lambdas,
        "selected_experts": selected_experts,
    }
    return save_qwen4_abliteration_recipe(path, recipe)


class TestGraftQwen4UD(unittest.TestCase):
    def test_gdn_only_with_blk40_shrink_and_32b_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            donor_p, source_p, d_arr, s_arr = _build_donor_and_source_pair(tdir, alignment=32)
            out_p = tdir / "out_gdn_only-00001-of-00002.gguf"

            rep = gr.graft_gguf(
                donor_gguf=donor_p,
                source_gguf=source_p,
                out_gguf=out_p,
                preset="gdn_only",
                shrink_blk40=True,
                verify=True,
            )
            v = rep["verify"]
            self.assertTrue(v["passed"])
            self.assertEqual(v["alignment"], 32)
            self.assertEqual(v["forbidden_quant_count"], 0)
            # 9 active GDN tensors (blk.0, blk.5, blk.10 x 3) + 4 blk.40 shrunk (3 exps Q2_K + 1 attn Q4_K) = 13 full_source
            self.assertEqual(v["full_source_tensors_sha256_verified"], 13)
            self.assertEqual(v["full_source_tensors_changed"], 13)
            self.assertEqual(v["splice_3d_tensors_verified"], 0)
            self.assertEqual(v["untouched_tensors_sha256_verified"], 27 - 13)
            # blk.40 shrink MUST reduce file size!
            self.assertLess(v["out_file_bytes"], v["donor_file_bytes"])
            self.assertGreater(v["blk40_bytes_saved_mib"], 0.0)

            # Spot-check output GGUF directly: blk.40 exps are Q2_K, blk.40.attn_norm stayed donor F32,
            # empty string KV preserved, and every offset aligned to 32 bytes!
            rd = gguf.GGUFReader(str(out_p), mode="r")
            try:
                self.assertEqual(rd.fields["custom.empty_note"].contents(), "")
                self.assertEqual(rd.fields["qwen4exp.int_arr"].contents(), [1, 2, 3, 5, 8])
                by_name = {t.name: t for t in rd.tensors}
                self.assertEqual(by_name["blk.40.ffn_down_exps.weight"].tensor_type, gguf.GGMLQuantizationType.Q2_K)
                self.assertEqual(by_name["blk.40.attn_output.weight"].tensor_type, gguf.GGMLQuantizationType.Q4_K)
                self.assertEqual(by_name["blk.40.attn_norm.weight"].tensor_type, gguf.GGMLQuantizationType.F32)
                self.assertEqual(
                    by_name["blk.40.attn_norm.weight"].data.tobytes(),
                    d_arr["blk.40.attn_norm.weight"].tobytes(),
                )
                self.assertEqual(
                    by_name["blk.5.ssm_out.weight"].data.tobytes(),
                    s_arr["blk.5.ssm_out.weight"].tobytes(),
                )
                self.assertEqual(
                    by_name["blk.7.ffn_down_exps.weight"].data.tobytes(),
                    d_arr["blk.7.ffn_down_exps.weight"].tobytes(),
                )
                for t in rd.tensors:
                    self.assertEqual(int(t.data_offset) % 32, 0)
            finally:
                gr._close_gguf_reader(rd)

    def test_gdn_and_abliterated_exact_3d_expert_slab_splicing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            donor_p, source_p, d_arr, s_arr = _build_donor_and_source_pair(tdir, alignment=32)
            recipe_p = _write_synthetic_recipe(tdir / "recipe.pt")
            out_p = tdir / "out_gdn_ablit-00001-of-00002.gguf"

            rep = gr.graft_gguf(
                donor_gguf=donor_p,
                source_gguf=source_p,
                out_gguf=out_p,
                preset="gdn_and_abliterated",
                recipe_path=recipe_p,
                shrink_blk40=True,
                verify=True,
            )
            v = rep["verify"]
            self.assertTrue(v["passed"])
            # Full-source: 9 GDN + 3 extra 2D ablit (blk.5.ffn_down_shexp, blk.7.attn_output, blk.7.ffn_down_shexp)
            #              + 4 blk.40 shrunk = 16 full_source
            # 3D splice: blk.5.ffn_down_exps (4/16 sel) + blk.7.ffn_down_exps (4/16 sel) = 2 tensors
            #            (blk.10.ffn_down_exps has lam=0 so stays 100% donor!)
            self.assertEqual(v["full_source_tensors_sha256_verified"], 16)
            self.assertEqual(v["splice_3d_tensors_verified"], 2)
            self.assertEqual(v["selected_expert_slabs_sha256_verified"], 8)
            self.assertEqual(v["selected_expert_slabs_changed"], 8)
            self.assertEqual(v["untouched_expert_slabs_sha256_verified"], 24)
            self.assertEqual(v["untouched_tensors_sha256_verified"], 27 - 16 - 2)

            # Direct byte-level slab audit on blk.5 & blk.7 & blk.10
            rd = gguf.GGUFReader(str(out_p), mode="r")
            try:
                by_name = {t.name: t for t in rd.tensors}
                for layer, sel in ((5, {1, 4, 9, 14}), (7, {0, 3, 7, 15})):
                    tname = f"blk.{layer}.ffn_down_exps.weight"
                    out_t = by_name[tname]
                    ne2 = int(out_t.shape[2])
                    self.assertEqual(ne2, 16)
                    eb = int(out_t.data.nbytes) // ne2
                    o_slabs = out_t.data.view(np.uint8).reshape(ne2, eb)
                    d_slabs = d_arr[tname].view(np.uint8).reshape(ne2, eb)
                    s_slabs = s_arr[tname].view(np.uint8).reshape(ne2, eb)
                    for e in range(ne2):
                        if e in sel:
                            self.assertEqual(o_slabs[e].tobytes(), s_slabs[e].tobytes())
                            self.assertNotEqual(o_slabs[e].tobytes(), d_slabs[e].tobytes())
                        else:
                            self.assertEqual(o_slabs[e].tobytes(), d_slabs[e].tobytes())

                # blk.10 (lam=0) MUST be 100% donor bit-identical on both 2D shexp and 3D down_exps!
                self.assertEqual(
                    by_name["blk.10.ffn_down_exps.weight"].data.tobytes(),
                    d_arr["blk.10.ffn_down_exps.weight"].tobytes(),
                )
                self.assertEqual(
                    by_name["blk.10.ffn_down_shexp.weight"].data.tobytes(),
                    d_arr["blk.10.ffn_down_shexp.weight"].tobytes(),
                )
                # blk.7.attn_output & blk.7.ffn_down_shexp MUST come from source!
                self.assertEqual(
                    by_name["blk.7.attn_output.weight"].data.tobytes(),
                    s_arr["blk.7.attn_output.weight"].tobytes(),
                )
                self.assertEqual(
                    by_name["blk.7.ffn_down_shexp.weight"].data.tobytes(),
                    s_arr["blk.7.ffn_down_shexp.weight"].tobytes(),
                )
            finally:
                gr._close_gguf_reader(rd)

    def test_64_byte_alignment_and_verifier_catches_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            donor_p, source_p, _d, _s = _build_donor_and_source_pair(tdir, alignment=64)
            recipe_p = _write_synthetic_recipe(tdir / "recipe.pt")
            out_p = tdir / "out_64b.gguf"

            rep = gr.graft_gguf(
                donor_gguf=donor_p,
                source_gguf=source_p,
                out_gguf=out_p,
                preset="gdn_and_abliterated",
                recipe_path=recipe_p,
                shrink_blk40=True,
                verify=True,
            )
            self.assertEqual(rep["verify"]["alignment"], 64)

            # Flip 1 byte in an UNTOUCHED expert slab of blk.7.ffn_down_exps (expert 2 is untouched!)
            rd = gguf.GGUFReader(str(out_p), mode="r")
            try:
                t7 = {t.name: t for t in rd.tensors}["blk.7.ffn_down_exps.weight"]
                eb = int(t7.data.nbytes) // 16
                corrupt_offset = int(t7.data_offset) + 2 * eb + 17
            finally:
                gr._close_gguf_reader(rd)

            raw = bytearray(out_p.read_bytes())
            raw[corrupt_offset] ^= 0xFF
            out_p.write_bytes(bytes(raw))

            rd_d = gguf.GGUFReader(str(donor_p), mode="r")
            rd_s = gguf.GGUFReader(str(source_p), mode="r")
            try:
                plan = gr.plan_graft(rd_d, rd_s, preset="gdn_and_abliterated", recipe_path=recipe_p, shrink_blk40=True)
            finally:
                gr._close_gguf_reader(rd_d)
                gr._close_gguf_reader(rd_s)

            with self.assertRaises(AssertionError) as ctx:
                gr.verify_graft(donor_p, source_p, out_p, plan)
            self.assertIn("UNTOUCHED expert slab", str(ctx.exception))

    def test_guards_reject_iq2_xs_and_3d_dtype_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # 1. Forbidden IQ2_XS in source -> ValueError
            (tdir / "iq2xs").mkdir(exist_ok=True)
            d1, s1, _, _ = _build_donor_and_source_pair(tdir / "iq2xs", corrupt_source_iq2_xs=True)
            with self.assertRaises(ValueError):
                gr.graft_gguf(d1, s1, tdir / "bad1.gguf", preset="gdn_only")

            # 2. 3D dtype mismatch on spliced ffn_down_exps -> ValueError
            (tdir / "mm3d").mkdir(exist_ok=True)
            d2, s2, _, _ = _build_donor_and_source_pair(tdir / "mm3d", mismatch_3d_dtype=True)
            rec = _write_synthetic_recipe(tdir / "mm3d" / "recipe.pt")
            with self.assertRaises(ValueError):
                gr.graft_gguf(d2, s2, tdir / "bad2.gguf", preset="gdn_and_abliterated", recipe_path=rec)

            # 3. Missing --recipe-pt for gdn_and_abliterated -> ValueError
            with self.assertRaises(ValueError):
                gr.graft_gguf(d2, s2, tdir / "bad3.gguf", preset="gdn_and_abliterated", recipe_path=None)

    def test_inspect_donor_and_donor_matched_quant_flags_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            donor_p, _src, _d, _s = _build_donor_and_source_pair(tdir, alignment=32)
            info = gr.inspect_donor_gguf(donor_p)
            self.assertEqual(info["arch"], "qwen4exp")
            self.assertEqual(info["alignment"], 32)
            self.assertEqual(info["tensor_count"], 27)
            self.assertEqual(info["forbidden_quant_count"], 0)
            self.assertEqual(info["active_gdn_tensor_count"], 9)
            self.assertEqual(info["active_gdn_types"]["attn_qkv_gate.weight"], {"Q4_K": 3})
            self.assertEqual(info["active_gdn_types"]["ssm_beta_alpha.weight"], {"Q8_0": 3})
            self.assertEqual(info["active_gdn_types"]["ssm_out.weight"], {"Q6_K": 3})

            flags, out_t, _embd_t = gr.build_donor_matched_quant_flags(donor_p, shrink_blk40=True)
            self.assertEqual(out_t, "Q5_K")
            joined = " ".join(flags)
            self.assertIn("Q2_K", joined)
            self.assertIn("IQ3_S", joined)
            self.assertIn("IQ3_XXS", joined)
            self.assertLess(len(joined), 2500)

    def test_kv_overrides_and_lossless_restamp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            donor_p, source_p, _d, _s = _build_donor_and_source_pair(tdir, alignment=32)
            out_p = tdir / "out_meta-00001-of-00002.gguf"
            ov = gr.build_kv_overrides(
                model_name="Qwen4-Test-Graft",
                quantized_by="AntonDziuin",
                repo_url="https://huggingface.co/AntonDziuin/Qwen4-Test",
                tags=["qwen4", "gdn-sapo", "ud-graft"],
            )
            rep = gr.graft_gguf(
                donor_gguf=donor_p,
                source_gguf=source_p,
                out_gguf=out_p,
                preset="gdn_only",
                shrink_blk40=True,
                verify=True,
                kv_overrides=ov,
            )
            self.assertTrue(rep["verify"]["passed"])

            # Now test in-place lossless restamp with new model_name & tags
            ov2 = gr.build_kv_overrides(
                model_name="Qwen4-Test-Restamped",
                quantized_by="AntonDziuin",
                repo_url="https://huggingface.co/AntonDziuin/Qwen4-Test-2",
                tags=["qwen4", "restamped"],
            )
            rs = gr.restamp_gguf_metadata(out_p, out_p, kv_overrides=ov2, verify=True)
            self.assertTrue(rs["verify"]["passed"])
            self.assertTrue(rs["verify"]["tensor_payload_bit_identical"])
            self.assertEqual(rs["verify"]["alignment_violations"], 0)

            rd = gguf.GGUFReader(str(out_p), mode="r")
            try:
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.name"), "Qwen4-Test-Restamped")
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.quantized_by"), "AntonDziuin")
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.repo_url"), "https://huggingface.co/AntonDziuin/Qwen4-Test-2")
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.tags"), ["qwen4", "restamped"])
                # Untouched donor keys remain preserved verbatim
                self.assertEqual(gr._read_gguf_kv_value(rd, "custom.empty_note"), "")
            finally:
                gr._close_gguf_reader(rd)

    def test_donor_policy_gsq_allows_untouched_lowbit_and_rejects_grafted_forbidden(self) -> None:
        Q = gguf.GGMLQuantizationType
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            rng_d = np.random.default_rng(777)
            rng_s = np.random.default_rng(888)
            specs = [
                ("token_embd.weight", (16, 256), Q.BF16, Q.BF16),
                ("blk.0.attn_qkv_gate.weight", (8, 256), Q.Q5_K, Q.Q5_K),
                ("blk.0.ssm_beta_alpha.weight", (4, 256), Q.BF16, Q.BF16),
                ("blk.0.ssm_out.weight", (8, 256), Q.Q6_K, Q.Q6_K),
                ("blk.0.ffn_gate_exps.weight", (16, 8, 256), Q.IQ1_M, Q.Q4_0),   # untouched donor IQ1_M
                ("blk.0.ffn_up_exps.weight", (16, 8, 256), Q.IQ2_XXS, Q.Q4_0),   # untouched donor IQ2_XXS
                ("blk.0.ffn_down_exps.weight", (16, 8, 256), Q.IQ3_S, Q.IQ3_S),
                ("blk.40.ffn_down_exps.weight", (16, 8, 256), Q.Q4_K, Q.Q2_K),
                ("blk.40.ffn_gate_exps.weight", (16, 8, 256), Q.Q4_K, Q.Q2_K),
                ("blk.40.ffn_up_exps.weight", (16, 8, 256), Q.Q4_K, Q.Q2_K),
                ("output.weight", (16, 256), Q.Q6_K, Q.Q6_K),
            ]
            donor_list = [(n, sh, dq, _make_raw_tensor(sh, dq, rng_d)) for n, sh, dq, _ in specs]
            source_list = [(n, sh, sq, _make_raw_tensor(sh, sq, rng_s)) for n, sh, _, sq in specs]
            donor_p = tdir / "gsq_donor-00001-of-00002.gguf"
            source_p = tdir / "gsq_source.gguf"
            _write_synthetic_gguf(donor_p, donor_list, alignment=32)
            _write_synthetic_gguf(source_p, source_list, alignment=32)

            # 1. Default unsloth policy MUST reject donor IQ1_M/IQ2_XXS
            with self.assertRaises(AssertionError):
                gr.graft_gguf(
                    donor_gguf=donor_p,
                    source_gguf=source_p,
                    out_gguf=tdir / "out_unsloth_fail.gguf",
                    preset="gdn_only",
                    shrink_blk40=True,
                    verify=True,
                    donor_policy="unsloth",
                )

            # 2. GSQ policy MUST PASS: preserves untouched IQ1_M/IQ2_XXS, keeps token_embd=BF16,
            #    shrinks blk.40 Q4_K -> Q2_K, and stamps clean KV overrides!
            out_gsq = tdir / "out_gsq_ok-00001-of-00002.gguf"
            ov = gr.build_kv_overrides(
                model_name="Qwen4-GSQ-Graft-Test",
                quantized_by="AntonDziuin",
                repo_url="https://huggingface.co/AntonDziuin/Qwen4-Test",
                tags=["qwen4", "gsq-rco-donor"],
            )
            rep = gr.graft_gguf(
                donor_gguf=donor_p,
                source_gguf=source_p,
                out_gguf=out_gsq,
                preset="gdn_only",
                shrink_blk40=True,
                verify=True,
                kv_overrides=ov,
                donor_policy="gsq",
            )
            v = rep["verify"]
            self.assertTrue(v["passed"])
            self.assertEqual(v["donor_policy"], "gsq")
            self.assertEqual(v["token_embd_type"], "BF16")
            self.assertEqual(v["forbidden_quant_count"], 0)
            self.assertEqual(v["donor_lowbit_preserved_count"], 2)
            self.assertEqual(v["donor_lowbit_by_type"], {"IQ1_M": 1, "IQ2_XXS": 1})
            self.assertEqual(v["full_source_tensors_sha256_verified"], 6)  # 3 GDN + 3 blk.40

            # 3. GSQ policy MUST STILL REJECT a forbidden quant on a GRAFTED GDN tensor!
            bad_source_list = [
                (n, sh, Q.IQ2_XS if n == "blk.0.ssm_out.weight" else sq, _make_raw_tensor(sh, Q.IQ2_XS if n == "blk.0.ssm_out.weight" else sq, rng_s))
                for n, sh, _, sq in specs
            ]
            bad_src_p = tdir / "gsq_bad_source.gguf"
            _write_synthetic_gguf(bad_src_p, bad_source_list, alignment=32)
            with self.assertRaises(ValueError):
                gr.graft_gguf(
                    donor_gguf=donor_p,
                    source_gguf=bad_src_p,
                    out_gguf=tdir / "out_gsq_bad.gguf",
                    preset="gdn_only",
                    shrink_blk40=True,
                    verify=True,
                    donor_policy="gsq",
                )

    def test_v11_kv_overrides_preserves_dual_donor_provenance(self) -> None:
        Q = gguf.GGMLQuantizationType
        rng_d = np.random.default_rng(71)
        rng_s = np.random.default_rng(72)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            specs = [
                ("blk.0.attn_qkv_gate.weight", (4, 256), Q.Q4_K, Q.Q4_K),
                ("blk.0.ssm_out.weight", (4, 256), Q.Q6_K, Q.Q6_K),
                ("blk.0.ffn_down_exps.weight", (4, 4, 256), Q.IQ3_S, Q.IQ3_S),
            ]
            donor_p = tdir / "donor_unsloth.gguf"
            src_p = tdir / "src.gguf"
            out_p = tdir / "out_v11.gguf"
            _write_synthetic_gguf(
                donor_p,
                [(n, sh, dq, _make_raw_tensor(sh, dq, rng_d)) for n, sh, dq, _ in specs],
                alignment=32,
            )
            _write_synthetic_gguf(
                src_p,
                [(n, sh, sq, _make_raw_tensor(sh, sq, rng_s)) for n, sh, _, sq in specs],
                alignment=32,
            )
            ov = gr.build_kv_overrides(
                model_name="Qwen4-35B-A3B-GDN-SAPO v1.1.1",
                basename="Qwen4-35B-A3B-GDN-SAPO",
                version="v1.1.1",
                organization="AntonDziuin",
                license_str="apache-2.0",
                quantized_by=gr.DEFAULT_QUANTIZED_BY,
                repo_url="https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF",
                donor_url=gr.DEFAULT_DONOR_URL,
                base_model_name=gr.DEFAULT_BASE_MODEL_NAME,
                base_model_org=gr.DEFAULT_BASE_MODEL_ORG,
                description="Surgical GDN-SAPO graft onto Unsloth Dynamic v3.1 UD-IQ2_M donor (~94% donor bytes preserved verbatim).",
                tags=["qwen4", "gdn-sapo", "ud-graft"],
                extra_kv={"quantize.imatrix.file": "Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf"},
            )
            rep = gr.graft_gguf(
                donor_gguf=donor_p,
                source_gguf=src_p,
                out_gguf=out_p,
                preset="gdn_only",
                shrink_blk40=False,
                verify=True,
                kv_overrides=ov,
            )
            self.assertTrue(rep["verify"]["passed"])
            rd = gguf.GGUFReader(str(out_p), mode="r")
            try:
                gname = gr._read_gguf_kv_value(rd, "general.name")
                qby = gr._read_gguf_kv_value(rd, "general.quantized_by")
                self.assertEqual(gname, "Qwen4-35B-A3B-GDN-SAPO v1.1.1")
                self.assertNotEqual(gname, "Qwen4-35B-A3B")
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.basename"), "Qwen4-35B-A3B-GDN-SAPO")
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.version"), "v1.1.1")
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.organization"), "AntonDziuin")
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.license"), "apache-2.0")
                self.assertIn("Unsloth", qby)
                self.assertIn("AntonDziuin", qby)
                self.assertEqual(qby, gr.DEFAULT_QUANTIZED_BY)
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.source.donor"), gr.DEFAULT_DONOR_URL)
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.base_model.0.name"), "Qwen4-35B-A3B")
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.base_model.0.organization"), "Qwen")
                self.assertEqual(gr._read_gguf_kv_value(rd, "general.base_model.count"), 1)
                self.assertIn("Unsloth", gr._read_gguf_kv_value(rd, "general.description"))
            finally:
                gr._close_gguf_reader(rd)

    def test_hq_gdn_precision_override_flags_and_graft(self) -> None:
        Q = gguf.GGMLQuantizationType
        rng_d = np.random.default_rng(81)
        rng_s = np.random.default_rng(82)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            donor_specs = [
                ("blk.0.attn_qkv_gate.weight", (4, 256), Q.Q4_K),
                ("blk.0.ssm_out.weight", (4, 256), Q.Q6_K),
                ("blk.0.ssm_beta_alpha.weight", (4, 256), Q.Q8_0),
                ("blk.0.ffn_down_exps.weight", (4, 4, 256), Q.IQ3_S),
            ]
            source_specs = [
                ("blk.0.attn_qkv_gate.weight", (4, 256), Q.Q6_K),
                ("blk.0.ssm_out.weight", (4, 256), Q.Q8_0),
                ("blk.0.ssm_beta_alpha.weight", (4, 256), Q.BF16),
                ("blk.0.ffn_down_exps.weight", (4, 4, 256), Q.IQ3_S),
            ]
            donor_p = tdir / "donor.gguf"
            src_p = tdir / "src_hqgdn.gguf"
            out_p = tdir / "out_hqgdn.gguf"
            _write_synthetic_gguf(
                donor_p,
                [(n, sh, dq, _make_raw_tensor(sh, dq, rng_d)) for n, sh, dq in donor_specs],
                alignment=32,
            )
            _write_synthetic_gguf(
                src_p,
                [(n, sh, sq, _make_raw_tensor(sh, sq, rng_s)) for n, sh, sq in source_specs],
                alignment=32,
            )
            ov = gr.parse_gdn_precision_override("hq_gdn")
            self.assertEqual(ov, gr.HQ_GDN_PRECISION_OVERRIDES)
            flags, _out_t, _embd_t = gr.build_donor_matched_quant_flags(
                donor_p, shrink_blk40=False, gdn_precision_override=ov
            )
            joined = " ".join(flags)
            self.assertIn("attn_qkv_gate\\.weight$=Q6_K", joined)
            self.assertIn("ssm_out\\.weight$=Q8_0", joined)
            self.assertIn("ssm_beta_alpha\\.weight$=BF16", joined)
            with self.assertRaises(ValueError):
                gr.parse_gdn_precision_override("attn_qkv_gate=IQ2_XS")

            rep = gr.graft_gguf(
                donor_gguf=donor_p,
                source_gguf=src_p,
                out_gguf=out_p,
                preset="gdn_only",
                shrink_blk40=False,
                allow_dtype_change=True,
                verify=True,
            )
            v = rep["verify"]
            self.assertTrue(v["passed"])
            self.assertEqual(v["forbidden_quant_count"], 0)
            self.assertEqual(v["untouched_tensors_sha256_verified"], 1)
            self.assertEqual(v["full_source_tensors_sha256_verified"], 3)
            self.assertEqual(v["tensor_types"]["Q6_K"], 1)
            self.assertEqual(v["tensor_types"]["Q8_0"], 1)
            self.assertEqual(v["tensor_types"]["BF16"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
