"""Unit tests for `soup_qwen4_loras.py` (exact rank-concatenated Model Soup + GGUF export)
and `run_qwen4_abliterate.py` warm-started Phase B-only mode (`--phase-a-trials 0`, `--k-e-choices`,
`--w-gdn-max`, `--l-start/peak/end-range`, `--norm-mode-choices`, `--warm-start-anchor`).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file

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

import export_qwen4_lora_gguf as exp  # noqa: E402
import run_qwen4_abliterate as ablit  # noqa: E402
import soup_qwen4_loras as soup  # noqa: E402


def _make_synthetic_gdn_peft_dir(
    out_dir: Path,
    *,
    rank: int,
    lora_alpha: float,
    seed: int,
    use_rslora: bool = False,
    layers: Tuple[int, ...] = (0, 1),
    d_model: int = 32,
    num_k_heads: int = 2,
    num_v_heads: int = 4,
    head_dim: int = 8,
) -> Dict[str, torch.Tensor]:
    """Create a synthetic Qwen4 GDN-only PEFT adapter directory with all 5 GDN projections per layer."""
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    qk_dim = 2 * num_k_heads * head_dim
    v_dim = num_v_heads * head_dim
    proj_shapes = {
        "in_proj_qkv": (qk_dim + v_dim, d_model),
        "in_proj_z": (v_dim, d_model),
        "in_proj_b": (num_v_heads, d_model),
        "in_proj_a": (num_v_heads, d_model),
        "out_proj": (d_model, v_dim),
    }
    sd: Dict[str, torch.Tensor] = {}
    for li in layers:
        for proj, (d_out, d_in) in proj_shapes.items():
            base = f"base_model.model.model.language_model.layers.{li}.linear_attn.{proj}"
            sd[f"{base}.lora_A.weight"] = torch.randn((rank, d_in), generator=g, dtype=torch.float32) * 0.1
            sd[f"{base}.lora_B.weight"] = torch.randn((d_out, rank), generator=g, dtype=torch.float32) * 0.1

    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": lora_alpha,
        "use_rslora": use_rslora,
        "target_modules": ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    save_file(sd, str(out_dir / "adapter_model.safetensors"))
    return sd


class TestSoupQwen4Loras(unittest.TestCase):
    def test_exact_rank_concatenated_soup_2_and_3_adapters_and_gguf_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            nk, nv, hd, dm = 2, 4, 8, 32
            sd1 = _make_synthetic_gdn_peft_dir(
                tdir / "c05", rank=8, lora_alpha=16.0, seed=11, num_k_heads=nk, num_v_heads=nv, head_dim=hd, d_model=dm
            )
            sd2 = _make_synthetic_gdn_peft_dir(
                tdir / "c10", rank=12, lora_alpha=24.0, seed=22, use_rslora=True, num_k_heads=nk, num_v_heads=nv, head_dim=hd, d_model=dm
            )
            sd3 = _make_synthetic_gdn_peft_dir(
                tdir / "c15", rank=4, lora_alpha=8.0, seed=33, num_k_heads=nk, num_v_heads=nv, head_dim=hd, d_model=dm
            )
            weights = [0.45, 0.35, 0.20]
            out_dir = tdir / "soup_3"
            out_gguf = tdir / "soup_3.gguf"

            rep = soup.soup_peft_dirs(
                adapter_dirs=[tdir / "c05", tdir / "c10", tdir / "c15"],
                out_peft_dir=out_dir,
                weights=weights,
                dtype_str="fp32",
                out_gguf=out_gguf,
                gguf_outtype="f32",
                num_k_heads=nk,
                num_v_heads=nv,
                head_k_dim=hd,
                head_v_dim=hd,
            )

            self.assertEqual(rep["r_soup"], 8 + 12 + 4)
            self.assertEqual(rep["lora_alpha"], 24)
            self.assertEqual(rep["effective_scaling"], 1.0)
            self.assertLess(rep["spot_check_max_abs_err"], 1e-6)

            # Verify standard PEFT adapter_config.json schema
            cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["r"], 24)
            self.assertEqual(cfg["lora_alpha"], 24)
            self.assertFalse(cfg.get("use_rslora", False))
            self.assertNotIn("soup_metadata", cfg)
            self.assertTrue((out_dir / "soup_manifest.json").exists())

            # Verify EVERY SINGLE projection tensor has max_abs_diff < 1e-6 vs exact weighted sum of merged adapters!
            soup_sd = load_file(str(out_dir / "adapter_model.safetensors"), device="cpu")
            s1 = 16.0 / 8.0
            s2 = 24.0 / (12.0 ** 0.5)  # use_rslora=True!
            s3 = 8.0 / 4.0
            for ka in sorted(k for k in soup_sd if ".lora_A." in k):
                kb = ka.replace(".lora_A.", ".lora_B.")
                w_base = torch.randn((soup_sd[kb].shape[0], soup_sd[ka].shape[1]), dtype=torch.float32)
                w_indiv = (
                    w_base
                    + weights[0] * s1 * (sd1[kb] @ sd1[ka])
                    + weights[1] * s2 * (sd2[kb] @ sd2[ka])
                    + weights[2] * s3 * (sd3[kb] @ sd3[ka])
                )
                soup_scale = float(cfg["lora_alpha"]) / float(cfg["r"])
                w_soup = w_base + soup_scale * (soup_sd[kb] @ soup_sd[ka])
                max_err = float((w_soup - w_indiv).abs().max().item())
                self.assertLess(max_err, 1e-6, f"Soup mismatch on {ka}: {max_err}")

            # Verify exported GGUF matches exact V-head-reordered weighted sum of individual deltas!
            self.assertEqual(rep["gguf"]["n_pairs"], 6)  # 2 layers x 3 merged GGUF tensors
            self.assertEqual(rep["gguf"]["alpha"], 24.0)
            rd = gguf.GGUFReader(str(out_gguf), mode="r")
            try:
                tmap = {t.name: t for t in rd.tensors}
                v_perm = exp.v_head_permutation(nk, nv, hd)
                ab_perm = exp.v_head_permutation(nk, nv, 1)
                qk_dim = 2 * nk * hd
                alpha_gguf = float(rd.fields["adapter.lora.alpha"].contents())

                for li in (0, 1):
                    # 1. attn_qkv_gate (fused [qkv | z], rank = 2 * r_soup = 48)
                    ta = torch.from_numpy(np.array(tmap[f"blk.{li}.attn_qkv_gate.weight.lora_a"].data, dtype=np.float32, copy=True))
                    tb = torch.from_numpy(np.array(tmap[f"blk.{li}.attn_qkv_gate.weight.lora_b"].data, dtype=np.float32, copy=True))
                    self.assertEqual(int(ta.shape[0]), 48)
                    delta_gguf = (alpha_gguf / float(ta.shape[0])) * (tb @ ta)

                    def _wsum(proj: str) -> torch.Tensor:
                        base = f"base_model.model.model.language_model.layers.{li}.linear_attn.{proj}"
                        return (
                            weights[0] * s1 * (sd1[f"{base}.lora_B.weight"] @ sd1[f"{base}.lora_A.weight"])
                            + weights[1] * s2 * (sd2[f"{base}.lora_B.weight"] @ sd2[f"{base}.lora_A.weight"])
                            + weights[2] * s3 * (sd3[f"{base}.lora_B.weight"] @ sd3[f"{base}.lora_A.weight"])
                        )

                    dqkv = _wsum("in_proj_qkv")
                    dqkv_r = torch.cat([dqkv[:qk_dim], dqkv[qk_dim:][v_perm]], dim=0)
                    dz_r = _wsum("in_proj_z")[v_perm]
                    expected_qkvz = torch.cat([dqkv_r, dz_r], dim=0)
                    self.assertLess(float((delta_gguf - expected_qkvz).abs().max().item()), 1e-5)

                    # 2. ssm_beta_alpha (fused [beta | alpha], rank = 48)
                    ta_ba = torch.from_numpy(np.array(tmap[f"blk.{li}.ssm_beta_alpha.weight.lora_a"].data, dtype=np.float32, copy=True))
                    tb_ba = torch.from_numpy(np.array(tmap[f"blk.{li}.ssm_beta_alpha.weight.lora_b"].data, dtype=np.float32, copy=True))
                    delta_ba = (alpha_gguf / float(ta_ba.shape[0])) * (tb_ba @ ta_ba)
                    expected_ba = torch.cat([_wsum("in_proj_b")[ab_perm], _wsum("in_proj_a")[ab_perm]], dim=0)
                    self.assertLess(float((delta_ba - expected_ba).abs().max().item()), 1e-5)

                    # 3. ssm_out (unfused, rank = 24, columns reordered by v_perm)
                    ta_o = torch.from_numpy(np.array(tmap[f"blk.{li}.ssm_out.weight.lora_a"].data, dtype=np.float32, copy=True))
                    tb_o = torch.from_numpy(np.array(tmap[f"blk.{li}.ssm_out.weight.lora_b"].data, dtype=np.float32, copy=True))
                    self.assertEqual(int(ta_o.shape[0]), 24)
                    delta_o = (alpha_gguf / float(ta_o.shape[0])) * (tb_o @ ta_o)
                    expected_o = _wsum("out_proj")[:, v_perm]
                    self.assertLess(float((delta_o - expected_o).abs().max().item()), 1e-5)
            finally:
                if hasattr(rd, "data") and getattr(rd.data, "_mmap", None) is not None:
                    rd.data._mmap.close()

    def test_soup_f16_gguf_export_and_rejects_bad_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            _make_synthetic_gdn_peft_dir(tdir / "a", rank=16, lora_alpha=32.0, seed=1)
            _make_synthetic_gdn_peft_dir(tdir / "b", rank=16, lora_alpha=32.0, seed=2)
            out_gguf = tdir / "soup_f16.gguf"
            rep = soup.soup_peft_dirs(
                [tdir / "a", tdir / "b"],
                tdir / "soup_ab",
                weights=[1.0, 1.0],
                normalize_weights=True,
                out_gguf=out_gguf,
                gguf_outtype="f16",
                num_k_heads=2,
                num_v_heads=4,
                head_k_dim=8,
                head_v_dim=8,
            )
            self.assertEqual(rep["weights"], [0.5, 0.5])
            self.assertEqual(rep["r_soup"], 32)
            self.assertTrue(out_gguf.exists())
            self.assertEqual(rep["gguf"]["n_pairs"], 6)

            with self.assertRaises(ValueError):
                soup.soup_peft_dirs([tdir / "a"], tdir / "bad1")
            with self.assertRaises(ValueError):
                soup.soup_peft_dirs([tdir / "a", tdir / "b"], tdir / "bad2", weights=[0.5])


class TestPhase2V2WarmPhaseBMode(unittest.TestCase):
    def test_warm_phase_b_only_mode_smoke_tiny(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "p2v2_smoke"
            imat_p = out_dir / "imatrix_v2.gguf"
            rc = ablit.main(
                [
                    "--smoke-tiny",
                    "--device", "cpu",
                    "--out-dir", str(out_dir),
                    "--export-imatrix", str(imat_p),
                    "--phase-a-trials", "0",
                    "--phase-b-trials", "4",
                    "--k-e-choices", "4",
                    "--norm-mode-choices", "col_norm",
                    "--w-gdn-max", "1.32",
                    "--l-start-range", "1,2",
                    "--l-peak-range", "3,4",
                    "--l-end-range", "5,6",
                    "--kld-cap", "0.050",
                    "--warm-start-anchor",
                    "--seed", "42",
                ]
            )
            self.assertEqual(rc, 0)

            trials = [
                json.loads(line)
                for line in (out_dir / "optuna_trials.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(trials), 4)
            for tr in trials:
                self.assertEqual(tr["phase"], "phase_b_exact_weight")
                p = tr["params"]
                self.assertEqual(p["top_k_experts"], 4)
                self.assertEqual(p["norm_mode"], "col_norm")
                self.assertLessEqual(p["w_gdn_out"], 1.32 + 1e-6)
                self.assertGreaterEqual(p["layer_start"], 1)
                self.assertLessEqual(p["layer_start"], 2)
                self.assertGreaterEqual(p["layer_peak"], 3)
                self.assertLessEqual(p["layer_peak"], 4)
                self.assertGreaterEqual(p["layer_end"], 5)
                self.assertLessEqual(p["layer_end"], 6)

            rep = json.loads((out_dir / "qwen4_abliterate_report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["parity_gate"]["passed"])
            self.assertTrue(rep["split_audit"]["zero_leakage_verified"])
            self.assertTrue(rep["imatrix"]["verified_readable"])
            ss = rep["search_space"]
            self.assertEqual(ss["phase_a_trials"], 0)
            self.assertEqual(ss["phase_b_trials"], 4)
            self.assertEqual(ss["k_e_choices"], [4])
            self.assertEqual(ss["norm_mode_choices"], ["col_norm"])
            self.assertAlmostEqual(ss["w_gdn_max"], 1.32, places=4)
            self.assertEqual(ss["l_start_range"], [1, 2])
            self.assertEqual(ss["l_peak_range"], [3, 4])
            self.assertEqual(ss["l_end_range"], [5, 6])
            self.assertAlmostEqual(ss["kld_cap"], 0.050, places=4)
            self.assertTrue(ss["warm_start_anchor"])

    def test_v2_flag_validators_reject_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            ablit.main(["--smoke-tiny", "--phase-a-trials", "0", "--phase-b-trials", "0"])
        with self.assertRaises(ValueError):
            ablit.main(["--smoke-tiny", "--w-gdn-max", "0.0"])
        with self.assertRaises(ValueError):
            ablit._parse_int_range_spec("7,4", "--l-start-range", 1, 37)
        with self.assertRaises(ValueError):
            ablit._parse_norm_mode_choices("bad_mode")


if __name__ == "__main__":
    unittest.main(verbosity=2)
