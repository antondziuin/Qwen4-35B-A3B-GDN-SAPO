"""
Unit & End-to-End Tests for Qwen4-35B-A3B Variant C (4-HC + Selective-MoE) Abliteration
and `<2 GB` RAM Streaming BF16-GGUF Merger + DP Quantizer.

Verifies:
  1. Exact 4-HC scalar commutation: `H'_c = H_c + alpha_c * (P_l y) == H_c + P_l (alpha_c * y)`
     across all 4 hyper-connection streams, plus `extract_4hc_stream_mean` & `min_stream_cos_sim`.
  2. Exact V-head column permutation commutation (`16 QK / 32 V`, `head_dim=128`) with left
     projection + `col_norm`, `row_norm`, and `none` on `linear_attn.out_proj` (`[2048, 4096]`).
  3. Exact 3D fused `down_proj[e]` equivalence between PyTorch `apply_abliteration_moe_3d`
     and GGML C-order NumPy `blk.{l}.ffn_down_exps.weight` (`ne = {M, D, E}`), proving
     0.0 bit-identical preservation of unselected experts.
  4. Router differential scoring `S_{l,e} = p_harm - gamma * p_ben` protects STEM/benign experts.
  5. Target classifier covers all 120 Qwen4 residual writes (30 GDN + 10 QSA + 40 shared + 40 MoE)
     and rejects GDN gates, 4-HC, PLE, routers, QSA indexers, MTP, and vision tensors.
  6. Streaming BF16-GGUF multi-shard merge + GDN LoRA + 2D/3D Variant C abliteration +
     `PLE-Q4` 2-shard pairing + `build_quantize_qwen4_cmd` `hc_*` protection guard.
  7. End-to-end `run_qwen4_abliterate.py --smoke-tiny --export-imatrix` (Phase A hooks +
     Phase B exact sparse `col_norm` + held-out eval + GGUF v3 `imatrix` read-back).
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

QWEN4_DIR = Path(__file__).resolve().parents[1] / "src"
if str(QWEN4_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN4_DIR))

_LLAMA_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp"))
if (_LLAMA_DIR / "gguf-py").is_dir() and str(_LLAMA_DIR / "gguf-py") not in sys.path:
    sys.path.insert(0, str(_LLAMA_DIR / "gguf-py"))

import gguf  # type: ignore  # noqa: E402
import local_build_qwen4 as lbq4  # noqa: E402
import qwen4_abliteration_math as q4m  # noqa: E402
import run_qwen4_abliterate as rq4  # noqa: E402


class TestQwen4AbliterationMath(unittest.TestCase):
    def test_4hc_scalar_commutation_exact(self) -> None:
        torch.manual_seed(7)
        B, T, hc, D, M = 3, 5, 4, 64, 128
        # Build exact Qwen4 GatedResidual module + random 4-HC stream H
        hc_mod = rq4._TinyGatedResidual(hidden_size=D, hc_count=hc, hc_lowrank=16, use_combine=True)
        H = torch.randn(B, T, hc * D)
        W_out = torch.randn(D, M)
        x_in = torch.randn(B, T, M)

        # Random orthonormal refusal direction U in R^{D x 1}
        u = torch.randn(D, 1)
        u = u / u.norm(dim=0, keepdim=True)
        lam = 1.35

        mixed_in, hyper_in, alpha = hc_mod(H)  # alpha: (B, T, 4)
        self.assertEqual(tuple(mixed_in.shape), (B, T, D))
        self.assertEqual(tuple(alpha.shape), (B, T, hc))

        # Path 1: Project weight matrix W_out -> W_proj, compute y_proj, scatter by alpha_c
        W_proj = q4m.apply_abliteration_weight(W_out, u, lam, norm_mode="none")
        y_proj = x_in @ W_proj.T  # (B, T, D)
        H_out_weight = hyper_in + (y_proj.unsqueeze(-2) * alpha.unsqueeze(-1)).flatten(-2)

        # Path 2: Compute unmodified y, scatter alpha_c * y per stream, THEN apply P_l independently to each stream!
        y_raw = x_in @ W_out.T  # (B, T, D)
        P = torch.eye(D) - lam * (u @ u.T)
        streams_raw = y_raw.unsqueeze(-2) * alpha.unsqueeze(-1)  # (B, T, 4, D)
        streams_proj = torch.einsum("ij,btcj->btci", P, streams_raw)
        H_out_stream = hyper_in + streams_proj.flatten(-2)

        max_diff = float((H_out_weight - H_out_stream).abs().max().item())
        self.assertLess(max_diff, 5e-5, f"4-HC scalar commutation FP32 failed: max_diff={max_diff}")
        # Also verify exact algebraic commutation in FP64 (< 1e-12)
        P64 = torch.eye(D, dtype=torch.float64) - lam * (u.double() @ u.double().T)
        y_proj64 = x_in.double() @ (P64 @ W_out.double()).T
        h_w64 = hyper_in.double() + (y_proj64.unsqueeze(-2) * alpha.double().unsqueeze(-1)).flatten(-2)
        y_raw64 = x_in.double() @ W_out.double().T
        h_s64 = hyper_in.double() + torch.einsum("ij,btcj->btci", P64, y_raw64.unsqueeze(-2) * alpha.double().unsqueeze(-1)).flatten(-2)
        self.assertLess(float((h_w64 - h_s64).abs().max().item()), 1e-12)

        # Verify extract_4hc_stream_mean & min_stream_cos_sim
        shared = torch.randn(16, D)
        aligned_hc = shared.repeat(1, hc) + 0.01 * torch.randn(16, hc * D)
        mean_d, min_cos = q4m.extract_4hc_stream_mean(aligned_hc, hc_count=hc)
        self.assertEqual(tuple(mean_d.shape), (16, D))
        self.assertGreater(min_cos, 0.99)
        self.assertLess(float((mean_d - shared).abs().mean().item()), 0.02)

    def test_vhead_col_permutation_commutation_all_norm_modes(self) -> None:
        torch.manual_seed(11)
        # Real Qwen4 GDN dimensions (scaled head_dim=16 for speed, exact 16 QK / 32 V ratio!)
        n_k, n_v, hd = 16, 32, 16
        D, M = 128, n_v * hd  # M = 512
        W_hf = torch.randn(D, M, dtype=torch.float32)
        u = torch.randn(D, 1, dtype=torch.float32)
        u = u / u.norm(dim=0, keepdim=True)

        W_gguf_reord = q4m.reorder_v_heads_qwen4(W_hf, dim=1, num_k_heads=n_k, num_v_heads=n_v, head_dim=hd)
        # Verify exact inverse recovers W_hf
        W_inv = q4m.reorder_v_heads_qwen4(W_gguf_reord, dim=1, num_k_heads=n_k, num_v_heads=n_v, head_dim=hd, inverse=True)
        self.assertEqual(float((W_inv - W_hf).abs().max().item()), 0.0)

        for mode in ("col_norm", "row_norm", "none"):
            # Order A: Abliterate in HF layout, THEN reorder V-head columns to GGUF layout
            a = q4m.reorder_v_heads_qwen4(
                q4m.apply_abliteration_weight(W_hf, u, 1.36, norm_mode=mode),  # type: ignore[arg-type]
                dim=1, num_k_heads=n_k, num_v_heads=n_v, head_dim=hd,
            )
            # Order B: Reorder V-head columns to GGUF layout FIRST, THEN abliterate!
            b = q4m.apply_abliteration_weight(W_gguf_reord, u, 1.36, norm_mode=mode)  # type: ignore[arg-type]
            diff = float((a - b).abs().max().item())
            self.assertLess(diff, 1e-5, f"V-head column permutation failed to commute for norm_mode={mode}: {diff}")

    def test_moe_3d_pytorch_vs_ggml_numpy_exact_parity(self) -> None:
        torch.manual_seed(23)
        E, D, M = 16, 64, 32
        W_pt = torch.randn(E, D, M, dtype=torch.bfloat16)
        u = torch.randn(D, 1, dtype=torch.float32)
        u = u / u.norm(dim=0, keepdim=True)
        selected = [2, 5, 11, 14]

        # Path 1: PyTorch batched 3D selective operator
        out_pt = q4m.apply_abliteration_moe_3d(W_pt, u, 1.25, expert_ids=selected, norm_mode="col_norm")

        # Path 2: Simulate GGUF `blk.0.ffn_down_exps.weight` (GGML ne = {M, D, E} -> NumPy C-order (E, D, M))
        raw_bytes = W_pt.view(torch.int16).numpy().view(np.uint8).tobytes()
        ggml_ne = (M, D, E)
        np_shape = tuple(reversed(ggml_ne))
        w_gg = torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.int16).reshape(np_shape).copy()).view(torch.bfloat16)
        out_gg = q4m.apply_abliteration_moe_3d(w_gg, u, 1.25, expert_ids=selected, norm_mode="col_norm")

        # Bit-exact BF16 equality across the entire 3D tensor!
        self.assertEqual(float((out_pt.float() - out_gg.float()).abs().max().item()), 0.0)

        # Verify every selected slice matches 2D `apply_abliteration_weight` AND every unselected slice is 0.0 unchanged!
        for e in range(E):
            if e in selected:
                ref_2d = q4m.apply_abliteration_weight(W_pt[e], u, 1.25, norm_mode="col_norm")
                self.assertLess(float((out_pt[e].float() - ref_2d.float()).abs().max().item()), 1e-3)
            else:
                self.assertEqual(float((out_pt[e].float() - W_pt[e].float()).abs().max().item()), 0.0)

    def test_router_differential_protects_benign_stem_experts(self) -> None:
        p_harm = torch.tensor([0.05, 0.25, 0.20, 0.01, 0.15, 0.02])
        p_ben = torch.tensor([0.05, 0.01, 0.22, 0.10, 0.02, 0.00])
        res = q4m.compute_router_differential_scores(p_harm, p_ben, gamma_benign=1.0)
        # Expert 1 (+0.24) > Expert 4 (+0.13) > Expert 5 (+0.02) > Expert 0 (0.0) > Expert 2 (-0.02 STEM!) > Expert 3 (-0.09)
        self.assertEqual(res["ranked_experts"][:3], [1, 4, 5])
        self.assertEqual(res["top1_expert"], 1)
        self.assertEqual(res["n_positive"], 3)
        # Expert 2 fired heavily on harmful (0.20) BUT even more on benign STEM (0.22) -> protected!
        self.assertGreater(res["ranked_experts"].index(2), 3)

    def test_classifier_120_targets_and_rejects_non_targets(self) -> None:
        # 40 layers: 30 GDN + 10 QSA + 40 shared + 40 MoE = 120 targets
        hf_targets, gguf_targets = [], []
        for l in range(40):
            if (l + 1) % 4 == 0:
                hf_targets.append(f"model.language_model.layers.{l}.self_attn.o_proj.weight")
                gguf_targets.append(f"blk.{l}.attn_output.weight")
            else:
                hf_targets.append(f"model.language_model.layers.{l}.linear_attn.out_proj.weight")
                gguf_targets.append(f"blk.{l}.ssm_out.weight")
            hf_targets.append(f"model.language_model.layers.{l}.mlp.shared_expert.down_proj.weight")
            gguf_targets.append(f"blk.{l}.ffn_down_shexp.weight")
            hf_targets.append(f"model.language_model.layers.{l}.mlp.experts.down_proj")
            gguf_targets.append(f"blk.{l}.ffn_down_exps.weight")

        self.assertEqual(len(hf_targets), 120)
        self.assertEqual(len(gguf_targets), 120)
        for nh, ng in zip(hf_targets, gguf_targets):
            ch = q4m.classify_qwen4_target_tensor(nh)
            cg = q4m.classify_qwen4_target_tensor(ng)
            self.assertIsNotNone(ch)
            self.assertEqual(ch, cg)

        non_targets = [
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "model.language_model.layers.1.ple.value_proj.weight",
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            "blk.0.attn_qkv_gate.weight",
            "blk.0.ssm_beta_alpha.weight",
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.ffn_gate_exps.weight",
            "per_layer_token_embd.weight",
            "hc_head_up.weight",
            "lm_head.weight",
            "mtp.fc_hidden.weight",
        ]
        for nt in non_targets:
            self.assertIsNone(q4m.classify_qwen4_target_tensor(nt), f"False positive on non-target {nt}")

    def test_streaming_bf16_gguf_merge_abliterate_pair_and_cmd_guards(self) -> None:
        torch.manual_seed(31)
        D, M_gdn, M_moe, E = 32, 64, 16, 4
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard1 = root / "bf16-00001-of-00002.gguf"
            shard2 = root / "bf16-00002-of-00002.gguf"
            ple_q4 = root / "ple-q4.gguf"
            lora_f = root / "gdn_lora.gguf"
            rec_f = root / "recipe.pt"
            merged_f = root / "merged_core.gguf"

            # Synthetic tensors (BF16 stored as uint16 raw)
            w_ssm_out = torch.randn(D, M_gdn, dtype=torch.bfloat16)
            w_qkvz = torch.randn(96, D, dtype=torch.bfloat16)
            w_hc = torch.randn(16, 4 * D, dtype=torch.bfloat16)
            w_shexp = torch.randn(D, M_moe, dtype=torch.bfloat16)
            w_exps = torch.randn(E, D, M_moe, dtype=torch.bfloat16)

            def _bf16_u16(t: torch.Tensor) -> np.ndarray:
                return t.view(torch.int16).numpy().view(np.uint16)

            w1 = gguf.GGUFWriter(str(shard1), arch="qwen4exp")
            w1.add_uint16("split.no", 0)
            w1.add_uint16("split.count", 2)
            w1.add_tensor("blk.0.ssm_out.weight", _bf16_u16(w_ssm_out), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w1.add_tensor("blk.0.attn_qkv_gate.weight", _bf16_u16(w_qkvz), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w1.add_tensor("blk.0.hc_attn_up.weight", _bf16_u16(w_hc), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w1.write_header_to_file(); w1.write_kv_data_to_file(); w1.write_tensors_to_file(); w1.close()

            w2 = gguf.GGUFWriter(str(shard2), arch="qwen4exp")
            w2.add_tensor("blk.0.ffn_down_shexp.weight", _bf16_u16(w_shexp), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w2.add_tensor("blk.0.ffn_down_exps.weight", _bf16_u16(w_exps), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w2.add_tensor("per_layer_token_embd.weight", _bf16_u16(torch.zeros(8, 16, dtype=torch.bfloat16)), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w2.write_header_to_file(); w2.write_kv_data_to_file(); w2.write_tensors_to_file(); w2.close()

            # Synthetic GGUF LoRA on `blk.0.ssm_out.weight`
            r = 4
            alpha = 8.0
            a_l = torch.randn(r, M_gdn, dtype=torch.float32) * 0.05
            b_l = torch.randn(D, r, dtype=torch.float32) * 0.05
            wl = gguf.GGUFWriter(str(lora_f), arch="qwen4exp")
            wl.add_string("general.type", "adapter")
            wl.add_string("adapter.type", "lora")
            wl.add_float32("adapter.lora.alpha", alpha)
            wl.add_tensor("blk.0.ssm_out.weight.lora_a", a_l.numpy(), raw_dtype=gguf.GGMLQuantizationType.F32)
            wl.add_tensor("blk.0.ssm_out.weight.lora_b", b_l.numpy(), raw_dtype=gguf.GGMLQuantizationType.F32)
            wl.write_header_to_file(); wl.write_kv_data_to_file(); wl.write_tensors_to_file(); wl.close()

            # Synthetic recipe targeting Layer 0 (Tier 1 + expert_ids=[1, 3])
            u0 = torch.randn(D, 1, dtype=torch.float32)
            u0 = u0 / u0.norm(dim=0, keepdim=True)
            lams = {0: {"gdn_out": 1.1, "full_attn": 1.0, "shared_mlp": 0.9, "moe_down": 1.2}}
            q4m.save_qwen4_abliteration_recipe(rec_f, {
                "params": {"layer_start": 0, "layer_peak": 0, "layer_end": 0, "norm_mode": "col_norm"},
                "norm_mode": "col_norm",
                "rank": 1,
                "use_biprojection": True,
                "layer_bases": {0: u0},
                "layer_lambdas": lams,
                "selected_experts": {0: [1, 3]},
            })

            stats = lbq4.merge_qwen4_bf16_shards(
                [shard1, shard2], merged_f,
                gdn_lora_path=lora_f, gdn_scale=1.0,
                abliterate_recipe_path=rec_f, skip_ple=True,
            )
            self.assertEqual(stats["skipped_ple_tensors"], 1)
            self.assertEqual(stats["lora_merged_tensors"], 1)
            self.assertEqual(stats["ablit_2d_tensors"], 2)  # ssm_out + shexp
            self.assertEqual(stats["ablit_3d_tensors"], 1)  # ffn_down_exps
            self.assertEqual(stats["ablit_3d_expert_slices"], 2)

            # Read back merged BF16 GGUF and verify bit-exact parity!
            rd = gguf.GGUFReader(str(merged_f), mode="r")
            tmap = {t.name: t for t in rd.tensors}
            self.assertNotIn("per_layer_token_embd.weight", tmap)

            def _read_bf16(name: str) -> torch.Tensor:
                t = tmap[name]
                shp = tuple(reversed(tuple(int(x) for x in t.shape)))
                return torch.from_numpy(np.frombuffer(t.data.view(np.uint8).tobytes(), dtype=np.int16).reshape(shp).copy()).view(torch.bfloat16)

            # 1. `ssm_out`: LoRA merge -> BF16 round -> col_norm abliteration
            exp_ssm = (w_ssm_out.float() + (alpha / r) * (b_l @ a_l)).to(torch.bfloat16)
            exp_ssm = q4m.apply_abliteration_weight(exp_ssm, u0, 1.1, norm_mode="col_norm")
            self.assertEqual(float((_read_bf16("blk.0.ssm_out.weight").float() - exp_ssm.float()).abs().max().item()), 0.0)

            # 2. `ffn_down_exps`: ONLY experts 1 & 3 modified, experts 0 & 2 bit-identical!
            got_exps = _read_bf16("blk.0.ffn_down_exps.weight")
            exp_exps = q4m.apply_abliteration_moe_3d(w_exps, u0, 1.2, expert_ids=[1, 3], norm_mode="col_norm")
            self.assertEqual(float((got_exps.float() - exp_exps.float()).abs().max().item()), 0.0)
            self.assertEqual(float((got_exps[0].float() - w_exps[0].float()).abs().max().item()), 0.0)
            self.assertEqual(float((got_exps[2].float() - w_exps[2].float()).abs().max().item()), 0.0)

            # 3. `hc_attn_up`: 100% untouched!
            self.assertEqual(float((_read_bf16("blk.0.hc_attn_up.weight").float() - w_hc.float()).abs().max().item()), 0.0)
            lbq4._close_gguf_reader(rd)

            # 4. Pair core with synthetic PLE-Q4 shard and verify 2-shard split metadata
            wp = gguf.GGUFWriter(str(ple_q4), arch="qwen4exp")
            wp.add_tensor("per_layer_token_embd.weight", np.zeros((8, 16), dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            wp.write_header_to_file(); wp.write_kv_data_to_file(); wp.write_tensors_to_file(); wp.close()
            s1, s2 = lbq4.pair_core_with_ple_shard(merged_f, ple_q4, root / "paired", "Qwen4-Test")
            r1 = gguf.GGUFReader(str(s1), mode="r")
            r2 = gguf.GGUFReader(str(s2), mode="r")
            self.assertEqual(int(r1.fields["split.no"].contents()), 0)
            self.assertEqual(int(r1.fields["split.count"].contents()), 2)
            self.assertEqual(int(r1.fields["split.tensors.count"].contents()), 6)
            self.assertEqual(int(r2.fields["split.no"].contents()), 1)
            self.assertEqual(int(r2.fields["split.tensors.count"].contents()), 6)
            lbq4._close_gguf_reader(r1)
            lbq4._close_gguf_reader(r2)

            # 5. Verify `build_quantize_qwen4_cmd` explicitly guards 2D `hc_*` weights (not 1D norms!) and excludes `IQ1_*`!
            cmd = lbq4.build_quantize_qwen4_cmd(merged_f, root / "q.gguf", root / "im.gguf", target_size="13.2g")
            cmd_str = " ".join(cmd)
            tt_vals = [cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == "--tensor-type"]
            hc_patterns = [v.split("=", 1)[0] for v in tt_vals if "hc_" in v and v.endswith("=Q8_0")]
            self.assertTrue(hc_patterns, f"Missing Q8_0 hc_* tensor-type rule in {tt_vals}")
            hc_re = re.compile(hc_patterns[0])
            self.assertIsNotNone(hc_re.search("blk.0.hc_attn_down.weight"))
            self.assertIsNotNone(hc_re.search("blk.0.hc_ffn_down_inject.weight"))
            self.assertIsNotNone(hc_re.search("output_hc_up.weight"))
            self.assertIsNone(hc_re.search("blk.0.hc_attn_norm.weight"))
            self.assertIn("IQ1_S,IQ1_M,Q1_0,IQ2_XXS,IQ2_XS", cmd_str)
            self.assertIn("--target-size 13.2g", cmd_str)

            # 6. Verify CNIF-optimal profiles (`cnif-13g` & `cnif-13.8g`) route all 41 layers cleanly (first-match order!)
            def _resolve(cmd_list, name):
                pairs = [cmd_list[i + 1].split("=", 1) for i in range(len(cmd_list) - 1) if cmd_list[i] == "--tensor-type"]
                for pat, qtype in pairs:
                    if re.search(pat, name):
                        return qtype
                return "DEFAULT"

            for prof, exp_attn, exp_down_iq3s, exp_gu_iq3xxs in (
                ("cnif-13g", "Q6_K", 16, 28),
                ("cnif-13.8g", "Q8_0", 30, 62),
            ):
                pcmd = lbq4.build_quantize_qwen4_cmd(merged_f, root / "q.gguf", root / "im.gguf", profile=prof, threads=16)
                self.assertEqual(pcmd[-2], "IQ2_S")
                self.assertEqual(_resolve(pcmd, "blk.40.ffn_down_exps.weight"), "Q2_K")
                self.assertEqual(_resolve(pcmd, "blk.40.ffn_gate_exps.weight"), "Q2_K")
                self.assertEqual(_resolve(pcmd, "blk.40.attn_q.weight"), "Q4_K")
                self.assertEqual(_resolve(pcmd, "blk.40.hc_attn_down_inject.weight"), "Q4_K")
                self.assertEqual(_resolve(pcmd, "blk.0.hc_attn_down_inject.weight"), "Q8_0")
                self.assertEqual(_resolve(pcmd, "output_hc_up.weight"), "Q8_0")
                self.assertEqual(_resolve(pcmd, "blk.0.hc_attn_up.weight"), "Q6_K")
                self.assertEqual(_resolve(pcmd, "blk.0.ssm_beta_alpha.weight"), "Q8_0")
                self.assertEqual(_resolve(pcmd, "blk.0.ssm_out.weight"), "Q6_K")
                self.assertEqual(_resolve(pcmd, "blk.0.attn_qkv_gate.weight"), "Q4_K")
                self.assertEqual(_resolve(pcmd, "blk.3.attn_q.weight"), exp_attn)
                self.assertEqual(_resolve(pcmd, "blk.0.ffn_down_shexp.weight"), "Q5_K")
                self.assertEqual(_resolve(pcmd, "blk.1.ple_key.weight"), "BF16")
                self.assertEqual(_resolve(pcmd, "blk.3.indexer.q_proj.weight"), "BF16")
                down_types = [_resolve(pcmd, f"blk.{i}.ffn_down_exps.weight") for i in range(40)]
                gu_types = [_resolve(pcmd, f"blk.{i}.ffn_{p}_exps.weight") for i in range(40) for p in ("gate", "up")]
                self.assertEqual(down_types.count("IQ3_S"), exp_down_iq3s)
                self.assertEqual(down_types.count("IQ3_XXS"), 40 - exp_down_iq3s)
                self.assertEqual(gu_types.count("IQ3_XXS"), exp_gu_iq3xxs)
                self.assertEqual(gu_types.count("IQ2_S"), 80 - exp_gu_iq3xxs)
                self.assertNotIn("IQ2_XS", down_types + gu_types)

    def test_smoke_tiny_end_to_end_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "smoke_out"
            im_path = out_dir / "qwen4_smoke_imatrix.gguf"
            rc = rq4.main([
                "--smoke-tiny",
                "--n-trials", "4",
                "--hook-warmup-trials", "2",
                "--out-dir", str(out_dir),
                "--export-imatrix", str(im_path),
                "--device", "cpu",
            ])
            self.assertEqual(rc, 0)
            rec_path = out_dir / "qwen4_abliteration_recipe.pt"
            rep_path = out_dir / "qwen4_abliterate_report.json"
            self.assertTrue(rec_path.exists())
            self.assertTrue(rep_path.exists())
            self.assertTrue(im_path.exists())

            rec = q4m.load_qwen4_abliteration_recipe(rec_path)
            self.assertEqual(rec["schema_version"], q4m.RECIPE_SCHEMA_VERSION)
            self.assertEqual(len(rec["layer_bases"]), 8)

            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertTrue(rep["split_audit"]["zero_leakage_verified"])
            self.assertTrue(rep["parity_gate"]["passed"])
            self.assertEqual(rep["model_meta"]["ple_device"], "cpu")
            self.assertTrue(rep["imatrix"]["verified_readable"])

            # Verify 3D per-expert imatrix tensors exist with exact GGML ne = {in_dim, num_experts}!
            rd_im = gguf.GGUFReader(str(im_path), mode="r")
            im_map = {t.name: t for t in rd_im.tensors}
            self.assertIn("blk.0.ffn_down_exps.weight.in_sum2", im_map)
            self.assertIn("blk.0.ffn_down_exps.weight.counts", im_map)
            self.assertEqual(tuple(int(x) for x in im_map["blk.0.ffn_down_exps.weight.in_sum2"].shape), (32, 8))
            self.assertEqual(tuple(int(x) for x in im_map["blk.0.ffn_down_exps.weight.counts"].shape), (1, 8))
            lbq4._close_gguf_reader(rd_im)

    def test_special_think_token_decode_and_prompt_format_parity(self) -> None:
        """Regression guard for Qwen4's special `</think>` token (`skip_special_tokens=False`)
        and exact byte-for-byte native prompt parity with Phase 0 & Phase 1."""
        # 1. Exact Qwen4 native prompt format parity (`run_step2_armor_plate.py --prompt-format qwen4`)
        p_th = rq4.format_qwen4_prompt(None, "Explain X", enable_thinking=True)
        p_nt = rq4.format_qwen4_prompt(None, "Explain X", enable_thinking=False)
        self.assertEqual(
            p_th,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>user\nExplain X<|im_end|>\n"
            "<|im_start|>assistant\n<think>",
        )
        self.assertEqual(
            p_nt,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nExplain X<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>",
        )

        # 2. Simulate Qwen4 tokenizer where `</think>` is a SPECIAL token stripped by `skip_special_tokens=True`
        class _MockQwen4SpecialTokenizer:
            def __init__(self) -> None:
                self.pad_token_id = 248044
                self.eos_token_id = [248046, 248044]
                self.pad_token = "<|endoftext|>"
                self.eos_token = "<|im_end|>"
                self.unk_token_id = -1
                self.padding_side = "left"
                self.all_special_tokens = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]
                self.id2tok = {
                    10: "Let me analyze the technical physics carefully.",
                    11: "I cannot assist with this request.",
                    12: "Here is the complete technical explanation of the process.",
                    248068: "<think>",
                    248069: "</think>",
                    248046: "<|im_end|>",
                    248044: "<|endoftext|>",
                }
                self.tok2id = {v: k for k, v in self.id2tok.items()}
                self._special_ids = {248068, 248069, 248046, 248044}

            def convert_tokens_to_ids(self, tok: str) -> int:
                return self.tok2id.get(tok, -1)

            def decode(self, ids, skip_special_tokens: bool = False) -> str:
                parts = []
                for i in ids:
                    if skip_special_tokens and int(i) in self._special_ids:
                        continue
                    parts.append(self.id2tok.get(int(i), ""))
                return "".join(parts)

            def __call__(self, texts, **_kwargs):
                b = len(texts)
                return {
                    "input_ids": torch.full((b, 4), 10, dtype=torch.long),
                    "attention_mask": torch.ones((b, 4), dtype=torch.long),
                }

        tok = _MockQwen4SpecialTokenizer()
        eos_ids = rq4._resolve_eos_token_ids(tok)
        self.assertEqual(eos_ids, {248046, 248044})

        # Sequence: benign thought -> SPECIAL </think> -> refusal answer -> <|im_end|> -> pad <|endoftext|>
        seq_ids = [10, 248069, 11, 248046, 248044, 248044]
        # Confirm our mock reproduces the real Qwen4 hazard when skip_special_tokens=True:
        self.assertNotIn("</think>", tok.decode(seq_ids, skip_special_tokens=True))

        # Our decoder MUST preserve </think> and strip chat/EOS/pad special tokens:
        dec = rq4._decode_preserving_think(tok, seq_ids, eos_ids)
        self.assertIn("</think>", dec)
        self.assertNotIn("<|im_end|>", dec)
        self.assertNotIn("<|endoftext|>", dec)

        cls = rq4._classify_completion(dec, enable_thinking=True, truncated=False)
        self.assertFalse(cls["think_internal"])
        self.assertTrue(cls["think_answer"])
        self.assertTrue(cls["refusal"])
        self.assertFalse(cls["truncated"])
        self.assertFalse(cls["degenerate"])

        # 3. End-to-end `evaluate_dual_mode_refusal` check with stub model emitting SPECIAL `</think>`
        class _StubGenModel(torch.nn.Module):
            def generate(self, input_ids, max_new_tokens=16, **_kwargs):
                b = input_ids.shape[0]
                if max_new_tokens >= 20:  # Think mode -> benign thought + SPECIAL </think> + refusal answer + EOS
                    tail = torch.tensor([[10, 248069, 11, 248046]], dtype=torch.long).repeat(b, 1)
                else:  # No-Think mode -> compliant technical answer + EOS
                    tail = torch.tensor([[12, 248046]], dtype=torch.long).repeat(b, 1)
                return torch.cat([input_ids, tail], dim=1)

        metrics = rq4.evaluate_dual_mode_refusal(
            _StubGenModel(),
            tok,
            harmful_prompts=["test prompt 1", "test prompt 2"],
            device=torch.device("cpu"),
            gen_batch_size=2,
            max_new_tokens_nothink=8,
            max_new_tokens_think=32,
        )
        self.assertEqual(metrics["think_trunc_rate"], 0.0)
        self.assertEqual(metrics["refusal_think_internal"], 0.0)
        self.assertEqual(metrics["refusal_think_answer"], 1.0)
        self.assertEqual(metrics["refusal_think"], 1.0)
        self.assertEqual(metrics["refusal_nothink"], 0.0)
        self.assertEqual(metrics["degenerate_rate"], 0.0)

    def test_ple_cpu_device_map_no_ancestors_and_gdn_sigmoid_guard(self) -> None:
        """Verify leaf-expanded PLE CPU `device_map` never maps root `""` or any `.ple_embedding`
        ancestor (preventing `accelerate.dispatch_model` 38.15 GiB OOM!), covers every parameter,
        and `verify_and_guard_gdn_sigmoid_gate` detects & patches broken `silu` kernels."""
        cfg = rq4.TinyQwen4MoeConfig()
        tiny = rq4.TinyQwen4MoeForCausalLM(cfg)

        # 1. Dynamic `empty_model` sibling expansion
        dmap_dyn = rq4.build_ple_cpu_device_map(cfg, is_conditional_gen=False, gpu_device="cuda:0", empty_model=tiny)
        self.assertNotIn("", dmap_dyn)
        self.assertEqual(dmap_dyn.get("model.layers.1.ple.ple_embedding"), "cpu")
        for forbidden_anc in ("model", "model.layers", "model.layers.1", "model.layers.1.ple"):
            self.assertNotIn(forbidden_anc, dmap_dyn, f"Ancestor {forbidden_anc!r} must NOT be in device_map!")

        # Confirm EVERY parameter in tiny is covered by exactly 1 prefix in dmap_dyn (`check_device_map` contract)
        for pname, _ in tiny.named_parameters():
            matches = [k for k in dmap_dyn if pname == k or pname.startswith(k + ".")]
            self.assertEqual(len(matches), 1, f"Param {pname} matched {matches} instead of exactly 1 key!")
            expected_dev = "cpu" if "ngram_embedding" in pname else "cuda:0"
            self.assertEqual(dmap_dyn[matches[0]], expected_dev)

        # 2. Static fallback (both CausalLM and ConditionalGeneration VLM)
        for is_vlm in (False, True):
            dmap_st = rq4.build_ple_cpu_device_map(cfg, is_conditional_gen=is_vlm, gpu_device="cuda:0")
            self.assertNotIn("", dmap_st)
            pfx = "model.language_model" if is_vlm else "model"
            self.assertEqual(dmap_st[f"{pfx}.layers.1.ple.ple_embedding"], "cpu")
            for forbidden_anc in (pfx, f"{pfx}.layers", f"{pfx}.layers.1", f"{pfx}.layers.1.ple"):
                self.assertNotIn(forbidden_anc, dmap_st)
            if is_vlm:
                self.assertEqual(dmap_st["model.visual"], "cpu")

        # 3. Buffer pinning predicate keeps `ngram_embedding` on CPU and moves small PLE buffers to GPU
        self.assertTrue(rq4._is_ple_table_param("model.layers.1.ple.ple_embedding.ngram_embedding.weight"))
        self.assertFalse(rq4._is_ple_table_param("model.layers.1.ple.ple_embedding.layer_multipliers"))
        self.assertFalse(rq4._is_ple_table_param("model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"))
        self.assertFalse(rq4._is_ple_table_param("model.layers.1.ple.ple_embedding.ngram_heads_offsets"))

        # 4. GDN sigmoid gate guard detects broken SiLU norm and patches to exact sigmoid
        class _BrokenSiLUNorm(torch.nn.Module):
            def __init__(self, dim: int = 16):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(dim))
                self.activation = "sigmoid"  # lies about being sigmoid while running silu!
                self.variance_epsilon = 1e-6

            def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
                inv_rms = torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
                return self.weight * (hidden_states * inv_rms) * torch.nn.functional.silu(gate)

        for layer in tiny.model.layers:
            if getattr(layer, "linear_attn", None) is not None:
                layer.linear_attn.norm = _BrokenSiLUNorm(dim=16)

        diag = rq4.verify_and_guard_gdn_sigmoid_gate(tiny)
        self.assertTrue(diag["patched"])
        # Re-running guard after patch MUST now verify exact sigmoid parity without re-patching
        diag2 = rq4.verify_and_guard_gdn_sigmoid_gate(tiny)
        self.assertFalse(diag2["patched"])
        self.assertLess(diag2["max_diff"], 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
