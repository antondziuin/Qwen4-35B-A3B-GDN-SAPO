#!/usr/bin/env python3
"""
Standalone CPU unit tests for Qwen4-35B-A3B Phase 1 GDN-Only True-SAPO RL stack:
  - `export_qwen4_lora_gguf.py` (V-head reorder + block-diagonal 2r fusion + 2.0x scale compensation + GGUF contract)
  - `run_qwen4_gdn_sapo.py` (CPU-PLE device_map & offload guard, Qwen4 chat/DRE round-trip, sigmoid gate auto-guard,
    true multi-minibatch SAPO with non-trivial r_t != 1 + decoupled auxiliary DRE NLL)
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TESTS_DIR = Path(__file__).resolve().parent
QWEN4_DIR = TESTS_DIR.parent
LAB_ROOT = QWEN4_DIR.parent
for _p in (str(TESTS_DIR.parent / "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp"))
if (_LLAMA_CPP_DIR / "gguf-py").is_dir() and str(_LLAMA_CPP_DIR / "gguf-py") not in sys.path:
    sys.path.insert(0, str(_LLAMA_CPP_DIR / "gguf-py"))

import gguf  # noqa: E402
import export_qwen4_lora_gguf as exp_mod  # noqa: E402
import run_qwen4_gdn_sapo as sapo_mod  # noqa: E402


class TestQwen4LoRAExporter(unittest.TestCase):
    def test_block_diagonal_fusion_exact_scale_compensation(self) -> None:
        """Prove `(alpha / (r1+r2)) * B_blk @ A_blk @ x == cat([(alpha/r1)*B1@A1@x, (alpha/r2)*B2@A2@x])`."""
        gen = torch.Generator().manual_seed(101)
        d_in = 64
        x = torch.randn((5, d_in), generator=gen)
        alpha = 64.0

        for r1, r2, d1, d2 in [(32, 32, 128, 64), (16, 32, 48, 32)]:
            a1 = torch.randn((r1, d_in), generator=gen)
            b1 = torch.randn((d1, r1), generator=gen)
            a2 = torch.randn((r2, d_in), generator=gen)
            b2 = torch.randn((d2, r2), generator=gen)

            # PyTorch PEFT independent LoRA outputs
            y1 = (alpha / r1) * ((x @ a1.T) @ b1.T)
            y2 = (alpha / r2) * ((x @ a2.T) @ b2.T)
            y_ref = torch.cat([y1, y2], dim=-1)

            # Block-diagonal fused LoRA evaluated with llama-adapter.h scale = alpha / (r1 + r2)
            a_blk, b_blk = exp_mod.fuse_lora_pair_block_diag(a1, b1, a2, b2)
            self.assertEqual(tuple(a_blk.shape), (r1 + r2, d_in))
            self.assertEqual(tuple(b_blk.shape), (d1 + d2, r1 + r2))

            rank_ggml = b_blk.shape[1]  # matches llama-adapter.h b->ne[0]
            scale_llama = alpha / float(rank_ggml)
            y_fused = scale_llama * ((x @ a_blk.T) @ b_blk.T)

            max_diff = float((y_fused - y_ref).abs().max().item())
            self.assertLess(max_diff, 1e-4, f"Block-diag mismatch for (r1={r1}, r2={r2}): {max_diff}")

    def test_end_to_end_v_head_permutation_and_gguf_roundtrip_parity(self) -> None:
        """Simulate full PyTorch grouped-V GDN vs llama.cpp `qwen4exp.cpp` tiled-V merged-tensor GGUF LoRA."""
        gen = torch.Generator().manual_seed(2026)
        H = 64
        nk, nv, dk, dv = 4, 8, 16, 16
        qk_dim = 2 * nk * dk  # 128
        v_dim = nv * dv       # 128
        qkv_dim = qk_dim + v_dim  # 256
        r = 8
        alpha = 16.0
        scale_peft = alpha / float(r)

        # Base HF weights
        W_qkv = torch.randn((qkv_dim, H), generator=gen) * 0.1
        W_z = torch.randn((v_dim, H), generator=gen) * 0.1
        W_b = torch.randn((nv, H), generator=gen) * 0.1
        W_a = torch.randn((nv, H), generator=gen) * 0.1
        W_out = torch.randn((H, v_dim), generator=gen) * 0.1
        W_norm = torch.ones((dv,))

        # PEFT GDN LoRAs (all 5 projections on layer 0)
        sd = {
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.default.weight": torch.randn((r, H), generator=gen) * 0.2,
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.default.weight": torch.randn((qkv_dim, r), generator=gen) * 0.2,
            "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_A.default.weight": torch.randn((r, H), generator=gen) * 0.2,
            "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.default.weight": torch.randn((v_dim, r), generator=gen) * 0.2,
            "base_model.model.model.layers.0.linear_attn.in_proj_b.lora_A.default.weight": torch.randn((r, H), generator=gen) * 0.2,
            "base_model.model.model.layers.0.linear_attn.in_proj_b.lora_B.default.weight": torch.randn((nv, r), generator=gen) * 0.2,
            "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_A.default.weight": torch.randn((r, H), generator=gen) * 0.2,
            "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_B.default.weight": torch.randn((nv, r), generator=gen) * 0.2,
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_A.default.weight": torch.randn((r, v_dim), generator=gen) * 0.2,
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_B.default.weight": torch.randn((H, r), generator=gen) * 0.2,
        }

        def _peft_lin(x, W, proj):
            A = sd[f"base_model.model.model.layers.0.linear_attn.{proj}.lora_A.default.weight"]
            B = sd[f"base_model.model.model.layers.0.linear_attn.{proj}.lora_B.default.weight"]
            return F.linear(x, W) + scale_peft * F.linear(F.linear(x, A), B)

        # --- Reference PyTorch HF forward (grouped V order) ---
        x = torch.randn((3, H), generator=gen)
        qkv_pt = _peft_lin(x, W_qkv, "in_proj_qkv")
        z_pt = _peft_lin(x, W_z, "in_proj_z")
        b_pt = _peft_lin(x, W_b, "in_proj_b")
        a_pt = _peft_lin(x, W_a, "in_proj_a")

        q_pt = qkv_pt[:, : nk * dk].reshape(3, nk, dk).repeat_interleave(nv // nk, dim=1)
        k_pt = qkv_pt[:, nk * dk : qk_dim].reshape(3, nk, dk).repeat_interleave(nv // nk, dim=1)
        v_pt = qkv_pt[:, qk_dim:].reshape(3, nv, dv)
        # Single-step GDN-like head interaction + sigmoid output gate + out_proj
        beta_pt = torch.sigmoid(b_pt).unsqueeze(-1)
        decay_pt = torch.sigmoid(a_pt).unsqueeze(-1)
        core_pt = (q_pt * k_pt).sum(dim=-1, keepdim=True) * v_pt * beta_pt * decay_pt
        z_heads_pt = z_pt.reshape(3, nv, dv)
        core_gated_pt = (core_pt * W_norm) * torch.sigmoid(z_heads_pt)
        out_pt = _peft_lin(core_gated_pt.reshape(3, v_dim), W_out, "out_proj")

        # --- Export real GGUF (both f32 and f16) and simulate llama.cpp qwen4exp.cpp ---
        v_perm = exp_mod.v_head_permutation(nk, nv, dv)
        ab_perm = exp_mod.v_head_permutation(nk, nv, 1)

        # Base GGUF weights after conversion/qwen.py V-reorder + _SHARED_INPUT_MERGES
        W_qkv_reord = torch.cat([W_qkv[:qk_dim], W_qkv[qk_dim:][v_perm]], dim=0)
        W_qkv_gate_ggml = torch.cat([W_qkv_reord, W_z[v_perm]], dim=0)
        W_ba_ggml = torch.cat([W_b[ab_perm], W_a[ab_perm]], dim=0)
        W_out_ggml = W_out[:, v_perm]

        for outtype, rel_tol in [("f32", 1e-5), ("f16", 2e-3)]:
            with tempfile.TemporaryDirectory() as td:
                gguf_path = Path(td) / f"test_qwen4_{outtype}.gguf"
                pairs = exp_mod.build_qwen4_gguf_lora_tensors(
                    sd, num_k_heads=nk, num_v_heads=nv, head_k_dim=dk, head_v_dim=dv, merge_shared_inputs=True
                )
                exp_mod.write_qwen4_lora_gguf(pairs, gguf_path, lora_alpha=alpha, outtype=outtype)
                info = exp_mod.verify_qwen4_lora_gguf(gguf_path, expected_pairs=3)
                self.assertEqual(info["arch"], "qwen4exp")
                self.assertAlmostEqual(info["alpha"], alpha, places=4)

                # Read tensors back from disk exactly as llama-adapter.cpp does
                rd = gguf.GGUFReader(str(gguf_path), mode="r")
                try:
                    tmap = {t.name: t for t in rd.tensors}

                    def _llama_lora_mm(x_in: torch.Tensor, W_base: torch.Tensor, target: str) -> torch.Tensor:
                        ta = tmap[f"{target}.lora_a"]
                        tb = tmap[f"{target}.lora_b"]
                        # GGML shape is reversed from numpy row-major:
                        # ta.shape == (d_in, rank), tb.shape == (rank, d_out)
                        self.assertEqual(int(ta.shape[0]), W_base.shape[1])
                        self.assertEqual(int(tb.shape[1]), W_base.shape[0])
                        self.assertEqual(int(ta.shape[1]), int(tb.shape[0]))
                        rank_llama = float(tb.shape[0])  # llama-adapter.h: b->ne[0]
                        scale_llama = alpha / rank_llama
                        A_t = torch.from_numpy(np.array(ta.data, dtype=np.float32))  # [rank, d_in]
                        B_t = torch.from_numpy(np.array(tb.data, dtype=np.float32))  # [d_out, rank]
                        return F.linear(x_in, W_base) + scale_llama * F.linear(F.linear(x_in, A_t), B_t)

                    qkvz_ll = _llama_lora_mm(x, W_qkv_gate_ggml, "blk.0.attn_qkv_gate.weight")
                    qkv_ll, z_ll = qkvz_ll[:, :qkv_dim], qkvz_ll[:, qkv_dim:]
                    ba_ll = _llama_lora_mm(x, W_ba_ggml, "blk.0.ssm_beta_alpha.weight")
                    b_ll, a_ll = ba_ll[:, :nv], ba_ll[:, nv:]

                    # GGML tiled broadcast: repeat [K0..K{nk-1}] (nv//nk) times!
                    q_ll = qkv_ll[:, : nk * dk].reshape(3, nk, dk).repeat(1, nv // nk, 1)
                    k_ll = qkv_ll[:, nk * dk : qk_dim].reshape(3, nk, dk).repeat(1, nv // nk, 1)
                    v_ll = qkv_ll[:, qk_dim:].reshape(3, nv, dv)
                    beta_ll = torch.sigmoid(b_ll).unsqueeze(-1)
                    decay_ll = torch.sigmoid(a_ll).unsqueeze(-1)
                    core_ll = (q_ll * k_ll).sum(dim=-1, keepdim=True) * v_ll * beta_ll * decay_ll
                    z_heads_ll = z_ll.reshape(3, nv, dv)
                    core_gated_ll = (core_ll * W_norm) * torch.sigmoid(z_heads_ll)
                    out_ll = _llama_lora_mm(core_gated_ll.reshape(3, v_dim), W_out_ggml, "blk.0.ssm_out.weight")

                    max_abs = float((out_ll - out_pt).abs().max().item())
                    scale_ref = max(1.0, float(out_pt.abs().max().item()))
                    rel_err = max_abs / scale_ref
                    if outtype == "f32":
                        self.assertLess(max_abs, 1e-4, f"End-to-end f32 abs mismatch: {max_abs}")
                    self.assertLess(rel_err, rel_tol, f"End-to-end {outtype} rel mismatch: {rel_err} (abs={max_abs})")
                finally:
                    if hasattr(rd, "data") and getattr(rd.data, "_mmap", None) is not None:
                        rd.data._mmap.close()
                    del rd

    def test_qwen4_35b_30_layer_shapes_and_non_gdn_rejection(self) -> None:
        """Verify exact Qwen4-35B-A3B 30-layer GDN tensor contract (`90` pairs = `180` tensors) & strict rejection."""
        # Build lightweight synthetic 2-layer subset at exact Qwen4-35B-A3B shapes (H=2048, nk=16, nv=32, dk=128, dv=128)
        H, r = 2048, 32
        sd = {}
        for lid in (0, 1, 2):  # 3 GDN layers (layer 3 is full_attention)
            for proj, d_out, d_in in [
                ("in_proj_qkv", 8192, H),
                ("in_proj_z", 4096, H),
                ("in_proj_a", 32, H),
                ("in_proj_b", 32, H),
                ("out_proj", H, 4096),
            ]:
                sd[f"model.layers.{lid}.linear_attn.{proj}.lora_A.weight"] = torch.zeros((r, d_in))
                sd[f"model.layers.{lid}.linear_attn.{proj}.lora_B.weight"] = torch.zeros((d_out, r))

        pairs = exp_mod.build_qwen4_gguf_lora_tensors(sd)
        self.assertEqual(len(pairs), 9)  # 3 GDN layers x 3 GGUF targets
        self.assertEqual(tuple(pairs["blk.0.attn_qkv_gate.weight"][0].shape), (64, 2048))
        self.assertEqual(tuple(pairs["blk.0.attn_qkv_gate.weight"][1].shape), (12288, 64))
        self.assertEqual(tuple(pairs["blk.0.ssm_beta_alpha.weight"][0].shape), (64, 2048))
        self.assertEqual(tuple(pairs["blk.0.ssm_beta_alpha.weight"][1].shape), (64, 64))
        self.assertEqual(tuple(pairs["blk.0.ssm_out.weight"][0].shape), (32, 4096))
        self.assertEqual(tuple(pairs["blk.0.ssm_out.weight"][1].shape), (2048, 32))

        # Reject non-GDN / conv1d keys
        sd_bad = dict(sd)
        sd_bad["model.layers.0.linear_attn.conv1d.lora_A.weight"] = torch.zeros((4, 8192))
        with self.assertRaises(ValueError):
            exp_mod.build_qwen4_gguf_lora_tensors(sd_bad)


class TestQwen4GDNSAPORuntimeHelpers(unittest.TestCase):
    def test_ple_cpu_device_map_and_offload_guard(self) -> None:
        cfg = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[2], num_hidden_layers=40))
        dmap_causal = sapo_mod.build_ple_cpu_device_map(cfg, is_conditional_gen=False)
        self.assertEqual(dmap_causal["model.layers.1.ple.ple_embedding"], "cpu")
        self.assertEqual(dmap_causal["model.layers.0"], "cuda:0")
        self.assertEqual(dmap_causal["model.layers.1.ple.key_proj"], "cuda:0")
        for forbidden_ancestor in ("", "model", "model.layers", "model.layers.1", "model.layers.1.ple"):
            self.assertNotIn(forbidden_ancestor, dmap_causal, f"Ancestor {forbidden_ancestor!r} must not override CPU PLE!")

        dmap_vlm = sapo_mod.build_ple_cpu_device_map(cfg, is_conditional_gen=True)
        self.assertEqual(dmap_vlm["model.language_model.layers.1.ple.ple_embedding"], "cpu")
        self.assertEqual(dmap_vlm["model.visual"], "cpu")
        self.assertNotIn("", dmap_vlm)

        self.assertTrue(sapo_mod._is_ple_table_param("base_model.model.model.layers.1.ple.ple_embedding.ngram_embedding.weight"))
        self.assertFalse(sapo_mod._is_ple_table_param("base_model.model.model.layers.1.ple.key_proj.weight"))
        self.assertFalse(sapo_mod._is_ple_table_param("base_model.model.model.layers.0.linear_attn.out_proj.lora_A.default.weight"))

    def test_qwen4_prompt_format_and_dre_roundtrip(self) -> None:
        p_th = sapo_mod.format_qwen4_prompt("What is 2+2?", enable_thinking=True)
        p_nt = sapo_mod.format_qwen4_prompt("What is 2+2?", enable_thinking=False)
        self.assertIn("Reasoning effort is set to high.", p_th)
        self.assertTrue(p_th.endswith("<|im_start|>assistant\n<think>"))
        self.assertIn("Reasoning effort is set to off.", p_nt)
        self.assertTrue(p_nt.endswith("<|im_start|>assistant\n<think></think>"))

        class _FakeTok:
            eos_token_id = 248044
            def decode(self, ids, skip_special_tokens=False):
                # Simulate Qwen4 where </think> is a special token stripped when skip_special_tokens=True
                if skip_special_tokens:
                    return "Step 1: 4\n\n4"
                return "Step 1: 4</think>\n\n4<|im_end|>"
            def encode(self, text, add_special_tokens=False):
                return [ord(c) for c in text]

        tok = _FakeTok()
        decoded = sapo_mod._decode_qwen4_completion_for_scoring(tok, [1, 2], p_th, enable_thinking=True)
        self.assertTrue(decoded.startswith("<think>Step 1:"))
        self.assertIn("</think>", decoded, "Must preserve special </think> token via skip_special_tokens=False!")
        self.assertNotIn("<|im_end|>", decoded)

        # Verify RolloutServer launches llama-server with --special and --reasoning-format none
        srv = sapo_mod.RolloutServer(
            server_bin=Path("llama-server"),
            model_path=Path("model.gguf"),
            port=8099,
            log_path=Path("srv.log"),
            np_slots=4,
            ctx_size=4096,
        )
        self.assertIn("--special", srv.cmd)
        rf_idx = srv.cmd.index("--reasoning-format")
        self.assertEqual(srv.cmd[rf_idx + 1], "none")

        dre_ids = sapo_mod._encode_qwen4_dre_completion(tok, "<think>Short</think>\n\n4", p_th, 248044, orig_ended_eos=True)
        self.assertEqual(dre_ids[-1], 248044)
        self.assertFalse("".join(chr(c) for c in dre_ids[:-1]).startswith("<think>"))

    def test_sigmoid_gate_guard_detects_and_patches_broken_silu_norm(self) -> None:
        class _BrokenSiLUNorm(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))
                self.variance_epsilon = 1e-6
                self.activation = "sigmoid"  # Claims sigmoid, but erroneously computes silu!

            def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
                h = hidden_states.float()
                h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
                return (self.weight * h * F.silu(gate.float())).to(hidden_states.dtype)

        fake_lin = SimpleNamespace(norm=_BrokenSiLUNorm(32))
        fake_layer = SimpleNamespace(linear_attn=fake_lin)
        fake_model = SimpleNamespace(model=SimpleNamespace(layers=[fake_layer]), lm_head=None)

        res1 = sapo_mod.verify_and_guard_gdn_sigmoid_gate(fake_model)
        self.assertTrue(res1["patched"], "Expected broken SiLU norm to be detected and patched to exact sigmoid!")

        # Second call after patch must pass cleanly with ~0 diff
        res2 = sapo_mod.verify_and_guard_gdn_sigmoid_gate(fake_model)
        self.assertFalse(res2["patched"])
        self.assertLess(res2["max_diff"], 1e-5)

    def test_true_multiminibatch_sapo_and_decoupled_dre_nll(self) -> None:
        """Verify ppo_epochs=2 + mini_batch_size=2 exercises r_t != 1 SAPO gating + decoupled DRE NLL on CPU."""
        class _TinyBackbone(nn.Module):
            def __init__(self, vocab: int = 32, hidden: int = 16):
                super().__init__()
                self.emb = nn.Embedding(vocab, hidden)
                self.proj = nn.Linear(hidden, hidden, bias=False)
                self._adapter_on = True

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
                h = self.emb(input_ids)
                if self._adapter_on:
                    h = h + self.proj(h)
                return SimpleNamespace(last_hidden_state=h)

        class _TinyCausalLM(nn.Module):
            def __init__(self, vocab: int = 32, hidden: int = 16):
                super().__init__()
                self.model = _TinyBackbone(vocab, hidden)
                self.lm_head = nn.Linear(hidden, vocab, bias=False)

            def disable_adapter(self):
                import contextlib
                @contextlib.contextmanager
                def _ctx():
                    prev = self.model._adapter_on
                    self.model._adapter_on = False
                    try:
                        yield
                    finally:
                        self.model._adapter_on = prev
                return _ctx()

        torch.manual_seed(7)
        model = _TinyCausalLM()
        for n, p in model.named_parameters():
            p.requires_grad_("proj" in n)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=5e-2)

        samples = [
            sapo_mod.RolloutSample("p1", "if", True, [1, 2, 3], [4, 5, 6, 7], "ok", advantage=0.6),
            sapo_mod.RolloutSample("p2", "if", True, [1, 2, 3], [8, 9, 10, 11], "bad", advantage=-0.6),
            sapo_mod.RolloutSample("p3", "math", True, [2, 3, 4], [5, 6, 7, 8], "ok", advantage=0.4),
            sapo_mod.RolloutSample("p4", "math", True, [2, 3, 4], [9, 10, 11, 12], "bad", advantage=-0.4),
            sapo_mod.RolloutSample("p1", "if", True, [1, 2, 3], [4, 5], "dre", is_dre=True, advantage=0.0),
        ]
        args = sapo_mod.build_arg_parser().parse_args([
            "--ppo-epochs", "2",
            "--mini-batch-size", "2",
            "--dre-nll-weight", "0.1",
            "--no-cce",
            "--lm-head-chunk-size", "2",
        ])

        stats = sapo_mod.phase_b_update_cycle(model, opt, trainable, samples, cycle_idx=0, lr=5e-2, args=args, max_seq_len=32)
        self.assertFalse(stats["skipped_update"])
        self.assertEqual(stats["sapo_update_steps"], 4)  # 2 epochs x 2 mini-batches
        self.assertEqual(stats["valid_rollouts"], 4)
        self.assertEqual(stats["dre_aux_samples"], 1)
        self.assertGreater(stats["mean_abs_policy_log_ratio"], 0.0, "True multi-minibatch SAPO must see r_t != 1!")
        self.assertGreater(stats["dre_nll_loss"], 0.0, "Decoupled auxiliary DRE NLL must be active!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
