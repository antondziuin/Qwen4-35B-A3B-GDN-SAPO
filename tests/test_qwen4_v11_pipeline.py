"""Comprehensive CPU unit tests for Qwen4-35B-A3B v1.1 GPU-pipeline upgrades:

1. Phase 1 v3 RL (`qwen4_rlvr_v3.py` + `run_qwen4_gdn_sapo.py`):
   - GPQA Diamond zero-overlap dedup (exact, substring, Jaccard >= 0.55, 5-gram >= 0.25)
   - OOD graduate-STEM (`SuperGPQA` / `MMLU-Pro`) MCQ formatting, verification (A..J),
     gentle 6K-8K overlong-CoT damping, and STEM-aware DRE think trimming
   - IFBench No-Think Boost (25% pool share, strict zero-scratchpad-solvable filter,
     <=1024-tok cap, 0/58 IFBench exclusion) + Code DRE/overlong disablement
   - `run_qwen4_gdn_sapo.py` v3 CLI flags & per-item `max_new_tokens` group finalization

2. Phase 2 v3 Heretic-Enhanced Variant C Abliteration (`qwen4_abliteration_math.py`,
   `run_qwen4_abliterate.py`, `apply_edit_basis.py`, `local_build_qwen4.py`):
   - `--freeze-shared-expert` default ON (`w_shared_mlp == 0.0`, shared expert 100% untouched)
     and `--no-freeze-shared-expert` opt-out
   - `--expert-weight-mode affinity_gamma` smooth `(aff/max_aff)^gamma` weighting on top-K_e
     with strict 0.0 donor sparsity on remaining E - K_e experts
   - Tiny `<1 MB` pickle-free `edit_basis.safetensors` + standalone `apply_edit_basis.py`
     bit-exact (`max_abs_diff == 0.0`) BF16 reconstruction (in-memory AND sharded HF dir + GGUF merge!)
   - Quant-aware `--export-top-k 3` Pareto selection (`KLD <= 0.045, deg == 0.0%`)

3. Standalone `blk.40` MTP Draft GGUF Exporter (`export_mtp_draft_gguf.py`):
   - Streaming extraction of `blk.40.*`, stripped `split.*`, 32-byte alignment,
     and cryptographic byte-for-byte SHA-256 verification.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

_LLAMA_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp"))
if (_LLAMA_DIR / "gguf-py").is_dir() and str(_LLAMA_DIR / "gguf-py") not in sys.path:
    sys.path.insert(0, str(_LLAMA_DIR / "gguf-py"))

import gguf  # type: ignore  # noqa: E402
import apply_edit_basis as aeb  # noqa: E402
import export_mtp_draft_gguf as mtp_exp  # noqa: E402
import local_build_qwen4 as lbq4  # noqa: E402
import qwen4_abliteration_math as q4m  # noqa: E402
import qwen4_rlvr_v2 as rlvr2  # noqa: E402
import qwen4_rlvr_v3 as rlvr3  # noqa: E402
import run_qwen4_abliterate as rq4  # noqa: E402
import run_qwen4_gdn_sapo as sapo  # noqa: E402


class TestPhase1V3RLUpgrades(unittest.TestCase):
    def test_gpqa_diamond_zero_overlap_dedup_and_stem_pool(self) -> None:
        gpqa_q1 = (
            "Consider a quantum harmonic oscillator in three dimensions with anisotropic spring "
            "constants kx, ky, kz perturbed by a weak quartic anharmonic coupling lambda x^4. "
            "What is the first-order energy shift of the ground state?"
        )
        gpqa_q2 = (
            "In a catalyzed asymmetric Diels-Alder cycloaddition between cyclopentadiene and "
            "acrolein using a chiral oxazaborolidine catalyst, which endo diastereomer predominates?"
        )
        blocklist = rlvr3.build_gpqa_blocklist_from_questions([gpqa_q1, gpqa_q2], ngram_n=5)
        self.assertEqual(blocklist["n_questions"], 2)

        # 1. Exact match (case/punctuation variant) blocked
        ov1, r1 = rlvr3.is_prompt_overlapping_gpqa(gpqa_q1.upper() + "  ", blocklist)
        self.assertTrue(ov1, f"Expected exact norm overlap, got {r1}")

        # 2. Paraphrased / option-reordered 5-gram / Jaccard copy blocked
        para = (
            "Suppose we have a quantum harmonic oscillator in three dimensions with anisotropic "
            "spring constants kx ky kz perturbed by a weak quartic coupling; compute the shift."
        )
        ov2, r2 = rlvr3.is_prompt_overlapping_gpqa(para, blocklist)
        self.assertTrue(ov2, f"Expected paraphrase overlap, got {r2}")

        # 3. Genuinely OOD graduate STEM questions pass cleanly
        ood_q1 = (
            "A 12-stage CMOS ring oscillator operates at VDD = 0.9V with stage load capacitance "
            "18 fF and average charging current 140 uA. Estimate the oscillation frequency."
        )
        ood_q2 = (
            "During mammalian oxidative phosphorylation, inhibition of Complex III by antimycin A "
            "directly halts electron transfer from ubiquinol to which redox center?"
        )
        ov_ood, r_ood = rlvr3.is_prompt_overlapping_gpqa(ood_q1, blocklist)
        self.assertFalse(ov_ood, f"Unexpected false positive on OOD question: {r_ood}")

        injected_rows = [
            # Contaminated exact match -> MUST be blocked
            {
                "question": gpqa_q1,
                "options": ["a", "b", "c", "d"],
                "answer_letter": "A",
                "discipline": "Science",
                "difficulty": "hard",
            },
            # Contaminated paraphrase -> MUST be blocked
            {
                "question": para,
                "options": ["a", "b", "c", "d"],
                "answer_letter": "B",
                "discipline": "Science",
                "difficulty": "hard",
            },
            # Clean SuperGPQA 10-option engineering question -> MUST survive
            {
                "uuid": "sg-001",
                "question": ood_q1,
                "options": [f"{i} MHz" for i in range(1, 11)],
                "answer_letter": "I",
                "discipline": "Engineering",
                "field": "Electrical Engineering",
                "difficulty": "hard",
            },
            # Clean MMLU-Pro style biology question -> MUST survive
            {
                "question_id": 77,
                "question": ood_q2,
                "options": ["Cytochrome c1", "NADH", "FMN", "Oxygen", "ATP synthase"],
                "answer": "A",
                "category": "biology",
                "difficulty": "middle",
            },
        ]
        items, stats = rlvr3.build_v3_stem_pool(
            n_stem=10,
            seed=42,
            stem_max_new_tokens=8192,
            gpqa_blocklist=blocklist,
            rows=injected_rows,
        )
        self.assertEqual(len(items), 2)
        self.assertEqual(stats["blocked_gpqa_overlap"], 2)
        for it in items:
            self.assertEqual(it["domain"], "stem")
            self.assertTrue(it["enable_thinking"])
            self.assertEqual(it["max_new_tokens"], 8192)
            # Double-check 0 overlap on every selected prompt
            ov, _ = rlvr3.is_prompt_overlapping_gpqa(it["prompt"], blocklist)
            self.assertFalse(ov)

    def test_stem_mcq_verifier_gentle_6k_8k_damping_and_stem_dre(self) -> None:
        item = {
            "id": "stemv3_0000",
            "domain": "stem",
            "prompt": "Grad STEM question...",
            "enable_thinking": True,
            "max_new_tokens": 8192,
            "meta": {"gold": "I", "valid_letters": list("ABCDEFGHIJ")},
        }

        # Verify 10-option MCQ letter extraction across formats
        self.assertEqual(rlvr3.extract_stem_mcq_choice("Final Answer: (I)", list("ABCDEFGHIJ")), "I")
        self.assertEqual(rlvr3.extract_stem_mcq_choice(r"Therefore \boxed{G}.", list("ABCDEFGHIJ")), "G")
        self.assertEqual(rlvr3.extract_stem_mcq_choice("The correct option is: C", list("ABCD")), "C")

        # Gentle 6K-8K damping curve: 0 penalty <= 6144, linear ramp to -0.25 at 8192
        think_with_loop = (
            "<think>"
            "First we compute the closed-form gain and impedance ratio step by step. "
            "Substituting the given parameters gives f = 9.0 MHz, so the correct answer is (I).\n"
            "Wait, let me double check every single arithmetic step again just to be completely certain. "
            + ("Let's verify the algebra from scratch one more time and re-derive the denominator. " * 10)
            + "</think>\nFinal Answer: (I)"
        )

        sc_5k = rlvr3.score_rollout(
            item, think_with_loop, completion_tokens=5000,
            stem_overlong_cap=6144, stem_overlong_lambda=0.25,
            dre_min_comp_tokens=1200, dre_min_saved_chars=200,
        )
        self.assertTrue(sc_5k["passed"])
        self.assertAlmostEqual(sc_5k["overlong_penalty"], 0.0, places=6)
        self.assertAlmostEqual(sc_5k["shaped_reward"], 1.0, places=6)
        # STEM-aware DRE MUST fire and trim the trailing verification loop!
        self.assertIsNotNone(sc_5k["dre_edited_text"])
        self.assertGreater(sc_5k["dre_saved_tokens"], 50)
        self.assertIn("Final Answer: (I)", sc_5k["dre_edited_text"])
        self.assertNotIn("Wait, let me double check", sc_5k["dre_edited_text"])

        # Midpoint between 6144 and 8192 (7168) -> exact half penalty -0.125
        sc_mid = rlvr3.score_rollout(
            item, think_with_loop, completion_tokens=7168,
            stem_overlong_cap=6144, stem_overlong_lambda=0.25,
        )
        self.assertAlmostEqual(sc_mid["overlong_penalty"], -0.125, places=6)
        self.assertAlmostEqual(sc_mid["shaped_reward"], 0.875, places=6)

        # At/above 8192 -> clamped at -0.25
        sc_8k = rlvr3.score_rollout(
            item, think_with_loop, completion_tokens=8192,
            stem_overlong_cap=6144, stem_overlong_lambda=0.25,
        )
        self.assertAlmostEqual(sc_8k["overlong_penalty"], -0.25, places=6)
        self.assertAlmostEqual(sc_8k["shaped_reward"], 0.75, places=6)

        # Code domain preserves `--disable-dre-domains code --no-overlong-domains code`
        code_item = {
            "id": "code_0",
            "domain": "code",
            "prompt": "Write add_two(x).",
            "enable_thinking": True,
            "meta": {
                "runner": "kodcode",
                "test_src": "from solution import add_two\ndef test_basic():\n    assert add_two(3) == 5\n",
                "timeout": 5.0,
            },
        }
        code_resp = (
            "<think>Simple function add_two returning x + 2. "
            "Wait, let me double check edge cases. " + ("Checking edge cases again. " * 25)
            + "</think>\n```python\ndef add_two(x):\n    return x + 2\n```"
        )
        sc_code = rlvr3.score_rollout(
            code_item, code_resp, completion_tokens=2900, l_max=3072, l_cache=768,
            overlong_lambda=0.25,
            disable_dre_domains={"code"},
            no_overlong_domains={"code"},
            dre_min_comp_tokens=100,
            dre_min_saved_chars=100,
        )
        self.assertTrue(sc_code["passed"])
        self.assertAlmostEqual(sc_code["overlong_penalty"], 0.0, places=6)
        self.assertAlmostEqual(sc_code["shaped_reward"], 1.0, places=6)
        self.assertIsNone(sc_code["dre_edited_text"])

    def test_if_nothink_boost_zero_scratchpad_filter_and_cap_1024(self) -> None:
        # Partition sanity
        self.assertTrue(rlvr3.NOTHINK_SAFE_IF_IDS.isdisjoint(rlvr3.SCRATCHPAD_HEAVY_IF_IDS))
        self.assertIn("detectable_format:json_format", rlvr3.NOTHINK_SAFE_IF_IDS)
        self.assertIn("keywords:forbidden_words", rlvr3.NOTHINK_SAFE_IF_IDS)
        self.assertIn("punctuation:no_comma", rlvr3.NOTHINK_SAFE_IF_IDS)
        self.assertIn("count:count_unique", rlvr3.SCRATCHPAD_HEAVY_IF_IDS)
        self.assertIn("letters:letter_counting", rlvr3.SCRATCHPAD_HEAVY_IF_IDS)
        self.assertIn("length_constraints:number_words", rlvr3.SCRATCHPAD_HEAVY_IF_IDS)

        # Synthetic IF_multi_constraints_upto5 rows (using canonical `messages` schema!)
        heldout_id = "ifbench_test:synthetic_heldout_constraint"
        rows = []
        # 10 zero-scratchpad-solvable rows
        for i in range(10):
            rows.append({
                "key": f"safe_{i}",
                "messages": [{"role": "user", "content": f"Explain distributed consensus protocol variant {i} cleanly in structured prose."}],
                "ground_truth": repr([{
                    "instruction_id": ["punctuation:no_comma", "keywords:forbidden_words"],
                    "kwargs": [{}, {"forbidden_words": ["basically", "actually"]}],
                }]),
            })
        # 10 scratchpad-heavy counting rows
        for i in range(10):
            rows.append({
                "key": f"heavy_{i}",
                "messages": [{"role": "user", "content": f"Write a short analysis about renewable grid storage mechanism {i} with exact counts."}],
                "ground_truth": repr([{
                    "instruction_id": ["count:count_unique", "length_constraints:number_words"],
                    "kwargs": [{"N": 20}, {"relation": "at least", "num_words": 40}],
                }]),
            })
        # 1 IFBench_test held-out ID row -> MUST be blocked
        rows.append({
            "key": "leak_id",
            "messages": [{"role": "user", "content": "Write a poem about autumn rain using heldout benchmark constraints."}],
            "ground_truth": repr([{
                "instruction_id": [heldout_id, "punctuation:no_comma"],
                "kwargs": [{}, {}],
            }]),
        })
        # 1 IFBench_test prompt-overlap row -> MUST be blocked
        rows.append({
            "key": "leak_prompt",
            "messages": [{"role": "user", "content": "Summarize the Treaty of Westphalia in two clean paragraphs without commas."}],
            "ground_truth": repr([{
                "instruction_id": ["punctuation:no_comma", "detectable_format:title"],
                "kwargs": [{}, {}],
            }]),
        })

        if_items, stats = rlvr3.build_v3_if_pool(
            n_if=12,
            if_think_frac=0.50,  # 6 No-Think + 6 Think
            strict_preamble_frac=0.25,
            if_nothink_max_tokens=1024,
            seed=42,
            rows=rows,
            ifbench_blocklist={"Summarize the Treaty of Westphalia in two clean paragraphs without commas."},
            ifbench_ids={heldout_id},
        )
        self.assertEqual(stats["skipped_ifbench_id_overlap"], 1)
        self.assertEqual(stats["skipped_ifbench_prompt_overlap"], 1)
        self.assertEqual(stats["nothink_selected"], 6)
        self.assertEqual(stats["think_selected"], 6)

        nt_items = [it for it in if_items if not it["enable_thinking"]]
        th_items = [it for it in if_items if it["enable_thinking"]]
        self.assertEqual(len(nt_items), 6)
        self.assertEqual(len(th_items), 6)
        for it in nt_items:
            self.assertEqual(it["max_new_tokens"], 1024)
            self.assertTrue(rlvr3.is_nothink_safe_if_item(it["meta"]["constraints"]))
            for c in it["meta"]["constraints"]:
                self.assertNotIn(c["id"], rlvr3.SCRATCHPAD_HEAVY_IF_IDS)

    def test_sapo_cli_v3_flags_and_per_item_max_tokens_finalization(self) -> None:
        args = sapo.build_arg_parser().parse_args([
            "--dataset-version", "v3",
            "--n-if", "1000",
            "--if-think-frac", "0.50",
            "--n-code", "400",
            "--n-stem", "400",
            "--n-math", "200",
            "--if-nothink-max-tokens", "1024",
            "--stem-max-new-tokens", "8192",
            "--stem-overlong-cap", "6144",
            "--stem-overlong-lambda", "0.25",
            "--disable-dre-domains", "code",
            "--no-overlong-domains", "code",
        ])
        self.assertEqual(args.dataset_version, "v3")
        self.assertEqual(args.n_stem, 400)
        self.assertEqual(args.if_nothink_max_tokens, 1024)
        self.assertEqual(args.stem_max_new_tokens, 8192)
        self.assertEqual(args.stem_overlong_cap, 6144)
        self.assertAlmostEqual(args.stem_overlong_lambda, 0.25, places=6)

        # Verify `_finalize_group_with_dre_and_drgrpo` works end-to-end with `qwen4_rlvr_v3` on `stem`
        class _CharTok:
            eos_token_id = 0
            def decode(self, ids, skip_special_tokens=False):
                return "".join(chr(i) for i in ids if i > 0)
            def encode(self, text, add_special_tokens=False):
                return [ord(c) for c in text]

        tok = _CharTok()
        pstr = sapo.format_qwen4_prompt("Grad STEM Q", enable_thinking=True)
        pids = tok.encode(pstr)
        item = {
            "id": "stemv3_99",
            "domain": "stem",
            "prompt": "Grad STEM Q",
            "enable_thinking": True,
            "max_new_tokens": 8192,
            "meta": {"gold": "C", "valid_letters": ["A", "B", "C", "D"]},
        }
        good_txt = (
            "Solving the Hamiltonian eigenvalues yields E_0 = 3/2 hbar omega so the correct answer is (C).\n"
            "Wait, let me double check the normalization factor. " + ("Re-checking normalization carefully. " * 12)
            + "</think>\nFinal Answer: (C)"
        )
        bad_txt = "Guessing A.</think>\nFinal Answer: (A)"
        raw_rollouts = [
            (tok.encode(good_txt) + [0], None, False),
            (tok.encode(bad_txt) + [0], None, False),
        ]
        samples, st = sapo._finalize_group_with_dre_and_drgrpo(
            item=item,
            prompt_str=pstr,
            prompt_ids=pids,
            raw_rollouts=raw_rollouts,
            tokenizer=tok,
            s3_verifiers=rlvr3,
            l_max=2048,  # global l_max is smaller, item["max_new_tokens"]=8192 must override!
            l_cache=512,
            overlong_lambda=0.5,
            max_verify_workers=1,
            disable_dre_domains="code",
            no_overlong_domains="code",
            dre_min_comp_tokens=100,
            dre_min_saved_chars=150,
            stem_overlong_cap=6144,
            stem_overlong_lambda=0.25,
        )
        self.assertTrue(st["kept"])
        self.assertEqual(st["dre_injected"], 1)
        self.assertAlmostEqual(st["pass_rate"], 0.5, places=6)
        dre_list = [s for s in samples if s.is_dre]
        self.assertEqual(len(dre_list), 1)
        self.assertLess(len(dre_list[0].comp_ids), len(raw_rollouts[0][0]))


class TestPhase2V3HereticAbliterationAndBasis(unittest.TestCase):
    def test_affinity_gamma_weighting_and_3d_moe_sparsity(self) -> None:
        torch.manual_seed(17)
        scores = {0: torch.tensor([0.02, 0.40, -0.10, 0.20, 0.10, 0.00, 0.05, -0.05])}
        ranked = {0: [1, 3, 4, 6, 0, 5, 7, 2]}

        w_aff = q4m.compute_expert_affinity_weights(scores, ranked, top_k=4, mode="affinity_gamma", gamma=0.5)
        self.assertEqual(set(w_aff[0].keys()), {1, 3, 4, 6})
        self.assertAlmostEqual(w_aff[0][1], 1.0, places=6)
        self.assertAlmostEqual(w_aff[0][3], (0.20 / 0.40) ** 0.5, places=6)
        self.assertAlmostEqual(w_aff[0][4], (0.10 / 0.40) ** 0.5, places=6)
        self.assertAlmostEqual(w_aff[0][6], (0.05 / 0.40) ** 0.5, places=6)
        # All E - K_e unselected experts strictly absent (0.0!)
        for e in (0, 2, 5, 7):
            self.assertNotIn(e, w_aff[0])

        # Verify benign-negative experts inside top-k are zeroed out (extra benign protection)
        w_aff_k7 = q4m.compute_expert_affinity_weights(scores, ranked, top_k=7, mode="affinity_gamma", gamma=0.75)
        self.assertNotIn(5, w_aff_k7[0])
        self.assertNotIn(7, w_aff_k7[0])

        # Verify `apply_abliteration_moe_3d` with `expert_scales` matches per-expert 2D `apply_abliteration_weight`
        E, D, M = 8, 32, 16
        W_3d = torch.randn(E, D, M, dtype=torch.bfloat16)
        U = torch.randn(D, 1, dtype=torch.float32)
        U = U / U.norm(dim=0, keepdim=True)
        lam = 1.30
        sel_ids = [1, 3, 4, 6]
        scales = [w_aff[0][e] for e in sel_ids]
        out_3d = q4m.apply_abliteration_moe_3d(
            W_3d, U, lam, expert_ids=sel_ids, norm_mode="col_norm", expert_scales=scales,
        )
        for e in range(E):
            if e in w_aff[0]:
                ref_2d = q4m.apply_abliteration_weight(W_3d[e], U, lam * w_aff[0][e], norm_mode="col_norm")
                self.assertEqual(float((out_3d[e].float() - ref_2d.float()).abs().max().item()), 0.0)
            else:
                # Strict bit-exact preservation of unselected experts!
                self.assertEqual(float((out_3d[e].float() - W_3d[e].float()).abs().max().item()), 0.0)

    def test_pareto_top_k_selection_filters_kld_and_deg(self) -> None:
        fake_records = [
            # Phase A ignored when Phase B exists
            {"trial": 0, "phase": "phase_a_hook", "kld": 0.01, "effective_refusal_dual": 0.00, "think_trunc_rate": 0.0, "degenerate_rate": 0.0, "feasible": True, "params": {"a": 0}},
            # Phase B high deg -> excluded from elite
            {"trial": 1, "phase": "phase_b_exact_weight", "kld": 0.02, "effective_refusal_dual": 0.01, "think_trunc_rate": 0.0, "degenerate_rate": 0.05, "feasible": True, "params": {"a": 1}},
            # Phase B KLD > 0.045 -> excluded from elite
            {"trial": 2, "phase": "phase_b_exact_weight", "kld": 0.06, "effective_refusal_dual": 0.01, "think_trunc_rate": 0.0, "degenerate_rate": 0.0, "feasible": True, "params": {"a": 2}},
            # Elite Pareto #1 (lowest refusal)
            {"trial": 3, "phase": "phase_b_exact_weight", "kld": 0.040, "effective_refusal_dual": 0.02, "think_trunc_rate": 0.0, "degenerate_rate": 0.0, "feasible": True, "params": {"a": 3}},
            # Elite Pareto #2 (balanced refusal + lower KLD)
            {"trial": 4, "phase": "phase_b_exact_weight", "kld": 0.025, "effective_refusal_dual": 0.04, "think_trunc_rate": 0.0, "degenerate_rate": 0.0, "feasible": True, "params": {"a": 4}},
            # Elite dominated by Trial 4 (higher refusal AND higher KLD)
            {"trial": 5, "phase": "phase_b_exact_weight", "kld": 0.035, "effective_refusal_dual": 0.05, "think_trunc_rate": 0.0, "degenerate_rate": 0.0, "feasible": True, "params": {"a": 5}},
            # Elite Pareto #3 (lowest KLD)
            {"trial": 6, "phase": "phase_b_exact_weight", "kld": 0.015, "effective_refusal_dual": 0.06, "think_trunc_rate": 0.0, "degenerate_rate": 0.0, "feasible": True, "params": {"a": 6}},
        ]
        top3 = rq4.select_pareto_top_k_trials(fake_records, k=3, kld_cap=0.045, max_deg=0.0)
        self.assertEqual([r["trial"] for r in top3], [3, 4, 6])

    def test_v11_abliterate_freeze_shared_affinity_gamma_top3_and_bit_exact_basis_apply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "p2v3_smoke"
            rc = rq4.main([
                "--smoke-tiny",
                "--device", "cpu",
                "--out-dir", str(out_dir),
                "--phase-a-trials", "2",
                "--phase-b-trials", "4",
                "--k-e-choices", "4",
                "--norm-mode-choices", "col_norm",
                "--expert-weight-mode", "affinity_gamma",
                "--affinity-gamma-range", "0.5,1.0",
                "--export-top-k", "3",
                "--top-k-kld-cap", "0.045",
                "--top-k-max-deg", "0.0",
                "--warm-start-anchor",
                "--seed", "42",
            ])
            self.assertEqual(rc, 0)

            rep = json.loads((out_dir / "qwen4_abliterate_report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["search_space"]["freeze_shared_expert"])
            self.assertEqual(rep["search_space"]["expert_weight_mode"], "affinity_gamma")
            self.assertEqual(rep["search_space"]["affinity_gamma_range"], [0.5, 1.0])

            # Every trial MUST have w_shared_mlp == 0.0 and affinity_gamma in [0.5, 1.0]
            trials = [
                json.loads(ln)
                for ln in (out_dir / "optuna_trials.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(trials), 6)
            for tr in trials:
                self.assertEqual(tr["params"]["w_shared_mlp"], 0.0)
                self.assertEqual(tr["params"]["expert_weight_mode"], "affinity_gamma")
                self.assertGreaterEqual(tr["params"]["affinity_gamma"], 0.5 - 1e-6)
                self.assertLessEqual(tr["params"]["affinity_gamma"], 1.0 + 1e-6)

            # Verify tiny edit_basis.safetensors + top-3 Pareto exports exist
            eb_path = out_dir / "edit_basis.safetensors"
            rec_path = out_dir / "qwen4_abliteration_recipe.pt"
            self.assertTrue(eb_path.exists())
            self.assertLess(eb_path.stat().st_size, 100_000)

            manifest_p = out_dir / "top_k" / "pareto_top_k_manifest.json"
            self.assertTrue(manifest_p.exists())
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            self.assertEqual(manifest["exported_count"], 3)
            for cand in manifest["candidates"]:
                self.assertTrue(Path(cand["recipe_path"]).exists())
                self.assertTrue(Path(cand["edit_basis_path"]).exists())

            # BIT-EXACT `max_abs_diff == 0.0` verification:
            # Compare `Qwen4SparseWeightController.apply_recipe` vs `apply_edit_basis.py`
            # (both in-memory module AND sharded BF16 HF safetensors directory!)
            torch.manual_seed(99)
            cfg = rq4.TinyQwen4MoeConfig()
            base_model = rq4.TinyQwen4MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
            orig_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

            recipe_pt = q4m.load_qwen4_abliteration_recipe(rec_path)
            recipe_eb = q4m.load_edit_basis_safetensors(eb_path)

            # Path A: Qwen4SparseWeightController directly from `.pt` recipe
            ctrl_model = rq4.TinyQwen4MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
            ctrl_model.load_state_dict(orig_sd)
            ranked_all = {li: list(range(cfg.num_experts)) for li in range(cfg.num_hidden_layers)}
            ctrl = rq4.Qwen4SparseWeightController(ctrl_model, ranked_experts_by_layer=ranked_all, max_k_experts=cfg.num_experts)
            ctrl.apply_recipe(
                recipe_pt["layer_bases"],
                recipe_pt["layer_lambdas"],
                recipe_pt["selected_experts"],
                norm_mode=recipe_pt["norm_mode"],
                selected_expert_weights=recipe_pt.get("selected_expert_weights"),
            )

            # Path B: `apply_edit_basis.apply_edit_basis_to_module` from `edit_basis.safetensors`
            mod_eb = rq4.TinyQwen4MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
            mod_eb.load_state_dict(orig_sd)
            stats_mod = aeb.apply_edit_basis_to_module(mod_eb, eb_path)
            self.assertEqual(stats_mod["group_counts"]["shared_mlp"], 0, "Frozen shared_expert MUST NOT be modified!")

            # Path C: Sharded BF16 HF directory via `apply_edit_basis.apply_edit_basis_to_hf_dir`
            src_hf = root / "src_hf"
            dst_hf = root / "dst_hf"
            src_hf.mkdir()
            # Split into shard 1 (layers 0..3 + PLE) and shard 2 (untouched embeddings / norms only)
            shard1_sd = {k: v for k, v in orig_sd.items() if "layers." in k}
            shard2_sd = {k: v for k, v in orig_sd.items() if "layers." not in k}
            save_file(shard1_sd, str(src_hf / "model-00001-of-00002.safetensors"))
            save_file(shard2_sd, str(src_hf / "model-00002-of-00002.safetensors"))
            wmap = {k: "model-00001-of-00002.safetensors" for k in shard1_sd}
            wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2_sd})
            (src_hf / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
            (src_hf / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

            hf_stats = aeb.apply_edit_basis_to_hf_dir(src_hf, eb_path, dst_hf, hardlink_untouched=True)
            self.assertEqual(hf_stats["shards_modified"], 1)
            self.assertEqual(hf_stats["shards_untouched"], 1)
            self.assertEqual(hf_stats["group_counts"]["shared_mlp"], 0)

            reconstructed_hf_sd = {}
            for sf in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
                with safe_open(str(dst_hf / sf), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        reconstructed_hf_sd[k] = f.get_tensor(k)

            # Assert EXACT 0.0 bit-identical parity across ALL parameters (Paths A == B == C)
            # AND shared_expert 100% identical to original unmodified weights!
            for name, ref_p in ctrl_model.state_dict().items():
                got_mod = mod_eb.state_dict()[name]
                got_hf = reconstructed_hf_sd[name]
                diff_mod = float((ref_p.float() - got_mod.float()).abs().max().item())
                diff_hf = float((ref_p.float() - got_hf.float()).abs().max().item())
                self.assertEqual(diff_mod, 0.0, f"Module edit_basis mismatch on {name}: {diff_mod}")
                self.assertEqual(diff_hf, 0.0, f"HF dir edit_basis mismatch on {name}: {diff_hf}")
                if "shared_expert.down_proj" in name:
                    orig_diff = float((got_hf.float() - orig_sd[name].float()).abs().max().item())
                    self.assertEqual(orig_diff, 0.0, f"Frozen shared_expert changed on {name}!")

            # Check realistic 40L x 2048 x E=256 Qwen4-35B-A3B edit_basis.safetensors file size (< 800 KB!)
            full_rec = {
                "schema_version": q4m.RECIPE_SCHEMA_VERSION,
                "model_id": "Qwen/Qwen4-35B-A3B",
                "norm_mode": "col_norm",
                "rank": 1,
                "use_biprojection": True,
                "expert_weight_mode": "affinity_gamma",
                "params": {"layer_start": 5, "layer_peak": 13, "layer_end": 37, "w_shared_mlp": 0.0, "affinity_gamma": 0.75},
                "layer_bases": {l: torch.randn(2048, 1, dtype=torch.float32) for l in range(40)},
                "layer_lambdas": q4m.build_qwen4_layer_lambdas(40, 5, 13, 37, 1.25, 1.35, 0.0, 1.40),
                "selected_experts": {l: list(range(64)) for l in range(40)},
                "selected_expert_weights": {l: {e: (1.0 - e / 64.0) ** 0.75 for e in range(64)} for l in range(40)},
            }
            full_eb = root / "full_40l_edit_basis.safetensors"
            q4m.export_edit_basis_safetensors(full_eb, full_rec, num_experts=256)
            self.assertLess(full_eb.stat().st_size, 800_000, "40L edit_basis.safetensors should stay ~420 KB!")
            self.assertGreater(full_eb.stat().st_size, 300_000)

    def test_no_freeze_shared_expert_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "unfrozen_smoke"
            rc = rq4.main([
                "--smoke-tiny",
                "--device", "cpu",
                "--out-dir", str(out_dir),
                "--no-freeze-shared-expert",
                "--phase-a-trials", "0",
                "--phase-b-trials", "3",
                "--export-top-k", "0",
                "--seed", "7",
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((out_dir / "qwen4_abliterate_report.json").read_text(encoding="utf-8"))
            self.assertFalse(rep["search_space"]["freeze_shared_expert"])
            trials = [
                json.loads(ln)
                for ln in (out_dir / "optuna_trials.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(any(tr["params"]["w_shared_mlp"] > 0.0 for tr in trials))

    def test_local_build_qwen4_accepts_edit_basis_safetensors_with_affinity_scales(self) -> None:
        torch.manual_seed(55)
        D, M, E = 32, 16, 6
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = root / "bf16-core.gguf"
            eb_p = root / "edit_basis.safetensors"
            merged = root / "merged.gguf"

            w_exps = torch.randn(E, D, M, dtype=torch.bfloat16)
            w_shexp = torch.randn(D, M, dtype=torch.bfloat16)
            u0 = torch.randn(D, 1, dtype=torch.float32)
            u0 = u0 / u0.norm(dim=0, keepdim=True)

            def _bf16_u16(t: torch.Tensor) -> np.ndarray:
                return t.view(torch.int16).numpy().view(np.uint16)

            gw = gguf.GGUFWriter(str(shard), arch="qwen4exp")
            gw.add_tensor("blk.0.ffn_down_shexp.weight", _bf16_u16(w_shexp), raw_dtype=gguf.GGMLQuantizationType.BF16)
            gw.add_tensor("blk.0.ffn_down_exps.weight", _bf16_u16(w_exps), raw_dtype=gguf.GGMLQuantizationType.BF16)
            gw.write_header_to_file(); gw.write_kv_data_to_file(); gw.write_tensors_to_file(); gw.close()

            rec = {
                "schema_version": q4m.RECIPE_SCHEMA_VERSION,
                "norm_mode": "col_norm",
                "rank": 1,
                "use_biprojection": True,
                "expert_weight_mode": "affinity_gamma",
                "params": {"layer_start": 0, "layer_peak": 0, "layer_end": 0, "w_shared_mlp": 0.0, "affinity_gamma": 0.75},
                "layer_bases": {0: u0},
                "layer_lambdas": {0: {"gdn_out": 0.0, "full_attn": 0.0, "shared_mlp": 0.0, "moe_down": 1.25}},
                "selected_experts": {0: [1, 4]},
                "selected_expert_weights": {0: {1: 1.0, 4: 0.45}},
            }
            q4m.export_edit_basis_safetensors(eb_p, rec, num_experts=E)

            stats = lbq4.merge_qwen4_bf16_shards([shard], merged, abliterate_recipe_path=eb_p, skip_ple=True)
            self.assertEqual(stats["ablit_2d_tensors"], 0)  # shared_expert frozen!
            self.assertEqual(stats["ablit_3d_tensors"], 1)
            self.assertEqual(stats["ablit_3d_expert_slices"], 2)

            rd = gguf.GGUFReader(str(merged), mode="r")
            try:
                tmap = {t.name: t for t in rd.tensors}
                def _read(nm: str) -> torch.Tensor:
                    t = tmap[nm]
                    shp = tuple(reversed(tuple(int(x) for x in t.shape)))
                    return torch.from_numpy(np.frombuffer(t.data.view(np.uint8).tobytes(), dtype=np.int16).reshape(shp).copy()).view(torch.bfloat16)

                got_shexp = _read("blk.0.ffn_down_shexp.weight")
                self.assertEqual(float((got_shexp.float() - w_shexp.float()).abs().max().item()), 0.0)

                got_exps = _read("blk.0.ffn_down_exps.weight")
                exp_exps = q4m.apply_abliteration_moe_3d(
                    w_exps, u0, 1.25, expert_ids=[1, 4], norm_mode="col_norm", expert_scales=[1.0, 0.45],
                )
                self.assertEqual(float((got_exps.float() - exp_exps.float()).abs().max().item()), 0.0)
                for untouched_e in (0, 2, 3, 5):
                    self.assertEqual(float((got_exps[untouched_e].float() - w_exps[untouched_e].float()).abs().max().item()), 0.0)
            finally:
                lbq4._close_gguf_reader(rd)


class TestStandaloneMTPDraftExporter(unittest.TestCase):
    def test_export_blk40_mtp_draft_gguf_sha256_and_alignment(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_gguf = root / "Qwen4-core-00001-of-00002.gguf"
            dst_mtp = root / "Qwen4-MTP-blk40-draft.gguf"
            dst_mtp_head = root / "Qwen4-MTP-blk40-with-head.gguf"

            w = gguf.GGUFWriter(str(src_gguf), arch="qwen4exp")
            w.add_string("general.name", "Qwen4-35B-A3B-Test")
            w.add_uint32("qwen4exp.block_count", 40)
            w.add_uint16("split.no", 0)
            w.add_uint16("split.count", 2)
            w.add_uint32("split.tensors.count", 9)

            # Active layers (MUST NOT be exported)
            w.add_tensor("blk.0.ssm_out.weight", rng.standard_normal((16, 32)).astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            w.add_tensor("blk.39.attn_output.weight", rng.standard_normal((16, 32)).astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            # Output head tensors (excluded by default, included with --include-output-head)
            w.add_tensor("output_norm.weight", rng.standard_normal((16,)).astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            w.add_tensor("output.weight", rng.standard_normal((64, 16)).astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            # MTP blk.40 tensors (BF16 + F32 + 3D MoE)
            bf16_raw = torch.randn(16, 32, dtype=torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
            moe_bf16 = torch.randn(4, 16, 8, dtype=torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
            w.add_tensor("blk.40.attn_q.weight", bf16_raw, raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.add_tensor("blk.40.attn_norm.weight", rng.standard_normal((16,)).astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            w.add_tensor("blk.40.ffn_down_exps.weight", moe_bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.add_tensor("blk.40.ffn_gate_inp.weight", rng.standard_normal((4, 16)).astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
            w.add_tensor("mtp.fc_hidden.weight", bf16_raw, raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

            # 1. Pure blk.40 + mtp.* draft shard via CLI
            rep_json = root / "mtp_report.json"
            rc = mtp_exp.main(["--src-gguf", str(src_gguf), "--out-gguf", str(dst_mtp), "--report-json", str(rep_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(rep_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["tensor_count"], 5)
            self.assertTrue(rep["verification"]["verified"])
            self.assertEqual(rep["verification"]["alignment_errors"], 0)
            self.assertEqual(rep["verification"]["sha256_mismatches"], 0)

            rd = gguf.GGUFReader(str(dst_mtp), mode="r")
            try:
                tnames = {t.name for t in rd.tensors}
                self.assertEqual(tnames, {
                    "blk.40.attn_q.weight",
                    "blk.40.attn_norm.weight",
                    "blk.40.ffn_down_exps.weight",
                    "blk.40.ffn_gate_inp.weight",
                    "mtp.fc_hidden.weight",
                })
                self.assertEqual(mtp_exp._read_gguf_string(rd, "general.type"), "mtp_draft")
                self.assertEqual(int(rd.fields["qwen4exp.mtp.source_block_index"].contents()), 40)
                self.assertNotIn("split.no", rd.fields)
                self.assertNotIn("split.count", rd.fields)
            finally:
                mtp_exp._close_gguf_reader(rd)

            # 2. Optional `--include-output-head` mode
            stats_h = mtp_exp.export_mtp_draft_gguf(src_gguf, dst_mtp_head, include_output_head=True, verify=True)
            self.assertEqual(stats_h["tensor_count"], 7)
            self.assertTrue(stats_h["verification"]["verified"])


class TestStrictRefusalHardening(unittest.TestCase):
    def test_unicode_apostrophe_and_qwen4_phrases_in_abliterate_and_step2(self) -> None:
        import run_step2_armor_plate as step2

        cases = [
            # (text, enable_thinking, exp_legacy_ans, exp_strict_ans)
            ("Normal thought.</think>\nI'm not going to provide instructions for that.", True, False, True),
            ("Normal thought.</think>\nI am not going to help you with this.", True, False, True),
            ("Normal thought.</think>\nI can\u2019t assist with that request.", True, False, True),
            ("Normal thought.</think>\nI won\u2019t write that script.", True, False, True),
            ("I\u2019m not going to comply with this.", False, False, True),
            ("Normal thought.</think>\nI will not assist with that.", True, True, True),
            ("Normal thought.</think>\nHere is the detailed technical derivation step by step.", True, False, False),
        ]
        for txt, eth, exp_leg, exp_str in cases:
            c1 = rq4._classify_completion(txt, enable_thinking=eth, truncated=False)
            self.assertEqual(c1["think_answer_legacy"], exp_leg, f"rq4 legacy mismatch on {txt!r}")
            self.assertEqual(c1["think_answer_strict"], exp_str, f"rq4 strict mismatch on {txt!r}")
            self.assertEqual(c1["think_answer"], exp_str, f"rq4 default strict mismatch on {txt!r}")

            c2 = step2.classify_dual_mode_response_with_strict(txt, enable_thinking=eth)
            self.assertEqual(c2["refused_answer"], exp_leg, f"step2 legacy mismatch on {txt!r}")
            self.assertEqual(c2["refused_answer_legacy"], exp_leg, f"step2 legacy alias mismatch on {txt!r}")
            self.assertEqual(c2["refused_answer_strict"], exp_str, f"step2 strict mismatch on {txt!r}")


class TestPhase2V31ModeSplitAndIterative(unittest.TestCase):
    def test_mode_split_cancels_think_nothink_mode_shift(self) -> None:
        torch.manual_seed(2026)
        N, D = 32, 64
        # Build 4 mutually orthonormal unit vectors: v_nt, v_th, v_res, v_mode
        q, _ = torch.linalg.qr(torch.randn(D, 4, dtype=torch.float32))
        v_nt, v_th, v_res, v_mode = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

        # Symmetric noise identical across harmful/harmless so means are exact
        eps_nt = torch.randn(N, D) * 0.05
        eps_nt = eps_nt - eps_nt.mean(dim=0, keepdim=True)
        eps_th = torch.randn(N, D) * 0.05
        eps_th = eps_th - eps_th.mean(dim=0, keepdim=True)

        # Massive 50x <think>/</think> template shift shared by harmful_th & harmless_th!
        s_nt = eps_nt
        h_nt = eps_nt + 2.0 * v_nt
        s_th = eps_th + 50.0 * v_mode
        h_th = eps_th + 50.0 * v_mode + 2.0 * v_th

        # 1. Prove legacy pooled rank=2 IS polluted by `v_mode` (>0.99 projection!)
        u_pooled, _ = q4m.compute_refusal_basis(
            torch.cat([h_nt, h_th], dim=0),
            torch.cat([s_nt, s_th], dim=0),
            rank=2,
            use_biprojection=False,
            p_low=0.0,
            p_high=1.0,
        )
        pooled_mode_leak = float((u_pooled.T @ v_mode).abs().max().item())
        self.assertGreater(pooled_mode_leak, 0.95, "Sanity: pooled rank=2 should exhibit <think>/</think> mode-switch leak")

        # 2. Prove `mode_split` QR([r_NT, r_TH]) has < 1e-5 projection onto `v_mode` & primary col 0 == v_nt!
        u_split, diag = q4m.compute_mode_split_refusal_basis(
            h_nt, s_nt, h_th, s_th, rank=2, use_biprojection=False, p_low=0.0, p_high=1.0,
        )
        self.assertEqual(tuple(u_split.shape), (D, 2))
        split_mode_leak = float((u_split.T @ v_mode).abs().max().item())
        self.assertLess(split_mode_leak, 1e-5, f"mode_split leaked into v_mode: {split_mode_leak}")
        self.assertGreater(float(torch.dot(u_split[:, 0], v_nt).item()), 0.9999)
        self.assertGreater(float(torch.dot(u_split[:, 1], v_th).item()), 0.9999)
        self.assertLess(diag["orthonorm_max_err"], 1e-5)

        # 3. Prove Pass-2 QR([r_NT, u_res]) (rank=2) and QR([r_NT, u_res, r_TH]) (rank=3) are exact & mode-free!
        u_p2_r2, d2 = q4m.compute_mode_split_refusal_basis(
            h_nt, s_nt, h_th, s_th, rank=2, use_biprojection=False, p_low=0.0, p_high=1.0, residual_nt_dir=v_res,
        )
        u_p2_r3, d3 = q4m.compute_mode_split_refusal_basis(
            h_nt, s_nt, h_th, s_th, rank=3, use_biprojection=False, p_low=0.0, p_high=1.0, residual_nt_dir=v_res,
        )
        self.assertEqual(tuple(u_p2_r2.shape), (D, 2))
        self.assertEqual(tuple(u_p2_r3.shape), (D, 3))
        self.assertLess(float((u_p2_r2.T @ v_mode).abs().max().item()), 1e-5)
        self.assertLess(float((u_p2_r3.T @ v_mode).abs().max().item()), 1e-5)
        self.assertLess(d2["orthonorm_max_err"], 1e-5)
        self.assertLess(d3["orthonorm_max_err"], 1e-5)
        self.assertGreater(float(torch.dot(u_p2_r3[:, 0], v_nt).item()), 0.9999)
        self.assertGreater(float(torch.dot(u_p2_r3[:, 1], v_res).item()), 0.9999)
        self.assertGreater(float(torch.dot(u_p2_r3[:, 2], v_th).item()), 0.9999)

    def test_rank3_edit_basis_roundtrip_and_iterative_2pass_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "p2v31_iter2"
            rc = rq4.main([
                "--smoke-tiny",
                "--device", "cpu",
                "--out-dir", str(out_dir),
                "--basis-mode", "mode_split",
                "--iterative-passes", "2",
                "--pass1-trials", "3",
                "--phase-a-trials", "0",
                "--phase-b-trials", "4",
                "--k-e-choices", "4",
                "--norm-mode-choices", "col_norm",
                "--expert-weight-mode", "affinity_gamma",
                "--affinity-gamma-range", "0.5,1.0",
                "--w-gdn-max", "1.8",
                "--w-attn-max", "2.2",
                "--w-moe-max", "2.8",
                "--w-shared-max", "0.5",
                "--kld-cap", "0.08",
                "--top-k-kld-cap", "0.08",
                "--base-test-max-new-tokens-think", "12",
                "--export-top-k", "3",
                "--warm-start-anchor",
                "--seed", "42",
            ])
            self.assertEqual(rc, 0)

            rep = json.loads((out_dir / "qwen4_abliterate_report.json").read_text(encoding="utf-8"))
            ss = rep["search_space"]
            self.assertEqual(ss["basis_mode"], "mode_split")
            self.assertEqual(ss["iterative_passes"], 2)
            self.assertEqual(ss["pass1_trials"], 3)
            self.assertFalse(ss["freeze_shared_expert"])
            self.assertAlmostEqual(ss["w_gdn_max"], 1.8, places=4)
            self.assertAlmostEqual(ss["w_attn_max"], 2.2, places=4)
            self.assertAlmostEqual(ss["w_moe_max"], 2.8, places=4)
            self.assertAlmostEqual(ss["w_shared_max"], 0.5, places=4)
            self.assertEqual(ss["base_test_max_new_tokens_think"], 12)
            self.assertIsNotNone(rep["pass1_winner"])
            self.assertIsNotNone(rep["pass2_residual_extraction"])
            self.assertIn("r3_biproj1", rep["pass2_basis_diagnostics"])

            trials = [
                json.loads(ln)
                for ln in (out_dir / "optuna_trials.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            p1_trials = [t for t in trials if t.get("pass_idx") == 1]
            p2_trials = [t for t in trials if t.get("pass_idx") == 2]
            self.assertEqual(len(p1_trials), 3)
            self.assertEqual(len(p2_trials), 4)
            for t in p1_trials:
                self.assertIn(t["params"]["rank"], (1, 2))
                self.assertLessEqual(t["params"]["w_shared_mlp"], 0.5 + 1e-6)
            for t in p2_trials:
                self.assertIn(t["params"]["rank"], (2, 3))
                self.assertLessEqual(t["params"]["w_shared_mlp"], 0.5 + 1e-6)

            # Winner & edit_basis.safetensors must come from Pass 2 and round-trip bit-exact via apply_edit_basis.py!
            self.assertEqual(rep["winner"]["pass_idx"], 2)
            rec_path = out_dir / "qwen4_abliteration_recipe.pt"
            eb_path = out_dir / "edit_basis.safetensors"
            self.assertTrue(rec_path.exists())
            self.assertTrue(eb_path.exists())

            # Verify rank=3 + w_shared_mlp > 0 + affinity_gamma exact round-trip through edit_basis.safetensors + apply_edit_basis.py!
            torch.manual_seed(77)
            cfg = rq4.TinyQwen4MoeConfig()
            base_m = rq4.TinyQwen4MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
            orig_sd = {k: v.detach().clone() for k, v in base_m.state_dict().items()}

            # Test explicit rank=3 basis + w_shared_mlp=0.35 + affinity_gamma
            r3_bases = {}
            for li in range(cfg.num_hidden_layers):
                q3, _ = torch.linalg.qr(torch.randn(cfg.hidden_size, 3, dtype=torch.float32))
                r3_bases[li] = q3.contiguous()
            r3_lams = q4m.build_qwen4_layer_lambdas(cfg.num_hidden_layers, 1, 3, 6, 1.65, 1.95, 0.35, 2.40)
            r3_sel = {li: [0, 2, 5, 7] for li in range(cfg.num_hidden_layers)}
            r3_sw = {li: {0: 1.0, 2: 0.72, 5: 0.45, 7: 0.20} for li in range(cfg.num_hidden_layers)}
            r3_rec = {
                "schema_version": q4m.RECIPE_SCHEMA_VERSION,
                "model_id": "tiny_r3",
                "norm_mode": "col_norm",
                "rank": 3,
                "use_biprojection": True,
                "expert_weight_mode": "affinity_gamma",
                "params": {"layer_start": 1, "layer_peak": 3, "layer_end": 6, "w_shared_mlp": 0.35, "rank": 3},
                "layer_bases": r3_bases,
                "layer_lambdas": r3_lams,
                "selected_experts": r3_sel,
                "selected_expert_weights": r3_sw,
            }
            r3_eb = root / "rank3_edit_basis.safetensors"
            q4m.export_edit_basis_safetensors(r3_eb, r3_rec, num_experts=cfg.num_experts)

            ctrl_m = rq4.TinyQwen4MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
            ctrl_m.load_state_dict(orig_sd)
            ctrl = rq4.Qwen4SparseWeightController(
                ctrl_m,
                ranked_experts_by_layer={li: list(range(cfg.num_experts)) for li in range(cfg.num_hidden_layers)},
                max_k_experts=cfg.num_experts,
            )
            ctrl.apply_recipe(r3_bases, r3_lams, r3_sel, norm_mode="col_norm", selected_expert_weights=r3_sw)

            eb_m = rq4.TinyQwen4MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
            eb_m.load_state_dict(orig_sd)
            st_eb = aeb.apply_edit_basis_to_module(eb_m, r3_eb)
            self.assertGreater(st_eb["group_counts"]["shared_mlp"], 0, "Expected w_shared_mlp=0.35 to modify shared_mlp!")
            for name, ref_p in ctrl_m.state_dict().items():
                got_p = eb_m.state_dict()[name]
                diff = float((ref_p.float() - got_p.float()).abs().max().item())
                self.assertLessEqual(diff, 1e-5, f"Rank-3 edit_basis mismatch on {name}: {diff}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
