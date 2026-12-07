#!/usr/bin/env python3
"""Comprehensive unit tests for Phase 1 v2 RLVR (`qwen4_rlvr_v2.py` + `run_qwen4_gdn_sapo.py`)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

LAB_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(LAB_ROOT / "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import qwen4_rlvr_v2 as v2  # noqa: E402
import run_qwen4_gdn_sapo as sapo  # noqa: E402


class TestQwen4RLVRv2Verifiers(unittest.TestCase):
    def test_all_29_new_if_verifiers_positive_and_negative(self) -> None:
        """Every single one of the 29 new IF_multi_constraints_upto5 verifiers must pass valid
        inputs and reject invalid inputs."""
        cases = {
            "copy:copy": (
                {"prompt_to_repeat": "Hello world!"},
                "Hello world!",
                "Sure! Hello world!",
            ),
            "copy:copying_simple": (
                {"prompt_to_repeat": "Alpha beta gamma."},
                "Alpha beta gamma.",
                "Here is the answer: Alpha beta gamma.",
            ),
            "copy:copying_multiple": (
                {"prompt_to_repeat": "Repeat me.", "N": 3},
                "Repeat me.******Repeat me.******Repeat me.",
                "Repeat me.******Repeat me.",
            ),
            "copy:repeat_phrase": (
                {"phrase": "Live each day to the fullest", "small_n": 3},
                "Live each day to the fullest. Live each week to the fullest. Live each night to the fullest.",
                "Live each day to the fullest. Live each day to the fullest.",
            ),
            "count:count_increment_word": (
                {"keyword1": "passenger", "keyword2": "routine"},
                "One passenger kept a calm routine and a daily routine.",
                "One passenger and one routine only.",
            ),
            "count:count_unique": (
                None,
                "Bright stars shine above quiet mountains tonight.",
                "Bright stars shine above bright mountains.",
            ),
            "count:counting_composition": (
                {"n_sent": 2, "n_words": 2},
                "Dogs run. Cats leap. * * * Birds fly. Fish swim. * * * Sun glows. Moon rises.",
                "Dogs run fast. Cats leap. * * * Birds fly. Fish swim.",
            ),
            "count:lowercase_counting": (
                {"N": 2},
                "HELLO WORLD alpha beta GAMMA",
                "HELLO alpha beta gamma delta",
            ),
            "detectable_format:bigram_wrapping": (
                None,
                "<<I am>> <<at home>> <<with my>> <<cute dog>>",
                "<<I am>> at home <<with my>> <<cute dog>>",
            ),
            "detectable_format:sentence_hyphens": (
                None,
                "First sentence.-Second sentence.-Third sentence.",
                "First sentence. Second sentence. Third sentence.",
            ),
            "detectable_format:square_brackets": (
                None,
                "[Hello] [brave] [new] [world]",
                "[Hello] brave [new] [world]",
            ),
            "first_word:first_word_answer": (
                {"first_word": "maximum"},
                "Maximum output achieved today.",
                "The maximum output achieved today.",
            ),
            "first_word:first_word_sent": (
                {"first_word": "moment"},
                "Moment one begins now. Moment two follows soon.",
                "Moment one begins now. Another sentence follows soon.",
            ),
            "keywords:exclude_word_harder": (
                {"keyword": "2."},
                "Step one is complete and step three follows.",
                "Step 2. is forbidden here.",
            ),
            "keywords:keyword_specific_position": (
                {"keyword": "way", "n": 2, "m": 3},
                "First sentence here. Find the way forward.",
                "First sentence here. Find a path forward.",
            ),
            "keywords:no_adjacent_consecutive": (
                None,
                "Apple cherry grape mango.",
                "Apple banana cherry.",
            ),
            "keywords:palindrome": (
                None,
                "We checked the radar signal carefully.",
                "We checked the radio signal carefully.",
            ),
            "keywords:start_end": (
                None,
                "Victory belongs to those who seek victory",
                "Victory belongs to those who seek victory.",
            ),
            "keywords:word_count_different_numbers": (
                {"keyword": "prior", "frequency": 3, "relation": "less than"},
                "Prior work, prior art, and prior results.",
                "Prior work only.",
            ),
            "keywords:word_once": (
                {"keyword": "coast"},
                "The waves crashed along the rocky coast.",
                "The waves crashed along the rocky shore.",
            ),
            "last_word:last_word_answer": (
                {"last_word": "brief"},
                "Keep the summary short and brief.",
                "Keep the summary brief and clear.",
            ),
            "last_word:last_word_sent": (
                {"last_word": "dad"},
                "Say hello to dad. Always call dad!",
                "Say hello to dad. Always call mom!",
            ),
            "letters:letter_counting": (
                {"N": 10, "relation": "at least"},
                "TwelveLettersHere",
                "Short",
            ),
            "letters:letter_counting2": (
                {"letter": "i", "let_frequency": 3, "let_relation": "less than"},
                "Two tiny cats.",
                "Infinite vivid lilies in winter.",
            ),
            "new:copy_span_idx": (
                {"n_start": 6, "n_end": 11, "prompt_to_repeat": "Hello world from Qwen4"},
                "world",
                "totally unrelated",
            ),
            "paragraphs:paragraphs": (
                {},
                "First paragraph content.\n***\nSecond paragraph content.",
                "Only one paragraph here.",
            ),
            "paragraphs:paragraphs2": (
                {},
                "First paragraph content.\n\nSecond paragraph content.",
                "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.",
            ),
            "punctuation:punctuation_dot": (
                None,
                "No periods anywhere in this response!",
                "This sentence ends with a dot.",
            ),
            "punctuation:punctuation_exclamation": (
                None,
                "Calm and steady without exclamation marks.",
                "Watch out for this!",
            ),
        }

        self.assertEqual(set(cases.keys()), set(v2.NEW_29_IF_IDS))
        for cid, (kw, good_txt, bad_txt) in cases.items():
            prompt_hint = (
                "In your response, the word prior should appear 3 times."
                if cid == "keywords:word_count_different_numbers"
                else ""
            )
            ok_good, detail_good = v2.check_v2_if_constraint(good_txt, {"id": cid, "kwargs": kw}, prompt_text=prompt_hint)
            ok_bad, detail_bad = v2.check_v2_if_constraint(bad_txt, {"id": cid, "kwargs": kw}, prompt_text=prompt_hint)
            self.assertTrue(ok_good, f"{cid} should PASS on valid input, got {detail_good}")
            self.assertFalse(ok_bad, f"{cid} should FAIL on invalid input, got {detail_bad}")

    def test_strict_no_preamble_and_constrained_response(self) -> None:
        ok1, _ = v2.check_v2_if_constraint("Here is your answer:\n42", {"id": "v2:strict_no_preamble", "kwargs": {}})
        ok2, _ = v2.check_v2_if_constraint("```\n42\n```", {"id": "v2:strict_no_preamble", "kwargs": {}})
        ok3, _ = v2.check_v2_if_constraint("42", {"id": "v2:strict_no_preamble", "kwargs": {}})
        self.assertFalse(ok1)
        self.assertFalse(ok2)
        self.assertTrue(ok3)

        ok_cr, _ = v2.check_v2_if_constraint("I think maybe.", {"id": "detectable_format:constrained_response", "kwargs": {}})
        self.assertTrue(ok_cr)

    def test_ast_literal_eval_offline_if_multi_constraints_and_zero_ifbench_overlap(self) -> None:
        """Fast deterministic offline verification of `ast.literal_eval` multi-constraint
        parsing, `>=98%` verifier coverage, and strict 0-overlap IFBench_test ID + prompt exclusion."""
        synthetic_ifbench_ids = {
            "count:word_count_range",
            "format:nested_bullets",
            "keywords:ifbench_heldout_marker",
        }
        # 1. Zero ID overlap between supported v2 training IDs and held-out IFBench_test IDs
        self.assertEqual(len(v2.V2_SUPPORTED_IF_IDS & synthetic_ifbench_ids), 0)

        # 2. Construct realistic `IF_multi_constraints_upto5` rows (Python-literal string ground_truth)
        heldout_prompt = "Summarize the 1848 revolutions in Europe in three concise paragraphs."
        mock_rows = []
        for i in range(40):
            gt = repr([
                {
                    "instruction_id": ["punctuation:punctuation_dot", "keywords:word_once"],
                    "kwargs": [None, {"keyword": f"topic{i}"}],
                }
            ])
            mock_rows.append({
                "key": f"offline_ok_{i}",
                "messages": [{"role": "user", "content": f"Explain distributed systems concept {i} cleanly without dots."}],
                "ground_truth": gt,
            })
        # Row containing a held-out IFBench_test constraint ID -> MUST be blocked
        mock_rows.append({
            "key": "offline_blocked_id",
            "messages": [{"role": "user", "content": "Write a technical overview of compiler optimization passes."}],
            "ground_truth": repr([
                {
                    "instruction_id": ["keywords:ifbench_heldout_marker", "punctuation:punctuation_dot"],
                    "kwargs": [{}, None],
                }
            ]),
        })
        # Row matching a held-out IFBench_test prompt -> MUST be blocked
        mock_rows.append({
            "key": "offline_blocked_prompt",
            "messages": [{"role": "user", "content": heldout_prompt}],
            "ground_truth": repr([
                {
                    "instruction_id": ["punctuation:punctuation_dot", "keywords:palindrome"],
                    "kwargs": [None, None],
                }
            ]),
        })

        heldout_norm = v2.s3_verifiers._norm_prompt(heldout_prompt)
        mock_blocklist = (
            {heldout_norm},
            {heldout_norm[:120]},
            [v2.s3_verifiers._token_set(heldout_prompt)],
        )
        items, stats = v2.build_v2_if_pool(
            n_if=30,
            if_think_frac=0.80,
            strict_preamble_frac=0.20,
            seed=42,
            dataset_rows=mock_rows,
            ifbench_blocklist=mock_blocklist,
            ifbench_ids=synthetic_ifbench_ids,
        )
        self.assertEqual(stats["skipped_ifbench_id_overlap"], 1)
        self.assertEqual(stats["skipped_ifbench_prompt_overlap"], 1)
        self.assertGreaterEqual(stats["verifiable_pct"], 98.0, f"Low verifier coverage: {stats}")
        self.assertEqual(len(items), 30)
        for it in items:
            cids = {c["id"] for c in it["meta"]["constraints"]}
            self.assertEqual(len(cids & synthetic_ifbench_ids), 0)
            self.assertNotEqual(it["prompt"].strip(), heldout_prompt)
            self.assertGreaterEqual(len(it["meta"]["constraints"]), 2)

    @pytest.mark.network
    def test_ast_literal_eval_real_if_multi_constraints_and_zero_ifbench_overlap(self) -> None:
        from datasets import load_dataset

        # 1. Exact 0/58 ID overlap against IFBench_test
        ifbench_ds = load_dataset("allenai/IFBench_test", split="train")
        ifbench_ids = {str(iid).strip() for row in ifbench_ds for iid in (row.get("instruction_id_list") or [])}
        self.assertEqual(len(ifbench_ids), 58)
        self.assertEqual(len(v2.V2_SUPPORTED_IF_IDS & ifbench_ids), 0)

        # 2. Real IF_multi_constraints_upto5 sample parsing + >=98% verifier coverage
        raw_sample = load_dataset("allenai/IF_multi_constraints_upto5", split="train[:400]")
        items, stats = v2.build_v2_if_pool(
            n_if=120,
            if_think_frac=0.80,
            strict_preamble_frac=0.20,
            seed=42,
            dataset_rows=raw_sample,
            ifbench_ids=ifbench_ids,
        )
        self.assertGreaterEqual(stats["verifiable_pct"], 98.0, f"Low verifier coverage: {stats}")
        self.assertGreater(len(items), 50)
        for it in items:
            cids = {c["id"] for c in it["meta"]["constraints"]}
            self.assertEqual(len(cids & ifbench_ids), 0)
            self.assertGreaterEqual(len(it["meta"]["constraints"]), 2)

    def test_humaneval_dedup_stub_formatter_and_kodcode_runner(self) -> None:
        he_block = (
            set(v2.HUMANEVAL_BUILTIN_ENTRY_POINTS),
            [{"compute", "fibonacci", "number", "return", "nth", "sequence"}],
        )
        # Entry-point exact match blocked
        self.assertTrue(v2.is_code_overlapping_humaneval("has_close_elements", "Check elements.", he_block))
        # Jaccard >= 0.65 blocked
        self.assertTrue(
            v2.is_code_overlapping_humaneval(
                "custom_fn_xyz",
                "Compute fibonacci number and return nth sequence",
                he_block,
                jaccard_thresh=0.65,
            )
        )
        # Distinct problem allowed
        self.assertFalse(
            v2.is_code_overlapping_humaneval(
                "count_distinct_elements",
                "Given a sorted array of temperatures, count unique readings.",
                he_block,
                jaccard_thresh=0.65,
            )
        )

        # Stub formatter must strip doctest `>>>` and `assert` lines cleanly (ZERO leaked asserts!)
        stub = v2.format_kodcode_stub_prompt(
            "def count_distinct_elements(nums: list[int]) -> int:",
            "Returns count of distinct elements.\n>>> count_distinct_elements([1, 2, 2])\n2\nassert count_distinct_elements([]) == 0\nO(n log n) time.",
        )
        self.assertIn("def count_distinct_elements(nums: list[int]) -> int:", stub)
        self.assertNotIn("assert", stub.lower())
        self.assertNotIn(">>>", stub)
        self.assertIn("O(n log n) time.", stub)

        # Subprocess runner: pass, fail, pytest shim (raises + approx + parametrize), and timeout
        test_src = (
            "import pytest\n"
            "from solution import safe_div\n\n"
            "@pytest.mark.parametrize('a,b,exp', [(6, 2, 3.0), (1, 4, 0.25)])\n"
            "def test_valid(a, b, exp):\n"
            "    assert safe_div(a, b) == pytest.approx(exp)\n\n"
            "def test_zero():\n"
            "    with pytest.raises(ValueError):\n"
            "        safe_div(1, 0)\n"
        )
        good_sol = (
            "```python\n"
            "import math\n"
            "def safe_div(a, b):\n"
            "    if b == 0:\n"
            "        raise ValueError('zero')\n"
            "    return float(a) / float(b)\n"
            "```"
        )
        bad_sol = "```python\ndef safe_div(a, b):\n    return a / b\n```"
        slow_sol = "```python\nimport time\ndef safe_div(a, b):\n    time.sleep(3)\n    return 0\n```"

        ok_pass, d_pass = v2.verify_kodcode_solution(good_sol, test_src, timeout=5.0)
        ok_fail, _ = v2.verify_kodcode_solution(bad_sol, test_src, timeout=5.0)
        ok_to, d_to = v2.verify_kodcode_solution(slow_sol, test_src, timeout=0.6)
        self.assertTrue(ok_pass, f"Expected pass, got {d_pass}")
        self.assertFalse(ok_fail)
        self.assertFalse(ok_to)
        self.assertEqual(d_to, "timeout")

    def test_disable_dre_and_no_overlong_domains(self) -> None:
        code_item = {
            "id": "code_test_1",
            "domain": "code",
            "prompt": "stub",
            "enable_thinking": True,
            "meta": {
                "runner": "kodcode",
                "test_src": "from solution import f\ndef test_ok():\n    assert f(2) == 4\n",
                "timeout": 5.0,
            },
        }
        long_think = (
            "<think>\nLet's compute f(x) = x * x. The answer is def f(x): return x * x.\n"
            "Wait, let me double check this carefully. " + ("Checking edge cases again and again. " * 25)
            + "</think>\n```python\ndef f(x):\n    return x * x\n```"
        )
        # Code with disable_dre_domains={'code'} & no_overlong_domains={'code'} -> ZERO overlong penalty & ZERO DRE!
        sc_code = v2.score_rollout(
            code_item,
            long_think,
            completion_tokens=2900,
            l_max=3072,
            l_cache=768,
            overlong_lambda=0.25,
            disable_dre_domains={"code"},
            no_overlong_domains={"code"},
            dre_min_comp_tokens=1200,
            dre_min_saved_chars=400,
        )
        self.assertTrue(sc_code["passed"])
        self.assertAlmostEqual(sc_code["raw_reward"], 1.0)
        self.assertAlmostEqual(sc_code["shaped_reward"], 1.0)
        self.assertIsNone(sc_code["dre_edited_text"])

        # Same length on IF domain -> DAPO overlong penalty applies AND DRE triggers when >=1200 tokens!
        if_item = {
            "id": "if_test_1",
            "domain": "if",
            "prompt": "Answer with no dots.",
            "enable_thinking": True,
            "meta": {"constraints": [{"id": "punctuation:punctuation_dot", "kwargs": None}]},
        }
        long_if = (
            "<think>\nNeed an answer with no dots: Hello brave world\n"
            "Wait, let me verify there are no dots. " + ("Re-checking every single character carefully. " * 20)
            + "</think>\nHello brave world"
        )
        sc_if_long = v2.score_rollout(
            if_item,
            long_if,
            completion_tokens=2900,
            l_max=3072,
            l_cache=768,
            overlong_lambda=0.25,
            disable_dre_domains={"code"},
            no_overlong_domains={"code"},
            dre_min_comp_tokens=1200,
            dre_min_saved_chars=400,
        )
        self.assertTrue(sc_if_long["passed"])
        self.assertLess(sc_if_long["shaped_reward"], 1.0)
        self.assertIsNotNone(sc_if_long["dre_edited_text"])

        # Short IF rollout (<1200 tokens) -> DRE skipped!
        sc_if_short = v2.score_rollout(
            if_item,
            long_if,
            completion_tokens=600,
            l_max=3072,
            l_cache=768,
            overlong_lambda=0.25,
            disable_dre_domains={"code"},
            no_overlong_domains={"code"},
            dre_min_comp_tokens=1200,
            dre_min_saved_chars=400,
        )
        self.assertTrue(sc_if_short["passed"])
        self.assertIsNone(sc_if_short["dre_edited_text"])

    def test_sapo_arg_parser_backwards_compat_and_v2_flags(self) -> None:
        # Default v1 args untouched
        a_v1 = sapo.build_arg_parser().parse_args([])
        self.assertEqual(a_v1.dataset_version, "v1")
        self.assertEqual(a_v1.disable_dre_domains, "")
        self.assertEqual(a_v1.no_overlong_domains, "")
        self.assertEqual(a_v1.l_cache, 512)
        self.assertAlmostEqual(a_v1.overlong_lambda, 0.5)

        # Full v2 CLI flags parse cleanly
        a_v2 = sapo.build_arg_parser().parse_args([
            "--dataset-version", "v2",
            "--cycles", "20",
            "--n-if", "1100", "--n-code", "500", "--n-math", "400",
            "--if-think-frac", "0.80",
            "--max-new-tokens", "3072", "--max-seq-len", "4096",
            "--l-cache", "768", "--overlong-lambda", "0.25",
            "--disable-dre-domains", "code",
            "--no-overlong-domains", "code",
            "--beta-kl", "0.03", "--lr", "3.5e-5", "--save-every", "5",
        ])
        self.assertEqual(a_v2.dataset_version, "v2")
        self.assertEqual(a_v2.disable_dre_domains, "code")
        self.assertEqual(a_v2.no_overlong_domains, "code")
        self.assertEqual(a_v2.l_cache, 768)
        self.assertAlmostEqual(a_v2.overlong_lambda, 0.25)


if __name__ == "__main__":
    unittest.main()
