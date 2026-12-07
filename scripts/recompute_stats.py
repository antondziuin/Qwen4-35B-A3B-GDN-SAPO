#!/usr/bin/env python3
"""Standalone pure-stdlib statistical recomputation & CI verification script.

Reads the sanitized per-item binary outcome JSONLs under `results/v1_1/per_item/*.jsonl`
(14 models x 962 items = 13,468 item outcomes; zero prompts/completions) and independently
recomputes from scratch using ONLY the Python standard library (`math`, `json`, `pathlib`):

  1. Per-benchmark exact pass counts (n/N), accuracy (%), 95% Wilson score intervals,
     truncation rates, finished-conditional accuracies (`fin-cond`), mean response tokens,
     exact 4-benchmark macro-means, and pooled 962 strict pass rates for all 14 models.
  2. Exact 2x2 paired McNemar discordant counts (n10, n01), exact two-sided binomial p-values,
     and Edwards continuity-corrected chi2 across all 25 model comparisons x 7 tests = 175 tests.
  3. Step-down Holm-Bonferroni (`p_holm_175`, `p_holm_50`) and Benjamini-Hochberg FDR
     (`q_bh_175`, `q_bh_50`) multiple-testing adjustments across BOTH:
       - All 175 tests in `results/v1_1/paired_mcnemar_v11.json` (25 pairs x 7 metrics), and
       - The 50 headline tests reported in the `README.md` McNemar table (10 pairs x 5 strict columns).

Usage:
  python scripts/recompute_stats.py --verify   # CI verification gate (exits 0 iff 0 discrepancies)
  python scripts/recompute_stats.py --write    # Regenerate results/v1_1/paired_mcnemar_v11.json
  python scripts/recompute_stats.py            # Print full summary report without writing files
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_V11_DIR = REPO_ROOT / "results" / "v1_1"
PER_ITEM_DIR = RESULTS_V11_DIR / "per_item"
SCORECARD_PATH = RESULTS_V11_DIR / "v11_master_scorecard.json"
MCNEMAR_PATH = RESULTS_V11_DIR / "paired_mcnemar_v11.json"

WILSON_Z_95 = 1.959963984540054
EXPECTED_BENCH_COUNTS = {
    "gpqa": 198,
    "humaneval_plus": 164,
    "ifbench_think": 300,
    "ifbench_nothink": 300,
}

# Canonical 25 model comparison pairs (175 total McNemar tests = 25 pairs x 7 metrics)
CANONICAL_PAIRS: List[Tuple[str, str]] = [
    ("v3_c15_Q8", "Base_Q8_0"),
    ("v3_c15_Q8", "v2_c10_Q8"),
    ("v2_c10_Q8", "Base_Q8_0"),
    ("v102_Improved_13.88G", "Base_UD_IQ2_M"),
    ("v102_Improved_13.88G", "Base_UD_IQ2_S"),
    ("v102_Improved_13.88G", "Base_CNIF_13.81G"),
    ("v102_Improved_13.88G", "Base_Q8_0"),
    ("v102_Improved_13.88G", "v2_c10_Q8"),
    ("v102_Improved_13.88G", "v102_Abliterated_13.88G"),
    ("v11_Abliterated_t16_14.12G", "Base_UD_IQ2_M"),
    ("v11_Abliterated_t16_14.12G", "Base_UD_IQ2_S"),
    ("v11_Abliterated_t16_14.12G", "Base_CNIF_13.81G"),
    ("v11_Abliterated_t16_14.12G", "Base_Q8_0"),
    ("v11_Abliterated_t16_14.12G", "v102_Abliterated_13.88G"),
    ("v11_Abliterated_t16_14.12G", "v102_Improved_13.88G"),
    ("v11_Abliterated_t16_14.12G", "v3_c15_Q8"),
    ("v11_Q4K_13.88G", "v3_c15_Q8"),
    ("v11_HQGDN_14.12G", "v3_c15_Q8"),
    ("v11_Soup50_14.12G", "v3_c15_Q8"),
    ("v11_Q4K_13.88G", "v102_Improved_13.88G"),
    ("v11_HQGDN_14.12G", "v102_Improved_13.88G"),
    ("v11_Soup50_14.12G", "v102_Improved_13.88G"),
    ("v11_Q4K_13.88G", "Base_UD_IQ2_M"),
    ("v11_HQGDN_14.12G", "Base_UD_IQ2_M"),
    ("v11_Soup50_14.12G", "Base_UD_IQ2_M"),
]

ALL_SEVEN_METRICS = (
    "gpqa",
    "humaneval",
    "ifbench_think_strict",
    "ifbench_think_loose",
    "ifbench_nothink_strict",
    "ifbench_nothink_loose",
    "pooled_962_strict",
)

# Exact 10 comparison pairs x 5 strict columns = 50 headline tests in README.md
README_HEADLINE_PAIRS = (
    "v3_c15_Q8_vs_Base_Q8_0",
    "v3_c15_Q8_vs_v2_c10_Q8",
    "v102_Improved_13.88G_vs_Base_UD_IQ2_M",
    "v102_Improved_13.88G_vs_Base_Q8_0",
    "v11_Abliterated_t16_14.12G_vs_Base_UD_IQ2_M",
    "v11_Abliterated_t16_14.12G_vs_Base_Q8_0",
    "v11_Abliterated_t16_14.12G_vs_v102_Abliterated_13.88G",
    "v11_Abliterated_t16_14.12G_vs_v102_Improved_13.88G",
    "v11_Q4K_13.88G_vs_v3_c15_Q8",
    "v11_HQGDN_14.12G_vs_v3_c15_Q8",
)
README_HEADLINE_METRICS = (
    "gpqa",
    "humaneval",
    "ifbench_think_strict",
    "ifbench_nothink_strict",
    "pooled_962_strict",
)


def wilson_ci(k: int, n: int, z: float = WILSON_Z_95) -> Tuple[float, float, float]:
    """Return (pct, ci_low_pct, ci_high_pct) for a 95% Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return round(p * 100.0, 2), round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def exact_binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for H0: p = 0.5 using pure integer math.comb.

    Matches `scipy.stats.binomtest(k, n, p=0.5, alternative='two-sided').pvalue` identically.
    """
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    if 2 * m == n:
        return 1.0
    # Compute exact integer tail numerator / 2^(n-1) without precision loss
    tail_sum = sum(math.comb(n, i) for i in range(m + 1))
    # Multiply by 2 via dividing by 2^(n-1)
    p = math.ldexp(float(tail_sum), -(n - 1))
    return min(1.0, p)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        if val > running_max:
            running_max = val
        adj[orig_idx] = running_max
    return adj


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Step-up Benjamini-Hochberg FDR q-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        p = float(indexed[rank_rev][1])
        val = min(1.0, (m / (rank_rev + 1)) * p)
        if val < running_min:
            running_min = val
        q_sorted[rank_rev] = running_min
    adj = [0.0] * m
    for rank, (orig_idx, _) in enumerate(indexed):
        adj[orig_idx] = q_sorted[rank]
    return adj


def load_per_item_dir(per_item_dir: Path) -> Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]:
    """Return nested dict: data[model_id][benchmark][item_id] = record."""
    if not per_item_dir.exists():
        raise FileNotFoundError(f"Per-item directory not found: {per_item_dir}")
    data: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    for p in sorted(per_item_dir.glob("*.jsonl")):
        model_id = p.stem
        by_bench: Dict[str, Dict[str, Dict[str, Any]]] = {b: {} for b in EXPECTED_BENCH_COUNTS}
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            b = rec["benchmark"]
            iid = str(rec["item_id"])
            if iid in by_bench[b]:
                raise ValueError(f"Duplicate item_id {iid!r} in {p.name} ({b})")
            by_bench[b][iid] = rec
        for b, expected_n in EXPECTED_BENCH_COUNTS.items():
            if len(by_bench[b]) != expected_n:
                raise ValueError(f"{model_id}/{b}: expected {expected_n} rows, found {len(by_bench[b])}")
        data[model_id] = by_bench
    if not data:
        raise ValueError(f"No .jsonl files found in {per_item_dir}")
    return data


def compute_model_metrics(by_bench: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    exact_ratios: List[float] = []
    pool_passed = 0
    pool_total = 0

    for b in ("gpqa", "humaneval_plus", "ifbench_think", "ifbench_nothink"):
        recs = list(by_bench[b].values())
        n = len(recs)
        k_pass = sum(1 for r in recs if r["passed"])
        pct, ci_lo, ci_hi = wilson_ci(k_pass, n)
        trunc_n = sum(1 for r in recs if r["truncated"])
        fin_recs = [r for r in recs if r["finished"]]
        fin_pass = sum(1 for r in fin_recs if r["passed"])
        cond_fin = round(fin_pass / len(fin_recs) * 100.0, 2) if fin_recs else 0.0
        toks = [r["response_tokens"] for r in recs if r.get("response_tokens") is not None]
        avg_tok = round(sum(toks) / len(toks), 1) if toks else None

        exact_ratios.append(k_pass / n)
        pool_passed += k_pass
        pool_total += n

        if b == "gpqa":
            out["gpqa"] = {
                "acc_pct": pct,
                "correct": k_pass,
                "total": n,
                "ci95": [ci_lo, ci_hi],
                "cond_acc_finished_pct": cond_fin,
                "truncated_pct": round(trunc_n / n * 100.0, 2),
                "avg_tokens": avg_tok,
            }
        elif b == "humaneval_plus":
            out["humaneval_plus"] = {
                "pass_at_1_pct": pct,
                "passed": k_pass,
                "total": n,
                "ci95": [ci_lo, ci_hi],
                "cond_acc_finished_pct": cond_fin,
                "truncated_pct": round(trunc_n / n * 100.0, 2),
                "avg_tokens": avg_tok,
            }
        else:
            k_loose = sum(1 for r in recs if r.get("passed_loose"))
            loose_pct, loose_lo, loose_hi = wilson_ci(k_loose, n)
            out[b] = {
                "strict_pct": pct,
                "strict_passed": k_pass,
                "loose_pct": loose_pct,
                "loose_passed": k_loose,
                "total": n,
                "strict_ci95": [ci_lo, ci_hi],
                "loose_ci95": [loose_lo, loose_hi],
                "cond_strict_finished_pct": cond_fin,
                "truncated_pct": round(trunc_n / n * 100.0, 2),
                "avg_tokens": avg_tok,
            }

    macro_exact = sum(exact_ratios) / 4.0 * 100.0
    out["macro_mean_4bench_pct"] = round(macro_exact, 2)
    out["macro_mean_4bench_exact"] = round(macro_exact, 4)
    out["pooled_962_strict_passed"] = pool_passed
    out["pooled_962_strict_pct"] = round(pool_passed / pool_total * 100.0, 2)
    return out


def compute_mcnemar_cell(oa: Dict[str, bool], ob: Dict[str, bool]) -> Dict[str, Any]:
    keys = sorted(set(oa) & set(ob))
    if len(keys) != len(oa) or len(keys) != len(ob):
        raise ValueError(f"Item ID alignment mismatch: {len(keys)} vs {len(oa)}/{len(ob)}")
    n = len(keys)
    n11 = sum(1 for k in keys if oa[k] and ob[k])
    n10 = sum(1 for k in keys if oa[k] and not ob[k])
    n01 = sum(1 for k in keys if not oa[k] and ob[k])
    n00 = sum(1 for k in keys if not oa[k] and not ob[k])
    disc = n10 + n01
    p_exact = exact_binom_two_sided(min(n10, n01), disc)
    chi2_cc = ((abs(n10 - n01) - 1.0) ** 2 / disc) if (disc > 0 and abs(n10 - n01) >= 1) else 0.0
    a_pass = n11 + n10
    b_pass = n11 + n01
    return {
        "n": n,
        "a_passed": a_pass,
        "b_passed": b_pass,
        "a_acc_pct": round(a_pass / n * 100.0, 2),
        "b_acc_pct": round(b_pass / n * 100.0, 2),
        "delta_pp": round((a_pass - b_pass) / n * 100.0, 2),
        "n11_both_pass": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00_both_fail": n00,
        "discordant": disc,
        "mcnemar_exact_p": round(p_exact, 6),
        "mcnemar_chi2_cc": round(chi2_cc, 4),
        "_raw_p_full": p_exact,
    }


def compute_all_mcnemar(
    per_item: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    pairs: Sequence[Tuple[str, str]] = CANONICAL_PAIRS,
) -> Dict[str, Any]:
    comparisons: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_keys: List[Tuple[str, str]] = []
    all_raw_p: List[float] = []
    readme_keys: List[Tuple[str, str]] = []
    readme_raw_p: List[float] = []

    readme_pair_set = set(README_HEADLINE_PAIRS)
    readme_metric_set = set(README_HEADLINE_METRICS)

    for a, b in pairs:
        pair_key = f"{a}_vs_{b}"
        ba, bb = per_item[a], per_item[b]
        comp: Dict[str, Dict[str, Any]] = {}
        comp["gpqa"] = compute_mcnemar_cell(
            {k: bool(v["passed"]) for k, v in ba["gpqa"].items()},
            {k: bool(v["passed"]) for k, v in bb["gpqa"].items()},
        )
        comp["humaneval"] = compute_mcnemar_cell(
            {k: bool(v["passed"]) for k, v in ba["humaneval_plus"].items()},
            {k: bool(v["passed"]) for k, v in bb["humaneval_plus"].items()},
        )
        comp["ifbench_think_strict"] = compute_mcnemar_cell(
            {k: bool(v["passed"]) for k, v in ba["ifbench_think"].items()},
            {k: bool(v["passed"]) for k, v in bb["ifbench_think"].items()},
        )
        comp["ifbench_think_loose"] = compute_mcnemar_cell(
            {k: bool(v["passed_loose"]) for k, v in ba["ifbench_think"].items()},
            {k: bool(v["passed_loose"]) for k, v in bb["ifbench_think"].items()},
        )
        comp["ifbench_nothink_strict"] = compute_mcnemar_cell(
            {k: bool(v["passed"]) for k, v in ba["ifbench_nothink"].items()},
            {k: bool(v["passed"]) for k, v in bb["ifbench_nothink"].items()},
        )
        comp["ifbench_nothink_loose"] = compute_mcnemar_cell(
            {k: bool(v["passed_loose"]) for k, v in ba["ifbench_nothink"].items()},
            {k: bool(v["passed_loose"]) for k, v in bb["ifbench_nothink"].items()},
        )
        pool_a, pool_b = {}, {}
        for bn in ("gpqa", "humaneval_plus", "ifbench_think", "ifbench_nothink"):
            for k, v in ba[bn].items():
                pool_a[f"{bn}::{k}"] = bool(v["passed"])
            for k, v in bb[bn].items():
                pool_b[f"{bn}::{k}"] = bool(v["passed"])
        comp["pooled_962_strict"] = compute_mcnemar_cell(pool_a, pool_b)
        comparisons[pair_key] = comp

        for mk in ALL_SEVEN_METRICS:
            all_keys.append((pair_key, mk))
            all_raw_p.append(float(comp[mk]["_raw_p_full"]))
            if pair_key in readme_pair_set and mk in readme_metric_set:
                readme_keys.append((pair_key, mk))
                readme_raw_p.append(float(comp[mk]["_raw_p_full"]))

    assert len(all_keys) == 175, f"Expected 175 total tests, got {len(all_keys)}"
    assert len(readme_keys) == 50, f"Expected 50 README headline tests, got {len(readme_keys)}"

    holm_175 = holm_bonferroni(all_raw_p)
    bh_175 = benjamini_hochberg(all_raw_p)
    holm_50 = holm_bonferroni(readme_raw_p)
    bh_50 = benjamini_hochberg(readme_raw_p)

    # Attach adjusted p-values
    for (pk, mk), ph, qb in zip(all_keys, holm_175, bh_175):
        cell = comparisons[pk][mk]
        cell["p_holm_175"] = round(ph, 6)
        cell["q_bh_175"] = round(qb, 6)
        cell["p_holm_50"] = None
        cell["q_bh_50"] = None

    for (pk, mk), ph, qb in zip(readme_keys, holm_50, bh_50):
        cell = comparisons[pk][mk]
        cell["p_holm_50"] = round(ph, 6)
        cell["q_bh_50"] = round(qb, 6)

    def _summarize_family(keys_list: List[Tuple[str, str]], holm_vals: List[float], bh_vals: List[float]) -> Dict[str, Any]:
        raw_sig = []
        raw_gains = 0
        raw_drops = 0
        holm_sig = 0
        bh_sig = 0
        min_raw_p = 1.0
        min_holm = 1.0
        min_bh = 1.0
        for (pk, mk), ph, qb in zip(keys_list, holm_vals, bh_vals):
            cell = comparisons[pk][mk]
            rp = float(cell["_raw_p_full"])
            min_raw_p = min(min_raw_p, rp)
            min_holm = min(min_holm, ph)
            min_bh = min(min_bh, qb)
            if rp < 0.05:
                raw_sig.append(
                    {
                        "comparison": pk,
                        "metric": mk,
                        "delta_pp": cell["delta_pp"],
                        "n10": cell["n10_a_only"],
                        "n01": cell["n01_b_only"],
                        "raw_p": cell["mcnemar_exact_p"],
                        "p_holm": round(ph, 6),
                        "q_bh": round(qb, 6),
                    }
                )
                if cell["delta_pp"] > 0:
                    raw_gains += 1
                elif cell["delta_pp"] < 0:
                    raw_drops += 1
            if ph < 0.05:
                holm_sig += 1
            if qb < 0.05:
                bh_sig += 1
        raw_sig.sort(key=lambda r: r["raw_p"])
        return {
            "total_tests": len(keys_list),
            "alpha": 0.05,
            "raw_p_lt_005": len(raw_sig),
            "raw_p_lt_005_gains": raw_gains,
            "raw_p_lt_005_drops": raw_drops,
            "holm_lt_005": holm_sig,
            "bh_fdr_lt_005": bh_sig,
            "min_raw_p": round(min_raw_p, 6),
            "min_p_holm": round(min_holm, 6),
            "min_q_bh": round(min_bh, 6),
            "nominal_p_lt_005_details": raw_sig,
        }

    summary = {
        "all_175_tests": _summarize_family(all_keys, holm_175, bh_175),
        "readme_50_headline_tests": _summarize_family(readme_keys, holm_50, bh_50),
        "readme_headline_pairs": list(README_HEADLINE_PAIRS),
        "readme_headline_metrics": list(README_HEADLINE_METRICS),
    }

    # Remove internal full-precision helper key before serialization
    for pk in comparisons:
        for mk in comparisons[pk]:
            comparisons[pk][mk].pop("_raw_p_full", None)

    return {
        "schema_version": "qwen4_v11_paired_mcnemar_v2",
        "method": (
            "Exact two-sided paired McNemar binomial test on ID-aligned discordant pairs (n10 vs n01) "
            "plus Edwards continuity-corrected chi2, step-down Holm-Bonferroni (`p_holm_175`, `p_holm_50`), "
            "and Benjamini-Hochberg FDR (`q_bh_175`, `q_bh_50`). Independently reproducible via "
            "`python scripts/recompute_stats.py --verify`."
        ),
        "multiple_testing_summary": summary,
        "comparisons": comparisons,
    }


def verify_against_committed(
    recomputed_models: Dict[str, Dict[str, Any]],
    recomputed_mc: Dict[str, Any],
) -> List[str]:
    errors: List[str] = []

    # 1. Verify v11_master_scorecard.json
    sc = json.loads(SCORECARD_PATH.read_text(encoding="utf-8"))
    sc_models = sc.get("models", {})
    if set(sc_models.keys()) != set(recomputed_models.keys()):
        errors.append(f"Scorecard model set mismatch: {set(sc_models) ^ set(recomputed_models)}")
    for mid, rec in recomputed_models.items():
        if mid not in sc_models:
            continue
        ref = sc_models[mid]
        for k in ("macro_mean_4bench_pct", "macro_mean_4bench_exact", "pooled_962_strict_passed", "pooled_962_strict_pct"):
            if ref.get(k) != rec[k]:
                errors.append(f"Scorecard {mid}.{k}: file={ref.get(k)} != recomputed={rec[k]}")
        for b, fields in [
            ("gpqa", ("acc_pct", "correct", "total", "ci95", "cond_acc_finished_pct", "truncated_pct", "avg_tokens")),
            ("humaneval_plus", ("pass_at_1_pct", "passed", "total", "ci95", "truncated_pct", "avg_tokens")),
            ("ifbench_think", ("strict_pct", "strict_passed", "loose_pct", "loose_passed", "total", "strict_ci95", "cond_strict_finished_pct", "truncated_pct", "avg_tokens")),
            ("ifbench_nothink", ("strict_pct", "strict_passed", "loose_pct", "loose_passed", "total", "strict_ci95", "cond_strict_finished_pct", "truncated_pct", "avg_tokens")),
        ]:
            for fk in fields:
                rv = ref[b].get(fk)
                cv = rec[b].get(fk)
                if rv is None:
                    # Legacy Phase 0 summaries omitted optional fin-cond/trunc/avg_tokens fields
                    continue
                if isinstance(rv, list) and isinstance(cv, list):
                    if any(abs(float(x) - float(y)) > 0.011 for x, y in zip(rv, cv)):
                        errors.append(f"Scorecard {mid}.{b}.{fk}: file={rv} != recomputed={cv}")
                elif isinstance(rv, (int, float)) and isinstance(cv, (int, float)):
                    if abs(float(rv) - float(cv)) > 0.011:
                        errors.append(f"Scorecard {mid}.{b}.{fk}: file={rv} != recomputed={cv}")
                elif rv != cv:
                    errors.append(f"Scorecard {mid}.{b}.{fk}: file={rv} != recomputed={cv}")

    # 2. Verify paired_mcnemar_v11.json
    mc_file = json.loads(MCNEMAR_PATH.read_text(encoding="utf-8"))
    if mc_file.get("multiple_testing_summary") != recomputed_mc["multiple_testing_summary"]:
        errors.append("paired_mcnemar_v11.json multiple_testing_summary mismatch (run --write to sync)")
    file_comps = mc_file.get("comparisons", {})
    rec_comps = recomputed_mc["comparisons"]
    if set(file_comps.keys()) != set(rec_comps.keys()):
        errors.append(f"McNemar comparison set mismatch: {set(file_comps) ^ set(rec_comps)}")
    for pk, r_pair in rec_comps.items():
        if pk not in file_comps:
            continue
        f_pair = file_comps[pk]
        for mk, r_cell in r_pair.items():
            f_cell = f_pair.get(mk, {})
            for fk, rv in r_cell.items():
                fv = f_cell.get(fk)
                if fv is None and rv is None:
                    continue
                if isinstance(rv, float) and isinstance(fv, (int, float)):
                    if abs(float(fv) - rv) > 1e-6:
                        errors.append(f"McNemar {pk}.{mk}.{fk}: file={fv} != recomputed={rv}")
                elif fv != rv:
                    errors.append(f"McNemar {pk}.{mk}.{fk}: file={fv} != recomputed={rv}")

    return errors


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute & verify v1.1.0 benchmark and McNemar statistics from per-item binary JSONLs.")
    parser.add_argument("--per-item-dir", type=Path, default=PER_ITEM_DIR, help="Directory of per-item *.jsonl files")
    parser.add_argument("--verify", action="store_true", help="Verify zero discrepancies against committed JSON ledgers (CI mode)")
    parser.add_argument("--write", action="store_true", help="Write recomputed results/v1_1/paired_mcnemar_v11.json")
    args = parser.parse_args(argv)

    per_item = load_per_item_dir(args.per_item_dir)
    recomputed_models = {mid: compute_model_metrics(by_b) for mid, by_b in sorted(per_item.items())}
    recomputed_mc = compute_all_mcnemar(per_item)

    if args.write:
        MCNEMAR_PATH.write_text(json.dumps(recomputed_mc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"[recompute_stats] Wrote {MCNEMAR_PATH.relative_to(REPO_ROOT)} ({MCNEMAR_PATH.stat().st_size:,d} B)")

    s175 = recomputed_mc["multiple_testing_summary"]["all_175_tests"]
    s50 = recomputed_mc["multiple_testing_summary"]["readme_50_headline_tests"]
    print(f"[recompute_stats] Models verified: {len(recomputed_models)} (x 962 items = {len(recomputed_models)*962:,d} outcomes)")
    print(
        f"[recompute_stats] All 175 tests : raw p<0.05 = {s175['raw_p_lt_005']}/175 "
        f"({s175['raw_p_lt_005_gains']} gains, {s175['raw_p_lt_005_drops']} drops) | "
        f"Holm<0.05 = {s175['holm_lt_005']}/175 (min={s175['min_p_holm']:.6f}) | "
        f"BH-FDR<0.05 = {s175['bh_fdr_lt_005']}/175 (min={s175['min_q_bh']:.6f})"
    )
    print(
        f"[recompute_stats] README 50 tests: raw p<0.05 = {s50['raw_p_lt_005']}/50 "
        f"({s50['raw_p_lt_005_gains']} gains, {s50['raw_p_lt_005_drops']} drops) | "
        f"Holm<0.05 = {s50['holm_lt_005']}/50 (min={s50['min_p_holm']:.6f}) | "
        f"BH-FDR<0.05 = {s50['bh_fdr_lt_005']}/50 (min={s50['min_q_bh']:.6f})"
    )

    if args.verify:
        errs = verify_against_committed(recomputed_models, recomputed_mc)
        if errs:
            print(f"[recompute_stats] VERIFY FAILED ({len(errs)} discrepancies):", file=sys.stderr)
            for e in errs[:30]:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print("[recompute_stats] VERIFY PASS: 0 discrepancies across all 14 scorecard models and all 175 McNemar tests!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
