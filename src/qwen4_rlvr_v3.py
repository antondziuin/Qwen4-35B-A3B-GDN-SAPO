#!/usr/bin/env python3
"""
Qwen4-35B-A3B Phase 1 v3 (v1.1) — GPQA Overthinking Cure + IFBench No-Think Boost RLVR Suite.

Targeted Surgical Upgrades Over Phase 1 v2 (`qwen4_rlvr_v2.py`):
  1. GPQA Overthinking Cure (`domain == "stem"`):
     - Loads 100% ungated OOD graduate-level STEM MCQs (`m-a-p/SuperGPQA` primary +
       `TIGER-Lab/MMLU-Pro` STEM fallback) with strict ZERO-overlap verification against
       all 198 canonical `fingertap/GPQA-Diamond` questions (exact normalized match +
       substring containment + word-token Jaccard >= 0.55 + 5-gram shingle overlap >= 0.25).
     - Applies gentle `6K–8K` soft overlong-CoT damping (`stem_overlong_cap=6144` ->
       `stem_max_new_tokens=8192`, `stem_overlong_lambda=0.25`) paired with STEM-aware
       Dynamic Rollout Editing (DRE) that trims redundant trailing verification loops after
       the model first derives the winning MCQ option in `<think>`.
     - Goal: cut GPQA `16K` truncation rate from `15.7% -> ~8%` while preserving `91.6–92.7%`
       finished accuracy (`-> 81–84%` GPQA Diamond!).
  2. IFBench No-Think Boost (`25%` of total rollout curriculum, up from `11%`):
     - Partitions `allenai/IF_multi_constraints_upto5` into zero-scratchpad-solvable
       formatting/structure/avoidance constraints (`NOTHINK_SAFE_IF_IDS`) vs
       scratchpad-requiring counting/ratio/algorithmic constraints (`SCRATCHPAD_HEAVY_IF_IDS`).
     - Restricts No-Think IF prompts strictly to `NOTHINK_SAFE_IF_IDS` with a `<=1024`-token
       rollout cap (`if_nothink_max_tokens=1024`) while preserving `0/58` `IFBench_test`
       constraint-ID & prompt-Jaccard exclusion and `v2:strict_no_preamble`.
     - Default curriculum (`n_if=1000` [500 Think + 500 No-Think], `n_code=400`, `n_stem=400`,
       `n_math=200` -> exact `25% IF-NoThink / 25% IF-Think / 20% Code / 20% Grad-STEM / 10% Math`).
  3. Zero-Regression Code & Math Preservation:
     - Reuses `qwen4_rlvr_v2.build_v2_code_pool` (preserving `344`-row HumanEval+ KodCode dedup)
       and `s3_verifiers._build_math_pool` (hard verifiable MATH L4-5).
     - Preserves domain-aware `--disable-dre-domains code --no-overlong-domains code`.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import qwen4_rlvr_v2  # noqa: E402
import s3_verifiers  # noqa: E402


# =============================================================================
# 1. Zero-Scratchpad-Solvable No-Think IF Partition
# =============================================================================

# Constraints requiring exact word/character/sentence/letter counting, frequency ratios,
# palindromes, exact positional indexing, or multi-step algorithmic verification.
# Excluded from No-Think IF rollouts (remain in Think-ON IF rollouts!).
SCRATCHPAD_HEAVY_IF_IDS: Set[str] = {
    "count:count_increment_word",
    "count:count_unique",
    "count:counting_composition",
    "count:lowercase_counting",
    "letters:letter_counting",
    "letters:letter_counting2",
    "keywords:frequency",
    "keywords:letter_frequency",
    "keywords:word_count_different_numbers",
    "keywords:palindrome",
    "keywords:keyword_specific_position",
    "keywords:no_adjacent_consecutive",
    "new:copy_span_idx",
    "length_constraints:number_words",
    "length_constraints:number_sentences",
    "change_case:capital_word_frequency",
}

# Zero-scratchpad-solvable formatting / structure / avoidance / start-end / case / keyword
# existence constraints that a No-Think assistant can satisfy cleanly in <=1024 tokens.
NOTHINK_SAFE_IF_IDS: Set[str] = qwen4_rlvr_v2.V2_SUPPORTED_IF_IDS - SCRATCHPAD_HEAVY_IF_IDS

# Sanity invariant: strict disjoint partition of V2_SUPPORTED_IF_IDS
assert NOTHINK_SAFE_IF_IDS.isdisjoint(SCRATCHPAD_HEAVY_IF_IDS)
assert (NOTHINK_SAFE_IF_IDS | SCRATCHPAD_HEAVY_IF_IDS) == qwen4_rlvr_v2.V2_SUPPORTED_IF_IDS


def is_nothink_safe_if_item(constraints: Sequence[Dict[str, Any]]) -> bool:
    """True iff every constraint in `constraints` is solvable cleanly without a `<think>` scratchpad."""
    if not constraints:
        return False
    cids = [str(c.get("id") or "").strip() for c in constraints]
    if any(cid not in NOTHINK_SAFE_IF_IDS for cid in cids):
        return False
    return True


# =============================================================================
# 2. Strict Zero-Overlap GPQA Diamond Blocklist & Dedup Engine
# =============================================================================

_GPQA_WORD_RE = re.compile(r"[a-z0-9]+")


def _stem_norm_tokens(text: str) -> List[str]:
    """Lowercase alphanumeric token sequence used for exact/Jaccard/n-gram dedup."""
    return _GPQA_WORD_RE.findall((text or "").lower())


def _stem_ngram_shingles(tokens: Sequence[str], n: int = 5) -> Set[Tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def build_gpqa_blocklist_from_questions(
    questions: Iterable[str],
    ngram_n: int = 5,
) -> Dict[str, Any]:
    """Compile normalized hashes, token sets, and n-gram shingles for GPQA Diamond dedup."""
    norm_set: Set[str] = set()
    norm_long: List[str] = []
    token_sets: List[Set[str]] = []
    shingle_sets: List[Set[Tuple[str, ...]]] = []

    for q in questions:
        raw = str(q or "").strip()
        if not raw:
            continue
        # Strip trailing MCQ option blocks if embedded so question stems always match cleanly
        stem_only = re.split(r"\n\s*(?:\(?[A-D]\)|[A-D][.:])\s+", raw, maxsplit=1)[0].strip()
        for variant in ({raw, stem_only} if stem_only and stem_only != raw else {raw}):
            norm = s3_verifiers._norm_prompt(variant)
            if not norm or norm in norm_set:
                continue
            norm_set.add(norm)
            if len(norm) >= 60:
                norm_long.append(norm)
            toks = _stem_norm_tokens(variant)
            if toks:
                token_sets.append(set(toks))
                shingles = _stem_ngram_shingles(toks, n=int(ngram_n))
                if shingles:
                    shingle_sets.append(shingles)

    return {
        "n_questions": len(norm_set),
        "ngram_n": int(ngram_n),
        "norm_set": norm_set,
        "norm_long": norm_long,
        "token_sets": token_sets,
        "shingle_sets": shingle_sets,
    }


def load_gpqa_diamond_blocklist(
    extra_questions: Optional[Iterable[str]] = None,
    ngram_n: int = 5,
    allow_hf_download: bool = True,
) -> Dict[str, Any]:
    """Load all 198 canonical GPQA Diamond questions into a strict zero-overlap blocklist.

    Resolution order:
      1. Optional caller-supplied `extra_questions` (for deterministic offline unit tests).
      2. Local cached JSONL files under `results_a100/qwen4_upgrade/` if they include question text.
      3. Ungated canonical `fingertap/GPQA-Diamond` (`split="test"`, 198 questions — exact eval split
         used by `run_p0_full_eval.py`).
      4. Fallback `Idavidrein/gpqa` (`gpqa_diamond`, `split="train"`) if `HF_TOKEN` is authorized.
    """
    questions: List[str] = []
    if extra_questions is not None:
        questions.extend(str(q) for q in extra_questions if str(q or "").strip())

    # 1. Check local JSONL files if they happen to store question stems
    if len(questions) < 190:
        local_candidates = [
            SCRIPT_DIR.parent / "data" / "gpqa_diamond_questions.jsonl",
            Path("./data/gpqa_diamond_questions.jsonl"),
        ]
        for p in local_candidates:
            if p.exists():
                try:
                    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if not ln.strip():
                            continue
                        rec = json.loads(ln)
                        qtxt = str(rec.get("question") or rec.get("Question") or "").strip()
                        if qtxt:
                            questions.append(qtxt)
                except (OSError, json.JSONDecodeError) as exc:
                    warnings.warn(f"Failed to read local GPQA blocklist {p} ({type(exc).__name__}: {exc}).", RuntimeWarning, stacklevel=2)

    # 2. Load canonical 198 GPQA Diamond questions from HF datasets
    if allow_hf_download and len(questions) < 190:
        tok = os.environ.get("HF_TOKEN")
        hf_sources: List[Tuple[str, Optional[str], str, str]] = [
            ("fingertap/GPQA-Diamond", None, "test", "question"),
            ("Idavidrein/gpqa", "gpqa_diamond", "train", "Question"),
        ]
        for ds_name, cfg_name, split_name, q_col in hf_sources:
            try:
                from datasets import load_dataset

                if cfg_name is not None:
                    ds = load_dataset(ds_name, cfg_name, split=split_name, token=tok)
                else:
                    ds = load_dataset(ds_name, split=split_name, token=tok)
                loaded = [str(r.get(q_col) or "").strip() for r in ds if str(r.get(q_col) or "").strip()]
                if loaded:
                    questions.extend(loaded)
                    break
            except Exception as exc:
                warnings.warn(f"GPQA Diamond source {ds_name} unavailable ({type(exc).__name__}: {exc}); trying fallback.", RuntimeWarning, stacklevel=2)
                continue

    return build_gpqa_blocklist_from_questions(questions, ngram_n=ngram_n)


def is_prompt_overlapping_gpqa(
    question_text: str,
    blocklist: Dict[str, Any],
    jaccard_thresh: float = 0.55,
    ngram_thresh: float = 0.25,
) -> Tuple[bool, str]:
    """Multi-layer GPQA Diamond contamination check (exact norm + substring + Jaccard + 5-gram)."""
    if not blocklist or not blocklist.get("norm_set"):
        return False, "empty_blocklist"

    raw = str(question_text or "").strip()
    if not raw:
        return False, "empty_text"

    norm = s3_verifiers._norm_prompt(raw)
    if norm in blocklist["norm_set"]:
        return True, "exact_norm"

    if len(norm) >= 60:
        for bn in blocklist["norm_long"]:
            if norm in bn or bn in norm:
                return True, "substring_norm"

    toks = _stem_norm_tokens(raw)
    if not toks:
        return False, "no_tokens"
    tok_set = set(toks)

    for bt in blocklist["token_sets"]:
        inter = len(tok_set & bt)
        if inter == 0:
            continue
        union = len(tok_set | bt)
        if union > 0 and (inter / union) >= float(jaccard_thresh):
            return True, f"jaccard>={jaccard_thresh:.2f}"

    ngram_n = int(blocklist.get("ngram_n", 5))
    shingles = _stem_ngram_shingles(toks, n=ngram_n)
    if shingles:
        for bs in blocklist["shingle_sets"]:
            inter = len(shingles & bs)
            if inter == 0:
                continue
            denom = min(len(shingles), len(bs))
            if denom > 0 and (inter / denom) >= float(ngram_thresh):
                return True, f"{ngram_n}gram>={ngram_thresh:.2f}"

    return False, "clean"


# =============================================================================
# 3. OOD Graduate-STEM Loader (`SuperGPQA` Primary + `MMLU-Pro` STEM Fallback)
# =============================================================================

_SUPERGPQA_STEM_DISCIPLINES: Set[str] = {
    "science",
    "engineering",
    "medicine",
    "agronomy",
}

_SUPERGPQA_STEM_KEYWORDS: Tuple[str, ...] = (
    "physics", "chemistry", "biology", "math", "mathematics", "statistics",
    "computer", "engineering", "quantum", "molecular", "biochem", "astronomy",
    "astrophysics", "materials", "electronic", "electrical", "mechanical",
    "chemical", "nuclear", "genetics", "neuroscience", "optics", "thermodynamics",
    "pharmacology", "microbiology", "biophysics", "geophysics", "geology",
)

_MMLU_PRO_STEM_CATEGORIES: Set[str] = {
    "physics",
    "chemistry",
    "biology",
    "math",
    "computer science",
    "engineering",
}


def _is_supergpqa_stem_row(row: Dict[str, Any]) -> bool:
    disc = str(row.get("discipline") or "").strip().lower()
    field = str(row.get("field") or "").strip().lower()
    subfield = str(row.get("subfield") or "").strip().lower()
    if disc in _SUPERGPQA_STEM_DISCIPLINES:
        return True
    blob = f"{disc} {field} {subfield}"
    return any(kw in blob for kw in _SUPERGPQA_STEM_KEYWORDS)


def format_stem_mcq_prompt(
    question: str,
    options: Sequence[str],
) -> Tuple[str, List[str]]:
    """Format a graduate-level MCQ prompt matching `run_p0_full_eval.py`'s Final Answer contract."""
    letters: List[str] = []
    opt_lines: List[str] = []
    for idx, opt in enumerate(options):
        if idx >= 26:
            break
        letter = chr(ord("A") + idx)
        letters.append(letter)
        opt_lines.append(f"({letter}) {str(opt).strip()}")

    prompt = (
        "Answer the following graduate-level multiple-choice STEM question carefully and concisely.\n"
        "Show only the essential derivation steps without repeating checks, and conclude with "
        'a single line of the form "Final Answer: (X)" where X is the correct option letter.\n\n'
        f"Question:\n{str(question).strip()}\n\n"
        "Options:\n"
        + "\n".join(opt_lines)
    )
    return prompt, letters


def _parse_stem_row(row: Dict[str, Any], default_source: str) -> Optional[Dict[str, Any]]:
    """Normalize either a `m-a-p/SuperGPQA` or `TIGER-Lab/MMLU-Pro` row into a canonical STEM MCQ dict."""
    question = str(row.get("question") or "").strip()
    options_raw = row.get("options")
    if not question or not isinstance(options_raw, (list, tuple)) or len(options_raw) < 2:
        return None
    options = [str(o).strip() for o in options_raw if str(o).strip()]
    if len(options) < 2 or len(options) > 10:
        return None
    if not qwen4_rlvr_v2._is_english_text(question, min_latin_ratio=0.80):
        return None

    # Resolve gold option letter (SuperGPQA uses `answer_letter`, MMLU-Pro uses `answer` or `answer_index`)
    gold_letter = str(row.get("answer_letter") or "").strip().upper()
    if not gold_letter:
        ans = str(row.get("answer") or "").strip().upper()
        if len(ans) == 1 and "A" <= ans <= "Z":
            gold_letter = ans
        elif row.get("answer_index") is not None:
            try:
                ai = int(row["answer_index"])
                if 0 <= ai < len(options):
                    gold_letter = chr(ord("A") + ai)
            except (TypeError, ValueError):
                gold_letter = ""

    valid_letters = [chr(ord("A") + i) for i in range(len(options))]
    if gold_letter not in valid_letters:
        return None

    difficulty = str(row.get("difficulty") or "hard").strip().lower()
    discipline = str(row.get("discipline") or row.get("category") or "STEM").strip()
    field = str(row.get("field") or row.get("category") or "").strip()
    row_uid = str(row.get("uuid") or row.get("question_id") or "")
    return {
        "question": question,
        "options": options,
        "gold": gold_letter,
        "valid_letters": valid_letters,
        "difficulty": difficulty,
        "discipline": discipline,
        "field": field,
        "source": str(row.get("source") or default_source),
        "uid": row_uid,
    }


def build_v3_stem_pool(
    n_stem: int = 400,
    seed: int = 42,
    stem_max_new_tokens: int = 8192,
    gpqa_blocklist: Optional[Dict[str, Any]] = None,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    jaccard_thresh: float = 0.55,
    ngram_thresh: float = 0.25,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build OOD graduate-level STEM MCQ pool (`m-a-p/SuperGPQA` + `TIGER-Lab/MMLU-Pro` fallback)
    with strict ZERO overlap against all 198 canonical GPQA Diamond questions."""
    stats: Dict[str, Any] = {
        "requested": int(n_stem),
        "gpqa_blocklist_size": 0,
        "scanned": 0,
        "skipped_non_stem": 0,
        "skipped_malformed": 0,
        "blocked_gpqa_overlap": 0,
        "blocked_reasons": {},
        "duplicates_dropped": 0,
        "selected": 0,
        "sources": {},
        "difficulties": {},
    }
    if int(n_stem) <= 0:
        return [], stats

    if gpqa_blocklist is None:
        gpqa_blocklist = load_gpqa_diamond_blocklist(allow_hf_download=(rows is None))
    stats["gpqa_blocklist_size"] = int(gpqa_blocklist.get("n_questions", 0))

    raw_sources: List[Tuple[str, Any, bool]] = []
    if rows is not None:
        raw_sources.append(("injected_stem", list(rows), False))
    else:
        raw_sources.append(("m-a-p/SuperGPQA", None, True))
        raw_sources.append(("TIGER-Lab/MMLU-Pro", None, False))

    rng = random.Random(int(seed) + 404)
    seen_norm: Set[str] = set()
    hard_bucket: List[Dict[str, Any]] = []
    mid_bucket: List[Dict[str, Any]] = []
    other_bucket: List[Dict[str, Any]] = []

    for src_name, src_rows_maybe, is_supergpqa in raw_sources:
        if len(hard_bucket) + len(mid_bucket) >= int(n_stem) * 2:
            break
        if src_rows_maybe is None:
            from datasets import load_dataset

            tok = os.environ.get("HF_TOKEN")
            split_name = "train" if is_supergpqa else "test"
            try:
                src_rows = list(load_dataset(src_name, split=split_name, token=tok))
            except Exception as exc:
                print(f"  [RLVR-v3 STEM] {src_name} load warning: {exc}", flush=True)
                continue
        else:
            src_rows = src_rows_maybe
        order = list(range(len(src_rows)))
        rng.shuffle(order)
        for idx in order:
            row = src_rows[idx]
            stats["scanned"] += 1

            # Filter to STEM disciplines/categories
            if is_supergpqa:
                if not _is_supergpqa_stem_row(row):
                    stats["skipped_non_stem"] += 1
                    continue
            elif src_name == "TIGER-Lab/MMLU-Pro":
                cat = str(row.get("category") or "").strip().lower()
                if cat not in _MMLU_PRO_STEM_CATEGORIES:
                    stats["skipped_non_stem"] += 1
                    continue

            parsed = _parse_stem_row(row, default_source=src_name)
            if parsed is None:
                stats["skipped_malformed"] += 1
                continue

            norm_q = s3_verifiers._norm_prompt(parsed["question"])
            if norm_q in seen_norm:
                stats["duplicates_dropped"] += 1
                continue

            overlap, reason = is_prompt_overlapping_gpqa(
                parsed["question"],
                gpqa_blocklist,
                jaccard_thresh=jaccard_thresh,
                ngram_thresh=ngram_thresh,
            )
            if overlap:
                stats["blocked_gpqa_overlap"] += 1
                stats["blocked_reasons"][reason] = stats["blocked_reasons"].get(reason, 0) + 1
                continue

            seen_norm.add(norm_q)
            prompt_text, valid_letters = format_stem_mcq_prompt(parsed["question"], parsed["options"])
            item = {
                "id": f"stemv3_{len(seen_norm) - 1:05d}",
                "domain": "stem",
                "prompt": prompt_text,
                "enable_thinking": True,
                "max_new_tokens": int(stem_max_new_tokens),
                "meta": {
                    "source": parsed["source"],
                    "uid": parsed["uid"],
                    "gold": parsed["gold"],
                    "valid_letters": valid_letters,
                    "discipline": parsed["discipline"],
                    "field": parsed["field"],
                    "difficulty": parsed["difficulty"],
                },
            }
            diff = parsed["difficulty"]
            if diff == "hard":
                hard_bucket.append(item)
            elif diff == "middle":
                mid_bucket.append(item)
            else:
                other_bucket.append(item)

            if len(hard_bucket) + len(mid_bucket) >= int(n_stem) * 3:
                break

        if len(hard_bucket) + len(mid_bucket) >= int(n_stem) * 2:
            break

    # Prioritize graduate-level hard -> middle -> other so rollouts trigger genuine deep STEM thinking
    rng.shuffle(hard_bucket)
    rng.shuffle(mid_bucket)
    rng.shuffle(other_bucket)
    combined = hard_bucket + mid_bucket + other_bucket
    selected = combined[: int(n_stem)]
    for i, it in enumerate(selected):
        it["id"] = f"stemv3_{i:04d}"
        src = it["meta"]["source"]
        diff = it["meta"]["difficulty"]
        stats["sources"][src] = stats["sources"].get(src, 0) + 1
        stats["difficulties"][diff] = stats["difficulties"].get(diff, 0) + 1

    stats["selected"] = len(selected)
    print(
        f"[RLVR-v3 STEM] Selected {len(selected)}/{n_stem} OOD grad-STEM MCQs "
        f"(sources={stats['sources']}, diff={stats['difficulties']}, "
        f"gpqa_blocked={stats['blocked_gpqa_overlap']}/{stats['gpqa_blocklist_size']} blocklist, "
        f"max_new_tokens={stem_max_new_tokens})",
        flush=True,
    )
    return selected, stats


# =============================================================================
# 4. IF v3 Pool Builder (25% Total No-Think Boost with Zero-Scratchpad Filter)
# =============================================================================

def _extract_if_row_prompt(row: Dict[str, Any]) -> str:
    """Extract user prompt from canonical `allenai/IF_multi_constraints_upto5` (`messages[0].content`) or `prompt`."""
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict):
        return str(msgs[0].get("content") or "").strip()
    return str(row.get("prompt") or "").strip()


def _normalize_ifbench_blocklist(
    ifbench_blocklist: Optional[Any],
) -> Tuple[Set[str], Set[str], List[Set[str]]]:
    if ifbench_blocklist is None:
        return s3_verifiers.load_ifbench_test_blocklist()
    if isinstance(ifbench_blocklist, tuple) and len(ifbench_blocklist) == 3:
        return ifbench_blocklist
    # Convenience for unit tests passing a plain iterable of raw held-out prompt strings
    norm_set: Set[str] = set()
    prefix_set: Set[str] = set()
    tok_sets: List[Set[str]] = []
    for p in ifbench_blocklist:
        s = str(p or "").strip()
        if not s:
            continue
        np_s = s3_verifiers._norm_prompt(s)
        norm_set.add(np_s)
        if len(np_s) >= 40:
            prefix_set.add(np_s[:120])
        ts = s3_verifiers._token_set(s)
        if ts:
            tok_sets.append(ts)
    return norm_set, prefix_set, tok_sets


def build_v3_if_pool(
    n_if: int = 1000,
    if_think_frac: float = 0.50,
    strict_preamble_frac: float = 0.25,
    if_nothink_max_tokens: int = 1024,
    seed: int = 42,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    ifbench_blocklist: Optional[Any] = None,
    ifbench_ids: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build Phase 1 v3 IF pool splitting Think-ON vs zero-scratchpad-solvable No-Think items.

    Guarantees:
      - `0/58` `IFBench_test` constraint-ID overlap (`qwen4_rlvr_v2._load_ifbench_heldout_ids()`)
        AND prompt Jaccard >= 0.70 blocklist exclusion (`s3_verifiers.load_ifbench_test_blocklist()`).
      - Every No-Think IF item (`enable_thinking=False`) contains ONLY constraints in
        `NOTHINK_SAFE_IF_IDS` (zero counting/ratio/algorithmic scratchpad constraints!) AND
        carries `max_new_tokens = int(if_nothink_max_tokens)` (default `1024`).
      - Think-ON IF items retain full multi-constraint coverage (including counting/letters).
    """
    n_target = int(n_if)
    if n_target <= 0:
        return [], {"selected": 0, "think_selected": 0, "nothink_selected": 0}

    if rows is None:
        from datasets import load_dataset

        ds = load_dataset("allenai/IF_multi_constraints_upto5", split="train")
        row_list = list(ds)
    else:
        row_list = list(rows)

    blocklist = _normalize_ifbench_blocklist(ifbench_blocklist)
    heldout_ids = set(ifbench_ids) if ifbench_ids is not None else qwen4_rlvr_v2._load_ifbench_heldout_ids()

    # Belt-and-suspenders anti-contamination assertion: 0 overlap between v3/v2 IDs and IFBench_test IDs
    overlap_ids = qwen4_rlvr_v2.V2_SUPPORTED_IF_IDS & heldout_ids
    if overlap_ids:
        raise RuntimeError(f"CONTAMINATION GUARD: v3 IF verifier IDs overlap IFBench_test: {sorted(overlap_ids)}")

    rng = random.Random(int(seed) + 109)
    order = list(range(len(row_list)))
    rng.shuffle(order)

    n_think_target = int(round(n_target * max(0.0, min(1.0, float(if_think_frac)))))
    n_nothink_target = n_target - n_think_target

    nothink_safe_cands: List[Dict[str, Any]] = []
    think_heavy_cands: List[Dict[str, Any]] = []
    seen_prompts: Set[str] = set()

    stats: Dict[str, Any] = {
        "total_scanned": 0,
        "skipped_non_english": 0,
        "skipped_single_or_empty": 0,
        "skipped_non_en_lang_req": 0,
        "skipped_ifbench_id_overlap": 0,
        "skipped_ifbench_prompt_overlap": 0,
        "skipped_unsupported_id": 0,
        "nothink_safe_candidates": 0,
        "think_heavy_candidates": 0,
        "strict_preamble_attached": 0,
        "if_nothink_max_tokens": int(if_nothink_max_tokens),
    }

    for idx in order:
        row = row_list[idx]
        stats["total_scanned"] += 1
        prompt = _extract_if_row_prompt(row)
        if not prompt or len(prompt) < 16 or len(prompt) > 3500:
            stats["skipped_single_or_empty"] += 1
            continue
        if not qwen4_rlvr_v2._is_english_text(prompt, min_latin_ratio=0.85):
            stats["skipped_non_english"] += 1
            continue

        try:
            constraints = qwen4_rlvr_v2._parse_if_ground_truth(row.get("ground_truth"))
        except Exception:
            stats["skipped_single_or_empty"] += 1
            continue

        if not (2 <= len(constraints) <= 5):
            stats["skipped_single_or_empty"] += 1
            continue

        has_non_en_req = any(
            c["id"] == "language:response_language"
            and str(c["kwargs"].get("language") or "en").strip().lower() not in ("en", "english")
            for c in constraints
        )
        if has_non_en_req:
            stats["skipped_non_en_lang_req"] += 1
            continue

        if any(c["id"] in heldout_ids for c in constraints):
            stats["skipped_ifbench_id_overlap"] += 1
            continue

        if blocklist[0] and s3_verifiers.is_prompt_overlapping_ifbench(prompt, blocklist, jaccard_thresh=0.70):
            stats["skipped_ifbench_prompt_overlap"] += 1
            continue

        if any(c["id"] not in qwen4_rlvr_v2.V2_SUPPORTED_IF_IDS for c in constraints):
            stats["skipped_unsupported_id"] += 1
            continue

        clean_constraints = [
            c for c in constraints
            if not (
                c["id"] == "language:response_language"
                and str(c["kwargs"].get("language") or "en").lower() in ("en", "english")
            )
        ]
        if len(clean_constraints) < 2:
            continue

        norm_p = s3_verifiers._norm_prompt(prompt)
        if norm_p in seen_prompts:
            continue
        seen_prompts.add(norm_p)

        item = {
            "id": f"ifv3_{len(seen_norm_dummy := seen_prompts) - 1:05d}_{row.get('key', idx)}",
            "domain": "if",
            "prompt": prompt,
            "enable_thinking": True,
            "meta": {
                "source": "allenai/IF_multi_constraints_upto5",
                "constraints": clean_constraints,
                "partial_credit": False,
            },
        }
        del seen_norm_dummy

        if is_nothink_safe_if_item(clean_constraints):
            stats["nothink_safe_candidates"] += 1
            nothink_safe_cands.append(item)
        else:
            stats["think_heavy_candidates"] += 1
            think_heavy_cands.append(item)

        if len(nothink_safe_cands) >= n_nothink_target + n_think_target and len(think_heavy_cands) >= n_think_target:
            break

    rng.shuffle(nothink_safe_cands)
    rng.shuffle(think_heavy_cands)

    # 1. Fill No-Think IF strictly from `nothink_safe_cands` ONLY (NEVER assign counting constraints to No-Think!)
    nothink_selected = nothink_safe_cands[:n_nothink_target]
    for it in nothink_selected:
        it["enable_thinking"] = False
        it["max_new_tokens"] = int(if_nothink_max_tokens)
        it["meta"]["if_mode"] = "nothink_safe"

    # 2. Fill Think-ON IF from remaining safe + scratchpad-heavy candidates (balanced mix!)
    leftover_safe = nothink_safe_cands[len(nothink_selected) :]
    # Prefer heavy counting/algorithmic items first for Think-ON, then fill with leftover safe items
    think_pool = think_heavy_cands + leftover_safe
    rng.shuffle(think_pool)
    think_selected = think_pool[:n_think_target]
    for it in think_selected:
        it["enable_thinking"] = True
        it["meta"]["if_mode"] = "think_full"

    selected = nothink_selected + think_selected

    # Attach strict zero-preamble constraint to compatible items (proportionally across both modes)
    n_strict_target = int(round(len(selected) * max(0.0, min(1.0, float(strict_preamble_frac)))))
    strict_added = 0
    for it in selected:
        if strict_added >= n_strict_target:
            break
        if qwen4_rlvr_v2._can_attach_strict_no_preamble(it["meta"]["constraints"]):
            it["prompt"] = it["prompt"] + qwen4_rlvr_v2._STRICT_NO_PREAMBLE_SUFFIX
            it["meta"]["constraints"].append({"id": "v2:strict_no_preamble", "kwargs": {"allow_code_fence": False}})
            strict_added += 1
    stats["strict_preamble_attached"] = strict_added

    rng.shuffle(selected)
    for i, it in enumerate(selected):
        mode_tag = "nt" if not it["enable_thinking"] else "th"
        it["id"] = f"ifv3_{mode_tag}_{i:04d}"

    stats["selected"] = len(selected)
    stats["think_selected"] = len(think_selected)
    stats["nothink_selected"] = len(nothink_selected)
    print(
        f"[RLVR-v3 IF] Selected {len(selected)}/{n_target} prompts "
        f"(No-Think safe={len(nothink_selected)} [cap={if_nothink_max_tokens} tok], "
        f"Think={len(think_selected)}, strict_no_preamble={strict_added}, "
        f"ifbench_blocked={stats['skipped_ifbench_id_overlap']}+{stats['skipped_ifbench_prompt_overlap']})",
        flush=True,
    )
    return selected, stats


# =============================================================================
# 5. STEM MCQ Verifier + STEM-Aware DRE Think Editor
# =============================================================================

def extract_stem_mcq_choice(text: str, valid_letters: Optional[Sequence[str]] = None) -> str:
    """Extract the final MCQ option letter (`A`..`J`) from a clean post-`</think>` response."""
    s = (text or "").strip()
    if not s:
        return ""
    allowed = {str(ch).strip().upper() for ch in (valid_letters or list("ABCDEFGHIJ")) if str(ch).strip()}
    if not allowed:
        allowed = set("ABCDEFGHIJ")
    cls = "".join(sorted(allowed))

    patterns = [
        rf"\\boxed\{{(?:\\text\{{)?\s*\(?([{cls}])\)?\s*\}}?\}}",
        rf"Final\s+Answer\s*[:\-]\s*\**\(?\s*([{cls}])\s*\)?\**",
        rf"(?:The\s+)?(?:correct\s+)?(?:answer|option|choice)\s+(?:is|:)\s*\**\(?\s*([{cls}])\s*\)?\**",
        rf"(?:^|\n)\s*\**\(?\s*([{cls}])\s*\)?\**\s*(?:$|\.)",
    ]
    for pat in patterns:
        matches = re.findall(pat, s, flags=re.IGNORECASE)
        if matches:
            cand = str(matches[-1]).strip().upper()
            if cand in allowed:
                return cand

    # Fallback: last standalone parenthesized or bare option letter near the end
    tail = s[-120:]
    m_paren = re.findall(rf"\(([{cls}])\)", tail)
    if m_paren:
        return m_paren[-1].upper()
    m_bare = re.findall(rf"\b([{cls}])\b", tail)
    if m_bare:
        return m_bare[-1].upper()
    return ""


def verify_stem_mcq_answer(
    clean_text: str,
    gold_letter: str,
    valid_letters: Optional[Sequence[str]] = None,
) -> Tuple[bool, str]:
    gold = str(gold_letter or "").strip().upper()
    pred = extract_stem_mcq_choice(clean_text, valid_letters=valid_letters)
    if not pred:
        return False, "no_choice"
    if pred == gold:
        return True, f"exact({pred})"
    return False, f"mismatch(pred={pred},gold={gold})"


def apply_v3_dre_think_edit(
    raw_text: str,
    domain: str,
    passed: bool,
    gold_letter: str = "",
    min_saved_chars: int = 400,
) -> Tuple[Optional[str], int]:
    """Domain-aware DRE think editor extending `s3_verifiers.apply_dre_think_edit` to `domain=='stem'`.

    For `stem` MCQs, locates the earliest point in `<think>` where the model arrives at the
    verified gold option letter (e.g. `answer is (C)`, `option C`, `therefore (C)`) and trims
    trailing redundant self-verification loops (`Wait`, `Let me double check`, `Let's verify`, ...)
    while preserving the exact final answer after `</think>`.
    """
    dom = str(domain or "").lower()
    if dom != "stem":
        return s3_verifiers.apply_dre_think_edit(
            raw_text or "",
            domain=dom,
            passed=passed,
            min_saved_chars=int(min_saved_chars),
        )

    if not passed or not raw_text:
        return None, 0

    prefix, think_body, after_think, unclosed = s3_verifiers.split_thinking(raw_text)
    if unclosed or not think_body or not after_think:
        return None, 0

    letter = (gold_letter or extract_stem_mcq_choice(after_think)).strip().upper()
    if not letter or len(letter) != 1:
        return None, 0

    esc = re.escape(letter)
    conc_pats = [
        rf"(?:final\s+answer|correct\s+(?:answer|option|choice)|answer|option|choice)\s*(?:is|must\s+be|should\s+be|=|:)\s*\(?\s*{esc}\s*\)?(?!\w)",
        rf"(?:therefore|thus|hence|so|conclude|gives|yields|select|choose|pick)[^\n]{{0,36}}\(\s*{esc}\s*\)",
        rf"(?:therefore|thus|hence|so)[^\n]{{0,24}}\b(?:option|choice)\s+{esc}\b",
    ]
    sol_pos: Optional[int] = None
    for pat in conc_pats:
        m = re.search(pat, think_body, flags=re.IGNORECASE)
        if m is not None:
            pos_end = m.end()
            if sol_pos is None or pos_end < sol_pos:
                sol_pos = pos_end
    if sol_pos is None:
        return None, 0

    # Advance cleanly to end of sentence/line
    m_eol = re.search(r"(?:\n|\.(?:\s|$))", think_body[sol_pos:])
    if m_eol:
        sol_pos = min(len(think_body), sol_pos + m_eol.end())

    search_tail = think_body[sol_pos:]
    earliest_rel: Optional[int] = None
    for pat in s3_verifiers._DRE_VERIFY_PATTERNS:
        m = pat.search(search_tail)
        if m is not None:
            rel = m.start()
            matched_seg = m.group(0)
            if matched_seg.startswith(".") or matched_seg.startswith("\n"):
                rel += 1
            if earliest_rel is None or rel < earliest_rel:
                earliest_rel = rel

    if earliest_rel is None:
        return None, 0

    cut_pos = sol_pos + earliest_rel
    edited_think = think_body[:cut_pos].rstrip()
    if len(edited_think) < 24:
        return None, 0

    saved_chars = len(think_body) - len(edited_think)
    if saved_chars < int(min_saved_chars):
        return None, 0

    has_open_tag = "<think>" in raw_text and re.search(r"<think>.*?</think>", raw_text, flags=re.DOTALL) is not None
    if has_open_tag:
        m_full = re.search(r"<think>(.*?)</think>", raw_text, flags=re.DOTALL)
        assert m_full is not None
        exact_after = raw_text[m_full.end() :]
        leading_nl = "\n" if think_body.startswith("\n") else ""
        trailing_nl = "\n" if think_body.endswith("\n") else ""
        edited_text = f"{prefix}<think>{leading_nl}{edited_think.lstrip()}{trailing_nl}</think>{exact_after}"
    else:
        _, exact_after = raw_text.split("</think>", 1)
        trailing_nl = "\n" if think_body.endswith("\n") else ""
        edited_text = f"{edited_think}{trailing_nl}</think>{exact_after}"

    approx_saved_tokens = max(1, saved_chars // 4)
    return edited_text, approx_saved_tokens


# =============================================================================
# 6. Unified Phase 1 v3 Curriculum Builder & Domain-Aware Scorer
# =============================================================================

def build_v3_prompt_pool(
    n_if: int = 1000,
    n_code: int = 400,
    n_stem: int = 400,
    n_math: int = 200,
    if_think_frac: float = 0.50,
    strict_preamble_frac: float = 0.25,
    if_nothink_max_tokens: int = 1024,
    stem_max_new_tokens: int = 8192,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build the Phase 1 v3 (v1.1) RLVR curriculum:
      - 25% IF No-Think (zero-scratchpad-solvable constraints, <=1024-tok cap, 0/58 IFBench overlap)
      - 25% IF Think-ON (full multi-constraint coverage, 0/58 IFBench overlap)
      - 20% Code (`KodCode-Light-RL-10K`, 344-row HumanEval+ dedup)
      - 20% OOD Graduate-STEM (`SuperGPQA` / `MMLU-Pro` STEM, 0/198 GPQA Diamond overlap, 8K cap)
      - 10% Hard MATH (verifiable L4-5)
    """
    rng = random.Random(int(seed))
    if_items, _ = build_v3_if_pool(
        n_if=n_if,
        if_think_frac=if_think_frac,
        strict_preamble_frac=strict_preamble_frac,
        if_nothink_max_tokens=if_nothink_max_tokens,
        seed=seed,
    )
    code_items, _ = qwen4_rlvr_v2.build_v2_code_pool(
        n_code=n_code,
        stub_frac=0.50,
        seed=seed,
    )
    stem_items, _ = build_v3_stem_pool(
        n_stem=n_stem,
        seed=seed,
        stem_max_new_tokens=stem_max_new_tokens,
    )
    math_items = s3_verifiers._build_math_pool(int(n_math), random.Random(int(seed) + 303)) if int(n_math) > 0 else []
    for it in math_items:
        it["enable_thinking"] = True

    pool = if_items + code_items + stem_items + math_items
    rng.shuffle(pool)

    n_tot = max(1, len(pool))
    n_if_nt = sum(1 for it in pool if it["domain"] == "if" and not it.get("enable_thinking", True))
    n_if_th = sum(1 for it in pool if it["domain"] == "if" and it.get("enable_thinking", True))
    print(
        f"[RLVR-v3 Pool] Total={len(pool)} | IF-NoThink={n_if_nt} ({100.0 * n_if_nt / n_tot:.1f}%) | "
        f"IF-Think={n_if_th} ({100.0 * n_if_th / n_tot:.1f}%) | Code={len(code_items)} | "
        f"STEM={len(stem_items)} | Math={len(math_items)}",
        flush=True,
    )
    return pool


def score_rollout(
    item: Dict[str, Any],
    raw_text: str,
    completion_tokens: int,
    l_max: int = 3072,
    l_cache: int = 768,
    overlong_lambda: float = 0.25,
    disable_dre_domains: Optional[Iterable[str]] = None,
    no_overlong_domains: Optional[Iterable[str]] = None,
    dre_min_comp_tokens: int = 1200,
    dre_min_saved_chars: int = 400,
    stem_overlong_cap: int = 6144,
    stem_overlong_lambda: float = 0.25,
) -> Dict[str, Any]:
    """Score a single Phase 1 v3 rollout with domain-specific overlong damping & STEM-aware DRE.

    For `domain == "stem"`:
      - Zero penalty for `completion_tokens <= stem_overlong_cap` (default `6144`, protecting genuine
        deep graduate-STEM derivations).
      - Gentle linear ramp from `0.0` at `stem_overlong_cap` to `-stem_overlong_lambda` (`-0.25`)
        at `eff_l_max = max(stem_overlong_cap + 1, item_max_new_tokens or l_max)` (default `8192`).
      - DRE is ACTIVE by default (unless `"stem"` is explicitly listed in `disable_dre_domains`),
        using `apply_v3_dre_think_edit` to trim post-solution verification loops.
    For `domain in ("if", "math", "code")`:
      - Delegates verification to `qwen4_rlvr_v2` / `s3_verifiers` while honoring per-item
        `item.get("max_new_tokens")` (e.g. `<=1024` for No-Think IF) and `no_overlong_domains` /
        `disable_dre_domains` (e.g. `code`).
    """
    domain = str(item.get("domain") or "").lower()
    meta = item.get("meta") or {}
    disabled_dre = {d.strip().lower() for d in (disable_dre_domains or ()) if d and d.strip()}
    no_overlong = {d.strip().lower() for d in (no_overlong_domains or ()) if d and d.strip()}

    # Honor per-item token cap when present (e.g., 1024 for No-Think IF, 8192 for STEM)
    item_l_max = int(item.get("max_new_tokens") or l_max)
    eff_l_cache = min(int(l_cache), max(1, item_l_max // 4)) if item.get("max_new_tokens") else int(l_cache)

    _, _, clean_text, unclosed = s3_verifiers.split_thinking(raw_text or "")

    passed = False
    raw_reward = 0.0
    reason = "fail"

    if unclosed and not clean_text:
        passed = False
        raw_reward = 0.0
        reason = "unclosed_think"
    elif domain == "stem":
        gold = str(meta.get("gold") or "")
        valid_letters = meta.get("valid_letters")
        ok, detail = verify_stem_mcq_answer(clean_text, gold, valid_letters=valid_letters)
        passed = bool(ok)
        raw_reward = 1.0 if passed else 0.0
        reason = f"stem_{detail}"
    elif domain == "if":
        constraints = meta.get("constraints") or []
        all_ok, frac, failed = qwen4_rlvr_v2.check_v2_if_constraints(
            clean_text,
            constraints,
            prompt_text=str(item.get("prompt") or ""),
        )
        passed = bool(all_ok)
        raw_reward = float(frac) if meta.get("partial_credit", False) else (1.0 if passed else 0.0)
        reason = "pass" if passed else f"if_fail({frac:.2f}):{';'.join(failed[:3])}"
    elif domain == "math":
        pred = s3_verifiers.extract_math_answer(clean_text)
        gold = str(meta.get("gold") or "")
        ok, detail = s3_verifiers.verify_math_answer(pred, gold)
        passed = bool(ok)
        raw_reward = 1.0 if passed else 0.0
        reason = f"math_{detail}"
    elif domain == "code":
        timeout = float(meta.get("timeout", 5.0))
        if meta.get("runner") == "kodcode":
            ok, detail = qwen4_rlvr_v2.verify_kodcode_solution(clean_text, str(meta.get("test_src") or ""), timeout=timeout)
        else:
            ok, detail = s3_verifiers.verify_code_solution(
                clean_text,
                meta.get("test_list") or [],
                test_setup=str(meta.get("test_setup") or ""),
                timeout=timeout,
            )
        passed = bool(ok)
        raw_reward = 1.0 if passed else 0.0
        reason = f"code_{detail}"
    else:
        reason = f"unknown_domain:{domain}"

    # Domain-aware soft overlong shaping
    if domain in no_overlong:
        r_len = 0.0
    elif domain == "stem":
        eff_lam = float(stem_overlong_lambda)
        ramp_start = int(stem_overlong_cap)
        ramp_end = max(ramp_start + 1, item_l_max)
        if eff_lam > 0.0 and int(completion_tokens) > ramp_start:
            frac_over = (int(completion_tokens) - ramp_start) / float(ramp_end - ramp_start)
            r_len = max(-eff_lam, min(0.0, -eff_lam * frac_over))
        else:
            r_len = 0.0
    else:
        eff_lam = float(overlong_lambda)
        if eff_lam > 0.0:
            excess = max(0, int(completion_tokens) - (item_l_max - eff_l_cache))
            r_len = max(-eff_lam, min(0.0, -eff_lam * (excess / max(1, eff_l_cache))))
        else:
            r_len = 0.0

    shaped_reward = float(raw_reward) + r_len

    # Domain- and length-gated DRE (active on `stem`, `if`, `math`; disabled on `disable_dre_domains` e.g. `code`)
    if domain in disabled_dre or int(completion_tokens) < int(dre_min_comp_tokens):
        dre_edited_text, dre_saved_tokens = None, 0
    else:
        dre_edited_text, dre_saved_tokens = apply_v3_dre_think_edit(
            raw_text or "",
            domain=domain,
            passed=passed,
            gold_letter=str(meta.get("gold") or ""),
            min_saved_chars=int(dre_min_saved_chars),
        )

    return {
        "raw_reward": float(raw_reward),
        "shaped_reward": float(shaped_reward),
        "overlong_penalty": float(r_len),
        "passed": bool(passed),
        "clean_text": clean_text,
        "dre_edited_text": dre_edited_text,
        "dre_saved_tokens": int(dre_saved_tokens),
        "reason": reason,
    }


def score_group_parallel(
    items_and_rollouts: List[Tuple[Dict[str, Any], str, int]],
    l_max: int = 3072,
    l_cache: int = 768,
    overlong_lambda: float = 0.25,
    max_workers: int = 16,
    disable_dre_domains: Optional[Iterable[str]] = None,
    no_overlong_domains: Optional[Iterable[str]] = None,
    dre_min_comp_tokens: int = 1200,
    dre_min_saved_chars: int = 400,
    stem_overlong_cap: int = 6144,
    stem_overlong_lambda: float = 0.25,
) -> List[Dict[str, Any]]:
    """Verify a batch of Phase 1 v3 rollouts in parallel, strictly preserving input order."""
    n = len(items_and_rollouts)
    if n == 0:
        return []
    if n == 1 or max_workers <= 1:
        return [
            score_rollout(
                it, txt, ntok,
                l_max=l_max,
                l_cache=l_cache,
                overlong_lambda=overlong_lambda,
                disable_dre_domains=disable_dre_domains,
                no_overlong_domains=no_overlong_domains,
                dre_min_comp_tokens=dre_min_comp_tokens,
                dre_min_saved_chars=dre_min_saved_chars,
                stem_overlong_cap=stem_overlong_cap,
                stem_overlong_lambda=stem_overlong_lambda,
            )
            for (it, txt, ntok) in items_and_rollouts
        ]

    workers = min(int(max_workers), n)

    def _run(entry: Tuple[Dict[str, Any], str, int]) -> Dict[str, Any]:
        it, txt, ntok = entry
        return score_rollout(
            it, txt, ntok,
            l_max=l_max,
            l_cache=l_cache,
            overlong_lambda=overlong_lambda,
            disable_dre_domains=disable_dre_domains,
            no_overlong_domains=no_overlong_domains,
            dre_min_comp_tokens=dre_min_comp_tokens,
            dre_min_saved_chars=dre_min_saved_chars,
            stem_overlong_cap=stem_overlong_cap,
            stem_overlong_lambda=stem_overlong_lambda,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_run, items_and_rollouts))
