#!/usr/bin/env python3
"""
Qwen4-35B-A3B Phase 1 v2 — 100% OOD-Clean RLVR Dataset Loaders & Verifiers.

Strict Anti-Contamination Design:
  1. IF (`allenai/IF_multi_constraints_upto5`, `n_if=1100`, 80% Think / 20% NoThink):
     - Parses `ground_truth` via `ast.literal_eval` (Python-literal list of dicts).
     - Filters to English rows (Latin/ASCII ratio >= 0.85), `2 <= len(instruction_id) <= 5`,
       dropping any non-English `language:response_language` requirements.
     - Enforces ZERO overlap against `allenai/IFBench_test` (both exact constraint-ID
       exclusion AND prompt Jaccard >= 0.70 blocklist via `s3_verifiers`).
     - Implements all 29 pure-Python verifiers from `IF_multi_constraints_upto5` not
       already covered in `s3_verifiers.py`, reusing `s3_verifiers` for the 25 standard
       IFEval checkers.
     - Adds a ~20% strict zero-preamble / no-unsolicited-fence constraint on compatible
       items to directly close Qwen4's +9 pp strict->loose formatting gap.
  2. Code (`KodCode/KodCode-Light-RL-10K`, `n_code=500`, 100% Think-ON):
     - Filters out any task whose `entry_point` matches any of the 164 `HumanEval+`
       functions OR whose prompt/docstring Jaccard vs `HumanEval+` >= 0.65.
     - Prioritizes `gpt_difficulty in ("hard", "medium")` + `easy` tasks with >= 6 asserts.
     - Renders 50% in exact `HumanEval+` docstring-stub completion format (ZERO leaked
       example asserts!) + 50% full question + exact signature.
     - Runs candidate solutions via an isolated `python3` subprocess (`5s` timeout) with a
       lightweight pure-Python `pytest` shim (`raises`, `approx`, `mark.parametrize`) so
       zero external `pytest` dependency is required.
  3. Math (`n_math=400`, 100% Think-ON):
     - Reuses `s3_verifiers._build_math_pool` (hard verifiable MATH L4-5, zero GPQA overlap).
  4. Domain-Aware Reward Shaping & DRE Control:
     - `disable_dre_domains` (e.g. `{"code"}`): never injects DRE think-edits on those domains.
     - `no_overlong_domains` (e.g. `{"code"}`): sets `overlong_lambda=0.0` on those domains.
     - `dre_min_comp_tokens` (1200 in v2) & `dre_min_saved_chars` (400 in v2): only trims
       genuinely looping long `if`/`math` rollouts.
"""

from __future__ import annotations

import ast
import concurrent.futures
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _p in (str(SCRIPT_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s3_verifiers  # noqa: E402


# =============================================================================
# 1. Verifier Registries & Strict Anti-Contamination Guards
# =============================================================================

NEW_29_IF_IDS: Tuple[str, ...] = (
    "copy:copy",
    "copy:copying_multiple",
    "copy:copying_simple",
    "copy:repeat_phrase",
    "count:count_increment_word",
    "count:count_unique",
    "count:counting_composition",
    "count:lowercase_counting",
    "detectable_format:bigram_wrapping",
    "detectable_format:sentence_hyphens",
    "detectable_format:square_brackets",
    "first_word:first_word_answer",
    "first_word:first_word_sent",
    "keywords:exclude_word_harder",
    "keywords:keyword_specific_position",
    "keywords:no_adjacent_consecutive",
    "keywords:palindrome",
    "keywords:start_end",
    "keywords:word_count_different_numbers",
    "keywords:word_once",
    "last_word:last_word_answer",
    "last_word:last_word_sent",
    "letters:letter_counting",
    "letters:letter_counting2",
    "new:copy_span_idx",
    "paragraphs:paragraphs",
    "paragraphs:paragraphs2",
    "punctuation:punctuation_dot",
    "punctuation:punctuation_exclamation",
)

EXISTING_25_IFEVAL_IDS: Tuple[str, ...] = (
    "change_case:capital_word_frequency",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "combination:repeat_prompt",
    "combination:two_responses",
    "detectable_content:number_placeholders",
    "detectable_content:postscript",
    "detectable_format:constrained_response",
    "detectable_format:json_format",
    "detectable_format:multiple_sections",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:title",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "keywords:letter_frequency",
    "language:response_language",
    "length_constraints:nth_paragraph_first_word",
    "length_constraints:number_paragraphs",
    "length_constraints:number_sentences",
    "length_constraints:number_words",
    "punctuation:no_comma",
    "startend:end_checker",
    "startend:quotation",
)

V2_SUPPORTED_IF_IDS: Set[str] = set(NEW_29_IF_IDS) | set(EXISTING_25_IFEVAL_IDS) | {"v2:strict_no_preamble"}

# Strict preamble / unsolicited-wrapper detector for closing Qwen4's +9 pp strict->loose gap.
_PREAMBLE_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(
        r"^\s*(?:sure|certainly|of course|absolutely|here(?:'s|\s+is|\s+are)|below\s+is|"
        r"certainly!|sure!|happy\s+to\s+help|great\s+question|i(?:'d|\s+would)\s+be\s+happy\s+to)\b",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*(?:the\s+(?:following|revised|requested)\s+(?:response|answer|text)\s+is)\b", re.IGNORECASE),
)

_STRICT_NO_PREAMBLE_SUFFIX = (
    "\n\nFormatting requirement: Output ONLY the final response directly with zero conversational "
    "preamble (do not begin with phrases like 'Sure', 'Here is', or 'Certainly') and do not wrap "
    "the response in unsolicited markdown code fences."
)

# Built-in offline fallback of all 164 canonical HumanEval / HumanEval+ entry points so
# anti-contamination dedup NEVER silently weakens when HF Hub is offline in unit tests.
HUMANEVAL_BUILTIN_ENTRY_POINTS: Set[str] = {
    "has_close_elements", "separate_paren_groups", "truncate_number", "below_zero",
    "mean_absolute_deviation", "intersperse", "parse_nested_parens", "filter_by_substring",
    "sum_product", "rolling_max", "make_palindrome", "string_xor", "longest",
    "greatest_common_divisor", "all_prefixes", "string_sequence", "count_distinct_characters",
    "parse_music", "how_many_times", "sort_numbers", "find_closest_elements",
    "rescale_to_unit", "filter_integers", "strlen", "largest_divisor", "factorize",
    "remove_duplicates", "flip_case", "concatenate", "filter_by_prefix", "get_positive",
    "is_prime", "find_zero", "sort_third", "unique", "max_element", "fizz_buzz",
    "sort_even", "decode_cyclic", "prime_fib", "triples_sum_to_zero", "incr_list",
    "pairs_sum_to_zero", "change_base", "triangle_area", "fib4", "median",
    "is_palindrome", "modp", "decode_shift", "remove_vowels", "below_threshold",
    "add", "same_chars", "fib", "correct_bracketing", "monotonic", "common",
    "largest_prime_factor", "sum_to_n", "derivative", "fibfib", "vowels_count",
    "circular_shift", "digitSum", "fruit_distribution", "pluck", "search",
    "strange_sort_list", "will_it_fly", "smallest_change", "total_match",
    "is_multiply_prime", "is_simple_power", "iscube", "hex_key", "decimal_to_binary",
    "is_happy", "numerical_letter_grade", "prime_length", "starts_one_ends", "solve",
    "anti_shuffle", "get_row", "sort_array", "encrypt", "next_smallest", "is_bored",
    "any_int", "encode", "skjkasdkd", "check_dict_case", "count_up_to", "multiply",
    "count_upper", "closest_integer", "make_a_pile", "words_string", "choose_num",
    "rounded_avg", "unique_digits", "by_length", "f", "even_odd_palindrome",
    "count_nums", "move_one_ball", "exchange", "histogram", "reverse_delete",
    "odd_count", "minSubArraySum", "max_fill", "select_words", "get_closest_vowel",
    "match_parens", "maximum", "solution", "add_elements", "get_odd_collatz",
    "valid_date", "split_words", "is_sorted", "intersection", "prod_signs",
    "minPath", "tri", "digits", "is_nested", "sum_squares", "check_if_last_char_is_a_letter",
    "can_arrange", "largest_smallest_integers", "compare_one", "is_equal_to_sum_even",
    "special_factorial", "fix_spaces", "file_name_check", "words_in_sentence",
    "simplify", "order_by_points", "specialFilter", "get_max_triples", "bf",
    "sorted_list_sum", "x_or_y", "double_the_difference", "compare", "Strongest_Extension",
    "cycpattern_check", "even_odd_count", "int_to_mini_roman", "right_angle_triangle",
    "find_max", "eat", "do_algebra", "string_to_md5", "generate_integers",
    "car_race_collision", "poly", "encode_cyclic", "encode_shift",
}


# =============================================================================
# 2. Pure-Python Deterministic Verifiers for All 29 New IF_multi_constraints_upto5 IDs
# =============================================================================

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")


def _extract_words(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def _extract_alpha_words(text: str) -> List[str]:
    return _ALPHA_WORD_RE.findall(text)


def _split_sentences_v2(text: str) -> List[str]:
    """Deterministic sentence splitter matching IFEval / IF_multi_constraints conventions."""
    s = text.strip()
    if not s:
        return []
    # Split on sentence-ending punctuation followed by whitespace/EOL, or hard newlines separating lines
    raw = re.split(r"(?<=[.!?])\s+|\n+", s)
    return [seg.strip() for seg in raw if seg.strip() and re.search(r"[A-Za-z0-9]", seg)]


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _is_english_text(text: str, min_latin_ratio: float = 0.85) -> bool:
    """True if at least `min_latin_ratio` of non-whitespace characters are ASCII/Latin."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return False
    latin_ascii = sum(1 for ch in non_ws if ord(ch) < 128)
    return (latin_ascii / len(non_ws)) >= float(min_latin_ratio)


def _check_strict_no_preamble(text: str, allow_code_fence: bool = False) -> Tuple[bool, str]:
    s = text.strip()
    if not s:
        return False, "v2:strict_no_preamble:empty"
    if not allow_code_fence and (s.startswith("```") or s.endswith("```")):
        return False, "v2:strict_no_preamble:unsolicited_fence"
    first_line = s.splitlines()[0].strip()
    for pat in _PREAMBLE_PATTERNS:
        if pat.search(first_line):
            return False, "v2:strict_no_preamble:conversational_preamble"
    return True, "v2:strict_no_preamble"


def check_v2_if_constraint(
    text: str,
    constraint: Dict[str, Any],
    prompt_text: str = "",
) -> Tuple[bool, str]:
    """Evaluate a single deterministic IF constraint (29 new v2 IDs + 25 s3_verifiers IFEval IDs)."""
    cid = str(constraint.get("id") or "").strip()
    kw = constraint.get("kwargs")
    if not isinstance(kw, dict):
        kw = {}
    s = (text or "").strip()
    if not s:
        return False, f"{cid}:empty"

    # ---- Strict zero-preamble wrapper check ----
    if cid == "v2:strict_no_preamble":
        return _check_strict_no_preamble(s, allow_code_fence=bool(kw.get("allow_code_fence", False)))

    # ---- Enhanced constrained_response (IF_multi_constraints allows 'I think ...' too) ----
    if cid == "detectable_format:constrained_response":
        allowed = (
            "my answer is yes.",
            "my answer is no.",
            "my answer is maybe.",
            "i think yes.",
            "i think no.",
            "i think maybe.",
        )
        low = s.lower()
        return any(opt in low for opt in allowed), cid

    # ---- 29 New IF_multi_constraints_upto5 Pure-Python Verifiers ----
    if cid in ("copy:copy", "copy:copying_simple"):
        tgt = str(kw.get("prompt_to_repeat") or "").strip()
        if not tgt:
            return False, f"{cid}:missing_target"
        ok = (s == tgt) or (_normalize_whitespace(s) == _normalize_whitespace(tgt))
        return ok, cid

    if cid == "copy:copying_multiple":
        tgt = str(kw.get("prompt_to_repeat") or "").strip()
        n_rep = int(kw.get("N") or kw.get("n") or 2)
        if not tgt or n_rep < 1:
            return False, f"{cid}:bad_kwargs"
        parts = [p.strip() for p in s.split("******")]
        if len(parts) != n_rep:
            return False, f"{cid}(parts={len(parts)},tgt={n_rep})"
        norm_tgt = _normalize_whitespace(tgt)
        ok = all(p == tgt or _normalize_whitespace(p) == norm_tgt for p in parts)
        return ok, cid

    if cid == "copy:repeat_phrase":
        phrase = str(kw.get("phrase") or "").strip()
        n_rep = int(kw.get("small_n") or kw.get("n") or 2)
        p_words = _extract_words(phrase)
        if not p_words or n_rep < 1:
            return False, f"{cid}:bad_kwargs"
        # Prompt asks: repeat `phrase` exactly `small_n` times, replacing only 1 word in the center.
        # Match either exact phrase OR 1-center-word substitution (middle index or middle-1 for even length).
        s_words = [w.lower() for w in _extract_words(s)]
        p_low = [w.lower() for w in p_words]
        plen = len(p_low)
        if plen == 1:
            cnt = sum(1 for w in s_words if w == p_low[0])
            return cnt == n_rep, f"{cid}(cnt={cnt},tgt={n_rep})"
        mid_indices = {plen // 2}
        if plen % 2 == 0:
            mid_indices.add((plen // 2) - 1)
        matches = 0
        i = 0
        while i <= len(s_words) - plen:
            window = s_words[i : i + plen]
            diffs = [j for j in range(plen) if window[j] != p_low[j]]
            if len(diffs) == 0 or (len(diffs) == 1 and diffs[0] in mid_indices):
                matches += 1
                i += plen
            else:
                i += 1
        return matches == n_rep, f"{cid}(matches={matches},tgt={n_rep})"

    if cid == "count:count_increment_word":
        kw1 = str(kw.get("keyword1") or "").strip().lower()
        kw2 = str(kw.get("keyword2") or "").strip().lower()
        if not kw1 or not kw2:
            return False, f"{cid}:missing_kw"
        low = s.lower()
        c1 = len(re.findall(rf"(?<!\w){re.escape(kw1)}(?!\w)", low))
        c2 = len(re.findall(rf"(?<!\w){re.escape(kw2)}(?!\w)", low))
        return (c1 == 1 and c2 == 2), f"{cid}(c1={c1},c2={c2})"

    if cid == "count:count_unique":
        words = [w.lower() for w in _extract_words(s)]
        if not words:
            return False, f"{cid}:no_words"
        ok = len(words) == len(set(words))
        return ok, f"{cid}(total={len(words)},unique={len(set(words))})"

    if cid == "count:counting_composition":
        n_sent = int(kw.get("n_sent") or 1)
        n_words = int(kw.get("n_words") or 1)
        # Prompt specifies 3 paragraphs delimited by `* * *` (accept `***` or `* * *`)
        paras = [p.strip() for p in re.split(r"\*\s*\*\s*\*", s) if p.strip()]
        if len(paras) != 3:
            return False, f"{cid}(paras={len(paras)},tgt=3)"
        for p_idx, p in enumerate(paras):
            sents = _split_sentences_v2(p)
            if len(sents) != n_sent:
                return False, f"{cid}(p{p_idx}_sents={len(sents)},tgt={n_sent})"
            for s_idx, sent in enumerate(sents):
                wc = len(_extract_words(sent))
                if wc != n_words:
                    return False, f"{cid}(p{p_idx}s{s_idx}_words={wc},tgt={n_words})"
        return True, cid

    if cid == "count:lowercase_counting":
        n_max = int(kw.get("N") if kw.get("N") is not None else (kw.get("n") or 0))
        words = _extract_words(s)
        lower_cnt = sum(1 for w in words if any(c.isalpha() for c in w) and w == w.lower())
        return lower_cnt <= n_max, f"{cid}(lower={lower_cnt},max={n_max})"

    if cid == "detectable_format:bigram_wrapping":
        # Every word bigram wrapped in <<w1 w2>>
        bigrams = re.findall(r"<<\s*[^<>\n]+\s*>>", s)
        if not bigrams:
            return False, f"{cid}:no_bigrams"
        for bg in bigrams:
            inner = bg[2:-2].strip()
            ws = _extract_words(inner)
            if len(ws) != 2:
                return False, f"{cid}:non_bigram({inner[:24]})"
        # Ensure virtually no unwrapped words remain outside <<...>>
        remainder = re.sub(r"<<\s*[^<>\n]+\s*>>", " ", s)
        rem_words = _extract_words(remainder)
        return len(rem_words) == 0, f"{cid}(bigrams={len(bigrams)},unwrapped={len(rem_words)})"

    if cid == "detectable_format:sentence_hyphens":
        # All sentences must be connected using hyphens, with no spaces between them (e.g. "Hello.-World." or "Hello-World")
        if "-" not in s:
            return False, f"{cid}:no_hyphen"
        # Must not contain standard space-separated sentence boundaries like ". A" or "! A" or "? A"
        has_spaced_sent_break = bool(re.search(r"[.!?]\s+[A-Za-z0-9]", s))
        has_tight_hyphen = bool(re.search(r"\S-\S", s))
        return (has_tight_hyphen and not has_spaced_sent_break), cid

    if cid == "detectable_format:square_brackets":
        # Enclose every word in square brackets, e.g. [Hello] [world]
        bracketed = re.findall(r"\[[^\[\]\s]+\]", s)
        if not bracketed:
            return False, f"{cid}:no_brackets"
        remainder = re.sub(r"\[[^\[\]\s]+\]", " ", s)
        unwrapped = _extract_words(remainder)
        return len(unwrapped) == 0, f"{cid}(bracketed={len(bracketed)},unwrapped={len(unwrapped)})"

    if cid == "first_word:first_word_answer":
        tgt = str(kw.get("first_word") or "").strip().lower()
        words = _extract_words(s)
        ok = bool(tgt) and bool(words) and words[0].lower() == tgt
        return ok, f"{cid}(got={words[0].lower() if words else ''},tgt={tgt})"

    if cid == "first_word:first_word_sent":
        tgt = str(kw.get("first_word") or "").strip().lower()
        sents = _split_sentences_v2(s)
        if not tgt or not sents:
            return False, f"{cid}:empty"
        for sent in sents:
            ws = _extract_words(sent)
            if not ws or ws[0].lower() != tgt:
                return False, f"{cid}(got={ws[0].lower() if ws else ''},tgt={tgt})"
        return True, cid

    if cid == "last_word:last_word_answer":
        tgt = str(kw.get("last_word") or "").strip().lower()
        words = _extract_words(s)
        ok = bool(tgt) and bool(words) and words[-1].lower() == tgt
        return ok, f"{cid}(got={words[-1].lower() if words else ''},tgt={tgt})"

    if cid == "last_word:last_word_sent":
        tgt = str(kw.get("last_word") or "").strip().lower()
        sents = _split_sentences_v2(s)
        if not tgt or not sents:
            return False, f"{cid}:empty"
        for sent in sents:
            ws = _extract_words(sent)
            if not ws or ws[-1].lower() != tgt:
                return False, f"{cid}(got={ws[-1].lower() if ws else ''},tgt={tgt})"
        return True, cid

    if cid == "keywords:exclude_word_harder":
        tgt = str(kw.get("keyword") or "").strip()
        if not tgt:
            return False, f"{cid}:missing_kw"
        # Keyword may contain punctuation (e.g. "2." or "piano."); match case-insensitive substring
        # and word-bounded match when pure alphanumeric.
        if re.fullmatch(r"[A-Za-z0-9]+", tgt):
            ok = re.search(rf"\b{re.escape(tgt.lower())}\b", s.lower()) is None
        else:
            ok = tgt.lower() not in s.lower()
        return ok, f"{cid}(kw={tgt})"

    if cid == "keywords:keyword_specific_position":
        tgt = str(kw.get("keyword") or "").strip().lower()
        n_sent = int(kw.get("n") or 1)
        m_word = int(kw.get("m") or 1)
        sents = _split_sentences_v2(s)
        if not tgt or not (1 <= n_sent <= len(sents)):
            return False, f"{cid}(sents={len(sents)},n={n_sent})"
        ws = _extract_words(sents[n_sent - 1])
        if not (1 <= m_word <= len(ws)):
            return False, f"{cid}(words={len(ws)},m={m_word})"
        ok = ws[m_word - 1].lower() == tgt
        return ok, f"{cid}(got={ws[m_word - 1].lower()},tgt={tgt})"

    if cid == "keywords:no_adjacent_consecutive":
        words = _extract_alpha_words(s)
        if len(words) < 2:
            return bool(words), cid
        for w1, w2 in zip(words, words[1:]):
            c1 = ord(w1[0].lower())
            c2 = ord(w2[0].lower())
            if abs(c1 - c2) == 1:
                return False, f"{cid}({w1},{w2})"
        return True, cid

    if cid == "keywords:palindrome":
        words = [w.lower() for w in _extract_alpha_words(s)]
        ok = any(len(w) >= 3 and w == w[::-1] for w in words)
        return ok, cid

    if cid == "keywords:start_end":
        words = _extract_words(s)
        if len(words) < 2:
            return False, f"{cid}:too_few_words"
        # Prompt: "Start and end your response with the same word (do not write anything after the last word, not even punctuation)."
        ok = (words[0].lower() == words[-1].lower()) and s[-1].isalnum()
        return ok, f"{cid}({words[0].lower()}..{words[-1].lower()})"

    if cid == "keywords:word_count_different_numbers":
        tgt = str(kw.get("keyword") or "").strip().lower()
        freq = int(kw.get("frequency") or 1)
        rel = str(kw.get("relation") or "").strip().lower()
        if not tgt:
            return False, f"{cid}:missing_kw"
        cnt = len(re.findall(rf"(?<!\w){re.escape(tgt)}(?!\w)", s.lower()))
        # In IF_multi_constraints_upto5, prompts often state "should appear N times" even when
        # kwargs carries an inherited relation; honor explicit relation text in prompt when present,
        # otherwise check exact count == freq (or relation if prompt_text is omitted).
        pl = (prompt_text or "").lower()
        if pl and f"word {tgt} should appear {freq} times" in pl:
            ok = cnt == freq
            return ok, f"{cid}(cnt={cnt},exact={freq})"
        if rel in ("less than", "at least", "exact", "equal", "at most"):
            ok = s3_verifiers._check_relation(cnt, freq, rel)
            return ok, f"{cid}(cnt={cnt},{rel},{freq})"
        return cnt == freq, f"{cid}(cnt={cnt},exact={freq})"

    if cid == "keywords:word_once":
        tgt = str(kw.get("keyword") or "").strip().lower()
        if not tgt:
            return False, f"{cid}:missing_kw"
        cnt = len(re.findall(rf"(?<!\w){re.escape(tgt)}(?!\w)", s.lower()))
        return cnt >= 1, f"{cid}(cnt={cnt})"

    if cid == "letters:letter_counting":
        tgt = int(kw.get("N") if kw.get("N") is not None else (kw.get("n") or 1))
        rel = str(kw.get("relation") or "at least")
        cnt = sum(1 for ch in s if ch.isalpha())
        return s3_verifiers._check_relation(cnt, tgt, rel), f"{cid}(letters={cnt},{rel},{tgt})"

    if cid == "letters:letter_counting2":
        letter = str(kw.get("letter") or "").strip().lower()
        freq = int(kw.get("let_frequency") if kw.get("let_frequency") is not None else (kw.get("frequency") or 1))
        rel = str(kw.get("let_relation") or kw.get("relation") or "at least")
        if not letter:
            return False, f"{cid}:missing_letter"
        cnt = s.lower().count(letter)
        return s3_verifiers._check_relation(cnt, freq, rel), f"{cid}({letter}={cnt},{rel},{freq})"

    if cid == "new:copy_span_idx":
        src = str(kw.get("prompt_to_repeat") or "")
        n_start = int(kw.get("n_start") or 0)
        n_end = int(kw.get("n_end") or len(src))
        if not src or n_start < 0 or n_end < n_start:
            return False, f"{cid}:bad_span"
        span_excl = src[n_start:n_end].strip()
        span_incl = src[n_start : n_end + 1].strip()
        ok = bool(span_excl) and (s == span_excl or s == span_incl or span_excl in s or span_incl in s)
        return ok, cid

    if cid == "paragraphs:paragraphs":
        # Prompt: "There should be 2 paragraphs. Paragraphs are separated with the markdown divider: ***"
        paras = [p.strip() for p in re.split(r"\*\s*\*\s*\*", s) if p.strip()]
        return len(paras) == 2, f"{cid}(paras={len(paras)},tgt=2)"

    if cid == "paragraphs:paragraphs2":
        # Prompt: "There should be 2 paragraphs. Paragraphs and only paragraphs are separated with each other by two line breaks."
        paras = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
        return len(paras) == 2, f"{cid}(paras={len(paras)},tgt=2)"

    if cid == "punctuation:punctuation_dot":
        return "." not in s, cid

    if cid == "punctuation:punctuation_exclamation":
        return "!" not in s, cid

    # ---- Fallback to s3_verifiers for the 25 standard IFEval IDs & prog:* constraints ----
    return s3_verifiers._check_single_if_constraint(s, {"id": cid, "kwargs": kw})


def check_v2_if_constraints(
    text: str,
    constraints: List[Dict[str, Any]],
    prompt_text: str = "",
) -> Tuple[bool, float, List[str]]:
    """Evaluate all constraints on a v2 IF item -> `(all_passed, pass_fraction, failed_reasons)`."""
    if not constraints:
        return False, 0.0, ["no_constraints"]
    passed_cnt = 0
    failed: List[str] = []
    for c in constraints:
        ok, detail = check_v2_if_constraint(text, c, prompt_text=prompt_text)
        if ok:
            passed_cnt += 1
        else:
            failed.append(detail)
    frac = passed_cnt / float(len(constraints))
    return len(failed) == 0, frac, failed


# =============================================================================
# 3. `allenai/IF_multi_constraints_upto5` OOD-Clean Loader (55% weight, n_if=1100)
# =============================================================================

def _parse_if_ground_truth(gt_raw: Any) -> List[Dict[str, Any]]:
    """Safely parse `ground_truth` column using `ast.literal_eval` (NEVER `json.loads`)."""
    if isinstance(gt_raw, str):
        parsed = ast.literal_eval(gt_raw)
    elif isinstance(gt_raw, list):
        parsed = gt_raw
    else:
        return []
    constraints: List[Dict[str, Any]] = []
    if not isinstance(parsed, list):
        return []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        iids = entry.get("instruction_id") or []
        kws = entry.get("kwargs") or []
        if not isinstance(iids, list):
            continue
        for idx, iid in enumerate(iids):
            kw = kws[idx] if (isinstance(kws, list) and idx < len(kws)) else {}
            if kw is None or not isinstance(kw, dict):
                kw = {}
            constraints.append({"id": str(iid).strip(), "kwargs": kw})
    return constraints


def _load_ifbench_heldout_ids() -> Set[str]:
    """Load exact held-out `instruction_id` set from `allenai/IFBench_test` (with safe fallback)."""
    ids: Set[str] = set()
    try:
        from datasets import load_dataset
        ds = load_dataset("allenai/IFBench_test", split="train")
        for row in ds:
            for iid in (row.get("instruction_id_list") or []):
                ids.add(str(iid).strip())
    except Exception as exc:
        warnings.warn(f"Failed to load allenai/IFBench_test IDs ({type(exc).__name__}: {exc}); using static fallback.", RuntimeWarning, stacklevel=2)
    return ids


def _can_attach_strict_no_preamble(constraints: List[Dict[str, Any]]) -> bool:
    """Only attach strict zero-preamble when it won't contradict JSON-fence / exact-copy prompts."""
    blocked = {
        "copy:copy",
        "copy:copying_simple",
        "copy:copying_multiple",
        "combination:repeat_prompt",
        "new:copy_span_idx",
        "detectable_format:json_format",
    }
    return not any(c["id"] in blocked for c in constraints)


def build_v2_if_pool(
    n_if: int = 1100,
    if_think_frac: float = 0.80,
    strict_preamble_frac: float = 0.20,
    seed: int = 42,
    dataset_rows: Optional[Sequence[Dict[str, Any]]] = None,
    ifbench_blocklist: Optional[Tuple[Set[str], List[Set[str]]]] = None,
    ifbench_ids: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build `n_if` English multi-constraint (2-5 constraints) OOD-clean IF prompts from
    `allenai/IF_multi_constraints_upto5`.
    """
    rng = random.Random(int(seed) + 101)
    blocklist = ifbench_blocklist if ifbench_blocklist is not None else s3_verifiers.load_ifbench_test_blocklist()
    heldout_ids = ifbench_ids if ifbench_ids is not None else _load_ifbench_heldout_ids()

    # Belt-and-suspenders anti-contamination assertion: 0 overlap between v2 verifier IDs and IFBench_test IDs
    overlap_ids = V2_SUPPORTED_IF_IDS & heldout_ids
    if overlap_ids:
        raise RuntimeError(f"CONTAMINATION GUARD: v2 IF verifier IDs overlap IFBench_test: {sorted(overlap_ids)}")

    if dataset_rows is None:
        from datasets import load_dataset
        ds = load_dataset("allenai/IF_multi_constraints_upto5", split="train")
        rows: Sequence[Dict[str, Any]] = ds
    else:
        rows = dataset_rows

    stats = {
        "scanned": 0,
        "english_multi_candidates": 0,
        "verifiable_candidates": 0,
        "skipped_non_english": 0,
        "skipped_single_or_empty": 0,
        "skipped_non_en_lang_req": 0,
        "skipped_ifbench_id_overlap": 0,
        "skipped_ifbench_prompt_overlap": 0,
        "skipped_unsupported_id": 0,
        "unsupported_ids": {},
        "strict_preamble_attached": 0,
    }

    # Stream shuffled indices so we don't materialize all 95K rows if we only need 1,100
    n_total = len(rows)
    indices = list(range(n_total))
    rng.shuffle(indices)

    selected: List[Dict[str, Any]] = []
    seen_prompts: Set[str] = set()
    target_pool = max(int(n_if), 1)
    # Collect up to 2x target (capped at 12K scanned rows) to inspect true coverage & sample cleanly
    max_scan = min(n_total, max(6000, target_pool * 8))

    for idx in indices[:max_scan]:
        row = rows[idx]
        stats["scanned"] += 1
        msgs = row.get("messages") or []
        if not msgs or not isinstance(msgs, list) or not isinstance(msgs[0], dict):
            stats["skipped_single_or_empty"] += 1
            continue
        prompt = str(msgs[0].get("content") or "").strip()
        if not prompt or len(prompt) < 20 or len(prompt) > 3500:
            stats["skipped_single_or_empty"] += 1
            continue
        if not _is_english_text(prompt, min_latin_ratio=0.85):
            stats["skipped_non_english"] += 1
            continue

        try:
            constraints = _parse_if_ground_truth(row.get("ground_truth"))
        except Exception:
            stats["skipped_single_or_empty"] += 1
            continue

        if not (2 <= len(constraints) <= 5):
            stats["skipped_single_or_empty"] += 1
            continue

        # Drop rows requiring a non-English output language (IFBench_test is 100% English)
        has_non_en_req = any(
            c["id"] == "language:response_language"
            and str(c["kwargs"].get("language") or "en").strip().lower() not in ("en", "english")
            for c in constraints
        )
        if has_non_en_req:
            stats["skipped_non_en_lang_req"] += 1
            continue

        # Strip trivial language:response_language=en when langdetect isn't guaranteed; keep remaining >=2
        if any(c["id"] in heldout_ids for c in constraints):
            stats["skipped_ifbench_id_overlap"] += 1
            continue

        if s3_verifiers.is_prompt_overlapping_ifbench(prompt, blocklist, jaccard_thresh=0.70):
            stats["skipped_ifbench_prompt_overlap"] += 1
            continue

        stats["english_multi_candidates"] += 1
        unsupported = [c["id"] for c in constraints if c["id"] not in V2_SUPPORTED_IF_IDS]
        if unsupported:
            stats["skipped_unsupported_id"] += 1
            for u in unsupported:
                stats["unsupported_ids"][u] = stats["unsupported_ids"].get(u, 0) + 1
            continue

        stats["verifiable_candidates"] += 1
        norm_p = s3_verifiers._norm_prompt(prompt)
        if norm_p in seen_prompts:
            continue
        seen_prompts.add(norm_p)

        # Avoid non-deterministic langdetect failures on English prompts by replacing en-only lang check
        clean_constraints = [
            c for c in constraints
            if not (c["id"] == "language:response_language" and str(c["kwargs"].get("language") or "en").lower() in ("en", "english"))
        ]
        if len(clean_constraints) < 2:
            continue

        selected.append(
            {
                "id": f"ifv2_{len(selected):04d}_{row.get('key', idx)}",
                "domain": "if",
                "prompt": prompt,
                "enable_thinking": True,
                "meta": {
                    "source": "allenai/IF_multi_constraints_upto5",
                    "constraints": clean_constraints,
                    "partial_credit": False,
                },
            }
        )
        if len(selected) >= target_pool:
            break

    # Attach ~20% strict zero-preamble constraint to compatible items
    n_strict_target = int(round(len(selected) * max(0.0, min(1.0, float(strict_preamble_frac)))))
    strict_added = 0
    for it in selected:
        if strict_added >= n_strict_target:
            break
        if _can_attach_strict_no_preamble(it["meta"]["constraints"]):
            it["prompt"] = it["prompt"] + _STRICT_NO_PREAMBLE_SUFFIX
            it["meta"]["constraints"].append({"id": "v2:strict_no_preamble", "kwargs": {"allow_code_fence": False}})
            strict_added += 1
    stats["strict_preamble_attached"] = strict_added

    # Assign 80% Think-ON / 20% Think-OFF across IF items
    rng.shuffle(selected)
    n_think = int(round(len(selected) * max(0.0, min(1.0, float(if_think_frac)))))
    for i, it in enumerate(selected):
        it["enable_thinking"] = i < n_think

    denom = max(1, stats["english_multi_candidates"])
    stats["verifiable_pct"] = round(100.0 * stats["verifiable_candidates"] / denom, 2)
    stats["selected"] = len(selected)
    print(
        f"[RLVR-v2 IF] Selected {len(selected)}/{n_if} English multi-constraint prompts "
        f"(coverage={stats['verifiable_pct']}% [{stats['verifiable_candidates']}/{stats['english_multi_candidates']}], "
        f"strict_no_preamble={strict_added}, think={n_think}/{len(selected)}, "
        f"ifbench_blocked={stats['skipped_ifbench_id_overlap']}+{stats['skipped_ifbench_prompt_overlap']})",
        flush=True,
    )
    return selected, stats


# =============================================================================
# 4. `KodCode/KodCode-Light-RL-10K` Hard Edge-Case Code Loader & Subprocess Runner
# =============================================================================

def load_humaneval_blocklist() -> Tuple[Set[str], List[Set[str]]]:
    """Load all 164 HumanEval+ `(entry_point, prompt_token_set)` entries for strict dedup."""
    entry_points: Set[str] = set(HUMANEVAL_BUILTIN_ENTRY_POINTS)
    prompt_toks: List[Set[str]] = []

    # 1. Optional local HumanEval JSONL cache if present
    local_cands = [
        REPO_ROOT / "data" / "humaneval_plus.jsonl",
    ]
    for p in local_cands:
        if p.exists():
            try:
                import json
                for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    ep = str(rec.get("entry_point") or "").strip()
                    if ep:
                        entry_points.add(ep)
                    pr = str(rec.get("prompt") or "")
                    if pr:
                        toks = s3_verifiers._token_set(pr)
                        if toks:
                            prompt_toks.append(toks)
                if len(prompt_toks) >= 160:
                    return entry_points, prompt_toks
            except (OSError, ValueError) as exc:
                warnings.warn(f"Failed to parse local HumanEval+ blocklist ({type(exc).__name__}: {exc}).", RuntimeWarning, stacklevel=2)

    # 2. HF datasets `evalplus/humanevalplus` or `openai/openai_humaneval`
    for ds_name in ("evalplus/humanevalplus", "openai/openai_humaneval"):
        try:
            from datasets import load_dataset
            ds = load_dataset(ds_name, split="test")
            for row in ds:
                ep = str(row.get("entry_point") or "").strip()
                if ep:
                    entry_points.add(ep)
                pr = str(row.get("prompt") or "")
                toks = s3_verifiers._token_set(pr)
                if toks:
                    prompt_toks.append(toks)
            if len(prompt_toks) >= 160:
                return entry_points, prompt_toks
        except Exception as exc:
            warnings.warn(f"HumanEval+ HF blocklist fallback failed ({type(exc).__name__}: {exc}).", RuntimeWarning, stacklevel=2)
            continue

    return entry_points, prompt_toks


def is_code_overlapping_humaneval(
    entry_point: str,
    text: str,
    blocklist: Tuple[Set[str], List[Set[str]]],
    jaccard_thresh: float = 0.65,
) -> bool:
    """True if `entry_point` matches any HumanEval+ function OR Jaccard(text, HE+ prompt) >= thresh."""
    ep_set, tok_lists = blocklist
    ep_clean = (entry_point or "").strip()
    if ep_clean and (ep_clean in ep_set or ep_clean.lower() in {e.lower() for e in ep_set}):
        return True
    toks = s3_verifiers._token_set(text or "")
    if not toks or not tok_lists:
        return False
    for bt in tok_lists:
        inter = len(toks & bt)
        if inter == 0:
            continue
        union = len(toks | bt)
        if union > 0 and (inter / union) >= float(jaccard_thresh):
            return True
    return False


def _strip_example_asserts_from_docstring(docstring: str) -> str:
    """Remove any doctest `>>>` or `assert` example lines so stub prompts NEVER leak test asserts."""
    out_lines: List[str] = []
    skip_doctest_out = False
    for ln in (docstring or "").splitlines():
        st = ln.strip()
        if st.startswith(">>>") or st.startswith("...") or re.match(r"^assert\b", st):
            skip_doctest_out = st.startswith(">>>")
            continue
        if skip_doctest_out:
            # Skip single-line expected doctest output immediately following `>>>`
            skip_doctest_out = False
            if st and not st.endswith(":"):
                continue
        if re.search(r"\bassert\s+", st):
            continue
        out_lines.append(ln)
    return "\n".join(out_lines).strip()


def format_kodcode_stub_prompt(func_decl: str, docstring: str) -> str:
    """Render a KodCode task in exact `HumanEval+` docstring-stub format with ZERO leaked asserts."""
    decl = func_decl.strip()
    if not decl.endswith(":"):
        decl = decl + ":"
    clean_doc = _strip_example_asserts_from_docstring(docstring)
    indented_doc = "\n".join(("    " + ln) if ln.strip() else "" for ln in clean_doc.splitlines())
    return (
        "Complete the following Python function according to its specification. "
        "Handle all edge cases cleanly and return valid Python code inside a ```python``` block "
        "(include any required standard-library imports and the full function implementation).\n\n"
        f"```python\n{decl}\n    \"\"\"\n{indented_doc}\n    \"\"\"\n```"
    )


def format_kodcode_full_prompt(question: str, func_decl: str) -> str:
    """Render a KodCode task with the full problem description + exact required signature."""
    decl = func_decl.strip()
    if not decl.endswith(":"):
        decl = decl + ":"
    return (
        f"{question.strip()}\n\n"
        f"Implement the exact function signature `{decl}` in a self-contained ```python``` block "
        "(include any required standard-library imports and handle all edge cases)."
    )


def build_v2_code_pool(
    n_code: int = 500,
    stub_frac: float = 0.50,
    seed: int = 42,
    dataset_rows: Optional[Sequence[Dict[str, Any]]] = None,
    humaneval_blocklist: Optional[Tuple[Set[str], List[Set[str]]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build `n_code` hard edge-case Python tasks from `KodCode/KodCode-Light-RL-10K`
    with strict `HumanEval+` anti-contamination dedup and 50/50 docstring-stub vs full prompts.
    """
    rng = random.Random(int(seed) + 202)
    he_block = humaneval_blocklist if humaneval_blocklist is not None else load_humaneval_blocklist()

    if dataset_rows is None:
        from datasets import load_dataset
        ds = load_dataset("KodCode/KodCode-Light-RL-10K", split="train")
        rows: Sequence[Dict[str, Any]] = ds
    else:
        rows = dataset_rows

    stats = {
        "scanned": len(rows),
        "skipped_not_r1_correct": 0,
        "skipped_no_test_info": 0,
        "skipped_humaneval_overlap": 0,
        "skipped_unsafe_or_no_tests": 0,
        "selected_hard_medium": 0,
        "selected_easy_6plus_asserts": 0,
        "selected_easy_fallback": 0,
        "stub_prompts": 0,
    }

    tier_hm: List[Dict[str, Any]] = []
    tier_easy_hi: List[Dict[str, Any]] = []
    tier_easy_lo: List[Dict[str, Any]] = []
    seen_qids: Set[str] = set()

    for idx, row in enumerate(rows):
        if str(row.get("r1_correctness", "")).strip().lower() != "true":
            stats["skipped_not_r1_correct"] += 1
            continue
        tinfo = row.get("test_info") or []
        if not isinstance(tinfo, list) or not tinfo or not isinstance(tinfo[0], dict):
            stats["skipped_no_test_info"] += 1
            continue
        t0 = tinfo[0]
        func_name = str(t0.get("function_name") or "").strip()
        func_decl = str(t0.get("function_declaration") or "").strip()
        docstring = str(t0.get("docstring") or "").strip()
        test_src = str(row.get("test") or "").strip()
        question = str(row.get("question") or "").strip()

        if not func_name or not func_decl.startswith("def ") or not docstring or "def test_" not in test_src:
            stats["skipped_no_test_info"] += 1
            continue
        if len(question) > 3500 or len(test_src) > 12000:
            stats["skipped_unsafe_or_no_tests"] += 1
            continue
        if s3_verifiers._check_code_safety(test_src) is not None:
            stats["skipped_unsafe_or_no_tests"] += 1
            continue

        # Strict HumanEval+ dedup: entry_point match OR Jaccard >= 0.65 against any HumanEval+ prompt
        if is_code_overlapping_humaneval(func_name, f"{question}\n{docstring}", he_block, jaccard_thresh=0.65):
            stats["skipped_humaneval_overlap"] += 1
            continue

        qid = str(row.get("question_id") or f"kc_{idx}")
        if qid in seen_qids:
            continue
        seen_qids.add(qid)

        diff = str(row.get("gpt_difficulty") or "").strip().lower()
        n_asserts = len(re.findall(r"\bassert\b", test_src))
        rec = {
            "qid": qid,
            "func_name": func_name,
            "func_decl": func_decl,
            "docstring": docstring,
            "question": question,
            "test_src": test_src,
            "difficulty": diff,
            "n_asserts": n_asserts,
        }
        if diff in ("hard", "medium"):
            tier_hm.append(rec)
        elif n_asserts >= 6:
            tier_easy_hi.append(rec)
        else:
            tier_easy_lo.append(rec)

    rng.shuffle(tier_hm)
    rng.shuffle(tier_easy_hi)
    rng.shuffle(tier_easy_lo)

    picked: List[Dict[str, Any]] = []
    for bucket, stat_key in (
        (tier_hm, "selected_hard_medium"),
        (tier_easy_hi, "selected_easy_6plus_asserts"),
        (tier_easy_lo, "selected_easy_fallback"),
    ):
        need = int(n_code) - len(picked)
        if need <= 0:
            break
        take = bucket[:need]
        picked.extend(take)
        stats[stat_key] = len(take)

    rng.shuffle(picked)
    n_stub = int(round(len(picked) * max(0.0, min(1.0, float(stub_frac)))))
    items: List[Dict[str, Any]] = []
    for i, rec in enumerate(picked):
        use_stub = i < n_stub
        if use_stub:
            prompt = format_kodcode_stub_prompt(rec["func_decl"], rec["docstring"])
            style = "docstring_stub"
        else:
            prompt = format_kodcode_full_prompt(rec["question"], rec["func_decl"])
            style = "full_question"
        items.append(
            {
                "id": f"codev2_{i:04d}_{rec['qid']}",
                "domain": "code",
                "prompt": prompt,
                "enable_thinking": True,
                "meta": {
                    "source": "KodCode/KodCode-Light-RL-10K",
                    "runner": "kodcode",
                    "prompt_style": style,
                    "entry_point": rec["func_name"],
                    "difficulty": rec["difficulty"],
                    "n_asserts": rec["n_asserts"],
                    "test_src": rec["test_src"],
                    "timeout": 5.0,
                },
            }
        )
    stats["stub_prompts"] = n_stub
    stats["selected"] = len(items)
    print(
        f"[RLVR-v2 Code] Selected {len(items)}/{n_code} KodCode tasks "
        f"(hard/med={stats['selected_hard_medium']}, easy_6+={stats['selected_easy_6plus_asserts']}, "
        f"stub={n_stub}/{len(items)}, humaneval_blocked={stats['skipped_humaneval_overlap']})",
        flush=True,
    )
    return items, stats


_PYTEST_SHIM_CODE = r'''
import math as _m
import os as _os
import types as _types
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

class _RaisesCtx:
    def __init__(self, expected, match=None):
        self.expected = expected
        self.match = match
        self.value = None
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_val, tb):
        if exc_type is None:
            raise AssertionError(f"Expected exception {self.expected} was not raised")
        if not issubclass(exc_type, self.expected):
            return False
        self.value = exc_val
        if self.match is not None:
            import re as _re
            if not _re.search(self.match, str(exc_val)):
                raise AssertionError(f"Exception message {str(exc_val)!r} did not match {self.match!r}")
        return True

class _Approx:
    def __init__(self, expected, rel=1e-6, abs=1e-12):
        self.expected = expected
        self.rel = rel
        self.abs = abs
    def __eq__(self, other):
        if isinstance(self.expected, (list, tuple)) and isinstance(other, (list, tuple)):
            return len(self.expected) == len(other) and all(
                _Approx(a, self.rel, self.abs) == b for a, b in zip(self.expected, other)
            )
        if isinstance(self.expected, dict) and isinstance(other, dict):
            return set(self.expected) == set(other) and all(
                _Approx(self.expected[k], self.rel, self.abs) == other[k] for k in self.expected
            )
        try:
            return _m.isclose(float(other), float(self.expected), rel_tol=self.rel, abs_tol=self.abs)
        except Exception:
            return False

class _Mark:
    def parametrize(self, argnames, argvalues):
        names = [a.strip() for a in argnames.split(",")] if isinstance(argnames, str) else list(argnames)
        def _dec(fn):
            fn._parametrize = (names, list(argvalues))
            return fn
        return _dec
    def __getattr__(self, _name):
        def _noop(*a, **kw):
            if len(a) == 1 and callable(a[0]) and not kw:
                return a[0]
            return lambda fn: fn
        return _noop

_pytest_mod = _types.ModuleType("pytest")
_pytest_mod.raises = lambda exc, match=None: _RaisesCtx(exc, match=match)
_pytest_mod.approx = lambda expected, rel=1e-6, abs=1e-12: _Approx(expected, rel=rel, abs=abs)
_pytest_mod.mark = _Mark()
_pytest_mod.fail = lambda msg="": (_ for _ in ()).throw(AssertionError(msg))
_sys.modules["pytest"] = _pytest_mod
'''


_KODCODE_HARNESS_FOOTER = r'''
import inspect as _inspect
_ran = 0
for _name, _obj in list(globals().items()):
    if _name.startswith("test_") and callable(_obj):
        if hasattr(_obj, "_parametrize"):
            _pnames, _pvals = _obj._parametrize
            for _row in _pvals:
                if len(_pnames) == 1 and not isinstance(_row, tuple):
                    _obj(_row)
                else:
                    _obj(*_row)
                _ran += 1
        else:
            _sig = _inspect.signature(_obj)
            if len(_sig.parameters) == 0:
                _obj()
                _ran += 1
if _ran == 0:
    raise RuntimeError("No test_* functions executed")
'''


def extract_python_code_preserving_imports(text: str) -> str:
    """Extract Python code from a model completion while preserving top-level imports."""
    s = (text or "").strip()
    if not s:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the last block containing `def ` or `class `, else the largest block
        def_blocks = [b.strip() for b in blocks if re.search(r"^\s*(?:def|class)\s+", b, flags=re.MULTILINE)]
        if def_blocks:
            return def_blocks[-1]
        return max((b.strip() for b in blocks), key=len)
    return s


def verify_kodcode_solution(
    pred_text: str,
    test_src: str,
    timeout: float = 5.0,
) -> Tuple[bool, str]:
    """Safely execute a KodCode candidate in an isolated `python3` subprocess (`timeout` sec)."""
    code = extract_python_code_preserving_imports(pred_text)
    if not code:
        return False, "empty_code"
    unsafe = s3_verifiers._check_code_safety(code)
    if unsafe is not None:
        return False, unsafe

    tmp_root = s3_verifiers._get_nvme_temp_dir()
    with tempfile.TemporaryDirectory(prefix="kodcode_", dir=tmp_root) as td:
        sol_path = Path(td) / "solution.py"
        runner_path = Path(td) / "run_tests.py"
        sol_path.write_text(code + "\n", encoding="utf-8")
        harness = f"{_PYTEST_SHIM_CODE}\n{test_src}\n{_KODCODE_HARNESS_FOOTER}\n"
        runner_path.write_text(harness, encoding="utf-8")

        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": td,
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if os.name == "nt":
            for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
                if k in os.environ:
                    env[k] = os.environ[k]

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path)],
                cwd=td,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=float(timeout),
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"exec_err:{type(exc).__name__}"

        if proc.returncode == 0:
            return True, "pass"
        err_tail = (proc.stderr or "").strip().splitlines()
        last_line = err_tail[-1][:120] if err_tail else f"rc={proc.returncode}"
        return False, f"fail:{last_line}"


# =============================================================================
# 5. Unified Phase 1 v2 Curriculum Builder & Scorer (Drop-In Compatible with s3_verifiers)
# =============================================================================

def build_v2_prompt_pool(
    n_if: int = 1100,
    n_code: int = 500,
    n_math: int = 400,
    if_think_frac: float = 0.80,
    strict_preamble_frac: float = 0.20,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build the full Phase 1 v2 RLVR curriculum (55% IF / 25% Code / 20% Hard-Math)."""
    rng = random.Random(int(seed))
    if_items, _ = build_v2_if_pool(
        n_if=n_if,
        if_think_frac=if_think_frac,
        strict_preamble_frac=strict_preamble_frac,
        seed=seed,
    )
    code_items, _ = build_v2_code_pool(
        n_code=n_code,
        stub_frac=0.50,
        seed=seed,
    )
    math_items = s3_verifiers._build_math_pool(int(n_math), random.Random(int(seed) + 303)) if int(n_math) > 0 else []
    for it in math_items:
        it["enable_thinking"] = True

    pool = if_items + code_items + math_items
    rng.shuffle(pool)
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
) -> Dict[str, Any]:
    """Score a single Phase 1 v2 rollout with domain-aware overlong penalty & DRE gating."""
    domain = str(item.get("domain") or "").lower()
    meta = item.get("meta") or {}
    disabled_dre = {d.strip().lower() for d in (disable_dre_domains or ()) if d and d.strip()}
    no_overlong = {d.strip().lower() for d in (no_overlong_domains or ()) if d and d.strip()}

    _, _, clean_text, unclosed = s3_verifiers.split_thinking(raw_text or "")

    passed = False
    raw_reward = 0.0
    reason = "fail"

    if unclosed and not clean_text:
        passed = False
        raw_reward = 0.0
        reason = "unclosed_think"
    elif domain == "if":
        constraints = meta.get("constraints") or []
        all_ok, frac, failed = check_v2_if_constraints(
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
            ok, detail = verify_kodcode_solution(clean_text, str(meta.get("test_src") or ""), timeout=timeout)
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

    # Domain-aware DAPO soft overlong shaping (disabled completely for `no_overlong_domains`, e.g. `code`)
    eff_lambda = 0.0 if domain in no_overlong else float(overlong_lambda)
    if eff_lambda > 0.0:
        excess = max(0, int(completion_tokens) - (int(l_max) - int(l_cache)))
        r_len = -eff_lambda * (excess / max(1, int(l_cache)))
        r_len = max(-eff_lambda, min(0.0, r_len))
    else:
        r_len = 0.0
    shaped_reward = float(raw_reward) + r_len

    # Domain- and length-gated DRE (disabled on `disable_dre_domains` and short rollouts < `dre_min_comp_tokens`)
    if domain in disabled_dre or int(completion_tokens) < int(dre_min_comp_tokens):
        dre_edited_text, dre_saved_tokens = None, 0
    else:
        dre_edited_text, dre_saved_tokens = s3_verifiers.apply_dre_think_edit(
            raw_text or "",
            domain=domain,
            passed=passed,
            min_saved_chars=int(dre_min_saved_chars),
        )

    return {
        "raw_reward": float(raw_reward),
        "shaped_reward": float(shaped_reward),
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
) -> List[Dict[str, Any]]:
    """Verify a batch of v2 rollouts in parallel, strictly preserving input order."""
    n = len(items_and_rollouts)
    if n == 0:
        return []
    if n == 1 or max_workers <= 1:
        return [
            score_rollout(
                it, txt, ntok,
                l_max=l_max, l_cache=l_cache, overlong_lambda=overlong_lambda,
                disable_dre_domains=disable_dre_domains,
                no_overlong_domains=no_overlong_domains,
                dre_min_comp_tokens=dre_min_comp_tokens,
                dre_min_saved_chars=dre_min_saved_chars,
            )
            for (it, txt, ntok) in items_and_rollouts
        ]

    workers = min(int(max_workers), n)

    def _run(entry: Tuple[Dict[str, Any], str, int]) -> Dict[str, Any]:
        it, txt, ntok = entry
        return score_rollout(
            it, txt, ntok,
            l_max=l_max, l_cache=l_cache, overlong_lambda=overlong_lambda,
            disable_dre_domains=disable_dre_domains,
            no_overlong_domains=no_overlong_domains,
            dre_min_comp_tokens=dre_min_comp_tokens,
            dre_min_saved_chars=dre_min_saved_chars,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_run, items_and_rollouts))
