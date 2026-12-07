r"""
Surgical Tensor & 3D Expert-Slab GGUF Graft onto Unsloth Dynamic v3.1 (`UD-IQ2_M`).

Streaming (`<2 GB` peak RAM), zero-leakage GGUF v3 writer + cryptographic self-verifier.

Why this works (established by forensic sub-block audit):
  - Neither Phase-1 GDN-SAPO RL (modifies ONLY 90 GDN tensors = 2.89% of 35B core weights) NOR
    Phase-2 Variant C Abliteration (modifies ONLY active-layer `ssm_out` / `attn_output` /
    `ffn_down_shexp` + `K_e / 256` [e.g. 64/256] selected expert slabs in `ffn_down_exps`)
    touches the remaining ~87.0–95.8% of active Qwen4-35B-A3B weights (`ffn_gate_exps`, `ffn_up_exps`,
    `attn_{q,k,v}`, `hc_*`, `ffn_{gate,up}_shexp`, `output`, `token_embd`, `ple_*`, `indexer.*`,
    and the `192/256` untouched expert slabs of `ffn_down_exps`).
  - Starting from Apache-2.0 `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ2_M` (`14.056 GiB`), this tool:
      1. Keeps every untouched tensor AND every untouched 3D expert slab 100.00% bit-identical
         to Unsloth Dynamic v3.1 (`d`/`dmin` + `IQ2_S` scale optimization preserved verbatim!).
      2. Replaces ONLY the modified tensors/expert-slabs from `--source-gguf` (our freshly
         quantized modified BF16 core quantized with donor-matched tensor types via full
         `imatrix_unsloth.gguf`).
      3. Shrinks unused NextN/MTP `blk.40` (`ffn_{gate,up,down}_exps -> Q2_K`, 2D non-exps -> `Q4_K`,
         saving `~180 MiB` -> final `~13.88 GiB` fitting 16 GB RTX 5080 with generous VRAM margin!).
      4. Runs a cryptographic SHA-256 self-verifier (`verify_graft()`) over EVERY tensor and EVERY
         individual 3D expert slab, plus exact donor KV metadata & alignment checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_DEFAULT_LLAMA_DIR = Path(
    os.environ.get(
        "LLAMA_CPP_DIR",
        "./llama.cpp",
    )
)
_GGUF_PY_DIR = _DEFAULT_LLAMA_DIR / "gguf-py"
if _GGUF_PY_DIR.is_dir() and str(_GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY_DIR))

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gguf  # type: ignore  # noqa: E402
import numpy as np  # noqa: E402

from qwen4_abliteration_math import (  # noqa: E402
    classify_qwen4_target_tensor,
    get_qwen4_tensor_abliteration_spec,
    load_qwen4_abliteration_recipe,
)

FORBIDDEN_QUANT_TYPES = frozenset({"IQ1_S", "IQ1_M", "Q1_0", "IQ2_XXS", "IQ2_XS"})
GSQ_DONOR_ALLOWED_LOWBIT = frozenset({"IQ1_M", "IQ2_XXS", "IQ2_XS"})
VALID_DONOR_POLICIES = ("unsloth", "gsq")
_SYNTHETIC_READER_KEYS = frozenset({"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"})
_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_GDN_LORA_TAILS = frozenset({"attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight"})
_BLK40_EXPS_RE = re.compile(r"^blk\.40\.ffn_(?:gate|up|down)_exps\.weight$")


@dataclass(frozen=True)
class TensorGraftOp:
    name: str
    mode: str  # "donor" | "full_source" | "splice_3d"
    reasons: Tuple[str, ...] = ()
    expert_ids: Tuple[int, ...] = ()
    num_experts: int = 0
    expert_nbytes: int = 0


@dataclass
class GraftPlan:
    preset: str
    shrink_blk40: bool
    donor_policy: str = "unsloth"
    ops: List[TensorGraftOp] = field(default_factory=list)
    by_name: Dict[str, TensorGraftOp] = field(default_factory=dict)

    def add(self, op: TensorGraftOp) -> None:
        self.ops.append(op)
        self.by_name[op.name] = op

    def summary_counts(self) -> Dict[str, int]:
        c = Counter(op.mode for op in self.ops)
        reason_c: Counter[str] = Counter()
        total_sel_slabs = 0
        total_untouched_slabs = 0
        for op in self.ops:
            for r in op.reasons:
                reason_c[r] += 1
            if op.mode == "splice_3d":
                total_sel_slabs += len(op.expert_ids)
                total_untouched_slabs += op.num_experts - len(op.expert_ids)
        return {
            "total_tensors": len(self.ops),
            "donor_untouched_tensors": c.get("donor", 0),
            "full_source_tensors": c.get("full_source", 0),
            "splice_3d_tensors": c.get("splice_3d", 0),
            "spliced_selected_experts": total_sel_slabs,
            "spliced_untouched_experts": total_untouched_slabs,
            **{f"reason_{k}": v for k, v in sorted(reason_c.items())},
        }


def _close_gguf_reader(reader: gguf.GGUFReader) -> None:
    try:
        mm = getattr(reader, "data", None)
        base = getattr(mm, "base", None)
        if hasattr(base, "close"):
            base.close()
    except Exception:
        pass


def _read_gguf_string(reader: gguf.GGUFReader, key: str, default: str = "") -> str:
    field_obj = reader.fields.get(key)
    if field_obj is None:
        return default
    try:
        return bytes(field_obj.parts[field_obj.data[0]]).decode("utf-8")
    except Exception:
        return default


def _read_gguf_alignment(reader: gguf.GGUFReader) -> int:
    align = getattr(reader, "alignment", None)
    if align is not None and int(align) > 0:
        return int(align)
    f = reader.fields.get("general.alignment")
    if f is not None:
        return int(f.contents())
    return int(gguf.GGUF_DEFAULT_ALIGNMENT)


def _sha256_bytes(buf: Any) -> str:
    return hashlib.sha256(memoryview(buf)).hexdigest()


def _tensor_flat_u8(t: Any) -> np.ndarray:
    arr = t.data
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr.view(np.uint8).reshape(-1)


DEFAULT_QUANTIZED_BY = "Unsloth (UD-IQ2_M donor) + AntonDziuin (surgical graft)"
DEFAULT_DONOR_URL = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_BASE_MODEL_NAME = "Qwen4-35B-A3B"
DEFAULT_BASE_MODEL_ORG = "Qwen"


def build_kv_overrides(
    *,
    model_name: Optional[str] = None,
    basename: Optional[str] = None,
    version: Optional[str] = None,
    organization: Optional[str] = None,
    license_str: Optional[str] = None,
    quantized_by: Optional[str] = None,
    repo_url: Optional[str] = None,
    donor_url: Optional[str] = None,
    base_model_name: Optional[str] = None,
    base_model_org: Optional[str] = None,
    description: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    extra_kv: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build validated GGUF KV metadata overrides preserving honest upstream donor provenance."""
    ov: Dict[str, Any] = {}
    if model_name is not None and str(model_name).strip():
        ov["general.name"] = str(model_name).strip()
    if basename is not None and str(basename).strip():
        ov["general.basename"] = str(basename).strip()
    if version is not None and str(version).strip():
        ov["general.version"] = str(version).strip()
    if organization is not None and str(organization).strip():
        ov["general.organization"] = str(organization).strip()
    if license_str is not None and str(license_str).strip():
        ov["general.license"] = str(license_str).strip()
    if quantized_by is not None and str(quantized_by).strip():
        ov["general.quantized_by"] = str(quantized_by).strip()
    if repo_url is not None and str(repo_url).strip():
        ov["general.repo_url"] = str(repo_url).strip()
    if donor_url is not None and str(donor_url).strip():
        ov["general.source.donor"] = str(donor_url).strip()
    has_base_model = False
    if base_model_name is not None and str(base_model_name).strip():
        ov["general.base_model.0.name"] = str(base_model_name).strip()
        has_base_model = True
    if base_model_org is not None and str(base_model_org).strip():
        ov["general.base_model.0.organization"] = str(base_model_org).strip()
        has_base_model = True
    if has_base_model:
        ov["general.base_model.count"] = 1
    if description is not None and str(description).strip():
        ov["general.description"] = str(description).strip()
    if tags is not None:
        clean_tags = [str(t).strip() for t in tags if str(t).strip()]
        if clean_tags:
            ov["general.tags"] = clean_tags
    if extra_kv:
        for k, v in extra_kv.items():
            ks = str(k).strip()
            if ks:
                ov[ks] = v
    return ov


def _write_kv_override(writer: gguf.GGUFWriter, key: str, val: Any) -> None:
    if isinstance(val, (list, tuple)):
        writer.add_key_value(
            key,
            [str(x) for x in val],
            gguf.GGUFValueType.ARRAY,
            sub_type=gguf.GGUFValueType.STRING,
        )
    elif isinstance(val, bool):
        writer.add_key_value(key, val, gguf.GGUFValueType.BOOL)
    elif isinstance(val, int):
        writer.add_key_value(key, int(val), gguf.GGUFValueType.UINT32)
    elif isinstance(val, str):
        writer.add_key_value(key, val, gguf.GGUFValueType.STRING)
    else:
        raise TypeError(f"Unsupported KV override type for {key!r}: {type(val).__name__}")


def _read_gguf_kv_value(reader: gguf.GGUFReader, key: str) -> Any:
    f = reader.fields.get(key)
    if f is None:
        return None
    vtype = f.types[0]
    if vtype == gguf.GGUFValueType.ARRAY:
        elem_type = f.types[-1]
        if elem_type == gguf.GGUFValueType.STRING:
            return [bytes(f.parts[idx]).decode("utf-8") for idx in f.data]
        return [pv for idx in f.data for pv in f.parts[idx].tolist()]
    if vtype == gguf.GGUFValueType.STRING:
        return bytes(f.parts[f.data[0]]).decode("utf-8")
    if vtype == gguf.GGUFValueType.BOOL:
        return bool(f.parts[f.data[0]][0])
    return f.parts[f.data[0]][0].item()


def _copy_all_kv_exact(
    reader: gguf.GGUFReader,
    writer: gguf.GGUFWriter,
    kv_overrides: Optional[Dict[str, Any]] = None,
) -> None:
    """Copy EVERY donor KV field verbatim in exact donor key order, applying optional `kv_overrides`."""
    overrides = dict(kv_overrides or {})
    written_overrides: Set[str] = set()
    writer.kv_data[0].clear()
    for key, f in reader.fields.items():
        if key in _SYNTHETIC_READER_KEYS:
            continue
        if key == "general.alignment":
            align_val = int(f.contents())
            writer.add_custom_alignment(align_val)
            continue
        if key in overrides:
            _write_kv_override(writer, key, overrides[key])
            written_overrides.add(key)
            continue
        vtype = f.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            elem_type = f.types[-1]
            if elem_type == gguf.GGUFValueType.STRING:
                vals = [bytes(f.parts[idx]).decode("utf-8") for idx in f.data]
            else:
                vals = [pv for idx in f.data for pv in f.parts[idx].tolist()]
            writer.add_key_value(key, vals, gguf.GGUFValueType.ARRAY, sub_type=elem_type)
        elif vtype == gguf.GGUFValueType.STRING:
            val = bytes(f.parts[f.data[0]]).decode("utf-8")
            writer.add_key_value(key, val, gguf.GGUFValueType.STRING)
        elif vtype == gguf.GGUFValueType.BOOL:
            writer.add_key_value(key, bool(f.parts[f.data[0]][0]), gguf.GGUFValueType.BOOL)
        else:
            writer.add_key_value(key, f.parts[f.data[0]][0].item(), vtype)

    # Append any new KV override keys not originally present in donor
    for key, val in overrides.items():
        if key not in written_overrides:
            _write_kv_override(writer, key, val)


def _kv_field_signature(f: Any) -> Tuple[Tuple[int, ...], bytes]:
    """Deterministic byte-level signature of a GGUF ReaderField (type chain + raw payload)."""
    types_sig = tuple(int(t) for t in f.types)
    h = hashlib.sha256()
    vtype = f.types[0]
    if vtype == gguf.GGUFValueType.ARRAY:
        elem_type = f.types[-1]
        if elem_type == gguf.GGUFValueType.STRING:
            h.update(len(f.data).to_bytes(8, "little"))
            for idx in f.data:
                b = bytes(f.parts[idx])
                h.update(len(b).to_bytes(8, "little"))
                h.update(b)
        else:
            vals = [pv for idx in f.data for pv in f.parts[idx].tolist()]
            h.update(len(vals).to_bytes(8, "little"))
            for idx in f.data:
                h.update(f.parts[idx].tobytes())
    elif vtype == gguf.GGUFValueType.STRING:
        h.update(bytes(f.parts[f.data[0]]))
    else:
        h.update(f.parts[f.data[0]].tobytes())
    return types_sig, h.digest()


def is_active_gdn_lora_tensor(name: str, num_active_layers: int = 40) -> bool:
    """True iff `name` is one of the active GDN LoRA tensors (`blk.<0..39>.{attn_qkv_gate,ssm_beta_alpha,ssm_out}.weight`)."""
    m = _BLK_RE.match(name)
    if m is None:
        return False
    layer_idx = int(m.group(1))
    tail = m.group(2)
    return 0 <= layer_idx < int(num_active_layers) and tail in _GDN_LORA_TAILS


def is_blk40_shrink_target(name: str, donor_t: Any, source_t: Any) -> bool:
    """True iff `name` is an unused NextN/MTP `blk.40` tensor shrunk in `--source-gguf`.

    Matches:
      - `blk.40.ffn_{gate,up,down}_exps.weight` (shrunk to `Q2_K`), and
      - any other `blk.40.*.weight` whose `source_t.tensor_type != donor_t.tensor_type`
        (e.g. `Q6_K`/`Q8_0`/`Q5_K` -> `Q4_K`), while automatically keeping 1D `F32`/`BF16`
        norms bit-identical to donor!
    """
    if not name.startswith("blk.40."):
        return False
    if _BLK40_EXPS_RE.match(name) is not None:
        return True
    if name.endswith(".weight") and source_t.tensor_type != donor_t.tensor_type:
        return True
    return False


def _match_extra_patterns(name: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        if name == pat or re.search(pat, name) is not None:
            return True
    return False


def plan_graft(
    donor_reader: gguf.GGUFReader,
    source_reader: gguf.GGUFReader,
    preset: str = "gdn_only",
    recipe_path: Optional[Path] = None,
    shrink_blk40: bool = True,
    extra_graft_patterns: Sequence[str] = (),
    num_active_layers: int = 40,
    allow_dtype_change: bool = False,
    donor_policy: str = "unsloth",
) -> GraftPlan:
    """Build and strictly validate the per-tensor graft plan."""
    preset_norm = str(preset).strip().lower()
    valid_presets = ("gdn_only", "gdn_and_abliterated", "abliterated_only", "custom")
    if preset_norm not in valid_presets:
        raise ValueError(f"Unsupported graft preset {preset!r}; expected one of {valid_presets}")
    policy_norm = str(donor_policy).strip().lower()
    if policy_norm not in VALID_DONOR_POLICIES:
        raise ValueError(f"Unsupported donor_policy {donor_policy!r}; expected one of {VALID_DONOR_POLICIES}")

    recipe: Optional[Dict[str, Any]] = None
    if preset_norm in ("gdn_and_abliterated", "abliterated_only"):
        if recipe_path is None:
            raise ValueError(f"--recipe-pt is required for --graft-preset {preset_norm!r}")
        recipe = load_qwen4_abliteration_recipe(recipe_path)
    elif recipe_path is not None:
        raise ValueError(
            f"--recipe-pt was passed with --graft-preset {preset_norm!r}; "
            "use --graft-preset gdn_and_abliterated or abliterated_only"
        )

    source_by_name = {t.name: t for t in source_reader.tensors}
    plan = GraftPlan(preset=preset_norm, shrink_blk40=bool(shrink_blk40), donor_policy=policy_norm)

    n_gdn_matched = 0
    n_ablit_matched = 0

    for d_t in donor_reader.tensors:
        name = d_t.name
        reasons: List[str] = []
        splice_experts: Optional[Tuple[int, ...]] = None

        if preset_norm in ("gdn_only", "gdn_and_abliterated") and is_active_gdn_lora_tensor(
            name, num_active_layers=num_active_layers
        ):
            reasons.append("gdn_lora")
            n_gdn_matched += 1

        if recipe is not None:
            ablit_spec = get_qwen4_tensor_abliteration_spec(name, recipe)
            if ablit_spec is not None:
                _u_l, _lam, _norm_mode, expert_ids = ablit_spec
                if expert_ids is not None:
                    # 3D fused MoE down_proj -> exact expert-slab byte-splice!
                    splice_experts = tuple(sorted({int(e) for e in expert_ids}))
                    reasons.append("abliterate_3d_splice")
                else:
                    reasons.append("abliterate_2d")
                n_ablit_matched += 1

        if extra_graft_patterns and _match_extra_patterns(name, extra_graft_patterns):
            reasons.append("custom")

        if shrink_blk40 and name.startswith("blk.40."):
            s_cand = source_by_name.get(name)
            if s_cand is not None and is_blk40_shrink_target(name, d_t, s_cand):
                reasons.append("blk40_shrink")

        if not reasons:
            plan.add(TensorGraftOp(name=name, mode="donor"))
            continue

        if name not in source_by_name:
            raise KeyError(f"Graft target tensor {name!r} (reasons={reasons}) is missing from --source-gguf")
        s_t = source_by_name[name]

        d_shape = tuple(int(x) for x in d_t.shape)
        s_shape = tuple(int(x) for x in s_t.shape)
        if d_shape != s_shape:
            raise ValueError(
                f"Shape mismatch on grafted tensor {name!r}: donor={d_shape} vs source={s_shape}"
            )

        # Full-source overrides splice if explicitly requested (e.g. custom or blk40_shrink)
        is_pure_splice = (
            splice_experts is not None
            and "custom" not in reasons
            and "blk40_shrink" not in reasons
            and "gdn_lora" not in reasons
            and "abliterate_2d" not in reasons
        )

        if s_t.tensor_type.name in FORBIDDEN_QUANT_TYPES:
            allow_gsq_splice = (
                policy_norm == "gsq"
                and is_pure_splice
                and s_t.tensor_type == d_t.tensor_type
                and s_t.tensor_type.name in GSQ_DONOR_ALLOWED_LOWBIT
            )
            if not allow_gsq_splice:
                raise ValueError(
                    f"Source tensor {name!r} uses forbidden quant type {s_t.tensor_type.name} "
                    f"(donor_policy={policy_norm!r})"
                )

        if is_pure_splice:
            assert splice_experts is not None
            if len(d_shape) != 3:
                raise ValueError(
                    f"3D expert-slab splice requires 3D tensor for {name!r}, got shape {d_shape}"
                )
            if d_t.tensor_type != s_t.tensor_type:
                raise ValueError(
                    f"3D expert-slab splice requires identical GGML dtype on {name!r}: "
                    f"donor={d_t.tensor_type.name} vs source={s_t.tensor_type.name}"
                )
            if int(d_t.data.nbytes) != int(s_t.data.nbytes):
                raise ValueError(
                    f"3D expert-slab splice nbytes mismatch on {name!r}: "
                    f"donor={d_t.data.nbytes} vs source={s_t.data.nbytes}"
                )
            ne2 = int(d_shape[2])  # GGML [ne0, ne1, ne2] -> ne2 is outermost expert axis!
            if int(d_t.data.shape[0]) != ne2 or int(s_t.data.shape[0]) != ne2:
                raise ValueError(
                    f"Unexpected C-order outer axis on 3D tensor {name!r}: "
                    f"ne2={ne2}, donor.data.shape={d_t.data.shape}, source.data.shape={s_t.data.shape}"
                )
            if int(d_t.data.nbytes) % ne2 != 0:
                raise ValueError(
                    f"Total nbytes ({d_t.data.nbytes}) on {name!r} is not divisible by ne2={ne2}"
                )
            expert_nbytes = int(d_t.data.nbytes) // ne2
            if any(e < 0 or e >= ne2 for e in splice_experts):
                raise IndexError(
                    f"Expert ID out of range [0, {ne2}) on {name!r}: {splice_experts[:10]}"
                )
            plan.add(
                TensorGraftOp(
                    name=name,
                    mode="splice_3d",
                    reasons=tuple(reasons),
                    expert_ids=splice_experts,
                    num_experts=ne2,
                    expert_nbytes=expert_nbytes,
                )
            )
        else:
            is_blk40_only = "blk40_shrink" in reasons
            if (not is_blk40_only) and (not allow_dtype_change) and (d_t.tensor_type != s_t.tensor_type):
                raise ValueError(
                    f"Dtype mismatch on grafted tensor {name!r} (reasons={reasons}): "
                    f"donor={d_t.tensor_type.name} vs source={s_t.tensor_type.name}. "
                    "Quantize --source-gguf with donor-matched tensor types (or pass --allow-dtype-change)."
                )
            plan.add(TensorGraftOp(name=name, mode="full_source", reasons=tuple(reasons)))

    if preset_norm in ("gdn_only", "gdn_and_abliterated") and n_gdn_matched == 0:
        raise RuntimeError(f"Preset {preset_norm!r} matched 0 active GDN tensors in donor GGUF!")
    if preset_norm in ("gdn_and_abliterated", "abliterated_only") and n_ablit_matched == 0:
        raise RuntimeError(f"Abliteration recipe {recipe_path} matched 0 tensors in donor GGUF!")
    if preset_norm == "custom" and all(op.mode == "donor" for op in plan.ops):
        raise RuntimeError("Preset 'custom' matched 0 tensors (pass --graft-tensors or --shrink-blk40)!")

    return plan


def verify_graft(
    donor_gguf: Path,
    source_gguf: Path,
    out_gguf: Path,
    plan: GraftPlan,
    *,
    expected_tensor_count: Optional[int] = None,
    require_graft_diff: bool = True,
    kv_overrides: Optional[Dict[str, Any]] = None,
    donor_policy: Optional[str] = None,
) -> Dict[str, Any]:
    """Cryptographic SHA-256 self-verifier over EVERY tensor, EVERY 3D expert slab, KV metadata, & alignment."""
    t0 = time.perf_counter()
    overrides = dict(kv_overrides or {})
    policy_norm = str(donor_policy or plan.donor_policy or "unsloth").strip().lower()
    if policy_norm not in VALID_DONOR_POLICIES:
        raise ValueError(f"Unsupported donor_policy {policy_norm!r}; expected one of {VALID_DONOR_POLICIES}")
    rd_d = gguf.GGUFReader(str(donor_gguf), mode="r")
    rd_s = gguf.GGUFReader(str(source_gguf), mode="r")
    rd_o = gguf.GGUFReader(str(out_gguf), mode="r")

    try:
        # 1. Tensor count & exact order
        if expected_tensor_count is not None and len(rd_o.tensors) != int(expected_tensor_count):
            raise AssertionError(
                f"Expected {expected_tensor_count} tensors in output, got {len(rd_o.tensors)}"
            )
        if len(rd_o.tensors) != len(rd_d.tensors):
            raise AssertionError(
                f"Tensor count mismatch: out={len(rd_o.tensors)} vs donor={len(rd_d.tensors)}"
            )
        out_names = [t.name for t in rd_o.tensors]
        donor_names = [t.name for t in rd_d.tensors]
        if out_names != donor_names:
            raise AssertionError("Output tensor name sequence does not match donor GGUF!")

        # 2. Exact donor KV metadata preservation (plus exact validation of explicit kv_overrides)
        d_keys = [k for k in rd_d.fields.keys() if k not in _SYNTHETIC_READER_KEYS]
        expected_keys = list(d_keys) + [k for k in overrides.keys() if k not in d_keys]
        o_keys = [k for k in rd_o.fields.keys() if k not in _SYNTHETIC_READER_KEYS]
        if o_keys != expected_keys:
            missing = set(expected_keys) - set(o_keys)
            extra = set(o_keys) - set(expected_keys)
            raise AssertionError(
                f"KV metadata keys/order mismatch! missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}"
            )
        for k in expected_keys:
            if k in overrides:
                got = _read_gguf_kv_value(rd_o, k)
                exp = list(overrides[k]) if isinstance(overrides[k], tuple) else overrides[k]
                if got != exp:
                    raise AssertionError(f"KV override mismatch on {k!r}: got={got!r} expected={exp!r}")
            else:
                sig_d = _kv_field_signature(rd_d.fields[k])
                sig_o = _kv_field_signature(rd_o.fields[k])
                if sig_o != sig_d:
                    raise AssertionError(f"KV metadata value/type mismatch on key {k!r}: out={sig_o} vs donor={sig_d}")

        alignment = _read_gguf_alignment(rd_d)
        out_alignment = _read_gguf_alignment(rd_o)
        if out_alignment != alignment:
            raise AssertionError(f"Alignment mismatch: out={out_alignment} vs donor={alignment}")
        if int(rd_o.data_offset) % alignment != 0:
            raise AssertionError(
                f"Output GGUF data_offset ({rd_o.data_offset}) not aligned to {alignment} bytes"
            )

        # 3. Zero forbidden quant types & per-tensor offset alignment + SHA-256 checks
        src_by_name = {t.name: t for t in rd_s.tensors}
        out_by_name = {t.name: t for t in rd_o.tensors}
        donor_by_name = {t.name: t for t in rd_d.tensors}

        forbidden_found: List[str] = []
        donor_lowbit_preserved: Counter[str] = Counter()
        type_counts: Counter[str] = Counter()
        token_embd_type: Optional[str] = None
        donor_bytes_kept = 0
        source_bytes_grafted = 0
        blk40_donor_bytes = 0
        blk40_out_bytes = 0

        untouched_verified = 0
        full_source_verified = 0
        full_source_diff_count = 0
        splice_3d_verified = 0
        untouched_slabs_verified = 0
        selected_slabs_verified = 0
        selected_slabs_changed = 0

        for op in plan.ops:
            name = op.name
            d_t = donor_by_name[name]
            o_t = out_by_name[name]
            dt_name = o_t.tensor_type.name
            type_counts[dt_name] += 1
            if name == "token_embd.weight":
                token_embd_type = dt_name

            if dt_name in FORBIDDEN_QUANT_TYPES:
                allowed_gsq_lowbit = (
                    policy_norm == "gsq"
                    and dt_name in GSQ_DONOR_ALLOWED_LOWBIT
                    and op.mode in ("donor", "splice_3d")
                    and o_t.tensor_type == d_t.tensor_type
                )
                if allowed_gsq_lowbit:
                    donor_lowbit_preserved[dt_name] += 1
                else:
                    forbidden_found.append(f"{name}={dt_name}({op.mode})")
            if int(o_t.data_offset) % alignment != 0:
                raise AssertionError(
                    f"Tensor {name!r} data_offset ({o_t.data_offset}) not aligned to {alignment} bytes"
                )
            if name.startswith("blk.40."):
                blk40_donor_bytes += int(d_t.data.nbytes)
                blk40_out_bytes += int(o_t.data.nbytes)

            if op.mode == "donor":
                if tuple(int(x) for x in o_t.shape) != tuple(int(x) for x in d_t.shape):
                    raise AssertionError(f"Untouched tensor {name!r} shape mismatch!")
                if o_t.tensor_type != d_t.tensor_type:
                    raise AssertionError(f"Untouched tensor {name!r} dtype mismatch!")
                if int(o_t.data.nbytes) != int(d_t.data.nbytes):
                    raise AssertionError(f"Untouched tensor {name!r} nbytes mismatch!")
                h_d = _sha256_bytes(_tensor_flat_u8(d_t))
                h_o = _sha256_bytes(_tensor_flat_u8(o_t))
                if h_o != h_d:
                    raise AssertionError(f"SHA-256 MISMATCH on untouched donor tensor {name!r}!")
                untouched_verified += 1
                donor_bytes_kept += int(o_t.data.nbytes)

            elif op.mode == "full_source":
                s_t = src_by_name[name]
                if tuple(int(x) for x in o_t.shape) != tuple(int(x) for x in s_t.shape):
                    raise AssertionError(f"Grafted tensor {name!r} shape mismatch vs source!")
                if o_t.tensor_type != s_t.tensor_type:
                    raise AssertionError(f"Grafted tensor {name!r} dtype mismatch vs source!")
                if int(o_t.data.nbytes) != int(s_t.data.nbytes):
                    raise AssertionError(f"Grafted tensor {name!r} nbytes mismatch vs source!")
                h_s = _sha256_bytes(_tensor_flat_u8(s_t))
                h_o = _sha256_bytes(_tensor_flat_u8(o_t))
                if h_o != h_s:
                    raise AssertionError(f"SHA-256 MISMATCH on full-grafted tensor {name!r} vs source!")
                h_d = _sha256_bytes(_tensor_flat_u8(d_t))
                differs = (o_t.tensor_type != d_t.tensor_type) or (h_o != h_d)
                if differs:
                    full_source_diff_count += 1
                elif require_graft_diff:
                    raise AssertionError(
                        f"Grafted tensor {name!r} (reasons={op.reasons}) is byte-identical to donor (zero diff)!"
                    )
                full_source_verified += 1
                source_bytes_grafted += int(o_t.data.nbytes)

            elif op.mode == "splice_3d":
                s_t = src_by_name[name]
                if (
                    tuple(int(x) for x in o_t.shape) != tuple(int(x) for x in d_t.shape)
                    or o_t.tensor_type != d_t.tensor_type
                    or int(o_t.data.nbytes) != int(d_t.data.nbytes)
                ):
                    raise AssertionError(f"3D spliced tensor {name!r} metadata/size mismatch vs donor!")

                ne2 = op.num_experts
                eb = op.expert_nbytes
                d_slabs = _tensor_flat_u8(d_t).reshape(ne2, eb)
                s_slabs = _tensor_flat_u8(s_t).reshape(ne2, eb)
                o_slabs = _tensor_flat_u8(o_t).reshape(ne2, eb)
                sel_set: Set[int] = set(op.expert_ids)

                tensor_sel_changed = 0
                for e in range(ne2):
                    h_o = _sha256_bytes(o_slabs[e])
                    h_d = _sha256_bytes(d_slabs[e])
                    if e not in sel_set:
                        if h_o != h_d:
                            raise AssertionError(
                                f"SHA-256 MISMATCH on UNTOUCHED expert slab {name}[{e}] vs donor!"
                            )
                        untouched_slabs_verified += 1
                        donor_bytes_kept += eb
                    else:
                        h_s = _sha256_bytes(s_slabs[e])
                        if h_o != h_s:
                            raise AssertionError(
                                f"SHA-256 MISMATCH on SELECTED expert slab {name}[{e}] vs source!"
                            )
                        selected_slabs_verified += 1
                        source_bytes_grafted += eb
                        if h_o != h_d:
                            tensor_sel_changed += 1
                            selected_slabs_changed += 1

                if require_graft_diff and tensor_sel_changed == 0:
                    raise AssertionError(
                        f"3D spliced tensor {name!r} had 0/{len(sel_set)} selected experts differing from donor!"
                    )
                splice_3d_verified += 1
            else:
                raise RuntimeError(f"Unknown graft op mode: {op.mode!r}")

        if forbidden_found:
            raise AssertionError(
                f"Found {len(forbidden_found)} forbidden IQ1/IQ2_XXS/IQ2_XS tensors: {forbidden_found[:5]}"
            )

        total_weight_bytes = donor_bytes_kept + source_bytes_grafted
        donor_sz = donor_gguf.stat().st_size
        out_sz = out_gguf.stat().st_size
        report = {
            "passed": True,
            "preset": plan.preset,
            "donor_policy": policy_norm,
            "shrink_blk40": plan.shrink_blk40,
            "donor_gguf": str(donor_gguf),
            "source_gguf": str(source_gguf),
            "out_gguf": str(out_gguf),
            "alignment": alignment,
            "kv_keys_verified": len(expected_keys),
            "kv_keys_overridden": sorted(overrides.keys()),
            "token_embd_type": token_embd_type,
            "tensor_count": len(rd_o.tensors),
            "untouched_tensors_sha256_verified": untouched_verified,
            "full_source_tensors_sha256_verified": full_source_verified,
            "full_source_tensors_changed": full_source_diff_count,
            "splice_3d_tensors_verified": splice_3d_verified,
            "untouched_expert_slabs_sha256_verified": untouched_slabs_verified,
            "selected_expert_slabs_sha256_verified": selected_slabs_verified,
            "selected_expert_slabs_changed": selected_slabs_changed,
            "donor_weight_bytes_kept": donor_bytes_kept,
            "source_weight_bytes_grafted": source_bytes_grafted,
            "donor_weight_share_pct": round(100.0 * donor_bytes_kept / max(1, total_weight_bytes), 4),
            "donor_file_bytes": donor_sz,
            "out_file_bytes": out_sz,
            "out_file_gib": round(out_sz / (1024 ** 3), 4),
            "size_delta_mib": round((out_sz - donor_sz) / (1024 ** 2), 2),
            "blk40_bytes_saved_mib": round((blk40_donor_bytes - blk40_out_bytes) / (1024 ** 2), 2),
            "forbidden_quant_count": 0,
            "donor_lowbit_preserved_count": sum(donor_lowbit_preserved.values()),
            "donor_lowbit_by_type": dict(sorted(donor_lowbit_preserved.items())),
            "tensor_types": dict(sorted(type_counts.items())),
            "verify_wall_sec": round(time.perf_counter() - t0, 2),
        }
        print(
            f"[VERIFY GRAFT PASS] {out_gguf.name} ({report['out_file_gib']:.3f} GiB, "
            f"delta={report['size_delta_mib']:+.1f} MiB, blk40_saved={report['blk40_bytes_saved_mib']:.1f} MiB) | "
            f"donor_kept={report['donor_weight_share_pct']:.2f}% | "
            f"untouched={untouched_verified} full_graft={full_source_verified} "
            f"splice3d={splice_3d_verified} (slabs: {selected_slabs_verified} sel / {untouched_slabs_verified} kept) | "
            f"KV={len(d_keys)} exact | 0 IQ1/IQ2_XS | {report['verify_wall_sec']}s",
            flush=True,
        )
        return report
    finally:
        _close_gguf_reader(rd_d)
        _close_gguf_reader(rd_s)
        _close_gguf_reader(rd_o)


def graft_gguf(
    donor_gguf: Path,
    source_gguf: Path,
    out_gguf: Path,
    *,
    preset: str = "gdn_only",
    recipe_path: Optional[Path] = None,
    shrink_blk40: bool = True,
    extra_graft_patterns: Sequence[str] = (),
    num_active_layers: int = 40,
    allow_dtype_change: bool = False,
    ple_q4_shard: Optional[Path] = None,
    verify: bool = True,
    expected_tensor_count: Optional[int] = None,
    require_graft_diff: bool = True,
    kv_overrides: Optional[Dict[str, Any]] = None,
    donor_policy: str = "unsloth",
) -> Dict[str, Any]:
    """Stream-graft modified tensors & 3D expert slabs from `source_gguf` onto `donor_gguf` (`<2 GB` RAM)."""
    t0 = time.perf_counter()
    donor_gguf = Path(donor_gguf)
    source_gguf = Path(source_gguf)
    out_gguf = Path(out_gguf)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_gguf.with_suffix(out_gguf.suffix + ".tmp")

    rd_d = gguf.GGUFReader(str(donor_gguf), mode="r")
    rd_s = gguf.GGUFReader(str(source_gguf), mode="r")
    try:
        plan = plan_graft(
            rd_d,
            rd_s,
            preset=preset,
            recipe_path=recipe_path,
            shrink_blk40=shrink_blk40,
            extra_graft_patterns=extra_graft_patterns,
            num_active_layers=num_active_layers,
            allow_dtype_change=allow_dtype_change,
            donor_policy=donor_policy,
        )
        counts = plan.summary_counts()
        print(f"[Graft Plan] preset={preset} shrink_blk40={shrink_blk40} -> {counts}", flush=True)

        arch = _read_gguf_string(rd_d, "general.architecture", "qwen4exp")
        src_by_name = {t.name: t for t in rd_s.tensors}
        donor_by_name = {t.name: t for t in rd_d.tensors}

        writer = gguf.GGUFWriter(str(tmp_out), arch=arch)
        _copy_all_kv_exact(rd_d, writer, kv_overrides=kv_overrides)

        # Register tensor info in exact donor order
        for op in plan.ops:
            t_info_src = src_by_name[op.name] if op.mode == "full_source" else donor_by_name[op.name]
            writer.add_tensor_info(
                t_info_src.name,
                tuple(int(x) for x in t_info_src.data.shape),
                t_info_src.data.dtype,
                int(t_info_src.data.nbytes),
                raw_dtype=t_info_src.tensor_type,
            )

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()

        # Stream tensor payloads one-by-one (<200 MiB peak RAM)
        for idx, op in enumerate(plan.ops, 1):
            d_t = donor_by_name[op.name]
            if op.mode == "donor":
                writer.write_tensor_data(_tensor_flat_u8(d_t))
            elif op.mode == "full_source":
                s_t = src_by_name[op.name]
                writer.write_tensor_data(_tensor_flat_u8(s_t))
            elif op.mode == "splice_3d":
                s_t = src_by_name[op.name]
                ne2 = op.num_experts
                eb = op.expert_nbytes
                d_slabs = _tensor_flat_u8(d_t).reshape(ne2, eb)
                s_slabs = _tensor_flat_u8(s_t).reshape(ne2, eb)
                buf = np.array(d_slabs, copy=True)
                sel_idx = np.asarray(op.expert_ids, dtype=np.int64)
                buf[sel_idx] = s_slabs[sel_idx]
                writer.write_tensor_data(buf.reshape(-1))
                del buf
            else:
                raise RuntimeError(f"Unknown graft op mode: {op.mode!r}")

            if idx % 200 == 0 or idx == len(plan.ops):
                print(
                    f"  [Graft] streamed {idx}/{len(plan.ops)} tensors ({time.perf_counter() - t0:.1f}s)...",
                    flush=True,
                )

        writer.close()
    finally:
        _close_gguf_reader(rd_d)
        _close_gguf_reader(rd_s)

    os.replace(tmp_out, out_gguf)
    write_sec = round(time.perf_counter() - t0, 2)
    print(
        f"[Graft Write DONE] {out_gguf.name} ({out_gguf.stat().st_size / 1024**3:.3f} GiB) in {write_sec}s",
        flush=True,
    )

    # Optional 0-byte hardlink pairing with PLE-Q4 shard-2
    ple_paired_path: Optional[str] = None
    if ple_q4_shard is not None:
        ple_src = Path(ple_q4_shard).resolve()
        if not ple_src.exists():
            raise FileNotFoundError(f"PLE-Q4 shard not found: {ple_src}")
        if out_gguf.name.endswith("-00001-of-00002.gguf"):
            s2_out = out_gguf.with_name(out_gguf.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
        else:
            s2_out = out_gguf.with_name(out_gguf.stem + "-00002-of-00002.gguf")
        if s2_out.exists() or s2_out.is_symlink():
            s2_out.unlink()
        try:
            os.link(ple_src, s2_out)
            link_mode = "0-byte hardlink"
        except OSError:
            shutil.copy2(ple_src, s2_out)
            link_mode = "verbatim copy"
        ple_paired_path = str(s2_out)
        print(f"[PLE Pair] {s2_out.name} ({link_mode})", flush=True)

    result: Dict[str, Any] = {
        "write_wall_sec": write_sec,
        "plan_counts": plan.summary_counts(),
        "ple_shard2": ple_paired_path,
    }
    if verify:
        verify_rep = verify_graft(
            donor_gguf=donor_gguf,
            source_gguf=source_gguf,
            out_gguf=out_gguf,
            plan=plan,
            expected_tensor_count=expected_tensor_count,
            require_graft_diff=require_graft_diff,
            kv_overrides=kv_overrides,
            donor_policy=donor_policy,
        )
        result["verify"] = verify_rep
    return result


def restamp_gguf_metadata(
    src_gguf: Path,
    dst_gguf: Path,
    *,
    kv_overrides: Dict[str, Any],
    verify: bool = True,
) -> Dict[str, Any]:
    """Losslessly re-stamp ONLY GGUF KV header metadata, preserving 100.000% of tensor payload bytes.

    Safe for in-place updates (`src_gguf == dst_gguf`): writes to `.tmp`, runs full cryptographic
    per-tensor + full-payload SHA-256 verification against the original file, and atomically replaces
    `dst_gguf` only after every single tensor byte and alignment check passes.
    """
    t0 = time.perf_counter()
    src_gguf = Path(src_gguf)
    dst_gguf = Path(dst_gguf)
    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst_gguf.with_suffix(dst_gguf.suffix + ".restamp.tmp")

    overrides = dict(kv_overrides)
    if not overrides:
        raise ValueError("restamp_gguf_metadata requires at least one KV override")

    rd_s = gguf.GGUFReader(str(src_gguf), mode="r")
    try:
        arch = _read_gguf_string(rd_s, "general.architecture", "qwen4exp")
        writer = gguf.GGUFWriter(str(tmp_out), arch=arch)
        _copy_all_kv_exact(rd_s, writer, kv_overrides=overrides)
        for t in rd_s.tensors:
            writer.add_tensor_info(
                t.name,
                tuple(int(x) for x in t.data.shape),
                t.data.dtype,
                int(t.data.nbytes),
                raw_dtype=t.tensor_type,
            )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for idx, t in enumerate(rd_s.tensors, 1):
            writer.write_tensor_data(_tensor_flat_u8(t))
            if idx % 300 == 0 or idx == len(rd_s.tensors):
                print(
                    f"  [Restamp] copied {idx}/{len(rd_s.tensors)} tensors ({time.perf_counter() - t0:.1f}s)...",
                    flush=True,
                )
        writer.close()

        verify_info: Dict[str, Any] = {}
        if verify:
            rd_o = gguf.GGUFReader(str(tmp_out), mode="r")
            try:
                alignment = _read_gguf_alignment(rd_s)
                out_alignment = _read_gguf_alignment(rd_o)
                if out_alignment != alignment:
                    raise AssertionError(f"Alignment mismatch: out={out_alignment} vs src={alignment}")
                if int(rd_o.data_offset) % alignment != 0:
                    raise AssertionError(f"Output data_offset {rd_o.data_offset} not aligned to {alignment}")

                s_keys = [k for k in rd_s.fields.keys() if k not in _SYNTHETIC_READER_KEYS]
                exp_keys = list(s_keys) + [k for k in overrides.keys() if k not in s_keys]
                o_keys = [k for k in rd_o.fields.keys() if k not in _SYNTHETIC_READER_KEYS]
                if o_keys != exp_keys:
                    raise AssertionError("KV key/order mismatch after restamp!")
                for k in exp_keys:
                    if k in overrides:
                        got = _read_gguf_kv_value(rd_o, k)
                        exp = list(overrides[k]) if isinstance(overrides[k], tuple) else overrides[k]
                        if got != exp:
                            raise AssertionError(f"KV override mismatch on {k!r}: got={got!r} exp={exp!r}")
                    else:
                        if _kv_field_signature(rd_o.fields[k]) != _kv_field_signature(rd_s.fields[k]):
                            raise AssertionError(f"Unintended KV mutation on key {k!r}!")

                if len(rd_o.tensors) != len(rd_s.tensors):
                    raise AssertionError(f"Tensor count mismatch: {len(rd_o.tensors)} vs {len(rd_s.tensors)}")

                h_src_all = hashlib.sha256()
                h_out_all = hashlib.sha256()
                total_payload_bytes = 0
                for ts, to in zip(rd_s.tensors, rd_o.tensors):
                    if ts.name != to.name or ts.tensor_type != to.tensor_type or tuple(int(x) for x in ts.shape) != tuple(int(x) for x in to.shape):
                        raise AssertionError(f"Tensor metadata mismatch on {ts.name!r} vs {to.name!r}")
                    if int(to.data_offset) % alignment != 0:
                        raise AssertionError(f"Tensor {to.name!r} data_offset {to.data_offset} not aligned to {alignment}")
                    bs = _tensor_flat_u8(ts)
                    bo = _tensor_flat_u8(to)
                    if int(bs.nbytes) != int(bo.nbytes) or _sha256_bytes(bs) != _sha256_bytes(bo):
                        raise AssertionError(f"Tensor payload SHA-256 mismatch on {ts.name!r}!")
                    h_src_all.update(memoryview(bs))
                    h_out_all.update(memoryview(bo))
                    total_payload_bytes += int(bs.nbytes)

                assert h_src_all.hexdigest() == h_out_all.hexdigest()
                verify_info = {
                    "passed": True,
                    "tensor_count": len(rd_o.tensors),
                    "alignment": alignment,
                    "alignment_violations": 0,
                    "kv_keys_total": len(o_keys),
                    "kv_keys_overridden": sorted(overrides.keys()),
                    "kv_keys_preserved_exact": len(o_keys) - len(overrides),
                    "tensor_payload_bytes": total_payload_bytes,
                    "tensor_payload_sha256": h_out_all.hexdigest(),
                    "tensor_payload_bit_identical": True,
                }
            finally:
                _close_gguf_reader(rd_o)
    finally:
        _close_gguf_reader(rd_s)

    os.replace(tmp_out, dst_gguf)

    # Full-file SHA-256 of final restamped file
    h_file = hashlib.sha256()
    with dst_gguf.open("rb") as fh:
        while chunk := fh.read(16 * 1024 * 1024):
            h_file.update(chunk)
    file_sha = h_file.hexdigest()
    file_bytes = dst_gguf.stat().st_size

    rep = {
        "out_gguf": str(dst_gguf),
        "file_bytes": file_bytes,
        "file_gib": round(file_bytes / (1024 ** 3), 4),
        "file_sha256": file_sha,
        "kv_overrides": overrides,
        "verify": verify_info,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[RESTAMP OK] {dst_gguf.name} ({file_bytes:,} B = {rep['file_gib']:.4f} GiB) | "
        f"file_sha256={file_sha[:16]}... | payload_sha256={verify_info.get('tensor_payload_sha256','')[:16]}... "
        f"(100.000% bit-identical) in {rep['wall_sec']}s",
        flush=True,
    )
    return rep


HQ_GDN_PRECISION_OVERRIDES: Dict[str, str] = {
    "attn_qkv_gate.weight": "Q6_K",
    "ssm_out.weight": "Q8_0",
    "ssm_beta_alpha.weight": "BF16",
}


def parse_gdn_precision_override(spec: Optional[str]) -> Optional[Dict[str, str]]:
    """Parse `--gdn-precision-override` ('hq_gdn' preset or 'tail=DTYPE,...' mapping)."""
    if spec is None or not str(spec).strip():
        return None
    s = str(spec).strip()
    if s.lower() in ("hq_gdn", "hq-gdn", "hqgdn"):
        return dict(HQ_GDN_PRECISION_OVERRIDES)
    out: Dict[str, str] = {}
    for item in s.split(","):
        part = item.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid GDN precision override {part!r}; expected tail=DTYPE or 'hq_gdn'")
        tail, dt = [x.strip() for x in part.split("=", 1)]
        if not tail.endswith(".weight"):
            tail = tail + ".weight"
        if tail not in _GDN_LORA_TAILS:
            raise ValueError(f"Unsupported GDN tail {tail!r}; expected one of {sorted(_GDN_LORA_TAILS)}")
        dt_up = dt.upper()
        if dt_up in FORBIDDEN_QUANT_TYPES:
            raise ValueError(f"Forbidden quant type {dt_up!r} in GDN precision override for {tail!r}")
        out[tail] = dt_up
    return out or None


def build_donor_matched_quant_flags(
    donor_gguf: Path,
    shrink_blk40: bool = True,
    gdn_precision_override: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], str, str]:
    """Emit compact grouped `llama-quantize --tensor-type` flags matching every quantized tensor in `donor_gguf`.

    Groups `blk.<L>.<tail>` by `(tail, dtype)` so CLI length stays `<2 KB` (well under Windows 32K limit!)
    while matching 100.00% of donor tensor dtypes on `blk.0..39` (applying optional `gdn_precision_override`
    to active GDN tensors) and shrinking unused `blk.40` MoE to `Q2_K`
    (keeping `blk.40` non-exps at `Q4_K` / `BF16` / `F32` exact).
    """
    from collections import defaultdict

    gdn_ov: Dict[str, str] = {}
    for tail, dt in (gdn_precision_override or {}).items():
        t_norm = tail if tail.endswith(".weight") else f"{tail}.weight"
        dt_up = str(dt).strip().upper()
        if t_norm not in _GDN_LORA_TAILS:
            raise ValueError(f"Unsupported GDN tail {t_norm!r}; expected one of {sorted(_GDN_LORA_TAILS)}")
        if dt_up in FORBIDDEN_QUANT_TYPES:
            raise ValueError(f"Forbidden quant type {dt_up!r} in gdn_precision_override for {t_norm!r}")
        gdn_ov[t_norm] = dt_up

    rd = gguf.GGUFReader(str(donor_gguf), mode="r")
    try:
        flags: List[str] = []
        out_type = "Q5_K"
        embd_type = "IQ4_NL"

        if shrink_blk40:
            flags.extend(["--tensor-type", r"^blk\.40\.ffn_(?:down|gate|up)_exps\.weight$=Q2_K"])
            flags.extend(["--tensor-type", r"^blk\.40\.indexer\.[qk]_proj\.weight$=BF16"])
            flags.extend(["--tensor-type", r"^blk\.40\..*\.weight$=Q4_K"])

        by_tail: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
        non_blk: List[Tuple[str, str]] = []

        for t in rd.tensors:
            name = t.name
            dtype_name = t.tensor_type.name
            if name == "output.weight":
                out_type = dtype_name
                continue
            if name == "token_embd.weight":
                embd_type = dtype_name
                continue
            if shrink_blk40 and name.startswith("blk.40."):
                continue
            if len(t.shape) < 2:
                continue
            m = _BLK_RE.match(name)
            if m is not None:
                layer_idx = int(m.group(1))
                tail = m.group(2)
                if 0 <= layer_idx < 40 and tail in gdn_ov:
                    dtype_name = gdn_ov[tail]
                by_tail[tail][dtype_name].append(layer_idx)
            else:
                non_blk.append((name, dtype_name))

        for name, dtype_name in non_blk:
            flags.extend(["--tensor-type", f"^{re.escape(name)}$={dtype_name}"])

        for tail in sorted(by_tail):
            dtype_map = by_tail[tail]
            if len(dtype_map) == 1:
                dtype_name = next(iter(dtype_map))
                flags.extend(["--tensor-type", f"\\.{re.escape(tail)}$={dtype_name}"])
            else:
                for dtype_name, layers in sorted(dtype_map.items()):
                    alt = "(?:" + "|".join(str(i) for i in sorted(layers)) + ")"
                    flags.extend(["--tensor-type", f"^blk\\.{alt}\\.{re.escape(tail)}$={dtype_name}"])

        return flags, out_type, embd_type
    finally:
        _close_gguf_reader(rd)


def build_donor_matched_quant_cmd(
    bf16_core_path: Path,
    donor_gguf: Path,
    out_source_gguf: Path,
    imatrix_path: Path,
    *,
    shrink_blk40: bool = True,
    threads: int = 16,
    llama_dir: Path = _DEFAULT_LLAMA_DIR,
    gdn_precision_override: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Build exact `llama-quantize` command to produce `--source-gguf` matching `donor_gguf` dtypes (+ shrunk blk.40 & optional GDN precision overrides)."""
    bin_dir = Path(llama_dir) / "build" / "bin"
    if os.name == "nt":
        rel = bin_dir / "Release"
        if rel.is_dir():
            bin_dir = rel
        quant_exe = str(bin_dir / "llama-quantize.exe")
    else:
        quant_exe = str(bin_dir / "llama-quantize")
    flags, out_type, embd_type = build_donor_matched_quant_flags(
        donor_gguf,
        shrink_blk40=shrink_blk40,
        gdn_precision_override=gdn_precision_override,
    )
    return [
        quant_exe,
        "--imatrix", str(imatrix_path),
        *flags,
        "--output-tensor-type", out_type,
        "--token-embedding-type", embd_type,
        str(bf16_core_path),
        str(out_source_gguf),
        "IQ2_S",
        str(int(threads)),
    ]


def inspect_donor_gguf(donor_gguf: Path) -> Dict[str, Any]:
    """Inspect donor GGUF header: tensor count, alignment, split KV, GDN / MoE / blk.40 quant breakdown."""
    rd = gguf.GGUFReader(str(donor_gguf), mode="r")
    try:
        arch = _read_gguf_string(rd, "general.architecture", "")
        align = _read_gguf_alignment(rd)
        split_kv = {
            k: rd.fields[k].contents()
            for k in ("split.no", "split.count", "split.tensors.count")
            if k in rd.fields
        }
        all_types = dict(sorted(Counter(t.tensor_type.name for t in rd.tensors).items()))
        forbidden = [t.name for t in rd.tensors if t.tensor_type.name in FORBIDDEN_QUANT_TYPES]

        gdn_by_tail: Dict[str, Counter[str]] = {
            "attn_qkv_gate.weight": Counter(),
            "ssm_beta_alpha.weight": Counter(),
            "ssm_out.weight": Counter(),
        }
        gdn_bytes = 0
        down_exps_types: Counter[str] = Counter()
        gate_up_exps_types: Counter[str] = Counter()
        attn_out_types: Counter[str] = Counter()
        shexp_down_types: Counter[str] = Counter()
        blk40_tensors: List[Dict[str, Any]] = []
        blk40_total_bytes = 0
        total_weight_bytes = 0

        for t in rd.tensors:
            nb = int(t.data.nbytes)
            total_weight_bytes += nb
            dt = t.tensor_type.name
            if is_active_gdn_lora_tensor(t.name, num_active_layers=40):
                tail = t.name.split(".", 2)[2]
                gdn_by_tail[tail][dt] += 1
                gdn_bytes += nb
            if t.name.startswith("blk.40."):
                blk40_total_bytes += nb
                blk40_tensors.append(
                    {
                        "name": t.name,
                        "shape": [int(x) for x in t.shape],
                        "dtype": dt,
                        "nbytes": nb,
                    }
                )
            else:
                if t.name.endswith(".ffn_down_exps.weight"):
                    down_exps_types[dt] += 1
                elif t.name.endswith(".ffn_gate_exps.weight") or t.name.endswith(".ffn_up_exps.weight"):
                    gate_up_exps_types[dt] += 1
                elif t.name.endswith(".attn_output.weight"):
                    attn_out_types[dt] += 1
                elif t.name.endswith(".ffn_down_shexp.weight"):
                    shexp_down_types[dt] += 1

        info = {
            "donor_gguf": str(donor_gguf),
            "arch": arch,
            "alignment": align,
            "file_bytes": donor_gguf.stat().st_size,
            "file_gib": round(donor_gguf.stat().st_size / (1024 ** 3), 4),
            "tensor_count": len(rd.tensors),
            "kv_count": len([k for k in rd.fields.keys() if k not in _SYNTHETIC_READER_KEYS]),
            "split_kv": split_kv,
            "forbidden_quant_count": len(forbidden),
            "all_tensor_types": all_types,
            "active_gdn_tensor_count": sum(sum(c.values()) for c in gdn_by_tail.values()),
            "active_gdn_bytes_mib": round(gdn_bytes / (1024 ** 2), 2),
            "active_gdn_weight_share_pct": round(100.0 * gdn_bytes / max(1, total_weight_bytes), 3),
            "active_gdn_types": {k: dict(v) for k, v in gdn_by_tail.items()},
            "active_ffn_down_exps_types": dict(down_exps_types),
            "active_ffn_gate_up_exps_types": dict(gate_up_exps_types),
            "active_attn_output_types": dict(attn_out_types),
            "active_ffn_down_shexp_types": dict(shexp_down_types),
            "blk40_tensor_count": len(blk40_tensors),
            "blk40_total_mib": round(blk40_total_bytes / (1024 ** 2), 2),
            "blk40_quantized_tensors": [
                x for x in blk40_tensors if x["dtype"] not in ("F32", "F16", "BF16")
            ],
        }
        return info
    finally:
        _close_gguf_reader(rd)


def _parse_extra_patterns(raw_items: Optional[Sequence[str]]) -> List[str]:
    out: List[str] = []
    for item in raw_items or ():
        for part in str(item).split(","):
            p = part.strip()
            if p:
                out.append(p)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Surgical Tensor & 3D Expert-Slab GGUF Graft onto Unsloth Dynamic v3.1 (UD-IQ2_M)"
    )
    ap.add_argument("--donor-gguf", type=Path, required=True, help="Donor UD-IQ2_M Shard-1 GGUF path")
    ap.add_argument("--inspect-donor", action="store_true", help="Inspect donor GGUF tensor types & exit")
    ap.add_argument("--source-gguf", type=Path, default=None, help="Freshly quantized modified GGUF path")
    ap.add_argument("--out-gguf", type=Path, default=None, help="Output grafted Shard-1 GGUF path")
    ap.add_argument(
        "--graft-preset",
        type=str,
        choices=["gdn_only", "gdn_and_abliterated", "abliterated_only", "custom"],
        default="gdn_only",
    )
    ap.add_argument(
        "--donor-policy",
        type=str,
        choices=list(VALID_DONOR_POLICIES),
        default="unsloth",
        help="Quant guard policy: 'unsloth' forbids IQ1/IQ2_XXS/IQ2_XS everywhere; 'gsq' permits RCO's intentional IQ1_M/IQ2_XXS/IQ2_XS on untouched donor MoE layers while keeping strict checks on grafted tensors.",
    )
    ap.add_argument(
        "--graft-tensors",
        type=str,
        nargs="*",
        default=None,
        help="Optional extra tensor names or regexes (comma-separated or repeated)",
    )
    ap.add_argument(
        "--recipe-pt",
        type=Path,
        default=None,
        help="Path to qwen4_abliteration_recipe.pt (required for gdn_and_abliterated / abliterated_only)",
    )
    ap.add_argument(
        "--shrink-blk40",
        dest="shrink_blk40",
        action="store_true",
        default=True,
        help="Shrink unused NextN/MTP blk.40 from source (Q2_K MoE + Q4_K non-exps, default ON)",
    )
    ap.add_argument(
        "--no-shrink-blk40",
        dest="shrink_blk40",
        action="store_false",
        help="Keep donor blk.40 untouched",
    )
    ap.add_argument("--num-active-layers", type=int, default=40)
    ap.add_argument("--allow-dtype-change", action="store_true", help="Allow dtype changes on non-blk.40 full grafts")
    ap.add_argument("--ple-q4-shard", type=Path, default=None, help="Optional PLE-Q4 shard-2 to hardlink beside --out-gguf")
    ap.add_argument("--expected-tensor-count", type=int, default=None, help="Optional strict tensor count assertion (e.g. 911)")
    ap.add_argument("--allow-zero-diff", action="store_true", help="Disable non-zero diff check in verify_graft()")
    ap.add_argument("--skip-verify", action="store_true", help="Skip cryptographic post-write SHA-256 verification")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional JSON path for graft/verification report")
    ap.add_argument("--model-name", type=str, default=None, help="Override general.name in output GGUF KV metadata")
    ap.add_argument("--basename", type=str, default=None, help="Override general.basename in output GGUF KV metadata")
    ap.add_argument("--version", type=str, default=None, help="Override general.version in output GGUF KV metadata")
    ap.add_argument("--organization", type=str, default=None, help="Override general.organization in output GGUF KV metadata")
    ap.add_argument("--license", dest="license_str", type=str, default=None, help="Override general.license in output GGUF KV metadata")
    ap.add_argument("--quantized-by", type=str, default=DEFAULT_QUANTIZED_BY, help="Override general.quantized_by (pass empty string to keep donor)")
    ap.add_argument("--repo-url", type=str, default=None, help="Override general.repo_url in output GGUF KV metadata")
    ap.add_argument("--donor-url", type=str, default=DEFAULT_DONOR_URL, help="Record upstream donor repo in general.source.donor (pass empty string to omit)")
    ap.add_argument("--base-model-name", type=str, default=DEFAULT_BASE_MODEL_NAME, help="Record base model name in general.base_model.0.name")
    ap.add_argument("--base-model-org", type=str, default=DEFAULT_BASE_MODEL_ORG, help="Record base model org in general.base_model.0.organization")
    ap.add_argument("--description", type=str, default=None, help="Override general.description in output GGUF KV metadata")
    ap.add_argument("--tags", type=str, nargs="*", default=None, help="Override general.tags (comma-separated or repeated)")
    ap.add_argument("--extra-kv", type=str, action="append", default=None, help="Additional KEY=VALUE string KV override(s)")
    ap.add_argument("--restamp-only", action="store_true", help="Losslessly re-stamp KV metadata on --donor-gguf -> --out-gguf without modifying tensor payloads")
    args = ap.parse_args(argv)

    if args.inspect_donor:
        info = inspect_donor_gguf(args.donor_gguf)
        print(json.dumps(info, indent=2), flush=True)
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
        return 0

    parsed_tags = _parse_extra_patterns(args.tags) if args.tags is not None else None
    parsed_extra_kv: Dict[str, str] = {}
    for item in args.extra_kv or ():
        if "=" not in item:
            ap.error(f"--extra-kv must be KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        parsed_extra_kv[k.strip()] = v.strip()
    kv_overrides = build_kv_overrides(
        model_name=args.model_name,
        basename=args.basename,
        version=args.version,
        organization=args.organization,
        license_str=args.license_str,
        quantized_by=args.quantized_by if args.quantized_by else None,
        repo_url=args.repo_url,
        donor_url=args.donor_url if args.donor_url else None,
        base_model_name=args.base_model_name if args.base_model_name else None,
        base_model_org=args.base_model_org if args.base_model_org else None,
        description=args.description,
        tags=parsed_tags,
        extra_kv=parsed_extra_kv or None,
    )

    if args.restamp_only:
        if args.out_gguf is None:
            ap.error("--out-gguf is required with --restamp-only")
        rep = restamp_gguf_metadata(
            src_gguf=args.donor_gguf,
            dst_gguf=args.out_gguf,
            kv_overrides=kv_overrides,
            verify=not args.skip_verify,
        )
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return 0

    if args.source_gguf is None or args.out_gguf is None:
        ap.error("--source-gguf and --out-gguf are required unless --inspect-donor or --restamp-only is set")

    rep = graft_gguf(
        donor_gguf=args.donor_gguf,
        source_gguf=args.source_gguf,
        out_gguf=args.out_gguf,
        preset=args.graft_preset,
        recipe_path=args.recipe_pt,
        shrink_blk40=args.shrink_blk40,
        extra_graft_patterns=_parse_extra_patterns(args.graft_tensors),
        num_active_layers=args.num_active_layers,
        allow_dtype_change=args.allow_dtype_change,
        ple_q4_shard=args.ple_q4_shard,
        verify=not args.skip_verify,
        expected_tensor_count=args.expected_tensor_count,
        require_graft_diff=not args.allow_zero_diff,
        kv_overrides=kv_overrides or None,
        donor_policy=args.donor_policy,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
