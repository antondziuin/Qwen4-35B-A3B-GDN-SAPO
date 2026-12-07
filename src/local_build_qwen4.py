r"""
Local CPU Streaming BF16-GGUF Merger + Custom 16 GB RTX 5080 DP Quantizer for Qwen4-35B-A3B (`qwen4exp`).

Runs on local NVMe `D:` + Ryzen CPU using `<2 GB` peak RAM (zero GPU required!):
  1. Streams `unsloth/Qwen4-35B-A3B-GGUF/BF16/` Shards 1–2 (`66.91 GiB` core, `911` tensors)
     tensor-by-tensor while SKIPPING Shard 3 (`38.15 GiB` `per_layer_token_embd.weight` PLE table!).
  2. Optionally merges a Phase-1 GDN-RL LoRA (either pre-merged `qwen4exp` `.gguf` LoRA OR PEFT
     HF LoRA directory with exact `16 QK / 32 V` V-head reorder into merged `attn_qkv_gate`
     `[qkv|z]`, `ssm_beta_alpha` `[beta|alpha]`, and `ssm_out`) in FP32 -> BF16.
  3. Optionally applies `qwen4_abliteration_recipe.pt` in FP32 -> BF16 with bit-exact PyTorch parity:
       - Tier 1 (2D): `blk.{l}.ssm_out.weight`, `blk.{l}.attn_output.weight`, `blk.{l}.ffn_down_shexp.weight`
       - Tier 2 (3D): `blk.{l}.ffn_down_exps.weight` (`ne={512, 2048, 256}` -> `(256, 2048, 512)`),
         updating ONLY selected `expert_ids` while keeping unselected experts 100% bit-exact!
  4. Runs `llama-quantize --target-size` (from `$LLAMA_CPP_DIR`) with explicit
     `qwen4exp` critical-backbone pins (notably **`hc_.*\.weight=Q8_0`** which `llama-quant.cpp`
     does not yet guard for `QWEN4EXP`!), letting DP optimize `IQ2_XS / IQ2_S / IQ2_M / IQ3_XXS`
     strictly across the `32.21B` routed MoE experts (`~12.8–13.8 GiB` core VRAM on 16 GB RTX 5080).
  5. Pairs quantized core Shard 1 (`00001-of-00002.gguf`) with untouched `10.73 GiB` `PLE-Q4`
     Shard 2 (`00002-of-00002.gguf`) via hardlink/split-header update — ZERO PLE re-quantization!
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
import torch  # noqa: E402

from qwen4_abliteration_math import (  # noqa: E402
    apply_abliteration_moe_3d,
    apply_abliteration_weight,
    classify_qwen4_target_tensor,
    get_qwen4_tensor_abliteration_expert_scales,
    get_qwen4_tensor_abliteration_spec,
    load_qwen4_abliteration_recipe,
    reorder_v_heads_qwen4,
)

DEFAULT_TARGET_EXCLUDE = "IQ1_S,IQ1_M,Q1_0,IQ2_XXS,IQ2_XS"
_SPLIT_KV_KEYS = frozenset({"split.no", "split.count", "split.tensors.count"})


def _layer_alt_regex(layers: Sequence[int]) -> str:
    return "(?:" + "|".join(str(int(i)) for i in layers) + ")"


def build_cnif_profile_flags(profile: str) -> Tuple[List[str], str, str]:
    """Return `(tensor_type_flags, output_type, embd_type)` for CNIF-optimal Qwen4-35B-A3B profiles.

    Implements CNIF-optimal allocation directly with full `imatrix_unsloth.gguf`:
      - ZERO `IQ2_XS` / `IQ2_XXS` / `IQ1_*` anywhere!
      - Unused `blk.40` (NextN/MTP) pinned to `Q2_K` MoE + `Q4_K` non-exps (`+180 MiB` free vs Unsloth!).
      - Active `blk.0..39` lean Unsloth-grade backbone (`hc_*_down_inject=Q8_0`, `hc_*_up=Q6_K`,
        `ssm_beta_alpha=Q8_0`, `ssm_out=Q6_K`, `attn_qkv_gate=Q4_K`, `shexp=Q5_K`, `ple_{key,value}=BF16`,
        `indexer.{q,k}_proj=BF16`, `output=Q5_K`, `token_embd=Q5_K` [CPU_Mapped -> 0 MiB VRAM]).
      - `cnif-13g` (`13.06 GiB` matched vs `UD-IQ2_S`, `+192 MiB` more active MoE!):
          * `attn_{q,k,v,output}=Q6_K`
          * `ffn_down_exps`: 16× `IQ3_S` (`blk.0..7`, `blk.32..39`) + 24× `IQ3_XXS` (`blk.8..31`)
          * `ffn_{gate,up}_exps`: 28/80× `IQ3_XXS` (`blk.0..6`, `blk.33..39`) + 52/80× `IQ2_S` (`blk.7..32`)
      - `cnif-13.8g` (`13.81 GiB` RTX 5080 16 GB flagship w/ `~1.0 GiB` DWM margin at 32K Q8_0 KV):
          * `attn_{q,k,v,output}=Q8_0`
          * `ffn_down_exps`: 30× `IQ3_S` (`blk.0..14`, `blk.25..39`) + 10× `IQ3_XXS` (`blk.15..24`)
          * `ffn_{gate,up}_exps`: 62/80× `IQ3_XXS` (`blk.0..15`, `blk.25..39`) + 18/80× `IQ2_S` (`blk.16..24`)
    """
    prof = str(profile).strip().lower()
    if prof == "cnif-13g":
        attn_qsa_type = "Q6_K"
        down_iq3s = list(range(0, 8)) + list(range(32, 40))       # 16 layers
        down_iq3xxs = list(range(8, 32))                           # 24 layers
        gu_iq3xxs = list(range(0, 7)) + list(range(33, 40))       # 14 layers = 28/80 tensors
        gu_iq2s = list(range(7, 33))                               # 26 layers = 52/80 tensors
    elif prof == "cnif-13.8g":
        attn_qsa_type = "Q8_0"
        down_iq3s = list(range(0, 15)) + list(range(25, 40))      # 30 layers
        down_iq3xxs = list(range(15, 25))                          # 10 layers
        gu_iq3xxs = list(range(0, 16)) + list(range(25, 40))      # 31 layers = 62/80 tensors
        gu_iq2s = list(range(16, 25))                              # 9 layers = 18/80 tensors
    else:
        raise ValueError(f"Unknown CNIF profile: {profile!r} (expected 'cnif-13g' or 'cnif-13.8g')")

    # First-match order in `llama-quant.cpp` (`tensor_type_override_for`):
    # 1. Unused MTP `blk.40` rules FIRST so active rules never touch `blk.40`!
    flags: List[str] = [
        "--tensor-type", r"^blk\.40\.ffn_(?:down|gate|up)_exps\.weight$=Q2_K",
        "--tensor-type", r"^blk\.40\..*\.weight$=Q4_K",
        # 2. Active `blk.0..39` + global lean Unsloth-grade backbone pins
        "--tensor-type", r"(?:hc_(?:attn|ffn)_down_inject|output_hc_(?:down|up))\.weight$=Q8_0",
        "--tensor-type", r"\.hc_(?:attn|ffn)_up\.weight$=Q6_K",
        "--tensor-type", r"\.ssm_beta_alpha\.weight$=Q8_0",
        "--tensor-type", r"\.ssm_out\.weight$=Q6_K",
        "--tensor-type", r"\.attn_qkv_gate\.weight$=Q4_K",
        "--tensor-type", f"\\.attn_(?:q|k|v|output)\\.weight$={attn_qsa_type}",
        "--tensor-type", r"\.ffn_(?:down|gate|up)_shexp\.weight$=Q5_K",
        "--tensor-type", r"\.ffn_gate_inp\.weight$=Q8_0",
        "--tensor-type", r"\.ple_(?:key|value|conv1d)\.weight$=BF16",
        "--tensor-type", r"\.indexer\.[qk]_proj\.weight$=BF16",
        # 3. Active `blk.0..39` CNIF-ranked routed MoE allocations (ZERO IQ2_XS!)
        "--tensor-type", f"^blk\\.{_layer_alt_regex(down_iq3s)}\\.ffn_down_exps\\.weight$=IQ3_S",
        "--tensor-type", f"^blk\\.{_layer_alt_regex(down_iq3xxs)}\\.ffn_down_exps\\.weight$=IQ3_XXS",
        "--tensor-type", f"^blk\\.{_layer_alt_regex(gu_iq3xxs)}\\.ffn_(?:gate|up)_exps\\.weight$=IQ3_XXS",
        "--tensor-type", f"^blk\\.{_layer_alt_regex(gu_iq2s)}\\.ffn_(?:gate|up)_exps\\.weight$=IQ2_S",
    ]
    return flags, "Q5_K", "Q5_K"


def default_quant_exe(llama_dir: Path = _DEFAULT_LLAMA_DIR) -> Tuple[Path, str]:
    bin_dir = llama_dir / "build" / "bin"
    if os.name == "nt":
        rel = bin_dir / "Release"
        if rel.is_dir():
            bin_dir = rel
        return bin_dir, str(bin_dir / "llama-quantize.exe")
    return bin_dir, str(bin_dir / "llama-quantize")


def _copy_all_kv(
    reader: gguf.GGUFReader,
    writer: gguf.GGUFWriter,
    skip_keys: Sequence[str] = (),
) -> None:
    skip = set(skip_keys) | {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    for key, field in reader.fields.items():
        if key in skip:
            continue
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            elem_type = field.types[1]
            if elem_type == gguf.GGUFValueType.STRING:
                vals = [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
                writer.add_array(key, vals)
            else:
                vals = [field.parts[idx][0].item() for idx in field.data]
                writer.add_key_value(key, vals, gguf.GGUFValueType.ARRAY, sub_type=elem_type)
        elif vtype == gguf.GGUFValueType.STRING:
            writer.add_string(key, bytes(field.parts[field.data[0]]).decode("utf-8"))
        elif vtype == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT64:
            writer.add_int64(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, float(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT16:
            writer.add_uint16(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT16:
            writer.add_int16(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT8:
            writer.add_uint8(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT8:
            writer.add_int8(key, int(field.parts[field.data[0]][0]))
        else:
            raise ValueError(f"Unsupported GGUF field type {vtype} for key {key}")


def _close_gguf_reader(rd: Any) -> None:
    """Explicitly release Windows mmap handle held by `gguf.GGUFReader` so temp files can be unlinked."""
    try:
        data = getattr(rd, "data", None)
        mm = getattr(data, "_mmap", None)
        if mm is not None:
            mm.close()
    except (OSError, BufferError):
        pass


def _read_gguf_string(reader: gguf.GGUFReader, key: str, default: str = "") -> str:
    if key not in reader.fields:
        return default
    f = reader.fields[key]
    return bytes(f.parts[f.data[0]]).decode("utf-8")


def _load_qwen4_gdn_lora_deltas(
    lora_path: Optional[Path],
    user_scale: float,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_dim: int = 128,
) -> Dict[str, List[Tuple[torch.Tensor, torch.Tensor, float, int]]]:
    """Load Qwen4 GDN LoRA into `{gguf_tensor_name: [(A_f32, B_f32, eff_scale, row_offset), ...]}`.

    Supports BOTH:
      - Pre-merged `qwen4exp` GGUF LoRA (`blk.{l}.attn_qkv_gate.weight.lora_{a,b}`,
        `blk.{l}.ssm_beta_alpha.weight.lora_{a,b}`, `blk.{l}.ssm_out.weight.lora_{a,b}`), AND
      - Unmerged PEFT HF LoRA directory (`layers.{l}.linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}`),
        automatically applying exact `16 QK / 32 V` V-head reorder and writing into the merged GGUF rows!
    """
    if lora_path is None or abs(user_scale) < 1e-9:
        return {}
    out: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, float, int]]] = {}
    qkv_dim = (2 * num_k_heads + num_v_heads) * head_dim
    qk_dim = 2 * num_k_heads * head_dim

    if lora_path.is_dir():
        cfg = json.loads((lora_path / "adapter_config.json").read_text(encoding="utf-8"))
        alpha = float(cfg.get("lora_alpha", cfg.get("r", 1)))
        st_f = lora_path / "adapter_model.safetensors"
        if st_f.exists():
            from safetensors.torch import load_file
            state = load_file(str(st_f), device="cpu")
        else:
            state = torch.load(str(lora_path / "adapter_model.bin"), map_location="cpu", weights_only=True)
        for ka in sorted(k for k in state if ".lora_A." in k):
            kb = ka.replace(".lora_A.", ".lora_B.")
            prefix = ka.split(".lora_A.", 1)[0]
            m = re.search(r"layers\.(\d+)\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)$", prefix)
            if m is None:
                continue
            li, sub = int(m.group(1)), m.group(2)
            a_t = state[ka].to(device="cpu", dtype=torch.float32)  # (r, in)
            b_t = state[kb].to(device="cpu", dtype=torch.float32)  # (out, r)
            eff = (alpha / float(a_t.shape[0])) * float(user_scale)

            if sub == "in_proj_qkv":
                b_re = b_t.clone()
                b_re[qk_dim:] = reorder_v_heads_qwen4(b_re[qk_dim:], dim=0, num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_dim=head_dim)
                out.setdefault(f"blk.{li}.attn_qkv_gate.weight", []).append((a_t, b_re, eff, 0))
            elif sub == "in_proj_z":
                b_re = reorder_v_heads_qwen4(b_t, dim=0, num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_dim=head_dim)
                out.setdefault(f"blk.{li}.attn_qkv_gate.weight", []).append((a_t, b_re, eff, qkv_dim))
            elif sub == "in_proj_b":
                # beta FIRST [0:num_v_heads]
                b_re = reorder_v_heads_qwen4(b_t, dim=0, num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_dim=1)
                out.setdefault(f"blk.{li}.ssm_beta_alpha.weight", []).append((a_t, b_re, eff, 0))
            elif sub == "in_proj_a":
                # alpha SECOND [num_v_heads:2*num_v_heads]
                b_re = reorder_v_heads_qwen4(b_t, dim=0, num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_dim=1)
                out.setdefault(f"blk.{li}.ssm_beta_alpha.weight", []).append((a_t, b_re, eff, num_v_heads))
            elif sub == "out_proj":
                a_re = reorder_v_heads_qwen4(a_t, dim=1, num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_dim=head_dim)
                out.setdefault(f"blk.{li}.ssm_out.weight", []).append((a_re, b_t, eff, 0))
        print(f"[LoRA-PEFT] Loaded {lora_path.name}: {len(out)} GGUF target tensors (scale={user_scale})", flush=True)
    else:
        rd = gguf.GGUFReader(str(lora_path), mode="r")
        alpha = float(rd.fields["adapter.lora.alpha"].contents())
        tmap = {t.name: t for t in rd.tensors}
        for name_a, ta in tmap.items():
            if not name_a.endswith(".lora_a"):
                continue
            base_name = name_a[: -len(".lora_a")]
            tb = tmap[f"{base_name}.lora_b"]
            a_t = torch.from_numpy(np.array(ta.data, dtype=np.float32, copy=True))
            b_t = torch.from_numpy(np.array(tb.data, dtype=np.float32, copy=True))
            eff = (alpha / float(a_t.shape[0])) * float(user_scale)
            out.setdefault(base_name, []).append((a_t, b_t, eff, 0))
        _close_gguf_reader(rd)
        print(f"[LoRA-GGUF] Loaded {lora_path.name}: {len(out)} GGUF target tensors (alpha={alpha}, scale={user_scale})", flush=True)
    return out


def merge_qwen4_bf16_shards(
    src_shards: Sequence[Path],
    dst_core_bf16: Path,
    gdn_lora_path: Optional[Path] = None,
    gdn_scale: float = 1.0,
    abliterate_recipe_path: Optional[Path] = None,
    skip_ple: bool = True,
    num_threads: int = 16,
) -> Dict[str, Any]:
    """Stream BF16 core shard(s) (<2 GB RAM) -> apply GDN LoRA + Variant C 2D/3D abliteration -> single core BF16 GGUF."""
    t0 = time.perf_counter()
    torch.set_num_threads(num_threads)
    if not src_shards:
        raise ValueError("src_shards must contain at least one BF16 GGUF shard")

    readers = [gguf.GGUFReader(str(p), mode="r") for p in src_shards]
    arch = _read_gguf_string(readers[0], "general.architecture", "qwen4exp")
    n_k = int(readers[0].fields["qwen4exp.ssm.group_count"].contents()) if "qwen4exp.ssm.group_count" in readers[0].fields else 16
    n_v = int(readers[0].fields["qwen4exp.ssm.time_step_rank"].contents()) if "qwen4exp.ssm.time_step_rank" in readers[0].fields else 32
    hd = int(readers[0].fields["qwen4exp.ssm.state_size"].contents()) if "qwen4exp.ssm.state_size" in readers[0].fields else 128

    lora_map = _load_qwen4_gdn_lora_deltas(gdn_lora_path, gdn_scale, num_k_heads=n_k, num_v_heads=n_v, head_dim=hd)

    ablit_recipe = None
    round_bf16_after_lora = True
    if abliterate_recipe_path is not None:
        ablit_recipe = load_qwen4_abliteration_recipe(abliterate_recipe_path)
        round_bf16_after_lora = bool(ablit_recipe.get("round_bf16_after_lora", True))
        print(
            f"[Recipe] Loaded {abliterate_recipe_path.name}: schema={ablit_recipe.get('schema_version')} "
            f"| norm_mode={ablit_recipe.get('norm_mode')} | layers={len(ablit_recipe.get('layer_bases', {}))}",
            flush=True,
        )

    # Collect ordered tensor list across core shards, skipping 38.15 GiB PLE table when `skip_ple=True`
    all_entries: List[Tuple[int, Any]] = []
    skipped_ple = 0
    for s_idx, rd in enumerate(readers):
        for t in rd.tensors:
            if skip_ple and t.name.startswith("per_layer_token_embd."):
                skipped_ple += 1
                continue
            all_entries.append((s_idx, t))

    dst_core_bf16.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(dst_core_bf16), arch=arch)
    # Copy metadata from Shard 0, stripping `split.*` keys so `llama-quantize` quantizes cleanly as 1 core file
    _copy_all_kv(readers[0], writer, skip_keys=_SPLIT_KV_KEYS)

    for _s_idx, t in all_entries:
        ggml_shape = tuple(int(x) for x in t.shape)
        np_shape = tuple(reversed(ggml_shape))
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            writer.add_tensor_info(t.name, np_shape, np.dtype(np.uint16), t.data.nbytes, raw_dtype=t.tensor_type)
        else:
            writer.add_tensor_info(t.name, np_shape, t.data.dtype, t.data.nbytes, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    n_lora_merged = 0
    n_ablit_2d = 0
    n_ablit_3d_tensors = 0
    n_ablit_3d_slices = 0
    group_counts: Dict[str, int] = {"gdn_out": 0, "full_attn": 0, "shared_mlp": 0, "moe_down": 0}

    for idx, (_s_idx, t) in enumerate(all_entries, 1):
        name = t.name
        has_lora = name in lora_map
        ablit_spec = get_qwen4_tensor_abliteration_spec(name, ablit_recipe) if ablit_recipe is not None else None

        if has_lora or ablit_spec is not None:
            assert t.tensor_type == gguf.GGMLQuantizationType.BF16, f"Expected BF16 for {name}, got {t.tensor_type}"
            ggml_shape = tuple(int(x) for x in t.shape)
            np_shape = tuple(reversed(ggml_shape))  # 2D: (out, in); 3D MoE: (E, D, M)
            raw_u16 = np.frombuffer(t.data.view(np.uint8).tobytes(), dtype=np.int16).reshape(np_shape).copy()
            w_f32 = torch.from_numpy(raw_u16).view(torch.bfloat16).float()

            if has_lora:
                assert w_f32.ndim == 2, f"LoRA merge expects 2D tensor for {name}, got {tuple(w_f32.shape)}"
                for a_t, b_t, eff, row_off in lora_map[name]:
                    rows = int(b_t.shape[0])
                    w_f32[row_off : row_off + rows].addmm_(b_t, a_t, beta=1.0, alpha=eff)
                n_lora_merged += 1

            if ablit_spec is not None:
                if has_lora and round_bf16_after_lora:
                    w_f32 = w_f32.to(torch.bfloat16).float()
                u_l, lam, norm_mode, expert_ids = ablit_spec
                if w_f32.ndim == 2:
                    w_f32 = apply_abliteration_weight(w_f32, u_l, lam, norm_mode=norm_mode)
                    n_ablit_2d += 1
                elif w_f32.ndim == 3:
                    assert expert_ids is not None
                    exp_scales = get_qwen4_tensor_abliteration_expert_scales(name, ablit_recipe, expert_ids)
                    apply_abliteration_moe_3d(
                        w_f32, u_l, lam, expert_ids=expert_ids, norm_mode=norm_mode, inplace=True, expert_scales=exp_scales,
                    )
                    n_ablit_3d_tensors += 1
                    n_ablit_3d_slices += len(expert_ids)
                else:
                    raise RuntimeError(f"Unexpected rank {w_f32.ndim} for abliteration target {name}")
                cls = classify_qwen4_target_tensor(name)
                if cls is not None:
                    group_counts[cls[1]] = group_counts.get(cls[1], 0) + 1

            out_bytes = w_f32.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint8)
            writer.write_tensor_data(out_bytes)
        else:
            writer.write_tensor_data(t.data.view(np.uint8))

        if idx % 150 == 0 or idx == len(all_entries):
            print(
                f"  streamed {idx}/{len(all_entries)} core tensors "
                f"(lora={n_lora_merged}, ablit_2d={n_ablit_2d}, ablit_3d={n_ablit_3d_tensors}[{n_ablit_3d_slices} slices], "
                f"{time.perf_counter() - t0:.1f}s)...",
                flush=True,
            )

    writer.close()
    for rd in readers:
        _close_gguf_reader(rd)
    assert n_lora_merged == len(lora_map), f"Merged {n_lora_merged} != expected {len(lora_map)} GDN LoRA tensors"
    if ablit_recipe is not None and (n_ablit_2d + n_ablit_3d_tensors) == 0:
        raise RuntimeError(f"Abliteration recipe {abliterate_recipe_path} matched 0 tensors in {src_shards}")

    stats = {
        "dst_core_bf16": str(dst_core_bf16),
        "arch": arch,
        "core_tensors": len(all_entries),
        "skipped_ple_tensors": skipped_ple,
        "lora_merged_tensors": n_lora_merged,
        "ablit_2d_tensors": n_ablit_2d,
        "ablit_3d_tensors": n_ablit_3d_tensors,
        "ablit_3d_expert_slices": n_ablit_3d_slices,
        "ablit_group_counts": group_counts,
        "size_gib": round(dst_core_bf16.stat().st_size / (1024 ** 3), 3),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"[Merge] DONE -> {dst_core_bf16.name} ({stats['size_gib']:.3f} GiB) in {stats['wall_sec']}s", flush=True)
    return stats


def build_quantize_qwen4_cmd(
    bf16_core_path: Path,
    out_core_gguf: Path,
    imatrix_path: Path,
    target_size: str = "13.2g",
    hc_type: str = "Q8_0",
    ssm_type: str = "Q8_0",
    attn_type: str = "Q6_K",
    shexp_type: str = "Q6_K",
    router_type: str = "Q8_0",
    ple_proj_type: str = "Q8_0",
    output_type: str = "Q6_K",
    embd_type: str = "Q5_K",
    ple_table_type: str = "Q4_0",
    include_ple_table: bool = False,
    target_exclude: str = DEFAULT_TARGET_EXCLUDE,
    state_file: str = "",
    dp_template_gguf: Optional[Path] = None,
    profile: str = "dp",
    threads: int = 24,
    llama_dir: Path = _DEFAULT_LLAMA_DIR,
) -> List[str]:
    """Construct exact `llama-quantize` CLI (`dp`, `dp_template_gguf`, `cnif-13g`, or `cnif-13.8g`).

    When `profile in ("cnif-13g", "cnif-13.8g")`, applies the CNIF-optimal Unsloth-grade backbone
    + active-MoE allocation directly with full `imatrix_unsloth.gguf` (`~3-5 min` on CPU, `0 IQ2_XS`,
    unused `blk.40` MTP at `Q2_K`/`Q4_K` freeing `+180 MiB` for active `blk.0..39` MoE!).
    """
    _, quant_exe = default_quant_exe(llama_dir)
    prof = str(profile or "dp").strip().lower()
    if prof in ("cnif-13g", "cnif-13.8g"):
        cnif_flags, prof_out_type, prof_embd_type = build_cnif_profile_flags(prof)
        flags: List[str] = [
            "--imatrix", str(imatrix_path),
            *cnif_flags,
            "--output-tensor-type", prof_out_type,
            "--token-embedding-type", prof_embd_type,
        ]
        if include_ple_table:
            flags.extend(["--tensor-type", f"per_layer_token_embd\\.weight={ple_table_type}"])
        return [quant_exe, *flags, str(bf16_core_path), str(out_core_gguf), "IQ2_S", str(threads)]

    flags = [
        "--imatrix", str(imatrix_path),
        "--tensor-type", f"(?:hc_(?:attn|ffn|head)_(?:down_inject|down|up)|output_hc_(?:down|up))\\.weight={hc_type}",
        "--tensor-type", f"\\.ssm_(?:out|beta_alpha)\\.weight={ssm_type}",
        "--tensor-type", f"\\.attn_(?:q|k|v|output|qkv_gate)\\.weight={attn_type}",
        "--tensor-type", f"\\.indexer\\.[qk]_proj\\.weight={hc_type}",
        "--tensor-type", f"\\.ffn_(?:down|gate|up)_shexp\\.weight={shexp_type}",
        "--tensor-type", f"\\.ffn_gate_inp\\.weight={router_type}",
        "--tensor-type", f"\\.ple_(?:key|value)\\.weight={ple_proj_type}",
        "--tensor-type", r"\.ple_conv1d\.weight=BF16",
        "--output-tensor-type", output_type,
        "--token-embedding-type", embd_type,
    ]
    if include_ple_table:
        flags.extend(["--tensor-type", f"per_layer_token_embd\\.weight={ple_table_type}"])
    if dp_template_gguf is not None:
        rd_tpl = gguf.GGUFReader(str(dp_template_gguf), mode="r")
        n_replayed = 0
        for t in rd_tpl.tensors:
            if re.search(r"(?:\.ffn_(?:down|gate|up)_exps|\.nextn\.eh_proj)\.weight$", t.name):
                flags.extend(["--tensor-type", f"^{re.escape(t.name)}$={t.tensor_type.name}"])
                n_replayed += 1
        _close_gguf_reader(rd_tpl)
        if n_replayed == 0:
            raise RuntimeError(f"dp_template_gguf {dp_template_gguf} matched 0 routed-expert/eh_proj tensors")
        return [quant_exe, *flags, str(bf16_core_path), str(out_core_gguf), "IQ2_S", str(threads)]

    flags.extend(["--target-size", target_size])
    if target_exclude:
        flags.extend(["--target-exclude", target_exclude])
    if state_file:
        flags.extend(["--state-file", state_file])
    return [quant_exe, *flags, str(bf16_core_path), str(out_core_gguf), "AUTO", str(threads)]


def quantize_qwen4_dp(
    bf16_core_path: Path,
    out_core_gguf: Path,
    imatrix_path: Path,
    llama_dir: Path = _DEFAULT_LLAMA_DIR,
    **kwargs: Any,
) -> None:
    if not imatrix_path.exists():
        raise FileNotFoundError(f"Imatrix not found: {imatrix_path}")
    srv_dir, _ = default_quant_exe(llama_dir)
    cmd = build_quantize_qwen4_cmd(bf16_core_path, out_core_gguf, imatrix_path, llama_dir=llama_dir, **kwargs)
    env = os.environ.copy()
    env["PATH"] = str(srv_dir) + os.pathsep + env.get("PATH", "")
    out_core_gguf.parent.mkdir(parents=True, exist_ok=True)
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    print(f"[Quant] DONE -> {out_core_gguf.name} ({out_core_gguf.stat().st_size / 1024**3:.3f} GiB) in {(time.perf_counter()-t0)/60:.1f}m", flush=True)


def pair_core_with_ple_shard(
    quant_core_gguf: Path,
    ple_q4_shard: Path,
    out_dir: Path,
    model_prefix: str,
) -> Tuple[Path, Path]:
    """Pair a quantized core GGUF (`~13 GiB`) with an untouched `10.73 GiB` `PLE-Q4` shard as 2-shard GGUF.

    Writes:
      - `<out_dir>/<model_prefix>-00001-of-00002.gguf` (core tensors + `split.no=0, split.count=2`)
      - `<out_dir>/<model_prefix>-00002-of-00002.gguf` (hardlinked/copied PLE-Q4 shard; ZERO re-quantization!)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    shard1_out = out_dir / f"{model_prefix}-00001-of-00002.gguf"
    shard2_out = out_dir / f"{model_prefix}-00002-of-00002.gguf"

    rd_core = gguf.GGUFReader(str(quant_core_gguf), mode="r")
    rd_ple = gguf.GGUFReader(str(ple_q4_shard), mode="r")
    total_tensors = len(rd_core.tensors) + len(rd_ple.tensors)
    arch = _read_gguf_string(rd_core, "general.architecture", "qwen4exp")

    # Stream core into Shard 1 with exact `split.*` metadata
    w1 = gguf.GGUFWriter(str(shard1_out), arch=arch)
    _copy_all_kv(rd_core, w1, skip_keys=_SPLIT_KV_KEYS)
    w1.add_uint16("split.no", 0)
    w1.add_uint16("split.count", 2)
    w1.add_int32("split.tensors.count", int(total_tensors))
    for t in rd_core.tensors:
        # `gguf_writer.add_tensor_info` applies `quant_shape_from_byte_shape` whenever `tensor_dtype == np.uint8`,
        # so quantized/BF16 tensors MUST pass their byte-level `t.data.shape` (whereas F32/F16 already match).
        w1.add_tensor_info(t.name, tuple(int(x) for x in t.data.shape), t.data.dtype, t.data.nbytes, raw_dtype=t.tensor_type)
    w1.write_header_to_file()
    w1.write_kv_data_to_file()
    w1.write_ti_data_to_file()
    for t in rd_core.tensors:
        w1.write_tensor_data(t.data.view(np.uint8))
    w1.close()

    # Check if PLE-Q4 shard already has matching split KV (`split.no=1, split.count=2, split.tensors.count=total_tensors`)
    ple_tc = int(rd_ple.fields["split.tensors.count"].contents()) if "split.tensors.count" in rd_ple.fields else -1
    ple_no = int(rd_ple.fields["split.no"].contents()) if "split.no" in rd_ple.fields else -1
    ple_cnt = int(rd_ple.fields["split.count"].contents()) if "split.count" in rd_ple.fields else -1
    if shard2_out.exists():
        shard2_out.unlink()
    if (ple_no, ple_cnt, ple_tc) == (1, 2, total_tensors):
        try:
            os.link(ple_q4_shard, shard2_out)
            link_mode = "0-byte hardlink"
        except OSError:
            shutil.copy2(ple_q4_shard, shard2_out)
            link_mode = "verbatim copy"
    else:
        w2 = gguf.GGUFWriter(str(shard2_out), arch=arch)
        w2.kv_data[0].pop("general.architecture", None)
        w2.add_uint16("split.no", 1)
        w2.add_uint16("split.count", 2)
        w2.add_int32("split.tensors.count", int(total_tensors))
        for t in rd_ple.tensors:
            w2.add_tensor_info(t.name, tuple(int(x) for x in t.data.shape), t.data.dtype, t.data.nbytes, raw_dtype=t.tensor_type)
        w2.write_header_to_file()
        w2.write_kv_data_to_file()
        w2.write_ti_data_to_file()
        for t in rd_ple.tensors:
            w2.write_tensor_data(t.data.view(np.uint8))
        w2.close()
        link_mode = "re-headered copy"

    _close_gguf_reader(rd_core)
    _close_gguf_reader(rd_ple)
    print(
        f"[Split-Pair] Paired {shard1_out.name} ({shard1_out.stat().st_size/1024**3:.2f} GiB) + "
        f"{shard2_out.name} ({shard2_out.stat().st_size/1024**3:.2f} GiB, {link_mode}, total={total_tensors} tensors)",
        flush=True,
    )
    return shard1_out, shard2_out


def verify_qwen4_gguf(
    gguf_path: Path,
    forbid_iq1: bool = True,
    forbid_iq2_xs: bool = True,
    require_hc_high_prec: bool = True,
) -> Dict[str, Any]:
    """Verify `qwen4exp` GGUF header, zero IQ1/IQ2_XS collapse, and active `blk.0..39` `hc_*` precision."""
    rd = gguf.GGUFReader(str(gguf_path), mode="r")
    arch = _read_gguf_string(rd, "general.architecture", "")
    type_counts = dict(Counter(t.tensor_type.name for t in rd.tensors))
    iq1_bad = [t.name for t in rd.tensors if t.tensor_type.name in ("IQ1_S", "IQ1_M", "Q1_0")]
    iq2xs_bad = [t.name for t in rd.tensors if t.tensor_type.name in ("IQ2_XXS", "IQ2_XS")]
    hc_bad = []
    for t in rd.tensors:
        # Exempt unused NextN/MTP `blk.40` (deliberately Q4_K to free +180 MiB for active MoE!)
        if t.name.startswith("blk.40."):
            continue
        if ".hc_" in t.name or t.name.startswith("hc_") or t.name.startswith("output_hc_"):
            allowed = ("F32", "F16", "BF16", "Q8_0", "Q6_K") if t.name.endswith("_up.weight") else ("F32", "F16", "BF16", "Q8_0")
            if t.tensor_type.name not in allowed:
                hc_bad.append(f"{t.name}={t.tensor_type.name}")
    info = {
        "file": str(gguf_path),
        "arch": arch,
        "size_gib": round(gguf_path.stat().st_size / (1024 ** 3), 3),
        "tensor_count": len(rd.tensors),
        "tensor_types": type_counts,
        "iq1_violations": iq1_bad[:5],
        "iq2_xs_violations": iq2xs_bad[:5],
        "hc_low_prec_violations": hc_bad[:5],
    }
    _close_gguf_reader(rd)
    print(f"[VERIFY] {gguf_path.name}: arch={arch} | {info['size_gib']:.3f} GiB | tensors={len(rd.tensors)} | types={type_counts}", flush=True)
    if arch != "qwen4exp":
        raise RuntimeError(f"Expected arch='qwen4exp', got {arch!r}")
    if forbid_iq1 and iq1_bad:
        raise RuntimeError(f"Found {len(iq1_bad)} IQ1 tensors in {gguf_path.name}: {iq1_bad[:4]}")
    if forbid_iq2_xs and iq2xs_bad:
        raise RuntimeError(f"Found {len(iq2xs_bad)} IQ2_XXS/IQ2_XS tensors in {gguf_path.name}: {iq2xs_bad[:4]}")
    if require_hc_high_prec and hc_bad:
        raise RuntimeError(f"Found {len(hc_bad)} under-quantized active hc_* tensors: {hc_bad[:4]}")
    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B <2 GB RAM Streaming BF16 Merge + Custom 16 GB DP/CNIF Quantizer")
    ap.add_argument("--bf16-shards", type=Path, nargs="+", required=True, help="Core BF16 GGUF shard(s) (e.g. BF16-00001 & BF16-00002)")
    ap.add_argument("--work-dir", type=Path, default=Path("./work_qwen4"))
    ap.add_argument("--out-dir", type=Path, default=Path("./out_qwen4"))
    ap.add_argument("--model-prefix", type=str, default="Qwen4-35B-A3B-GDN-RCO-Abliterated-DP-13.2GiB")
    ap.add_argument("--gdn-lora", type=Path, default=None, help="Optional Phase-1 Qwen4 GDN LoRA (.gguf or PEFT dir)")
    ap.add_argument("--gdn-scale", type=float, default=1.0)
    ap.add_argument("--abliterate-recipe", type=Path, default=None, help="Optional qwen4_abliteration_recipe.pt")
    ap.add_argument("--imatrix", type=Path, default=None, help="Importance matrix GGUF (use full imatrix_unsloth.gguf with .in_sum+.stats!)")
    ap.add_argument("--ple-q4-shard", type=Path, default=None, help="Existing untouched 10.73 GiB PLE-Q4 shard to pair as 00002-of-00002")
    ap.add_argument("--profile", type=str, choices=["dp", "cnif-13g", "cnif-13.8g"], default="dp", help="Quantization profile: dp (--target-size), cnif-13g (13.06 GiB matched), or cnif-13.8g (13.81 GiB RTX 5080 flagship)")
    ap.add_argument("--target-size", type=str, default="13.2g", help="Core VRAM target size for --profile dp (e.g. 12.8g, 13.2g, 13.8g)")
    ap.add_argument("--hc-type", type=str, default="Q8_0")
    ap.add_argument("--ssm-type", type=str, default="Q8_0")
    ap.add_argument("--attn-type", type=str, default="Q6_K")
    ap.add_argument("--shexp-type", type=str, default="Q6_K")
    ap.add_argument("--target-exclude", type=str, default=DEFAULT_TARGET_EXCLUDE)
    ap.add_argument("--state-file", type=str, default="")
    ap.add_argument("--dp-template-gguf", type=Path, default=None, help="Optional already-DP-solved core GGUF whose routed-expert types to replay verbatim (~2m, valid when all modified weights are pinned)")
    ap.add_argument("--threads", type=int, default=4, help="llama-quantize worker threads (use 16 for cnif-* / dp-template; keep <=4-6 on 64GB Windows for --profile dp)")
    ap.add_argument("--llama-dir", type=Path, default=_DEFAULT_LLAMA_DIR)
    ap.add_argument("--bf16-only", action="store_true")
    ap.add_argument("--keep-bf16", action="store_true")
    ap.add_argument("--skip-merge-if-exists", action="store_true", help="Reuse existing merged core-BF16.gguf in work-dir if already present")
    args = ap.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    merged_bf16 = args.work_dir / f"{args.model_prefix}-core-BF16.gguf"

    if args.skip_merge_if_exists and merged_bf16.exists() and merged_bf16.stat().st_size > 1_000_000_000:
        print(
            f"[Merge] Reusing existing {merged_bf16.name} ({merged_bf16.stat().st_size / 1024**3:.3f} GiB)",
            flush=True,
        )
    else:
        merge_qwen4_bf16_shards(
            src_shards=args.bf16_shards,
            dst_core_bf16=merged_bf16,
            gdn_lora_path=args.gdn_lora,
            gdn_scale=args.gdn_scale,
            abliterate_recipe_path=args.abliterate_recipe,
            skip_ple=True,
        )
    if args.bf16_only:
        verify_qwen4_gguf(merged_bf16, forbid_iq1=True, forbid_iq2_xs=True, require_hc_high_prec=True)
        return 0

    if args.imatrix is None:
        raise ValueError("--imatrix is required unless --bf16-only is set")

    quant_core = args.work_dir / f"{args.model_prefix}-core-quant.gguf"
    quantize_qwen4_dp(
        bf16_core_path=merged_bf16,
        out_core_gguf=quant_core,
        imatrix_path=args.imatrix,
        target_size=args.target_size,
        hc_type=args.hc_type,
        ssm_type=args.ssm_type,
        attn_type=args.attn_type,
        shexp_type=args.shexp_type,
        target_exclude=args.target_exclude,
        state_file=args.state_file,
        dp_template_gguf=args.dp_template_gguf,
        profile=args.profile,
        threads=args.threads,
        llama_dir=args.llama_dir,
    )
    verify_qwen4_gguf(quant_core, forbid_iq1=True, forbid_iq2_xs=True, require_hc_high_prec=True)

    if args.ple_q4_shard is not None:
        pair_core_with_ple_shard(quant_core, args.ple_q4_shard, args.out_dir, args.model_prefix)
        quant_core.unlink(missing_ok=True)
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(quant_core), str(args.out_dir / f"{args.model_prefix}.gguf"))

    if not args.keep_bf16:
        merged_bf16.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
