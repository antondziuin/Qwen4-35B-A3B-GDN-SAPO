#!/usr/bin/env python3
"""
Standalone Bit-Exact Applicator for Qwen4-35B-A3B Variant C `edit_basis.safetensors` (~650 KB).

Allows any BF16 / vLLM / Basalt / Hugging Face user to reproduce the exact Variant C
abliterated Qwen4-35B-A3B weights bit-for-bit (`max_abs_diff == 0.0`) from the tiny
pickle-free `edit_basis.safetensors` artifact (or `.pt` recipe) in seconds:
  - Streams Hugging Face `.safetensors` shards one shard at a time (hardlinking or copying
    untouched shards such as the `38.15 GiB` PLE shard with ZERO RAM overhead!).
  - Supports `--freeze-shared-expert` (`w_shared_mlp == 0.0` -> `shared_expert` 100% untouched),
    `--expert-weight-mode affinity_gamma` (smooth `(affinity/max_affinity)^gamma` scaling across
    top-`K_e` routed experts while keeping the remaining `256 - K_e` experts strictly `0.0`),
    and exact `col_norm` / `row_norm` / `none` projection in FP32 -> original dtype (`bfloat16`).
  - Also exposes Python APIs (`apply_edit_basis_to_state_dict`, `apply_edit_basis_to_module`,
    `apply_edit_basis_to_hf_dir`) for direct vLLM / PyTorch integration and testing.

Usage:
    python apply_edit_basis.py \
        --src-dir /path/to/Qwen4-35B-A3B \
        --edit-basis /path/to/edit_basis.safetensors \
        --dst-dir /path/to/Qwen4-35B-A3B-Abliterated \
        --hardlink-untouched
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen4_abliteration_math import (  # noqa: E402
    apply_abliteration_moe_3d,
    apply_abliteration_weight,
    classify_qwen4_target_tensor,
    get_qwen4_tensor_abliteration_expert_scales,
    get_qwen4_tensor_abliteration_spec,
    load_qwen4_abliteration_recipe,
)


def apply_edit_basis_to_tensor(
    tensor_name: str,
    tensor: torch.Tensor,
    recipe: Dict[str, Any],
) -> Tuple[torch.Tensor, bool, int]:
    """Apply a loaded Variant C `edit_basis` / recipe to a single named tensor.

    Returns:
        `(out_tensor, modified, n_expert_slices_modified)` where `out_tensor` is bit-identical
        to `tensor` when `modified=False`.
    """
    spec = get_qwen4_tensor_abliteration_spec(tensor_name, recipe)
    if spec is None:
        return tensor, False, 0

    u_l, lam, norm_mode, expert_ids = spec
    if tensor.ndim == 2:
        out = apply_abliteration_weight(tensor, u_l, lam, norm_mode=norm_mode)
        return out, True, 0
    if tensor.ndim == 3:
        assert expert_ids is not None
        exp_scales = get_qwen4_tensor_abliteration_expert_scales(tensor_name, recipe, expert_ids)
        if exp_scales is not None:
            n_active = sum(1 for sc in exp_scales if abs(float(lam) * float(sc)) >= 1e-12)
        else:
            n_active = len(set(int(e) for e in expert_ids))
        if n_active == 0:
            return tensor, False, 0
        out = apply_abliteration_moe_3d(
            tensor,
            u_l,
            lam,
            expert_ids=expert_ids,
            norm_mode=norm_mode,
            inplace=False,
            expert_scales=exp_scales,
        )
        return out, True, n_active
    raise RuntimeError(f"Unexpected tensor rank {tensor.ndim} for Variant C target {tensor_name!r}")


def apply_edit_basis_to_state_dict(
    state_dict: Dict[str, torch.Tensor],
    edit_basis_or_recipe: Any,
    *,
    inplace: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Apply `edit_basis.safetensors` (or `.pt` / loaded recipe dict) to a PyTorch `state_dict`."""
    recipe = (
        edit_basis_or_recipe
        if isinstance(edit_basis_or_recipe, dict)
        else load_qwen4_abliteration_recipe(Path(edit_basis_or_recipe))
    )
    out_sd: Dict[str, torch.Tensor] = state_dict if inplace else {}
    n_2d = 0
    n_3d = 0
    n_slices = 0
    group_counts: Dict[str, int] = {"gdn_out": 0, "full_attn": 0, "shared_mlp": 0, "moe_down": 0}

    for name, ten in state_dict.items():
        new_t, modified, n_sl = apply_edit_basis_to_tensor(name, ten, recipe)
        out_sd[name] = new_t if modified else (ten if inplace else ten.clone())
        if modified:
            if new_t.ndim == 2:
                n_2d += 1
            elif new_t.ndim == 3:
                n_3d += 1
                n_slices += n_sl
            cls = classify_qwen4_target_tensor(name)
            if cls is not None:
                group_counts[cls[1]] = group_counts.get(cls[1], 0) + 1

    stats = {
        "modified_2d_tensors": n_2d,
        "modified_3d_tensors": n_3d,
        "modified_3d_expert_slices": n_slices,
        "group_counts": group_counts,
        "norm_mode": recipe.get("norm_mode"),
        "expert_weight_mode": recipe.get("expert_weight_mode", "uniform"),
    }
    return out_sd, stats


@torch.no_grad()
def apply_edit_basis_to_module(
    model: nn.Module,
    edit_basis_or_recipe: Any,
) -> Dict[str, Any]:
    """Apply `edit_basis.safetensors` directly in-place to an in-memory PyTorch `nn.Module`."""
    recipe = (
        edit_basis_or_recipe
        if isinstance(edit_basis_or_recipe, dict)
        else load_qwen4_abliteration_recipe(Path(edit_basis_or_recipe))
    )
    n_2d = 0
    n_3d = 0
    n_slices = 0
    group_counts: Dict[str, int] = {"gdn_out": 0, "full_attn": 0, "shared_mlp": 0, "moe_down": 0}

    for name, param in model.named_parameters():
        new_t, modified, n_sl = apply_edit_basis_to_tensor(name, param.data, recipe)
        if modified:
            param.data.copy_(new_t.to(device=param.device, dtype=param.dtype))
            if param.ndim == 2:
                n_2d += 1
            elif param.ndim == 3:
                n_3d += 1
                n_slices += n_sl
            cls = classify_qwen4_target_tensor(name)
            if cls is not None:
                group_counts[cls[1]] = group_counts.get(cls[1], 0) + 1

    return {
        "modified_2d_tensors": n_2d,
        "modified_3d_tensors": n_3d,
        "modified_3d_expert_slices": n_slices,
        "group_counts": group_counts,
        "norm_mode": recipe.get("norm_mode"),
        "expert_weight_mode": recipe.get("expert_weight_mode", "uniform"),
    }


def _link_or_copy(src: Path, dst: Path, hardlink: bool) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if hardlink:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def apply_edit_basis_to_hf_dir(
    src_dir: Path,
    edit_basis_path: Path,
    dst_dir: Path,
    *,
    hardlink_untouched: bool = True,
    num_threads: int = 16,
) -> Dict[str, Any]:
    """Stream a Hugging Face safetensors directory, modifying ONLY shards containing Variant C targets.

    Untouched shards (including the `38.15 GiB` PLE shard, vision encoder, router, embeddings)
    are hardlinked (or copied) directly with ZERO tensor deserialization!
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    torch.set_num_threads(max(1, int(num_threads)))

    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    edit_basis_path = Path(edit_basis_path)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source HF directory not found: {src_dir}")
    if not edit_basis_path.is_file():
        raise FileNotFoundError(f"Edit basis / recipe not found: {edit_basis_path}")

    recipe = load_qwen4_abliteration_recipe(edit_basis_path)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Discover safetensors shards (sharded index or single model.safetensors)
    index_path = src_dir / "model.safetensors.index.json"
    shard_files: List[Path] = []
    if index_path.is_file():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = idx_data.get("weight_map") or {}
        shard_names = sorted(set(weight_map.values()))
        shard_files = [src_dir / s for s in shard_names]
    else:
        shard_files = sorted(src_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors weight shards found in {src_dir}")
    shard_set = {p.name for p in shard_files}

    # Copy all non-weight files (config.json, tokenizer*, model.safetensors.index.json, etc.)
    copied_aux = 0
    for item in sorted(src_dir.iterdir()):
        if item.name in shard_set:
            continue
        dst_item = dst_dir / item.name
        if item.is_dir():
            if dst_item.exists():
                shutil.rmtree(dst_item)
            shutil.copytree(item, dst_item)
        else:
            shutil.copy2(item, dst_item)
        copied_aux += 1

    # Also copy the compact `edit_basis.safetensors` alongside the reconstructed HF checkpoint
    if edit_basis_path.suffix.lower() == ".safetensors":
        shutil.copy2(edit_basis_path, dst_dir / "edit_basis.safetensors")

    n_shards_modified = 0
    n_shards_untouched = 0
    total_2d = 0
    total_3d = 0
    total_slices = 0
    group_counts: Dict[str, int] = {"gdn_out": 0, "full_attn": 0, "shared_mlp": 0, "moe_down": 0}

    for s_idx, sp in enumerate(shard_files, 1):
        dst_sp = dst_dir / sp.name
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            meta = dict(f.metadata() or {})
            target_keys = [k for k in keys if get_qwen4_tensor_abliteration_spec(k, recipe) is not None]

            if not target_keys:
                mode_used = _link_or_copy(sp, dst_sp, hardlink=hardlink_untouched)
                n_shards_untouched += 1
                print(
                    f"  [{s_idx}/{len(shard_files)}] {sp.name}: 0 targets -> {mode_used} untouched",
                    flush=True,
                )
                continue

            out_tensors: Dict[str, torch.Tensor] = {}
            shard_mod_count = 0
            for k in keys:
                ten = f.get_tensor(k)
                new_t, modified, n_sl = apply_edit_basis_to_tensor(k, ten, recipe)
                out_tensors[k] = new_t.contiguous()
                if modified:
                    shard_mod_count += 1
                    if new_t.ndim == 2:
                        total_2d += 1
                    elif new_t.ndim == 3:
                        total_3d += 1
                        total_slices += n_sl
                    cls = classify_qwen4_target_tensor(k)
                    if cls is not None:
                        group_counts[cls[1]] = group_counts.get(cls[1], 0) + 1

        tmp_dst = dst_sp.with_suffix(dst_sp.suffix + ".tmp")
        save_file(out_tensors, str(tmp_dst), metadata=meta if meta else None)
        os.replace(tmp_dst, dst_sp)
        n_shards_modified += 1
        print(
            f"  [{s_idx}/{len(shard_files)}] {sp.name}: modified {shard_mod_count}/{len(keys)} tensors",
            flush=True,
        )

    if (total_2d + total_3d) == 0:
        raise RuntimeError(f"Edit basis {edit_basis_path} matched 0 tensors in {src_dir}")

    summary = {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "edit_basis": str(edit_basis_path),
        "norm_mode": recipe.get("norm_mode"),
        "expert_weight_mode": recipe.get("expert_weight_mode", "uniform"),
        "shards_total": len(shard_files),
        "shards_modified": n_shards_modified,
        "shards_untouched": n_shards_untouched,
        "aux_files_copied": copied_aux,
        "modified_2d_tensors": total_2d,
        "modified_3d_tensors": total_3d,
        "modified_3d_expert_slices": total_slices,
        "group_counts": group_counts,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    (dst_dir / "edit_basis_apply_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ApplyEditBasis] DONE -> {dst_dir} "
        f"(2D={total_2d}, 3D={total_3d}[{total_slices} slices], groups={group_counts}) in {summary['wall_sec']}s",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Apply Qwen4 Variant C edit_basis.safetensors to a BF16 HF safetensors model")
    ap.add_argument("--src-dir", type=Path, required=True, help="Source Hugging Face model directory (.safetensors)")
    ap.add_argument("--edit-basis", type=Path, required=True, help="Path to edit_basis.safetensors (or recipe .pt)")
    ap.add_argument("--dst-dir", type=Path, required=True, help="Destination directory for reconstructed abliterated model")
    ap.add_argument(
        "--hardlink-untouched",
        dest="hardlink_untouched",
        action="store_true",
        default=True,
        help="Hardlink untouched shards (e.g. 38 GiB PLE) when on same filesystem (default ON)",
    )
    ap.add_argument(
        "--copy-untouched",
        dest="hardlink_untouched",
        action="store_false",
        help="Copy untouched shards instead of hardlinking",
    )
    ap.add_argument("--threads", type=int, default=16)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    apply_edit_basis_to_hf_dir(
        src_dir=args.src_dir,
        edit_basis_path=args.edit_basis,
        dst_dir=args.dst_dir,
        hardlink_untouched=args.hardlink_untouched,
        num_threads=args.threads,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
