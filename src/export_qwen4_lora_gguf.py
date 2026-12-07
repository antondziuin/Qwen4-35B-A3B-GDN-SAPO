#!/usr/bin/env python3
"""
Zero-Repacking Qwen4-35B-A3B (`qwen4exp`) GDN-Only PEFT LoRA -> GGUF Exporter.

Why stock `llama.cpp/convert_lora_to_gguf.py` cannot convert Qwen4 GDN LoRAs:
  1. `conversion/qwen4exp.py` registers `Qwen4ExpForConditionalGeneration`, whereas
     `Qwen/Qwen4-35B-A3B/config.json` uses `Qwen4MoeForConditionalGeneration`.
  2. `conversion/qwen.py` (`_merge_shared_input`) skips merging for LoRAs
     (`hasattr(data, "get_lora_A_B")`), emitting unmerged `attn_qkv`/`attn_gate` and
     `ssm_beta`/`ssm_alpha`, while shipping Unsloth `UD-IQ2_M` & `Q8_0` GGUFs store
     MERGED `blk.{i}.attn_qkv_gate.weight` (`[2048, 12288]`) and
     `blk.{i}.ssm_beta_alpha.weight` (`[2048, 64]`, order `[beta | alpha]`).
  3. `convert_lora_to_gguf.py` raises `NotImplementedError` on `torch.cat` when two
     independent LoRAs have distinct `lora_A` matrices.

Exact mathematical solution implemented here (0 base GGUF repacking, bit-exact with
`qwen4exp.cpp` + `llama-adapter.cpp` + `llama-adapter.h`):
  - Reorder V heads from HF grouped order `[num_k_heads, num_v_per_k, head_dim]` to
    GGML tiled order `[num_v_per_k, num_k_heads, head_dim]` on all 5 GDN projections
    (`in_proj_qkv` V-slice rows, `in_proj_z` rows, `in_proj_b`/`in_proj_a` rows,
    and `out_proj` `lora_A` columns).
  - Fuse independent LoRA pairs `(A1, B1)` (rank r1) & `(A2, B2)` (rank r2) into one
    exact block-diagonal rank-(r1+r2) LoRA targeting the merged GGUF tensor:
        A_blk = cat([A1, A2], dim=0)                              # [r1+r2, d_in]
        B_blk = block_diag(((r1+r2)/r1) * B1, ((r1+r2)/r2) * B2)  # [d1+d2, r1+r2]
    Since `llama-adapter.h` applies `scale = adapter.alpha / b->ne[0] = alpha / (r1+r2)`,
    the scale compensation factor `(r1+r2)/r1` (= `2.0` when `r1 == r2 == r`) yields
    exact identity:
        (alpha / (r1+r2)) * B_blk @ A_blk @ x == [(alpha/r1)*B1@A1@x ; (alpha/r2)*B2@A2@x].
  - Keep `blk.{i}.ssm_out.weight` unfused at rank `r` (NO `2.0x` factor), with its
    `lora_A` columns permuted by the exact V-head permutation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

# Ensure local gguf-py is importable if system gguf is absent
_LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp"))
if (_LLAMA_CPP_DIR / "gguf-py").is_dir() and str(_LLAMA_CPP_DIR / "gguf-py") not in sys.path:
    sys.path.insert(0, str(_LLAMA_CPP_DIR / "gguf-py"))

import gguf  # noqa: E402

GDN_PROJS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
_PEFT_GDN_RE = re.compile(
    r"layers\.(\d+)\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    r"\.lora_(A|B)(?:\.[^.]+)?\.weight$"
)


def v_head_permutation(num_k_heads: int, num_v_heads: int, head_dim: int) -> torch.Tensor:
    """Return 1D LongTensor mapping HF grouped V-head order -> GGML tiled V-head order.

    Exact match to `llama.cpp/conversion/qwen.py::_LinearAttentionVReorderBase._reorder_v_heads`.
    """
    if num_k_heads <= 0 or num_v_heads <= 0 or head_dim <= 0:
        raise ValueError(f"Invalid GDN head dimensions: nk={num_k_heads}, nv={num_v_heads}, hd={head_dim}")
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")
    n = num_v_heads * head_dim
    if num_k_heads == num_v_heads:
        return torch.arange(n, dtype=torch.long)
    num_v_per_k = num_v_heads // num_k_heads
    return (
        torch.arange(n, dtype=torch.long)
        .reshape(num_k_heads, num_v_per_k, head_dim)
        .permute(1, 0, 2)
        .contiguous()
        .reshape(n)
    )


def fuse_lora_pair_block_diag(
    a1: torch.Tensor,
    b1: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse two independent LoRAs `(a1, b1)` and `(a2, b2)` sharing input dim into one block-diagonal LoRA.

    Compensates for `llama-adapter.h`'s per-tensor `scale = alpha / rank` (`rank = r1 + r2`)
    by multiplying `b1` by `(r1 + r2) / r1` and `b2` by `(r1 + r2) / r2` (= `2.0` when `r1 == r2`).

    Shapes:
      a1: [r1, d_in], b1: [d1, r1]
      a2: [r2, d_in], b2: [d2, r2]
    Returns:
      a_blk: [r1 + r2, d_in] (float32)
      b_blk: [d1 + d2, r1 + r2] (float32)
    """
    a1_f = a1.detach().to(device="cpu", dtype=torch.float32).contiguous()
    b1_f = b1.detach().to(device="cpu", dtype=torch.float32).contiguous()
    a2_f = a2.detach().to(device="cpu", dtype=torch.float32).contiguous()
    b2_f = b2.detach().to(device="cpu", dtype=torch.float32).contiguous()

    if a1_f.ndim != 2 or b1_f.ndim != 2 or a2_f.ndim != 2 or b2_f.ndim != 2:
        raise ValueError(f"Expected 2D LoRA tensors, got {a1_f.shape}, {b1_f.shape}, {a2_f.shape}, {b2_f.shape}")
    r1, d_in1 = a1_f.shape
    d1, r1_b = b1_f.shape
    r2, d_in2 = a2_f.shape
    d2, r2_b = b2_f.shape
    if r1 != r1_b or r2 != r2_b:
        raise ValueError(f"Rank mismatch: A1={a1_f.shape}, B1={b1_f.shape}, A2={a2_f.shape}, B2={b2_f.shape}")
    if d_in1 != d_in2:
        raise ValueError(f"Input dim mismatch for shared-input fusion: {d_in1} vs {d_in2}")

    r_tot = r1 + r2
    a_blk = torch.cat([a1_f, a2_f], dim=0).contiguous()
    b_blk = torch.zeros((d1 + d2, r_tot), dtype=torch.float32)
    b_blk[:d1, :r1] = b1_f * (float(r_tot) / float(r1))
    b_blk[d1:, r1:] = b2_f * (float(r_tot) / float(r2))
    return a_blk, b_blk


def build_qwen4_gguf_lora_tensors(
    state_dict: Mapping[str, torch.Tensor],
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    merge_shared_inputs: bool = True,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Transform PEFT GDN LoRA state_dict -> dict of `gguf_base_tensor_name -> (lora_a, lora_b)` in FP32.

    Every tensor has V-heads reordered to GGML tiled order. When `merge_shared_inputs=True`
    (required for all shipping Unsloth `Qwen4-35B-A3B` GGUFs), emits 3 pairs per GDN layer:
      - `blk.{i}.attn_qkv_gate.weight`  (block-diag `[in_proj_qkv | in_proj_z]`, rank `2r`, `2x` B scale)
      - `blk.{i}.ssm_beta_alpha.weight` (block-diag `[in_proj_b | in_proj_a]`, rank `2r`, `2x` B scale)
      - `blk.{i}.ssm_out.weight`        (unfused `out_proj`, rank `r`, `A_out` columns reordered)
    """
    parsed: Dict[int, Dict[str, Dict[str, torch.Tensor]]] = {}
    unexpected: list[str] = []

    for key, tensor in state_dict.items():
        if ".base_layer." in key:
            continue
        m = _PEFT_GDN_RE.search(key)
        if not m:
            if "lora_" in key:
                unexpected.append(key)
            continue
        bid = int(m.group(1))
        proj = m.group(2)
        ab = m.group(3)  # "A" or "B"
        parsed.setdefault(bid, {}).setdefault(proj, {})[ab] = tensor

    if unexpected:
        raise ValueError(
            f"Refusing to export non-GDN or unsupported LoRA keys ({len(unexpected)}): {unexpected[:4]}"
        )
    if not parsed:
        raise ValueError("No Qwen4 GDN LoRA tensors found in state_dict.")

    qk_dim = 2 * num_k_heads * head_k_dim
    v_dim = num_v_heads * head_v_dim
    v_perm = v_head_permutation(num_k_heads, num_v_heads, head_v_dim)
    ab_perm = v_head_permutation(num_k_heads, num_v_heads, 1)

    out_pairs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for bid in sorted(parsed):
        layer_map = parsed[bid]
        for proj in GDN_PROJS:
            if proj not in layer_map or "A" not in layer_map[proj] or "B" not in layer_map[proj]:
                raise ValueError(f"Layer {bid} missing complete A/B LoRA pair for {proj}: keys={list(layer_map)}")

        # 1. in_proj_qkv: reorder ONLY the V rows [qk_dim : qk_dim + v_dim] of B
        a_qkv = layer_map["in_proj_qkv"]["A"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        b_qkv = layer_map["in_proj_qkv"]["B"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if b_qkv.shape[0] != qk_dim + v_dim:
            raise ValueError(
                f"Layer {bid} in_proj_qkv B rows={b_qkv.shape[0]}, expected qk_dim+v_dim={qk_dim + v_dim}"
            )
        b_qkv_reord = torch.cat([b_qkv[:qk_dim], b_qkv[qk_dim:][v_perm]], dim=0).contiguous()

        # 2. in_proj_z: reorder ALL rows [v_dim] of B
        a_z = layer_map["in_proj_z"]["A"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        b_z = layer_map["in_proj_z"]["B"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if b_z.shape[0] != v_dim:
            raise ValueError(f"Layer {bid} in_proj_z B rows={b_z.shape[0]}, expected v_dim={v_dim}")
        b_z_reord = b_z[v_perm].contiguous()

        # 3. in_proj_b & in_proj_a: reorder ALL rows [num_v_heads] of B (head_dim=1)
        a_b = layer_map["in_proj_b"]["A"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        b_b = layer_map["in_proj_b"]["B"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        a_a = layer_map["in_proj_a"]["A"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        b_a = layer_map["in_proj_a"]["B"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if b_b.shape[0] != num_v_heads or b_a.shape[0] != num_v_heads:
            raise ValueError(
                f"Layer {bid} in_proj_b/a B rows=({b_b.shape[0]}, {b_a.shape[0]}), expected {num_v_heads}"
            )
        b_b_reord = b_b[ab_perm].contiguous()
        b_a_reord = b_a[ab_perm].contiguous()

        # 4. out_proj: reorder ALL columns [v_dim] of A (input side); B unchanged
        a_out = layer_map["out_proj"]["A"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        b_out = layer_map["out_proj"]["B"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if a_out.shape[1] != v_dim:
            raise ValueError(f"Layer {bid} out_proj A cols={a_out.shape[1]}, expected v_dim={v_dim}")
        a_out_reord = a_out[:, v_perm].contiguous()

        if merge_shared_inputs:
            # Order strictly matches `qwen4exp.cpp` L280 & L285:
            #   attn_qkv_gate  = [attn_qkv | attn_gate]
            #   ssm_beta_alpha = [ssm_beta | ssm_alpha]  (beta FIRST, alpha SECOND!)
            out_pairs[f"blk.{bid}.attn_qkv_gate.weight"] = fuse_lora_pair_block_diag(
                a_qkv, b_qkv_reord, a_z, b_z_reord
            )
            out_pairs[f"blk.{bid}.ssm_beta_alpha.weight"] = fuse_lora_pair_block_diag(
                a_b, b_b_reord, a_a, b_a_reord
            )
        else:
            out_pairs[f"blk.{bid}.attn_qkv.weight"] = (a_qkv, b_qkv_reord)
            out_pairs[f"blk.{bid}.attn_gate.weight"] = (a_z, b_z_reord)
            out_pairs[f"blk.{bid}.ssm_beta.weight"] = (a_b, b_b_reord)
            out_pairs[f"blk.{bid}.ssm_alpha.weight"] = (a_a, b_a_reord)

        out_pairs[f"blk.{bid}.ssm_out.weight"] = (a_out_reord, b_out)

    return out_pairs


def _to_gguf_array(t: torch.Tensor, outtype: str) -> Tuple[np.ndarray, Optional[gguf.GGMLQuantizationType]]:
    t_cpu = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if outtype == "f32":
        return t_cpu.numpy(), gguf.GGMLQuantizationType.F32
    if outtype == "f16":
        return t_cpu.to(torch.float16).numpy(), gguf.GGMLQuantizationType.F16
    if outtype == "bf16":
        arr_u16 = t_cpu.to(torch.bfloat16).view(torch.uint16).numpy()
        return arr_u16, gguf.GGMLQuantizationType.BF16
    raise ValueError(f"Unsupported outtype={outtype!r}; expected one of 'f16', 'f32', 'bf16'")


def write_qwen4_lora_gguf(
    lora_pairs: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    out_gguf: Path,
    lora_alpha: float,
    outtype: str = "f16",
    arch: str = "qwen4exp",
) -> Path:
    """Write pre-transformed `(lora_a, lora_b)` pairs to an atomic GGUF v3 adapter file."""
    out_gguf = Path(out_gguf)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_gguf.with_suffix(".gguf.tmp")

    ftype_map = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
    }
    if outtype not in ftype_map:
        raise ValueError(f"Unsupported outtype={outtype!r}")

    writer = gguf.GGUFWriter(str(tmp_path), arch=arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(lora_alpha))
    writer.add_file_type(ftype_map[outtype])

    for base_name, (lora_a, lora_b) in lora_pairs.items():
        if not torch.isfinite(lora_a).all() or not torch.isfinite(lora_b).all():
            raise FloatingPointError(f"Non-finite LoRA tensor detected in {base_name}")
        arr_a, qtype_a = _to_gguf_array(lora_a, outtype)
        arr_b, qtype_b = _to_gguf_array(lora_b, outtype)
        writer.add_tensor(f"{base_name}.lora_a", arr_a, raw_dtype=qtype_a)
        writer.add_tensor(f"{base_name}.lora_b", arr_b, raw_dtype=qtype_b)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    tmp_path.replace(out_gguf)
    return out_gguf


def verify_qwen4_lora_gguf(
    lora_gguf: Path,
    base_gguf: Optional[Path] = None,
    expected_pairs: Optional[int] = None,
    expected_arch: str = "qwen4exp",
) -> Dict[str, Any]:
    """Read back a written GGUF LoRA and verify metadata, pair counts, finiteness, and exact base shapes."""
    lrd = gguf.GGUFReader(str(lora_gguf), mode="r")

    def _kv_val(key: str) -> Any:
        field = lrd.fields.get(key)
        if field is None:
            return None
        if len(field.parts) > 0 and len(field.data) > 0:
            part = field.parts[field.data[0]]
            if isinstance(part, np.ndarray):
                if part.dtype == np.uint8:
                    return bytes(part).decode("utf-8", errors="replace")
                if part.size == 1:
                    return part.item()
                return part.tolist()
            return part
        return None

    arch = _kv_val("general.architecture")
    gtype = _kv_val("general.type")
    atype = _kv_val("adapter.type")
    alpha = _kv_val("adapter.lora.alpha")

    if arch != expected_arch:
        raise RuntimeError(f"LoRA arch mismatch: got {arch!r}, expected {expected_arch!r}")
    if gtype != "adapter" or atype != "lora":
        raise RuntimeError(f"Invalid adapter metadata: general.type={gtype!r}, adapter.type={atype!r}")

    a_map: Dict[str, Any] = {}
    b_map: Dict[str, Any] = {}
    for t in lrd.tensors:
        if t.name.endswith(".lora_a"):
            a_map[t.name[: -len(".lora_a")]] = t
        elif t.name.endswith(".lora_b"):
            b_map[t.name[: -len(".lora_b")]] = t
        else:
            raise RuntimeError(f"Unexpected tensor in LoRA GGUF: {t.name}")

    if sorted(a_map) != sorted(b_map):
        raise RuntimeError(f"Mismatched lora_a ({len(a_map)}) vs lora_b ({len(b_map)}) target sets")
    if expected_pairs is not None and len(a_map) != expected_pairs:
        raise RuntimeError(f"Expected {expected_pairs} LoRA target pairs, got {len(a_map)}")

    for name in a_map:
        ta, tb = a_map[name], b_map[name]
        # GGML shape convention: ta.shape == (d_in, rank), tb.shape == (rank, d_out)
        if int(ta.shape[1]) != int(tb.shape[0]):
            raise RuntimeError(f"Rank mismatch in {name}: lora_a={tuple(ta.shape)}, lora_b={tuple(tb.shape)}")

    matched_base = 0
    if base_gguf is not None and Path(base_gguf).exists():
        brd = gguf.GGUFReader(str(base_gguf), mode="r")
        base_map = {t.name: t for t in brd.tensors}
        for name in a_map:
            if name not in base_map:
                raise RuntimeError(f"LoRA target {name!r} does not exist in base GGUF {Path(base_gguf).name}")
            bt = base_map[name]
            ta, tb = a_map[name], b_map[name]
            if int(bt.shape[0]) != int(ta.shape[0]) or int(bt.shape[1]) != int(tb.shape[1]):
                raise RuntimeError(
                    f"Shape mismatch vs base for {name}: base={tuple(bt.shape)}, "
                    f"lora_a={tuple(ta.shape)}, lora_b={tuple(tb.shape)}"
                )
            matched_base += 1

    res = {
        "path": str(lora_gguf),
        "bytes": int(Path(lora_gguf).stat().st_size),
        "arch": arch,
        "alpha": float(alpha) if alpha is not None else 0.0,
        "n_pairs": len(a_map),
        "n_tensors": len(a_map) * 2,
        "matched_base": matched_base,
    }
    # Release memmap handles cleanly (especially important on Windows before temp-dir cleanup)
    if hasattr(lrd, "data") and getattr(lrd.data, "_mmap", None) is not None:
        try:
            lrd.data._mmap.close()
        except (OSError, BufferError):
            pass
    if base_gguf is not None and "brd" in locals() and hasattr(brd, "data") and getattr(brd.data, "_mmap", None) is not None:
        try:
            brd.data._mmap.close()
        except (OSError, BufferError):
            pass
    return res


def export_peft_dir_to_qwen4_gguf(
    peft_dir: Path,
    out_gguf: Path,
    lora_alpha: Optional[float] = None,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    outtype: str = "f16",
    merge_shared_inputs: bool = True,
    base_gguf: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load a PEFT adapter directory (`adapter_config.json` + safetensors/bin) and write a `qwen4exp` GGUF LoRA."""
    peft_dir = Path(peft_dir)
    cfg_path = peft_dir / "adapter_config.json"
    if lora_alpha is None:
        if not cfg_path.exists():
            raise FileNotFoundError(f"adapter_config.json not found in {peft_dir} and --lora-alpha not provided")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        lora_alpha = float(cfg["lora_alpha"])

    st_path = peft_dir / "adapter_model.safetensors"
    bin_path = peft_dir / "adapter_model.bin"
    if st_path.exists():
        from safetensors.torch import load_file
        sd = load_file(str(st_path), device="cpu")
    elif bin_path.exists():
        sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {peft_dir}")

    pairs = build_qwen4_gguf_lora_tensors(
        sd,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        merge_shared_inputs=merge_shared_inputs,
    )
    write_qwen4_lora_gguf(pairs, out_gguf, lora_alpha=float(lora_alpha), outtype=outtype)
    return verify_qwen4_lora_gguf(out_gguf, base_gguf=base_gguf, expected_pairs=len(pairs))


def export_peft_model_to_qwen4_gguf(
    peft_model: torch.nn.Module,
    out_gguf: Path,
    lora_alpha: float,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    outtype: str = "f16",
    merge_shared_inputs: bool = True,
    base_gguf: Optional[Path] = None,
) -> Dict[str, Any]:
    """Sub-second in-memory export directly from a live PEFT model (zero disk round-trip)."""
    sd: Dict[str, torch.Tensor] = {}
    for name, param in peft_model.named_parameters():
        if ".lora_A." in name or ".lora_B." in name:
            sd[name] = param.detach()
    pairs = build_qwen4_gguf_lora_tensors(
        sd,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        merge_shared_inputs=merge_shared_inputs,
    )
    write_qwen4_lora_gguf(pairs, out_gguf, lora_alpha=float(lora_alpha), outtype=outtype)
    return verify_qwen4_lora_gguf(out_gguf, base_gguf=base_gguf, expected_pairs=len(pairs))


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Export Qwen4-35B-A3B PEFT GDN LoRA -> qwen4exp GGUF LoRA")
    ap.add_argument("--peft-dir", type=Path, required=True, help="PEFT adapter directory")
    ap.add_argument("--outfile", type=Path, required=True, help="Output .gguf LoRA path")
    ap.add_argument("--base-gguf", type=Path, default=None, help="Optional base GGUF (shard 1) for 1-to-1 shape verification")
    ap.add_argument("--lora-alpha", type=float, default=None, help="Override lora_alpha (default: from adapter_config.json)")
    ap.add_argument("--outtype", choices=["f16", "f32", "bf16"], default="f16")
    ap.add_argument("--num-k-heads", type=int, default=16)
    ap.add_argument("--num-v-heads", type=int, default=32)
    ap.add_argument("--head-k-dim", type=int, default=128)
    ap.add_argument("--head-v-dim", type=int, default=128)
    ap.add_argument("--unmerged", action="store_true", help="Emit unmerged attn_qkv/attn_gate/ssm_beta/ssm_alpha instead of merged")
    args = ap.parse_args(argv)

    info = export_peft_dir_to_qwen4_gguf(
        peft_dir=args.peft_dir,
        out_gguf=args.outfile,
        lora_alpha=args.lora_alpha,
        num_k_heads=args.num_k_heads,
        num_v_heads=args.num_v_heads,
        head_k_dim=args.head_k_dim,
        head_v_dim=args.head_v_dim,
        outtype=args.outtype,
        merge_shared_inputs=not args.unmerged,
        base_gguf=args.base_gguf,
    )
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
