#!/usr/bin/env python3
"""
Exact Rank-Concatenated Model Soup for Qwen4-35B-A3B (`qwen4exp`) GDN-Only PEFT LoRAs
+ Hot-Swap GGUF Exporter (`export_qwen4_lora_gguf.py`).

Why rank concatenation instead of naive parameter averaging `(A1+A2)/2, (B1+B2)/2`:
  - LoRA adapters are bilinear (`Delta_W_i = (alpha_i / r_i) * B_i @ A_i`), so averaging `A` and `B`
    separately introduces huge cross-term distortion `B_1 @ A_2 + B_2 @ A_1 != 0`.
  - Exact rank concatenation constructs a single valid PEFT adapter with `r_soup = sum(r_i)` and
    `lora_alpha = r_soup` (`scaling = lora_alpha / r_soup = 1.0`):
        A_soup = cat([A_1, A_2, ..., A_N], dim=0)                        # [r_soup, d_in]
        B_soup = cat([w_1 * s_1 * B_1, ..., w_N * s_N * B_N], dim=1)     # [d_out, r_soup]
    where `s_i = alpha_i / sqrt(r_i)` if `use_rslora` else `alpha_i / r_i`.
  - Mathematical identity (0.0 approximation error!):
        (alpha_soup / r_soup) * B_soup @ A_soup == sum_i (w_i * (s_i * B_i @ A_i))
  - Works seamlessly with:
      1. `export_qwen4_lora_gguf.py` (hot-swap GGUF for `llama-server` / `run_p0_full_eval.py`)
      2. `run_qwen4_abliterate.py --gdn-lora <soup_peft_dir>` (Phase 2 v2 Abliteration)
      3. `local_build_qwen4.py --gdn-lora <soup_peft_dir>` (BF16 core merge -> UD-IQ2_M graft!)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from export_qwen4_lora_gguf import export_peft_dir_to_qwen4_gguf  # noqa: E402


def _load_peft_dir(peft_dir: Path) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    peft_dir = Path(peft_dir)
    cfg_path = peft_dir / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"adapter_config.json not found in {peft_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    st_path = peft_dir / "adapter_model.safetensors"
    bin_path = peft_dir / "adapter_model.bin"
    if st_path.exists():
        from safetensors.torch import load_file
        sd = load_file(str(st_path), device="cpu")
    elif bin_path.exists():
        sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {peft_dir}")
    return cfg, dict(sd)


def _adapter_scaling(cfg: Mapping[str, Any], rank: int) -> float:
    alpha = float(cfg.get("lora_alpha", rank))
    if bool(cfg.get("use_rslora", False)):
        return alpha / math.sqrt(float(rank))
    return alpha / float(rank)


def _pair_lora_keys(sd: Mapping[str, torch.Tensor]) -> List[Tuple[str, str]]:
    """Return sorted list of `(key_A, key_B)` pairs in a PEFT LoRA state_dict."""
    a_keys = sorted(k for k in sd.keys() if ".lora_A." in k)
    if not a_keys:
        raise ValueError("PEFT state_dict contains 0 `.lora_A.` tensors")
    pairs: List[Tuple[str, str]] = []
    seen_b = set()
    for ka in a_keys:
        kb = ka.replace(".lora_A.", ".lora_B.")
        if kb not in sd:
            raise KeyError(f"Missing matching lora_B tensor {kb!r} for {ka!r}")
        pairs.append((ka, kb))
        seen_b.add(kb)
    extra_b = sorted(k for k in sd.keys() if ".lora_B." in k and k not in seen_b)
    if extra_b:
        raise ValueError(f"Found unmatched lora_B tensors: {extra_b[:4]}")
    return pairs


def soup_peft_state_dicts(
    adapters: Sequence[Tuple[Mapping[str, Any], Mapping[str, torch.Tensor], float]],
    *,
    out_dtype: torch.dtype = torch.float32,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Compute an exact rank-concatenated PEFT LoRA soup `(soup_cfg, soup_sd, stats)` in memory.

    Args:
        adapters: Sequence of `(adapter_config, state_dict, weight)` tuples (`len >= 2`).
        out_dtype: Storage dtype for `A_soup`/`B_soup` (`torch.float32` recommended for <1e-6 exactness).
    """
    if len(adapters) < 2:
        raise ValueError(f"Model soup requires at least 2 adapters, got {len(adapters)}")

    pair_lists = [_pair_lora_keys(sd) for _cfg, sd, _w in adapters]
    ref_pairs = pair_lists[0]
    for idx, pl in enumerate(pair_lists[1:], 1):
        if pl != ref_pairs:
            ref_set, cur_set = set(ref_pairs), set(pl)
            raise ValueError(
                f"Adapter #{idx} LoRA key set does not match adapter #0! "
                f"missing={len(ref_set - cur_set)} extra={len(cur_set - ref_set)}"
            )

    # Check non-LoRA keys (disallow unexpected mismatched trainable keys)
    ref_non_lora = sorted(k for k in adapters[0][1].keys() if ".lora_A." not in k and ".lora_B." not in k)
    if ref_non_lora:
        raise ValueError(f"Unsupported non-LoRA keys in adapter #0: {ref_non_lora[:4]}")

    soup_sd: Dict[str, torch.Tensor] = {}
    ranks_seen: Optional[List[int]] = None
    max_self_check_err = 0.0

    for ka, kb in ref_pairs:
        a_parts: List[torch.Tensor] = []
        b_parts: List[torch.Tensor] = []
        cur_ranks: List[int] = []
        ref_d_in: Optional[int] = None
        ref_d_out: Optional[int] = None

        for idx, (cfg, sd, w) in enumerate(adapters):
            a_t = sd[ka].detach().to(device="cpu", dtype=torch.float32).contiguous()
            b_t = sd[kb].detach().to(device="cpu", dtype=torch.float32).contiguous()
            if a_t.ndim != 2 or b_t.ndim != 2:
                raise ValueError(f"Adapter #{idx} tensor {ka}/{kb} must be 2D, got {a_t.shape}, {b_t.shape}")
            r_i, d_in = int(a_t.shape[0]), int(a_t.shape[1])
            d_out, r_b = int(b_t.shape[0]), int(b_t.shape[1])
            if r_i != r_b:
                raise ValueError(f"Adapter #{idx} rank mismatch on {ka}: A={a_t.shape} vs B={b_t.shape}")
            if ref_d_in is None:
                ref_d_in, ref_d_out = d_in, d_out
            elif d_in != ref_d_in or d_out != ref_d_out:
                raise ValueError(
                    f"Adapter #{idx} dim mismatch on {ka}: ({d_out}, {d_in}) vs ({ref_d_out}, {ref_d_in})"
                )
            if not torch.isfinite(a_t).all() or not torch.isfinite(b_t).all():
                raise FloatingPointError(f"Non-finite values in adapter #{idx} tensor {ka}/{kb}")

            scale_i = _adapter_scaling(cfg, r_i)
            eff_w = float(w) * scale_i
            a_parts.append(a_t)
            b_parts.append((b_t * eff_w).contiguous())
            cur_ranks.append(r_i)

        if ranks_seen is None:
            ranks_seen = cur_ranks
        elif cur_ranks != ranks_seen:
            raise ValueError(f"Inconsistent per-layer ranks on {ka}: {cur_ranks} vs {ranks_seen}")

        a_soup = torch.cat(a_parts, dim=0).contiguous()
        b_soup = torch.cat(b_parts, dim=1).contiguous()
        soup_sd[ka] = a_soup.to(dtype=out_dtype).contiguous()
        soup_sd[kb] = b_soup.to(dtype=out_dtype).contiguous()

    assert ranks_seen is not None
    r_soup = int(sum(ranks_seen))

    # Build clean standard PEFT adapter_config.json (NO non-standard extra keys!)
    soup_cfg = dict(adapters[0][0])
    soup_cfg["r"] = r_soup
    soup_cfg["lora_alpha"] = r_soup  # scaling = lora_alpha / r = 1.0 exactly!
    if "use_rslora" in soup_cfg:
        soup_cfg["use_rslora"] = False
    if "use_dora" in soup_cfg:
        soup_cfg["use_dora"] = False
    # Drop per-module rank/alpha overrides if present since every module now has uniform r_soup & alpha=r_soup
    soup_cfg.pop("rank_pattern", None)
    soup_cfg.pop("alpha_pattern", None)

    # Exact spot-check identity on first & last pair (after storage dtype cast!)
    for ka, kb in (ref_pairs[0], ref_pairs[-1]):
        expected = torch.zeros(
            (soup_sd[kb].shape[0], soup_sd[ka].shape[1]), dtype=torch.float32
        )
        for cfg, sd, w in adapters:
            a_i = sd[ka].detach().to(device="cpu", dtype=torch.float32)
            b_i = sd[kb].detach().to(device="cpu", dtype=torch.float32)
            s_i = _adapter_scaling(cfg, int(a_i.shape[0]))
            expected.addmm_(b_i, a_i, beta=1.0, alpha=float(w) * s_i)
        actual = soup_sd[kb].float() @ soup_sd[ka].float()  # scaling == 1.0
        err = float((actual - expected).abs().max().item())
        max_self_check_err = max(max_self_check_err, err)

    stats = {
        "n_adapters": len(adapters),
        "input_ranks": ranks_seen,
        "weights": [float(w) for _c, _s, w in adapters],
        "r_soup": r_soup,
        "lora_alpha": r_soup,
        "effective_scaling": 1.0,
        "n_lora_pairs": len(ref_pairs),
        "out_dtype": str(out_dtype).replace("torch.", ""),
        "spot_check_max_abs_err": max_self_check_err,
    }
    return soup_cfg, soup_sd, stats


def soup_peft_dirs(
    adapter_dirs: Sequence[Path],
    out_peft_dir: Path,
    weights: Optional[Sequence[float]] = None,
    *,
    normalize_weights: bool = False,
    dtype_str: str = "fp32",
    out_gguf: Optional[Path] = None,
    gguf_outtype: str = "f16",
    base_gguf: Optional[Path] = None,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
) -> Dict[str, Any]:
    """Create an exact rank-concatenated PEFT soup directory and optionally export its hot-swap GGUF."""
    n = len(adapter_dirs)
    if n < 2:
        raise ValueError(f"Expected >=2 adapter directories, got {n}")
    if weights is None or len(weights) == 0:
        w_list = [1.0 / n] * n
    else:
        if len(weights) != n:
            raise ValueError(f"len(weights)={len(weights)} != len(adapter_dirs)={n}")
        w_list = [float(w) for w in weights]
    if normalize_weights:
        w_sum = sum(w_list)
        if abs(w_sum) < 1e-12:
            raise ValueError(f"Cannot normalize weights summing to 0: {w_list}")
        w_list = [w / w_sum for w in w_list]

    dtype_map = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }
    if dtype_str.lower() not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype_str!r}; expected fp32, bf16, or fp16")
    out_dtype = dtype_map[dtype_str.lower()]

    loaded: List[Tuple[Dict[str, Any], Dict[str, torch.Tensor], float]] = []
    for p, w in zip(adapter_dirs, w_list):
        cfg, sd = _load_peft_dir(Path(p))
        loaded.append((cfg, sd, w))

    soup_cfg, soup_sd, stats = soup_peft_state_dicts(loaded, out_dtype=out_dtype)

    out_peft_dir = Path(out_peft_dir)
    out_peft_dir.mkdir(parents=True, exist_ok=True)

    # Atomic writes for adapter_config.json & adapter_model.safetensors
    cfg_tmp = out_peft_dir / "adapter_config.json.tmp"
    cfg_tmp.write_text(json.dumps(soup_cfg, indent=2) + "\n", encoding="utf-8")
    os.replace(cfg_tmp, out_peft_dir / "adapter_config.json")

    from safetensors.torch import save_file

    st_tmp = out_peft_dir / "adapter_model.safetensors.tmp"
    save_file(soup_sd, str(st_tmp))
    os.replace(st_tmp, out_peft_dir / "adapter_model.safetensors")

    report: Dict[str, Any] = {
        **stats,
        "adapter_dirs": [str(Path(p)) for p in adapter_dirs],
        "out_peft_dir": str(out_peft_dir),
        "peft_safetensors_bytes": int((out_peft_dir / "adapter_model.safetensors").stat().st_size),
    }

    if out_gguf is not None:
        gguf_info = export_peft_dir_to_qwen4_gguf(
            peft_dir=out_peft_dir,
            out_gguf=Path(out_gguf),
            lora_alpha=float(soup_cfg["lora_alpha"]),
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            outtype=gguf_outtype,
            merge_shared_inputs=True,
            base_gguf=base_gguf,
        )
        report["gguf"] = gguf_info

    # Write provenance sidecar (keeps adapter_config.json strictly standard PEFT!)
    manifest_tmp = out_peft_dir / "soup_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, out_peft_dir / "soup_manifest.json")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Exact Rank-Concatenated Model Soup for Qwen4-35B-A3B GDN-Only PEFT LoRAs + GGUF Export"
    )
    ap.add_argument("--adapters", type=Path, nargs="+", required=True, help="2+ PEFT adapter directories")
    ap.add_argument("--weights", type=float, nargs="*", default=None, help="Per-adapter weights (default: uniform 1/N)")
    ap.add_argument("--normalize-weights", action="store_true", help="Normalize weights to sum to 1.0")
    ap.add_argument("--out-peft-dir", type=Path, required=True, help="Output PEFT adapter directory")
    ap.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32", help="PEFT safetensors storage dtype")
    ap.add_argument("--out-gguf", type=Path, default=None, help="Optional hot-swap GGUF output path")
    ap.add_argument("--gguf-outtype", choices=["f16", "f32", "bf16"], default="f16")
    ap.add_argument("--base-gguf", type=Path, default=None, help="Optional base GGUF shard-1 for 1-to-1 shape check")
    ap.add_argument("--num-k-heads", type=int, default=16)
    ap.add_argument("--num-v-heads", type=int, default=32)
    ap.add_argument("--head-k-dim", type=int, default=128)
    ap.add_argument("--head-v-dim", type=int, default=128)
    args = ap.parse_args(argv)

    rep = soup_peft_dirs(
        adapter_dirs=args.adapters,
        out_peft_dir=args.out_peft_dir,
        weights=args.weights,
        normalize_weights=args.normalize_weights,
        dtype_str=args.dtype,
        out_gguf=args.out_gguf,
        gguf_outtype=args.gguf_outtype,
        base_gguf=args.base_gguf,
        num_k_heads=args.num_k_heads,
        num_v_heads=args.num_v_heads,
        head_k_dim=args.head_k_dim,
        head_v_dim=args.head_v_dim,
    )
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
