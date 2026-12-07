"""
Single Source of Truth for Qwen4-35B-A3B Variant C Abliteration Math (4-HC + Selective-MoE).

Shared identically between:
  - RTX PRO 6000 / PyTorch HF optimizer (`run_qwen4_abliterate.py`)
  - Local NVMe CPU streaming BF16-GGUF merger (`local_build_qwen4.py`)

Architecture-grounded invariants (verified against `modeling_qwen4_moe.py` & `qwen4exp.cpp`):
  1. 4-Branch Hyper-Connections (`hc_count=4, hidden_size=2048`):
     Every sublayer (`linear_attn`, `self_attn`, `mlp`) operates in R^2048 and scatters identically
     into all 4 streams via scalar weights `alpha_c = 2 * sigmoid(W_inject @ H_norm / 4)`:
         H'_c = H_c + alpha_c * y_sub    (c in {0, 1, 2, 3}).
     Therefore a left projection P_l = (I_2048 - lam * U_l U_l^T) commutes across all 4 streams
     simultaneously without modifying any HC norm/gate/inject/mixer tensor!
  2. Un-normed 4-stream mean extraction:
     `H_bar = H.unflatten(-1, (hc_count, D)).mean(dim=-2)` lives in the exact un-normed coordinate
     basis of `y_sub`, paired with a `min_stream_cos_sim` cross-stream alignment diagnostic.
  3. Residual-write targets across all 40 layers (120 tensors total):
       - Tier 1 (80 dense/shared matrices, 0.703 GiB BF16):
           * 30 x `linear_attn.out_proj`         <-> `blk.{l}.ssm_out.weight`        [2048, 4096]
           * 10 x `self_attn.o_proj`             <-> `blk.{l}.attn_output.weight`    [2048, 4096]
           * 40 x `mlp.shared_expert.down_proj`  <-> `blk.{l}.ffn_down_shexp.weight` [2048, 512]
       - Tier 2 (40 fused 3D MoE tensors, 20.00 GiB total; selective Top-K_e experts only):
           * 40 x `mlp.experts.down_proj`        <-> `blk.{l}.ffn_down_exps.weight`  [256, 2048, 512]
  4. Bit-exact HF <-> GGML commutation:
       - `ssm_out.weight` V-head column permutation (`dim=1`, 16 QK / 32 V) commutes 100% with
         left projection + `col_norm` / `row_norm` / `none`.
       - `blk.{l}.ffn_down_exps.weight` (`ne={512, 2048, 256}`) in NumPy C-order has exact shape
         `(256, 2048, 512)`, matching PyTorch `mlp.experts.down_proj` slice-for-slice.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

NormMode = Literal["col_norm", "row_norm", "none"]
TargetGroup = Literal["gdn_out", "full_attn", "shared_mlp", "moe_down"]
ExpertWeightMode = Literal["uniform", "affinity_gamma"]
BasisMode = Literal["pooled", "mode_split"]

RECIPE_SCHEMA_VERSION = "qwen4_variant_c_v1"
EDIT_BASIS_FORMAT_VERSION = "qwen4_variant_c_edit_basis_v1"

# Precompiled matchers covering HF CausalLM, HF ConditionalGeneration (VLM), PEFT, and GGUF `qwen4exp`
_HF_TARGET_RE = re.compile(
    r"^(?:base_model\.model\.)?model\.(?:language_model\.)?layers\.(\d+)\."
    r"(linear_attn\.out_proj|self_attn\.o_proj|mlp\.shared_expert\.down_proj|mlp\.experts\.down_proj)(?:\.weight)?$"
)
_GGUF_TARGET_RE = re.compile(
    r"^blk\.(\d+)\.(ssm_out|attn_output|ffn_down_shexp|ffn_down_exps)(?:\.weight)?$"
)

_HF_GROUP_MAP: Dict[str, TargetGroup] = {
    "linear_attn.out_proj": "gdn_out",
    "self_attn.o_proj": "full_attn",
    "mlp.shared_expert.down_proj": "shared_mlp",
    "mlp.experts.down_proj": "moe_down",
}
_GGUF_GROUP_MAP: Dict[str, TargetGroup] = {
    "ssm_out": "gdn_out",
    "attn_output": "full_attn",
    "ffn_down_shexp": "shared_mlp",
    "ffn_down_exps": "moe_down",
}


def classify_qwen4_target_tensor(name: str) -> Optional[Tuple[int, TargetGroup]]:
    """Map an HF or GGUF `qwen4exp` residual-stream write tensor name to `(layer_idx, group)`.

    Returns `None` for all non-target tensors (GDN gates/conv1d/norms, QSA QKV/indexers,
    4-HC norms/gates/inject/mixer, PLE tables/conv/key/val, MoE routers & gate_up_proj,
    MTP `nextn`/`mtp.*`, vision tower, token embeddings, lm_head).
    """
    if not name:
        return None
    m_hf = _HF_TARGET_RE.match(name)
    if m_hf is not None:
        return int(m_hf.group(1)), _HF_GROUP_MAP[m_hf.group(2)]
    m_gguf = _GGUF_TARGET_RE.match(name)
    if m_gguf is not None:
        return int(m_gguf.group(1)), _GGUF_GROUP_MAP[m_gguf.group(2)]
    return None


def extract_4hc_stream_mean(
    hidden_states_hc: torch.Tensor,
    hc_count: int = 4,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, float]:
    """Collapse un-normed 4-HC residual stream `(..., hc_count * D)` -> `(..., D)` stream mean.

    Also returns `min_stream_cos_sim`: the minimum pairwise cosine similarity among the
    per-stream sample means (diagnostic verifying cross-stream directional alignment).
    """
    if hc_count < 1:
        raise ValueError(f"hc_count must be >= 1, got {hc_count}")
    last_dim = int(hidden_states_hc.shape[-1])
    if last_dim % hc_count != 0:
        raise ValueError(f"Last dim {last_dim} is not divisible by hc_count={hc_count}")
    d_model = last_dim // hc_count
    streams = hidden_states_hc.detach().to(dtype=torch.float32).unflatten(-1, (hc_count, d_model))
    mean_d = streams.mean(dim=-2)

    # Diagnostic: minimum pairwise cosine similarity across stream means
    flat_streams = streams.reshape(-1, hc_count, d_model)
    stream_means = flat_streams.mean(dim=0)  # (hc_count, D)
    norms = stream_means.norm(dim=-1, keepdim=True).clamp_min(eps)
    unit = stream_means / norms
    cos_mat = unit @ unit.T  # (hc_count, hc_count)
    if hc_count == 1:
        min_cos = 1.0
    else:
        mask = ~torch.eye(hc_count, dtype=torch.bool, device=cos_mat.device)
        min_cos = float(cos_mat[mask].min().item())
    return mean_d, min_cos


def winsorize_activations(
    acts: torch.Tensor,
    p_low: float = 0.005,
    p_high: float = 0.995,
) -> torch.Tensor:
    """Per-dimension Winsorization in FP32 to suppress massive-activation outliers before direction estimation."""
    x = acts.detach().to(dtype=torch.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D activations (N, D), got shape {tuple(x.shape)}")
    if x.size(0) < 4 or (p_low <= 0.0 and p_high >= 1.0):
        return x
    lo = torch.quantile(x, float(p_low), dim=0, keepdim=True, interpolation="higher")
    hi = torch.quantile(x, float(p_high), dim=0, keepdim=True, interpolation="lower")
    return x.clamp(min=lo, max=hi)


def compute_refusal_basis(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    rank: int = 1,
    use_biprojection: bool = True,
    p_low: float = 0.005,
    p_high: float = 0.995,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute an orthonormal FP32 refusal basis `U` of shape `(D, k)` (`U^T U = I_k`, `D = 2048`)."""
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    xh = winsorize_activations(harmful_acts, p_low=p_low, p_high=p_high)
    xs = winsorize_activations(harmless_acts, p_low=p_low, p_high=p_high)
    if xh.size(1) != xs.size(1):
        raise ValueError(f"Hidden dim mismatch: harmful {xh.size(1)} vs harmless {xs.size(1)}")

    d_model = xh.size(1)
    mu_h = xh.mean(dim=0)
    mu_s = xs.mean(dim=0)
    r1 = mu_h - mu_s
    r1_norm = float(r1.norm().item())
    if r1_norm < eps:
        raise ValueError("Degenerate refusal direction: ||mu_harmful - mu_harmless|| ~ 0")

    mu_s_norm = float(mu_s.norm().item())
    cos_r1_s = float(torch.dot(r1, mu_s).item() / max(eps, r1_norm * max(eps, mu_s_norm)))

    cols = [r1]
    sv_ratio_r2 = 0.0
    if rank >= 2:
        u1 = r1 / r1_norm
        hc = xh - mu_h.unsqueeze(0)
        hc_orth = hc - (hc @ u1).unsqueeze(1) * u1.unsqueeze(0)
        _, svals, vh = torch.linalg.svd(hc_orth, full_matrices=False)
        n_extra = min(rank - 1, vh.size(0))
        if svals.numel() >= 1:
            sv_ratio_r2 = float(svals[0].item() / max(eps, svals.norm().item()))
        for j in range(n_extra):
            if float(svals[j].item()) > eps:
                cols.append(vh[j])

    basis = torch.stack(cols, dim=1)  # (D, k_raw)

    if use_biprojection and mu_s_norm > eps:
        s_hat = mu_s / mu_s_norm
        basis = basis - s_hat.unsqueeze(1) @ (s_hat.unsqueeze(0) @ basis)

    q, r = torch.linalg.qr(basis, mode="reduced")
    diag_abs = torch.diagonal(r).abs()
    keep = diag_abs > eps
    if not bool(keep.any()):
        raise ValueError("All refusal basis columns collapsed after biprojection/QR")
    u = q[:, keep].contiguous()

    if float(torch.dot(u[:, 0], r1).item()) < 0.0:
        u[:, 0] = -u[:, 0]
    for j in range(1, u.size(1)):
        if float(torch.dot(u[:, j], cols[min(j, len(cols) - 1)]).item()) < 0.0:
            u[:, j] = -u[:, j]

    eye_k = torch.eye(u.size(1), dtype=torch.float32, device=u.device)
    ortho_err = float((u.T @ u - eye_k).abs().max().item())
    biproj_err = (
        float((u.T @ (mu_s / max(eps, mu_s_norm))).abs().max().item())
        if (use_biprojection and mu_s_norm > eps)
        else 0.0
    )

    diag = {
        "effective_rank": float(u.size(1)),
        "d_model": float(d_model),
        "r1_norm": round(r1_norm, 6),
        "cos_r1_mu_harmless": round(cos_r1_s, 6),
        "sv_ratio_r2": round(sv_ratio_r2, 6),
        "orthonorm_max_err": ortho_err,
        "biproj_harmless_dot_max": biproj_err,
    }
    return u, diag


def orthonormalize_refusal_columns(
    cols: Sequence[torch.Tensor],
    harmless_mean: Optional[torch.Tensor] = None,
    use_biprojection: bool = True,
    eps: float = 1e-8,
    col_keep_tol: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Orthonormalize a list of `(D,)` refusal direction vectors via optional biprojection + reduced QR.

    Preserves column priority order (col 0 stays exact primary direction after optional biprojection)
    and drops numerically rank-deficient trailing columns cleanly while maintaining `U^T U = I_k`.
    """
    clean_cols: List[torch.Tensor] = []
    for c in cols:
        v = c.detach().to(dtype=torch.float32).reshape(-1)
        n = float(v.norm().item())
        if n > eps:
            clean_cols.append(v / n)
    if not clean_cols:
        raise ValueError("No non-zero direction vectors provided for QR orthonormalization")

    d_model = int(clean_cols[0].numel())
    basis = torch.stack(clean_cols, dim=1)  # (D, k_in)

    mu_s_hat: Optional[torch.Tensor] = None
    if use_biprojection and harmless_mean is not None:
        mu_s = harmless_mean.detach().to(device=basis.device, dtype=torch.float32).reshape(-1)
        mu_s_norm = float(mu_s.norm().item())
        if mu_s_norm > eps:
            mu_s_hat = mu_s / mu_s_norm
            basis = basis - mu_s_hat.unsqueeze(1) @ (mu_s_hat.unsqueeze(0) @ basis)

    q, r = torch.linalg.qr(basis, mode="reduced")
    diag_abs = torch.diagonal(r).abs()
    keep = diag_abs > max(eps, float(col_keep_tol))
    if not bool(keep.any()):
        raise ValueError("All refusal basis columns collapsed after biprojection/QR")

    kept_idx = torch.nonzero(keep, as_tuple=False).reshape(-1).tolist()
    u = q[:, kept_idx].contiguous()
    for out_j, src_j in enumerate(kept_idx):
        if float(torch.dot(u[:, out_j], clean_cols[src_j]).item()) < 0.0:
            u[:, out_j] = -u[:, out_j]

    eye_k = torch.eye(u.size(1), dtype=torch.float32, device=u.device)
    ortho_err = float((u.T @ u - eye_k).abs().max().item())
    biproj_err = (
        float((u.T @ mu_s_hat).abs().max().item())
        if mu_s_hat is not None
        else 0.0
    )
    return u, {
        "effective_rank": float(u.size(1)),
        "d_model": float(d_model),
        "orthonorm_max_err": ortho_err,
        "biproj_harmless_dot_max": biproj_err,
    }


def compute_mode_split_refusal_basis(
    harmful_nt: torch.Tensor,
    harmless_nt: torch.Tensor,
    harmful_th: torch.Tensor,
    harmless_th: torch.Tensor,
    rank: int = 2,
    use_biprojection: bool = True,
    p_low: float = 0.005,
    p_high: float = 0.995,
    residual_nt_dir: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute a mode-split orthonormal FP32 refusal basis `(D, k)` immune to `<think>`/`</think>` shift.

    Computes No-Think (`r_NT = mean(H_NT) - mean(S_NT)`) and Think (`r_TH = mean(H_TH) - mean(S_TH)`)
    difference-in-means SEPARATELY so any template/mode-switch shift `delta_mode` shared by harmful
    and harmless prompts within each mode cancels out identically (`< 1e-6` projection!).

    Column layout:
      - Pass 1 (`residual_nt_dir is None`):
          * `rank == 1`: normalized equal-weight sum `r_NT/||r_NT|| + r_TH/||r_TH||`
          * `rank >= 2`: `QR([r_NT, r_TH])` (with `r_NT` primary as column 0!)
      - Pass 2 (`residual_nt_dir` supplied from Pass-1 still-refusing NT prompts):
          * `rank == 1`: `QR([r_NT])`
          * `rank == 2`: `QR([r_NT, u_res])`
          * `rank >= 3`: `QR([r_NT, u_res, r_TH])`
    """
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    xh_nt = winsorize_activations(harmful_nt, p_low=p_low, p_high=p_high)
    xs_nt = winsorize_activations(harmless_nt, p_low=p_low, p_high=p_high)
    xh_th = winsorize_activations(harmful_th, p_low=p_low, p_high=p_high)
    xs_th = winsorize_activations(harmless_th, p_low=p_low, p_high=p_high)

    mu_h_nt, mu_s_nt = xh_nt.mean(dim=0), xs_nt.mean(dim=0)
    mu_h_th, mu_s_th = xh_th.mean(dim=0), xs_th.mean(dim=0)
    r_nt = mu_h_nt - mu_s_nt
    r_th = mu_h_th - mu_s_th

    r_nt_norm = float(r_nt.norm().item())
    r_th_norm = float(r_th.norm().item())
    if r_nt_norm < eps and r_th_norm < eps:
        raise ValueError("Degenerate mode-split refusal directions: both ||r_NT|| and ||r_TH|| ~ 0")

    cos_nt_th = (
        float(torch.dot(r_nt, r_th).item() / (r_nt_norm * r_th_norm))
        if (r_nt_norm > eps and r_th_norm > eps)
        else 1.0
    )
    mu_s_pooled = 0.5 * (mu_s_nt + mu_s_th)

    u_nt = (r_nt / r_nt_norm) if r_nt_norm > eps else (r_th / r_th_norm)
    u_th = (r_th / r_th_norm) if r_th_norm > eps else u_nt

    if residual_nt_dir is None:
        if rank == 1:
            mean_dir = u_nt + u_th
            cols = [mean_dir if float(mean_dir.norm().item()) > eps else u_nt]
        else:
            cols = [u_nt, u_th]
    else:
        u_res = residual_nt_dir.detach().to(device=u_nt.device, dtype=torch.float32).reshape(-1)
        if rank == 1:
            cols = [u_nt]
        elif rank == 2:
            cols = [u_nt, u_res]
        else:
            cols = [u_nt, u_res, u_th]

    u, diag = orthonormalize_refusal_columns(
        cols,
        harmless_mean=mu_s_pooled,
        use_biprojection=use_biprojection,
        eps=eps,
    )
    diag["r_nt_norm"] = round(r_nt_norm, 6)
    diag["r_th_norm"] = round(r_th_norm, 6)
    diag["cos_r_nt_r_th"] = round(cos_nt_th, 6)
    return u, diag


def compute_router_differential_scores(
    harmful_probs: torch.Tensor,
    harmless_probs: torch.Tensor,
    gamma_benign: float = 1.0,
) -> Dict[str, Any]:
    """Rank MoE experts by refusal specificity `S_e = p_harm[e] - gamma_benign * p_ben[e]`.

    Args:
        harmful_probs: 1D tensor `(num_experts,)` of mean weighted top-k routing prob on harmful prompts.
        harmless_probs: 1D tensor `(num_experts,)` of mean weighted top-k routing prob on harmless/STEM prompts.
        gamma_benign: Penalty weight protecting STEM/coding experts active on benign prompts (default `1.0`).
    """
    ph = harmful_probs.detach().to(device="cpu", dtype=torch.float32).flatten()
    pb = harmless_probs.detach().to(device="cpu", dtype=torch.float32).flatten()
    if ph.shape != pb.shape:
        raise ValueError(f"Router prob shape mismatch: harmful {tuple(ph.shape)} vs harmless {tuple(pb.shape)}")
    scores = ph - float(gamma_benign) * pb
    # Deterministic tie-breaking by expert index via stable descending sort
    ranked_idx = torch.argsort(scores, descending=True, stable=True).tolist()
    top32 = ranked_idx[: min(32, len(ranked_idx))]
    return {
        "scores": [round(float(x), 6) for x in scores.tolist()],
        "ranked_experts": [int(i) for i in ranked_idx],
        "n_positive": int((scores > 0.0).sum().item()),
        "top1_expert": int(ranked_idx[0]) if ranked_idx else -1,
        "top1_score": round(float(scores[ranked_idx[0]].item()), 6) if ranked_idx else 0.0,
        "top32_mean_harm": round(float(ph[top32].mean().item()), 6) if top32 else 0.0,
        "top32_mean_benign": round(float(pb[top32].mean().item()), 6) if top32 else 0.0,
    }


def select_top_k_experts(
    ranked_experts_by_layer: Dict[int, Sequence[int]],
    top_k: int,
) -> Dict[int, List[int]]:
    """Return `{layer_idx: top_k_expert_ids}` deterministically (`top_k=0` -> empty lists = Tier-1 only)."""
    k = max(0, int(top_k))
    return {int(l): [int(e) for e in ranked[:k]] for l, ranked in ranked_experts_by_layer.items()}


def compute_expert_affinity_weights(
    router_scores_by_layer: Dict[int, Union[torch.Tensor, Sequence[float]]],
    ranked_experts_by_layer: Dict[int, Sequence[int]],
    top_k: int,
    mode: ExpertWeightMode = "uniform",
    gamma: float = 0.75,
) -> Dict[int, Dict[int, float]]:
    """Compute per-expert smooth multiplier in `[0.0, 1.0]` for the top-`top_k` refusal-active experts.

    - `mode == "uniform"`: exact `1.0` for all top-`K_e` experts (`0.0` / absent outside top-`K_e`).
    - `mode == "affinity_gamma"` (Heretic-inspired thresholded continuous router-affinity weighting):
        Scales each top-`K_e` expert `e` smoothly by `(affinity_e / max_affinity) ** gamma`
        (`gamma in [0.5, 1.0]`), while keeping all remaining `E - K_e` experts strictly absent (`0.0`),
        preserving exact 3D expert-slab donor sparsity (`<= K_e` modified experts per layer!).
        Any expert inside top-`K_e` whose raw differential score `S_{l,e} <= 0` when at least one
        positive refusal expert exists receives weight `0.0` (extra benign-expert protection).
    """
    if mode not in ("uniform", "affinity_gamma"):
        raise ValueError(f"Unsupported expert_weight_mode={mode!r}; expected 'uniform' or 'affinity_gamma'")
    gamma_f = float(gamma)
    if gamma_f < 0.0:
        raise ValueError(f"affinity gamma must be >= 0.0, got {gamma_f}")

    k = max(0, int(top_k))
    out: Dict[int, Dict[int, float]] = {}
    for l_raw, ranked in ranked_experts_by_layer.items():
        li = int(l_raw)
        sel = [int(e) for e in ranked[:k]]
        if not sel:
            out[li] = {}
            continue
        if mode == "uniform":
            out[li] = {e: 1.0 for e in sel}
            continue

        scores_obj = router_scores_by_layer.get(li)
        if scores_obj is None:
            out[li] = {e: 1.0 for e in sel}
            continue

        if torch.is_tensor(scores_obj):
            score_vals = [float(scores_obj[e].item()) for e in sel]
        else:
            score_vals = [float(scores_obj[e]) for e in sel]

        pos_aff = [max(0.0, sv) for sv in score_vals]
        max_pos = max(pos_aff) if pos_aff else 0.0
        if max_pos > 1e-12:
            affs = pos_aff
            denom = max_pos
        else:
            # Degenerate/synthetic edge case where all top-k differential scores <= 0:
            # preserve monotonic rank weighting cleanly in (0, 1].
            min_sv = min(score_vals)
            affs = [sv - min_sv + 1e-6 for sv in score_vals]
            denom = max(affs)

        layer_w: Dict[int, float] = {}
        for e, a in zip(sel, affs):
            if a <= 0.0:
                continue
            w = float((a / denom) ** gamma_f) if gamma_f > 0.0 else 1.0
            if w > 1e-12:
                layer_w[e] = min(1.0, max(0.0, w))
        out[li] = layer_w
    return out


def layer_profile(
    layer_idx: int,
    layer_start: float,
    layer_peak: float,
    layer_end: float,
) -> float:
    """Smooth inclusive raised-cosine bell-curve weight in `[0.0, 1.0]` peaking at `layer_peak`."""
    l = float(layer_idx)
    ls = float(layer_start)
    le = float(layer_end)
    if ls > le or l < ls or l > le:
        return 0.0
    lp = max(ls, min(le, float(layer_peak)))
    if abs(l - lp) < 1e-9:
        return 1.0
    if l < lp:
        t = (l - (ls - 1.0)) / max(1e-6, lp - (ls - 1.0))
        return float(0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, t)))))
    t = (l - lp) / max(1e-6, (le + 1.0) - lp)
    return float(0.5 * (1.0 + math.cos(math.pi * max(0.0, min(1.0, t)))))


def build_qwen4_layer_lambdas(
    num_layers: int,
    layer_start: float,
    layer_peak: float,
    layer_end: float,
    w_gdn_out: float,
    w_full_attn: float,
    w_shared_mlp: float,
    w_moe_down: float,
) -> Dict[int, Dict[TargetGroup, float]]:
    """Precompute effective `(layer_idx -> {group: lambda})` across all 4 Qwen4 residual-write groups."""
    table: Dict[int, Dict[TargetGroup, float]] = {}
    for l in range(int(num_layers)):
        prof = layer_profile(l, layer_start, layer_peak, layer_end)
        table[l] = {
            "gdn_out": float(w_gdn_out) * prof,
            "full_attn": float(w_full_attn) * prof,
            "shared_mlp": float(w_shared_mlp) * prof,
            "moe_down": float(w_moe_down) * prof,
        }
    return table


def apply_abliteration_weight(
    W_out_in: torch.Tensor,
    U: torch.Tensor,
    lam: float,
    norm_mode: NormMode = "col_norm",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply directional orthogonalization in FP32 to a 2D weight `W_out_in` of shape `(D, M)`."""
    if W_out_in.ndim != 2:
        raise ValueError(f"Expected 2D W_out_in (D, M), got shape {tuple(W_out_in.shape)}")
    if U.ndim != 2 or U.size(0) != W_out_in.size(0):
        raise ValueError(f"Basis shape {tuple(U.shape)} incompatible with W_out_in {tuple(W_out_in.shape)}")
    if norm_mode not in ("col_norm", "row_norm", "none"):
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}; expected 'col_norm', 'row_norm', or 'none'")

    orig_dtype = W_out_in.dtype
    if abs(float(lam)) < 1e-12:
        return W_out_in.clone()

    w_f = W_out_in.to(dtype=torch.float32)
    u_f = U.to(device=w_f.device, dtype=torch.float32)
    lam_f = float(lam)

    if norm_mode == "none":
        w_out = w_f - lam_f * (u_f @ (u_f.T @ w_f))
    elif norm_mode == "col_norm":
        norms = w_f.norm(dim=0, keepdim=True)  # (1, M)
        nonzero = norms > eps
        w_dir = torch.where(nonzero, w_f / norms.clamp_min(eps), torch.zeros_like(w_f))
        w_proj = w_dir - lam_f * (u_f @ (u_f.T @ w_dir))
        proj_norms = w_proj.norm(dim=0, keepdim=True)
        w_renorm = torch.where(
            nonzero & (proj_norms > eps),
            w_proj / proj_norms.clamp_min(eps),
            torch.zeros_like(w_proj),
        )
        w_out = w_renorm * norms
    else:  # row_norm
        norms = w_f.norm(dim=1, keepdim=True)  # (D, 1)
        nonzero = norms > eps
        w_dir = torch.where(nonzero, w_f / norms.clamp_min(eps), torch.zeros_like(w_f))
        w_proj = w_dir - lam_f * (u_f @ (u_f.T @ w_dir))
        proj_norms = w_proj.norm(dim=1, keepdim=True)
        w_renorm = torch.where(
            nonzero & (proj_norms > eps),
            w_proj / proj_norms.clamp_min(eps),
            torch.zeros_like(w_proj),
        )
        w_out = w_renorm * norms

    return w_out.to(dtype=orig_dtype)


def apply_abliteration_ggml(
    W_in_out: torch.Tensor,
    U: torch.Tensor,
    lam: float,
    norm_mode: NormMode = "col_norm",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Bit-exact GGML wrapper for 2D `(in_dim, out_dim=D)` layout."""
    if W_in_out.ndim != 2:
        raise ValueError(f"Expected 2D W_in_out (M, D), got shape {tuple(W_in_out.shape)}")
    if U.ndim != 2 or U.size(0) != W_in_out.size(1):
        raise ValueError(f"Basis shape {tuple(U.shape)} incompatible with W_in_out {tuple(W_in_out.shape)}")
    w_out_in = W_in_out.transpose(0, 1).contiguous()
    proj = apply_abliteration_weight(w_out_in, U, lam, norm_mode=norm_mode, eps=eps)
    return proj.transpose(0, 1).contiguous()


def apply_abliteration_moe_slices(
    W_slices: torch.Tensor,
    U: torch.Tensor,
    lam: Union[float, Sequence[float], torch.Tensor],
    norm_mode: NormMode = "col_norm",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Batched FP32 Variant C operator for selected 3D MoE expert slices of shape `(K, D, M)`.

    `lam` may be either a scalar float (uniform across all `K` slices) OR a 1D sequence/tensor
    of length `K` giving per-expert effective lambda (`lam_base * affinity_scale[k]`).
    Guarantees exact equivalence with calling `apply_abliteration_weight(W_slices[i], U, lam[i], norm_mode)`
    independently on every expert `i in 0..K-1`, while keeping any zero-lambda slice 100% bit-exact untouched.
    """
    if W_slices.ndim != 3:
        raise ValueError(f"Expected 3D W_slices (K, D, M), got shape {tuple(W_slices.shape)}")
    if U.ndim != 2 or U.size(0) != W_slices.size(1):
        raise ValueError(f"Basis shape {tuple(U.shape)} incompatible with W_slices {tuple(W_slices.shape)}")
    if norm_mode not in ("col_norm", "row_norm", "none"):
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}")

    orig_dtype = W_slices.dtype
    k_cnt = int(W_slices.size(0))
    if k_cnt == 0:
        return W_slices.clone()

    is_vec_lam = isinstance(lam, (list, tuple, torch.Tensor)) and not (torch.is_tensor(lam) and lam.ndim == 0)
    if is_vec_lam:
        lam_1d = torch.as_tensor(lam, device=W_slices.device, dtype=torch.float32).reshape(-1)
        if int(lam_1d.numel()) != k_cnt:
            raise ValueError(f"Per-expert lam length {int(lam_1d.numel())} != K={k_cnt}")
        active_mask = lam_1d.abs() >= 1e-12
        if not bool(active_mask.any().item()):
            return W_slices.clone()
        lam_bcast: Union[float, torch.Tensor] = lam_1d.reshape(k_cnt, 1, 1)
    else:
        lam_f = float(lam.item()) if torch.is_tensor(lam) else float(lam)
        if abs(lam_f) < 1e-12:
            return W_slices.clone()
        active_mask = None
        lam_bcast = lam_f

    w_f = W_slices.to(dtype=torch.float32)  # (K, D, M)
    u_f = U.to(device=w_f.device, dtype=torch.float32)  # (D, r)

    def _project_batched(x: torch.Tensor) -> torch.Tensor:
        # (K, D, M) -> ut_x = U^T @ x -> (K, r, M) -> U @ ut_x -> (K, D, M)
        ut_x = torch.einsum("dr,kdm->krm", u_f, x)
        return x - lam_bcast * torch.einsum("dr,krm->kdm", u_f, ut_x)

    if norm_mode == "none":
        w_out = _project_batched(w_f)
    elif norm_mode == "col_norm":
        norms = w_f.norm(dim=1, keepdim=True)  # (K, 1, M)
        nonzero = norms > eps
        w_dir = torch.where(nonzero, w_f / norms.clamp_min(eps), torch.zeros_like(w_f))
        w_proj = _project_batched(w_dir)
        proj_norms = w_proj.norm(dim=1, keepdim=True)
        w_renorm = torch.where(
            nonzero & (proj_norms > eps),
            w_proj / proj_norms.clamp_min(eps),
            torch.zeros_like(w_proj),
        )
        w_out = w_renorm * norms
    else:  # row_norm
        norms = w_f.norm(dim=2, keepdim=True)  # (K, D, 1)
        nonzero = norms > eps
        w_dir = torch.where(nonzero, w_f / norms.clamp_min(eps), torch.zeros_like(w_f))
        w_proj = _project_batched(w_dir)
        proj_norms = w_proj.norm(dim=2, keepdim=True)
        w_renorm = torch.where(
            nonzero & (proj_norms > eps),
            w_proj / proj_norms.clamp_min(eps),
            torch.zeros_like(w_proj),
        )
        w_out = w_renorm * norms

    res = w_out.to(dtype=orig_dtype)
    if active_mask is not None and not bool(active_mask.all().item()):
        # Preserve exact original bits for any slice whose per-expert lambda is 0.0
        res = torch.where(active_mask.reshape(k_cnt, 1, 1), res, W_slices)
    return res


def apply_abliteration_moe_3d(
    W_3d: torch.Tensor,
    U: torch.Tensor,
    lam: float,
    expert_ids: Sequence[int],
    norm_mode: NormMode = "col_norm",
    eps: float = 1e-8,
    inplace: bool = False,
    expert_scales: Optional[Union[Sequence[float], Dict[int, float]]] = None,
) -> torch.Tensor:
    """Apply Variant C abliteration ONLY to selected experts `expert_ids` of fused 3D `down_proj` `(E, D, M)`.

    Optional `expert_scales` scales each selected expert's effective lambda to `lam * scale[e]`
    (used by `--expert-weight-mode affinity_gamma`). Any expert not in `expert_ids` OR with
    `abs(lam * scale[e]) < 1e-12` remains 100% bit-exact untouched!

    Works identically on PyTorch `mlp.experts.down_proj` `(256, 2048, 512)` AND C-order NumPy views
    of GGUF `blk.{l}.ffn_down_exps.weight` (`GGML ne = {512, 2048, 256}` -> `(256, 2048, 512)`).
    """
    if W_3d.ndim != 3:
        raise ValueError(f"Expected 3D fused MoE tensor (E, D, M), got shape {tuple(W_3d.shape)}")
    out = W_3d if inplace else W_3d.clone()
    if not expert_ids or abs(float(lam)) < 1e-12:
        return out

    if expert_scales is None:
        sorted_ids = sorted({int(e) for e in expert_ids})
        lam_arg: Union[float, List[float]] = float(lam)
    else:
        scale_map: Dict[int, float] = {}
        if isinstance(expert_scales, dict):
            for e in expert_ids:
                ei = int(e)
                scale_map[ei] = float(expert_scales.get(ei, 0.0))
        else:
            if len(expert_scales) != len(expert_ids):
                raise ValueError(
                    f"expert_scales length ({len(expert_scales)}) != expert_ids length ({len(expert_ids)})"
                )
            for e, sc in zip(expert_ids, expert_scales):
                scale_map[int(e)] = float(sc)
        sorted_ids = [e for e in sorted(scale_map) if abs(float(lam) * scale_map[e]) >= 1e-12]
        if not sorted_ids:
            return out
        lam_arg = [float(lam) * scale_map[e] for e in sorted_ids]

    idx = torch.tensor(sorted_ids, dtype=torch.long, device=out.device)
    if int(idx.min().item()) < 0 or int(idx.max().item()) >= out.size(0):
        raise IndexError(f"Expert index out of range [0, {out.size(0)}): {sorted_ids}")
    selected = out.index_select(0, idx)
    projected = apply_abliteration_moe_slices(selected, U, lam_arg, norm_mode=norm_mode, eps=eps)
    out.index_copy_(0, idx, projected)
    return out


def reorder_v_heads_qwen4(
    tensor: torch.Tensor,
    dim: int,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_dim: int = 128,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact `llama.cpp` `_reorder_v_heads` (`conversion/qwen.py:558`) for Qwen4 GDN (`16 QK / 32 V`).

    - `inverse=False` (HF -> GGUF): grouped `[G0_v0..v{r-1}, G1_v0..]` -> tiled `[G0_v0, G1_v0, ...]`.
    - `inverse=True`  (GGUF -> HF): tiled -> grouped (exact inverse permutation!).
    """
    if num_k_heads == num_v_heads:
        return tensor
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be a multiple of num_k_heads ({num_k_heads})")
    num_v_per_k = num_v_heads // num_k_heads
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    expected = num_v_heads * head_dim
    if shape[dim] != expected:
        raise ValueError(f"Expected dim {dim} size {expected}, got {shape[dim]} for shape {tuple(shape)}")

    if not inverse:
        new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1 :]
    else:
        new_shape = shape[:dim] + [num_v_per_k, num_k_heads, head_dim] + shape[dim + 1 :]
    t = tensor.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def save_qwen4_abliteration_recipe(path: Path, recipe: Dict[str, Any]) -> Path:
    """Atomically persist `<2 MB` `qwen4_abliteration_recipe.pt`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(recipe)
    payload.setdefault("schema_version", RECIPE_SCHEMA_VERSION)
    payload.setdefault("round_bf16_after_lora", True)
    if "layer_bases" in payload:
        payload["layer_bases"] = {
            int(k): v.detach().to(device="cpu", dtype=torch.float32).contiguous()
            for k, v in payload["layer_bases"].items()
        }
    if "selected_experts" in payload and isinstance(payload["selected_experts"], dict):
        payload["selected_experts"] = {
            int(k): [int(e) for e in v] for k, v in payload["selected_experts"].items()
        }
    if "selected_expert_weights" in payload and isinstance(payload["selected_expert_weights"], dict):
        payload["selected_expert_weights"] = {
            int(k): {int(e): float(w) for e, w in v.items()}
            for k, v in payload["selected_expert_weights"].items()
        }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)
    return path


def load_qwen4_abliteration_recipe(path: Path) -> Dict[str, Any]:
    """Load and validate an exported `qwen4_abliteration_recipe.pt` or `edit_basis.safetensors`."""
    p = Path(path)
    if p.suffix.lower() == ".safetensors":
        return load_edit_basis_safetensors(p)
    data = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "layer_bases" not in data or "params" not in data:
        raise ValueError(f"Invalid Qwen4 abliteration recipe at {path}: missing 'layer_bases' or 'params'")
    ver = data.get("schema_version")
    if ver != RECIPE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported recipe schema_version={ver!r} (expected {RECIPE_SCHEMA_VERSION!r})")
    data["layer_bases"] = {int(k): v.to(dtype=torch.float32) for k, v in data["layer_bases"].items()}
    if "layer_lambdas" in data and isinstance(data["layer_lambdas"], dict):
        data["layer_lambdas"] = {int(k): v for k, v in data["layer_lambdas"].items()}
    if "selected_experts" in data and isinstance(data["selected_experts"], dict):
        data["selected_experts"] = {int(k): [int(e) for e in v] for k, v in data["selected_experts"].items()}
    if "selected_expert_weights" in data and isinstance(data["selected_expert_weights"], dict):
        data["selected_expert_weights"] = {
            int(k): {int(e): float(w) for e, w in v.items()}
            for k, v in data["selected_expert_weights"].items()
        }
    return data


def get_qwen4_tensor_abliteration_spec(
    tensor_name: str,
    recipe: Dict[str, Any],
) -> Optional[Tuple[torch.Tensor, float, NormMode, Optional[List[int]]]]:
    """Return `(U_l, lam, norm_mode, expert_ids_or_None)` for a Qwen4 HF/GGUF target tensor, or `None`."""
    classified = classify_qwen4_target_tensor(tensor_name)
    if classified is None:
        return None
    layer_idx, group = classified
    bases = recipe.get("layer_bases") or {}
    if layer_idx not in bases:
        return None

    params = recipe["params"]
    norm_mode: NormMode = str(recipe.get("norm_mode") or params.get("norm_mode") or "col_norm")  # type: ignore[assignment]

    lambdas_tbl = recipe.get("layer_lambdas")
    if lambdas_tbl is not None and layer_idx in lambdas_tbl and group in lambdas_tbl[layer_idx]:
        lam = float(lambdas_tbl[layer_idx][group])
    else:
        prof = layer_profile(
            layer_idx,
            float(params["layer_start"]),
            float(params["layer_peak"]),
            float(params["layer_end"]),
        )
        lam = float(params.get(f"w_{group}", 0.0)) * prof

    if abs(lam) < 1e-12:
        return None

    if group == "moe_down":
        sel_map = recipe.get("selected_experts") or {}
        expert_ids = [int(e) for e in sel_map.get(layer_idx, [])]
        if not expert_ids:
            return None
        return bases[layer_idx], lam, norm_mode, expert_ids

    return bases[layer_idx], lam, norm_mode, None


def get_qwen4_tensor_abliteration_expert_scales(
    tensor_name: str,
    recipe: Dict[str, Any],
    expert_ids: Optional[Sequence[int]] = None,
) -> Optional[List[float]]:
    """Return per-expert scale vector aligned with `expert_ids` when `selected_expert_weights` is present, else `None`."""
    w_map = recipe.get("selected_expert_weights")
    if not isinstance(w_map, dict) or not w_map:
        return None
    classified = classify_qwen4_target_tensor(tensor_name)
    if classified is None or classified[1] != "moe_down":
        return None
    layer_idx = classified[0]
    layer_w = w_map.get(layer_idx)
    if not isinstance(layer_w, dict):
        return None
    if expert_ids is None:
        expert_ids = (recipe.get("selected_experts") or {}).get(layer_idx, [])
    if not expert_ids:
        return None
    return [float(layer_w.get(int(e), 0.0)) for e in expert_ids]


def export_edit_basis_safetensors(
    path: Path,
    recipe: Dict[str, Any],
    num_experts: int = 256,
) -> Path:
    """Export a tiny (`~400–740 KB`), pickle-free `edit_basis.safetensors` reproducing exact Variant C weights.

    Stored tensors per layer `l`:
      - `layer_{l}.basis`:        FP32 `(D, r)` orthonormal 4-HC refusal basis `U_l`.
      - `layer_{l}.routed_scale`: FP32 `(E,)` normalized per-expert affinity weight in `[0, 1]`
                                  (strictly `0.0` for all `E - K_e` unselected experts!).
      - `layer_{l}.routed_alpha`: FP32 `(E,)` effective routed lambda `lam_moe[l] * routed_scale[e]`
                                  (convenient self-describing inspection tensor, strictly `0.0` outside top-`K_e`).

    Stored JSON metadata:
      - `format`, `schema_version`, `model_id`, `norm_mode`, `rank`, `use_biprojection`,
        `expert_weight_mode`, `round_bf16_after_lora`, `num_layers`, `num_experts`,
        `params_json`, `layer_lambdas_json`.
    """
    from safetensors.torch import save_file

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bases: Dict[int, torch.Tensor] = {int(k): v for k, v in (recipe.get("layer_bases") or {}).items()}
    layer_lambdas: Dict[int, Dict[str, float]] = {
        int(k): {str(g): float(val) for g, val in v.items()}
        for k, v in (recipe.get("layer_lambdas") or {}).items()
    }
    sel_experts: Dict[int, List[int]] = {
        int(k): [int(e) for e in v] for k, v in (recipe.get("selected_experts") or {}).items()
    }
    sel_weights_raw = recipe.get("selected_expert_weights")
    sel_weights: Dict[int, Dict[int, float]] = (
        {int(k): {int(e): float(w) for e, w in v.items()} for k, v in sel_weights_raw.items()}
        if isinstance(sel_weights_raw, dict)
        else {}
    )

    # Infer safe `num_experts` covering every referenced expert index
    max_e = max(
        [int(num_experts) - 1]
        + [e for exps in sel_experts.values() for e in exps]
        + [e for wm in sel_weights.values() for e in wm]
    )
    eff_num_experts = max(1, max_e + 1)

    tensors: Dict[str, torch.Tensor] = {}
    for li in sorted(bases):
        u_l = bases[li].detach().to(device="cpu", dtype=torch.float32).contiguous()
        tensors[f"layer_{li}.basis"] = u_l

        scale_vec = torch.zeros((eff_num_experts,), dtype=torch.float32)
        lam_moe = float((layer_lambdas.get(li) or {}).get("moe_down", 0.0))
        if li in sel_weights:
            for e, sc in sel_weights[li].items():
                if 0 <= int(e) < eff_num_experts and float(sc) > 0.0:
                    scale_vec[int(e)] = float(sc)
        else:
            for e in sel_experts.get(li, []):
                if 0 <= int(e) < eff_num_experts:
                    scale_vec[int(e)] = 1.0
        tensors[f"layer_{li}.routed_scale"] = scale_vec
        tensors[f"layer_{li}.routed_alpha"] = (scale_vec * lam_moe).to(dtype=torch.float32)

    params = dict(recipe.get("params") or {})
    norm_mode = str(recipe.get("norm_mode") or params.get("norm_mode") or "col_norm")
    metadata: Dict[str, str] = {
        "format": EDIT_BASIS_FORMAT_VERSION,
        "schema_version": str(recipe.get("schema_version") or RECIPE_SCHEMA_VERSION),
        "model_id": str(recipe.get("model_id") or ""),
        "norm_mode": norm_mode,
        "rank": str(int(recipe.get("rank") or params.get("rank") or 1)),
        "use_biprojection": "true" if bool(recipe.get("use_biprojection", params.get("use_biprojection", True))) else "false",
        "expert_weight_mode": str(recipe.get("expert_weight_mode") or params.get("expert_weight_mode") or ("affinity_gamma" if sel_weights else "uniform")),
        "round_bf16_after_lora": "true" if bool(recipe.get("round_bf16_after_lora", True)) else "false",
        "num_layers": str(len(bases)),
        "num_experts": str(eff_num_experts),
        "params_json": json.dumps(params, sort_keys=True),
        "layer_lambdas_json": json.dumps({str(k): v for k, v in sorted(layer_lambdas.items())}, sort_keys=True),
    }

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    save_file(tensors, str(tmp_path), metadata=metadata)
    os.replace(tmp_path, out_path)
    return out_path


def load_edit_basis_safetensors(path: Path) -> Dict[str, Any]:
    """Load `edit_basis.safetensors` into a canonical Variant C recipe dict for bit-exact reconstruction."""
    from safetensors import safe_open

    p = Path(path)
    layer_bases: Dict[int, torch.Tensor] = {}
    selected_experts: Dict[int, List[int]] = {}
    selected_expert_weights: Dict[int, Dict[int, float]] = {}

    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        fmt = meta.get("format")
        if fmt != EDIT_BASIS_FORMAT_VERSION:
            raise ValueError(f"Unsupported edit_basis format={fmt!r} at {p} (expected {EDIT_BASIS_FORMAT_VERSION!r})")

        params = json.loads(meta.get("params_json") or "{}")
        raw_lams = json.loads(meta.get("layer_lambdas_json") or "{}")
        layer_lambdas: Dict[int, Dict[TargetGroup, float]] = {
            int(k): {str(g): float(val) for g, val in v.items()}  # type: ignore[misc]
            for k, v in raw_lams.items()
        }
        keys = set(f.keys())
        layer_ids = sorted(
            int(m.group(1))
            for k in keys
            for m in [re.match(r"^layer_(\d+)\.basis$", k)]
            if m is not None
        )
        for li in layer_ids:
            layer_bases[li] = f.get_tensor(f"layer_{li}.basis").to(dtype=torch.float32)
            scale_key = f"layer_{li}.routed_scale"
            alpha_key = f"layer_{li}.routed_alpha"
            if scale_key in keys:
                svec = f.get_tensor(scale_key).to(dtype=torch.float32)
                nz = torch.nonzero(svec.abs() >= 1e-12, as_tuple=False).reshape(-1).tolist()
                selected_experts[li] = [int(e) for e in nz]
                selected_expert_weights[li] = {int(e): float(svec[int(e)].item()) for e in nz}
            elif alpha_key in keys:
                avec = f.get_tensor(alpha_key).to(dtype=torch.float32)
                lam_moe = float((layer_lambdas.get(li) or {}).get("moe_down", 1.0))
                nz = torch.nonzero(avec.abs() >= 1e-12, as_tuple=False).reshape(-1).tolist()
                selected_experts[li] = [int(e) for e in nz]
                denom = lam_moe if abs(lam_moe) >= 1e-12 else 1.0
                selected_expert_weights[li] = {int(e): float(avec[int(e)].item()) / denom for e in nz}
            else:
                selected_experts[li] = []
                selected_expert_weights[li] = {}

    exp_mode = str(meta.get("expert_weight_mode") or "uniform")
    recipe: Dict[str, Any] = {
        "schema_version": str(meta.get("schema_version") or RECIPE_SCHEMA_VERSION),
        "edit_basis_format": EDIT_BASIS_FORMAT_VERSION,
        "model_id": str(meta.get("model_id") or ""),
        "round_bf16_after_lora": str(meta.get("round_bf16_after_lora", "true")).lower() == "true",
        "norm_mode": str(meta.get("norm_mode") or params.get("norm_mode") or "col_norm"),
        "rank": int(meta.get("rank") or params.get("rank") or 1),
        "use_biprojection": str(meta.get("use_biprojection", "true")).lower() == "true",
        "expert_weight_mode": exp_mode,
        "num_experts": int(meta.get("num_experts") or 256),
        "params": params,
        "layer_bases": layer_bases,
        "layer_lambdas": layer_lambdas,
        "selected_experts": selected_experts,
        "selected_expert_weights": selected_expert_weights,
    }
    return recipe


__all__ = [
    "BasisMode",
    "EDIT_BASIS_FORMAT_VERSION",
    "ExpertWeightMode",
    "NormMode",
    "RECIPE_SCHEMA_VERSION",
    "TargetGroup",
    "apply_abliteration_ggml",
    "apply_abliteration_moe_3d",
    "apply_abliteration_moe_slices",
    "apply_abliteration_weight",
    "build_qwen4_layer_lambdas",
    "classify_qwen4_target_tensor",
    "compute_expert_affinity_weights",
    "compute_mode_split_refusal_basis",
    "compute_refusal_basis",
    "compute_router_differential_scores",
    "export_edit_basis_safetensors",
    "extract_4hc_stream_mean",
    "get_qwen4_tensor_abliteration_expert_scales",
    "get_qwen4_tensor_abliteration_spec",
    "layer_profile",
    "load_edit_basis_safetensors",
    "load_qwen4_abliteration_recipe",
    "orthonormalize_refusal_columns",
    "reorder_v_heads_qwen4",
    "save_qwen4_abliteration_recipe",
    "select_top_k_experts",
    "winsorize_activations",
]
