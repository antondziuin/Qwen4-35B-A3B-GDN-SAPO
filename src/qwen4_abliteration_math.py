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

import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

NormMode = Literal["col_norm", "row_norm", "none"]
TargetGroup = Literal["gdn_out", "full_attn", "shared_mlp", "moe_down"]

RECIPE_SCHEMA_VERSION = "qwen4_variant_c_v1"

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
    lam: float,
    norm_mode: NormMode = "col_norm",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Batched FP32 Variant C operator for selected 3D MoE expert slices of shape `(K, D, M)`.

    Guarantees exact equivalence with calling `apply_abliteration_weight(W_slices[i], U, lam, norm_mode)`
    independently on every expert `i in 0..K-1`, while executing as a single fused GPU/CPU tensor op.
    """
    if W_slices.ndim != 3:
        raise ValueError(f"Expected 3D W_slices (K, D, M), got shape {tuple(W_slices.shape)}")
    if U.ndim != 2 or U.size(0) != W_slices.size(1):
        raise ValueError(f"Basis shape {tuple(U.shape)} incompatible with W_slices {tuple(W_slices.shape)}")
    if norm_mode not in ("col_norm", "row_norm", "none"):
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}")

    orig_dtype = W_slices.dtype
    if W_slices.size(0) == 0 or abs(float(lam)) < 1e-12:
        return W_slices.clone()

    w_f = W_slices.to(dtype=torch.float32)  # (K, D, M)
    u_f = U.to(device=w_f.device, dtype=torch.float32)  # (D, r)
    lam_f = float(lam)

    def _project_batched(x: torch.Tensor) -> torch.Tensor:
        # (K, D, M) -> ut_x = U^T @ x -> (K, r, M) -> U @ ut_x -> (K, D, M)
        ut_x = torch.einsum("dr,kdm->krm", u_f, x)
        return x - lam_f * torch.einsum("dr,krm->kdm", u_f, ut_x)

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

    return w_out.to(dtype=orig_dtype)


def apply_abliteration_moe_3d(
    W_3d: torch.Tensor,
    U: torch.Tensor,
    lam: float,
    expert_ids: Sequence[int],
    norm_mode: NormMode = "col_norm",
    eps: float = 1e-8,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply Variant C abliteration ONLY to selected experts `expert_ids` of fused 3D `down_proj` `(E, D, M)`.

    Works identically on PyTorch `mlp.experts.down_proj` `(256, 2048, 512)` AND C-order NumPy views
    of GGUF `blk.{l}.ffn_down_exps.weight` (`GGML ne = {512, 2048, 256}` -> `(256, 2048, 512)`).
    Unselected experts remain 100% bit-exact untouched!
    """
    if W_3d.ndim != 3:
        raise ValueError(f"Expected 3D fused MoE tensor (E, D, M), got shape {tuple(W_3d.shape)}")
    out = W_3d if inplace else W_3d.clone()
    if not expert_ids or abs(float(lam)) < 1e-12:
        return out
    idx = torch.tensor(sorted({int(e) for e in expert_ids}), dtype=torch.long, device=out.device)
    if int(idx.min().item()) < 0 or int(idx.max().item()) >= out.size(0):
        raise IndexError(f"Expert index out of range [0, {out.size(0)}): {expert_ids}")
    selected = out.index_select(0, idx)
    projected = apply_abliteration_moe_slices(selected, U, lam, norm_mode=norm_mode, eps=eps)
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
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)
    return path


def load_qwen4_abliteration_recipe(path: Path) -> Dict[str, Any]:
    """Load and validate an exported `qwen4_abliteration_recipe.pt`."""
    data = torch.load(str(path), map_location="cpu", weights_only=False)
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


__all__ = [
    "NormMode",
    "RECIPE_SCHEMA_VERSION",
    "TargetGroup",
    "apply_abliteration_ggml",
    "apply_abliteration_moe_3d",
    "apply_abliteration_moe_slices",
    "apply_abliteration_weight",
    "build_qwen4_layer_lambdas",
    "classify_qwen4_target_tensor",
    "compute_refusal_basis",
    "compute_router_differential_scores",
    "extract_4hc_stream_mean",
    "get_qwen4_tensor_abliteration_spec",
    "layer_profile",
    "load_qwen4_abliteration_recipe",
    "reorder_v_heads_qwen4",
    "save_qwen4_abliteration_recipe",
    "select_top_k_experts",
    "winsorize_activations",
]
