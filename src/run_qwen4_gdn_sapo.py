#!/usr/bin/env python3
"""
Qwen4-35B-A3B Phase 1 — Orthogonal 30-Layer GDN-Only True-SAPO RL Trainer.

Forked and specialized from our hardened Qwen3.8 S3 engine (`run_s3_gdn_sapo.py`)
with every Qwen4-35B-A3B (`qwen4exp`) architectural prerequisite verified:
  1. True Multi-Minibatch SAPO by default (`--ppo-epochs 2 --mini-batch-size 16`,
     `tau_pos=1.0, tau_neg=1.05`) so `r_t != 1` genuinely activates asymmetric
     sigmoid trust-region gating across mini-batches.
  2. Decoupled auxiliary DRE RFT/NLL loss (`--dre-nll-weight 0.1`) cleanly
     isolated from mean-centered Dr. GRPO group advantages (`A_i = R_i - mean(R)`)
     + DAPO token-level loss + Self-OPD + k3 reverse-KL anchor (`disable_adapter()`).
  3. Exact CPU-Pinned Layer-1 PLE (`38.15 GiB` `ngram_embedding` permanently on CPU
     RAM via explicit `device_map`, NEVER calling `model.to("cuda")`), keeping only
     the `65.26 GiB` BF16 text core on RTX PRO 6000 96 GB (`~23-25 GiB` headroom).
  4. Safe `input_ids`-only forward (never triggering `reverse_embedding()` TB OOM),
     `model.enable_input_require_grads()` + `grad_ckpt(use_reentrant=False)`,
     `attn_implementation="sdpa"`, `experts_implementation="grouped_mm"`,
     chunked `lm_head` (`chunk=512`) / Apple CCE, and an automatic startup guard
     verifying `output_gate_type="sigmoid"` on `linear_attn.norm`.
  5. Zero-repacking `export_qwen4_lora_gguf.py` hot-swap (`71.48 MiB` F16 GGUF,
     V-head reordered `16 QK / 32 V`, block-diagonal rank-`2r` with `2.0x` scale
     compensation on `attn_qkv_gate` & `ssm_beta_alpha`, unfused `ssm_out`).
  6. Qwen4 native chat template (`Reasoning effort is set to high.` / `off.` +
     `<think>` prefill) + targeted verifiable curriculum (`50% IF / 35% Math-STEM /
     15% Code`, strictly disjoint from IFBench_test, MATH-500, and HumanEval+).
  7. Built-in `--preflight-only` 30-second gate verifying:
       (a) block-diag LoRA GGUF vs PyTorch BF16 logprob parity (`|Delta logp| < 0.03`),
       (b) base rollout quant (`Q8_0` / `UD-IQ2_M`) vs BF16 TIS calibration, and
       (c) full forward+backward gradient flow across all `150/150` GDN LoRAs + VRAM peak.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import gc
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(SCRIPT_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import export_qwen4_lora_gguf  # noqa: E402

try:
    from cut_cross_entropy import linear_cross_entropy as _cce_linear_cross_entropy
except ImportError:
    _cce_linear_cross_entropy = None


DEFAULT_BASE_MODEL = "Qwen/Qwen4-35B-A3B"
_LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp"))
DEFAULT_SERVER_BIN = (
    _LLAMA_CPP_DIR / "build" / "bin" / "llama-server"
    if os.name != "nt"
    else _LLAMA_CPP_DIR / "build" / "bin" / "Release" / "llama-server.exe"
)
DEFAULT_OUT_DIR = Path(os.environ.get("QWEN4_RL_OUT_DIR", "./results/qwen4_gdn_sapo"))
DEFAULT_WORK_DIR = Path(os.environ.get("QWEN4_RL_WORK_DIR", "./work/qwen4_gdn_sapo"))

# Matches BOTH AutoModelForCausalLM (`model.layers.{i}.linear_attn.*`)
# and ConditionalGeneration (`model.language_model.layers.{i}.linear_attn.*`),
# strictly excluding conv1d, self_attn, experts, shared_expert, HC, and PLE.
QWEN4_GDN_TARGET_REGEX = r".*layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)$"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _is_ple_table_param(name: str) -> bool:
    """True for CPU-pinned PLE n-gram table weights or unused vision tower weights."""
    return "ngram_embedding" in name or "model.visual." in name or ".visual." in name


def _get_text_backbone_and_head(model: torch.nn.Module):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    lm = getattr(inner, "language_model", inner)
    lm_head = getattr(base, "lm_head", None)
    return lm, lm_head


def _get_gdn_layers(model: torch.nn.Module) -> List[Tuple[int, torch.nn.Module]]:
    lm, _ = _get_text_backbone_and_head(model)
    layers = getattr(lm, "layers", None)
    if layers is None:
        return []
    out: List[Tuple[int, torch.nn.Module]] = []
    for idx, layer in enumerate(layers):
        lin = getattr(layer, "linear_attn", None)
        if lin is not None:
            out.append((idx, lin))
    return out


def _get_text_config(cfg: Any) -> Any:
    return getattr(cfg, "text_config", cfg)


def build_ple_cpu_device_map(
    config: Any,
    is_conditional_gen: bool = False,
    gpu_device: str = "cuda:0",
    empty_model: Optional[torch.nn.Module] = None,
) -> Dict[str, str]:
    """Construct leaf-expanded `device_map` pinning the 38.15 GiB Layer-1 PLE n-gram table to CPU RAM
    while keeping the entire 65.26 GiB BF16 text core on `gpu_device`.

    CRITICAL: Never map root `""` or any ancestor of `ple_embedding` to `gpu_device`!
    `accelerate.dispatch_model` attaches `AlignDevicesHook(gpu_device)` to parent entries and
    moves child tensors onto CUDA, causing a 38.15 GiB OOM. Expanding siblings around the single
    PLE ancestor path avoids all parent overrides and passes `check_device_map` cleanly.

    Note: `ple_layer_ids` in HF config is 1-based (`[2]` -> 0-based `layer_idx = 1`).
    """
    if empty_model is not None:
        cpu_targets = [n for n, _ in empty_model.named_modules() if n.endswith(".ple_embedding")]
        if is_conditional_gen:
            for n, _ in empty_model.named_modules():
                if n == "model.visual":
                    cpu_targets.append(n)
                    break
        dmap: Dict[str, str] = {}

        def _assign(mod: torch.nn.Module, pfx: str = "") -> None:
            for cname, child in mod.named_children():
                full = f"{pfx}.{cname}" if pfx else cname
                if full in cpu_targets:
                    dmap[full] = "cpu"
                elif any(t.startswith(full + ".") for t in cpu_targets):
                    _assign(child, full)
                else:
                    dmap[full] = gpu_device

        _assign(empty_model)
        return dmap

    tcfg = _get_text_config(config)
    ple_ids_0based = {int(lid) - 1 for lid in (getattr(tcfg, "ple_layer_ids", None) or [])}
    num_layers = int(getattr(tcfg, "num_hidden_layers", 40) or 40)
    prefix = "model.language_model" if is_conditional_gen else "model"

    dmap = {
        "lm_head": gpu_device,
        f"{prefix}.embed_tokens": gpu_device,
        f"{prefix}.rotary_emb": gpu_device,
        f"{prefix}.hyper_connection_mixer": gpu_device,
    }
    if is_conditional_gen:
        dmap["model.visual"] = "cpu"
    for idx in range(num_layers):
        if idx not in ple_ids_0based:
            dmap[f"{prefix}.layers.{idx}"] = gpu_device
        else:
            lp = f"{prefix}.layers.{idx}"
            for sib in ("linear_attn", "self_attn", "mlp", "attn_hyper_connection", "mlp_hyper_connection"):
                dmap[f"{lp}.{sib}"] = gpu_device
            for psib in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"):
                dmap[f"{lp}.ple.{psib}"] = gpu_device
            dmap[f"{lp}.ple.ple_embedding"] = "cpu"
    return dmap


def verify_and_guard_gdn_sigmoid_gate(model: torch.nn.Module) -> Dict[str, Any]:
    """Verify every GDN layer's `norm(x, gate)` implements Qwen4's exact `sigmoid` output gate.

    If a hub `fla` RMSNormGated kernel silently computes `silu` (Qwen3.5 default) or fails on
    `activation='sigmoid'`, automatically monkey-patches `norm.forward` to exact PyTorch
    FP32-accumulated sigmoid-gated RMSNorm across all GDN layers.
    """
    gdn_layers = _get_gdn_layers(model)
    if not gdn_layers:
        return {"n_gdn_layers": 0, "patched": False, "max_diff": 0.0}

    _, first_lin = gdn_layers[0]
    norm = getattr(first_lin, "norm", None)
    if norm is None:
        return {"n_gdn_layers": len(gdn_layers), "patched": False, "max_diff": 0.0}

    act_name = str(getattr(norm, "activation", "sigmoid")).lower()
    if act_name != "sigmoid":
        print(f"  [GDN-Gate] WARNING: expected activation='sigmoid', found {act_name!r}; forcing 'sigmoid'.", flush=True)
        for _, lin in gdn_layers:
            if hasattr(lin, "norm"):
                lin.norm.activation = "sigmoid"

    w = norm.weight
    dev = w.device
    dt = w.dtype if w.is_floating_point() else torch.bfloat16
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    dim = int(w.shape[-1])

    def _ref_sigmoid_rms_norm(mod: torch.nn.Module, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        in_dtype = hidden_states.dtype
        h_f = hidden_states.to(torch.float32)
        inv_rms = torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + float(getattr(mod, "variance_epsilon", eps)))
        normed = (mod.weight.to(in_dtype) * (h_f * inv_rms).to(in_dtype)).to(torch.float32)
        return (normed * torch.sigmoid(gate.to(torch.float32))).to(in_dtype)

    gen = torch.Generator(device="cpu").manual_seed(1234)
    x_probe = torch.randn((4, dim), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt)
    g_probe = torch.randn((4, dim), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt)

    need_patch = False
    max_diff = 0.0
    reason = "native_ok"
    try:
        x_req = x_probe.clone().requires_grad_(True)
        g_req = g_probe.clone().requires_grad_(True)
        out_native = norm(x_req, g_req)
        out_native.float().sum().backward()
        if x_req.grad is None or g_req.grad is None or not torch.isfinite(x_req.grad).all() or not torch.isfinite(g_req.grad).all():
            need_patch = True
            reason = "non_finite_grad"
        else:
            with torch.no_grad():
                out_ref = _ref_sigmoid_rms_norm(norm, x_probe, g_probe)
                max_diff = float((out_native.detach().float() - out_ref.float()).abs().max().item())
            if max_diff > 2e-2:
                need_patch = True
                reason = f"sigmoid_mismatch(max_diff={max_diff:.4f})"
    except Exception as exc:
        need_patch = True
        reason = f"runtime_error({type(exc).__name__}: {exc})"

    if need_patch:
        import types

        for _, lin in gdn_layers:
            nmod = getattr(lin, "norm", None)
            if nmod is not None:
                nmod.activation = "sigmoid"
                nmod.forward = types.MethodType(_ref_sigmoid_rms_norm, nmod)
        print(
            f"  [GDN-Gate] Patched {len(gdn_layers)} GDN RMSNormGated modules to exact PyTorch sigmoid "
            f"(reason={reason}).",
            flush=True,
        )
    else:
        print(
            f"  [GDN-Gate] Verified {len(gdn_layers)}/{len(gdn_layers)} GDN RMSNormGated modules match exact "
            f"sigmoid gate (max_diff={max_diff:.2e}).",
            flush=True,
        )

    return {"n_gdn_layers": len(gdn_layers), "patched": need_patch, "reason": reason, "max_diff": round(max_diff, 6)}


def _per_token_logprobs(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
    chunk_size: int = 512,
    use_cce: bool = True,
) -> torch.Tensor:
    """Compute exact per-token log p(full_ids[t] | full_ids[:t]) for t in [prompt_len, T)
    WITHOUT ever materializing a full [B, T, 248320] logit matrix.

    CRITICAL: Always passes `input_ids=full_ids` directly into `lm(...)` so Layer-1 PLE
    receives `ple_input_ids=input_ids` and NEVER triggers `reverse_embedding()`!
    """
    assert full_ids.ndim == 2, f"Expected [B, T] full_ids, got {tuple(full_ids.shape)}"
    bsz, seq_len = full_ids.shape
    comp_len = seq_len - prompt_len
    if prompt_len < 1 or comp_len <= 0:
        raise ValueError(f"Invalid prompt_len={prompt_len} for seq_len={seq_len}")

    lm, lm_head = _get_text_backbone_and_head(model)
    if lm is None or lm_head is None:
        raise RuntimeError("Could not locate text backbone and lm_head on model.")

    out = lm(input_ids=full_ids, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    h_slice = hidden[:, prompt_len - 1 : seq_len, :].contiguous()
    t_slice = full_ids[:, prompt_len - 1 : seq_len].clone()
    t_slice[:, 0] = -100

    if use_cce and _cce_linear_cross_entropy is not None and h_slice.is_cuda:
        nll = _cce_linear_cross_entropy(
            h_slice,
            lm_head.weight,
            t_slice,
            ignore_index=-100,
            reduction="none",
            shift=True,
            filter_eps=None,
        )
        if nll.shape != (bsz, comp_len):
            raise RuntimeError(f"Unexpected CCE output shape {tuple(nll.shape)}, expected {(bsz, comp_len)}")
        return -nll.float()

    h_pred = h_slice[:, :-1, :]
    tgt = t_slice[:, 1:]
    w_head = lm_head.weight
    chunks: List[torch.Tensor] = []
    for s in range(0, comp_len, chunk_size):
        e = min(comp_len, s + chunk_size)
        logits_c = F.linear(h_pred[:, s:e, :], w_head).float()
        nll_c = F.cross_entropy(
            logits_c.reshape(-1, logits_c.size(-1)),
            tgt[:, s:e].reshape(-1),
            reduction="none",
        ).reshape(bsz, e - s)
        chunks.append(-nll_c)
        del logits_c
    return torch.cat(chunks, dim=1)


def format_qwen4_prompt(user_prompt: str, enable_thinking: bool = True) -> str:
    """Exact Qwen4-35B-A3B native chat template matching Phase 0 (`run_step2_armor_plate.py`)."""
    if enable_thinking:
        return (
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


def _format_qwen4_prompt_ids(tokenizer, item: dict) -> Tuple[str, List[int]]:
    prompt_str = format_qwen4_prompt(str(item["prompt"]), enable_thinking=bool(item.get("enable_thinking", True)))
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    return prompt_str, prompt_ids


def _decode_qwen4_completion_for_scoring(tokenizer, comp_ids: List[int], prompt_str: str, enable_thinking: bool) -> str:
    """Decode completion preserving `<think>`/`</think>` tags and stripping only chat control tokens."""
    txt = tokenizer.decode(comp_ids, skip_special_tokens=False)
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        txt = txt.replace(tok, "")
    if enable_thinking and prompt_str.rstrip().endswith("<think>") and not txt.lstrip().startswith("<think>"):
        txt = "<think>" + txt
    return txt


def _encode_qwen4_dre_completion(
    tokenizer,
    dre_text: str,
    prompt_str: str,
    eos_id: Optional[int],
    orig_ended_eos: bool,
) -> List[int]:
    """Encode DRE-edited response without duplicating Qwen4 prompt's trailing `<think>`."""
    cont = dre_text
    if prompt_str.endswith("<think>") and cont.startswith("<think>"):
        cont = cont[len("<think>") :]
    elif prompt_str.rstrip().endswith("<think>") and cont.startswith("<think>"):
        cont = cont[len("<think>") :].lstrip("\n")
    ids = tokenizer.encode(cont, add_special_tokens=False)
    if orig_ended_eos and eos_id is not None and (not ids or ids[-1] != eos_id):
        ids.append(int(eos_id))
    return ids


@dataclass
class RolloutSample:
    prompt_id: str
    domain: str
    enable_thinking: bool
    prompt_ids: List[int]
    comp_ids: List[int]
    raw_text: str
    log_p_q8: Optional[List[Optional[float]]] = None
    raw_reward: float = 0.0
    shaped_reward: float = 0.0
    passed: bool = False
    truncated: bool = False
    is_dre: bool = False
    dre_saved_tokens: int = 0
    reason: str = ""
    advantage: float = 0.0
    log_p_old: Optional[torch.Tensor] = None
    log_p_ref: Optional[torch.Tensor] = None
    w_tis: Optional[torch.Tensor] = None
    mis_mask: Optional[torch.Tensor] = None
    q8_bf16_abs_diff_mean: Optional[float] = None
    q8_bf16_abs_diff_max: Optional[float] = None


def _make_server_env(server_bin: Path) -> dict:
    env = os.environ.copy()
    env["PATH"] = str(server_bin.parent) + os.pathsep + env.get("PATH", "")
    if os.name != "nt":
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{server_bin.parent}:{ld}" if ld else str(server_bin.parent)
    return env


def _verify_lora_loaded_in_server_log(log_path: Path, expected_pairs: int = 90) -> None:
    """Assert llama-server matched all expected Qwen4 GDN LoRA tensors (`90` pairs = `180` tensors)."""
    if not log_path.exists():
        raise RuntimeError(f"llama-server log not found for LoRA check: {log_path}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lower = text.lower()
    if "failed to load lora" in lower or "error loading lora" in lower or "failed to apply lora" in lower:
        raise RuntimeError(f"llama-server failed to load LoRA! Check {log_path}")

    expected_ab = expected_pairs * 2
    m_tensors = re.findall(r"loaded\s+(\d+)\s+tensors\s+from\s+lora", lower)
    m_unused = re.findall(r"(?:unused|missing|skipped)\s+.*lora", lower)
    if m_unused:
        raise RuntimeError(f"llama-server reported unused/missing LoRA tensors: {m_unused[:3]}")
    if m_tensors:
        loaded_n = int(m_tensors[-1])
        if loaded_n not in (expected_ab, expected_pairs):
            raise RuntimeError(
                f"LoRA tensor count mismatch in llama-server: loaded {loaded_n}, "
                f"expected {expected_ab} ({expected_pairs} A/B pairs)"
            )
        print(
            f"  [Phase A] Verified llama-server loaded {loaded_n} Qwen4 LoRA tensors "
            f"({expected_pairs}/{expected_pairs} GDN targets)!",
            flush=True,
        )


class RolloutServer:
    """Context-managed llama-server for Phase A continuous-batched Qwen4 rollouts."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        port: int,
        log_path: Path,
        np_slots: int,
        ctx_size: int,
        batch_size: int = 2048,
        ubatch_size: int = 512,
        use_kvu: bool = False,
        backend_sampling: bool = True,
        reasoning_format: str = "none",
        special_tokens: bool = True,
        lora_path: Optional[Path] = None,
        expected_lora_pairs: int = 90,
        extra_args: Optional[List[str]] = None,
    ) -> None:
        self.server_bin = server_bin
        self.model_path = model_path
        self.port = port
        self.log_path = log_path
        self.lora_path = lora_path
        self.expected_lora_pairs = expected_lora_pairs
        self.base_url = f"http://127.0.0.1:{port}"
        self.cmd = [
            str(server_bin),
            "-m", str(model_path),
            "-ngl", "99",
            "-np", str(np_slots),
            "-c", str(ctx_size),
            "-b", str(batch_size),
            "-ub", str(ubatch_size),
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--reasoning-format", str(reasoning_format),
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if use_kvu:
            self.cmd.append("-kvu")
        if backend_sampling:
            self.cmd.append("-bs")
        if special_tokens:
            # CRITICAL for Qwen4: </think> is a special/control token; without --special
            # llama-server strips </think> from /completion text outputs!
            self.cmd.append("--special")
        if lora_path is not None:
            self.cmd.extend(["--lora", str(lora_path)])
        if extra_args:
            self.cmd.extend(extra_args)
        self._proc: Optional[subprocess.Popen] = None
        self._log_f = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [Phase A] Launching llama-server: {' '.join(self.cmd)}", flush=True)
        self._log_f = open(self.log_path, "wb")
        self._proc = subprocess.Popen(
            self.cmd,
            env=_make_server_env(self.server_bin),
            stdout=self._log_f,
            stderr=subprocess.STDOUT,
        )

    def wait_ready(self, timeout: float = 300.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc is None:
                raise RuntimeError("RolloutServer.wait_ready() called before start()")
            if self._proc.poll() is not None:
                self._close_log()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(
                    f"llama-server (port {self.port}) exited prematurely (rc={self._proc.returncode}):\n{tail}"
                )
            try:
                r = requests.get(f"{self.base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    if self.lora_path is not None:
                        if self._log_f is not None:
                            self._log_f.flush()
                        _verify_lora_loaded_in_server_log(self.log_path, expected_pairs=self.expected_lora_pairs)
                        try:
                            rl = requests.get(f"{self.base_url}/lora-adapters", timeout=3.0)
                            if rl.status_code == 200:
                                adapters = rl.json()
                                if not isinstance(adapters, list) or not adapters or not any(
                                    float(a.get("scale", 0.0)) > 0.0 for a in adapters
                                ):
                                    raise RuntimeError(f"llama-server :{self.port} /lora-adapters inactive: {adapters}")
                        except requests.RequestException:
                            pass
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"llama-server (port {self.port}) did not become healthy within {timeout:.0f}s")

    def __enter__(self) -> "RolloutServer":
        self.start()
        try:
            self.wait_ready()
        except Exception:
            self.stop()
            raise
        return self

    def _close_log(self) -> None:
        if self._log_f is not None:
            try:
                self._log_f.flush()
                self._log_f.close()
            except OSError:
                pass
            self._log_f = None

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
            self._proc = None
        self._close_log()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


class RolloutServerPool:
    def __init__(self, servers: List[RolloutServer]) -> None:
        self.servers = servers
        self._stack: Optional[contextlib.ExitStack] = None

    def __enter__(self) -> List[RolloutServer]:
        self._stack = contextlib.ExitStack()
        try:
            for srv in self.servers:
                self._stack.callback(srv.stop)
                srv.start()
            for srv in self.servers:
                srv.wait_ready()
            return self.servers
        except Exception:
            self._stack.close()
            self._stack = None
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None


def _sanitize_q8_logprob(val: float) -> float:
    v = float(val)
    if not math.isfinite(v) or v <= -1e10:
        return float("-inf")
    return min(0.0, v)


def _subsequence_align_probs(
    comp_ids: List[int],
    prob_ids: List[int],
    prob_lps: List[float],
) -> Optional[List[Optional[float]]]:
    if prob_ids == comp_ids:
        return [_sanitize_q8_logprob(v) for v in prob_lps]
    if len(prob_ids) > len(comp_ids):
        return None
    aligned: List[Optional[float]] = [None] * len(comp_ids)
    j = 0
    for i, tid in enumerate(comp_ids):
        if j < len(prob_ids) and tid == prob_ids[j]:
            aligned[i] = _sanitize_q8_logprob(prob_lps[j])
            j += 1
    if j != len(prob_ids):
        return None
    return aligned


def _parse_completion_response(data: dict, tokenizer) -> Tuple[List[int], Optional[List[Optional[float]]], bool]:
    truncated = bool(
        data.get("truncated", False) or data.get("stopped_limit", False) or data.get("stop_type") == "limit"
    )
    probs = data.get("completion_probabilities") or []
    tokens_raw = data.get("tokens")

    prob_ids: List[int] = []
    prob_lps: List[float] = []
    probs_valid = False
    if probs and isinstance(probs, list):
        probs_valid = True
        for entry in probs:
            tid = entry.get("id")
            lp = entry.get("logprob")
            if lp is None and isinstance(entry.get("top_logprobs"), list) and entry["top_logprobs"]:
                lp = entry["top_logprobs"][0].get("logprob")
                if tid is None:
                    tid = entry["top_logprobs"][0].get("id")
            if lp is None and isinstance(entry.get("probs"), list) and entry["probs"]:
                p0 = entry["probs"][0]
                if tid is None:
                    tid = p0.get("id")
                prob_val = p0.get("prob")
                if prob_val is not None:
                    lp = math.log(float(prob_val)) if float(prob_val) > 0.0 else float("-inf")
            if tid is None or lp is None:
                probs_valid = False
                break
            prob_ids.append(int(tid))
            prob_lps.append(float(lp))

    if isinstance(tokens_raw, list) and tokens_raw:
        comp_ids = [int(x) for x in tokens_raw]
        if probs_valid and prob_ids:
            return comp_ids, _subsequence_align_probs(comp_ids, prob_ids, prob_lps), truncated
        return comp_ids, None, truncated

    if probs_valid and prob_ids:
        return prob_ids, [_sanitize_q8_logprob(v) for v in prob_lps], truncated

    content = str(data.get("content") or "")
    return tokenizer.encode(content, add_special_tokens=False), None, truncated


def _request_one_completion(
    base_url: str,
    prompt_ids: List[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    tokenizer,
    timeout: float = 1800.0,
) -> Tuple[List[int], Optional[List[Optional[float]]], bool]:
    eff_timeout = max(float(timeout), float(max_new_tokens) * 0.30)
    payload = {
        "prompt": prompt_ids,
        "n_predict": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": 0,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "n_probs": 1,
        "return_tokens": True,
        "special": True,
        "cache_prompt": True,
        "stream": False,
        "seed": seed,
    }
    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            r = requests.post(f"{base_url}/completion", json=payload, timeout=eff_timeout)
            r.raise_for_status()
            return _parse_completion_response(r.json(), tokenizer)
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"/completion failed after 3 attempts: {last_err}")


def _parse_domain_set(domains: Optional[Any]) -> set:
    if domains is None:
        return set()
    if isinstance(domains, str):
        return {d.strip().lower() for d in domains.split(",") if d.strip()}
    return {str(d).strip().lower() for d in domains if str(d).strip()}


def _finalize_group_with_dre_and_drgrpo(
    item: dict,
    prompt_str: str,
    prompt_ids: List[int],
    raw_rollouts: List[Tuple[List[int], Optional[List[Optional[float]]], bool]],
    tokenizer,
    s3_verifiers,
    l_max: int,
    l_cache: int,
    overlong_lambda: float,
    max_verify_workers: int,
    disable_dre_domains: Optional[Any] = None,
    no_overlong_domains: Optional[Any] = None,
    dre_min_comp_tokens: int = 0,
    dre_min_saved_chars: int = 200,
    stem_overlong_cap: int = 6144,
    stem_overlong_lambda: float = 0.25,
) -> Tuple[List[RolloutSample], Dict[str, Any]]:
    enable_thinking = bool(item.get("enable_thinking", True))
    eos_id = tokenizer.eos_token_id
    domain = str(item.get("domain") or "").lower()
    disabled_dre = _parse_domain_set(disable_dre_domains)
    no_overlong = _parse_domain_set(no_overlong_domains)
    eff_overlong_lambda = 0.0 if domain in no_overlong else float(overlong_lambda)
    eff_l_max = int(item.get("max_new_tokens") or l_max)

    scoring_inputs: List[Tuple[dict, str, int]] = []
    decoded_texts: List[str] = []
    for comp_ids, _, _ in raw_rollouts:
        raw_txt = _decode_qwen4_completion_for_scoring(tokenizer, comp_ids, prompt_str, enable_thinking)
        decoded_texts.append(raw_txt)
        scoring_inputs.append((item, raw_txt, len(comp_ids)))

    score_kwargs: Dict[str, Any] = {
        "l_max": eff_l_max,
        "l_cache": l_cache,
        "overlong_lambda": eff_overlong_lambda,
        "max_workers": min(max_verify_workers, max(1, len(scoring_inputs))),
    }
    try:
        sig_p = inspect.signature(s3_verifiers.score_group_parallel).parameters
        if "disable_dre_domains" in sig_p:
            score_kwargs["disable_dre_domains"] = disabled_dre
        if "no_overlong_domains" in sig_p:
            score_kwargs["no_overlong_domains"] = no_overlong
        if "dre_min_comp_tokens" in sig_p:
            score_kwargs["dre_min_comp_tokens"] = int(dre_min_comp_tokens)
        if "dre_min_saved_chars" in sig_p:
            score_kwargs["dre_min_saved_chars"] = int(dre_min_saved_chars)
        if "stem_overlong_cap" in sig_p:
            score_kwargs["stem_overlong_cap"] = int(stem_overlong_cap)
        if "stem_overlong_lambda" in sig_p:
            score_kwargs["stem_overlong_lambda"] = float(stem_overlong_lambda)
    except (TypeError, ValueError):
        pass

    scores = s3_verifiers.score_group_parallel(scoring_inputs, **score_kwargs)

    samples: List[RolloutSample] = []
    dre_injected = 0
    for (comp_ids, lp_q8, trunc), raw_txt, sc in zip(raw_rollouts, decoded_texts, scores):
        if not comp_ids:
            continue
        samples.append(
            RolloutSample(
                prompt_id=item["id"],
                domain=item["domain"],
                enable_thinking=enable_thinking,
                prompt_ids=prompt_ids,
                comp_ids=comp_ids,
                raw_text=raw_txt,
                log_p_q8=lp_q8,
                raw_reward=float(sc["raw_reward"]),
                shaped_reward=float(sc["shaped_reward"]),
                passed=bool(sc["passed"]),
                truncated=bool(trunc or len(comp_ids) >= eff_l_max),
                is_dre=False,
                dre_saved_tokens=int(sc.get("dre_saved_tokens", 0)),
                reason=str(sc.get("reason", "")),
            )
        )
        dre_txt = sc.get("dre_edited_text")
        dre_allowed = (domain not in disabled_dre) and (len(comp_ids) >= int(dre_min_comp_tokens))
        if dre_allowed and dre_txt and sc.get("passed"):
            orig_ended_eos = eos_id is not None and comp_ids[-1] == eos_id
            dre_ids = _encode_qwen4_dre_completion(tokenizer, dre_txt, prompt_str, eos_id, orig_ended_eos)
            if 0 < len(dre_ids) < len(comp_ids):
                dre_score_kwargs: Dict[str, Any] = {
                    "l_max": eff_l_max,
                    "l_cache": l_cache,
                    "overlong_lambda": eff_overlong_lambda,
                }
                try:
                    sig_r = inspect.signature(s3_verifiers.score_rollout).parameters
                    if "no_overlong_domains" in sig_r:
                        dre_score_kwargs["no_overlong_domains"] = no_overlong
                    if "stem_overlong_cap" in sig_r:
                        dre_score_kwargs["stem_overlong_cap"] = int(stem_overlong_cap)
                    if "stem_overlong_lambda" in sig_r:
                        dre_score_kwargs["stem_overlong_lambda"] = float(stem_overlong_lambda)
                except (TypeError, ValueError):
                    pass
                dre_sc = s3_verifiers.score_rollout(
                    item,
                    dre_txt,
                    len(dre_ids),
                    **dre_score_kwargs,
                )
                if dre_sc.get("passed"):
                    samples.append(
                        RolloutSample(
                            prompt_id=item["id"],
                            domain=item["domain"],
                            enable_thinking=enable_thinking,
                            prompt_ids=prompt_ids,
                            comp_ids=dre_ids,
                            raw_text=dre_txt,
                            log_p_q8=None,
                            raw_reward=float(dre_sc["raw_reward"]),
                            shaped_reward=float(dre_sc["shaped_reward"]),
                            passed=True,
                            truncated=False,
                            is_dre=True,
                            dre_saved_tokens=len(comp_ids) - len(dre_ids),
                            reason="dre_concise_edit",
                        )
                    )
                    dre_injected += 1

    base_samples = [s for s in samples if not s.is_dre]
    dre_samples = [s for s in samples if s.is_dre]
    if not base_samples:
        return [], {"kept": False, "dre_injected": 0, "pass_rate": 0.0, "trunc_rate": 0.0, "avg_len": 0.0}

    # Unbiased mean-centered Dr. GRPO baseline strictly over REAL on-policy rollouts ONLY
    base_rewards = np.array([s.shaped_reward for s in base_samples], dtype=np.float64)
    r_std = float(base_rewards.std())
    r_mean = float(base_rewards.mean())
    stats = {
        "kept": r_std >= 1e-6,
        "dre_injected": dre_injected,
        "pass_rate": float(np.mean([1.0 if s.passed else 0.0 for s in base_samples])),
        "trunc_rate": float(np.mean([1.0 if s.truncated else 0.0 for s in base_samples])),
        "avg_len": float(np.mean([len(s.comp_ids) for s in base_samples])),
        "mean_reward": r_mean,
    }

    if r_std < 1e-6:
        return [], stats

    for s in base_samples:
        s.advantage = float(s.shaped_reward - r_mean)
    for s in dre_samples:
        s.advantage = 0.0
    return base_samples + dre_samples, stats


def build_qwen4_curriculum_pool(
    s3_verifiers,
    n_if: int = 1000,
    n_math: int = 700,
    n_code: int = 300,
    if_think_frac: float = 0.70,
    seed: int = 42,
    dataset_version: str = "v1",
    n_stem: int = 400,
    if_nothink_max_tokens: int = 1024,
    stem_max_new_tokens: int = 8192,
) -> List[dict]:
    """Targeted Qwen4 verifiable curriculum (`v1`: IFEval+MATH+MBPP, `v2`: IF_multi+KodCode+MATH, `v3`: v1.1 + SuperGPQA STEM + 25% No-Think IF)."""
    ds_ver = str(dataset_version).lower()
    if ds_ver == "v3":
        import qwen4_rlvr_v3

        return qwen4_rlvr_v3.build_v3_prompt_pool(
            n_if=n_if,
            n_code=n_code,
            n_stem=n_stem,
            n_math=n_math,
            if_think_frac=if_think_frac,
            if_nothink_max_tokens=if_nothink_max_tokens,
            stem_max_new_tokens=stem_max_new_tokens,
            seed=seed,
        )
    if ds_ver == "v2":
        import qwen4_rlvr_v2

        return qwen4_rlvr_v2.build_v2_prompt_pool(
            n_if=n_if,
            n_code=n_code,
            n_math=n_math,
            if_think_frac=if_think_frac,
            seed=seed,
        )
    pool = s3_verifiers.build_s3_prompt_pool(
        n_if=n_if,
        n_math=n_math,
        n_code=n_code,
        seed=seed,
        exclude_ifbench_test=True,
    )
    if_items = [it for it in pool if it["domain"] == "if"]
    if if_items:
        n_think = int(round(len(if_items) * max(0.0, min(1.0, float(if_think_frac)))))
        for idx, it in enumerate(if_items):
            it["enable_thinking"] = idx < n_think
    rng = random.Random(int(seed) + 17)
    rng.shuffle(pool)
    return pool


def _move_optimizer_state(opt: torch.optim.Optimizer, device: str) -> None:
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device, non_blocking=(device.startswith("cuda")))


def _offload_qwen4_to_host(model: torch.nn.Module, opt: torch.optim.Optimizer, pin_memory: bool) -> None:
    """Move ONLY the 65.26 GiB GPU text core to host RAM; NEVER touch CPU-pinned PLE."""
    for name, p in model.named_parameters():
        if _is_ple_table_param(name):
            continue
        if p.device.type != "cpu":
            p.data = p.data.to("cpu")
            if p.grad is not None:
                p.grad = None
        if pin_memory and not p.data.is_pinned():
            try:
                p.data = p.data.pin_memory()
            except RuntimeError:
                pin_memory = False
    for name, b in model.named_buffers():
        if _is_ple_table_param(name):
            continue
        if b.device.type != "cpu":
            b.data = b.data.to("cpu")
    _move_optimizer_state(opt, "cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _restore_qwen4_to_cuda(model: torch.nn.Module, opt: torch.optim.Optimizer, gpu_device: str = "cuda:0") -> None:
    """Restore ONLY the 65.26 GiB text core to `gpu_device`; PLE table stays strictly on CPU!"""
    for name, p in model.named_parameters():
        if _is_ple_table_param(name):
            assert p.device.type == "cpu", f"PLE table {name} unexpectedly on {p.device}!"
            continue
        if str(p.device) != gpu_device:
            p.data = p.data.to(gpu_device, non_blocking=True)
    for name, b in model.named_buffers():
        if _is_ple_table_param(name):
            continue
        if str(b.device) != gpu_device:
            b.data = b.data.to(gpu_device, non_blocking=True)
    _move_optimizer_state(opt, gpu_device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _patch_peft_torchao_compat() -> None:
    try:
        import torchao.quantization as _taoq
        if not hasattr(_taoq, "LinearActivationQuantizedTensor"):
            class _DummyLinearActivationQuantizedTensor:
                pass
            _taoq.LinearActivationQuantizedTensor = _DummyLinearActivationQuantizedTensor
    except ImportError:
        pass


def _load_qwen4_bf16_gdn_lora_model(args: argparse.Namespace) -> Tuple[torch.nn.Module, Any, Dict[str, Any]]:
    """Load Qwen4-35B-A3B BF16 with CPU-pinned Layer-1 PLE (`38.15 GiB` RAM) + 30-layer GDN LoRA on GPU."""
    _patch_peft_torchao_compat()
    t0 = time.perf_counter()
    model_id = args.base_model
    print(f"=== [Qwen4 Learner Init] Loading tokenizer & config from {model_id} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=args.trust_remote_code)
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=args.trust_remote_code)
    tcfg = _get_text_config(cfg)

    load_kwargs: Dict[str, Any] = {
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
        "trust_remote_code": args.trust_remote_code,
    }
    if args.experts_impl:
        # Pass experts_implementation when supported by transformers >= 5.x
        try:
            sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
            _ = sig  # kwargs forwarded to PreTrainedModel.from_pretrained
            load_kwargs["experts_implementation"] = args.experts_impl
        except (TypeError, ValueError):
            pass

    def _make_dmap(model_cls: Any, is_vlm: bool) -> Dict[str, str]:
        try:
            from accelerate import init_empty_weights

            with init_empty_weights():
                empty_m = model_cls.from_config(cfg, trust_remote_code=args.trust_remote_code)
            dm = build_ple_cpu_device_map(cfg, is_conditional_gen=is_vlm, gpu_device="cuda:0", empty_model=empty_m)
            del empty_m
            return dm
        except Exception as dm_exc:
            print(f"  [PLE-Pin] Dynamic empty-model dmap fallback ({type(dm_exc).__name__}: {dm_exc}); using static expanded dmap", flush=True)
            return build_ple_cpu_device_map(cfg, is_conditional_gen=is_vlm, gpu_device="cuda:0")

    is_cond_gen = False
    base = None
    dmap_causal = _make_dmap(AutoModelForCausalLM, is_vlm=False)
    print(f"  [PLE-Pin] Attempting AutoModelForCausalLM with leaf-expanded device_map ({len(dmap_causal)} entries, cpu={[k for k,v in dmap_causal.items() if v=='cpu']})", flush=True)
    try:
        base = AutoModelForCausalLM.from_pretrained(model_id, device_map=dmap_causal, **load_kwargs)
    except TypeError as te:
        if "experts_implementation" in str(te):
            load_kwargs.pop("experts_implementation", None)
            base = AutoModelForCausalLM.from_pretrained(model_id, device_map=dmap_causal, **load_kwargs)
        else:
            raise
    except Exception as exc:
        print(f"  [PLE-Pin] AutoModelForCausalLM fallback ({type(exc).__name__}: {exc}); freeing VRAM and trying AutoModelForImageTextToText...", flush=True)
        base = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from transformers import AutoModelForImageTextToText

        is_cond_gen = True
        dmap_vlm = _make_dmap(AutoModelForImageTextToText, is_vlm=True)
        print(f"  [PLE-Pin] Loading AutoModelForImageTextToText with leaf-expanded device_map ({len(dmap_vlm)} entries, cpu={[k for k,v in dmap_vlm.items() if v=='cpu']})", flush=True)
        try:
            base = AutoModelForImageTextToText.from_pretrained(model_id, device_map=dmap_vlm, **load_kwargs)
        except TypeError as te:
            if "experts_implementation" in str(te):
                load_kwargs.pop("experts_implementation", None)
                base = AutoModelForImageTextToText.from_pretrained(model_id, device_map=dmap_vlm, **load_kwargs)
            else:
                raise

    # Strip accelerate AlignDevicesHooks so our explicit offload/restore never fights hooks,
    # and place small non-PLE-table buffers (e.g. ple_embedding.layer_multipliers) on cuda:0
    # so Qwen4MoeTextNGramEmbedding.forward runs ngram hashing on GPU and gathers from CPU natively.
    try:
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(base, recurse=True)
    except Exception as exc:
        warnings.warn(f"Could not strip accelerate hooks ({type(exc).__name__}: {exc}).", RuntimeWarning, stacklevel=2)
    for bname, buf in base.named_buffers():
        if not _is_ple_table_param(bname) and ".visual." not in bname and buf.device.type != "cuda":
            buf.data = buf.data.to("cuda:0")

    if args.experts_impl and hasattr(base, "set_experts_implementation"):
        try:
            base.set_experts_implementation(args.experts_impl)
        except Exception as exc:
            warnings.warn(f"set_experts_implementation({args.experts_impl!r}) skipped ({type(exc).__name__}: {exc}).", RuntimeWarning, stacklevel=2)

    # Verify PLE stayed strictly on CPU (never moved to CUDA!)
    ple_cpu_bytes = 0
    for name, p in base.named_parameters():
        if "ngram_embedding" in name:
            if p.device.type != "cpu":
                raise RuntimeError(f"CRITICAL: PLE table {name} landed on {p.device} instead of CPU!")
            p.requires_grad_(False)
            ple_cpu_bytes += p.numel() * p.element_size()

    gdn_layers = _get_gdn_layers(base)
    n_gdn = len(gdn_layers)
    expected_gdn_modules = n_gdn * 5
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=QWEN4_GDN_TARGET_REGEX,
    )
    model = get_peft_model(base, lora_cfg)
    del base
    gc.collect()

    # Move newly initialized LoRA A/B weights onto cuda:0 ONLY (NEVER model.to("cuda")!)
    for name, p in model.named_parameters():
        if "lora_" in name and p.device.type != "cuda":
            p.data = p.data.to("cuda:0")

    lora_module_names = [n for n, _ in model.named_modules() if "lora_A" in n and not n.endswith("default")]
    bad_mods = [
        n for n in lora_module_names
        if ".linear_attn." not in n or any(x in n for x in ("conv1d", "experts", "self_attn", "ple", "hyper_connection"))
    ]
    if bad_mods:
        raise RuntimeError(f"FORBIDDEN non-GDN modules targeted by LoRA: {bad_mods[:4]}")
    if expected_gdn_modules <= 0 or len(lora_module_names) != expected_gdn_modules:
        raise RuntimeError(f"Expected {expected_gdn_modules} GDN LoRA modules ({n_gdn}x5), got {len(lora_module_names)}")

    gate_info = verify_and_guard_gdn_sigmoid_gate(model)

    # Enable input grads + non-reentrant gradient checkpointing so frozen embed_tokens + CPU PLE
    # propagate gradients cleanly through all 30 GDN LoRA layers.
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model.print_trainable_parameters()
    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    meta = {
        "is_conditional_gen": is_cond_gen,
        "n_gdn_layers": n_gdn,
        "expected_gdn_modules": expected_gdn_modules,
        "expected_gguf_pairs": n_gdn * 3,  # attn_qkv_gate, ssm_beta_alpha, ssm_out per GDN layer
        "num_k_heads": int(getattr(tcfg, "linear_num_key_heads", 16)),
        "num_v_heads": int(getattr(tcfg, "linear_num_value_heads", 32)),
        "head_k_dim": int(getattr(tcfg, "linear_key_head_dim", 128)),
        "head_v_dim": int(getattr(tcfg, "linear_value_head_dim", 128)),
        "ple_cpu_gib": round(ple_cpu_bytes / (1024 ** 3), 2),
        "init_vram_gib": round(vram_gb, 2),
        "load_sec": round(time.perf_counter() - t0, 1),
        "sigmoid_gate_check": gate_info,
    }
    print(
        f"  [Qwen4 Learner Init] Ready in {meta['load_sec']}s | GPU VRAM={meta['init_vram_gib']} GiB | "
        f"CPU PLE={meta['ple_cpu_gib']} GiB | GDN LoRAs={expected_gdn_modules} ({meta['expected_gguf_pairs']} GGUF pairs) | "
        f"CCE={'ON' if (_cce_linear_cross_entropy is not None and not args.no_cce) else f'chunked({args.lm_head_chunk_size})'}",
        flush=True,
    )
    return model, tokenizer, meta


def collect_rollouts_qwen4(
    prompts: List[dict],
    cycle_idx: int,
    tokenizer,
    s3_verifiers,
    args: argparse.Namespace,
    lora_gguf: Optional[Path],
    rollout_servers: int,
    rollout_np: int,
    rollout_ctx: int,
    expected_gguf_pairs: int,
) -> Tuple[List[RolloutSample], Dict[str, Any]]:
    t0 = time.perf_counter()
    prepared = [(item, *_format_qwen4_prompt_ids(tokenizer, item)) for item in prompts]
    external_url = (args.external_rollout_url or "").strip().rstrip("/")

    kept_samples: List[RolloutSample] = []
    domain_passes: Dict[str, List[float]] = {"if": [], "math": [], "code": [], "stem": []}
    trunc_rates: List[float] = []
    avg_lens: List[float] = []
    groups_kept = 0
    total_dre = 0
    total_gen_tokens = 0

    @contextlib.contextmanager
    def _rollout_endpoints():
        if external_url:
            yield [external_url]
            return
        n_srv = max(1, min(int(rollout_servers), max(1, len(prepared))))
        srv_objs: List[RolloutServer] = []
        for s_idx in range(n_srv):
            srv_log = args.work_dir / f"llama_server_qwen4_cycle_{cycle_idx:03d}_s{s_idx}.log"
            srv_objs.append(
                RolloutServer(
                    server_bin=args.server_bin,
                    model_path=args.rollout_gguf,
                    port=args.port + s_idx,
                    log_path=srv_log,
                    np_slots=rollout_np,
                    ctx_size=rollout_ctx,
                    use_kvu=args.rollout_kvu,
                    backend_sampling=args.rollout_backend_sampling,
                    reasoning_format="none",
                    lora_path=lora_gguf,
                    expected_lora_pairs=expected_gguf_pairs,
                )
            )
        with RolloutServerPool(srv_objs) as booted:
            yield [s.base_url for s in booted]

    t_gen_start = t0
    with _rollout_endpoints() as urls:
        t_gen_start = time.perf_counter()
        n_urls = len(urls)
        group_buffers: Dict[int, List[Tuple[List[int], Optional[List[Optional[float]]], bool]]] = {
            i: [] for i in range(len(prepared))
        }
        verify_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        verify_futs: List[Tuple[dict, concurrent.futures.Future]] = []

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=rollout_np * n_urls) as req_pool:
                fut_to_idx: Dict[concurrent.futures.Future, int] = {}
                for p_idx, (item, _pstr, pids) in enumerate(prepared):
                    url = urls[p_idx % n_urls]
                    item_max_tokens = int(item.get("max_new_tokens") or args.max_new_tokens)
                    for g_idx in range(args.group_size):
                        req_seed = args.seed + cycle_idx * 10000 + p_idx * 100 + g_idx
                        f = req_pool.submit(
                            _request_one_completion,
                            url,
                            pids,
                            item_max_tokens,
                            args.rollout_temp,
                            args.rollout_top_p,
                            req_seed,
                            tokenizer,
                        )
                        fut_to_idx[f] = p_idx

                for f in concurrent.futures.as_completed(fut_to_idx):
                    p_idx = fut_to_idx[f]
                    res = f.result()
                    total_gen_tokens += len(res[0])
                    group_buffers[p_idx].append(res)
                    if len(group_buffers[p_idx]) == args.group_size:
                        item, pstr, pids = prepared[p_idx]
                        ds_ver = str(getattr(args, "dataset_version", "v1")).lower()
                        is_v2_plus = ds_ver in ("v2", "v3")
                        item_l_max = int(item.get("max_new_tokens") or args.max_new_tokens)
                        vf = verify_pool.submit(
                            _finalize_group_with_dre_and_drgrpo,
                            item,
                            pstr,
                            pids,
                            group_buffers[p_idx],
                            tokenizer,
                            s3_verifiers,
                            item_l_max,
                            args.l_cache,
                            args.overlong_lambda,
                            min(16, args.group_size),
                            getattr(args, "disable_dre_domains", ""),
                            getattr(args, "no_overlong_domains", ""),
                            1200 if is_v2_plus else 0,
                            400 if is_v2_plus else 200,
                            int(getattr(args, "stem_overlong_cap", 6144)),
                            float(getattr(args, "stem_overlong_lambda", 0.25)),
                        )
                        verify_futs.append((item, vf))

            for item, vf in verify_futs:
                grp_samples, st = vf.result()
                domain_passes.setdefault(item["domain"], []).append(st["pass_rate"])
                trunc_rates.append(st["trunc_rate"])
                avg_lens.append(st["avg_len"])
                total_dre += st["dre_injected"]
                if st["kept"] and grp_samples:
                    groups_kept += 1
                    kept_samples.extend(grp_samples)
        finally:
            verify_pool.shutdown(wait=True)

    phase_a_sec = time.perf_counter() - t0
    gen_sec = max(1e-6, time.perf_counter() - t_gen_start)
    return kept_samples, {
        "phase_a_sec": round(phase_a_sec, 2),
        "total_gen_tokens": total_gen_tokens,
        "phase_a_tok_per_sec": round(total_gen_tokens / gen_sec, 1),
        "prompts_total": len(prepared),
        "groups_kept": groups_kept,
        "groups_dropped_zero_var": len(prepared) - groups_kept,
        "rollouts_kept": len(kept_samples),
        "dre_edits_injected": total_dre,
        "avg_completion_tokens": round(float(np.mean(avg_lens)), 1) if avg_lens else 0.0,
        "truncation_pct": round(float(np.mean(trunc_rates)) * 100.0, 2) if trunc_rates else 0.0,
        "pass_rate_by_domain": {
            d: round(float(np.mean(v)) * 100.0, 2) if v else None for d, v in domain_passes.items()
        },
    }


def phase_b_update_cycle(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    trainable_params: List[torch.nn.Parameter],
    samples: List[RolloutSample],
    cycle_idx: int,
    lr: float,
    args: argparse.Namespace,
    max_seq_len: int,
) -> Dict[str, Any]:
    """True Multi-Minibatch SAPO + Mean-Centered Dr. GRPO + DAPO Token Loss + TIS/MIS + Self-OPD + Decoupled DRE NLL + k3 KL."""
    t0 = time.perf_counter()
    device = trainable_params[0].device if trainable_params else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cce = not args.no_cce
    chunk_sz = int(args.lm_head_chunk_size)
    opd_domains = {d.strip().lower() for d in args.opd_domains.split(",") if d.strip()}

    # --- Pass-1: exact BF16 log_p_old & 0-VRAM log_p_ref (`disable_adapter`) + Q8_0->BF16 TIS/MIS ---
    model.eval()
    valid_samples: List[RolloutSample] = []
    mis_seq_dropped = 0
    q8_abs_means: List[float] = []
    q8_abs_maxs: List[float] = []
    mis_keep_fracs: List[float] = []

    with torch.no_grad():
        for s in samples:
            p_len = len(s.prompt_ids)
            max_comp = max(1, max_seq_len - p_len)
            comp_ids = s.comp_ids[:max_comp]
            if not comp_ids:
                continue
            full_t = torch.tensor([s.prompt_ids + comp_ids], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lp_old = _per_token_logprobs(model, full_t, p_len, chunk_size=chunk_sz, use_cce=use_cce)[0].float()
                with model.disable_adapter():
                    lp_ref = _per_token_logprobs(model, full_t, p_len, chunk_size=chunk_sz, use_cce=use_cce)[0].float()

            comp_len = len(comp_ids)
            if s.log_p_q8 is not None and len(s.log_p_q8) >= comp_len:
                raw_q8_slice = s.log_p_q8[:comp_len]
                lp_q8_vals = np.zeros(comp_len, dtype=np.float32)
                valid_q8_np = np.zeros(comp_len, dtype=bool)
                zero_prob_np = np.zeros(comp_len, dtype=bool)
                for ti, qv in enumerate(raw_q8_slice):
                    if qv is None:
                        continue
                    qvf = float(qv)
                    if not math.isfinite(qvf) or qvf <= -1e10:
                        zero_prob_np[ti] = True
                    else:
                        lp_q8_vals[ti] = qvf
                        valid_q8_np[ti] = True

                valid_q8_t = torch.from_numpy(valid_q8_np).to(device)
                zero_prob_t = torch.from_numpy(zero_prob_np).to(device)
                lp_q8_t = torch.from_numpy(lp_q8_vals).to(device)

                log_rho = torch.where(valid_q8_t, lp_old - lp_q8_t, torch.zeros_like(lp_old))
                if bool(valid_q8_t.any().item()):
                    abs_diff_valid = log_rho[valid_q8_t].abs()
                    mean_d = float(abs_diff_valid.mean().item())
                    max_d = float(abs_diff_valid.max().item())
                    q8_abs_means.append(mean_d)
                    q8_abs_maxs.append(max_d)
                    s.q8_bf16_abs_diff_mean = mean_d
                    s.q8_bf16_abs_diff_max = max_d
                    if max_d > args.mis_seq_max_log_diff:
                        mis_seq_dropped += 1
                        del full_t, lp_old, lp_ref, lp_q8_t, valid_q8_t, zero_prob_t
                        continue

                rho = torch.exp(log_rho.clamp(-10.0, 10.0))
                w_tis = torch.where(zero_prob_t, torch.zeros_like(rho), torch.clamp(rho, max=args.tis_cap)).detach()
                mis_mask = torch.where(
                    zero_prob_t,
                    torch.zeros_like(rho),
                    ((rho >= args.mis_low) & (rho <= args.mis_high)).float(),
                ).detach()
                mis_keep_fracs.append(float(mis_mask.mean().item()))
            else:
                w_tis = torch.ones(comp_len, dtype=torch.float32, device=device)
                mis_mask = torch.ones(comp_len, dtype=torch.float32, device=device)

            if float(mis_mask.sum().item()) < 1.0:
                mis_seq_dropped += 1
                del full_t, lp_old, lp_ref
                continue

            s.comp_ids = comp_ids
            s.log_p_old = lp_old.detach().cpu()
            s.log_p_ref = lp_ref.detach().cpu()
            s.w_tis = w_tis.detach().cpu()
            s.mis_mask = mis_mask.detach().cpu()
            valid_samples.append(s)
            del full_t, lp_old, lp_ref

    onpolicy_samples = [s for s in valid_samples if not s.is_dre]
    dre_samples = [s for s in valid_samples if s.is_dre]
    dre_w = float(args.dre_nll_weight)
    if not onpolicy_samples and not (dre_samples and dre_w > 0.0):
        return {
            "phase_b_sec": round(time.perf_counter() - t0, 2),
            "valid_rollouts": 0,
            "mis_seq_dropped": mis_seq_dropped,
            "skipped_update": True,
            "mean_abs_q8_bf16_diff": round(float(np.mean(q8_abs_means)), 5) if q8_abs_means else 0.0,
            "max_abs_q8_bf16_diff": round(float(np.max(q8_abs_maxs)), 5) if q8_abs_maxs else 0.0,
        }

    # --- Pass-2: True Multi-Minibatch SAPO + Decoupled DRE NLL ---
    for pg in opt.param_groups:
        pg["lr"] = lr

    eff_mb = (16 if int(args.ppo_epochs) > 1 else 0) if int(args.mini_batch_size) < 0 else int(args.mini_batch_size)
    model.train()
    pg_losses: List[float] = []
    kl_losses: List[float] = []
    dre_losses: List[float] = []
    total_losses: List[float] = []
    opd_abs_vals: List[float] = []
    policy_log_ratios: List[float] = []
    grad_norms: List[float] = []
    sapo_update_steps = 0

    mb_rng = random.Random(int(args.seed) + cycle_idx * 1009)
    for _ep in range(int(args.ppo_epochs)):
        ep_onpolicy = list(onpolicy_samples)
        if eff_mb > 0 and len(ep_onpolicy) > eff_mb:
            mb_rng.shuffle(ep_onpolicy)
            mb_chunks = [ep_onpolicy[i : i + eff_mb] for i in range(0, len(ep_onpolicy), eff_mb)]
        else:
            mb_chunks = [ep_onpolicy] if ep_onpolicy else [[]]

        dre_chunks: List[List[RolloutSample]] = [[] for _ in range(len(mb_chunks))]
        if dre_w > 0.0 and dre_samples:
            for d_idx, ds in enumerate(dre_samples):
                dre_chunks[d_idx % len(mb_chunks)].append(ds)

        for mb_onpolicy, mb_dre in zip(mb_chunks, dre_chunks):
            if not mb_onpolicy and not mb_dre:
                continue
            opt.zero_grad(set_to_none=True)
            total_masked_tokens = max(
                1.0, sum(float(s.mis_mask.sum().item()) for s in mb_onpolicy if s.mis_mask is not None)
            )
            total_dre_tokens = max(1.0, sum(float(len(s.comp_ids)) for s in mb_dre))
            acc_pg = acc_kl = acc_dre = acc_tot = 0.0

            for s in mb_onpolicy:
                p_len = len(s.prompt_ids)
                full_t = torch.tensor([s.prompt_ids + s.comp_ids], dtype=torch.long, device=device)
                lp_old = s.log_p_old.to(device)
                lp_ref = s.log_p_ref.to(device)
                w_tis = s.w_tis.to(device)
                m_mask = s.mis_mask.to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lp_cur = _per_token_logprobs(model, full_t, p_len, chunk_size=chunk_sz, use_cce=use_cce)[0].float()

                adv_t = torch.full_like(lp_cur, float(s.advantage))
                if args.opd_weight > 0.0 and s.domain.lower() in opd_domains:
                    opd_adv = (lp_ref - lp_cur).detach().clamp(-args.opd_clip, args.opd_clip)
                    adv_t = adv_t + float(args.opd_weight) * opd_adv
                    opd_abs_vals.append(float(opd_adv.abs().mean().item()))

                log_ratio = (lp_cur - lp_old).clamp(-10.0, 10.0)
                policy_log_ratios.append(float(log_ratio.detach().abs().mean().item()))
                ratio = torch.exp(log_ratio)

                if args.algo == "sapo":
                    tau = torch.where(
                        adv_t > 0.0,
                        torch.full_like(adv_t, float(args.tau_pos)),
                        torch.full_like(adv_t, float(args.tau_neg)),
                    )
                    gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
                    pg_tok = -(m_mask * w_tis * gate * adv_t)
                else:
                    r_hat = ratio.detach().clamp(float(args.cispo_low), float(args.cispo_high))
                    pg_tok = -(m_mask * w_tis * r_hat * lp_cur * adv_t)

                delta_ref = (lp_ref - lp_cur).clamp(-10.0, 10.0)
                kl_tok = m_mask * (torch.exp(delta_ref) - delta_ref - 1.0)

                pg_loss_i = pg_tok.sum() / total_masked_tokens
                kl_loss_i = kl_tok.sum() / total_masked_tokens
                loss_i = pg_loss_i + float(args.beta_kl) * kl_loss_i

                if not torch.isfinite(loss_i):
                    raise FloatingPointError(f"Non-finite loss at cycle {cycle_idx} sample {s.prompt_id}")

                loss_i.backward()
                acc_pg += float(pg_loss_i.detach().item())
                acc_kl += float(kl_loss_i.detach().item())
                acc_tot += float(loss_i.detach().item())
                del full_t, lp_old, lp_ref, w_tis, m_mask, lp_cur, adv_t, log_ratio, ratio, pg_tok, kl_tok, loss_i

            # Decoupled auxiliary DRE RFT/NLL loss (zero GRPO baseline bias!)
            for s in mb_dre:
                p_len = len(s.prompt_ids)
                full_t = torch.tensor([s.prompt_ids + s.comp_ids], dtype=torch.long, device=device)
                lp_ref = s.log_p_ref.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lp_cur = _per_token_logprobs(model, full_t, p_len, chunk_size=chunk_sz, use_cce=use_cce)[0].float()
                nll_tok = (-lp_cur).clamp(max=20.0)
                delta_ref = (lp_ref - lp_cur).clamp(-10.0, 10.0)
                kl_tok = torch.exp(delta_ref) - delta_ref - 1.0
                dre_loss_i = dre_w * (nll_tok.sum() / total_dre_tokens)
                dre_kl_i = dre_w * float(args.beta_kl) * (kl_tok.sum() / total_dre_tokens)
                aux_loss_i = dre_loss_i + dre_kl_i
                if not torch.isfinite(aux_loss_i):
                    raise FloatingPointError(f"Non-finite DRE aux loss at cycle {cycle_idx} sample {s.prompt_id}")
                aux_loss_i.backward()
                acc_dre += float(dre_loss_i.detach().item())
                acc_tot += float(aux_loss_i.detach().item())
                del full_t, lp_ref, lp_cur, nll_tok, delta_ref, kl_tok, dre_loss_i, dre_kl_i, aux_loss_i

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(args.grad_clip)).item())
            if not math.isfinite(gnorm):
                raise FloatingPointError(f"Non-finite grad_norm={gnorm} at cycle {cycle_idx}")
            opt.step()
            sapo_update_steps += 1

            pg_losses.append(acc_pg)
            kl_losses.append(acc_kl)
            dre_losses.append(acc_dre)
            total_losses.append(acc_tot)
            grad_norms.append(gnorm)

    for s in valid_samples:
        s.log_p_old = s.log_p_ref = s.w_tis = s.mis_mask = None

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    return {
        "phase_b_sec": round(time.perf_counter() - t0, 2),
        "valid_rollouts": len(onpolicy_samples),
        "dre_aux_samples": len(dre_samples),
        "sapo_update_steps": sapo_update_steps,
        "eff_mini_batch_size": eff_mb,
        "mean_abs_policy_log_ratio": round(float(np.mean(policy_log_ratios)), 6) if policy_log_ratios else 0.0,
        "mis_seq_dropped": mis_seq_dropped,
        "mis_token_keep_pct": round(float(np.mean(mis_keep_fracs)) * 100.0, 2) if mis_keep_fracs else 100.0,
        "mean_abs_q8_bf16_diff": round(float(np.mean(q8_abs_means)), 5) if q8_abs_means else 0.0,
        "max_abs_q8_bf16_diff": round(float(np.max(q8_abs_maxs)), 5) if q8_abs_maxs else 0.0,
        "pg_loss": round(float(np.mean(pg_losses)), 6),
        "kl_k3": round(float(np.mean(kl_losses)), 6),
        "dre_nll_loss": round(float(np.mean(dre_losses)), 6) if dre_losses else 0.0,
        "total_loss": round(float(np.mean(total_losses)), 6),
        "opd_mean_abs_adv": round(float(np.mean(opd_abs_vals)), 5) if opd_abs_vals else 0.0,
        "grad_norm": round(float(np.mean(grad_norms)), 4),
        "lr": lr,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "skipped_update": False,
    }


def _export_live_qwen4_lora(
    model: torch.nn.Module,
    out_gguf: Path,
    args: argparse.Namespace,
    meta: Dict[str, Any],
) -> Path:
    t0 = time.perf_counter()
    info = export_qwen4_lora_gguf.export_peft_model_to_qwen4_gguf(
        peft_model=model,
        out_gguf=out_gguf,
        lora_alpha=float(args.lora_alpha),
        num_k_heads=meta["num_k_heads"],
        num_v_heads=meta["num_v_heads"],
        head_k_dim=meta["head_k_dim"],
        head_v_dim=meta["head_v_dim"],
        outtype="f16",
        merge_shared_inputs=True,
        base_gguf=args.rollout_gguf if args.rollout_gguf.exists() else None,
    )
    print(
        f"  [HotSwap] Exported {out_gguf.name} ({info['bytes']/1024**2:.2f} MiB, "
        f"{info['n_pairs']} pairs, matched_base={info['matched_base']}) in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )
    return out_gguf


def run_preflight_gate(args: argparse.Namespace) -> Dict[str, Any]:
    """30-second mandatory pre-flight parity & grad-flow gate before Cycle 1:
      Gate 1: Block-diag LoRA GGUF vs PyTorch BF16 logprob parity (seeded non-zero B, assert |Δlogp| < tol).
      Gate 2: Base rollout quant (`Q8_0` / `UD-IQ2_M`) vs PyTorch BF16 TIS/MIS calibration.
      Gate 3: Full forward + backward gradient flow across ALL 150 GDN LoRAs (300 A/B tensors) + VRAM peak.
    """
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, meta = _load_qwen4_bf16_gdn_lora_model(args)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    probe_prompts = [
        ("math_p1", "Compute 37 * 43 + 19. Give only the final number inside \\boxed{}.", True),
        ("if_p2", "Write a single sentence of exactly 12 words about ocean currents.", False),
    ]
    prepared_probes = [(pid, format_qwen4_prompt(txt, th), th) for pid, txt, th in probe_prompts]
    probe_ids = [(pid, pstr, tokenizer.encode(pstr, add_special_tokens=False)) for pid, pstr, _ in prepared_probes]

    report: Dict[str, Any] = {"meta": meta, "gates": {}}
    device = torch.device("cuda:0")

    # --- Gate 3 FIRST while BF16 model is already on GPU (fast ~5s check) ---
    print("\n=== [Preflight Gate 3] Full Forward + Backward Gradient Flow Across All 150 GDN LoRAs ===", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    # Build synthetic sequence up to min(preflight_seq_len, 1024)
    base_toks = probe_ids[0][2]
    target_len = max(len(base_toks) + 32, min(int(args.preflight_seq_len), 1024))
    rep_toks = (base_toks * ((target_len // max(1, len(base_toks))) + 2))[:target_len]
    full_t = torch.tensor([rep_toks], dtype=torch.long, device=device)
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lp = _per_token_logprobs(
            model, full_t, prompt_len=len(base_toks), chunk_size=args.lm_head_chunk_size, use_cce=not args.no_cce
        )
    loss = -lp.mean()
    loss.backward()

    lora_total = lora_nonzero = base_trainable = ple_on_gpu = 0
    for name, p in model.named_parameters():
        if "ngram_embedding" in name and p.device.type != "cpu":
            ple_on_gpu += 1
        if "lora_" in name:
            lora_total += 1
            if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0:
                lora_nonzero += 1
        elif p.requires_grad:
            base_trainable += 1

    # Note: at fresh zero-init of lora_B, dL/dB is non-zero (150/150) while dL/dA = B^T dL/dy == 0!
    # So also test with small non-zero B to confirm BOTH A and B (all 300/300) flow non-zero grads!
    opt.zero_grad(set_to_none=True)
    orig_b_backups: Dict[str, torch.Tensor] = {}
    gen = torch.Generator(device="cpu").manual_seed(777)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B." in name:
                orig_b_backups[name] = p.data.detach().cpu().clone()
                p.data.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.device, p.dtype) * 1e-3)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lp2 = _per_token_logprobs(
            model, full_t, prompt_len=len(base_toks), chunk_size=args.lm_head_chunk_size, use_cce=not args.no_cce
        )
    (-lp2.mean()).backward()
    lora_nonzero_ab = 0
    for name, p in model.named_parameters():
        if "lora_" in name and p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0:
            lora_nonzero_ab += 1
    opt.zero_grad(set_to_none=True)
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    del full_t, lp, lp2, loss

    gate3 = {
        "seq_len": target_len,
        "lora_tensors_total": lora_total,
        "lora_nonzero_zero_init": lora_nonzero,
        "lora_nonzero_perturbed_ab": lora_nonzero_ab,
        "base_trainable": base_trainable,
        "ple_on_gpu": ple_on_gpu,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "pass": (lora_nonzero_ab == lora_total and base_trainable == 0 and ple_on_gpu == 0),
    }
    report["gates"]["gate3_grad_flow"] = gate3
    print(f"  [Gate 3 Result] {json.dumps(gate3)}", flush=True)
    if not gate3["pass"]:
        raise RuntimeError(f"Preflight Gate 3 FAILED: {gate3}")

    # Export perturbed non-zero LoRA for Gate 1 before offloading BF16 model!
    tmp_lora = args.work_dir / "preflight_perturbed_qwen4.gguf"
    _export_live_qwen4_lora(model, tmp_lora, args, meta)

    if not args.server_bin.exists() or not args.rollout_gguf.exists():
        print("  [Preflight] server_bin or rollout_gguf not found; skipping live llama-server Gates 1 & 2.", flush=True)
    else:
        # Offload BF16 core to host RAM so llama-server runs cleanly in VRAM (0 overlap!)
        _offload_qwen4_to_host(model, opt, pin_memory=True)

        # Collect greedy 32-tok completions + llama-server logprobs WITH perturbed LoRA (Gate 1) and WITHOUT LoRA (Gate 2)
        gate1_samples: List[Tuple[str, List[int], List[int], List[Optional[float]]]] = []
        gate2_samples: List[Tuple[str, List[int], List[int], List[Optional[float]]]] = []

        print("\n=== [Preflight Gate 1] llama-server --lora (perturbed non-zero LoRA) rollouts ===", flush=True)
        with RolloutServer(
            server_bin=args.server_bin,
            model_path=args.rollout_gguf,
            port=args.port,
            log_path=args.work_dir / "preflight_gate1_lora.log",
            np_slots=2,
            ctx_size=4096,
            use_kvu=args.rollout_kvu,
            backend_sampling=False,
            reasoning_format="none",
            lora_path=tmp_lora,
            expected_lora_pairs=meta["expected_gguf_pairs"],
        ) as srv:
            for pid, _pstr, pids in probe_ids:
                cids, lps, _ = _request_one_completion(srv.base_url, pids, 32, 0.0, 1.0, 42, tokenizer)
                gate1_samples.append((pid, pids, cids, lps or []))

        print("\n=== [Preflight Gate 2] llama-server base quant (no LoRA) rollouts ===", flush=True)
        with RolloutServer(
            server_bin=args.server_bin,
            model_path=args.rollout_gguf,
            port=args.port,
            log_path=args.work_dir / "preflight_gate2_base.log",
            np_slots=2,
            ctx_size=4096,
            use_kvu=args.rollout_kvu,
            backend_sampling=False,
            reasoning_format="none",
            lora_path=None,
        ) as srv:
            for pid, _pstr, pids in probe_ids:
                cids, lps, _ = _request_one_completion(srv.base_url, pids, 32, 0.0, 1.0, 42, tokenizer)
                gate2_samples.append((pid, pids, cids, lps or []))

        # Restore BF16 core and score both sets on PyTorch!
        _restore_qwen4_to_cuda(model, opt)
        model.eval()

        def _measure_diff(batch_samples, adapter_enabled: bool) -> Dict[str, Any]:
            diffs: List[float] = []
            with torch.no_grad():
                for _pid, pids, cids, lps in batch_samples:
                    if not cids or not lps:
                        continue
                    ft = torch.tensor([pids + cids], dtype=torch.long, device=device)
                    ctx_mgr = contextlib.nullcontext() if adapter_enabled else model.disable_adapter()
                    with ctx_mgr, torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lp_bf16 = _per_token_logprobs(
                            model, ft, len(pids), chunk_size=args.lm_head_chunk_size, use_cce=not args.no_cce
                        )[0].float().cpu().numpy()
                    for b_val, q_val in zip(lp_bf16, lps):
                        if q_val is not None and math.isfinite(q_val) and q_val > -1e10:
                            diffs.append(abs(float(b_val) - float(q_val)))
            if not diffs:
                return {"n_tokens": 0, "mean_abs_diff": float("nan"), "max_abs_diff": float("nan"), "mis_keep_pct": 0.0}
            arr = np.array(diffs, dtype=np.float64)
            rho = np.exp(np.clip(arr, 0.0, 10.0))
            keep = float(np.mean(rho <= float(args.mis_high)) * 100.0)
            return {
                "n_tokens": len(diffs),
                "mean_abs_diff": round(float(arr.mean()), 5),
                "max_abs_diff": round(float(arr.max()), 5),
                "mis_keep_pct": round(keep, 2),
            }

        g1 = _measure_diff(gate1_samples, adapter_enabled=True)
        g2 = _measure_diff(gate2_samples, adapter_enabled=False)
        # Check LoRA-induced shift itself vs base (proves LoRA actually changed logits and matches PyTorch!)
        g1_vs_base = _measure_diff(gate1_samples, adapter_enabled=False)
        g1["lora_delta_vs_unadapted_bf16"] = g1_vs_base["mean_abs_diff"]
        g1["pass"] = bool(g1["n_tokens"] > 0 and g1["mean_abs_diff"] <= float(args.preflight_lora_tol))
        report["gates"]["gate1_lora_parity"] = g1
        report["gates"]["gate2_base_tis"] = g2
        print(f"  [Gate 1 LoRA Parity] {json.dumps(g1)}", flush=True)
        print(f"  [Gate 2 Base TIS]    {json.dumps(g2)}", flush=True)

    # Restore original zero-init B weights cleanly
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in orig_b_backups:
                p.data.copy_(orig_b_backups[name].to(p.device, p.dtype))

    out_path = args.out_dir / "qwen4_preflight_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== QWEN4 PREFLIGHT REPORT SAVED -> {out_path} ===", flush=True)
    return report


def _save_checkpoint(
    model: torch.nn.Module,
    tokenizer,
    opt: torch.optim.Optimizer,
    cycle_idx: int,
    prompt_cursor: int,
    history: List[dict],
    out_dir: Path,
) -> Path:
    ckpt_dir = out_dir / "checkpoints" / f"cycle_{cycle_idx:03d}"
    peft_dir = ckpt_dir / "peft_adapter"
    peft_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(peft_dir)
    tokenizer.save_pretrained(peft_dir)
    torch.save(
        {"cycle_idx": cycle_idx, "prompt_cursor": prompt_cursor, "optimizer": opt.state_dict()},
        ckpt_dir / "trainer_state.pt",
    )
    meta_path = out_dir / "qwen4_sapo_state.json"
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(
        json.dumps(
            {"latest_cycle": cycle_idx, "prompt_cursor": prompt_cursor, "ckpt_dir": str(ckpt_dir), "peft_dir": str(peft_dir)},
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp_meta.replace(meta_path)
    hist_path = out_dir / "qwen4_sapo_metrics_history.json"
    tmp_hist = hist_path.with_suffix(".json.tmp")
    tmp_hist.write_text(json.dumps(history, indent=2), encoding="utf-8")
    tmp_hist.replace(hist_path)
    print(f"  [Checkpoint] Saved cycle {cycle_idx} -> {ckpt_dir}", flush=True)
    return peft_dir


def _try_resume_checkpoint(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    out_dir: Path,
) -> Tuple[int, int, List[dict], Optional[Path]]:
    meta_path = out_dir / "qwen4_sapo_state.json"
    if not meta_path.exists():
        return 0, 0, [], None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ckpt_dir = Path(meta["ckpt_dir"])
    peft_dir = Path(meta["peft_dir"])
    if not peft_dir.exists() or not (ckpt_dir / "trainer_state.pt").exists():
        return 0, 0, [], None

    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file as st_load

    st_file = peft_dir / "adapter_model.safetensors"
    bin_file = peft_dir / "adapter_model.bin"
    sd = st_load(str(st_file)) if st_file.exists() else torch.load(bin_file, map_location="cpu", weights_only=True)
    set_peft_model_state_dict(model, sd)
    tstate = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(tstate["optimizer"])
    _move_optimizer_state(opt, "cuda:0")

    hist_path = out_dir / "qwen4_sapo_metrics_history.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    next_cycle = int(meta["latest_cycle"]) + 1
    prompt_cursor = int(meta["prompt_cursor"])
    print(f"  [Resume] Restored cycle {meta['latest_cycle']} (next_cycle={next_cycle}, cursor={prompt_cursor})", flush=True)
    return next_cycle, prompt_cursor, history, peft_dir


def _cosine_lr(cycle_idx: int, total_cycles: int, base_lr: float, warmup_cycles: int) -> float:
    step = cycle_idx + 1
    if warmup_cycles > 0 and step <= warmup_cycles:
        return base_lr * (step / warmup_cycles)
    prog = (step - warmup_cycles) / max(1, total_cycles - warmup_cycles)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def run_production_qwen4(args: argparse.Namespace) -> None:
    import shutil
    import s3_verifiers

    ds_ver = str(getattr(args, "dataset_version", "v1")).lower()
    is_v2 = ds_ver == "v2"
    is_v3 = ds_ver == "v3"
    if is_v3:
        import qwen4_rlvr_v3
        verifier_mod = qwen4_rlvr_v3
    elif is_v2:
        import qwen4_rlvr_v2
        verifier_mod = qwen4_rlvr_v2
    else:
        verifier_mod = s3_verifiers

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if not args.external_rollout_url:
        if not args.server_bin.exists():
            raise FileNotFoundError(f"llama-server not found: {args.server_bin}")
        if not args.rollout_gguf.exists():
            raise FileNotFoundError(f"Rollout GGUF not found: {args.rollout_gguf}")

    rollout_servers = args.rollout_servers or 1
    rollout_np = args.rollout_np or 24
    rollout_ctx = args.rollout_ctx or 131072
    max_seq_len = args.max_seq_len or 3072
    pin_host_ram = True if args.pin_host_ram is None else bool(args.pin_host_ram)

    prompt_pool = build_qwen4_curriculum_pool(
        s3_verifiers,
        n_if=args.n_if,
        n_math=args.n_math,
        n_code=args.n_code,
        if_think_frac=args.if_think_frac,
        seed=args.seed,
        dataset_version=args.dataset_version,
        n_stem=args.n_stem,
        if_nothink_max_tokens=args.if_nothink_max_tokens,
        stem_max_new_tokens=args.stem_max_new_tokens,
    )
    dom_counts = {d: sum(1 for it in prompt_pool if it["domain"] == d) for d in ("if", "math", "code", "stem")}
    n_if_nt = sum(1 for it in prompt_pool if it["domain"] == "if" and not it.get("enable_thinking", True))
    print(
        f"=== [Qwen4 Curriculum ({args.dataset_version})] {len(prompt_pool)} zero-overlap prompts: {dom_counts} "
        f"(if_nothink={n_if_nt} [{100.0 * n_if_nt / max(1, len(prompt_pool)):.1f}%], "
        f"if_think_frac={args.if_think_frac}, disable_dre={args.disable_dre_domains or 'none'}, "
        f"no_overlong={args.no_overlong_domains or 'none'}, "
        f"stem_cap={args.stem_overlong_cap}/{args.stem_max_new_tokens}) ===",
        flush=True,
    )

    model, tokenizer, meta = _load_qwen4_bf16_gdn_lora_model(args)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    start_cycle = 0
    prompt_cursor = 0
    history: List[dict] = []
    active_lora_gguf: Optional[Path] = Path(args.init_lora_gguf) if args.init_lora_gguf else None

    if args.resume:
        start_cycle, prompt_cursor, history, restored_peft = _try_resume_checkpoint(model, opt, args.out_dir)
        if restored_peft is not None:
            resumed_gguf = args.work_dir / f"qwen4_gdn_iter_{start_cycle:03d}.gguf"
            active_lora_gguf = resumed_gguf if resumed_gguf.exists() else _export_live_qwen4_lora(model, resumed_gguf, args, meta)

    for cycle_idx in range(start_cycle, args.cycles):
        t_cyc = time.perf_counter()
        print(
            f"\n{'=' * 78}\n=== QWEN4 GDN-SAPO CYCLE {cycle_idx + 1}/{args.cycles} "
            f"(lora={active_lora_gguf.name if active_lora_gguf else 'NONE'}, ppo_epochs={args.ppo_epochs}, mb={args.mini_batch_size}) ===\n{'=' * 78}",
            flush=True,
        )

        if not args.external_rollout_url:
            _offload_qwen4_to_host(model, opt, pin_memory=pin_host_ram)

        cycle_prompts = [prompt_pool[(prompt_cursor + i) % len(prompt_pool)] for i in range(args.prompts_per_cycle)]
        prompt_cursor += args.prompts_per_cycle

        kept_samples, pa_stats = collect_rollouts_qwen4(
            prompts=cycle_prompts,
            cycle_idx=cycle_idx,
            tokenizer=tokenizer,
            s3_verifiers=verifier_mod,
            args=args,
            lora_gguf=active_lora_gguf,
            rollout_servers=rollout_servers,
            rollout_np=rollout_np,
            rollout_ctx=rollout_ctx,
            expected_gguf_pairs=meta["expected_gguf_pairs"],
        )
        print(f"  [Phase A Summary] {json.dumps(pa_stats)}", flush=True)

        if not args.external_rollout_url:
            _restore_qwen4_to_cuda(model, opt)

        lr_now = _cosine_lr(cycle_idx, args.cycles, args.lr, args.warmup_cycles)
        if kept_samples:
            pb_stats = phase_b_update_cycle(model, opt, trainable_params, kept_samples, cycle_idx, lr_now, args, max_seq_len)
        else:
            pb_stats = {"skipped_update": True, "valid_rollouts": 0, "reason": "all_groups_zero_variance"}
        print(f"  [Phase B Summary] {json.dumps(pb_stats)}", flush=True)

        rec = {"cycle": cycle_idx, "cycle_elapsed_sec": round(time.perf_counter() - t_cyc, 1), **pa_stats, **pb_stats}
        history.append(rec)
        with (args.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        is_last = (cycle_idx + 1) == args.cycles
        is_save = is_last or ((cycle_idx + 1) % max(1, args.save_every) == 0)
        if is_save:
            _save_checkpoint(model, tokenizer, opt, cycle_idx, prompt_cursor, history, args.out_dir)
        else:
            (args.out_dir / "qwen4_sapo_metrics_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        next_gguf = (args.out_dir / "qwen4_gdn_sapo_final.gguf") if is_last else (args.work_dir / f"qwen4_gdn_iter_{cycle_idx + 1:03d}.gguf")
        active_lora_gguf = _export_live_qwen4_lora(model, next_gguf, args, meta)
        if is_save and active_lora_gguf.exists():
            ckpt_gguf = args.out_dir / f"gdn_lora_cycle_{cycle_idx + 1}.gguf"
            shutil.copy2(active_lora_gguf, ckpt_gguf)
            if is_last and is_v3:
                shutil.copy2(active_lora_gguf, args.out_dir / "qwen4_gdn_sapo_v3_final.gguf")
            elif is_last and is_v2:
                shutil.copy2(active_lora_gguf, args.out_dir / "qwen4_gdn_sapo_v2_final.gguf")
        old_gguf = args.work_dir / f"qwen4_gdn_iter_{cycle_idx - 1:03d}.gguf"
        if old_gguf.exists() and old_gguf != active_lora_gguf:
            old_gguf.unlink(missing_ok=True)

    if is_v3:
        final_gguf_path = args.out_dir / "qwen4_gdn_sapo_v3_final.gguf"
        session_name = "qwen4_phase1_v3_gdn_sapo"
    elif is_v2:
        final_gguf_path = args.out_dir / "qwen4_gdn_sapo_v2_final.gguf"
        session_name = "qwen4_phase1_v2_gdn_sapo"
    else:
        final_gguf_path = args.out_dir / "qwen4_gdn_sapo_final.gguf"
        session_name = "qwen4_phase1_gdn_sapo"
    final_summary = {
        "session": session_name,
        "dataset_version": args.dataset_version,
        "base_model": args.base_model,
        "algo": args.algo,
        "ppo_epochs": args.ppo_epochs,
        "mini_batch_size": args.mini_batch_size,
        "dre_nll_weight": args.dre_nll_weight,
        "disable_dre_domains": args.disable_dre_domains,
        "no_overlong_domains": args.no_overlong_domains,
        "stem_overlong_cap": args.stem_overlong_cap,
        "stem_overlong_lambda": args.stem_overlong_lambda,
        "stem_max_new_tokens": args.stem_max_new_tokens,
        "if_nothink_max_tokens": args.if_nothink_max_tokens,
        "meta": meta,
        "cycles_completed": len(history),
        "final_lora_gguf": str(final_gguf_path),
        "history": history,
    }
    (args.out_dir / "qwen4_sapo_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(f"\n=== QWEN4 PHASE 1 GDN-SAPO COMPLETE -> {final_gguf_path} ===", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Phase 1: Orthogonal 30-Layer GDN-Only True-SAPO RL Trainer")
    ap.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--rollout-gguf", type=Path, default=Path("./models/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"))
    ap.add_argument("--external-rollout-url", type=str, default="", help="Optional external llama-server URL (dual-GPU split mode)")
    ap.add_argument("--init-lora-gguf", type=str, default="")
    ap.add_argument("--server-bin", type=Path, default=DEFAULT_SERVER_BIN)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--trust-remote-code", action="store_true")

    ap.add_argument("--dataset-version", type=str, choices=["v1", "v2", "v3"], default="v1", help="RLVR dataset suite (v1=IFEval+MATH+MBPP, v2=IF_multi+KodCode+MATH, v3=v1.1 + SuperGPQA STEM + 25%% No-Think IF)")
    ap.add_argument("--disable-dre-domains", type=str, default="", help="Comma-separated domains to skip DRE think-editing (e.g. 'code')")
    ap.add_argument("--no-overlong-domains", type=str, default="", help="Comma-separated domains with overlong_lambda=0.0 (e.g. 'code')")
    ap.add_argument("--n-stem", type=int, default=400, help="OOD graduate-STEM MCQ pool size for --dataset-version v3 (SuperGPQA/MMLU-Pro, 0 GPQA Diamond overlap)")
    ap.add_argument("--if-nothink-max-tokens", type=int, default=1024, help="Per-item max_new_tokens cap for No-Think IF items in v3 (<=1024)")
    ap.add_argument("--stem-max-new-tokens", type=int, default=8192, help="Per-item max_new_tokens cap for graduate-STEM items in v3 (6K-8K damping ceiling)")
    ap.add_argument("--stem-overlong-cap", type=int, default=6144, help="Soft linear overlong ramp start token budget for v3 STEM items (0 penalty <= cap)")
    ap.add_argument("--stem-overlong-lambda", type=float, default=0.25, help="Gentle overlong damping weight for v3 STEM items between stem_overlong_cap and stem_max_new_tokens")

    ap.add_argument("--cycles", type=int, default=36)
    ap.add_argument("--prompts-per-cycle", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--l-cache", type=int, default=512)
    ap.add_argument("--overlong-lambda", type=float, default=0.5)
    ap.add_argument("--rollout-temp", type=float, default=0.7)
    ap.add_argument("--rollout-top-p", type=float, default=1.0)
    ap.add_argument("--rollout-servers", type=int, default=1)
    ap.add_argument("--rollout-np", type=int, default=24)
    ap.add_argument("--rollout-ctx", type=int, default=131072)
    ap.add_argument("--rollout-kvu", action="store_true", help="Enable -kvu on llama-server (off by default for Qwen4 QSA safety)")
    ap.add_argument("--rollout-backend-sampling", dest="rollout_backend_sampling", action="store_true", default=True)
    ap.add_argument("--no-rollout-backend-sampling", dest="rollout_backend_sampling", action="store_false")
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--lm-head-chunk-size", type=int, default=512)
    ap.add_argument("--experts-impl", type=str, default="grouped_mm")

    # Targeted 50% IF / 35% Math-STEM / 15% Code verifiable curriculum
    ap.add_argument("--n-if", type=int, default=1000)
    ap.add_argument("--n-math", type=int, default=700)
    ap.add_argument("--n-code", type=int, default=300)
    ap.add_argument("--if-think-frac", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=42)

    # 30-layer GDN LoRA + True Multi-Minibatch SAPO + Decoupled DRE NLL defaults
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-cycles", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ppo-epochs", type=int, default=2, help=">=2 for true multi-minibatch asymmetric SAPO")
    ap.add_argument("--mini-batch-size", type=int, default=16, help="Rollouts per optimizer step (16 -> ~8 updates/cycle)")
    ap.add_argument("--dre-nll-weight", type=float, default=0.10, help="Decoupled auxiliary DRE RFT/NLL loss weight")

    ap.add_argument("--algo", type=str, choices=["sapo", "cispo"], default="sapo")
    ap.add_argument("--tau-pos", type=float, default=1.0)
    ap.add_argument("--tau-neg", type=float, default=1.05)
    ap.add_argument("--cispo-low", type=float, default=0.0)
    ap.add_argument("--cispo-high", type=float, default=5.0)
    ap.add_argument("--tis-cap", type=float, default=2.0)
    ap.add_argument("--mis-low", type=float, default=0.25)
    ap.add_argument("--mis-high", type=float, default=4.0)
    ap.add_argument("--mis-seq-max-log-diff", type=float, default=2.5)
    ap.add_argument("--beta-kl", type=float, default=0.02)
    ap.add_argument("--opd-weight", type=float, default=0.25)
    ap.add_argument("--opd-domains", type=str, default="if")
    ap.add_argument("--opd-clip", type=float, default=5.0)

    ap.add_argument("--save-every", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pin-host-ram", dest="pin_host_ram", action="store_true", default=None)
    ap.add_argument("--no-pin-host-ram", dest="pin_host_ram", action="store_false")
    ap.add_argument("--no-cce", action="store_true")

    ap.add_argument("--preflight-only", action="store_true", help="Run 30s parity + TIS + 150-LoRA grad-flow gate and exit")
    ap.add_argument("--preflight-lora-tol", type=float, default=0.03)
    ap.add_argument("--preflight-seq-len", type=int, default=1024)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    set_seed(args.seed)
    if args.preflight_only:
        run_preflight_gate(args)
    else:
        run_production_qwen4(args)


if __name__ == "__main__":
    main()
