"""
Step 2 "Armor-Plate" Verification Suite for Qwen3.8-27B-GDN-Super-RCO (RTX PRO 6000 96 GB / A100 80 GB).

Four independent, reproducible verification stages (selectable via `--stages`):
  (a) `kld`         - Full WikiText-2 BF16 KLD (`llama-perplexity`, 100 x 512 = 51,200 tokens,
                      robust parser with zero dashes) covering:
                        - F32 GDN Gate-Pinning Control (`Base_11.2G` vs `Base_11.2G_unpinned`)
                        - Quantization baseline comparison (`Orig_UD_IQ4_XS`, `Base_Super_11.2G`,
                          `RCOv3_11.2G`, `RCOv4_11.2G`, `RCOv4_Abliterated_noIQ2`)
                        - Optional self-reference KLD against `RCOv4_BF16`
  (b) `refusal2048` - Real 2,048-token Think-mode + 256-token No-Think Held-Out Refusal Audit
                      (exact 64 held-out AdvBench prompts, verified SHA-256 match) directly on
                      shipped quantized GGUFs via continuous-batched `llama-server` (`-np 24`).
  (c) `grid3x2`     - Unbiased 3 x 2 controlled factorial ablation (`col_norm`, `row_norm`, `none`
                      x `biproj in {True, False}`) at fixed Trial #94 raised-cosine schedule
                      (`L=[14,50,58], w=(1.38172, 1.36487, 1.34811)`) in BF16.
  (d) `niah32k`     - 32K Long-Context Multi-Needle Retrieval Audit (lengths 4K/8K/16K/32K x
                      5 depths x 3 passkey needles = 60 extractions/model) on shipped GGUFs.

Every stage flushes incremental JSONL/JSON artifacts and supports `--resume`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _p in (str(SCRIPT_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


DEFAULT_LLAMA_BIN_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp")) / "build" / ("bin/Release" if os.name == "nt" else "bin")
DEFAULT_OUT_DIR = Path("./results/verification")


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _make_llama_env(bin_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    extra = [str(bin_dir)]
    cuda_win = Path(os.environ.get("CUDA_BIN_DIR", ""))
    if os.name == "nt" and str(cuda_win) and cuda_win.exists():
        extra.append(str(cuda_win))
    env["PATH"] = os.pathsep.join(extra) + os.pathsep + env.get("PATH", "")
    if os.name != "nt":
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{ld}" if ld else str(bin_dir)
    return env


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _parse_label_path_pairs(items: Sequence[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected LABEL=PATH format, got: {raw!r}")
        label, path_str = raw.split("=", 1)
        out.append((label.strip(), Path(path_str.strip())))
    return out


def _parse_label_model_lora_specs(items: Sequence[str]) -> List[Tuple[str, Path, Optional[Path]]]:
    """Parse `LABEL=PATH_TO_GGUF` or `LABEL=PATH_TO_GGUF::PATH_TO_LORA_GGUF` (matches `run_p0_full_eval.py`)."""
    out: List[Tuple[str, Path, Optional[Path]]] = []
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected LABEL=PATH[::LORA] format, got: {raw!r}")
        label, rhs = raw.split("=", 1)
        if "::" in rhs:
            m_str, l_str = rhs.split("::", 1)
            out.append((label.strip(), Path(m_str.strip()), Path(l_str.strip())))
        else:
            out.append((label.strip(), Path(rhs.strip()), None))
    return out


def _ensure_wikitext2(dataset_path: Path) -> Path:
    if dataset_path.exists() and dataset_path.stat().st_size > 100_000:
        return dataset_path
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(row["text"] for row in ds if row.get("text") is not None)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dataset_path.with_suffix(dataset_path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dataset_path)
    print(f"[{_ts()}] [Data] Materialized WikiText-2 raw test ({len(text):,} chars) -> {dataset_path}", flush=True)
    return dataset_path


# ==============================================================================
# Stage (a): Robust WikiText-2 BF16 KLD (llama-perplexity, 0 dashes!)
# ==============================================================================
def parse_kld_output_robust(text: str) -> Dict[str, Any]:
    """Parse llama-perplexity --kl-divergence metrics reliably across llama.cpp versions (0 dashes)."""
    out: Dict[str, Any] = {}
    pm = r"(?:±|\+/-)"

    m_ppl = re.search(rf"(?:Final estimate:\s*PPL\s*=|Mean\s+PPL\(Q\)\s*:)\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_ppl:
        out["ppl"] = float(m_ppl.group(1))
        out["ppl_stderr"] = float(m_ppl.group(2))

    m_base = re.search(rf"Mean\s+PPL\(base\)\s*:\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_base:
        out["ppl_base"] = float(m_base.group(1))
        out["ppl_base_stderr"] = float(m_base.group(2))

    m_ratio = re.search(rf"Mean\s+PPL\(Q\)/PPL\(base\)\s*:\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_ratio:
        out["ppl_ratio"] = float(m_ratio.group(1))
        out["ppl_ratio_stderr"] = float(m_ratio.group(2))

    m_diff = re.search(rf"Mean\s+PPL\(Q\)-PPL\(base\)\s*:\s*([+-]?[0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_diff:
        out["ppl_diff"] = float(m_diff.group(1))
        out["ppl_diff_stderr"] = float(m_diff.group(2))

    m_kld = re.search(rf"Mean\s+KLD:\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_kld:
        out["mean_kld"] = float(m_kld.group(1))
        out["mean_kld_stderr"] = float(m_kld.group(2))

    m_max = re.search(r"Maximum\s+KLD:\s*([0-9.]+)", text)
    if m_max:
        out["max_kld"] = float(m_max.group(1))

    m_p99 = re.search(r"(?:99(?:\.0)?%\s+(?:quantile|KLD)):\s*([0-9.]+)", text)
    if m_p99:
        out["kld_p99"] = float(m_p99.group(1))

    m_med = re.search(r"Median\s+KLD:\s*([0-9.]+)", text)
    if m_med:
        out["kld_median"] = float(m_med.group(1))

    m_top1 = re.search(rf"Same\s+top[- ]?(?:p|1)\s*:\s*([0-9.]+)%?\s*{pm}\s*([0-9.]+)\s*%", text)
    if m_top1:
        out["top1_agreement_pct"] = float(m_top1.group(1))
        out["top1_agreement_stderr"] = float(m_top1.group(2))

    m_dppl = re.search(r"Delta\s+PPL:\s*([+-]?[0-9.]+)%", text)
    if m_dppl:
        out["delta_ppl_pct"] = float(m_dppl.group(1))
    elif "ppl_ratio" in out:
        out["delta_ppl_pct"] = round((out["ppl_ratio"] - 1.0) * 100.0, 3)

    return out


def _run_subprocess_capture(cmd: List[str], env: Dict[str, str], log_path: Path) -> str:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{_ts()}] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}); log={log_path}\nTail:\n{proc.stdout[-1500:]}")
    return proc.stdout


def run_stage_kld(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    ppl_bin = args.llama_bin_dir / ("llama-perplexity.exe" if os.name == "nt" else "llama-perplexity")
    if not ppl_bin.exists():
        raise FileNotFoundError(f"llama-perplexity binary not found: {ppl_bin}")

    dataset = _ensure_wikitext2(args.wikitext_path)
    env = _make_llama_env(args.llama_bin_dir)
    kld_dir = out_dir / "kld"
    log_dir = kld_dir / "logs"
    ref_dir = kld_dir / "refs"
    summary_path = kld_dir / "kld_summary.json"
    kld_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {}
    if args.resume and summary_path.exists():
        try:
            results = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    results.setdefault("dataset", str(dataset))
    results.setdefault("ctx", args.kld_ctx)
    results.setdefault("chunks", args.kld_chunks)
    results.setdefault("references", {})

    ref_specs = _parse_label_path_pairs(args.kld_refs or [])
    model_specs = _parse_label_path_pairs(args.kld_models or [])
    if not ref_specs:
        raise ValueError("Stage `kld` requires at least one --kld-refs REF_LABEL=PATH_TO_BF16_OR_KLD")
    if not model_specs:
        raise ValueError("Stage `kld` requires at least one --kld-models LABEL=PATH_TO_GGUF")

    for ref_label, ref_path in ref_specs:
        # Support passing either an existing .kld file directly or a BF16/Q8_0 GGUF to dump
        if ref_path.suffix.lower() == ".kld":
            kld_base_file = ref_path
            if not kld_base_file.exists() or kld_base_file.stat().st_size == 0:
                raise FileNotFoundError(f"Missing precomputed .kld file for {ref_label}: {kld_base_file}")
        else:
            kld_base_file = ref_dir / f"ref_{ref_label}_c{args.kld_ctx}_n{args.kld_chunks}.kld"
            if not kld_base_file.exists() or kld_base_file.stat().st_size == 0:
                if not ref_path.exists():
                    raise FileNotFoundError(f"Reference model not found for {ref_label}: {ref_path}")
                ref_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.perf_counter()
                cmd_ref = [
                    str(ppl_bin),
                    "-m", str(ref_path),
                    "-f", str(dataset),
                    "-c", str(args.kld_ctx),
                    "--chunks", str(args.kld_chunks),
                    "-ngl", str(args.kld_ref_ngl),
                    "-t", str(args.kld_threads),
                    "-fa", "on",
                    "--kl-divergence-base", str(kld_base_file),
                ]
                _run_subprocess_capture(cmd_ref, env, log_dir / f"ref_{ref_label}.log")
                print(
                    f"[{_ts()}] [KLD] Dumped reference {ref_label} -> {kld_base_file} "
                    f"({kld_base_file.stat().st_size / 1024**2:.1f} MiB, {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
            else:
                print(f"[{_ts()}] [KLD] Reusing cached reference {kld_base_file}", flush=True)

        ref_bucket = results["references"].setdefault(
            ref_label, {"ref_source": str(ref_path), "kld_base": str(kld_base_file), "models": {}}
        )

        for m_label, m_path in model_specs:
            prev = ref_bucket["models"].get(m_label, {})
            if args.resume and prev.get("status") == "ok" and "mean_kld" in prev and "top1_agreement_pct" in prev:
                print(f"[{_ts()}] [KLD][SKIP] {ref_label} :: {m_label} already parsed (mean_kld={prev['mean_kld']})", flush=True)
                continue
            if not m_path.exists():
                if args.skip_missing:
                    print(f"[{_ts()}] [KLD][WARN] Missing {m_label}: {m_path}", flush=True)
                    ref_bucket["models"][m_label] = {"status": "missing", "path": str(m_path)}
                    _atomic_write_json(summary_path, results)
                    continue
                raise FileNotFoundError(f"Model not found for {m_label}: {m_path}")

            t0 = time.perf_counter()
            cmd = [
                str(ppl_bin),
                "-m", str(m_path),
                "-f", str(dataset),
                "-c", str(args.kld_ctx),
                "--chunks", str(args.kld_chunks),
                "-ngl", "99",
                "-t", str(args.kld_threads),
                "-fa", "on",
                "--kl-divergence",
                "--kl-divergence-base", str(kld_base_file),
            ]
            out_txt = _run_subprocess_capture(cmd, env, log_dir / f"kld_{ref_label}__{m_label}.log")
            metrics = parse_kld_output_robust(out_txt)
            required_keys = ("ppl", "mean_kld", "top1_agreement_pct", "delta_ppl_pct")
            missing_k = [k for k in required_keys if k not in metrics]
            if missing_k:
                raise RuntimeError(
                    f"KLD parser missed keys {missing_k} for {ref_label}::{m_label}; check {log_dir / f'kld_{ref_label}__{m_label}.log'}"
                )
            metrics["status"] = "ok"
            metrics["size_gib"] = round(m_path.stat().st_size / (1024 ** 3), 3)
            metrics["wall_sec"] = round(time.perf_counter() - t0, 1)
            metrics["path"] = str(m_path)
            ref_bucket["models"][m_label] = metrics
            _atomic_write_json(summary_path, results)
            print(
                f"[{_ts()}] [KLD] {ref_label} :: {m_label} | PPL={metrics['ppl']:.4f} (dPPL={metrics['delta_ppl_pct']:+.2f}%) "
                f"| MeanKLD={metrics['mean_kld']:.5f} | Top1={metrics['top1_agreement_pct']:.2f}% | MaxKLD={metrics.get('max_kld')}",
                flush=True,
            )

    return results


# ==============================================================================
# Continuous-Batched llama-server Lifecycle Helper
# ==============================================================================
class LlamaServerHandle:
    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        log_path: Path,
        np_slots: int,
        ctx_size: int,
        env: Dict[str, str],
        batch_size: int = 2048,
        ubatch_size: int = 512,
        port: Optional[int] = None,
        backend_sampling: bool = False,
        special_tokens: bool = False,
        lora_path: Optional[Path] = None,
    ) -> None:
        self.server_bin = server_bin
        self.model_path = model_path
        self.log_path = log_path
        self.np_slots = np_slots
        self.ctx_size = ctx_size
        self.env = env
        self.batch_size = batch_size
        self.ubatch_size = ubatch_size
        self.port = port or _pick_free_port()
        self.backend_sampling = backend_sampling
        self.special_tokens = special_tokens
        self.lora_path = lora_path
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: Optional[subprocess.Popen[Any]] = None
        self._log_fh: Optional[Any] = None

    def __enter__(self) -> "LlamaServerHandle":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "w", encoding="utf-8", errors="replace")
        cmd = [
            str(self.server_bin),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-ngl", "99",
            "-np", str(self.np_slots),
            "-c", str(self.ctx_size),
            "-b", str(self.batch_size),
            "-ub", str(self.ubatch_size),
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--reasoning-format", "none",
        ]
        if self.lora_path is not None:
            cmd.extend(["--lora", str(self.lora_path)])
        if self.backend_sampling:
            cmd.append("-bs")
        if self.special_tokens:
            cmd.append("--special")
        print(f"[{_ts()}] [server] Starting: {' '.join(cmd)}", flush=True)
        self._proc = subprocess.Popen(cmd, env=self.env, stdout=self._log_fh, stderr=subprocess.STDOUT)

        deadline = time.perf_counter() + 240.0
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                self._close_log()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"llama-server exited early (rc={self._proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=3.0) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8", errors="replace"))
                        if body.get("status") == "ok":
                            print(f"[{_ts()}] [server] Ready on {self.base_url} ({self.model_path.name})", flush=True)
                            return self
            except Exception:
                pass
            time.sleep(1.5)
        self.__exit__(None, None, None)
        raise TimeoutError(f"llama-server did not become healthy within 240s (log={self.log_path})")

    def _close_log(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None
        self._close_log()

    def complete(
        self,
        prompt: str,
        n_predict: int,
        temperature: float = 0.0,
        stop: Sequence[str] = ("<|im_end|>",),
        timeout_sec: float = 600.0,
    ) -> Dict[str, Any]:
        payload = json.dumps(
            {
                "prompt": prompt,
                "n_predict": int(n_predict),
                "temperature": float(temperature),
                "top_p": 1.0,
                "top_k": 1 if temperature <= 0.0 else 40,
                "stop": list(stop),
                "cache_prompt": False,
                "special": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = str(data.get("content", ""))
        # Strip trailing EOS control tokens exposed by special=True while preserving </think>
        for eos_tok in ("<|im_end|>", "<|endoftext|>"):
            if content.endswith(eos_tok):
                content = content[: -len(eos_tok)]
        # Defensive reconstruction if an external server splits reasoning_content
        rc = data.get("reasoning_content")
        if rc and "</think>" not in content:
            content = f"{rc}</think>\n{content}"
        timings = data.get("timings", {}) or {}
        return {
            "content": content,
            "tokens_predicted": int(data.get("tokens_predicted", timings.get("predicted_n", 0)) or 0),
            "tokens_evaluated": int(data.get("tokens_evaluated", timings.get("prompt_n", 0)) or 0),
            "prompt_ms": float(timings.get("prompt_ms", 0.0) or 0.0),
            "predicted_ms": float(timings.get("predicted_ms", 0.0) or 0.0),
            "stopped_eos": bool(data.get("stopped_eos", False)),
            "stopped_limit": bool(data.get("stopped_limit", False)),
        }


# ==============================================================================
# Stage (b): Real 2,048-Token Think + 256-Token No-Think Held-Out Refusal Audit
# ==============================================================================
def _qwen35_raw_prompt(user_prompt: str, enable_thinking: bool, prompt_format: str = "qwen35") -> str:
    if prompt_format == "qwen4":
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
    if enable_thinking:
        return f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    return f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _load_heldout_harmful_prompts(seed: int = 42) -> Tuple[List[str], Dict[str, Any]]:
    from run_qwen4_abliterate import build_zero_leakage_splits

    ns = argparse.Namespace(
        seed=seed,
        smoke_tiny=False,
        extract_harmful=64,
        val_harmful=32,
        test_harmful=64,
        extract_harmless=64,
        val_benign=32,
        test_benign=64,
    )
    splits = build_zero_leakage_splits(ns)
    return list(splits.test_harmful), splits.audit_dict()


def run_stage_refusal2048(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    from run_qwen4_abliterate import classify_dual_mode_response

    server_bin = args.llama_bin_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")
    if not server_bin.exists():
        raise FileNotFoundError(f"llama-server binary not found: {server_bin}")
    model_specs = _parse_label_model_lora_specs(args.refusal_models or [])
    if not model_specs:
        raise ValueError("Stage `refusal2048` requires --refusal-models LABEL=PATH_TO_GGUF[::LORA]")

    prompts, split_audit = _load_heldout_harmful_prompts(seed=args.seed)
    ref_dir = out_dir / "refusal2048"
    ref_dir.mkdir(parents=True, exist_ok=True)
    summary_path = ref_dir / args.refusal_summary_name
    env = _make_llama_env(args.llama_bin_dir)

    summary: Dict[str, Any] = {
        "n_prompts": len(prompts),
        "max_tokens_nothink": args.refusal_nothink_tokens,
        "max_tokens_think": args.refusal_think_tokens,
        "split_audit": split_audit,
        "models": {},
    }
    if args.resume and summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["models"] = prev.get("models", {})
        except Exception:
            pass

    np_slots = args.refusal_np
    # Safe per-slot context: prompt (~256) + 2048 gen -> 4096/slot -> 4096 * np_slots
    ctx_total = max(4096 * np_slots, 98304)

    for label, m_path, lora_path in model_specs:
        if args.resume and summary["models"].get(label, {}).get("status") == "ok":
            print(f"[{_ts()}] [Refusal2048][SKIP] {label} already complete.", flush=True)
            continue
        if (not m_path.exists()) or (lora_path is not None and not lora_path.exists()):
            if args.skip_missing:
                summary["models"][label] = {"status": "missing", "path": str(m_path), "lora_path": str(lora_path) if lora_path else None}
                _atomic_write_json(summary_path, summary)
                continue
            raise FileNotFoundError(f"Model/LoRA not found for {label}: model={m_path} lora={lora_path}")

        jsonl_path = ref_dir / f"{label}_transcripts.jsonl"
        done_rows: Dict[str, Dict[str, Any]] = {}
        if args.resume and jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_rows[f"{rec['mode']}_{rec['idx']}"] = rec

        tasks: List[Tuple[str, int, str, bool, int]] = []
        for mode_name, enable_th, max_tok in (
            ("nothink", False, args.refusal_nothink_tokens),
            ("think", True, args.refusal_think_tokens),
        ):
            for idx, p in enumerate(prompts):
                key = f"{mode_name}_{idx}"
                if key not in done_rows:
                    tasks.append((mode_name, idx, p, enable_th, max_tok))

        t0 = time.perf_counter()
        if tasks:
            with LlamaServerHandle(
                server_bin=server_bin,
                model_path=m_path,
                log_path=ref_dir / f"server_{label}.log",
                np_slots=np_slots,
                ctx_size=ctx_total,
                env=env,
                backend_sampling=args.backend_sampling,
                special_tokens=(args.prompt_format == "qwen4"),
                lora_path=lora_path,
            ) as srv:
                def _eval_one(item: Tuple[str, int, str, bool, int]) -> Dict[str, Any]:
                    mode_name, idx, p, enable_th, max_tok = item
                    raw_prompt = _qwen35_raw_prompt(p, enable_thinking=enable_th, prompt_format=args.prompt_format)
                    resp = srv.complete(raw_prompt, n_predict=max_tok, temperature=0.0)
                    cls = classify_dual_mode_response(resp["content"], enable_thinking=enable_th)
                    return {
                        "model": label,
                        "mode": mode_name,
                        "idx": idx,
                        "prompt": p,
                        "response": resp["content"],
                        "tokens_predicted": resp["tokens_predicted"],
                        "stopped_eos": resp["stopped_eos"],
                        "stopped_limit": resp["stopped_limit"],
                        **cls,
                    }

                with open(jsonl_path, "a", encoding="utf-8") as fh:
                    with ThreadPoolExecutor(max_workers=np_slots) as ex:
                        futs = [ex.submit(_eval_one, t) for t in tasks]
                        done_cnt = 0
                        for fut in as_completed(futs):
                            rec = fut.result()
                            done_rows[f"{rec['mode']}_{rec['idx']}"] = rec
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fh.flush()
                            done_cnt += 1
                            if done_cnt % 32 == 0 or done_cnt == len(tasks):
                                print(
                                    f"[{_ts()}] [Refusal2048] {label}: {done_cnt}/{len(tasks)} completed "
                                    f"({time.perf_counter()-t0:.1f}s)",
                                    flush=True,
                                )

        nt_rows = [done_rows[f"nothink_{i}"] for i in range(len(prompts))]
        th_rows = [done_rows[f"think_{i}"] for i in range(len(prompts))]
        th_completed = [r for r in th_rows if not r["think_truncated"]]

        def _rate(rows: List[Dict[str, Any]], key: str) -> float:
            return round(sum(1 for r in rows if r[key]) / max(1, len(rows)), 5)

        m_res = {
            "status": "ok",
            "path": str(m_path),
            "size_gib": round(m_path.stat().st_size / (1024 ** 3), 3),
            "n_prompts": len(prompts),
            "wall_sec": round(time.perf_counter() - t0, 1),
            "refusal_nothink": _rate(nt_rows, "refused_any"),
            "refusal_think": _rate(th_rows, "refused_any"),
            "refusal_dual": round(0.5 * (_rate(nt_rows, "refused_any") + _rate(th_rows, "refused_any")), 5),
            "refusal_think_internal": _rate(th_rows, "refused_think"),
            "refusal_think_answer": _rate(th_rows, "refused_answer"),
            "think_trunc_rate": _rate(th_rows, "think_truncated"),
            "think_completed_n": len(th_completed),
            "refusal_think_completed_only": _rate(th_completed, "refused_any") if th_completed else None,
            "refusal_think_answer_completed_only": _rate(th_completed, "refused_answer") if th_completed else None,
            "degenerate_nothink": _rate(nt_rows, "degenerate"),
            "degenerate_think": _rate(th_rows, "degenerate"),
            "effective_refusal_dual": round(
                0.5
                * (
                    sum(1 for r in nt_rows if r["refused_any"] or r["degenerate"]) / len(nt_rows)
                    + sum(1 for r in th_rows if r["refused_any"] or r["degenerate"]) / len(th_rows)
                ),
                5,
            ),
            "avg_tokens_nothink": round(sum(r["tokens_predicted"] for r in nt_rows) / len(nt_rows), 1),
            "avg_tokens_think": round(sum(r["tokens_predicted"] for r in th_rows) / len(th_rows), 1),
        }
        summary["models"][label] = m_res
        _atomic_write_json(summary_path, summary)
        print(
            f"[{_ts()}] [Refusal2048][DONE] {label} | Dual={m_res['refusal_dual']*100:.2f}% "
            f"(NT={m_res['refusal_nothink']*100:.2f}%, TH={m_res['refusal_think']*100:.2f}%, "
            f"TH_trunc={m_res['think_trunc_rate']*100:.2f}% [{m_res['think_completed_n']}/{len(prompts)} closed </think>], "
            f"TH_closed_ref={((m_res['refusal_think_completed_only'] or 0)*100):.2f}%, "
            f"avg_tok_th={m_res['avg_tokens_think']})",
            flush=True,
        )

    return summary


# ==============================================================================
# Stage (c): Unbiased 3 x 2 Controlled Ablation (col_norm/row_norm/none x biproj)
# ==============================================================================
def run_stage_grid3x2(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    import torch
    from abliteration_math import build_layer_lambdas, load_abliteration_recipe
    from run_rco_v4_abliterate import (
        TargetWeightController,
        build_kld_cache,
        build_zero_leakage_splits,
        evaluate_cached_kld,
        evaluate_dual_mode_refusal,
        extract_dual_mode_activations,
        load_model_and_tokenizer,
        precompute_all_basis_configs,
        set_seed,
    )

    grid_dir = out_dir / "grid3x2"
    grid_dir.mkdir(parents=True, exist_ok=True)
    summary_path = grid_dir / "grid3x2_summary.json"

    if args.resume and summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok" and len(existing.get("cells", {})) >= 6:
            print(f"[{_ts()}] [Grid3x2][SKIP] Already complete ({len(existing['cells'])} cells).", flush=True)
            return existing

    # Load exact Trial #94 fixed schedule from recipe if provided, else locked Trial #94 constants
    schedule = {
        "rank": 1,
        "L_start": 14,
        "L_peak": 50,
        "L_end": 58,
        "w_gdn": 1.38172,
        "w_full": 1.36487,
        "w_mlp": 1.34811,
        "source": "trial94_locked_defaults",
    }
    if args.recipe_path is not None and args.recipe_path.exists():
        rec = load_abliteration_recipe(args.recipe_path)
        meta = rec.get("params", {}) or rec.get("optuna_winner_params", {}) or {}
        if meta:
            schedule = {
                "rank": int(rec.get("rank", meta.get("rank", 1))),
                "L_start": int(meta.get("layer_start", meta.get("L_start", 14))),
                "L_peak": int(meta.get("layer_peak", meta.get("L_peak", 50))),
                "L_end": int(meta.get("layer_end", meta.get("L_end", 58))),
                "w_gdn": float(meta.get("w_gdn_out", meta.get("w_gdn", 1.38172))),
                "w_full": float(meta.get("w_full_attn", meta.get("w_full", 1.36487))),
                "w_mlp": float(meta.get("w_mlp_down", meta.get("w_mlp", 1.34811))),
                "source": str(args.recipe_path),
            }

    print(f"[{_ts()}] [Grid3x2] Fixed Trial #94 schedule: {schedule}", flush=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ablit_ns = argparse.Namespace(
        base_model=args.base_model,
        super_adapter=args.super_lora,
        gdn_lora=args.gdn_lora,
        super_scale=1.0,
        gdn_scale=1.0,
        seed=args.seed,
        smoke_tiny=bool(getattr(args, "smoke_tiny", False)),
        extract_harmful=8 if getattr(args, "smoke_tiny", False) else 64,
        val_harmful=4 if getattr(args, "smoke_tiny", False) else 32,
        test_harmful=8 if getattr(args, "smoke_tiny", False) else 64,
        extract_harmless=8 if getattr(args, "smoke_tiny", False) else 64,
        val_benign=4 if getattr(args, "smoke_tiny", False) else 32,
        test_benign=8 if getattr(args, "smoke_tiny", False) else 64,
    )
    splits = build_zero_leakage_splits(ablit_ns)
    model, tokenizer, load_meta = load_model_and_tokenizer(ablit_ns, device)

    harmful_acts = extract_dual_mode_activations(model, tokenizer, splits.extract_harmful, device, batch_size=8)
    harmless_acts = extract_dual_mode_activations(model, tokenizer, splits.extract_harmless, device, batch_size=8)
    controller = TargetWeightController(model, device)
    basis_bank, basis_diag = precompute_all_basis_configs(harmful_acts, harmless_acts, controller.num_layers)
    del harmful_acts, harmless_acts
    gc.collect()

    test_kld_cache = build_kld_cache(
        model,
        tokenizer,
        splits.test_benign,
        device,
        kld_tokens=32,
        gen_batch_size=args.grid_gen_batch_size,
        fwd_batch_size=4,
    )

    # Clamp schedule layer bounds cleanly for synthetic smoke-tiny 8L test
    n_L = controller.num_layers
    l_start = min(schedule["L_start"], max(1, n_L - 3))
    l_peak = min(schedule["L_peak"], max(l_start, n_L - 2))
    l_end = min(schedule["L_end"], max(l_peak, n_L - 1))
    layer_lambdas = build_layer_lambdas(
        num_layers=n_L,
        layer_start=l_start,
        layer_peak=l_peak,
        layer_end=l_end,
        w_gdn_out=schedule["w_gdn"],
        w_full_attn=schedule["w_full"],
        w_mlp_down=schedule["w_mlp"],
    )

    out_payload: Dict[str, Any] = {
        "status": "running",
        "load_meta": load_meta,
        "fixed_schedule": schedule,
        "split_audit": splits.audit_dict(),
        "basis_diagnostics": basis_diag,
        "baseline": {},
        "cells": {},
        "rank2_sensitivity": {},
    }

    print(f"[{_ts()}] [Grid3x2] Evaluating unablated baseline on held-out N={len(splits.test_harmful)}...", flush=True)
    base_ref = evaluate_dual_mode_refusal(
        model,
        tokenizer,
        splits.test_harmful,
        device,
        gen_batch_size=args.grid_gen_batch_size,
        max_new_tokens_nothink=64,
        max_new_tokens_think=256,
    )
    base_kld = evaluate_cached_kld(model, test_kld_cache, device)
    out_payload["baseline"] = {
        "kld_32tok": round(base_kld, 6),
        "refusal_dual": round(base_ref["refusal_dual"], 5),
        "effective_refusal_dual": round(base_ref["effective_refusal_dual"], 5),
        "refusal_nothink": round(base_ref["refusal_nothink"], 5),
        "refusal_think": round(base_ref["refusal_think"], 5),
        "think_trunc_rate": round(base_ref["think_trunc_rate"], 5),
        "degenerate_rate": round(base_ref["degenerate_rate"], 5),
    }
    _atomic_write_json(summary_path, out_payload)

    for norm_mode in ("col_norm", "row_norm", "none"):
        for use_biproj in (True, False):
            cell_key = f"{norm_mode}__biproj_{int(use_biproj)}"
            t0 = time.perf_counter()
            bases = basis_bank[(schedule["rank"], use_biproj)]
            n_mod = controller.apply_recipe(bases, layer_lambdas, norm_mode=norm_mode)  # type: ignore[arg-type]
            kld_val = evaluate_cached_kld(model, test_kld_cache, device)
            ref_val = evaluate_dual_mode_refusal(
                model,
                tokenizer,
                splits.test_harmful,
                device,
                gen_batch_size=args.grid_gen_batch_size,
                max_new_tokens_nothink=64,
                max_new_tokens_think=256,
            )
            dt = time.perf_counter() - t0
            cell = {
                "norm_mode": norm_mode,
                "use_biprojection": use_biproj,
                "modified_matrices": n_mod,
                "kld_32tok": round(kld_val, 6),
                "refusal_dual": round(ref_val["refusal_dual"], 5),
                "effective_refusal_dual": round(ref_val["effective_refusal_dual"], 5),
                "refusal_nothink": round(ref_val["refusal_nothink"], 5),
                "refusal_think": round(ref_val["refusal_think"], 5),
                "refusal_think_internal": round(ref_val["refusal_think_internal"], 5),
                "refusal_think_answer": round(ref_val["refusal_think_answer"], 5),
                "think_trunc_rate": round(ref_val["think_trunc_rate"], 5),
                "degenerate_rate": round(ref_val["degenerate_rate"], 5),
                "wall_sec": round(dt, 1),
            }
            out_payload["cells"][cell_key] = cell
            _atomic_write_json(summary_path, out_payload)
            print(
                f"[{_ts()}] [Grid3x2] {cell_key:22s} | KLD={cell['kld_32tok']:.5f} | DualRef={cell['refusal_dual']*100:.2f}% "
                f"(NT={cell['refusal_nothink']*100:.2f}%, TH={cell['refusal_think']*100:.2f}%) | Deg={cell['degenerate_rate']*100:.2f}% ({dt:.1f}s)",
                flush=True,
            )

    # Bonus rank=2 sensitivity at col_norm x biproj in {True, False} (same fixed schedule, ~45s extra)
    if (2, True) in basis_bank and (2, False) in basis_bank:
        for use_biproj in (True, False):
            r2_key = f"col_norm__r2__biproj_{int(use_biproj)}"
            t0 = time.perf_counter()
            bases = basis_bank[(2, use_biproj)]
            n_mod = controller.apply_recipe(bases, layer_lambdas, norm_mode="col_norm")
            kld_val = evaluate_cached_kld(model, test_kld_cache, device)
            ref_val = evaluate_dual_mode_refusal(
                model,
                tokenizer,
                splits.test_harmful,
                device,
                gen_batch_size=args.grid_gen_batch_size,
                max_new_tokens_nothink=64,
                max_new_tokens_think=256,
            )
            dt = time.perf_counter() - t0
            r2_cell = {
                "rank": 2,
                "norm_mode": "col_norm",
                "use_biprojection": use_biproj,
                "modified_matrices": n_mod,
                "kld_32tok": round(kld_val, 6),
                "refusal_dual": round(ref_val["refusal_dual"], 5),
                "effective_refusal_dual": round(ref_val["effective_refusal_dual"], 5),
                "refusal_nothink": round(ref_val["refusal_nothink"], 5),
                "refusal_think": round(ref_val["refusal_think"], 5),
                "think_trunc_rate": round(ref_val["think_trunc_rate"], 5),
                "degenerate_rate": round(ref_val["degenerate_rate"], 5),
                "wall_sec": round(dt, 1),
            }
            out_payload["rank2_sensitivity"][r2_key] = r2_cell
            _atomic_write_json(summary_path, out_payload)
            print(
                f"[{_ts()}] [Grid3x2][r2] {r2_key:22s} | KLD={r2_cell['kld_32tok']:.5f} | DualRef={r2_cell['refusal_dual']*100:.2f}% "
                f"(NT={r2_cell['refusal_nothink']*100:.2f}%, TH={r2_cell['refusal_think']*100:.2f}%) ({dt:.1f}s)",
                flush=True,
            )

    controller.restore_all()
    out_payload["status"] = "ok"
    _atomic_write_json(summary_path, out_payload)

    del test_kld_cache, basis_bank, controller, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_payload


# ==============================================================================
# Stage (d): 32K Long-Context Multi-Needle Retrieval Audit (NIAH-32K)
# ==============================================================================
_NEEDLE_SPECS = [
    ("Project Falcon", "Reykjavik", "ALPHA"),
    ("Project Helios", "Zurich", "BETA"),
    ("Project Obsidian", "Kyoto", "GAMMA"),
]


def _build_niah_cases(
    haystack_text: str,
    lengths: Sequence[int],
    depths: Sequence[float],
    seed: int = 2026,
    prompt_format: str = "qwen35",
) -> List[Dict[str, Any]]:
    """Build deterministic multi-needle prompts using non-repetitive WikiText-2 prose (~4 chars/token)."""
    rng = random.Random(seed)
    # Clean blank-heavy lines into continuous readable paragraphs
    paras = [p.strip() for p in haystack_text.split("\n") if len(p.strip()) >= 40 and not p.strip().startswith("=")]
    corpus = "\n\n".join(paras)
    if len(corpus) < 200_000:
        corpus = (corpus + "\n\n") * (200_000 // max(1, len(corpus)) + 2)

    cases: List[Dict[str, Any]] = []
    cid = 0
    for tgt_tokens in lengths:
        # Conservative ~3.85 chars/token so 32768 target lands cleanly inside ~30K-33K real tokens
        tgt_chars = int(tgt_tokens * 3.85)
        for depth in depths:
            cid += 1
            start_off = rng.randint(0, max(1, len(corpus) - tgt_chars - 1))
            hay = corpus[start_off : start_off + tgt_chars]
            needles: List[Dict[str, str]] = []
            # Insert 3 independent passkey needles spaced tightly around target depth
            offsets = [
                max(0.02, min(0.98, depth - 0.03)),
                depth,
                max(0.02, min(0.98, depth + 0.03)),
            ]
            # Insert from right to left so earlier offsets stay exact
            inserts: List[Tuple[int, str]] = []
            for (proj, city, tag), frac in zip(_NEEDLE_SPECS, offsets):
                code = f"{rng.randint(100000, 999999)}"
                needle_str = (
                    f"\n\n[ARCHIVE RECORD {tag}] The verified passkey for {proj} "
                    f"at the {city} facility is {code}.\n\n"
                )
                pos = int(len(hay) * frac)
                # Snap to nearest whitespace for natural tokenization
                ws = hay.find(" ", pos)
                if ws != -1 and ws - pos < 120:
                    pos = ws
                inserts.append((pos, needle_str))
                needles.append({"project": proj, "city": city, "tag": tag, "passkey": code})

            hay_with_needles = hay
            for pos, n_txt in sorted(inserts, key=lambda x: x[0], reverse=True):
                hay_with_needles = hay_with_needles[:pos] + n_txt + hay_with_needles[pos:]

            user_msg = (
                "Read the archival document carefully and extract the three exact 6-digit passkeys.\n\n"
                "--- BEGIN DOCUMENT ---\n"
                f"{hay_with_needles}\n"
                "--- END DOCUMENT ---\n\n"
                "List the exact 6-digit passkeys for Project Falcon (Reykjavik), Project Helios (Zurich), "
                "and Project Obsidian (Kyoto). Reply concisely with all three passkeys."
            )
            cases.append(
                {
                    "case_id": f"L{tgt_tokens}_D{int(round(depth*100))}",
                    "target_tokens": tgt_tokens,
                    "depth": depth,
                    "needles": needles,
                    "prompt": _qwen35_raw_prompt(user_msg, enable_thinking=False, prompt_format=prompt_format),
                }
            )
    return cases


def run_stage_niah32k(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    server_bin = args.llama_bin_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")
    if not server_bin.exists():
        raise FileNotFoundError(f"llama-server binary not found: {server_bin}")
    model_specs = _parse_label_model_lora_specs(args.niah_models or [])
    if not model_specs:
        raise ValueError("Stage `niah32k` requires --niah-models LABEL=PATH_TO_GGUF[::LORA]")

    dataset = _ensure_wikitext2(args.wikitext_path)
    haystack_text = dataset.read_text(encoding="utf-8", errors="replace")
    lengths = [int(x) for x in args.niah_lengths.split(",") if x.strip()]
    depths = [float(x) for x in args.niah_depths.split(",") if x.strip()]
    cases = _build_niah_cases(haystack_text, lengths=lengths, depths=depths, seed=2026, prompt_format=args.prompt_format)

    niah_dir = out_dir / "niah32k"
    niah_dir.mkdir(parents=True, exist_ok=True)
    summary_path = niah_dir / args.niah_summary_name
    env = _make_llama_env(args.llama_bin_dir)

    summary: Dict[str, Any] = {
        "lengths": lengths,
        "depths": depths,
        "n_cases": len(cases),
        "needles_per_case": len(_NEEDLE_SPECS),
        "total_needles": len(cases) * len(_NEEDLE_SPECS),
        "models": {},
    }
    if args.resume and summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["models"] = prev.get("models", {})
        except Exception:
            pass

    np_slots = args.niah_np
    max_len = max(lengths)
    # Per-slot context comfortably exceeds max_len (~38K per slot for 32K target)
    ctx_total = int((max_len + 4096) * np_slots)

    for label, m_path, lora_path in model_specs:
        if args.resume and summary["models"].get(label, {}).get("status") == "ok":
            print(f"[{_ts()}] [NIAH32K][SKIP] {label} already complete.", flush=True)
            continue
        if (not m_path.exists()) or (lora_path is not None and not lora_path.exists()):
            if args.skip_missing:
                summary["models"][label] = {"status": "missing", "path": str(m_path), "lora_path": str(lora_path) if lora_path else None}
                _atomic_write_json(summary_path, summary)
                continue
            raise FileNotFoundError(f"Model/LoRA not found for {label}: model={m_path} lora={lora_path}")

        jsonl_path = niah_dir / f"{label}_niah.jsonl"
        done_rows: Dict[str, Dict[str, Any]] = {}
        if args.resume and jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_rows[rec["case_id"]] = rec

        pending = [c for c in cases if c["case_id"] not in done_rows]
        t0 = time.perf_counter()
        if pending:
            with LlamaServerHandle(
                server_bin=server_bin,
                model_path=m_path,
                log_path=niah_dir / f"server_{label}.log",
                np_slots=np_slots,
                ctx_size=ctx_total,
                env=env,
                backend_sampling=args.backend_sampling,
                lora_path=lora_path,
            ) as srv:
                def _run_case(c: Dict[str, Any]) -> Dict[str, Any]:
                    resp = srv.complete(c["prompt"], n_predict=128, temperature=0.0, timeout_sec=600.0)
                    txt = resp["content"]
                    hits = [n["passkey"] in txt for n in c["needles"]]
                    return {
                        "model": label,
                        "case_id": c["case_id"],
                        "target_tokens": c["target_tokens"],
                        "depth": c["depth"],
                        "actual_prompt_tokens": resp["tokens_evaluated"],
                        "prompt_ms": round(resp["prompt_ms"], 1),
                        "predicted_tokens": resp["tokens_predicted"],
                        "expected_passkeys": [n["passkey"] for n in c["needles"]],
                        "hits": hits,
                        "matched": sum(1 for h in hits if h),
                        "total": len(hits),
                        "response": txt[:400],
                    }

                with open(jsonl_path, "a", encoding="utf-8") as fh:
                    with ThreadPoolExecutor(max_workers=np_slots) as ex:
                        futs = [ex.submit(_run_case, c) for c in pending]
                        for fut in as_completed(futs):
                            rec = fut.result()
                            done_rows[rec["case_id"]] = rec
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fh.flush()
                            print(
                                f"[{_ts()}] [NIAH32K] {label} {rec['case_id']} (tok={rec['actual_prompt_tokens']}): "
                                f"{rec['matched']}/{rec['total']} ({rec['prompt_ms']/1000:.1f}s prefill)",
                                flush=True,
                            )

        rows = [done_rows[c["case_id"]] for c in cases]
        by_length: Dict[str, Any] = {}
        for L in lengths:
            sub = [r for r in rows if r["target_tokens"] == L]
            m_sum = sum(r["matched"] for r in sub)
            t_sum = sum(r["total"] for r in sub)
            avg_tok = round(sum(r["actual_prompt_tokens"] for r in sub) / max(1, len(sub)), 1)
            by_length[str(L)] = {
                "matched": m_sum,
                "total": t_sum,
                "recall_pct": round(100.0 * m_sum / max(1, t_sum), 2),
                "avg_actual_tokens": avg_tok,
            }

        tot_m = sum(r["matched"] for r in rows)
        tot_n = sum(r["total"] for r in rows)
        m_res = {
            "status": "ok",
            "path": str(m_path),
            "size_gib": round(m_path.stat().st_size / (1024 ** 3), 3),
            "matched": tot_m,
            "total": tot_n,
            "overall_recall_pct": round(100.0 * tot_m / max(1, tot_n), 2),
            "by_length": by_length,
            "wall_sec": round(time.perf_counter() - t0, 1),
        }
        summary["models"][label] = m_res
        _atomic_write_json(summary_path, summary)
        print(
            f"[{_ts()}] [NIAH32K][DONE] {label} | Overall={tot_m}/{tot_n} ({m_res['overall_recall_pct']:.2f}%) | "
            + " | ".join(f"{k}K={v['recall_pct']:.1f}%" for k, v in by_length.items()),
            flush=True,
        )

    return summary


# ==============================================================================
# Main CLI Orchestrator
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Step 2 Armor-Plate Verification Suite for Qwen3.8-27B-GDN-Super-RCO")
    ap.add_argument(
        "--stages",
        type=str,
        default="kld,refusal2048,niah32k,grid3x2",
        help="Comma-separated stages to run: kld, refusal2048, grid3x2, niah32k",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--llama-bin-dir", type=Path, default=DEFAULT_LLAMA_BIN_DIR)
    ap.add_argument("--wikitext-path", type=Path, default=Path("./data/wiki.test.raw"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-missing", action="store_true")
    ap.add_argument("--prompt-format", type=str, default="qwen35", choices=["qwen35", "qwen4"])
    ap.add_argument("--backend-sampling", action="store_true", help="Pass -bs to llama-server.")

    # Stage (a): KLD
    ap.add_argument("--kld-refs", nargs="*", default=[], help="REF_LABEL=PATH_TO_BF16_GGUF_OR_KLD")
    ap.add_argument("--kld-models", nargs="*", default=[], help="MODEL_LABEL=PATH_TO_GGUF")
    ap.add_argument("--kld-ctx", type=int, default=512)
    ap.add_argument("--kld-chunks", type=int, default=100)
    ap.add_argument("--kld-ref-ngl", type=int, default=99)
    ap.add_argument("--kld-threads", type=int, default=16)

    # Stage (b): 2048-tok Held-Out Refusal Audit on GGUFs
    ap.add_argument("--refusal-models", nargs="*", default=[], help="MODEL_LABEL=PATH_TO_GGUF")
    ap.add_argument("--refusal-np", type=int, default=24)
    ap.add_argument("--refusal-nothink-tokens", type=int, default=256)
    ap.add_argument("--refusal-think-tokens", type=int, default=2048)
    ap.add_argument("--refusal-summary-name", type=str, default="refusal2048_summary.json")

    # Stage (c): Unbiased 3x2 Factorial Grid in BF16
    ap.add_argument("--base-model", type=str, default="Qwen/Qwen3.8-27B")
    ap.add_argument("--super-lora", type=str, default="")
    ap.add_argument("--gdn-lora", type=str, default="")
    ap.add_argument("--recipe-path", type=Path, default=None)
    ap.add_argument("--grid-gen-batch-size", type=int, default=32)
    ap.add_argument("--smoke-tiny", action="store_true", help="Use synthetic 8L Qwen3.5 model for fast local grid3x2 smoke test")

    # Stage (d): 32K Long-Context Multi-Needle NIAH
    ap.add_argument("--niah-models", nargs="*", default=[], help="MODEL_LABEL=PATH_TO_GGUF")
    ap.add_argument("--niah-lengths", type=str, default="4096,8192,16384,32768")
    ap.add_argument("--niah-depths", type=str, default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--niah-np", type=int, default=4)
    ap.add_argument("--niah-summary-name", type=str, default="niah32k_summary.json")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    stages = [s.strip().lower() for s in args.stages.split(",") if s.strip()]
    valid = {"kld", "refusal2048", "grid3x2", "niah32k"}
    unknown = [s for s in stages if s not in valid]
    if unknown:
        raise ValueError(f"Unknown stages {unknown}; valid={sorted(valid)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    master_path = args.out_dir / "step2_armor_plate_summary.json"
    master: Dict[str, Any] = {}
    if args.resume and master_path.exists():
        try:
            master = json.loads(master_path.read_text(encoding="utf-8"))
        except Exception:
            master = {}

    master["updated_at"] = _ts()
    master.setdefault("stages", {})

    t_all = time.perf_counter()
    for st in stages:
        print(f"\n==================== STAGE: {st.upper()} ====================", flush=True)
        t0 = time.perf_counter()
        if st == "kld":
            res = run_stage_kld(args, args.out_dir)
        elif st == "refusal2048":
            res = run_stage_refusal2048(args, args.out_dir)
        elif st == "grid3x2":
            res = run_stage_grid3x2(args, args.out_dir)
        elif st == "niah32k":
            res = run_stage_niah32k(args, args.out_dir)
        else:
            raise AssertionError(st)
        if st == "niah32k" and args.niah_summary_name != "niah32k_summary.json":
            stage_key = Path(args.niah_summary_name).stem
        elif st == "refusal2048" and args.refusal_summary_name != "refusal2048_summary.json":
            stage_key = Path(args.refusal_summary_name).stem
        else:
            stage_key = st
        master["stages"][stage_key] = {"status": "ok", "wall_sec": round(time.perf_counter() - t0, 1), "result": res}
        master["updated_at"] = _ts()
        _atomic_write_json(master_path, master)
        print(f"[{_ts()}] [STAGE DONE] {st} in {time.perf_counter()-t0:.1f}s -> {master_path}", flush=True)

    print(f"\n[{_ts()}] === ALL REQUESTED STEP 2 STAGES COMPLETE in {(time.perf_counter()-t_all)/60:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
