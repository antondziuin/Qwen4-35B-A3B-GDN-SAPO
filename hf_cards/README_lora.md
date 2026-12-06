---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
license: apache-2.0
language:
- en
library_name: peft
pipeline_tag: text-generation
tags:
- qwen
- qwen4
- qwen4_moe
- qwen4exp
- moe
- lora
- peft
- gguf
- llama.cpp
- rlvr
- sapo
- gated-deltanet
datasets:
- allenai/IF_multi_constraints_upto5
- KodCode/KodCode-Light-RL-10K
- DigitalLearningGmbH/MATH-lighteval
- openai/gsm8k
---

# Qwen4-35B-A3B-GDN-SAPO-LoRA (`cycle_10` Champion — PEFT + GGUF LoRA)

> **Status (`v1.0.2` Stable · `v1.1` In Active Training):** `v1.0.2` is fully evaluated (962 benchmark items + RTX 5080 telemetry) and ready for production use today. **`v1.1` is currently in training** — targeting GPQA overthinking reduction, stronger `IFBench No-Think`, `alpha_shared=0` / `affinity^gamma` abliteration with reproducible `edit_basis.safetensors`, and a 32 GB Blackwell `.basalt` + `DFlash 2` edition.

Drop-in Apache-2.0 **GDN-Only True-SAPO RLVR v2 (`cycle_10`)** `r=32, alpha=64` LoRA adapter for **`Qwen/Qwen4-35B-A3B`**, targeting **exclusively** the 30 Gated DeltaNet (GDN) linear-attention layers (`150` HF modules / `180` fused GGUF LoRA tensors; **`25.62M` trainable parameters = `0.073%` of 35B core** / `0.046%` of `55.54B` active+PLE [`56.38B` total GGUF incl. unused `blk.40` MTP]).

This standalone repository hosts **both**:
1. **Root-level PEFT safetensors (`adapter_model.safetensors` + `adapter_config.json`)** for turnkey 1-line `PeftModel.from_pretrained()` / BF16 / `vLLM` / `SGLang` usage, and
2. **Exact V-head-reordered `llama.cpp` GGUF LoRA (`gdn_lora_cycle_10.gguf`, `71.50 MiB`)** for zero-repacking hot-swap onto ANY `Qwen4-35B-A3B` GGUF (`Q8_0`, `UD-Q4_K_XL`, `IQ3_XXS`, etc.)!

- **Full Code, Exporter & Reproduction Suite**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **16 GB VRAM Improved GGUF Flagship**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF)
- **16 GB VRAM Abliterated GGUF Flagship**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF)

---

## Quick Start

### 1. Apply to ANY `Qwen4-35B-A3B` GGUF in `llama.cpp` (`Q8_0`, `UD-Q4_K_XL`, etc.)

```bash
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA gdn_lora_cycle_10.gguf --local-dir .

llama-server \
  -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --lora gdn_lora_cycle_10.gguf \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

### 2. Load Directly in PyTorch / PEFT (`BF16` / `vLLM` / `SGLang`)

Requires `transformers>=5.0.0` (`qwen4_moe`) and `peft`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen4-35B-A3B"
tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(base, "AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA")
```

---

## Verified OOD Benchmark Gain on Lossless `Q8_0` (`962` Canonical Prompts)

Evaluated identically (`seed=42`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `llama-server --backend-sampling --reasoning-format deepseek`, `T=1.0` Think / `T=0.0` No-Think, `16,384`-tok Think cap, `4,096`-tok HumanEval+ cap, `2,048`-tok held-out Refusal audit via raw `/completion --special`):

| Model | GPQA Diamond (198) | HumanEval+ (164) | IFBench Think Strict / Loose (300) | IFBench No-Think Strict / Loose (300) | 4-Bench Macro-Mean | 32K NIAH (60) | Refusal2048 Dual |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` Base `Q8_0` (`35.61 GiB`) | **79.80%** | 89.02% | 39.67% / 48.67% | 23.00% / 28.00% | 57.87% | 100.0% (60/60) | 98.44% |
| **`Q8_0 + gdn_lora_cycle_10.gguf` (`35.68 GiB`)** | 78.28% | **91.46%** (`+2.44 pp`) | **42.00% / 51.00%** (`+2.33 pp`) | **23.33% / 28.67%** (`+0.33 pp`) | **58.77%** (`+0.90 pp`) | **100.0% (60/60)** | **99.22%** *(aligned)* |

- **Zero Benchmark Contamination**: Trained with multi-minibatch True-SAPO + Masked Importance Sampling (`mis_keep = 99.8–99.96%`, `kl_k3 ~ 0.008–0.012`) on [`allenai/IF_multi_constraints_upto5`](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5) (`0/58` IFBench overlap), [`KodCode/KodCode-Light-RL-10K`](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K) (`344` candidate rows blocked against the 164-task HumanEval+ blocklist), [`DigitalLearningGmbH/MATH-lighteval`](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval), and [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k).
- **Exact GGUF LoRA Math**: Exported via `src/export_qwen4_lora_gguf.py` with exact `[16, 2, 128] -> [2, 16, 128]` V-head reordering and exact block-diagonal rank-`2r` (`r=64, alpha=128`) fusion for `attn_qkv_gate` and `ssm_beta_alpha` preserving exact `alpha / rank = 2.0` scaling.

---

## File Checksums (`v1.0.2`)

| File | Size | SHA-256 | Format / Usage |
|---|---:|---|---|
| `gdn_lora_cycle_10.gguf` | `74,970,016 B` (`71.50 MiB`) | `7251be4b5dcd34615c94d74c067d7a9686ae8701f3c1af49a25f178dd44d00ac` | `llama.cpp` GGUF LoRA (`180` tensors, `--lora`) |
| `adapter_model.safetensors` | `102,523,760 B` (`97.77 MiB`) | `cff4241e894784bd296e340240e5a67bfb6481bf96afb871a9b69d6772586891` | PEFT safetensors (`150` GDN modules, `r=32, alpha=64`) |
| `adapter_config.json` | `1,337 B` | `305d21dbe407445be768e0eae8ee54c12d548d9a9c1e2846034d5c911bb5871f` | PEFT config (`Qwen/Qwen4-35B-A3B`) |

---

## Training Stability Curve

![GDN-Only True-SAPO RLVR v2 Training Stability & OOD Checkpoint Selection](../figures/fig3_rlvr_v2_learning_curve.png)

## License

Released under the **Apache License 2.0** (inherited from `Qwen/Qwen4-35B-A3B`).
