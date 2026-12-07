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
- mtp
- speculative-decoding
datasets:
- allenai/IF_multi_constraints_upto5
- KodCode/KodCode-Light-RL-10K
- DigitalLearningGmbH/MATH-lighteval
- openai/gsm8k
---

# Qwen4-35B-A3B-GDN-SAPO-LoRA (`v1.1.0` `v3 cycle_15` Flagship + `v2 cycle_10` + `blk.40` MTP Draft)

> **Release `v1.1.0` Stable:** Root PEFT weights and flagship GGUF LoRA are upgraded to **`GDN-SAPO RLVR v3 cycle_15`** — achieving **`60.15%` 4-bench strict macro-mean on lossless `Q8_0`** (`+2.28 pp` vs `Base Q8_0`, **`+5.00 pp` IFBench-Think `p = 0.0357*`**, **`+2.49 pp` Pooled 962 `p = 0.0279*`**, `79.80%` GPQA, `91.46%` HumanEval+, `60/60` 32K NIAH)! We also retain `gdn_lora_cycle_10.gguf` for 2-bit `UD-IQ2_M` grafters and host the standalone **`0.4636 GiB` `blk.40` MTP Draft GGUF** cleanly under `mtp/`.

Drop-in Apache-2.0 **GDN-Only True-SAPO RLVR** `r=32, alpha=64` LoRA adapters for **`Qwen/Qwen4-35B-A3B`**, targeting **exclusively** the 30 Gated DeltaNet (GDN) linear-attention layers (`150` HF modules / `180` fused GGUF LoRA tensors; **`25.62M` trainable parameters = `0.073%` of 35B core**).

This standalone repository hosts **four** verified components (keeping both 16 GB flagship GGUF repos strictly 2-shard for clean `llama-server -hf` OCI resolution):
1. **Root-level PEFT safetensors (`v3 cycle_15`)**: `adapter_model.safetensors` + `adapter_config.json` (`"task_type": "CAUSAL_LM"`) for 1-line `PeftModel.from_pretrained()` / `BF16` / `vLLM` / `SGLang` usage.
2. **Flagship `v3 cycle_15` `llama.cpp` GGUF LoRA (`gdn_lora_v3_cycle_15.gguf`, `71.50 MiB`)**: Recommended for **`Q8_0`**, **`UD-Q4_K_XL`**, **`Q4_K_M`**, and high-precision GGUFs (`60.15%` `Q8_0` macro-mean!).
3. **Legacy `v2 cycle_10` `llama.cpp` GGUF LoRA (`gdn_lora_cycle_10.gguf`, `71.50 MiB`)**: Retained specifically for **2-bit MoE (`UD-IQ2_M`)** grafting, where `v2 c10` achieves `58.57%` (`+6.33 pp` IFBench-Think `p = 0.0370*`) without `v3 c15`'s 2-bit MoE quantization interaction.
4. **Standalone `blk.40` MTP Draft (`mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf`, `0.4636 GiB`)**: Cryptographically verified standalone NextN/MTP `blk.40` shard (`30` tensors: `17 Q4_K, 11 F32, 2 BF16`) extracted via `src/export_mtp_draft_gguf.py` for speculative decoding research & runtimes.

- **Full Code, Exporter, Basalt Splicer & `56/56` Tests**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **16 GB VRAM Improved GGUF Flagship (`58.57%`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF)
- **16 GB VRAM Abliterated GGUF Flagship (`v1.1 t16`, `4.69%` STRICT)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF)

---

## Quick Start

### 1. Apply Flagship `v3 cycle_15` LoRA to `Q8_0` / `UD-Q4_K_XL` in `llama.cpp`

```bash
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA gdn_lora_v3_cycle_15.gguf --local-dir .

llama-server \
  -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --lora gdn_lora_v3_cycle_15.gguf \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

*(For 2-bit `UD-IQ2_M` models, download `gdn_lora_cycle_10.gguf` or use [`GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF) directly.)*

### 2. Load `v3 cycle_15` Directly in PyTorch / PEFT (`BF16` / `vLLM` / `SGLang`)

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

### 3. Download Standalone `0.46 GiB` `blk.40` MTP Draft Shard

```bash
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA \
  mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf --local-dir .
```

---

## Verified OOD Benchmark Progression on Lossless `Q8_0` (`962` Canonical Prompts)

Evaluated identically (`seed=42`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `llama-server --backend-sampling --reasoning-format deepseek`, `T=1.0` Think / `T=0.0` No-Think, `16,384`-tok Think cap, `4,096`-tok HumanEval+ cap):

| Model (`Q8_0` Tier) | GPQA Diamond (198) | HumanEval+ (164) | IFBench Think Strict / Loose (300) | IFBench No-Think Strict / Loose (300) | 4-Bench Macro-Mean | Pooled 962 Strict | 32K NIAH (60) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` Base `Q8_0` (`35.61 GiB`) | **79.80%** | 89.02% | 39.67% / 48.67% | 23.00% / 28.00% | 57.87% | 51.14% (492) | 100.0% |
| `Q8_0 + gdn_lora_cycle_10.gguf` (`v2 c10`) | 78.28% | **91.46%** | 42.00% / 51.00% | 23.33% / 28.67% | 58.77% | 52.08% (501) | 100.0% |
| `Q8_0 + v3 cycle_05` *(probe)* | **79.80%** | 89.02% | 41.67% / 48.00% | 20.67% / 27.00% | 57.79% | 51.04% (491) | 100.0% |
| `Q8_0 + v3 cycle_10` *(probe)* | 78.79% | 89.02% | 41.33% / 49.67% | 22.00% / 28.00% | 57.79% | 51.14% (492) | 100.0% |
| **`Q8_0 + gdn_lora_v3_cycle_15.gguf` (`v1.1` ★)** | **79.80%** *(92.94% fin.)* | **91.46%** (`+2.44 pp`) | **44.67% / 52.33%** (`+5.00 pp`, **`p=0.0357*`**) | **24.67% / 31.00%** (`+1.67 pp`) | **60.15%** (`+2.28 pp`) | **53.64% (516)** (**`p=0.0279*`**) | **100.0%** |

- **Paired McNemar (`v3 c15 Q8_0` vs `Base Q8_0`, unadjusted two-sided exact binomial)**:
  - `IFBench-Think Strict`: **`+5.00 pp` (`30/15`, `p = 0.0357*`)**
  - `Pooled 962 Strict`: **`+2.49 pp` (`67/43`, `p = 0.0279*`)**
  - `GPQA Diamond`: `+0.00 pp` (`13/13`, `p = 1.000`, `92.94%` finished-conditional) | `HumanEval+`: `+2.44 pp` (`8/4`, `p = 0.388`) | `IFBench-NoThink`: `+1.67 pp` (`16/11`, `p = 0.442`).
- **Quantization Compatibility Note**: On 2-bit routed MoE quants (`UD-IQ2_M`), `v3 c15` loses `-6.67` to `-7.00 pp` on `IFBench-Think` (`p = 0.0031**`) due to 2-bit MoE routing sensitivity (`HQ-GDN` recovers `0.00 pp`). Use **`gdn_lora_v3_cycle_15.gguf`** for `Q8_0` / `BF16` / `Q4_K+` and **`gdn_lora_cycle_10.gguf`** for 2-bit `UD-IQ2_M`!
- **Exact GGUF LoRA Math**: Exported via `src/export_qwen4_lora_gguf.py` with exact `[16, 2, 128] -> [2, 16, 128]` V-head reordering and exact block-diagonal rank-`2r` (`r=64, alpha=128`) fusion for `attn_qkv_gate` and `ssm_beta_alpha` preserving exact `alpha / rank = 2.0` scaling.

---

## File Checksums (`v1.1.0`)

| File | Size | SHA-256 | Format / Usage |
|---|---:|---|---|
| **`gdn_lora_v3_cycle_15.gguf`** | `74,970,016 B` (`71.50 MiB`) | `987ec95f066d6481b974ab1812bd91a6648d5f8c496e4b3d2c323f23a2cd3ff8` | **`v1.1` Flagship `llama.cpp` GGUF LoRA (`Q8_0`/`Q4_K+`)** |
| **`adapter_model.safetensors`** | `102,523,760 B` (`97.77 MiB`) | `396efe6e1a73b3e9af63d0fe8106a86cdab1ea7f410de10ae125668ce6fc2a9d` | **`v1.1` (`v3 c15`) PEFT safetensors (`150` GDN modules, `r=32`)** |
| **`adapter_config.json`** | `1,297 B` | `3a0f473a8fae5b438b4128f2b46e4a590545cc037d4baead257316174702a902` | **`v1.1` PEFT config (`Qwen/Qwen4-35B-A3B`, `CAUSAL_LM`)** |
| `gdn_lora_cycle_10.gguf` | `74,970,016 B` (`71.50 MiB`) | `7251be4b5dcd34615c94d74c067d7a9686ae8701f3c1af49a25f178dd44d00ac` | `v2 c10` GGUF LoRA (recommended for 2-bit `UD-IQ2_M`) |
| **`mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf`** | `497,742,688 B` (`0.4636 GiB`) | `63a72f248dddf80eafea6626addbad2d3d9d1b50790dcbaca59b608ee8da6844` | Standalone extracted `blk.40` NextN/MTP draft (`30` tensors) |

---

## Training Stability & `Q8_0` vs. `2-Bit MoE` Curve

![GDN-Only True-SAPO RLVR v3 Training Stability & 2-Bit MoE Interaction](../figures/fig3_rlvr_v2_learning_curve.png)

## License

Released under the **Apache License 2.0** (inherited from `Qwen/Qwen4-35B-A3B`).
