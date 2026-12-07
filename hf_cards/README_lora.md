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

# Qwen4-35B-A3B-GDN-SAPO-LoRA (`v1.1.1` — `v3 cycle_15` + `v2 cycle_10` + `blk.40` MTP Draft)

> **Release `v1.1.1` Stable (Full Statistical Transparency & Reproducibility):** Root PEFT weights and flagship GGUF LoRA are **`GDN-SAPO RLVR v3 cycle_15`** (`240` prompts / `72` SAPO steps / `6.75h`, `60.15%` single-seed `Q8_0` macro-mean: `+5.00 pp` IFBench-Think raw `p = 0.0357`, `+2.49 pp` Pooled 962 raw `p = 0.0279`; `0/50` README headline tests survive Holm-Bonferroni / BH-FDR at `α = 0.05`, `p_holm_50 = 1.000` / `q_bh_50 = 0.264`). We retain `gdn_lora_cycle_10.gguf` for 2-bit `UD-IQ2_M` grafters and host the standalone **`0.4636 GiB` `blk.40` MTP Draft** under `mtp/`.

Drop-in Apache-2.0 **GDN-Only True-SAPO RLVR** `r=32, alpha=64` LoRA adapters for **`Qwen/Qwen4-35B-A3B`**, targeting **exclusively** the 30 Gated DeltaNet (GDN) linear-attention layers (`150` HF modules / `180` fused GGUF LoRA tensors; **`25.62M` trainable parameters = `0.073%` of 35B core**).

1. **Root PEFT safetensors (`v3 cycle_15`)**: `adapter_model.safetensors` + `adapter_config.json` (`"task_type": "CAUSAL_LM"`) for `PeftModel.from_pretrained()` / `BF16` / `vLLM` / `SGLang`.
2. **`gdn_lora_v3_cycle_15.gguf` (`71.50 MiB`)**: Recommended for **`Q8_0`**, **`UD-Q4_K_XL`**, **`Q4_K_M`**, and high-precision GGUFs.
3. **`gdn_lora_cycle_10.gguf` (`71.50 MiB`, `v2 c10`)**: Retained for **2-bit MoE (`UD-IQ2_M`)** grafting (`58.57%` single-seed macro-mean on `UD-IQ2_M`).
4. **Standalone `blk.40` MTP Draft (`mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf`, `0.4636 GiB`)**: Standalone NextN/MTP `blk.40` shard (`30` tensors: `17 Q4_K, 11 F32, 2 BF16`) extracted via `src/export_mtp_draft_gguf.py`.

- **Full Code, `56` Offline Tests, Per-Item Outcomes & `recompute_stats.py`**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **16 GB Improved GGUF (`v2 c10` `13.88 GiB`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF)
- **16 GB Abliterated GGUF (`v1.1.1 t16 HQ-GDN 14.12 GiB`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF)

---

## Quick Start

```bash
# 1) Apply v3 cycle_15 LoRA onto Q8_0 / UD-Q4_K_XL in llama.cpp
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA gdn_lora_v3_cycle_15.gguf --local-dir .
llama-server -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --lora gdn_lora_v3_cycle_15.gguf \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 2) Download standalone 0.46 GiB blk.40 MTP draft shard
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA \
  mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf --local-dir .
```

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

## Single-Seed `Q8_0` Benchmark Progression (`962` Prompts, Showing `fin-cond` & `trunc%`)

Deterministic harness (`seed=42`, `top_p=0.95`, `top_k=20`, `T=1.0` Think / `T=0.0` No-Think, `16,384`-tok Think cap, `4,096`-tok HumanEval+ cap). Every number is recomputable from `results/v1_1/per_item/*.jsonl` via `python scripts/recompute_stats.py --verify`:

| Model (`Q8_0` Tier) | GPQA (198) `[fin-cond / trunc]` | HumanEval+ (164) | IFB-Think S / L (300) `[fin-cond / trunc]` | IFB-NT S / L (300) `[trunc]` | 4-Bench Mean | Pooled 962 | 32K NIAH |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Q8_0` (`35.61 GiB`) | **79.80%** `[92.40% / 13.64%]` | 89.02% | 39.67% / 48.67% `[46.25% / 15.67%]` | 23.00% / 28.00% `[5.33%]` | 57.87% | 51.14% (492) | 60/60 |
| `Q8_0` + `v2 c10` (`160` prompts / `46` steps) | 78.28% `[91.72% / 14.65%]` | **91.46%** | 42.00% / 51.00% `[48.84% / 14.00%]` | 23.33% / 28.67% `[8.67%]` | 58.77% | 52.08% (501) | 60/60 |
| `Q8_0` + `v3 c05` *(probe)* | **79.80%** `[92.40% / 13.64%]` | 89.02% | 41.67% / 48.00% `[47.51% / 13.00%]` | 20.67% / 27.00% `[7.67%]` | 57.79% | 51.04% (491) | 60/60 |
| `Q8_0` + `v3 c10` *(probe)* | 78.79% `[91.23% / 13.64%]` | 89.02% | 41.33% / 49.67% `[46.54% / 13.33%]` | 22.00% / 28.00% `[6.00%]` | 57.79% | 51.14% (492) | 60/60 |
| **`Q8_0` + `v3 c15` ★** (`240` prompts / `72` steps) | **79.80%** `[92.94% / 14.14%]` | **91.46%** | **44.67% / 52.33%** `[50.19% / 12.33%]` | **24.67% / 31.00%** `[6.67%]` | **60.15%** | **53.64% (516)** | 60/60 |

### Statistical Caveats & Known Limitations
- **Multiple-testing control**: Comparing `v3 c15 Q8_0` vs `Base Q8_0`, raw exact McNemar `p` is `0.0279` on Pooled-962 (`67/43`, `+2.49 pp`) and `0.0357` on IFBench-Think (`30/15`, `+5.00 pp`), while GPQA (`13/13`, `p=1.000`), HumanEval+ (`8/4`, `p=0.388`), and IFB-NoThink (`16/11`, `p=0.442`) are non-significant. Across our `50` headline README tests (`175` total), **0/50** (**0/175**) survive Holm-Bonferroni (`p_holm_50 = 1.000`) or Benjamini-Hochberg FDR (`q_bh_50 = 0.264`) at `α = 0.05`.
- **Selection, truncation & RL scale**: `c15` was chosen after probing `c05/c10/c15` on the canonical 962-prompt eval suite (single `T=1.0` draw). Part of the `IFBench-Think` lift coincides with fewer `16K` truncations (`12.33%` vs `15.67%`). `v3` ran `240` prompts / `72` SAPO steps (`6.75h`, `79.94 GB` peak VRAM, IF train pass rate `20.83% -> 12.50%`) and did **not** meet its GPQA truncation target (`28/198` vs `27/198` truncated; `79.80%` vs `81–84%` goal).
- **2-bit MoE quantization drop**: Grafting `v3 c15` onto 2-bit `UD-IQ2_M` scored `37.67–39.33%` on `IFBench-Think` (`-5.33` to `-7.00 pp` vs `v3 c15 Q8_0`, raw `p = 0.0031–0.0365`; `HQ-GDN` recovered `0.00 pp`). Both a 2-bit MoE routing interaction and single-seed `T=1.0` regression to the mean may contribute; use `gdn_lora_v3_cycle_15.gguf` on `Q8_0`/`BF16`/`Q4_K+` and `gdn_lora_cycle_10.gguf` on 2-bit `UD-IQ2_M`.

---

## File Checksums (`v1.1.1`)

| File | Size | SHA-256 | Format / Usage |
|---|---:|---|---|
| **`gdn_lora_v3_cycle_15.gguf`** | `74,970,016 B` (`71.50 MiB`) | `987ec95f066d6481b974ab1812bd91a6648d5f8c496e4b3d2c323f23a2cd3ff8` | `v3 c15` `llama.cpp` GGUF LoRA (`Q8_0`/`Q4_K+`) |
| **`adapter_model.safetensors`** | `102,523,760 B` (`97.77 MiB`) | `396efe6e1a73b3e9af63d0fe8106a86cdab1ea7f410de10ae125668ce6fc2a9d` | `v3 c15` PEFT safetensors (`150` GDN modules, `r=32`) |
| **`adapter_config.json`** | `1,297 B` | `3a0f473a8fae5b438b4128f2b46e4a590545cc037d4baead257316174702a902` | `v3 c15` PEFT config (`Qwen/Qwen4-35B-A3B`, `CAUSAL_LM`) |
| `gdn_lora_cycle_10.gguf` | `74,970,016 B` (`71.50 MiB`) | `7251be4b5dcd34615c94d74c067d7a9686ae8701f3c1af49a25f178dd44d00ac` | `v2 c10` GGUF LoRA (recommended for 2-bit `UD-IQ2_M`) |
| **`mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf`** | `497,742,688 B` (`0.4636 GiB`) | `63a72f248dddf80eafea6626addbad2d3d9d1b50790dcbaca59b608ee8da6844` | Standalone extracted `blk.40` NextN/MTP draft (`30` tensors) |

---

## Training Stability & `Q8_0` vs. `2-Bit MoE` Curve

![GDN-Only True-SAPO RLVR v3 Training Stability & 2-Bit MoE Drop](../figures/fig3_rlvr_v2_learning_curve.png)

## License

Released under **Apache License 2.0** (inherited from `Qwen/Qwen4-35B-A3B`).
