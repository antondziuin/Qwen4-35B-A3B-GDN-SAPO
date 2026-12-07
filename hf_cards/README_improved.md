---
base_model:
- Qwen/Qwen4-35B-A3B
- unsloth/Qwen4-35B-A3B-GGUF
base_model_relation: finetune
quantized_by: AntonDziuin
license: apache-2.0
language:
- en
library_name: gguf
pipeline_tag: text-generation
tags:
- qwen
- qwen4
- qwen4_moe
- qwen4exp
- gguf
- llama.cpp
- quantized
- moe
- gated-deltanet
- rlvr
- sapo
- surgical-graft
- 16gb-vram
datasets:
- allenai/IF_multi_constraints_upto5
- KodCode/KodCode-Light-RL-10K
- DigitalLearningGmbH/MATH-lighteval
- openai/gsm8k
---

# Qwen4-35B-A3B-GDN-SAPO (`v1.1.1` Improved 16 GB GGUF — `v2 cycle_10` `13.88 GiB`)

> **Release `v1.1.1` Stable (Dual Donor Provenance & Full Statistical Transparency):** Shard-1 (`13.8804 GiB`) has been losslessly re-stamped (`911/911` tensors `100.000%` bit-identical to `v1.0.2`) to embed explicit upstream donor credit (`Unsloth (UD-IQ2_M donor) + AntonDziuin (surgical graft)`) inside GGUF KV metadata. We retain our `v2 cycle_10` graft here because our three `v3 cycle_15` 14G 2-bit MoE builds (`Q4_K-GDN 57.38%`, `HQ-GDN 57.10%`, `Soup50 57.26%`) scored lower on `IFBench-Think` than `v2 c10` (`44.00%` vs `37.67–39.33%`; see caveats below). For `Q8_0`/`BF16`/`vLLM` users, `v3 cycle_15` (`60.15%` single-seed `Q8_0`) + the `0.46 GiB` `blk.40` MTP draft live in [`GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA); the `v1.1.1` abliterated sibling (`t16 HQ-GDN`) lives in [`GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF).

An Apache-2.0, **16 GB VRAM** (`13.8804 GiB` active core + `10.7291 GiB` CPU-pinned `PLE-Q4` shard) surgical GDN-SAPO RLVR graft of **`Qwen/Qwen4-35B-A3B`** onto Unsloth's Dynamic v3.1 `UD-IQ2_M` donor:

1. **OOD-Clean GDN-Only True-SAPO RLVR (`v2 cycle_10`, `160` prompts / `46` SAPO steps / `3.34h`)**: Targets **only** the 30 Gated DeltaNet (GDN) linear-attention layers (`r=32, alpha=64` LoRA = `25.62M` trainable parameters = `0.073%` of the 35B core) on `allenai/IF_multi_constraints_upto5` (`0/58` IFBench overlap), `KodCode/KodCode-Light-RL-10K` (`344` rows blocked against HumanEval+), `MATH-lighteval`, and `gsm8k`.
2. **Surgical Tensor Graft onto Unsloth Dynamic v3.1 (`UD-IQ2_M`)**: Replaces **only** the 90 RL-modified GDN tensors (`30 x Q4_K attn_qkv_gate`, `30 x Q8_0 ssm_beta_alpha`, `30 x Q6_K ssm_out`) and shrinks the 3 unused NextN/MTP `blk.40` MoE tensors (`Q4_K -> Q2_K`, `-180.0 MiB` on disk, `0 MiB` VRAM). The remaining **`818 / 911` tensors (`93.96%` of Shard-1 weight bytes = `95.8%` of active `blk.0..39` weights)** remain **`100.00%` SHA-256 bit-identical** to [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ2_M`).
3. **Clean 2-Shard Repo**: Strictly **2 GGUF shards** live at repo root so `llama-server -hf` OCI manifest resolution stays clean.

- **Full Code, `56` Offline Tests, Per-Item Outcomes & `recompute_stats.py`**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **Standalone LoRA (`v3 c15` & `v2 c10`) + `0.46 GiB` MTP Draft**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA)
- **Abliterated Sibling (`v1.1.1 t16 HQ-GDN 14.12 GiB`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF)

---

## Quick Start (`16 GB`, `12 GB / 16 GB RAM`, & `262K–1M` Context)

- **Requirements**: Bleeding-edge [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`qwen4exp` + `qwen4` pre-tokenizer). Do **NOT** append `:tag` to `-hf` (omitting `:tag` auto-downloads both shards cleanly). Text-only GGUF (compatible with external upstream `Qwen4-35B-A3B` `mmproj` via `--mmproj <path>`).

```bash
# 1) 16 GB GPU (32K q8_0 KV, 134–136 tok/s on RTX 5080)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 2) 12 GB GPU & Tight 16 GB Host RAM (offload 10 MoE layers to CPU + lazy mmap PLE)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 --n-cpu-moe 10 -c 16384 -ctk q8_0 -ctv q8_0 -fa on \
  --load-mode mmap --lazy-mode on --cache-ram 0 \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 3) 262K–1M Long-Context on 16–24 GB GPU (30/40 GDN constant-state + q4_0 KV + -ub 64)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 --n-cpu-moe 4 -c 262144 -ctk q4_0 -ctv q4_0 -fa on -ub 64 \
  --load-mode mmap --lazy-mode on --cache-ram 0 \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

---

## `v1.1.1` Benchmarks (Single-Seed, Showing `fin-cond`, `trunc%` & Mean KLD)

Deterministic harness (`seed=42`, `top_p=0.95`, `top_k=20`, `T=1.0` Think / `T=0.0` No-Think, `16,384`-tok Think cap, `4,096`-tok HumanEval+ cap). Every metric is independently recomputable from `results/v1_1/per_item/*.jsonl` via `python scripts/recompute_stats.py --verify`:

| Model | Size (GiB) | WikiText-2 KLD / Top-1 | GPQA (198) `[fin-cond / trunc]` | HumanEval+ (164) | IFB-Think S / L (300) `[fin-cond / trunc]` | IFB-NT S / L (300) | 4-Bench Mean | 32K NIAH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Q8_0` | 35.61 | `0.00000` / 100.0% | **79.80%** `[92.40% / 13.64%]` | 89.02% | 39.67% / 48.67% `[46.25% / 15.67%]` | 23.00% / 28.00% | 57.87% | 60/60 |
| `Q8_0` + `v3 c15` LoRA | 35.68 | — | **79.80%** `[92.94% / 14.14%]` | **91.46%** | **44.67% / 52.33%** `[50.19% / 12.33%]` | **24.67% / 31.00%** | **60.15%** | 60/60 |
| Unsloth `UD-IQ2_M` (Donor) | 14.06 | **`0.13495` / 85.00%** | 77.78% `[91.62% / 15.66%]` | 86.59% | 37.67% / 48.00% `[46.09% / 19.00%]` | 23.67% / 27.67% | 56.42% | 60/60 |
| Unsloth `UD-IQ2_S` | 13.06 | `0.16318` / 83.66% | 76.77% `[89.94% / 14.65%]` | 88.41% | 40.33% / 49.00% `[46.48% / 14.67%]` | 22.00% / 27.00% | 56.88% | 60/60 |
| `Base_CNIF_13.81G` *(PTQ)* | 13.89 | `0.19998` / 82.29% | 77.27% `[90.53% / 14.65%]` | 84.76% | 41.33% / 49.67% `[51.46% / 20.33%]` | 21.67% / 28.00% | 56.26% | 60/60 |
| **`Improved 13.88G` (This Model ★)** | **13.88** | `0.13937` / 84.89% | 77.27% `[91.62% / 15.66%]` | 89.02% | **44.00% / 53.33%** `[51.18% / 15.33%]` | **24.00% / 28.67%** | **58.57%** | 60/60 |
| `v1.1.1 Abliterated t16` (Sibling) | 14.12 | `0.14933` / 84.38% | **79.29%** `[92.90% / 14.65%]` | 88.41% | 40.33% / 49.00% `[47.08% / 14.33%]` | 23.67% / 28.00% | 57.93% | 60/60 |
| `v3 c15 Q4_K-GDN` *(ablation)* | 13.88 | `0.14031` / 84.94% | 78.79% `[91.23% / 13.64%]` | 88.41% | 38.00% / 46.67% `[44.14% / 14.67%]` | 24.33% / 29.33% | 57.38% | 60/60 |
| `v3 c15 HQ-GDN` *(ablation)* | 14.12 | `0.13776` / 85.15% | 77.27% `[91.07% / 15.15%]` | **91.46%** | 37.67% / 46.67% `[43.75% / 14.67%]` | 22.00% / 28.00% | 57.10% | 60/60 |
| `v3+v2 Soup50 HQ-GDN` *(ablation)* | 14.12 | `0.13596` / 85.09% | 78.28% `[92.26% / 15.15%]` | 88.41% | 39.33% / 47.00% `[46.09% / 14.67%]` | 23.00% / 27.67% | 57.26% | 60/60 |

### Paired McNemar Tests (`Improved 13.88G` vs. All 4 Baselines + `v1.1` Ablations)

*Note: Across all `175` tests (`25` pairs × `7` metrics) and the `50` headline README tests, **0/175** and **0/50** survive Holm-Bonferroni or Benjamini-Hochberg FDR at `α = 0.05`. All `p`-values below are raw two-sided exact binomial McNemar `p`; `p_holm_175 = 1.000` on every row below.*

| Comparison (`Improved 13.88G` vs.) | GPQA (198) | HumanEval+ (164) | IFB-Think Strict (300) | IFB-NoThink Strict (300) | Pooled 962 Strict |
|---|---|---|---|---|---|
| `UD-IQ2_M` (14.06 GiB Donor) | `-0.51 pp` (`11/12`, `p=1.000`) | `+2.44 pp` (`11/7`, `p=0.481`) | `+6.33 pp` (`47/28`, `p=0.0370`, `q_bh50=0.264`) | `+0.33 pp` (`12/11`, `p=1.000`) | `+2.39 pp` (`81/58`, `p=0.0616`) |
| `Base Q8_0` (35.61 GiB) | `-2.53 pp` (`10/15`, `p=0.424`) | `+0.00 pp` (`8/8`, `p=1.000`) | `+4.33 pp` (`38/25`, `p=0.130`) | `+1.00 pp` (`21/18`, `p=0.749`) | `+1.14 pp` (`77/66`, `p=0.403`) |
| `UD-IQ2_S` (13.06 GiB) | `+0.51 pp` (`13/12`, `p=1.000`) | `+0.61 pp` (`11/10`, `p=1.000`) | `+3.67 pp` (`37/26`, `p=0.207`) | `+2.00 pp` (`17/11`, `p=0.345`) | `+1.98 pp` (`78/59`, `p=0.124`) |
| `Base_CNIF_13.81G` (Pure PTQ) | `+0.00 pp` (`13/13`, `p=1.000`) | `+4.27 pp` (`14/7`, `p=0.189`) | `+2.67 pp` (`38/30`, `p=0.396`) | `+2.33 pp` (`22/15`, `p=0.324`) | `+2.29 pp` (`87/65`, `p=0.0882`) |
| `v1.1.1 Abliterated t16` | `-2.02 pp` (`10/14`, `p=0.541`) | `+0.61 pp` (`7/6`, `p=1.000`) | `+3.67 pp` (`33/22`, `p=0.177`) | `+0.33 pp` (`16/15`, `p=1.000`) | `+0.94 pp` (`66/57`, `p=0.471`) |
| `v3 c15 Q4_K-GDN` (13.88G) | `-1.52 pp` (`10/13`, `p=0.678`) | `+0.61 pp` (`8/7`, `p=1.000`) | `+6.00 pp` (`38/20`, `p=0.0247`) | `-0.33 pp` (`12/13`, `p=1.000`) | `+1.56 pp` (`68/53`, `p=0.203`) |
| `v3 c15 HQ-GDN` (14.12G) | `+0.00 pp` (`12/12`, `p=1.000`) | `-2.44 pp` (`4/8`, `p=0.388`) | `+6.33 pp` (`41/22`, `p=0.0226`) | `+2.00 pp` (`16/10`, `p=0.327`) | `+2.18 pp` (`73/52`, `p=0.0732`) |

### Methodological Caveats
- **Truncation & single-seed variance**: Part of the `+6.33 pp` `IFBench-Think` gain over `UD-IQ2_M` reflects fewer `16K` truncations (`15.33%` vs `19.00%`; `fin-cond` `51.18%` vs `46.09%`), evaluated on a single `T=1.0` draw (`seed=42`).
- **KLD vs. WikiText-2 PPL**: Mean KLD vs `Q8_0` (`0.13937`) is slightly higher than untouched `UD-IQ2_M` (`0.13495`). Raw WikiText-2 PPL is not cited as a beat over `Q8_0` because Unsloth Dynamic v3.1 calibration-set scale optimization drives raw WikiText-2 PPL below un-tuned `Q8_0` (`UD-IQ2_S 7.169 < UD-IQ2_M 7.181 < Q8_0 7.642`) even when KLD degrades.
- **Safety alignment intact**: Non-abliterated (`Refusal2048 STRICT Dual = 100.0%`, `0%` deg).

---

## Verified Local RTX 5080 (16 GB) Telemetry & `v1.1.1` Checksums

- **Measured VRAM & Speed (32K `q8_0` KV)**: `14,245 MiB` net peak (`15,647 / 16,303 MiB` total, `7.2–8.2s` load); **No-Think `136.20 tok/s`**, **Think-ON `134.23 tok/s`**, **2.8K Prefill `2,285 tok/s`**, needle PASS (`0` graph reallocs).
- **Dual-Provenance GGUF KV Header**: `general.quantized_by = "Unsloth (UD-IQ2_M donor) + AntonDziuin (surgical graft)"`, `general.source.donor = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF"`, `911/911` tensors bit-identical (`tensor_payload_sha256 = 5e6cde65d2f1ee214b71afc7983069ee0dc45af4be1947eb72e5ccb3c7e4d025`).

| File | Size | SHA-256 | Provenance |
|---|---:|---|---|
| `Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00001-of-00002.gguf` | `14,903,993,216 B` (`13.8804 GiB`) | `6d8c70da65799faca39ec7bc44ebd8225447cf187204cf0cc982b21ddc71f2ab` | Surgical GDN-SAPO `v2 c10` Graft on Unsloth `UD-IQ2_M` (`v1.1.1` dual-provenance header) |
| `Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00002-of-00002.gguf` | `11,520,258,240 B` (`10.7291 GiB`) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | Unmodified Apache-2.0 Unsloth `PLE-Q4` Shard-2 |

---

## Attribution & License

Released under **Apache 2.0** (inherited from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)).

## Figures

![Canonical 962-Prompt OOD Benchmark Comparison](../figures/fig1_benchmarks_comparison.png)

![Quantization, Surgical Graft & Controlled Donor Ablations](../figures/fig2_quantization_kld_graft_ablation.png)

![GDN-Only True-SAPO RLVR v3 Training Stability & 2-Bit MoE Drop](../figures/fig3_rlvr_v2_learning_curve.png)

![Strict Refusal Audit, Manual Qualitative Check & Top-3 KLD Pareto](../figures/fig4_4hc_selective_moe_abliteration.png)
