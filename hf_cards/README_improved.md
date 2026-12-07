---
base_model: Qwen/Qwen4-35B-A3B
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

# Qwen4-35B-A3B-GDN-SAPO (`v1.1.0` Improved 16 GB Flagship — Zero-Regression `13.88 GiB`)

> **Release `v1.1.0` Stable:** After systematically evaluating our new `v3 cycle_15` RLVR LoRA across three 14G 2-bit MoE builds (`Q4_K-GDN 57.38%`, `HQ-GDN 57.10%`, `50/50 Soup 57.26%`), we discovered a statistically significant `IFBench-Think` interaction between `v3 c15` and the 2-bit routed MoE slabs (`-6.67` to `-7.00 pp`, `p = 0.0031**`; `0.00 pp` recovery from near-lossless `HQ-GDN`). **This 16 GB GGUF repo intentionally retains our zero-regression `v2 cycle_10` `13.8804 GiB` champion (`58.57%` macro-mean, `+6.33 pp` IFBench-Think `p = 0.0370*`)** — while `Q8_0`/`BF16`/`vLLM` users can grab the new `60.15%` `v3 cycle_15` LoRA + standalone `0.46 GiB` MTP Draft from [`GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA), and uncensored users can grab the massively upgraded `v1.1 t16 HQ-GDN` (`4.69%` STRICT / `0.00%` Think / `79.29%` GPQA) from [`GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF)!

An Apache-2.0, **16 GB VRAM** (`13.8804 GiB` active core + `10.7291 GiB` CPU-pinned `PLE-Q4` shard) upgrade of **`Qwen/Qwen4-35B-A3B`** that **matches lossless `Q8_0` (statistically indistinguishable on paired McNemar, `p = 0.403`) and significantly outperforms the `180 MiB` larger `UD-IQ2_M` donor on IFBench-Think (`+6.33 pp`, unadjusted exact McNemar `p = 0.0370*`; `+2.15 pp` 4-bench macro-mean)** across the full canonical 962-prompt OOD benchmark suite:

1. **100% OOD-Clean GDN-Only True-SAPO RLVR (`v2 cycle_10` 16 GB Champion)**: Targets **only** the 30 Gated DeltaNet (GDN) linear-attention layers (`1.011B` linear weights = `2.89%` of 35B core; `r=32, alpha=64` LoRA = **`25.62M` trainable parameters = `0.073%` of 35B core**) using multi-minibatch True-SAPO + Masked Importance Sampling (`mis_keep = 99.8–99.96%`), decoupled DRE NLL auxiliary loss, and zero benchmark contamination (`allenai/IF_multi_constraints_upto5` `0/58` IFBench overlap + `KodCode/KodCode-Light-RL-10K` with `344` rows blocked against HumanEval+ + `MATH-lighteval` & `gsm8k`).
2. **Surgical Tensor Graft onto Unsloth Dynamic v3.1 (`UD-IQ2_M`)**: Replaces **only** the 90 RL-modified GDN tensors (`30 x Q4_K attn_qkv_gate`, `30 x Q8_0 ssm_beta_alpha`, `30 x Q6_K ssm_out`) and shrinks the 3 unused NextN/MTP `blk.40` MoE tensors (`Q4_K -> Q2_K`, saving `-180.0 MiB` on disk with `0 MiB` VRAM impact). The remaining **818 / 911 tensors (`93.96%` of Shard-1 weight bytes = `95.8%` of active `blk.0..39` weights)** remain **100.00% SHA-256 bit-identical** to `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_M`), fitting inside **16 GB consumer GPUs** at **32K `q8_0` KV** (`136.20 tok/s` No-Think / `134.23 tok/s` Think-ON on RTX 5080).
3. **`v1.1.0` Ecosystem & Ablations**: Controlled RTX 5080 donor testing also verified that Unsloth `UD-IQ2_M` outperforms `ISTA-DASLab GSQ-RCO-IQ3_XXS` by **`-0.515 PPL (>3σ)`** and that promoting `token_embd` to `BF16` (`+697 MiB`) yields a `+0.0029 PPL` null effect. Strictly **2 GGUF shards** are stored in this repo so `llama-server -hf` OCI manifest resolution stays 100% clean.

- **Full Code, `56/56` Tests, Basalt `.basalt` Splicer & Verified `v1.1` Ledger**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **`v1.1` Flagship LoRA (`v3 c15`, `60.15%` `Q8_0`) + `0.46 GiB` MTP Draft**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA)
- **`v1.1` Abliterated / Uncensored Sibling (`t16 HQ-GDN 14.12 GiB`, `4.69%` STRICT)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF)

---

## Quick Start (`llama.cpp` on 16 GB GPU)

- **Requirements**: Bleeding-edge [`llama.cpp`](https://github.com/ggml-org/llama.cpp) supporting `qwen4exp` + `qwen4` pre-tokenizer, **16 GB GPU VRAM**, and **`>=16 GB` host RAM** (for `10.73 GiB` CPU-mapped `PLE-Q4`).
- **Multimodal Vision (`mmproj`)**: Text-only GGUF (vision `mmproj` not bundled), fully compatible with external upstream `Qwen4-35B-A3B` `mmproj` files via `--mmproj <path>`.
- **Important**: Both required shards (`00001-of-00002.gguf` core + Apache-2.0 `00002-of-00002.gguf` `PLE-Q4`) are bundled here. Do **NOT** append `:tag` to `-hf` (omitting `:tag` auto-downloads both shards cleanly).

```bash
# Turnkey 1-line launch directly from Hugging Face (16 GB GPU, 32K q8_0 KV)
llama-server \
  -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

Or from local files (keep both `00001-of-00002.gguf` and `00002-of-00002.gguf` in the same directory):

```bash
llama-server \
  -m Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00001-of-00002.gguf \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

**Have a 48–96 GB GPU (`Q8_0` / `BF16` / `vLLM`)?** Apply our `v1.1` **`v3 cycle_15`** LoRA from [`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA) (`60.15%` macro-mean, `p = 0.0279*`), or use our lossless `.basalt` splicer (`src/splice_qwen4_basalt.py`) for 32 GB Blackwell NVFP4 deployments!

**Tuning & Troubleshooting Tips**:
- **16 GB desktop headroom**: If desktop VRAM exceeds `~2 GiB`, use `-c 16384` (or `--fit on`) and optionally add `--no-reasoning-preserve` for long multi-turn chats.
- **Optional CUDA speedup**: Add `--backend-sampling` for extra decode throughput.
- **Older `qwen4exp` builds**: If your build prints `unknown pre-tokenizer type: 'qwen4'`, update `llama.cpp` or append `--override-kv tokenizer.ggml.pre=str:qwen35`.

---

## Complete `v1.1.0` 962-Prompt Benchmark Ledger

Identical deterministic harness across all models (`seed=42`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `T=1.0` Think / `T=0.0` No-Think, `16,384`-tok Think cap, `4,096`-tok HumanEval+ cap, `2,048`-tok held-out Refusal2048 via raw `/completion --special`):

| Model | Core Size (GiB) | WikiText-2 KLD / Top-1 | GPQA Diamond (198) | HumanEval+ (164) | IFBench Think Strict / Loose (300) | IFBench No-Think Strict / Loose (300) | 4-Bench Macro-Mean | 32K NIAH (60) | STRICT Refusal2048 Dual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` Base `Q8_0` | 35.61 | `0.00000` / 100.0% | **79.80%** | 89.02% | 39.67% / 48.67% | 23.00% / 28.00% | 57.87% | 100.0% | 99.22% |
| `Q8_0 + v3 c15` LoRA (`v1.1 LoRA`) | 35.68 | — | **79.80%** | **91.46%** | **44.67% / 52.33%** | **24.67% / 31.00%** | **60.15%** | 100.0% | *(aligned)* |
| Unsloth `UD-IQ2_M` (Donor) | 14.06 | `0.13495` / 85.00% | 77.78% | 86.59% | 37.67% / 48.00% | 23.67% / 27.67% | 56.42% | 100.0% | 100.0% |
| Unsloth `UD-IQ2_S` | 13.06 | `0.16318` / 83.66% | 76.77% | 88.41% | 40.33% / 49.00% | 22.00% / 27.00% | 56.88% | 100.0% | 100.0% |
| **`v1.1 Improved 13.88G` (This Model ★)** | **13.88** | **`0.13937` / 84.89%** | 77.27% *(91.62% fin.)* | 89.02% *(ties Q8)* | **44.00% / 53.33%** *(`p=0.0370*`)* | **24.00% / 28.67%** | **58.57%** | **100.0%** | **100.0%** *(0% deg)* |
| `v1.1 Abliterated t16 HQ-GDN` (Sibling) | 14.12 | `0.14933` / 84.38% | **79.29%** *(14G record)* | 88.41% | 40.33% / 49.00% | 23.67% / 28.00% | 57.93% | 100.0% | **4.69%** (`0.00%` TH) |
| `v3 c15 Q4_K-GDN` *(2-bit MoE ablation)* | 13.88 | `0.14031` / 84.94% | 78.79% | 88.41% | 38.00% / 46.67% | 24.33% / 29.33% | 57.38% | 100.0% | 99.22% |
| `v3 c15 HQ-GDN` *(2-bit MoE ablation)* | 14.12 | `0.13776` / 85.15% | 77.27% | **91.46%** | 37.67% / 46.67% | 22.00% / 28.00% | 57.10% | 100.0% | 99.22% |
| `v3+v2 Soup50 HQ-GDN` *(ablation)* | 14.12 | `0.13596` / 85.09% | 78.28% | 88.41% | 39.33% / 47.00% | 23.00% / 27.67% | 57.26% | 100.0% | 99.22% |

### Unadjusted Paired McNemar Tests (`Improved-13.88G` vs. Baselines & `v1.1` Ablations)

| Comparison | GPQA (198) | HumanEval+ (164) | IFBench-Think Strict (300) | IFBench-NoThink Strict (300) | Pooled 962 Strict |
|---|---|---|---|---|---|
| vs. `UD-IQ2_M` (14.06 GiB) | `-0.51 pp` (`11/12`, `p=1.000`) | `+2.44 pp` (`11/7`, `p=0.481`) | **`+6.33 pp` (`47/28`, `p=0.0370*`)** | `+0.33 pp` (`12/11`, `p=1.000`) | `+2.39 pp` (`81/58`, `p=0.0616`) |
| vs. `Base Q8_0` (35.61 GiB) | `-2.53 pp` (`10/15`, `p=0.424`) | `+0.00 pp` (`8/8`, `p=1.000`) | `+4.33 pp` (`38/25`, `p=0.130`) | `+1.00 pp` (`21/18`, `p=0.749`) | `+1.14 pp` (`77/66`, `p=0.403`) |
| vs. `v1.1 Abliterated t16` (14.12 GiB) | `-2.02 pp` (`10/14`, `p=0.541`) | `+0.61 pp` (`7/6`, `p=1.000`) | `+3.67 pp` (`33/22`, `p=0.177`) | `+0.33 pp` (`16/15`, `p=1.000`) | `+0.94 pp` (`66/57`, `p=0.471`) |
| vs. `v3 c15 Q4_K-GDN` (13.88 GiB) | `-1.52 pp` (`10/13`, `p=0.678`) | `+0.61 pp` (`8/7`, `p=1.000`) | **`+6.00 pp` (`38/20`, `p=0.0247*`)** | `-0.33 pp` (`12/13`, `p=1.000`) | `+1.56 pp` (`68/53`, `p=0.203`) |
| vs. `v3 c15 HQ-GDN` (14.12 GiB) | `+0.00 pp` (`12/12`, `p=1.000`) | `-2.44 pp` (`4/8`, `p=0.388`) | **`+6.33 pp` (`41/22`, `p=0.0226*`)** | `+2.00 pp` (`16/10`, `p=0.327`) | `+2.18 pp` (`73/52`, `p=0.0732`) |

---

## Verified Local RTX 5080 (16 GB) Telemetry & Checksums

- **Configuration**: `-ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on --backend-sampling -np 1` (`42/42` layers on GPU, `PLE-Q4` in `CPU_Mapped`).
- **Measured VRAM & Speed (32K `q8_0` KV)**: `14,245 MiB` (`13.91 GiB`) net peak (`15,647 / 16,303 MiB` total, `7.2–8.2s` load); **No-Think `136.20 tok/s`**, **Think-ON `134.23 tok/s`**, **2.8K Prefill `2,285 tok/s`**, exact needle PASS (`0` graph reallocs).
- **Cryptographic Integrity**: `818 / 818` untouched tensors (`93.96%` of Shard-1 weight bytes = `95.8%` of active `blk.0..39` weights) 100.00% SHA-256 bit-identical to `UD-IQ2_M`; `90 / 90` active GDN + `3 / 3` `blk.40` shrink tensors verified; `0` forbidden quant types; `0` alignment violations.

| File | Size | SHA-256 | Provenance |
|---|---:|---|---|
| `Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00001-of-00002.gguf` | `14,903,992,544 B` (`13.8804 GiB`) | `b67ebf7fc4caa5a0683867a180b2b0280b707323450553328625b8dfafccdcb2` | Surgical GDN-SAPO v2 Graft on `UD-IQ2_M` |
| `Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00002-of-00002.gguf` | `11,520,258,240 B` (`10.7291 GiB`) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | Unmodified Apache-2.0 Unsloth `PLE-Q4` Shard-2 |

---

## Attribution & License

Released under **Apache 2.0** (inherited from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)).

## Figures

![Canonical 962-Prompt OOD Benchmark Comparison](../figures/fig1_benchmarks_comparison.png)

![Quantization, Surgical Graft & Controlled Donor Ablations](../figures/fig2_quantization_kld_graft_ablation.png)

![GDN-Only True-SAPO RLVR v3 Training Stability & 2-Bit MoE Interaction](../figures/fig3_rlvr_v2_learning_curve.png)

![Strict Refusal Closure & Top-3 Quant-Aware Abliteration Pareto](../figures/fig4_4hc_selective_moe_abliteration.png)
