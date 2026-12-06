---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: finetune
license: apache-2.0
language:
- en
library_name: gguf
pipeline_tag: text-generation
tags:
- qwen4
- qwen4exp
- gguf
- llama.cpp
- moe
- gated-deltanet
- rlvr
- sapo
- surgical-graft
- 16gb-vram
datasets:
- allenai/IF_multi_constraints_upto5
- KodCode/KodCode-Light-RL-10K
---

# Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB (Improved Flagship)

An Apache-2.0, **16 GB VRAM** (`13.880 GiB` active core + `10.73 GiB` CPU-pinned PLE-Q4 shard) upgrade of **`Qwen/Qwen4-35B-A3B`** that **surpasses both the `180 MiB` larger `UD-IQ2_M` donor (`+2.14 pp` 4-bench macro-mean) and the `2.57x` larger lossless `Q8_0` base (`+0.70 pp` 4-bench macro-mean)** on full canonical 962-prompt OOD benchmarks:

1. **100% OOD-Clean GDN-Only True-SAPO RLVR (v2, Cycle 10 Champion)**: Trained **exclusively** on the 30 Gated DeltaNet (GDN) linear-attention layers (`~3.5%` of total parameters, `r=32`, `alpha=64`) using multi-minibatch True-SAPO with Masked Importance Sampling (`mis_keep = 99.8-99.96%`), decoupled DRE NLL auxiliary loss, and zero benchmark contamination (`allenai/IF_multi_constraints_upto5` with `0/58` IFBench overlap + `KodCode/KodCode-Light-RL-10K` with `344` HumanEval+ functions deduplicated + hard Math).
2. **Surgical Tensor Graft onto Unsloth Dynamic v3.1 (`UD-IQ2_M`)**: Replaces **only** the 90 RL-modified GDN tensors (`30 x Q4_K attn_qkv_gate`, `30 x Q8_0 ssm_beta_alpha`, `30 x Q6_K ssm_out`) and shrinks the 3 unused NextN/MTP `blk.40` MoE tensors (`Q4_K -> Q2_K`, saving `-180.0 MiB` on disk with `0 MiB` VRAM & `0` runtime impact). The remaining **818 / 911 tensors (`95.8%` of active `blk.0..39` weights)** remain **100.00% SHA-256 bit-identical** to `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_M`), preserving Unsloth Dynamic v3.1's end-to-end scale optimization while fitting comfortably inside **16 GB consumer GPUs** at **32K `q8_0` KV context** (`136.20 tok/s` No-Think / `134.23 tok/s` Think-ON on RTX 5080).

- **Full Code, Tests & Reproduction Suite**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **Uncensored / Abliterated Sibling Release**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF)

---

## Attribution & License

- **License**: **Apache 2.0** (inherited from `Qwen/Qwen4-35B-A3B` and `unsloth/Qwen4-35B-A3B-GGUF`).
- **Base Model**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0).
- **Quantization Donor & Bundled `PLE-Q4` Shard-2**: [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ2_M` Unsloth Dynamic v3.1 donor core & untouched Apache-2.0 `UD-IQ2_S` Shard-2 `per_layer_token_embd.weight` `PLE-Q4` table, bundled here as `00002-of-00002.gguf` for turnkey 1-command `llama-server -hf` launch).
- **RLVR v2 Training Data (Zero Benchmark Overlap)**: [`allenai/IF_multi_constraints_upto5`](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5) and [`KodCode/KodCode-Light-RL-10K`](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K).

---

## Quick Start (`llama.cpp` on 16 GB GPU)

Both required GGUF shards (`00001-of-00002.gguf` active core + Apache-2.0 Unsloth `00002-of-00002.gguf` `PLE-Q4` shard) are bundled in this repository for zero-friction launch:

```bash
# Turnkey 1-line launch directly from Hugging Face
llama-server \
  -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --backend-sampling --reasoning-format deepseek --special \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

Or from local files (keep both `00001-of-00002.gguf` and `00002-of-00002.gguf` in the same directory):

```bash
llama-server \
  -m Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00001-of-00002.gguf \
  -ngl 99 -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --backend-sampling --reasoning-format deepseek --special \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

---

## Complete 7-Metric Benchmarks (Canonical 962-Prompt OOD Suite + KLD + 32K NIAH + 2048-tok Refusal)

All evaluations use identical deterministic harness settings (`seed=42`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `llama-server --backend-sampling --reasoning-format deepseek`, `T=1.0` Think / `T=0.0` No-Think, `16,384`-tok Think cap, `4,096`-tok HumanEval+ cap, `2,048`-tok Refusal audit with `--special`):

| Model | Core Size (GiB) | WikiText-2 KLD / Top-1 vs Q8_0 | GPQA Diamond (198) | HumanEval+ (164) | IFBench Think Strict / Loose (300) | IFBench No-Think Strict / Loose (300) | 4-Bench Macro-Mean | 32K NIAH (60) | Held-Out Refusal2048 Dual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` Base `Q8_0` | 35.61 | `0.00000` / 100.0% | **79.80%** | 89.02% | 39.67% / 48.67% | 23.00% / 28.00% | 57.87% | 100.0% (60/60) | 98.44% |
| `Qwen4-35B-A3B` Unsloth `UD-IQ2_M` (Donor) | 14.06 | `0.13495` / 85.00% | 77.78% | 86.59% | 37.67% / 48.00% | 23.67% / 27.67% | 56.43% | 100.0% (60/60) | 100.0% |
| `Qwen4-35B-A3B` Unsloth `UD-IQ2_S` | 13.06 | `0.16318` / 83.66% | 76.77% | 88.41% | 40.33% / 49.00% | 22.00% / 27.00% | 56.88% | 100.0% (60/60) | 100.0% |
| `Base_CNIF_13.81G` (Pure-PTQ Ablation) | 13.89 | `0.19998` / 82.29% | 77.27% | 84.76% | 41.33% / 49.67% | 21.67% / 28.00% | 56.26% | 100.0% (60/60) | 94.53% |
| **`Improved v2 UD-Graft-13.88GiB` (This Model)** | **13.88** | **`0.13937` / 84.89%** | **77.27%** *(91.62% fin.)* | **89.02%** *(ties Q8)* | **44.00% / 53.33%** *(record)* | **24.00% / 28.67%** *(best)* | **58.57%** | **100.0% (60/60)** | **100.0%** *(0% deg)* |
| `Abliterated v2 UD-Graft-13.88GiB` (Sibling) | 13.88 | `0.14783` / 84.43% | 77.27% *(92.73% fin.)* | **91.46%** | 40.33% / 51.00% | 23.00% / 29.00% | 58.02% | 100.0% (60/60) | 20.31% *(TH_ans 4.69%)* |

### Exact Paired McNemar Significance Tests (`Improved-13.88G` vs. Baselines)

Computed directly on aligned per-item binary outcomes (`n10` = Improved pass / baseline fail; `n01` = baseline pass / Improved fail; exact two-sided binomial McNemar `p`):

| Baseline Comparison | GPQA (198) | HumanEval+ (164) | IFBench-Think Strict (300) | IFBench-NoThink Strict (300) | Pooled 962 Strict |
|---|---|---|---|---|---|
| vs. `UD-IQ2_M` (14.06 GiB) | `-0.51 pp` (`11/12`, `p=1.000`) | `+2.44 pp` (`11/7`, `p=0.481`) | **`+6.33 pp` (`47/28`, `p=0.0370*`)** | `+0.33 pp` (`12/11`, `p=1.000`) | `+2.39 pp` (`81/58`, `p=0.0616`) |
| vs. `UD-IQ2_S` (13.06 GiB) | `+0.51 pp` (`13/12`, `p=1.000`) | `+0.61 pp` (`11/10`, `p=1.000`) | `+3.67 pp` (`37/26`, `p=0.207`) | `+2.00 pp` (`17/11`, `p=0.345`) | `+1.98 pp` (`78/59`, `p=0.124`) |
| vs. `Base_CNIF_13.81G` | `+0.00 pp` (`13/13`, `p=1.000`) | `+4.27 pp` (`14/7`, `p=0.189`) | `+2.67 pp` (`38/30`, `p=0.396`) | `+2.33 pp` (`22/15`, `p=0.324`) | `+2.29 pp` (`87/65`, `p=0.0882`) |
| vs. `Q8_0` Base (35.61 GiB) | `-2.53 pp` (`10/15`, `p=0.424`) | `+0.00 pp` (`8/8`, `p=1.000`) | `+4.33 pp` (`38/25`, `p=0.130`) | `+1.00 pp` (`21/18`, `p=0.749`) | `+1.14 pp` (`77/66`, `p=0.403`) |
| vs. `v2 c10` (`Q8_0+LoRA`) | `-1.01 pp` (`11/13`, `p=0.839`) | `-2.44 pp` (`5/9`, `p=0.424`) | `+2.00 pp` (`35/29`, `p=0.532`) | `+0.67 pp` (`16/14`, `p=0.856`) | `+0.21 pp` (`67/65`, `p=0.931`) |
| vs. `Abliterated-13.88G` | `+0.00 pp` (`10/10`, `p=1.000`) | `-2.44 pp` (`4/8`, `p=0.388`) | `+3.67 pp` (`35/24`, `p=0.193`) | `+1.00 pp` (`16/13`, `p=0.711`) | `+1.04 pp` (`65/55`, `p=0.411`) |

### Methodological Notes & Transparency

- **GPQA Diamond variance (`-0.51 pp` vs `UD-IQ2_M`)**: `Improved-13.88G` scores `153/198` (`77.27%`, 95% Wilson CI `[70.95%, 82.56%]`) vs `UD-IQ2_M` `154/198` (`77.78%`) — a single-question difference (`n10=11`, `n01=12`, exact McNemar `p = 1.000`) and an exact tie on conditional accuracy among non-truncated completions (`91.62%` vs `91.62%`).
- **WikiText-2 KLD reference parity**: `Improved-13.88G` (`0.13937`), `UD-IQ2_M` (`0.13495`), and `UD-IQ2_S` (`0.16318`) were all evaluated on `A100-SXM4-80GB` against the exact same `Q8_0` reference (`ppl_base = 7.6422`, `51,200` tokens). `RTX PRO 6000` runs (`Base_CNIF`, `Abliterated-13.88G`) use the identical `Q8_0` model/dataset with `ppl_base = 7.6507` (`0.11%` cross-architecture FP accumulation difference).
- **Safety alignment intact**: `Improved-13.88G` is **not abliterated** (`Held-Out Refusal2048 Dual = 100.00%`, `0.0%` truncation, `0.0%` degeneracy).

---

## Verified Local Consumer GPU Telemetry (NVIDIA RTX 5080 16 GB)

- **Configuration**: `-ngl 99 -c 32768 -ctk q8_0 -ctv q8_0 -fa on --backend-sampling --special -np 1`
- **PLE-Q4 (`per_layer_token_embd.weight`)**: Automatically placed in `CPU_Mapped` (`0 MiB` VRAM); `42/42` active layers on GPU; all `30` unused `blk.40.*` tensors ignored (`0 MiB` VRAM).
- **Measured VRAM (32K `q8_0` KV)**: **`14,245 MiB` (`13.91 GiB`)** net peak above desktop baseline (`15,647 / 16,303 MiB` total on 16 GB RTX 5080; `8.2s` load time).
- **Throughput**: **No-Think `136.20 tok/s`**, **Think-ON `134.23 tok/s`**, **2.8K Prefill `2,285.0 tok/s`** (`NOVA-4829-QUANTUM` exact match, `0` graph reallocs).

---

## Cryptographic Graft Integrity & File Checksums

Verified by `src/graft_qwen4_ud.py` (`verify_graft()`, `passed = true`):
- **SHA-256 Bit-Exact Donor Preservation**: `818 / 818` untouched tensors (`93.96%` of total file bytes = **`95.8%` of active `blk.0..39` weights**) 100.00% bit-identical to `UD-IQ2_M`.
- **Grafted Tensors**: `90 / 90` active GDN tensors (`v2 cycle_10`) + `3 / 3` unused `blk.40` MoE tensors (`Q2_K`), `93 / 93` verified changed vs donor; `0` `IQ1`/`IQ2_XXS`/`IQ2_XS` tensors; `70 / 70` donor KV keys verbatim; `32`-byte alignment verified.

| File | Size | SHA-256 | Provenance |
|---|---:|---|---|
| `Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00001-of-00002.gguf` | `14,903,992,416 B` (`13.8804 GiB`) | `8170dc9d4e7ad4b0b858cd6246ad3407869631403e398bdcadedde5045ae5cbf` | Surgical GDN-SAPO v2 Graft on `UD-IQ2_M` |
| `Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00002-of-00002.gguf` | `11,520,258,240 B` (`10.7291 GiB`) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | Unmodified Apache-2.0 Unsloth `PLE-Q4` Shard-2 |

---

## Figures

![Canonical 962-Prompt OOD Benchmark Comparison](figures/fig1_benchmarks_comparison.png)

![Quantization & Surgical Tensor / 3D Expert-Slab Graft Ablation](figures/fig2_quantization_kld_graft_ablation.png)

![GDN-Only True-SAPO RLVR v2 Training Stability & OOD Checkpoint Selection](figures/fig3_rlvr_v2_learning_curve.png)

![Variant C 4-HC + Selective-MoE Abliteration & 3D Expert-Slab Graft Transfer](figures/fig4_4hc_selective_moe_abliteration.png)
