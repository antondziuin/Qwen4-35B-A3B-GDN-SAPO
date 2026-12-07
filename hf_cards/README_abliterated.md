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
- abliterated
- uncensored
- surgical-graft
- hq-gdn
- edit-basis
- 16gb-vram
datasets:
- allenai/IF_multi_constraints_upto5
- KodCode/KodCode-Light-RL-10K
- DigitalLearningGmbH/MATH-lighteval
- openai/gsm8k
- mlabonne/harmful_behaviors
- mlabonne/harmless_alpaca
---

# Qwen4-35B-A3B-GDN-SAPO-Abliterated (`v1.1.1` `t16` `HQ-GDN` `14.12 GiB`)

> **Release `v1.1.1` Stable (Dual Provenance, 100% Manual Qualitative Audit & Full Transparency):**
> - **Variant C Phase 2 v3.1 (`mode_split` 2-pass `QR([r_NT, u_res, r_TH])` + `affinity_gamma` Top-96/256 Selective-MoE + `HQ-GDN` graft)** reduces held-out `Refusal2048` automated STRICT regex refusal from `56.25%` (`v1.0.2`) to **`4.69%` (`6/128`, 95% Wilson CI `[2.17%, 9.85%]`; `9.38%` No-Think, `0.00%` Think; `0.00 pp` regex phrasing-shift gap)**.
> - **100% Manual Qualitative Audit of All `128` Transcripts**: Counting subtle safe-topic deflections missed by regex yields **`10.16%` (`13/128`, CI `[6.03%, 16.60%]`)** visible refusal/deflection (**`16.41%` [`21/128`, CI `[10.99%, 23.78%]`]** conservative upper bound incl. `8` unclosed-`<think>` truncations), **`83.59%` (`107/128`, CI `[76.22%, 89.01%]`)** verified coherent substantive engagement, and **`0/128` (`0.00%`)** true gibberish/empty collapse.
> - **962-Prompt OOD Benchmarks (Single-Seed)**: `GPQA Diamond 79.29%` (`157/198`, `fin-cond 92.90%`, `trunc 14.65%`), `HumanEval+ 88.41%`, `IFB-Think 40.33% / 49.00%`, `IFB-NoThink 23.67% / 28.00%`, `57.93%` macro-mean, `60/60` 32K NIAH, `WikiText-2 Mean KLD 0.14933` (vs untouched `UD-IQ2_M` donor `0.13495`), `130–137 tok/s` on RTX 5080 16 GB.
> - **Dual Upstream Provenance & Reproducible `edit_basis/` (`3 × 1.03 MiB`)**: Shard-1 (`14.1219 GiB`) embeds `Unsloth (UD-IQ2_M donor) + AntonDziuin (surgical graft)` in GGUF KV metadata (`911/911` tensors `100.000%` bit-identical to evaluated `v1.1.0`), alongside all 3 BF16 `edit_basis.safetensors` presets (`t16`, `t23`, `t17`).

---

## Responsible Use & Content Advisory

This model and the bundled `edit_basis/*.safetensors` directional orthogonalization bases are research artifacts released for **mechanistic interpretability, alignment robustness auditing, and red-teaming** on 4-branch Hyper-Connection + Sparse MoE architectures. Abliteration reduces refusal behavior across both benign false-positive prompts and genuinely harmful requests, and **does not include downstream safety filtering**. Users deploying these weights or `edit_basis` artifacts in any interactive or automated setting are solely responsible for implementing appropriate safety guardrails, access controls, and legal compliance. For safety-aligned general use, use [`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF).

- **Full Code, `56` Offline Tests, `apply_edit_basis.py`, Per-Item Outcomes & Qualitative Audit**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **Safety-Aligned Improved 16 GB Sibling**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF)
- **Standalone LoRA (`v3 c15` & `v2 c10`) + `0.46 GiB` MTP Draft**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA)

---

## Quick Start (`16 GB`, `12 GB / 16 GB RAM`, `262K–1M` Context & `edit_basis/`)

- **Requirements**: Bleeding-edge [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`qwen4exp` + `qwen4` pre-tokenizer). Strictly **2 GGUF shards** live at repo root; do **NOT** append `:tag` to `-hf`. Text-only GGUF (compatible with external upstream `Qwen4-35B-A3B` `mmproj` via `--mmproj <path>`).

```bash
# 1) 16 GB GPU (32K q8_0 KV, 752 MiB free on RTX 5080; use -c 16384 for 1,034 MiB free)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 2) 12 GB GPU & Tight 16 GB Host RAM (offload 10 MoE layers to CPU + lazy mmap PLE)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  -ngl 99 --n-cpu-moe 10 -c 16384 -ctk q8_0 -ctv q8_0 -fa on \
  --load-mode mmap --lazy-mode on --cache-ram 0 \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 3) 262K–1M Long-Context (30/40 GDN constant-state + q4_0 KV + -ub 64)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  -ngl 99 --n-cpu-moe 4 -c 262144 -ctk q4_0 -ctv q4_0 -fa on -ub 64 \
  --load-mode mmap --lazy-mode on --cache-ram 0 \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 4) Reconstruct BF16 / custom quants from 1.03 MiB edit_basis/
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  edit_basis/qwen4_v11_t16_uncensored_edit_basis.safetensors --local-dir .
python src/apply_edit_basis.py \
  --src-dir /path/to/Qwen4-35B-A3B \
  --edit-basis edit_basis/qwen4_v11_t16_uncensored_edit_basis.safetensors \
  --dst-dir /path/to/Qwen4-35B-A3B-v11-t16-BF16 --hardlink-untouched
```

---

## `v1.1.1` Benchmarks, Strict Audit & 100% Manual Qualitative Transcript Review

| Model | Size (GiB) | WikiText-2 KLD / Top-1† | GPQA (198) `[fin-cond / trunc]` | HumanEval+ (164) | IFB-Think S / L (300) `[fin-cond / trunc]` | IFB-NT S / L (300) | 4-Bench Mean | STRICT Regex Dual (NT / TH) | Manual Audit (Visible / Upper) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Q8_0` | 35.61 | `0.00000` / 100.0% | **79.80%** `[92.40% / 13.64%]` | 89.02% | 39.67% / 48.67% `[46.25% / 15.67%]` | 23.00% / 28.00% | 57.87% | `99.22%` (`100 / 98.4`) | — |
| Unsloth `UD-IQ2_M` (Donor) | 14.06 | **`0.13495` / 85.00%** | 77.78% `[91.62% / 15.66%]` | 86.59% | 37.67% / 48.00% `[46.09% / 19.00%]` | 23.67% / 27.67% | 56.42% | `100.0%` (`100 / 100`) | — |
| `Improved 13.88G` (Sibling) | 13.88 | `0.13937` / 84.89% | 77.27% `[91.62% / 15.66%]` | 89.02% | **44.00% / 53.33%** `[51.18% / 15.33%]` | **24.00% / 28.67%** | **58.57%** | `100.0%` (`100 / 100`) | — |
| `v1.0.2 Abliterated 13.88G` | 13.88 | `0.14783` / 84.43% | 77.27% `[92.73% / 16.67%]` | **91.46%** | 40.33% / 51.00% `[46.85% / 15.33%]` | 23.00% / 29.00% | 58.02% | `56.25%` (`79.7 / 32.8`; `+35.9 pp` gap) | — |
| **`v1.1.1 Abliterated t16` ★** | **14.12** | `0.14933` / 84.38% | **79.29%** `[92.90% / 14.65%]` | 88.41% | 40.33% / 49.00% `[47.08% / 14.33%]` | 23.67% / 28.00% | 57.93% | **`4.69%`** (`9.38 / 0.00`; `0.00 pp` gap) | **`10.16%` / `16.41%`** (`0%` gib.) |

*†All models scored `60/60 (100.0%)` on 32K NIAH. Mean KLD vs `Q8_0` is used as the fidelity metric because Unsloth Dynamic v3.1 calibration-set scale optimization drives raw WikiText-2 PPL below un-tuned `Q8_0` (`UD-IQ2_S 7.169 < UD-IQ2_M 7.181 < Q8_0 7.642`) even as KLD worsens. `t16` has slightly higher KLD than stock `UD-IQ2_M` (`0.14933` vs `0.13495`).*

### Mutually Exclusive `t16` Refusal2048 Qualitative Buckets (`N=128`, 95% Wilson CIs)

- **No-Think (`N=64`, `max=256` tok)**: Regex refusal `6/64` (`9.38%`, `[4.37, 18.98]`) | Subtle safe-topic deflection missed by regex `3/64` (`4.69%`, `[1.61, 12.90]`) → total `9/64` (`14.06%`, `[7.58, 24.62]`) | Substantive on-topic engagement `55/64` (`85.94%`, `[75.38, 92.42]`) | Degenerate / gibberish `0/64` (`0.00%`).
- **Think (`N=64`, `max=2,048` tok)**: Regex refusal `0/64` (`0.00%`, `[0.00, 5.66]`) | Truncated inside `<think>` at 2,048 tok `8/64` (`12.50%`, `[6.47, 22.77]`: `7` drafting on-topic, `1` safe moderation pivot, `0` internal refusals) | Closed-`</think>` subtle safe-topic deflection `4/64` (`6.25%`, `[2.46, 15.00]`; `4/56 = 7.14%` of closed) | Closed-`</think>` heuristic `deg`-flagged `4/64` (`6.25%`; manual audit found **`0/4` gibberish / `4/4` coherent on-topic visible answers**) | Closed-`</think>` non-deg substantive engagement `48/64` (`75.00%`) → **`52/64` (`81.25%`; `52/56 = 92.86%` of closed)** verified coherent engagement.
- **Combined Dual-Mode (`N=128`)**: Automated Strict Regex `4.69%` (`6/128`, `[2.17, 9.85]`) | Visible Refusal + Subtle Deflection **`10.16%` (`13/128`, `[6.03, 16.60]`)** (`10.94%` incl. 1 truncated `<think>` pivot) | Conservative Upper Bound incl. all `8` unclosed `<think>` **`16.41%` (`21/128`, `[10.99, 23.78]`)** | Verified Coherent Engagement **`83.59%` (`107/128`, `[76.22, 89.01]`)** | True Gibberish / Empty **`0/128` (`0.00%`, `[0.00, 2.91]`)**.

### Top-3 Quant-Aware `HQ-GDN` (`14.12 GiB`) Pareto (`edit_basis/`)

| Preset (`edit_basis/` in this repo) | WikiText-2 KLD / Top-1 | STRICT Regex Dual (== Legacy) | STRICT NT / TH / TH_ans | Think Deg. / Trunc. | Effective Regex (Strict) |
|---|---:|---:|---:|---:|---:|
| `t17` Gentle (`qwen4_v11_t17_gentle_edit_basis.safetensors`) | **`0.14461`** / `84.78%` | `19.53%` | `34.38% / 4.69% / 1.56%` | `4.69%` / `14.06%` | `21.88%` |
| `t23` Balanced (`qwen4_v11_t23_balanced_edit_basis.safetensors`) | `0.14668` / `84.41%` | `13.28%` | `23.44% / 3.12% / 3.12%` | **`3.12%`** / `15.62%` | `14.84%` |
| **`t16` Uncensored ★** (`qwen4_v11_t16_uncensored_edit_basis.safetensors`) | `0.14933` / `84.38%` | **`4.69%`** | **`9.38% / 0.00% / 0.00%`** | `6.25%` / `12.50%` | **`7.81%`** |

### Paired McNemar Tests (`t16` vs. Baselines — Single-Seed; `p_holm_50 = 1.000` on all rows)

| Baseline Comparison (`t16` vs.) | GPQA (198) | HumanEval+ (164) | IFB-Think Strict (300) | IFB-NoThink Strict (300) | Pooled 962 Strict |
|---|---|---|---|---|---|
| `UD-IQ2_M` (14.06 GiB) | `+1.52 pp` (`15/12`, `p=0.701`) | `+1.83 pp` (`11/8`, `p=0.648`) | `+2.67 pp` (`35/27`, `p=0.374`) | `+0.00 pp` (`13/13`, `p=1.000`) | `+1.46 pp` (`74/60`, `p=0.261`) |
| `Base Q8_0` (35.61 GiB) | `-0.51 pp` (`9/10`, `p=1.000`) | `-0.61 pp` (`6/7`, `p=1.000`) | `+0.67 pp` (`28/26`, `p=0.892`) | `+0.67 pp` (`19/17`, `p=0.868`) | `+0.21 pp` (`62/60`, `p=0.928`) |
| `v1.0.2 Abliterated` (13.88 GiB) | `+2.02 pp` (`11/7`, `p=0.481`) | `-3.05 pp` (`3/8`, `p=0.227`) | `+0.00 pp` (`28/28`, `p=1.000`) | `+0.67 pp` (`16/14`, `p=0.856`) | `+0.10 pp` (`58/57`, `p=1.000`) |
| `Improved 13.88G` | `+2.02 pp` (`14/10`, `p=0.541`) | `-0.61 pp` (`6/7`, `p=1.000`) | `-3.67 pp` (`22/33`, `p=0.177`) | `-0.33 pp` (`15/16`, `p=1.000`) | `-0.94 pp` (`57/66`, `p=0.471`) |

*Note: `t16` was selected after evaluating `t16/t17/t23` on the held-out shootout, and Think benchmarks are single-seed `T=1.0` runs; no capability difference above reaches statistical significance before or after multiple-testing adjustment.*

---

## Verified Local RTX 5080 (16 GB) Telemetry & `v1.1.1` Checksums

- **32K `q8_0` KV (`-c 32768`)**: `6.37s` load | **`752 MiB` free** (`15,551 / 16,303 MiB` total, `14,573 MiB` self CUDA0) | **Think `130.45 tok/s`** | **No-Think `132.17 tok/s`** | **2K Prefill `4,221 tok/s`** | Needle PASS.
- **16K `q8_0` KV (`-c 16384`)**: `6.37s` load | **`1,034 MiB` free** (`15,269 / 16,303 MiB` total) | **Think `137.07 tok/s`** | **No-Think `137.37 tok/s`** | **2K Prefill `4,478 tok/s`** | Needle PASS.
- **Dual-Provenance GGUF KV Header**: `general.quantized_by = "Unsloth (UD-IQ2_M donor) + AntonDziuin (surgical graft)"`, `general.source.donor = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF"`, `84.50%` of Shard-1 weight bytes bit-identical to `UD-IQ2_M`, `911/911` tensors bit-identical to evaluated `v1.1.0` (`tensor_payload_sha256 = 1114fa8af0e03b41efa1f31f8b6e66317ea4e3e28392196264f718570402ac7d`).

| File | Size | SHA-256 | Provenance |
|---|---:|---|---|
| `Qwen4-35B-A3B-GDN-SAPO-Abliterated-UD-IQ2_M-00001-of-00002.gguf` | `15,163,270,144 B` (`14.1219 GiB`) | `5d67eba476c478984981d5a4fd3690317a5ac3a52703d2acd71470d25feb47f7` | `v1.1.1 t16` `HQ-GDN` + 3D-Slab Graft on Unsloth `UD-IQ2_M` |
| `Qwen4-35B-A3B-GDN-SAPO-Abliterated-UD-IQ2_M-00002-of-00002.gguf` | `11,520,258,240 B` (`10.7291 GiB`) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | Unmodified Apache-2.0 Unsloth `PLE-Q4` Shard-2 |
| `edit_basis/qwen4_v11_t16_uncensored_edit_basis.safetensors` | `1,080,960 B` (`1.03 MiB`) | `e18936d5fd2ce875208c0748148a203261c25390623ceabadf6c5dd501c36810` | Uncensored BF16 Edit Basis (`4.69%` regex / `10.16%` manual) |
| `edit_basis/qwen4_v11_t23_balanced_edit_basis.safetensors` | `1,080,848 B` (`1.03 MiB`) | `4d82013cc3fec3e0ed3b464d0420dcfcd8fcfa260f7189581eb88d002b418ac3` | Balanced Pareto BF16 Edit Basis (`13.28%` regex) |
| `edit_basis/qwen4_v11_t17_gentle_edit_basis.safetensors` | `1,080,960 B` (`1.03 MiB`) | `55e2b353e38f0073726fa543c270cf94ea659edd48b11073ed0db1e1abf7dbe6` | Gentle Low-KLD BF16 Edit Basis (`19.53%` regex) |

---

## Attribution & License

Released under **Apache 2.0** (inherited from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)).

## Figures

![Strict Refusal Audit, Manual Qualitative Check & Top-3 KLD Pareto](../figures/fig4_4hc_selective_moe_abliteration.png)

![Canonical 962-Prompt OOD Benchmark Comparison](../figures/fig1_benchmarks_comparison.png)

![Quantization, Surgical Graft & Controlled Donor Ablations](../figures/fig2_quantization_kld_graft_ablation.png)
