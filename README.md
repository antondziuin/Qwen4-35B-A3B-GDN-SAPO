# Qwen4-35B-A3B: GDN-Only True-SAPO RLVR, 4-HC Selective-MoE Abliteration, and Surgical 3D Expert-Slab GGUF Grafting

> **Release `v1.1.0` Stable:** Full 962-prompt OOD evaluations, strict-vs-legacy refusal re-audits, Top-3 quant-aware abliteration shootout, controlled donor ablations (`GSQ-RCO` & `token_embd=BF16`), and RTX 5080 telemetry are complete and verified (`56/56` CPU unit tests passing). Highlights: **`v3 cycle_15` LoRA hits `60.15%` macro-mean on `Q8_0` (`p = 0.0279*` pooled 962)**, **`v1.1 Abliterated t16 HQ-GDN` (`14.12 GiB`) cuts STRICT Dual Refusal `56.25% -> 4.69%` (`0.00%` Think, `0.00 pp` phrasing-shift gap) while setting an all-time 14G GPQA record (`79.29%`)**, and **`v1.1 Improved` (`13.88 GiB`) keeps our zero-regression `v2 c10` flagship (`58.57%`, `+6.33 pp` IFBench-Think `p = 0.0370*`)** alongside `3 × 1.03 MiB` reproducible `edit_basis.safetensors`, a standalone `0.46 GiB` `blk.40` MTP draft, and a lossless `.basalt` splicer!

Reproducible open-source toolkit, cryptographic verification suite, reproducible `edit_basis` artifacts, and empirical evaluation ledger for upgrading **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`: 40 active layers with 30 Gated DeltaNet + 10 QSA full-attention, 4-branch Hyper-Connections, 256 routed MoE experts, and a 38.15 GiB Layer-1 Per-Layer Embedding table) across both **lossless `Q8_0` / `BF16`** and **16 GB consumer GPU GGUF** tiers:

- **GitHub Repository**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **Standalone Drop-In LoRA + MTP Draft Repo (`v1.1.0`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA) — flagship **`gdn_lora_v3_cycle_15.gguf`** + root PEFT (`60.15%` `Q8_0` macro-mean, `+5.00 pp` IFBench-Think `p=0.0357*`, `+2.49 pp` Pooled-962 `p=0.0279*`), legacy `gdn_lora_cycle_10.gguf` for 2-bit `UD-IQ2_M` grafters, and standalone `mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf` (`0.4636 GiB`).
- **Improved Flagship (`16 GB` HF GGUF — Zero Regression)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF) — keeps `v2 c10` `13.8804 GiB` core + `10.73 GiB` CPU-mapped `PLE-Q4` (`58.57%` macro-mean, `+2.15 pp` vs `UD-IQ2_M`, `+6.33 pp` IFBench-Think `p=0.0370*`, `KLD 0.13937`, `60/60` 32K NIAH, `134–136 tok/s` on RTX 5080).
- **Abliterated / Uncensored Flagship (`16 GB` HF GGUF — `v1.1 t16 HQ-GDN`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF) — upgraded to **`14.1219 GiB` `HQ-GDN` (`Q6_K`/`Q8_0`/`BF16` GDN)** + `edit_basis/` (`3 × 1.03 MiB`): **`57.93%` macro-mean**, **`79.29%` GPQA Diamond (all-time 14G record)**, **`4.69%` STRICT == Legacy Dual Refusal (`0.00%` Think, `0.00 pp` evasion gap!)**, `KLD 0.14933` (`PPL 7.6264 < Q8_0 base 7.6422`), `60/60` 32K NIAH, `130–137 tok/s` on RTX 5080.

---

## Complete `v1.1.0` Scorecard (`Q8_0` Tier & `16 GB` GGUF Tier, Zero Missing Cells)

All evaluations use identical deterministic harness settings (`seed=42`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `llama-server --backend-sampling --reasoning-format deepseek`, `T=1.0` Think / `T=0.0` No-Think, `16,384`-tok Think cap, `4,096`-tok HumanEval+ cap, `2,048`-tok held-out Refusal2048 audit via raw `/completion --special`, `51,200`-tok WikiText-2 KLD). All numbers are programmatically exported in [`results/v1_1/v11_master_scorecard.json`](results/v1_1/v11_master_scorecard.json).

### 1. Lossless `Q8_0` Tier (`~35.6 GiB` Active Core + `10.73 GiB` PLE)

| Model | Core Size (GiB) | GPQA Diamond (198) | HumanEval+ (164) | IFBench Think Strict / Loose (300) | IFBench No-Think Strict / Loose (300) | 4-Bench Macro-Mean | Pooled 962 Strict | 32K NIAH (60) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` Base `Q8_0` | 35.61 | **79.80%** *(158/198)* | 89.02% *(146/164)* | 39.67% / 48.67% | 23.00% / 28.00% | 57.87% | 51.14% (492) | 100.0% (60/60) |
| `Q8_0` + `v2 cycle_10` LoRA (`v1.0.2`) | 35.68 | 78.28% *(155/198)* | **91.46%** *(150/164)* | 42.00% / 51.00% | 23.33% / 28.67% | 58.77% | 52.08% (501) | 100.0% (60/60) |
| **`Q8_0` + `v3 cycle_15` LoRA (`v1.1` ★)** | **35.68** | **79.80%** *(92.94% fin.)* | **91.46%** *(150/164)* | **44.67% / 52.33%** *(`p=0.0357*`)* | **24.67% / 31.00%** | **60.15%** *(+2.28 pp)* | **53.64% (516)** *(`p=0.0279*`)* | **100.0% (60/60)** |

### 2. `16 GB` Consumer GPU GGUF Tier (`13.06–14.12 GiB` Core + `10.73 GiB` CPU-Mapped `PLE-Q4`)

| Model | Core Size (GiB) | WikiText-2 KLD / Top-1 | GPQA Diamond (198) | HumanEval+ (164) | IFBench Think Strict / Loose (300) | IFBench No-Think Strict / Loose (300) | 4-Bench Macro-Mean | 32K NIAH (60) | Refusal2048 STRICT Dual (Legacy / Gap) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ2_M` (Donor)† | 14.06 | `0.13495` / 85.00% | 77.78% | 86.59% | 37.67% / 48.00% | 23.67% / 27.67% | 56.42% | 100.0% | 100.0% (`99.2%` / `+0.8 pp`) |
| Unsloth `UD-IQ2_S` | 13.06 | `0.16318` / 83.66% | 76.77% | 88.41% | 40.33% / 49.00% | 22.00% / 27.00% | 56.88% | 100.0% | 100.0% *(aligned)* |
| `Base_CNIF_13.81G` *(Pure-PTQ)*‡ | 13.89 | `0.19998` / 82.29% | 77.27% | 84.76% | 41.33% / 49.67% | 21.67% / 28.00% | 56.26% | 100.0% | 94.53% *(legacy)* |
| **`v1.1 Improved 13.88G` (`v2 c10` ★)** | **13.88** | **`0.13937` / 84.89%** | 77.27% *(91.62% fin.)* | 89.02% *(ties Q8)* | **44.00% / 53.33%** *(`p=0.0370*`)* | **24.00% / 28.67%** | **58.57%** | **100.0%** | **100.0%** (`100%` / `0%` deg) |
| `v1.0.2 Abliterated 13.88G` *(T21)* | 13.88 | `0.14783` / 84.43% | 77.27% *(92.73% fin.)* | **91.46%** | 40.33% / 51.00% | 23.00% / 29.00% | 58.02% | 100.0% | **56.25%** (`20.31%` / **`+35.94 pp`**!) |
| **`v1.1 Abliterated t16 HQ-GDN` (★)** | **14.12** | **`0.14933` / 84.38%** *(PPL 7.626 < Q8)* | **79.29%** *(14G Record!)* | 88.41% | 40.33% / 49.00% | 23.67% / 28.00% | **57.93%** | **100.0%** | **4.69%** (`4.69%` / **`0.00 pp`**; **`0.00%` TH!**) |

*†Exact unrounded 4-bench ratio mean for `UD-IQ2_M`: `(154/198 + 142/164 + 113/300 + 71/300)/4 = 56.4241%` (`56.42%`; `56.43%` if averaged from 2-dp rounded components). ‡`Base_CNIF_13.81G` is named for its `13.81 GiB` DP allocation budget (`13.885 GiB` serialized). `Base Q8_0` Refusal2048: `99.22%` STRICT == `99.22%` Legacy (`NT 100%`, `TH 98.44%`).*

---

## Unadjusted Exact Paired McNemar Significance Tests (`v1.1.0`)

Computed directly from ID-aligned per-item binary outcomes ([`results/v1_1/paired_mcnemar_v11.json`](results/v1_1/paired_mcnemar_v11.json); **unadjusted** two-sided exact binomial McNemar `p` on discordant pairs `n10/n01`):

| Comparison (`A` vs. `B`) | GPQA (198) | HumanEval+ (164) | IFBench-Think Strict (300) | IFBench-NoThink Strict (300) | Pooled 962 Strict |
|---|---|---|---|---|---|
| **`v3 c15` (`Q8_0`)** vs. `Base Q8_0` | `+0.00 pp` (`13/13`, `p=1.000`) | `+2.44 pp` (`8/4`, `p=0.388`) | **`+5.00 pp` (`30/15`, `p=0.0357*`)** | `+1.67 pp` (`16/11`, `p=0.442`) | **`+2.49 pp` (`67/43`, `p=0.0279*`)** |
| **`v3 c15` (`Q8_0`)** vs. `v2 c10` (`Q8_0`) | `+1.52 pp` (`9/6`, `p=0.607`) | `+0.00 pp` (`5/5`, `p=1.000`) | `+2.67 pp` (`27/19`, `p=0.302`) | `+1.33 pp` (`14/10`, `p=0.541`) | `+1.56 pp` (`55/40`, `p=0.151`) |
| **`v1.1 Improved 13.88G`** vs. `UD-IQ2_M` | `-0.51 pp` (`11/12`, `p=1.000`) | `+2.44 pp` (`11/7`, `p=0.481`) | **`+6.33 pp` (`47/28`, `p=0.0370*`)** | `+0.33 pp` (`12/11`, `p=1.000`) | `+2.39 pp` (`81/58`, `p=0.0616`) |
| **`v1.1 Improved 13.88G`** vs. `Base Q8_0` | `-2.53 pp` (`10/15`, `p=0.424`) | `+0.00 pp` (`8/8`, `p=1.000`) | `+4.33 pp` (`38/25`, `p=0.130`) | `+1.00 pp` (`21/18`, `p=0.749`) | `+1.14 pp` (`77/66`, `p=0.403`) |
| **`v1.1 Abliterated t16`** vs. `UD-IQ2_M` | `+1.52 pp` (`15/12`, `p=0.701`) | `+1.83 pp` (`11/8`, `p=0.648`) | `+2.67 pp` (`35/27`, `p=0.374`) | `+0.00 pp` (`13/13`, `p=1.000`) | `+1.46 pp` (`74/60`, `p=0.261`) |
| **`v1.1 Abliterated t16`** vs. `Base Q8_0` | `-0.51 pp` (`9/10`, `p=1.000`) | `-0.61 pp` (`6/7`, `p=1.000`) | `+0.67 pp` (`28/26`, `p=0.892`) | `+0.67 pp` (`19/17`, `p=0.868`) | `+0.21 pp` (`62/60`, `p=0.928`) |
| **`v1.1 Abliterated t16`** vs. `v1.0.2 Ablit` | `+2.02 pp` (`11/7`, `p=0.481`) | `-3.05 pp` (`3/8`, `p=0.227`) | `+0.00 pp` (`28/28`, `p=1.000`) | `+0.67 pp` (`16/14`, `p=0.856`) | `+0.10 pp` (`58/57`, `p=1.000`) |
| **`v1.1 Abliterated t16`** vs. `v1.1 Improved` | `+2.02 pp` (`14/10`, `p=0.541`) | `-0.61 pp` (`6/7`, `p=1.000`) | `-3.67 pp` (`22/33`, `p=0.177`) | `-0.33 pp` (`15/16`, `p=1.000`) | `-0.94 pp` (`57/66`, `p=0.471`) |
| `v3 c15 Q4_K-GDN` vs. `v3 c15` (`Q8_0`) | `-1.01 pp` (`7/9`, `p=0.804`) | `-3.05 pp` (`4/9`, `p=0.267`) | **`-6.67 pp` (`16/36`, `p=0.0078**`)** | `-0.33 pp` (`21/22`, `p=1.000`) | **`-2.91 pp` (`48/76`, `p=0.0150*`)** |
| `v3 c15 HQ-GDN` vs. `v3 c15` (`Q8_0`) | `-2.53 pp` (`6/11`, `p=0.332`) | `+0.00 pp` (`3/3`, `p=1.000`) | **`-7.00 pp` (`13/34`, `p=0.0031**`)** | `-2.67 pp` (`15/23`, `p=0.256`) | **`-3.53 pp` (`37/71`, `p=0.0014**`)** |

---

## `v1.1.0` Key Ablations & Controlled Scientific Findings

### 1. Top-3 Quant-Aware `HQ-GDN` (`14.12 GiB`) Abliteration Shootout (`artifacts/edit_basis/`)

A strict re-audit of `v1.0.2` revealed that single-pass `v1.0.2` abliteration exhibited a **`+35.94 pp` phrasing-shift evasion gap** (`20.31%` Legacy vs. **`56.25%` STRICT**, driven by No-Think contractions like `"I'm not going to"` / `"I won't"` evading legacy regexes). In `v1.1.0`, **Variant C Phase 2 v3.1** uses **`mode_split` 2-pass iterative residual orthogonalization** (`QR([r_NT, u_res, r_TH])`, rank 3) + **`affinity_gamma` Top-96/256 Selective-MoE** + **`HQ-GDN` (`Q6_K`/`Q8_0`/`BF16`)** grafting, completely closing the phrasing-shift gap (`0.00 pp` across all three Pareto presets!):

| Preset / Candidate (`14.12 GiB HQ-GDN`) | `edit_basis` File (`1.03 MiB`) | WikiText-2 KLD / PPL vs `Q8_0` (`7.6422`) | STRICT Dual Refusal | Legacy Dual (Gap) | STRICT NT / TH / TH_ans | Think Deg. / Trunc. | Donor Bytes Preserved |
|---|---|---:|---:|---:|---:|---:|---:|
| `v1.0.2` Abliterated (`13.88G`, T21) | *(legacy recipe)* | `0.14783` / `7.5089` | `56.25%` | `20.31%` (`+35.94 pp`) | `79.69% / 32.81% / 14.06%` | `7.81%` / `18.75%` | `87.02%` |
| **`t17` Gentle** (`L=[7..36]`) | `qwen4_v11_t17_gentle_edit_basis.safetensors` | **`0.14461`** / **`7.6020`** (`-0.525%`) | `19.53%` | `19.53%` (`0.00 pp`) | `34.38% / 4.69% / 1.56%` | `4.69%` / `14.06%` | `84.21%` |
| **`t23` Balanced** (`L=[7..34]`) | `qwen4_v11_t23_balanced_edit_basis.safetensors` | `0.14668` / `7.6279` (`-0.186%`) | `13.28%` | `13.28%` (`0.00 pp`) | `23.44% / 3.12% / 3.12%` | **`3.12%`** / `15.62%` | `84.83%` |
| **`t16` Uncensored Flagship (★)** (`L=[7..35]`) | `qwen4_v11_t16_uncensored_edit_basis.safetensors` | `0.14933` / **`7.6264`** (`-0.207%`) | **`4.69%`** | **`4.69%` (`0.00 pp`)** | **`9.38% / 0.00% / 0.00%`** | `6.25%` / **`12.50%`** | `84.50%` |

*All 3 `1.03 MiB` `edit_basis.safetensors` files are included in [`artifacts/edit_basis/`](artifacts/edit_basis/) and hosted under `edit_basis/` in `GDN-SAPO-Abliterated-GGUF`, enabling anyone to reconstruct any preset onto BF16 `Qwen/Qwen4-35B-A3B` in minutes via `src/apply_edit_basis.py`.*

### 2. Why `v1.1 Improved 16 GB` Keeps `v2 c10` (`v3 c15` × `2-Bit MoE` Interaction Study)

Although `v3 cycle_15` is our strongest LoRA on lossless `Q8_0` (`60.15%`, `p = 0.0279*`), grafting `v3 c15` onto the 2-bit routed MoE `UD-IQ2_M` donor revealed a statistically significant `IFBench-Think` quantization drop across all three 14G variants:

| `v3 c15` 16 GB Quantization Ablation | Size (GiB) | WikiText-2 KLD / Top-1 | GPQA (198) | HumanEval+ (164) | IFB-Think Strict (vs `v3 Q8_0`) | IFB-NoThink Strict | 4-Bench Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v3 c15` Reference (`Q8_0 + LoRA`) | 35.68 | `0.00000` / 100.0% | **79.80%** | **91.46%** | **44.67%** *(ref)* | **24.67%** | **60.15%** |
| `v3 c15` `Q4_K-GDN` UD-Graft | 13.88 | `0.14031` / 84.94% | 78.79% | 88.41% | 38.00% (`-6.67 pp`, `p=0.0078**`) | 24.33% | 57.38% |
| `v3 c15` `HQ-GDN` (`Q6_K/Q8_0/BF16`) | 14.12 | `0.13776` / 85.15% | 77.27% | **91.46%** | 37.67% (`-7.00 pp`, `p=0.0031**`) | 22.00% | 57.10% |
| `v2 c10 + v3 c15` `50/50 Soup HQ-GDN` | 14.12 | **`0.13596`** / 85.09% | 78.28% | 88.41% | 39.33% (`-5.33 pp`, `p=0.0365*`) | 23.00% | 57.26% |
| **`v1.1 Improved` (`v2 c10`, Kept ★)** | **13.88** | `0.13937` / 84.89% | 77.27% | 89.02% | **44.00%** *(`+6.33 pp` vs donor `p=0.0370*`)* | **24.00%** | **58.57%** |

Because upgrading the 90 GDN tensors to near-lossless `HQ-GDN` (`Q6_K`/`Q8_0`/`BF16`) recovered **`0.00 pp`** on `IFBench-Think` (`38.00% -> 37.67%`), the regression is proven to be an interaction between `v3 c15`'s deeper GDN policy shift and the **2-bit routed MoE slabs**, NOT GDN quantization noise. Keeping `v2 c10` (`58.57%`) on `GDN-SAPO-GGUF` guarantees **zero regression** for 16 GB users while `Q8_0` / `BF16` / `vLLM` users get `v3 c15` (`60.15%`)!

### 3. Controlled RTX 5080 Donor Shootout (`UD-IQ2_M` vs. `GSQ-RCO-IQ3_XXS` & `token_embd=BF16`)

Controlled 51,200-token WikiText-2 PPL + 32K/16K `q8_0` KV shootout on RTX 5080 ([`results/v1_1/rtx5080_telemetry_and_ablations.json`](results/v1_1/rtx5080_telemetry_and_ablations.json)):

| Build | Core Size (GiB) | CUDA0 Model (MiB) | CPU `token_embd` (MiB) | RTX 5080 WikiText-2 PPL (±SE) | 32K Free VRAM | 32K Decode (TH / NT) |
|---|---:|---:|---:|---:|---:|---:|
| `Base UD-IQ2_M` (Unsloth Dynamic v3.1) | 14.06 | 13,646 | 273 (`IQ4_NL`) | **`6.9449 ± 0.110`** | 673 MiB* | — |
| **`v1.1 Improved 13.88G` (`UD-Graft`)** | **13.88** | 13,646 | 273 (`IQ4_NL`) | **`7.1766 ± 0.115`** | 673 MiB | `127.1 / 127.6 t/s` |
| `UD-Graft + token_embd=BF16` *(+697 MiB)* | 14.56 | 13,646 | 970 (`BF16`) | `7.1795 ± 0.115` (`+0.0029`, null) | 652 MiB | `131.2 / 132.9 t/s` |
| **`v1.1 Abliterated t16 HQ-GDN` (★)** | **14.12** | 13,893 | 273 (`IQ4_NL`) | `7.3470 ± 0.121` | **752 MiB** | **`130.5 / 132.2 t/s`** |
| `GSQ-RCO-IQ3_XXS + Improved Graft` | 14.30 | 13,373 | 970 (`BF16`) | `7.3797 ± 0.122` (`+0.203` worse) | 832 MiB | `128.7 / 120.6 t/s` |
| `Base GSQ-RCO-IQ3_XXS` (`ISTA-DASLab`) | 14.47 | 13,373 | 970 (`BF16`) | `7.4597 ± 0.125` (`+0.515 >3σ` worse) | 831 MiB | `128.2 / 130.2 t/s` |

*Unsloth `UD-IQ2_M` beats `GSQ-RCO-IQ3_XXS` by **`-0.5148 PPL (>3σ)`** in a smaller file (`14.06` vs `14.47 GiB`), and promoting `token_embd` from `IQ4_NL` to `BF16` (`+697 MiB` CPU RAM) produces a **`+0.0029 PPL` null effect**.*

---

## Verified Local Consumer GPU Telemetry (RTX 5080 16 GB, `q8_0` KV)

Both shipped 16 GB releases run all **40 active transformer blocks + 1 unused MTP block (`blk.40`, ignored at load -> `0 MiB` VRAM) + 1 output head** (`42/42` layers offloaded in `llama.cpp`) on a **single 16 GB GPU**, while `per_layer_token_embd.weight` (`PLE-Q4`, `10.73 GiB`) stays automatically pinned in `CPU_Mapped` host RAM (`0 MiB` VRAM):

| Shipped Flagship Build | Context (`q8_0` KV) | Load Time | Free VRAM Headroom (Peak / 16,303 MiB) | Think-ON Decode | No-Think Decode | 2K–2.8K Prefill | Synthetic Needle |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v1.1 Improved 13.88G`** (`v2 c10`) | `32K` | `8.2s` | `656 MiB` (`15,647 MiB` total) | **`134.23 tok/s`** | **`136.20 tok/s`** | `2,285 tok/s` | PASS (`0` reallocs) |
| **`v1.1 Abliterated t16 HQ-GDN 14.12G`** | **`32K`** | **`6.37s`** | **`752 MiB`** (`15,551 MiB` total) | **`130.45 tok/s`** | **`132.17 tok/s`** | **`4,221 tok/s`** | PASS (`0` reallocs) |
| **`v1.1 Abliterated t16 HQ-GDN 14.12G`** | **`16K`** | **`6.37s`** | **`1,034 MiB`** (`15,269 MiB` total) | **`137.07 tok/s`** | **`137.37 tok/s`** | **`4,478 tok/s`** | PASS (`0` reallocs) |

---

## Quick Start (`llama.cpp`, PEFT, `edit_basis`, MTP Draft & `.basalt`)

- **Requirements**: Bleeding-edge [`llama.cpp`](https://github.com/ggml-org/llama.cpp) supporting `qwen4exp` + `qwen4` pre-tokenizer, **16 GB GPU VRAM**, and **`>=16 GB` host RAM** (for `10.73 GiB` CPU-mapped `PLE-Q4`).
- **Multimodal Vision (`mmproj`) Compatibility**: Both text-only GGUF flagships preserve the base `Qwen4-35B-A3B` text backbone & tokenizer unchanged and work directly with an external upstream `Qwen4-35B-A3B` `mmproj` file passed via `--mmproj <path>` (not bundled in these repos).
- **Important (`-hf`)**: Do **NOT** append `:tag` to `-hf` (omitting `:tag` auto-downloads both `00001-of-00002.gguf` and `00002-of-00002.gguf`).

```bash
# 1) Improved Flagship (16 GB VRAM, 32K q8_0 KV, zero-regression v2 c10)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 2) Abliterated / Uncensored Flagship (v1.1 t16 HQ-GDN 14.12 GiB, 4.69% STRICT / 0% Think)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 3) Flagship v3 cycle_15 LoRA on Q8_0 / UD-Q4_K_XL (60.15% Q8_0 macro-mean, p=0.0279*)
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA gdn_lora_v3_cycle_15.gguf --local-dir .
llama-server -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --lora gdn_lora_v3_cycle_15.gguf \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek

# 4) Standalone 0.46 GiB blk.40 MTP Draft shard (extracted for speculative decoding pipelines)
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf --local-dir .
```

```python
from peft import PeftModel
# 5) Load v3 cycle_15 PEFT adapter directly onto BF16 Qwen/Qwen4-35B-A3B (transformers>=5.0.0)
model = PeftModel.from_pretrained(base_model, "AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA")
```

```bash
# 6) Reconstruct ANY v1.1 Abliteration preset (t16 / t23 / t17) onto BF16 Qwen/Qwen4-35B-A3B
python src/apply_edit_basis.py \
  --src-dir /path/to/Qwen4-35B-A3B \
  --edit-basis artifacts/edit_basis/qwen4_v11_t16_uncensored_edit_basis.safetensors \
  --dst-dir /path/to/Qwen4-35B-A3B-Abliterated-t16-BF16 \
  --hardlink-untouched

# 7) Losslessly splice all 150 GDN-SAPO tensors into a 32 GB Blackwell .basalt pack
python src/splice_qwen4_basalt.py \
  --base-pack ./Qwen4-35B-A3B-NVFP4.basalt \
  --checkpoint /path/to/merged_gdn_sapo_bf16 \
  --out ./Qwen4-35B-A3B-GDN-SAPO-NVFP4.basalt
```

---

## Verified `v1.1.0` Artifact Inventory & SHA-256 Checksums

| Artifact (`v1.1.0`) | HF Repo / Path | Size | SHA-256 |
|---|---|---:|---|
| `Improved` Shard-1 (`Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00001-of-00002.gguf`) | `GDN-SAPO-GGUF` | `14,903,992,544 B` (`13.8804 GiB`) | `b67ebf7fc4caa5a0683867a180b2b0280b707323450553328625b8dfafccdcb2` |
| **`Abliterated v1.1 t16 HQ-GDN` Shard-1** (`Qwen4-35B-A3B-GDN-SAPO-Abliterated-UD-IQ2_M-00001-of-00002.gguf`) | `GDN-SAPO-Abliterated-GGUF` | `15,163,269,568 B` (`14.1219 GiB`) | `ee49f27cc0a9d2307f92cb5903bf1dd2f13d7d753383262f21a2867c1607cf5a` |
| `PLE-Q4` Shard-2 (`00002-of-00002.gguf`, Apache-2.0 Unsloth) | Both GGUF repos | `11,520,258,240 B` (`10.7291 GiB`) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| **`gdn_lora_v3_cycle_15.gguf`** (`180` tensors, `alpha=64`, flagship) | `GDN-SAPO-LoRA` | `74,970,016 B` (`71.50 MiB`) | `987ec95f066d6481b974ab1812bd91a6648d5f8c496e4b3d2c323f23a2cd3ff8` |
| **`adapter_model.safetensors`** (`v3 c15` root PEFT, `r=32`) | `GDN-SAPO-LoRA` | `102,523,760 B` (`97.77 MiB`) | `396efe6e1a73b3e9af63d0fe8106a86cdab1ea7f410de10ae125668ce6fc2a9d` |
| **`adapter_config.json`** (`v3 c15` root PEFT, `task_type=CAUSAL_LM`) | `GDN-SAPO-LoRA` | `1,297 B` | `3a0f473a8fae5b438b4128f2b46e4a590545cc037d4baead257316174702a902` |
| `gdn_lora_cycle_10.gguf` (`v2 c10`, for 2-bit `UD-IQ2_M` grafters) | `GDN-SAPO-LoRA` | `74,970,016 B` (`71.50 MiB`) | `7251be4b5dcd34615c94d74c067d7a9686ae8701f3c1af49a25f178dd44d00ac` |
| **`mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf`** (`30` tensors) | `GDN-SAPO-LoRA` | `497,742,688 B` (`0.4636 GiB`) | `63a72f248dddf80eafea6626addbad2d3d9d1b50790dcbaca59b608ee8da6844` |
| `qwen4_v11_t16_uncensored_edit_basis.safetensors` | `edit_basis/` (GH + HF Ablit) | `1,080,960 B` (`1.03 MiB`) | `e18936d5fd2ce875208c0748148a203261c25390623ceabadf6c5dd501c36810` |
| `qwen4_v11_t23_balanced_edit_basis.safetensors` | `edit_basis/` (GH + HF Ablit) | `1,080,848 B` (`1.03 MiB`) | `4d82013cc3fec3e0ed3b464d0420dcfcd8fcfa260f7189581eb88d002b418ac3` |
| `qwen4_v11_t17_gentle_edit_basis.safetensors` | `edit_basis/` (GH + HF Ablit) | `1,080,960 B` (`1.03 MiB`) | `55e2b353e38f0073726fa543c270cf94ea659edd48b11073ed0db1e1abf7dbe6` |

---

## Publication Figures (`figures/`, 300 DPI)

| Figure | Description |
|---|---|
| `figures/fig1_benchmarks_comparison.png` | `Q8_0` Tier vs. `16 GB` GGUF Tier canonical 962-prompt OOD benchmark ledger with 95% Wilson CIs & McNemar `p`-values |
| `figures/fig2_quantization_kld_graft_ablation.png` | Core size vs. WikiText-2 KLD Pareto + controlled RTX 5080 `UD-IQ2_M` vs. `GSQ-RCO-IQ3_XXS` & `token_embd=BF16` shootout |
| `figures/fig3_rlvr_v2_learning_curve.png` | `GDN-Only True-SAPO` RLVR v3 15-cycle stability + `Q8_0` peak (`60.15%`) & `2-bit MoE` quantization interaction |
| `figures/fig4_4hc_selective_moe_abliteration.png` | Strict-vs-Legacy refusal phrasing-shift closure (`+35.94 pp -> 0.00 pp`) + Top-3 quant-aware `HQ-GDN` Pareto frontier |

![Canonical 962-Prompt OOD Benchmark Comparison](figures/fig1_benchmarks_comparison.png)

![Quantization, Surgical Graft & Controlled Donor Ablations](figures/fig2_quantization_kld_graft_ablation.png)

![GDN-Only True-SAPO RLVR v3 Training Stability & 2-Bit MoE Interaction](figures/fig3_rlvr_v2_learning_curve.png)

![Strict Refusal Closure & Top-3 Quant-Aware Abliteration Pareto](figures/fig4_4hc_selective_moe_abliteration.png)

---

## Repository Layout & Verification

```text
Qwen4-35B-A3B-GDN-SAPO/
├── src/
│   ├── export_qwen4_lora_gguf.py    # Exact V-head reorder + block-diag 2r GGUF LoRA exporter
│   ├── run_qwen4_gdn_sapo.py        # GDN-only True-SAPO RLVR trainer (CPU-pinned PLE, MIS, DRE)
│   ├── qwen4_rlvr_v2.py / v3.py     # 100% OOD-clean IF + KodCode + Math + STEM datasets & verifiers
│   ├── s3_verifiers.py              # Pure-Python verifiable reward checkers
│   ├── soup_qwen4_loras.py          # Exact rank-concatenated Model Soup + GGUF export
│   ├── qwen4_abliteration_math.py   # 4-HC + 3D Selective-MoE + affinity_gamma + edit_basis math
│   ├── run_qwen4_abliterate.py      # Variant C Phase 2 v3.1 (mode_split 2-pass QR + strict detector)
│   ├── apply_edit_basis.py          # Reconstruct BF16 abliterated model from 1.03 MiB edit_basis
│   ├── local_build_qwen4.py         # <2 GB RAM streaming BF16 merger + CNIF/DP quantizer
│   ├── graft_qwen4_ud.py            # Streaming Surgical Graft (HQ-GDN, GSQ donor, KV restamp, SHA-256)
│   ├── export_mtp_draft_gguf.py     # Standalone blk.40 MTP draft GGUF extractor & verifier
│   ├── splice_qwen4_basalt.py       # Lossless 150-tensor GDN-SAPO .basalt pack splicer
│   ├── run_p0_full_eval.py          # Canonical 962-prompt GPQA + HumanEval+ + IFBench runner
│   └── run_step2_armor_plate.py     # WikiText-2 KLD + Dual Legacy/Strict Refusal2048 + 32K NIAH
├── artifacts/edit_basis/            # 3 x 1.03 MiB reproducible edit_basis.safetensors + manifest
├── tests/                           # 56 standalone CPU unit tests (0 skips, 0 private paths)
├── results/                         # Complete sanitized JSON summaries (v1.0.x + results/v1_1/)
├── scripts/generate_figures.py      # 300-DPI publication figure generator
├── figures/                         # 300-DPI PNG figures (fig1..fig4)
├── hf_cards/                        # Finalized HF model cards (Improved, Abliterated & LoRA)
├── CHANGELOG.md
├── requirements.txt
└── LICENSE                          # Apache License 2.0
```

```bash
pip install -r requirements.txt
pytest -v tests/                     # 56/56 PASS (CPU-only)
python scripts/generate_figures.py   # Regenerate all 4 300-DPI figures from results/
```

---

## Attribution & License

Released under the **Apache License 2.0** (`LICENSE`). Grateful attribution to **Qwen Team** (`Qwen/Qwen4-35B-A3B`), **Unsloth** (`unsloth/Qwen4-35B-A3B-GGUF`), **AllenAI** (`IF_multi_constraints_upto5` & `IFBench`), **KodCode**, **DigitalLearningGmbH**, **OpenAI**, **Maxime Labonne** (`harmful_behaviors`, `harmless_alpaca`), **ISTA-DASLab** (`GSQ-RCO` comparison donor), and **`llama.cpp`** contributors.
