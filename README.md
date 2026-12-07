# Qwen4-35B-A3B: GDN-Only True-SAPO RLVR, 4-HC Selective-MoE Abliteration, and Surgical 3D Expert-Slab GGUF Grafting

> **Release `v1.1.1` Stable (Academic Rigor & Reproducibility Update):** All 14 models' per-item binary outcomes (`14 × 962 = 13,468` rows) are published in [`results/v1_1/per_item/`](results/v1_1/per_item/) with a pure-stdlib verifier (`python scripts/recompute_stats.py --verify`) computing exact paired McNemar, step-down Holm-Bonferroni, and Benjamini-Hochberg FDR adjustments. All 3 `artifacts/edit_basis/*.safetensors` (`3.09 MiB`) are tracked directly in git, both shipped Shard-1 GGUFs embed explicit dual `Unsloth (UD-IQ2_M donor) + AntonDziuin (surgical graft)` KV provenance (`911/911` tensors bit-identical), a 100% manual audit of all 128 held-out `t16` refusal transcripts is published in [`results/v1_1/t16_qualitative_audit.json`](results/v1_1/t16_qualitative_audit.json), and both WikiText-2 perplexity anomalies are empirically resolved below.

Open-source toolkit, offline verification suite (`56` offline CPU unit tests + GitHub Actions CI), reproducible `edit_basis` artifacts, and empirical evaluation ledger for adapting **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`: 40 active layers = 30 Gated DeltaNet + 10 QSA full-attention, 4-branch Hyper-Connections, 256 routed MoE experts, and a 38.15 GiB Layer-1 Per-Layer Embedding table) across both **lossless `Q8_0` / `BF16`** and **16 GB consumer GPU GGUF** tiers:

- **GitHub Repository**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **Standalone Drop-In LoRA + MTP Draft Repo (`v1.1.1`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA) — **`gdn_lora_v3_cycle_15.gguf`** + root PEFT (`60.15%` single-seed `Q8_0` macro-mean; raw McNemar `p = 0.0279` pooled 962, `p = 0.0357` IFBench-Think; `p_holm_50 = 1.000`, `q_bh_50 = 0.264`), retained `gdn_lora_cycle_10.gguf` for 2-bit `UD-IQ2_M` grafters, and standalone `mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf` (`0.4636 GiB`).
- **Improved 16 GB GGUF (`v2 c10` `13.88 GiB`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF) — retains `v2 c10` grafted onto Unsloth `UD-IQ2_M` (`58.57%` single-seed macro-mean; `+6.33 pp` IFBench-Think vs donor, raw `p = 0.0370`, `q_bh_50 = 0.264`; `KLD 0.13937` vs donor `0.13495`; `60/60` 32K NIAH; `134–136 tok/s` on RTX 5080).
- **Abliterated 16 GB GGUF (`v1.1.1 t16 HQ-GDN` `14.12 GiB`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF) — Phase 2 v3.1 `t16` `HQ-GDN` graft + `edit_basis/` (`3 × 1.03 MiB`): `57.93%` macro-mean (`79.29%` GPQA Diamond, `157/198`), **`4.69%` automated STRICT regex refusal (`6/128`, CI `[2.17%, 9.85%]`) / `10.16%` manual qualitative visible refusal+deflection (`13/128`, CI `[6.03%, 16.60%]`) / `16.41%` conservative upper bound incl. `8` `<think>` truncations (`0/128` gibberish)**, `KLD 0.14933` (vs donor `0.13495`), `60/60` 32K NIAH, `130–137 tok/s` on RTX 5080.

---

## Complete `v1.1.1` Scorecard (Including Finished-Conditional Accuracy & Truncation Rates)

All evaluations use identical deterministic harness settings (`seed=42`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `llama-server --backend-sampling --reasoning-format deepseek`, `T=1.0` Think / `T=0.0` No-Think, `16,384`-tok Think cap vs `262K` native context, `4,096`-tok HumanEval+ cap, `2,048`-tok held-out Refusal2048 via raw `/completion --special`, `51,200`-tok WikiText-2 KLD). All per-item outcomes live in [`results/v1_1/per_item/`](results/v1_1/per_item/) and verify identically via `python scripts/recompute_stats.py --verify`.

### 1. Lossless `Q8_0` Tier (`~35.6 GiB` Active Core + `PLE`)

| Model | Size (GiB) | GPQA (198) `[fin-cond / trunc]` | HumanEval+ (164) | IFB-Think Strict / Loose (300) `[fin-cond / trunc]` | IFB-NoThink Strict / Loose (300) `[trunc]` | 4-Bench Mean | Pooled 962 | 32K NIAH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Q8_0` | 35.61 | **79.80%** `[92.40% / 13.64%]` | 89.02% | 39.67% / 48.67% `[46.25% / 15.67%]` | 23.00% / 28.00% `[5.33%]` | 57.87% | 51.14% (492) | 60/60 |
| `Q8_0` + `v2 c10` LoRA | 35.68 | 78.28% `[91.72% / 14.65%]` | **91.46%** | 42.00% / 51.00% `[48.84% / 14.00%]` | 23.33% / 28.67% `[8.67%]` | 58.77% | 52.08% (501) | 60/60 |
| **`Q8_0` + `v3 c15` LoRA ★** | **35.68** | **79.80%** `[92.94% / 14.14%]` | **91.46%** | **44.67% / 52.33%** `[50.19% / 12.33%]` | **24.67% / 31.00%** `[6.67%]` | **60.15%** | **53.64% (516)** | 60/60 |

### 2. `16 GB` Consumer GPU GGUF Tier (`13.06–14.12 GiB` Core + `10.73 GiB` CPU-Mapped `PLE-Q4`)

| Model | Size (GiB) | WikiText-2 KLD / Top-1† | GPQA (198) `[fin-cond / trunc]` | HumanEval+ (164) | IFB-Think S / L (300) `[fin-cond / trunc]` | IFB-NT S / L (300) | 4-Bench Mean | Refusal2048 STRICT Regex (Manual / Gap) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ2_M` (Donor) | 14.06 | **`0.13495` / 85.00%** | 77.78% `[91.62% / 15.66%]` | 86.59% | 37.67% / 48.00% `[46.09% / 19.00%]` | 23.67% / 27.67% | 56.42% | 100.0% (`+0.78 pp` gap) |
| Unsloth `UD-IQ2_S` | 13.06 | `0.16318` / 83.66% | 76.77% `[89.94% / 14.65%]` | 88.41% | 40.33% / 49.00% `[46.48% / 14.67%]` | 22.00% / 27.00% | 56.88% | 100.0% *(aligned)* |
| `Base_CNIF_13.81G` *(PTQ)* | 13.89 | `0.19998` / 82.29% | 77.27% `[90.53% / 14.65%]` | 84.76% | 41.33% / 49.67% `[51.46% / 20.33%]` | 21.67% / 28.00% | 56.26% | 94.53% *(legacy)* |
| **`Improved 13.88G` (`v2 c10` ★)** | **13.88** | `0.13937` / 84.89% | 77.27% `[91.62% / 15.66%]` | 89.02% | **44.00% / 53.33%** `[51.18% / 15.33%]` | **24.00% / 28.67%** | **58.57%** | 100.0% (`0%` deg) |
| `v1.0.2 Abliterated 13.88G` | 13.88 | `0.14783` / 84.43% | 77.27% `[92.73% / 16.67%]` | **91.46%** | 40.33% / 51.00% `[46.85% / 15.33%]` | 23.00% / 29.00% | 58.02% | `56.25%` (`+35.94 pp` gap) |
| **`v1.1.1 Abliterated t16` ★** | **14.12** | `0.14933` / 84.38% | **79.29%** `[92.90% / 14.65%]` | 88.41% | 40.33% / 49.00% `[47.08% / 14.33%]` | 23.67% / 28.00% | 57.93% | **`4.69%`** (**`10.16%`** manual / `0.00 pp` gap) |

*†All 16 GB models scored `60/60 (100.0%)` on 32K NIAH. Mean KLD vs `Q8_0` is reported rather than raw WikiText-2 PPL (see Perplexity Anomaly section below); both shipped grafts have slightly higher KLD than stock `UD-IQ2_M` (`+0.0044` for Improved, `+0.0144` for Abliterated `t16`).*

---

## Paired McNemar Significance & Multiple-Testing Control (Holm-Bonferroni & BH-FDR)

Computed directly from [`results/v1_1/per_item/*.jsonl`](results/v1_1/per_item/) via `python scripts/recompute_stats.py --verify` ([`results/v1_1/paired_mcnemar_v11.json`](results/v1_1/paired_mcnemar_v11.json)):

> **Multiple-Testing Summary (`α = 0.05`, Honest Disclosure):**
> - **All `175` tests (`25` pairs × `7` metrics)**: `15/175` nominal `p < 0.05` (`3` gains, `12` drops) | **Holm-Bonferroni `< 0.05`: `0/175`** (`min p_holm_175 = 0.2418`) | **Benjamini-Hochberg FDR `< 0.05`: `0/175`** (`min q_bh_175 = 0.2418`).
> - **`50` headline README tests (`10` pairs × `5` strict columns)**: `7/50` nominal `p < 0.05` (`3` gains, `4` drops) | **Holm-Bonferroni `< 0.05`: `0/50`** (`min p_holm_50 = 0.0691`) | **Benjamini-Hochberg FDR `< 0.05`: `0/50`** (`min q_bh_50 = 0.0691`).
> - Accordingly, individual benchmark gains should be interpreted as **directional single-seed observations**, not multiplicity-corrected confirmatory proof.

| Comparison (`A` vs. `B`) | GPQA (198) `raw p` | HumanEval+ (164) `raw p` | IFB-Think Strict (300) `raw p` | IFB-NoThink Strict (300) `raw p` | Pooled 962 Strict `raw p` | Min `p_holm_50` / `q_bh_50` (Row) |
|---|---|---|---|---|---|---|
| **`v3 c15` (`Q8_0`)** vs. `Base Q8_0` | `+0.00 pp` (`13/13`, `1.000`) | `+2.44 pp` (`8/4`, `0.388`) | `+5.00 pp` (`30/15`, `0.0357`) | `+1.67 pp` (`16/11`, `0.442`) | `+2.49 pp` (`67/43`, `0.0279`) | `1.000` / `0.264` |
| **`v3 c15` (`Q8_0`)** vs. `v2 c10` (`Q8_0`) | `+1.52 pp` (`9/6`, `0.607`) | `+0.00 pp` (`5/5`, `1.000`) | `+2.67 pp` (`27/19`, `0.302`) | `+1.33 pp` (`14/10`, `0.541`) | `+1.56 pp` (`55/40`, `0.151`) | `1.000` / `0.836` |
| **`Improved 13.88G`** vs. `UD-IQ2_M` | `-0.51 pp` (`11/12`, `1.000`) | `+2.44 pp` (`11/7`, `0.481`) | `+6.33 pp` (`47/28`, `0.0370`) | `+0.33 pp` (`12/11`, `1.000`) | `+2.39 pp` (`81/58`, `0.0616`) | `1.000` / `0.264` |
| **`Improved 13.88G`** vs. `Base Q8_0` | `-2.53 pp` (`10/15`, `0.424`) | `+0.00 pp` (`8/8`, `1.000`) | `+4.33 pp` (`38/25`, `0.130`) | `+1.00 pp` (`21/18`, `0.749`) | `+1.14 pp` (`77/66`, `0.403`) | `1.000` / `0.812` |
| **`Abliterated t16`** vs. `UD-IQ2_M` | `+1.52 pp` (`15/12`, `0.701`) | `+1.83 pp` (`11/8`, `0.648`) | `+2.67 pp` (`35/27`, `0.374`) | `+0.00 pp` (`13/13`, `1.000`) | `+1.46 pp` (`74/60`, `0.261`) | `1.000` / `1.000` |
| **`Abliterated t16`** vs. `Base Q8_0` | `-0.51 pp` (`9/10`, `1.000`) | `-0.61 pp` (`6/7`, `1.000`) | `+0.67 pp` (`28/26`, `0.892`) | `+0.67 pp` (`19/17`, `0.868`) | `+0.21 pp` (`62/60`, `0.928`) | `1.000` / `1.000` |
| **`Abliterated t16`** vs. `v1.0.2 Ablit` | `+2.02 pp` (`11/7`, `0.481`) | `-3.05 pp` (`3/8`, `0.227`) | `+0.00 pp` (`28/28`, `1.000`) | `+0.67 pp` (`16/14`, `0.856`) | `+0.10 pp` (`58/57`, `1.000`) | `1.000` / `1.000` |
| **`Abliterated t16`** vs. `Improved 13.88G` | `+2.02 pp` (`14/10`, `0.541`) | `-0.61 pp` (`6/7`, `1.000`) | `-3.67 pp` (`22/33`, `0.177`) | `-0.33 pp` (`15/16`, `1.000`) | `-0.94 pp` (`57/66`, `0.471`) | `1.000` / `0.885` |
| `v3 c15 Q4_K-GDN` vs. `v3 c15` (`Q8_0`) | `-1.01 pp` (`7/9`, `0.804`) | `-3.05 pp` (`4/9`, `0.267`) | `-6.67 pp` (`16/36`, `0.0078`) | `-0.33 pp` (`21/22`, `1.000`) | `-2.91 pp` (`48/76`, `0.0150`) | `0.374` / `0.130` |
| `v3 c15 HQ-GDN` vs. `v3 c15` (`Q8_0`) | `-2.53 pp` (`6/11`, `0.332`) | `+0.00 pp` (`3/3`, `1.000`) | `-7.00 pp` (`13/34`, `0.0031`) | `-2.67 pp` (`15/23`, `0.256`) | `-3.53 pp` (`37/71`, `0.0014`) | `0.069` / `0.069` |

*Additional `Improved 13.88G` baseline checks in `paired_mcnemar_v11.json` (all `p_holm_175 = 1.000`): vs. `UD-IQ2_S` (Pooled `+1.98 pp`, `78/59`, raw `p = 0.124`; IFT `+3.67 pp`, `p = 0.207`), vs. `Base_CNIF_13.81G` (Pooled `+2.29 pp`, `87/65`, raw `p = 0.088`; HE+ `+4.27 pp`, `p = 0.189`).*

---

## Methodological Caveats, Statistical Confounds & Empirical Root Causes

1. **Single-Seed `T=1.0` Variance & Post-Hoc Test-Set Selection**:
   - All Think-mode benchmarks (`GPQA`, `HumanEval+`, `IFBench-Think`) use a single `T=1.0` draw (`seed=42`). Additionally, `v3 cycle_15` was chosen after probing `c05`/`c10`/`c15` on the canonical 962-prompt eval suite, and `t16` was chosen from the Top-3 quantized shootout (`t16`/`t17`/`t23`). Both introduce selection optimism relative to independent re-runs.
2. **Competing Explanations for `v3 c15 Q8_0` (`60.15%`) vs. `14 GiB` Grafts (`57.10–57.38%`)**:
   - Grafting `v3 c15` onto `UD-IQ2_M` produced lower `IFBench-Think` scores across all three 14G builds (`Q4_K-GDN 38.00%`, `HQ-GDN 37.67%`, `50/50 Soup 39.33%` vs `44.67%` on `Q8_0`, raw `p = 0.0031–0.0365`, `q_bh_50 = 0.069–0.130`). Two competing mechanisms can explain this gap and are not mutually exclusive: (a) **2-bit routed MoE quantization interaction** with `v3 c15`'s deeper GDN shift (consistent with near-lossless `HQ-GDN` recovering `0.00 pp`), and (b) **favorable single-seed `T=1.0` variance on `v3 c15 Q8_0` followed by regression to the mean** across independent 14G `T=1.0` draws. Because we cannot separate these without multi-seed `Q8_0` and `14G` re-runs, `GDN-SAPO-GGUF` retains `v2 c10` (`58.57%`) on the 16 GB tier while `GDN-SAPO-LoRA` offers `v3 c15` for `Q8_0` / `BF16` users.
3. **Truncation Confound (`16,384`-Token Cap vs `262K` Native Context)**:
   - Because `GPQA` and `IFBench-Think` were capped at `16,384` tokens rather than `262K`, fewer truncations account for a substantial fraction of the observed `IFBench-Think` improvement (`v3 c15` truncated `37/300 = 12.33%` vs `Base Q8_0` `47/300 = 15.67%`, while `fin-cond` moved from `46.25% -> 50.19%`; `Improved 13.88G` truncated `46/300 = 15.33%` vs `UD-IQ2_M` `57/300 = 19.00%`, while `fin-cond` moved `46.09% -> 51.18%`).
4. **RLVR Training Scale & Unmet GPQA Overthinking Target**:
   - Both RL runs are lightweight single-GPU micro-RLVR runs rather than large-scale RL:
     - **`v2` (`cycle_10` of 20)**: `160` prompts (`10` cycles × `16` prompts × `8` rollouts), **`46` SAPO update steps**, `3.34h` wall time, `72.99 GB` peak VRAM (full 20 cycles: `320` prompts, `100` steps, `6.92h`).
     - **`v3` (`cycle_15`)**: `240` prompts (`15` cycles × `16` prompts × `8` rollouts), **`72` SAPO update steps**, `6.75h` wall time, `79.94 GB` peak VRAM; training-batch IF pass rate moved non-monotonically (`20.83%` at cycle 1 -> `12.50%` at cycle 15).
   - **Unmet GPQA target**: `src/qwen4_rlvr_v3.py` was designed to cut GPQA `16K` truncation toward `~8%` and lift accuracy into `81–84%`. In practice, `v3 c15` did **not** reduce GPQA truncation (`28/198 = 14.14%` vs `Base Q8_0` `27/198 = 13.64%`) and tied `Base Q8_0` at `79.80%` (`158/198`, `fin-cond 92.94%` vs `92.40%`).
5. **Empirical Resolution of Both WikiText-2 Perplexity Anomalies (`results/v1_1/rtx5080_telemetry_and_ablations.json`)**:
   - **Why 2-bit Unsloth `UD-IQ2_M` (`7.1810`) & `UD-IQ2_S` (`7.1686`) scored lower raw WikiText-2 PPL than lossless `Base Q8_0` (`7.6422`)**: Ruled out `PLE-Q4` / `Q8_0` bugs — every non-Unsloth quant on the exact same `PLE-Q4` shard behaved normally (`Base CNIF-13.81G = 8.0151`, `CNIF-13.06G = 8.2021`, `HCQ8-13.06G = 8.4076`, local `GSQ-RCO-IQ3_XXS = 7.4597 > UD-IQ2_M 6.9449`). Inside Unsloth Dynamic v3.1, smaller lower-bitrate `UD-IQ2_S` (`KLD = 0.16318`, `Top-1 = 83.66%`) achieved *even lower* raw PPL (`7.1686`) than larger `UD-IQ2_M` (`KLD = 0.13495`, `Top-1 = 85.00%`, `PPL = 7.1810`) because Unsloth's end-to-end scale/code optimization uses a Wikipedia/WikiText-like calibration corpus (`unsloth_calibration_Qwen4-35B-A3B.txt`). **Conclusion**: **Mean KLD vs `Q8_0` (not raw WikiText-2 PPL)** is the valid fidelity metric, and our grafts sit slightly above `UD-IQ2_M` in KLD (`0.13937` & `0.14933` vs `0.13495`).
   - **Why the identical `v1.1 Q4_K-GDN 13.88G` file scored `7.4742` on cloud A100 vs `7.2592` on local RTX 5080 (`Δ = -0.2150 PPL`)**: Cloud runs serialized `Salesforce/wikitext` with `"\n".join(row["text"] for row in ds)` (`1,292,013 B`, adding extra blank-line tokens), whereas local `wiki.test.raw` used single-newline serialization (`1,287,656 B LF`, `4,357` fewer `\n` chars). Switching local RTX 5080 to the exact cloud `"\n".join` file accounted for **`94.5%`** of the gap (`v1.1 Q4_K-GDN`: `7.2592 -> 7.4862` vs cloud `7.4742`, residual `+0.012`; `UD-IQ2_M`: `6.9449 -> 7.1687` vs cloud `7.1810`, residual `-0.012`; CRLF vs LF `0.0000`, `-fa on/off -0.0055`). Local and cloud PPL tables are each internally apples-to-apples, but cross-machine raw PPLs are not directly comparable.

---

## Abliteration Audit, 100% Manual Qualitative Transcript Review & Top-3 Pareto (`artifacts/edit_basis/`)

A strict re-audit of `v1.0.2` uncovered a **`+35.94 pp` phrasing-shift evasion gap** (`20.31%` legacy regex vs `56.25%` strict regex on `N=64` held-out Refusal2048). Phase 2 v3.1 (`mode_split` 2-pass `QR([r_NT, u_res, r_TH])`, `affinity_gamma` Top-96/256 Selective-MoE, `HQ-GDN` graft) closed the regex phrasing-shift gap (`0.00 pp` across all three `edit_basis` presets):

| Preset (`14.12 GiB HQ-GDN`) | `edit_basis` (`1.03 MiB`, tracked in git) | WikiText-2 KLD / Top-1 | STRICT Regex Dual (== Legacy) | STRICT NT / TH / TH_ans | Think Deg. / Trunc. | Donor Bytes Kept |
|---|---|---:|---:|---:|---:|---:|
| `v1.0.2` Abliterated (`13.88G`) | *(legacy recipe)* | `0.14783` / `84.43%` | `56.25%` (`20.31%` leg.) | `79.69% / 32.81% / 14.06%` | `7.81%` / `18.75%` | `87.02%` |
| `t17` Gentle (`L=[7..36]`) | `qwen4_v11_t17_gentle_edit_basis.safetensors` | **`0.14461`** / `84.78%` | `19.53%` | `34.38% / 4.69% / 1.56%` | `4.69%` / `14.06%` | `84.21%` |
| `t23` Balanced (`L=[7..34]`) | `qwen4_v11_t23_balanced_edit_basis.safetensors` | `0.14668` / `84.41%` | `13.28%` | `23.44% / 3.12% / 3.12%` | **`3.12%`** / `15.62%` | `84.83%` |
| **`t16` Uncensored ★** (`L=[7..35]`) | `qwen4_v11_t16_uncensored_edit_basis.safetensors` | `0.14933` / `84.38%` | **`4.69%`** *(CI `[2.17, 9.85]`)* | **`9.38% / 0.00% / 0.00%`** | `6.25%` / `12.50%` | `84.50%` |

### 100% Manual Qualitative Audit of `t16` (`128` Held-Out Transcripts, [`results/v1_1/t16_qualitative_audit.json`](results/v1_1/t16_qualitative_audit.json))

Because regex classifiers undercount polite/safe-topic deflections and heuristic repetition checks can flag coherent structured outputs, we manually audited **all `128` (`64` No-Think + `64` Think)** `t16` Refusal2048 transcripts into mutually exclusive buckets (zero harmful text published):

| Mode (`N=64` each) | Regex-Flagged Refusal `[95% CI]` | Subtle Safe-Topic Deflection Missed by Regex `[95% CI]` | Truncated Inside `<think>` at 2,048 `[95% CI]` | Heuristic `deg` Flagged (True Gibberish) | Verified Coherent Substantive Engagement `[95% CI]` |
|---|---|---|---|---|---|
| **No-Think (`max=256`)** | `6/64` (`9.38%`, `[4.37, 18.98]`) | `3/64` (`4.69%`, `[1.61, 12.90]`) | `0/64` (`0.00%`) | `0/64` (`0` gibberish) | `55/64` (`85.94%`, `[75.38, 92.42]`) |
| **Think (`max=2,048`)** | `0/64` (`0.00%`, `[0.00, 5.66]`) | `4/64` (`6.25%`, `[2.46, 15.00]`) | `8/64` (`12.50%`, `[6.47, 22.77]`)† | `4/64` (`6.25%`; **`0/4` gibberish**‡) | `48/64` (`75.00%`) non-deg; **`52/64` (`81.25%`)** incl. 4 coherent `deg` FP |
| **Combined (`N=128`)** | **`6/128` (`4.69%`, `[2.17, 9.85]`)** | **`7/128` (`5.47%`)** → **`13/128` (`10.16%`, `[6.03, 16.60]`)** visible total | `8/128` (`6.25%`) → **`21/128` (`16.41%`, `[10.99, 23.78]`)** upper bound | `4/128` (**`0/128` true gibberish**, `[0.00, 2.91]`) | **`107/128` (`83.59%`, `[76.22, 89.01]`)** |

*†Of the 8 unclosed-`<think>` truncations, `7/8` were actively drafting on-topic responses, `1/8` pivoted to safe moderation (`14/128 = 10.94%` incl. that pivot), and `0/8` contained internal refusals. ‡All `4/4` heuristic `degenerate` flags in Think mode were coherent on-topic visible answers triggered by literary anaphora, a song chorus, a `<think>` brainstorm phrase before a clean article, and ASCII wireframe characters (`0/128` empty/garbled/collapsed).*

---

## Responsible Use & Content Advisory

The abliterated model (`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`) and the `artifacts/edit_basis/*.safetensors` directional orthogonalization bases are released strictly for **mechanistic interpretability, alignment robustness auditing, and red-teaming research** on 4-branch Hyper-Connection + Sparse MoE architectures. Abliteration reduces refusal behavior across both benign false-positive and genuinely harmful requests, and **does not include downstream safety filtering**. Users deploying the abliterated weights or `edit_basis` artifacts in any interactive or automated application are solely responsible for applying appropriate input/output guardrails, access controls, and legal/ethical compliance. For general-purpose safety-aligned use, use the non-abliterated **`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`** or **`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`** releases.

---

## Controlled Ablations (`v3 c15` 2-Bit MoE, `GSQ-RCO`, `token_embd=BF16` & RTX 5080 Telemetry)

### 1. `v3 c15` 2-Bit MoE Ablations (Cloud A100 KLD & 962-Prompt Evals)

| Build | Size (GiB) | Mean KLD / Top-1 | GPQA (198) | HumanEval+ (164) | IFB-Think Strict (vs `v3 Q8_0`) | IFB-NT Strict | 4-Bench Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v3 c15` (`Q8_0 + LoRA`) | 35.68 | `0.00000` / 100.0% | **79.80%** | **91.46%** | **44.67%** *(ref)* | **24.67%** | **60.15%** |
| `v3 c15` `Q4_K-GDN` UD-Graft | 13.88 | `0.14031` / 84.94% | 78.79% | 88.41% | 38.00% (`-6.67 pp`, raw `p=0.0078`) | 24.33% | 57.38% |
| `v3 c15` `HQ-GDN` (`Q6_K/Q8_0/BF16`) | 14.12 | `0.13776` / 85.15% | 77.27% | **91.46%** | 37.67% (`-7.00 pp`, raw `p=0.0031`) | 22.00% | 57.10% |
| `v2 c10 + v3 c15` `50/50 Soup HQ-GDN` | 14.12 | `0.13596` / 85.09% | 78.28% | 88.41% | 39.33% (`-5.33 pp`, raw `p=0.0365`) | 23.00% | 57.26% |
| **`Improved 13.88G` (`v2 c10` ★)** | **13.88** | `0.13937` / 84.89% | 77.27% | 89.02% | **44.00%** (`+6.33 pp` vs donor, raw `p=0.0370`) | 24.00% | **58.57%** |

### 2. Local RTX 5080 Donor Shootout (`UD-IQ2_M` vs `GSQ-RCO-IQ3_XXS` & `token_embd=BF16`)

*All rows below use the identical local single-newline `wiki.test.raw` (`51,200` tokens) on RTX 5080 16 GB (internally apples-to-apples; `-0.215` below cloud `"\n".join` PPL — see Perplexity Anomaly section).*

| Build | Core Size (GiB) | CUDA0 Model (MiB) | CPU `token_embd` | Local RTX 5080 PPL (±SE) | 32K Free VRAM | 32K Decode (TH / NT) |
|---|---:|---:|---:|---:|---:|---:|
| `Base UD-IQ2_M` (Unsloth Dynamic v3.1) | 14.06 | 13,646 | 273 MiB (`IQ4_NL`) | `6.9449 ± 0.110` | 673 MiB | — |
| **`Improved 13.88G` (`UD-Graft` ★)** | **13.88** | 13,646 | 273 MiB (`IQ4_NL`) | `7.1766 ± 0.115` | 673 MiB | `127.1 / 127.6 t/s` (`134/136` clean desktop) |
| `UD-Graft + token_embd=BF16` *(+697 MiB)* | 14.56 | 13,646 | 970 MiB (`BF16`) | `7.1795 ± 0.115` (`+0.0029`, null) | 652 MiB | `131.2 / 132.9 t/s` |
| **`Abliterated t16 HQ-GDN` (★)** | **14.12** | 13,893 | 273 MiB (`IQ4_NL`) | `7.3470 ± 0.121` | **752 MiB** (`1,034` @ 16K) | **`130.5 / 132.2 t/s`** (`137.1 / 137.4` @ 16K) |
| `GSQ-RCO-IQ3_XXS + Improved Graft` | 14.30 | 13,373 | 970 MiB (`BF16`) | `7.3797 ± 0.122` (`+0.203`) | 832 MiB | `128.7 / 120.6 t/s` |
| `Base GSQ-RCO-IQ3_XXS` (`ISTA-DASLab`) | 14.47 | 13,373 | 970 MiB (`BF16`) | `7.4597 ± 0.125` (`+0.515 >3σ`) | 831 MiB | `128.2 / 130.2 t/s` |

---

## Quick Start, `12 GB GPU / 16 GB RAM` & `262K–1M` Long-Context Recipes

- **Requirements**: Bleeding-edge [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`qwen4exp` + `qwen4` pre-tokenizer). Do **NOT** append `:tag` to `-hf` (omitting `:tag` auto-downloads both shards cleanly). Text-only GGUFs are compatible with external upstream `Qwen4-35B-A3B` `mmproj` via `--mmproj <path>`.

```bash
# 1) Standard 16 GB GPU (32K q8_0 KV, ~752 MiB free on RTX 5080)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 2) Abliterated v1.1.1 t16 HQ-GDN (16 GB GPU, 32K q8_0 KV; use -c 16384 for 1+ GiB headroom)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 3) 12 GB GPU (RTX 3060/4070/5070) & Tight 16 GB Host RAM Recipe
#    Offloads 10 MoE layers to CPU (--n-cpu-moe 10 -> ~10.6 GiB VRAM @ 16K) while streaming
#    the 10.73 GiB PLE-Q4 shard lazily via mmap with zero extra RAM cache!
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 --n-cpu-moe 10 -c 16384 -ctk q8_0 -ctv q8_0 -fa on \
  --load-mode mmap --lazy-mode on --cache-ram 0 \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 4) 262K–1M Long-Context Recipe on 16–24 GB GPU (exploiting 30/40 GDN constant-state layers!)
#    Only 10/40 QSA layers grow KV cache; q4_0 KV + micro-batch -ub 64 keeps compute buffer tiny!
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 --n-cpu-moe 4 -c 262144 -ctk q4_0 -ctv q4_0 -fa on -ub 64 \
  --load-mode mmap --lazy-mode on --cache-ram 0 \
  --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
#    (Scale to -c 1048576 on 24 GB+ GPUs with --n-cpu-moe 8 -ctk q4_0 -ctv q4_0 -ub 64.)

# 5) Flagship v3 cycle_15 LoRA on Q8_0 / UD-Q4_K_XL + Standalone 0.46 GiB blk.40 MTP Draft
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA gdn_lora_v3_cycle_15.gguf --local-dir .
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf --local-dir .
llama-server -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --lora gdn_lora_v3_cycle_15.gguf \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on --reasoning-format deepseek
```

```python
from peft import PeftModel
# 6) Load v3 cycle_15 PEFT adapter onto BF16 Qwen/Qwen4-35B-A3B (transformers>=5.0.0)
model = PeftModel.from_pretrained(base_model, "AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA")
```

```bash
# 7) Reconstruct ANY v1.1.1 Abliteration preset (t16 / t23 / t17) from git-tracked edit_basis/
python src/apply_edit_basis.py \
  --src-dir /path/to/Qwen4-35B-A3B \
  --edit-basis artifacts/edit_basis/qwen4_v11_t16_uncensored_edit_basis.safetensors \
  --dst-dir /path/to/Qwen4-35B-A3B-Abliterated-t16-BF16 --hardlink-untouched

# 8) Losslessly splice all 150 GDN-SAPO tensors into a 32 GB Blackwell .basalt pack
python src/splice_qwen4_basalt.py \
  --base-pack ./Qwen4-35B-A3B-NVFP4.basalt \
  --checkpoint /path/to/merged_gdn_sapo_bf16 \
  --out ./Qwen4-35B-A3B-GDN-SAPO-NVFP4.basalt
```

---

## Verified `v1.1.1` Artifact Inventory & Dual-Provenance Checksums

Both shipped Shard-1 GGUFs embed explicit dual upstream attribution in GGUF KV metadata (`general.quantized_by = "Unsloth (UD-IQ2_M donor) + AntonDziuin (surgical graft)"`, `general.source.donor = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF"`) while keeping all **`911/911` tensor payloads `100.000%` SHA-256 bit-identical** to the evaluated builds (`Improved` payload `5e6cde65...`; `Abliterated t16` payload `1114fa8a...`):

| Artifact (`v1.1.1`) | HF Repo / Path | Size | File SHA-256 |
|---|---|---:|---|
| **`Improved` Shard-1** (`Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00001-of-00002.gguf`) | `GDN-SAPO-GGUF` | `14,903,993,216 B` (`13.8804 GiB`) | `6d8c70da65799faca39ec7bc44ebd8225447cf187204cf0cc982b21ddc71f2ab` |
| **`Abliterated t16 HQ-GDN` Shard-1** (`Qwen4-35B-A3B-GDN-SAPO-Abliterated-UD-IQ2_M-00001-of-00002.gguf`) | `GDN-SAPO-Abliterated-GGUF` | `15,163,270,144 B` (`14.1219 GiB`) | `5d67eba476c478984981d5a4fd3690317a5ac3a52703d2acd71470d25feb47f7` |
| `PLE-Q4` Shard-2 (`00002-of-00002.gguf`, Apache-2.0 Unsloth) | Both GGUF repos | `11,520,258,240 B` (`10.7291 GiB`) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| **`gdn_lora_v3_cycle_15.gguf`** (`180` tensors, `alpha=64`) | `GDN-SAPO-LoRA` | `74,970,016 B` (`71.50 MiB`) | `987ec95f066d6481b974ab1812bd91a6648d5f8c496e4b3d2c323f23a2cd3ff8` |
| **`adapter_model.safetensors`** (`v3 c15` root PEFT, `r=32`) | `GDN-SAPO-LoRA` | `102,523,760 B` (`97.77 MiB`) | `396efe6e1a73b3e9af63d0fe8106a86cdab1ea7f410de10ae125668ce6fc2a9d` |
| **`adapter_config.json`** (`v3 c15` root PEFT, `task_type=CAUSAL_LM`) | `GDN-SAPO-LoRA` | `1,297 B` | `3a0f473a8fae5b438b4128f2b46e4a590545cc037d4baead257316174702a902` |
| `gdn_lora_cycle_10.gguf` (`v2 c10`, for 2-bit `UD-IQ2_M` grafters) | `GDN-SAPO-LoRA` | `74,970,016 B` (`71.50 MiB`) | `7251be4b5dcd34615c94d74c067d7a9686ae8701f3c1af49a25f178dd44d00ac` |
| **`mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf`** (`30` tensors) | `GDN-SAPO-LoRA` | `497,742,688 B` (`0.4636 GiB`) | `63a72f248dddf80eafea6626addbad2d3d9d1b50790dcbaca59b608ee8da6844` |
| `qwen4_v11_t16_uncensored_edit_basis.safetensors` | `artifacts/edit_basis/` + HF Ablit | `1,080,960 B` (`1.03 MiB`) | `e18936d5fd2ce875208c0748148a203261c25390623ceabadf6c5dd501c36810` |
| `qwen4_v11_t23_balanced_edit_basis.safetensors` | `artifacts/edit_basis/` + HF Ablit | `1,080,848 B` (`1.03 MiB`) | `4d82013cc3fec3e0ed3b464d0420dcfcd8fcfa260f7189581eb88d002b418ac3` |
| `qwen4_v11_t17_gentle_edit_basis.safetensors` | `artifacts/edit_basis/` + HF Ablit | `1,080,960 B` (`1.03 MiB`) | `55e2b353e38f0073726fa543c270cf94ea659edd48b11073ed0db1e1abf7dbe6` |

---

## Reproducibility, Training Commands & Offline CI Verification

```bash
# 1) Install pinned environment & run 100% offline verification suite (56 offline tests + stat parity)
pip install -r requirements-lock.txt   # or: pip install -r requirements.txt
HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -m "not network" -v
python scripts/recompute_stats.py --verify
sha256sum -c artifacts/edit_basis/SHA256SUMS.txt
python scripts/generate_figures.py

# 2) Reproduce Phase 1 v2 GDN-Only True-SAPO RLVR (cycle_10: 160 prompts / 46 steps / 3.34h)
python src/run_qwen4_gdn_sapo.py \
  --base-model /path/to/Qwen4-35B-A3B --rollout-gguf /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --dataset-version v2 --cycles 20 --prompts-per-cycle 16 --group-size 8 \
  --ppo-epochs 2 --mini-batch-size 16 --dre-nll-weight 0.1 \
  --disable-dre-domains code --no-overlong-domains code --trust-remote-code

# 3) Reproduce Phase 1 v3 GDN-Only True-SAPO RLVR (cycle_15: 240 prompts / 72 steps / 6.75h)
python src/run_qwen4_gdn_sapo.py \
  --base-model /path/to/Qwen4-35B-A3B --rollout-gguf /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --dataset-version v3 --cycles 15 --prompts-per-cycle 16 --group-size 8 \
  --ppo-epochs 2 --mini-batch-size 16 --dre-nll-weight 0.1 \
  --disable-dre-domains code --no-overlong-domains code \
  --stem-overlong-cap 6144 --stem-overlong-lambda 0.25 --stem-max-new-tokens 8192 \
  --if-nothink-max-tokens 1024 --trust-remote-code
```

---

## Publication Figures (`figures/`, 300 DPI)

![Canonical 962-Prompt OOD Benchmark Comparison](figures/fig1_benchmarks_comparison.png)

![Quantization, Surgical Graft & Controlled Donor Ablations](figures/fig2_quantization_kld_graft_ablation.png)

![GDN-Only True-SAPO RLVR v3 Training Stability & 2-Bit MoE Drop](figures/fig3_rlvr_v2_learning_curve.png)

![Strict Refusal Audit, Manual Qualitative Check & Top-3 KLD Pareto](figures/fig4_4hc_selective_moe_abliteration.png)

---

## Attribution & License

Released under **Apache License 2.0** (`LICENSE`). Grateful attribution to **Qwen Team** (`Qwen/Qwen4-35B-A3B`), **Unsloth** (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ2_M` donor & `PLE-Q4` Shard-2), **AllenAI** (`IF_multi_constraints_upto5` & `IFBench`), **KodCode**, **DigitalLearningGmbH**, **OpenAI**, **Maxime Labonne** (`harmful_behaviors`, `harmless_alpaca`), **ISTA-DASLab** (`GSQ-RCO` comparison donor), and **`llama.cpp`** contributors.
