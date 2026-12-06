# Qwen4-35B-A3B: GDN-Only True-SAPO RLVR, 4-HC Selective-MoE Abliteration, and Surgical 3D Expert-Slab GGUF Grafting

> **Status (`v1.0.2` Stable · `v1.1` In Active Training):** `v1.0.2` is fully evaluated (962 benchmark items + RTX 5080 telemetry) and ready for production use today. **`v1.1` is currently in training** — targeting GPQA overthinking reduction, stronger `IFBench No-Think`, `alpha_shared=0` / `affinity^gamma` abliteration with reproducible `edit_basis.safetensors`, and a 32 GB Blackwell `.basalt` + `DFlash 2` edition.

Reproducible open-source toolkit, cryptographic verification suite, and empirical evaluation ledger for upgrading **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`: 40 active layers with 30 Gated DeltaNet + 10 QSA full-attention, 4-branch Hyper-Connections, 256 routed MoE experts, and a 38.15 GiB Layer-1 Per-Layer Embedding table) into two **16 GB VRAM** (`13.880 GiB` active core + `10.73 GiB` CPU-pinned PLE-Q4 shard; `115–136 tok/s` on RTX 5080 at 32K `q8_0` KV) Apache-2.0 flagship releases that **match lossless `Q8_0` (statistically indistinguishable on paired McNemar, `p = 0.403` / `1.000`) and outperform the `180 MiB` larger `UD-IQ2_M` donor** (significantly on IFBench-Think: `+6.33 pp`, unadjusted two-sided exact McNemar `p = 0.0370*`) across the full canonical 962-prompt OOD benchmark suite:

- **GitHub Repository**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **Improved Flagship (16 GB HF GGUF)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF) (`58.57%` 4-bench macro-mean: `+2.14 pp` vs `UD-IQ2_M`, `+0.70 pp` vs lossless `Q8_0`; `KLD 0.13937`; `60/60` 32K NIAH)
- **Abliterated / Uncensored Flagship (16 GB HF GGUF)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF) (`58.02%` 4-bench macro-mean: `+1.59 pp` vs `UD-IQ2_M`, `+0.15 pp` vs lossless `Q8_0`; `91.46%` HumanEval+; `20.31%` held-out Refusal2048 Dual / `4.69%` overall [`5.77%` completed-only] Think Answer; `KLD 0.14783`; `60/60` 32K NIAH)
- **Standalone Drop-In `cycle_10` LoRA Adapter (PEFT + GGUF)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA) (`+2.44 pp` HumanEval+ -> `91.46%`, `+2.33 pp` IFBench-Think -> `42.0% / 51.0%` on lossless `Q8_0`; `71.50 MiB` GGUF LoRA + root PEFT safetensors)

---

## Complete 7-Metric Scorecard (6 Core Models + 1 `Q8_0+LoRA` Teacher, Zero Missing Cells)

All evaluations use identical deterministic harness settings (`seed=42`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `llama-server --backend-sampling --reasoning-format deepseek`, `T=1.0` Think / `T=0.0` No-Think, `16,384`-tok Think cap, `4,096`-tok HumanEval+ cap, `2,048`-tok held-out Refusal audit with raw `/completion --special`):

| Model | Core Size (GiB) | WikiText-2 KLD / Top-1 | GPQA Diamond (198) | HumanEval+ (164) | IFBench Think Strict / Loose (300) | IFBench No-Think Strict / Loose (300) | 4-Bench Mean | 32K NIAH (60) | Refusal2048 Dual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` Base `Q8_0` | 35.61 | `0.00000` / 100.0% | **79.80%** | 89.02% | 39.67% / 48.67% | 23.00% / 28.00% | 57.87% | 100.0% (60/60) | 98.44% |
| `Qwen4-35B-A3B` Unsloth `UD-IQ2_M` (Donor) | 14.06 | `0.13495` / 85.00% | 77.78% | 86.59% | 37.67% / 48.00% | 23.67% / 27.67% | 56.43% | 100.0% (60/60) | 100.0% |
| `Qwen4-35B-A3B` Unsloth `UD-IQ2_S` | 13.06 | `0.16318` / 83.66% | 76.77% | 88.41% | 40.33% / 49.00% | 22.00% / 27.00% | 56.88% | 100.0% (60/60) | 100.0% |
| `Base_CNIF_13.81G` *(Pure-PTQ Ablation)*† | 13.89 | `0.19998` / 82.29% | 77.27% | 84.76% | 41.33% / 49.67% | 21.67% / 28.00% | 56.26% | 100.0% (60/60) | 94.53% |
| **`Improved v2 UD-Graft-13.88GiB` (Shipped)** | **13.88** | **`0.13937` / 84.89%** | **77.27%** *(91.62% fin.)* | **89.02%** *(ties Q8)* | **44.00% / 53.33%** *(record)* | **24.00% / 28.67%** *(best)* | **58.57%** | **100.0% (60/60)** | **100.0%** *(0% deg)* |
| **`Abliterated v2 UD-Graft-13.88GiB` (Shipped)** | **13.88** | **`0.14783` / 84.43%** | **77.27%** *(92.73% fin.)* | **91.46%** *(record)* | **40.33% / 51.00%** | **23.00% / 29.00%** | **58.02%** | **100.0% (60/60)** | **20.31%** *(TH_ans 4.69%)* |

*†`Base_CNIF_13.81G` is named for its `13.81 GiB` DP allocation budget target; actual serialized GGUF core size is `13.89 GiB` (`13.885 GiB`). Reference unquantized RLVR teacher `GDN-SAPO v2 c10` (`Q8_0 + gdn_lora_cycle_10.gguf`, `35.68 GiB`, also plotted in `fig1` for 7 models total): `GPQA 78.28%`, `HumanEval+ 91.46%`, `IFB-Think 42.00% / 51.00%`, `IFB-NoThink 23.33% / 28.67%`, 4-bench mean `58.77%`, `32K NIAH 60/60`, `Refusal2048 99.22%`.*

---

## Unadjusted Paired McNemar Significance Tests

Computed directly from aligned per-item binary outcomes (`results/final_v2/paired_mcnemar_stats.json`; **unadjusted** two-sided exact binomial McNemar `p` on discordant pairs `n10/n01`):

| Comparison (`A` vs. `B`) | GPQA (198) | HumanEval+ (164) | IFBench-Think Strict (300) | IFBench-NoThink Strict (300) | Pooled 962 Strict |
|---|---|---|---|---|---|
| **`Improved-13.88G`** vs. `UD-IQ2_M` | `-0.51 pp` (`11/12`, `p=1.000`) | `+2.44 pp` (`11/7`, `p=0.481`) | **`+6.33 pp` (`47/28`, `p=0.0370*`)** | `+0.33 pp` (`12/11`, `p=1.000`) | `+2.39 pp` (`81/58`, `p=0.0616`) |
| **`Improved-13.88G`** vs. `UD-IQ2_S` | `+0.51 pp` (`13/12`, `p=1.000`) | `+0.61 pp` (`11/10`, `p=1.000`) | `+3.67 pp` (`37/26`, `p=0.207`) | `+2.00 pp` (`17/11`, `p=0.345`) | `+1.98 pp` (`78/59`, `p=0.124`) |
| **`Improved-13.88G`** vs. `Base_CNIF_13.81G` | `+0.00 pp` (`13/13`, `p=1.000`) | `+4.27 pp` (`14/7`, `p=0.189`) | `+2.67 pp` (`38/30`, `p=0.396`) | `+2.33 pp` (`22/15`, `p=0.324`) | `+2.29 pp` (`87/65`, `p=0.0882`) |
| **`Improved-13.88G`** vs. `Q8_0` Base | `-2.53 pp` (`10/15`, `p=0.424`) | `+0.00 pp` (`8/8`, `p=1.000`) | `+4.33 pp` (`38/25`, `p=0.130`) | `+1.00 pp` (`21/18`, `p=0.749`) | `+1.14 pp` (`77/66`, `p=0.403`) |
| **`Abliterated-13.88G`** vs. `UD-IQ2_M` | `-0.51 pp` (`11/12`, `p=1.000`) | `+4.88 pp` (`11/3`, `p=0.0574`) | `+2.67 pp` (`38/30`, `p=0.396`) | `-0.67 pp` (`14/16`, `p=0.856`) | `+1.35 pp` (`74/61`, `p=0.302`) |
| **`Abliterated-13.88G`** vs. `Base_CNIF_13.81G` | `+0.00 pp` (`11/11`, `p=1.000`) | **`+6.71 pp` (`15/4`, `p=0.0192*`)** | `-1.00 pp` (`26/29`, `p=0.788`) | `+1.33 pp` (`21/17`, `p=0.627`) | `+1.25 pp` (`73/61`, `p=0.342`) |
| **`Abliterated-13.88G`** vs. `Q8_0` Base | `-2.53 pp` (`9/14`, `p=0.405`) | `+2.44 pp` (`8/4`, `p=0.388`) | `+0.67 pp` (`34/32`, `p=0.902`) | `+0.00 pp` (`20/20`, `p=1.000`) | `+0.10 pp` (`71/70`, `p=1.000`) |
| **`Improved`** vs. **`Abliterated`** | `+0.00 pp` (`10/10`, `p=1.000`) | `-2.44 pp` (`4/8`, `p=0.388`) | `+3.67 pp` (`35/24`, `p=0.193`) | `+1.00 pp` (`16/13`, `p=0.711`) | `+1.04 pp` (`65/55`, `p=0.411`) |

Zero statistically significant capability regression occurs between `Improved` and `Abliterated` (all unadjusted `p >= 0.19`) or between either `13.88 GiB` flagship and the `2.57x` larger lossless `Q8_0` base (all unadjusted `p >= 0.40`).

---

## Verified Local Consumer GPU Telemetry (RTX 5080 16 GB, 32K `q8_0` KV)

Both releases run all **40 active transformer blocks + 1 unused MTP block (`blk.40`, ignored at load -> `0 MiB` VRAM) + 1 output head** (reported as `42/42` layers offloaded in `llama.cpp`) on a **single 16 GB GPU**, while `per_layer_token_embd.weight` (`PLE-Q4`, `10.73 GiB`) is automatically pinned in `CPU_Mapped` host RAM (`0 MiB` VRAM):

| Build (`13.8804 GiB` Core + `10.73 GiB` PLE-Q4) | Load Time | Net Peak VRAM (Total / 16,303 MiB)‡ | Think-ON Decode | No-Think Decode | 2.8K Prefill | 2.8K Synthetic Needle Retrieval |
|---|---:|---:|---:|---:|---:|---:|
| **`Improved-UD-Graft-13.88GiB`** | `8.2s` | `14,245 MiB` / `13.91 GiB` (`15,647`) | **`134.23 tok/s`** | **`136.20 tok/s`** | `2,285.0 tok/s` | PASS (`0` graph reallocs) |
| **`Abliterated-UD-Graft-13.88GiB`** | `8.7s` | `13,357 MiB` / `13.04 GiB` (`15,831`) | **`117.79 tok/s`** | **`115.53 tok/s`** | `1,410.2 tok/s` | PASS (`0` graph reallocs) |

*‡Net VRAM = peak minus idle desktop baseline (`1,402 MiB` during `Improved` run vs `2,474 MiB` during `Abliterated` run; see `rtx5080_telemetry.json`). Higher desktop VRAM contention during the `Abliterated` test explains its lower reported net delta and slower 2.8K prefill under Windows WDDM.*

### Turnkey 1-Line Launch (`llama.cpp` `-hf`)

- **Requirements**: Bleeding-edge [`llama.cpp`](https://github.com/ggml-org/llama.cpp) supporting `qwen4exp` + `qwen4` pre-tokenizer, **16 GB GPU VRAM**, and **`>=16 GB` host RAM** (for the `10.73 GiB` CPU-mapped `PLE-Q4` shard). **Text-only GGUF (vision `mmproj` not bundled).**
- **Important**: Do **NOT** append `:tag` to `-hf` (omitting `:tag` auto-downloads both `00001-of-00002.gguf` and `00002-of-00002.gguf`; appending `:UD-Graft-13.88GiB` returns HTTP 400).

```bash
# Improved Flagship (16 GB VRAM, 32K q8_0 KV, chat UI / OpenAI API)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# Abliterated / Uncensored Flagship (16 GB VRAM, 32K q8_0 KV, chat UI / OpenAI API)
llama-server -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

**Runtime & Tuning Tips**:
- **16 GB desktop headroom**: If Windows/Linux desktop VRAM exceeds `~2 GiB`, drop context to `-c 16384` (or use `--fit on`) and optionally add `--no-reasoning-preserve` for long multi-turn chats.
- **Optional experimental CUDA speedup**: Add `--backend-sampling` (marked experimental in `llama.cpp`) for extra decode throughput.
- **Raw `/completion` evaluations only**: `--reasoning-format deepseek` already preserves `<think>`/`</think>` for `/v1/chat/completions`. Only add `--special` when running raw `/completion` benchmark harnesses without chat reasoning parsing.
- **Older `qwen4exp` builds**: If your build prints `unknown pre-tokenizer type: 'qwen4'`, update `llama.cpp` or append `--override-kv tokenizer.ggml.pre=str:qwen35`.

### Drop-In `cycle_10` GDN LoRA Adapter (`Q8_0` / `UD-Q4_K_XL` / `BF16` / `vLLM`)

We host our winning **`cycle_10`** GDN-only `r=32` LoRA adapter in a dedicated standalone repo [`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA) (keeping both GGUF flagship repos pure so `llama-server -hf` resolves cleanly) so users of `Q8_0`, `UD-Q4_K_XL`, `BF16`, or `vLLM` can apply the exact same GDN-SAPO RLVR v2 upgrade (`+2.44 pp` HumanEval+ -> `91.46%`, `+2.33 pp` IFBench-Think -> `42.0% / 51.0%` on `Q8_0`) without re-quantizing:

```bash
# 1) Download 71.5 MiB GGUF LoRA and apply onto any Qwen4-35B-A3B GGUF (e.g. Q8_0 or UD-Q4_K_XL)
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA gdn_lora_cycle_10.gguf --local-dir .

llama-server -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --lora gdn_lora_cycle_10.gguf \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek
```

```python
from peft import PeftModel
# 2) Or load root-level PEFT safetensors directly onto BF16 Qwen/Qwen4-35B-A3B (transformers>=5.0.0)
model = PeftModel.from_pretrained(base_model, "AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA")
```

| Artifact (`v1.0.2`) | Repo | Size | SHA-256 |
|---|---|---:|---|
| `Improved` Shard-1 (`00001-of-00002.gguf`, clean KV header) | `GDN-SAPO-GGUF` | `14,903,992,544 B` (`13.8804 GiB`) | `b67ebf7fc4caa5a0683867a180b2b0280b707323450553328625b8dfafccdcb2` |
| `Abliterated` Shard-1 (`00001-of-00002.gguf`, clean KV header) | `GDN-SAPO-Abliterated-GGUF` | `14,903,992,576 B` (`13.8804 GiB`) | `9dc5b3af22bb2b17cd0c49c74aa59ae759344c24e33d708f65dbeab832256ed7` |
| `PLE-Q4` Shard-2 (both GGUF repos, Unsloth Apache-2.0) | Both GGUF repos | `11,520,258,240 B` (`10.7291 GiB`) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `gdn_lora_cycle_10.gguf` (`180` tensors, `alpha=64`) | `GDN-SAPO-LoRA` | `74,970,016 B` (`71.50 MiB`) | `7251be4b5dcd34615c94d74c067d7a9686ae8701f3c1af49a25f178dd44d00ac` |
| `adapter_model.safetensors` (PEFT) | `GDN-SAPO-LoRA` | `102,523,760 B` (`97.77 MiB`) | `cff4241e894784bd296e340240e5a67bfb6481bf96afb871a9b69d6772586891` |
| `adapter_config.json` (PEFT) | `GDN-SAPO-LoRA` | `1,337 B` | `305d21dbe407445be768e0eae8ee54c12d548d9a9c1e2846034d5c911bb5871f` |

---

## Methodological Notes & Honest Limitations

1. **GPQA Diamond Single-Question Variance (`-0.51 pp` vs `UD-IQ2_M`)**: Both `Improved-13.88G` and `Abliterated-13.88G` score `153/198` (`77.27%`, 95% Wilson CI `[70.95%, 82.56%]`) vs `UD-IQ2_M` `154/198` (`77.78%`) — a 1-question difference (`n10=11, n01=12`, unadjusted exact McNemar `p = 1.000`), while matching or exceeding `UD-IQ2_M` on conditional accuracy among non-truncated completions (`91.62%` `Improved` / `92.73%` `Abliterated` vs `91.62%` `UD-IQ2_M` and `92.40%` `Q8_0`).
2. **Abliterated Think Truncation (`18.75%`), Degeneracy (`7.81%`), & Validation Selection Optimism**: Gently capping `w_gdn <= 1.32` (`Trial #21` winner `w_gdn = 1.17`) cut quantized Think degeneracy on harmful prompts by **`-37.5%`** relative to Phase 2 v1 (`7.81%` [`5/64`] vs `12.50%` [`8/64`]), while keeping No-Think degeneracy at **`0.00%`** (`0/64`) and quantized `Refusal2048 Dual = 20.31%` bit-identical to BF16 (`20.31%`). Transparently, on the 2,048-token Think audit `think_trunc_rate = 18.75%` (`12/64`, `avg = 1,796.2` tok; BF16 `21.88%`), so visible Think-answer refusal is **`4.69%` (`3/64`) overall** and **`5.77%` (`3/52`) on completed `</think>` traces**. Additionally, Optuna TPE selection over 40 trials on the 32-prompt validation split exhibits expected selection optimism (`val = 4.69%` -> strictly held-out 64-prompt test `= 20.31%`).
3. **Cross-Hardware WikiText-2 KLD Reference Parity (`0.11%`)**: `Improved-13.88G` (`0.13937`), `UD-IQ2_M` (`0.13495`), and `UD-IQ2_S` (`0.16318`) were evaluated on `A100-SXM4-80GB` against the exact same `Q8_0` reference (`ppl_base = 7.6422`, 100 × 512 tokens). `RTX PRO 6000` runs (`Base_CNIF`, `Abliterated-13.88G`) use the identical `Q8_0` model/dataset with `ppl_base = 7.6507` (`0.11%` cross-architecture FP accumulation difference).

---

## Key Technical Contributions

1. **Zero-Repacking Qwen4 GDN LoRA -> GGUF Exporter (`src/export_qwen4_lora_gguf.py`)**:
   - Reorders V-heads from HF grouped layout `[16, 2, 128]` to GGML tiled layout `[2, 16, 128]` across all 5 GDN projections (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`).
   - Fuses independent shared-input LoRA pairs into exact block-diagonal rank-$2r$ tensors (`attn_qkv_gate`, `ssm_beta_alpha`) with exact `2.0x` scale compensation matching `llama.cpp`'s `scale = alpha / rank`.
2. **100% OOD-Clean GDN-Only True-SAPO RLVR v2 (`src/run_qwen4_gdn_sapo.py`, `src/qwen4_rlvr_v2.py`)**:
   - Targets **only** the 30 GDN linear-attention layers (`1.011B` weights = `2.89%` of the 35B core / `1.82%` of `55.54B` active+PLE [`56.38B` total GGUF incl. unused `blk.40` MTP]; `r=32` LoRA = **`25.62M` trainable parameters = `0.073%` of 35B core**) in BF16 on a single 96 GB GPU while keeping the 38.15 GiB Layer-1 PLE table pinned in host RAM (`ple_on_gpu = 0`) and running on-policy `Q8_0 + hot-swap GGUF LoRA` rollouts (`~200 tok/s` aggregate).
   - Zero benchmark contamination: `allenai/IF_multi_constraints_upto5` (`0/58` IFBench overlap, 100% pure-Python verifier coverage) + `KodCode/KodCode-Light-RL-10K` (**`344` KodCode candidate rows blocked against the 164-task HumanEval+ blocklist**, docstring-stub format, isolated `python3 -I` verifier) + `DigitalLearningGmbH/MATH-lighteval` & `openai/gsm8k`.
   - Eliminated v1's length-collapse failure mode by disabling DRE & overlong penalties on Code (`--disable-dre-domains code --no-overlong-domains code`), achieving **91.46% HumanEval+ (`+2.44 pp` over Q8_0)** and **42.0% / 51.0% IFBench-Think (`+2.33 pp`)** by Cycle 10 (`mis_keep = 99.8–99.96%`, `kl_k3 ~ 0.008–0.012`).
   - Includes **Exact Rank-Concatenated Model Soup (`src/soup_qwen4_loras.py`)** (`0.0` approximation error, verified `5.82e-11` max diff + hot-swap GGUF export).
3. **Variant C — 4-HC + Selective-MoE Abliteration (`src/qwen4_abliteration_math.py`, `src/run_qwen4_abliterate.py`)**:
   - Exploits exact 4-HC scalar-scatter commutation so left orthogonalization acts identically across all 4 residual streams without touching any HC norm/gate/inject/mixer weights.
   - Ranks all 256 routed MoE experts per layer by differential routing specificity $S_{\ell,e} = p_{\ell,e}^{\text{harm}} - \gamma p_{\ell,e}^{\text{ben}}$ and abliterates **only the top `64/256` experts**, leaving `192/256` (75%) benign/STEM experts bit-identical.
   - Phase 2 v2 Winner (`Trial #21`, warm-started Phase B-only Optuna TPE, `L=[4..36]`, `peak=13`, `K_e=64`, `col_norm`, `biproj=True`, `w=(1.17, 1.06, 0.02, 1.13)`): held-out BF16 test KLD `0.0329`, refusal dual `20.31%` (`TH_ans = 6.25%`, `0.0%` degeneracy), `0.0` parity-gate error (`results/final_v2/phase2_v2/qwen4_abliterate_report.json`).
4. **Surgical Tensor & 3D Expert-Slab Byte-Graft onto Unsloth Dynamic v3.1 (`src/graft_qwen4_ud.py`)**:
   - Forensic sub-block inspection revealed that Unsloth Dynamic v3.1 (`UD-IQ2_M`) optimizes post-quantization superblock `d`/`dmin` scales end-to-end.
   - Because neither GDN-SAPO RL (`90` GDN tensors) nor Variant C Abliteration (`64/256` expert slabs in `ffn_down_exps`) modifies the remaining **87.0–94.0% of Shard-1 weight bytes (up to `95.8%` of active `blk.0..39` weights on `Improved`)**, `src/graft_qwen4_ud.py` stream-grafts **only** the modified tensors and exact 3D expert byte-slabs onto Apache-2.0 `UD-IQ2_M`, stamps clean release KV metadata (`--model-name`, `--quantized-by`, `--repo-url`, `--tags`) while preserving donor `quantize.imatrix.*` / license attribution, shrinks unused NextN/MTP `blk.40` MoE `Q4_K -> Q2_K` (`-180.0 MiB -> 13.880 GiB`), and runs a full SHA-256 cryptographic self-verifier (`verify_graft()`) over every tensor and every individual expert slab.

---

## Publication Figures (`figures/`)

| Figure | Description |
|---|---|
| `figures/fig1_benchmarks_comparison.png` | Canonical 962-prompt OOD benchmark ledger across all 6 core models + 1 `Q8_0+LoRA` teacher (7 total) with 95% Wilson CIs |
| `figures/fig2_quantization_kld_graft_ablation.png` | Core size vs. WikiText-2 KLD & Top-1 Pareto showing Surgical Graft recovery of Dynamic v3.1 |
| `figures/fig3_rlvr_v2_learning_curve.png` | 20-cycle GDN-Only True-SAPO v2 training dynamics & zero-contamination OOD checkpoint curve |
| `figures/fig4_4hc_selective_moe_abliteration.png` | Variant C 4-HC + Selective-MoE (64/256) held-out 2048-tok dual-mode refusal & layer schedule |

![Canonical 962-Prompt OOD Benchmark Comparison](figures/fig1_benchmarks_comparison.png)

![Quantization & Surgical Tensor / 3D Expert-Slab Graft Ablation](figures/fig2_quantization_kld_graft_ablation.png)

![GDN-Only True-SAPO RLVR v2 Training Stability & OOD Checkpoint Selection](figures/fig3_rlvr_v2_learning_curve.png)

![Variant C 4-HC + Selective-MoE Abliteration & 3D Expert-Slab Graft Transfer](figures/fig4_4hc_selective_moe_abliteration.png)

---

## Repository Layout

```text
Qwen4-35B-A3B-GDN-SAPO/
├── src/
│   ├── export_qwen4_lora_gguf.py    # Exact V-head reorder + block-diag 2r GGUF LoRA exporter
│   ├── run_qwen4_gdn_sapo.py        # GDN-only True-SAPO RLVR trainer (CPU-pinned PLE, MIS, DRE)
│   ├── qwen4_rlvr_v2.py             # 100% OOD-clean IF + KodCode + Math datasets & verifiers
│   ├── s3_verifiers.py              # Pure-Python verifiable reward checkers (IF + Math + Code)
│   ├── soup_qwen4_loras.py          # Exact rank-concatenated Model Soup + GGUF export
│   ├── qwen4_abliteration_math.py   # Single-source-of-truth 4-HC + 3D Selective-MoE math
│   ├── run_qwen4_abliterate.py      # Variant C 2-Phase / Warm-Phase-B Optuna TPE + imatrix export
│   ├── local_build_qwen4.py         # <2 GB RAM streaming BF16 merger + CNIF/DP quantizer
│   ├── graft_qwen4_ud.py            # Streaming Surgical Graft + lossless KV restamper + SHA-256 verifier
│   ├── run_p0_full_eval.py          # Canonical 962-prompt GPQA + HumanEval+ + IFBench runner
│   └── run_step2_armor_plate.py     # WikiText-2 KLD + 2048-tok Refusal + 32K NIAH verifier
├── tests/                           # 35 standalone unit tests (0 skips, 0 private paths)
├── results/                         # Complete sanitized JSON benchmark, ablation & paired McNemar summaries
├── scripts/generate_figures.py      # 300-DPI academic figure generator
├── figures/                         # Publication-grade 300-DPI PNG figures (fig1..fig4)
├── hf_cards/                        # Finalized Hugging Face model cards (Improved, Abliterated & LoRA)
├── requirements.txt
└── LICENSE                          # Apache License 2.0
```

---

## Verification & Reproducibility

### 1. Environment & Optional Dependencies

```bash
pip install -r requirements.txt
```

- **BF16 PyTorch loading (`Qwen/Qwen4-35B-A3B`)**: Requires **`transformers>=5.0.0`** (`qwen4_moe`) and `trust_remote_code=True`.
- **Optional BF16 RLVR accelerators & verifiers**: `pyyaml`, `sympy`, [`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention), and Apple [`cut-cross-entropy`](https://github.com/apple/ml-cross-entropy).
- **Full IFBench canonical evaluation (`src/run_p0_full_eval.py`)**: Clone [`allenai/IFBench`](https://github.com/allenai/IFBench) and add it to `PYTHONPATH` so `evaluation_lib` is importable.

### 2. Run Complete Standalone Unit Test Suite (`35/35` PASS, CPU-only, `<40s`)

```bash
pytest -v tests/
```

### 3. Regenerate All 300-DPI Figures from `results/`

```bash
python scripts/generate_figures.py
```

### 4. Surgical Tensor / 3D Expert-Slab Graft onto `UD-IQ2_M`

```bash
# Improved (GDN-only: 90 GDN tensors + blk.40 Q2_K shrink -> 13.880 GiB, 95.8% active bit-identical UD-IQ2_M)
python src/graft_qwen4_ud.py \
  --donor-gguf ./models/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf \
  --source-gguf ./work_qwen4/v2_c10_donor_matched.gguf \
  --out-gguf ./out_qwen4/Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00001-of-00002.gguf \
  --graft-preset gdn_only \
  --ple-q4-shard ./models/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf \
  --model-name Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB \
  --repo-url https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF \
  --tags qwen4,gdn-sapo,rlvr,ud-graft,unsloth-donor \
  --expected-tensor-count 911

# Abliterated (GDN + 2D + exact 64/256 3D expert-slab byte-splicing -> 13.880 GiB, 87.0% bit-identical UD-IQ2_M)
python src/graft_qwen4_ud.py \
  --donor-gguf ./models/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf \
  --source-gguf ./work_qwen4/v2_ablit_donor_matched.gguf \
  --out-gguf ./out_qwen4/Qwen4-35B-A3B-GDN-SAPO-v2-Abliterated-UD-Graft-13.88GiB-00001-of-00002.gguf \
  --graft-preset gdn_and_abliterated \
  --recipe-pt ./work_qwen4/qwen4_abliteration_recipe.pt \
  --ple-q4-shard ./models/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf \
  --model-name Qwen4-35B-A3B-GDN-SAPO-v2-Abliterated-UD-Graft-13.88GiB \
  --repo-url https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  --tags qwen4,gdn-sapo,abliterated,ud-graft,unsloth-donor \
  --expected-tensor-count 911
```

---

## Attribution & License

Released under the **Apache License 2.0** (`LICENSE`). Grateful attribution to:
- **Qwen Team** for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)
- **Unsloth** for [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ2_M` Dynamic v3.1 donor & `PLE-Q4` Shard-2, Apache 2.0)
- **AllenAI** for [`allenai/IF_multi_constraints_upto5`](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5) & `IFBench`
- **KodCode** for [`KodCode/KodCode-Light-RL-10K`](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K)
- **Math & Refusal Evaluation Datasets**: [`DigitalLearningGmbH/MATH-lighteval`](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval), [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k), [`mlabonne/harmful_behaviors`](https://huggingface.co/datasets/mlabonne/harmful_behaviors), and [`mlabonne/harmless_alpaca`](https://huggingface.co/datasets/mlabonne/harmless_alpaca)
- **`llama.cpp`** contributors for native `qwen4exp` & GGUF LoRA runtime support
