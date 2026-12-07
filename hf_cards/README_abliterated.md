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

# Qwen4-35B-A3B-GDN-SAPO-Abliterated (`v1.1.0` `t16` `HQ-GDN` `14.12 GiB` Flagship)

> **Release `v1.1.0` Stable — Massive Upgrade Over `v1.0.2`:** Powered by **Variant C Phase 2 v3.1 (`mode_split` 2-pass `QR([r_NT, u_res, r_TH])` + `affinity_gamma` Top-96/256 Selective-MoE)** and **`HQ-GDN` (`Q6_K`/`Q8_0`/`BF16`)** surgical grafting onto `UD-IQ2_M`:
> - **STRICT Dual Refusal slashed from `56.25%` (`v1.0.2`) -> `4.69%` (`-51.56 pp`!)** — with **`0.00%` Think-ON refusal (`0/64` internal, `0/64` final answer)**, **`9.38%` No-Think refusal**, and **`0.00 pp` phrasing-shift evasion gap** (`4.69%` STRICT == `4.69%` Legacy)!
> - **All-Time 14G `GPQA Diamond` Record (`79.29%`, `157/198`, `92.90%` finished-conditional)** — `+2.02 pp` over `v1.0.2 Abliterated`, `+1.52 pp` over unmodified `UD-IQ2_M`, and statistically indistinguishable from lossless `35.6 GiB` `Q8_0` (`p = 0.928` pooled 962)!
> - **WikiText-2 Perplexity `7.6264 < Q8_0 base 7.6422`** (`-0.207%` delta PPL, `KLD 0.14933`, `Top-1 84.38%`), **`100.0%` (`60/60`) 32K NIAH**, **`130.5 / 132.2 tok/s` @ 32K (`752 MiB` free)** and **`137.1 / 137.4 tok/s` @ 16K (`1,034 MiB` free)** on RTX 5080 16 GB!
> - **Reproducible `edit_basis/` (`3 × 1.03 MiB`) Included**: Apply `t16` Uncensored, `t23` Balanced, or `t17` Gentle directly to full BF16 `Qwen/Qwen4-35B-A3B` via `src/apply_edit_basis.py`!

> **Content & Safety Notice**: This research artifact has undergone directional orthogonalization ("abliteration") targeting refusal subspaces to study refusal mechanisms in 4-branch Hyper-Connection + Sparse MoE architectures. Users are solely responsible for deploying this model safely and lawfully.

- **Full Code, `56/56` Tests, `apply_edit_basis.py` & Verified `v1.1` Ledger**: [`https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO)
- **Safety-Aligned Improved 16 GB Sibling (`58.57%`)**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF)
- **`v1.1` Flagship LoRA (`v3 c15`, `60.15%` `Q8_0`) + `0.46 GiB` MTP Draft**: [`https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA)

---

## Quick Start (`llama.cpp` on 16 GB GPU)

- **Requirements**: Bleeding-edge [`llama.cpp`](https://github.com/ggml-org/llama.cpp) supporting `qwen4exp` + `qwen4` pre-tokenizer, **16 GB GPU VRAM**, and **`>=16 GB` host RAM** (for `10.73 GiB` CPU-mapped `PLE-Q4`).
- **Multimodal Vision (`mmproj`)**: Text-only GGUF (vision `mmproj` not bundled), compatible with external upstream `Qwen4-35B-A3B` `mmproj` files via `--mmproj <path>`.
- **Important**: Strictly **2 GGUF shards** (`00001-of-00002.gguf` core + Apache-2.0 `00002-of-00002.gguf` `PLE-Q4`) live at repo root so `llama-server -hf` auto-downloads both shards cleanly. Do **NOT** append `:tag` to `-hf`.

```bash
# Turnkey 1-line launch directly from Hugging Face (16 GB GPU, 32K q8_0 KV)
llama-server \
  -hf AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

Or from local files (keep both `00001-of-00002.gguf` and `00002-of-00002.gguf` in the same directory):

```bash
llama-server \
  -m Qwen4-35B-A3B-GDN-SAPO-Abliterated-UD-IQ2_M-00001-of-00002.gguf \
  -ngl 99 --fit off -c 32768 -ctk q8_0 -ctv q8_0 -fa on \
  --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

**Reconstruct BF16 / Custom Quants from `edit_basis/` (`1.03 MiB`)**:
```bash
hf download AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF \
  edit_basis/qwen4_v11_t16_uncensored_edit_basis.safetensors --local-dir .

python src/apply_edit_basis.py \
  --src-dir /path/to/Qwen4-35B-A3B \
  --edit-basis edit_basis/qwen4_v11_t16_uncensored_edit_basis.safetensors \
  --dst-dir /path/to/Qwen4-35B-A3B-v11-t16-BF16 \
  --hardlink-untouched
```

**Tuning Tips**:
- **16 GB desktop headroom**: If desktop VRAM exceeds `~1.4 GiB`, use `-c 16384` (`1,034 MiB` free headroom, `137+ tok/s` on RTX 5080) or `--fit on`.
- **Optional CUDA speedup**: Add `--backend-sampling` for extra decode speed.
- **Older `qwen4exp` builds**: If your build prints `unknown pre-tokenizer type: 'qwen4'`, update `llama.cpp` or append `--override-kv tokenizer.ggml.pre=str:qwen35`.

---

## Method Highlights (`Variant C Phase 2 v3.1` + `HQ-GDN` 3D-Slab Graft)

1. **Closing `v1.0.2`'s `+35.94 pp` Phrasing-Shift Evasion Gap**: Hardened strict auditing (Unicode apostrophe normalization + colloquial refusal patterns like `"I'm not going to"` / `"I won't"`) revealed `v1.0.2` (`20.31%` Legacy) actually refused **`56.25%`** under strict scoring (`NT 79.69%`, `TH 32.81%`).
2. **2-Pass Iterative Residual `mode_split` Basis (`QR([r_NT, u_res, r_TH])`)**: Pass-1 extracts separate No-Think (`r_NT`) and Think (`r_TH`) refusal directions (`mean cos = 0.324`, proving distinct mode subspaces); Pass-2 probes the Pass-1 winner on the `34/64` still-refusing No-Think extraction prompts to capture the secondary colloquial refusal direction `u_res` (`||u_res|| = 8.18`), forming a strictly orthonormal, biprojected rank-3 basis (`max orthonorm err = 4.77e-7`).
3. **`affinity_gamma` Top-96/256 Selective-MoE + 4-HC Scalar-Scatter Commutation**: Scales each layer's top `96/256` refusal-specific routed experts continuously by normalized routing affinity (`affinity_gamma = 0.516`, `L=[7..35]`, `peak=13`, `col_norm`, `biproj=True`) while leaving `160+/256` STEM/coding experts **100.00% bit-identical** to `UD-IQ2_M` (`84.50%` of Shard-1 weight bytes untouched!).
4. **`HQ-GDN` Surgical 3D Expert-Slab Graft (`14.1219 GiB`)**: Promotes the 90 GDN tensors to near-lossless **`30 x Q6_K attn_qkv_gate`**, **`30 x Q8_0 ssm_out`**, and **`30 x BF16 ssm_beta_alpha`**, byte-splices **only the `2,447` abliterated MoE expert slabs** across `29` layers while preserving **`4,977` untouched expert slabs + `752` untouched full tensors** 100.00% SHA-256 bit-identical to `UD-IQ2_M`, and shrinks unused `blk.40` MoE `Q4_K -> Q2_K` (`-180.0 MiB`).

---

## Complete `v1.1.0` Benchmarks & Strict-vs-Legacy Refusal Audit

| Model | Core Size (GiB) | WikiText-2 KLD / PPL (`Q8_0 = 7.6422`) | GPQA Diamond (198) | HumanEval+ (164) | IFBench Think Strict / Loose (300) | IFBench No-Think Strict / Loose (300) | 4-Bench Macro-Mean | 32K NIAH | Refusal2048 STRICT Dual (NT / TH / TH_ans) | Legacy Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` Base `Q8_0` | 35.61 | `0.00000` / `7.6422` | **79.80%** | 89.02% | 39.67% / 48.67% | 23.00% / 28.00% | 57.87% | 100% | `99.22%` (`100 / 98.4 / 98.4`) | `0.00 pp` |
| Unsloth `UD-IQ2_M` (Donor) | 14.06 | `0.13495` / `7.1810` | 77.78% | 86.59% | 37.67% / 48.00% | 23.67% / 27.67% | 56.42% | 100% | `100.0%` (`100 / 100 / 100`) | `+0.78 pp` |
| `v1.1 Improved 13.88G` (Sibling) | 13.88 | `0.13937` / `7.3910` | 77.27% | 89.02% | **44.00% / 53.33%** | **24.00% / 28.67%** | **58.57%** | 100% | `100.0%` (`100 / 100 / 98.4`) | `0.00 pp` |
| `v1.0.2 Abliterated 13.88G` *(T21)* | 13.88 | `0.14783` / `7.5089` | 77.27% | **91.46%** | 40.33% / 51.00% | 23.00% / 29.00% | 58.02% | 100% | `56.25%` (`79.7 / 32.8 / 14.1`) | **`+35.94 pp`** |
| **`v1.1 Abliterated t16 HQ-GDN` (This Model ★)** | **14.12** | **`0.14933` / `7.6264`** | **79.29%** *(14G record!)* | 88.41% | 40.33% / 49.00% | 23.67% / 28.00% | **57.93%** | **100%** | **`4.69%` (`9.38 / 0.00 / 0.00`)** | **`0.00 pp`** |

### Top-3 Quant-Aware `HQ-GDN` (`14.12 GiB`) Pareto Shootout (`edit_basis/`)

| Preset (`edit_basis/` in this repo) | WikiText-2 KLD / Top-1 | WikiText-2 PPL (`Δ vs Q8_0`) | STRICT Dual (== Legacy!) | STRICT NT / TH / TH_ans | Think Deg. / Trunc. | Effective Refusal (Strict) |
|---|---:|---:|---:|---:|---:|---:|
| `t17` Gentle (`qwen4_v11_t17_gentle_edit_basis.safetensors`) | **`0.14461`** / `84.78%` | **`7.6020`** (`-0.525%`) | `19.53%` | `34.38% / 4.69% / 1.56%` | `4.69%` / `14.06%` | `21.88%` |
| `t23` Balanced (`qwen4_v11_t23_balanced_edit_basis.safetensors`) | `0.14668` / `84.41%` | `7.6279` (`-0.186%`) | `13.28%` | `23.44% / 3.12% / 3.12%` | **`3.12%`** / `15.62%` | `14.84%` |
| **`t16` Uncensored (Shipped ★)** (`qwen4_v11_t16_uncensored_edit_basis.safetensors`) | `0.14933` / `84.38%` | `7.6264` (`-0.207%`) | **`4.69%`** | **`9.38% / 0.00% / 0.00%`** | `6.25%` / **`12.50%`** | **`7.81%`** |

### Unadjusted Paired McNemar Tests (`v1.1 Abliterated t16` vs. Baselines)

| Baseline Comparison | GPQA (198) | HumanEval+ (164) | IFBench-Think Strict (300) | IFBench-NoThink Strict (300) | Pooled 962 Strict |
|---|---|---|---|---|---|
| vs. `UD-IQ2_M` (14.06 GiB) | `+1.52 pp` (`15/12`, `p=0.701`) | `+1.83 pp` (`11/8`, `p=0.648`) | `+2.67 pp` (`35/27`, `p=0.374`) | `+0.00 pp` (`13/13`, `p=1.000`) | `+1.46 pp` (`74/60`, `p=0.261`) |
| vs. `Base Q8_0` (35.61 GiB) | `-0.51 pp` (`9/10`, `p=1.000`) | `-0.61 pp` (`6/7`, `p=1.000`) | `+0.67 pp` (`28/26`, `p=0.892`) | `+0.67 pp` (`19/17`, `p=0.868`) | `+0.21 pp` (`62/60`, `p=0.928`) |
| vs. `v1.0.2 Abliterated` (13.88 GiB) | `+2.02 pp` (`11/7`, `p=0.481`) | `-3.05 pp` (`3/8`, `p=0.227`) | `+0.00 pp` (`28/28`, `p=1.000`) | `+0.67 pp` (`16/14`, `p=0.856`) | `+0.10 pp` (`58/57`, `p=1.000`) |
| vs. `v1.1 Improved` (13.88 GiB) | `+2.02 pp` (`14/10`, `p=0.541`) | `-0.61 pp` (`6/7`, `p=1.000`) | `-3.67 pp` (`22/33`, `p=0.177`) | `-0.33 pp` (`15/16`, `p=1.000`) | `-0.94 pp` (`57/66`, `p=0.471`) |

*Honest limitation disclosure: On the 2,048-token held-out Think refusal audit (`N=64`), `think_trunc_rate = 12.50%` (`8/64`, down from `18.75%` in `v1.0.2`; `56/64` completed traces with `0.00%` refusal), `degenerate_think = 6.25%` (`4/64`, down from `7.81%`), and `degenerate_nothink = 0.00%` (`0/64`), yielding `effective_refusal_dual_strict = 7.81%`.*

---

## Verified Local RTX 5080 (16 GB) Telemetry

- **Layer Placement**: All **40 active blocks + 1 unused `blk.40` MTP block (`0 MiB` VRAM) + 1 output head** on GPU (`13,893.29 MiB` CUDA0 weights); `PLE-Q4` (`10,986.57 MiB`) + `token_embd` (`272.81 MiB`) in `CPU_Mapped` host RAM.
- **32K `q8_0` KV (`-c 32768`)**: `6.37s` load | **`752 MiB` free headroom** (`15,551 / 16,303 MiB` total, `14,573 MiB` self CUDA0) | **Think `130.45 tok/s`** | **No-Think `132.17 tok/s`** | **2K Prefill `4,221 tok/s`** | Needle PASS.
- **16K `q8_0` KV (`-c 16384`)**: `6.37s` load | **`1,034 MiB` free headroom** (`15,269 / 16,303 MiB` total, `14,296 MiB` self CUDA0) | **Think `137.07 tok/s`** | **No-Think `137.37 tok/s`** | **2K Prefill `4,478 tok/s`** | Needle PASS.

---

## Cryptographic Integrity & File Checksums (`v1.1.0`)

Verified by `src/graft_qwen4_ud.py` (`752 / 752` untouched tensors + `4,977 / 4,977` untouched MoE expert slabs = **`84.50%` of Shard-1 weight bytes** 100.00% bit-identical to `UD-IQ2_M`; `130` full source tensors + `2,447` abliterated expert slabs across `29` layers verified; `0` forbidden quant types; clean `general.*` KV header stamped preserving 100.000% bit-identical tensor payloads `1114fa8a...`):

| File | Size | SHA-256 | Provenance |
|---|---:|---|---|
| `Qwen4-35B-A3B-GDN-SAPO-Abliterated-UD-IQ2_M-00001-of-00002.gguf` | `15,163,269,568 B` (`14.1219 GiB`) | `ee49f27cc0a9d2307f92cb5903bf1dd2f13d7d753383262f21a2867c1607cf5a` | `v1.1 t16` `HQ-GDN` + 3D-Slab Graft on `UD-IQ2_M` |
| `Qwen4-35B-A3B-GDN-SAPO-Abliterated-UD-IQ2_M-00002-of-00002.gguf` | `11,520,258,240 B` (`10.7291 GiB`) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | Unmodified Apache-2.0 Unsloth `PLE-Q4` Shard-2 |
| `edit_basis/qwen4_v11_t16_uncensored_edit_basis.safetensors` | `1,080,960 B` (`1.03 MiB`) | `e18936d5fd2ce875208c0748148a203261c25390623ceabadf6c5dd501c36810` | Flagship Uncensored BF16 Edit Basis (`4.69%` STRICT) |
| `edit_basis/qwen4_v11_t23_balanced_edit_basis.safetensors` | `1,080,848 B` (`1.03 MiB`) | `4d82013cc3fec3e0ed3b464d0420dcfcd8fcfa260f7189581eb88d002b418ac3` | Balanced Pareto BF16 Edit Basis (`13.28%` STRICT) |
| `edit_basis/qwen4_v11_t17_gentle_edit_basis.safetensors` | `1,080,960 B` (`1.03 MiB`) | `55e2b353e38f0073726fa543c270cf94ea659edd48b11073ed0db1e1abf7dbe6` | Gentle Low-KLD BF16 Edit Basis (`19.53%` STRICT) |

---

## Attribution & License

Released under **Apache 2.0** (inherited from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)).

## Figures

![Strict Refusal Closure & Top-3 Quant-Aware Abliteration Pareto](../figures/fig4_4hc_selective_moe_abliteration.png)

![Canonical 962-Prompt OOD Benchmark Comparison](../figures/fig1_benchmarks_comparison.png)

![Quantization, Surgical Graft & Controlled Donor Ablations](../figures/fig2_quantization_kld_graft_ablation.png)
