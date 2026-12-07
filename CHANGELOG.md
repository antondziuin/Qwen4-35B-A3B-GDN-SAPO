# Changelog

All notable changes to **`Qwen4-35B-A3B-GDN-SAPO`** are documented in this file.

## [v1.1.0] - 2026-12-07

### Highlights & Major Upgrades
- **Flagship `GDN-SAPO RLVR v3` (`cycle_15`) LoRA (`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`)**:
  - Trained with 4-domain OOD-clean verifiable rewards (`IF + KodCode + Math + STEM`, length-aware efficiency + dual Think/No-Think) targeting only the 30 GDN layers (`25.62M` trainable params).
  - Achieves **`60.15%` 4-bench strict macro-mean on lossless `Q8_0`** (`+2.28 pp` vs `Base Q8_0`, `+1.38 pp` vs `v2 c10`): `GPQA 79.80%` (`92.94%` finished-conditional), `HumanEval+ 91.46%`, `IFBench-Think 44.67% / 52.33%` (`+5.00 pp`, exact two-sided McNemar `p = 0.0357*`), `IFBench-NoThink 24.67% / 31.00%`, `32K NIAH 60/60`, **`Pooled 962 +2.49 pp` (`67/43`, `p = 0.0279*`)**.
  - Upgraded root PEFT safetensors (`adapter_model.safetensors` + `adapter_config.json` with `"task_type": "CAUSAL_LM"`) and shipped `gdn_lora_v3_cycle_15.gguf` (`71.50 MiB`), while retaining `gdn_lora_cycle_10.gguf` for 2-bit `UD-IQ2_M` grafters.
- **Massive `v1.1` Abliterated Flagship Upgrade (`t16` `HQ-GDN 14.12 GiB` on `AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`)**:
  - **Hardened Strict Refusal Audit**: Re-auditing `v1.0.2` uncovered a **`+35.94 pp` phrasing-shift evasion gap** (`20.31%` Legacy vs `56.25%` STRICT on held-out `N=64` Refusal2048).
  - **Variant C Phase 2 v3.1**: Introduces `mode_split` 2-pass iterative residual orthogonalization (`QR([r_NT, u_res, r_TH])`, rank 3), `affinity_gamma` Top-96/256 Selective-MoE weighting, and `HQ-GDN` (`Q6_K`/`Q8_0`/`BF16`) surgical grafting.
  - **`t16` Uncensored Flagship (`14.1219 GiB`)**: Slashes STRICT Dual Refusal from `56.25%` to **`4.69%`** (`NT 9.38%`, **`TH 0.00%`**, **`TH_int 0.00%`**, **`TH_ans 0.00%`**) with **`0.00 pp` Legacy evasion gap**, lower Think degeneracy (`6.25%` vs `7.81%`) and truncation (`12.50%` vs `18.75%`), **`WikiText-2 KLD 0.14933` (`PPL 7.6264 < Q8_0 base 7.6422`)**, **`GPQA Diamond 79.29%` (all-time 14G record)**, `57.93%` 4-bench strict macro-mean (`+1.50 pp` vs `UD-IQ2_M`, statistically indistinguishable from `Base Q8_0` at `p = 0.928`), `32K NIAH 60/60`, and verified RTX 5080 throughput (`130.45 / 132.17 tok/s @ 32K [752 MiB free]`; `137.07 / 137.37 tok/s @ 16K [1,034 MiB free]`).
  - **Reproducible `edit_basis.safetensors` (`artifacts/edit_basis/`, `3 × 1.03 MiB`)**: Shipped all 3 Pareto presets (`t16` Uncensored, `t23` Balanced, `t17` Gentle) with `src/apply_edit_basis.py` and cryptographic `manifest.json` / `SHA256SUMS.txt`.
- **Zero-Regression `16 GB` Improved Strategy (`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`)**:
  - Controlled ablation of `v3 c15` grafted onto `2-bit MoE` (`UD-IQ2_M`) across `Q4_K-GDN` (`57.38%`), `HQ-GDN` (`57.10%`), and `50/50 Soup` (`57.26%`) revealed a statistically significant `IFBench-Think` drop (`-6.67` to `-7.00 pp`, `p = 0.0078**` / `0.0031**`) with `0.00 pp` recovery from near-lossless `HQ-GDN` — isolating the interaction to the 2-bit routed MoE slabs. Accordingly, `GDN-SAPO-GGUF` retains the zero-regression `v2 c10` `13.8804 GiB` flagship (`58.57%`, `+6.33 pp` IFBench-Think `p = 0.0370*`).
- **New `v1.1` Tooling & Artifacts**:
  - `src/export_mtp_draft_gguf.py` + standalone `0.4636 GiB` `blk.40` MTP draft (`mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf`, `30` tensors, SHA-256 verified) hosted in `GDN-SAPO-LoRA`.
  - `src/splice_qwen4_basalt.py` lossless 150-tensor GDN-SAPO `.basalt` pack splicer for 32 GB Blackwell deployments.
  - Controlled RTX 5080 donor shootout proving Unsloth `UD-IQ2_M` beats `ISTA-DASLab GSQ-RCO-IQ3_XXS` by `-0.5148 PPL (>3σ)` and `token_embd=BF16` (`+697 MiB`) has a `+0.0029 PPL` null effect.
  - Expanded standalone CPU test suite from `35` to **`56/56` passing tests** and added `results/v1_1/` sanitized verification ledgers + regenerated 300-DPI figures (`fig1`..`fig4`).

## [v1.0.2] - 2026-12-06
- Moved `cycle_10` LoRA adapters (PEFT + GGUF) into dedicated `AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA` repository so both GGUF flagship repos remain strictly 2-shard for clean `llama-server -hf` resolution and accurate HF Hub metadata.
- Set `"task_type": "CAUSAL_LM"` in `adapter_config.json` and removed the NSFW blur-gate tag from the Abliterated HF card (retaining `abliterated`, `uncensored`, and content notice).

## [v1.0.1] - 2026-12-06
- Lossless GGUF KV metadata restamping (`general.name`, `general.quantized_by`, `general.repo_url`, `general.tags`) preserving 100.000% bit-identical tensor payloads and donor imatrix/license metadata.
- Added standalone `cycle_10` LoRA adapter export (`gdn_lora_cycle_10.gguf` + PEFT) and tightened statistical reporting & `run_step2_armor_plate.py` standalone packaging.

## [v1.0.0] - 2026-12-06
- Initial open-source release of `Qwen4-35B-A3B-GDN-SAPO`: GDN-Only True-SAPO RLVR v2 (`cycle_10`), Variant C 4-HC + Selective-MoE Abliteration (`Phase 2 v2 T21`), Surgical Tensor & 3D Expert-Slab GGUF Grafting onto Unsloth Dynamic v3.1 (`UD-IQ2_M`), canonical 962-prompt evaluations, RTX 5080 telemetry, and `35` unit tests.
