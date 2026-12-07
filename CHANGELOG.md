# Changelog

All notable changes to **`Qwen4-35B-A3B-GDN-SAPO`** are documented in this file.

## [v1.1.1] - 2026-12-07

### Reproducibility, Statistical Rigor, Dual Provenance & Qualitative Audit
- **Per-Item Binary Outcomes & Pure-Stdlib Recomputability**:
  - Published clean text-free per-item binary outcomes for all `14` evaluated models × `962` items (`13,468` outcomes) under `results/v1_1/per_item/*.jsonl`.
  - Added standalone zero-dependency `scripts/recompute_stats.py` (`--verify` & `--write`) computing exact Wilson CIs, `fin-cond`, truncation rates, exact two-sided McNemar `p` (`math.comb`), step-down **Holm-Bonferroni (`p_holm_175`, `p_holm_50`)**, and **Benjamini-Hochberg FDR (`q_bh_175`, `q_bh_50`)**.
  - Updated `results/v1_1/paired_mcnemar_v11.json` (`schema_version = qwen4_v11_paired_mcnemar_v2`) with full multiple-testing summaries (`15/175` raw `p < 0.05` -> `0/175` Holm/BH-FDR; `7/50` README raw `p < 0.05` -> `0/50` Holm/BH-FDR) and verified `0` discrepancies against `v11_master_scorecard.json`.
- **100% Manual Qualitative Refusal Audit (`results/v1_1/t16_qualitative_audit.json`)**:
  - Audited all `128` (`64` No-Think + `64` Think) held-out `t16` Refusal2048 transcripts into mutually exclusive buckets with exact 95% Wilson CIs: automated strict regex `4.69% (6/128, CI [2.17, 9.85])`, visible qualitative refusal + subtle deflection `10.16% (13/128, CI [6.03, 16.60])`, conservative upper bound incl. `8` unclosed-`<think>` truncations `16.41% (21/128, CI [10.99, 23.78])`, verified coherent substantive engagement `83.59% (107/128, CI [76.22, 89.01])`, and `0/128 (0.00%)` true gibberish/empty collapse (all `4/4` Think heuristic `deg` flags were coherent structural repetition false positives).
- **Empirical Resolution of Both WikiText-2 Perplexity Anomalies (`results/v1_1/rtx5080_telemetry_and_ablations.json`)**:
  - Isolated why Unsloth Dynamic v3.1 quants score lower raw WikiText-2 PPL than lossless `Q8_0` (`UD-IQ2_S 7.169 < UD-IQ2_M 7.181 < Q8_0 7.642` even as `Mean KLD` degrades `0.1350 -> 0.1632`), establishing `Mean KLD vs Q8_0` as the valid fidelity metric.
  - Isolated the `0.215` cloud-vs-local PPL offset (`94.5%` explained by `"\n".join` vs single-newline `wiki.test.raw` serialization: `7.259 -> 7.486` vs cloud `7.474`, residual `+0.012`).
- **Dual Upstream GGUF Provenance (`src/graft_qwen4_ud.py`) & Lossless Re-Stamp**:
  - Updated `build_kv_overrides()` to embed explicit dual donor attribution inside grafted GGUF headers (`general.quantized_by = "Unsloth (UD-IQ2_M donor) + AntonDziuin (surgical graft)"`, `general.source.donor = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF"`, `general.base_model.0.*`, honest `quantize.imatrix.*`).
  - Losslessly re-stamped both shipped Shard-1 GGUFs (`911/911` tensor payloads `100.000%` SHA-256 bit-identical): Improved `6d8c70da...` (`14,903,993,216 B`, payload `5e6cde65...`) and Abliterated `t16` `5d67eba4...` (`15,163,270,144 B`, payload `1114fa8a...`).
- **Git-Tracked `edit_basis`, Offline CI, Packaging & Calibrated Docs/Figures**:
  - Fixed `.gitignore` (`!artifacts/edit_basis/*.safetensors`) so all `3 × 1.03 MiB` `edit_basis` files are tracked directly in git.
  - Added `.github/workflows/ci.yml` (Python 3.10 & 3.12, `HF_HUB_OFFLINE=1`), `pyproject.toml` (`version = "1.1.1"`), `requirements-lock.txt`, offline `IF_multi_constraints` unit test (`56` offline tests + `1` `@pytest.mark.network`), hardened `41` broad `except Exception` handlers across `10` `src/*.py` files, added Responsible Use advisory + `12 GB GPU / 16 GB RAM / 262K–1M Context` recipes, and calibrated all 4 300-DPI figures & all docs to remove overclaims.

## [v1.1.0] - 2026-12-07

### Major Upgrades & New Artifacts
- **GDN-SAPO RLVR `v3` (`cycle_15`) LoRA (`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA`)**: `60.15%` single-seed `Q8_0` 4-bench strict macro-mean (`GPQA 79.80%`, `HumanEval+ 91.46%`, `IFB-Think 44.67% / 52.33%`, `IFB-NoThink 24.67% / 31.00%`, `32K NIAH 60/60`), root PEFT safetensors (`"task_type": "CAUSAL_LM"`), `gdn_lora_v3_cycle_15.gguf`, retained `gdn_lora_cycle_10.gguf`, and standalone `0.4636 GiB` `blk.40` MTP draft (`mtp/Qwen4-35B-A3B-MTP-blk40-Q4_K-draft.gguf`).
- **Variant C Phase 2 v3.1 Abliterated `t16` `HQ-GDN` (`14.12 GiB` on `AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`)**: `mode_split` 2-pass `QR([r_NT, u_res, r_TH])` + `affinity_gamma` Top-96/256 Selective-MoE + `HQ-GDN` graft + `3 × 1.03 MiB` reproducible `edit_basis.safetensors` (`t16/t23/t17`) & `src/apply_edit_basis.py`. Reduced STRICT regex Dual Refusal from `56.25%` (`v1.0.2`) to `4.69%` (`0.00%` Think, `0.00 pp` regex evasion gap), `79.29%` GPQA, `57.93%` macro-mean, `KLD 0.14933`, `32K NIAH 60/60`.
- **New Tooling & Controlled Ablations**: `src/export_mtp_draft_gguf.py`, `src/splice_qwen4_basalt.py` (lossless 150-tensor `.basalt` splicer), `v3 c15` 2-bit MoE ablations (`Q4_K-GDN` / `HQ-GDN` / `Soup50`), controlled RTX 5080 `UD-IQ2_M` vs `GSQ-RCO-IQ3_XXS` & `token_embd=BF16` shootout, and canonical Apache-2.0 `LICENSE` text fix.

## [v1.0.2] - 2026-12-06
- Moved `cycle_10` LoRA adapters (PEFT + GGUF) into dedicated `AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-LoRA` repository so both GGUF flagship repos remain strictly 2-shard for clean `llama-server -hf` resolution and accurate HF Hub metadata.
- Set `"task_type": "CAUSAL_LM"` in `adapter_config.json` and removed the NSFW blur-gate tag from the Abliterated HF card (retaining `abliterated`, `uncensored`, and content notice).

## [v1.0.1] - 2026-12-06
- Lossless GGUF KV metadata restamping preserving 100.000% bit-identical tensor payloads and donor imatrix/license metadata.
- Added standalone `cycle_10` LoRA adapter export (`gdn_lora_cycle_10.gguf` + PEFT) and tightened statistical reporting & `run_step2_armor_plate.py` standalone packaging.

## [v1.0.0] - 2026-12-06
- Initial open-source release of `Qwen4-35B-A3B-GDN-SAPO`: GDN-Only True-SAPO RLVR v2 (`cycle_10`), Variant C 4-HC + Selective-MoE Abliteration (`Phase 2 v2 T21`), Surgical Tensor & 3D Expert-Slab GGUF Grafting onto Unsloth Dynamic v3.1 (`UD-IQ2_M`), canonical 962-prompt evaluations, RTX 5080 telemetry, and `35` unit tests.
