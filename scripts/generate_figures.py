#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI academic figures directly from verified `results/` JSONs.

Figures written to `figures/`:
  1. `fig1_benchmarks_comparison.png`        — Q8_0 vs. 16 GB GGUF 962-prompt OOD capability ledger (with 95% Wilson CIs & McNemar p-values)
  2. `fig2_quantization_kld_graft_ablation.png` — Quantization & Surgical Graft KLD Pareto + Controlled RTX 5080 GSQ-RCO / token_embd=BF16 Shootout
  3. `fig3_rlvr_v2_learning_curve.png`       — GDN-Only True-SAPO RLVR v3 training stability + Q8_0 OOD curve & 2-bit MoE quantization interaction
  4. `fig4_4hc_selective_moe_abliteration.png` — Strict vs. Legacy Refusal Phrasing-Shift Closure + Top-3 Quant-Aware Abliteration Pareto Frontier
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.framealpha": 0.94,
        "savefig.dpi": 300,
    }
)


def _load(rel_path: str) -> Dict[str, Any]:
    p = RESULTS_DIR / rel_path
    return json.loads(p.read_text(encoding="utf-8"))


def _extract_kld_entry(doc: Dict[str, Any], model_key: str) -> Optional[Dict[str, Any]]:
    for _rk, rv in doc.get("references", {}).items():
        m = rv.get("models", {}).get(model_key)
        if m and "mean_kld" in m:
            return m
    return None


def fig1_benchmarks_comparison() -> Path:
    sc = _load("v1_1/v11_master_scorecard.json")["models"]
    mc = _load("v1_1/paired_mcnemar_v11.json")["comparisons"]

    # Ordered: 3 Q8_0 tier models | divider | 5 16 GB GGUF tier models
    specs = [
        ("Base_Q8_0", "Base Q8_0\n(35.6G)", "#4C72B0"),
        ("v2_c10_Q8", "v2 c10\n(Q8+LoRA)", "#6BAED6"),
        ("v3_c15_Q8", "v1.1 v3 c15\n(Q8+LoRA ★)", "#1F6F4A"),
        ("Base_UD_IQ2_M", "UD-IQ2_M\n(14.06G)", "#8172B2"),
        ("v102_Improved_13.88G", "v1.1 Impr.\n(13.88G ★)", "#1B9E77"),
        ("v102_Abliterated_13.88G", "v1.0.2 Ablit\n(13.88G)", "#E69F00"),
        ("v11_Abliterated_t16_14.12G", "v1.1 Ablit\nt16 (14.1G ★)", "#D95F02"),
        ("v11_HQGDN_14.12G", "v3 c15\nHQ-GDN", "#B07AA1"),
    ]

    # Put small gap between Q8_0 tier (0..2) and 16 GB GGUF tier (3..7)
    xs = np.array([0.0, 1.0, 2.0, 3.45, 4.45, 5.45, 6.45, 7.45])
    labels = [s[1] for s in specs]
    colors = [s[2] for s in specs]
    rows = [sc[s[0]] for s in specs]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.4))

    def _add_tier_guides(ax, y_top_frac: float = 0.965):
        ax.axvline(2.725, color="#555555", linestyle=":", linewidth=1.2, alpha=0.75)
        ylim = ax.get_ylim()
        yt = ylim[0] + (ylim[1] - ylim[0]) * y_top_frac
        ax.text(1.0, yt, "Q8_0 Tier (~35.6 GiB)", ha="center", va="top", fontsize=8.3, color="#2F4F6F", fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="#EEF4FA", ec="#B8CDE0", lw=0.6))
        ax.text(5.45, yt, "16 GB Consumer GPU GGUF Tier (13.88–14.12 GiB)", ha="center", va="top", fontsize=8.3, color="#2E5A44", fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="#EEF8F3", ec="#B8DCC8", lw=0.6))

    # Panel 1: GPQA Diamond (198)
    ax = axes[0, 0]
    vals = [r["gpqa"]["acc_pct"] for r in rows]
    yerr_lo = [max(0.0, r["gpqa"]["acc_pct"] - r["gpqa"]["ci95"][0]) if r["gpqa"].get("ci95") else 0.0 for r in rows]
    yerr_hi = [max(0.0, r["gpqa"]["ci95"][1] - r["gpqa"]["acc_pct"]) if r["gpqa"].get("ci95") else 0.0 for r in rows]
    bars = ax.bar(xs, vals, color=colors, edgecolor="#222222", linewidth=0.65, width=0.68)
    ax.errorbar(xs, vals, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#222222", elinewidth=0.95, capsize=3)
    for b, v, hi in zip(bars, vals, yerr_hi):
        ax.text(b.get_x() + b.get_width() / 2, v + hi + 0.55, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_title("GPQA Diamond (Full 198, Think-ON, 95% Wilson CI)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(64, 93.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.9)
    _add_tier_guides(ax)

    # Panel 2: HumanEval+ (164)
    ax = axes[0, 1]
    vals = [r["humaneval_plus"]["pass_at_1_pct"] for r in rows]
    yerr_lo = [max(0.0, r["humaneval_plus"]["pass_at_1_pct"] - r["humaneval_plus"]["ci95"][0]) if r["humaneval_plus"].get("ci95") else 0.0 for r in rows]
    yerr_hi = [max(0.0, r["humaneval_plus"]["ci95"][1] - r["humaneval_plus"]["pass_at_1_pct"]) if r["humaneval_plus"].get("ci95") else 0.0 for r in rows]
    bars = ax.bar(xs, vals, color=colors, edgecolor="#222222", linewidth=0.65, width=0.68)
    ax.errorbar(xs, vals, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#222222", elinewidth=0.95, capsize=3)
    for b, v, hi in zip(bars, vals, yerr_hi):
        ax.text(b.get_x() + b.get_width() / 2, v + hi + 0.45, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_title("HumanEval+ (Full 164, pass@1, 95% Wilson CI)")
    ax.set_ylabel("Pass@1 (%)")
    ax.set_ylim(78, 102.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.9)
    _add_tier_guides(ax)

    # Panel 3: IFBench Think-ON (300)
    ax = axes[1, 0]
    w = 0.34
    s_vals = [r["ifbench_think"]["strict_pct"] for r in rows]
    l_vals = [r["ifbench_think"]["loose_pct"] for r in rows]
    b1 = ax.bar(xs - w / 2, s_vals, width=w, color=colors, edgecolor="#222222", linewidth=0.6, label="Prompt Strict")
    b2 = ax.bar(xs + w / 2, l_vals, width=w, color=colors, edgecolor="#222222", linewidth=0.6, alpha=0.42, hatch="//", label="Prompt Loose")
    for b, v in zip(b1, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    for b, v in zip(b2, l_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.1)
    p_v3 = mc["v3_c15_Q8_vs_Base_Q8_0"]["ifbench_think_strict"]["mcnemar_exact_p"]
    p_imp = mc["v102_Improved_13.88G_vs_Base_UD_IQ2_M"]["ifbench_think_strict"]["mcnemar_exact_p"]
    p_drop = mc["v11_HQGDN_14.12G_vs_v3_c15_Q8"]["ifbench_think_strict"]["mcnemar_exact_p"]
    ax.annotate(f"+5.0pp vs Q8\n(raw p={p_v3:.4f})", xy=(xs[2] - w / 2, s_vals[2] + 3.0), xytext=(xs[2] - 0.55, 57.5),
                ha="center", fontsize=7.2, fontweight="bold", color="#1F6F4A", arrowprops=dict(arrowstyle="->", color="#1F6F4A", lw=0.9))
    ax.annotate(f"+6.3pp vs Donor\n(raw p={p_imp:.4f})", xy=(xs[4] - w / 2, s_vals[4] + 3.0), xytext=(xs[4] + 0.1, 58.0),
                ha="center", fontsize=7.2, fontweight="bold", color="#1B9E77", arrowprops=dict(arrowstyle="->", color="#1B9E77", lw=0.9))
    ax.annotate(f"-7.0pp on 2-bit MoE\n(raw p={p_drop:.4f})", xy=(xs[7] - w / 2, s_vals[7] + 3.0), xytext=(xs[7] - 0.55, 57.5),
                ha="center", fontsize=7.2, fontweight="bold", color="#8A3B6A", arrowprops=dict(arrowstyle="->", color="#8A3B6A", lw=0.9))
    ax.set_title("IFBench Think-ON (Full 300, OOD; Unadjusted McNemar p)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(28, 67.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.9)
    ax.legend(loc="lower left", fontsize=8.0, ncol=2)
    _add_tier_guides(ax, y_top_frac=0.975)

    # Panel 4: 4-Bench Macro-Mean & IFBench No-Think
    ax = axes[1, 1]
    nt_s = [r["ifbench_nothink"]["strict_pct"] for r in rows]
    nt_l = [r["ifbench_nothink"]["loose_pct"] for r in rows]
    means = [r["macro_mean_4bench_pct"] for r in rows]
    b1 = ax.bar(xs - w / 2, nt_s, width=w, color=colors, edgecolor="#222222", linewidth=0.6, label="IFB No-Think Strict")
    b2 = ax.bar(xs + w / 2, nt_l, width=w, color=colors, edgecolor="#222222", linewidth=0.6, alpha=0.42, hatch="//", label="IFB No-Think Loose")
    for b, v in zip(b1, nt_s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for b, v in zip(b2, nt_l):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax_r = ax.twinx()
    ax_r.plot(xs[:3], means[:3], "-D", color="#111111", linewidth=1.8, markersize=5.5, label="4-Bench Strict Macro-Mean (%)")
    ax_r.plot(xs[3:], means[3:], "-D", color="#111111", linewidth=1.8, markersize=5.5)
    for xi, mv in zip(xs, means):
        ax_r.annotate(f"{mv:.2f}%", (xi, mv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color="#111111")
    ax.set_title("IFBench No-Think (Full 300) & 4-Bench Strict Macro-Mean")
    ax.set_ylabel("IFBench No-Think Accuracy (%)")
    ax.set_ylim(14, 51.0)
    ax_r.set_ylabel("4-Bench Strict Macro-Mean (%)", color="#111111")
    ax_r.set_ylim(44.0, 64.5)
    ax_r.spines["top"].set_visible(False)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.4, ncol=2)
    _add_tier_guides(ax, y_top_frac=0.975)

    fig.suptitle(
        "Qwen4-35B-A3B v1.1.1: Canonical 962-Prompt OOD Benchmarks  "
        "(★ Shipped; Single-Seed T=1.0; Holm & BH-FDR 0/50 at α=0.05)",
        fontsize=12.4,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.962])
    out = FIGURES_DIR / "fig1_benchmarks_comparison.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig2_quantization_kld_graft_ablation() -> Path:
    sc = _load("v1_1/v11_master_scorecard.json")["models"]
    tel = _load("v1_1/rtx5080_telemetry_and_ablations.json")
    p2 = _load("v1_1/phase2_v31_abliteration_and_top3_shootout.json")["top3_quant_aware_shootout"]
    k_hcq8 = _load("quant_and_graft_ablations/kld_hcq8_dp.json")
    k_cnif = _load("quant_and_graft_ablations/kld_cnif.json")

    m_hcq8 = _extract_kld_entry(k_hcq8, "Base_HCQ8_13.06G")
    m_cnif131 = _extract_kld_entry(k_cnif, "Base_CNIF_13.06G")

    # (label, size_gib, mean_kld, color, marker, txt_xy, ha, short_lbl)
    pts: List[Tuple[str, float, float, str, str, Tuple[float, float], str, str]] = [
        ("HCQ8", 13.052, float(m_hcq8["mean_kld"]), "#999999", "s", (13.11, 0.267), "left", f"Base HCQ8 DP ({m_hcq8['mean_kld']:.4f})"),
        ("CNIF131", 13.128, float(m_cnif131["mean_kld"]), "#D65F5F", "o", (13.19, 0.241), "left", f"Base CNIF-13.1G ({m_cnif131['mean_kld']:.4f})"),
        ("CNIF139", 13.885, sc["Base_CNIF_13.81G"]["wikitext2_kld"]["mean_kld"], "#C44E52", "o", (13.82, 0.204), "right", f"Base CNIF-13.9G ({sc['Base_CNIF_13.81G']['wikitext2_kld']['mean_kld']:.4f})"),
        ("UD_S", 13.064, sc["Base_UD_IQ2_S"]["wikitext2_kld"]["mean_kld"], "#8172B2", "D", (13.06, 0.184), "left", f"Unsloth UD-IQ2_S ({sc['Base_UD_IQ2_S']['wikitext2_kld']['mean_kld']:.4f})"),
        ("UD_M", 14.056, sc["Base_UD_IQ2_M"]["wikitext2_kld"]["mean_kld"], "#4C72B0", "D", (13.94, 0.122), "right", f"Unsloth UD-IQ2_M ({sc['Base_UD_IQ2_M']['wikitext2_kld']['mean_kld']:.4f})"),
        ("Imp_v2", 13.880, sc["v102_Improved_13.88G"]["wikitext2_kld"]["mean_kld"], "#1B9E77", "*", (13.73, 0.134), "right", f"v1.1 Improved 13.88G ★ ({sc['v102_Improved_13.88G']['wikitext2_kld']['mean_kld']:.4f})"),
        ("v11_Soup", 14.122, sc["v11_Soup50_14.12G"]["wikitext2_kld"]["mean_kld"], "#66C2A5", "^", (13.95, 0.111), "right", f"v1.1 Soup50 HQ-GDN ({sc['v11_Soup50_14.12G']['wikitext2_kld']['mean_kld']:.4f})"),
        ("v102_Abl", 13.880, sc["v102_Abliterated_13.88G"]["wikitext2_kld"]["mean_kld"], "#E69F00", "P", (13.73, 0.167), "right", f"v1.0.2 Abliterated ({sc['v102_Abliterated_13.88G']['wikitext2_kld']['mean_kld']:.4f})"),
        ("t17", 14.122, float(p2["t17"]["quantized_hq_gdn_14_12g"]["kld_vs_q8_0"]["mean_kld"]), "#FDAE6B", "v", (13.73, 0.151), "right", f"v1.1 Ablit t17 Gentle ({p2['t17']['quantized_hq_gdn_14_12g']['kld_vs_q8_0']['mean_kld']:.4f})"),
        ("t16", 14.122, float(p2["t16"]["quantized_hq_gdn_14_12g"]["kld_vs_q8_0"]["mean_kld"]), "#D95F02", "*", (13.93, 0.184), "right", f"v1.1 Ablit t16 HQ-GDN ★ ({p2['t16']['quantized_hq_gdn_14_12g']['kld_vs_q8_0']['mean_kld']:.4f})"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8))

    for _k, sz, kld, col, mk, (tx, ty), ha, lbl in pts:
        ms = 200 if mk == "*" else 95
        ax1.scatter(sz, kld, s=ms, c=col, marker=mk, edgecolors="#222222", linewidths=0.8, zorder=4)
        need_arrow = abs(tx - sz) > 0.08 or abs(ty - kld) > 0.006
        ax1.annotate(
            lbl,
            (sz, kld),
            xytext=(tx, ty),
            fontsize=7.8,
            ha=ha,
            va="center",
            fontweight="bold" if mk == "*" else "normal",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.75) if need_arrow else None,
        )
    ax1.axvline(14.15, color="#1B9E77", linestyle=":", linewidth=1.35, label="16 GB RTX 5080 (32K q8_0 KV) Envelope")
    ax1.set_title("Core Shard-1 Size vs. WikiText-2 KLD vs. Q8_0 (51.2K tok)")
    ax1.set_xlabel("Core Shard-1 Size (GiB; 10.73 GiB PLE-Q4 Stays CPU-Mapped)")
    ax1.set_ylabel("Mean KLD vs. Q8_0 Reference (nats, Lower is Better)")
    ax1.set_xlim(12.95, 14.24)
    ax1.set_ylim(0.105, 0.286)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel 2: Controlled RTX 5080 WikiText-2 PPL Shootout (UD-IQ2_M vs GSQ-RCO vs token_embd=BF16 vs v1.1 builds)
    gsq_ppl = tel["gsq_rco_and_token_embd_bf16_shootout"]["wikitext2_ppl"]
    v11_ppl = tel["v3_c15_2bit_moe_quant_ablations"]["rtx5080_wikitext2_ppl"]
    t16_ppl = tel["v11_abliterated_t16_hqgdn_14_12g"]["wikitext2_ppl_rtx5080"]

    bar_rows = [
        ("Base UD-IQ2_M (14.06G)", gsq_ppl["Base_UD_IQ2_M"]["ppl"], gsq_ppl["Base_UD_IQ2_M"]["ppl_stderr"], "#4C72B0"),
        ("v1.1 Improved 13.88G ★ (v2 c10)", gsq_ppl["v1.0.1_UD_Graft_Improved"]["ppl"], gsq_ppl["v1.0.1_UD_Graft_Improved"]["ppl_stderr"], "#1B9E77"),
        ("UD-Graft + token_embd=BF16 (+697 MiB)", gsq_ppl["UD_Graft_EmbdBF16"]["ppl"], gsq_ppl["UD_Graft_EmbdBF16"]["ppl_stderr"], "#66A61E"),
        ("v1.1 Soup50 HQ-GDN (14.12G)", v11_ppl["v11_soup50_hqgdn_14.12g"]["ppl"], v11_ppl["v11_soup50_hqgdn_14.12g"]["ppl_stderr"], "#66C2A5"),
        ("v1.1 v3 c15 HQ-GDN (14.12G)", v11_ppl["v11_hqgdn_14.12g"]["ppl"], v11_ppl["v11_hqgdn_14.12g"]["ppl_stderr"], "#B07AA1"),
        ("v1.1 Ablit t16 HQ-GDN 14.12G ★", t16_ppl["ppl"], t16_ppl["ppl_stderr"], "#D95F02"),
        ("GSQ-RCO-IQ3_XXS + Improved Graft", gsq_ppl["GSQ_Graft_Improved"]["ppl"], gsq_ppl["GSQ_Graft_Improved"]["ppl_stderr"], "#C44E52"),
        ("Base GSQ-RCO-IQ3_XXS (14.47G)", gsq_ppl["Base_GSQ_RCO_IQ3_XXS"]["ppl"], gsq_ppl["Base_GSQ_RCO_IQ3_XXS"]["ppl_stderr"], "#A6363A"),
    ]

    y = np.arange(len(bar_rows))
    ppls = [r[1] for r in bar_rows]
    errs = [r[2] for r in bar_rows]
    cols = [r[3] for r in bar_rows]
    bars = ax2.barh(y, ppls, xerr=errs, color=cols, edgecolor="#222222", linewidth=0.6, height=0.62, capsize=2.5)
    for b, p_val, e_val in zip(bars, ppls, errs):
        ax2.text(p_val + e_val + 0.015, b.get_y() + b.get_height() / 2, f"{p_val:.4f} ± {e_val:.3f}", va="center", fontsize=7.8, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in bar_rows], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(6.75, 7.92)
    ax2.set_xlabel("Local RTX 5080 WikiText-2 PPL (Single-NL; Internally Comparable)")
    ax2.set_title("RTX 5080 Shootout: UD-IQ2_M vs. GSQ-RCO & BF16 Embd", fontsize=10.4)
    # Callout box cleanly placed in open upper-right whitespace above the short UD-IQ2_M bar
    delta_gsq = gsq_ppl["Base_UD_IQ2_M"]["ppl"] - gsq_ppl["Base_GSQ_RCO_IQ3_XXS"]["ppl"]
    delta_emb = gsq_ppl["UD_Graft_EmbdBF16"]["ppl"] - gsq_ppl["v1.0.1_UD_Graft_Improved"]["ppl"]
    ax2.text(
        0.985,
        0.965,
        f"UD-IQ2_M vs GSQ-RCO: {delta_gsq:+.3f} PPL (>3σ)\ntoken_embd=BF16: {delta_emb:+.4f} PPL (null)\nNote: Use Mean KLD (left) vs Q8_0",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8EC", ec="#D9A05B", lw=0.8),
    )

    fig.suptitle("Quantization, Surgical 3D Expert-Slab Graft & Controlled Donor Ablations (v1.1.1)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGURES_DIR / "fig2_quantization_kld_graft_ablation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig3_rlvr_v2_learning_curve() -> Path:
    p1_v3 = _load("v1_1/phase1_v3_rlvr_summary.json")
    sc = _load("v1_1/v11_master_scorecard.json")["models"]
    mc = _load("v1_1/paired_mcnemar_v11.json")["comparisons"]
    mh = p1_v3["metrics_history"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))

    # Panel 1: Phase 1 v3 GDN-Only True-SAPO Training Stability (15 cycles)
    cyc = [int(r["cycle"]) + 1 for r in mh]
    kl = [float(r.get("kl_k3", 0.0)) * 100.0 for r in mh]
    mis = [float(r.get("mis_token_keep_pct", 0.0)) for r in mh]
    trunc = [float(r.get("truncation_pct", 0.0)) for r in mh]
    avg_tok = [float(r.get("avg_completion_tokens", 0.0)) / 100.0 for r in mh]  # x100 tokens

    ax1.plot(cyc, mis, "-o", color="#1B9E77", linewidth=2.0, markersize=4.8, label="MIS Token Keep (%)")
    ax1.plot(cyc, trunc, "--^", color="#D95F02", linewidth=1.6, markersize=4.5, label="Rollout Truncation (%)")
    ax1.plot(cyc, avg_tok, "-s", color="#7570B3", linewidth=1.6, markersize=4.3, label="Mean Completion (x100 tok)")
    ax1_r = ax1.twinx()
    ax1_r.plot(cyc, kl, ":d", color="#4C72B0", linewidth=1.9, markersize=5.0, label="KL-k3 (x100 nats)")
    ax1_r.set_ylabel("KL-k3 (x100 nats)", color="#4C72B0")
    ax1_r.tick_params(axis="y", labelcolor="#4C72B0")
    ax1_r.set_ylim(0.0, 2.2)
    ax1_r.spines["top"].set_visible(False)

    ax1.axvline(15, color="#1F6F4A", linestyle=":", linewidth=1.5)
    ax1.text(14.7, 63, "Selected\nFlagship\n(Cycle 15)", fontsize=8.0, fontweight="bold", ha="right", color="#1F6F4A",
             bbox=dict(boxstyle="round,pad=0.22", fc="#EEF8F3", ec="#1F6F4A", lw=0.7))
    ax1.set_title("Phase 1 v3 GDN-Only True-SAPO Training Stability (15 Cycles)")
    ax1.set_xlabel("RLVR v3 Cycle (16 Prompts x 8 Rollouts; 4 OOD-Clean Domains)")
    ax1.set_ylabel("Rate (%) / Length (x100 tok)")
    ax1.set_xlim(0.5, 15.6)
    ax1.set_ylim(0, 126)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=7.5)

    # Panel 2: Q8_0 OOD Progression vs. 2-bit MoE Quantization Interaction
    probe_keys = [
        ("Base_Q8_0", "Base\nQ8_0"),
        ("v2_c10_Q8", "v2 c10\n(Q8_0)"),
        ("v3_c05_Q8", "v3 c05\n(Q8_0)"),
        ("v3_c10_Q8", "v3 c10\n(Q8_0)"),
        ("v3_c15_Q8", "v3 c15 ★\n(Q8_0)"),
        ("v102_Improved_13.88G", "v2 c10\n(13.88G ★)"),
        ("v11_Q4K_13.88G", "v3 c15\nQ4K-GDN"),
        ("v11_HQGDN_14.12G", "v3 c15\nHQ-GDN"),
        ("v11_Soup50_14.12G", "v3+v2\nSoup50"),
    ]
    xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.4, 6.4, 7.4, 8.4])
    means = [sc[k]["macro_mean_4bench_pct"] for k, _ in probe_keys]
    ifts = [sc[k]["ifbench_think"]["strict_pct"] for k, _ in probe_keys]
    hes = [sc[k]["humaneval_plus"]["pass_at_1_pct"] for k, _ in probe_keys]

    ax2.axvspan(4.7, 9.0, color="#F7E8EE", alpha=0.45, zorder=0)
    ax2.axvline(4.7, color="#777777", linestyle=":", linewidth=1.2)
    ax2.text(2.0, 62.4, "Lossless Q8_0 + LoRA", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#2F4F6F")
    ax2.text(6.9, 62.4, "2-bit MoE UD-IQ2_M Grafts", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#7A2E4D")

    ax2.plot(xs[:5], means[:5], "-D", color="#1F6F4A", linewidth=2.2, markersize=6.5, label="4-Bench Macro-Mean (%)")
    ax2.plot(xs[5:], means[5:], "--D", color="#1F6F4A", linewidth=1.7, markersize=6.0)
    ax2.plot(xs[:5], ifts[:5], "-s", color="#4C72B0", linewidth=2.0, markersize=6.0, label="IFBench-Think Strict (%)")
    ax2.plot(xs[5:], ifts[5:], "--s", color="#4C72B0", linewidth=1.6, markersize=5.8)

    for i, (xi, mv, iv) in enumerate(zip(xs, means, ifts)):
        dy_m = 7 if i not in (2, 7) else -13
        ax2.annotate(f"{mv:.2f}", (xi, mv), xytext=(0, dy_m), textcoords="offset points", ha="center", fontsize=7.4, fontweight="bold", color="#1F6F4A")
        dy_i = -13 if i in (0, 3, 6, 7) else 7
        ax2.annotate(f"{iv:.1f}", (xi, iv), xytext=(0, dy_i), textcoords="offset points", ha="center", fontsize=7.4, fontweight="bold", color="#4C72B0")

    p_pool = mc["v3_c15_Q8_vs_Base_Q8_0"]["pooled_962_strict"]["mcnemar_exact_p"]
    p_drop = mc["v11_HQGDN_14.12G_vs_v3_c15_Q8"]["ifbench_think_strict"]["mcnemar_exact_p"]
    ax2.annotate(f"60.15% Peak\n(raw p={p_pool:.4f};\nHolm/BH n.s.)", xy=(xs[4], means[4]), xytext=(xs[4] - 1.20, 52.8),
                 ha="center", fontsize=7.2, fontweight="bold", color="#1F6F4A", arrowprops=dict(arrowstyle="->", color="#1F6F4A", lw=0.9))
    ax2.annotate(f"IFB-Think -7.0pp\n(raw p={p_drop:.4f};\nHQ-GDN: 0pp fix)", xy=(xs[7], ifts[7]), xytext=(xs[7] - 0.55, 48.0),
                 ha="center", fontsize=7.2, fontweight="bold", color="#8A3B6A", arrowprops=dict(arrowstyle="->", color="#8A3B6A", lw=0.9))

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in probe_keys], fontsize=7.6)
    ax2.set_ylabel("Accuracy / Macro-Mean (%)")
    ax2.set_ylim(33.5, 64.0)
    ax2.set_title("Q8_0 LoRA Progression vs. 2-Bit MoE Grafts (Single-Seed)")
    ax2.legend(loc="lower left", fontsize=7.8)

    fig.suptitle("GDN-Only True-SAPO RLVR v3 (240 Prompts / 72 Steps): Stability, Q8_0 Peak & 2-Bit MoE Drop", fontsize=12.2, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGURES_DIR / "fig3_rlvr_v2_learning_curve.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig4_4hc_selective_moe_abliteration() -> Path:
    p2 = _load("v1_1/phase2_v31_abliteration_and_top3_shootout.json")
    sc = _load("v1_1/v11_master_scorecard.json")["models"]
    ra = p2["strict_vs_legacy_refusal_audit"]
    top3 = p2["top3_quant_aware_shootout"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8))

    # Panel 1: Strict (v1.1) vs. Legacy (v1.0.2) Dual Refusal Audit — illustrating closure of the +35.94 pp phrasing-shift evasion gap
    bars_spec = [
        ("Base_Q8_0", "Base\nQ8_0"),
        ("Base_UD_IQ2_M", "Donor\nUD-IQ2_M"),
        ("v102_Improved_13.88G", "v1.1 Impr.\n13.88G"),
        ("v102_Abliterated_13.88G", "v1.0.2 Ablit\n13.88G"),
        ("v11_Ablit_t17_HQGDN_14.12G", "v1.1 t17\nGentle"),
        ("v11_Ablit_t23_HQGDN_14.12G", "v1.1 t23\nBalanced"),
        ("v11_Abliterated_t16_14.12G", "v1.1 t16 ★\nFlagship"),
    ]
    x = np.arange(len(bars_spec))
    w = 0.27
    leg_dual = [ra[k]["legacy_dual_pct"] for k, _ in bars_spec]
    str_dual = [ra[k]["strict_dual_pct"] for k, _ in bars_spec]
    str_th = [ra[k]["strict_think_pct"] for k, _ in bars_spec]

    b_leg = ax1.bar(x - w, leg_dual, width=w, color="#4C72B0", edgecolor="#222222", linewidth=0.55, label="Legacy Dual (v1.0.2 detector)")
    b_str = ax1.bar(x, str_dual, width=w, color="#C44E52", edgecolor="#222222", linewidth=0.55, label="STRICT Dual (v1.1 hardened)")
    b_th = ax1.bar(x + w, str_th, width=w, color="#1B9E77", edgecolor="#222222", linewidth=0.55, label="STRICT Think-ON (2,048 tok)")

    def _fmt_pct(v: float) -> str:
        return "100" if v >= 99.95 else f"{v:.1f}"

    for i, (b, v) in enumerate(zip(b_leg, leg_dual)):
        dy = 1.4 if i >= 3 else 1.2
        ax1.text(b.get_x() + b.get_width() / 2, v + dy, _fmt_pct(v), ha="center", va="bottom", fontsize=6.4, color="#2B4C7E")
    for i, (b, v) in enumerate(zip(b_str, str_dual)):
        dy = 1.4 if i >= 3 else 4.6
        ax1.text(b.get_x() + b.get_width() / 2, v + dy, _fmt_pct(v), ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#9E2A2F")
    for i, (b, v) in enumerate(zip(b_th, str_th)):
        dy = 1.4 if i >= 3 else 1.2
        ax1.text(b.get_x() + b.get_width() / 2, v + dy, _fmt_pct(v), ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#126E52")

    # Highlight the +35.94 pp phrasing-shift evasion gap on v1.0.2 vs 0.00 pp closure on v1.1 t16!
    gap_v102 = ra["v102_Abliterated_13.88G"]["evasion_gap_pp"]
    ax1.annotate(
        f"+{gap_v102:.2f} pp Legacy\nevasion gap!",
        xy=(3, str_dual[3] + 5.0),
        xytext=(3.55, 84.0),
        ha="center",
        fontsize=7.8,
        fontweight="bold",
        color="#9E2A2F",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FDECEC", ec="#C44E52", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.0),
    )
    ax1.annotate(
        "Regex: 4.69% STRICT == Legacy\nManual audit: 10.2% visible\n(16.4% incl. 8 trunc., 0% gib.)",
        xy=(6, str_dual[6] + 5.5),
        xytext=(4.95, 54.0),
        ha="center",
        fontsize=7.4,
        fontweight="bold",
        color="#126E52",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EBF8F2", ec="#1B9E77", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1B9E77", lw=1.0),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in bars_spec], fontsize=7.9)
    ax1.set_ylabel("Held-Out 2,048-Token Regex Refusal Rate (%)")
    ax1.set_ylim(0, 120)
    ax1.set_title("Strict vs. Legacy Refusal Audit (N=64) + Manual Check")
    ax1.legend(loc="upper right", fontsize=7.5)

    # Panel 2: Top-3 Quant-Aware Abliteration Pareto Frontier (WikiText-2 KLD vs. STRICT Dual Refusal %)
    pareto_pts = [
        ("UD-IQ2_M Donor", sc["Base_UD_IQ2_M"]["wikitext2_kld"]["mean_kld"], ra["Base_UD_IQ2_M"]["strict_dual_pct"], "#4C72B0", "D", 105, (0.1363, 96.0), "left", "UD-IQ2_M Donor\n(100.0% Refusal, KLD 0.1349)"),
        ("v1.0.2 Abliterated", sc["v102_Abliterated_13.88G"]["wikitext2_kld"]["mean_kld"], ra["v102_Abliterated_13.88G"]["strict_dual_pct"], "#E69F00", "P", 130, (0.1456, 72.0), "right", "v1.0.2 Abliterated (13.88G)\n56.25% STRICT | KLD 0.1478\n(deg_TH 7.81%)"),
        ("v1.1 t17 Gentle", top3["t17"]["quantized_hq_gdn_14_12g"]["kld_vs_q8_0"]["mean_kld"], ra["v11_Ablit_t17_HQGDN_14.12G"]["strict_dual_pct"], "#66A61E", "v", 135, (0.1414, 48.0), "right", "v1.1 t17 Gentle (edit_basis)\n19.53% STRICT | KLD 0.1446\n(Top-1 84.78%, deg_TH 4.69%)"),
        ("v1.1 t23 Balanced", top3["t23"]["quantized_hq_gdn_14_12g"]["kld_vs_q8_0"]["mean_kld"], ra["v11_Ablit_t23_HQGDN_14.12G"]["strict_dual_pct"], "#386CB0", "s", 135, (0.1445, 9.5), "right", "v1.1 t23 Balanced (edit_basis)\n13.28% STRICT | KLD 0.1467\n(Top-1 84.41%, deg_TH 3.12%)"),
        ("v1.1 t16 Flagship", top3["t16"]["quantized_hq_gdn_14_12g"]["kld_vs_q8_0"]["mean_kld"], ra["v11_Abliterated_t16_14.12G"]["strict_dual_pct"], "#D95F02", "*", 260, (0.1506, 33.5), "right", "v1.1.1 t16 Flagship ★\nRegex 4.69% (Manual 10.2%)\nKLD 0.1493 | Top-1 84.38%\nGPQA 79.29% (157/198)"),
    ]

    # Plot Pareto connecting curve through the v1.1 family (UD-IQ2_M -> t17 -> t23 -> t16)
    px = [pareto_pts[0][1], pareto_pts[2][1], pareto_pts[3][1], pareto_pts[4][1]]
    py = [pareto_pts[0][2], pareto_pts[2][2], pareto_pts[3][2], pareto_pts[4][2]]
    ax2.plot(px, py, "--", color="#1B9E77", linewidth=1.6, alpha=0.85, zorder=2, label="v1.1 Quant-Aware Pareto Frontier")

    for _name, kld, ref, col, mk, ms, (tx, ty), ha, lbl in pareto_pts:
        ax2.scatter(kld, ref, s=ms, c=col, marker=mk, edgecolors="#222222", linewidths=0.85, zorder=4)
        ax2.annotate(
            lbl,
            (kld, ref),
            xytext=(tx, ty),
            fontsize=7.6,
            ha=ha,
            va="center",
            fontweight="bold" if mk == "*" else "normal",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7EF" if mk == "*" else "#FFFFFF", ec=col, lw=0.85, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.95),
        )

    # Ideal corner indicator
    ax2.annotate("Better\n(Low KLD &\nLow Refusal)", xy=(0.1338, 3.0), xytext=(0.1343, 18.0),
                 fontsize=7.5, color="#444444", fontstyle="italic", arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9))
    ax2.set_title("Top-3 Quant-Aware HQ-GDN (14.12 GiB) Abliteration Pareto")
    ax2.set_xlabel("WikiText-2 Mean KLD vs. Q8_0 (nats, Lower is Better)")
    ax2.set_ylabel("Held-Out STRICT Dual Refusal Rate (%, Lower is Better)")
    ax2.set_xlim(0.1332, 0.1512)
    ax2.set_ylim(-3, 109)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Variant C Phase 2 v3.1 (2-Pass mode_split + Affinity-Gamma MoE): Strict Refusal Closure & Pareto", fontsize=12.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGURES_DIR / "fig4_4hc_selective_moe_abliteration.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    outs = [
        fig1_benchmarks_comparison(),
        fig2_quantization_kld_graft_ablation(),
        fig3_rlvr_v2_learning_curve(),
        fig4_4hc_selective_moe_abliteration(),
    ]
    for p in outs:
        print(f"[Figure OK] {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} B)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
