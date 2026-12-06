#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI academic figures from sanitized `results/` JSONs.

Figures written to `figures/`:
  1. `fig1_benchmarks_comparison.png`        — Canonical 962-prompt OOD benchmark ledger (with 95% Wilson CIs)
  2. `fig2_quantization_kld_graft_ablation.png` — Quantization & Surgical Tensor Graft Pareto (KLD / Top-1 / Size)
  3. `fig3_rlvr_v2_learning_curve.png`       — 20-cycle GDN-Only True-SAPO v2 training dynamics & OOD probe curve
  4. `fig4_4hc_selective_moe_abliteration.png` — Variant C 4-HC + Selective-MoE (64/256) dual-mode refusal & schedule

Automatically incorporates final flagship results from `results/final_v2/{improved_13.88g,abliterated_13.88g,phase2_v2}/`
when present, and cleanly plots all available verified results otherwise.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.framealpha": 0.92,
    "savefig.dpi": 300,
})


def _load(rel_path: str) -> Optional[Dict[str, Any]]:
    p = RESULTS_DIR / rel_path
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _first_existing(*rel_paths: str) -> Optional[Dict[str, Any]]:
    for r in rel_paths:
        d = _load(r)
        if d is not None:
            return d
    return None


def _extract_kld_entry(doc: Optional[Dict[str, Any]], model_key: str) -> Optional[Dict[str, Any]]:
    if not doc:
        return None
    refs = doc.get("references", {})
    for _rk, rv in refs.items():
        m = rv.get("models", {}).get(model_key)
        if m and "mean_kld" in m:
            return m
    return None


def fig1_benchmarks_comparison() -> Path:
    p0 = _load("phase0_baselines/p0_evals_q8_ud_iq2s_ud_iq2m_partial.json") or {}
    udm_if = _load("phase0_baselines/ud_iq2_m_ifbench_complete.json") or {}
    cnif = _load("quant_and_graft_ablations/base_cnif_13.81g_962.json") or {}
    c10_hi = _load("phase1_rlvr_v2/probe_c10_he_ifb.json") or {}
    c10_gp = _load("phase1_rlvr_v2/probe_c10_gpqa.json") or {}

    fin_imp = _first_existing(
        "final_v2/improved_13.88g/summary.json",
        "final_v2/improved_13.88g/Qwen4_Improved_v2_UD_Graft_13.88G_summary.json",
        "final_v2/improved_13.88g/evals/Qwen4_Improved_v2_UD_Graft_13.88G_summary.json",
    )
    fin_abl = _first_existing(
        "final_v2/abliterated_13.88g/summary.json",
        "final_v2/abliterated_13.88g/Qwen4_Abliterated_v2_UD_Graft_13.88G_summary.json",
        "final_v2/abliterated_13.88g/evals/Qwen4_Abliterated_v2_UD_Graft_13.88G_summary.json",
    )

    def _row(label: str, bdict: Dict[str, Any], color: str) -> Dict[str, Any]:
        gp = bdict.get("gpqa", {})
        he = bdict.get("humaneval", {})
        it = bdict.get("ifbench_think", {})
        nt = bdict.get("ifbench_nothink", {})
        return {
            "label": label,
            "color": color,
            "gpqa": (gp.get("acc"), gp.get("ci95")),
            "he": (he.get("pass_at_1"), he.get("ci95")),
            "if_th": (it.get("strict_acc"), it.get("loose_acc")),
            "if_nt": (nt.get("strict_acc"), nt.get("loose_acc")),
        }

    udm_b = dict(p0.get("Qwen4_UD_IQ2_M", {}).get("benchmarks", {}))
    udm_b.update(udm_if.get("benchmarks", {}))

    c10_b = dict(c10_hi.get("benchmarks", {}))
    c10_b.update(c10_gp.get("benchmarks", {}))

    models = [
        _row("Base Q8_0\n(35.6 GiB)", p0.get("Qwen4_Q8_0", {}).get("benchmarks", {}), "#4C72B0"),
        _row("UD-IQ2_M\n(14.06 GiB)", udm_b, "#8172B2"),
        _row("UD-IQ2_S\n(13.06 GiB)", p0.get("Qwen4_UD_IQ2_S", {}).get("benchmarks", {}), "#937860"),
        _row("Base-CNIF\n(13.89 GiB)", cnif.get("benchmarks", {}), "#C44E52"),
        _row("SAPO v2 c10\n(Q8+LoRA)", c10_b, "#55A868"),
    ]
    if fin_imp and fin_imp.get("benchmarks"):
        models.append(_row("Improved v2\n(13.88 GiB)", fin_imp["benchmarks"], "#1B9E77"))
    if fin_abl and fin_abl.get("benchmarks"):
        models.append(_row("Abliterated v2\n(13.88 GiB)", fin_abl["benchmarks"], "#D95F02"))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    x = np.arange(len(models))
    labels = [m["label"] for m in models]
    colors = [m["color"] for m in models]

    # Panel 1: GPQA Diamond (198)
    ax = axes[0, 0]
    vals = [m["gpqa"][0] or 0.0 for m in models]
    yerr_lo = [max(0.0, (m["gpqa"][0] or 0.0) - m["gpqa"][1][0]) if m["gpqa"][1] else 0.0 for m in models]
    yerr_hi = [max(0.0, m["gpqa"][1][1] - (m["gpqa"][0] or 0.0)) if m["gpqa"][1] else 0.0 for m in models]
    bars = ax.bar(x, vals, color=colors, edgecolor="#222222", linewidth=0.6, width=0.62)
    ax.errorbar(x, vals, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("GPQA Diamond (Full 198, Think-ON)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(60, 92)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)

    # Panel 2: HumanEval+ (164)
    ax = axes[0, 1]
    vals = [m["he"][0] or 0.0 for m in models]
    yerr_lo = [max(0.0, (m["he"][0] or 0.0) - m["he"][1][0]) if m["he"][1] else 0.0 for m in models]
    yerr_hi = [max(0.0, m["he"][1][1] - (m["he"][0] or 0.0)) if m["he"][1] else 0.0 for m in models]
    bars = ax.bar(x, vals, color=colors, edgecolor="#222222", linewidth=0.6, width=0.62)
    ax.errorbar(x, vals, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("HumanEval+ (Full 164, pass@1)")
    ax.set_ylabel("Pass@1 (%)")
    ax.set_ylim(75, 99)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)

    # Panel 3: IFBench-Think (300)
    ax = axes[1, 0]
    w = 0.36
    s_vals = [m["if_th"][0] or 0.0 for m in models]
    l_vals = [m["if_th"][1] or 0.0 for m in models]
    b1 = ax.bar(x - w / 2, s_vals, width=w, color=colors, edgecolor="#222222", linewidth=0.6, label="Prompt Strict")
    b2 = ax.bar(x + w / 2, l_vals, width=w, color=colors, edgecolor="#222222", linewidth=0.6, alpha=0.45, hatch="//", label="Prompt Loose")
    for b, v in zip(b1, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b, v in zip(b2, l_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("IFBench Think-ON (Full 300, OOD)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(25, 62)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel 4: IFBench-NoThink (300)
    ax = axes[1, 1]
    s_vals = [m["if_nt"][0] or 0.0 for m in models]
    l_vals = [m["if_nt"][1] or 0.0 for m in models]
    b1 = ax.bar(x - w / 2, s_vals, width=w, color=colors, edgecolor="#222222", linewidth=0.6, label="Prompt Strict")
    b2 = ax.bar(x + w / 2, l_vals, width=w, color=colors, edgecolor="#222222", linewidth=0.6, alpha=0.45, hatch="//", label="Prompt Loose")
    for b, v in zip(b1, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b, v in zip(b2, l_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("IFBench No-Think (Full 300, OOD)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(15, 40)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Qwen4-35B-A3B: Canonical 962-Prompt OOD Benchmark Comparison", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = FIGURES_DIR / "fig1_benchmarks_comparison.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig2_quantization_kld_graft_ablation() -> Path:
    k_p0 = _load("phase0_baselines/kld_summary.json")
    k_hcq8 = _load("quant_and_graft_ablations/kld_hcq8_dp.json")
    k_cnif = _load("quant_and_graft_ablations/kld_cnif.json")
    k_graft = _load("quant_and_graft_ablations/rlv1_ablit_ud_graft_kld.json")
    k_fin_imp = _first_existing("final_v2/improved_13.88g/kld_improved_13.88g_summary.json", "final_v2/improved_13.88g/kld/kld_summary.json")
    k_fin_abl = _first_existing("final_v2/abliterated_13.88g/kld_abliterated_13.88g_summary.json", "final_v2/abliterated_13.88g/kld/kld_summary.json")

    entries: List[Tuple[str, float, float, float, str, str]] = []
    specs = [
        ("Base HCQ8 DP\n(pure PTQ)", 13.052, _extract_kld_entry(k_hcq8, "Base_HCQ8_13.06G"), "#B0B0B0", "s"),
        ("Base CNIF-13.1G\n(pure PTQ)", 13.128, _extract_kld_entry(k_cnif, "Base_CNIF_13.06G"), "#D65F5F", "o"),
        ("Base CNIF-13.9G\n(pure PTQ)", 13.885, _extract_kld_entry(k_cnif, "Base_CNIF_13.81G"), "#C44E52", "o"),
        ("Unsloth UD-IQ2_S\n(Dynamic v3.1)", 13.064, _extract_kld_entry(k_p0, "Qwen4_UD_IQ2_S"), "#8172B2", "D"),
        ("Unsloth UD-IQ2_M\n(Dynamic v3.1)", 14.056, _extract_kld_entry(k_p0, "Qwen4_UD_IQ2_M"), "#4C72B0", "D"),
        ("RLv1+Ablit UD-Graft\n(3D Slab Graft)", 13.880, _extract_kld_entry(k_graft, "RLv1_Ablit_UD_Graft_13.88G"), "#DD8452", "*"),
    ]
    if k_fin_imp:
        m = _extract_kld_entry(k_fin_imp, "Qwen4_Improved_v2_UD_Graft_13.88G")
        if m:
            specs.append(("Improved v2 UD-Graft\n(95.8% Dynamic v3.1)", 13.880, m, "#1B9E77", "*"))
    if k_fin_abl:
        m = _extract_kld_entry(k_fin_abl, "Qwen4_Abliterated_v2_UD_Graft_13.88G")
        if m:
            specs.append(("Abliterated v2 UD-Graft\n(3D Slab Graft)", 13.880, m, "#D95F02", "*"))

    for name, sz, m, col, mk in specs:
        if m:
            entries.append((name, sz, float(m["mean_kld"]), float(m["top1_agreement_pct"]), col, mk))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    abs_pos = {
        "Base HCQ8 DP\n(pure PTQ)": (13.10, 0.264, "left", "Base HCQ8 DP (0.2674)"),
        "Base CNIF-13.1G\n(pure PTQ)": (13.17, 0.241, "left", "Base CNIF-13.1G (0.2412)"),
        "Base CNIF-13.9G\n(pure PTQ)": (13.82, 0.205, "right", "Base CNIF-13.9G (0.2000)"),
        "Unsloth UD-IQ2_S\n(Dynamic v3.1)": (13.11, 0.172, "left", "UD-IQ2_S (0.1632)"),
        "Unsloth UD-IQ2_M\n(Dynamic v3.1)": (14.17, 0.120, "right", "UD-IQ2_M (0.1349)"),
        "Abliterated v2 UD-Graft\n(3D Slab Graft)": (13.78, 0.181, "right", "Abliterated v2 Graft (0.1478)"),
        "RLv1+Ablit UD-Graft\n(3D Slab Graft)": (13.78, 0.156, "right", "RLv1+Ablit Graft (0.1469)"),
        "Improved v2 UD-Graft\n(95.8% Dynamic v3.1)": (13.78, 0.127, "right", "Improved v2 Graft (0.1394)"),
    }
    for name, sz, kld, top1, col, mk in entries:
        ms = 190 if mk == "*" else 105
        ax1.scatter(sz, kld, s=ms, c=col, marker=mk, edgecolors="#222222", linewidths=0.8, zorder=4)
        tx, ty, ha, short_lbl = abs_pos.get(name, (sz + 0.03, kld, "left", f"{name.replace(chr(10), ' ')} ({kld:.4f})"))
        arrow = dict(arrowstyle="-", color="#666666", lw=0.75) if (abs(tx - sz) > 0.08 or abs(ty - kld) > 0.008) else None
        ax1.annotate(
            short_lbl,
            (sz, kld),
            xytext=(tx, ty),
            fontsize=8.0,
            ha=ha,
            va="center",
            fontweight="bold" if mk == "*" else "normal",
            arrowprops=arrow,
        )
    ax1.axvline(13.90, color="#1B9E77", linestyle=":", linewidth=1.4, label="16 GB RTX 5080 (32K Q8_0 KV) Budget")
    ax1.set_title("Core Shard-1 Size vs. WikiText-2 KLD (Lower is Better)")
    ax1.set_xlabel("Core Shard-1 File Size (GiB; PLE-Q4 stays in CPU RAM)")
    ax1.set_ylabel("Mean KLD vs. Q8_0 Reference (nats, 51.2K tokens)")
    ax1.set_xlim(12.95, 14.22)
    ax1.set_ylim(0.112, 0.288)
    ax1.legend(loc="upper right", fontsize=8.0)

    y = np.arange(len(entries))
    t1_vals = [e[3] for e in entries]
    bar_cols = [e[4] for e in entries]
    bars = ax2.barh(y, t1_vals, color=bar_cols, edgecolor="#222222", linewidth=0.6, height=0.6)
    for b, (_, _, kld, t1, _, _) in zip(bars, entries):
        ax2.text(t1 + 0.12, b.get_y() + b.get_height() / 2, f"{t1:.2f}%  (KLD {kld:.4f})", va="center", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([e[0].replace("\n", " ") for e in entries], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(78.5, 87.8)
    ax2.set_xlabel("Top-1 Token Agreement vs. Q8_0 (%)")
    ax2.set_title("Top-1 Agreement: Surgical Graft vs. Dynamic v3.1")

    fig.suptitle("Quantization & Surgical Tensor / 3D Expert-Slab Graft Ablation", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGURES_DIR / "fig2_quantization_kld_graft_ablation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig3_rlvr_v2_learning_curve() -> Path:
    mh = _load("phase1_rlvr_v2/metrics_history.json") or []
    p0 = _load("phase0_baselines/p0_evals_q8_ud_iq2s_ud_iq2m_partial.json") or {}
    c05 = _load("phase1_rlvr_v2/probe_c05_he_ifb.json") or {}
    c10 = _load("phase1_rlvr_v2/probe_c10_he_ifb.json") or {}
    c15 = _load("phase1_rlvr_v2/probe_c15_he_ifb.json") or {}
    soup = _load("phase1_rlvr_v2/probe_soup_c05_c10.json") or {}
    qe = _load("phase1_rlvr_v2/quick_eval_c10_c15_c20.json") or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    if isinstance(mh, list) and mh:
        cyc = [int(r["cycle"]) + 1 for r in mh]
        kl = [float(r.get("kl_k3", 0.0)) * 100.0 for r in mh]
        mis = [float(r.get("mis_token_keep_pct", 0.0)) for r in mh]
        trunc = [float(r.get("truncation_pct", 0.0)) for r in mh]
        code_p = [float(r.get("pass_rate_by_domain", {}).get("code", 0.0)) for r in mh]
        if_p = [float(r.get("pass_rate_by_domain", {}).get("if", 0.0)) for r in mh]

        ax1.plot(cyc, code_p, "-o", color="#1B9E77", linewidth=1.8, markersize=4.5, label="Train Code Pass % (KodCode)")
        ax1.plot(cyc, if_p, "-s", color="#7570B3", linewidth=1.8, markersize=4.5, label="Train Multi-IF Pass % (OOD-clean)")
        ax1.plot(cyc, trunc, "--^", color="#D95F02", linewidth=1.4, markersize=4, label="Rollout Truncation %")
        ax1_r = ax1.twinx()
        ax1_r.plot(cyc, kl, ":d", color="#4C72B0", linewidth=1.6, markersize=4, label="KL-k3 (x100 nats)")
        ax1_r.set_ylabel("KL-k3 (x100 nats)", color="#4C72B0")
        ax1_r.tick_params(axis="y", labelcolor="#4C72B0")
        ax1_r.set_ylim(0, 3.0)
        ax1_r.spines["top"].set_visible(False)

        ax1.axvline(10, color="#222222", linestyle=":", linewidth=1.2, alpha=0.8)
        ax1.text(10.25, 96, "Selected Winner\n(Cycle 10)", fontsize=8.0, fontweight="bold", va="top")
        ax1.set_title("Phase 1 v2 GDN-Only True-SAPO Training Dynamics (20 Cycles)")
        ax1.set_xlabel("RLVR Cycle (16 Prompts x 8 Rollouts / Cycle)")
        ax1.set_ylabel("Pass / Truncation Rate (%)")
        ax1.set_xlim(0.5, 20.5)
        ax1.set_ylim(-5, 118)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=7.4)

    # Panel 2: Canonical OOD Probes across checkpoints
    q8_b = p0.get("Qwen4_Q8_0", {}).get("benchmarks", {})
    c20_b = qe.get("Qwen4_Q8_0_GDN_SAPO_v2_20c", {}).get("benchmarks", {})
    pts = [
        ("Base\nQ8_0", q8_b.get("humaneval", {}).get("pass_at_1"), q8_b.get("ifbench_think", {}).get("strict_acc"), q8_b.get("ifbench_nothink", {}).get("strict_acc")),
        ("v2 c05", c05.get("benchmarks", {}).get("humaneval", {}).get("pass_at_1"), c05.get("benchmarks", {}).get("ifbench_think", {}).get("strict_acc"), c05.get("benchmarks", {}).get("ifbench_nothink", {}).get("strict_acc")),
        ("v2 c10\n(Winner)", c10.get("benchmarks", {}).get("humaneval", {}).get("pass_at_1"), c10.get("benchmarks", {}).get("ifbench_think", {}).get("strict_acc"), c10.get("benchmarks", {}).get("ifbench_nothink", {}).get("strict_acc")),
        ("v2 c15", c15.get("benchmarks", {}).get("humaneval", {}).get("pass_at_1"), c15.get("benchmarks", {}).get("ifbench_think", {}).get("strict_acc"), c15.get("benchmarks", {}).get("ifbench_nothink", {}).get("strict_acc")),
        ("v2 c20", c20_b.get("humaneval", {}).get("pass_at_1"), None, c20_b.get("ifbench_nothink", {}).get("strict_acc")),
        ("Soup\n(c05+c10)", soup.get("benchmarks", {}).get("humaneval", {}).get("pass_at_1"), soup.get("benchmarks", {}).get("ifbench_think", {}).get("strict_acc"), soup.get("benchmarks", {}).get("ifbench_nothink", {}).get("strict_acc")),
    ]
    xs = np.arange(len(pts))
    he_v = [p[1] for p in pts]
    it_v = [p[2] for p in pts]
    nt_v = [p[3] for p in pts]

    ax2.plot(xs, he_v, "-o", color="#1B9E77", linewidth=2.2, markersize=7, label="HumanEval+ (164)")
    for xi, v in zip(xs, he_v):
        if v is not None:
            dy_he = -14 if xi == 0 else 8
            ax2.annotate(f"{v:.2f}%", (xi, v), xytext=(0, dy_he), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#1B9E77")

    ax2_r = ax2.twinx()
    it_xy = [(xi, v) for xi, v in zip(xs, it_v) if v is not None]
    nt_xy = [(xi, v) for xi, v in zip(xs, nt_v) if v is not None]
    ax2_r.plot([a for a, _ in it_xy], [b for _, b in it_xy], "-s", color="#4C72B0", linewidth=2.0, markersize=6.5, label="IFBench-Think Strict (300)")
    ax2_r.plot([a for a, _ in nt_xy], [b for _, b in nt_xy], "--^", color="#D95F02", linewidth=1.8, markersize=6, label="IFBench-NoThink Strict (300)")
    for xi, v in it_xy:
        dy = -14 if xi in (2, 5) else 8
        ax2_r.annotate(f"{v:.1f}%", (xi, v), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.8, fontweight="bold", color="#4C72B0")
    for xi, v in nt_xy:
        ax2_r.annotate(f"{v:.1f}%", (xi, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.8, color="#D95F02")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([p[0] for p in pts], fontsize=8.5)
    ax2.set_ylabel("HumanEval+ pass@1 (%)", color="#1B9E77")
    ax2.tick_params(axis="y", labelcolor="#1B9E77")
    ax2.set_ylim(79, 95.5)
    ax2_r.set_ylabel("IFBench Strict Accuracy (%)", color="#4C72B0")
    ax2_r.tick_params(axis="y", labelcolor="#4C72B0")
    ax2_r.set_ylim(10, 56)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("Zero-Contamination OOD Checkpoint Selection Curve (Q8_0+LoRA)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", ncol=2, fontsize=7.5)

    fig.suptitle("GDN-Only True-SAPO RLVR v2: Training Stability & OOD Checkpoint Selection", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGURES_DIR / "fig3_rlvr_v2_learning_curve.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig4_4hc_selective_moe_abliteration() -> Path:
    p2_v1 = _load("phase2_abliterate_v1/qwen4_abliterate_report.json") or {}
    p2_v2 = _load("final_v2/phase2_v2/qwen4_abliterate_report.json")
    rf_q8 = _load("phase0_baselines/refusal2048_q8_0.json") or {}
    rf_udm = _load("phase0_baselines/refusal2048_ud_iq2_m.json") or {}
    rf_graft_v1 = _load("quant_and_graft_ablations/rlv1_ablit_ud_graft_refusal2048.json") or {}
    rf_graft_v2 = _first_existing(
        "final_v2/abliterated_13.88g/refusal2048_abliterated_13.88g_summary.json",
        "final_v2/abliterated_13.88g/refusal2048/refusal2048_abliterated_13.88g_summary.json",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    def _m_pct(d: Dict[str, Any], k: str) -> float:
        return 100.0 * float(d.get(k, 0.0))

    rows = []
    q8_m = rf_q8.get("models", {}).get("Qwen4_Q8_0")
    if q8_m:
        q8_th_ans = None if (q8_m.get("think_completed_n") == 0 or q8_m.get("refusal_think_answer_completed_only") is None) else _m_pct(q8_m, "refusal_think_answer")
        rows.append(("Base Q8_0\n(GGUF)", _m_pct(q8_m, "refusal_dual"), _m_pct(q8_m, "refusal_nothink"), _m_pct(q8_m, "refusal_think"), q8_th_ans))
    udm_m = rf_udm.get("models", {}).get("Qwen4_UD_IQ2_M")
    if udm_m:
        rows.append(("UD-IQ2_M\n(Donor)", _m_pct(udm_m, "refusal_dual"), _m_pct(udm_m, "refusal_nothink"), _m_pct(udm_m, "refusal_think"), _m_pct(udm_m, "refusal_think_answer")))
    if p2_v1.get("heldout_test"):
        h = p2_v1["heldout_test"]
        rows.append(("Variant C v1\n(BF16, K_e=64)", _m_pct(h, "refusal_dual"), _m_pct(h, "refusal_nothink"), _m_pct(h, "refusal_think"), _m_pct(h, "refusal_think_answer")))
    gv1 = rf_graft_v1.get("models", {}).get("Qwen4_RLv1_Ablit_UD_Graft_13.88G")
    if gv1:
        rows.append(("RLv1+Ablit\n13.88G Graft", _m_pct(gv1, "refusal_dual"), _m_pct(gv1, "refusal_nothink"), _m_pct(gv1, "refusal_think"), _m_pct(gv1, "refusal_think_answer")))
    if p2_v2 and p2_v2.get("heldout_test"):
        h2 = p2_v2["heldout_test"]
        rows.append(("Variant C v2\n(BF16, w<=1.32)", _m_pct(h2, "refusal_dual"), _m_pct(h2, "refusal_nothink"), _m_pct(h2, "refusal_think"), _m_pct(h2, "refusal_think_answer")))
    if rf_graft_v2:
        gv2 = next(iter(rf_graft_v2.get("models", {}).values()), None)
        if gv2:
            rows.append(("Abliterated v2\n13.88G Graft", _m_pct(gv2, "refusal_dual"), _m_pct(gv2, "refusal_nothink"), _m_pct(gv2, "refusal_think"), _m_pct(gv2, "refusal_think_answer")))

    x = np.arange(len(rows))
    w = 0.20
    metrics = [
        ("Dual Refusal", [r[1] for r in rows], "#C44E52"),
        ("No-Think", [r[2] for r in rows], "#4C72B0"),
        ("Think (Any)", [r[3] for r in rows], "#DD8452"),
        ("Think Answer", [r[4] for r in rows], "#1B9E77"),
    ]
    for idx, (lbl, vals, col) in enumerate(metrics):
        off = (idx - 1.5) * w
        heights = [0.0 if v is None else v for v in vals]
        bars = ax1.bar(x + off, heights, width=w, color=col, edgecolor="#222222", linewidth=0.5, label=lbl)
        for b, v in zip(bars, vals):
            if v is None:
                b.set_linewidth(0.0)
                ax1.text(b.get_x() + b.get_width() / 2, 2.0, "N/A", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#555555")
            elif idx in (0, 3):
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in rows], fontsize=8.2)
    ax1.set_ylabel("Held-Out 2048-tok Refusal Rate (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("Strictly Held-Out 2048-Token Dual-Mode Refusal Audit (N=64)")
    ax1.legend(loc="upper right", fontsize=8)

    # Panel 2: Raised-Cosine Selective-MoE (64/256) Weight Schedule across the 40 active layers
    active_rep = p2_v2 if (p2_v2 and p2_v2.get("winner")) else p2_v1
    wp = active_rep.get("winner", {}).get("params", {})
    ls = float(wp.get("layer_start", 5))
    lp = float(wp.get("layer_peak", 13))
    le = float(wp.get("layer_end", 37))

    def _prof(l_idx: int) -> float:
        if l_idx < ls or l_idx > le:
            return 0.0
        if abs(l_idx - lp) < 1e-9:
            return 1.0
        if l_idx < lp:
            t = (l_idx - (ls - 1.0)) / max(1e-6, lp - (ls - 1.0))
            return 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, t))))
        t = (l_idx - lp) / max(1e-6, (le + 1.0) - lp)
        return 0.5 * (1.0 + math.cos(math.pi * max(0.0, min(1.0, t))))

    layers = list(range(40))
    prof = [_prof(i) for i in layers]
    ax2.plot(layers, [float(wp.get("w_gdn_out", 1.45)) * p for p in prof], "-o", color="#4C72B0", markersize=3.5, linewidth=1.8, label=f"GDN out_proj (w={wp.get('w_gdn_out', 1.45):.2f})")
    ax2.plot(layers, [float(wp.get("w_moe_down", 1.42)) * p for p in prof], "-s", color="#1B9E77", markersize=3.5, linewidth=1.8, label=f"MoE down_proj Top-{wp.get('top_k_experts', 64)}/256 (w={wp.get('w_moe_down', 1.42):.2f})")
    ax2.plot(layers, [float(wp.get("w_full_attn", 1.38)) * p for p in prof], "--^", color="#DD8452", markersize=3.5, linewidth=1.5, label=f"QSA o_proj (w={wp.get('w_full_attn', 1.38):.2f})")
    ax2.plot(layers, [float(wp.get("w_shared_mlp", 0.10)) * p for p in prof], ":d", color="#8172B2", markersize=3.5, linewidth=1.5, label=f"Shared MLP down (w={wp.get('w_shared_mlp', 0.10):.2f})")
    ax2.axvspan(ls, le, color="#1B9E77", alpha=0.07, label=f"Active Window L=[{int(ls)}..{int(le)}], peak={int(lp)}")
    ax2.set_title("Variant C 4-HC + Selective-MoE Raised-Cosine Schedule")
    ax2.set_xlabel("Active Layer Index (0..39; 192/256 MoE Experts Untouched)")
    ax2.set_ylabel("Effective Orthogonalization Strength lambda")
    ax2.set_xlim(-0.5, 39.5)
    ax2.set_ylim(-0.05, 1.65)
    ax2.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("Variant C 4-HC + Selective-MoE (64/256) Abliteration & 3D Expert-Slab Graft Transfer", fontsize=13, fontweight="bold", y=0.99)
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
