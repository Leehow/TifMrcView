#!/usr/bin/env python3
"""Generate publication-grade Task 4 figures from docs/methods/missing_wedge_method/benchmarks/task4_ablation_audit.json."""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

REPO_ROOT = Path("/Users/haoli/leehow/tifview/.claude/worktrees/agy-wedge-quality")
AUDIT_PATH = REPO_ROOT / "docs/methods/missing_wedge_method/benchmarks/task4_ablation_audit.json"
BENCH_DIR = REPO_ROOT / "docs/methods/missing_wedge_method/benchmarks"
ART_DIR = Path("/Users/haoli/.gemini/antigravity/brain/12152267-cc7c-4122-b812-6fe48a7f63bc")
SCRATCH_DIR = ART_DIR / "scratch"
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "gray": "#7F8C8D",
    "dark": "#2C3E50",
    "lightgray": "#CBD5E1",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def parse_step_profile(prof_str: str) -> dict:
    out = {}
    for k, v in re.findall(r"(\w+)=([0-9.]+)ms", prof_str):
        out[k] = float(v)
    return out


def save_dual_jpg(fig, name: str):
    """Save crisp 300 DPI JPEG (<= 250 KB, also make grayscale preview for CVD/print QA)."""
    png_tmp = SCRATCH_DIR / f"{name}.png"
    fig.savefig(png_tmp, dpi=220, bbox_inches="tight", facecolor="white")
    im = Image.open(png_tmp).convert("RGB")
    for dst_dir in (BENCH_DIR, ART_DIR):
        out_jpg = dst_dir / f"{name}.jpg"
        im.save(out_jpg, "JPEG", quality=92, optimize=True, progressive=True)
    # Grayscale QC copy
    im.convert("L").save(SCRATCH_DIR / f"{name}_gray.png")
    sz = (BENCH_DIR / f"{name}.jpg").stat().st_size
    print(f"Saved {name}.jpg ({im.size[0]}x{im.size[1]}, {sz/1024:.1f} KB)")


def make_fig1_gpu_opt(audit: dict):
    p1 = audit["phase1_gpu"]
    p1b = audit["phase1b_optAD"]
    p3 = audit["phase3_real"]
    xref = audit["cross_task_references"]
    cb_before = audit["conv_bench_ablation"]["before_a58c1d6"]
    cb_after = audit["conv_bench_ablation"]["after_b38a7c6"]

    fig = plt.figure(figsize=(18.0, 8.1))
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.10, 1.05],
        height_ratios=[1.35, 0.88],
        wspace=0.46, hspace=0.44,
    )

    # ---- Panel A: Full training step waterfall (bin2 + bin1 vs PyTorch+cuDNN) ----
    axA = fig.add_subplot(gs[0, 0])
    labels_a = [
        "Wave-7\nFP16\n(G0)",
        "+S1\nBF16\n(G4)",
        "+Opt A–C\nFP16\n(B0b)",
        "+Opt A–D\nFP16\n(B0)",
        "+Opt A–D\nBF16\n(B4)",
        "bin1 Old\nCPU-crop\n(P1)",
        "bin1 +S2\nGPU-slab\n(G5)",
        "bin1\nOpt A–D\nFP16",
        "bin1\nOpt A–D\nBF16",
    ]
    vals_a = [
        p1["G0_r7_fp16_clean"]["measures_mean"]["step_ms_mean"],
        p1["G4_bf16_settle50"]["measures_mean"]["step_ms_mean"],
        p3["B0b_ts01_nofft_600"]["measures_mean"]["step_ms_mean"],
        p3["B0_ts01_base_3k"]["measures_mean"]["step_ms_mean"],
        p3["B4_ts01_bf16_3k"]["measures_mean"]["step_ms_mean"],
        xref["task3_P1_single_scale_bin1_6k_step_ms"],
        p1["G5_bin1_gpu_fp16"]["measures_mean"]["step_ms_mean"],
        p3["C0_bin1_skip_off_3k"]["measures_mean"]["step_ms_mean"],
        p1b["G12_optAD_bin1_bf16"]["measures_mean"]["step_ms_mean"],
    ]
    colors_a = [
        OI["gray"], OI["sky"], OI["blue"], OI["teal"], OI["orange"],
        "#94A3B8", OI["sky"], OI["teal"], OI["orange"],
    ]
    xpos = np.array([0, 1, 2, 3, 4, 5.4, 6.4, 7.4, 8.4])
    axA.bar(xpos, vals_a, width=0.72, color=colors_a, edgecolor="#1E293B", linewidth=0.75, zorder=3)

    pt_ms = xref["task2_PT_tmv_2.4M_c64_b4_fullstep_amp_ms"]
    axA.axhline(pt_ms, color=OI["vermilion"], linestyle="--", linewidth=1.6, zorder=4)
    axA.annotate(
        f"PyTorch+cuDNN full step: {pt_ms:.2f} ms\n(B4 pure Rust+CubeCL = +0.9% parity!)",
        xy=(4.0, pt_ms), xytext=(2.85, 85.0),
        ha="center", va="center", fontsize=7.9, fontweight="bold", color=OI["vermilion"],
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=OI["vermilion"], lw=0.85, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.2, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    axA.axvline(4.7, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=2)
    axA.text(2.0, 118.5, "TS_01 bin2 (463×479×240)", ha="center", fontsize=8.8, fontweight="bold", color="#334155")
    axA.text(6.9, 118.5, "TS_01 bin1 (927×959×480, 426M vox)", ha="center", fontsize=8.8, fontweight="bold", color="#334155")

    speedup_tags = {
        3: "1.69×\n81%",
        4: "1.84×\n85%",
        7: "1.85×\n8.1G",
        8: "1.85×\n8.1G",
    }
    for i, (x, v) in enumerate(zip(xpos, vals_a)):
        axA.text(x, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0F172A")
        if i in speedup_tags:
            axA.text(x, v * 0.44, speedup_tags[i], ha="center", va="center", fontsize=7.1, fontweight="bold", color="white")

    axA.set_xticks(xpos)
    axA.set_xticklabels(labels_a, fontsize=7.7)
    axA.set_ylabel("Clean Training Step Time (ms/step)")
    axA.set_ylim(0, 127)
    axA.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.set_title("A. End-to-End Training Step Speedup on A100 (64³, b=4, BN)", loc="left", pad=8)

    # ---- Panel B: GPU-Synced 9-Phase Step Profile (G0 Wave-7 vs G7 Opt A+B+C) ----
    axB = fig.add_subplot(gs[1, 0])
    prof_g0 = parse_step_profile(p1["G0_r7_fp16_prof"]["extras"]["step_profile"])
    prof_g7 = parse_step_profile(p1b["G7_optABC_nofft_prof"]["extras"]["step_profile"])

    phases = [
        ("bwd", "Backward (bwd)", OI["vermilion"]),
        ("refill", "Teacher refill", OI["blue"]),
        ("fwd", "Forward (fwd)", OI["teal"]),
        ("turn_cut", "Rotate + spectral cut", OI["orange"]),
        ("opt_step", "AdamW + EMA + loss + crop", OI["purple"]),
    ]

    def group_vals(pr):
        return [
            pr["bwd"],
            pr["refill"],
            pr["fwd"],
            pr["turn_cut"],
            pr["opt_step"] + pr["ema"] + pr["loss"] + pr["crop"] + pr["settle"],
        ]

    rows_b = [
        ("G0 Wave-7 FP16\n(101.4 ms synced)", group_vals(prof_g0)),
        ("G7 Opt A–C FP16\n(65.2 ms synced)", group_vals(prof_g7)),
    ]
    y_b = np.array([1, 0])
    for row_idx, (_, vals_r) in enumerate(rows_b):
        left = 0.0
        for (_, pname, col), v in zip(phases, vals_r):
            lbl = pname if row_idx == 0 else None
            axB.barh(y_b[row_idx], v, left=left, height=0.48, color=col, edgecolor="white", linewidth=0.8, label=lbl, zorder=3)
            if v >= 6.0:
                axB.text(left + v / 2, y_b[row_idx], f"{v:.1f}", ha="center", va="center", color="white", fontsize=8.1, fontweight="bold", zorder=4)
            elif v >= 3.2:
                axB.text(left + v / 2, y_b[row_idx], f"{v:.1f}", ha="center", va="center", color="#0F172A", fontsize=7.4, fontweight="bold", zorder=4)
            left += v
        axB.text(left + 1.4, y_b[row_idx], f"{left:.1f} ms", ha="left", va="center", fontsize=8.6, fontweight="bold", color="#0F172A")

    axB.annotate(
        "bwd: 56.5 → 28.8 ms (-49.0%)\nturn_cut: 8.8 → 3.5 ms (-60.4%)\nfwd: 12.0 → 9.2 ms (-23.7%)",
        xy=(65.4, -0.18), xytext=(83.0, -0.08),
        ha="left", va="center", fontsize=7.6, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F0FDF4", ec=OI["teal"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=OI["teal"], lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    axB.set_yticks(y_b)
    axB.set_yticklabels([r[0] for r in rows_b], fontsize=8.3, fontweight="bold")
    axB.set_xlabel("GPU-Synchronized Phase Time (ms/step, 50-step mean; clean B0 adds cubek-fft -1.8 ms)")
    axB.set_xlim(0, 134)
    axB.set_ylim(-0.62, 1.55)
    axB.legend(loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=3, frameon=False, fontsize=7.9)
    axB.grid(axis="x", linestyle=":", alpha=0.55, zorder=0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.set_title("B. GPU-Synced 9-Phase Step Profile Attribution (Exact Synced Timing)", loc="left", pad=26)

    # ---- Panel C: conv_bench Operator Attribution (Before a58c1d6 vs After b38a7c6) ----
    axC = fig.add_subplot(gs[:, 1])

    bf_f16 = cb_before["fp16"]["summary"]["auto"]
    af_f16 = cb_after["fp16"]["summary"]["auto"]
    bf_bf16 = cb_before["bf16"]["summary"]["auto"]
    af_bf16 = cb_after["bf16"]["summary"]["auto"]

    bf_l16 = cb_before["fp16"]["layers"]
    af_l16 = cb_after["fp16"]["layers"]
    bf_lbf = cb_before["bf16"]["layers"]
    af_lbf = cb_after["bf16"]["layers"]

    op_specs = [
        ("Opt A · pool xgrad 16×64³", af_l16["xgrad 4x16x64x64x64>16 k2 s2 p0"]["candidates_ms"]["burn"], af_l16["xgrad 4x16x64x64x64>16 k2 s2 p0"]["picked_ms"], "patch"),
        ("Opt A · pool xgrad 32×32³", af_l16["xgrad 4x32x32x32x32>32 k2 s2 p0"]["candidates_ms"]["burn"], af_l16["xgrad 4x32x32x32x32>32 k2 s2 p0"]["picked_ms"], "patch"),
        ("Opt A · pool xgrad 64×16³", af_l16["xgrad 4x64x16x16x16>64 k2 s2 p0"]["candidates_ms"]["burn"], af_l16["xgrad 4x64x16x16x16>64 k2 s2 p0"]["picked_ms"], "patch"),
        ("Opt B · wgrad 32×64³>16 k3", bf_l16["wgrad 4x32x64x64x64>16 k3 s1 p1"]["picked_ms"], af_l16["wgrad 4x32x64x64x64>16 k3 s1 p1"]["picked_ms"], "tc-splitk"),
        ("Opt B · wgrad 16×64³>16 (×4)", bf_l16["wgrad 4x16x64x64x64>16 k3 s1 p1"]["picked_ms"], af_l16["wgrad 4x16x64x64x64>16 k3 s1 p1"]["picked_ms"], "tc-splitk"),
        ("Opt B · wgrad 64×32³>32 k3", bf_l16["wgrad 4x64x32x32x32>32 k3 s1 p1"]["picked_ms"], af_l16["wgrad 4x64x32x32x32>32 k3 s1 p1"]["picked_ms"], "tc-splitk"),
        ("Opt B · wgrad 32×32³>128 k2", bf_l16["wgrad 4x32x32x32x32>128 k2 s1 p1"]["picked_ms"], af_l16["wgrad 4x32x32x32x32>128 k2 s1 p1"]["picked_ms"], "tc-splitk"),
        ("Opt B · wgrad 32×32³>32 (×4)", bf_l16["wgrad 4x32x32x32x32>32 k3 s1 p1"]["picked_ms"], af_l16["wgrad 4x32x32x32x32>32 k3 s1 p1"]["picked_ms"], "tc-splitk"),
        ("Opt B · wgrad 16×64³ k2s2", bf_l16["wgrad 4x16x64x64x64>16 k2 s2 p0"]["picked_ms"], af_l16["wgrad 4x16x64x64x64>16 k2 s2 p0"]["picked_ms"], "tc-splitk"),
        ("Opt B · wgrad 16×32³>32 k3", bf_l16["wgrad 4x16x32x32x32>32 k3 s1 p1"]["picked_ms"], af_l16["wgrad 4x16x32x32x32>32 k3 s1 p1"]["picked_ms"], "tc-splitk"),
        ("Opt B · fwd 1×64³>16 BF16", bf_lbf["fwd 4x1x64x64x64>16 k3 s1 p1"]["picked_ms"], af_lbf["fwd 4x1x64x64x64>16 k3 s1 p1"]["picked_ms"], "direct"),
    ]

    y_c = np.arange(len(op_specs))[::-1]
    h = 0.36
    bef_vals = [x[1] for x in op_specs]
    aft_vals = [x[2] for x in op_specs]
    op_names = [x[0] for x in op_specs]
    alg_tags = [x[3] for x in op_specs]

    axC.barh(y_c + h / 2, bef_vals, height=h, color="#94A3B8", edgecolor="#334155", linewidth=0.6, label="Before (Wave-7 / a58c1d6)", zorder=3)
    aft_cols = [OI["orange"] if t == "patch" else (OI["teal"] if t == "tc-splitk" else OI["blue"]) for t in alg_tags]
    axC.barh(y_c - h / 2, aft_vals, height=h, color=aft_cols, edgecolor="#0F172A", linewidth=0.6, label="After Opt A–B (b38a7c6: orange=patch, teal=tc-splitk, blue=direct)", zorder=3)

    for yi, bv, av, tag in zip(y_c, bef_vals, aft_vals, alg_tags):
        sp = bv / av
        axC.text(
            bv + 0.10, yi,
            f"{bv:.2f} → {av:.2f} ms ({sp:.2f}×, {tag})",
            ha="left", va="center", fontsize=7.9, fontweight="bold",
            color=OI["vermilion"] if sp >= 2.5 else "#0F172A",
        )

    summary_box = (
        f"Full 3D U-Net conv_bench (64³, b=4, n_conv=2, norm=None):\n"
        f"• FP16 auto:  step {bf_f16['step_ms']:.1f} → {af_f16['step_ms']:.1f} ms ({bf_f16['step_ms']/af_f16['step_ms']:.2f}×) | bwd {bf_f16['bwd_ms']:.1f} → {af_f16['bwd_ms']:.1f} ms ({bf_f16['bwd_ms']/af_f16['bwd_ms']:.2f}×)\n"
        f"• BF16 auto:  step {bf_bf16['step_ms']:.1f} → {af_bf16['step_ms']:.1f} ms ({bf_bf16['step_ms']/af_bf16['step_ms']:.2f}×) | bwd {bf_bf16['bwd_ms']:.1f} → {af_bf16['bwd_ms']:.1f} ms ({bf_bf16['bwd_ms']/af_bf16['bwd_ms']:.2f}×)\n"
        f"• Naive Burn baseline (direct/flip/grouped): 803.7 ms/step (32.1× slower than BF16 auto)"
    )
    axC.text(
        0.02, 0.99, summary_box, transform=axC.transAxes,
        ha="left", va="top", fontsize=7.8, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec="#475569", lw=0.9),
        zorder=5,
    )

    axC.set_yticks(y_c)
    axC.set_yticklabels(op_names, fontsize=8.2)
    axC.set_xlabel("Kernel Latency per Call on NVIDIA A100-SXM4-80GB (ms)")
    axC.set_xlim(0, 9.0)
    axC.set_ylim(-0.7, len(op_specs) + 1.85)
    axC.legend(loc="lower center", bbox_to_anchor=(0.48, -0.145), ncol=1, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    axC.grid(axis="x", linestyle=":", alpha=0.55, zorder=0)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)
    axC.set_title("C. Custom CubeCL Operator Attribution (conv_bench: a58c1d6 → b38a7c6)", loc="left", pad=8)

    fig.suptitle(
        "Task 4 GPU Systems Optimization: Pure Rust + CubeCL Achieves PyTorch+cuDNN Speed Parity (Zero cuDNN/cuBLAS/cuFFT)",
        fontsize=13.2, fontweight="bold", y=0.985, color="#0F172A",
    )
    save_dual_jpg(fig, "fig_task4_gpu_opt")
    plt.close(fig)


def make_fig2_math_ablation(audit: dict):
    p2 = audit["phase2_phantom"]
    p3 = audit["phase3_real"]
    e7 = audit["phase3_eval_7d"]
    sta = audit["phase3_c0_c1_sta"]
    xref = audit["cross_task_references"]

    fig = plt.figure(figsize=(17.5, 6.5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.08, 1.28], wspace=0.30)

    # ---- Panel A: Gate A Synthetic Phantom (A0..A5, 2 seeds, 2000 steps) ----
    axA = fig.add_subplot(gs[0, 0])
    a0 = p2["A0_phantom_base"]["measures_mean"]
    a_items = [
        ("A1: M1 Proj\n(Falsified)", "A1_phantom_M1_proj"),
        ("A5: M1+M2\n(Falsified)", "A5_phantom_M1_M2"),
        ("A4: S1 BF16\n(7-bit prec.)", "A4_phantom_bf16"),
        ("A2: M2 Refill\n(Neutral)", "A2_phantom_M2_refill"),
        ("A3: M4 SplitBN\n(#1 Held)", "A3_phantom_M4_splitbn"),
    ]
    y_a = np.arange(len(a_items))
    d_held = [(p2[k]["measures_mean"]["held_frc"] - a0["held_frc"]) * 1000.0 for _, k in a_items]
    d_miss = [(p2[k]["measures_mean"]["missing_corr"] - a0["missing_corr"]) * 1000.0 for _, k in a_items]
    rods_pct = [(p2[k]["measures_mean"]["rods_unrelated_power"] / a0["rods_unrelated_power"] - 1.0) * 100.0 for _, k in a_items]

    h = 0.34
    axA.axvline(0, color="#334155", linewidth=1.0, zorder=2)
    axA.barh(y_a + h / 2, d_held, height=h, color=OI["blue"], edgecolor="#1E293B", lw=0.6, label="Δ Held-Out FRC (×10⁻³)", zorder=3)
    axA.barh(y_a - h / 2, d_miss, height=h, color=OI["orange"], edgecolor="#1E293B", lw=0.6, label="Δ Missing-Wedge Corr (×10⁻³)", zorder=3)

    for yi, dh, dm, rp in zip(y_a, d_held, d_miss, rods_pct):
        col_r = OI["vermilion"] if rp > 15 else ("#9A3412" if rp > 5 else "#334155")
        axA.text(
            3.3, yi,
            f"rods err:\n{rp:+.1f}%",
            ha="left", va="center", fontsize=7.6, fontweight="bold", color=col_r,
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB" if rp > 5 else "#F8FAFC", ec=col_r, lw=0.65),
        )
        axA.text(dh + (0.25 if dh >= 0 else -0.25), yi + h / 2, f"{dh:+.1f}", ha="left" if dh >= 0 else "right", va="center", fontsize=7.5, fontweight="bold", color=OI["blue"])
        axA.text(dm + (0.25 if dm >= 0 else -0.25), yi - h / 2, f"{dm:+.1f}", ha="left" if dm >= 0 else "right", va="center", fontsize=7.5, fontweight="bold", color="#B45309")

    axA.set_yticks(y_a)
    axA.set_yticklabels([x[0] for x in a_items], fontsize=8.3)
    axA.set_xlabel("Change vs A0 Baseline (×10⁻³; >0 is better)")
    axA.set_xlim(-11.8, 7.6)
    axA.set_ylim(-0.62, len(a_items) - 0.15)
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.7)
    axA.grid(axis="x", linestyle=":", alpha=0.55, zorder=0)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.set_title("A. Gate A: Synthetic Phantom (2 seeds, 2k steps)\nA0 Base: held=0.8822, miss_c=0.8204, rods=0.110", loc="left", fontsize=10.1, pad=8)

    # ---- Panel B: Gate B Real TS_01 bin2 (3k steps): Pareto Speed vs Held-Out FRC ----
    axB = fig.add_subplot(gs[0, 1])
    b_specs = [
        ("B0 Base FP16\n(Default)", "B0_ts01_base_3k", OI["blue"], "o", (10, -24)),
        ("B1 M1 Proj\n(Falsified -0.010)", "B1_ts01_M1_proj_3k", OI["vermilion"], "X", (10, -10)),
        ("B2 M2 Refill\n(#1 Held & -3.2ms)", "B2_ts01_M2_refill_3k", OI["teal"], "D", (10, 8)),
        ("B3 M4 SplitBN\n(#1 Used 0.639,\nz_elong 1.75)", "B3_ts01_M4_splitbn_3k", OI["purple"], "s", (-104, 12)),
        ("B4 S1 BF16\n(#1 Speed 53.0ms,\nbio_hf 0.852)", "B4_ts01_bf16_3k", OI["orange"], "^", (12, -24)),
    ]

    pt_ms = xref["task2_PT_tmv_2.4M_c64_b4_fullstep_amp_ms"]
    axB.axvline(pt_ms, color=OI["vermilion"], linestyle="--", linewidth=1.3, zorder=2)
    axB.text(pt_ms + 1.2, 0.4646, f"PyTorch+cuDNN\n{pt_ms:.2f} ms", fontsize=7.6, color=OI["vermilion"], fontweight="bold", va="bottom")

    for lbl, key, col, mk, offset in b_specs:
        ms = p3[key]["measures_mean"]["step_ms_mean"]
        hf = p3[key]["measures_mean"]["held_frc"]
        uf = p3[key]["measures_mean"]["used_frc"]
        sph = e7[key]["dim2_dim3_spectral"]["fsc3d_sphericity_0.5"]
        axB.scatter(ms, hf, s=115, color=col, marker=mk, edgecolor="#0F172A", linewidth=0.9, zorder=5)
        extra = f"\nused={uf:.3f}, sph={sph:.3f}" if key in ("B0_ts01_base_3k", "B2_ts01_M2_refill_3k") else ""
        axB.annotate(
            f"{lbl}{extra}",
            xy=(ms, hf), xytext=offset, textcoords="offset points",
            fontsize=7.6, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=0.85, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9),
            zorder=6,
        )

    axB.set_xlabel("Training Step Time (ms/step, lower is faster)")
    axB.set_ylabel("Held-Out Tilt FRC (+42.3°..+61.0°, higher is better)")
    axB.set_xlim(46, 144)
    axB.set_ylim(0.4640, 0.4805)
    axB.grid(True, linestyle=":", alpha=0.55, zorder=0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.set_title("B. Gate B: Real EMPIAR-10164 TS_01 bin2 (3k steps)\nSpeed–Accuracy Pareto Frontier", loc="left", fontsize=10.1, pad=8)

    # ---- Panel C: Gate C Real TS_01 bin1 (-10.63 dB, 3k steps): C0 Off vs C1 M3 Wiener ----
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], height_ratios=[1.05, 1.0], hspace=0.48)
    axC1 = fig.add_subplot(gs_c[0])
    axC2 = fig.add_subplot(gs_c[1])

    c0_m = p3["C0_bin1_skip_off_3k"]["measures_mean"]
    c1_m = p3["C1_bin1_M3_wiener_3k"]["measures_mean"]

    bands = [
        ("Overall", "held_frc"),
        ("b1\n0.02–0.05", "held_frc_0.02-0.05"),
        ("b2\n0.05–0.10", "held_frc_0.05-0.1"),
        ("b3\n0.10–0.20", "held_frc_0.1-0.2"),
        ("b4\n0.20–0.35", "held_frc_0.2-0.35"),
    ]
    x_c1 = np.arange(len(bands))
    w = 0.36
    v0 = [c0_m[k] for _, k in bands]
    v1 = [c1_m[k] for _, k in bands]

    axC1.bar(x_c1 - w / 2, v0, width=w, color="#94A3B8", edgecolor="#1E293B", lw=0.65, label="C0: SkipKind::Off (Auto prev.)", zorder=3)
    axC1.bar(x_c1 + w / 2, v1, width=w, color=OI["teal"], edgecolor="#0F172A", lw=0.65, label="C1: M3 SkipKind::Wiener (7³ FIR)", zorder=3)
    for xi, a, b in zip(x_c1, v0, v1):
        pct = (b / a - 1.0) * 100.0
        axC1.text(xi + w / 2, b + 0.018, f"{pct:+.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=OI["teal"])

    axC1.set_xticks(x_c1)
    axC1.set_xticklabels([b[0] for b in bands], fontsize=8.0)
    axC1.set_ylabel("Held-Out Tilt FRC")
    axC1.set_ylim(0, 0.85)
    axC1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)
    axC1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    axC1.spines["top"].set_visible(False)
    axC1.spines["right"].set_visible(False)
    axC1.set_title("C. Gate C: Real TS_01 bin1 (-10.63 dB, 3k steps) — M3 Wiener Skip\nWins ALL 4 Held-Out FRC Shells (+4.8% overall, +17.8% HF)", loc="left", fontsize=9.8, pad=6)

    c0_hf = e7["C0_bin1_skip_off_3k"]["dim_hf_preservation"]
    c1_hf = e7["C1_bin1_M3_wiener_3k"]["dim_hf_preservation"]
    c0_sta = sta["C0_bin1_skip_off_3k"]
    c1_sta = sta["C1_bin1_M3_wiener_3k"]

    c2_metrics = [
        ("Bio-HF Ret.\n(0.20–0.35)", c0_hf["bio_hf_ret_0.20_0.35"], c1_hf["bio_hf_ret_0.20_0.35"], True),
        ("FG Laplacian\nCorr", c0_hf["bio_fg_lap_corr"], c1_hf["bio_fg_lap_corr"], True),
        ("Raw HF FSC\n(0.35–0.42)", c0_hf["bio_hf_fsc_to_raw_known"]["0.35-0.42"], c1_hf["bio_hf_fsc_to_raw_known"]["0.35-0.42"], True),
        ("STA Norm\nErr (↓better)", c0_sta["align_normal_err_med_deg"], c1_sta["align_normal_err_med_deg"], False),
        ("STA Joint\nRecall", c0_sta["align_joint_recall_12deg_16A"], c1_sta["align_joint_recall_12deg_16A"], True),
        ("STA Pick\nAUPRC*", c0_sta["picking_auprc"], c1_sta["picking_auprc"], True),
    ]
    x_c2 = np.arange(len(c2_metrics))
    rel_pcts = []
    lbl_strs = []
    bar_cols = []
    for name, val0, val1, higher_better in c2_metrics:
        pct = (val1 / val0 - 1.0) * 100.0 if higher_better else (val0 - val1) / val0 * 100.0
        rel_pcts.append(pct)
        bar_cols.append(OI["teal"] if pct >= 0 else OI["vermilion"])
        if "Norm" in name:
            lbl_strs.append(f"{val0:.2f}°→{val1:.2f}°\n({pct:+.1f}%)")
        elif "Joint" in name:
            lbl_strs.append(f"{val0*100:.1f}→{val1*100:.1f}%\n(+1.25pp)")
        else:
            lbl_strs.append(f"{val0:.3f}→{val1:.3f}\n({pct:+.1f}%)")

    axC2.axhline(0, color="#334155", linewidth=0.9, zorder=2)
    axC2.bar(x_c2, rel_pcts, width=0.58, color=bar_cols, edgecolor="#0F172A", lw=0.65, zorder=3)
    for xi, pct, ls in zip(x_c2, rel_pcts, lbl_strs):
        if pct >= 0:
            axC2.text(xi, pct + 4.5, ls, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0F172A")
        else:
            axC2.text(xi, pct - 4.5, ls, ha="center", va="top", fontsize=6.9, fontweight="bold", color=OI["vermilion"])

    axC2.set_xticks(x_c2)
    axC2.set_xticklabels([m[0] for m in c2_metrics], fontsize=7.3)
    axC2.set_ylabel("Improvement (%)")
    axC2.set_ylim(-42, 198)
    axC2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    axC2.spines["top"].set_visible(False)
    axC2.spines["right"].set_visible(False)
    axC2.set_title("7D HF Fidelity & RELION-5 STA (*Off smooths bg → higher Pick AUPRC, loses 94.4% HF)", loc="left", fontsize=8.3, pad=4)

    fig.suptitle(
        "Task 4 Mathematical Hypothesis Audit: Honest Falsification (M1) & Extreme Low-SNR Breakthrough (M3 Wiener Skip)",
        fontsize=12.8, fontweight="bold", y=0.995, color="#0F172A",
    )
    save_dual_jpg(fig, "fig_task4_math_ablation")
    plt.close(fig)


def main():
    audit = json.loads(AUDIT_PATH.read_text())
    make_fig1_gpu_opt(audit)
    make_fig2_math_ablation(audit)


if __name__ == "__main__":
    main()
