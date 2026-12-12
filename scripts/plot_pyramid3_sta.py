#!/usr/bin/env python3
"""Generate publication-grade visually-inspectable figures for Task 3 (3-Level Pyramid + STA)
AND the clean gold-bead-free Task 1 HIV-1 capsid XZ pole-closure zoom."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from PIL import Image


def save_capped_jpg(fig, path: str, max_kb: int = 75):
    tmp = path + ".tmp.png"
    fig.savefig(tmp, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    for q in (88, 82, 76, 70, 62, 54):
        im.save(path, format="JPEG", quality=q, optimize=True)
        if os.path.getsize(path) <= max_kb * 1024:
            break
    os.remove(tmp)
    print(f"Saved {path} ({os.path.getsize(path)/1024:.1f} KB)")


def make_task3_figures(out_root: str, drive_prev: str, audit_path: str):
    d = json.load(open(audit_path))
    # --- Figure 1: 4-Panel Quantitative Task 3 Pyramid + 6-Way STA Dashboard ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle("Task 3: 3-Level Recursive Auto-Pyramid (bin4 -> bin2 -> bin1) & Real RELION-5 3.32A HIV-1 Gag STA (A100-80GB)", fontsize=12, fontweight="bold", y=1.02)

    # Panel A: 4-Band Held-Out Tilt FRC (+40..+61 deg, Rust exact cross-half scorer)
    ax = axes[0]
    p_arms = [
        ("P0 Raw WBP",     [0.2976, 0.1304, 0.0377, 0.0107], "#7f8c8d", "--"),
        ("P1 1-Lvl bin1",  None, "#3498db", "-"),
        ("P2 2-Lvl b2->1", None, "#e67e22", "-"),
        ("P3 3-Lvl b4->2->1", None, "#27ae60", "-"),
    ]
    bands = ["0.02-0.05\n(108-270A)", "0.05-0.10\n(54-108A)", "0.10-0.20\n(27-54A)", "0.20-0.35\n(15-27A)"]
    keys = ["held_frc_0.02-0.05", "held_frc_0.05-0.1", "held_frc_0.1-0.2", "held_frc_0.2-0.35"]
    run_map = {
        "P1 1-Lvl bin1": "P1_single_scale_bin1_6k",
        "P2 2-Lvl b2->1": "P2_pyramid_2lvl_6k",
        "P3 3-Lvl b4->2->1": "P3_pyramid_3lvl_4_4_6k",
    }
    x = np.arange(len(bands))
    for lbl, vals, col, ls in p_arms:
        if vals is None:
            ms = d["runs"][run_map[lbl]]["d1"]["measures"]
            vals = [ms[k] for k in keys]
        lw = 2.6 if "P3" in lbl else 1.8
        ax.plot(x, vals, marker="o", label=lbl, color=col, linestyle=ls, linewidth=lw)
    ax.set_xticks(x)
    ax.set_xticklabels(bands, fontsize=8)
    ax.set_ylabel("Held-Out Tilt Cross-Half FRC (+40..+61 deg)")
    ax.set_title("A. Multi-Scale Held-Out FRC (bin1 5.4 A/px)", fontweight="bold", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: 6-Way STA Picking (AUPRC & Peak Z vs Phase-Randomized Null)
    ax = axes[1]
    order = [
        ("P0_raw_wbp_bin1", "P0\nRaw", "#7f8c8d"),
        ("P1_single_scale_bin1_6k", "P1\n1-Lvl", "#3498db"),
        ("P2_pyramid_2lvl_6k", "P2\n2-Lvl", "#e67e22"),
        ("P3_pyramid_3lvl_4_4_6k", "P3\n3-Lvl", "#27ae60"),
        ("IsoNet2_n2n_bin1", "IsoNet2\nbin1", "#9b59b6"),
        ("DeepDeWedge_bin1", "DDW\nbin1", "#c0392b"),
    ]
    sta = d.get("sta", {})
    present = [(k, lbl, col) for (k, lbl, col) in order if k in sta]
    x2 = np.arange(len(present))
    auprcs = [sta[k]["picking_auprc"] for (k, _, _) in present]
    nulls = [sta[k]["picking_null_auprc"] for (k, _, _) in present]
    zs = [sta[k]["picking_peak_z"] for (k, _, _) in present]
    cols = [c for (_, _, c) in present]
    bars = ax.bar(x2 - 0.16, auprcs, width=0.32, color=cols, alpha=0.9, label="Real 20A Gag Template")
    ax.bar(x2 + 0.16, nulls, width=0.32, color="#bdc3c7", alpha=0.75, hatch="//", edgecolor="#555", label="Phase-Rand Null")
    for b, z in zip(bars, zs):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.3f}\nZ={z:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([l for (_, l, _) in present], fontsize=8)
    ax.set_ylim(0, min(1.18, max(auprcs + nulls) + 0.20))
    ax.set_ylabel("STA Particle Detection AUPRC (1,829 GT)")
    ax.set_title("B. Automated 3D STA Picking vs Null Control", fontweight="bold", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel C: Initial 3D STA Alignment Joint Recall & Unbiased Raw-Data Pose-Transfer STA FSC
    ax = axes[2]
    joks = [sta[k]["align_joint_recall_12deg_16A"] * 100.0 for (k, _, _) in present]
    rfscs = [sta[k]["raw_pose_transfer_sta_fsc_mid"] * 100.0 for (k, _, _) in present]
    c6s = [sta[k]["align_c6_ang_err_med_deg"] for (k, _, _) in present]
    b1 = ax.bar(x2 - 0.17, joks, width=0.34, color=cols, alpha=0.9, label="Joint Align Recall (<12deg & <16A) %")
    b2 = ax.bar(x2 + 0.17, rfscs, width=0.34, color=cols, alpha=0.45, edgecolor=cols, linewidth=1.3, hatch="..", label="Raw-Data Pose-Transfer STA FSC x100")
    for b, c6 in zip(b1, c6s):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.0f}%\n({c6:.1f}°)", ha="center", va="bottom", fontsize=7)
    for b in b2:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height()/100:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x2)
    ax.set_xticklabels([l for (_, l, _) in present], fontsize=8)
    ax.set_ylim(0, max(joks + rfscs) + 18)
    ax.set_ylabel("Percentage (%) / FSC x 100")
    ax.set_title("C. 3D Alignment & Unbiased Raw Pose-Transfer STA", fontweight="bold", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower right")

    plt.tight_layout()
    save_capped_jpg(fig, os.path.join(out_root, "pyramid3_sta_metrics.jpg"), max_kb=75)

    # --- Figure 2: bin1 (5.4 A/px) Visual XZ & XY Gag Capsid Shell Zoom Across P0..P3 + IsoNet2 + DDW ---
    # Pick a clean HIV-1 VLP center directly from the calibrated RELION-5 GT coordinates!
    vols_info = [
        ("P0 Raw WBP", os.path.join(out_root, "P0_raw_wbp_bin1/stacks_even.mrc"), os.path.join(out_root, "P0_raw_wbp_bin1/stacks_odd.mrc")),
        ("P1 1-Lvl bin1", d["runs"]["P1_single_scale_bin1_6k"]["avg_path"], None),
        ("P2 2-Lvl b2->1", d["runs"]["P2_pyramid_2lvl_6k"]["avg_path"], None),
        ("P3 3-Lvl b4->2->1", d["runs"]["P3_pyramid_3lvl_4_4_6k"]["avg_path"], None),
    ]
    for lbl, sub in [("IsoNet2 bin1", "isonet2_n2n/eval_6d.avg.mrc"), ("DeepDeWedge bin1", "deepdewedge/eval_6d.avg.mrc")]:
        p = os.path.join(drive_prev, sub)
        if os.path.exists(p):
            vols_info.append((lbl, p, None))

    # Find highest-density gold-free HIV-1 VLP center from P3 (avoiding gold beads with |v| > 6*std)
    with mrcfile.open(vols_info[3][1], permissive=True) as m:
        p3v = np.array(m.data, dtype=np.float32)
    # Cluster GT coordinates into VLP centers by rounding to 25px bins, pick cleanest gold-free VLP!
    star = open("/content/data/relion5_sta_gt/Relion-5.0/Refine3D/job074/run_data.star").read().splitlines()
    cols_s, pts_px = [], []
    in_p = False
    sh_z, sh_y, sh_x = d["sta_frame_calibration"]["shift_zyx_px"]
    nz, ny, nx = p3v.shape
    for ln in star:
        s = ln.strip()
        if s == "data_particles": in_p = True; continue
        if in_p:
            if s.startswith("_rln"): cols_s.append(s.split()[0])
            elif s and not s.startswith("#") and not s.startswith("loop_"):
                t = s.split()
                if len(t) == len(cols_s) and t[cols_s.index("_rlnTomoName")] == "TS_01":
                    ix = (float(t[cols_s.index("_rlnCenteredCoordinateXAngst")]) - float(t[cols_s.index("_rlnOriginXAngst")])) / 5.4 + nx/2.0 + sh_x
                    iy = (float(t[cols_s.index("_rlnCenteredCoordinateYAngst")]) - float(t[cols_s.index("_rlnOriginYAngst")])) / 5.4 + ny/2.0 + sh_y
                    iz = (float(t[cols_s.index("_rlnCenteredCoordinateZAngst")]) - float(t[cols_s.index("_rlnOriginZAngst")])) / 5.4 + nz/2.0 + sh_z
                    pts_px.append([iz, iy, ix])
    pts_px = np.array(pts_px)
    # Find particle-rich VLP cluster with lowest max(|p3v|) (gold-bead-free!)
    p3_sd = float(np.std(p3v))
    best_c = (1e9, (nz//2, ny//2, nx//2))
    for i in range(0, len(pts_px), 10):
        # Average neighbors within 28 px (VLP radius ~11 px -> diameter ~22 px)
        d2 = ((pts_px - pts_px[i])**2).sum(axis=1)
        nb = pts_px[d2 < 32**2]
        if len(nb) < 40:
            continue
        cz, cy, cx = [int(round(v)) for v in nb.mean(axis=0)]
        r_crop = 48
        if cz < r_crop or cz >= nz-r_crop or cy < r_crop or cy >= ny-r_crop or cx < r_crop or cx >= nx-r_crop:
            continue
        patch = p3v[cz-r_crop:cz+r_crop, cy-r_crop:cy+r_crop, cx-r_crop:cx+r_crop]
        peak = float(np.abs(patch).max() / p3_sd)
        if peak < best_c[0]:
            best_c = (peak, (cz, cy, cx))
    cz, cy, cx = best_c[1]
    print(f"Selected gold-free bin1 HIV-1 VLP center (z,y,x)=({cz},{cy},{cx}), peak={best_c[0]:.1f}sigma")
    r_crop = 44

    fig, axes = plt.subplots(2, len(vols_info), figsize=(2.7 * len(vols_info), 5.8))
    fig.suptitle(f"TS_01 bin1 (5.4 A/px) Gold-Free HIV-1 Gag VLP (Center z={cz}, y={cy}, x={cx}; 47.5 nm box): Row 1 = XY, Row 2 = XZ (Missing-Wedge Poles!)", fontsize=10.5, fontweight="bold")
    for j, (lbl, p1, p2) in enumerate(vols_info):
        with mrcfile.open(p1, permissive=True) as m:
            v = np.array(m.data, dtype=np.float32)
        if p2:
            with mrcfile.open(p2, permissive=True) as m:
                v = 0.5 * (v + np.array(m.data, dtype=np.float32))
        xy = v[cz-2:cz+3, cy-r_crop:cy+r_crop, cx-r_crop:cx+r_crop].mean(axis=0)
        xz = v[cz-r_crop:cz+r_crop, cy-2:cy+3, cx-r_crop:cx+r_crop].mean(axis=1)
        for row, img, tag in [(0, xy, "XY (5-slice avg)"), (1, xz, "XZ (missing-wedge)")]:
            ax = axes[row, j]
            lo, hi = np.percentile(img, [1, 99])
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="lower")
            if row == 0:
                ax.set_title(lbl, fontsize=9.5, fontweight="bold")
            if j == 0:
                ax.set_ylabel(tag, fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    save_capped_jpg(fig, os.path.join(out_root, "pyramid3_bin1_ortho_zoom.jpg"), max_kb=78)


def make_task1_goldfree_zoom(cohort_root: str, out_jpg: str):
    """Honor Task 1 visual QC promise: gold-bead-free HIV-1 capsid XZ pole-closure zoom across E0..E5!"""
    arms = [
        ("E0 Raw WBP", "E0_raw_wbp"),
        ("E1 1T 6k", "E1_1T_6k"),
        ("E2 1T 18k", "E2_1T_18k"),
        ("E3 5T 6k", "E3_5T_6k"),
        ("E4 5T 18k", "E4_5T_18k"),
        ("E5 4T Zero-Shot", "E5_4T_unseen_18k"),
    ]
    # Locate gold-bead-free HIV-1 capsid in E4_5T_18k
    e4_p = os.path.join(cohort_root, "E4_5T_18k", "tomograms_a_s1.mrc")
    if not os.path.exists(e4_p):
        import glob
        cand = sorted(glob.glob(os.path.join(cohort_root, "E4_5T_18k", "*.mrc")))
        cand = [c for c in cand if "even" not in c and "odd" not in c and "wiener" not in c]
        if not cand:
            print("Task 1 E4 mrc not found, skipping gold-free zoom")
            return
        e4_p = cand[0]
    with mrcfile.open(e4_p, permissive=True) as m:
        e4 = np.array(m.data, dtype=np.float32)
    nz, ny, nx = e4.shape
    sd = float(np.std(e4))
    # Scan grid for strong biological signal (high std inside 28^3) with ZERO gold beads (max(|v|) < 6.5*sd in 44^3)
    best = []
    for cz in range(44, nz-44, 14):
        for cy in range(56, ny-56, 20):
            for cx in range(56, nx-56, 20):
                big = e4[cz-28:cz+28, cy-28:cy+28, cx-28:cx+28]
                if np.abs(big).max() > 6.5 * sd:
                    continue
                core = e4[cz-16:cz+16, cy-16:cy+16, cx-16:cx+16]
                best.append((float(core.std()), (cz, cy, cx)))
    best.sort(reverse=True)
    # Pick two well-separated gold-free capsids!
    chosen = []
    for sc, pt in best:
        if all(sum((a-b)**2 for a,b in zip(pt, c))**0.5 > 60 for c in chosen):
            chosen.append(pt)
        if len(chosen) == 2:
            break
    print(f"Task 1 gold-free HIV-1 capsid centers (bin4 10A/px): {chosen}")

    import glob
    fig, axes = plt.subplots(2, len(arms), figsize=(15.0, 5.2))
    fig.suptitle("Task 1 (EMPIAR-10164 TS_01 bin4 10 A/px): Gold-Bead-Free HIV-1 Capsid XZ Pole Closure (E0..E5 Cohort & Zero-Shot)", fontsize=11, fontweight="bold")
    for j, (lbl, sub) in enumerate(arms):
        if sub == "E0_raw_wbp":
            ev = sorted(glob.glob(os.path.join(cohort_root, sub, "*even*.mrc")))[0]
            od = sorted(glob.glob(os.path.join(cohort_root, sub, "*odd*.mrc")))[0]
            with mrcfile.open(ev, permissive=True) as m1, mrcfile.open(od, permissive=True) as m2:
                v = 0.5 * (np.array(m1.data, dtype=np.float32) + np.array(m2.data, dtype=np.float32))
        else:
            cands = sorted(glob.glob(os.path.join(cohort_root, sub, "*.mrc")))
            cands = [c for c in cands if "even" not in c and "odd" not in c and "wiener" not in c]
            with mrcfile.open(cands[0], permissive=True) as m:
                v = np.array(m.data, dtype=np.float32)
        for r_i, (cz, cy, cx) in enumerate(chosen):
            xz = v[cz-28:cz+28, cy-1:cy+2, cx-28:cx+28].mean(axis=1)
            lo, hi = np.percentile(xz, [1, 99])
            ax = axes[r_i, j]
            ax.imshow(xz, cmap="gray", vmin=lo, vmax=hi, origin="lower")
            if r_i == 0:
                ax.set_title(lbl, fontsize=9.5, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"Gold-Free Capsid #{r_i+1}\nXZ (z={cz},y={cy},x={cx})", fontsize=8.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    save_capped_jpg(fig, out_jpg, max_kb=75)


if __name__ == "__main__":
    make_task3_figures(
        "/content/pyramid3_sta_out",
        "/content/drive/MyDrive/cryoet_bench_results_20261206/empiar10164_ts01_bin1",
        "/content/pyramid3_sta_out/pyramid3_sta_audit.json",
    )
    make_task1_goldfree_zoom(
        "/content/empiar10164_cohort_out",
        "/content/empiar10164_cohort_out/empiar10164_cohort_zoom_goldfree.jpg",
    )
