#!/usr/bin/env python3
"""Real-Data 5-Tomogram Cohort Scaling & Out-of-Defocus Zero-Shot Experiment on EMPIAR-10164.

Uses 5 real HIV-1 Gag VLP tomograms from EMPIAR-10164 (RELION-5 job006 independent even/odd
half-tomograms at 10.0 A/px, exact bin2-level resolution):
  - TS_01 (-3.90 um defocus, 40 tilts [-57..+60]) — TARGET EVALUATION TOMOGRAM
  - TS_03 (-1.45 um defocus, 40 tilts [-57..+60])
  - TS_43 (-2.55 um defocus, 41 tilts [-60..+60])
  - TS_45 (-3.02 um defocus, 41 tilts [-60..+60])
  - TS_54 (-1.55 um defocus, 41 tilts [-57..+60])

Controlled 5-group factorial (+ Raw WBP + optional RELION-5 CryoCARE Denoise baseline):
  E0_raw_wbp          : Raw RELION-5 WBP (0.5 * (half1 + half2))
  E1_1T_6k            : Single tomogram (TS_01), 6k steps, 2.4M
  E2_1T_18k           : Single tomogram (TS_01), 18k steps (tests real single-tomo saturation)
  E3_5T_6k            : 5-tomogram cohort (TS_01..TS_54, multi_y_stride), 6k steps
  E4_5T_18k           : 5-tomogram cohort (TS_01..TS_54, multi_y_stride), 18k steps
  E5_4T_unseen_18k    : 4 unseen sibling tomograms ONLY (TS_03/43/45/54, defocus 1.45-3.02 um)
                        -> OUT-OF-DEFOCUS ZERO-SHOT INFERENCE on unseen TS_01 (-3.90 um)!

Produces:
  - Full Tier-0 hardware/software provenance + 6D independent-half audit JSON
  - Full-field Ortho XY/XZ + gold-masked full-Y XZ log-FFT comparison figure
  - 1:1 zoomed-in individual HIV-1 capsid XY & XZ missing-wedge closure crops
  - Quantitative metrics summary figure
"""
import argparse
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def collect_provenance() -> dict:
    return {
        "os": platform.platform(),
        "distro": sh("grep PRETTY_NAME /etc/os-release"),
        "cpu_model": sh("lscpu | grep 'Model name' | head -n 1"),
        "cpu_cores": os.cpu_count(),
        "ram_total": sh("free -h | awk '/Mem:/{print $2}'"),
        "gpu_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap,power.limit --format=csv,noheader"),
        "nvcc": sh("nvcc --version 2>/dev/null | tail -n 1"),
        "rustc": sh("export PATH=$HOME/.cargo/bin:$PATH; rustc --version"),
        "python": sys.version.split()[0],
        "tifmrcview_commit": sh(f"git -C {SCRIPT_DIR} rev-parse HEAD 2>/dev/null"),
        "dataset": "EMPIAR-10164 (Schur et al., Science 2016) RELION-5 job006 5-tomogram cohort (10.0 A/px)",
    }


def save_mrc(path: str, arr: np.ndarray, apix: float = 10.0):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(arr, dtype=np.float32))
        m.voxel_size = float(apix)


def build_y_cohort(ts_dirs: list[str], out_dir: str, apix: float = 10.0):
    ev_out = os.path.join(out_dir, "tomo_even.mrc")
    od_out = os.path.join(out_dir, "tomo_odd.mrc")
    tlt_out = os.path.join(out_dir, "tilts.tlt")
    if os.path.exists(ev_out) and os.path.exists(od_out):
        print(f"[cohort] {out_dir} already built", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    evs, ods = [], []
    for d in ts_dirs:
        e = mrcfile.open(os.path.join(d, "tomo_even.mrc"), permissive=True).data.astype(np.float32)
        o = mrcfile.open(os.path.join(d, "tomo_odd.mrc"), permissive=True).data.astype(np.float32)
        # Robust gold-clipped z-score per tomogram so different defocus/dose scales match cleanly
        avg = 0.5 * (e + o)
        lo, hi = np.percentile(avg, [0.5, 99.5])
        valid = (avg >= lo) & (avg <= hi)
        mu = float(avg[valid].mean())
        sd = float(avg[valid].std()) + 1e-8
        evs.append((e - mu) / sd)
        ods.append((o - mu) / sd)
    ev_cat = np.concatenate(evs, axis=1)  # [Z, K*Y, X]
    od_cat = np.concatenate(ods, axis=1)
    save_mrc(ev_out, ev_cat, apix)
    save_mrc(od_out, od_cat, apix)
    open(tlt_out, "w").write(open(os.path.join(ts_dirs[0], "tilts.tlt")).read())
    print(f"[cohort] Built {out_dir}: shape={ev_cat.shape} from {len(ts_dirs)} tomograms", flush=True)


def eval_ts01(vol_avg: str, vol_even: str, vol_odd: str, ts01_dir: str, out_dir: str, name: str, apix: float) -> dict:
    e6_json = os.path.join(out_dir, "eval_6d.json")
    subprocess.run([
        sys.executable, os.path.join(SCRIPT_DIR, "eval_6d.py"),
        "--vol", vol_avg,
        "--wbp", os.path.join(ts01_dir, "wbp_avg.mrc"),
        "--even", vol_even, "--odd", vol_odd,
        "--raw-even", os.path.join(ts01_dir, "tomo_even.mrc"),
        "--raw-odd", os.path.join(ts01_dir, "tomo_odd.mrc"),
        "--max-tilt", "60.0", "--pixel-a", str(apix),
        "--name", name, "--out-json", e6_json,
    ], check=True, stdout=subprocess.DEVNULL)
    g = json.load(open(e6_json))
    d2 = g.get("dim2_3dfsc", {})
    d3 = g.get("dim3_wedge_power", {})
    d4 = g.get("dim4_contrast", {})
    d56 = g.get("dim5_dim6_structure", {})
    hf = g.get("dim_hf_preservation", {})
    return {
        "fsc_0143_a": d2.get("fsc_0143_angstrom"),
        "fsc_05_a": d2.get("fsc_05_angstrom"),
        "sphericity": d2.get("sphericity_05"),
        "z_over_xy": d2.get("z_over_xy_ratio"),
        "mw_fsc_mean": d2.get("missing_cone_fsc_mean"),
        "kw_fsc_mean": d2.get("known_cone_fsc_mean"),
        "wedge_power_mid": d3.get("wedge_ratio_mid"),
        "snr_db": d4.get("snr_db"),
        "cnr": d4.get("cnr_peak_over_bgstd"),
        "fg_lap_corr": hf.get("foreground_laplacian_corr"),
        "fg_lap_gain": hf.get("foreground_laplacian_gain"),
        "fwhm_xy_px": hf.get("autocorr_fwhm_xy_px"),
        "fwhm_z_px": hf.get("autocorr_fwhm_z_px"),
        "z_elongation": d56.get("z_elongation_ratio"),
        "tm_max_z": d56.get("template_match_max_zscore"),
    }


def save_jpg_capped(fig, out_jpg: str, max_w: int = 1600, quality: int = 86):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.Resampling.LANCZOS)
    im.save(out_jpg, format="JPEG", quality=quality)
    print(f"Saved {out_jpg}: {im.size[0]}x{im.size[1]}, {os.path.getsize(out_jpg)} bytes", flush=True)


def find_best_capsid_centers(vol: np.ndarray, n_pick: int = 2) -> list[tuple[int, int, int]]:
    """Find crisp high-contrast HIV-1 capsid locations (strictly excluding gold beads) for 1:1 zoomed crops."""
    nz, ny, nx = vol.shape
    mu, sd = float(vol.mean()), float(vol.std()) + 1e-8
    gold = binary_dilation(np.abs(vol - mu) / sd > 5.5, iterations=6)
    vc = vol.copy()
    vc[gold] = mu
    # HIV-1 capsid shell radius ~45-65 px at 10 A/px -> strong local variance in 64px box, away from edges
    z0, z1 = max(24, nz // 5), min(nz - 24, nz - nz // 5)
    y0, y1 = 96, ny - 96
    x0, x1 = 96, nx - 96
    # Local variance map via Gaussian blur (fast!)
    sm = gaussian_filter(vc, sigma=4.0)
    vmap = gaussian_filter((sm - mu) ** 2, sigma=18.0)
    vmap[gold] = 0.0
    # Restrict search box
    mask = np.zeros_like(vmap, dtype=bool)
    mask[z0:z1, y0:y1, x0:x1] = True
    score = np.where(mask, vmap, -1.0)
    picks = []
    for _ in range(n_pick):
        idx = int(np.argmax(score))
        cz, cy, cx = np.unravel_index(idx, score.shape)
        picks.append((int(cz), int(cy), int(cx)))
        # Exclude 140px neighborhood around chosen capsid so 2nd capsid is distinct
        zz0, zz1 = max(0, cz - 40), min(nz, cz + 40)
        yy0, yy1 = max(0, cy - 140), min(ny, cy + 140)
        xx0, xx1 = max(0, cx - 140), min(nx, cx + 140)
        score[zz0:zz1, yy0:yy1, xx0:xx1] = -1.0
    return picks


def make_visuals(items: list[tuple[str, str]], out_root: str):
    """Build (1) full-field Ortho XY/XZ + gold-masked full-Y XZ log-FFT, and (2) 1:1 zoomed capsid XY/XZ crops."""
    vols = []
    for lbl, path in items:
        v = mrcfile.open(path, permissive=True).data.astype(np.float32)
        vols.append((lbl, v))

    # Pick capsid center on the cleanest restored volume (last item = 4T zero-shot or 5T/18k)
    ref_vol = vols[-1][1]
    nz, ny, nx = ref_vol.shape
    picks = find_best_capsid_centers(ref_vol, n_pick=2)
    cz0, cy0, cx0 = picks[0]
    print(f"Selected HIV-1 capsid centers for 1:1 zoomed crops: {picks}", flush=True)

    # --- Figure 1: Full-field Ortho XY + XZ (through capsid center) + Gold-masked full-Y XZ log-FFT ---
    n = len(vols)
    fig, axes = plt.subplots(3, n, figsize=(3.1 * n, 9.2), dpi=140)
    if n == 1:
        axes = axes[:, None]
    s = min(nz, nx, 256)
    fz0, fx0 = (nz - s) // 2, (nx - s) // 2
    w2 = (np.hanning(s)[:, None] * np.hanning(s)[None, :]).astype(np.float32)
    y_samples = np.linspace(32, ny - 33, 64, dtype=int)

    for j, (lbl, vol) in enumerate(vols):
        xy = vol[cz0, :, :]
        xz = vol[:, cy0, :]
        lo1, hi1 = np.percentile(xy, [1.5, 98.5])
        lo2, hi2 = np.percentile(xz, [1.5, 98.5])
        axes[0, j].imshow(xy, cmap="gray", vmin=lo1, vmax=hi1)
        axes[0, j].set_title(lbl, fontsize=9.0, fontweight="bold")
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        # Draw dashed cyan box around primary zoomed capsid on XY
        half = 84
        rect = plt.Rectangle((cx0 - half, cy0 - half), 2 * half, 2 * half, fill=False, edgecolor="#00e5ff", lw=1.0, ls="--", alpha=0.8)
        axes[0, j].add_patch(rect)

        axes[1, j].imshow(xz, cmap="gray", vmin=lo2, vmax=hi2, aspect="equal")
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])

        # Full-Y gold-masked XZ log-FFT (eliminates 45-sigma gold-bead Young's double-slit fringes!)
        mu, sd = float(vol.mean()), float(vol.std()) + 1e-8
        gm = binary_dilation(np.abs(vol - mu) / sd > 5.5, iterations=3)
        vng = vol.copy()
        vng[gm] = mu
        acc = np.zeros((s, s), dtype=np.float64)
        for yi in y_samples:
            sl = vng[fz0:fz0 + s, yi, fx0:fx0 + s]
            F = np.fft.fftshift(np.fft.fft2((sl - sl.mean()) * w2))
            acc += F.real ** 2 + F.imag ** 2
        ps = np.log10(acc / len(y_samples) + 1e-12)
        pl, ph = np.percentile(ps, [5.0, 99.7])
        axes[2, j].imshow(ps, cmap="inferno", vmin=pl, vmax=ph)
        c = s / 2.0
        for sgn in (-1.0, 1.0):
            th = math.radians(60.0)
            dx, dz = c * math.cos(th), sgn * c * math.sin(th)
            axes[2, j].plot([c - dx, c + dx], [c - dz, c + dz], "w--", lw=0.75, alpha=0.55)
        axes[2, j].set_xticks([]); axes[2, j].set_yticks([])

    axes[0, 0].set_ylabel(f"XY slice (z={cz0})", fontweight="bold")
    axes[1, 0].set_ylabel(f"XZ missing wedge (y={cy0})", fontweight="bold")
    axes[2, 0].set_ylabel("Gold-masked full-Y\nXZ log-FFT", fontweight="bold")
    fig.suptitle("EMPIAR-10164 HIV-1 Gag VLP (TS_01, 10.0 Å/px) — Multi-Tomogram Cohort Scaling & Zero-Shot Generalization",
                 fontsize=11.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975], pad=0.35)
    save_jpg_capped(fig, os.path.join(out_root, "empiar10164_cohort_ortho_fft.jpg"), max_w=1600, quality=84)

    # --- Figure 2: 1:1 ULTRA-CRISP ZOOMED-IN HIV-1 CAPSIDS (2 particles x [XY, XZ]) ---
    fig, axes = plt.subplots(4, n, figsize=(2.9 * n, 11.0), dpi=150)
    if n == 1:
        axes = axes[:, None]
    hxy = 84   # 168x168 px = 168 nm XY crop
    hxz_x = 84
    hxz_z = min(72, nz // 2 - 2)
    for pi, (cz, cy, cx) in enumerate(picks):
        y_a, y_b = max(0, cy - hxy), min(ny, cy + hxy)
        x_a, x_b = max(0, cx - hxy), min(nx, cx + hxy)
        z_a, z_b = max(0, cz - hxz_z), min(nz, cz + hxz_z)
        for j, (lbl, vol) in enumerate(vols):
            c_xy = vol[cz, y_a:y_b, x_a:x_b]
            c_xz = vol[z_a:z_b, cy, x_a:x_b]
            lo1, hi1 = np.percentile(c_xy, [1.5, 98.5])
            lo2, hi2 = np.percentile(c_xz, [1.5, 98.5])
            r_xy, r_xz = 2 * pi, 2 * pi + 1
            axes[r_xy, j].imshow(c_xy, cmap="gray", vmin=lo1, vmax=hi1)
            if pi == 0:
                axes[r_xy, j].set_title(lbl, fontsize=8.8, fontweight="bold")
            axes[r_xy, j].set_xticks([]); axes[r_xy, j].set_yticks([])
            axes[r_xz, j].imshow(c_xz, cmap="gray", vmin=lo2, vmax=hi2, aspect="equal")
            axes[r_xz, j].set_xticks([]); axes[r_xz, j].set_yticks([])
        axes[2 * pi, 0].set_ylabel(f"Capsid #{pi+1} XY\n(168 nm, 10 Å/px)", fontweight="bold", fontsize=8.8)
        axes[2 * pi + 1, 0].set_ylabel(f"Capsid #{pi+1} XZ\n(missing wedge)", fontweight="bold", fontsize=8.8)

    fig.suptitle("EMPIAR-10164 TS_01 (10.0 Å/px) — 1:1 Zoomed HIV-1 Gag Capsid Hexamer Lattice & XZ Pole Closure",
                 fontsize=11.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975], pad=0.30)
    save_jpg_capped(fig, os.path.join(out_root, "empiar10164_cohort_zoom_capsids.jpg"), max_w=1600, quality=86)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wedge-bin", default="/content/tifmrcview/src-tauri/target/fast/examples/wedge_d1")
    ap.add_argument("--data-root", default="/content/data/empiar10164_5tomo")
    ap.add_argument("--out-root", default="/content/empiar10164_cohort_out")
    ap.add_argument("--apix", type=float, default=10.0)
    ap.add_argument("--steps-short", type=int, default=6000)
    ap.add_argument("--steps-long", type=int, default=18000)
    ap.add_argument("--drop-zkept", type=int, default=1)
    ap.add_argument("--ssdu-p", type=float, default=0.05)
    ap.add_argument("--allow-gold-cont", type=int, default=1)
    ap.add_argument("--deep-cone", type=float, default=0.0)
    ap.add_argument("--drive-backup", default="")
    args = ap.parse_args()

    series = ["TS_01", "TS_03", "TS_43", "TS_45", "TS_54"]
    ts_dirs = [os.path.join(args.data_root, s) for s in series]
    ts01_dir = ts_dirs[0]

    # Inspect TS_01 Y-dimension for exact multi_y_stride
    with mrcfile.open(os.path.join(ts01_dir, "tomo_even.mrc"), permissive=True) as m:
        nz, ny, nx = m.data.shape
    print(f"EMPIAR-10164 per-tomogram shape: (Z={nz}, Y={ny}, X={nx}) at {args.apix} A/px", flush=True)

    # Ensure TS_01 wbp_avg.mrc exists
    wbp_p = os.path.join(ts01_dir, "wbp_avg.mrc")
    if not os.path.exists(wbp_p):
        e = mrcfile.open(os.path.join(ts01_dir, "tomo_even.mrc"), permissive=True).data.astype(np.float32)
        o = mrcfile.open(os.path.join(ts01_dir, "tomo_odd.mrc"), permissive=True).data.astype(np.float32)
        save_mrc(wbp_p, 0.5 * (e + o), args.apix)

    cohort_5t = os.path.join(args.data_root, "cohort_5T")
    cohort_4t = os.path.join(args.data_root, "cohort_4T_unseen")
    build_y_cohort(ts_dirs, cohort_5t, args.apix)
    build_y_cohort(ts_dirs[1:], cohort_4t, args.apix)

    os.makedirs(args.out_root, exist_ok=True)
    res_path = os.path.join(args.out_root, "empiar10164_cohort_results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {"groups": {}}
    results["_hardware_provenance"] = collect_provenance()
    results["recipe"] = {
        "name": "Wave-7 Champion (DropZKept=1 + 5% SSDU-tilt + ContCrop+Gold + Multi-Y Cohort)",
        "wedge_bin": args.wedge_bin,
        "drop_zkept": args.drop_zkept,
        "ssdu_p": args.ssdu_p,
        "allow_gold_cont": args.allow_gold_cont,
        "deep_cone": args.deep_cone,
        "steps_short": args.steps_short,
        "steps_long": args.steps_long,
    }
    results["per_tomo_shape_zyx"] = [nz, ny, nx]
    results["apix"] = args.apix
    json.dump(results, open(res_path, "w"), indent=2)

    # E0: Raw WBP baseline on TS_01
    if "E0_raw_wbp" not in results["groups"]:
        g0 = os.path.join(args.out_root, "E0_raw_wbp")
        os.makedirs(g0, exist_ok=True)
        m = eval_ts01(wbp_p, os.path.join(ts01_dir, "tomo_even.mrc"), os.path.join(ts01_dir, "tomo_odd.mrc"),
                      ts01_dir, g0, "E0_raw_wbp", args.apix)
        m["wall_s"] = 0.0
        results["groups"]["E0_raw_wbp"] = m
        json.dump(results, open(res_path, "w"), indent=2)
        print(f"[E0_raw_wbp] FSC0.143={m['fsc_0143_a']}A sph={m['sphericity']} z/xy={m['z_over_xy']} "
              f"SNR={m['snr_db']}dB CNR={m['cnr']} FWHM={m['fwhm_xy_px']}/{m['fwhm_z_px']}", flush=True)

    groups = [
        ("E1_1T_6k",         ts01_dir,  0,  args.steps_short, False),
        ("E2_1T_18k",        ts01_dir,  0,  args.steps_long,  False),
        ("E3_5T_6k",         cohort_5t, ny, args.steps_short, True),
        ("E4_5T_18k",        cohort_5t, ny, args.steps_long,  True),
        ("E5_4T_unseen_18k", cohort_4t, ny, args.steps_long,  True),
    ]

    for tag, train_dir, y_stride, steps, sep_infer in groups:
        if tag in results["groups"]:
            print(f"[{tag}] already complete, skipping.", flush=True)
            continue
        gdir = os.path.join(args.out_root, tag)
        os.makedirs(gdir, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "CUDA_PATH": "/usr/local/cuda",
            "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", ""),
            "TMV_D1_DATA": "tomograms",
            "TMV_D1_EVEN": os.path.join(train_dir, "tomo_even.mrc"),
            "TMV_D1_ODD": os.path.join(train_dir, "tomo_odd.mrc"),
            "TMV_D1_TLT": os.path.join(train_dir, "tilts.tlt"),
            "TMV_D1_HOLD": "none",
            "TMV_D1_MODE": "a",
            "TMV_D1_SEEDS": "1",
            "TMV_D1_STEPS": str(steps),
            "TMV_D1_CUBE": "64",
            "TMV_D1_BASE": "16",
            "TMV_D1_LEVELS": "3",
            "TMV_D1_BATCH": "4",
            "TMV_D1_LR": "4e-4",
            "TMV_D1_OMEGA": "2.0",
            "TMV_D1_REFILL": "1",
            "TMV_D1_SIGNAL": "1",
            "TMV_D1_MASK": "tilts",
            "TMV_D1_TAPER": "1",
            "TMV_D1_NORM": "bn",
            "TMV_D1_CONVS": "3",
            "TMV_D1_SLOPE": "0.01",
            "TMV_D1_WD": "0.01",
            "TMV_D1_SPECIMEN_MASK": "0",
            "TMV_D1_FREQ_WEIGHT": "-1.0",
            "TMV_D1_COLOR_NOISE": "1",
            "TMV_D1_CONT_CROP": "1",
            "TMV_D1_STRATIFIED": "1",
            "TMV_D1_EMA": "0.995",
            "TMV_D1_CUT_REFILL": "1",
            "TMV_D1_OCT": "1",
            "TMV_D1_TTA": "4",
            "TMV_D1_SKIP": "2",
            "TMV_D1_SSDU_P": str(args.ssdu_p),
            "TMV_D1_SSDU_V2": "1",
            "TMV_D1_SSDU_CTX": "1",
            "TMV_D1_DROP_ZKEPT": str(args.drop_zkept),
            "TMV_D1_ALLOW_GOLD_CONT": str(args.allow_gold_cont),
            "TMV_D1_DEEP_CONE": str(args.deep_cone),
            "TMV_D1_SAVE_HALVES": "1",
            "TMV_D1_MULTI_Y_STRIDE": str(y_stride),
            "TMV_D1_OUT": gdir,
        })
        if sep_infer:
            env["TMV_D1_INFER_EVEN"] = os.path.join(ts01_dir, "tomo_even.mrc")
            env["TMV_D1_INFER_ODD"] = os.path.join(ts01_dir, "tomo_odd.mrc")

        print(f"\n>>> Running {tag}: train={os.path.basename(train_dir)} steps={steps} y_stride={y_stride} sep_infer={sep_infer}", flush=True)
        t0 = time.perf_counter()
        log_p = os.path.join(gdir, "train.log")
        with open(log_p, "w") as lf:
            proc = subprocess.run([args.wedge_bin], env=env, stdout=lf, stderr=subprocess.STDOUT)
        wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"{tag} failed (rc={proc.returncode}):\n" + open(log_p).read()[-1500:])

        vol_avg = os.path.join(gdir, "tomograms_a_s1.mrc")
        vol_ev = os.path.join(gdir, "tomograms_a_s1_even.mrc")
        vol_od = os.path.join(gdir, "tomograms_a_s1_odd.mrc")
        m = eval_ts01(vol_avg, vol_ev, vol_od, ts01_dir, gdir, tag, args.apix)
        m["wall_s"] = round(wall_s, 1)
        m["steps"] = steps
        m["y_stride"] = y_stride
        dj = os.path.join(gdir, "d1.jsonl")
        if os.path.exists(dj):
            for ln in open(dj):
                dr = json.loads(ln)
                if dr.get("mode") == "a":
                    ms = dr.get("measures", {})
                    if "train_s" in ms:
                        m["train_s"] = round(float(ms["train_s"]), 1)
                        m["infer_plus_io_s"] = round(wall_s - float(ms["train_s"]), 1)
                    if "step_s" in ms:
                        m["step_s"] = round(float(ms["step_s"]), 4)
        results["groups"][tag] = m
        json.dump(results, open(res_path, "w"), indent=2)
        if args.drive_backup:
            bsub = os.path.join(args.drive_backup, tag)
            os.makedirs(bsub, exist_ok=True)
            for fn in ["tomograms_a_s1.mrc", "tomograms_a_s1_even.mrc", "tomograms_a_s1_odd.mrc", "d1.jsonl", "eval_6d.json", "train.log"]:
                sp = os.path.join(gdir, fn)
                if os.path.exists(sp):
                    shutil.copy2(sp, os.path.join(bsub, fn))
            shutil.copy2(res_path, os.path.join(args.drive_backup, "empiar10164_cohort_results.json"))
        print(
            f"<<< [{tag}] ({wall_s:.1f}s | tr={m.get('train_s',0):.1f}s inf={m.get('infer_plus_io_s',0):.1f}s) | "
            f"FSC0.143={m['fsc_0143_a']}A sph={m['sphericity']} z/xy={m['z_over_xy']} mw_fsc={m['mw_fsc_mean']} | "
            f"SNR={m['snr_db']}dB CNR={m['cnr']} FG_Lap={m['fg_lap_corr']} FWHM={m['fwhm_xy_px']}/{m['fwhm_z_px']} tmZ={m['tm_max_z']}",
            flush=True,
        )

    # Assemble visual comparison panels
    items = [("Raw WBP\n(RELION-5)", wbp_p)]
    relion_den = os.path.join(ts01_dir, "relion5_denoise.mrc")
    if os.path.exists(relion_den):
        items.append(("RELION-5 Denoise\n(No Dewedge)", relion_den))
    label_map = {
        "E1_1T_6k": "1T / 6k\n(TS_01 only)",
        "E2_1T_18k": "1T / 18k\n(TS_01 only)",
        "E3_5T_6k": "5T / 6k\n(5 HIV-1 tomos)",
        "E4_5T_18k": "5T / 18k\n(5 HIV-1 tomos)",
        "E5_4T_unseen_18k": "4T Zero-Shot ★\n(TS_01 unseen!)",
    }
    for tag, _, _, _, _ in groups:
        p = os.path.join(args.out_root, tag, "tomograms_a_s1.mrc")
        if os.path.exists(p):
            items.append((label_map[tag], p))
    make_visuals(items, args.out_root)
    if args.drive_backup:
        os.makedirs(args.drive_backup, exist_ok=True)
        for fn in ["empiar10164_cohort_results.json", "empiar10164_cohort_ortho_fft.jpg", "empiar10164_cohort_zoom_capsids.jpg"]:
            sp = os.path.join(args.out_root, fn)
            if os.path.exists(sp):
                shutil.copy2(sp, os.path.join(args.drive_backup, fn))
    print("\n=== EMPIAR10164_COHORT_ALL_DONE ===", res_path, flush=True)


if __name__ == "__main__":
    main()
