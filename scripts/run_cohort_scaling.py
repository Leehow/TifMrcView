#!/usr/bin/env python3
"""Controlled 6-Group Multi-Tomogram Cohort Scaling & Zero-Shot Generalization Experiment.

Answers the core scaling question on SHREC 2021 (SNR=1/2, ±60°, 180×512×512, 10 Å/px,
exact ground truth + 1,382 PDB protein locations):
  - Does training longer on a SINGLE tomogram saturate (1T/6k vs 1T/18k)?
  - Does training jointly on MULTIPLE same-type tomograms (4T = model_0..3, seam-free
    multi_y_stride=512) + more steps (4T/6k vs 4T/18k) + higher capacity (5.4M) break
    through the single-tomogram ceiling?
  - How well does a cohort-trained network generalize ZERO-SHOT (3s inference, zero
    training on target) to a completely unseen tomogram (3T model_1..3 -> model_0)?

Every single group is evaluated identically on `model_0` with:
  1. Ground-Truth 3D CC (overall / missing-wedge / known-wedge / proteins / membranes),
     PSNR, SSIM, GT-FSC, Dim 7 BioHF (FWHM_xy, FWHM_z).
  2. Blind downstream 3D particle localization (AUPRC, Best-F1, GT Center Z-score)
     across 1,382 ground-truth PDB proteins.
"""
import argparse
import io
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import prepare_shrec2021 as ps


DATAVERSE_ZIP_URL = "https://dataverse.nl/api/access/datafile/309088"


class RangeFile(io.RawIOBase):
    """Seekable HTTP Range reader so zipfile extracts individual SHREC models without downloading 7.9 GB."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        # Use GET with Range: bytes=0-0 because DataverseNL redirects 302 to a
        # GET-presigned S3 URL where HEAD returns 403 Forbidden.
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                self.size = int(cr.split("/")[-1])
            else:
                self.size = int(resp.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        n = len(b)
        if self.pos >= self.size or n == 0:
            return 0
        end = min(self.pos + n - 1, self.size - 1)
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        got = len(data)
        b[:got] = data
        self.pos += got
        return got


def extract_shrec_models(raw_root: str, models: list[str]):
    """Extract grandmodel.mrc, class_mask.mrc, particle_locations.txt for requested SHREC 2021 models."""
    os.makedirs(raw_root, exist_ok=True)
    needed = []
    for m in models:
        mdir = os.path.join(raw_root, m)
        req_files = ["grandmodel.mrc", "class_mask.mrc", "particle_locations.txt"]
        if all(os.path.exists(os.path.join(mdir, f)) for f in req_files):
            print(f"[extract] {m} already present in {mdir}", flush=True)
        else:
            needed.append(m)
    if not needed:
        return

    print(f"[extract] Opening remote SHREC 2021 zip via HTTP Range for {needed} ...", flush=True)
    t0 = time.perf_counter()
    rf = RangeFile(DATAVERSE_ZIP_URL)
    with zipfile.ZipFile(io.BufferedReader(rf, buffer_size=2 * 1024 * 1024)) as zf:
        names = zf.namelist()
        for m in needed:
            mdir = os.path.join(raw_root, m)
            os.makedirs(mdir, exist_ok=True)
            for fn in ["grandmodel.mrc", "class_mask.mrc", "particle_locations.txt"]:
                matches = [nm for nm in names if nm.endswith(f"{m}/{fn}")]
                if not matches:
                    raise FileNotFoundError(f"Could not find {m}/{fn} inside SHREC 2021 zip")
                dst = os.path.join(mdir, fn)
                if os.path.exists(dst):
                    continue
                t1 = time.perf_counter()
                with zf.open(matches[0]) as src, open(dst, "wb") as out:
                    while True:
                        chunk = src.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                sz_mb = os.path.getsize(dst) / (1024 * 1024)
                print(f"  extracted {m}/{fn} ({sz_mb:.1f} MB in {time.perf_counter()-t1:.1f}s)", flush=True)
    print(f"[extract] All models ready in {time.perf_counter()-t0:.1f}s", flush=True)


def prepare_model_snr(raw_dir: str, out_dir: str, snr: float, seed: int):
    """Generate clean slab + noisy even/odd WBP tomograms matching prepare_shrec2021.py exactly."""
    if all(os.path.exists(os.path.join(out_dir, f)) for f in [
        "tomo_even.mrc", "tomo_odd.mrc", "wbp_avg.mrc", "truth.mrc", "class_mask.mrc", "tilts.tlt"
    ]):
        print(f"[prep] {out_dir} already prepared", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    z0, z1 = 166, 346
    with mrcfile.open(os.path.join(raw_dir, "grandmodel.mrc"), permissive=True) as m:
        truth = -np.array(m.data[z0:z1], dtype=np.float32)
    with mrcfile.open(os.path.join(raw_dir, "class_mask.mrc"), permissive=True) as m:
        cm = np.array(m.data[z0:z1], dtype=np.float32)
    nz = truth.shape[0]
    angles = np.arange(-60.0, 60.1, 2.0, dtype=np.float64)
    t0 = time.perf_counter()
    clean_projs = ps.forward_project_xz(truth, angles)
    sig_var = float(np.var(clean_projs))
    sigma_full = math.sqrt(sig_var / snr)
    sigma_half = sigma_full * math.sqrt(2.0)
    rng = np.random.default_rng(seed)
    pe = clean_projs + rng.normal(0.0, sigma_half, size=clean_projs.shape).astype(np.float32)
    po = clean_projs + rng.normal(0.0, sigma_half, size=clean_projs.shape).astype(np.float32)
    we = ps.wbp_reconstruct(pe, angles, nz)
    wo = ps.wbp_reconstruct(po, angles, nz)
    wa = 0.5 * (we + wo)
    cc_noisy = float(np.corrcoef(wa.ravel(), truth.ravel())[0, 1])
    ps.save_mrc(os.path.join(out_dir, "tomo_even.mrc"), we, 10.0)
    ps.save_mrc(os.path.join(out_dir, "tomo_odd.mrc"), wo, 10.0)
    ps.save_mrc(os.path.join(out_dir, "wbp_avg.mrc"), wa, 10.0)
    ps.save_mrc(os.path.join(out_dir, "truth.mrc"), truth, 10.0)
    ps.save_mrc(os.path.join(out_dir, "class_mask.mrc"), cm, 10.0)
    np.savetxt(os.path.join(out_dir, "tilts.tlt"), angles, fmt="%.2f")
    loc_in = os.path.join(raw_dir, "particle_locations.txt")
    if os.path.exists(loc_in):
        loc_lines = []
        for ln in open(loc_in):
            p = ln.split()
            if len(p) >= 4:
                p[3] = f"{float(p[3]) - z0:.2f}"
                loc_lines.append(" ".join(p) + "\n")
        open(os.path.join(out_dir, "particle_locations_slab.txt"), "w").writelines(loc_lines)
    print(f"[prep] {os.path.basename(out_dir)} SNR={snr} seed={seed} WBP_CC={cc_noisy:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)


def build_y_cohort(model_dirs: list[str], out_dir: str):
    """Per-tomogram z-score normalize and concatenate halves along Y (tilt axis)."""
    ev_out = os.path.join(out_dir, "tomo_even.mrc")
    od_out = os.path.join(out_dir, "tomo_odd.mrc")
    tlt_out = os.path.join(out_dir, "tilts.tlt")
    if os.path.exists(ev_out) and os.path.exists(od_out):
        print(f"[cohort] {out_dir} already built", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    evs, ods = [], []
    for md in model_dirs:
        with mrcfile.open(os.path.join(md, "tomo_even.mrc"), permissive=True) as m:
            e = np.array(m.data, dtype=np.float32)
        with mrcfile.open(os.path.join(md, "tomo_odd.mrc"), permissive=True) as m:
            o = np.array(m.data, dtype=np.float32)
        mu = 0.5 * (float(e.mean()) + float(o.mean()))
        sd = 0.5 * (float(e.std()) + float(o.std())) + 1e-8
        evs.append((e - mu) / sd)
        ods.append((o - mu) / sd)
    ev_cat = np.concatenate(evs, axis=1)  # [Z, K*Y, X]
    od_cat = np.concatenate(ods, axis=1)
    ps.save_mrc(ev_out, ev_cat, 10.0)
    ps.save_mrc(od_out, od_cat, 10.0)
    open(tlt_out, "w").write(open(os.path.join(model_dirs[0], "tilts.tlt")).read())
    print(f"[cohort] Built {out_dir}: shape={ev_cat.shape} from {len(model_dirs)} tomograms", flush=True)


def eval_model0(vol_avg: str, vol_even: str, vol_odd: str, m0_dir: str, out_dir: str, name: str) -> dict:
    gt_json = os.path.join(out_dir, "eval_gt_full.json")
    pick_json = os.path.join(out_dir, "eval_picking.json")
    subprocess.run([
        sys.executable, os.path.join(SCRIPT_DIR, "eval_6d.py"),
        "--vol", vol_avg,
        "--wbp", os.path.join(m0_dir, "wbp_avg.mrc"),
        "--even", vol_even, "--odd", vol_odd,
        "--raw-even", os.path.join(m0_dir, "tomo_even.mrc"),
        "--raw-odd", os.path.join(m0_dir, "tomo_odd.mrc"),
        "--truth", os.path.join(m0_dir, "truth.mrc"),
        "--class-mask", os.path.join(m0_dir, "class_mask.mrc"),
        "--max-tilt", "60.0", "--pixel-a", "10.0",
        "--name", name, "--out-json", gt_json,
    ], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([
        sys.executable, os.path.join(SCRIPT_DIR, "eval_downstream_picking.py"),
        "--vol", vol_avg,
        "--locations", os.path.join(m0_dir, "particle_locations_slab.txt"),
        "--class-mask", os.path.join(m0_dir, "class_mask.mrc"),
        "--name", name, "--out-json", pick_json,
    ], check=True, stdout=subprocess.DEVNULL)
    g = json.load(open(gt_json))
    pk = json.load(open(pick_json))["picking"]
    gt = g["dim_ground_truth"]
    hf = g["dim_hf_preservation"]
    reg = gt.get("gt_region_cc", {})
    return {
        "gt_cc_overall": gt["gt_cc_overall"],
        "gt_cc_missing": gt["gt_cc_missing_wedge"],
        "gt_cc_known": gt["gt_cc_known_wedge"],
        "gt_cc_proteins": reg.get("proteins_only", 0.0),
        "gt_cc_membranes": reg.get("membranes_vesicles", 0.0),
        "psnr_db": gt["gt_psnr_db"],
        "ssim": gt["gt_ssim"],
        "fwhm_xy_px": hf["autocorr_fwhm_xy_px"],
        "fwhm_z_px": hf["autocorr_fwhm_z_px"],
        "pick5_f1": pk["large_complexes_5cls"]["best_f1"],
        "pick5_auprc": pk["large_complexes_5cls"]["auprc"],
        "pick5_z": pk["large_complexes_5cls"]["gt_center_mean_zscore"],
        "pick13_f1": pk["all_13_pdb_proteins"]["best_f1"],
        "pick13_auprc": pk["all_13_pdb_proteins"]["auprc"],
    }


def make_scaling_figure(results: dict, out_jpg: str):
    order = [
        ("G0_raw_wbp", "Raw WBP"),
        ("G1_1T_6k_2.4M", "1T / 6k\n(2.4M)"),
        ("G2_1T_18k_2.4M", "1T / 18k\n(2.4M)"),
        ("G3_4T_6k_2.4M", "4T / 6k\n(2.4M)"),
        ("G4_4T_18k_2.4M", "4T / 18k\n(2.4M)"),
        ("G5_4T_18k_5.4M", "4T / 18k\n(5.4M)"),
        ("G6_3T_unseen_18k_2.4M", "3T Unseen\nZero-Shot"),
    ]
    present = [(k, lbl) for k, lbl in order if k in results]
    labels = [lbl for _, lbl in present]
    colors = ["#888888", "#4e79a7", "#2b5c8f", "#f28e2b", "#e15759", "#b02a2e", "#59a14f"][:len(present)]
    x = np.arange(len(present))

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.0), dpi=130)
    panels = [
        ("gt_cc_overall", "Overall 3D GT-CC", "{:.4f}"),
        ("gt_cc_missing", "Missing-Wedge GT-CC", "{:.4f}"),
        ("gt_cc_proteins", "Proteins-Only GT-CC", "{:.4f}"),
        ("pick5_auprc", "3D Particle Picking AUPRC\n(5 Large Complexes)", "{:.3f}"),
    ]
    for ax, (metric, title, fmt) in zip(axes, panels):
        vals = [results[k][metric] for k, _ in present]
        bars = ax.bar(x, vals, color=colors, width=0.66, edgecolor="#222", linewidth=0.7)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8)
        lo = min(vals) * 0.92 if min(vals) > 0.2 else 0.0
        hi = max(vals) * 1.10
        ax.set_ylim(lo, hi)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (hi - lo) * 0.015, fmt.format(v),
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    fig.suptitle("SHREC 2021 (SNR=1/2, eval strictly on model_0) — Multi-Tomogram Cohort Scaling & Zero-Shot Generalization",
                 fontsize=11.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    if im.width > 1250:
        im = im.resize((1250, int(im.height * 1250 / im.width)), Image.Resampling.LANCZOS)
    im.save(out_jpg, format="JPEG", quality=80)
    print(f"Saved scaling chart: {out_jpg} ({os.path.getsize(out_jpg)} bytes)", flush=True)


def collect_runtime_provenance() -> dict:
    """Capture exact Tier-0 hardware & software environment for paper reproducibility."""
    import platform
    def sh(cmd: str) -> str:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    return {
        "os": platform.platform(),
        "distro": sh("grep PRETTY_NAME /etc/os-release"),
        "cpu_model": sh("lscpu | grep 'Model name' | head -n 1"),
        "cpu_cores": os.cpu_count(),
        "ram_total": sh("free -h | awk '/Mem:/{print $2}'"),
        "gpu_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap,power.limit --format=csv,noheader"),
        "nvcc": sh("nvcc --version 2>/dev/null | tail -n 1"),
        "python": sys.version.split()[0],
        "git_commit": sh(f"git -C {SCRIPT_DIR} rev-parse HEAD 2>/dev/null"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wedge-bin", default="/content/tifmrcview/src-tauri/target/release/examples/wedge_d1")
    ap.add_argument("--data-root", default="/content/data/shrec2021_cohort")
    ap.add_argument("--out-root", default="/content/cohort_scaling_out")
    ap.add_argument("--snr", type=float, default=0.5)
    ap.add_argument("--steps-short", type=int, default=6000)
    ap.add_argument("--steps-long", type=int, default=18000)
    args = ap.parse_args()

    models = ["model_0", "model_1", "model_2", "model_3"]
    raw_root = os.path.join(args.data_root, "raw")
    prep_root = os.path.join(args.data_root, "snr50")
    extract_shrec_models(raw_root, models)
    model_dirs = []
    for idx, m in enumerate(models):
        md = os.path.join(prep_root, m)
        prepare_model_snr(os.path.join(raw_root, m), md, args.snr, seed=2026 + idx)
        model_dirs.append(md)

    cohort_4t = os.path.join(prep_root, "cohort_4T")
    cohort_3t = os.path.join(prep_root, "cohort_3T_unseen")
    build_y_cohort(model_dirs, cohort_4t)
    build_y_cohort(model_dirs[1:], cohort_3t)

    m0_dir = model_dirs[0]
    os.makedirs(args.out_root, exist_ok=True)
    res_path = os.path.join(args.out_root, "cohort_scaling_results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    results["_hardware_provenance"] = collect_runtime_provenance()
    json.dump(results, open(res_path, "w"), indent=2)

    # G0: Raw WBP baseline on model_0
    if "G0_raw_wbp" not in results:
        g0_dir = os.path.join(args.out_root, "G0_raw_wbp")
        os.makedirs(g0_dir, exist_ok=True)
        m = eval_model0(
            os.path.join(m0_dir, "wbp_avg.mrc"),
            os.path.join(m0_dir, "tomo_even.mrc"),
            os.path.join(m0_dir, "tomo_odd.mrc"),
            m0_dir, g0_dir, "G0_raw_wbp",
        )
        m["wall_s"] = 0.0
        results["G0_raw_wbp"] = m
        json.dump(results, open(res_path, "w"), indent=2)
        print(f"[G0_raw_wbp] CC={m['gt_cc_overall']:.4f} miss={m['gt_cc_missing']:.4f} prot={m['gt_cc_proteins']:.4f} "
              f"Pick5_F1={m['pick5_f1']:.3f} AUPRC={m['pick5_auprc']:.3f}", flush=True)

    # 6 controlled factorial training runs (all evaluated strictly on model_0)
    groups = [
        ("G1_1T_6k_2.4M",          m0_dir,    0,   args.steps_short, 16, False),
        ("G2_1T_18k_2.4M",         m0_dir,    0,   args.steps_long,  16, False),
        ("G3_4T_6k_2.4M",          cohort_4t, 512, args.steps_short, 16, True),
        ("G4_4T_18k_2.4M",         cohort_4t, 512, args.steps_long,  16, True),
        ("G5_4T_18k_5.4M",         cohort_4t, 512, args.steps_long,  24, True),
        ("G6_3T_unseen_18k_2.4M",  cohort_3t, 512, args.steps_long,  16, True),
    ]

    for tag, train_dir, y_stride, steps, base_ch, sep_infer in groups:
        if tag in results:
            print(f"[{tag}] already complete, skipping.", flush=True)
            continue
        gdir = os.path.join(args.out_root, tag)
        os.makedirs(gdir, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "TMV_D1_DATA": "tomograms",
            "TMV_D1_EVEN": os.path.join(train_dir, "tomo_even.mrc"),
            "TMV_D1_ODD": os.path.join(train_dir, "tomo_odd.mrc"),
            "TMV_D1_TLT": os.path.join(train_dir, "tilts.tlt"),
            "TMV_D1_HOLD": "none",
            "TMV_D1_MODE": "a",
            "TMV_D1_SEEDS": "1",
            "TMV_D1_STEPS": str(steps),
            "TMV_D1_CUBE": "64",
            "TMV_D1_BASE": str(base_ch),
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
            "TMV_D1_FREQ_WEIGHT": "-1.0",
            "TMV_D1_COLOR_NOISE": "1",
            "TMV_D1_CONT_CROP": "1",
            "TMV_D1_STRATIFIED": "1",
            "TMV_D1_EMA": "0.995",
            "TMV_D1_CUT_REFILL": "1",
            "TMV_D1_OCT": "1",
            "TMV_D1_TTA": "4",
            "TMV_D1_SKIP": "2",
            "TMV_D1_SSDU_P": "0.25",
            "TMV_D1_SSDU_V2": "1",
            "TMV_D1_SSDU_CTX": "1",
            "TMV_D1_SAVE_HALVES": "1",
            "TMV_D1_MULTI_Y_STRIDE": str(y_stride),
            "TMV_D1_OUT": gdir,
        })
        if sep_infer:
            env["TMV_D1_INFER_EVEN"] = os.path.join(m0_dir, "tomo_even.mrc")
            env["TMV_D1_INFER_ODD"] = os.path.join(m0_dir, "tomo_odd.mrc")

        print(f"\n>>> Running {tag}: train={os.path.basename(train_dir)} steps={steps} base={base_ch} y_stride={y_stride} sep_infer={sep_infer}", flush=True)
        t0 = time.perf_counter()
        log_p = os.path.join(gdir, "train.log")
        with open(log_p, "w") as lf:
            proc = subprocess.run([args.wedge_bin], env=env, stdout=lf, stderr=subprocess.STDOUT)
        wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            tail = open(log_p).read()[-1500:]
            raise RuntimeError(f"{tag} failed (rc={proc.returncode}):\n{tail}")

        vol_avg = os.path.join(gdir, "tomograms_a_s1.mrc")
        vol_ev = os.path.join(gdir, "tomograms_a_s1_even.mrc")
        vol_od = os.path.join(gdir, "tomograms_a_s1_odd.mrc")
        m = eval_model0(vol_avg, vol_ev, vol_od, m0_dir, gdir, tag)
        m["wall_s"] = round(wall_s, 1)
        m["steps"] = steps
        m["base"] = base_ch
        m["y_stride"] = y_stride
        results[tag] = m
        json.dump(results, open(res_path, "w"), indent=2)
        print(
            f"<<< [{tag}] ({wall_s:.1f}s) | CC={m['gt_cc_overall']:.4f} miss={m['gt_cc_missing']:.4f} "
            f"known={m['gt_cc_known']:.4f} prot={m['gt_cc_proteins']:.4f} mem={m['gt_cc_membranes']:.4f} | "
            f"PSNR={m['psnr_db']:.2f} SSIM={m['ssim']:.4f} | Pick5_F1={m['pick5_f1']:.3f} AUPRC={m['pick5_auprc']:.3f} "
            f"Z={m['pick5_z']:.2f} | FWHM_xy={m['fwhm_xy_px']:.2f} FWHM_z={m['fwhm_z_px']:.2f}",
            flush=True,
        )

    make_scaling_figure(results, os.path.join(args.out_root, "cohort_scaling_summary.jpg"))
    print("\n=== COHORT_SCALING_ALL_DONE ===", res_path, flush=True)


if __name__ == "__main__":
    main()
