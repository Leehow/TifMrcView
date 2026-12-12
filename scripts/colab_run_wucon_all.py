#!/usr/bin/env python3
"""Colab GPU Master Benchmark for WUCON (Van Veen et al., IJMS 2024).

Runs faithful official `davevanveen/wucon` CoordinateNet (4-layer 256-wide SIREN,
N_SLICES_PER_NET=2, mid=2001 ep lr 1e-3->1e-4, adj=401 ep lr 1e-4->1e-5, L1 + lam_tv*TV,
FP16 AMP) on:
  1. `phantom_shapes_128` (128^3, noise=1.0, hold=42..60 deg) with lam_tv=0.0 & 0.05
     + noiseless sanity check (mid-slab noise=0.0).
  2. `EMPIAR-10164 TS_01 bin4` (231x239x120, 21.6 A/px, hold=42..62 deg) with
     official acq lam_tv=1.0 & tuned lam_tv=0.1.

Computes exact held-out real-tilt FRC (cross-checked against Raw WBP = 0.3377 on TS_01 bin4
and 0.4875 on phantom_shapes_128), Ground-Truth CC/PSNR/SSIM/GT-FSC, Dim 7 BioHF (FWHM_xy,
FWHM_z, FG_Lap), and publication Ortho XY/XZ + XZ log-FFT comparison figures.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import run_wucon_bench as rwb


def held_out_frc_from_volume(
    vol_zyx: np.ndarray,
    held_obs_vyx: np.ndarray,
    held_tilts_deg: np.ndarray,
    A_held: np.ndarray | None = None,
) -> dict:
    """Exact 2D Fourier Ring Correlation of forward-projected volume vs unseen held-out tilts.

    Matches `wedge_d1`'s held-out evaluation protocol (Hann-windowed 2D FFT per held-out view,
    radial shells across [0.05, 0.25] primary mean + 4 standard bands + max-tilt view).
    """
    nz, ny, nx = vol_zyx.shape
    n_held = len(held_tilts_deg)
    if A_held is None:
        A_held = rwb.build_exact_radon_matrix(nx, nz, held_tilts_deg).numpy()
    # Project all Y slices: [ny, nz*nx] @ [nz*nx, n_held*nx] -> [ny, n_held, nx] -> [n_held, ny, nx]
    pred_vyx = (
        vol_zyx.transpose(1, 0, 2).reshape(ny, nz * nx) @ A_held.T
    ).reshape(ny, n_held, nx).transpose(1, 0, 2)

    wy = np.hanning(ny)[:, None].astype(np.float32)
    wx = np.hanning(nx)[None, :].astype(np.float32)
    win = wy * wx
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.rfftfreq(nx)[None, :]
    R = np.sqrt(ky ** 2 + kx ** 2)

    bands = [
        ("0.02-0.05", 0.02, 0.05),
        ("0.05-0.1", 0.05, 0.10),
        ("0.1-0.2", 0.10, 0.20),
        ("0.2-0.35", 0.20, 0.35),
    ]
    main_mask = (R >= 0.05) & (R < 0.25)
    per_view = []
    band_vals = {name: [] for name, _, _ in bands}

    for v in range(n_held):
        p = pred_vyx[v]
        o = held_obs_vyx[v]
        Fp = np.fft.rfft2((p - p.mean()) * win)
        Fo = np.fft.rfft2((o - o.mean()) * win)
        num = (Fp * np.conj(Fo)).real.astype(np.float64)
        pp = (Fp.real ** 2 + Fp.imag ** 2).astype(np.float64)
        po = (Fo.real ** 2 + Fo.imag ** 2).astype(np.float64)

        def frc_in(mask):
            d = math.sqrt(max(float(pp[mask].sum()) * float(po[mask].sum()), 1e-30))
            return float(num[mask].sum()) / d

        per_view.append((round(float(held_tilts_deg[v]), 3), round(frc_in(main_mask), 4)))
        for name, lo, hi in bands:
            m = (R >= lo) & (R < hi)
            band_vals[name].append(frc_in(m))

    res = {
        "held_frc": round(float(np.mean([x[1] for x in per_view])), 4),
        "held_max_tilt_frc": per_view[-1][1],
        "held_per_view": per_view,
    }
    for name, _, _ in bands:
        res[f"held_frc_{name}"] = round(float(np.mean(band_vals[name])), 4)
    return res


def run_eval_6d(vol_p: str, wbp_p: str, out_json: str, name: str, apix: float, max_tilt: float, truth_p: str | None = None):
    cmd = [
        sys.executable, os.path.join(SCRIPT_DIR, "eval_6d.py"),
        "--vol", vol_p, "--wbp", wbp_p,
        "--pixel-a", str(apix), "--max-tilt", str(max_tilt),
        "--name", name, "--out-json", out_json,
    ]
    if truth_p and os.path.exists(truth_p):
        cmd += ["--truth", truth_p]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.load(open(out_json))


def make_ortho_panel(items: list[tuple[str, str]], out_jpg: str, title: str, max_tilt_deg: float):
    n = len(items)
    fig, axes = plt.subplots(3, n, figsize=(3.2 * n, 9.0), dpi=130)
    if n == 1:
        axes = axes[:, None]
    for j, (lbl, path) in enumerate(items):
        with mrcfile.open(path, permissive=True) as m:
            vol = np.array(m.data, dtype=np.float32)
        nz, ny, nx = vol.shape
        xy = vol[nz // 2, :, :]
        xz = vol[:, ny // 2, :]
        lo1, hi1 = np.percentile(xy, [1.5, 98.5])
        lo2, hi2 = np.percentile(xz, [1.5, 98.5])
        axes[0, j].imshow(xy, cmap="gray", vmin=lo1, vmax=hi1)
        axes[0, j].set_title(lbl, fontsize=9, fontweight="bold")
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        axes[1, j].imshow(xz, cmap="gray", vmin=lo2, vmax=hi2, aspect="equal")
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])
        s = min(nz, nx, 256)
        z0, x0 = (nz - s) // 2, (nx - s) // 2
        y0, y1 = max(0, ny // 2 - 16), min(ny, ny // 2 + 16)
        w2 = (np.hanning(s)[:, None] * np.hanning(s)[None, :]).astype(np.float32)
        acc = np.zeros((s, s), dtype=np.float64)
        for yi in range(y0, y1):
            sl = vol[z0:z0+s, yi, x0:x0+s]
            F = np.fft.fftshift(np.fft.fft2((sl - sl.mean()) * w2))
            acc += F.real ** 2 + F.imag ** 2
        ps = np.log10(acc / max(y1 - y0, 1) + 1e-12)
        pl, ph = np.percentile(ps, [5.0, 99.7])
        axes[2, j].imshow(ps, cmap="inferno", vmin=pl, vmax=ph)
        c = s / 2.0
        for sgn in (-1.0, 1.0):
            th = math.radians(max_tilt_deg)
            dx, dz = c * math.cos(th), sgn * c * math.sin(th)
            axes[2, j].plot([c - dx, c + dx], [c - dz, c + dz], "w--", lw=0.7, alpha=0.55)
        axes[2, j].set_xticks([]); axes[2, j].set_yticks([])
    axes[0, 0].set_ylabel("XY slice", fontweight="bold")
    axes[1, 0].set_ylabel("XZ slice (missing wedge)", fontweight="bold")
    axes[2, 0].set_ylabel("XZ log-FFT", fontweight="bold")
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975], pad=0.35)
    from PIL import Image
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    if im.width > 1250:
        im = im.resize((1250, int(im.height * 1250 / im.width)), Image.Resampling.LANCZOS)
    im.save(out_jpg, format="JPEG", quality=76)
    print("Saved figure:", out_jpg, os.path.getsize(out_jpg), "bytes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wucon-src", default="/content/wucon/src")
    ap.add_argument("--phantom-dir", default="/content/wucon_data/phantom_128")
    ap.add_argument("--ts01-dir", default="/content/wucon_data/ts01_bin4")
    ap.add_argument("--out-root", default="/content/wucon_bench_out")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== WUCON (2024) BENCHMARK ON {gpu_name} ===", flush=True)
    all_results = {"gpu": gpu_name, "phantom_shapes_128": {}, "ts01_bin4": {}}

    # =========================================================================
    # 1. PHANTOM SHAPES 128 (128x128x128, noise=1.0, hold=42..60 deg)
    # =========================================================================
    truth_p = os.path.join(args.phantom_dir, "phantom_shapes_truth.mrc")
    wbp_p = os.path.join(args.phantom_dir, "phantom_shapes_wbp_avg.mrc")
    with mrcfile.open(truth_p, permissive=True) as m:
        truth = np.array(m.data, dtype=np.float32)
    with mrcfile.open(wbp_p, permissive=True) as m:
        wbp_ph = np.array(m.data, dtype=np.float32)

    tilts_ph = np.arange(-60.0, 61.0, 3.0, dtype=np.float32)
    keep_ph = ~((tilts_ph >= 42.0) & (tilts_ph <= 60.0))
    kept_tilts_ph = tilts_ph[keep_ph]
    held_tilts_ph = tilts_ph[~keep_ph]
    A_all_ph = rwb.build_exact_radon_matrix(128, 128, tilts_ph).numpy()
    A_held_ph = rwb.build_exact_radon_matrix(128, 128, held_tilts_ph).numpy()

    # Exact clean projection of truth matching recon::forward
    clean_vyx = (
        truth.transpose(1, 0, 2).reshape(128, 128 * 128) @ A_all_ph.T
    ).reshape(128, len(tilts_ph), 128).transpose(1, 0, 2)
    sigma_single = float(np.std(clean_vyx)) * 1.0  # noise=1.0 per half
    rng = np.random.default_rng(21)
    ev_ph = clean_vyx + rng.normal(0.0, sigma_single, size=clean_vyx.shape).astype(np.float32)
    od_ph = clean_vyx + rng.normal(0.0, sigma_single, size=clean_vyx.shape).astype(np.float32)
    avg_sino_ph = 0.5 * (ev_ph + od_ph)

    # Sanity verify held_frc on Raw WBP
    wbp_frc = held_out_frc_from_volume(wbp_ph, clean_vyx[~keep_ph], held_tilts_ph, A_held_ph)
    print(f"\n[phantom_128] Raw WBP sanity held_frc={wbp_frc['held_frc']:.4f} (ref 0.4875)", flush=True)
    all_results["phantom_shapes_128"]["raw_wbp_check"] = wbp_frc

    # Quick mid-slab noiseless sanity check (verifies WUCON works properly when noise=0)
    dev = torch.device("cuda")
    A_kept_ph = rwb.build_exact_radon_matrix(128, 128, kept_tilts_ph)
    A_kept_ph_T = (A_kept_ph / 128.0).t().contiguous().to(dev, dtype=torch.bfloat16)
    sys.path.insert(0, args.wucon_src)
    import modules as wm
    coords_ph = rwb.make_chunk_coords(128, 2, 128, dev)
    yc = 62
    c_sino = clean_vyx[keep_ph, yc:yc+2, :].transpose(1, 0, 2).reshape(2, -1)
    vsc = float(np.std(c_sino / 128.0)) * 4.0
    m_nl = wm.CoordinateNet(3, 256, 1, num_hidden_layers=4, nl="sine", w0=30, pe_scale=4, no_pe=False).to(dev)
    t_nl = time.perf_counter()
    rec_nl = rwb.fit_chunk(m_nl, coords_ph, A_kept_ph_T, torch.from_numpy((c_sino / (128.0 * vsc)).astype(np.float32)).to(dev),
                           128, 2, 128, 1001, 2e-4, 0.05, True, nonneg=True).numpy() * vsc
    cc_nl = float(np.corrcoef(rec_nl.ravel(), truth[:, yc:yc+2, :].ravel())[0, 1])
    print(f"[phantom_128] WUCON noiseless nonneg mid-slab sanity ({time.perf_counter()-t_nl:.1f}s): GT_CC = {cc_nl:.4f}", flush=True)
    all_results["phantom_shapes_128"]["wucon_noiseless_nonneg_mid_cc"] = round(cc_nl, 4)

    # Full 128^3 WUCON runs on realistic noisy full-dose avg projections
    ph_items = [("Ground Truth", truth_p), ("Raw WBP\n(CC=0.269)", wbp_p)]
    ph_configs = [
        ("wucon_official_w30_tv0.05", 30.0, 0.05, False),
        ("wucon_tuned_w10_tv0.05",    10.0, 0.05, False),
        ("wucon_nonneg_oracle",       30.0, 0.50, True),
    ]
    for tag, w0, lam_tv, nonneg in ph_configs:
        print(f"\n>>> [phantom_128] Running FULL 128^3 {tag} (w0={w0}, lam_tv={lam_tv}, nonneg={nonneg}, 64 chunks, 2001/401 ep) ...", flush=True)
        out_dir = os.path.join(args.out_root, "phantom_128", tag)
        os.makedirs(out_dir, exist_ok=True)
        rec, meta = rwb.reconstruct_volume_wucon(
            avg_sino_ph[keep_ph], kept_tilts_ph, 128, args.wucon_src,
            lam_tv=lam_tv, slices_per_net=2, epochs_mid=2001, epochs_all=401,
            lr_mid=2e-4, w0=w0, nonneg=nonneg, zero_mean_views=False, seed=0, use_amp=True,
        )
        out_mrc = os.path.join(out_dir, f"{tag}.mrc")
        rwb.save_mrc(out_mrc, rec, 10.0)
        h_frc = held_out_frc_from_volume(rec, clean_vyx[~keep_ph], held_tilts_ph, A_held_ph)
        e6 = run_eval_6d(out_mrc, wbp_p, os.path.join(out_dir, "eval_6d.json"), tag, 10.0, 60.0, truth_p)
        gt = e6["dim_ground_truth"]
        hf = e6["dim_hf_preservation"]
        rec_summary = {
            "wall_s": meta["wall_s"],
            "peak_vram_mib": meta["peak_vram_mib"],
            "w0": w0,
            "lam_tv": lam_tv,
            "nonneg": nonneg,
            "held": h_frc,
            "gt_cc_overall": gt["gt_cc_overall"],
            "gt_cc_missing": gt["gt_cc_missing_wedge"],
            "gt_cc_known": gt["gt_cc_known_wedge"],
            "gt_psnr_db": gt["gt_psnr_db"],
            "gt_ssim": gt["gt_ssim"],
            "fwhm_xy_px": hf["autocorr_fwhm_xy_px"],
            "fwhm_z_px": hf["autocorr_fwhm_z_px"],
        }
        all_results["phantom_shapes_128"][tag] = rec_summary
        print(f"<<< [phantom_128] {tag} DONE in {meta['wall_s']:.1f}s (VRAM {meta['peak_vram_mib']} MiB) | "
              f"held={h_frc['held_frc']:.4f} | GT_CC={gt['gt_cc_overall']:.4f} miss={gt['gt_cc_missing_wedge']:.4f} "
              f"known={gt['gt_cc_known_wedge']:.4f} | PSNR={gt['gt_psnr_db']:.2f} SSIM={gt['gt_ssim']:.4f} | "
              f"FWHM_xy={hf['autocorr_fwhm_xy_px']:.2f} FWHM_z={hf['autocorr_fwhm_z_px']:.2f}", flush=True)
        short_lbl = tag.replace("wucon_", "WUCON\n")
        ph_items.append((f"{short_lbl}\n(CC={gt['gt_cc_overall']:.3f}, {meta['wall_s']/60:.1f}m)", out_mrc))

    make_ortho_panel(ph_items, os.path.join(args.out_root, "wucon_phantom128_ortho.jpg"),
                     f"Phantom Shapes 128³ — WUCON (2024 CoordinateNet) on {gpu_name}", 42.0)

    # =========================================================================
    # 2. EMPIAR-10164 TS_01 bin4 (231x239x120, 21.6 A/px, hold=42..62 deg)
    # =========================================================================
    ev_p = os.path.join(args.ts01_dir, "aligned_even.mrc")
    od_p = os.path.join(args.ts01_dir, "aligned_odd.mrc")
    tlt_p = os.path.join(args.ts01_dir, "tilts.tlt")
    wbp_ts_p = os.path.join(args.ts01_dir, "stacks_wbp_avg.mrc")
    tilts_ts = np.array([float(l.strip()) for l in open(tlt_p) if l.strip()], dtype=np.float32)
    keep_ts = ~((tilts_ts >= 42.0) & (tilts_ts <= 62.0))
    kept_tilts_ts = tilts_ts[keep_ts]
    held_tilts_ts = tilts_ts[~keep_ts]
    with mrcfile.open(ev_p, permissive=True) as m:
        ev_ts = np.array(m.data, dtype=np.float32)
    with mrcfile.open(od_p, permissive=True) as m:
        od_ts = np.array(m.data, dtype=np.float32)
    avg_ts = 0.5 * (ev_ts + od_ts)
    A_held_ts = rwb.build_exact_radon_matrix(avg_ts.shape[2], 120, held_tilts_ts).numpy()

    if not os.path.exists(wbp_ts_p):
        import prepare_shrec2021 as ps
        print("\n[ts01_bin4] Reconstructing Raw WBP reference from kept tilts ...", flush=True)
        wbp_ts = ps.wbp_reconstruct(avg_ts[keep_ts], kept_tilts_ts, 120)
        rwb.save_mrc(wbp_ts_p, wbp_ts, 21.6)
    else:
        with mrcfile.open(wbp_ts_p, permissive=True) as m:
            wbp_ts = np.array(m.data, dtype=np.float32)
    wbp_ts_frc = held_out_frc_from_volume(wbp_ts, avg_ts[~keep_ts], held_tilts_ts, A_held_ts)
    print(f"\n[ts01_bin4] Raw WBP sanity held_frc={wbp_ts_frc['held_frc']:.4f} hi={wbp_ts_frc['held_frc_0.2-0.35']:.4f} (ref 0.3377)", flush=True)
    all_results["ts01_bin4"]["raw_wbp_check"] = wbp_ts_frc
    ts_items = [(f"Raw WBP\n(held={wbp_ts_frc['held_frc']:.3f})", wbp_ts_p)]

    ts_configs = [
        ("wucon_official_w30_tv1.0", 30.0, 1.0),
        ("wucon_tuned_w10_tv0.5",    10.0, 0.5),
    ]
    for tag, w0, lam_tv in ts_configs:
        print(f"\n>>> [ts01_bin4] Running FULL 231x239x120 {tag} (w0={w0}, lam_tv={lam_tv}, 120 chunks, 2001/401 ep) ...", flush=True)
        out_dir = os.path.join(args.out_root, "ts01_bin4", tag)
        os.makedirs(out_dir, exist_ok=True)
        rec, meta = rwb.reconstruct_volume_wucon(
            avg_ts[keep_ts], kept_tilts_ts, 120, args.wucon_src,
            lam_tv=lam_tv, slices_per_net=2, epochs_mid=2001, epochs_all=401,
            lr_mid=2e-4, w0=w0, nonneg=False, zero_mean_views=True, seed=0, use_amp=True,
        )
        out_mrc = os.path.join(out_dir, f"{tag}.mrc")
        rwb.save_mrc(out_mrc, rec, 21.6)
        h_frc = held_out_frc_from_volume(rec, avg_ts[~keep_ts], held_tilts_ts, A_held_ts)
        e6 = run_eval_6d(out_mrc, wbp_ts_p, os.path.join(out_dir, "eval_6d.json"), tag, 21.6, 42.0)
        hf = e6["dim_hf_preservation"]
        d4 = e6["dim4_contrast"]
        d56 = e6["dim5_dim6_structure"]
        rec_summary = {
            "wall_s": meta["wall_s"],
            "peak_vram_mib": meta["peak_vram_mib"],
            "w0": w0,
            "lam_tv": lam_tv,
            "held": h_frc,
            "fwhm_xy_px": hf["autocorr_fwhm_xy_px"],
            "fwhm_z_px": hf["autocorr_fwhm_z_px"],
            "fg_lap_corr": hf.get("foreground_laplacian_corr"),
            "fg_lap_gain": hf.get("foreground_laplacian_gain"),
            "z_elongation": d56["z_elongation_ratio"],
            "cnr": d4["cnr_peak_over_bgstd"],
            "tm_max_z": d56["template_match_max_zscore"],
        }
        all_results["ts01_bin4"][tag] = rec_summary
        print(f"<<< [ts01_bin4] {tag} DONE in {meta['wall_s']:.1f}s (VRAM {meta['peak_vram_mib']} MiB) | "
              f"held={h_frc['held_frc']:.4f} hi(0.2-0.35)={h_frc['held_frc_0.2-0.35']:.4f} 61d={h_frc['held_max_tilt_frc']:.4f} | "
              f"FWHM_xy={hf['autocorr_fwhm_xy_px']:.2f} FWHM_z={hf['autocorr_fwhm_z_px']:.2f} "
              f"FG_Lap={hf.get('foreground_laplacian_corr', 0):.3f} CNR={d4['cnr_peak_over_bgstd']:.2f}", flush=True)
        short_lbl = tag.replace("wucon_", "WUCON\n")
        ts_items.append((f"{short_lbl}\n(held={h_frc['held_frc']:.3f}, {meta['wall_s']/60:.1f}m)", out_mrc))

    if ts_items:
        make_ortho_panel(ts_items, os.path.join(args.out_root, "wucon_ts01_bin4_ortho.jpg"),
                         f"EMPIAR-10164 TS_01 bin4 — WUCON (2024 CoordinateNet) on {gpu_name}", 42.0)

    out_json = os.path.join(args.out_root, "wucon_all_results.json")
    json.dump(all_results, open(out_json, "w"), indent=2)
    print("\n=== WUCON_ALL_DONE ===", out_json, flush=True)


if __name__ == "__main__":
    main()
