#!/usr/bin/env python3
"""Paper 1 Frozen Unified Evaluator & Slice Exporter (EXP-P0-1 & EXP-P0-2).

Enforces Runbook Section 0 execution invariants:
  - Single cross-half held-out tilt FRC metric (`quality::score_halves` via frozen `wedge_d1`)
  - Exact physical voxel spacing (`voxel_a` in Angstrom; e.g. 5.4 / 10.8 / 21.6 A/vx)
  - Exact memory units (`peak_vram_bytes`, `peak_vram_mib`, `peak_vram_gib = mib / 1024`)
  - Separate `sd_view` / `se_view` (never conflated with cross-seed `sd_seed`)
  - Explicit `alignment_used_withheld_tilts` provenance flag
  - Mandatory `raw_wbp` and `gauss_wbp_s1` baseline support + full `eval_6d` columns
    (3DFSC sphericity, z/xy, unbiased SNR dB, template-matching peak Z & p9999, HF audit)
  - Appends canonical rows to `unified_eval_results.csv` and `per_view_frc.csv`
  - Optional `--export-slices` dumps raw float32 `.npy` ortho slices, kx-kz log-FFT,
    Restored-WBP difference slices, and `roi_coords.json` for publication vector figures.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import eval_6d as E6  # noqa: E402


UNIFIED_FIELDS = [
    "run_id", "exp_id", "git_commit", "dataset", "voxel_a", "method", "seed",
    "gpu_name", "backend", "num_params", "steps", "cube", "batch",
    "wall_s", "train_s", "pred_s",
    "peak_vram_bytes", "peak_vram_mib", "peak_vram_gib",
    "alignment_used_withheld_tilts", "input_fsc05", "input_fsc20", "input_fsc35", "resolved_skip", "resolved_ssdu_p",
    "held_n_views", "held_frc", "held_frc_sd_view", "held_frc_se_view",
    "held_frc_002_005", "held_frc_005_010", "held_frc_010_020", "held_frc_020_035",
    "steepest_tilt_deg", "steepest_tilt_frc",
    "used_frc", "used_frc_se_view",
    "fsc3d_sphericity_05", "fsc3d_z_over_xy", "fsc3d_wedge_005_025", "fsc3d_known_005_025",
    "unbiased_fg_snr_db", "cnr_peak_over_bgstd", "z_elongation_ratio",
    "autocorr_fwhm_xy_px", "autocorr_fwhm_z_px",
    "tm_max_zscore", "tm_p9999_zscore",
    "bio_hf_ret_020_035", "bio_fg_lap_gain", "bio_fg_lap_corr",
    "gt_overall_corr", "gt_missing_corr", "gt_unrelated_power",
    "gt_sheets_missing", "gt_rods_missing", "gt_rods_unrel", "gt_blobs_missing",
    "gt_psnr_db", "gt_ssim",
    "notes",
]

PER_VIEW_FIELDS = [
    "run_id", "exp_id", "git_commit", "dataset", "voxel_a", "method", "seed",
    "tilt_deg", "frc_005_025", "frc_002_005", "frc_005_010", "frc_010_020", "frc_020_035",
]


def save_mrc_f32(path: str, vol: np.ndarray, voxel_a: float = 1.0):
    import struct
    v = np.asarray(vol, dtype=np.float32)
    nz, ny, nx = v.shape
    hdr = bytearray(1024)
    struct.pack_into("<10i", hdr, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz)
    struct.pack_into(
        "<6f", hdr, 40,
        float(nx * voxel_a), float(ny * voxel_a), float(nz * voxel_a),
        90.0, 90.0, 90.0,
    )
    struct.pack_into("<3i", hdr, 64, 1, 2, 3)
    struct.pack_into("<3f", hdr, 76, float(v.min()), float(v.max()), float(v.mean()))
    hdr[208:212] = b"MAP "
    hdr[212:216] = b"DA\x00\x00"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(v.tobytes())


def append_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def score_with_wedge_d1(
    wedge_d1_bin: str,
    d1_env: dict,
    pred_even: str,
    pred_odd: str,
    score_name: str,
    work_dir: Path,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    jsonl = work_dir / "d1.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    env = os.environ.copy()
    env.update({k: str(v) for k, v in d1_env.items()})
    env.update({
        "TMV_D1_MODE": "none",
        "TMV_D1_OUT": str(work_dir),
        "TMV_D1_SCORE": f"{pred_even},{pred_odd}",
        "TMV_D1_SCORE_NAME": score_name,
    })
    p = subprocess.run([wedge_d1_bin], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (work_dir / f"score_{score_name}.log").write_text(p.stdout)
    if p.returncode != 0:
        raise RuntimeError(f"wedge_d1 score failed (rc={p.returncode}):\n{p.stdout[-1500:]}")
    recs = [json.loads(ln) for ln in jsonl.read_text().splitlines() if ln.strip()]
    for r in reversed(recs):
        if r.get("mode") == score_name:
            return r
    return recs[-1] if recs else {}


def export_figure_slices(
    out_dir: Path,
    dataset: str,
    method: str,
    voxel_a: float,
    vol_mean: np.ndarray,
    wbp_mean: np.ndarray | None,
    roi_center: tuple[int, int, int] | None = None,
    slab_thickness: int = 1,
):
    """Export EXP-P0-2 raw float32 ortho slices, 2D kx-kz log-FFT, and Restored-WBP diffs."""
    sdir = out_dir / dataset / method
    sdir.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = vol_mean.shape
    zc, yc, xc = roi_center if roi_center is not None else (nz // 2, ny // 2, nx // 2)
    half = slab_thickness // 2

    def slab(arr, axis, idx):
        lo = max(0, idx - half)
        hi = min(arr.shape[axis], idx + half + 1)
        if axis == 0:
            return arr[lo:hi, :, :].mean(axis=0).astype(np.float32)
        if axis == 1:
            return arr[:, lo:hi, :].mean(axis=1).astype(np.float32)
        return arr[:, :, lo:hi].mean(axis=2).astype(np.float32)

    xy = slab(vol_mean, 0, zc)
    xz = slab(vol_mean, 1, yc)
    yz = slab(vol_mean, 2, xc)
    np.save(sdir / "xy.npy", xy)
    np.save(sdir / "xz.npy", xz)
    np.save(sdir / "yz.npy", yz)

    # Central kx-kz 2D log-power spectrum (averaged over central Y slab to suppress single-slice noise)
    y0, y1 = max(0, ny // 4), min(ny, 3 * ny // 4)
    wy = np.hanning(nz)[:, None] * np.hanning(nx)[None, :]
    acc_p = np.zeros((nz, nx), dtype=np.float64)
    step_y = max(1, (y1 - y0) // 64)
    cnt = 0
    for yy in range(y0, y1, step_y):
        sl = vol_mean[:, yy, :].astype(np.float64)
        sl = sl - sl.mean()
        F = np.fft.fftshift(np.fft.fft2(sl * wy))
        acc_p += (F.real ** 2 + F.imag ** 2)
        cnt += 1
    log_fft_xz = np.log10(acc_p / max(cnt, 1) + 1e-12).astype(np.float32)
    np.save(sdir / "kx_kz_log_fft.npy", log_fft_xz)

    diff_saved = False
    if wbp_mean is not None and wbp_mean.shape == vol_mean.shape:
        # Affine-match restored mean to WBP mean on bio range so diff is scale-invariant
        vm = vol_mean.astype(np.float64)
        wm = wbp_mean.astype(np.float64)
        lo_w, hi_w = np.percentile(wm, [1.0, 99.0])
        m_bio = (wm >= lo_w) & (wm <= hi_w)
        v_s = (vm - vm[m_bio].mean()) / (vm[m_bio].std() + 1e-12)
        w_s = (wm - wm[m_bio].mean()) / (wm[m_bio].std() + 1e-12)
        diff = (v_s - w_s).astype(np.float32)
        np.save(sdir / "diff_xz.npy", slab(diff, 1, yc))
        np.save(sdir / "diff_xy.npy", slab(diff, 0, zc))
        np.save(sdir / "diff_yz.npy", slab(diff, 2, xc))
        diff_saved = True

    meta = {
        "dataset": dataset,
        "method": method,
        "shape_zyx": [int(nz), int(ny), int(nx)],
        "voxel_a": float(voxel_a),
        "nm_per_voxel": round(float(voxel_a) / 10.0, 4),
        "center_zyx": [int(zc), int(yc), int(xc)],
        "slab_thickness": int(slab_thickness),
        "files": {
            "xy": "xy.npy", "xz": "xz.npy", "yz": "yz.npy",
            "kx_kz_log_fft": "kx_kz_log_fft.npy",
            "diff_saved": diff_saved,
        },
        "display_p1_p99_xz": [float(np.percentile(xz, 1.0)), float(np.percentile(xz, 99.0))],
    }
    (sdir / "roi_coords.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def evaluate_run(args):
    ev, px_hdr = E6.load_mrc(args.even)
    od, _ = E6.load_mrc(args.odd)
    voxel_a = float(args.voxel_a) if args.voxel_a > 0 else float(px_hdr)
    vol_mean = 0.5 * (ev + od)

    raw_ev = E6.load_mrc(args.raw_even)[0] if args.raw_even else None
    raw_od = E6.load_mrc(args.raw_odd)[0] if args.raw_odd else None
    wbp_mean = 0.5 * (raw_ev + raw_od) if (raw_ev is not None and raw_od is not None) else None
    truth = E6.load_mrc(args.truth)[0] if args.truth else None

    # 1. Optional wedge_d1 cross-half held-out FRC + phantom ground-truth scorer
    d1_rec = {}
    d1_inp = {}
    if args.d1_json and Path(args.d1_json).exists():
        recs = [json.loads(ln) for ln in Path(args.d1_json).read_text().splitlines() if ln.strip()]
        inps = [r for r in recs if r.get("mode") == "input"]
        if inps:
            d1_inp = inps[-1]
        if args.d1_mode_match:
            matches = [r for r in recs if r.get("mode") == args.d1_mode_match]
            d1_rec = matches[-1] if matches else recs[-1]
        else:
            d1_rec = recs[-1]
    elif args.wedge_d1_bin and args.d1_env_json:
        d1_env = json.loads(Path(args.d1_env_json).read_text()) if Path(args.d1_env_json).exists() else json.loads(args.d1_env_json)
        score_dir = Path(args.work_dir) / f"score_{args.run_id}"
        d1_rec = score_with_wedge_d1(args.wedge_d1_bin, d1_env, args.even, args.odd, args.method, score_dir)
        sj = score_dir / "d1.jsonl"
        if sj.exists():
            inps = [json.loads(ln) for ln in sj.read_text().splitlines() if ln.strip() and json.loads(ln).get("mode") == "input"]
            if inps:
                d1_inp = inps[-1]

    ms = d1_rec.get("measures", {})
    hpv = d1_rec.get("heldPerView", [])
    hpv_bands = d1_rec.get("heldPerViewBands", [])

    # Compute exact cross-view SD & SE separately (Section 0 invariant #5)
    held_vals = [float(v[1]) for v in hpv] if hpv else []
    held_n = len(held_vals)
    held_frc = float(ms["held_frc"]) if "held_frc" in ms else (float(np.mean(held_vals)) if held_vals else None)
    held_sd_view = float(np.std(held_vals, ddof=1)) if held_n >= 2 else None
    held_se_view = float(ms["held_frc_se"]) if "held_frc_se" in ms else (held_sd_view / math.sqrt(held_n) if held_sd_view is not None else None)
    steepest_tilt, steepest_frc = None, None
    if hpv:
        st = max(hpv, key=lambda pair: abs(float(pair[0])))
        steepest_tilt, steepest_frc = float(st[0]), float(st[1])

    # 2. Unified 6D + High-Freq evaluation on exact same (ev, od)
    d23 = E6.dim2_and_dim3_spectral(vol_mean, wbp_mean, ev, od, raw_ev, raw_od, max_tilt_deg=args.max_tilt)
    d4 = E6.dim4_realspace_contrast(vol_mean, ev, od)
    d56 = E6.dim5_and_dim6_structure(vol_mean, voxel_a)
    dhf = E6.dim_hf_preservation(
        vol_mean, voxel_a, ev, od, raw_ev, raw_od,
        fwhm_xy=d56["autocorr_fwhm_xy_px"], fwhm_z=d56["autocorr_fwhm_z_px"],
        max_tilt_deg=args.max_tilt,
    )
    dgt = E6.dim_ground_truth(vol_mean, truth, voxel_a, max_tilt_deg=args.max_tilt) if truth is not None else {}

    peak_mib = int(args.peak_vram_mib)
    peak_bytes = int(args.peak_vram_bytes) if args.peak_vram_bytes > 0 else peak_mib * 1024 * 1024
    peak_gib = round(peak_bytes / float(1024 ** 3), 4)

    def r4(val):
        return round(float(val), 4) if val is not None and math.isfinite(float(val)) else ""

    row = {
        "run_id": args.run_id,
        "exp_id": args.exp_id,
        "git_commit": args.git_commit,
        "dataset": args.dataset,
        "voxel_a": round(voxel_a, 3),
        "method": args.method,
        "seed": args.seed,
        "gpu_name": args.gpu_name,
        "backend": d1_rec.get("backend", args.backend),
        "num_params": args.num_params if args.num_params > 0 else d1_rec.get("numParams", ""),
        "steps": args.steps if args.steps > 0 else d1_rec.get("steps", ""),
        "cube": args.cube if args.cube > 0 else d1_rec.get("cube", ""),
        "batch": args.batch if args.batch > 0 else d1_rec.get("batch", ""),
        "wall_s": round(args.wall_s, 2) if args.wall_s >= 0 else r4(ms.get("wall_s")),
        "train_s": round(args.train_s, 2) if args.train_s >= 0 else r4(ms.get("train_s")),
        "pred_s": round(args.pred_s, 2) if args.pred_s >= 0 else "",
        "peak_vram_bytes": peak_bytes,
        "peak_vram_mib": peak_mib,
        "peak_vram_gib": peak_gib,
        "alignment_used_withheld_tilts": str(bool(args.alignment_used_withheld_tilts)).lower(),
        "input_fsc05": r4(d1_rec.get("inputFsc05", d1_inp.get("inputFsc05"))),
        "input_fsc20": r4(d1_rec.get("inputFsc20", d1_inp.get("inputFsc20"))),
        "input_fsc35": r4(d1_rec.get("inputFsc35", d1_inp.get("inputFsc35"))),
        "resolved_skip": d1_rec.get("resolvedSkip", ""),
        "resolved_ssdu_p": r4(d1_rec.get("resolvedSsduP")),
        "held_n_views": held_n,
        "held_frc": r4(held_frc),
        "held_frc_sd_view": r4(held_sd_view),
        "held_frc_se_view": r4(held_se_view),
        "held_frc_002_005": r4(ms.get("held_frc_0.02-0.05")),
        "held_frc_005_010": r4(ms.get("held_frc_0.05-0.1")),
        "held_frc_010_020": r4(ms.get("held_frc_0.1-0.2")),
        "held_frc_020_035": r4(ms.get("held_frc_0.2-0.35")),
        "steepest_tilt_deg": round(steepest_tilt, 3) if steepest_tilt is not None else "",
        "steepest_tilt_frc": r4(steepest_frc),
        "used_frc": r4(ms.get("used_frc")),
        "used_frc_se_view": r4(ms.get("used_frc_se")),
        "fsc3d_sphericity_05": r4(d23.get("fsc3d_sphericity_0.5")),
        "fsc3d_z_over_xy": r4(d23.get("fsc3d_z_over_xy")),
        "fsc3d_wedge_005_025": r4(d23.get("fsc3d_wedge_0.05_0.25")),
        "fsc3d_known_005_025": r4(d23.get("fsc3d_known_0.05_0.25")),
        "unbiased_fg_snr_db": r4(d4.get("unbiased_fg_snr_db")),
        "cnr_peak_over_bgstd": r4(d4.get("cnr_peak_over_bgstd")),
        "z_elongation_ratio": r4(d56.get("z_elongation_ratio")),
        "autocorr_fwhm_xy_px": r4(d56.get("autocorr_fwhm_xy_px")),
        "autocorr_fwhm_z_px": r4(d56.get("autocorr_fwhm_z_px")),
        "tm_max_zscore": r4(d56.get("template_match_max_zscore")),
        "tm_p9999_zscore": r4(d56.get("template_match_p9999_zscore")),
        "bio_hf_ret_020_035": r4(dhf.get("bio_hf_ret_0.20_0.35")),
        "bio_fg_lap_gain": r4(dhf.get("bio_fg_lap_gain")),
        "bio_fg_lap_corr": r4(dhf.get("bio_fg_lap_corr")),
        "gt_overall_corr": r4(ms.get("overall_corr", dgt.get("gt_cc_overall"))),
        "gt_missing_corr": r4(ms.get("missing_corr", dgt.get("gt_cc_missing_wedge"))),
        "gt_unrelated_power": r4(ms.get("unrelated_power")),
        "gt_sheets_missing": r4(ms.get("sheets_missing_corr")),
        "gt_rods_missing": r4(ms.get("rods_missing_corr")),
        "gt_rods_unrel": r4(ms.get("rods_unrelated_power")),
        "gt_blobs_missing": r4(ms.get("blobs_missing_corr")),
        "gt_psnr_db": r4(dgt.get("gt_psnr_db")),
        "gt_ssim": r4(dgt.get("gt_ssim")),
        "notes": args.notes,
    }

    pv_rows = []
    if hpv_bands:
        for b in hpv_bands:
            pv_rows.append({
                "run_id": args.run_id, "exp_id": args.exp_id, "git_commit": args.git_commit,
                "dataset": args.dataset, "voxel_a": round(voxel_a, 3), "method": args.method, "seed": args.seed,
                "tilt_deg": round(float(b["tilt_deg"]), 4),
                "frc_005_025": r4(b["frc_005_025"]),
                "frc_002_005": r4(b["frc_002_005"]),
                "frc_005_010": r4(b["frc_005_010"]),
                "frc_010_020": r4(b["frc_010_020"]),
                "frc_020_035": r4(b["frc_020_035"]),
            })
    elif hpv:
        for ang, frc in hpv:
            pv_rows.append({
                "run_id": args.run_id, "exp_id": args.exp_id, "git_commit": args.git_commit,
                "dataset": args.dataset, "voxel_a": round(voxel_a, 3), "method": args.method, "seed": args.seed,
                "tilt_deg": round(float(ang), 4),
                "frc_005_025": r4(frc),
                "frc_002_005": "", "frc_005_010": "", "frc_010_020": "", "frc_020_035": "",
            })

    bundle = Path(args.bundle_dir)
    bundle.mkdir(parents=True, exist_ok=True)
    append_csv(bundle / "unified_eval_results.csv", UNIFIED_FIELDS, [row])
    if pv_rows:
        append_csv(bundle / "per_view_frc.csv", PER_VIEW_FIELDS, pv_rows)

    # Save loss history CSV if present
    hist = d1_rec.get("history", [])
    if hist:
        ldir = bundle / "loss_curves"
        ldir.mkdir(parents=True, exist_ok=True)
        with open(ldir / f"{args.run_id}_loss.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "loss"])
            for st, lv in hist:
                w.writerow([st, lv])

    # Optional EXP-P0-2 slice export
    slice_meta = None
    if args.export_slices:
        center = tuple(int(x) for x in args.roi_center.split(",")) if args.roi_center else None
        slice_meta = export_figure_slices(
            bundle / "slices_for_figures",
            args.dataset, args.method, voxel_a, vol_mean, wbp_mean,
            roi_center=center, slab_thickness=args.slab_thickness,
        )

    full_report = {
        "row": row,
        "per_view": pv_rows,
        "d1_raw": d1_rec,
        "eval_6d": {"dim2_dim3": d23, "dim4": d4, "dim5_dim6": d56, "dim_hf": dhf, "dim_gt": dgt},
        "slices": slice_meta,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(full_report, indent=2, default=float) + "\n")
    print(json.dumps(row, indent=2))


def make_gauss_wbp(args):
    ev, px = E6.load_mrc(args.even)
    od, _ = E6.load_mrc(args.odd)
    voxel_a = float(args.voxel_a) if args.voxel_a > 0 else float(px)
    ge = gaussian_filter(ev, sigma=args.sigma, mode="mirror")
    go = gaussian_filter(od, sigma=args.sigma, mode="mirror")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_mrc_f32(str(out_dir / "gauss_even.mrc"), ge, voxel_a)
    save_mrc_f32(str(out_dir / "gauss_odd.mrc"), go, voxel_a)
    print(f"Saved Gaussian-WBP (sigma={args.sigma}) to {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Paper 1 Frozen Unified Evaluator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ev = sub.add_parser("eval")
    ev.add_argument("--run-id", required=True)
    ev.add_argument("--exp-id", required=True)
    ev.add_argument("--git-commit", required=True)
    ev.add_argument("--dataset", required=True)
    ev.add_argument("--voxel-a", type=float, required=True)
    ev.add_argument("--method", required=True)
    ev.add_argument("--seed", type=int, default=1)
    ev.add_argument("--even", required=True)
    ev.add_argument("--odd", required=True)
    ev.add_argument("--raw-even", default=None)
    ev.add_argument("--raw-odd", default=None)
    ev.add_argument("--truth", default=None)
    ev.add_argument("--max-tilt", type=float, default=60.0)
    ev.add_argument("--d1-json", default=None)
    ev.add_argument("--d1-mode-match", default=None)
    ev.add_argument("--wedge-d1-bin", default=None)
    ev.add_argument("--d1-env-json", default=None)
    ev.add_argument("--work-dir", default="/tmp/eval_unified_work")
    ev.add_argument("--bundle-dir", required=True)
    ev.add_argument("--gpu-name", default="")
    ev.add_argument("--backend", default="")
    ev.add_argument("--num-params", type=int, default=0)
    ev.add_argument("--steps", type=int, default=0)
    ev.add_argument("--cube", type=int, default=0)
    ev.add_argument("--batch", type=int, default=0)
    ev.add_argument("--wall-s", type=float, default=-1.0)
    ev.add_argument("--train-s", type=float, default=-1.0)
    ev.add_argument("--pred-s", type=float, default=-1.0)
    ev.add_argument("--peak-vram-mib", type=int, default=0)
    ev.add_argument("--peak-vram-bytes", type=int, default=0)
    ev.add_argument("--alignment-used-withheld-tilts", action="store_true")
    ev.add_argument("--export-slices", action="store_true")
    ev.add_argument("--roi-center", default=None, help="z,y,x center for ortho slices")
    ev.add_argument("--slab-thickness", type=int, default=1)
    ev.add_argument("--notes", default="")
    ev.add_argument("--out-json", default=None)

    gw = sub.add_parser("make-gauss-wbp")
    gw.add_argument("--even", required=True)
    gw.add_argument("--odd", required=True)
    gw.add_argument("--sigma", type=float, default=1.0)
    gw.add_argument("--voxel-a", type=float, default=0.0)
    gw.add_argument("--out-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "eval":
        evaluate_run(args)
    else:
        make_gauss_wbp(args)


if __name__ == "__main__":
    main()
