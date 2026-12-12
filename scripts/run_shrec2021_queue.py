#!/usr/bin/env python3
"""Chained SHREC 2021 Multi-SNR Authoritative Benchmark Runner.

Waits for any active `paper_bench_runner.py` PID to finish (zero GPU conflict, zero idle gap),
then executes SHREC 2021 SNR=1/2 (`shrec2021_snr50`) and SNR=1/6 (`shrec2021_snr17`) across
all 6 methods (Raw WBP, TifMrcView Pro v2 L3/L2, IsoNet2 n2n, IsoNet2 Denoise, DeepDeWedge)
and evaluates every method with:
  1. DeepDeWedge (Nat Commun 2024) + CryoGEN (ICLR 2025) ground-truth suite (CC overall/miss/known,
     per-class protein/membrane CC, GT-FSC, PSNR, SSIM) + Dim 7 Biological HF audit.
  2. Downstream blind 3D particle localization (AUPRC, Best-F1, Top-K Recall, GT Center Z-score)
     on 1,382 ground-truth PDB protein locations (`particle_locations_slab.txt`).
  3. Publication-grade Orthogonal XY/XZ + Central XZ log-FFT + 3DFSC curve figures.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/content")
import paper_bench_runner as pbr


SHREC_CONFIGS = {
    "ts01_bin1": {
        "name": "empiar10164_ts01_bin1",
        "d1_prefix": "stacks",
        "d1_env": {
            "TMV_D1_DATA": "stacks",
            "TMV_D1_EVEN_STACK": "/content/data/ts01-bin1/aligned_even.mrc",
            "TMV_D1_ODD_STACK": "/content/data/ts01-bin1/aligned_odd.mrc",
            "TMV_D1_TLT": "/content/data/ts01-bin1/tilts.tlt",
            "TMV_D1_THICKNESS": "480",
            "TMV_D1_HOLD": "40,90",
            "TMV_D1_PYRAMID": "0.18",
            "TMV_D1_PYRAMID_V2": "1",
            "TMV_D1_COARSE_CUBE": "64",
        },
        "apix": 5.4,
        "tilt_min": -57.6,
        "tilt_max": 39.7,
        "max_kept_tilt": 40.0,
        "use_cont": True,
        "tmv_steps": 6000,
        "tmv_mask": "tilts",
        "iso_cube": 96,
        "iso_batch": 8,
        "iso_subtomos": 1200,
        "iso_epochs": 30,
        "denoise_subtomos": 800,
        "denoise_epochs": 25,
        "ddw_subtomo": 96,
        "ddw_strides": [128, 192, 192],
        "ddw_mw_angle": 100.0,
        "ddw_target_steps": 3600,
        "run_6d": True,
        "is_capsid": True,
        "run_denoise": False,
        "run_l2": False,
    },
    "shrec2021_snr50": {
        "name": "shrec2021_snr50",
        "d1_prefix": "tomograms",
        "d1_env": {
            "TMV_D1_DATA": "tomograms",
            "TMV_D1_EVEN": "/content/data/shrec2021_snr50/tomo_even.mrc",
            "TMV_D1_ODD": "/content/data/shrec2021_snr50/tomo_odd.mrc",
            "TMV_D1_TLT": "/content/data/shrec2021_snr50/tilts.tlt",
            "TMV_D1_HOLD": "none",
        },
        "data_dir": "/content/data/shrec2021_snr50",
        "apix": 10.0,
        "tilt_min": -60.0,
        "tilt_max": 60.0,
        "max_kept_tilt": 60.0,
        "use_cont": True,
        "tmv_steps": 6000,
        "tmv_mask": "tilts",
        "iso_cube": 96,
        "iso_batch": 8,
        "iso_subtomos": 1200,
        "iso_epochs": 30,
        "denoise_subtomos": 800,
        "denoise_epochs": 25,
        "ddw_subtomo": 96,
        "ddw_strides": [48, 80, 80],
        "ddw_mw_angle": 60.0,
        "ddw_target_steps": 3600,
        "run_6d": True,
        "is_capsid": False,
        "run_denoise": True,
        "run_l2": True,
    },
    "shrec2021_snr17": {
        "name": "shrec2021_snr17",
        "d1_prefix": "tomograms",
        "d1_env": {
            "TMV_D1_DATA": "tomograms",
            "TMV_D1_EVEN": "/content/data/shrec2021_snr17/tomo_even.mrc",
            "TMV_D1_ODD": "/content/data/shrec2021_snr17/tomo_odd.mrc",
            "TMV_D1_TLT": "/content/data/shrec2021_snr17/tilts.tlt",
            "TMV_D1_HOLD": "none",
        },
        "data_dir": "/content/data/shrec2021_snr17",
        "apix": 10.0,
        "tilt_min": -60.0,
        "tilt_max": 60.0,
        "max_kept_tilt": 60.0,
        "use_cont": True,
        "tmv_steps": 6000,
        "tmv_mask": "tilts",
        "iso_cube": 96,
        "iso_batch": 8,
        "iso_subtomos": 1200,
        "iso_epochs": 30,
        "denoise_subtomos": 800,
        "denoise_epochs": 25,
        "ddw_subtomo": 96,
        "ddw_strides": [48, 80, 80],
        "ddw_mw_angle": 60.0,
        "ddw_target_steps": 3600,
        "run_6d": True,
        "is_capsid": False,
        "run_denoise": True,
        "run_l2": True,
    },
}


def wait_for_pid(pid: int):
    if pid <= 0:
        return
    print(f"Waiting for active benchmark PID {pid} to finish ...", flush=True)
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"PID {pid} exited; starting SHREC 2021 authoritative queue immediately!", flush=True)
            return
        except PermissionError:
            pass
        time.sleep(20)


def post_evaluate_shrec(key: str):
    cfg = SHREC_CONFIGS[key]
    ddir = cfg["data_dir"]
    wdir = pbr.OUT_ROOT / cfg["name"]
    truth_p = f"{ddir}/truth.mrc"
    cm_p = f"{ddir}/class_mask.mrc"
    loc_p = f"{ddir}/particle_locations_slab.txt"
    wbp_p = f"{ddir}/wbp_avg.mrc"
    re_p = f"{ddir}/tomo_even.mrc"
    ro_p = f"{ddir}/tomo_odd.mrc"

    fig_methods = []
    label_map = {
        "raw_wbp": "Raw WBP",
        "tifmrcview_v2": "TifMrcView Pro v2 (2.4M)",
        "tifmrcview_v2_L2": "TifMrcView Pro v2 L2 (0.6M)",
        "isonet2_n2n": "IsoNet2 n2n (24M)",
        "isonet2_denoise": "IsoNet2 Denoise",
        "deepdewedge": "DeepDeWedge",
    }
    print(f"\n=== [{key}] Ground-Truth + Biological HF + Downstream 3D Picking Audit ===", flush=True)
    for m in ["raw_wbp", "tifmrcview_v2", "tifmrcview_v2_L2", "isonet2_n2n", "isonet2_denoise", "deepdewedge"]:
        rj = wdir / m / "result.json"
        if not rj.exists():
            continue
        rec = json.loads(rj.read_text())
        pe, po = rec.get("pred_even"), rec.get("pred_odd")
        avg_p = str(wdir / m / "eval_6d.avg.mrc")
        if not os.path.exists(avg_p):
            avg_p = wbp_p if m == "raw_wbp" else str(wdir / m / "tomograms_a_s1.mrc")
        if not (pe and po and os.path.exists(pe) and os.path.exists(po) and os.path.exists(avg_p)):
            continue
        gt_json = str(wdir / m / "eval_gt_full.json")
        subprocess.run([
            sys.executable, "/content/eval_6d.py",
            "--vol", avg_p, "--wbp", wbp_p, "--even", pe, "--odd", po,
            "--raw-even", re_p, "--raw-odd", ro_p,
            "--truth", truth_p, "--class-mask", cm_p,
            "--max-tilt", "60.0", "--pixel-a", "10.0", "--name", m, "--out-json", gt_json,
        ], check=True, stdout=subprocess.DEVNULL)

        pick_json = str(wdir / m / "eval_picking.json")
        subprocess.run([
            sys.executable, "/content/eval_downstream_picking.py",
            "--vol", avg_p, "--locations", loc_p, "--class-mask", cm_p,
            "--name", m, "--out-json", pick_json,
        ], check=True, stdout=subprocess.DEVNULL)

        g = json.loads(Path(gt_json).read_text())
        pk = json.loads(Path(pick_json).read_text())["picking"]
        gt = g["dim_ground_truth"]
        hf = g["dim_hf_preservation"]
        reg = gt.get("gt_region_cc", {})
        lg = pk["large_complexes_5cls"]
        ap_ = pk["all_13_pdb_proteins"]
        print(
            f"  {m:16s} | CC={gt['gt_cc_overall']:.4f} miss={gt['gt_cc_missing_wedge']:.4f} known={gt['gt_cc_known_wedge']:.4f} "
            f"prot={reg.get('proteins_only',0):.4f} mem={reg.get('membranes_vesicles',0):.4f} | "
            f"PSNR={gt['gt_psnr_db']:5.2f} SSIM={gt['gt_ssim']:.4f} | "
            f"Pick5_F1={lg['best_f1']:.3f} AUPRC={lg['auprc']:.3f} Z={lg['gt_center_mean_zscore']:.2f} | "
            f"Pick13_F1={ap_['best_f1']:.3f} | FWHM_xy={hf['autocorr_fwhm_xy_px']:.2f}",
            flush=True,
        )
        fig_methods.append({"label": label_map.get(m, m), "avg": avg_p, "even": pe, "odd": po})

    if fig_methods:
        spec_p = str(wdir / "fig_spec.json")
        Path(spec_p).write_text(json.dumps({
            "title": f"SHREC 2021 ({key}) — Authoritative Multi-Algorithm Comparison",
            "apix": 10.0,
            "max_tilt_deg": 60.0,
            "out_dir": str(wdir / "paper_figs"),
            "methods": fig_methods,
        }, indent=2))
        subprocess.run([sys.executable, "/content/make_authoritative_figs.py", "--spec-json", spec_p], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int, default=0)
    ap.add_argument("--keys", nargs="+", default=["ts01_bin1", "shrec2021_snr50", "shrec2021_snr17"])
    args = ap.parse_args()

    wait_for_pid(args.wait_pid)
    for k, v in SHREC_CONFIGS.items():
        pbr.DATASETS[k] = v
    for k in args.keys:
        pbr.run_dataset(k)
        if k.startswith("shrec2021"):
            post_evaluate_shrec(k)
    print("\n=== SHREC2021_AND_BIN1_BENCH_ALL_DONE ===", flush=True)


if __name__ == "__main__":
    main()
