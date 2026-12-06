#!/usr/bin/env python3
"""Downstream 3D Particle Localization / Template-Matching Benchmark on SHREC 2021.

Evaluates whether a restored cryo-ET tomogram improves blind downstream 3D particle
detection against the exact ground-truth coordinates of SHREC 2021 (`particle_locations_slab.txt`):
  1. Multi-scale 3D Gaussian-matched-filter (zero prior knowledge of exact rotations) +
     non-maximum suppression (NMS) to produce ranked 3D candidate peaks.
  2. Exact 1-to-1 Hungarian/greedy matching (tolerance radius = 10 voxels = 100 A) against:
       - Large macromolecules (ribosomes 4V94, 5MRC; 26S proteasome 4CR2; GroEL/VCP 3CF3, 1QVR)
       - All 13 PDB protein classes combined (~1,382 particles, excluding vesicles & gold fiducials)
  3. Reports blind AUPRC, Best-F1 (with Precision & Recall), Top-K Recall (K = N_true),
     and mean ground-truth center detectability Z-score (strictly excluding gold beads).
"""
import argparse
import json
import os
import mrcfile
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter


LARGE_CLASSES = {"4V94", "5MRC", "4CR2", "3CF3", "1QVR"}
NON_PROTEIN = {"vesicle", "fiducial"}


def load_particles(path: str, nz: int, ny: int, nx: int):
    all_prot, large_prot, gold_pts = [], [], []
    for ln in open(path):
        ps = ln.split()
        if len(ps) < 4:
            continue
        cls = ps[0]
        x, y, z = float(ps[1]), float(ps[2]), float(ps[3])
        if not (0 <= z < nz and 0 <= y < ny and 0 <= x < nx):
            continue
        if cls == "fiducial":
            gold_pts.append((z, y, x))
        elif cls not in NON_PROTEIN:
            all_prot.append((z, y, x, cls))
            if cls in LARGE_CLASSES:
                large_prot.append((z, y, x, cls))
    return all_prot, large_prot, gold_pts


def match_peaks_pr(peaks_zyx: np.ndarray, scores: np.ndarray, gt_zyx: np.ndarray, tol_px: float = 10.0):
    """Rank-ordered 1-to-1 greedy matching -> AUPRC, Best-F1, Top-K Recall."""
    n_gt = len(gt_zyx)
    if n_gt == 0 or len(peaks_zyx) == 0:
        return {"n_gt": n_gt, "auprc": 0.0, "best_f1": 0.0, "precision": 0.0, "recall": 0.0, "topk_recall": 0.0}
    order = np.argsort(-scores)
    peaks = peaks_zyx[order]
    matched_gt = np.zeros(n_gt, dtype=bool)
    tp = np.zeros(len(peaks), dtype=np.float64)
    tol2 = tol_px * tol_px
    for i, pt in enumerate(peaks):
        d2 = np.sum((gt_zyx - pt) ** 2, axis=1)
        d2[matched_gt] = 1e18
        j = int(np.argmin(d2))
        if d2[j] <= tol2:
            matched_gt[j] = True
            tp[i] = 1.0
    cum_tp = np.cumsum(tp)
    idx = np.arange(1, len(peaks) + 1, dtype=np.float64)
    prec = cum_tp / idx
    rec = cum_tp / float(n_gt)
    # Exact monotonic precision envelope for AUPRC
    mrec = np.concatenate(([0.0], rec, [rec[-1]]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    chg = np.where(mrec[1:] != mrec[:-1])[0]
    auprc = float(np.sum((mrec[chg + 1] - mrec[chg]) * mpre[chg + 1]))
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-12)
    bi = int(np.argmax(f1))
    topk = float(cum_tp[min(n_gt, len(peaks)) - 1] / float(n_gt))
    return {
        "n_gt": n_gt,
        "auprc": round(auprc, 4),
        "best_f1": round(float(f1[bi]), 4),
        "precision": round(float(prec[bi]), 4),
        "recall": round(float(rec[bi]), 4),
        "topk_recall": round(topk, 4),
    }


def evaluate_picking(vol: np.ndarray, loc_path: str, class_mask: np.ndarray | None = None,
                     sigma_small: float = 3.5, sigma_large: float = 6.5,
                     nms_radius: int = 7, tol_px: float = 10.0) -> dict:
    nz, ny, nx = vol.shape
    all_prot, large_prot, gold_pts = load_particles(loc_path, nz, ny, nx)

    # Mask out gold fiducial zones (radius 10 px) & membrane/vesicle zones (optional? no, keep membranes in volume as realistic distractors, mask ONLY gold beads!)
    v = vol.astype(np.float32).copy()
    gold_mask = np.zeros_like(v, dtype=bool)
    for gz, gy, gx in gold_pts:
        z0, z1 = max(0, int(gz) - 10), min(nz, int(gz) + 11)
        y0, y1 = max(0, int(gy) - 10), min(ny, int(gy) + 11)
        x0, x1 = max(0, int(gx) - 10), min(nx, int(gx) + 11)
        gold_mask[z0:z1, y0:y1, x0:x1] = True
    if class_mask is not None and class_mask.shape == v.shape:
        gold_mask |= binary_dilation(class_mask == 15, iterations=6)

    valid = ~gold_mask
    mu = float(v[valid].mean())
    sd = float(v[valid].std()) + 1e-8
    v[gold_mask] = mu
    # Cryo-ET dark-protein polarity: invert so proteins are positive peaks
    vn = -(v - mu) / sd

    def detect_with_sigma(sig: float, gt_list, max_peaks: int):
        # Difference-of-Gaussians (band-pass isotropic 3D matched filter: particle scale sig vs local bg 2.2*sig)
        resp = gaussian_filter(vn, sigma=sig) - gaussian_filter(vn, sigma=sig * 2.2)
        resp[gold_mask] = -1e9
        rmu, rsd = float(resp[valid].mean()), float(resp[valid].std()) + 1e-8
        zmap = (resp - rmu) / rsd
        # Border guard (exclude 8 px edge where WBP boundary lives)
        zmap[:6, :, :] = -1e9; zmap[-6:, :, :] = -1e9
        zmap[:, :6, :] = -1e9; zmap[:, -6:, :] = -1e9
        zmap[:, :, :6] = -1e9; zmap[:, :, -6:] = -1e9
        # 3D Non-Maximum Suppression
        loc_max = maximum_filter(zmap, size=2 * nms_radius + 1)
        is_peak = (zmap == loc_max) & (zmap > 1.0)
        coords = np.argwhere(is_peak)
        scores = zmap[is_peak]
        if len(scores) > max_peaks:
            top = np.argpartition(-scores, max_peaks)[:max_peaks]
            coords, scores = coords[top], scores[top]
        gt_zyx = np.array([(z, y, x) for z, y, x, _ in gt_list], dtype=np.float64)
        res = match_peaks_pr(coords.astype(np.float64), scores, gt_zyx, tol_px=tol_px)
        # Also measure exact mean Z-score right at the ground-truth particle centers!
        gt_zscores = [float(zmap[int(round(z)), int(round(y)), int(round(x))]) for z, y, x, _ in gt_list]
        res["gt_center_mean_zscore"] = round(float(np.mean(gt_zscores)), 3) if gt_zscores else 0.0
        res["gt_center_median_zscore"] = round(float(np.median(gt_zscores)), 3) if gt_zscores else 0.0
        return res

    return {
        "large_complexes_5cls": detect_with_sigma(sigma_large, large_prot, max_peaks=2000),
        "all_13_pdb_proteins": detect_with_sigma(sigma_small, all_prot, max_peaks=4000),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", required=True)
    ap.add_argument("--locations", required=True)
    ap.add_argument("--class-mask", default=None)
    ap.add_argument("--name", default="model")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    vol = mrcfile.open(args.vol, permissive=True).data.astype(np.float32)
    cm = mrcfile.open(args.class_mask, permissive=True).data if args.class_mask else None
    report = {"name": args.name, "picking": evaluate_picking(vol, args.locations, cm)}
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        open(args.out_json, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
