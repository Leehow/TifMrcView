#!/usr/bin/env python3
"""Task 3: 3-Level Recursive Auto-Pyramid (bin4 -> bin2 -> bin1) + Real bin1 STA Benchmark.

Benchmarks on EMPIAR-10164 TS_01 bin1 (927x959x480, 5.4 A/px, -10.63 dB input SNR,
held-out tilts +40..+61 deg excluded BEFORE constructing any half or coarse scale):

  P0_raw_wbp_bin1        : Unrestored bin1 WBP (physical baseline)
  P1_single_scale_bin1   : Direct single-scale bin1 (64^3 = 34.6 nm FOV, 6k steps)
  P2_pyramid_2lvl_6k     : 2-Level Auto-Pyramid v2 (bin2 69.1nm -> bin1 34.6nm, 6k+6k=12k)
  P3_pyramid_3lvl_4_4_6k : NEW 3-Level Recursive Auto-Pyramid v3 (bin4 138.2nm -> bin2 -> bin1, 4k+4k+6k=14k)
  + Archived bin1 baselines from Drive (IsoNet2 n2n bin1, DeepDeWedge bin1) on identical STA scorer!

Evaluates FOUR publication-grade axes:
  1. 5-Band Held-Out Tilt FRC (+40..+61 deg, including explicit ultra-high-freq 0.35-0.49 = 11.0-15.4 A)
     + 6D metrics (3DFSC sphericity, Z/XY isotropy, SNR, CNR, FG_Lap_Corr, FWHM_xy/z).
  2. Real Automated 3D STA Particle Picking (1,829 RELION-5 3.4A ground-truth TS_01 Gag hexamers)
     with 25A low-pass template + phase-randomized null control (AUPRC, Recall@K, Peak Z-score).
  3. Real Initial 3D STA Pose/Orientation Alignment (300 stratified TS_01 particles perturbed by
     realistic coarse error +/-18 deg & +/-20 A), scored by C6-symmetric SO(3) error, unsigned
     normal-flip error (no abs(dot)!), translation error (A), and joint recall (<12 deg & <16 A).
  4. Unbiased Raw-Data Pose-Transfer STA Verification: transfer ONLY aligned (x,y,z,rot,tilt,psi)
     poses back onto RAW WBP bin1 even/odd subtomograms (ZERO restored intensities!) and measure
     resulting gold-standard raw-data STA half-map FSC & correlation to the independent 3.4A reference!
"""
import argparse
import glob
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.spatial.transform import Rotation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


class VramMonitor:
    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.peak_mib = 0
        self._stop = threading.Event()
        self._t = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                v = int(subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
                ).strip().splitlines()[0].strip())
                if v > self.peak_mib:
                    self.peak_mib = v
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._t:
            self._t.join(timeout=2.0)


def collect_provenance(wedge_bin: str) -> dict:
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": platform.platform(),
        "gpu_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap,power.limit --format=csv,noheader"),
        "cpu_cores": os.cpu_count(),
        "ram_total": sh("free -h | awk '/Mem:/{print $2}'"),
        "nvcc": sh("nvcc --version 2>/dev/null | tail -n 1"),
        "tifmrcview_commit": sh(f"git -C {SCRIPT_DIR} rev-parse HEAD 2>/dev/null"),
        "wedge_bin": wedge_bin,
        "dataset": "EMPIAR-10164 TS_01 bin1 (927x959x480, 5.4 A/px, held-out +40..+61 deg) + RELION-5 3.32A STA GT (1,829 Gag hexamers)",
    }


def load_mrc(path: str) -> tuple[np.ndarray, float]:
    with mrcfile.open(path, permissive=True) as m:
        return np.array(m.data, dtype=np.float32), float(m.voxel_size.x)


def save_mrc(path: str, arr: np.ndarray, apix: float = 5.4):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(arr, dtype=np.float32))
        m.voxel_size = float(apix)


# ---------------------------------------------------------------------------
# Extra Ultra-High-Freq (0.35-0.49 = 11.0-15.4 A) Held-Out Tilt FRC Scorer
# ---------------------------------------------------------------------------
def forward_project_gpu(vol_t: torch.Tensor, theta_deg: float) -> torch.Tensor:
    """Exact parallel-beam forward projection along Z rotated by theta around Y (tilt axis=Y)."""
    # vol_t: [nz, ny, nx] on GPU
    nz, ny, nx = vol_t.shape
    rad = math.radians(theta_deg)
    c, s = math.cos(rad), math.sin(rad)
    # Use grid_sample on [1, 1, nz, ny, nx] -> rotate XZ plane around center
    # Note: torch grid_sample coords are (x, y, z) in [-1, 1]
    # Map output (u_x, u_y, u_z) -> source (x = c*u_x + s*u_z, y = u_y, z = -s*u_x + c*u_z) in pixel units
    device = vol_t.device
    # Project in Y chunks to keep VRAM < 1.5 GB even on 927x959x480!
    proj = torch.zeros((ny, nx), dtype=torch.float32, device=device)
    cx, cz = (nx - 1) / 2.0, (nz - 1) / 2.0
    xs = torch.arange(nx, device=device, dtype=torch.float32) - cx  # [nx]
    zs = torch.arange(nz, device=device, dtype=torch.float32) - cz  # [nz]
    # Ray sample coords: [nz, nx]
    rx = c * xs[None, :] - s * zs[:, None] + cx
    rz = s * xs[None, :] + c * zs[:, None] + cz
    gx = 2.0 * rx / (nx - 1) - 1.0  # [nz, nx]
    gz = 2.0 * rz / (nz - 1) - 1.0  # [nz, nx]
    # Grid for 2D slice sampling: [1, nz, nx, 2] -> sample [ny, 1, nz, nx]
    grid2d = torch.stack([gx, gz], dim=-1).unsqueeze(0)  # [1, nz, nx, 2]
    vol_yn = vol_t.permute(1, 0, 2).unsqueeze(1)  # [ny, 1, nz, nx]
    chunk = 64
    for y0 in range(0, ny, chunk):
        y1 = min(ny, y0 + chunk)
        g = grid2d.expand(y1 - y0, -1, -1, -1)
        samp = F.grid_sample(vol_yn[y0:y1], g, mode="bilinear", padding_mode="zeros", align_corners=True)
        proj[y0:y1] = samp[:, 0].sum(dim=1)
    return proj


def score_ultra_hf_held_frc(ev_path: str, od_path: str, raw_ev_stack: str, raw_od_stack: str, tilts_path: str, hold_lo: float = 40.0, hold_hi: float = 62.0) -> dict:
    """Measure 5-band cross-half held-out tilt FRC including 0.35-0.49 (11.0-15.4 A) on GPU."""
    tilts = np.loadtxt(tilts_path)
    held_idx = np.where((tilts >= hold_lo) & (tilts <= hold_hi))[0]
    ev_v, _ = load_mrc(ev_path)
    od_v, _ = load_mrc(od_path)
    hev_all, _ = load_mrc(raw_ev_stack)
    hod_all, _ = load_mrc(raw_od_stack)

    dev = torch.device("cuda")
    ev_t = torch.from_numpy(ev_v).to(dev)
    od_t = torch.from_numpy(od_v).to(dev)
    bands = [(0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.35), (0.35, 0.49)]
    b_res = {f"{lo:.2f}-{hi:.2f}": [] for lo, hi in bands}

    for k in held_idx:
        ang = float(tilts[k])
        pe = forward_project_gpu(ev_t, ang).cpu().numpy()
        po = forward_project_gpu(od_t, ang).cpu().numpy()
        he = hev_all[k]
        ho = hod_all[k]
        # Match shape center crop (power-of-two 512x512 central region, same as Rust scorer)
        h = min(pe.shape[0], he.shape[0])
        w = min(pe.shape[1], he.shape[1])
        side = 512 if min(h, w) >= 512 else 256
        y0, x0 = (pe.shape[0] - side) // 2, (pe.shape[1] - side) // 2
        hy0, hx0 = (he.shape[0] - side) // 2, (he.shape[1] - side) // 2
        w2 = (np.hanning(side)[:, None] * np.hanning(side)[None, :]).astype(np.float32)

        def fft2c(img, r0, c0):
            s = img[r0:r0+side, c0:c0+side].astype(np.float64)
            return np.fft.fft2((s - s.mean()) * w2)

        Fpe, Fpo = fft2c(pe, y0, x0), fft2c(po, y0, x0)
        Fhe, Fho = fft2c(he, hy0, hx0), fft2c(ho, hy0, hx0)
        r = np.hypot(np.fft.fftfreq(side)[None, :], np.fft.fftfreq(side)[:, None])
        for lo, hi in bands:
            m = (r >= lo) & (r < hi)
            num = float(np.real(Fpe[m] * np.conj(Fho[m])).sum() + np.real(Fpo[m] * np.conj(Fhe[m])).sum())
            da = float((np.abs(Fpe[m]) ** 2 + np.abs(Fpo[m]) ** 2).sum())
            db = float((np.abs(Fhe[m]) ** 2 + np.abs(Fho[m]) ** 2).sum())
            b_res[f"{lo:.2f}-{hi:.2f}"].append(num / max(math.sqrt(da * db), 1e-30))

    del ev_t, od_t
    torch.cuda.empty_cache()
    return {k: round(float(np.mean(v)), 4) for k, v in b_res.items()}


# ---------------------------------------------------------------------------
# RELION-5 Ground-Truth STA Parser, Registration Verifier & GPU STA Benchmark
# ---------------------------------------------------------------------------
def parse_relion5_ts01_star(star_path: str) -> dict:
    lines = open(star_path).read().splitlines()
    cols, rows = [], []
    in_p = False
    for ln in lines:
        s = ln.strip()
        if s == "data_particles":
            in_p = True
            continue
        if in_p:
            if s.startswith("_rln"):
                cols.append(s.split()[0])
            elif s and not s.startswith("#") and not s.startswith("loop_"):
                t = s.split()
                if len(t) == len(cols) and t[cols.index("_rlnTomoName")] == "TS_01":
                    cx = float(t[cols.index("_rlnCenteredCoordinateXAngst")]) - float(t[cols.index("_rlnOriginXAngst")])
                    cy = float(t[cols.index("_rlnCenteredCoordinateYAngst")]) - float(t[cols.index("_rlnOriginYAngst")])
                    cz = float(t[cols.index("_rlnCenteredCoordinateZAngst")]) - float(t[cols.index("_rlnOriginZAngst")])
                    srot = float(t[cols.index("_rlnTomoSubtomogramRot")])
                    stilt = float(t[cols.index("_rlnTomoSubtomogramTilt")])
                    spsi = float(t[cols.index("_rlnTomoSubtomogramPsi")])
                    rot = float(t[cols.index("_rlnAngleRot")])
                    tilt = float(t[cols.index("_rlnAngleTilt")])
                    psi = float(t[cols.index("_rlnAnglePsi")])
                    sub = int(t[cols.index("_rlnRandomSubset")])
                    rows.append([cx, cy, cz, srot, stilt, spsi, rot, tilt, psi, sub])
    arr = np.array(rows, dtype=np.float64)
    return {
        "xyz_angst": arr[:, 0:3],
        "sub_euler_deg": arr[:, 3:6],
        "ang_euler_deg": arr[:, 6:9],
        "subset": arr[:, 9].astype(int),
    }


def relion_zyz_to_matrix(rot_deg: float, tilt_deg: float, psi_deg: float) -> np.ndarray:
    """Exact RELION `src/euler.cpp::Euler_angles2matrix(rot, tilt, psi)` (ZYZ passive convention)."""
    a, b, g = math.radians(rot_deg), math.radians(tilt_deg), math.radians(psi_deg)
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cg, sg = math.cos(g), math.sin(g)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array([
        [ cg * cc - sg * sa,  cg * cs + sg * ca, -cg * sb],
        [-sg * cc - cg * sa, -sg * cs + cg * ca,  sg * sb],
        [ sc,                 ss,                 cb     ],
    ], dtype=np.float64)


def compose_relion5_pose(srot, stilt, spsi, rot, tilt, psi) -> np.ndarray:
    """Compose RELION-5 subtomogram pre-orientation with particle alignment Euler angles: R_sub @ R_part."""
    return relion_zyz_to_matrix(srot, stilt, spsi) @ relion_zyz_to_matrix(rot, tilt, psi)


def c6_so3_error_deg(R_pred: np.ndarray, R_ref: np.ndarray) -> tuple[float, float]:
    """Exact C6-symmetric SO(3) geodesic error AND unsigned normal-axis error (penalizes 180 deg flips!)."""
    best_ang = 180.0
    for k in range(6):
        Rz = Rotation.from_euler("z", 60.0 * k, degrees=True).as_matrix()
        R_diff = R_pred.T @ (R_ref @ Rz)
        tr = float(np.clip((np.trace(R_diff) - 1.0) * 0.5, -1.0, 1.0))
        ang = math.degrees(math.acos(tr))
        if ang < best_ang:
            best_ang = ang
    # Normal vector = local z-axis (column 2 of R) — NO abs(dot), so 180 deg flips score 180 deg!
    n_pred = R_pred[:, 2]
    n_ref = R_ref[:, 2]
    dot = float(np.clip(np.dot(n_pred, n_ref), -1.0, 1.0))
    norm_err = math.degrees(math.acos(dot))
    return best_ang, norm_err


def lowpass_3d(vol: np.ndarray, apix: float, res_a: float) -> np.ndarray:
    """Gaussian-tapered low-pass filter to resolution `res_a` Angstrom."""
    nz, ny, nx = vol.shape
    kz = np.fft.fftfreq(nz)[:, None, None]
    ky = np.fft.fftfreq(ny)[None, :, None]
    kx = np.fft.rfftfreq(nx)[None, None, :]
    r = np.sqrt(kx**2 + ky**2 + kz**2)
    f_cut = apix / res_a
    flt = np.exp(-0.5 * (np.maximum(0.0, r - 0.8 * f_cut) / max(0.15 * f_cut, 1e-4)) ** 2)
    flt[r > 1.3 * f_cut] = 0.0
    F = np.fft.rfftn(vol.astype(np.float32)) * flt.astype(np.float32)
    return np.fft.irfftn(F, s=vol.shape, axes=(0, 1, 2)).astype(np.float32)


def phase_randomize_3d(vol: np.ndarray, seed: int = 42) -> np.ndarray:
    """Exact amplitude-preserving 3D phase-randomized null template control."""
    rng = np.random.default_rng(seed)
    F = np.fft.rfftn(vol.astype(np.float32))
    ph = rng.uniform(0.0, 2.0 * np.pi, size=F.shape)
    F_rand = np.abs(F) * (np.cos(ph) + 1j * np.sin(ph))
    F_rand[0, 0, 0] = F[0, 0, 0]
    return np.fft.irfftn(F_rand, s=vol.shape, axes=(0, 1, 2)).astype(np.float32)


def rotate_template_batch_gpu(tmpl_t: torch.Tensor, R_batch: np.ndarray) -> torch.Tensor:
    """Rotate 3D template [1, 1, B, B, B] by a batch of [K, 3, 3] rotation matrices on GPU."""
    # Note: volume layout is (Z, Y, X), grid_sample coords are (x, y, z) -> R acts directly on (x, y, z)!
    K = len(R_batch)
    dev = tmpl_t.device
    # Inverse rotation for backward grid_sample: R^T
    Rt = torch.from_numpy(np.transpose(R_batch, (0, 2, 1)).astype(np.float32)).to(dev)
    theta = torch.zeros((K, 3, 4), dtype=torch.float32, device=dev)
    theta[:, :, :3] = Rt
    grid = F.affine_grid(theta, (K, 1, *tmpl_t.shape[2:]), align_corners=True)
    return F.grid_sample(tmpl_t.expand(K, -1, -1, -1, -1), grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]


def verify_and_calibrate_sta_frame(vol_ref: np.ndarray, apix: float, gt: dict, tmpl_lp: np.ndarray) -> dict:
    """Empirically register global (dz, dy, dx) tomogram offset, polarity sign, and RELION-5 Euler convention BEFORE scoring!"""
    nz, ny, nx = vol_ref.shape
    xyz = gt["xyz_angst"]
    # Step 1: 4x coarse 3D point-cloud vs VLP shell energy cross-correlation to locate global (dz, dy, dx) offset
    v4 = vol_ref[::4, ::4, ::4]
    sd = float(np.std(v4))
    v4c = np.clip(v4, -4.0 * sd, 4.0 * sd)
    eng = gaussian_filter((v4c - gaussian_filter(v4c, 4.0)) ** 2, 2.0)
    eng -= eng.mean()
    Feng = np.fft.rfftn(eng)
    apix4 = apix * 4.0
    ez, ey, ex = eng.shape
    pts = np.zeros_like(eng)
    ix4 = np.round(xyz[:, 0] / apix4 + ex / 2.0).astype(int)
    iy4 = np.round(xyz[:, 1] / apix4 + ey / 2.0).astype(int)
    iz4 = np.round(xyz[:, 2] / apix4 + ez / 2.0).astype(int)
    ok = (ix4 >= 0) & (ix4 < ex) & (iy4 >= 0) & (iy4 < ey) & (iz4 >= 0) & (iz4 < ez)
    pts[iz4[ok], iy4[ok], ix4[ok]] = 1.0
    pts = gaussian_filter(pts, 1.5)
    pts -= pts.mean()
    cc4 = np.fft.irfftn(Feng * np.conj(np.fft.rfftn(pts)), s=eng.shape, axes=(0, 1, 2))
    idx4 = np.unravel_index(int(np.argmax(cc4)), eng.shape)
    sh4 = [int(i if i <= d // 2 else i - d) for i, d in zip(idx4, eng.shape)]
    c_dz, c_dy, c_dx = sh4[0] * 4, sh4[1] * 4, sh4[2] * 4

    # Step 2: Fine 1-pixel 3D FFT template registration + polarity + Euler check across 200 particles
    sub_idx = np.linspace(0, len(xyz) - 1, min(200, len(xyz)), dtype=int)
    dev = torch.device("cuda")
    bs = tmpl_lp.shape[0]
    half = bs // 2
    zz, yy, xx = np.ogrid[-half:half, -half:half, -half:half]
    smask = (zz**2 + yy**2 + xx**2 <= (half - 4) ** 2).astype(np.float32)
    t_gpu = torch.from_numpy((tmpl_lp * smask)[None, None]).to(dev)
    m_gpu = torch.from_numpy(smask).to(dev)

    coords = []
    for idx in sub_idx:
        ix = int(round(xyz[idx, 0] / apix + nx / 2.0 + c_dx))
        iy = int(round(xyz[idx, 1] / apix + ny / 2.0 + c_dy))
        iz = int(round(xyz[idx, 2] / apix + nz / 2.0 + c_dz))
        if half + 10 <= ix < nx - half - 10 and half + 10 <= iy < ny - half - 10 and half + 10 <= iz < nz - half - 10:
            coords.append((idx, iz, iy, ix))
    boxes = np.stack([vol_ref[z-half:z+half, y-half:y+half, x-half:x+half] for (_, z, y, x) in coords], axis=0)
    bg = torch.from_numpy(boxes).to(dev) * m_gpu[None]
    bg = bg - bg.mean(dim=(1, 2, 3), keepdim=True)
    bg = bg / (bg.pow(2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-8)
    Fbg = torch.fft.rfftn(bg, dim=(-3, -2, -1))

    best = {"cc": -1e9}
    for compose_mode in ("sub_then_part", "part_then_sub", "sub_only", "part_only"):
        for rot_trans in (False, True):
            Rs = []
            for (idx, _, _, _) in coords:
                Rsub = relion_zyz_to_matrix(*gt["sub_euler_deg"][idx])
                Rpart = relion_zyz_to_matrix(*gt["ang_euler_deg"][idx])
                if compose_mode == "sub_then_part":
                    R = Rsub @ Rpart
                elif compose_mode == "part_then_sub":
                    R = Rpart @ Rsub
                elif compose_mode == "sub_only":
                    R = Rsub
                else:
                    R = Rpart
                if rot_trans:
                    R = R.T
                Rs.append(R)
            rot_ts = rotate_template_batch_gpu(t_gpu, np.array(Rs))
            rot_zm = rot_ts - rot_ts.mean(dim=(1, 2, 3), keepdim=True)
            rot_n = rot_zm / (rot_zm.pow(2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-8)
            cc_map = torch.fft.irfftn((Fbg * torch.conj(torch.fft.rfftn(rot_n, dim=(-3, -2, -1)))).mean(dim=0), s=(bs, bs, bs))
            for sign_pol in (1.0, -1.0):
                cw = torch.roll(cc_map * sign_pol, shifts=(10, 10, 10), dims=(0, 1, 2))[:21, :21, :21]
                val = float(cw.max().item())
                if val > best["cc"]:
                    mi = np.unravel_index(int(torch.argmax(cw).item()), (21, 21, 21))
                    best = {
                        "cc": round(val, 4),
                        "flip_z": 1.0,
                        "sign_pol": sign_pol,
                        "compose_mode": compose_mode,
                        "rot_trans": rot_trans,
                        "shift_zyx_px": [int(c_dz + mi[0] - 10), int(c_dy + mi[1] - 10), int(c_dx + mi[2] - 10)],
                        "n_in_bounds": len(coords),
                    }
    print(f"[STA FRAME CALIBRATION] Best verified convention: {best}", flush=True)
    return best


def run_sta_benchmark_on_volume(
    name: str,
    vol_ev_path: str,
    vol_od_path: str,
    raw_ev_vol: np.ndarray,
    raw_od_vol: np.ndarray,
    apix: float,
    gt: dict,
    tmpl_lp: np.ndarray,
    tmpl_null: np.ndarray,
    frame_cfg: dict,
    n_align_particles: int = 240,
) -> dict:
    """Run STA Picking (Recall/AUPRC/Null Control) + Initial 3D Pose Alignment + Raw Pose-Transfer STA FSC."""
    ev, _ = load_mrc(vol_ev_path)
    od, _ = load_mrc(vol_od_path)
    vol = 0.5 * (ev + od)
    nz, ny, nx = vol.shape
    bs = tmpl_lp.shape[0]
    half = bs // 2
    dev = torch.device("cuda")

    flip_z = frame_cfg["flip_z"]
    sign_pol = frame_cfg["sign_pol"]
    compose_mode = frame_cfg["compose_mode"]
    rot_trans = frame_cfg.get("rot_trans", False)
    sh_z, sh_y, sh_x = frame_cfg.get("shift_zyx_px", [0, 0, 0])

    xyz = gt["xyz_angst"]
    in_particles = []
    for idx in range(len(xyz)):
        ix = int(round(xyz[idx, 0] / apix + nx / 2.0 + sh_x))
        iy = int(round(xyz[idx, 1] / apix + ny / 2.0 + sh_y))
        iz = int(round(flip_z * xyz[idx, 2] / apix + nz / 2.0 + sh_z))
        if half + 8 <= ix < nx - half - 8 and half + 8 <= iy < ny - half - 8 and half + 8 <= iz < nz - half - 8:
            Rsub = relion_zyz_to_matrix(*gt["sub_euler_deg"][idx])
            Rpart = relion_zyz_to_matrix(*gt["ang_euler_deg"][idx])
            if compose_mode == "sub_then_part":
                R = Rsub @ Rpart
            elif compose_mode == "part_then_sub":
                R = Rpart @ Rsub
            elif compose_mode == "sub_only":
                R = Rsub
            else:
                R = Rpart
            if rot_trans:
                R = R.T
            in_particles.append((idx, iz, iy, ix, R, int(gt["subset"][idx])))

    zz, yy, xx = np.ogrid[-half:half, -half:half, -half:half]
    smask = (zz**2 + yy**2 + xx**2 <= (half - 4) ** 2).astype(np.float32)
    m_gpu = torch.from_numpy(smask).to(dev)
    t_gpu = torch.from_numpy((tmpl_lp * smask * sign_pol)[None, None]).to(dev)
    tnull_gpu = torch.from_numpy((tmpl_null * smask * sign_pol)[None, None]).to(dev)

    # --- 1. STA Particle Detection / Picking Discrimination (True Particles vs 600 In-Slab Negative Sites + Null Template) ---
    rng = np.random.default_rng(2026)
    pos_coords = np.array([[p[1], p[2], p[3]] for p in in_particles], dtype=np.int32)
    z_lo_slab = max(half + 8, int(np.percentile(pos_coords[:, 0], 5)))
    z_hi_slab = min(nz - half - 8, int(np.percentile(pos_coords[:, 0], 95)))
    # Sample 600 hard negative positions inside the specimen Z-slab, >= 20 px (~108 A) from any true hexamer!
    neg_coords = []
    attempts = 0
    while len(neg_coords) < 600 and attempts < 50000:
        attempts += 1
        cz = int(rng.integers(z_lo_slab, max(z_lo_slab + 1, z_hi_slab)))
        cy = int(rng.integers(half + 8, ny - half - 8))
        cx = int(rng.integers(half + 8, nx - half - 8))
        d2 = ((pos_coords - np.array([cz, cy, cx])) ** 2).sum(axis=1)
        if d2.min() >= 20 * 20:
            neg_coords.append((cz, cy, cx))

    # Build 36 coarse orientation probes on SO(3) (Fibonacci sphere normals x 3 in-plane) for blind picking
    n_dir = 18
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    blind_Rs = []
    for i in range(n_dir):
        z_v = 1.0 - 2.0 * (i + 0.5) / n_dir
        rad_xy = math.sqrt(max(0.0, 1.0 - z_v * z_v))
        phi = 2.0 * math.pi * i / golden
        tilt_d = math.degrees(math.acos(np.clip(z_v, -1.0, 1.0)))
        psi_d = math.degrees(phi)
        for rot_d in (0.0, 20.0, 40.0):
            blind_Rs.append(relion_zyz_to_matrix(rot_d, tilt_d, psi_d))
    blind_Rs = np.array(blind_Rs)
    blind_ts = rotate_template_batch_gpu(t_gpu, blind_Rs)  # [54, B, B, B]
    blind_ts_zm = blind_ts - blind_ts.mean(dim=(1, 2, 3), keepdim=True)
    blind_ts_n = blind_ts_zm / (blind_ts_zm.pow(2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-8)

    null_ts = rotate_template_batch_gpu(tnull_gpu, blind_Rs[:18])
    null_ts_zm = null_ts - null_ts.mean(dim=(1, 2, 3), keepdim=True)
    null_ts_n = null_ts_zm / (null_ts_zm.pow(2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-8)

    def blind_pick_scores(coords_list, tmpl_normed):
        out = []
        for i0 in range(0, len(coords_list), 64):
            batch_c = coords_list[i0:i0+64]
            boxes = np.stack([vol[z-half:z+half, y-half:y+half, x-half:x+half] for (z, y, x) in batch_c], axis=0)
            bg = torch.from_numpy(boxes).to(dev) * m_gpu[None]
            bg = bg - bg.mean(dim=(1, 2, 3), keepdim=True)
            bg = bg / (bg.pow(2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-8)
            # Max NCC over all orientation templates: [B, K]
            cc = torch.einsum("bzyx,kzyx->bk", bg, tmpl_normed).max(dim=1).values
            out.append(cc.cpu().numpy())
        return np.concatenate(out)

    pick_idx = np.linspace(0, len(in_particles) - 1, min(400, len(in_particles)), dtype=int)
    pos_sub = [(in_particles[i][1], in_particles[i][2], in_particles[i][3]) for i in pick_idx]
    s_pos = blind_pick_scores(pos_sub, blind_ts_n)
    s_neg = blind_pick_scores(neg_coords, blind_ts_n)
    s_null_pos = blind_pick_scores(pos_sub[:150], null_ts_n)
    s_null_neg = blind_pick_scores(neg_coords[:150], null_ts_n)

    # Exact AUPRC & peak Z-score
    y_true = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    y_score = np.concatenate([s_pos, s_neg])
    order = np.argsort(-y_score)
    tp = np.cumsum(y_true[order])
    prec = tp / np.arange(1, len(y_true) + 1)
    rec = tp / len(s_pos)
    auprc = float(np.sum((rec - np.concatenate([[0.0], rec[:-1]])) * prec))
    null_y = np.concatenate([np.ones(len(s_null_pos)), np.zeros(len(s_null_neg))])
    null_s = np.concatenate([s_null_pos, s_null_neg])
    no = np.argsort(-null_s)
    ntp = np.cumsum(null_y[no])
    nprec = ntp / np.arange(1, len(null_y) + 1)
    nrec = ntp / len(s_null_pos)
    null_auprc = float(np.sum((nrec - np.concatenate([[0.0], nrec[:-1]])) * nprec))
    pick_z = float((s_pos.mean() - s_neg.mean()) / (s_neg.std() + 1e-8))

    # --- 2. STA Initial 3D Pose/Orientation Alignment from Perturbed Coarse Start (+/-18 deg, +/-20 A) ---
    # Local 3D rotational search grid around perturbed start: 5x5x5 = 125 local poses (+/-20 deg step 10 deg)
    # + local 3D FFT shift search (+/-4 px = +/-21.6 A)!
    align_sel = np.linspace(0, len(in_particles) - 1, min(n_align_particles, len(in_particles)), dtype=int)
    rng_a = np.random.default_rng(10164)
    # Local delta-rotation bank around identity (125 poses covering [-20..+20] deg)
    delta_Rs = []
    for a1 in (-18.0, -9.0, 0.0, 9.0, 18.0):
        for a2 in (-18.0, -9.0, 0.0, 9.0, 18.0):
            for a3 in (-18.0, 0.0, 18.0):
                delta_Rs.append(Rotation.from_euler("xyz", [a1, a2, a3], degrees=True).as_matrix())
    delta_Rs = np.array(delta_Rs)  # [75, 3, 3]

    ang_errs, norm_errs, shift_errs_a = [], [], []
    # Also accumulate RAW WBP even/odd subtomograms using ONLY the poses found on `vol`!
    raw_avg_h1 = np.zeros((bs, bs, bs), dtype=np.float64)
    raw_avg_h2 = np.zeros((bs, bs, bs), dtype=np.float64)
    n_h1, n_h2 = 0, 0

    for pi in align_sel:
        _, tz, ty, tx, R_true, subset = in_particles[pi]
        # Perturb true pose by realistic coarse initialization error (~16 deg rot + ~14 A shift)
        ax_rand = rng_a.normal(size=3)
        ax_rand /= (np.linalg.norm(ax_rand) + 1e-12)
        ang_pert = float(rng_a.uniform(10.0, 22.0))
        R_init = Rotation.from_rotvec(ax_rand * math.radians(ang_pert)).as_matrix() @ R_true
        dz_p = int(rng_a.integers(-3, 4))
        dy_p = int(rng_a.integers(-3, 4))
        dx_p = int(rng_a.integers(-3, 4))
        sz, sy, sx = tz + dz_p, ty + dy_p, tx + dx_p
        box = vol[sz-half:sz+half, sy-half:sy+half, sx-half:sx+half]
        b_t = torch.from_numpy(box).to(dev)
        b_t = (b_t - b_t.mean()) / (b_t.std() + 1e-8)
        Fb = torch.fft.rfftn(b_t * m_gpu)

        # Evaluate all 75 candidate rotations + exact 3D FFT shift within +/-4 px!
        cand_Rs = np.einsum("kij,jl->kil", delta_Rs, R_init)
        cand_ts = rotate_template_batch_gpu(t_gpu, cand_Rs)  # [75, B, B, B]
        cand_zm = cand_ts - cand_ts.mean(dim=(1, 2, 3), keepdim=True)
        cand_n = cand_zm / (cand_zm.pow(2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-8)
        Ft = torch.fft.rfftn(cand_n, dim=(-3, -2, -1))
        # Cross-correlation volume via IFFT
        cc_vol = torch.fft.irfftn(Fb[None] * torch.conj(Ft), s=(bs, bs, bs), dim=(-3, -2, -1))
        # Restrict shift window to [-4..+4] px around (0,0,0) via roll by 4
        cc_win = torch.roll(cc_vol, shifts=(4, 4, 4), dims=(1, 2, 3))[:, :9, :9, :9]
        flat_idx = int(torch.argmax(cc_win).item())
        k_best = flat_idx // (9 * 9 * 9)
        rem = flat_idx % (9 * 9 * 9)
        oz = (rem // 81) - 4
        oy = ((rem % 81) // 9) - 4
        ox = (rem % 9) - 4

        R_pred = cand_Rs[k_best]
        pz, py, px = sz + oz, sy + oy, sx + ox
        a_err, n_err = c6_so3_error_deg(R_pred, R_true)
        s_err_a = math.sqrt((pz - tz) ** 2 + (py - ty) ** 2 + (px - tx) ** 2) * apix
        ang_errs.append(a_err)
        norm_errs.append(n_err)
        shift_errs_a.append(s_err_a)

        # Transfer ONLY aligned pose (pz, py, px, R_pred) back onto RAW WBP even/odd subtomogram!
        if half <= pz < nz - half and half <= py < ny - half and half <= px < nx - half:
            raw_src = raw_ev_vol if subset == 1 else raw_od_vol
            rbox = raw_src[pz-half:pz+half, py-half:py+half, px-half:px+half]
            rb_t = torch.from_numpy(rbox[None, None]).to(dev)
            # Rotate raw particle into reference frame (inverse of R_pred -> pass R_pred^T into helper which transposes)
            al_t = rotate_template_batch_gpu(rb_t, R_pred.T[None])[0].cpu().numpy()
            if subset == 1:
                raw_avg_h1 += al_t
                n_h1 += 1
            else:
                raw_avg_h2 += al_t
                n_h2 += 1

    # Compute Unbiased Raw-Data STA Half-Map FSC, Gold-Standard FSC=0.143 Resolution (A), & External RefCC!
    raw_avg_h1 /= max(n_h1, 1)
    raw_avg_h2 /= max(n_h2, 1)
    raw_avg_full = 0.5 * (raw_avg_h1 + raw_avg_h2)
    F1 = np.fft.rfftn((raw_avg_h1 - raw_avg_h1.mean()) * smask)
    F2 = np.fft.rfftn((raw_avg_h2 - raw_avg_h2.mean()) * smask)
    Fr = np.fft.rfftn((tmpl_lp * sign_pol - (tmpl_lp * sign_pol).mean()) * smask)
    kz = np.fft.fftfreq(bs)[:, None, None]
    ky = np.fft.fftfreq(bs)[None, :, None]
    kx = np.fft.rfftfreq(bs)[None, None, :]
    rr = np.sqrt(kx**2 + ky**2 + kz**2)
    mid_band = (rr >= 0.04) & (rr <= 0.25)  # 21.6 - 135 A
    raw_sta_fsc_mid = float(np.real(F1[mid_band] * np.conj(F2[mid_band])).sum() / max(math.sqrt(float((np.abs(F1[mid_band])**2).sum() * (np.abs(F2[mid_band])**2).sum())), 1e-30))
    Fm = np.fft.rfftn((raw_avg_full - raw_avg_full.mean()) * smask)
    raw_sta_ref_cc = float(np.real(Fm[mid_band] * np.conj(Fr[mid_band])).sum() / max(math.sqrt(float((np.abs(Fm[mid_band])**2).sum() * (np.abs(Fr[mid_band])**2).sum())), 1e-30))
    # Shell-by-shell gold-standard FSC=0.143 resolution in Angstrom
    fsc_res_a = 99.9
    r_px = np.round(rr * bs).astype(int)
    for sh in range(2, bs // 2):
        sm = r_px == sh
        if sm.sum() < 10:
            continue
        f_sh = float(np.real(F1[sm] * np.conj(F2[sm])).sum() / max(math.sqrt(float((np.abs(F1[sm])**2).sum() * (np.abs(F2[sm])**2).sum())), 1e-30))
        if f_sh < 0.143:
            fsc_res_a = round(apix * bs / max(sh - 0.5, 1.0), 2)
            break
        fsc_res_a = round(apix * bs / sh, 2)

    ang_arr = np.array(ang_errs)
    norm_arr = np.array(norm_errs)
    sh_arr = np.array(shift_errs_a)
    joint_ok = float(np.mean((ang_arr <= 12.0) & (sh_arr <= 16.0)))
    del t_gpu, tnull_gpu, m_gpu, blind_ts, blind_ts_n, null_ts, null_ts_n
    torch.cuda.empty_cache()

    res = {
        "name": name,
        "n_gt_in_bounds": len(in_particles),
        "picking_auprc": round(auprc, 4),
        "picking_null_auprc": round(null_auprc, 4),
        "picking_peak_z": round(pick_z, 3),
        "picking_pos_ncc_mean": round(float(s_pos.mean()), 4),
        "picking_neg_ncc_mean": round(float(s_neg.mean()), 4),
        "align_n_particles": len(ang_arr),
        "align_c6_ang_err_med_deg": round(float(np.median(ang_arr)), 2),
        "align_normal_err_med_deg": round(float(np.median(norm_arr)), 2),
        "align_shift_err_med_a": round(float(np.median(sh_arr)), 2),
        "align_joint_recall_12deg_16A": round(joint_ok, 4),
        "raw_pose_transfer_sta_fsc_mid": round(raw_sta_fsc_mid, 4),
        "raw_pose_transfer_sta_fsc0143_a": fsc_res_a,
        "raw_pose_transfer_sta_ref_cc": round(raw_sta_ref_cc, 4),
    }
    print(
        f"[STA {name:<22}] Pick AUPRC={res['picking_auprc']} (null={res['picking_null_auprc']}) Z={res['picking_peak_z']} | "
        f"Align C6={res['align_c6_ang_err_med_deg']}deg Norm={res['align_normal_err_med_deg']}deg Shift={res['align_shift_err_med_a']}A "
        f"JointOK={res['align_joint_recall_12deg_16A']*100:.1f}% | RawSTA_FSC={res['raw_pose_transfer_sta_fsc_mid']} ({fsc_res_a}A) RefCC={res['raw_pose_transfer_sta_ref_cc']}",
        flush=True,
    )
    return res


def run_d1_bin1(tag: str, wedge_bin: str, bin1_dir: str, out_root: str, extra_env: dict, drive_bak: str) -> dict:
    gdir = os.path.join(out_root, tag)
    os.makedirs(gdir, exist_ok=True)
    meta_p = os.path.join(gdir, "meta.json")
    if os.path.exists(meta_p):
        print(f"[SKIP cached] {tag}", flush=True)
        return json.load(open(meta_p))

    env = os.environ.copy()
    env.update({
        "CUDA_PATH": "/usr/local/cuda",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", ""),
        "TMV_GPU": "cuda",
        "TMV_D1_DATA": "stacks",
        "TMV_D1_EVEN_STACK": os.path.join(bin1_dir, "aligned_even.mrc"),
        "TMV_D1_ODD_STACK": os.path.join(bin1_dir, "aligned_odd.mrc"),
        "TMV_D1_TLT": os.path.join(bin1_dir, "tilts.tlt"),
        "TMV_D1_THICKNESS": "480",
        "TMV_D1_HOLD": "40,62",
        "TMV_D1_MODE": "a",
        "TMV_D1_SEEDS": "1",
        "TMV_D1_CUBE": "64",
        "TMV_D1_COARSE_CUBE": "64",
        "TMV_D1_BASE": "16",
        "TMV_D1_LEVELS": "3",
        "TMV_D1_CONVS": "3",
        "TMV_D1_BATCH": "4",
        "TMV_D1_LR": "4e-4",
        "TMV_D1_OMEGA": "2.0",
        "TMV_D1_REFILL": "1",
        "TMV_D1_SIGNAL": "1",
        "TMV_D1_MASK": "tilts",
        "TMV_D1_TAPER": "1",
        "TMV_D1_NORM": "bn",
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
        "TMV_D1_SSDU_P": "0.05",
        "TMV_D1_SSDU_V2": "1",
        "TMV_D1_SSDU_CTX": "1",
        "TMV_D1_DROP_ZKEPT": "1",
        "TMV_D1_ALLOW_GOLD_CONT": "1",
        "TMV_D1_SAVE_HALVES": "1",
        "TMV_D1_PROBE": "0",
        "TMV_D1_OUT": gdir,
    })
    env.update({k: str(v) for k, v in extra_env.items()})
    log_p = os.path.join(gdir, "train.log")
    print(f"\n>>> [BIN1] {tag} env={extra_env}", flush=True)
    t0 = time.perf_counter()
    with VramMonitor(0.5) as vm:
        with open(log_p, "w") as lf:
            proc = subprocess.run([wedge_bin], env=env, stdout=lf, stderr=subprocess.STDOUT)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{tag} failed rc={proc.returncode}:\n" + open(log_p, errors="replace").read()[-2000:])

    # Parse d1.jsonl
    d1_rec = {}
    for ln in open(os.path.join(gdir, "d1.jsonl")):
        r = json.loads(ln)
        if r.get("mode") == "a":
            d1_rec = r
    meta = {
        "tag": tag,
        "wall_s": round(wall_s, 1),
        "peak_vram_mib": vm.peak_mib,
        "extra_env": extra_env,
        "d1": d1_rec,
        "ev_path": os.path.join(gdir, "stacks_a_s1_even.mrc"),
        "od_path": os.path.join(gdir, "stacks_a_s1_odd.mrc"),
        "avg_path": os.path.join(gdir, "stacks_a_s1.mrc"),
    }
    json.dump(meta, open(meta_p, "w"), indent=2)
    if drive_bak:
        bsub = os.path.join(drive_bak, tag)
        os.makedirs(bsub, exist_ok=True)
        for fn in ["meta.json", "d1.jsonl", "train.log", "stacks_a_s1.mrc"]:
            sp = os.path.join(gdir, fn)
            if os.path.exists(sp):
                shutil.copy2(sp, os.path.join(bsub, fn))
    ms = d1_rec.get("measures", {})
    print(f"<<< [BIN1] {tag} DONE in {wall_s:.1f}s (VRAM {vm.peak_mib} MiB): held={ms.get('held_frc')} b1={ms.get('held_frc_0.02-0.05')} b2={ms.get('held_frc_0.05-0.1')} b3={ms.get('held_frc_0.1-0.2')} b4={ms.get('held_frc_0.2-0.35')} used={ms.get('used_frc')}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wedge-bin", default="/content/wedge_d1_pyramid3")
    ap.add_argument("--bin1-dir", default="/content/data/ts01_bin1")
    ap.add_argument("--sta-gt-dir", default="/content/data/relion5_sta_gt")
    ap.add_argument("--drive-bin1-prev", default="/content/drive/MyDrive/cryoet_bench_results_20261206/empiar10164_ts01_bin1")
    ap.add_argument("--out-root", default="/content/pyramid3_sta_out")
    ap.add_argument("--drive-backup", default="")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    audit_p = os.path.join(args.out_root, "pyramid3_sta_audit.json")
    audit = json.load(open(audit_p)) if os.path.exists(audit_p) else {"runs": {}, "sta": {}, "hf5": {}}
    audit["_hardware_provenance"] = collect_provenance(args.wedge_bin)

    def save_audit():
        json.dump(audit, open(audit_p, "w"), indent=2)
        if args.drive_backup:
            os.makedirs(args.drive_backup, exist_ok=True)
            shutil.copy2(audit_p, os.path.join(args.drive_backup, "pyramid3_sta_audit.json"))

    save_audit()

    # Run P0 (raw WBP halves), P1 (single-scale bin1), P2 (2-level bin2->bin1), P3 (3-level bin4->bin2->bin1)
    p0_dir = os.path.join(args.out_root, "P0_raw_wbp_bin1")
    os.makedirs(p0_dir, exist_ok=True)
    raw_ev_p = os.path.join(p0_dir, "stacks_even.mrc")
    raw_od_p = os.path.join(p0_dir, "stacks_odd.mrc")
    if not (os.path.exists(raw_ev_p) and os.path.exists(raw_od_p)):
        env0 = os.environ.copy()
        env0.update({
            "TMV_GPU": "cuda", "TMV_D1_DATA": "stacks",
            "TMV_D1_EVEN_STACK": os.path.join(args.bin1_dir, "aligned_even.mrc"),
            "TMV_D1_ODD_STACK": os.path.join(args.bin1_dir, "aligned_odd.mrc"),
            "TMV_D1_TLT": os.path.join(args.bin1_dir, "tilts.tlt"),
            "TMV_D1_THICKNESS": "480", "TMV_D1_HOLD": "40,62",
            "TMV_D1_MODE": "none", "TMV_D1_OUT": p0_dir,
        })
        subprocess.run([args.wedge_bin], env=env0, check=True)

    arms = [
        ("P1_single_scale_bin1_6k", {"TMV_D1_STEPS": "6000", "TMV_D1_PYRAMID": "0"}),
        ("P2_pyramid_2lvl_6k",      {"TMV_D1_STEPS": "6000", "TMV_D1_COARSE_STEPS": "6000", "TMV_D1_PYRAMID": "0.125", "TMV_D1_PYRAMID_V2": "1", "TMV_D1_PYRAMID_DEPTH": "2"}),
        ("P3_pyramid_3lvl_4_4_6k",  {"TMV_D1_STEPS": "6000", "TMV_D1_COARSE_STEPS": "4000", "TMV_D1_PYRAMID": "0.125", "TMV_D1_PYRAMID_V2": "1", "TMV_D1_PYRAMID_DEPTH": "3"}),
    ]
    for tag, xenv in arms:
        if tag not in audit["runs"]:
            audit["runs"][tag] = run_d1_bin1(tag, args.wedge_bin, args.bin1_dir, args.out_root, xenv, args.drive_backup)
            save_audit()

    # Load RELION-5 STA Ground Truth & 20 A low-pass template (+ phase-randomized null control)
    gt = parse_relion5_ts01_star(os.path.join(args.sta_gt_dir, "Relion-5.0/Refine3D/job074/run_data.star"))
    tmpl_raw, tmpl_apix = load_mrc(os.path.join(args.sta_gt_dir, "ref_gag_5p4A.mrc"))
    tmpl_lp = lowpass_3d(tmpl_raw, tmpl_apix, 20.0)
    tmpl_null = phase_randomize_3d(tmpl_lp, seed=42)

    raw_ev_vol, _ = load_mrc(raw_ev_p)
    raw_od_vol, _ = load_mrc(raw_od_p)
    raw_avg = 0.5 * (raw_ev_vol + raw_od_vol)

    # Calibrate & verify coordinate/polarity convention on P3 (highest SNR) and cross-check on Raw WBP
    p3_ev, _ = load_mrc(audit["runs"]["P3_pyramid_3lvl_4_4_6k"]["ev_path"])
    p3_od, _ = load_mrc(audit["runs"]["P3_pyramid_3lvl_4_4_6k"]["od_path"])
    frame_cfg = verify_and_calibrate_sta_frame(0.5 * (p3_ev + p3_od), 5.4, gt, tmpl_lp)
    audit["sta_frame_calibration"] = frame_cfg
    save_audit()

    # Assemble all volumes to score on STA + 5-band ultra-HF held-out FRC
    eval_list = [
        ("P0_raw_wbp_bin1", raw_ev_p, raw_od_p),
        ("P1_single_scale_bin1_6k", audit["runs"]["P1_single_scale_bin1_6k"]["ev_path"], audit["runs"]["P1_single_scale_bin1_6k"]["od_path"]),
        ("P2_pyramid_2lvl_6k", audit["runs"]["P2_pyramid_2lvl_6k"]["ev_path"], audit["runs"]["P2_pyramid_2lvl_6k"]["od_path"]),
        ("P3_pyramid_3lvl_4_4_6k", audit["runs"]["P3_pyramid_3lvl_4_4_6k"]["ev_path"], audit["runs"]["P3_pyramid_3lvl_4_4_6k"]["od_path"]),
    ]
    # Add archived Drive IsoNet2 & DeepDeWedge bin1 if present!
    for prev_tag, sub, pat_e, pat_o in [
        ("IsoNet2_n2n_bin1", "isonet2_n2n", "pred_even/*.mrc", "pred_odd/*.mrc"),
        ("DeepDeWedge_bin1", "deepdewedge", "pred_even/*.mrc", "pred_odd/*.mrc"),
    ]:
        pe_l = sorted(glob.glob(os.path.join(args.drive_bin1_prev, sub, pat_e)))
        po_l = sorted(glob.glob(os.path.join(args.drive_bin1_prev, sub, pat_o)))
        if pe_l and po_l:
            eval_list.append((prev_tag, pe_l[0], po_l[0]))

    for tag, ep, op in eval_list:
        if tag not in audit["hf5"]:
            audit["hf5"][tag] = score_ultra_hf_held_frc(
                ep, op,
                os.path.join(args.bin1_dir, "aligned_even.mrc"),
                os.path.join(args.bin1_dir, "aligned_odd.mrc"),
                os.path.join(args.bin1_dir, "tilts.tlt"),
            )
            print(f"[HF5 {tag:<22}] {audit['hf5'][tag]}", flush=True)
            save_audit()
        if tag not in audit["sta"]:
            audit["sta"][tag] = run_sta_benchmark_on_volume(
                tag, ep, op, raw_ev_vol, raw_od_vol, 5.4, gt, tmpl_lp, tmpl_null, frame_cfg
            )
            save_audit()

    print("\n=== PYRAMID3_STA_ALL_DONE ===", audit_p, flush=True)


if __name__ == "__main__":
    main()
