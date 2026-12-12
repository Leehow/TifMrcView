#!/usr/bin/env python3
"""Reproducible SHREC 2021 Multi-SNR Cryo-ET Benchmark Generator.

Follows the exact DeepDeWedge (Wiedemann & Heckel, Nature Communications 2024, p. 7)
synthetic cryo-ET benchmark protocol on SHREC 2021 (Gubins et al., doi:10.34894/XRTJMA):
  1. Load noiseless `model_0/grandmodel.mrc` and crop the specimen slab Z=[166..346] (180x512x512, 10 A/px).
  2. Invert density polarity (`truth = -grandmodel`) to match standard cryo-ET dark-protein convention
     (proteins negative, solvent ~0, gold fiducials strongly negative), consistent across all methods.
  3. Forward-project clean tilt series across [-60, +60] deg with 2 deg increment (61 tilts).
  4. Generate independent even/odd noisy tilt-series realizations at specified full-series SNR
     (SNR = Var(clean_proj) / Var(noise_full); each half has sigma_half = sqrt(2) * sigma_full,
     so average 0.5*(even+odd) matches exact target SNR = 1/2, 1/4, or 1/6).
  5. Reconstruct independent even.mrc and odd.mrc half-tomograms via standard ramp-filtered WBP,
     plus wbp_avg.mrc, truth.mrc, class_mask.mrc, and tilts.tlt.
"""
import argparse
import os
import mrcfile
import numpy as np


def save_mrc(path: str, arr: np.ndarray, apix: float = 10.0):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(arr, dtype=np.float32))
        m.voxel_size = float(apix)


def forward_project_xz(vol: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    """Exact linear-interpolation parallel-beam forward projector around Y tilt axis.
    vol: (Z, Y, X) float32 -> returns (N_tilts, Y, X) float32.
    """
    nz, ny, nx = vol.shape
    cx, cz = (nx - 1) / 2.0, (nz - 1) / 2.0
    # Ray samples cover full diagonal of (nz, nx) centered at (cz, cx)
    s = np.arange(nz, dtype=np.float32) - cz
    xd = np.arange(nx, dtype=np.float32) - cx
    ss, xx = np.meshgrid(s, xd, indexing="ij")  # (nz, nx)
    projs = np.zeros((len(angles_deg), ny, nx), dtype=np.float32)

    for ti, ang in enumerate(angles_deg):
        th = np.radians(float(ang))
        c, si = np.cos(th), np.sin(th)
        vx = xx * c - ss * si + cx
        vz = xx * si + ss * c + cz
        ix = np.floor(vx).astype(np.int32)
        iz = np.floor(vz).astype(np.int32)
        dx = vx - ix
        dz = vz - iz
        valid = (ix >= 0) & (ix < nx - 1) & (iz >= 0) & (iz < nz - 1)
        ixc = np.clip(ix, 0, nx - 2)
        izc = np.clip(iz, 0, nz - 2)
        w00 = ((1.0 - dz) * (1.0 - dx) * valid).astype(np.float32)
        w01 = ((1.0 - dz) * dx * valid).astype(np.float32)
        w10 = (dz * (1.0 - dx) * valid).astype(np.float32)
        w11 = (dz * dx * valid).astype(np.float32)
        acc = np.zeros((ny, nx), dtype=np.float32)
        for k in range(nz):
            z0 = izc[k]
            x0 = ixc[k]
            # vol[z, :, x] -> shape (nx, ny) -> transpose to (ny, nx)
            p = (
                vol[z0, :, x0].T * w00[k][None, :]
                + vol[z0, :, x0 + 1].T * w01[k][None, :]
                + vol[z0 + 1, :, x0].T * w10[k][None, :]
                + vol[z0 + 1, :, x0 + 1].T * w11[k][None, :]
            )
            acc += p
        projs[ti] = acc
    return projs


def wbp_reconstruct(projs: np.ndarray, angles_deg: np.ndarray, nz: int) -> np.ndarray:
    """Standard ramp-filtered weighted backprojection around Y tilt axis.
    projs: (N_tilts, Y, X) -> returns (nz, Y, X) float32.
    """
    nt, ny, nx = projs.shape
    # Ramp filter along X with mild Nyquist cosine rolloff
    freqs = np.abs(np.fft.rfftfreq(nx)).astype(np.float32)
    filt = freqs.copy()
    projs_f = np.fft.irfft(np.fft.rfft(projs, axis=2) * filt[None, None, :], n=nx, axis=2).astype(np.float32)

    cx, cz = (nx - 1) / 2.0, (nz - 1) / 2.0
    z = np.arange(nz, dtype=np.float32) - cz
    x = np.arange(nx, dtype=np.float32) - cx
    zz, xx = np.meshgrid(z, x, indexing="ij")  # (nz, nx)
    vol = np.zeros((nz, ny, nx), dtype=np.float32)

    for ti, ang in enumerate(angles_deg):
        th = np.radians(float(ang))
        u = xx * np.cos(th) + zz * np.sin(th) + cx
        u0 = np.floor(u).astype(np.int32)
        du = (u - u0).astype(np.float32)
        valid = (u0 >= 0) & (u0 < nx - 1)
        u0c = np.clip(u0, 0, nx - 2)
        w0 = ((1.0 - du) * valid).astype(np.float32)
        w1 = (du * valid).astype(np.float32)
        pr = projs_f[ti]  # (ny, nx)
        for zi in range(nz):
            idx0 = u0c[zi]
            vol[zi] += pr[:, idx0] * w0[zi][None, :] + pr[:, idx0 + 1] * w1[zi][None, :]
    vol /= float(nt)
    return vol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shrec-dir", default="/content/data/shrec2021/model_0")
    ap.add_argument("--out-root", default="/content/data")
    ap.add_argument("--snrs", default="0.5,0.1667", help="Comma-separated full-tilt-series SNRs (DeepDeWedge: 1/2, 1/4, 1/6)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    gm_full = mrcfile.open(os.path.join(args.shrec_dir, "grandmodel.mrc"), permissive=True).data
    cm_full = mrcfile.open(os.path.join(args.shrec_dir, "class_mask.mrc"), permissive=True).data
    # Exact specimen slab Z=[166..346] (180x512x512, 10 A/px); invert polarity so proteins are dark
    z0, z1 = 166, 346
    truth = (-np.array(gm_full[z0:z1], dtype=np.float32))
    cm = np.array(cm_full[z0:z1], dtype=np.float32)
    nz, ny, nx = truth.shape
    print(f"Loaded SHREC 2021 slab {truth.shape} (inverted dark-protein cryo-ET polarity), std={truth.std():.4f}", flush=True)

    angles = np.arange(-60.0, 60.1, 2.0, dtype=np.float64)
    print(f"Forward-projecting {len(angles)} clean tilts [-60..+60 deg, step 2 deg] ...", flush=True)
    clean_projs = forward_project_xz(truth, angles)
    sig_var = float(np.var(clean_projs))
    print(f"Clean projections shape={clean_projs.shape}, std={np.sqrt(sig_var):.4f}", flush=True)

    # Sanity-check clean WBP correlation with truth
    clean_wbp = wbp_reconstruct(clean_projs, angles, nz)
    cc_clean = float(np.corrcoef(clean_wbp.ravel(), truth.ravel())[0, 1])
    print(f"Sanity check: noiseless +-60 deg WBP vs truth CC = {cc_clean:.4f}", flush=True)

    # Translate particle_locations.txt Z coordinates by -z0
    loc_lines = []
    loc_in = os.path.join(args.shrec_dir, "particle_locations.txt")
    if os.path.exists(loc_in):
        for ln in open(loc_in):
            ps = ln.split()
            if len(ps) >= 4:
                ps[3] = f"{float(ps[3]) - z0:.2f}"
                loc_lines.append(" ".join(ps) + "\n")

    rng = np.random.default_rng(args.seed)
    for snr_s in args.snrs.split(","):
        snr = float(snr_s)
        tag = f"shrec2021_snr{int(round(snr * 100)):02d}"
        out_dir = os.path.join(args.out_root, tag)
        os.makedirs(out_dir, exist_ok=True)
        # Target full-series SNR = sig_var / noise_var_full -> each half has 2x noise variance
        sigma_full = np.sqrt(sig_var / snr)
        sigma_half = sigma_full * np.sqrt(2.0)
        pe = clean_projs + rng.normal(0.0, sigma_half, size=clean_projs.shape).astype(np.float32)
        po = clean_projs + rng.normal(0.0, sigma_half, size=clean_projs.shape).astype(np.float32)
        print(f"[{tag}] SNR={snr:.4f} (sigma_half={sigma_half:.3f}) -> reconstructing even/odd WBP ...", flush=True)
        we = wbp_reconstruct(pe, angles, nz)
        wo = wbp_reconstruct(po, angles, nz)
        wa = 0.5 * (we + wo)
        cc_noisy = float(np.corrcoef(wa.ravel(), truth.ravel())[0, 1])
        print(f"[{tag}] Noisy WBP avg vs truth CC = {cc_noisy:.4f}", flush=True)

        save_mrc(os.path.join(out_dir, "tomo_even.mrc"), we, apix=10.0)
        save_mrc(os.path.join(out_dir, "tomo_odd.mrc"), wo, apix=10.0)
        save_mrc(os.path.join(out_dir, "wbp_avg.mrc"), wa, apix=10.0)
        save_mrc(os.path.join(out_dir, "truth.mrc"), truth, apix=10.0)
        save_mrc(os.path.join(out_dir, "class_mask.mrc"), cm, apix=10.0)
        np.savetxt(os.path.join(out_dir, "tilts.tlt"), angles, fmt="%.2f")
        if loc_lines:
            open(os.path.join(out_dir, "particle_locations_slab.txt"), "w").writelines(loc_lines)
        print(f"[{tag}] Saved all files to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
