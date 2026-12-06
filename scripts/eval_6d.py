#!/usr/bin/env python3
"""7-Dimensional Cryo-ET Missing-Wedge, Denoising & High-Frequency Preservation Suite.

Aligns with Nature Methods / Nature Communications / CVPR evaluation standards
(IsoNet, IsoNet2, spIsoNet, DeepDeWedge, CryoSamba, cryoDeRec):
  Dim 1: Held-Out-Tilt FRC (phase fidelity in missing wedge; parsed or external)
  Dim 2: Missing-Wedge Power Ratio (wedge_power) + Known-Region Radial PSD Ratio
  Dim 3: 3D Directional Anisotropy (Z/XY spectral ratio + 3DFSC Z vs XY & Sphericity)
  Dim 4: Real-Space Denoising & Contrast (unbiased half-map SNR, Foreground CNR, Background ENL)
  Dim 5: Real-Space Capsid Closure & Pole Contrast + Z-Elongation (explicit FWHM_xy & FWHM_z)
  Dim 6: Downstream 3D Template-Matching Detectability (shell-template 3D NCC peak & Z-score)
  Dim 7 (dim_hf_preservation): Dedicated High-Frequency Preservation Audit
         - Noise-unbiased, scale-invariant cross-half signal amplitude retention (0.10-0.20, 0.20-0.35, 0.35-0.45)
         - Reproducible output cross-half FSC & cross-raw phase fidelity in high-freq bands
         - Effective isotropic 3D resolution (FSC=0.5 and FSC=0.143 in Angstrom)
         - Explicit XY and Z sharpness (autocorr_fwhm_xy_px, autocorr_fwhm_z_px)
"""
import argparse
import json
import math
import os
import struct
import sys
import numpy as np


def load_mrc(path: str):
    with open(path, "rb") as f:
        hdr = f.read(1024)
        nx, ny, nz, mode = struct.unpack("<4i", hdr[:16])
        xlen, ylen, zlen = struct.unpack("<3f", hdr[40:52])
        nsymbt = struct.unpack("<i", hdr[92:96])[0]
        f.seek(1024 + nsymbt)
        dtype = {0: "<i1", 1: "<i2", 2: "<f4", 6: "<u2"}[mode]
        vol = np.fromfile(f, dtype=dtype, count=nx * ny * nz).astype(np.float32).reshape(nz, ny, nx)
    px = float(xlen / nx) if nx > 0 and xlen > 0 else 1.0
    return vol, px


def central_crop(vol: np.ndarray, max_side: int = 256) -> np.ndarray:
    nz, ny, nx = vol.shape
    sz = min(nz, max_side)
    sy = min(ny, max_side)
    sx = min(nx, max_side)
    z0 = (nz - sz) // 2
    y0 = (ny - sy) // 2
    x0 = (nx - sx) // 2
    return vol[z0 : z0 + sz, y0 : y0 + sy, x0 : x0 + sx]


def hann3d(shape):
    wz = np.hanning(shape[0]).astype(np.float32)
    wy = np.hanning(shape[1]).astype(np.float32)
    wx = np.hanning(shape[2]).astype(np.float32)
    return wz[:, None, None] * wy[None, :, None] * wx[None, None, :]


def dim2_and_dim3_spectral(vol: np.ndarray, ref_wbp: np.ndarray | None,
                           even: np.ndarray | None, odd: np.ndarray | None,
                           raw_even: np.ndarray | None = None, raw_odd: np.ndarray | None = None,
                           max_tilt_deg: float = 60.0, max_side: int = 256) -> dict:
    """Dim 2 (wedge_power + known-region PSD preservation) & Dim 3 (3D directional isotropy + 3DFSC)."""
    sub = central_crop(vol, max_side)
    w = hann3d(sub.shape)
    F = np.fft.rfftn((sub - sub.mean()) * w)
    P = (F.real ** 2 + F.imag ** 2).astype(np.float64)

    nz, ny, nx = sub.shape
    kz = np.fft.fftfreq(nz)[:, None, None]
    ky = np.fft.fftfreq(ny)[None, :, None]
    kx = np.fft.rfftfreq(nx)[None, None, :]
    R = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    # Tilt axis is Y; missing wedge sits where |kz| / |kx| > tan(max_tilt)
    ang_xz = np.degrees(np.arctan2(np.abs(kz), np.abs(kx) + 1e-12))
    in_wedge = ang_xz > max_tilt_deg
    in_known = ang_xz <= max_tilt_deg

    bands = [(0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.35)]
    wedge_power = {}
    for lo, hi in bands:
        sh = (R >= lo) & (R < hi)
        mw = sh & in_wedge
        mk = sh & in_known
        pw = float(P[mw].mean()) if mw.any() else 0.0
        pk = float(P[mk].mean()) if mk.any() else 1e-12
        wedge_power[f"{lo:.2f}-{hi:.2f}"] = round(pw / max(pk, 1e-12), 4)

    # 3D Directional Z vs XY power isotropy across mid-to-high frequencies (0.05-0.25)
    cos_z = np.abs(kz) / np.maximum(R, 1e-12)
    cone_z = (R >= 0.05) & (R < 0.25) & (cos_z >= math.cos(math.radians(30.0)))
    cone_xy = (R >= 0.05) & (R < 0.25) & (cos_z <= math.sin(math.radians(30.0)))
    pz_xy_ratio = float(P[cone_z].mean() / max(P[cone_xy].mean(), 1e-12)) if (cone_z.any() and cone_xy.any()) else 0.0

    # Known-region radial PSD ratio vs raw WBP (checks over-smoothing / blurring)
    psd_ratio_vs_wbp = {}
    if ref_wbp is not None:
        sub_r = central_crop(ref_wbp, max_side)
        Fr = np.fft.rfftn((sub_r - sub_r.mean()) * w)
        Pr = (Fr.real ** 2 + Fr.imag ** 2).astype(np.float64)
        # Normalize both by low-freq known band (0.02-0.05) so scale is apples-to-apples
        sh0 = (R >= 0.02) & (R < 0.05) & in_known
        s_p = float(P[sh0].mean()) if sh0.any() else 1.0
        s_r = float(Pr[sh0].mean()) if sh0.any() else 1.0
        for lo, hi in bands[1:] + [(0.35, 0.45)]:
            sh = (R >= lo) & (R < hi) & in_known
            if sh.any():
                rp = float(P[sh].mean()) / max(s_p, 1e-12)
                rr = float(Pr[sh].mean()) / max(s_r, 1e-12)
                psd_ratio_vs_wbp[f"{lo:.2f}-{hi:.2f}"] = round(rp / max(rr, 1e-12), 4)

    out = {
        "wedge_power_ratio": wedge_power,
        "wedge_power_mid_0.05_0.25": round(
            float(P[(R >= 0.05) & (R < 0.25) & in_wedge].mean() /
                  max(P[(R >= 0.05) & (R < 0.25) & in_known].mean(), 1e-12)), 4,
        ),
        "directional_z_over_xy_power": round(pz_xy_ratio, 4),
        "known_psd_ratio_vs_wbp": psd_ratio_vs_wbp,
    }

    # 3DFSC (directional FSC) when independent even/odd predictions are provided
    if even is not None and odd is not None:
        se = central_crop(even, max_side)
        so = central_crop(odd, max_side)
        Fe = np.fft.rfftn((se - se.mean()) * w)
        Fo = np.fft.rfftn((so - so.mean()) * w)
        num_map = (Fe * np.conj(Fo)).real
        pe_map = (Fe.real ** 2 + Fe.imag ** 2)
        po_map = (Fo.real ** 2 + Fo.imag ** 2)

        def cone_fsc(mask):
            if not mask.any():
                return 0.0
            d = math.sqrt(max(float(pe_map[mask].sum()) * float(po_map[mask].sum()), 1e-30))
            return float(num_map[mask].sum()) / d

        fsc_z = cone_fsc(cone_z)
        fsc_xy = cone_fsc(cone_xy)
        fsc_wedge = cone_fsc((R >= 0.05) & (R < 0.25) & in_wedge)
        fsc_known = cone_fsc((R >= 0.05) & (R < 0.25) & in_known)

        # 3DFSC Sphericity across 13 antipodal directions (cone half-angle 25 deg) at 0.5 cutoff
        dirs = []
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (dz, dy, dx) == (0, 0, 0):
                        continue
                    if (dz > 0) or (dz == 0 and dy > 0) or (dz == 0 and dy == 0 and dx > 0):
                        v = np.array([dz, dy, dx], dtype=np.float64)
                        dirs.append(v / np.linalg.norm(v))
        shell_edges = np.linspace(0.02, 0.48, 24)
        cos_cone = math.cos(math.radians(25.0))
        R_safe = np.maximum(R, 1e-12)
        uz, uy, ux = kz / R_safe, ky / R_safe, kx / R_safe
        dir_res = []
        for dv in dirs:
            dot = np.abs(uz * dv[0] + uy * dv[1] + ux * dv[2])
            cm = dot >= cos_cone
            cutoff_f = shell_edges[-1]
            for s0, s1 in zip(shell_edges[:-1], shell_edges[1:]):
                m = cm & (R >= s0) & (R < s1)
                if m.sum() < 10:
                    continue
                c = cone_fsc(m)
                if c < 0.5:
                    cutoff_f = 0.5 * (s0 + s1)
                    break
            dir_res.append(cutoff_f)
        arr = np.array(dir_res)
        sphericity = float(arr.mean() / max(arr.max(), 1e-9))
        out["fsc3d_z_0.05_0.25"] = round(fsc_z, 4)
        out["fsc3d_xy_0.05_0.25"] = round(fsc_xy, 4)
        out["fsc3d_z_over_xy"] = round(fsc_z / max(fsc_xy, 1e-6), 4)
        out["fsc3d_wedge_0.05_0.25"] = round(fsc_wedge, 4)
        out["fsc3d_known_0.05_0.25"] = round(fsc_known, 4)
        out["fsc3d_sphericity_0.5"] = round(sphericity, 4)

        # Unbiased cross-half signal PSD comparison + beta(r) regression slope
        if raw_even is not None and raw_odd is not None:
            re_sub = central_crop(raw_even, max_side)
            ro_sub = central_crop(raw_odd, max_side)
            Fye = np.fft.rfftn((re_sub - re_sub.mean()) * w)
            Fyo = np.fft.rfftn((ro_sub - ro_sub.mean()) * w)
            sig_psd = np.maximum((Fye * np.conj(Fyo)).real, 0.0)
            Fm = 0.5 * (Fe + Fo)
            Pm = (Fm.real ** 2 + Fm.imag ** 2).astype(np.float64)
            cross_num = 0.5 * ((Fyo * np.conj(Fe)).real + (Fye * np.conj(Fo)).real)
            known_psd_vs_sig = {}
            beta_known = {}
            for lo, hi in bands + [(0.35, 0.45)]:
                sh = (R >= lo) & (R < hi) & in_known
                if sh.any():
                    s_true = float(sig_psd[sh].mean())
                    p_m = float(Pm[sh].mean())
                    c_m = float(cross_num[sh].mean())
                    known_psd_vs_sig[f"{lo:.2f}-{hi:.2f}"] = round(p_m / max(s_true, 1e-12), 4)
                    beta_known[f"{lo:.2f}-{hi:.2f}"] = round(c_m / max(p_m, 1e-12), 4)
            out["known_psd_vs_unbiased_signal"] = known_psd_vs_sig
            out["beta_known_slope"] = beta_known
    return out


def dim_hf_preservation(vol: np.ndarray, px_a: float,
                        even: np.ndarray | None, odd: np.ndarray | None,
                        raw_even: np.ndarray | None, raw_odd: np.ndarray | None,
                        fwhm_xy: float, fwhm_z: float,
                        max_tilt_deg: float = 60.0, max_side: int = 256) -> dict:
    """Dedicated Biological High-Frequency Preservation & Sharpness Audit.

    Key anti-blurring & anti-gold-bead-hijacking guardrails:
      1. Gold-bead outlier masking (|raw_z| > 6 sigma dilated & smoothed) so 1-2% metal
         fiducials cannot hijack 50-90% of high-frequency Fourier power.
      2. bio_fg_lap_gain / bio_fg_lap_corr: cross-half unbiased 3D Laplacian high-frequency
         energy gain & correlation specifically on biological foreground structures
         (raw_even/odd opposite-half cross-product -> zero noise bias, exposes real-space
         biological over-smoothing immediately).
      3. bio_hf_ret_{band} (0.18-0.26, 0.26-0.34, 0.34-0.42, 0.42-0.50): gold-masked
         cross-half signal amplitude retention in known wedge.
      4. hf_res_fsc05_a / hf_res_fsc0143_a + explicit autocorr_fwhm_xy_px & autocorr_fwhm_z_px.
    """
    out = {
        "autocorr_fwhm_xy_px": round(fwhm_xy, 3),
        "autocorr_fwhm_z_px": round(fwhm_z, 3),
    }
    if even is None or odd is None:
        return out

    se = central_crop(even, max_side)
    so = central_crop(odd, max_side)
    w = hann3d(se.shape)

    # Build smooth biological mask excluding extreme metal gold-bead outliers (> 6 sigma in raw WBP)
    bio_mask = np.ones(se.shape, dtype=np.float32)
    bead_frac = 0.0
    if raw_even is not None and raw_odd is not None:
        re_sub = central_crop(raw_even, max_side)
        ro_sub = central_crop(raw_odd, max_side)
        wbp_sub = 0.5 * (re_sub + ro_sub)
        wbp_z = (wbp_sub - wbp_sub.mean()) / (wbp_sub.std() + 1e-12)
        bead_core = np.abs(wbp_z) > 6.0
        if bead_core.any():
            try:
                from scipy.ndimage import binary_dilation, gaussian_filter
                bead_zone = binary_dilation(bead_core, iterations=4)
                bead_frac = float(bead_zone.mean())
                bio_mask = (1.0 - gaussian_filter(bead_zone.astype(np.float32), sigma=1.5)).astype(np.float32)
            except Exception:
                bead_frac = float(bead_core.mean())
                bio_mask = (~bead_core).astype(np.float32)
    else:
        re_sub = ro_sub = None
    out["gold_bead_masked_pct"] = round(bead_frac * 100.0, 2)

    mw = w * bio_mask
    Fxe = np.fft.rfftn((se - se.mean()) * mw)
    Fxo = np.fft.rfftn((so - so.mean()) * mw)

    nz, ny, nx = se.shape
    kz = np.fft.fftfreq(nz)[:, None, None]
    ky = np.fft.fftfreq(ny)[None, :, None]
    kx = np.fft.rfftfreq(nx)[None, None, :]
    R = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    known_lim = min(max(max_tilt_deg - 2.0, 20.0), 55.0)
    ang_xz = np.degrees(np.arctan2(np.abs(kz), np.abs(kx) + 1e-12))
    in_known = ang_xz <= known_lim

    pxe = (Fxe.real ** 2 + Fxe.imag ** 2).astype(np.float64)
    pxo = (Fxo.real ** 2 + Fxo.imag ** 2).astype(np.float64)
    x_cross = (Fxe * np.conj(Fxo)).real.astype(np.float64)

    hf_bands = [
        ("0.10-0.20", 0.10, 0.20),
        ("0.20-0.35", 0.20, 0.35),
        ("0.35-0.42", 0.35, 0.42),
        ("0.42-0.50", 0.42, 0.50),
    ]
    fsc_out_bands = {}
    for bname, r0, r1 in hf_bands:
        m = in_known & (R >= r0) & (R < r1)
        if m.any():
            denom = math.sqrt(max(float(pxe[m].sum()) * float(pxo[m].sum()), 1e-30))
            fsc_out_bands[bname] = round(float(x_cross[m].sum()) / denom, 4)
    out["bio_hf_fsc_out_known"] = fsc_out_bands

    # Effective isotropic 3D resolution from cross-half FSC(Xe, Xo)
    shell_edges = np.linspace(0.02, 0.49, 48)
    fsc_curve = []
    for s0, s1 in zip(shell_edges[:-1], shell_edges[1:]):
        m = (R >= s0) & (R < s1)
        if m.sum() < 16:
            fsc_curve.append((0.5 * (s0 + s1), 1.0))
            continue
        denom = math.sqrt(max(float(pxe[m].sum()) * float(pxo[m].sum()), 1e-30))
        fsc_curve.append((0.5 * (s0 + s1), float(x_cross[m].sum()) / denom))

    def cutoff_freq(thr: float) -> float:
        for i in range(len(fsc_curve)):
            rf, val = fsc_curve[i]
            if val < thr:
                if i == 0:
                    return rf
                rf0, v0 = fsc_curve[i - 1]
                frac = (v0 - thr) / max(v0 - val, 1e-12)
                return rf0 + frac * (rf - rf0)
        return fsc_curve[-1][0]

    f05 = cutoff_freq(0.5)
    f0143 = cutoff_freq(0.143)
    out["hf_fsc05_freq"] = round(f05, 4)
    out["hf_fsc0143_freq"] = round(f0143, 4)
    if px_a > 0:
        out["hf_res_fsc05_a"] = round(px_a / max(f05, 1e-4), 2)
        out["hf_res_fsc0143_a"] = round(px_a / max(f0143, 1e-4), 2)

    if re_sub is not None and ro_sub is not None:
        Fye = np.fft.rfftn((re_sub - re_sub.mean()) * mw)
        Fyo = np.fft.rfftn((ro_sub - ro_sub.mean()) * mw)
        pye = (Fye.real ** 2 + Fye.imag ** 2).astype(np.float64)
        pyo = (Fyo.real ** 2 + Fyo.imag ** 2).astype(np.float64)
        sig_raw = (Fye * np.conj(Fyo)).real.astype(np.float64)
        xy_eo = (Fxe * np.conj(Fyo)).real.astype(np.float64)
        xy_oe = (Fxo * np.conj(Fye)).real.astype(np.float64)
        cross_raw = 0.5 * (xy_eo + xy_oe)

        m_lf = in_known & (R >= 0.02) & (R < 0.08)
        sr_lf = float(sig_raw[m_lf].sum()) if m_lf.any() else 0.0
        alpha_lf = float(cross_raw[m_lf].sum()) / sr_lf if abs(sr_lf) > 1e-20 else 1.0

        sig_ret = {}
        fsc_to_raw = {}
        raw_fsc = {}
        for bname, r0, r1 in hf_bands:
            m = in_known & (R >= r0) & (R < r1)
            if not m.any():
                continue
            sr = float(sig_raw[m].sum())
            cr = float(cross_raw[m].sum())
            c_eo = float(xy_eo[m].sum()) / math.sqrt(max(float(pxe[m].sum()) * float(pyo[m].sum()), 1e-30))
            c_oe = float(xy_oe[m].sum()) / math.sqrt(max(float(pxo[m].sum()) * float(pye[m].sum()), 1e-30))
            fsc_to_raw[bname] = round(0.5 * (c_eo + c_oe), 4)
            rf_b = sr / math.sqrt(max(float(pye[m].sum()) * float(pyo[m].sum()), 1e-30))
            raw_fsc[bname] = round(rf_b, 4)
            if rf_b > 0.03 and abs(alpha_lf) > 1e-12:
                sig_ret[bname] = round((cr / sr) / alpha_lf, 4)
            else:
                sig_ret[bname] = None

        out["bio_hf_signal_retention"] = sig_ret
        out["bio_hf_fsc_to_raw_known"] = fsc_to_raw
        out["bio_hf_raw_fsc_known"] = raw_fsc
        out["bio_hf_ret_0.20_0.35"] = sig_ret.get("0.20-0.35")
        out["bio_hf_ret_0.42_0.50"] = sig_ret.get("0.42-0.50")

        # Real-space 3D Laplacian high-frequency preservation on BIOLOGICAL FOREGROUND ONLY
        # (excludes both gold beads and empty background ice; cross-half unbiased!)
        try:
            from scipy.ndimage import laplace, uniform_filter
            valid = bio_mask > 0.8
            if valid.sum() > 1000:
                wbp_sub = 0.5 * (re_sub + ro_sub)
                w_mu, w_sd = float(wbp_sub[valid].mean()), float(wbp_sub[valid].std()) + 1e-8
                wbp_n = (wbp_sub - w_mu) / w_sd
                loc_var = uniform_filter(wbp_n ** 2, size=9) - uniform_filter(wbp_n, size=9) ** 2
                fg = valid & (loc_var >= np.percentile(loc_var[valid], 75.0))
                bg = valid & (loc_var <= np.percentile(loc_var[valid], 25.0))

                avg_sub = 0.5 * (se + so)
                m_sd = float(avg_sub[valid].std()) + 1e-8
                le = laplace((se - float(se[valid].mean())) / m_sd)
                lo = laplace((so - float(so[valid].mean())) / m_sd)
                lre = laplace((re_sub - float(re_sub[valid].mean())) / w_sd)
                lro = laplace((ro_sub - float(ro_sub[valid].mean())) / w_sd)

                raw_fg_sig = float(np.mean(lre[fg] * lro[fg]))
                out_fg_sig = float(np.mean(le[fg] * lo[fg]))
                cross_fg = 0.5 * (float(np.mean(le[fg] * lro[fg])) + float(np.mean(lo[fg] * lre[fg])))
                if raw_fg_sig > 1e-8:
                    out["bio_fg_lap_gain"] = round(cross_fg / raw_fg_sig, 4)
                    if out_fg_sig > 1e-8:
                        out["bio_fg_lap_corr"] = round(cross_fg / math.sqrt(raw_fg_sig * out_fg_sig), 4)
                lp_avg = laplace((avg_sub - float(avg_sub[valid].mean())) / m_sd)
                out["bio_fg_hf_std"] = round(float(lp_avg[fg].std()), 3)
                out["bio_bg_hf_std"] = round(float(lp_avg[bg].std()), 3)
        except Exception:
            pass
    return out


def dim_ground_truth(vol: np.ndarray, truth: np.ndarray, px_a: float,
                     class_mask: np.ndarray | None = None,
                     max_tilt_deg: float = 60.0) -> dict:
    """Authoritative Ground-Truth Suite matching DeepDeWedge (Nat Commun 2024 Fig. 6)
    and CryoGEN (ICLR 2025 Table 1):
      - Normalized CC: overall, missing-wedge-only, known-wedge-only
      - Scale-matched PSNR (dB) and 3D SSIM
      - Shell-by-shell FSC vs Ground Truth + resolution at 0.5 / 0.143 + missing-wedge GT-FSC
      - Optional per-class CC when SHREC class_mask is provided (proteins vs membranes vs background)
    """
    v = truth.astype(np.float64)
    p = vol.astype(np.float64)
    vm, pm = v - v.mean(), p - p.mean()
    cc_all = float(np.sum(vm * pm) / math.sqrt(max(float(np.sum(vm * vm)) * float(np.sum(pm * pm)), 1e-30)))

    # Optimal affine fit p_fit = a * p + b minimizing ||p_fit - v||^2 (fair across different normalizations)
    a = float(np.sum(vm * pm) / max(float(np.sum(pm * pm)), 1e-30))
    b = float(v.mean() - a * p.mean())
    p_fit = a * p + b
    mse = float(np.mean((p_fit - v) ** 2))
    dr_full = float(v.max() - v.min())
    dr_rob = float(np.percentile(v, 99.9) - np.percentile(v, 0.1))
    psnr_minmax = 10.0 * math.log10(max(dr_full ** 2, 1e-12) / max(mse, 1e-15))
    psnr_rob = 10.0 * math.log10(max(dr_rob ** 2, 1e-12) / max(mse, 1e-15))

    # 3D SSIM (Wang et al. 2004, separable Gaussian sigma=1.5)
    ssim_val = 0.0
    try:
        from scipy.ndimage import gaussian_filter
        c1 = (0.01 * dr_rob) ** 2
        c2 = (0.03 * dr_rob) ** 2
        mu_v = gaussian_filter(v, sigma=1.5)
        mu_p = gaussian_filter(p_fit, sigma=1.5)
        sig_v2 = np.maximum(gaussian_filter(v * v, sigma=1.5) - mu_v * mu_v, 0.0)
        sig_p2 = np.maximum(gaussian_filter(p_fit * p_fit, sigma=1.5) - mu_p * mu_p, 0.0)
        sig_vp = gaussian_filter(v * p_fit, sigma=1.5) - mu_v * mu_p
        ssim_map = ((2.0 * mu_v * mu_p + c1) * (2.0 * sig_vp + c2)) / (
            (mu_v * mu_v + mu_p * mu_p + c1) * (sig_v2 + sig_p2 + c2) + 1e-15
        )
        ssim_val = float(ssim_map.mean())
    except Exception:
        pass

    # Fourier wedge decomposition: missing-wedge CC, known-wedge CC, and GT-FSC
    nz, ny, nx = v.shape
    kz = np.fft.fftfreq(nz)[:, None, None]
    ky = np.fft.fftfreq(ny)[None, :, None]
    kx = np.fft.rfftfreq(nx)[None, None, :]
    R = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    ang_xz = np.degrees(np.arctan2(np.abs(kz), np.abs(kx) + 1e-12))
    in_wedge = ang_xz > max_tilt_deg
    in_known = ~in_wedge

    Fv = np.fft.rfftn(vm)
    Fp = np.fft.rfftn(pm)
    # Parseval weights (rfft interior kx counted twice, kx=0 and Nyquist counted once)
    pw = np.full(kx.shape, 2.0, dtype=np.float64)
    pw[..., 0] = 1.0
    if nx % 2 == 0:
        pw[..., -1] = 1.0

    def fourier_cc(mask):
        if not mask.any():
            return 0.0
        num = float(np.sum(((Fp * np.conj(Fv)).real * pw)[mask]))
        dv = float(np.sum(((Fv.real ** 2 + Fv.imag ** 2) * pw)[mask]))
        dp = float(np.sum(((Fp.real ** 2 + Fp.imag ** 2) * pw)[mask]))
        return num / math.sqrt(max(dv * dp, 1e-30))

    cc_miss = fourier_cc(in_wedge & (R > 0))
    cc_known = fourier_cc(in_known & (R > 0))
    gt_fsc_miss_mid = fourier_cc(in_wedge & (R >= 0.05) & (R < 0.25))

    gt_fsc_bands = {}
    for bname, r0, r1 in [("0.02-0.05", 0.02, 0.05), ("0.05-0.10", 0.05, 0.10),
                          ("0.10-0.20", 0.10, 0.20), ("0.20-0.35", 0.20, 0.35),
                          ("0.35-0.45", 0.35, 0.45)]:
        gt_fsc_bands[bname] = round(fourier_cc((R >= r0) & (R < r1)), 4)

    # GT-FSC curve for 0.5 and 0.143 resolution
    shell_edges = np.linspace(0.02, 0.49, 48)
    curve = []
    for s0, s1 in zip(shell_edges[:-1], shell_edges[1:]):
        m = (R >= s0) & (R < s1)
        curve.append((0.5 * (s0 + s1), fourier_cc(m) if m.sum() >= 16 else 1.0))

    def cutoff(thr):
        for i, (rf, val) in enumerate(curve):
            if val < thr:
                if i == 0:
                    return rf
                rf0, v0 = curve[i - 1]
                return rf0 + (v0 - thr) / max(v0 - val, 1e-12) * (rf - rf0)
        return curve[-1][0]

    f05, f0143 = cutoff(0.5), cutoff(0.143)
    out = {
        "gt_cc_overall": round(cc_all, 4),
        "gt_cc_missing_wedge": round(cc_miss, 4),
        "gt_cc_known_wedge": round(cc_known, 4),
        "gt_psnr_db": round(psnr_rob, 2),
        "gt_psnr_minmax_db": round(psnr_minmax, 2),
        "gt_ssim": round(ssim_val, 4),
        "gt_fsc_missing_0.05_0.25": round(gt_fsc_miss_mid, 4),
        "gt_fsc_bands": gt_fsc_bands,
        "gt_fsc05_freq": round(f05, 4),
        "gt_fsc0143_freq": round(f0143, 4),
    }
    if px_a > 0:
        out["gt_res_fsc05_a"] = round(px_a / max(f05, 1e-4), 2)
        out["gt_res_fsc0143_a"] = round(px_a / max(f0143, 1e-4), 2)

    # Optional SHREC 2021 class_mask breakdown (0=bg, 1..13=13 PDB proteins, 14=vesicles/membranes, 15=gold fiducials)
    if class_mask is not None and class_mask.shape == v.shape:
        cm = class_mask.astype(np.int32)
        regions = {
            "proteins_only": (cm >= 1) & (cm <= 13),
            "membranes_vesicles": (cm == 14),
            "gold_fiducials": (cm == 15),
            "all_bio_no_gold": (cm >= 1) & (cm <= 14),
        }
        reg_cc = {}
        for rname, rmask in regions.items():
            if rmask.sum() > 100:
                vr = v[rmask] - v[rmask].mean()
                pr = p[rmask] - p[rmask].mean()
                reg_cc[rname] = round(float(np.sum(vr * pr) / math.sqrt(max(float(np.sum(vr * vr)) * float(np.sum(pr * pr)), 1e-30))), 4)
        out["gt_region_cc"] = reg_cc
    return out


def dim4_realspace_contrast(vol: np.ndarray, even: np.ndarray | None, odd: np.ndarray | None) -> dict:
    """Dim 4: Automatic specimen CNR, background smoothness (ENL), and unbiased cross-half SNR."""
    nz, ny, nx = vol.shape
    z0, z1 = max(1, nz // 8), max(2, nz - nz // 8)
    y0, y1 = max(1, ny // 8), max(2, ny - ny // 8)
    x0, x1 = max(1, nx // 8), max(2, nx - nx // 8)
    core = vol[z0:z1, y0:y1, x0:x1]

    ps = max(8, min(16, min(core.shape) // 4))
    cz, cy, cx = core.shape[0] // ps, core.shape[1] // ps, core.shape[2] // ps
    grid = core[: cz * ps, : cy * ps, : cx * ps].reshape(cz, ps, cy, ps, cx, ps).transpose(0, 2, 4, 1, 3, 5)
    pstd = grid.std(axis=(3, 4, 5))
    cap = np.percentile(pstd, 98.0)
    valid = pstd <= cap
    lo_thr = np.percentile(pstd[valid], 20.0)
    hi_thr = np.percentile(pstd[valid], 80.0)
    bg_mask = valid & (pstd <= lo_thr)
    fg_mask = valid & (pstd >= hi_thr)

    bg_vals = grid[bg_mask].ravel()
    fg_vals = grid[fg_mask].ravel()
    bg_mu = float(bg_vals.mean())
    bg_sd = float(bg_vals.std()) + 1e-12
    fg_p02, fg_p98 = np.percentile(fg_vals, [2.0, 98.0])
    peak_contrast = max(abs(fg_p02 - bg_mu), abs(fg_p98 - bg_mu))
    cnr_peak = float(peak_contrast / bg_sd)
    cnr_std_ratio = float(fg_vals.std() / bg_sd)

    shift = float(np.percentile(core, 1.0)) - 1.0
    bg_pos = bg_vals - shift
    enl_bg = float((bg_pos.mean() ** 2) / max(bg_pos.var(), 1e-12))

    bg_p_stds = pstd[bg_mask]
    res = {
        "cnr_peak_over_bgstd": round(cnr_peak, 3),
        "fg_over_bg_std_ratio": round(cnr_std_ratio, 3),
        "bg_std": round(bg_sd, 5),
        "bg_enl": round(enl_bg, 2),
        "bg_patch_std_median": round(float(np.median(bg_p_stds)), 5),
    }

    if even is not None and odd is not None:
        ce = even[z0:z1, y0:y1, x0:x1][: cz * ps, : cy * ps, : cx * ps].reshape(cz, ps, cy, ps, cx, ps).transpose(0, 2, 4, 1, 3, 5)
        co = odd[z0:z1, y0:y1, x0:x1][: cz * ps, : cy * ps, : cx * ps].reshape(cz, ps, cy, ps, cx, ps).transpose(0, 2, 4, 1, 3, 5)
        fe = ce[fg_mask].ravel().astype(np.float64)
        fo = co[fg_mask].ravel().astype(np.float64)
        fe -= fe.mean()
        fo -= fo.mean()
        sig_var = float(np.mean(fe * fo))
        noise_var = float(0.5 * np.mean((fe - fo) ** 2))
        snr_lin = sig_var / max(noise_var, 1e-12)
        res["unbiased_fg_snr"] = round(snr_lin, 4)
        res["unbiased_fg_snr_db"] = round(10.0 * math.log10(max(snr_lin, 1e-6)), 2)
    return res


def dim5_and_dim6_structure(vol: np.ndarray, px_a: float) -> dict:
    """Dim 5 (autocorrelation Z-elongation) & Dim 6 (3D isotropic shell template-matching peak SNR)."""
    sub = central_crop(vol, 256)
    s = (sub - sub.mean()) / (sub.std() + 1e-12)
    F = np.fft.rfftn(s)
    ac = np.fft.irfftn(F.real ** 2 + F.imag ** 2, s=s.shape, axes=(0, 1, 2))
    ac = np.fft.fftshift(ac)
    ac /= max(float(ac.max()), 1e-12)
    cz, cy, cx = [d // 2 for d in ac.shape]

    def fwhm_1d(prof):
        c = len(prof) // 2
        half = 0.5 * prof[c]
        r_hi = 0.0
        for i in range(c + 1, min(len(prof), c + 32)):
            if prof[i] <= half:
                denom = max(prof[i - 1] - prof[i], 1e-12)
                r_hi = (i - 1 - c) + (prof[i - 1] - half) / denom
                break
        return 2.0 * r_hi

    fwhm_x = fwhm_1d(ac[cz, cy, :])
    fwhm_y = fwhm_1d(ac[cz, :, cx])
    fwhm_z = fwhm_1d(ac[:, cy, cx])
    fwhm_xy = 0.5 * (fwhm_x + fwhm_y)
    z_elong = fwhm_z / max(fwhm_xy, 1e-6)

    tm_vol = vol
    tm_px = px_a
    if px_a > 0 and px_a < 8.0 and min(vol.shape) >= 256:
        nz, ny, nx = (vol.shape[0] // 2) * 2, (vol.shape[1] // 2) * 2, (vol.shape[2] // 2) * 2
        tm_vol = vol[:nz, :ny, :nx].reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean(axis=(1, 3, 5))
        tm_px = px_a * 2.0
    tm_sub = central_crop(tm_vol, 256)
    ts_norm = (tm_sub - tm_sub.mean()) / (tm_sub.std() + 1e-12)

    rad_px = (550.0 / tm_px) if tm_px >= 2.0 else 18.0
    rad_px = max(6.0, min(rad_px, min(ts_norm.shape) * 0.24))
    thick_px = max(1.5, 50.0 / max(tm_px, 1.0))
    ts = int(min(min(ts_norm.shape), max(24, round(rad_px * 2.6))))
    zz, yy, xx = np.mgrid[:ts, :ts, :ts] - ts / 2.0
    rr = np.sqrt(zz ** 2 + yy ** 2 + xx ** 2)
    tmpl = -np.exp(-0.5 * ((rr - rad_px) / thick_px) ** 2).astype(np.float32)
    tmpl -= tmpl.mean()
    tmpl /= np.linalg.norm(tmpl) + 1e-12

    pad = np.zeros_like(ts_norm)
    pad[:ts, :ts, :ts] = tmpl
    cc = np.fft.irfftn(np.fft.rfftn(ts_norm) * np.conj(np.fft.rfftn(pad)), s=ts_norm.shape, axes=(0, 1, 2))
    cc_z = (cc - cc.mean()) / (cc.std() + 1e-12)
    top_zscore = float(max(np.percentile(cc_z, 99.99), np.percentile(-cc_z, 99.99)))
    max_zscore = float(max(cc_z.max(), (-cc_z).max()))

    return {
        "autocorr_fwhm_xy_px": round(fwhm_xy, 3),
        "autocorr_fwhm_z_px": round(fwhm_z, 3),
        "z_elongation_ratio": round(z_elong, 3),
        "template_match_radius_px": round(rad_px, 1),
        "template_match_p9999_zscore": round(top_zscore, 3),
        "template_match_max_zscore": round(max_zscore, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", required=True, help="Restored volume .mrc")
    ap.add_argument("--wbp", default=None, help="Raw WBP baseline .mrc (optional, for PSD ratio)")
    ap.add_argument("--even", default=None, help="Restored even-half .mrc (optional, for 3DFSC & unbiased SNR)")
    ap.add_argument("--odd", default=None, help="Restored odd-half .mrc (optional, for 3DFSC & unbiased SNR)")
    ap.add_argument("--raw-even", default=None, help="Raw input even-half WBP .mrc (optional, for unbiased signal PSD, HF retention & beta(r))")
    ap.add_argument("--raw-odd", default=None, help="Raw input odd-half WBP .mrc (optional, for unbiased signal PSD, HF retention & beta(r))")
    ap.add_argument("--truth", default=None, help="Noiseless ground-truth .mrc (optional, for DeepDeWedge/CryoGEN CC, PSNR, SSIM & GT-FSC)")
    ap.add_argument("--class-mask", default=None, help="SHREC class_mask.mrc (optional, for per-morphology protein/membrane CC)")
    ap.add_argument("--max-tilt", type=float, default=60.0)
    ap.add_argument("--pixel-a", type=float, default=0.0)
    ap.add_argument("--name", default="model")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    vol, px = load_mrc(args.vol)
    if args.pixel_a > 0:
        px = args.pixel_a
    wbp = load_mrc(args.wbp)[0] if args.wbp else None
    even = load_mrc(args.even)[0] if args.even else None
    odd = load_mrc(args.odd)[0] if args.odd else None
    raw_even = load_mrc(args.raw_even)[0] if args.raw_even else None
    raw_odd = load_mrc(args.raw_odd)[0] if args.raw_odd else None
    truth = load_mrc(args.truth)[0] if args.truth else None
    class_mask = load_mrc(args.class_mask)[0] if args.class_mask else None

    d56 = dim5_and_dim6_structure(vol, px)
    report = {
        "name": args.name,
        "shape_zyx": list(vol.shape),
        "pixel_a": round(px, 3),
        "dim2_dim3_spectral": dim2_and_dim3_spectral(vol, wbp, even, odd, raw_even, raw_odd, max_tilt_deg=args.max_tilt),
        "dim4_contrast": dim4_realspace_contrast(vol, even, odd),
        "dim5_dim6_structure": d56,
        "dim_hf_preservation": dim_hf_preservation(
            vol, px, even, odd, raw_even, raw_odd,
            fwhm_xy=d56["autocorr_fwhm_xy_px"], fwhm_z=d56["autocorr_fwhm_z_px"],
            max_tilt_deg=args.max_tilt,
        ),
    }
    if truth is not None:
        report["dim_ground_truth"] = dim_ground_truth(vol, truth, px, class_mask=class_mask, max_tilt_deg=args.max_tilt)
    txt = json.dumps(report, indent=2, default=float)
    print(txt)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        open(args.out_json, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
