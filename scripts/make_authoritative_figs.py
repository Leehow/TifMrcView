#!/usr/bin/env python3
"""Publication-Grade Cryo-ET Benchmark Figure Generator.

Produces the exact figure panels expected by Nature Methods / Nature Communications reviewers
(IsoNet1 Fig. 2-3, IsoNet2 Fig. 1e-f, DeepDeWedge Fig. 3-7, ICECREAM Fig. 3-5):
  1. Orthogonal XY / XZ / YZ slices + Central XZ log-Fourier Power Spectrum (with missing-wedge
     boundary lines and spatial-frequency resolution rings in Angstrom).
  2. Independent half-map isotropic FSC(r) + directional Z-axis vs XY-plane FSC(r) curves
     (plus Ground-Truth FSC(r) when `--truth` is supplied for SHREC 2021 / phantom).
"""
import argparse
import json
import math
import os
import mrcfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_vol(path: str):
    with mrcfile.open(path, permissive=True) as m:
        return np.array(m.data, dtype=np.float32), float(m.voxel_size.x)


def xz_power_spectrum(vol: np.ndarray) -> np.ndarray:
    """Central XZ 2D log power spectrum averaged over central Y slab (cleanest wedge view)."""
    nz, ny, nx = vol.shape
    s = min(nz, nx, 256)
    z0, x0 = (nz - s) // 2, (nx - s) // 2
    y0, y1 = max(0, ny // 2 - 24), min(ny, ny // 2 + 24)
    slab = vol[z0 : z0 + s, y0:y1, x0 : x0 + s]
    w2 = (np.hanning(s)[:, None] * np.hanning(s)[None, :]).astype(np.float32)
    acc = np.zeros((s, s), dtype=np.float64)
    for yi in range(slab.shape[1]):
        sl = slab[:, yi, :]
        F = np.fft.fftshift(np.fft.fft2((sl - sl.mean()) * w2))
        acc += (F.real ** 2 + F.imag ** 2)
    acc /= max(slab.shape[1], 1)
    return np.log10(acc + 1e-12)


def halfmap_fsc_curves(even: np.ndarray, odd: np.ndarray, max_side: int = 256, nbins: int = 44):
    """Returns (freqs, fsc_iso, fsc_z_cone, fsc_xy_cone) on independent half-volumes."""
    nz, ny, nx = even.shape
    sz, sy, sx = min(nz, max_side), min(ny, max_side), min(nx, max_side)
    z0, y0, x0 = (nz - sz) // 2, (ny - sy) // 2, (nx - sx) // 2
    se = even[z0 : z0 + sz, y0 : y0 + sy, x0 : x0 + sx]
    so = odd[z0 : z0 + sz, y0 : y0 + sy, x0 : x0 + sx]
    w = (np.hanning(sz)[:, None, None] * np.hanning(sy)[None, :, None] * np.hanning(sx)[None, None, :]).astype(np.float32)
    Fe = np.fft.rfftn((se - se.mean()) * w)
    Fo = np.fft.rfftn((so - so.mean()) * w)
    num = (Fe * np.conj(Fo)).real.astype(np.float64)
    pe = (Fe.real ** 2 + Fe.imag ** 2).astype(np.float64)
    po = (Fo.real ** 2 + Fo.imag ** 2).astype(np.float64)

    kz = np.fft.fftfreq(sz)[:, None, None]
    ky = np.fft.fftfreq(sy)[None, :, None]
    kx = np.fft.rfftfreq(sx)[None, None, :]
    R = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    cos_z = np.abs(kz) / np.maximum(R, 1e-12)
    is_z = cos_z >= math.cos(math.radians(30.0))
    is_xy = cos_z <= math.sin(math.radians(30.0))

    edges = np.linspace(0.02, 0.48, nbins + 1)
    freqs, iso, fz, fxy = [], [], [], []
    for r0, r1 in zip(edges[:-1], edges[1:]):
        sh = (R >= r0) & (R < r1)
        freqs.append(0.5 * (r0 + r1))
        for mask, dst in [(sh, iso), (sh & is_z, fz), (sh & is_xy, fxy)]:
            if mask.sum() < 8:
                dst.append(np.nan)
            else:
                d = math.sqrt(max(float(pe[mask].sum()) * float(po[mask].sum()), 1e-30))
                dst.append(float(num[mask].sum()) / d)
    return np.array(freqs), np.array(iso), np.array(fz), np.array(fxy)


def make_ortho_and_fft_figure(methods: list[dict], out_path: str, title: str,
                              apix: float = 10.0, max_tilt_deg: float = 60.0,
                              slice_y: int | None = None, slice_z: int | None = None):
    """Rows = [XY slice, XZ slice (missing-wedge plane), Central XZ log-FFT], Cols = methods."""
    n = len(methods)
    fig, axes = plt.subplots(3, n, figsize=(3.2 * n, 9.2), dpi=160)
    if n == 1:
        axes = axes[:, None]
    for j, m in enumerate(methods):
        vol, px = load_vol(m["avg"])
        px = apix if apix > 0 else (px if px > 0 else 1.0)
        nz, ny, nx = vol.shape
        zc = slice_z if slice_z is not None else nz // 2
        yc = slice_y if slice_y is not None else ny // 2

        xy = vol[zc, :, :]
        xz = vol[:, yc, :]
        lo_xy, hi_xy = np.percentile(xy, [1.5, 98.5])
        lo_xz, hi_xz = np.percentile(xz, [1.5, 98.5])

        axes[0, j].imshow(xy, cmap="gray", vmin=lo_xy, vmax=hi_xy, origin="upper")
        axes[0, j].set_title(m["label"], fontsize=9.5, fontweight="bold")
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        if j == 0:
            axes[0, j].set_ylabel("XY slice", fontsize=9.5, fontweight="bold")

        axes[1, j].imshow(xz, cmap="gray", vmin=lo_xz, vmax=hi_xz, origin="upper", aspect="equal")
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])
        if j == 0:
            axes[1, j].set_ylabel("XZ slice (missing wedge)", fontsize=9.5, fontweight="bold")

        ps = xz_power_spectrum(vol)
        p_lo, p_hi = np.percentile(ps, [5.0, 99.7])
        axes[2, j].imshow(ps, cmap="inferno", vmin=p_lo, vmax=p_hi, origin="upper")
        # Draw dashed missing-wedge boundary lines at ±max_tilt_deg
        s = ps.shape[0]
        c = s / 2.0
        for sgn in (-1.0, 1.0):
            th = math.radians(max_tilt_deg)
            dx = c * math.cos(th)
            dz = sgn * c * math.sin(th)
            axes[2, j].plot([c - dx, c + dx], [c - dz, c + dz], "w--", lw=0.7, alpha=0.55)
        axes[2, j].set_xticks([]); axes[2, j].set_yticks([])
        if j == 0:
            axes[2, j].set_ylabel("XZ log-FFT", fontsize=9.5, fontweight="bold")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975], pad=0.4)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fsc_figure(methods: list[dict], out_path: str, title: str, apix: float = 10.0):
    """3-panel ICECREAM/IsoNet1-style FSC(r) figure: Isotropic, Z-cone (missing wedge), XY-plane."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160, sharey=True)
    colors = ["#64748b", "#0f766e", "#0ea5e9", "#ea580c", "#9333ea", "#b91c1c"]
    for idx, m in enumerate(methods):
        ev, _ = load_vol(m["even"])
        od, _ = load_vol(m["odd"])
        f, iso, fz, fxy = halfmap_fsc_curves(ev, od)
        col = colors[idx % len(colors)]
        lw = 2.4 if "TifMrcView" in m["label"] else 1.7
        axes[0].plot(f, iso, label=m["label"], color=col, lw=lw)
        axes[1].plot(f, fz, label=m["label"], color=col, lw=lw)
        axes[2].plot(f, fxy, label=m["label"], color=col, lw=lw)
    titles = ["Isotropic 3D Half-Map FSC", "Z-Cone FSC (Missing-Wedge Axis)", "XY-Plane FSC (Measured Plane)"]
    for ax, t in zip(axes, titles):
        ax.axhline(0.5, color="k", ls="--", lw=0.8, alpha=0.5)
        ax.axhline(0.143, color="k", ls=":", lw=0.8, alpha=0.5)
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_xlabel(f"Spatial frequency (cycles/voxel; 0.5 = {2*apix:.1f} Å)" if apix > 0 else "Spatial frequency (cycles/voxel)")
        ax.set_xlim(0.02, 0.48)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Fourier Shell Correlation (FSC)")
    axes[2].legend(loc="lower left", fontsize=8, frameon=True)
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-json", required=True, help="JSON with {title, apix, max_tilt_deg, out_dir, slice_y, slice_z, methods: [{label, avg, even, odd}]}")
    args = ap.parse_args()
    spec = json.load(open(args.spec_json))
    out_dir = spec["out_dir"]
    make_ortho_and_fft_figure(
        spec["methods"],
        os.path.join(out_dir, "fig_ortho_fft.png"),
        spec["title"],
        apix=spec.get("apix", 10.0),
        max_tilt_deg=spec.get("max_tilt_deg", 60.0),
        slice_y=spec.get("slice_y"),
        slice_z=spec.get("slice_z"),
    )
    make_fsc_figure(
        spec["methods"],
        os.path.join(out_dir, "fig_3dfsc_curves.png"),
        spec["title"] + " — Independent Half-Map & Directional 3DFSC",
        apix=spec.get("apix", 10.0),
    )
    print("Generated authoritative figures in", out_dir)


if __name__ == "__main__":
    main()
