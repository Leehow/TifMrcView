#!/usr/bin/env python3
"""Colab L4 3-Level Neural Dewedging + Default 2-Level Pyramid Segmentation Runner for bin2 (7.626 A/px) Microvilli Datasets.
Usage: python3 run_l4_bin2_dewedge_one.py <Nav34_bin2|Nav40_bin2|Nav43_bin2> <defocus_um>
"""
import json, os, shutil, struct, subprocess, sys, time
from pathlib import Path
import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME = sys.argv[1]
DEFOCUS_UM = float(sys.argv[2])
PREFIX = NAME.split("_")[0].lower()  # nav34, nav40, nav43

DRIVE_BASE = Path("/content/drive/MyDrive/cryoet_bench_results_20261206/bin2_microvilli_20261211")
D_DIR = DRIVE_BASE / NAME
WORK = Path(f"/content/work_{NAME}")
IN_DIR = WORK / "in"
OUT_DIR = WORK / "out"
WEDGE_BIN = os.environ.get("WEDGE_BIN", "/content/TifMrcView/src-tauri/target/release/examples/wedge_d1")
TMV_BIN = os.environ.get("TMV_BIN", "/content/TifMrcView/src-tauri/target/release/tmv")
MEM_MODEL = DRIVE_BASE / "Nav34_bin2" / "tmv-seg-m-v1.safetensors"

IN_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_q16(p):
    d = np.load(str(p), allow_pickle=False)
    apix = float(d["apix"][0])
    lo, hi = float(d["rng"][0]), float(d["rng"][1])
    return d["q"].astype(np.float32) * ((hi - lo) / 65535.0) + lo, apix

def q16_save(path, vol, apix):
    lo, hi = float(vol.min()), float(vol.max())
    scale = max(hi - lo, 1e-12)
    q = np.clip(np.round((vol - lo) / scale * 65535.0), 0, 65535).astype(np.uint16)
    np.savez(str(path), q=q, rng=np.array([lo, hi], dtype=np.float32), apix=np.array([apix], dtype=np.float32))

def write_mrc(path, vol, apix):
    nz, ny, nx = vol.shape
    vol = np.ascontiguousarray(vol, dtype=np.float32)
    hdr = bytearray(1024)
    struct.pack_into("<4i", hdr, 0, nx, ny, nz, 2)
    struct.pack_into("<3i", hdr, 28, nx, ny, nz)
    struct.pack_into("<3f", hdr, 40, nx * apix, ny * apix, nz * apix)
    struct.pack_into("<3f", hdr, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", hdr, 64, 1, 2, 3)
    s = vol[::4, ::4, ::4]
    struct.pack_into("<3f", hdr, 76, float(s.min()), float(s.max()), float(s.mean()))
    hdr[208:212] = b"MAP "
    hdr[212:216] = bytes([0x44, 0x41, 0x00, 0x00])
    struct.pack_into("<f", hdr, 216, float(s.std()))
    with open(path, "wb") as f:
        f.write(hdr)
        vol.tofile(f)

def read_mrc(path):
    with open(path, "rb") as f:
        hdr = f.read(1024)
        nx, ny, nz, mode = struct.unpack("<4i", hdr[:16])
        xl = struct.unpack("<f", hdr[40:44])[0]
        nsymbt = struct.unpack("<i", hdr[92:96])[0]
        f.seek(1024 + nsymbt)
        arr = np.fromfile(f, dtype=np.float32, count=nx * ny * nz).reshape((nz, ny, nx))
    return arr, (xl / nx if xl > 0 else 7.626)

def compute_fsc(ev, od, apix, n_bins=48):
    nz, ny, nx = ev.shape
    cube = 128
    cz0 = max(0, (nz - cube) // 2)
    wx = np.hanning(cube).astype(np.float32)
    win3 = wx[:, None, None] * wx[None, :, None] * wx[None, None, :]
    fx = np.fft.fftfreq(cube)
    fz, fy, fx3 = np.meshgrid(fx, fx, fx, indexing="ij")
    fr = np.sqrt(fx3**2 + fy**2 + fz**2)
    r_idx = np.clip((fr / 0.5 * n_bins).astype(np.int32), 0, n_bins - 1)
    # Z-20 deg missing wedge cone (|kz| / k >= cos(20°))
    cos_z = np.abs(fz) / np.maximum(fr, 1e-9)
    m_z20 = cos_z >= np.cos(np.radians(20.0))
    m_meas = ~m_z20

    coords = [(y, x) for y in np.linspace(128, ny - 128 - cube, 4, dtype=int)
                     for x in np.linspace(128, nx - 128 - cube, 4, dtype=int)]
    num_i = np.zeros(n_bins); den1_i = np.zeros(n_bins); den2_i = np.zeros(n_bins)
    num_z = np.zeros(n_bins); den1_z = np.zeros(n_bins); den2_z = np.zeros(n_bins)
    pw_sum = 0.0; pm_sum = 0.0
    for cy0, cx0 in coords:
        c1 = ev[cz0:cz0+cube, cy0:cy0+cube, cx0:cx0+cube] * win3
        c2 = od[cz0:cz0+cube, cy0:cy0+cube, cx0:cx0+cube] * win3
        F1 = np.fft.fftn(c1); F2 = np.fft.fftn(c2)
        cr = np.real(F1 * np.conj(F2))
        p1 = np.abs(F1)**2; p2 = np.abs(F2)**2
        for b in range(n_bins):
            mb = (r_idx == b)
            num_i[b] += cr[mb].sum(); den1_i[b] += p1[mb].sum(); den2_i[b] += p2[mb].sum()
            mz = mb & m_z20
            num_z[b] += cr[mz].sum(); den1_z[b] += p1[mz].sum(); den2_z[b] += p2[mz].sum()
        mid_b = (fr >= 0.04) & (fr <= 0.25)
        pw_sum += (0.5 * (p1 + p2))[mid_b & m_z20].mean()
        pm_sum += (0.5 * (p1 + p2))[mid_b & m_meas].mean()
    fsc_i = num_i / np.sqrt(np.maximum(den1_i * den2_i, 1e-18))
    fsc_z = num_z / np.sqrt(np.maximum(den1_z * den2_z, 1e-18))
    freqs_A = (np.arange(n_bins) + 0.5) / n_bins * (0.5 / apix)
    def cross(fsc, thr):
        for i in range(1, len(fsc)):
            if fsc[i] < thr:
                t = (fsc[i-1] - thr) / max(fsc[i-1] - fsc[i], 1e-9)
                f = freqs_A[i-1] + t * (freqs_A[i] - freqs_A[i-1])
                return float(1.0 / max(f, 1e-6))
        return float(1.0 / max(freqs_A[-1], 1e-6))
    return {
        "iso_0p5_A": round(cross(fsc_i, 0.5), 2),
        "iso_0p143_A": round(cross(fsc_i, 0.143), 2),
        "z20_0p5_A": round(cross(fsc_z, 0.5), 2),
        "z20_0p143_A": round(cross(fsc_z, 0.143), 2),
        "wedge_fsc_mid": round(float(fsc_z[4:20].mean()), 4),
        "P_wedge_over_P_meas": round(float(pw_sum / max(pm_sum, 1e-12)), 4),
    }

def norm_disp(im):
    p2, p98 = np.percentile(im, [2, 98])
    return np.clip((im - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)

def render_8z_plate(vol_mrc: Path, lbl_tif: Path, graph: dict, out_png: Path, title: str):
    with open(vol_mrc, "rb") as f:
        hdr = f.read(1024)
        nx, ny, nz, _ = struct.unpack("<4i", hdr[:16])
        nsymbt = struct.unpack("<i", hdr[92:96])[0]
    lbl = tifffile.imread(str(lbl_tif)) if lbl_tif.is_file() else None
    singles = [t for t in graph.get("tracks", []) if t.get("kind") == "singleFilament"]
    orig = {}
    for t in singles:
        o = t.get("scaleOrigin", "?")
        orig[o] = orig.get(o, 0) + 1
    zs = [int(round(nz * p)) for p in (0.12, 0.23, 0.34, 0.45, 0.56, 0.67, 0.78, 0.89)]
    colors = {"native": "#ff4d5a", "coarsePriorSplit": "#ffd166", "fineResidual": "#00f5d4"}
    fig, axes = plt.subplots(2, 4, figsize=(22, 11.4), dpi=135, facecolor="#0c1017")
    with open(vol_mrc, "rb") as f:
        for ax, zc in zip(axes.flat, zs):
            z0 = max(0, zc - 4); z1 = min(nz, zc + 5)
            f.seek(1024 + nsymbt + z0 * ny * nx * 4)
            sl = np.fromfile(f, dtype=np.float32, count=(z1 - z0) * ny * nx).reshape(z1 - z0, ny, nx).mean(0)
            ax.imshow(norm_disp(sl), cmap="gray", origin="lower")
            if lbl is not None:
                mem_sl = (lbl[max(0, zc - 4):min(nz, zc + 5)] == 1).any(axis=0)
                rgba = np.zeros((ny, nx, 4), dtype=np.float32)
                rgba[mem_sl] = [0.22, 0.65, 1.0, 0.40]
                ax.imshow(rgba, origin="lower")
            nh = 0
            for tr in singles:
                pts = np.asarray(tr.get("pointsVox", []), dtype=np.float32)
                if len(pts) < 2: continue
                m = np.abs(pts[:, 2] - zc) <= 12.0
                if m.sum() < 2: continue
                nh += 1
                col = colors.get(tr.get("scaleOrigin", "native"), "#ff4d5a")
                lw = 1.9 if tr.get("scaleOrigin") == "fineResidual" else 1.35
                idx = np.where(m)[0]
                for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                    if len(seg) >= 2:
                        ax.plot(pts[seg, 0], pts[seg, 1], color=col, lw=lw, alpha=0.92)
            ax.set_xlim(0, nx - 1); ax.set_ylim(0, ny - 1)
            ax.set_title(f"z={zc}/{nz} | {nh} segs", color="white", fontsize=10.5, fontweight="bold")
            ax.axis("off")
    fig.suptitle(f"{title} — singles={len(singles)} {orig} bridges={len(graph.get('bridges', []))}",
                 color="#ffd166", fontsize=13, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_png, dpi=135, facecolor="#0c1017")
    plt.close(fig)

def main():
    t0 = time.time()
    reuse = os.environ.get("TMV_REUSE_DEWEDGED", "0") == "1"
    wie_npz = D_DIR / f"{PREFIX}_7p63A_dewedged_wiener_q16.npz"
    prev_audit = json.loads((D_DIR / f"{NAME}_audit.json").read_text()) if (D_DIR / f"{NAME}_audit.json").is_file() else {}
    if reuse and wie_npz.is_file():
        print(f"[{NAME}] Fast reuse of existing dewedged Wiener from {wie_npz}", flush=True)
        v_wie, apix = load_q16(wie_npz)
        write_mrc(OUT_DIR / "tomograms_prod_s1_wiener.mrc", v_wie, apix)
        nz, ny, nx = v_wie.shape
        v_b4 = v_wie[:(nz//2)*2, :(ny//2)*2, :(nx//2)*2].reshape(nz//2, 2, ny//2, 2, nx//2, 2).mean(axis=(1, 3, 5)).astype(np.float32)
        write_mrc(OUT_DIR / "tomograms_prod_s1_bin4.mrc", v_b4, apix * 2.0)
        del v_b4
        xy_wie = v_wie[v_wie.shape[0]//2 - 3 : v_wie.shape[0]//2 + 4].mean(0)
        xz_wie = v_wie[:, v_wie.shape[1]//2 - 3 : v_wie.shape[1]//2 + 4, :].mean(1)
        xy_raw, xz_raw = xy_wie, xz_wie
        del v_wie
        wall_w = float(prev_audit.get("wedge_wall_s", 0.0))
        m_in = prev_audit.get("fsc_in", {"iso_0p143_A": 0.0, "z20_0p143_A": 0.0, "wedge_fsc_mid": 0.0, "P_wedge_over_P_meas": 0.0})
        m_out = prev_audit.get("fsc_out", {})
    else:
        ev_p = D_DIR / f"{PREFIX}_7p63A_even_q16.npz"
        od_p = D_DIR / f"{PREFIX}_7p63A_odd_q16.npz"
        tlt_p = D_DIR / "tilts.tlt"
        assert ev_p.is_file() and od_p.is_file() and tlt_p.is_file(), f"Missing input files in {D_DIR}"

        ev, apix = load_q16(ev_p)
        od, _ = load_q16(od_p)
        write_mrc(IN_DIR / "even.mrc", ev, apix)
        write_mrc(IN_DIR / "odd.mrc", od, apix)
        raw_avg = 0.5 * (ev + od)
        write_mrc(IN_DIR / "raw_avg.mrc", raw_avg, apix)
        shutil.copy2(tlt_p, IN_DIR / "tilts.tlt")
        m_in = compute_fsc(ev, od, apix)
        xy_raw = raw_avg[raw_avg.shape[0]//2 - 3 : raw_avg.shape[0]//2 + 4].mean(0)
        xz_raw = raw_avg[:, raw_avg.shape[1]//2 - 3 : raw_avg.shape[1]//2 + 4, :].mean(1)
        del ev, od, raw_avg
        print(f"[{NAME}] Unpacked {apix:.3f} A/px | INPUT FSC: {m_in}", flush=True)
        env = os.environ.copy()
        env.update({
            "TMV_D1_DATA": "tomograms",
            "TMV_D1_EVEN": str(IN_DIR / "even.mrc"),
            "TMV_D1_ODD": str(IN_DIR / "odd.mrc"),
            "TMV_D1_TLT": str(IN_DIR / "tilts.tlt"),
            "TMV_D1_MODE": "prod",
            "TMV_D1_SEEDS": "1",
            "TMV_D1_ADAPTIVE_STOP": "1",
            "TMV_D1_OMEGA": "2.0",
            "TMV_D1_DEEP_CONE": "0.5",
            "TMV_D1_CTF_DEFOCUS_UM": f"{DEFOCUS_UM:.3f}",
            "TMV_D1_CTF_PIXEL_A": f"{apix:.4f}",
            "TMV_D1_DISPLAY_BFACTOR": "150",
            "TMV_D1_SAVE_WIENER": "1",
            "TMV_D1_SAVE_HALVES": "1",
            "TMV_D1_OUT": str(OUT_DIR),
        })
        print(f"[{NAME}] Launching 3-level CUDA OctaWedge wedge_d1 (df={DEFOCUS_UM:.3f} um)...", flush=True)
        t_w = time.time()
        with open(OUT_DIR / "wedge_d1_stdout.log", "w") as lf:
            rc = subprocess.run([WEDGE_BIN], env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        wall_w = time.time() - t_w
        log_txt = (OUT_DIR / "wedge_d1_stdout.log").read_text()
        print(f"[{NAME}] wedge_d1 rc={rc} in {wall_w:.1f}s", flush=True)
        for ln in log_txt.splitlines():
            if any(k in ln for k in ("pyramid:", "adaptive_stop:", "truth_wiener:", "self_wiener")):
                print("  LOG:", ln, flush=True)
        if rc != 0:
            print(log_txt[-2000:], flush=True)
            sys.exit(rc)

        v_raw, _ = read_mrc(OUT_DIR / "tomograms_prod_s1.mrc")
        v_wie, _ = read_mrc(OUT_DIR / "tomograms_prod_s1_wiener.mrc")
        v_ev, _ = read_mrc(OUT_DIR / "tomograms_prod_s1_even.mrc")
        v_od, _ = read_mrc(OUT_DIR / "tomograms_prod_s1_odd.mrc")
        m_out = compute_fsc(v_ev, v_od, apix)
        del v_ev, v_od
        print(f"[{NAME}] DEWEDGED FSC: {m_out}", flush=True)

        # Save q16 outputs + logs + emitted pyramid manifest to Drive
        q16_save(D_DIR / f"{PREFIX}_7p63A_dewedged_rawHF_q16.npz", v_raw, apix)
        q16_save(D_DIR / f"{PREFIX}_7p63A_dewedged_wiener_q16.npz", v_wie, apix)
        shutil.copy2(OUT_DIR / "wedge_d1_stdout.log", D_DIR / "wedge_d1_stdout.log")
        if (OUT_DIR / "d1.jsonl").is_file():
            shutil.copy2(OUT_DIR / "d1.jsonl", D_DIR / "d1.jsonl")
        pyr_man = OUT_DIR / "tomograms_prod_s1.pyramid.json"
        if pyr_man.is_file():
            shutil.copy2(pyr_man, D_DIR / f"{NAME}_pyramid.json")
            pm = json.loads(pyr_man.read_text())
            print(f"[{NAME}] OctaWedge auto-emitted pyramid manifest: {len(pm.get('levels', []))} levels", flush=True)
            for lv in pm.get("levels", []):
                rel = lv.get("path")
                if not rel:
                    continue
                lp = OUT_DIR / rel
                if lp.is_file():
                    lv_v, lv_apix = read_mrc(lp)
                    q16_save(D_DIR / f"{PREFIX}_x{lv['relFactor']}_{lv['flavor']}_q16.npz", lv_v, lv_apix)
                    del lv_v

        xy_wie = v_wie[v_wie.shape[0]//2 - 3 : v_wie.shape[0]//2 + 4].mean(0)
        xz_wie = v_wie[:, v_wie.shape[1]//2 - 3 : v_wie.shape[1]//2 + 4, :].mean(1)
        del v_raw, v_wie

    # Run DEFAULT tmv autoseg on Dewedged Wiener (auto-discovers OctaWedge .pyramid.json if present!)
    lbl_out = OUT_DIR / f"{NAME}_wiener.labels.tif"
    cmd_seg = ["/usr/bin/time", "-v", TMV_BIN, "autoseg", str(OUT_DIR / "tomograms_prod_s1_wiener.mrc"),
               "--out", str(lbl_out), "--classes", "membrane,filament", "--pixel", f"{apix:.4f}"]
    if reuse and (OUT_DIR / "tomograms_prod_s1_bin4.mrc").is_file() and not (OUT_DIR / "tomograms_prod_s1.pyramid.json").is_file():
        cmd_seg += ["--pyramid-volumes", str(OUT_DIR / "tomograms_prod_s1_bin4.mrc")]
    if MEM_MODEL.is_file():
        cmd_seg += ["--membrane-model", str(MEM_MODEL)]
    t_s = time.time()
    rseg = subprocess.run(cmd_seg, capture_output=True, text=True)
    seg_s = time.time() - t_s
    peak_gb = 0.0
    for ln in rseg.stderr.splitlines():
        if "Maximum resident set size" in ln:
            try:
                peak_gb = round(int(ln.split(":")[-1].strip()) / (1024.0 * 1024.0), 2)
            except Exception:
                pass
    seg_info = {}
    tracks_p = Path(f"{lbl_out}.tracks.json")
    if not tracks_p.is_file():
        tracks_p = Path(str(lbl_out).replace(".labels.tif", ".tracks.json"))
    graph = json.load(open(tracks_p)) if tracks_p.is_file() else {}
    if rseg.returncode == 0:
        rep_json = json.loads(rseg.stdout) if rseg.stdout.strip().startswith("{") else {}
        singles = [t for t in graph.get("tracks", []) if t.get("kind") == "singleFilament"]
        origins = {}
        for t in singles:
            o = t.get("scaleOrigin", "unknown")
            origins[o] = origins.get(o, 0) + 1
        lens = [float(t.get("lengthNm", 0.0)) for t in singles]
        bridges = [b for b in graph.get("bridges", []) if b.get("kind") == "verifiedGap"]
        mem_vox = sum(int(c.get("voxels", 0)) for c in rep_json.get("classes", []) if c.get("morphologicalKind") == "membrane")
        seg_info = {
            "wall_s": round(seg_s, 1),
            "peak_rss_gb": peak_gb,
            "membrane_vox": mem_vox,
            "singles": len(singles),
            "origins": origins,
            "verified_bridges": len(bridges),
            "coarse_trunks": len(graph.get("coarseTrunks", [])),
            "med_len_nm": round(float(np.median(lens)), 1) if lens else 0.0,
            "max_len_nm": round(float(np.max(lens)), 1) if lens else 0.0,
            "total_len_nm": round(float(np.sum(lens)), 1) if lens else 0.0,
            "pyramid": rep_json.get("pyramid"),
        }
        if tracks_p.is_file():
            shutil.copy2(tracks_p, D_DIR / f"{NAME}_wiener.tracks.json")
        print(f"[{NAME}] AUTOSEG: {seg_info}", flush=True)
    else:
        print(f"[{NAME}] AUTOSEG failed: {rseg.stderr[-800:]}", flush=True)

    audit = {"name": NAME, "apix_a": apix, "defocus_um": DEFOCUS_UM, "wedge_wall_s": round(wall_w, 1),
             "fsc_in": m_in, "fsc_out": m_out, "autoseg": seg_info}
    (D_DIR / f"{NAME}_audit.json").write_text(json.dumps(audit, indent=2))

    # Render side-by-side Raw vs Dewedged + Segmentation QC plate!
    fig, axes = plt.subplots(2, 3, figsize=(21, 13), dpi=140, facecolor="#0c1017")
    axes[0, 0].imshow(norm_disp(xy_raw), cmap="gray", origin="lower")
    axes[0, 0].set_title(f"{NAME} Raw 3D-CTF WBP XY (Iso={m_in['iso_0p143_A']}A, Z20={m_in['z20_0p143_A']}A)", color="white", fontsize=10)
    axes[0, 1].imshow(norm_disp(xy_wie), cmap="gray", origin="lower")
    axes[0, 1].set_title(f"{NAME} 3-Lvl Dewedged Wiener XY (Iso={m_out.get('iso_0p143_A','?')}A, Z20={m_out.get('z20_0p143_A','?')}A)", color="white", fontsize=10)
    axes[0, 2].imshow(norm_disp(xy_wie), cmap="gray", origin="lower")
    if lbl_out.is_file():
        lbl = tifffile.imread(str(lbl_out))
        nz, ny, nx = lbl.shape
        zc = nz // 2
        mem_sl = (lbl[max(0, zc-12):min(nz, zc+13)] == 1).any(axis=0)
        rgba = np.zeros((ny, nx, 4), dtype=np.float32); rgba[mem_sl] = [0.22, 0.65, 1.0, 0.42]
        axes[0, 2].imshow(rgba, origin="lower")
        for tr in graph.get("tracks", []):
            if tr.get("kind") != "singleFilament": continue
            pts = np.asarray(tr.get("pointsVox", []), dtype=np.float32)
            if len(pts) >= 2 and abs(pts[:, 2].mean() - zc) <= 45:
                col = "#ffd166" if tr.get("scaleOrigin") == "coarsePriorSplit" else "#ff4d5a"
                axes[0, 2].plot(pts[:, 0], pts[:, 1], color=col, lw=1.3, alpha=0.9)
    axes[0, 2].set_title(f"Default 2-Lvl Pyramid AutoSeg: {seg_info.get('singles',0)} strands ({seg_info.get('origins',{})})", color="#ffd166", fontsize=10)
    axes[1, 0].imshow(norm_disp(xz_raw), cmap="gray", origin="lower", aspect="auto")
    axes[1, 0].set_title(f"Raw XZ (WedgeFSC={m_in['wedge_fsc_mid']:.3f}, P_w/P_m={m_in['P_wedge_over_P_meas']:.3f})", color="white", fontsize=10)
    axes[1, 1].imshow(norm_disp(xz_wie), cmap="gray", origin="lower", aspect="auto")
    axes[1, 1].set_title(f"Dewedged XZ (WedgeFSC={m_out.get('wedge_fsc_mid',0.0):.3f}, P_w/P_m={m_out.get('P_wedge_over_P_meas',0.0):.3f})", color="white", fontsize=10)
    axes[1, 2].imshow(norm_disp(xz_wie), cmap="gray", origin="lower", aspect="auto")
    if lbl_out.is_file():
        yc = ny // 2
        mem_xz = (lbl[:, max(0, yc-12):min(ny, yc+13), :] == 1).any(axis=1)
        act_xz = (lbl[:, max(0, yc-12):min(ny, yc+13), :] >= 2).any(axis=1)
        rgba_m = np.zeros((nz, nx, 4), dtype=np.float32); rgba_m[mem_xz] = [0.22, 0.65, 1.0, 0.45]
        rgba_a = np.zeros((nz, nx, 4), dtype=np.float32); rgba_a[act_xz] = [1.0, 0.3, 0.35, 0.65]
        axes[1, 2].imshow(rgba_m, origin="lower", aspect="auto")
        axes[1, 2].imshow(rgba_a, origin="lower", aspect="auto")
    axes[1, 2].set_title(f"Dewedged XZ + Membrane & F-actin (med={seg_info.get('med_len_nm',0)}nm)", color="#ffd166", fontsize=10)
    for ax in axes.flat: ax.axis("off")
    plt.tight_layout()
    qc_p = D_DIR / f"qc_{NAME}_dewedge_and_seg.png"
    plt.savefig(qc_p, dpi=140, facecolor="#0c1017")
    plt.close(fig)
    qc_8z = D_DIR / f"audit_8z_{NAME}_v3fix.png"
    render_8z_plate(OUT_DIR / "tomograms_prod_s1_wiener.mrc", lbl_out, graph, qc_8z, f"{NAME} v3fix (rss={peak_gb}GB)")
    print(f"=== [{NAME}] COMPLETE in {time.time()-t0:.1f}s -> {qc_p} & {qc_8z} ===", flush=True)

if __name__ == "__main__":
    main()
