#!/usr/bin/env python3
"""Colab L4 Comprehensive 6-Arm Controlled Ablation for True Multi-Volume 3-Scale
(bin4 + bin2 + bin1) OctaWedge -> AutoSeg Cascading Inheritance Pyramid on Nav42
Microvilli (exact camera-registered 390 x 390 x 195 nm ROI).

Arms:
  1.  arm1_bin1_raw_wbp                   (single-file 3.813 A/px Raw WBP)
  2.  arm2_bin4_dewedged                  (single-file 15.252 A/px matched ROI)
  3.  arm3_bin2_dewedged                  (single-file 7.626 A/px OctaWedge Wiener matched ROI)
  4a. arm4a_bin1_v2_wiener_single         (single-file 3.813 A/px OctaWedge v2 Wiener, box_bin only)
  4b. arm4b_bin1_v2_rawHF_single          (single-file 3.813 A/px OctaWedge v2 rawHF, box_bin only)
  5a. arm5a_bin1_wiener_multivol_3scale   (TRUE 3-volume bin4 + FULL uncropped bin2 + bin1 Wiener)
  5b. arm5b_bin1_rawHF_multivol_3scale    (TRUE 3-volume bin4 + FULL uncropped bin2 + bin1 rawHF)
  6a. arm6a_null_bin1_phase_rand          (3D phase-randomized bin1 null -> 0 FP)
  6b. arm6b_null_transplanted_prior       (REAL bin2 fed as companion to phase-rand bin1 -> G1-G6 REJECT!)
  6c. arm6c_null_wrong_offset_real        (REAL bin2 with wrong offset=0,0,0 fed to REAL bin1 -> G1-G6 REJECT!)
  6d. arm6d_null_coherent_3scale_noise    (Coherent 3-scale noise that PASSES G1-G6 -> downstream 0 FP!)
"""
import json, os, struct, subprocess, sys, time
from pathlib import Path
import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DRIVE_BASE = Path("/content/drive/MyDrive/cryoet_bench_results_20261206")
D_NAV42 = DRIVE_BASE / "nav42_highres_dewedge"
D_OUT = DRIVE_BASE / "bin2_microvilli_20261211" / "Nav42_6arm_multivol_ablation"
WORK = Path("/content/nav42_6arm_work")
TMV = os.environ.get("TMV_BIN", "/content/TifMrcView/src-tauri/target/release/tmv")
MEM_MODEL = DRIVE_BASE / "bin2_microvilli_20261211" / "Nav34_bin2" / "tmv-seg-m-v1.safetensors"

D_OUT.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

def load_q16(p):
    d = np.load(str(p), allow_pickle=False)
    apix = float(d["apix"][0])
    lo, hi = float(d["rng"][0]), float(d["rng"][1])
    vol = d["q"].astype(np.float32) * ((hi - lo) / 65535.0) + lo
    return vol, apix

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

def box_bin2(vol):
    nz, ny, nx = vol.shape
    nz2, ny2, nx2 = nz // 2, ny // 2, nx // 2
    v = vol[:nz2*2, :ny2*2, :nx2*2]
    return v.reshape(nz2, 2, ny2, 2, nx2, 2).mean(axis=(1, 3, 5)).astype(np.float32)

def make_phase_rand_null(vol, seed=20261211):
    rng = np.random.default_rng(seed)
    F = np.fft.rfftn(vol)
    amp = np.abs(F)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=F.shape).astype(np.float32)
    ph[0, 0, 0] = 0.0
    return np.fft.irfftn(amp * np.exp(1j * ph), s=vol.shape).astype(np.float32)

def norm_disp(im):
    p2, p98 = np.percentile(im, [2, 98])
    return np.clip((im - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)

def locate_tracks(out_lbl, mrc_path):
    for cand in [
        Path(f"{out_lbl}.tracks.json"),
        Path(str(out_lbl).replace(".labels.tif", ".tracks.json")),
        Path(f"{mrc_path}.tracks.json"),
    ]:
        if cand.is_file():
            return cand
    return None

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
    dz_tr = 24.0 if nz >= 400 else 12.0
    dz_sl = 6 if nz >= 400 else 4
    fig, axes = plt.subplots(2, 4, figsize=(22, 11.4), dpi=135, facecolor="#0c1017")
    with open(vol_mrc, "rb") as f:
        for ax, zc in zip(axes.flat, zs):
            z0 = max(0, zc - dz_sl); z1 = min(nz, zc + dz_sl + 1)
            f.seek(1024 + nsymbt + z0 * ny * nx * 4)
            sl = np.fromfile(f, dtype=np.float32, count=(z1 - z0) * ny * nx).reshape(z1 - z0, ny, nx).mean(0)
            ax.imshow(norm_disp(sl), cmap="gray", origin="lower")
            if lbl is not None:
                mem_sl = (lbl[z0:z1] == 1).any(axis=0)
                rgba = np.zeros((ny, nx, 4), dtype=np.float32)
                rgba[mem_sl] = [0.22, 0.65, 1.0, 0.40]
                ax.imshow(rgba, origin="lower")
            nh = 0
            for tr in singles:
                pts = np.asarray(tr.get("pointsVox", []), dtype=np.float32)
                if len(pts) < 2: continue
                m = np.abs(pts[:, 2] - zc) <= dz_tr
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
                 color="#00f5d4", fontsize=13, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_png, dpi=135, facecolor="#0c1017")
    plt.close(fig)

def run_arm(name, mrc_path, apix, extra_args=None):
    out_lbl = WORK / f"{name}.labels.tif"
    cmd = [
        "/usr/bin/time", "-v",
        TMV, "autoseg", str(mrc_path),
        "--out", str(out_lbl),
        "--classes", "membrane,filament",
        "--pixel", f"{apix:.4f}",
    ]
    if MEM_MODEL.is_file():
        cmd += ["--membrane-model", str(MEM_MODEL)]
    if extra_args:
        cmd += extra_args
    print(f"\n=== [{name}] Running: {' '.join(cmd)} ===", flush=True)
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if res.returncode != 0:
        print(f"[{name}] FAILED rc={res.returncode}\nSTDERR:\n{res.stderr[-2000:]}", flush=True)
        raise RuntimeError(f"{name} failed")
    peak_gb = 0.0
    for ln in res.stderr.splitlines():
        if "Maximum resident set size" in ln:
            try:
                peak_gb = round(int(ln.split(":")[-1].strip()) / (1024.0 * 1024.0), 2)
            except Exception:
                pass
    rep = json.loads(res.stdout)
    tracks_p = locate_tracks(out_lbl, mrc_path)
    graph = json.load(open(tracks_p)) if tracks_p else {}
    tracks = graph.get("tracks", [])
    singles = [t for t in tracks if t.get("kind") == "singleFilament"]
    unresolved = [t for t in tracks if t.get("kind") == "unresolvedBundle"]
    origins = {}
    disc = {}
    for t in singles:
        o = t.get("scaleOrigin", "unknown")
        origins[o] = origins.get(o, 0) + 1
        d = t.get("discovery", "none")
        disc[d] = disc.get(d, 0) + 1
    lens = [float(t.get("lengthNm", 0.0)) for t in singles]
    bridges = [b for b in graph.get("bridges", []) if b.get("kind") == "verifiedGap"]

    mem_vox = 0
    mem_comps = 0
    for c in rep.get("classes", []):
        if c.get("morphologicalKind") == "membrane" or c.get("name") in ("膜", "membrane"):
            mem_vox = int(c.get("voxels", 0))
            mem_comps = int(c.get("objects", c.get("components", 0)))

    prov_hist = {}
    prov_p = rep.get("membraneProvTif")
    if prov_p and Path(prov_p).is_file():
        pv = tifffile.imread(prov_p)
        vals, cnts = np.unique(pv, return_counts=True)
        prov_hist = {int(v): int(c) for v, c in zip(vals, cnts) if int(v) != 0}

    pyr = rep.get("pyramid") or {}
    pyr_acc = sum(1 for lv in pyr.get("levels", []) if lv.get("source") == "external")
    pyr_rej = len(pyr.get("rejected", []))
    dims_g = graph.get("dims") or [0, 0, 0]
    oob_pts = 0
    y_ext_fp = 0
    for t in singles:
        pts = np.asarray(t.get("pointsVox", []), dtype=np.float32)
        if len(pts) < 2: continue
        if dims_g[0] > 0:
            oob_pts += int(((pts[:, 0] < -0.5) | (pts[:, 0] > dims_g[0] - 0.5) |
                            (pts[:, 1] < -0.5) | (pts[:, 1] > dims_g[1] - 0.5) |
                            (pts[:, 2] < -0.5) | (pts[:, 2] > dims_g[2] - 0.5)).sum())
        if dims_g == [1024, 1024, 512]:
            xm, ym, _ = pts.mean(0)
            d = pts[-1] - pts[0]
            if xm < 600 and 280 < ym < 720 and abs(d[1] / (np.linalg.norm(d) + 1e-6)) > 0.75:
                y_ext_fp += 1
    summary = {
        "name": name,
        "apix_a": round(apix, 4),
        "wall_s": round(dt, 2),
        "peak_rss_gb": peak_gb,
        "membrane_vox": mem_vox,
        "membrane_vox_bin2_eq": round(mem_vox * (apix / 7.626) ** 3, 0),
        "membrane_comps": mem_comps,
        "membrane_prov_hist": prov_hist,
        "single_filaments": len(singles),
        "origins": origins,
        "discovery": disc,
        "coarse_trunks": len(graph.get("coarseTrunks", [])),
        "dropped_trunks": int(rep.get("droppedTrunks", 0)),
        "unresolved_bundles": len(unresolved),
        "verified_bridges": len(bridges),
        "oob_pts": oob_pts,
        "y_ext_fp": y_ext_fp,
        "median_len_nm": round(float(np.median(lens)), 1) if lens else 0.0,
        "max_len_nm": round(float(np.max(lens)), 1) if lens else 0.0,
        "total_len_nm": round(float(np.sum(lens)), 1) if lens else 0.0,
        "pyramid_mode": pyr.get("mode", "none"),
        "pyramid_accepted": pyr_acc,
        "pyramid_rejected": pyr_rej,
        "pyramid": pyr,
        "warnings": rep.get("warnings", []),
    }
    print(
        f"[{name}] {dt:.1f}s rss={peak_gb:.2f}GB | mem={mem_vox:,} (b2eq={summary['membrane_vox_bin2_eq']:,.0f}, prov={prov_hist}) | "
        f"singles={summary['single_filaments']} orig={origins} bridges={len(bridges)} oob={oob_pts} y_fp={y_ext_fp} | "
        f"med={summary['median_len_nm']}nm tot={summary['total_len_nm']}nm | "
        f"pyr={summary['pyramid_mode']} acc={pyr_acc} rej={pyr_rej}",
        flush=True,
    )
    if tracks_p:
        (D_OUT / f"{name}.tracks.json").write_text(tracks_p.read_text())
    return summary, out_lbl, graph, (Path(prov_p) if prov_p and Path(prov_p).is_file() else None)

def main():
    t_all = time.time()
    print(f"TMV={TMV} | MEM_MODEL={MEM_MODEL.is_file()}", flush=True)

    # 1. Stage volumes on fast local SSD /content/
    p_raw1 = WORK / "nav42_bin1_raw_wbp.mrc"
    ev, apix1 = load_q16(D_NAV42 / "nav42_3p81A" / "nav42_3p81A_even_q16.npz")
    od, _ = load_q16(D_NAV42 / "nav42_3p81A" / "nav42_3p81A_odd_q16.npz")
    raw1 = 0.5 * (ev + od)
    del ev, od
    write_mrc(p_raw1, raw1, apix1)
    xy_raw1 = raw1[244:256].mean(0)
    xz_raw1 = raw1[:, 506:518, :].mean(1)
    del raw1

    # Full uncropped bin2 OctaWedge Wiener (1536x1536x320 @ 7.626 A/px) + exact ROI + bin4 (768x768x160 @ 15.252 A/px)
    p_bin2_full = WORK / "nav42_bin2_dewedged_wiener_full.mrc"
    p_bin2_roi = WORK / "nav42_bin2_dewedged_wiener_roi.mrc"
    p_bin4_full = WORK / "nav42_bin4_dewedged_wiener_full.mrc"
    p_bin4_roi = WORK / "nav42_bin4_dewedged_wiener_roi.mrc"
    v7, apix2 = load_q16(D_NAV42 / "nav42_7p63A" / "nav42_7p63A_dewedged_wiener_q16.npz")
    write_mrc(p_bin2_full, v7, apix2)
    sub7 = v7[32:288, 768:1280, 256:768].copy()
    write_mrc(p_bin2_roi, sub7, apix2)
    xy_bin2 = sub7[122:128].mean(0)
    xz_bin2 = sub7[:, 253:259, :].mean(1)
    v15_full = box_bin2(v7)
    write_mrc(p_bin4_full, v15_full, apix2 * 2.0)
    sub15 = box_bin2(sub7)
    write_mrc(p_bin4_roi, sub15, apix2 * 2.0)
    xy_bin4 = sub15[61:65].mean(0)
    xz_bin4 = sub15[:, 126:130, :].mean(1)
    del v7, sub7, v15_full, sub15

    # bin1 OctaWedge v2 Wiener & rawHF
    p_v2w = WORK / "nav42_bin1_v2_wiener.mrc"
    v2w, _ = load_q16(D_NAV42 / "nav42_3p81A_v2_minloss" / "nav42_3p81A_v2_wiener_q16.npz")
    write_mrc(p_v2w, v2w, apix1)
    xy_v2w = v2w[244:256].mean(0)
    xz_v2w = v2w[:, 506:518, :].mean(1)

    # Null volumes (512x512x256 @ 3.813 A/px central crop, plus coherent 2x & 4x downsamples)
    p_null1 = WORK / "nav42_bin1_null_phase_rand.mrc"
    p_null2 = WORK / "nav42_bin2_null_coherent.mrc"
    p_null4 = WORK / "nav42_bin4_null_coherent.mrc"
    null1 = make_phase_rand_null(v2w[128:384, 256:768, 256:768], seed=20261211)
    write_mrc(p_null1, null1, apix1)
    null2 = box_bin2(null1)
    write_mrc(p_null2, null2, apix1 * 2.0)
    null4 = box_bin2(null2)
    write_mrc(p_null4, null4, apix1 * 4.0)
    del null1, null2, null4, v2w

    p_v2r = WORK / "nav42_bin1_v2_rawHF.mrc"
    v2r, _ = load_q16(D_NAV42 / "nav42_3p81A_v2_minloss" / "nav42_3p81A_v2_rawHF_q16.npz")
    write_mrc(p_v2r, v2r, apix1)
    xy_v2r = v2r[244:256].mean(0)
    xz_v2r = v2r[:, 506:518, :].mean(1)
    del v2r

    # 2. First verify `tmv pyramid-check` blind sub-ROI registration on REAL uncropped bin2 -> bin1!
    pchk = subprocess.run(
        [TMV, "pyramid-check", str(p_v2w), "--pixel", f"{apix1:.4f}",
         "--pyramid-volumes", str(p_bin2_full), "--pyramid-volumes", str(p_bin4_full)],
        capture_output=True, text=True,
    )
    print("\n=== tmv pyramid-check (REAL Nav42 bin1 vs FULL uncropped bin2+bin4) ===", flush=True)
    print(pchk.stdout[:3000], flush=True)
    if pchk.returncode != 0:
        print("STDERR:", pchk.stderr[-1500:], flush=True)

    # 3. Execute all 6 Arms (11 runs total)
    results = {}
    visual_arms = []

    s1, l1, g1, _ = run_arm("arm1_bin1_raw_wbp", p_raw1, apix1, ["--no-auto-pyramid-volumes"])
    results[s1["name"]] = s1
    visual_arms.append(("Arm 1: Raw bin1 WBP\n(Single-file 3.81A)", s1, l1, g1, None, xy_raw1, xz_raw1, apix1))

    s2, l2, g2, _ = run_arm("arm2_bin4_dewedged", p_bin4_roi, apix2 * 2.0, ["--no-auto-pyramid-volumes"])
    results[s2["name"]] = s2

    s3, l3, g3, _ = run_arm("arm3_bin2_dewedged", p_bin2_roi, apix2, ["--no-auto-pyramid-volumes"])
    results[s3["name"]] = s3
    visual_arms.append(("Arm 3: bin2 OctaWedge\n(Single-file 7.63A)", s3, l3, g3, None, xy_bin2, xz_bin2, apix2))

    s4a, l4a, g4a, _ = run_arm("arm4a_bin1_v2_wiener_single", p_v2w, apix1, ["--no-auto-pyramid-volumes"])
    results[s4a["name"]] = s4a
    visual_arms.append(("Arm 4a: bin1 Wiener\n(Single-file box_bin)", s4a, l4a, g4a, None, xy_v2w, xz_v2w, apix1))

    s4b, l4b, g4b, _ = run_arm("arm4b_bin1_v2_rawHF_single", p_v2r, apix1, ["--no-auto-pyramid-volumes"])
    results[s4b["name"]] = s4b

    # Arm 5a: TRUE 3-VOLUME PYRAMID (bin4 + FULL UNCROPPED bin2 + bin1 Wiener!)
    s5a, l5a, g5a, pv5a = run_arm(
        "arm5a_bin1_wiener_multivol_3scale", p_v2w, apix1,
        ["--pyramid-volumes", str(p_bin2_full), "--pyramid-volumes", str(p_bin4_full)],
    )
    results[s5a["name"]] = s5a
    visual_arms.append(("Arm 5a: bin1 Wiener\n(TRUE 3-Vol bin4+2+1!)", s5a, l5a, g5a, pv5a, xy_v2w, xz_v2w, apix1))

    # Arm 5b: TRUE 3-VOLUME PYRAMID on rawHF bin1!
    s5b, l5b, g5b, pv5b = run_arm(
        "arm5b_bin1_rawHF_multivol_3scale", p_v2r, apix1,
        ["--pyramid-volumes", str(p_bin2_full), "--pyramid-volumes", str(p_bin4_full)],
    )
    results[s5b["name"]] = s5b
    visual_arms.append(("Arm 5b: bin1 rawHF\n(TRUE 3-Vol bin4+2+1!)", s5b, l5b, g5b, pv5b, xy_v2r, xz_v2r, apix1))

    # Arm 6a/6b/6c/6d Null Controls!
    s6a, _, _, _ = run_arm("arm6a_null_bin1_phase_rand", p_null1, apix1, ["--no-auto-pyramid-volumes"])
    results[s6a["name"]] = s6a

    s6b, _, _, _ = run_arm(
        "arm6b_null_transplanted_prior", p_null1, apix1,
        ["--pyramid-volumes", str(p_bin2_roi)],
    )
    results[s6b["name"]] = s6b

    s6c, _, _, _ = run_arm(
        "arm6c_null_wrong_offset_real", p_v2w, apix1,
        ["--pyramid-volumes", f"{p_bin2_full}@0,0,0"],
    )
    results[s6c["name"]] = s6c

    s6d, _, _, _ = run_arm(
        "arm6d_null_coherent_3scale_noise", p_null1, apix1,
        ["--pyramid-volumes", str(p_null2), "--pyramid-volumes", str(p_null4)],
    )
    results[s6d["name"]] = s6d

    # Arm 7: FULL uncropped 1536x1536x320 Nav42_bin2 + FULL bin4 (streamed tiled 11.5/9.5A!)
    s7, l7, g7, _ = run_arm(
        "arm7_nav42_bin2_full_multivol", p_bin2_full, apix2,
        ["--pyramid-volumes", str(p_bin4_full)],
    )
    results[s7["name"]] = s7

    (D_OUT / "nav42_6arm_ablation_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    # Permanent 8-Depth Multi-Z Audit Plates (never rely on a single mid-Z slab!)
    render_8z_plate(p_bin2_roi, l3, g3, D_OUT / "audit_8z_arm3_bin2_v3fix.png", f"Arm 3 Nav42 bin2 ROI (rss={s3['peak_rss_gb']}GB)")
    render_8z_plate(p_v2w, l5a, g5a, D_OUT / "audit_8z_arm5a_bin1_wiener_v3fix.png", f"Arm 5a Nav42 bin1 Wiener 3-Vol (rss={s5a['peak_rss_gb']}GB)")
    render_8z_plate(p_v2r, l5b, g5b, D_OUT / "audit_8z_arm5b_bin1_rawHF_v3fix.png", f"Arm 5b Nav42 bin1 rawHF 3-Vol (rss={s5b['peak_rss_gb']}GB)")
    render_8z_plate(p_bin2_full, l7, g7, D_OUT / "audit_8z_arm7_nav42_bin2_full_v3fix.png", f"Arm 7 Nav42 FULL bin2 (rss={s7['peak_rss_gb']}GB)")

    # 4. Render Primary 5-Column Visual QC Plate (Arm 1, Arm 3, Arm 4a, Arm 5a, Arm 5b)
    # Row 0: XY Grayscale | Row 1: XY Membrane (Provenance-colored!) + F-actin | Row 2: XZ Cross-section + Overlay
    ncol = len(visual_arms)
    fig, axes = plt.subplots(3, ncol, figsize=(5.2 * ncol, 15.5), dpi=145, facecolor="#0c1017")
    origin_colors = {
        "native": "#ff4d5a",
        "coarsePriorSplit": "#ffd166",
        "fineResidual": "#00f5d4",
    }
    for ci, (title, s, lbl_p, gr, prov_p, xy, xz, apix) in enumerate(visual_arms):
        lbl = tifffile.imread(str(lbl_p))
        pv = tifffile.imread(str(prov_p)) if prov_p and prov_p.is_file() else None
        nz, ny, nx = lbl.shape
        zc, yc = nz // 2, ny // 2
        dz_slab = max(2, int(round(100.0 / apix)))
        dy_slab = dz_slab

        # Row 0: grayscale XY
        axes[0, ci].imshow(norm_disp(xy), cmap="gray", origin="lower")
        axes[0, ci].set_title(title, color="white", fontsize=10, fontweight="bold")

        # Row 1: XY overlay (blue=verified/refined membrane, magenta=CoarseOnly Z-cap, tracks color-coded)
        axes[1, ci].imshow(norm_disp(xy), cmap="gray", origin="lower")
        rgba = np.zeros((ny, nx, 4), dtype=np.float32)
        if pv is not None:
            sl_p = pv[max(0, zc - dz_slab):min(nz, zc + dz_slab)]
            ver = ((sl_p == 1) | (sl_p == 2) | (sl_p == 3)).any(axis=0)
            co = (sl_p == 4).any(axis=0) & (~ver)
            rgba[ver] = [0.22, 0.65, 1.0, 0.42]
            rgba[co] = [0.95, 0.35, 0.95, 0.55]
        else:
            mem_sl = (lbl[max(0, zc - dz_slab):min(nz, zc + dz_slab)] == 1).any(axis=0)
            rgba[mem_sl] = [0.22, 0.65, 1.0, 0.42]
        axes[1, ci].imshow(rgba, origin="lower")

        dz_tr = 300.0 / apix
        for tr in gr.get("tracks", []):
            if tr.get("kind") != "singleFilament":
                continue
            pts = np.asarray(tr.get("pointsVox", []), dtype=np.float32)
            if len(pts) >= 2 and abs(pts[:, 2].mean() - zc) <= dz_tr:
                col = origin_colors.get(tr.get("scaleOrigin", "native"), "#ff4d5a")
                lw = 2.0 if tr.get("scaleOrigin") == "fineResidual" else 1.35
                axes[1, ci].plot(pts[:, 0], pts[:, 1], color=col, lw=lw, alpha=0.92)
        axes[1, ci].set_xlim(0, nx - 1)
        axes[1, ci].set_ylim(0, ny - 1)
        orig = s["origins"]
        axes[1, ci].set_title(
            f"Mem={s['membrane_vox_bin2_eq']/1e6:.2f}M(b2eq) | Fil={s['single_filaments']} "
            f"(N={orig.get('native',0)},S={orig.get('coarsePriorSplit',0)},F={orig.get('fineResidual',0)})\n"
            f"med={s['median_len_nm']}nm | tot={s['total_len_nm']/1e3:.1f}um",
            color="#e2e8f0", fontsize=9.0,
        )

        # Row 2: XZ cross-section + membrane (blue=verified, magenta=CoarseOnly Z-cap) + actin
        axes[2, ci].imshow(norm_disp(xz), cmap="gray", origin="lower", aspect="auto")
        rgba_xz = np.zeros((nz, nx, 4), dtype=np.float32)
        if pv is not None:
            sl_x = pv[:, max(0, yc - dy_slab):min(ny, yc + dy_slab), :]
            ver_x = ((sl_x == 1) | (sl_x == 2) | (sl_x == 3)).any(axis=1)
            co_x = (sl_x == 4).any(axis=1) & (~ver_x)
            rgba_xz[ver_x] = [0.22, 0.65, 1.0, 0.46]
            rgba_xz[co_x] = [0.95, 0.35, 0.95, 0.65]
        else:
            mem_xz = (lbl[:, max(0, yc - dy_slab):min(ny, yc + dy_slab), :] == 1).any(axis=1)
            rgba_xz[mem_xz] = [0.22, 0.65, 1.0, 0.46]
        axes[2, ci].imshow(rgba_xz, origin="lower", aspect="auto")
        act_xz = (lbl[:, max(0, yc - dy_slab):min(ny, yc + dy_slab), :] >= 2).any(axis=1)
        rgba_a = np.zeros((nz, nx, 4), dtype=np.float32)
        rgba_a[act_xz] = [1.0, 0.30, 0.35, 0.65]
        axes[2, ci].imshow(rgba_a, origin="lower", aspect="auto")
        axes[2, ci].set_title(
            f"XZ y={yc} | CoarseOnly={s['membrane_prov_hist'].get(4, 0):,} vox | PyrAcc={s['pyramid_accepted']}",
            color="#cbd5e1", fontsize=9.0,
        )

    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(
        f"Nav42 6-Arm Controlled Ablation (390×390×195 nm) — Null FPs (Fil/Mem): 6a={s6a['single_filaments']}/{s6a['membrane_vox']}, "
        f"6b(Transplant)={s6b['single_filaments']}/{s6b['membrane_vox']}(acc={s6b['pyramid_accepted']}), "
        f"6c(WrongOff) acc={s6c['pyramid_accepted']}, 6d(Coherent3Scale)={s6d['single_filaments']}/{s6d['membrane_vox']}(acc={s6d['pyramid_accepted']})",
        color="white", fontsize=11.0, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    qc_main = D_OUT / "qc_nav42_6arm_multivol_ablation.png"
    plt.savefig(qc_main, dpi=145, facecolor="#0c1017")
    plt.close(fig)

    # 5. Render Zoomed 130x130 nm Cleft & F-Actin Bundle Comparison (Arm 3 vs Arm 4a vs Arm 5a vs Arm 5b)
    fig2, axes2 = plt.subplots(2, 4, figsize=(20, 10), dpi=150, facecolor="#0c1017")
    zoom_arms = [visual_arms[1], visual_arms[2], visual_arms[3], visual_arms[4]]
    for ci, (title, s, lbl_p, gr, prov_p, xy, xz, apix) in enumerate(zoom_arms):
        lbl = tifffile.imread(str(lbl_p))
        pv = tifffile.imread(str(prov_p)) if prov_p and prov_p.is_file() else None
        nz, ny, nx = lbl.shape
        zc = nz // 2
        # Central-lower microvilli bundle crop (exact matched physical box [25%..75%] x [15%..65%])
        x0, x1 = int(nx * 0.25), int(nx * 0.75)
        y0, y1 = int(ny * 0.15), int(ny * 0.65)
        dz_slab = max(2, int(round(80.0 / apix)))

        axes2[0, ci].imshow(norm_disp(xy[y0:y1, x0:x1]), cmap="gray", origin="lower")
        axes2[0, ci].set_title(title, color="white", fontsize=10, fontweight="bold")
        axes2[1, ci].imshow(norm_disp(xy[y0:y1, x0:x1]), cmap="gray", origin="lower")
        rgba = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.float32)
        if pv is not None:
            sl_p = pv[max(0, zc - dz_slab):min(nz, zc + dz_slab), y0:y1, x0:x1]
            ver = ((sl_p == 1) | (sl_p == 2) | (sl_p == 3)).any(axis=0)
            co = (sl_p == 4).any(axis=0) & (~ver)
            rgba[ver] = [0.22, 0.65, 1.0, 0.45]
            rgba[co] = [0.95, 0.35, 0.95, 0.60]
        else:
            mem_sl = (lbl[max(0, zc - dz_slab):min(nz, zc + dz_slab), y0:y1, x0:x1] == 1).any(axis=0)
            rgba[mem_sl] = [0.22, 0.65, 1.0, 0.45]
        axes2[1, ci].imshow(rgba, origin="lower")
        dz_tr = 250.0 / apix
        for tr in gr.get("tracks", []):
            if tr.get("kind") != "singleFilament":
                continue
            pts = np.asarray(tr.get("pointsVox", []), dtype=np.float32)
            if len(pts) >= 2 and abs(pts[:, 2].mean() - zc) <= dz_tr:
                col = origin_colors.get(tr.get("scaleOrigin", "native"), "#ff4d5a")
                axes2[1, ci].plot(pts[:, 0] - x0, pts[:, 1] - y0, color=col, lw=1.6, alpha=0.95)
        axes2[1, ci].set_xlim(0, x1 - x0)
        axes2[1, ci].set_ylim(0, y1 - y0)
        axes2[1, ci].set_title(f"195×195 nm Zoom | Singles={s['single_filaments']}", color="#ffd166", fontsize=9.5)
    for ax in axes2.flat:
        ax.axis("off")
    plt.tight_layout()
    qc_zoom = D_OUT / "qc_nav42_6arm_zoom_cleft_actin.png"
    plt.savefig(qc_zoom, dpi=150, facecolor="#0c1017")
    plt.close(fig2)

    print(f"\n=== ALL 6 ARMS (11 RUNS) COMPLETE in {time.time()-t_all:.1f}s ===", flush=True)
    print(f"QC Main: {qc_main}", flush=True)
    print(f"QC Zoom: {qc_zoom}", flush=True)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "warnings"} for k, v in results.items()}, indent=2), flush=True)

if __name__ == "__main__":
    main()
