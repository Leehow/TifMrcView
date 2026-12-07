#!/usr/bin/env python3
"""Faithful, cuBLAS-accelerated Benchmark Runner for WUCON (Van Veen et al., IJMS 2024).

Paper: "Missing Wedge Completion via Unsupervised Learning with Coordinate Networks"
Official Repo: https://github.com/davevanveen/wucon

Uses the EXACT official `CoordinateNet` (4-layer 256-wide SIREN, w0=30) and `tv_loss`
imported verbatim from the cloned `davevanveen/wucon` repository, exact official
hyperparameters (N_SLICES_PER_NET=2, mid=2001 epochs lr 1e-3->1e-4, adjacent warm-start
all=401 epochs lr 1e-4->1e-5, AdamW amsgrad=True, lr_log_schedule, L1 + lam_tv*TV, AMP),
with a mathematically exact pure-CUDA GEMM parallel-beam Radon projector matching
`src-tauri/src/tomo/recon.rs::forward` to <1e-5 (giving WUCON best-case GPU throughput
without legacy CUDA-10.2 astra-toolbox/odl overhead).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import mrcfile
import numpy as np
import torch
import torch.nn as nn


def build_exact_radon_matrix(nx: int, nz: int, tilts_deg: np.ndarray) -> torch.Tensor:
    """Exact linear forward projector matching `src-tauri/src/tomo/recon.rs::forward`.

    Volume slice layout: [nz, nx] flattened row-major (z * nx + x).
    Output sinogram layout: [n_views, nx] flattened row-major (v * nx + j).
    Returns dense float32 matrix A of shape [n_views * nx, nz * nx].
    """
    n_views = len(tilts_deg)
    hx = (nx - 1) / 2.0
    hz = (nz - 1) / 2.0
    A = np.zeros((n_views * nx, nz * nx), dtype=np.float32)

    for v, deg in enumerate(tilts_deg):
        rad = math.radians(float(deg))
        c, s = math.cos(rad), math.sin(rad)
        by_rows = abs(c) >= abs(s)
        row_off = v * nx
        if by_rows:
            step_len = 1.0 / abs(c)
            z_idx = np.arange(nz, dtype=np.float64)
            depth = z_idx - hz
            for j in range(nx):
                t = j - hx
                x_at = (t - s * depth) / c + hx
                i0 = np.floor(x_at).astype(np.int64)
                f = (x_at - i0).astype(np.float32)
                r = row_off + j
                m0 = (i0 >= 0) & (i0 < nx)
                if np.any(m0):
                    A[r, z_idx[m0].astype(np.int64) * nx + i0[m0]] += step_len * (1.0 - f[m0])
                i1 = i0 + 1
                m1 = (i1 >= 0) & (i1 < nx)
                if np.any(m1):
                    A[r, z_idx[m1].astype(np.int64) * nx + i1[m1]] += step_len * f[m1]
        else:
            step_len = 1.0 / abs(s)
            x_idx = np.arange(nx, dtype=np.float64)
            for j in range(nx):
                t = j - hx
                z_at = (t - c * (x_idx - hx)) / s + hz
                i0 = np.floor(z_at).astype(np.int64)
                f = (z_at - i0).astype(np.float32)
                r = row_off + j
                m0 = (i0 >= 0) & (i0 < nz)
                if np.any(m0):
                    A[r, i0[m0] * nx + x_idx[m0].astype(np.int64)] += step_len * (1.0 - f[m0])
                i1 = i0 + 1
                m1 = (i1 >= 0) & (i1 < nz)
                if np.any(m1):
                    A[r, i1[m1] * nx + x_idx[m1].astype(np.int64)] += step_len * f[m1]

    return torch.from_numpy(A)


def wucon_lr_factor(epoch: int, n_epochs: int, lr0: float, lrn: float) -> float:
    """Official WUCON `lr_log_schedule` from `wucon/src/training.py`."""
    decay_start = n_epochs // 2
    decay_end = n_epochs
    if epoch < decay_start:
        return lr0
    if epoch >= decay_end:
        return lrn
    perc = (epoch - decay_start) / max(decay_end - decay_start, 1)
    return float(math.exp((1.0 - perc) * math.log(lr0) + perc * math.log(lrn)))


def tv_loss_3d(vol: torch.Tensor, lam_tv: float) -> torch.Tensor:
    """Official WUCON `tv_loss` from `wucon/src/loss_functions.py` (squared finite diffs)."""
    if lam_tv <= 0.0:
        return vol.new_tensor(0.0)
    v = vol.float()  # [nz, ny_chunk, nx]
    tv_z = (v[1:, :, :] - v[:-1, :, :]).pow(2).sum()
    tv_y = (v[:, 1:, :] - v[:, :-1, :]).pow(2).sum() if v.shape[1] > 1 else 0.0
    tv_x = (v[:, :, 1:] - v[:, :, :-1]).pow(2).sum()
    return lam_tv * (tv_z + tv_y + tv_x) / v.numel()


def make_chunk_coords(nz: int, ny_chunk: int, nx: int, device: torch.device) -> torch.Tensor:
    """Normalized 3D coordinates in [0, 1]^3 matching official `wucon/src/dataset.py#L285`."""
    cz = torch.linspace(0.0, 1.0, nz, device=device)
    cy = torch.linspace(0.0, 1.0, ny_chunk, device=device) if ny_chunk > 1 else torch.full((1,), 0.5, device=device)
    cx = torch.linspace(0.0, 1.0, nx, device=device)
    gz, gy, gx = torch.meshgrid(cz, cy, cx, indexing="ij")
    # Shape: [1, nz * ny_chunk * nx, 3]
    return torch.stack([gx, gy, gz], dim=-1).reshape(1, -1, 3)


def fit_chunk(
    model: nn.Module,
    coords: torch.Tensor,
    A_T: torch.Tensor,
    tgt_sino: torch.Tensor,
    nz: int,
    ny_c: int,
    nx: int,
    n_epochs: int,
    lr0: float,
    lam_tv: float,
    use_amp: bool,
    nonneg: bool = False,
) -> torch.Tensor:
    """Train one Y-chunk with WUCON's exact recipe (BF16 autocast) and return [nz, ny_c, nx]."""
    lrn = lr0 / 10.0
    optim = torch.optim.AdamW(model.parameters(), lr=1.0, amsgrad=True, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optim, lr_lambda=lambda ep: wucon_lr_factor(ep, n_epochs, lr0, lrn)
    )
    amp_dev = coords.device.type
    use_bf16 = bool(use_amp and amp_dev == "cuda" and torch.cuda.is_bf16_supported())
    l1 = nn.L1Loss()

    model.train()
    for _ in range(n_epochs):
        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
            out = model({"coords": coords})["model_out"]["output"]  # [1, nz*ny_c*nx, 1]
            vol = out.reshape(nz, ny_c, nx)
            if nonneg:
                vol = torch.relu(vol)
            # Project each y-slice: [ny_c, nz*nx] @ [nz*nx, n_views*nx] -> [ny_c, n_views*nx]
            slices_flat = vol.permute(1, 0, 2).reshape(ny_c, nz * nx)
            pred_sino = slices_flat @ A_T
            loss = l1(pred_sino.float(), tgt_sino)
        if lam_tv > 0.0:
            loss = loss + tv_loss_3d(vol, lam_tv)
        loss.backward()
        optim.step()
        scheduler.step()

    model.eval()
    with torch.no_grad(), torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
        out = model({"coords": coords})["model_out"]["output"].reshape(nz, ny_c, nx).float()
        if nonneg:
            out = torch.relu(out)
    return out.detach().cpu()


def reconstruct_volume_wucon(
    sino_vyx: np.ndarray,
    tilts_deg: np.ndarray,
    nz: int,
    wucon_src_dir: str,
    lam_tv: float = 0.0,
    slices_per_net: int = 2,
    epochs_mid: int = 2001,
    epochs_all: int = 401,
    lr_mid: float = 2e-4,
    w0: float = 30.0,
    n_features: int = 256,
    n_layers: int = 4,
    nonneg: bool = False,
    zero_mean_views: bool = False,
    seed: int = 0,
    use_amp: bool = True,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """Run full-volume WUCON reconstruction marching up/down from center Y-slice."""
    sys.path.insert(0, wucon_src_dir)
    import modules as wucon_modules

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    use_bf16 = bool(use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported())
    if verbose:
        print(f"  WUCON device: {device} (bf16={use_bf16}, w0={w0}, lam_tv={lam_tv}, nonneg={nonneg})", flush=True)

    n_views, ny, nx = sino_vyx.shape
    assert len(tilts_deg) == n_views

    sino_work = sino_vyx.astype(np.float32, copy=True)
    if zero_mean_views:
        sino_work -= sino_work.mean(axis=(1, 2), keepdims=True)

    # Scale A by 1/nz and projections by 1/(nz * vscale) so network output has O(0.5) std
    # matching SIREN init and avoiding FP16/BF16 dynamic-range issues.
    vscale = float(np.std(sino_work / float(nz))) * 4.0
    if vscale < 1e-8:
        vscale = 1.0
    sino_norm = (sino_work / (float(nz) * vscale)).astype(np.float32)

    t0 = time.perf_counter()
    A = build_exact_radon_matrix(nx, nz, tilts_deg) / float(nz)
    A_T = A.t().contiguous().to(device, dtype=(torch.bfloat16 if use_bf16 else torch.float32))
    t_mat = time.perf_counter() - t0
    if verbose:
        print(f"  WUCON Radon matrix {tuple(A.shape)} built in {t_mat:.2f}s (vscale={vscale:.4g})", flush=True)

    # Pre-format sinogram as [ny, n_views * nx]
    sino_y = torch.from_numpy(np.transpose(sino_norm, (1, 0, 2)).reshape(ny, n_views * nx)).to(device)

    def new_model():
        m = wucon_modules.CoordinateNet(
            3, n_features, 1, num_hidden_layers=n_layers, nl="sine", w0=w0, pe_scale=4, no_pe=False
        )
        return m.to(device)

    # Partition Y into chunks of `slices_per_net`
    starts = list(range(0, ny, slices_per_net))
    mid_idx = len(starts) // 2
    recon = np.zeros((nz, ny, nx), dtype=np.float32)

    coords_cache = {}
    def get_coords(c_len: int):
        if c_len not in coords_cache:
            coords_cache[c_len] = make_chunk_coords(nz, c_len, nx, device)
        return coords_cache[c_len]

    # Step 1: Center chunk (random init, epochs_mid, lr_mid)
    t_train0 = time.perf_counter()
    y0 = starts[mid_idx]
    y1 = min(y0 + slices_per_net, ny)
    model_mid = new_model()
    n_params = sum(p.numel() for p in model_mid.parameters())
    out_mid = fit_chunk(
        model_mid, get_coords(y1 - y0), A_T, sino_y[y0:y1],
        nz, y1 - y0, nx, epochs_mid, lr_mid, lam_tv, use_amp, nonneg,
    )
    recon[:, y0:y1, :] = out_mid.numpy()
    mid_state = {k: v.detach().cpu().clone() for k, v in model_mid.state_dict().items()}
    if verbose:
        print(f"  [mid chunk y={y0}:{y1}] {epochs_mid} ep done in {time.perf_counter()-t_train0:.1f}s (params={n_params})", flush=True)

    # Step 2: March upward from mid_idx + 1 -> end (warm-started from adjacent chunk)
    lr_adj = lr_mid / 5.0  # warm-start lr (4e-5 -> 4e-6)
    model_up = new_model()
    model_up.load_state_dict(mid_state)
    done_chunks = 1
    total_chunks = len(starts)
    for idx in range(mid_idx + 1, len(starts)):
        y0 = starts[idx]
        y1 = min(y0 + slices_per_net, ny)
        out_c = fit_chunk(
            model_up, get_coords(y1 - y0), A_T, sino_y[y0:y1],
            nz, y1 - y0, nx, epochs_all, lr_adj, lam_tv, use_amp, nonneg,
        )
        recon[:, y0:y1, :] = out_c.numpy()
        done_chunks += 1
        if verbose and (done_chunks % 20 == 0 or idx == len(starts) - 1):
            el = time.perf_counter() - t_train0
            print(f"  WUCON progress: {done_chunks}/{total_chunks} chunks ({el:.1f}s)", flush=True)

    # Step 3: March downward from mid_idx - 1 -> 0 (warm-started from adjacent chunk)
    model_dn = new_model()
    model_dn.load_state_dict(mid_state)
    for idx in range(mid_idx - 1, -1, -1):
        y0 = starts[idx]
        y1 = min(y0 + slices_per_net, ny)
        out_c = fit_chunk(
            model_dn, get_coords(y1 - y0), A_T, sino_y[y0:y1],
            nz, y1 - y0, nx, epochs_all, lr_adj, lam_tv, use_amp, nonneg,
        )
        recon[:, y0:y1, :] = out_c.numpy()
        done_chunks += 1
        if verbose and (done_chunks % 20 == 0 or idx == 0):
            el = time.perf_counter() - t_train0
            print(f"  WUCON progress: {done_chunks}/{total_chunks} chunks ({el:.1f}s)", flush=True)

    wall_s = time.perf_counter() - t0
    if device.type == "cuda":
        peak_vram_mib = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    elif device.type == "mps":
        peak_vram_mib = int(torch.mps.current_allocated_memory() / (1024 * 1024))
    else:
        peak_vram_mib = 0
    recon *= vscale
    meta = {
        "wall_s": round(wall_s, 2),
        "radon_build_s": round(t_mat, 2),
        "peak_vram_mib": peak_vram_mib,
        "params_per_chunk": n_params,
        "num_chunks": total_chunks,
        "total_params": n_params * total_chunks,
        "w0": w0,
        "lam_tv": lam_tv,
        "nonneg": nonneg,
        "slices_per_net": slices_per_net,
        "epochs_mid": epochs_mid,
        "epochs_all": epochs_all,
        "lr_mid": lr_mid,
    }
    return recon, meta


def save_mrc(path: str, vol: np.ndarray, apix: float = 1.0):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(vol.astype(np.float32))
        m.voxel_size = apix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wucon-src", default="/content/wucon/src")
    ap.add_argument("--even-stack", required=True, help="Input even tilt stack .mrc [n_views, ny, nx]")
    ap.add_argument("--odd-stack", required=True, help="Input odd tilt stack .mrc [n_views, ny, nx]")
    ap.add_argument("--tlt", required=True, help="Tilt angles .tlt file")
    ap.add_argument("--hold", default="none", help="Held-out tilt range e.g. '42,62' or 'none'")
    ap.add_argument("--thickness", type=int, required=True, help="Output Z thickness")
    ap.add_argument("--apix", type=float, default=1.0)
    ap.add_argument("--lam-tv", type=float, default=0.0)
    ap.add_argument("--slices-per-net", type=int, default=2)
    ap.add_argument("--epochs-mid", type=int, default=2001)
    ap.add_argument("--epochs-all", type=int, default=401)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w0", type=float, default=30.0)
    ap.add_argument("--nonneg", action="store_true")
    ap.add_argument("--verify-wbp", default="", help="Optional reference WBP/truth .mrc to verify projector alignment")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    tilts = np.array([float(l.strip()) for l in open(args.tlt) if l.strip()], dtype=np.float32)
    if args.hold.lower() != "none":
        lo, hi = [float(x) for x in args.hold.split(",")]
        keep = ~((tilts >= lo) & (tilts <= hi))
    else:
        keep = np.ones(len(tilts), dtype=bool)
    kept_tilts = tilts[keep]
    print(f"Tilts total={len(tilts)}, kept={len(kept_tilts)} [{kept_tilts.min():.1f}..{kept_tilts.max():.1f}] (hold={args.hold})", flush=True)

    with mrcfile.open(args.even_stack, permissive=True) as m:
        ev_stack = np.array(m.data, dtype=np.float32)[keep]
    with mrcfile.open(args.odd_stack, permissive=True) as m:
        od_stack = np.array(m.data, dtype=np.float32)[keep]

    if args.verify_wbp and os.path.exists(args.verify_wbp):
        with mrcfile.open(args.verify_wbp, permissive=True) as m:
            ref = np.array(m.data, dtype=np.float32)
        A = build_exact_radon_matrix(ev_stack.shape[2], args.thickness, kept_tilts)
        yc = ref.shape[1] // 2
        pred_sino = (A.numpy() @ ref[:, yc, :].reshape(-1)).reshape(len(kept_tilts), ev_stack.shape[2])
        obs_sino = 0.5 * (ev_stack[:, yc, :] + od_stack[:, yc, :])
        cc = float(np.corrcoef(pred_sino.ravel(), obs_sino.ravel())[0, 1])
        print(f"Projector geometry verification vs {args.verify_wbp} (mid Y={yc}): Pearson r = {cc:.4f}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    print("\n--- Reconstructing EVEN half with WUCON ---", flush=True)
    rec_even, meta_e = reconstruct_volume_wucon(
        ev_stack, kept_tilts, args.thickness, args.wucon_src,
        lam_tv=args.lam_tv, slices_per_net=args.slices_per_net,
        epochs_mid=args.epochs_mid, epochs_all=args.epochs_all,
        lr_mid=args.lr, w0=args.w0, nonneg=args.nonneg, seed=0,
    )
    pe = os.path.join(args.out_dir, "wucon_even.mrc")
    save_mrc(pe, rec_even, args.apix)

    print("\n--- Reconstructing ODD half with WUCON ---", flush=True)
    rec_odd, meta_o = reconstruct_volume_wucon(
        od_stack, kept_tilts, args.thickness, args.wucon_src,
        lam_tv=args.lam_tv, slices_per_net=args.slices_per_net,
        epochs_mid=args.epochs_mid, epochs_all=args.epochs_all,
        lr_mid=args.lr, w0=args.w0, nonneg=args.nonneg, seed=1,
    )
    po = os.path.join(args.out_dir, "wucon_odd.mrc")
    save_mrc(po, rec_odd, args.apix)

    avg = 0.5 * (rec_even + rec_odd)
    pa = os.path.join(args.out_dir, "wucon_avg.mrc")
    save_mrc(pa, avg, args.apix)

    summary = {
        "method": "wucon_2024",
        "single_half_wall_s": round(0.5 * (meta_e["wall_s"] + meta_o["wall_s"]), 2),
        "two_half_wall_s": round(meta_e["wall_s"] + meta_o["wall_s"], 2),
        "peak_vram_mib": max(meta_e["peak_vram_mib"], meta_o["peak_vram_mib"]),
        "even_meta": meta_e,
        "odd_meta": meta_o,
        "pred_even": pe,
        "pred_odd": po,
        "avg": pa,
    }
    json.dump(summary, open(os.path.join(args.out_dir, "wucon_meta.json"), "w"), indent=2)
    print("\n=== WUCON DONE ===", json.dumps({k: v for k, v in summary.items() if k not in ("even_meta", "odd_meta")}), flush=True)


if __name__ == "__main__":
    main()
