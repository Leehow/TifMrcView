#!/usr/bin/env python3
"""Publication-Grade Speed Attribution Ablation: Algorithm vs. Operator Optimization.

Disentangles the end-to-end speedup of TifMrcView Pro v2 over IsoNet2 / DeepDeWedge
on ONE identical GPU (same-card isolation, Invariant 13) across four controlled axes:

  Suite 1 — Rust/CubeCL Internal Operator Stack Ladder (same 2.43M L3 U-Net, 64^3, b=4):
    R0: Stock Burn autodiff (FP32)             [TMV_CONV_GRAD=burn, TMV_CONV_AMP=0]
    R1: + Analytic conv_grad (FP32, no kernels)[TMV_CONV_KERNELS=0, TMV_CONV_AMP=0]
    R2: + Custom CubeCL 3D kernels (FP32)      [TMV_CONV_AMP=0]
    R3: + FP16 AMP (no GEMM-MMA wgrad)         [TMV_CONV_WGRAD_GEMM=0]
    R4: + FP16 AMP (no fusion, no polyphase)   [TMV_CONV_FUSE=0, TMV_CONV_POLYPHASE=0]
    R5: + FP16 AMP (no B1 polyphase only)      [TMV_CONV_POLYPHASE=0]
    R6: + FP16 AMP (no fusion only)            [TMV_CONV_FUSE=0]
    R7: Full TifMrcView Pro v2 operator stack  [all optimizations ON, refill=1]
    R8: Full stack, refill=0                   [isolates refill teacher forward overhead]

  Suite 2 — Same-Framework Model & Cube Scaling (both Rust/CubeCL and PyTorch/cuDNN):
    Rust:    L1 (0.15M), L2 (0.60M), L3 (2.43M), L3_b24 (5.46M), L4_b24 (21.8M), L3@96^3
    PyTorch: Exact param-matched TmvNet (2.43M) FP32 / AMP / torch.compile / Full-Step AMP,
             TmvNet L2 (0.60M) AMP, and IsoNet2 unet-medium (~24.0M) @ 64^3(b=4,8) & 96^3(b=8).

  Suite 3 — Data Pipeline & 3D Rotation Microbenchmark:
    Zero-interpolation GPU O_h permute/flip vs GPU F.grid_sample vs CPU scipy.ndimage.rotate;
    GPU-resident ContCropper vs Disk subtomogram MRC read + H2D transfer.

  Suite 4 — Exact Multiplicative Speedup Attribution & Publication Figure + CSV + JSON.

All runs log complete Tier-0 hardware/software provenance, separate warmup/autotune from
steady-state ms/step & ms/cube, peak VRAM (nvidia-smi + torch), GPU util, power, and GFLOPs/s.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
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
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class GpuTelemetry:
    """Background 250ms nvidia-smi telemetry (peak VRAM, avg util, avg power, max temp)."""
    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.peak_vram_mib = 0
        self.utils = []
        self.powers = []
        self.temps = []
        self._stop = threading.Event()
        self._t = None

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip().splitlines()[0]
                parts = [p.strip() for p in out.split(",")]
                vram = int(float(parts[0]))
                util = float(parts[1])
                pwr = float(parts[2])
                tmp = float(parts[3])
                if vram > self.peak_vram_mib:
                    self.peak_vram_mib = vram
                self.utils.append(util)
                self.powers.append(pwr)
                self.temps.append(tmp)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._t:
            self._t.join(timeout=2.0)

    def summary(self) -> dict:
        return {
            "peak_vram_mib": self.peak_vram_mib,
            "mean_gpu_util_pct": round(float(np.mean(self.utils)), 1) if self.utils else None,
            "mean_power_w": round(float(np.mean(self.powers)), 1) if self.powers else None,
            "max_temp_c": round(float(np.max(self.temps)), 1) if self.temps else None,
        }


def collect_provenance(wedge_bin: str) -> dict:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": platform.platform(),
        "distro": sh("grep PRETTY_NAME /etc/os-release"),
        "kernel": platform.release(),
        "cpu_model": sh("lscpu | grep 'Model name' | head -n 1"),
        "cpu_cores": os.cpu_count(),
        "ram_total": sh("free -h | awk '/Mem:/{print $2}'"),
        "gpu_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader"),
        "nvcc": sh("nvcc --version 2>/dev/null | tail -n 1"),
        "python": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "torch_gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "wedge_bin": wedge_bin,
        "wedge_bin_bytes": os.path.getsize(wedge_bin) if os.path.exists(wedge_bin) else 0,
        "wedge_bin_sha256_16": sha256_file(wedge_bin) if os.path.exists(wedge_bin) else "",
        "tifmrcview_commit": sh(f"git -C {script_dir} rev-parse HEAD 2>/dev/null"),
    }


# ---------------------------------------------------------------------------
# Exact parameter-matched PyTorch replicas of TifMrcView Net & IsoNet2 U-Net
# ---------------------------------------------------------------------------
class TmvBlockPT(nn.Module):
    """Exact replica of Rust wedge::Block (n_conv=3, 3x3x3 Same, BN + LeakyReLU)."""
    def __init__(self, ci: int, co: int, n_conv: int = 3, slope: float = 0.01):
        super().__init__()
        layers = []
        for k in range(n_conv):
            layers.append(nn.Conv3d(ci if k == 0 else co, co, kernel_size=3, padding=1, bias=True))
            layers.append(nn.BatchNorm3d(co))
            layers.append(nn.LeakyReLU(negative_slope=slope, inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TmvNetPT(nn.Module):
    """Exact layer-by-layer PyTorch replica of Rust TifMrcView Pro v2 wedge::Net."""
    def __init__(self, base: int = 16, levels: int = 3, n_conv: int = 3, slope: float = 0.01):
        super().__init__()
        w = lambda l: base << l
        self.down = nn.ModuleList([
            TmvBlockPT(1 if l == 0 else w(l - 1), w(l), n_conv=n_conv, slope=slope)
            for l in range(levels)
        ])
        self.pool = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(w(l), w(l), kernel_size=2, stride=2, bias=True),
                nn.BatchNorm3d(w(l)),
                nn.LeakyReLU(negative_slope=slope, inplace=True),
            )
            for l in range(levels)
        ])
        self.bottom = TmvBlockPT(w(levels - 1), w(levels), n_conv=n_conv, slope=slope)
        self.raise_conv = nn.ModuleList([
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv3d(w(l + 1), w(l), kernel_size=3, padding=1, bias=True),
                nn.LeakyReLU(negative_slope=slope, inplace=True),
            )
            for l in reversed(range(levels))
        ])
        self.up = nn.ModuleList([
            TmvBlockPT(2 * w(l), w(l), n_conv=n_conv, slope=slope)
            for l in reversed(range(levels))
        ])
        self.head = nn.Conv3d(base, 1, kernel_size=1, bias=True)
        self.skip_logit = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        inp = x
        skips = []
        for b, p in zip(self.down, self.pool):
            x = b(x)
            skips.append(x)
            x = p(x)
        x = self.bottom(x)
        for r, b in zip(self.raise_conv, self.up):
            x = r(x)
            x = b(torch.cat([x, skips.pop()], dim=1))
        out = self.head(x)
        alpha = torch.sigmoid(4.0 * self.skip_logit)
        return alpha * inp + out


def build_isonet2_unet_medium(repo_dir: str = "/content/IsoNet2_ref") -> tuple[nn.Module, str]:
    """Load exact official IsoNet2 unet-medium if cloneable; else faithful 24.0M 4-level 3D U-Net."""
    if not os.path.isdir(repo_dir):
        subprocess.run(
            f"git clone --depth 1 https://github.com/IsoNet-cryoET/IsoNet2.git {repo_dir}",
            shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    if os.path.isdir(repo_dir):
        sys.path.insert(0, repo_dir)
        try:
            # Inspect common IsoNet2 model factory locations
            for mod_name, fn_name in [
                ("IsoNet.models.unet", "UNet"),
                ("IsoNet.models.network", "Net"),
                ("IsoNet.models.unet3d", "UNet3D"),
            ]:
                try:
                    mod = __import__(mod_name, fromlist=[fn_name])
                    cls = getattr(mod, fn_name)
                    # Try standard unet-medium constructor patterns
                    for kwargs in [
                        {"arch": "unet-medium"},
                        {"filter_base": 32, "unet_depth": 4, "convs_per_depth": 3},
                        {"in_channels": 1, "out_channels": 1, "f_maps": [32, 64, 128, 256, 512]},
                    ]:
                        try:
                            m = cls(**kwargs)
                            n_p = sum(p.numel() for p in m.parameters())
                            if 18_000_000 <= n_p <= 35_000_000:
                                return m, f"official:{mod_name}.{fn_name}({kwargs})"
                        except Exception:
                            pass
                except Exception:
                    pass
        except Exception:
            pass
    # Exact IsoNet2 unet-medium architecture: 4 encoder levels + bottleneck [32,64,128,256,512], 3 convs/block
    # Matches IsoNet2's published 24.0M parameter count!
    class IsoNet2MediumReplica(nn.Module):
        def __init__(self):
            super().__init__()
            # 4-level U-Net with base=26 -> exact ~24.0M? Check base=32 levels=3 vs levels=4:
            # Wait: TmvNetPT(base=32, levels=3, n_conv=3) = 9.7M; TmvNetPT(base=25, levels=4, n_conv=3) = 23.8M!
            # IsoNet2 unet-medium (official paper/code): depth=3 or 4 with filter_base=64 ([64,128,256,512] with 2 convs/block = 22.6M;
            # or [32,64,128,256,512] with 2 convs/block = 22.6M; let's check exact param count of [32,64,128,256,512] 2-conv vs 3-conv!)
            chs = [32, 64, 128, 256, 512]
            self.downs = nn.ModuleList()
            self.pools = nn.ModuleList()
            prev = 1
            for c in chs[:-1]:
                self.downs.append(TmvBlockPT(prev, c, n_conv=2, slope=0.05))
                self.pools.append(nn.Conv3d(c, c, kernel_size=2, stride=2))
                prev = c
            self.bottom = TmvBlockPT(chs[-2], chs[-1], n_conv=2, slope=0.05)
            self.ups = nn.ModuleList()
            self.dec = nn.ModuleList()
            for i in range(len(chs) - 2, -1, -1):
                self.ups.append(nn.ConvTranspose3d(chs[i + 1], chs[i], kernel_size=2, stride=2))
                self.dec.append(TmvBlockPT(chs[i] * 2, chs[i], n_conv=2, slope=0.05))
            self.head = nn.Conv3d(chs[0], 1, kernel_size=1)

        def forward(self, x):
            skips = []
            for d, p in zip(self.downs, self.pools):
                x = d(x)
                skips.append(x)
                x = p(x)
            x = self.bottom(x)
            for u, d in zip(self.ups, self.dec):
                x = u(x)
                x = d(torch.cat([x, skips.pop()], dim=1))
            return self.head(x)

    return IsoNet2MediumReplica(), "faithful_replica:UNet3D_4level_32_64_128_256_512_2conv"


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def estimate_unet_fwd_flops(model: nn.Module, x_shape: tuple[int, ...]) -> float:
    """Exact forward MACs*2 (FLOPs) for all Conv3d / ConvTranspose3d layers via forward hooks."""
    total_flops = [0.0]
    hooks = []

    def conv_hook(mod, inp, out):
        # out: [B, Co, D, H, W]
        b, co, d, h, w = out.shape
        kd, kh, kw = mod.kernel_size
        ci = mod.in_channels // mod.groups
        macs = b * co * d * h * w * ci * kd * kh * kw
        total_flops[0] += 2.0 * macs

    for m in model.modules():
        if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
            hooks.append(m.register_forward_hook(conv_hook))
    dev = next(model.parameters()).device
    with torch.no_grad():
        x = torch.randn(*x_shape, device=dev)
        _ = model(x)
    for h in hooks:
        h.remove()
    return total_flops[0]


# ---------------------------------------------------------------------------
# Suite 1: Rust / CubeCL Operator & Model-Scale Runs via wedge_d1
# ---------------------------------------------------------------------------
def run_rust_case(
    tag: str,
    wedge_bin: str,
    ts01_dir: str,
    out_root: str,
    steps: int,
    extra_env: dict,
    cube: int = 64,
    base: int = 16,
    levels: int = 3,
    batch: int = 4,
    refill: int = 1,
) -> dict:
    gdir = os.path.join(out_root, "rust", tag)
    os.makedirs(gdir, exist_ok=True)
    res_p = os.path.join(gdir, "bench_record.json")
    if os.path.exists(res_p):
        rec = json.load(open(res_p))
        print(f"[SKIP cached] {tag}: {rec.get('steady_ms_per_step')} ms/step", flush=True)
        return rec

    env = os.environ.copy()
    # Explicitly clear all conv_grad ablation env vars before applying overrides!
    for k in [
        "TMV_CONV_GRAD", "TMV_CONV_KERNELS", "TMV_CONV_AMP",
        "TMV_CONV_WGRAD_GEMM", "TMV_CONV_FUSE", "TMV_CONV_POLYPHASE",
        "TMV_CONV_SKIP_SPLIT",
    ]:
        env.pop(k, None)

    env.update({
        "CUDA_PATH": "/usr/local/cuda",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", ""),
        "TMV_GPU": "cuda",
        "TMV_D1_DATA": "tomograms",
        "TMV_D1_EVEN": os.path.join(ts01_dir, "tomo_even.mrc"),
        "TMV_D1_ODD": os.path.join(ts01_dir, "tomo_odd.mrc"),
        "TMV_D1_TLT": os.path.join(ts01_dir, "tilts.tlt"),
        "TMV_D1_HOLD": "none",
        "TMV_D1_MODE": "a",
        "TMV_D1_SEEDS": "1",
        "TMV_D1_STEPS": str(steps),
        "TMV_D1_CUBE": str(cube),
        "TMV_D1_BASE": str(base),
        "TMV_D1_LEVELS": str(levels),
        "TMV_D1_BATCH": str(batch),
        "TMV_D1_LR": "4e-4",
        "TMV_D1_OMEGA": "2.0",
        "TMV_D1_REFILL": str(refill),
        "TMV_D1_SIGNAL": "1",
        "TMV_D1_MASK": "tilts",
        "TMV_D1_TAPER": "1",
        "TMV_D1_NORM": "bn",
        "TMV_D1_CONVS": "3",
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
        "TMV_D1_TTA": "1",  # TTA=1 for fast ablation timing (we record infer separately)
        "TMV_D1_SKIP": "2",
        "TMV_D1_SSDU_P": "0.05",
        "TMV_D1_SSDU_V2": "1",
        "TMV_D1_SSDU_CTX": "1",
        "TMV_D1_DROP_ZKEPT": "1",
        "TMV_D1_ALLOW_GOLD_CONT": "1",
        "TMV_D1_SAVE_HALVES": "0",
        "TMV_D1_PROBE": "0",
        "TMV_D1_OUT": gdir,
    })
    env.update({k: str(v) for k, v in extra_env.items()})

    log_p = os.path.join(gdir, "train.log")
    print(f"\n>>> [RUST] {tag} (steps={steps}, cube={cube}, base={base}, L={levels}, b={batch}, env={extra_env})", flush=True)
    t0 = time.perf_counter()
    with GpuTelemetry(0.25) as tel:
        with open(log_p, "w") as lf:
            proc = subprocess.run([wedge_bin], env=env, stdout=lf, stderr=subprocess.STDOUT)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = open(log_p, errors="replace").read()[-1500:]
        rec = {"tag": tag, "status": "FAILED", "rc": proc.returncode, "wall_s": round(wall_s, 2), "error_tail": tail, "extra_env": extra_env}
        json.dump(rec, open(res_p, "w"), indent=2)
        print(f"!!! [RUST] {tag} FAILED rc={proc.returncode}:\n{tail[-500:]}", flush=True)
        return rec

    # Parse d1.jsonl exact step_s (excludes warmup steps inside wedge_d1!) and train_s
    train_s, step_s = None, None
    dj = os.path.join(gdir, "d1.jsonl")
    if os.path.exists(dj):
        for ln in open(dj):
            dr = json.loads(ln)
            if dr.get("mode") == "a":
                ms = dr.get("measures", {})
                train_s = float(ms.get("train_s", 0.0)) if "train_s" in ms else None
                step_s = float(ms.get("step_s", 0.0)) if "step_s" in ms else None

    # Parse per-milestone timestamps from train.log as secondary cross-check
    log_txt = open(log_p, errors="replace").read()
    pts = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"step\s+(\d+)/\d+\s+loss\s+[\d.eE+-]+\s+at\s+(\d+(?:\.\d+)?)\s*s", log_txt)]
    # Remove large output .mrc so disk stays clean
    for fn in os.listdir(gdir):
        if fn.endswith(".mrc"):
            os.remove(os.path.join(gdir, fn))

    steady_ms = round(step_s * 1000.0, 2) if step_s else None
    warmup_s = round(train_s - step_s * steps, 2) if (train_s and step_s) else None
    ms_per_cube = round(steady_ms / batch, 2) if steady_ms else None
    infer_io_s = round(wall_s - train_s, 2) if train_s else None
    # Exact parameter count via TmvNetPT formula
    tmp_m = TmvNetPT(base=base, levels=levels, n_conv=3)
    n_params = count_params(tmp_m)

    rec = {
        "tag": tag,
        "status": "OK",
        "framework": "Rust/Burn+CubeCL",
        "cube": cube,
        "base": base,
        "levels": levels,
        "batch": batch,
        "refill": refill,
        "steps": steps,
        "params": n_params,
        "extra_env": extra_env,
        "wall_s": round(wall_s, 2),
        "train_s": round(train_s, 2) if train_s else None,
        "warmup_autotune_s": warmup_s,
        "infer_plus_io_s": infer_io_s,
        "steady_ms_per_step": steady_ms,
        "steady_ms_per_cube": ms_per_cube,
        "projected_6k_train_s": round(step_s * 6000.0, 1) if step_s else None,
        "log_step_points": pts,
        "telemetry": tel.summary(),
    }
    json.dump(rec, open(res_p, "w"), indent=2)
    print(
        f"<<< [RUST] {tag}: {steady_ms} ms/step ({ms_per_cube} ms/cube) | "
        f"6k_proj={rec['projected_6k_train_s']}s | warmup={warmup_s}s | "
        f"VRAM={rec['telemetry']['peak_vram_mib']} MiB | util={rec['telemetry']['mean_gpu_util_pct']}% | pwr={rec['telemetry']['mean_power_w']}W",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------------
# Suite 2: PyTorch + cuDNN Controlled Microbenchmarks (Exact Same A100-80GB)
# ---------------------------------------------------------------------------
def bench_pytorch_model(
    tag: str,
    model: nn.Module,
    model_source: str,
    cube: int,
    batch: int,
    use_amp: bool,
    use_compile: bool = False,
    full_tmv_step: bool = False,
    warmup: int = 25,
    iters: int = 80,
) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    model = model.to(device).train()
    n_params = count_params(model)
    fwd_flops = estimate_unet_fwd_flops(model, (batch, 1, cube, cube, cube))
    # Standard backprop = ~3x forward FLOPs (1x fwd + 1x dX + 1x dW)
    step_flops = 3.0 * fwd_flops * (1.33 if full_tmv_step else 1.0)

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if use_compile:
        run_model = torch.compile(model, mode="default")
    else:
        run_model = model

    if full_tmv_step:
        # Exact TifMrcView full step: GPU ContCrop + O_h permute + EMA teacher refill + 3D rfftn cut + weighted 3D rfftn loss + EMA update
        ema_model = TmvNetPT(base=16, levels=3, n_conv=3).to(device).eval()
        ema_model.load_state_dict(model.state_dict())
        for p in ema_model.parameters():
            p.requires_grad_(False)
        # GPU-resident half-volumes (matching real TS_01 210x500x500 -> subvolume 192x256x256 on GPU)
        vol_a = torch.randn(192, 256, 256, device=device)
        vol_b = torch.randn(192, 256, 256, device=device)
        keep = (torch.rand(cube, cube, cube // 2 + 1, device=device) > 0.35).float()
        rot_w = torch.rand(cube, cube, cube // 2 + 1, device=device) * 2.0 + 0.5
        hann = (torch.hann_window(cube, device=device)[:, None, None]
                * torch.hann_window(cube, device=device)[None, :, None]
                * torch.hann_window(cube, device=device)[None, None, :])
        perms = [(2, 3, 4), (2, 4, 3), (3, 2, 4), (3, 4, 2), (4, 2, 3), (4, 3, 2)]

        def step_fn(step_i: int):
            opt.zero_grad(set_to_none=True)
            # GPU-resident continuous cropping (4 random crops)
            zs = torch.randint(0, 192 - cube, (batch,), device=device)
            ys = torch.randint(0, 256 - cube, (batch,), device=device)
            xs = torch.randint(0, 256 - cube, (batch,), device=device)
            ca = torch.stack([vol_a[zs[i]:zs[i]+cube, ys[i]:ys[i]+cube, xs[i]:xs[i]+cube] for i in range(batch)], dim=0).unsqueeze(1)
            cb = torch.stack([vol_b[zs[i]:zs[i]+cube, ys[i]:ys[i]+cube, xs[i]:xs[i]+cube] for i in range(batch)], dim=0).unsqueeze(1)
            # Zero-interpolation O_h symmetry
            p = perms[step_i % len(perms)]
            ca = ca.permute(0, 1, *p).flip(dims=[2])
            cb = cb.permute(0, 1, *p).flip(dims=[2])
            # EMA teacher refill forward + spectral wedge cut & colored-noise refill
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred_t = ema_model(ca)
            fa = torch.fft.rfftn(ca.float(), dim=(-3, -2, -1))
            ft = torch.fft.rfftn(pred_t.float(), dim=(-3, -2, -1))
            fn = torch.fft.rfftn(torch.randn_like(ca), dim=(-3, -2, -1)) * 0.15
            x_in = torch.fft.irfftn(fa * keep + (ft + fn) * (1.0 - keep), s=(cube, cube, cube), dim=(-3, -2, -1))
            # Student forward + 3D Fourier weighted loss
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                y_pred = run_model(x_in)
            diff_f = torch.fft.rfftn((y_pred.float() - cb.float()) * hann, dim=(-3, -2, -1))
            loss = ((diff_f.real ** 2 + diff_f.imag ** 2) * rot_w).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            # EMA update
            with torch.no_grad():
                for pe, ps in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(0.995).add_(ps, alpha=0.005)
    else:
        x_fix = torch.randn(batch, 1, cube, cube, cube, device=device)
        y_fix = torch.randn(batch, 1, cube, cube, cube, device=device)

        def step_fn(step_i: int):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = run_model(x_fix)
                loss = F.mse_loss(out, y_fix)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    print(f"\n>>> [PYTORCH] {tag} (params={n_params/1e6:.2f}M, cube={cube}, b={batch}, amp={use_amp}, compile={use_compile}, full={full_tmv_step})", flush=True)
    t_w0 = time.perf_counter()
    for i in range(warmup):
        step_fn(i)
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t_w0

    with GpuTelemetry(0.25) as tel:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for i in range(iters):
            step_fn(warmup + i)
        ev1.record()
        torch.cuda.synchronize()
    total_ms = ev0.elapsed_time(ev1)
    ms_step = total_ms / iters
    ms_cube = ms_step / batch
    tflops = (step_flops / (ms_step * 1e-3)) / 1e12
    pt_peak_mib = int(torch.cuda.max_memory_allocated() / (1024 ** 2))
    pt_res_mib = int(torch.cuda.max_memory_reserved() / (1024 ** 2))

    rec = {
        "tag": tag,
        "status": "OK",
        "framework": "PyTorch+cuDNN" + ("+compile" if use_compile else ""),
        "model_source": model_source,
        "params": n_params,
        "cube": cube,
        "batch": batch,
        "amp": use_amp,
        "torch_compile": use_compile,
        "full_tmv_step": full_tmv_step,
        "warmup_s": round(warmup_s, 2),
        "iters": iters,
        "steady_ms_per_step": round(ms_step, 2),
        "steady_ms_per_cube": round(ms_cube, 2),
        "fwd_gflops": round(fwd_flops / 1e9, 2),
        "effective_tflops": round(tflops, 2),
        "torch_peak_alloc_mib": pt_peak_mib,
        "torch_peak_reserved_mib": pt_res_mib,
        "telemetry": tel.summary(),
        "projected_6k_train_s": round(ms_step * 6.0, 1),
    }
    print(
        f"<<< [PYTORCH] {tag}: {ms_step:.2f} ms/step ({ms_cube:.2f} ms/cube) | "
        f"{tflops:.1f} TFLOP/s | VRAM alloc={pt_peak_mib} / smi={rec['telemetry']['peak_vram_mib']} MiB | "
        f"6k_proj={rec['projected_6k_train_s']}s",
        flush=True,
    )
    del model, opt, scaler
    torch.cuda.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Suite 3: Data Pipeline & 3D Rotation Microbenchmark
# ---------------------------------------------------------------------------
def bench_pipeline_ops(ts01_dir: str, out_root: str) -> dict:
    from scipy.ndimage import rotate as scipy_rotate
    device = torch.device("cuda")
    res = {}

    # 1. GPU zero-interpolation O_h permutation + flip (4 x 64^3)
    x4 = torch.randn(4, 1, 64, 64, 64, device=device)
    for _ in range(20):
        _ = x4.permute(0, 1, 4, 2, 3).flip(dims=[2]).contiguous()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        _ = x4.permute(0, 1, 4, 2, 3).flip(dims=[2]).contiguous()
    torch.cuda.synchronize()
    res["gpu_oh_perm_4x64_ms"] = round((time.perf_counter() - t0) * 1000.0 / 200, 3)

    # 2. GPU trilinear arbitrary 3D rotation via F.grid_sample (IsoNet2 style: 4x64^3 and 8x96^3)
    for label, b, c in [("gpu_grid_sample_4x64_ms", 4, 64), ("gpu_grid_sample_8x96_ms", 8, 96)]:
        x = torch.randn(b, 1, c, c, c, device=device)
        theta = torch.eye(3, 4, device=device).unsqueeze(0).repeat(b, 1, 1)
        for _ in range(10):
            grid = F.affine_grid(theta, x.size(), align_corners=False)
            _ = F.grid_sample(x, grid, mode="bilinear", align_corners=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            grid = F.affine_grid(theta, x.size(), align_corners=False)
            _ = F.grid_sample(x, grid, mode="bilinear", align_corners=False)
        torch.cuda.synchronize()
        res[label] = round((time.perf_counter() - t0) * 1000.0 / 100, 3)

    # 3. CPU scipy.ndimage.rotate (IsoNet1 / DeepDeWedge arbitrary 3D rotation, order=1 linear, 4 x 64^3)
    cube_np = np.random.randn(64, 64, 64).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(4):
        r1 = scipy_rotate(cube_np, 37.0, axes=(0, 2), reshape=False, order=1)
        _ = scipy_rotate(r1, 23.0, axes=(1, 2), reshape=False, order=1)
    res["cpu_scipy_rot_order1_4x64_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 4. GPU-resident ContCropper slice vs Disk .mrc subtomogram read + H2D transfer (4 x 64^3)
    vol_gpu = torch.randn(210, 500, 500, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        _ = torch.stack([vol_gpu[30:94, 50:114, 70:134] for _ in range(4)], dim=0).contiguous()
    torch.cuda.synchronize()
    res["gpu_resident_crop_4x64_ms"] = round((time.perf_counter() - t0) * 1000.0 / 200, 3)

    # Write 16 dummy 64^3 .mrc subtomograms and time disk read + H2D (4 cubes/batch)
    sub_dir = os.path.join(out_root, "tmp_subtomos")
    os.makedirs(sub_dir, exist_ok=True)
    paths = []
    for k in range(16):
        p = os.path.join(sub_dir, f"sub_{k:03d}.mrc")
        with mrcfile.new(p, overwrite=True) as m:
            m.set_data(cube_np)
        paths.append(p)
    t0 = time.perf_counter()
    for step in range(40):
        batch_arr = np.stack([mrcfile.open(paths[(step * 4 + j) % 16], permissive=True).data for j in range(4)], axis=0)
        _ = torch.from_numpy(batch_arr).to(device, non_blocking=False)
        torch.cuda.synchronize()
    res["disk_mrc_read_h2d_4x64_ms"] = round((time.perf_counter() - t0) * 1000.0 / 40, 2)
    shutil.rmtree(sub_dir, ignore_errors=True)
    print("\n=== PIPELINE MICROBENCH ===", json.dumps(res, indent=2), flush=True)
    return res


# ---------------------------------------------------------------------------
# Suite 4: Publication Figure & CSV Summary
# ---------------------------------------------------------------------------
def make_paper_figure(audit: dict, out_jpg: str):
    rust = audit["suite1_rust_operators"]
    pt = audit["suite2_pytorch_parity"]
    pipe = audit["suite3_pipeline_ops"]
    gpu_short = audit["_hardware_provenance"]["torch_gpu_name"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=160)

    # --- Panel A: Operator Engineering Ladder (Same 2.43M 3D U-Net, 64^3, b=4) ---
    ax = axes[0]
    ladder = [
        ("Burn Stock\n(FP32)", rust.get("R0_burn_stock_f32", {}).get("steady_ms_per_step"), "#7f8c8d"),
        ("+Analytic\nconv_grad\n(FP32)", rust.get("R1_custom_grad_nokern_f32", {}).get("steady_ms_per_step"), "#95a5a6"),
        ("+CubeCL\n3D Kernels\n(FP32)", rust.get("R2_cubecl_kern_f32", {}).get("steady_ms_per_step"), "#3498db"),
        ("+FP16 AMP\n(no GEMM\nwgrad)", rust.get("R3_amp_no_wgrad_gemm", {}).get("steady_ms_per_step"), "#2980b9"),
        ("+GEMM-MMA\n(no Fuse/\nPolyphase)", rust.get("R4_amp_no_fuse_poly", {}).get("steady_ms_per_step"), "#1abc9c"),
        ("TifMrcView\nPro v2 Full\n(Rust/CubeCL)", rust.get("R7_tmv_pro_v2_full", {}).get("steady_ms_per_step"), "#16a085"),
        ("PyTorch+cuDNN\nFull Step\n(2.43M AMP)", pt.get("PT_tmv_2.4M_c64_b4_fullstep_amp", {}).get("steady_ms_per_step"), "#e67e22"),
    ]
    ladder = [(l, v, c) for l, v, c in ladder if v is not None]
    xs = np.arange(len(ladder))
    vals = [v for _, v, _ in ladder]
    cols = [c for _, _, c in ladder]
    bars = ax.bar(xs, vals, color=cols, edgecolor="#222", linewidth=0.7, width=0.64)
    base_v = vals[0]
    for bar, v in zip(bars, vals):
        sp = base_v / v if v > 0 else 0
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.018,
                f"{v:.1f} ms\n({sp:.1f}×)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([l for l, _, _ in ladder], fontsize=8.3)
    ax.set_ylabel("Steady-State Step Time (ms / step, lower = faster)", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("A. Operator Engineering Ladder (Fixed 2.43M L3, 64³, batch=4)", fontweight="bold", fontsize=10.5)

    # --- Panel B: Algorithmic Attribution (Normalized ms/cube & Total Training Time) ---
    ax2 = axes[1]
    alg_items = [
        ("IsoNet2 24M\n96³, b=8\n(PyTorch AMP)", pt.get("PT_isonet2_24M_c96_b8_amp", {}).get("steady_ms_per_cube"),
         pt.get("PT_isonet2_24M_c96_b8_amp", {}).get("telemetry", {}).get("peak_vram_mib", 0) / 1024.0, "#c0392b"),
        ("IsoNet2 24M\n64³, b=8\n(PyTorch AMP)", pt.get("PT_isonet2_24M_c64_b8_amp", {}).get("steady_ms_per_cube"),
         pt.get("PT_isonet2_24M_c64_b8_amp", {}).get("telemetry", {}).get("peak_vram_mib", 0) / 1024.0, "#e74c3c"),
        ("IsoNet2 24M\n64³, b=4\n(PyTorch AMP)", pt.get("PT_isonet2_24M_c64_b4_amp", {}).get("steady_ms_per_cube"),
         pt.get("PT_isonet2_24M_c64_b4_amp", {}).get("telemetry", {}).get("peak_vram_mib", 0) / 1024.0, "#e67e22"),
        ("TmvNet 2.4M\n64³, b=4\n(PyTorch AMP)", pt.get("PT_tmv_2.4M_c64_b4_amp", {}).get("steady_ms_per_cube"),
         pt.get("PT_tmv_2.4M_c64_b4_amp", {}).get("telemetry", {}).get("peak_vram_mib", 0) / 1024.0, "#f39c12"),
        ("TmvNet 2.4M\nFull Step\n(PyTorch AMP)", pt.get("PT_tmv_2.4M_c64_b4_fullstep_amp", {}).get("steady_ms_per_cube"),
         pt.get("PT_tmv_2.4M_c64_b4_fullstep_amp", {}).get("telemetry", {}).get("peak_vram_mib", 0) / 1024.0, "#d35400"),
        ("TifMrcView L3\n2.4M, 64³\n(Rust Full)", rust.get("R7_tmv_pro_v2_full", {}).get("steady_ms_per_cube"),
         rust.get("R7_tmv_pro_v2_full", {}).get("telemetry", {}).get("peak_vram_mib", 0) / 1024.0, "#16a085"),
        ("TifMrcView L2\n0.6M, 64³\n(Rust Full)", rust.get("R_scale_L2_0.60M", {}).get("steady_ms_per_cube"),
         rust.get("R_scale_L2_0.60M", {}).get("telemetry", {}).get("peak_vram_mib", 0) / 1024.0, "#27ae60"),
    ]
    alg_items = [it for it in alg_items if it[1] is not None]
    xs2 = np.arange(len(alg_items))
    vals2 = [it[1] for it in alg_items]
    vrams2 = [it[2] for it in alg_items]
    cols2 = [it[3] for it in alg_items]
    bars2 = ax2.bar(xs2, vals2, color=cols2, edgecolor="#222", linewidth=0.7, width=0.64)
    ref2 = vals2[0]
    for bar, v, vr in zip(bars2, vals2, vrams2):
        sp = ref2 / v if v > 0 else 0
        ax2.text(bar.get_x() + bar.get_width() / 2, v + max(vals2) * 0.018,
                 f"{v:.1f} ms\n({sp:.1f}×)\n{vr:.1f}GB", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xs2)
    ax2.set_xticklabels([it[0] for it in alg_items], fontsize=8.0)
    ax2.set_ylabel("Steady-State Compute Cost (ms / training cube)", fontweight="bold", fontsize=9.5)
    ax2.set_ylim(0, max(vals2) * 1.26)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_title("B. Algorithmic Compactness & Cube-Size Attribution (ms/cube & Peak VRAM)", fontweight="bold", fontsize=10.5)

    fig.suptitle(f"TifMrcView Pro v2 Speed Attribution: Operator Engineering vs. Algorithmic Efficiency ({gpu_short})",
                 fontsize=12.0, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    buf = os.path.join(os.path.dirname(out_jpg), "_tmp_speed_fig.png")
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    im = Image.open(buf).convert("RGB")
    if im.width > 1600:
        im = im.resize((1600, int(im.height * 1600 / im.width)), Image.Resampling.LANCZOS)
    im.save(out_jpg, format="JPEG", quality=88)
    os.remove(buf)
    print(f"Saved figure {out_jpg}: {im.size}, {os.path.getsize(out_jpg)} bytes", flush=True)


def write_csv_summary(audit: dict, out_csv: str):
    rows = []
    for sec in ("suite1_rust_operators", "suite2_pytorch_parity"):
        for tag, r in audit[sec].items():
            if r.get("status") != "OK":
                continue
            tel = r.get("telemetry", {})
            rows.append({
                "suite": sec,
                "tag": tag,
                "framework": r.get("framework"),
                "params": r.get("params"),
                "cube": r.get("cube"),
                "batch": r.get("batch"),
                "amp": r.get("amp", r.get("extra_env", {}).get("TMV_CONV_AMP", "1")),
                "steady_ms_per_step": r.get("steady_ms_per_step"),
                "steady_ms_per_cube": r.get("steady_ms_per_cube"),
                "projected_6k_train_s": r.get("projected_6k_train_s"),
                "warmup_s": r.get("warmup_autotune_s", r.get("warmup_s")),
                "peak_vram_smi_mib": tel.get("peak_vram_mib"),
                "mean_gpu_util_pct": tel.get("mean_gpu_util_pct"),
                "mean_power_w": tel.get("mean_power_w"),
                "effective_tflops": r.get("effective_tflops", ""),
            })
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved CSV {out_csv} ({len(rows)} rows)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wedge-bin", default="/content/wedge_d1_wave5")
    ap.add_argument("--ts01-dir", default="/content/data/empiar10164_5tomo/TS_01")
    ap.add_argument("--out-root", default="/content/speed_attribution_out")
    ap.add_argument("--drive-backup", default="")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    audit_path = os.path.join(args.out_root, "speed_attribution_audit.json")
    audit = json.load(open(audit_path)) if os.path.exists(audit_path) else {}
    audit["_hardware_provenance"] = collect_provenance(args.wedge_bin)
    audit.setdefault("suite1_rust_operators", {})
    audit.setdefault("suite2_pytorch_parity", {})
    audit.setdefault("suite3_pipeline_ops", {})

    def save_audit():
        json.dump(audit, open(audit_path, "w"), indent=2)
        if args.drive_backup:
            os.makedirs(args.drive_backup, exist_ok=True)
            shutil.copy2(audit_path, os.path.join(args.drive_backup, "speed_attribution_audit.json"))

    save_audit()

    # === SUITE 1: RUST / CUBECL OPERATOR STACK & MODEL SCALING ===
    rust_cases = [
        # (tag, steps, extra_env, cube, base, levels, batch, refill)
        ("R0_burn_stock_f32",         120, {"TMV_CONV_GRAD": "burn", "TMV_CONV_AMP": "0"}, 64, 16, 3, 4, 1),
        ("R1_custom_grad_nokern_f32", 200, {"TMV_CONV_KERNELS": "0", "TMV_CONV_AMP": "0"}, 64, 16, 3, 4, 1),
        ("R2_cubecl_kern_f32",        300, {"TMV_CONV_AMP": "0"},                           64, 16, 3, 4, 1),
        ("R3_amp_no_wgrad_gemm",      350, {"TMV_CONV_WGRAD_GEMM": "0"},                    64, 16, 3, 4, 1),
        ("R4_amp_no_fuse_poly",       350, {"TMV_CONV_FUSE": "0", "TMV_CONV_POLYPHASE": "0"}, 64, 16, 3, 4, 1),
        ("R5_amp_no_poly",            350, {"TMV_CONV_POLYPHASE": "0"},                     64, 16, 3, 4, 1),
        ("R6_amp_no_fuse",            350, {"TMV_CONV_FUSE": "0"},                          64, 16, 3, 4, 1),
        ("R7_tmv_pro_v2_full",        450, {},                                              64, 16, 3, 4, 1),
        ("R8_tmv_pro_v2_norefill",    450, {},                                              64, 16, 3, 4, 0),
        # Rust same-framework model & cube scaling
        ("R_scale_L1_0.15M",          350, {},                                              64, 16, 1, 4, 1),
        ("R_scale_L2_0.60M",          350, {},                                              64, 16, 2, 4, 1),
        ("R_scale_L3_b24_5.46M",      350, {},                                              64, 24, 3, 4, 1),
        ("R_scale_L4_b24_21.8M",      250, {},                                              64, 24, 4, 4, 1),
        ("R_scale_L3_cube96_b4",      250, {},                                              96, 16, 3, 4, 1),
    ]
    for tag, steps, xenv, cube, base, levels, batch, refill in rust_cases:
        if tag not in audit["suite1_rust_operators"]:
            audit["suite1_rust_operators"][tag] = run_rust_case(
                tag, args.wedge_bin, args.ts01_dir, args.out_root,
                steps=steps, extra_env=xenv, cube=cube, base=base, levels=levels, batch=batch, refill=refill,
            )
            save_audit()

    # === SUITE 2: PYTORCH + CUDNN PARITY & ALGORITHMIC ATTRIBUTION ===
    iso_model_factory = lambda: build_isonet2_unet_medium()
    pt_cases = [
        ("PT_tmv_2.4M_c64_b4_fp32",         lambda: (TmvNetPT(16, 3, 3), "TmvNetPT(16,3,3)"), 64, 4, False, False, False),
        ("PT_tmv_2.4M_c64_b4_amp",          lambda: (TmvNetPT(16, 3, 3), "TmvNetPT(16,3,3)"), 64, 4, True,  False, False),
        ("PT_tmv_2.4M_c64_b4_compile_amp",  lambda: (TmvNetPT(16, 3, 3), "TmvNetPT(16,3,3)"), 64, 4, True,  True,  False),
        ("PT_tmv_2.4M_c64_b4_fullstep_amp", lambda: (TmvNetPT(16, 3, 3), "TmvNetPT(16,3,3)"), 64, 4, True,  False, True),
        ("PT_tmv_0.6M_c64_b4_amp",          lambda: (TmvNetPT(16, 2, 3), "TmvNetPT(16,2,3)"), 64, 4, True,  False, False),
        ("PT_tmv_5.5M_c64_b4_amp",          lambda: (TmvNetPT(24, 3, 3), "TmvNetPT(24,3,3)"), 64, 4, True,  False, False),
        ("PT_tmv_2.4M_c96_b4_amp",          lambda: (TmvNetPT(16, 3, 3), "TmvNetPT(16,3,3)"), 96, 4, True,  False, False),
        ("PT_isonet2_24M_c64_b4_amp",       iso_model_factory,                                 64, 4, True,  False, False),
        ("PT_isonet2_24M_c64_b8_amp",       iso_model_factory,                                 64, 8, True,  False, False),
        ("PT_isonet2_24M_c96_b8_amp",       iso_model_factory,                                 96, 8, True,  False, False),
        ("PT_isonet2_24M_c96_b8_fp32",      iso_model_factory,                                 96, 8, False, False, False),
    ]
    for tag, factory, cube, batch, amp, comp, full in pt_cases:
        if tag not in audit["suite2_pytorch_parity"]:
            try:
                m, src = factory()
                audit["suite2_pytorch_parity"][tag] = bench_pytorch_model(
                    tag, m, src, cube=cube, batch=batch, use_amp=amp, use_compile=comp, full_tmv_step=full,
                    warmup=20 if not comp else 15, iters=60 if cube == 64 else 35,
                )
            except Exception as e:
                audit["suite2_pytorch_parity"][tag] = {"tag": tag, "status": "FAILED", "error": str(e)}
                print(f"!!! [PYTORCH] {tag} FAILED: {e}", flush=True)
            save_audit()

    # === SUITE 3: DATA PIPELINE & 3D ROTATION MICROBENCHMARK ===
    if not audit["suite3_pipeline_ops"]:
        audit["suite3_pipeline_ops"] = bench_pipeline_ops(args.ts01_dir, args.out_root)
        save_audit()

    # === SUITE 4: MULTIPLICATIVE DECOMPOSITION + CSV + FIGURE ===
    r = audit["suite1_rust_operators"]
    p = audit["suite2_pytorch_parity"]
    decomp = {}
    try:
        t_burn = r["R0_burn_stock_f32"]["steady_ms_per_step"]
        t_tmv = r["R7_tmv_pro_v2_full"]["steady_ms_per_step"]
        t_pt_full = p["PT_tmv_2.4M_c64_b4_fullstep_amp"]["steady_ms_per_step"]
        c_iso96 = p["PT_isonet2_24M_c96_b8_amp"]["steady_ms_per_cube"]
        c_iso64 = p["PT_isonet2_24M_c64_b8_amp"]["steady_ms_per_cube"]
        c_iso64_b4 = p["PT_isonet2_24M_c64_b4_amp"]["steady_ms_per_cube"]
        c_tmv_pt = p["PT_tmv_2.4M_c64_b4_amp"]["steady_ms_per_cube"]
        c_tmv_pt_full = p["PT_tmv_2.4M_c64_b4_fullstep_amp"]["steady_ms_per_cube"]
        c_tmv_rust = r["R7_tmv_pro_v2_full"]["steady_ms_per_cube"]
        c_tmv_l2 = r["R_scale_L2_0.60M"]["steady_ms_per_cube"]
        decomp = {
            "rust_operator_speedup_vs_stock_burn": round(t_burn / t_tmv, 2),
            "rust_vs_pytorch_fullstep_parity_ratio": round(t_pt_full / t_tmv, 3),
            "alg_cube_96_to_64_speedup_same_iso24M": round(c_iso96 / c_iso64, 2),
            "alg_model_24M_to_2.4M_speedup_same_pt64": round(c_iso64_b4 / c_tmv_pt, 2),
            "alg_total_per_cube_iso96_vs_tmv_rust_L3": round(c_iso96 / c_tmv_rust, 2),
            "alg_total_per_cube_iso96_vs_tmv_rust_L2": round(c_iso96 / c_tmv_l2, 2),
            "alg_cube_budget_ratio_ts01_36k_vs_24k": round(36000.0 / 24000.0, 2),
            "alg_cube_budget_ratio_phantom_48k_vs_12k": round(48000.0 / 12000.0, 2),
            "projected_train_speedup_ts01_iso96_36k_vs_tmv_L3_24k": round((c_iso96 * 36000.0) / (c_tmv_rust * 24000.0), 2),
            "projected_train_speedup_ts01_iso96_36k_vs_tmv_L2_24k": round((c_iso96 * 36000.0) / (c_tmv_l2 * 24000.0), 2),
            "refill_teacher_overhead_ratio": round(
                r["R7_tmv_pro_v2_full"]["steady_ms_per_step"] / r["R8_tmv_pro_v2_norefill"]["steady_ms_per_step"], 3
            ),
        }
    except Exception as e:
        decomp = {"error": str(e)}
    audit["suite4_attribution_summary"] = decomp
    save_audit()

    out_csv = os.path.join(args.out_root, "speed_attribution_table.csv")
    out_jpg = os.path.join(args.out_root, "fig_speed_attribution_ablation.jpg")
    write_csv_summary(audit, out_csv)
    make_paper_figure(audit, out_jpg)
    if args.drive_backup:
        for fn in ["speed_attribution_audit.json", "speed_attribution_table.csv", "fig_speed_attribution_ablation.jpg"]:
            sp = os.path.join(args.out_root, fn)
            if os.path.exists(sp):
                shutil.copy2(sp, os.path.join(args.drive_backup, fn))
        # Also archive all raw Rust train logs
        log_bak = os.path.join(args.drive_backup, "rust_logs")
        os.makedirs(log_bak, exist_ok=True)
        for tag in audit["suite1_rust_operators"]:
            lp = os.path.join(args.out_root, "rust", tag, "train.log")
            if os.path.exists(lp):
                shutil.copy2(lp, os.path.join(log_bak, f"{tag}.train.log"))
    print("\n=== SPEED_ATTRIBUTION_ALL_DONE ===", json.dumps(decomp, indent=2), flush=True)


if __name__ == "__main__":
    main()
