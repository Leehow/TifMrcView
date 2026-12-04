#!/usr/bin/env python3
"""PyTorch's times for the table of src-tauri/examples/conv_bench.rs (test only).

Single 3x3x3 convolutions (forward, weight gradient, input gradient) and the
missing-wedge U-Net of src-tauri/src/wedge.rs (forward, forward + backward,
a full Adam step) on made-up data, milliseconds per call.

    python3 scripts/conv_bench_torch.py [--device cuda|mps|cpu] [--amp] [--channels-last]

TMV_BENCH_CUBE 48, TMV_BENCH_BASE 16, TMV_BENCH_LEVELS 3, TMV_BENCH_BATCH 4,
TMV_BENCH_REPS 10, as for the Rust example.
"""
import argparse
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def env(key, default):
    try:
        return int(os.environ.get(key, default))
    except ValueError:
        return default


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1 = nn.Conv3d(i, o, 3, padding=1)
        self.c2 = nn.Conv3d(o, o, 3, padding=1)

    def forward(self, x):
        return F.leaky_relu(self.c2(F.leaky_relu(self.c1(x), 0.1)), 0.1)


class Net(nn.Module):
    """wedge.rs `Net`: strided convolutions down, nearest doubling and a 3x3x3 up."""

    def __init__(self, base, levels):
        super().__init__()
        w = lambda l: base << l
        self.down = nn.ModuleList(Block(1 if l == 0 else w(l - 1), w(l)) for l in range(levels))
        self.pool = nn.ModuleList(nn.Conv3d(w(l), w(l), 2, stride=2) for l in range(levels))
        self.bottom = Block(w(levels - 1), w(levels))
        self.raise_ = nn.ModuleList(nn.Conv3d(w(l + 1), w(l), 3, padding=1) for l in reversed(range(levels)))
        self.up = nn.ModuleList(Block(2 * w(l), w(l)) for l in reversed(range(levels)))
        self.head = nn.Conv3d(base, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        inp, skips = x, []
        for b, p in zip(self.down, self.pool):
            x = b(x)
            skips.append(x)
            x = p(x)
        x = self.bottom(x)
        for r, b in zip(self.raise_, self.up):
            x = F.leaky_relu(r(F.interpolate(x, scale_factor=2, mode="nearest")), 0.1)
            x = b(torch.cat([x, skips.pop()], 1))
        return inp + self.head(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--amp", action="store_true", help="autocast to half precision (CUDA)")
    ap.add_argument("--channels-last", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)
    cube, base, levels, batch, reps = (env("TMV_BENCH_CUBE", 48), env("TMV_BENCH_BASE", 16), env("TMV_BENCH_LEVELS", 3), env("TMV_BENCH_BATCH", 4), max(env("TMV_BENCH_REPS", 10), 1))
    torch.backends.cudnn.benchmark = True
    fmt = torch.channels_last_3d if a.channels_last else torch.contiguous_format
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else dev.type
    print(f"torch {torch.__version__} on {name}: cube {cube}, base {base}, levels {levels}, batch {batch}, {reps} calls each{', amp' if a.amp else ''}{', channels last' if a.channels_last else ''}")

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()

    def timed(f):
        for _ in range(2):
            f()
        sync()
        t = time.perf_counter()
        for _ in range(reps):
            f()
        sync()
        return (time.perf_counter() - t) * 1e3 / reps

    def cast():
        return torch.autocast(dev.type, dtype=torch.float16, enabled=a.amp)

    print(f"\n{'layer (3x3x3)':>18} {'fwd':>8} | {'wgrad':>9} {'xgrad':>9}")
    layers = [(1, base, cube)]
    for l in range(levels):
        c, side = base << l, cube >> l
        layers += [(c, c, side), (2 * c, c, side), (c, 2 * c, side // 2)]
    for i, o, side in layers:
        if side < 2:
            continue
        conv = nn.Conv3d(i, o, 3, padding=1).to(dev).to(memory_format=fmt)
        x = torch.randn(batch, i, side, side, side, device=dev).to(memory_format=fmt)

        def fwd():
            with torch.no_grad(), cast():
                conv(x)

        def back(wanted):
            xi = x.clone().requires_grad_(wanted)

            def run():
                conv.zero_grad(set_to_none=True)
                xi.grad = None
                with cast():
                    y = conv(xi).float().sum()
                y.backward()

            return timed(run)

        f = timed(fwd)
        w, both = back(False), back(True)
        print(f"{f'{i}>{o} @{side} b{batch}':>18} {f:>8.2f} | {w - f:>9.2f} {both - w:>9.2f}")

    net = Net(base, levels).to(dev).to(memory_format=fmt)
    print(f"\n{sum(p.numel() for p in net.parameters())} parameters")
    opt = torch.optim.Adam(net.parameters(), lr=4e-4)
    scaler = torch.amp.GradScaler(dev.type, enabled=a.amp and dev.type == "cuda")
    x = torch.randn(batch, 1, cube, cube, cube, device=dev).to(memory_format=fmt)
    t = torch.randn(batch, 1, cube, cube, cube, device=dev).to(memory_format=fmt)

    def loss():
        with cast():
            d = net(x).float() - t
        return (d * d).mean()

    def step():
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss()).backward()
        scaler.step(opt)
        scaler.update()

    def back():
        opt.zero_grad(set_to_none=True)
        loss().backward()

    def fwd():
        with torch.no_grad(), cast():
            net(x)

    for _ in range(3):
        step()
    full, fb, f = timed(step), timed(back), timed(fwd)
    print(f"\n{'network':>18} {'forward':>10} {'fwd+back':>10} {'step':>10}   (ms)")
    print(f"{'torch':>18} {f:>10.1f} {fb:>10.1f} {full:>10.1f}")


if __name__ == "__main__":
    main()
