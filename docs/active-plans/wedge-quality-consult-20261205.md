# Consult: close the missing-wedge quality gap to IsoNet2

2026-12-05. A brief for two independent reviewers. Read it, read both code
bases, read the literature, and say what to change so that tmv's
missing-wedge filling becomes **as accurate as IsoNet2 or better**, keeping
the speed we have. Analysis only: **do not run long GPU jobs, do not
push, do not edit this repository's main checkout** (a scratch git worktree
of your own for reading or tiny CPU checks is fine).

## 1. Where we are (measured, same GPU: RTX 5080 on leehowpc WSL)

Data: EMPIAR-10164 TS_01 (HIV VLPs). Even/odd frame halves → two half
tomograms; bin4 = 21.6 Å/voxel, 231×239×120.

**Held-out-tilt test (the accuracy test that matters).** Reconstruct from
tilts −58…+39°, hold out the 7 measured views at +42…+62°, project each
method's result at the held-out angles and compare with the measured
held-out images: projection FRC averaged over 0.05–0.25 cycles/pixel. The
held-out views fall in the reconstruction's wedge, so this scores what was
filled in against real measurements.

| method | held-out FRC | XZ closure | training time |
|---|---|---|---|
| WBP (nothing filled) | 0.362 | 0.67 | – |
| IsoNet2 denoise only | 0.409 | – | – |
| **IsoNet2 n2n** (unet-medium 24 M params, 600 cubes 96³/epoch, 30 epochs, batch 2, 9.4 GB) | **0.799 ± 0.025** | 0.79 | ~44 min |
| tmv product now (refill, cube 64, base 16, 3 levels, 3×1400 steps, batch 4) | 0.725–0.738 (± 0.033) | 0.92–0.94 | 7–11 min |
| tmv, 4200 vs 9000 steps | 0.710 vs 0.709 | | |
| tmv, restore_low on/off | 0.738 vs 0.740 | | |
| tmv, cube 64, base 32, 4 levels | 0.7085 | 0.87 | |
| tmv, cube 96 / base 32 / 4 levels | not finished (was too slow then; now 0.61 s/step, feasible) | | |
| tmv old (no refill, DeepDeWedge 2/3 + ICECREAM 1/3) | 0.709 | 0.55 | 58 min |

So: more steps, a bigger net at cube 64 and low-frequency restore do **not**
move us. Something structural differs.

**Phantoms with ground truth** (`examples/wedge_d1.rs`, mode `phantom_shapes`:
round shells, sheets, rods, blobs, each in random orientations; scored
against truth). "mc" = correlation with the truth inside the missing
wedge; "roundness" = how much non-round objects get rounded by the
filling (a hallucination).

| | held-out FRC | sheets mc | round mc | rods mc | blobs mc | roundness ↓ |
|---|---|---|---|---|---|---|
| IsoNet2 | 0.916 | 0.59 | 0.984 | 0.95 | 0.977 | 0.34 |
| tmv | 0.91 | 0.38–0.47 | (see report) | | | 0.22–0.33 |

The biggest gap is **flat objects (sheets / membranes)**, which is exactly
what cryo-ET users care about.

Full numbers, plots and run logs: Mac
`~/Downloads/denoise-compare-20261203/report.md` (appendices B–E) and
`RESUME-20261204.md`; raw runs on leehowpc WSL `/home/box/denoise-compare/`.

## 2. Our implementation (Rust, Burn + CubeCL; Metal, Vulkan, CUDA)

Code: `Leehow/TifMrcView` main (8ee56ed). Mac clone
`/Users/haoli/leehow/tifview` (`git fetch && git worktree add` a scratch copy
at origin/main).

- `src-tauri/src/wedge.rs` — everything below. Module doc at the top.
  - `TrainConfig` (~l.718) and the product settings in
    `src-tauri/src/tomo/pipeline.rs::halves_config` (~l.592): refill on,
    signal cubes on, 3 iterations; ≥11 GB card: cube 64 × 1400 steps,
    count 240, batch 4 (6 at ≥20 GB); Mac / small cards: cube 48.
    lr 4e-4, base 16, levels 3, omega 2.
  - `rotations()` (~l.436): **only the 20 right-angle cube rotations** that
    move the wedge. No arbitrary-angle rotation, no interpolation.
  - `halves_stretch` (~l.1119) / `refill_loss`: per step, for bh pairs:
    network guess on each half (no grad) → wedge of the cube filled with
    the guess plus noise at the data level → turn by a right-angle
    rotation → cut the wedge again (Fourier mask from the actual tilts) →
    input; target = the other half's filled, turned cube. Loss =
    `spectral_error` (~l.1025): Σ w·|F(pred − target)|² with w = 1 on
    measured, omega (2) in the wedge, each part normalised.
  - Network: 3D U-Net, nearest-up + conv, zero-init head (starts as
    identity), leaky ReLU, loss only on the cube middle.
  - `signal_cubes` (~l.505): cubes where the halves agree, away from edges
    and gold.
  - `trust_map` + held-out check (`tomo/quality.rs`): our own self-test,
    the thing IsoNet2 lacks — keep it.
- `src-tauri/src/conv_grad.rs` — custom conv forward/backward kernels
  (speed only; verified equal to Burn, `examples/conv_check.rs`).
- `src-tauri/src/wedge_d1.rs` + `examples/wedge_d1.rs` — the research bench
  (phantoms, holdout, alternative losses: mode a = product, b = projection-
  target loss, which was unstable).
- `examples/wedge_holdout.rs` — the held-out-tilt test above.

## 3. IsoNet2

- Installed on leehowpc WSL (`/home/box/cryoet`, source `env.sh`; locate the
  IsoNet2 package with `pip show -f` / `python -c "import IsoNet2,
  inspect; print(inspect.getfile(IsoNet2))"` or similar inside that env).
  Read its training loop, data preparation (subtomogram extraction, masks,
  normalisation), rotation/augmentation, refill, noise, CTF handling, loss
  and network. Also check its public GitHub repository for the same version.
- Paper: bioRxiv 2025.12.09.693325. Earlier notes (second-hand, verify): it
  refills the wedge with the frozen network's prediction plus noise
  `σ² = Var(v0−v1) − Var(f(v0)−f(v1))`, multiplies by CTF, rotates and
  re-cuts, target = rotated refilled volume of the other half; wedge term
  ω = 200 (sometimes 20); 4-level U-Net base 32, 96³ (up to 128³),
  ~3000 subtomograms, 50–100 epochs, mixed precision, ~5 Å pixels
  recommended.

## 4. Literature to check (arXiv ids; fetch the PDFs)

IsoNet (Liu 2022, Nat Commun), IsoNet2 (bioRxiv 2025.12.09.693325),
DeepDeWedge (2311.05539), ICECREAM (2501.15246), Equivariant Splitting
(2510.00929), Sparse2Inverse (2402.16921), 2403.02182, 2510.23317,
2001.11801, CryoLithe, CryoGEN, CryoETGS, Ice-TIDE, MBIR 2019 leave-one-out.
Search for anything newer (2025–2026) on missing-wedge correction,
self-supervised limited-angle tomography, equivariant imaging.

## 5. Questions

1. **Root cause.** From reading both codes side by side, list every
   difference that could explain held-out FRC 0.73 vs 0.80 and sheets
   0.4 vs 0.59. Rank them by how likely each is, with the line numbers on
   both sides. Candidates we suspect but have not tested:
   - right-angle rotations only (20) vs IsoNet2's / DeepDeWedge's
     arbitrary SO(3) rotations — with 20 rotations, a sheet in the XY plane
     can only ever be seen at 0° or 90° to the beam;
   - wedge weight ω 2 vs 200, and loss in Fourier (normalised parts) vs
     IsoNet2's real-space loss;
   - field of view: cube 64 vs 96 voxels (physical size), U-Net depth 3 vs 4
     (receptive field), base 16 vs 32 — we only tried base 32 at cube 64;
   - number and choice of training cubes (240 signal cubes vs 600/epoch);
   - normalisation, refill noise level, how often the refill is updated;
   - CTF handling (IsoNet2 puts CTF in the loop);
   - the binary wedge mask vs anything soft.
2. **Proposals.** For each change worth trying: what to change in our code
   (file, function), the expected effect and why, the cost in speed, and
   the cheapest experiment that would confirm or kill it with our harness
   (phantom_shapes ~minutes, TS_01 holdout ~10 min). Order them as an
   experiment plan.
3. **Beyond IsoNet2.** Ideas from the literature (or your own) that could
   take us past IsoNet2 rather than just level with it, given what we
   have that it doesn't: raw frame halves, per-tilt images and CTF, the
   held-out check and trust map, our own GPU kernels.
4. Anything in our implementation that looks wrong (a bug), not just
   different.

## 6. Output

Write one Markdown report to
`~/Downloads/denoise-compare-20261203/consult/<your-name>.md` (codex.md or
agy.md), in English, with file:line references and paper citations.
Mark each claim as **read in code / read in paper / inferred**. Keep it
under ~4000 words; put the ranked experiment plan first.
