# Handoff: missing-wedge quality (close the gap to IsoNet2)

2026-12-05. For the next agent (agy). The goal, status, measured results,
code, how to run things, and the plan. Read the whole file first.

## 0. Goal and rules

- **Goal:** tmv Pro's missing-wedge filling should be **at least as
  accurate as IsoNet2** on real data, scored by the held-out-tilt test
  (§2), without losing our speed advantage.
- **Rules:**
  - Must run on Metal, Vulkan and CUDA. No CPU training for users (CPU
    only as a unit-test backend).
  - Use `[skip ci]` on dev pushes.
  - Never use amax (it is reserved for benchmarks).
  - **leehowpc limits:**
    - Windows blue-screened twice (bugcheck 0x133, DPC_WATCHDOG_VIOLATION)
      on 2026-12-05 during the cube 96 / base 32 / 4 levels / 120 cubes run
      (~14.9 of 16 GB VRAM). **The cause is not proven.** 0x133 means a
      driver held the CPU too long. Likely suspects are the NVIDIA driver
      under long saturated load, or the storage driver (Disk 1 logs I/O
      retries, a known 0x133 cause). Full VRAM alone usually gives a TDR
      (0x116/0x117), and a power fault usually gives a plain reset
      (Kernel-Power 41) or 0x124. Read `C:\Windows\Minidump` with WinDbg
      `!analyze -v` to see which driver it was. Until then, keep VRAM below
      ~12 GB and don't rerun that size there.
    - Its WSL root disk is ~96 % full. Clean build outputs only, never
      data or results.
    - Disk 1 (WD 1 TB SATA SSD) logs many I/O retries. Long jobs may be
      killed by WSL restarts, so write results as you go and make queues
      resumable.
  - Don't merge to `main` without telling the user. Before merging any
    change to the conv code, `examples/conv_check.rs` must show 0 BAD on
    CUDA and Metal (a CUDA pitched-memory bug once broke training silently).

## 1. Where the code is

- Branch **`claude/wedge-quality-1796439082`** (head fbf0403), on top of
  main 8ee56ed (PR #174 merged: refill training, checks, 4× faster conv).
- `src-tauri/src/wedge.rs`:
  - `TrainConfig` gains `full_loss` and `free_turns` (both off by default,
    so the app is unchanged).
  - New functions:
    - `free_turns` / `free_turn_dev`: any-angle rotation, one gather of
      trilinear neighbours on the card, with the measured mask turned
      likewise. Tested: a quarter turn equals the exact right-angle turn
      and its mask.
    - `cut_wedge`: removes a tomogram's own wedge, plane by plane, with a
      Hermitian mask. Tested.
    - `fill_wedge_low`: fills the low-frequency part of the wedge from a
      coarser result.
  - The refill step in `halves_stretch` (`refill_loss`) uses `full_loss`
    and `free_turns`.
- `src-tauri/src/wedge_d1.rs` (research bench):
  - `Config` gains `full`, `free`, `precut` and `known_low`.
  - New `run_pyramid` (two scales).
- `src-tauri/examples/wedge_d1.rs`: env switches `TMV_D1_FULL`, `TMV_D1_FREE`,
  `TMV_D1_PRECUT`, `TMV_D1_PYRAMID`, `TMV_D1_COARSE_CUBE` (documented at the
  top of the file).
- `src-tauri/examples/wedge_holdout.rs`: product path (`HOLDOUT_PRODUCT=1`)
  takes `HOLDOUT_FULL` / `HOLDOUT_FREE`.
- Product settings: `tomo/pipeline.rs::halves_config` (cube 64 × 3×1400
  steps, 240 cubes, base 16, 3 levels on ≥11 GB cards; cube 48 on Mac).
- CPU tests: `cargo test --lib --features pro wedge` (all pass at fbf0403).

## 2. The yardstick

- **Data:** EMPIAR-10164 TS_01, even/odd frame halves, bin4 = 21.6 Å per
  voxel.
- **Held-out-tilt test:** reconstruct from −58…+39°, hold out the 7
  measured views at +42…+62°, project the result there, and compare with
  the measured images. Score = projection FRC over 0.05–0.25 cycles per
  pixel, also reported per band (0.02–0.05 / 0.05–0.1 / 0.1–0.2 / 0.2–0.35).
  One evaluation has SE ≈ 0.03, so differences below ~0.03 are noise.
- **Closure** (XZ circles closing) is a coarse second measure; look at the
  XZ PNGs too.
- **Data on leehowpc WSL:**
  - aligned stacks: `~/d1-out/ts01-prep/aligned_even.mrc`,
    `aligned_odd.mrc`, `tilts.tlt`;
  - runs: `/home/box/denoise-compare/`;
  - the round below: `wq-20261205/` (see its `RESUME.md`; a copy is on the
    Mac at `~/Downloads/denoise-compare-20261203/RESUME.md`).
- **D1 TS_01 settings used throughout:** `TMV_D1_DATA=stacks`, cube 64,
  base 16, levels 3, 4200 steps, count 240, batch 4, `TMV_D1_HOLD=42,62`,
  thickness 120, seeds 1,2.
- **Fairness check done:** IsoNet2's 0.799 also averages net(even) and
  net(odd) (`isonet.py:438-461`), with no deconvolution. Same crop and
  band as ours. The comparison is fair.

## 3. Results so far

| run (TS_01, held-out FRC) | D1 bench | product path |
|---|---|---|
| baseline | 0.705 ± 0.008 | 0.725 ± 0.036 |
| `full` (IsoNet2's plain whole-cube MSE) | 0.719 | **0.743** |
| `free` 0.2 (any-angle turns) | 0.713 | – |
| `full` + `free` | 0.718 | 0.731 |
| `precut` | 0.708 | – |
| `precut` + `full` + `free` | 0.712 | – |
| two scales, `PYRAMID=0.2` (coarse scale alone 0.695) | 0.729 | – |
| **IsoNet2 n2n** (24 M params, 96³, 30 epochs, ~44 min) | **0.799** | |
| WBP (nothing filled) | 0.36 | |

- **Phantoms** (`phantom_shapes`, 1500 steps, cube 48, 3 seeds):
  - `full` + `free` reaches IsoNet2: held-out 0.918 vs 0.916; sheets
    in-wedge correlation 0.595 vs 0.589.
  - Rods and blobs are still made rounder (rod fidelity 0.90 vs 0.997).
  - **These phantom gains did not carry over to TS_01.**
- **Closure:** `full` lowers it (0.90 → 0.74–0.82) without a better held-out
  FRC, so `full` is not yet proven better. The two-scale run also lowers
  closure (0.83) and fills less (wedgeP 0.34 vs 0.74), i.e. it fills more
  conservatively.
- **Not run:** a large field of view. cube 96 / base 32 / 4 levels crashed
  Windows (VRAM). **Capacity and context (IsoNet2: 24 M params, 96³; ours:
  1.7 M, 64³) are now the main untested suspect.**
- **Speed** (5080): ours ~0.05 s/step at cube 48 and ~0.1 s/step at cube 64
  in the bench. Product TS_01: wedge training ~7 min, whole pipeline 8 m 34 s.
  IsoNet2 ≈ 0.29 s/step at 96³ with f16.

## 4. Consult reports

From 2026-12-05, both on the Mac at `~/Downloads/denoise-compare-20261203/consult/`:
- `codex.md` (gpt-6.2-astra) and `agy.md` (gemini-4-carbon-high).
- Brief: `docs/active-plans/wedge-quality-consult-20261205.md`.
- Their top three ideas (loss support, rotation variety, input pre-mask)
  are all tested above.
- Not yet tested from their lists:
  - normalisation layers / 3 convs per block / AdamW (agy E3);
  - the Adam reset at the iteration boundary (agy; verify in
    `halves_stretch`: `opt` is created once per stretch);
  - map_by_class using an unrounded side (both flagged this; check
    `wedge_d1::map_by_class` vs `trust_map`'s power-of-two rounding);
  - `rotations()` dropping 4 turns that help an asymmetric wedge (both
    flagged);
  - D1 seeds sharing one cube-picking stream (codex);
  - Nyquist-plane conjugate weights in `tilt_mask` (agy).

## 5. Plan (in order)

1. **Merge the user's new U-Net operators** (their own agy work, in another
   worktree) into this branch. Then check:
   - conv_check 0 BAD on CUDA (leehowpc) and Metal (Mac);
   - Vulkan compiles;
   - phantom c00 ≈ 0.911 / held 0.91;
   - TS_01 D1 c00 ≈ 0.705.

   Note the new s/step and peak VRAM (f16 / fusion should cut both).
2. **Context and capacity, within 12 GB:**
   - ctx96: cube 96, base 16, levels 4, count 120, `FULL=1`. The script
     `~/wq_ctx.sh` is ready on leehowpc. Log nvidia-smi every 10 s and stop
     above 12 GB.
   - Then base 24 or 32 if memory allows with the new operators.
   - This is the step most likely to close the gap. If cube 96 helps,
     consider cube 80 for 8–12 GB cards.
3. **Finish the two-scale runs:** `py20f` (`PYRAMID=0.2`, `FULL=1`) and
   `py12` (`PYRAMID=0.12`). Seed 1 of py20f was killed at 8000/8400.
4. **The cheap leftovers from §4:** the 4 dropped turns, the Adam reset,
   normalisation layers. Phantom first (~4 min per config), then TS_01.
5. **Product:** turn on only what beats the baseline on TS_01 by more than
   ~0.03 (or consistently over 2 seeds and both benches) in
   `halves_config`. Re-run the product `tmv tomo` on TS_01 (check total
   time and that the trust map still works). Then open a PR (body starts
   with the attribution lines the repo uses) and tell the user before
   merging.
6. **Mac test build** after merge: version `0.7.338-local.N` with the next
   free N. Follow CLAUDE.md:
   - sync origin/main first and merge the other active branches;
   - keep one Pro in /Applications;
   - the user quits the running Pro themselves (auto-mode refuses);
   - the SSH engine must be built in a manylinux_2_34 container, or
     reported as needing glibc 2.39.

   This build should also carry PR #175 (the glibc message, already on
   main).
7. **Later (user ideas, agreed):**
   - coarse-to-fine bin4 → bin2 → bin1, each level filling only its new
     band, with a per-band held-out check deciding where to stop;
   - a projection target with per-tilt CTF at ≤10 Å voxels.

   Possible paper contribution: measuring how much high-frequency fill is
   real.

## 6. Commands

```
# leehowpc WSL, build (shared target dir)
cd ~/tmv-wqN/src-tauri && CARGO_TARGET_DIR=/home/box/tmv-target nice cargo build --profile fast --no-default-features --features pro --example wedge_d1
# (CUDA_PATH must point at cuda-12.8, as in the earlier runs)

# D1 TS_01 run (add the switches under test)
TMV_D1_DATA=stacks TMV_D1_EVEN_STACK=~/d1-out/ts01-prep/aligned_even.mrc TMV_D1_ODD_STACK=~/d1-out/ts01-prep/aligned_odd.mrc \
TMV_D1_TLT=~/d1-out/ts01-prep/tilts.tlt TMV_D1_THICKNESS=120 TMV_D1_HOLD=42,62 TMV_D1_MODE=a TMV_D1_SEEDS=1,2 \
TMV_D1_STEPS=4200 TMV_D1_CUBE=64 TMV_D1_BASE=16 TMV_D1_LEVELS=3 TMV_D1_COUNT=240 TMV_D1_PROBE=0 \
TMV_D1_OUT=/home/box/denoise-compare/<round>/<cfg> /home/box/tmv-target/fast/examples/wedge_d1

# phantom
TMV_D1_DATA=phantom_shapes TMV_D1_MODE=a TMV_D1_SEEDS=1,2,3 TMV_D1_STEPS=1500 TMV_D1_CUBE=48 TMV_D1_PROBE=0 ...

# conv correctness
cargo run --profile fast --features pro --example conv_check
```

Check the exact stack paths against `RESUME.md` and the earlier `run.txt`
files before running. The commands above are as recorded, not re-verified.
