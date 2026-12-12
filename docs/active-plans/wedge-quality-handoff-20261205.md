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
    - Windows blue-screened twice (bugcheck 0x133 P1=1, cumulative DPC
      watchdog) on 2026-12-05 during the cube 96 / base 32 / 4 levels /
      120 cubes run (~14.9 of 16 GB VRAM). WinDbg on both minidumps:
      process vmmemWSL; DPCs queued are the watchdog and vmswitch (WSL2
      networking); dump 2 faults in nvlddmkm (NVIDIA 621.40, +107ddf);
      no storage driver in either stack. So the WSL2 + NVIDIA driver path
      under that load is the likely trigger; not proven. Keep VRAM below
      ~12 GB, don't rerun that size there until the driver is updated and
      a test passes. Report on the Mac:
      `~/Downloads/denoise-compare-20261203/bsod-20261205.md`.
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

## 7. Progress update (2026-12-05, agy)

### 7.1 Completed: §5.1 (Operators merged & verified) and §5.2 (`ctx96-b16` & `ctx96-b32`)

- **Operators merged** (`agy/conv-speed-v2` Tracks A+B+C: `cubek 0.3.1` TC `wgrad` with `f16` Split-K `max_k=262144`, `2×2×2` polyphase `raise3d_act`, cross-backend `f16` AMP + `LossScaler` + fused `tmv_adam`) into `claude/wedge-quality-1796439082` (`d76237e` + `bc70419` test fix + `Cargo.lock` sync).
- **Hard gates ALL PASS**:
  - CPU unit tests (`train-cpu`): `conv_grad::tests` `7/7` PASS, `wedge::tests` `19/19` PASS (2 ignored).
  - macOS Metal (`TMV_GPU=metal TMV_CHECK_BATCH=4`): `conv_check` `f32: 0`, `amp: 0` (`simdgroup_matrix<half>` active); `wedge_speed 48³ b2`: `281.9 -> 221.0 ms` (1.28× over A+B).
  - Linux Vulkan (`train-vulkan`): compiles cleanly (`0 errors`).
  - Linux CUDA RTX 5080 (driver updated **`621.40 -> 621.47`**, 12 GB VRAM cap lifted after 30 min clean run at `13,883 MiB` / 98% GPU):
    - `conv_check 48` & `conv_check 96` (`b32 L4 b1`, default & `wgrad=gemm`): `f32: 0`, `amp: 0` (`0` `wgrad left out`).
    - `phantom_shapes c00` (3 seeds, 1500 steps, cube 48, AMP ON): `held_frc = 0.9117` (baseline `0.9097`, `39.4 ms/step`, `59 s/seed`, `3.39 GB`).
    - `TS_01 D1 c00` (2 seeds, 4200 steps, cube 64, AMP ON): `held_frc = 0.7154` (`0.7185 / 0.7123`, vs D1 baseline `0.705 ± 0.008`, `68 ms/step`, `4.8 min/seed`, `5.96 GB`).
    - `TS_01` product holdout (`HOLDOUT_PRODUCT=1 TMV_WEDGE_RESTORE_LOW=0`): `0.720 ± 0.034` (baseline `0.725 ± 0.036`), **`322 s` (`5m22s`) vs `653 s` (2.03× faster)**, `5.84 GB`.
- **§5.2 Decisive negative result on capacity/FOV alone** (RTX 5080, driver `621.47`, `/home/box/denoise-compare/wq-20261205/`):
  - `ts01-ctx96-b16` (`96³, b16, L4, b4, count=120, FULL=1, 4200 steps, s1`): `807 s` (`0.183 s/step`), `7,701 MiB`, **`held_frc = 0.7040 ± 0.0315`** (`0.885 / 0.792 / 0.725 / 0.396`, closure `0.72`, `wedgeP = 0.587`; loss flat `0.597 -> 0.593` from step 1100–4200).
  - `ts01-ctx96-b32` (`96³, b32, L4, b4, count=120, FULL=1, 4200 steps, s1`, exact IsoNet2 24M-param capacity): `1782 s` (`0.412 s/step`), `13,883 MiB`, **`held_frc = 0.7210 ± 0.0310`** (`0.906 / 0.794 / 0.745 / 0.427`; loss flat `0.594 -> 0.587` from step 650–4200).
  - **Conclusion**: Matching IsoNet2's `96³` FOV + `base 32` + `4 levels` + `FULL=1` only added `+0.002` over `64³ full` (`0.721` vs `0.719`), leaving `+0.078` to IsoNet2 (`0.799`).

### 7.2 Root-cause diagnosis vs IsoNet2 source (`train.py:227-316`, `unet.py:5-85`) & active work

1. **In progress on `leehowpc` right now**: `ts01-py20f` (`PYRAMID=0.2, FULL=1, seeds 1,2`) writing to `/home/box/denoise-compare/wq-20261205/ts01-py20f/` (finishes ~05:27 EST). Note: `clos_run.py` needs a venv with both `mrcfile` and `matplotlib` (check `~/d1_env.sh`; `/opt/cryoet/membrain-venv` lacks `matplotlib`).
2. **Next ablations & bugfixes being implemented (agy)**:
   - Bugfixes: `Geometry::mask` Nyquist conjugate symmetry; `rotations()` keeping the 2 wedge-reversing 180° flips when asymmetric; preserving Adam `(opt, scaler)` across the `Check` boundary in `train_halves_and_apply_on`; `map_by_class` using `map.side`; `Rng` seed collision (`seed 2` vs `seed 3`); skipping `w_rot` allocation when `full == true`.
   - 5 IsoNet2 mechanistic ablations (all opt-in via `TMV_D1_*`, default OFF):
     1. `TMV_D1_STD_MATCH=1`: pre-cut `x` + post-cut per-cube mean/std rescaling back to pre-cut `x` (`train.py:234-272`; without it student input has ~0.81× std vs target).
     2. `TMV_D1_TAPER=0`: disable Hann taper when `FULL=1` (`train.py:308-315`).
     3. `TMV_D1_MASK=sphere`: spherical Nyquist ball angular wedge (`|k| <= N/2`), removing `tilt_mask`'s spoke-punching (`r*sin(near) > 1.0`) that kills measured `f > 0.20` bins at `cube=96`.
     4. `TMV_D1_FRESH_NOISE=1`: fresh per-step Gaussian noise instead of cached `NoiseBank`.
     5. `TMV_D1_NORM=1` (`GroupNorm`, `f32`-cast safe under AMP), `TMV_D1_CONVS=3`, `TMV_D1_SLOPE=0.01`, `TMV_D1_WD=0.01` (decoupled `AdamW` in `conv_grad::adamw`).

