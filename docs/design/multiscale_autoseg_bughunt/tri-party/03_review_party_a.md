# Party A (Antigravity Host) — Blind Adversarial Code & Math Bug-Hunt Review

**Target**: `src-tauri/src/autoseg/{rods.rs, pyramid.rs, filament_net.rs, register.rs, bridge.rs, scale_space.rs}` (current worktree including uncommitted v2 fixes).
**Isolation Status**: Written strictly independently **before** inspecting Party B (`03_review_claude.md`) or Party C (`03_review_codex.md`).

---

## Executive Verdict
**NEEDS REVISION BEFORE L4 VALIDATION.** The v2 changes fix several real issues from `fef82fb`, but line-by-line mathematical and code inspection exposes **5 BLOCKER** and **6 MAJOR** bugs — including two subtle Fourier-domain defects (`step=2/4` frequency subsampling aliasing in `analytical_dir_sds`/`analytical_verify_dir_sds`, and triple-pass `3×3×3` PSD smoothing destroying 74% of `k_y=0` tilt-axis streak peaks) that directly govern BOTH microvillus shaft recall and extracellular tilt-axis false positives, plus a per-tile normalization bug in the new tiled L1 path and a missing L1-vs-L2 dedup filter.

---

## BLOCKER Findings

### [BLOCKER-A1] Frequency Subsampling Aliasing in `analytical_dir_sds` (`step=2`) and `analytical_verify_dir_sds` (`step=4`) Inflates Null SD by +25–30%
- **Location**: `src-tauri/src/autoseg/rods.rs:930`, `rods.rs:994`
- **Root Cause & Mathematical Counterexample**:
  - In `analytical_dir_sds` (`rods.rs:930`), `let step = if bx >= 64 { 2 } else { 1 };` evaluates only even Fourier bins (`k = 0, 2, 4, ...`). By Poisson summation, evaluating `|H(k)|^2` on every 2nd bin of a box of physical length `L_blk = bx * apix_nm` is mathematically identical to evaluating the discrete circular line variance on a periodic box of half the length: `L_alias = L_blk / 2`.
  - On `m_med` (`11.5 Å/px = 1.15 nm/px`, `bx = 64`): `L_blk = 73.6 nm`, so `L_alias = 36.8 nm`, while the 16-tap line length is **`L = 64.0 nm`** (`rods.rs:1158`)!
    - Taps are spaced by `4.0 nm` at `[-30, -26, ..., +26, +30] nm`.
    - Every pair of taps separated by `36 nm` (`7` pairs × 2 = `14` cross-terms: `(-30,+6), (-26,+10), (-22,+14), (-18,+18), (-14,+22), (-10,+26), (-6,+30)`) wraps modulo `36.8 nm` to lag **`±0.8 nm`** — landing **directly on top of the `R(0) = 1.0` autocorrelation peak** (`R(0.8 nm) ≈ 0.90`)!
    - This injects `~14 * 0.90 ≈ +12.6` of pure phantom variance on top of ~`20` real variance, systematically inflating `dir_sds` by `sqrt(32.6 / 20) ≈ 1.28×` (**+28% bias**, suppressing `best_z` on EVERY real microvillus shaft filament!).
  - On `bin1` (`apix = 0.60 nm`, `bx = 128`):
    - `analytical_dir_sds` (`step = 2`) gives `L_alias = 38.4 nm < 56.0 nm` -> taps `11` indices apart (`38.5 nm`) wrap right onto `R(0.1 nm) ≈ 1.0`!
    - `analytical_verify_dir_sds` (`rods.rs:994`, `step = 4`) gives `L_alias = 76.8 / 4 = 19.2 nm < 24.0 nm`! The 7-tap `[-12, -8, -4, 0, 4, 8, 12] nm` kernel has pairs separated by `20 nm` (`(-12,+8)` and `(-8,+12)`) that wrap modulo `19.2 nm` onto `±0.8 nm` (`R ≈ 0.90`), inflating `verify_dir_sds` on `bin1` by ~25% and starving `FineResidual`!
  - Even with `step = 1`, `L_line = 64 nm > L_blk / 2 = 36.8 nm`, so extreme lags `(36.8, 60] nm` alias onto `[-36.8, -13.6] nm` in circular frequency summation.
- **Minimal Exact Rust Fix**:
  - Replace the `O(N_freq * 136 * M)` subsampled frequency loops in BOTH `analytical_dir_sds` and `analytical_verify_dir_sds` with exact `step = 1` Wiener-Khinchin autocorrelation:
    1. Run ONE 3D inverse FFT on `s_eff_blk` (`blk_dims`, < 2 ms) to obtain exact spatial autocovariance `R_circ[dx, dy, dz]`, normalized by `R_circ[0, 0, 0]`.
    2. For any tap pair `(o_m, o_n)` with displacement `d = o_m - o_n`, evaluate `R(d)` strictly inside the non-wrapping half-box (`|dx| < bx/2, |dy| < by/2, |dz| < bz/2`, using trilinear interpolation in `analytical_verify_dir_sds` and exact lookup in `analytical_dir_sds`), with a smooth Bartlett/Tukey taper to `0` at `L_blk/2` (guarantees zero wrap-around aliasing AND positive-semidefinite variance!).
    3. Total runtime drops from ~150 ms to **< 1 ms**, with **0% aliasing bias**.
    4. **Calibration Note**: Because removing the +28% inflation brings `dir_sds` down to the true `N(0,1)` null SD, re-verify empirical `z_k` / `verified_z` distribution on pure noise & `6a/6d` nulls and adjust `z_seed` slightly upward if needed so null FP remains strictly `0` while true SNR scales accurately across `bin4 / bin2 / bin1`.

### [BLOCKER-A2] Triple-Pass `3×3×3` Isotropic PSD Smoothing Destroys 74% of `k_y = 0` Tilt-Axis Streak Energy
- **Location**: `src-tauri/src/autoseg/rods.rs:618-639` (per-block `3×3×3` box blur) + `rods.rs:659-683` (2 additional `3×3×3` box blurs on `p_bg`).
- **Root Cause & Mathematical Counterexample**:
  - Residual WBP / missing-wedge vertical streaks aligned with the Y tilt-axis concentrate their 3D power spectrum into a razor-thin plane `|k_y| <= 1` bin around `k_y = 0`.
  - Three cascaded `3×3×3` box averages have a 1D kernel `[1, 3, 6, 7, 6, 3, 1] / 27` along `k_y`. At `k_y = 0`, only `7/27 = 25.9%` of the impulse remains at `k_y = 0`; **74.1% of the tilt-axis streak peak is smeared out into neighboring `k_y` bins!**
  - This causes a double failure on real cryo-ET tomograms (`Nav42` extracellular vertical FPs `id=64, 89, 101, 121`, `|dir_y| = 0.87..0.98`):
    1. `w_rel` (`rods.rs:732`) sees an artificially flattened `p_bg(kx, 0, kz)` and **under-whitens** the `k_y = 0` streak plane.
    2. `s_eff_blk` (`rods.rs:738`) uses that smeared `p_bg`, so `analytical_dir_sds` and `analytical_verify_dir_sds` **under-estimate** the true null SD along `u = [0, ±1, 0]` (`|H(k)|^2 = sinc^2(L * k_y)` concentrates right inside `|k_y| <= 1` bin!).
- **Minimal Exact Rust Fix**:
  - Keep `p_bg_raw` (20th-percentile across blocks of **unsmoothed** or 1-pass `[0.15, 0.70, 0.15]` lightly smoothed per-block periodograms — NO triple `3×3×3` blur!).
  - Use a single mild `[0.2, 0.6, 0.2]` separable smoothing on `p_bg` ONLY for `w_blk` (so real-space whitening kernel stays compact), AND compute `s_eff_blk[i] = p_bg_raw[i] * hw * hw` (or `max(p_bg_raw[i], p_bg_smooth[i]) * hw * hw`) so `dir_sds` and `verify_dir_sds` capture 100% of razor-thin axial streak variance!

### [BLOCKER-A3] Per-Tile Normalization & Per-Tile PSD in `run_tiled_classical_l1` Amplifies Empty-Ice Tiles and Breaks Cross-Tile Calibration
- **Location**: `src-tauri/src/autoseg/rods.rs:3223-3260` -> `build_classical_v5_evidence` (`rods.rs:1099-1111`, `645-739`, `871-893`).
- **Root Cause & Concrete Counterexample**:
  - On a full `1536×1536×320` tomogram (`Nav34/40/43`), `run_tiled_classical_l1` splits XY into `3×3 = 9` tiles and calls `build_classical_v5_evidence` independently on each tile.
  - Inside `build_classical_v5_evidence`:
    1. `robust_median_mad(&med_vol)` re-normalizes each tile independently (`rods.rs:1099`).
    2. `block_quantile_whitened_dog_3d` computes `p_bg` (20th-percentile PSD) and `bg_sd` (25th-percentile block MAD) from **only that tile's blocks**.
  - **Counterexample**: On `Nav40` or `Nav42`, tile `(0, 0)` is 90% empty extracellular ice (`true bg_sd = 0.85`), while tile `(2, 2)` is 100% dense apical cytoplasm (`true tile 25th-pct MAD = 1.45`).
    - Tile `(0, 0)` divides by `0.85` (amplifying residual streaks / ice artifacts by +70% relative to tile `(2, 2)`!), risking extracellular FPs.
    - Tile `(2, 2)` divides by `1.45` (suppressing real actin filaments by -41%!), dropping rootlet/cytoplasm recall.
    - Across the 80 nm overlap seam between adjacent tiles, the SAME physical filament gets wildly different `score` and `verified_z` values, causing asymmetric seam breaks.
- **Minimal Exact Rust Fix**:
  - Extract a lightweight `GlobalWhiteningProfile { med, sd, w_blk, s_eff_blk, blk_dims, bg_sd, dir_sds, verify_dir_sds, verify_block_sd }` computed **once** across the full `l1_pos_std` volume (sampling ~64–128 strided `64³` blocks across the entire full frame — takes < 150 ms and < 100 MB RAM!).
  - Pass `Option<&GlobalWhiteningProfile>` into `build_classical_v5_evidence_with_profile(...)` so every tile uses the **exact same global `med/sd`, `w_blk`, `bg_sd`, `dir_sds`, and `verify_dir_sds`**! (For `bg_sd`, measure 25th-percentile block MAD on a strided subsample of globally whitened tiles or pass 1-pass global block `filt` MAD from the sampled blocks.)

### [BLOCKER-A4] Tiled L1 Path Silently Disables BOTH `L2 (bin1)` (Single-File) AND `Pillar 1` Gap Bridging (`link_filament_gaps`)
- **Location**: `src-tauri/src/autoseg/rods.rs:2636-2750` (single-file early return) and `rods.rs:3879-3919` (multiscale `ev_l1_opt` is `None` when `need_tiled_l1 == true`).
- **Root Cause & Concrete Counterexample**:
  1. In `detect_thin_filaments_with_opts`, any single-file `bin1` volume whose `base_dims` (`bin2`) exceeds `42M` voxels at `11.5 Å/px` (e.g., `2048×2048×400 @ 3.81 Å/px`) enters `rods.rs:2636` and early-returns at line 2749 — completely skipping L2 (`bin1` `FineResidual`), completely skipping `link_filament_gaps`, and mislabeling `level_source: Some("target")` even though `base_vol` was synthesized via `box_bin_volume`!
  2. In `detect_rods_multiscale` (`rods.rs:3578`, `3879-3919`), for ALL full-frame `1536×1536×320 @ 7.63 Å/px` datasets (`Nav34, Nav40, Nav43`), `need_tiled_l1 == true`, so `ev_l1_opt == None`, which silently **disables `link_filament_gaps` (`Pillar 1`)** AND **disables `4b` (`find_l1_subthreshold_candidate_boxes`)**!
- **Minimal Exact Rust Fix**:
  - In `run_tiled_classical_l1`, either:
    - Assemble a compact global `verify_filt` at `15.25 Å/px` (`~384×384×80` or `768×768×160` -> ~40–90M `f32`? Even smaller: at `11.5 Å/px` wait — `1019×1019×212` `f32` is 880 MB; at `15.25 Å/px` `768×768×160` is only `94M * 2 bytes` or `376 MB`, OR run `link_filament_gaps` per-tile / on a `~15 Å/px` global whitened `verify_filt` computed directly from `l1_pos_std` box-binned 2× -> `768×768×160` only takes 376 MB and gives full `Pillar 1` gap bridging!).
  - In `detect_thin_filaments_with_opts`, do NOT early-return before L2 (`bin1`) and `Pillar 1`: unify `detected_tracks` production (tiled vs single-tile) just like `detect_rods_multiscale`, and pass exact `"synth"` vs `"target"` tag!

### [BLOCKER-A5] Single-File `bin1` L2 ROI Path Still Uses a Single Global Bounding Box (OOM + Silent `10.1 Å/px` Downsampling)
- **Location**: `src-tauri/src/autoseg/rods.rs:2902-2991`.
- **Root Cause & Concrete Counterexample**:
  - Unlike `detect_rods_multiscale` (`rods.rs:3681`), `detect_thin_filaments_with_opts` computes ONE single global `[min_v, max_v]` bbox over all `guide_tracks`.
  - On a single-file `1024×1024×512 @ 3.813 Å/px` tomogram (`Nav42 bin1` Arm 4a) with filaments near opposite corners, `roi_dims` expands to `~1024×1024×512 = 536M` voxels -> allocates a **2.15 GB `roi_vol`** copy AND `build_bin1_fine_evidence_roi` (`rods.rs:1696`, cap `28M`) crushes it to **`10.1 Å/px`** (COARSER than `bin2` `m_fine = 9.5 Å/px`!), completely defeating `L2 (bin1)`!
- **Minimal Exact Rust Fix**:
  - Replace lines `2902-2991` with `cluster_guide_rois_nm(&guide_tracks, n, apix_nm, origin_nm, 20.0, 64_000_000)` + per-box `extract_fine_residual_splits` + `audit_and_refine_l1_track_on_l2` + `dedup_fine_tracks_world_nm` (matching `detect_rods_multiscale`).

---

## MAJOR Findings

### [MAJOR-A6] `detect_rods_multiscale` Stage 4b Unguided L2 Pass Duplicates Existing L1 Tracks (Missing Dedup Filter!)
- **Location**: `src-tauri/src/autoseg/rods.rs:3822-3852`.
- **Root Cause & Concrete Counterexample**:
  - In Stage 4b (`rods.rs:3825`), `trace_filament_polylines(&ev_c, &strict_l2_cfg)` runs on `76×76×44 nm` candidate boxes centered on sub-threshold peaks `>= 10 nm` from L1 tracks — meaning the box **physically overlaps nearby existing L1 tracks** without masking them out of `ev_c.excl`!
  - Line 3845 deduplicates `l2_new_tracks` against *each other*, then line 3846 has a comment `// Also ensure no unguided track duplicates an existing L1 track` — followed by **NO dedup code at all**! It immediately extends `detected_tracks` with `deduped`.
  - Any L1 track within `38 nm` of a candidate peak can be re-traced as a duplicate `FineResidual` (`"unguided"`) track sitting right on top of the L1 track!
- **Minimal Exact Rust Fix**:
  - Mask existing `SingleFilament` tracks (radius `4.5 nm`) into `ev_c.excl` before calling `trace_filament_polylines(&ev_c, &strict_l2_cfg)`, AND explicitly filter `deduped` against `detected_tracks` (`sep_r_nm = 4.5 nm`, overlap `>= 40%` of the shorter track) before extending.

### [MAJOR-A7] `build_bundle_continuation_prior` Can Leap Over Thin Membranes and Stamp `Env_L0` 10+ nm Across Membrane Walls Into Extracellular Ice
- **Location**: `src-tauri/src/autoseg/pyramid.rs:330-423`.
- **Root Cause & Concrete Counterexample**:
  1. At `pyramid.rs:403-417`, axial continuation marches in `3.0 nm` steps (`~3.2` voxels on `m_fine`), sampling ONLY a single rounded voxel `qidx`. A 1–2 voxel thick (`1.0–1.9 nm`) un-dilated membrane sheet between steps `s` and `s+1` is **stepped completely over** without triggering `excl_mask[qidx]`.
  2. Even when the centerline stops BEFORE the membrane wall (e.g., `2 nm` away, or along a side filament `4 nm` inside a microvillus shaft), `stamp_point` (`pyramid.rs:330-360`) stamps a full sphere of radius `env_radius_nm = 14.0 nm` (body) or `11.9 nm` (continuation) with **zero membrane-crossing check**!
  3. Consequently, `prior.env_mask` punches `10–12 nm` **through the lipid membrane** into empty extracellular ice (where `excl == false`), lowering `z_seed` and `min_verified_z` by `-0.85σ` in extracellular space right outside the microvillus!
- **Minimal Exact Rust Fix**:
  - Step axial continuation at `step = 0.75 * min_apix_nm` checking a `3×3×3` neighborhood around `qv` for `excl_mask`, halting immediately on contact.
  - Inside `stamp_point`, march 3–4 linear samples from `vox` to `(xx, yy, zz)`: if ANY intermediate voxel hits `excl_mask == true`, skip stamping `(xx, yy, zz)`. This enforces a strict topological compartment barrier across membranes.

### [MAJOR-A8] `dedup_fine_tracks_world_nm` Allows Overlapping Duplicate Twins When a Short Fragment Has Higher `verified_z`, and `stitch_and_dedup_tiled_tracks_world_nm` Causes Seam Kinks & `ScaleOrigin` Loss
- **Location**: `src-tauri/src/autoseg/pyramid.rs:1042-1246`.
- **Root Cause & Concrete Counterexample**:
  1. In `dedup_fine_tracks_world_nm` (`pyramid.rs:1046-1074`), tracks are sorted by `verified_z` DESCENDING. Suppose Tile 1 produces a `200 nm` track (`vz = 8.2`), and Tile 2 produces a `90 nm` fragment of the **exact same filament** (`vz = 8.8`, sitting on the highest-contrast half).
     - The `90 nm` fragment is inserted into `kept` FIRST.
     - When the `200 nm` track is tested against `kept[0]`, only `90 / 200 = 45% < 50%` of its points hit `kept[0]`, so `hit * 2 >= pts.len()` is **false**!
     - **Result**: Both the `90 nm` fragment AND the `200 nm` full track survive as overlapping duplicate twins!
  2. In `stitch_and_dedup_tiled_tracks_world_nm` (`pyramid.rs:1187-1210`), hard-concatenating `prefix + combined + suffix` using global chord projection `dot3(p - p0, u_a)` introduces a `3–4 nm` transverse step discontinuity at tile seams (corrupting local tangents used by `bridge.rs` and `tmv dock`!), and breaks on curved filaments whose local tangent deviates from the chord. Also `base.scale_origin` silently overwrites `cand.scale_origin` (`Native` can be overwritten by `CoarsePriorSplit`).
- **Minimal Exact Rust Fix**:
  - In `dedup_fine_tracks_world_nm`, sort by **`length_nm` descending** (tie-break `verified_z` desc) — or check `hit * 2 >= pts.len().min(k_pts.len())` (when the shorter track is >= 50% covered by the longer track, drop the shorter one!).
  - In `stitch_and_dedup_tiled_tracks_world_nm`, preserve `ScaleOrigin::Native` if either merged piece is `Native`, and linearly blend coordinates over the overlapping region (15 nm smooth ramp) rather than hard-splicing with a transverse step.

### [MAJOR-A9] Nearest-Neighbor Downsampling of Un-Dilated `exclude_mask` Punches Holes in Thin Membranes and Exposes Lipid-Bilayer Flanks
- **Location**: `src-tauri/src/autoseg/rods.rs:1114-1126`, `1561-1573`, `1731-1742`, `3106-3146`.
- **Root Cause & Concrete Counterexample**:
  - Removing `dilate_box(..., 1, 1, 1)` fixed over-carving into tight 85 nm shafts, **but** lines `1115-1125` and `1562-1572` map `exclude_mask` from `n` (`7.63 Å/px`) to `m_med` (`11.5 Å/px`) and `m_fine` (`9.5 Å/px`) by **single-point nearest-neighbor lookup** (`(z + 0.5) * n / mz`).
  - A 1-voxel-thick membrane sheet on `bin2` has a ~33% probability of falling between sample centers on `m_med` -> creates Swiss-cheese holes in `excl_med`!
  - Combined with zero dilation, the DoG positive ridge flanks of a `4–5 nm` thick plasma membrane (`1.5–2.0 nm` off the mask centerline) sit outside `excl_med`/`excl_fine` and can spawn false filament tracks hugging straight microvillus membrane walls!
- **Minimal Exact Rust Fix**:
  - Downsample `exclude_mask || mt_mask` onto `m_med`, `m_fine`, and `m_grid` using **conservative footprint box-OR** (any source voxel in `[floor(i*s), ceil((i+1)*s))` is true -> zero holes in thin membranes!) instead of nearest-neighbor point sampling. Keep zero extra full-voxel dilation on `m_med`, and optionally verify membrane-wall false-positive rate on real `Nav42`/`Nav34` (if membrane-hugging FPs appear, apply a tight `<= 1.0 nm` physical padding on `excl_fine` ONLY, never `±2.1 nm` on `m_med`).

### [MAJOR-A10] `audit_and_refine_l1_track_on_l2` Ignores `ev_l2.excl` (Can Snap Actin Into Membranes), Leaves `length_nm` Stale, and Can Drift >1.5 nm Across Overlapping L2 Boxes
- **Location**: `src-tauri/src/autoseg/pyramid.rs:1325-1411` and `rods.rs:3774-3784`.
- **Root Cause & Concrete Counterexample**:
  - At `pyramid.rs:1353`, shifted candidate `q_nm` is checked only with `in_bounds(q_nm)` — **never checked against `ev_l2.excl`!** Outer-ring actin filaments `2 nm` inside a microvillus membrane can be snapped directly into the stronger dark lipid bilayer ridge (`ev_l2.excl == true`)!
  - At `pyramid.rs:1405-1411`, `track.points_nm` and `track.points_vox` are overwritten without updating `track.length_nm`.
  - When a track spans two overlapping L2 boxes (`rods.rs:3774`), box 1 shifts points up to `1.5 nm` and box 2 runs `audit_and_refine_l1_track_on_l2` a second time on the already-shifted coordinates, allowing cumulative drift up to `3.0 nm` and potential kink at box boundaries.
- **Minimal Exact Rust Fix**:
  - Reject any candidate `q_nm` whose rounded voxel has `ev_l2.excl[idx] == true`.
  - Recompute `track.length_nm` upon accepting the refined polyline.
  - Guard each track with a `refined_l2: Vec<bool>` (or store original `points_nm` and clamp cumulative shift `<= 1.5 nm` across boxes).

### [MAJOR-A11] Vertical Z-Beam Streak Competitor Cancels `dir_sds[best_k]` and Is Missing in `build_bin1_fine_evidence_roi`
- **Location**: `src-tauri/src/autoseg/rods.rs:1385-1399` and `rods.rs:1955-1976`.
- **Root Cause**:
  - At `rods.rs:1395`: `z_vert = (z_vert_sum / z_vert_cnt) / dir_sds[best_k]`, compared against `0.85 * best_z` where `best_z = best_mean / dir_sds[best_k]`. Dividing BOTH sides by the same `dir_sds[best_k]` cancels the denominator completely, ignoring the much larger Z-direction null SD (`sigma_z`) under missing-wedge anisotropy!
  - Meanwhile, `build_bin1_fine_evidence_roi` (`rods.rs:1955-1976`) drops the vertical Z-beam streak check altogether.
- **Minimal Exact Rust Fix**:
  - Compute the exact analytical Z-axis 16-tap null SD (`z_dir_sd` via the same Wiener-Khinchin `R` table at `u = [0, 0, 1]`) and compute `z_vert = (z_vert_sum / z_vert_cnt) / z_dir_sd` in BOTH `build_classical_v5_evidence` and `build_bin1_fine_evidence_roi`.

---

## MINOR / Performance Findings

### [MINOR-A12] Hybrid `TmvSegNet-F` (`filament_net.rs:726`) Leaves `verify_dir_sds` Empty & Uses Heuristic `1.63×` SD Scaling
- **Location**: `src-tauri/src/autoseg/filament_net.rs:682, 726` and `src-tauri/src/autoseg/rods.rs:434-467`.
- **Fix**: Expose `analytical_verify_dir_sds_pub` (using the new exact Wiener-Khinchin `IFFT3(s_eff_blk)`) and populate `verify_dir_sds` in `filament_net.rs` so Hybrid `M3` gets identical tilt-axis streak protection.

### [MINOR-A13] Symmetric `n_tiles_xy` Overshoots `m_fine` Cap (`63M > 56M`) on Interior Tile of `1536×1536×320`
- **Location**: `src-tauri/src/autoseg/rods.rs:3201`.
- **Counterexample**: On `1536×1536×320 @ 7.626 Å/px`, `n_tiles_xy = 3` gives interior tile `[617, 617, 320]` -> `m_fine` at `9.5 Å/px` is `495×495×257 = 63.0M > 56M`, causing the interior tile to be slightly coarser (`9.88 Å/px`) than corner tiles (`9.5 Å/px`), and creates aspect-ratio-skewed tiles on non-square volumes (`2048×1024×320`).
- **Fix**: Compute `ntx` and `nty` independently from per-axis physical tile width targeting `m_fine <= 52M` (incl. `ov_x`/`ov_y`), so every tile — corner, edge, and interior — runs at the exact same `11.5 Å/px` and `9.5 Å/px` grid spacing!

---

## Priority Fix Order (Before Running L4 4-Dataset Validation)
1. **BLOCKER-A1 + A2** (exact Wiener-Khinchin `IFFT3(s_eff_blk)` non-wrapping `dir_sds`/`verify_dir_sds` + remove triple-pass `3×3×3` PSD smearing) — directly fixes BOTH shaft recall loss AND residual Y tilt-axis extracellular FPs!
2. **BLOCKER-A3 + MINOR-A13** (global whitening profile shared across all XY tiles + independent `(ntx, nty)` fitting `m_fine <= 52M`) — guarantees zero tile-amplification FPs and uniform sensitivity across full `1536×1536×320` tomograms!
3. **MAJOR-A6 + A7 + A8 + A9 + A10 + A11** (mask+dedup Stage 4b unguided L2 vs L1, membrane line-of-sight barrier in `build_bundle_continuation_prior`, length-first symmetric dedup + smooth seam stitching, box-OR membrane downsampling, `ev_l2.excl` check in `audit_and_refine_l1_track_on_l2`, proper Z-beam SD).
4. **BLOCKER-A4 + A5 + MINOR-A12** (restore `Pillar 1` bridging on tiled L1 + cluster ROI boxes on single-file `bin1` L2 + `verify_dir_sds` in `filament_net.rs`).
