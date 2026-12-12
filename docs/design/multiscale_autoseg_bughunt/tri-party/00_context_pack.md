# Shared Context Pack — TifMrcView Pro Cryo-ET Multi-Volume Pyramid (`OctaWedge -> AutoSeg`) Deep Bug-Hunt

## 1. Domain & Verified Empirical Failure Modes (Real Falcon 4i Cryo-ET Intestinal Microvilli, 4 Datasets)
We run 3-level CUDA `OctaWedge` dewedging (`bin4=15.252 Å/px -> bin2=7.626 Å/px -> bin1=3.813 Å/px`) followed by default multi-volume cascading `tmv autoseg` (`membrane,filament`) on 4 real 300 kV Falcon 4i intestinal microvilli lamellae (`Nav34, Nav40, Nav42, Nav43`, `1536×1536×320 @ 7.626 Å/px` and `Nav42 bin1 1024×1024×512 @ 3.813 Å/px`).

An 8-depth full-Z visual & quantitative audit on commit `fef82fb` exposed **5 real defects**:
1. **Microvillus shaft dropout across all 4 datasets (`Nav34, Nav40, Nav42, Nav43`)**:
   - Measured directly on `Nav42` dewedged Wiener (`512×512×256 @ 7.626 Å/px`):
     - `Lower_MV_shaft`: `pos_std = 1.09`, 3D DoG (`σ1=2.0, σ2=3.2 nm`) `p95 = 1.84, p99 = 2.69`
     - `Lower_MV_z88_missed`: `pos_std = 1.05`, 3D DoG `p95 = 1.79, p99 = 2.60`
     - `Extracellular_ice`: `pos_std = 1.07`, 3D DoG `p95 = 1.83, p99 = 2.70`
     - `Rootlet/TerminalWeb`: `pos_std = 1.34`, 3D DoG `p95 = 2.29, p99 = 3.33`
   - Inside tightly packed microvillus shafts (7 nm F-actin at 10-12 nm center-to-center spacing), single-voxel 3D DoG contrast is indistinguishable from empty ice, whereas rootlets entering the terminal web have +25% higher contrast.
2. **Silent `21.0 Å/px` degradation on full `1536×1536×320` tomograms (`Nav34/40/43`)**:
   - `work_grid_dims(n, apix_a, 11.5, 36_000_000)` capped `755M` voxels at `36M` (`2.76×` shrink -> **`21.0 Å/px`**, coarser than `bin4 = 15.25 Å/px`!) and `m_fine` (`56M` cap -> `18.1 Å/px`!).
3. **4 vertical extracellular false positives in `Nav42 bin1` Arm 5a**:
   - In the empty extracellular gap between two microvilli (`z=64, 120, 288, 400`), 4 tracks slipped through: `id=64 (dir_y=+0.98, vz=6.50)`, `id=89 (dir_y=+0.87, vz=6.52)`, `id=101 (dir_y=+0.96, vz=6.43)`, `id=121 (dir_y=+0.97, vz=6.48)` — ALL aligned with the Y tilt-axis residual missing-wedge streak and barely passing `min_verified_z = 6.40`!
   - Meanwhile, all 4 phase-randomized / transplanted / wrong-offset nulls (`6a, 6b, 6c, 6d`) had **0 FP** because isotropic phase-randomized noise lacks directional tilt-axis streaks!
4. **`L2 (bin1)` produced `0` `FineResidual` tracks on real `Nav42 bin1` Arm 5a/5b**:
   - `build_bin1_fine_evidence_roi` ran at `3.813 Å/px` with `bx=64` (`64 * 0.3813 = 24.4 nm < 56 nm` line length!), causing severe periodic wrap-around aliasing in `analytical_dir_sds` (inflating `dir_sds` & `verify_block_sd`), plus shot-noise `(1.5, 2.6 nm)` DoG.
5. **Deep cytoplasm / non-microvillus clutter on `Nav40` (`z=145..285`)**:
   - General-purpose `filament` detection picks up ~200+ deep cytoplasmic/junctional strands outside microvilli (and `Nav40` had `roi_xy0=[256,384]` shifted right).

## 2. Hard Invariants (Non-Negotiable)
- **General-purpose**: Zero microvilli-hardcoded magic rules or specimen-specific coordinates. Must work uniformly across arbitrary cryo-ET specimens (microvilli, filopodia, actin cortex, stress fibers, axonemes, vesicles, membranes).
- **Zero-FP Null Safety**: Must maintain **0 FP** on:
  - `6a`: phase-randomized noise `bin1` single-file
  - `6b`: phase-randomized noise `bin1` + transplanted real `bin2` (gate must reject)
  - `6c`: real `bin1` + wrong offset `@0,0,0` (gate must reject & match single-file)
  - `6d`: coherent 3-scale noise pyramid (`bin4 + bin2 + bin1` all passing registration with `r=1.0`, `Z=83σ` -> full multi-volume pipeline must STILL emit **0 filaments & 0 membrane voxels**)
  - Plus synthetic `transplanted_env_l0_prior_onto_pure_noise` = **0 FP**, AND `bin1` synthetic 3-strand 10.5 nm bundle = exact 3 strands (`FineResidual` splits middle strand, 0 Z-flank duplicates)!
- **Bounded RAM & Wall Time**: Must run cleanly on 16–32 GB Macs (`< 8 GB` RSS on `1024×1024×512` `bin1`, `< 4 GB` RSS on `1536×1536×320` `bin2`).

## 3. Audit Goal
Audit the exact current Rust code (including the 4 newly written v2 fixes below) with extreme adversarial rigor to uncover **ANY remaining bugs, mathematical inconsistencies, edge-case FP leaks, tiling seam bugs, coordinate/half-voxel bugs, memory blowups, membrane-filament coupling bugs, or registration/pyramid blind spots** BEFORE we run our final 4-dataset L4 validation and ship `TifMrcView Pro.app`.
