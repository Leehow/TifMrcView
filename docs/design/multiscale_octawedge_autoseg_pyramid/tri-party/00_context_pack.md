# Shared Context Pack: True Multi-Volume (`bin4 + bin2 + bin1`) OctaWedge → AutoSeg Cascading Inheritance Pyramid

> **Role of this document**: Single shared, architecture-neutral ground truth for blind 3-party design (Party A Host, Party B Claude CLI, Party C Codex CLI). All codebase facts, file paths, structs, and empirical numbers below are verified directly against `/Users/haoli/leehow/tifview/.claude/worktrees/agy-wedge-quality` (commit `0f40695`).

---

## 1. Problem Statement & Physical Motivation

**TifMrcView Pro (`tmv`)** is a native Rust Cryo-ET reconstruction, missing-wedge compensation (**OctaWedge**), and automated 3D morphological segmentation (**TmvSeg v2 / `tmv autoseg`**) workstation with CLI (`tmv`), Tauri Desktop UI, and 3-tier MCP (`L1/L2/L3`) interfaces.

### 1.1 The Physical Scale–FOV–SNR Trade-off in Cryo-ET
On high-resolution Cryo-FIB cellular lamellae (e.g., intestinal epithelial microvilli acquired on Falcon 4i 300 kV EER at native `3.813 Å/px`, defocus `3.1–3.3 μm`, ±60° tilt series):
1. **`bin4` (~15.25 Å/px, Nyquist 30.5 Å)**:
   - OctaWedge trains with a `64³` (or `48³` macOS) 3D U-Net cube → **`~98 nm` physical receptive field** (`SkipKind::Off`, `ssdu_p=0.0`, `deep_cone=1.5` at the coarsest leaf).
   - Highest per-voxel contrast/SNR and strongest wide-FOV missing-wedge Z-closure (round gold beads, closed top/bottom membrane caps, continuous macro filament bundles across 100+ nm).
   - Limitation: 15.25 Å/px Nyquist cannot separate densely packed 7–8 nm F-actin strands spaced 10–12 nm apart or resolve crisp 4 nm membrane clefts / high-frequency tips.
2. **`bin2` (~7.63 Å/px, Nyquist 15.25 Å)**:
   - OctaWedge `64³` cube → **`~49 nm` physical receptive field** (seeded with `bin4` `known_low` prior via `fill_wedge_low_dual`, `SkipKind::Auto`).
   - Resolves individual 7–10 nm F-actin filaments inside microvilli and sharp membrane walls with high SNR.
   - Empirical measurement on `Nav42` matched `390 × 390 × 195 nm` microvilli ROI (`512×512×256 @ 7.626 Å/px`, `Nav42_7p63A_bin2_3dCTF_3lvl_wiener`):
     - `tmv autoseg --classes membrane,filament` (CPU, 71.7 s):
       - Membranes (`tmvseg-m`): `2,210,765` voxels (`2` connected components, 54.5 s).
       - Filaments (`classical-v5` with 2-level internal pyramid): **`90` `singleFilament` tracks** (`85 native + 5 coarsePriorSplit`), `22` `coarseTrunks`, `9` `unresolvedBundle`, median length `133.2 nm`, max `230.8 nm`, total `12,395.5 nm` (13.4 s).
3. **`bin1` (~3.81 Å/px, Nyquist 7.63 Å)**:
   - OctaWedge `64³` cube → only **`~24 nm` physical receptive field** (seeded with `bin4 → bin2` prior).
   - Achieves best isotropic high-frequency resolution (`31.3 Å` at FSC=0.143 vs `32.6 Å` at `bin2` on `Nav42`, zero HF hallucination) and sharpest sub-10 nm structural boundaries, ideal for demonstrating `bin1` OctaWedge fidelity and fine splitting.
   - However, per-voxel SNR is drastically lower than `bin2`/`bin4`, and a `24 nm` cube has weaker global Z-wedge closure than independently dewedged `bin4` (`98 nm`) or `bin2` (`49 nm`).
   - Empirical baseline on the exact same `390 × 390 × 195 nm` ROI from **Raw `bin1` 3D-CTF WBP** (`1024×1024×512 @ 3.813 Å/px`, NO OctaWedge, CPU 192.0 s):
     - Membranes (`tmvseg-m`): `9,540,875` voxels (`= 1,192,609` bin2-equivalent voxels → **46% membrane loss** vs `bin2` OctaWedge, 133.9 s).
     - Filaments (`classical-v5` with internal `box_bin` 3-level pyramid): **only `4` `singleFilament` tracks**, `0` `coarseTrunks`, total `593.5 nm` (**20.9× worse** than `bin2` OctaWedge, 41.7 s).

### 1.2 The Core Architectural Gap Today
1. **OctaWedge discards intermediate pyramid volumes**:
   - In `src-tauri/src/wedge.rs::train_pyramid_coarse` (L6423–6548) and `train_halves_and_apply_full` (L6591–6750), when running 3-level OctaWedge on `bin1` (or 2-level on `bin2`), OctaWedge **already trains and infers physical-unit restored halves `[ca_out, cb_out]` at `bin4` and `bin2`**!
   - Right after using `[ca_out, cb_out]` to inject `known_low` into the next finer level via `fill_wedge_low_dual`, `[ca_out, cb_out]` are immediately `drop()`ped!
   - **Critical subtlety**: When held-out tilt verification (`check: Some(c)`) is active (L6629–6708), `train_pyramid_coarse` trains on held-out-view-removed `c.even / c.odd` (so held-out tilts never leak!). Later, at L6703, `hier.apply_physical(dev, even, odd, dims, tilts)` re-applies the trained hierarchy to full `even/odd`. Only full-data outputs (or averaged full-data halves, optionally Self-Wiener filtered) should be exported as production companion scales—never held-out-tilt-missing intermediates!
2. **`tmv autoseg` is strictly single-volume**:
   - `segment_file()` accepts only ONE input file.
   - For **filaments** (`autoseg/rods.rs`, `autoseg/pyramid.rs`), when given a `bin1` volume, it synthesizes L1 (`bin2`) and L0 (`bin4`) exclusively via `box_bin_volume(input, 2)` from that single `bin1` volume—losing the superior wide-FOV Z-wedge closure and contrast of true independently-dewedged `bin4`/`bin2` OctaWedge volumes.
   - For **membranes** (`autoseg/sheets.rs`, `membrane/mod.rs`), `TmvSegNet-M` (`tmv-seg-m-v1.safetensors`) already has a single-file coarse-to-fine ridge fusion (`run_coarse_pyramid_level` + `fuse_coarse_pyramid_ridge` + `is_cleft_sandwiched` + `recover_sheet_geodesic`), which ALSO synthesizes its coarse ~15 Å/px grid by downsampling the single input volume—and currently materializes multiple full-resolution `bin1` `Vec<f32>` logit buffers (`l_fine`, `l_c`, `fused`, `c_smooth` → **4 × 2.15 GiB = 8.6 GiB** on a `1024×1024×512` ROI, OOMing on uncropped `bin1`!).
3. **User's Explicit Target Workflow**:
   - *"把 bin4, bin2, bin1 的 3 张去楔图找到，然后先从 bin4 衬度最高的分割取出需要的，再在 bin2 添加漏的，再在 bin1 添加漏的"*
   - In words: **True multi-volume 3-scale (`bin4 → bin2 → bin1`) cascading additive/refinement inheritance** across **BOTH membranes AND filaments** (plus vesicles derived from membranes), leveraging real multi-scale OctaWedge volumes whenever available (either automatically emitted by OctaWedge's own pyramid OR independently reconstructed/dewedged sibling volumes on disk/project), while preserving 100% seamless single-file `box_bin` fallback when only one `.mrc` file is supplied!

---

## 2. Verified Codebase Contracts & Host Constraints

### 2.1 Existing Relevant Modules (Exact Locations & Types)
- **`src-tauri/src/wedge.rs`**:
  - `HalvesDual { raw: Buf, wiener: Option<Buf>, halves: Option<[Buf; 2]>, fit: HalvesFit }`
  - `train_pyramid_coarse(...) -> Result<(CoarseHierarchy, [Buf; 2], Vec<PyramidStage>)>`
  - `CoarseHierarchy { net, small: [usize; 3], f_cut: f32, tta, dual_axis, child: Option<Box<CoarseHierarchy>> }`
  - `bin2_buf(vol, dims)` downsamples `dims -> [dims[0]/2, dims[1]/2, dims[2]/2]` (exact 2× box/smooth binning preserving origin).
  - Self-Wiener display companion is computed from even/odd predicted halves via unimodal Gaussian Self-Wiener fitted to `FSC_out(r)` (zero retrain).
- **`src-tauri/src/tomo/dataset.rs` & `pipeline.rs`**:
  - Project directory layout: `2_tomograms/<stem>.tomo.json`, `3_clean/<stem>_<suffix>_wedge.mrc`, `3_clean/<stem>_<suffix>_wedge_wiener.mrc`, `3_clean/<stem>_<suffix>_wedge_trust.mrc`.
  - `Tomogram` in `<stem>.tomo.json`: `{ path, kind ("full"|"denoised"|"wedge"), bin: usize, thickness, method, phase_flipped, halves, look, z_offset, sloped, trust }`.
  - Notice `Tomogram` may contain multiple entries for the same tilt series at `bin: 4`, `bin: 2`, `bin: 1` (each with `z_offset`, `thickness`, `bin`, `kind="wedge"`), OR a single `bin1` OctaWedge run can now emit sidecar/companion pyramid levels!
- **`src-tauri/src/autoseg/grid.rs`**:
  - `VolumeAffine { dims: [usize; 3], spacing_a: [f32; 3], origin_a: [f32; 3], spacing_calibrated: bool }`
  - Voxel-center world coordinate contract:
    `world_a = origin_a + (voxel_index + 0.5) * spacing_a`
    `voxel_index = (world_a - origin_a) / spacing_a - 0.5`
  - **Real-world ROI coordinate trap**: Independently cropped multi-bin volumes in the wild often lack valid MRC `ORIGIN` headers (`origin_a = [0, 0, 0]` even when `bin1` is a sub-ROI!). Example: our real `Nav42` dataset has:
    - `Nav42 bin2` (`1536×1536×320 @ 7.626 Å/px`, `origin_a = [0,0,0]`)
    - `Nav42 bin1` (`1024×1024×512 @ 3.813 Å/px`, `origin_a = [0,0,0]`) whose true physical location inside `bin2` is `z=[32..288], y=[768..1280], x=[256..768]` (exact integer `bin2` offset `[256, 768, 32]`, size `512×512×256`!).
    - Conversely, OctaWedge-emitted pyramid levels from the SAME input volume ALWAYS share exact full-FOV alignment (`dims_coarse = dims_fine / 2`, `origin_a_coarse == origin_a_fine`, trailing odd voxel truncated cleanly).
- **`src-tauri/src/membrane/mod.rs` & `src-tauri/src/autoseg/sheets.rs`**:
  - `TmvSegNet-M` (`tmv-seg-m-v1.safetensors`, 10.9 MB native Rust/Burn 3D U-Net): trained across `7–16 Å/px` multi-scale zoom + WBP degradation; runs natively at `9–16.5 Å/px` (`use_native_tmv`) and resamples to `10 Å/px` (`PIXEL_A = 10.0`) for `< 9 Å/px` (`bin2`/`bin1`).
  - Has `fuse_coarse_pyramid_ridge(&l_fine, &l_coarse, n, pixel_a)` (ridge-crest promotion with `is_cleft_sandwiched` hard-veto along 6 directions within 2–9 nm to prevent bridging 12–15 nm microvilli clefts!) and `recover_sheet_geodesic(&score, n, pixel_a, 0.0, -0.75, 6.0, 1.5)`.
  - `sheets::detect_membranes` runs `TmvSegNet-M` / `MemBrain` (when `mean_px <= 16.0` and not `Resin`), verifies out-of-domain credibility (`frac ∈ [0.0003, 0.35]` and Hessian sheetness ratio `>= 1.05`, or `>= 1.8` in Resin), and falls back to `detect_hessian_sheets`.
- **`src-tauri/src/autoseg/rods.rs`, `pyramid.rs`, `bridge.rs`**:
  - `ScaleRoute`: `NativeOnly (> 11.5 Å/px)`, `CoarsePriorAndNativeSplit (6.0..11.5 Å/px)`, `BinToFineBaseThenCoarsePrior { base_bin } (<= 6.0 Å/px)`.
  - Existing 3-level single-file filament pyramid (`rods.rs:2573–2760`):
    - L0 (`bin4`): `box_bin_volume(base_vol, 2)` → `build_classical_v5_evidence` → `trace_filament_polylines` → `coarse_trunks` (`TrackKind::UnresolvedBundle`, `ScaleOrigin::CoarseInherited`, IDs `100_000+`).
    - L1 (`bin2`): full-136° `Native` pass (`ScaleOrigin::Native`, preserving 70° Arp2/3 branches) + guided bundle split inside `Env_L0` (`12 nm` radius, `extract_coarse_prior_splits` → `ScaleOrigin::CoarsePriorSplit`, Bonferroni-calibrated, strictly verified on L1 `verify_filt`).
    - L2 (`bin1` ROI): cropped around L0/L1 guide tracks (+20 nm pad) → `build_bin1_fine_evidence_roi` (sharp DoG `1.5 / 2.6 nm`) → `extract_fine_residual_splits` (`sep_r_nm=5.0, claim_r_nm=5.4` → `ScaleOrigin::FineResidual`, strictly verified on L2 `verify_filt`).
    - `reconcile_parent_child_coverage`: exact 4 nm arc-length `ParentCoverageLedger` (`SingleFilament` children only; unresolved coarse segments `>= 24 nm` emitted explicitly as `TrackKind::UnresolvedBundle`, excluded from single-filament counts and `tmv dock`/`tmv sta`).
- **Callers & Interfaces**:
  - CLI: `src-tauri/src/cli.rs` (`tmv autoseg`, `tmv wedge`, `tmv figure --autoseg`).
  - Desktop UI: `src-tauri/src/desktop.rs` (`autoseg_run`, `tomo_wedge`), `ui/pro/figure.js`, `ui/pro/cryoet/post.js`.
  - MCP (3-tier): `src-tauri/src/mcp/{legacy.rs, router.rs, resources.rs}` (`tmv_autoseg`, `tmv_wedge`, L3 `tmv_pipeline`).

### 2.2 Hardware, RAM, VRAM & Disk Constraints
- **Target Machines**:
  - Apple Silicon Mac (M1/M2/M3 Max, 32–64 GB unified RAM, Metal/WGPU or CPU).
  - Linux CUDA GPU workstation / Colab Pro+ L4 (**22.5 GB VRAM, 53 GB host RAM, 235 GB disk**).
- **Volume Memory Sizes (`f32`)**:
  - `bin4` (`384×384×80` or `256×256×128`): **33–45 MB**
  - `bin2` ROI (`512×512×256`): **256 MB**; full `bin2` (`1536×1536×320`): **2.81 GiB**
  - `bin1` ROI (`1024×1024×512`): **2.00 GiB**; full `bin1` (`3072×3072×640`): **22.5 GiB**!
- **Peak Memory Budget**:
  - On a `1024×1024×512` `bin1` ROI + `512×512×256` `bin2` + `256×256×128` `bin4` triple, `tmv autoseg` peak RSS MUST stay comfortably under **12–16 GB** (avoid holding multiple full `bin1` `f32` logit/filtered arrays simultaneously!).
  - On full `1536×1536×320` `bin2` + `768×768×160` `bin4`, peak RSS MUST stay under **16–20 GB**.
- **Disk Budget for OctaWedge Pyramid Persistence**:
  - Intermediate `bin4`/`bin2` companion scales are ~1/8 and ~1/64 of target voxel count (~14% extra disk if saved as `f32`, or ~7% if `f16`/MRC mode 12—note MRC compatibility: standard `tmv` & ChimeraX/IMOD readers universally support MRC mode 2 `f32` and mode 1 `i16`, while mode 12 `f16` has uneven viewer support).

---

## 3. Hard Requirements & Non-Goals

### 3.1 Hard Requirements
1. **Zero Extra GPU Training Cost on OctaWedge**:
   - Capturing/saving `bin4`/`bin2` restored scales during `bin1`/`bin2` OctaWedge MUST reuse the already-trained `CoarseHierarchy` / `[ca_out, cb_out]` without retraining any network and without leaking held-out `Check` tilts.
2. **True Multi-Volume Cascading Inheritance for BOTH Membranes AND Filaments**:
   - **Membranes (`bin4 → bin2 → bin1`)**: Leverage `bin4` OctaWedge's macro continuity & Z-wedge closure, `bin2` OctaWedge's sharp walls & missed mid-scale sheets/tips, and `bin1` OctaWedge's fine high-frequency boundaries/additions — WITHOUT staircase bloating (`bin4` voxels smeared into `bin1` swallowing neighboring F-actin!) and WITHOUT bridging narrow inter-microvilli clefts (12–15 nm).
   - **Filaments (`bin4 → bin2 → bin1`)**: Leverage `bin4` OctaWedge as `L0` coarse-trunk prior, `bin2` OctaWedge as `L1` native + split base, and `bin1` OctaWedge as `L2` high-frequency residual split / missed-strand addition & localization refinement — keeping 100% of `70°` Arp2/3 branches, `ParentCoverageLedger`, `TrackKind::UnresolvedBundle`, and `ScaleOrigin` provenance.
3. **Strict Anti-Hallucination & Misalignment Safety (Non-Negotiable Statistical Gates)**:
   - **Pure-Noise Null**: Running multi-volume pyramid on pure Gaussian/WBP noise at all 3 scales MUST yield **0 FP** (0 membrane flood, 0 filament tracks).
   - **Transplanted-Prior Null**: Pairing real `Nav42` `bin4`+`bin2` OctaWedge volumes with pure-noise `bin1` OR a shifted/different tomogram's `bin1` MUST detect misalignment (and abstain/reject the invalid coarse companion rather than copying fake structures onto `bin1`!).
   - **Evidence Separation**: Any structure promoted at `bin1` (or `bin2`) MUST preserve explicit provenance distinguishing (a) verified on fine volume (`Native` / `CoarsePriorSplit` / `FineResidual`), vs (b) macro coarse-only inheritance (`CoarseInherited` / `UnresolvedBundle` or coarse-supported weak Z-wall), so downstream STA / `tmv dock` / quantitative measurements never conflate coarse-only priors with fine-resolved density!
4. **Seamless Auto-Discovery + Explicit Override + Single-File Fallback**:
   - **Default (Zero Config for Desktop/CLI/L1 MCP)**: When running `tmv autoseg` on a target `bin1` or `bin2` OctaWedge tomogram, automatically discover valid sibling `bin4`/`bin2` OctaWedge companions (from `<stem>.tomo.json`, sidecar pyramid manifest/naming, or project `3_clean/`), validate geometric & physical cross-correlation alignment, and run the true multi-volume pyramid automatically.
   - **Explicit Override (CLI & L2 MCP)**: Allow explicitly supplying companion scale volumes (e.g., for external/cropped files like `Nav42` outside a `.tomo.json` project) and disabling auto-discovery (`--pyramid-volumes` / `--coarse-vol` / `--no-auto-pyramid-volumes` or equivalent clean CLI/MCP flags) for controlled ablations!
   - **Graceful Fallback**: When only 1 `.mrc` file is given (or companions fail alignment validation), fall back transparently to the existing single-file internal `box_bin` pyramid with a clear provenance note in `.autoseg.json` and UI badge.
5. **Backward Compatibility & Testability**:
   - Existing `tmv autoseg <single.mrc> --out <labels.tif>` invocations, `.labels.tif` format, `.tracks.json` schema (additive fields only), and all existing Rust unit tests MUST remain green.

### 3.2 Explicit Non-Goals
- Do NOT retrain `TmvSegNet-M` or build a new multi-scale neural checkpoint from scratch in this milestone (use existing `tmv-seg-m-v1.safetensors`, Hessian sheetness, `Classical v5`, and optional existing `TmvSegNet-F`).
- Do NOT implement deformable / non-rigid 3D registration between different acquisitions (only rigid/axis-aligned physical box alignment + small sub-pixel/integer crop-offset registration for same-tilt-series multi-bin volumes).
- Do NOT break held-out tilt verification (`wedge::Check`) or leak held-out views into saved pyramid levels.

---

## 4. Required Ablation Benchmark (Must Be Directly Enabled by the Design)

Right after implementation, we will run a 6-arm controlled ablation on `Nav42` (`390 × 390 × 195 nm` microvilli ROI where true independently dewedged `bin4`, `bin2`, `bin1` OctaWedge volumes exist) + full 4-lamella `bin2` cohort (`Nav34`, `Nav40`, `Nav42`, `Nav43`):
- **Arm 1**: Raw `Nav42 bin1 (3.813 Å/px)` 3D-CTF WBP + single-file 3-level pyramid
- **Arm 2**: `Nav42 bin4 (15.252 Å/px)` OctaWedge alone
- **Arm 3**: `Nav42 bin2 (7.626 Å/px)` OctaWedge + single-file 2-level pyramid
- **Arm 4**: `Nav42 bin1 (3.813 Å/px)` OctaWedge (`wiener` & `rawHF`) + **single-file internal `box_bin` 3-level pyramid**
- **Arm 5**: **`Nav42` True 3-Volume (`bin4` OctaWedge + `bin2` OctaWedge + `bin1` OctaWedge) Cascading Pyramid**
- **Arm 6**: **Null Controls**: (6a) Pure `bin1` noise, (6b) **Transplanted-Prior Null** (`Nav42` real `bin4`+`bin2` paired with phase-randomized or spatially shifted `bin1`) — verifying **0 FP** and automatic misalignment rejection!

---

## 5. Required Deliverables from Each Independent Architect

Write a rigorous, deeply concrete, directly implementable Rust engineering specification in clear Chinese (with exact English technical identifiers, structs, math formulas, file formats, and CLI/MCP/UI schemas) covering:
1. **Core Thesis & Radical Simplification**: Single sharpest architectural insight uniting OctaWedge's pyramid with AutoSeg's membrane + filament pyramid, and what over-engineering we explicitly refuse to build.
2. **End-to-End Architecture & Producer-Consumer Contract (`OctaWedge` → Storage/Discovery → `AutoSeg`)**:
   - Exact persistence of OctaWedge intermediate pyramid scales (including `Check`-safe handling, Wiener vs Raw selection, file naming / sidecar manifest / `<stem>.tomo.json` updates, disk overhead).
   - Exact auto-discovery priority order & explicit override resolution.
3. **Physical Registration, Sub-ROI Alignment & Misalignment Safety Gate**:
   - Exact coordinate math (`VolumeAffine`, odd-dimension truncation, half-voxel alignment).
   - How to handle BOTH full-FOV pyramids AND cropped ROIs with missing/zero MRC `ORIGIN` (e.g., `Nav42 bin1` inside `bin2`!) deterministically and fast.
   - Exact quantitative verification gate (NCC / edge-correlation / scale-sanity thresholds) that rejects shifted/mismatched/Transplanted-Prior volumes with near-zero false rejection on noisy `bin1` raw/dewedged tomograms.
4. **Multi-Volume Cascading Membrane & Filament Fusion Algorithms**:
   - **Membranes (`bin4 → bin2 → bin1`)**: Exact scale-space / logit / ridge / boundary-refinement math, memory-bounded execution (eliminating the `4 × 2.15 GiB` `bin1` OOM bug!), cleft-preservation (`12–15 nm`), and preventing coarse `bin4` staircasing from swallowing adjacent F-actin or hallucinating onto noise!
   - **Filaments (`bin4 → bin2 → bin1`)**: Exact mapping of external `bin4`/`bin2`/`bin1` volumes into `L0`/`L1`/`L2`, polarity/intensity normalization across differently-filtered OctaWedge scales, additive missed-filament recovery (`bin4` → `bin2` additions → `bin1` additions/splits), `ParentCoverageLedger` semantics, and Transplanted-Prior 0-FP guarantee.
5. **CLI, Desktop UI & 3-Tier MCP Interface Design + Failure Modes**:
   - Exact CLI flags, `AutoSegOpts` struct additions, `.autoseg.json` / `.tracks.json` provenance fields, Desktop UI automatic UX, and MCP L1/L2/L3 signatures.
   - At least 6 concrete failure traps (e.g., polarity flip between scales, Wiener vs rawHF mismatch, odd-dim half-voxel drift, `bin1` peak RSS blowup, `Check` tilt-leakage, coarse membrane mask clipping fine filaments) and exact mitigations.
6. **Phased MVP Implementation Plan & Verification Matrix**:
   - Concrete Phase 1/2/3 steps, touched files, LoC estimates, unit tests (including Transplanted-Prior Null & ROI offset round-trip), and acceptance criteria for the 6-arm `Nav42` ablation.
