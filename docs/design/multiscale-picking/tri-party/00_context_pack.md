# Shared Context Pack: Multi-Scale Automatic Particle Picking (`bin2` OctaWedge Proposal + `bin1` Raw/3D-CTF Verification, De-blending & Supplement)

> **Purpose**: Strictly factual, architecture-neutral ground truth for a blind 3-party architecture design (`Party A`, `Claude Fable`, `Codex Astra`). Do not assume any pre-chosen architecture beyond the hard physics, compatibility, and resource constraints below.

---

## 1. Problem Statement & Target User Profile

### 1.1 User Motivation & Core Question
In `TifMrcView Pro` (`tmv`), missing-wedge restoration (**OctaWedge**) and 3D zero-phase denoising (**IcoSym-3D**) now support multi-level tomogram outputs (`bin4`, `bin2`, `bin1`), while membrane segmentation (2-level pyramid `bin4 -> bin2`) and filament tracing (3-level cascading pyramid `bin4 -> bin2 -> bin1 ROI`) already exploit physical multi-scale pyramids.

Automatic particle picking, however, is still single-scale. The user asks:
> *"自动挑颗粒也可以多尺度啊，bin2 在去楔之后的衬度比 bin1 强很多，在 bin2 去楔图上挑颗粒之后再在 bin1 补充，你觉得如何？"*

The system must design a **unified, physically sound, zero-training multi-scale automatic particle picking architecture** that leverages the superior contrast and Z-isotropy of `bin2` (and optionally `bin4`) OctaWedge/denoised tomograms while exploiting `bin1` (high-resolution raw / 3D-CTF phase-flipped) data for what `bin2` cannot do — **without** introducing missing-wedge hallucination bias, `8×` memory/compute blowup, or regressions on single-scale inputs.

### 1.2 Target Cryo-ET Regimes (All 3 Must Work Out-of-the-Box)
1. **Regime 1 — Purified / isolated large complexes** (Benchmark: **EMPIAR-10045**, 7 tilt series of purified yeast 80S ribosomes, diameter `~28–30 nm`, native `bin1 = 2.17 Å/px`, `bin2 = 4.34 Å/px`, `bin4 = 8.68 Å/px`; dense gold fiducials especially on `TS_08` & `TS_09`).
2. **Regime 2 — Cellular in-situ crowded macromolecules** (Benchmark: **EMPIAR-10988**, 10 tilt series of *S. pombe* cryo-FIB lamellae, native `bin1 = 3.37 Å/px`, `bin2 = 6.74 Å/px`, `bin4 = 13.48 Å/px`; crowded cytoplasm, polysomes touching at `~1.0–1.1× D`, membrane-bound ribosomes, vesicles, microtubules, organelles; target resolution competitive with RELION-5 / Warp-M).
3. **Regime 3 — Small/medium & structure-associated targets (`6–15 nm`, `150–600 kDa`)** (Benchmark: in-house **intestinal brush-border microvilli** cryo-FIB lamellae `Nav42` / `Nav34`, `bin1 = 3.81 Å/px`, `bin2 = 7.63 Å/px`, `bin4 = 15.25 Å/px`; membrane-bound complexes, actin-membrane crosslinkers / myosin bridges, plus synthetic phantom benchmarks with known ground-truth coordinates, crowding, and diameters `8 nm`, `14 nm`, `28 nm`).

### 1.3 Quantified Pain Points of Current Single-Scale Pickers in `tifview`
1. **`sta::pick::blobs` + `sta::project::cards` (`tmv sta --auto` / cards)**:
   - Hardcodes `SEARCH_VOXEL = 16.0 Å` (`~bin4–bin8`) and `LADDER = [90, 120, 160, 210, 280, 370, 490] Å`, operating **only** on the raw tomogram (`Source::path`; `Source::look` is explicitly ignored in `cards()`).
   - Consequence: low SNR in thick cellular lamellae (`10988`), misses `< 12 nm` complexes, collapses touching polysomes/clusters into single coarse blobs, and yields coarse `±16–32 Å` initial centers.
2. **`sta::search::search` / `search_gpu` + `sta::circled::find` (`tmv sta --marks` / `--template`)**:
   - Runs Roseman locally normalized 3D cross-correlation (`TILE = 64`, `BOX = 32` / `N = 16`, coarse `grid(30°)` angular grid) at a single downsampled grid (`size / 18` or `size / 9`, typically `12–20 Å/px`).
   - Cannot discriminate high-frequency (`10–25 Å`) structural identity at `bin1` (where `Δθ ≈ d_res / D` requires `3°–6°` angular precision — infeasible globally over an entire `bin1` volume!).
   - Directly running `search` globally at `bin1` explodes compute (`8×` voxels × `(30°/5°)³ ≈ 216×` rotations = `>1,700×` FLOPs) and overflows VRAM/RAM.
3. **`autoseg::particles::detect_particles` (`tmv autoseg`)**:
   - Hardcodes downsampling to a single `~20 Å/px` (`2.0 nm`) grid capped at `8,000,000` voxels with 4 diameters `[14, 20, 26, 32] nm`, Hessian isotropy filter `|λ₁|/|λ₃| >= 0.22`, and `min_z = 4.2`.
   - Completely blind to `< 12 nm` particles, cannot split closely packed particles, and performs no raw high-resolution verification.
4. **Empirical Failure Mode of Naive Denoised/Restored Picking (Already Diagnosed on EMPIAR-10045)**:
   - Strong `IcoSym-3D` / `OctaWedge` collapses ice background `MAD` by `4–9×` and drops high-frequency power to `10⁻⁴–10⁻⁶`.
   - Running raw-calibrated gold detection (`med - 10*MAD`), unregularized spectral whitening, or naive global `MOST_KEPT = 3000` caps directly on enhanced volumes caused `45×–119×` false masking of real particles on `TS_08/09` and whitening noise blowup.
   - Single-scale fixes (provenance decoupling `RawVolRef` / `PickVolRef` / `StaEvidence`, 8× coarse 3D CC alignment guard, Tier-0 raw masking, Tikhonov whitening, per-tile de-meaning, `picks.report.json` funnel) are already designed in `docs/design/denoised-picking/tri-party/04_final_design.md` and implemented on branch `agy/denoised-picking` (`d65ad25`, ready to merge/build upon).

---

## 2. Host, Hardware & Codebase Constraints

### 2.1 Hardware & Volume Scale Budgets
- **Lab GPU server (`amax`)**: 2× NVIDIA RTX 3090 (24 GB VRAM each), 40 CPU cores, 251 GB RAM.
- **Target user workstations**: Apple Silicon Mac (M1–M4, 16–64 GB unified memory, Metal/WGPU) or single Linux/Windows GPU workstation (8–24 GB VRAM, CUDA/Vulkan).
- **Typical Tomogram Sizes (f32 uncompressed)**:
  - `bin4` (`~9–16 Å/px`): `500×500×150` to `1024×1024×200` → `150 MB – 840 MB` (fits easily in RAM & GPU).
  - `bin2` (`~4.3–8 Å/px`): `1000×1000×300` to `2048×2048×400` → `1.2 GB – 6.7 GB` (fits in RAM; tiled on GPU).
  - `bin1` (`~2.0–4.0 Å/px`): `2000×2000×600` to `4096×4096×800` → `9.6 GB – 53.7 GB` (**DOES NOT fit whole in 16–32 GB desktop RAM or 8–24 GB GPU VRAM!** Must be accessed via bounded tiled/slab/ROI streaming from disk / `memmap2` / MRC header-offset slice reads!).
- **Runtime & Resource Ceilings**:
  - Peak extra host RAM during multi-scale picking: `<= 4 GB` on desktop, `<= 8 GB` on server even for `4096×4096×600` `bin1`.
  - Peak GPU VRAM: `<= 6–8 GB` (must run cleanly on an 8–12 GB GPU and never OOM on 24 GB RTX 3090).
  - Wall-clock target: Stage 2 (`bin1` local verification + de-blending + optional small-particle ROI supplement) should add `<= 1.5×–2.5×` the wall time of Stage 1 (`bin2` picking), NOT `8×–100×`.

### 2.2 Existing Codebase & Interfaces (`claude/wedge-quality-1796439082` at `9088430`)
- **Language / Stack**: Rust (`edition = 2021`), `rayon`, `memmap2`, `burn 0.22.1` + `cubecl`/`wgpu`/`cuda`/`metal`/`vulkan`, `serde`/`serde_json`, Tauri v2 desktop, headless CLI binary `tmv`, stdio JSON-RPC MCP server (`tmv mcp`).
- **Existing Multi-Scale Infrastructure to Align With (Not Reinvent)**:
  - `src-tauri/src/autoseg/pyramid.rs`: Canonical half-voxel physical coordinate contract `p_nm = origin_nm + (vox + 0.5) * apix_nm`, integer `box_bin_volume`, `ScaleRoute`.
  - `src-tauri/src/tomo/dataset.rs`: `.tomo.json` registry holding sibling tomograms (`Tomogram { path, bin, kind, look, ... }`, `Look { path, scale, offset }`) and tilt-series metadata (tilt angles, CTF defocus/astigmatism/handedness, pixel size, dose).
  - `src-tauri/src/tomo/auto.rs` (`157ad05`): `tmv tomo` now defaults to **3D-CTF phase-flipped WBP** whenever output spacing `<= 10.0 Å/px` (`bin2`/`bin1`) or `--for sta`.
  - `src-tauri/src/wedge.rs`: OctaWedge missing-wedge restoration producing `bin4` / `bin2` / `bin1` restored volumes (preserving measured Fourier components outside the missing wedge, network-infilling inside the wedge; optional even/odd half training).
  - `src-tauri/src/sta/seeds.rs` (`1b41308`): Canonical binary handoff format **`TMVSEED1`** (explicit `axis_order`, `handedness`, `voxel_convention`, `polar_cone_deg`, `selection_digest`, CRC32+SHA-256, zero silent `MOST_SEEDS=3000` truncation, `tmv sta --seeds <file>`, `tmv seeds dump`).
  - `src-tauri/src/sta/selection/mod.rs` (`1b41308`): 3-tier desktop selection session (`RawSeed ⊂ PatchRecord ⊂ UnitRecord`) + binary `TMVSCOR1` `ScoreTable` for zero-IPC threshold scrubbing.
  - `src-tauri/src/autoseg/objects.rs` + `src-tauri/src/script/` (`1b41308`): `TMS-1` sandboxed 3D object/surface algebra (`obj.cc`, `surf.extract`, `obj.dist`, `sta.seeds_from_surfels`) available via MCP `script.run`.
  - `src-tauri/src/sta/{input.rs, exclusion.rs, search.rs, search_gpu.rs, circled.rs}` on `agy/denoised-picking` (`d65ad25`): Provenance separation (`RawVolRef`, `RawSeriesRef`, `PickVolRef`, `StaEvidence`), 8× 3D CC coordinate guard, Tier-0 raw exclusion masking, Tikhonov whitening, `picks.report.json`.
  - `src-tauri/src/sta/tilt.rs` (plus Wave-3.5 sub-tilt branch `agy/wave3-subtilt` `45bdfc7`): Raw 2D tilt-series forward/backprojection and CTF per-particle defocus geometry.

---

## 3. Hard Requirements & Explicit Non-Goals

### 3.1 Non-Negotiable Physics & Correctness Invariants
1. **Gold-Standard Zero-Reference-Bias Firewall**:
   - Denoised / OctaWedge densities (`domain != Raw`) MUST NEVER enter STA half-maps, gold-standard FSC, or shared initial templates (`card.mrc`).
   - Any high-resolution (`bin1` or `< 15–20 Å`) verification, scoring, or residual de-blending MUST operate on **un-denoised raw / 3D-CTF phase-flipped data** (or raw 2D tilt images) with exact missing-wedge masking and noise whitening — NEVER trusting OctaWedge-synthesized Fourier components inside the missing wedge at high spatial frequency!
2. **Exact Half-Voxel Cross-Scale Geometry**:
   - Every coordinate transfer across `bin4 ↔ bin2 ↔ bin1 ↔ raw ↔ OctaWedge` MUST obey exact half-voxel physical center mapping `x_fine = scale * (x_coarse + 0.5) - 0.5 + offset` (plus verified `crop_end_vox` handling for odd dimensions), and cross-file bindings MUST pass the 8× coarse 3D CC alignment check (`(0,0,0) ± 1` vox, `peak_z >= 5.0`) to block silent Y-flips, rotx swaps, or crop offsets.
3. **Graceful Multi-Scale Degradation & Backward Compatibility**:
   - Must work across all available pyramid combinations:
     - Full pyramid: `bin2 OctaWedge` + `bin1 Raw (3D-CTF)` (+ optional `autoseg` bio-ROI labels & raw tilt series);
     - Partial pyramid: `bin4 OctaWedge` + `bin2 Raw`, or `bin2 OctaWedge` + `bin2 Raw` (no `bin1` on disk), or `bin1 Raw` alone (auto box-binned on-the-fly if no companion);
     - Bare single `.mrc` without `.tomo.json`: preserves backward-compatible single-scale behavior cleanly without erroring.
4. **Unified Coverage Across Picking Modes**:
   - Must clarify exact contract for:
     - **Mode A (Template / Example-Guided)**: `tmv sta --template` and `tmv sta --marks` (known 3D reference or user-circled examples);
     - **Mode B (Template-Free Automatic Discovery)**: `tmv sta --auto` / `cards` and `tmv autoseg` (`particles` class);
     - **Mode C (Bio-ROI Constrained / Small-Target Picking)**: Picking inside/near segmented membranes, vesicles, or filament bundles (e.g., `±15–25 nm` membrane shell or residual volume after masking large particles).
5. **Determinism, Zero Silent Truncation & Auditability**:
   - Deterministic RNG seeds, deterministic tie-breaking `(source_id, z, y, x, rot_idx)`, no silent `MOST_KEPT = 3000` dropping across tomograms without explicit funnel telemetry (`picks.report.json`).
   - Every particle emitted into `TMVSEED1` / `particles.csv` / `picks.report.json` carries explicit provenance (`scale_origin`: e.g. `Bin2Verified`, `Bin1Deblended`, `Bin1SmallSupplement`, `Bin2Fallback`, coarse score, fine raw verification score/z-score, rejection reason if pruned).

### 3.2 Explicit Non-Goals
- **No supervised deep-learning particle picker**: Do NOT require labeled training data or heavyweight external Python neural pickers (CryoYOLO/DeepFinder/Tomotwin); must remain pure-Rust + Burn/CubeCL/Rayon, self-contained, zero-training, generalizable to novel specimens.
- **No rewrite of OctaWedge training (`wedge.rs`) or STA iterative refinement (`sta::refine` / `sta::tilt`)**: Only consume their outputs/formats (`TMVSEED1`, `.tomo.json`, raw/CTF MRC, optional `.labels.tif`).
- **No full-volume `bin1` global 6D search**: Explicitly reject brute-force global 3D template matching over full `bin1` tomograms.

---

## 4. Grounded Scientific & Empirical Evidence

1. **Resolution-Dependent Angular & Spatial Sampling Physics**:
   - Roseman locally normalized cross-correlation (FLCF; Roseman 2003, Frangakis 2002, Chaillet/PyTOM 2023, Cruz-León/GAPSTOP 2024): angular step needed to avoid peak attenuation at target resolution $d_{\text{res}}$ for particle diameter $D$ is $\Delta\theta \approx d_{\text{res}} / D$ rad ($\approx 57.3^\circ \cdot d_{\text{res}} / D$).
     - At `bin2` coarse matching ($d_{\text{res}} \approx 35\text{–}45\text{ Å}$, $D = 280\text{ Å}$ ribosome): $\Delta\theta \approx 8^\circ\text{–}10^\circ$ (or `15°–20°` for initial proposal) → tractable globally.
     - At `bin1` fine verification ($d_{\text{res}} \approx 12\text{–}18\text{ Å}$, $D = 280\text{ Å}$): $\Delta\theta \approx 2.5^\circ\text{–}3.7^\circ$ → **only tractable inside a local cone (`±15°–20°`) and local box (`±3–6 nm`) around coarse proposals**!
   - **2DTM / High-Res Verification Principle** (Rickgauer et al., *eLife* 2017; Lucas et al., *eLife* 2021): High spatial frequencies (`10–25 Å`) carry dramatically higher structural specificity than low-frequency (`40–100 Å`) blob shapes, allowing near-complete rejection of gold-like artifacts, membrane kinks, and denoiser/wedge hallucinations once coarse candidates restrict the 6D search volume by `>100×`.
2. **Physical Scale Regimes (`bin2` vs `bin1`)**:
   - **Large complexes (`D >= 18–20 nm`, e.g., 80S ribosome `28 nm`, proteasome `15×20 nm`)**: At `bin2` (`4.3–7.6 Å/px`), a ribosome spans `37–65` voxels (Nyquist `8.6–15.2 Å`). For *center discovery*, `bin2` OctaWedge is already Nyquist-oversampled; global `bin1` discovery adds almost zero isolated ribosomes while multiplying noise false positives and cost. What `bin1` *does* uniquely contribute here is: (i) **high-frequency false-positive rejection** on raw 3D-CTF data, (ii) **crowded-cluster de-blending** (splitting touching polysomes / membrane-attached pairs whose blurred `bin2` blobs merged), and (iii) **sub-voxel center + fine Euler pose initialization**.
   - **Small/medium complexes (`D = 6–14 nm`, e.g., 150–500 kDa proteins, membrane complexes, crosslinkers)**: At `bin4` (`13–16 Å/px`), an `8 nm` complex is only `5–6` voxels across and disappears into DoG/membrane blur; even at `bin2` (`6.7–7.6 Å/px`), it is `10–12` voxels and can be suppressed near high-contrast membranes or large ribosomes. Here, **targeted `bin1` supplement discovery** inside bounded regions (residual volume after subtracting/masking already-found large particles, and/or biological ROI shells like membrane `±15–20 nm` or filament corridors) is physically essential.
3. **Wedge-Restoration Asymmetry & Hallucination Risk**:
   - OctaWedge preserves measured Fourier wedges and fills the missing wedge via a 3D U-Net trained on rotated subcubes. Outside the missing wedge (low–mid frequencies), morphology is strongly clarified; inside the missing wedge at high frequencies (`< 15–20 Å`), phase is synthetic.
   - If a coarse peak on `bin2` OctaWedge is a pure missing-wedge hallucination or membrane-streak knot, evaluating it on raw 3D-CTF `bin1` with the **true missing-wedge mask** (zeroing unmeasured wedge frequencies) and **whitened high-pass band** immediately exposes its lack of true measured-wedge signal.
4. **Empirical Calibration Lessons from `tifview` Benchmarks**:
   - EMPIAR-10045 raw baseline (`tmv sta --marks`): ~`708`–`1,050` particles across 7 TS (`TS_08` & `TS_09` rich in gold beads); naive denoised picking collapsed `TS_08` & `TS_09` to nearly 0 picks until raw-companion Tier-0 masking and Tikhonov whitening were enforced.
   - EMPIAR-10988 (10 TS cellular *S. pombe*): strong background crowding (membranes, organelles, polysomes); global `MOST_KEPT = 3000` cap starves tomograms and distorts cross-tomogram thresholds.
   - In-house microvilli (`Nav42`, `Nav34`): high-contrast ribosome cytoplasm next to lower-contrast microvilli actin cores caused global-MAD detectors to over-fire `2–3×` in cytoplasm while under-detecting inside microvilli; **local variance normalization** solved this completely in `autoseg/rods.rs`.

---

## 5. Required Deliverables from Each Designer

Produce a concrete, implementable engineering specification (in clear Chinese with exact English technical identifiers) covering:
1. **Core Thesis & Radical Simplification**: The sharpest architectural insight unifying `bin2` OctaWedge and `bin1` Raw/3D-CTF; what complexity you explicitly refuse to build and why.
2. **Multi-Scale Architecture & Volume Pyramid Contract**: End-to-end dataflow (ASCII/Mermaid), exact `.tomo.json` / CLI / MCP discovery of `(bin4?, bin2_octawedge?, bin2_raw?, bin1_raw?, labels?, series?)`, exact half-voxel coordinate math, and graceful fallback matrix.
3. **Core Algorithms & Exact Math Across All 3 Picking Modes**:
   - Stage 1 (`bin2` OctaWedge / coarse high-recall proposal) for both Template/Marks mode AND Template-Free Discovery (`cards` / `autoseg::particles`);
   - Stage 2A (`bin1` raw 3D-CTF local ROI high-res verification & hallucination rejection — exact frequency band, wedge mask, local whitening, statistical calibration / null test without global `bin1` FFT);
   - Stage 2B (`bin1` local crowded-cluster de-blending / multi-peak separation — exact trigger criterion, residual/iterative subtraction or local peak splitting, stopping rule so isolated particles are never double-picked);
   - Stage 2C (`bin1` targeted small-particle supplement — exact ROI/residual trigger, scale range `6–14 nm`, local variance normalization, membrane/gold veto, false-positive guard).
4. **Memory-Bounded `bin1` Streaming & GPU/CPU Execution Engine**: How to extract thousands of `bin1` ROIs from a `20–50 GB` MRC file in `< 4 GB` RAM and `< 6–8 GB` VRAM with high I/O locality (Z-slab / morton-order batching, zero full-volume allocation, GPU batching).
5. **Failure Modes, Edge Cases & Correctness Invariants**: At least 6 concrete cryo-ET/engineering traps (e.g., template-free runs lacking a high-res template for Stage 2A, half-voxel drift, defocus/CTF inversion across Z-height, over-splitting a single elongated/asymmetric complex into 2 false particles, OctaWedge-only runs with no raw `bin1`, cross-tomogram score drift) and exact mitigations.
6. **Concrete Rust Module Layout, `TMVSEED1`/UI/MCP Integration, Phased MVP Plan & Quantified Ablation Protocol**: Exact files/structs/CLI flags, integration with `d65ad25` + `TMVSEED1` + `TMVSCOR1`, phased milestones (P0/P1/P2), and an exact ablation table on EMPIAR-10045, EMPIAR-10988, and microvilli/synthetic phantoms with hard pass/fail gates.
