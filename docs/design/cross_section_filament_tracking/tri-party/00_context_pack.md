# Shared Context Pack: Multi-View / Tangent-Orthogonal 2D Cross-Sectional Persistence-Attention Tracking for Cryo-ET 3D F-Actin & Filament Reconstruction

## 1. Problem Statement & Empirical Pain Points

In cryo-electron tomography (`cryo-ET`) of cellular structures (especially mouse intestinal brush-border microvilli and cortical actin networks), reconstructing continuous, individual 3D F-actin filaments (~7 nm diameter, right-handed double helix, ~36 nm half-pitch crossover, 11–13 nm center-to-center spacing inside fimbrin-crosslinked hexagonal microvillus cores) remains severely bottlenecked by **fragmentation ("断断续续")** and **bundle fusion / missed parallel strands**:

1. **Biophysical & tomographic root causes of fragmentation in single-slice XY or local 3D ridge tracking**:
   - **Helical crossover modulation**: F-actin is a double-stranded helix with a ~36 nm half-pitch crossover; its apparent cross-sectional width oscillates between ~4.5 nm (crossover waist) and ~7.0 nm (wide face) with periodic density dips.
   - **Out-of-plane drift & missing-wedge anisotropy**: Even a 2°–5° out-of-plane Z-tilt causes a 7 nm filament to drift completely out of a single XY slice every 80–150 nm; meanwhile single-axis cryo-ET missing-wedge elongation stretches point/tube contrast along Z (`σ_z / σ_xy ≈ 1.5–2.2×`, depending on dewedging).
   - **Tight bundle crowding**: Inside an intestinal microvillus (~80–110 nm lumen diameter), 15–25 tightly packed parallel F-actin strands sit only 11–13 nm apart center-to-center. In XY slices and isotropic 3D Frangi/DoG detectors, neighboring strands blur into fused stripes or suffer local dropout.
2. **User's direct visual observation (triggering this architecture study)**:
   - When scrolling orthogonally through a `YZ` cross-section slice along `X` (perpendicular to a microvillus bundle) in `Nav42` (`7.63 Å/px`), individual F-actin filaments appear as **discrete dark cross-sectional dots** inside the membrane ring that persist smoothly across dozens to hundreds of consecutive slices (with gentle helical wobble), whereas random cryo-ET noise speckles flicker and disappear within 1–3 slices.
   - Core architectural question posed by the user:
     > Can we first obtain coarse 3D localization / region & orientation priors from the large tomogram, then track structures using **2D sequential cross-sectional slicing from appropriate view(s)**—explicitly allocating **higher persistence attention** to cross-sectional locations where a structure repeatedly reappears across consecutive slices—and finally **reconstruct / fuse them back into continuous 3D single-filament polylines**?

## 2. Current Production System & Empirical Baseline (Measured Facts)

All production code lives in Rust (`TifMrcView Pro` / `tmv` CLI + MCP server, native CPU/Rayon + optional Burn Metal/CUDA, zero Python runtime dependency).

### 2.1 Existing Pipeline (`src-tauri/src/autoseg/`, commit `cdb3383`)
- **Domain-invariant preprocessing (`rods.rs`)**:
  - Soft gold-bead saturation (`4.5 * tanh(z/4.5)`) + 3D block-quantile directional spectral whitening + isotropic bandpass DoG (`s1=2.0 nm, s2=3.2 nm`) + `3.5 * tanh(v/3.5)`. Maps raw WBP (`DS-10002`), dewedged low-SNR (`Nav34`), and smooth Wiener (`Nav42`) onto a unified spectral manifold (`rx1 ≈ 0.76–0.90`, `bg_sd = 1.0`).
- **Classical v5.2 3D tracker + Pillar 0/1/2**:
  - Local 3D ridge + multi-orientation structure tensor + 3D polyline tracing + disjoint-block null-calibrated verification (`min_verified_z = 5.4 / 4.8`, 72% positive-voxel & 0.50 transverse-ridge gates).
  - **Pillar 0 (`pyramid.rs`)**: Coarse `bin4` (`~15–20 Å/px`) envelope -> fine `bin2` (`~7.6 Å/px`) guided peak-splitting (`CoarsePriorSplit`) + honest bundle fallback (`UnresolvedBundle`).
  - **Pillar 1 (`bridge.rs`)**: 1-DOF cubic-Hermite circular-arc gap bridging (`d ∈ [5, 45] nm`, `θ ≤ 26°`, `R_min = 25 nm`) with local laterally-offset decoy null calibration (`0/320 = 0.000%` empty-gap FPR).
  - **Pillar 2 (`lumen.rs`)**: Sign-invariant macromolecular contrast-dipole oriented `geom.tube_lumen` (3-state `Inside / Outside / Unknown`), cutting cytoplasmic clutter on `Nav34` by `-89.4%`.
  - **Output contract (`tracks_v2.rs`)**: `TrackGraphV2` (`.tracks.json`) storing `TrackV2 { id, kind: SingleFilament | UnresolvedBundle, scale_origin, points_vox, points_nm, point_prov: Detected | Bridged | CoarseInherited, length_nm, verified_z }`, `BridgeEdge`, `Junction`, `MergedChain`, plus 16-bit `.labels.tif` and downstream `tmv dock` (`6BNO.pdb` atomic fitting, which strictly consumes `PointProv::Detected` points only to prevent fitting hallucinated points).

### 2.2 Locked Blind Benchmark Suite & Measured Baseline Numbers

| Dataset | Shape `(Z, Y, X)` & Voxel Size | Modality / Challenge | Current `Classical v5.2 + Pillar 0/1/2` Baseline | Observed Shortcoming |
| :--- | :--- | :--- | :--- | :--- |
| **`DS-10002 Run 00012`** (EMPIAR-10989, blind held-out + human GT) | `(500, 928, 928)`, `13.80 Å/px` (189M vox) | Raw WBP, arbitrary XY orientations (`mean\|t\|=(0.43,0.82,0.16)`, `frac(\|tx\|>0.7)=0.16`), cortical networks + parallel bundles | `raw F1 = 0.2210` (`3.16×` published TARDIS v2 `0.07`), `skelR@3.5nm = 69.1%`, `masked F1 = 71.9%`, `n_single = 1165`, `med_len = 175.6 nm`, `29.3 s` | Gaps at faint crossovers & oblique tilts; `raw R = 30.9%` |
| **`Nav42`** (lab Falcon 4i microvilli ROI) | `(200, 768, 640)`, `7.63 Å/px` (98M vox) | Smooth Wiener + 3-level neural dewedged; diagonal microvilli (`mean\|t\|=(0.45,0.70,0.23)`, `frac(\|tx\|>0.7)=0.28`) + dense hexagonal core | `n_single = 116` (`+9 CoarsePriorSplit`, `+8 UnresolvedBundle`), `med_len = 130.1 nm`, `cleft = 0`, `59.0 s` | Many core filaments inside microvilli still fragmented or unresolved (~6–10 strands traced where cross-section shows 12–20+) |
| **`Nav34`** (lab Falcon 4i low-SNR microvilli) | `(128, 512, 512)`, `15.25 Å/px` (33M vox) | Low-SNR dewedged microvilli (`mean\|t\|=(0.59,0.66,0.21)`, `frac(\|tx\|>0.7)=0.43`), `--filament-anchor lumen` | `MV = 8,489 vox`, `Cyto = 9,061 (-89.4%)`, `U1 = 0`, `med_len = 129.6 nm`, `33.2 s` | Individual strands inside low-SNR microvilli break every ~80–130 nm despite visible persistence along bundle axis |
| **`null42` & `null34`** (3D FFT phase-randomized PSD-matched pure-noise twins) | Same spectra/autocorrelation as `Nav42` & `Nav34`, zero phase coherence | Adversarial correlated-noise null test (WBP & smooth Wiener `rx1 ≈ 0.79–0.90`) | **`0` / `0` voxels & tracks** (`2.0 s / 4.2 s`) | **HARD ZERO-FP GATE — MUST STAY `0 / 0`!** |

### 2.3 Empirical Lesson from Step 2 Neural Self-Training (Avoid Repeating!)
- A 3D U-Net (`TmvSegNet-F v2`, 3.27M params) trained with 3-value masked Noisy-Student + 10 paired phase-randomized pure-noise twins achieved `null42=0, null34=0`, **but collapsed on low-SNR/isolated microvilli strands** (`00012 raw F1=0.140, skelR=35.3%`, `Nav34 MV=-94.8%`, `3–5×` slower) because 3D conv nets learn a **high-density bundle texture shortcut** and suppress lower-SNR single strands under strict null penalties.

## 3. Host, Runtime & Architectural Constraints

1. **Hardware target**: Apple Silicon desktop (M1 Max, 10 CPU cores, 64 GB unified RAM, Metal GPU) + Linux/Windows workstations (CPU-only fallback MUST be fast and deterministic).
2. **Runtime latency budget**: Must add **≤ 15–30 s** on `Nav34` (`33M vox`), **≤ 45–60 s** on `Nav42` (`98M vox`), and **≤ 60–90 s** on `DS-10002` (`189M vox`) in pure Rust (`rayon` parallel CPU, zero mandatory Python/GPU dependency).
3. **Orientation & sample generality (CRITICAL)**:
   - MUST work for **arbitrary 3D filament orientations** (not hardcoded to X-axis / `YZ` slices! Even in `Nav42` microvilli sit at ~15°–30° off X, and in `DS-10002` filaments span 360° in XY and tilted Z).
   - MUST handle BOTH **tightly packed parallel bundles** (intestinal microvilli, filopodia, stress fibers) AND **sparse / crossing / moderately curved networks** (`DS-10002`, cortical actin, intermediate filaments, microtubules).
4. **Hard Scientific Honesty & Anti-Hallucination Invariants**:
   - **Zero false positives on `null42` & `null34`** (`pred_vox == 0`, `n_single == 0` under identical default parameters — no test-specific tuning!).
   - **Strict provenance separation**: Any interpolated / coasted / attention-bridged segment where local single-slice SNR fell below detection must be cleanly tagged (`PointProv::Detected` vs `PointProv::Bridged` or `Coasted`) so downstream subtomogram averaging (`STA`) and atomic docking (`tmv dock`) NEVER fit noise or bias FSC!
   - **No helical-phase distortion**: Smoothing/attention along the filament axis MUST preserve true 3D centerline trajectory (within ≤ 2 nm RMS) without straightening genuine curvature (`R ≥ 25 nm`) or hallucinating strands in empty cytoplasm/extracellular clefts.
5. **Compatibility & Integration**:
   - Must cleanly compose with existing `TrackGraphV2` (`.tracks.json`), Pillar 0 (`bin4->bin2`), Pillar 1 (`bridge.rs`), Pillar 2 (`geom.tube_lumen`), and Pillar 3 (`MCP L3 ops` — e.g. exposing cross-sectional slab/tracking primitives if appropriate).
   - Zero breaking changes to `TS_041_B` membrane segmentation or existing `autoseg` CLI defaults until proven superior on the locked blind benchmark suite.

## 4. Key Questions All 3 Architects Must Solve Rigorously

1. **Coarse-to-Orthogonal Frame Construction (大图定位 → 切片坐标系)**:
   - How should local slicing frames `(ê(s), û(s), v̂(s))` be discovered automatically without overfitting to microvilli? Compare: (a) **Bundle/Lumen-aligned Bishop/parallel-transport cross-sectional tubes** vs (b) **Fixed multi-view orthogonal sweeps (`YZ`, `XZ`, `XY` + optional oblique views)** vs (c) **Hybrid: Axis-aligned cross-section tracking inside coarse-localized anisotropic bundles + canonical 3-view/3D fallback for isotropic networks**!
   - How to avoid **parallel-transport frame twist**, **edge/boundary artifacts**, and **double-counting** when multiple bundles or crossing layers overlap in 3D?
2. **Cross-Sectional Representation & Missing-Wedge Anisotropy**:
   - In a cross-sectional plane `(u, v)` perpendicular to `ê(s)`, how does the 3D missing-wedge PSF project onto `(u, v)`? How should 2D cross-section detection separate two F-actin dots spaced 11–13 nm apart (including when stacked along the Z-elongated missing-wedge direction!)?
   - Should the cross-sectional slice operate on the whitened DoG field, raw/standardized density, or a multi-channel 2D slice (intensity + directional ridge + membrane exclusion)?
3. **Persistence-Attention Mechanism ("连续出现加注意力") — Exact Math, NOT Hand-Waving**:
   - Define the exact mathematical formulation of cross-sectional persistence attention: e.g., **forward-backward causal/anti-causal exponential / Kalman-RTS state-space filtering**, **36 nm helical-half-pitch matched sliding-slab / Viterbi dynamic programming**, **self-reinforcing attention field `A(s, u, v)`**, or **lightweight 2D+t recurrent/attention network** — and PROVE mathematically why it does **NOT** hallucinate persistent fake filaments in correlated Gaussian/Wiener noise (`null42`/`null34`, `rx1 ≈ 0.80–0.90`)!
   - Explicitly analyze the **positive-feedback / confirmation-bias trap**: if an attention loop feeds its own output back into its input on correlated noise (`rx1 = 0.90`), it can self-amplify random ridges into fake filaments! How do you guarantee strict zero-hallucination stability (`null42 == 0, null34 == 0`)?
4. **2D Multi-Strand Linking, Crossing/Swap Resolution & Helical Wobble**:
   - Inside a dense 20-strand microvillus core, how do you track 20 dots across 150 slices without **ID switches (strand swapping)**, **track merging**, or **false coasting across real filament ends**?
   - What exact state vector (position `(u, v)`, drift velocity `(du/ds, dv/ds)`, helical-wobble tolerance, persistence confidence, coast budget) and assignment solver (Hungarian / MHT / min-cost flow / Viterbi) achieves best accuracy within the CPU latency budget?
5. **3D Reconstruction, Multi-View Fusion & Provenance**:
   - How are tracked 2D cross-sectional trajectories `(s, u_k(s), v_k(s))` mapped back to 3D `(x, y, z)`, deduplicated/fused across overlapping views or with Classical v5.2 3D tracks, and statistically verified against disjoint-block / phase-null decoys?
   - How do we tag `Detected` vs `Coasted/Bridged` segments cleanly in `TrackGraphV2`?
6. **Phased Prototyping & Hard Ablation Gate**:
   - Define a fast **Phase 0 Python prototype & visual audit** (testable in 1–2 days on `Nav42`, `Nav34`, `DS-10002 00012`, `null42`, `null34` with explicit YZ movie/slice inspection!) followed by **Phase 1–3 native Rust integration**, with explicit Go/No-Go quantitative acceptance criteria against the locked baseline (`00012 raw F1 > 0.221`, `Nav42` resolved core strands & median length, `Nav34` MV continuity, `null42 == 0 && null34 == 0`).
