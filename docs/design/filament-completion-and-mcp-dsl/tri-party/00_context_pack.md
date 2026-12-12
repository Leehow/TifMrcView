# Shared Context Pack — Cryo-ET 3D Filament Gap Completion, Generalizable Anatomical Anchoring, and Agent-Programmable Formula/Operator DSL in `tmv` MCP

## 1. Problem Statement & Real-World Pain Points

**Product Context**: `TifMrcView Pro` (`tmv`) is a native Rust + Tauri + Burn (CUDA / Apple Metal / Vulkan / CPU) Cryo-ET & Cryo-EM desktop viewer, CLI, and 3-tier MCP server (no Python required at runtime). It performs zero-click 3D morphological segmentation (`tmv autoseg`), Uniform-Threshold Raw-Density Color Zone 3D publication rendering (`tmv figure`), and automated geometry-constrained molecular docking (`tmv dock`).

**Observed Scientific Failure Modes on Real Cryo-ET Tomograms**:
1. **Low-SNR Filament Fragmentation (Gaps along Continuous Filaments)**:
   - On cellular cryo-ET tomograms of mouse intestinal microvilli (`Nav42` at `7.626 Å/px` dewedged/Wiener, `Nav34` at `15.252 Å/px` dewedged WBP) and RPE-1 stress fibers (`CZI DS-10002 / EMPIAR-10989` at `13.48–13.80 Å/px` raw WBP), genuine 7 nm F-actin strands are physically continuous (`150–600+ nm`, persistence length $L_p \approx 10\,\mu\text{m}$), yet local SNR drops and missing-wedge anisotropy break individual tracks into collinear fragments separated by `10–40 nm` low-contrast gaps.
   - Global blind 136-direction line-integral search requires a high multiple-testing threshold (`Z >= 5.0`) to maintain `0` false positives on 3D-PSD-matched phase-randomized surrogates (`null42`, `null34`). Consequently, faint `Z ~ 1.5–3.0` segments along a known straight axis break or drop out.
2. **Dense Cytoplasmic Macromolecular Clutter vs. True Cytoskeletal Filaments**:
   - In `Nav34` (`512×512×128 @ 15.25 Å/px`), empty vitreous ice (`U1`) has `std ≈ 0.75` while dense ribosome-packed apical cytoplasm / terminal web has `std ≈ 1.45` (`1.93×` local variance).
   - Pure classical filtering (`M1 v5`: 3D block-quantile directional whitening + isotropic DoG `σ1=2.0, σ2=3.2 nm` + 136-dir line scan + polyline tracing) achieved `71.7%` skeleton recall (`@3.5 nm`) and `72.9%` partial-label masked F1 on blind held-out `DS-10002 Run 00012` (vs. published TARDIS v2 `F1=0.07, Recall=0.04`), and `0` tracks on both phase-randomized null surrogates (`null42`, `null34`), **yet** still produced `126–272` unwanted short/criss-crossing cytoplasmic tracks in `Nav34`'s dense right-hand cytoplasm, and lowering sensitivity to suppress cytoplasm simultaneously dropped weaker genuine strands inside microvilli shafts (`46 -> 22` tracks).
3. **The Generality vs. Specimen-Specificity Dilemma**:
   - A human structural biologist looking at `Nav34` immediately knows two domain truths: (a) *"only long straight strands originating inside / continuously connected from the microvilli count as microvillar F-actin — the messy criss-crossing clutter in the back cytoplasm is not F-actin"*, and (b) *"where a straight linear strand has a short break, check the weak contrast along the straight continuation and complete it."*
   - **Critical Product Constraint**: Hardcoding *"microvilli-only"* rules into the default detector would overfit one lab's sample and break other customers' diverse cryo-ET specimens (stress fibers, lamellipodia Arp2/3 70° branching networks, neuronal axons, cilia/flagella, bacterial filaments, viral fibers, desmosome cadherin bridges, amyloid fibrils, mitochondrial cristae, nuclear lamina, etc.).
   - Furthermore, real structural biology labs have hundreds of bespoke morphological/spatial hypotheses that no fixed GUI checkbox set can anticipate—whereas customers increasingly pair `tmv` via MCP with their own frontier AI agents.

## 2. Existing Codebase & Architecture Facts (Grounded in Repo)

1. **Filament Segmentation & Shared Polyline Engine (`src-tauri/src/autoseg/`)**:
   - `rods.rs`:
     - `block_quantile_whitened_dog_3d(...)`: 64³ half-overlapping Hann block 20th-percentile 3D directional PSD whitening + isotropic band-pass DoG (`σ1=2.0, σ2=3.2 nm`) + soft saturation `3.5 * tanh(v/3.5)`. Empirically proved to collapse raw WBP (`DS-10002`), dewedged WBP (`Nav34`), and smooth Wiener (`Nav42`) onto the same spectral manifold (`rx1 = 0.80–0.83, HF_ratio = 0.17–0.20`) and boost `DS-10002` actin contrast from `+0.63 SD -> +1.05 SD`.
     - `FilamentEvidenceField { dims, apix_nm, score, ridge, dir1, dir2, verify_filt, verify_block_sd, neural_primary, excl }`.
     - `trace_filament_polylines(ev, cfg) -> (Vec<bool>, Vec<ThinFilamentTrack>)` where `ThinFilamentTrack { id: u32, points_vox: Vec<[f32; 3]>, length_nm: f32, mean_score: f32, verified_z: f32 }`.
     - Supports crossing tracks (`|dot| < 0.78`), damped sub-voxel transverse recentering, disjoint 24 nm block physical verification on `verify_filt`, straightness (`end_to_end / arc >= 0.88`), and `TMV_ROD_DUMP_TRACKS` JSON export.
   - `filament_net.rs`:
     - Native Rust/Burn zero-Python `TmvSegNet-F` (`TmvSegNetM`, widths `[8,16,32,64,96]`, `1.36M` params, `2.74 MB` fp16 `.safetensors`, Metal/CUDA parity `mean_diff = 0.000958` vs PyTorch).
     - Consumes domain-invariant 3D-whitened DoG input; supports single-scale (`M2a`), 2-level coarse-to-fine pyramid (`M2b`, `in_ch=3`), optional 5-channel orientation dyad `Q = uu^T - I/3` (`M2b+Q`), and Hybrid Union (`M3`: neural score + physical whitened DoG disjoint-block verification).
   - `sheets.rs` & `membrane/mod.rs`:
     - Native Burn `TmvSegNet-M` 2-level membrane pyramid + geodesic recovery (`TS_041_B SD@2nm = 0.5434`) + pure-math 3D Hessian sheetness fallback. Outputs `membrane_mask: Vec<bool>` BEFORE filament detection runs in `autoseg::segment_volume`.
   - `eval.rs`: exact `O(N)` anisotropic 3D Euclidean distance transform `edt_3d_nm` (Felzenszwalb-Huttenlocher).

2. **Existing 3-Tier MCP & Typed L3 DAG Pipeline Engine (`src-tauri/src/contract/ops.rs`, `src-tauri/src/pipeline_dag/`)**:
   - **Tier 1 (High-Level Auto)**: `tmv_autoseg`, `tmv_tomo`, `tmv_dock`, `tmv_figure`, `tmv_view` (human-friendly defaults, diagnostic hints).
   - **Tier 2 (Parameterized Control)**: `tmv_seg_learn`, `tmv_seg_apply`, `tmv_iso`, `tmv_fitmap`, fine-grained CLI/MCP flags.
   - **Tier 3 (Typed Atomic Operators & Zero-I/O DAG)**: `tmv_op` + `tmv_pipeline`:
     - Enforces **before allocating a single voxel**: `<= 32` nodes, `<= 64` edges, acyclic (Kahn topological sort), **zero shell / arbitrary code execution**, strict `PortType` checking (`ScoreField<f32>` cannot connect to `LogOdds<f32>` without explicit converter), unified-memory peak budget (`artifacts::memory::check_budget`), ref-counted intermediate buffer dropping & disk scratch spill, runtime `VolumeFrame` (`dims`, `apix_a`, `origin_a`) compatibility checks, and full `.tmv-meta.json` provenance recording for deterministic replay.
     - Existing `SlotValue` variants in `pipeline_dag/types.rs`: `Volume(F32Buf, VolumeFrame)`, `ScoreField(F32Buf, VolumeFrame)`, `LogOdds(F32Buf, VolumeFrame)`, `EdgeCost(F32Buf, VolumeFrame)`, `Labels(Vec<u16>, VolumeFrame)`, `Mask(Vec<bool>, VolumeFrame)`, `Json(Value)`, `Png(...)`.
     - Existing `seg.*` ops: `seg.sheetness`, `seg.score_to_logodds`, `seg.edge_weights`, `seg.cut_unary`, `seg.sheets`, `seg.rods`, `seg.particles`, `seg.edt_nm`, `seg.components`, `seg.eval`.

3. **Host & Runtime Constraints**:
   - Pure Rust native binary (`tmv` CLI/MCP + Tauri desktop GUI), cross-platform macOS (Apple Silicon Metal 16–64 GB unified RAM) + Linux (NVIDIA CUDA 16–24 GB VRAM) + CPU fallback.
   - Typical tomogram sizes: `512×512×128` (`33M` vox, `134 MB` f32) to `928×928×220` (`189M` vox, `758 MB` f32). Target interactive runtime for post-processing/bridging/filtering/formula evaluation: `< 1–3 s` per tomogram, peak extra RAM `< 1.5 GB`.
   - **Security & Trust Invariant**: MCP clients may be untrusted or autonomous third-party agents. NEVER execute arbitrary Python/shell/WASM with host I/O or unbounded loops. Any customer/agent formula DSL must be strictly sandboxed, deterministic, terminating (no unbounded loops / recursion), memory-bounded, and fully serializable into reproducible `.tmv-meta.json` / `.autoseg.json` recipes.
   - **Scientific Honesty Invariant (Zero Hallucination)**: Gap completion MUST NOT fabricate filaments across truly empty noise/ice merely because two random noise tracks happen to align; every bridged gap must have verifiable physical evidence AND explicit provenance distinguishing directly detected vs. gap-bridged segments (so downstream length measurements, STA picking, and molecular docking remain scientifically auditable!).

## 3. Relevant Primary Literature & Mathematical Foundations

1. **Orientation-Score & Sub-Riemannian Geodesic Tracking on $\mathbb{R}^3 \times S^2$** (Duits, Meesters, Mirebeau, Portegies, *JMIV* 2018, *"Optimal paths for variants of the 2D and 3D Reeds-Shepp car"*; Bekkers et al., *SIAM J. Imaging Sci.* 2015):
   - Lifts 3D density into position-orientation space $\mathbb{R}^3 \times S^2$ and computes data-driven Euler elastica / forward-only Reeds-Shepp geodesics minimizing curvature-weighted path length $\int C(\gamma, \dot\gamma)\sqrt{1 + \beta^2 \|\kappa\|^2}\,ds$ via anisotropic Fast Marching / sub-Riemannian metrics. Resolves crossings cleanly and prevents Euclidean shortcuts across background noise.
2. **Cryo-ET Filament Tracing & Linking**:
   - **Rigort et al. (*JSB* 2012, Amira XTracing)**: Cylindrical template correlation + orientation field + directional tracing.
   - **BundleTrac (2018) / Spaghetti Tracer (2022) / Struwwel Tracer (2024)**: Exploits semi-flexible polymer stiffness / bundle priors and iterative seed-and-trace for cellular actin & microtubules.
   - **TARDIS v2 / DIST (Kiewisz, Bepler et al., *bioRxiv* 2024)**: Separates semantic detection (`FNet`) from $\mathrm{SO}(3)$-invariant point-cloud instance linking (`DIST` transformer + graph cut), but Suppl. Table 4 shows `FNet` alone gets only `Recall=0.04, F1=0.07` on `DS-10002` actin when upstream semantic signal is weak.
   - **TracET (Alvarez Brecht et al., *PLOS ONE* 2025)**: Converts noisy semantic segmentations into topologically clean 3D skeletons/graphs with quantitative topology benchmarks.
   - **Medioni Tensor Voting (3D Stick/Plate/Ball Voting)**: Propagates local orientation support along osculating circular arcs to enhance collinear broken curves and measure local nematic coherence vs. isotropic clutter.
3. **Quantitative Cryo-ET Honesty**:
   - `DS-10002` human ground truth is incomplete/sparse (many real actin filaments unlabeled); synthetic benchmarks must never hardcode one specimen's lattice pitch (`10–12 nm`); phase-randomized PSD-matched real surrogates (`null42`, `null34`) must stay at `~0` false positives even WITH gap completion enabled!

## 4. Core Design Questions Every Party Must Solve Concretely

Design a unified, implementable architecture covering ALL FOUR interlocking pillars:
1. **Pillar 1 — Scientifically Honest 3D Filament Gap Completion & Graph Linking (Universal L1)**:
   - Exact mathematical formulation for bridging broken collinear/curved filament segments (e.g., 1-DOF contrast-verified Euler elastica / sub-Riemannian geodesic / global graph matching / multicut / tensor voting — compare trade-offs rigorously and pick the exact winner!).
   - Exact statistical guardrails preventing hallucinated bridges across empty ice or dense cytoplasm (including exact 1-DOF null calibration, maximum gap bounds, crossing/bifurcation handling for Arp2/3 `70°` branches vs. parallel bundles, and provenance tagging of detected vs. bridged segments).
2. **Pillar 2 — Generalizable Anatomical / Topological Anchoring (Universal L2, Zero Microvilli Overfitting)**:
   - How to express *"only filaments originating from / connected to region A"* (e.g., `Nav34`/`Nav42` microvilli lumen -> terminal web rootlets) as a **universal, reusable geometric/topological abstraction** that works equally well for microvilli, cilia, axons, cortical actin, mitochondrial cristae, synaptic vesicles, and nuclear lamina — INCLUDING how to robustly extract "enclosed tubular lumen / inside of open-ended membrane tubes" from imperfect/missing-wedge 3D membrane masks (notice in `Nav34`/`Nav42`, microvillus membranes are OPEN at the base/rootlet end and may have missing-wedge top/bottom Z-gaps!!).
   - How this surfaces cleanly in Desktop UI (zero math jargon), CLI (`tmv autoseg`), and MCP.
3. **Pillar 3 — Agent-Programmable Sandboxed Formula & Operator DSL in L3 MCP (`tmv_pipeline` / `tmv_op`)**:
   - Exact new `PortType` / `SlotValue` types (e.g., `TrackSet` / `VectorField` / `ScalarTable`?), exact atomic `fil.*` / `geom.*` operators, and exact safe mathematical expression DSL (`vol.expr` for 3D voxel fields + `track.filter` / `track.expr` for polyline/object tables + iterative/graph propagation if needed).
   - Grammar, type system, physical-unit safety (`nm` vs `vox` vs `Å`), vectorization/SIMD/memory budget, security sandbox bounds (AST depth, node budget, termination guarantee), error diagnostics for AI agents, and recipe serialization/replay across 100 tomograms.
4. **Pillar 4 — Concrete Failure Modes, Non-Goals, MVP Roadmap & Quantitative Ablation Acceptance Criteria**:
   - At least 6 concrete traps (e.g., open-ended membrane lumen leak, missing-wedge Z-cap holes causing flood-fill spill, collinear noise daisy-chaining hallucination, Arp2/3 branch destruction, agent formula OOM/NaN/division-by-zero/type confusion, provenance contamination of STA/docking) with exact mitigations.
   - Phased MVP implementation plan (Phase 0/1/2/3) with LoC estimates, Rust module layout, and strict quantitative acceptance benchmarks on `DS-10002 Run 00012`, `Nav42`, `Nav34`, `null42`/`null34`, and `TS_041_B`.
