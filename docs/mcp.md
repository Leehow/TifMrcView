# TifMrcView Pro (`tmv`) 3-Tier Agent-First MCP Reference

> Auto-generated from `src-tauri/src/contract/` — single source of truth.

# MCP Startup Profiles (`tmv mcp --profile <name>` or `TMV_MCP_PROFILE`)
Tool list is constant per session (`listChanged: false`) to preserve LLM prompt KV-cache.
- `l1` (12 tools, <=2.0k tok): Autopilot one-click workflows (`tmv_tomo`, `tmv_denoise`, `tmv_autoseg`, `tmv_dock`, `tmv_sta`, `tmv_spa`, `tmv_figure`); zero overrides.
- `standard` (15 tools, <=2.8k tok, default): L1 + small closed `tune` knobs + EXPERT L3 gateway (`tmv_ops`, `tmv_op`, `tmv_pipeline`).
- `l2` (28 tools, <=12.5k tok): Full closed typed DTOs across all domain workflows (incl. `tmv_dock` manifold/curvature filters) + L3.
- `legacy` (21 tools): Frozen 19 historical tool schemas + `tmv_view` + `tmv_job`.
- `l3-native` (~66 tools, <=24k tok): `l2` + statically projected `tmv_op_*` tools.
Security flags: `--root <dir>` (repeatable write ceiling), `--workspace <dir>` (`.tmv/jobs` & `.tmv/scratch`).

# TifMrcView Physical & Coordinate Conventions
- Voxel index order: X fastest (`idx = (z * ny + y) * nx + x`), right-handed `(x, y, z)`.
- Physical center of voxel `(i, j, k)`: `origin_a + (roi_origin + [i, j, k]) * voxel_size_a` in Å (WebGL display pixels add `+0.5` only in display space; block-binned voxel `j` centers at `b + f*j + (f-1)/2`).
- ROI boxes: half-open 0-based `[x0, y0, z0, x1, y1, z1]` (`0 <= x0 < x1 <= nx`).
- Contrast polarity: Cryo-EM biological density is DARK (more negative) by default; pass `bright: true` for inverted/positive density.
- Tilt angle sign: IMOD convention (positive tilt rotates +X toward -Z around Y tilt axis).
- `y_slope`: lamella plane slope in Z-sections per Y-row (`dz/dy`, dimensionless).
- Missing-wedge FFT QC: `tmv_view(preset="audit"|"fft")` maps `log10(power)` linearly across fixed 5 decades `[L-5, L]` with Nyquist circle and ±60° wedge guides.
- Half-map FSC: ONLY genuine independent splits (`true_tilt_split`, `true_movie_frame_split`, `manual_half_files`) are valid; `z_interleaved` & `adjacent_slice_shift` pseudo-halves are rejected (`E_PSEUDO_HALVES`).
- Provenance sidecar: `<artifact>.tmv-meta.json` (distinct from CLI `<input>.tmv.json`). Manual `.labels.tif` stacks are never silently overwritten.

# Recipe `domain_training` (Specimen-Matched Model Adaptation)
When default `TmvSegNet-M` under-recalls a user's specimen, match open `CC0`/`CC-BY-4.0` corpora to the specimen before fine-tuning (never ship Apache-2.0 weights trained on non-commercial `MitoEM`/`CREMI`):
1. Audit specimen via `tmv_inspect` + `tmv_view(preset="audit")`: check pixel size, Cryo-ET vs resin contrast, raw-WBP vs denoised SNR, and target geometry.
2. Match permissive datasets:
   - General Cryo-ET organelles: Zenodo `15089686` (CC-BY-4.0) + CZI CryoET Data Portal `DS 10010` (organellar GT, CC0) + `DS 10301/10302` (*Chlamydomonas* lamellae).
   - Tubular / densely packed plasma membranes (intestinal microvilli, axons, filopodia): CZI `DS 10512`/`DS 10515` (neuronal axons, 10.8 A/px, CC0) + `DS 10155`/`10226`/`10281` (high-curvature bacterial GT).
   - Actin / cytoskeletal bundles: CZI `DS 10002` (manual actin GT, CC0) + user-tomogram bootstrapping via `tmv_seg_learn`.
   - Room-temp heavy-metal resin sections: HHMI Janelia OpenOrganelle (CC-BY-4.0).
3. Data hygiene: on partial CZI masks set `1=membrane surface`, `0=2-6 vox outer halo + annotated non-membranes`, `2=IGNORE` elsewhere so unlabeled organelles never become false negatives. Lock held-out specimen groups (`--val-names`), warm-start `segnet_train --v2`, and verify overlays via `tmv_view(preset="overlay")`.

## Tools by Profile

### Profile `l1` (12 tools)

| Tool | Description |
|---|---|
| `tmv_inspect` | Inspect MRC/TIFF dims, pixel size (Å), tilts, halves, and recommended pipeline. |
| `tmv_view` | Pure-Rust QC sheet (`audit\|slices\|fft\|overlay\|compare\|ctf\|dock`) & metrics. |
| `tmv_run` | Auto-detect input type and run matching pipeline (non-destructive). |
| `tmv_tomo` | One-click cryo-ET reconstruction (single or auto dual-axis) from tilt series/.mdoc/folder. |
| `tmv_denoise` | Denoise 3D tomogram (IcoSym-3D) or 2D micrograph (auto halves). |
| `tmv_autoseg` | Zero-click 3D segmentation (membranes, vesicles, microtubules, filaments, particles) into isolated .labels.tif. |
| `tmv_dock` | Auto-dock PDB/mmCIF into volume with geometry constraints, wall residualization & honest P0 tiers. |
| `tmv_sta` | Subtomogram averaging (returns `needsChoice` cards for human selection). |
| `tmv_spa` | One-click SPA reconstruction on micrographs/movies folder. |
| `tmv_figure` | Publication 3D figure PNG + `.figure.json` (single or 3-panel Goodsell panorama). |
| `tmv_job` | Manage async background jobs (`status`\|`wait`\|`cancel`\|`list`\|`log`). |
| `tmv_help` | Concise docs (<=600 tok): `index`, `conventions`, `profiles`, `tool/<name>`, `op/<id>`, `flag/<code>`, `error/<code>`, `recipe/<name>`. |

### Profile `standard` (15 tools)

| Tool | Description |
|---|---|
| `tmv_inspect` | Inspect MRC/TIFF dims, pixel size (Å), tilts, halves, and recommended pipeline. |
| `tmv_view` | Pure-Rust QC sheet (`audit\|slices\|fft\|overlay\|compare\|ctf\|dock`) & metrics. |
| `tmv_run` | Auto-detect input type and run matching pipeline (non-destructive). |
| `tmv_tomo` | One-click cryo-ET reconstruction (single or auto dual-axis) from tilt series/.mdoc/folder. |
| `tmv_denoise` | Denoise 3D tomogram (IcoSym-3D) or 2D micrograph (auto halves). |
| `tmv_autoseg` | Zero-click 3D segmentation (membranes, vesicles, microtubules, filaments, particles) into isolated .labels.tif. |
| `tmv_dock` | Auto-dock PDB/mmCIF into volume with geometry constraints, wall residualization & honest P0 tiers. |
| `tmv_sta` | Subtomogram averaging (returns `needsChoice` cards for human selection). |
| `tmv_spa` | One-click SPA reconstruction on micrographs/movies folder. |
| `tmv_figure` | Publication 3D figure PNG + `.figure.json` (single or 3-panel Goodsell panorama). |
| `tmv_job` | Manage async background jobs (`status`\|`wait`\|`cancel`\|`list`\|`log`). |
| `tmv_help` | Concise docs (<=600 tok): `index`, `conventions`, `profiles`, `tool/<name>`, `op/<id>`, `flag/<code>`, `error/<code>`, `recipe/<name>`. |
| `tmv_ops` | EXPERT: Search L3 operator catalog (<=8 rows) or describe one `op`. Prefer L1/L2 tools for routine tasks. |
| `tmv_op` | EXPERT: Run one typed L3 operator (`tmv_ops` lists IDs). Prefer L1/L2 tools unless you need custom low-level control. |
| `tmv_pipeline` | EXPERT: Execute a strongly-typed zero-I/O L3 DAG (<=32 nodes, <=64 edges) with static port/frame/memory validation. |

### Profile `l2` (28 tools)

| Tool | Description |
|---|---|
| `tmv_info` | Report TifMrcView Pro (`tmv`) version, detected GPU backend/card (CUDA/Metal/Vulkan/CPU), CPU threads, supported denoising methods, native TmvSegNet-M / MemBrain models, and headless WebGL2 figure renderer status. |
| `tmv_inspect` | Inspect a cryo-EM / cryo-ET MRC or TIFF file: returns dimensions [w, h, nz], pixel size in Å, estimated noise sigma, neighbor noise correlation, whether tilt angles exist beside it, auto-discovered sibling `_even/_odd` half tomograms, and the recommended processing method. |
| `tmv_denoise` | Denoise a 3D cryo-ET tomogram or 2D micrograph. Defaults to `icosym` (68k-param zero-phase 3D IcoSym-3D) for 3D volumes (nz >= 16) and `n2v` for 2D images. Supports true even/odd halves, Zero-Shot inference using `.icosym`, checkpoint export, 3.5σ RH-FSC spectral guard, and classical filters. |
| `tmv_denoise_batch` | Batch Zero-Shot 3D `IcoSym-3D` denoising across multiple tomograms or a directory. |
| `tmv_tomo` | One-click cryo-ET reconstruction from a tilt series, `.mdoc`, or session folder. |
| `tmv_membranes` | Segment membranes, vesicles, and microtubules in a 3D tomogram using native TmvSegNet-M or MemBrain-seg (non-destructive to manual `.labels.tif`). |
| `tmv_ctf` | Estimate CTF defocus for every micrograph or movie in a folder. |
| `tmv_sta` | Subtomogram averaging (STA). Without `pick`/`points`/`marks`/`template`/`auto`, builds class-average cards and returns `needsChoice: true`. |
| `tmv_spa` | One-click single-particle cryo-EM reconstruction on a folder of micrographs or movies. |
| `tmv_run` | Auto-detect input data type and run the matching non-destructive TifMrcView Pro pipeline. |
| `tmv_autoseg` | Zero-click 3D Cryo-ET & resin morphological segmentation combining native TmvSegNet-M / 3D Hessian Sheetness, RANSAC vesicles, microtubules/bundles, thin filaments, and DoG/Hessian particles into isolated `.labels.tif`. |
| `tmv_seg_learn` | Train pure-CPU 37-channel physical-scale 3D Random Forest from sparse multi-class scribbles into `.tmvseg.json`. |
| `tmv_seg_apply` | Apply a trained physical-scale 3D Forest `.tmvseg.json` model across a 3D tomogram via tiled streaming into `.labels.tif`. |
| `tmv_seg_eval` | Quantitatively evaluate 3D `.labels.tif` against ground truth: SurfaceDice@2nm, 3D clDice, PQ@0.5, VI_split/merge, ARAND. |
| `tmv_ncc` | Streaming Z-slab double-precision 3D Gaussian-weighted local half-map NCC (`even` vs `odd`) into float32 `.mrc`. |
| `tmv_iso` | Extract Flying-Edges 3D isosurface mesh (`.tmvm`, `.glb`, `.obj`) with optional Label/PDB/Scalar Color-Zone coloring. |
| `tmv_mol` | Generate atomic molecular mesh (`.tmvm`) in Cartoon, Surface, Tube, or Goodsell Spheres representation. |
| `tmv_fitmap` | Bounded local rigid-body correlation fitting of an atomic PDB/mmCIF model into a 3D density map. |
| `tmv_figure` | Headless WebGL2 publication 3D figure renderer (PNG + `.figure.json` v2, single or 3-panel Goodsell panorama, `dry_run`, and portable `bundle`/`render_bundle`). |
| `tmv_wedge` | Production missing-wedge compensation (`tomo::pipeline::wedge`, never `wedge_d1`). Always resolves dataset CTF before applying whitelisted overrides; non-default params are tagged `NON_DEFAULT_CONFIG`. |
| `tmv_motion` | Movie frame motion correction & dose weighting (`motion::series`) for `.mdoc` tilt series or movie folders, with optional even/odd frame half splitting. |
| `tmv_dock` | Domain Pro cryo-EM/ET docking & back-mapping (closed typed DTO, zero oneOf; see `tmv_help(topic="recipe/docking")`). |
| `tmv_view` | Pure-Rust visual QC sheet (`audit\|slices\|fft\|overlay\|compare\|ctf\|dock`) returning annotated PNG (<=1024px, <=256 KiB) + exact geometry/FFT/docking metrics. |
| `tmv_job` | Manage async background jobs (`status`\|`wait`\|`cancel`\|`list`\|`log`). |
| `tmv_help` | Concise docs (<=600 tok): `index`, `conventions`, `profiles`, `tool/<name>`, `op/<id>`, `flag/<code>`, `error/<code>`, `recipe/<name>`. |
| `tmv_ops` | EXPERT: Search L3 operator catalog (<=8 rows) or describe one `op`. Prefer L1/L2 tools for routine tasks. |
| `tmv_op` | EXPERT: Run one typed L3 operator (`tmv_ops` lists IDs). Prefer L1/L2 tools unless you need custom low-level control. |
| `tmv_pipeline` | EXPERT: Execute a strongly-typed zero-I/O L3 DAG (<=32 nodes, <=64 edges) with static port/frame/memory validation. |

### Profile `legacy` (21 tools)

| Tool | Description |
|---|---|
| `tmv_info` | Report TifMrcView Pro (`tmv`) version, detected GPU backend/card (CUDA/Metal/Vulkan/CPU), CPU threads, supported denoising methods, native TmvSegNet-M / MemBrain models, and headless WebGL2 figure renderer status. |
| `tmv_inspect` | Inspect a cryo-EM / cryo-ET MRC or TIFF file: returns dimensions [w, h, nz], pixel size in Å, estimated noise sigma, neighbor noise correlation, whether tilt angles exist beside it, auto-discovered sibling `_even/_odd` half tomograms, and the recommended processing method. |
| `tmv_denoise` | Denoise a 3D cryo-ET tomogram or 2D micrograph. Defaults to `icosym` (68k-param zero-phase 3D IcoSym-3D) for 3D volumes (nz >= 16) and `n2v` for 2D images. Supports true even/odd halves, Zero-Shot inference using `.icosym`, checkpoint export, 3.5σ RH-FSC spectral guard, and classical filters. |
| `tmv_denoise_batch` | Batch Zero-Shot 3D `IcoSym-3D` denoising across multiple tomograms or a directory. |
| `tmv_tomo` | One-click cryo-ET reconstruction from a tilt series, `.mdoc`, or session folder. |
| `tmv_membranes` | Segment membranes, vesicles, and microtubules in a 3D tomogram using native TmvSegNet-M or MemBrain-seg (non-destructive to manual `.labels.tif`). |
| `tmv_ctf` | Estimate CTF defocus for every micrograph or movie in a folder. |
| `tmv_sta` | Subtomogram averaging (STA). Without `pick`/`points`/`marks`/`template`/`auto`, builds class-average cards and returns `needsChoice: true`. |
| `tmv_spa` | One-click single-particle cryo-EM reconstruction on a folder of micrographs or movies. |
| `tmv_run` | Auto-detect input data type and run the matching non-destructive TifMrcView Pro pipeline. |
| `tmv_autoseg` | Zero-click 3D Cryo-ET & resin morphological segmentation combining native TmvSegNet-M / 3D Hessian Sheetness, RANSAC vesicles, microtubules/bundles, thin filaments, and DoG/Hessian particles into isolated `.labels.tif`. |
| `tmv_seg_learn` | Train pure-CPU 37-channel physical-scale 3D Random Forest from sparse multi-class scribbles into `.tmvseg.json`. |
| `tmv_seg_apply` | Apply a trained physical-scale 3D Forest `.tmvseg.json` model across a 3D tomogram via tiled streaming into `.labels.tif`. |
| `tmv_seg_eval` | Quantitatively evaluate 3D `.labels.tif` against ground truth: SurfaceDice@2nm, 3D clDice, PQ@0.5, VI_split/merge, ARAND. |
| `tmv_ncc` | Streaming Z-slab double-precision 3D Gaussian-weighted local half-map NCC (`even` vs `odd`) into float32 `.mrc`. |
| `tmv_iso` | Extract Flying-Edges 3D isosurface mesh (`.tmvm`, `.glb`, `.obj`) with optional Label/PDB/Scalar Color-Zone coloring. |
| `tmv_mol` | Generate atomic molecular mesh (`.tmvm`) in Cartoon, Surface, Tube, or Goodsell Spheres representation. |
| `tmv_fitmap` | Bounded local rigid-body correlation fitting of an atomic PDB/mmCIF model into a 3D density map. |
| `tmv_figure` | Headless WebGL2 publication 3D figure renderer (PNG + `.figure.json` v2, single or 3-panel Goodsell panorama, `dry_run`, and portable `bundle`/`render_bundle`). |
| `tmv_view` | Pure-Rust QC sheet (`audit\|slices\|fft\|overlay\|compare\|ctf\|dock`) & metrics. |
| `tmv_job` | Manage async background jobs (`status`\|`wait`\|`cancel`\|`list`\|`log`). |

## L3 Operator Catalog

| Op ID | ExecClass | GPU | Inputs | Outputs | Summary |
|---|---|---|---|---|---|
| `vol.header` | `header` | no | - | `report:Json` | Read MRC/TIFF header dimensions, voxel spacing, origin, and calibration status without loading voxels. |
| `vol.stats` | `whole_roi` | no | `volume:Volume<f32>` | `report:Json` | Compute robust percentiles (p1/p50/p99), mean, std, and finite/NaN counts of a 3D volume. |
| `vol.crop` | `whole_roi` | no | `volume:Volume<f32>` | `volume:Volume<f32>` | Extract a half-open 3D ROI `[x0,y0,z0,x1,y1,z1]` while tracking exact physical `VolumeFrame.roi_origin_vox`. |
| `vol.resample` | `whole_roi` | no | `volume:Volume<f32>` | `volume:Volume<f32>` | Box-average downsample a 3D volume by integer `bin` (updating calibrated `voxel_size_a` accordingly). |
| `vol.standardize` | `whole_roi` | no | `volume:Volume<f32>` | `volume:Volume<f32>` | Zero-mean unit-variance (or robust median/MAD) intensity normalization of a 3D volume. |
| `vol.save_mrc` | `whole_roi` | no | `volume:Volume<f32>` | `report:Json` | Atomically save a float32 3D volume to `.mrc` (guarded by WritePolicy) plus `.tmv-meta.json` provenance. |
| `vol.save_labels` | `whole_roi` | no | `labels:Labels<u16>`, `mask:Mask<bool>` | `report:Json` | Atomically save `Labels<u16>` or `Mask<bool>` to 16-bit `.labels.tif` (guarded) plus `.tmv-meta.json`. |
| `fft.plane_power` | `slice` | no | `volume:Volume<f32>` | `report:Json` | Compute averaged 2D XY/XZ log10 power spectrum and missing-wedge power ratio (Welch/Hann FFT). |
| `fft.wedge_cut` | `whole_volume` | no | `volume:Volume<f32>` | `volume:Volume<f32>` | Apply exact missing-wedge Fourier zeroing (`wedge::cut_wedge`) for synthetic holdout/simulation tests. |
| `qc.fsc_radial` | `whole_volume` | no | `a:Volume<f32>`, `b:Volume<f32>` | `report:Json` | 3D radial half-map FSC with explicit crop box, `no_crossing` detection, and strict `HalfOrigin` check. |
| `qc.fsc_conical` | `whole_volume` | no | `a:Volume<f32>`, `b:Volume<f32>` | `report:Json` | Directional Conical Z-FSC (or equatorial XY-FSC) measuring missing-wedge anisotropy & closure. |
| `qc.local_ncc` | `halo_tile` | no | `a:Volume<f32>`, `b:Volume<f32>` | `volume:Volume<f32>` | Streaming Z-slab double-precision 3D Gaussian-weighted local half-map NCC scalar field. |
| `view.sheet` | `slice` | no | `volume:Volume<f32>`, `labels:Labels<u16>` | `image:PngImage`, `metrics:Json` | Pure-Rust annotated QC sheet (`audit\|slices\|fft\|overlay\|compare`) + exact volume geometry metrics. |
| `geometry.plane` | `whole_roi` | no | `volume:Volume<f32>` | `report:Json` | Fit lamella mid-plane `[sx, sy, z0]` and tilt angle in degrees (`tomo::auto::plane`). |
| `geometry.extent` | `whole_roi` | no | `volume:Volume<f32>` | `report:Json` | Detect specimen signal Z-bounds `[z_lo, z_hi]` and boundary clipping fraction (`tomo::auto::specimen_extent`). |
| `geometry.level` | `whole_volume` | no | `volume:Volume<f32>` | `volume:Volume<f32>` | Level a tilted lamella tomogram along its fitted plane (`tomo::auto::level`) and trim empty Z margins. |
| `tilt.meta` | `header` | no | - | `report:Json` | Parse tilt-series metadata (`.mdoc`, `.tlt`, `.rawtlt`) returning angles, cumulative dose, and pixel size. |
| `tilt.triage` | `slice` | no | - | `report:Json` | Score tilt-series views for drift, blank/dark frames, and bad angles (`tomo::triage::measure`). |
| `recon.deconv` | `whole_volume` | no | `volume:Volume<f32>` | `volume:Volume<f32>` | 3D Wiener/CTF-like deconvolution filter on a tomogram (`tomo::deconv`) for visual contrast enhancement. |
| `recon.roi_wbp_ctf3d` | `whole_roi` | no | - | `volume:Volume<f32>` | Full-width ramp-filtered 3D-CTF WBP backprojection directly into a physical ROI (streaming, memory-bounded). |
| `dual.detect` | `header` | no | - | `report:Json` | Detect matching dual-axis A/B tilt-series pair from a file or folder (`tomo::dual::detect_pair`). |
| `dual.register` | `whole_volume` | no | `a:Volume<f32>`, `b:Volume<f32>` | `report:Json` | Register Axis-B tomogram onto Axis-A (`tomo::dual::register_b_to_a`), returning correlation & affine+TPS warp. |
| `dual.warp` | `whole_volume` | no | `a:Volume<f32>`, `b:Volume<f32>` | `volume:Volume<f32>`, `mask:Mask<bool>` | Warp Axis-B tomogram into Axis-A physical frame using a saved registration JSON (`tomo::dual::warp_b_to_a`). |
| `dual.combine` | `whole_volume` | no | `a:Volume<f32>`, `b:Volume<f32>` | `volume:Volume<f32>` | 3D Fourier dual-axis combination of co-registered Axis-A and warped Axis-B (`tomo::dual::combine_fourier_3d`). |
| `denoise.icosym_apply` | `halo_tile` | yes | `volume:Volume<f32>` | `volume:Volume<f32>` | Zero-shot 3D IcoSym-3D inference (~2s) using a portable 0.27 MB `.icosym` checkpoint with 25-band RMS recalibration. |
| `wedge.self_wiener` | `whole_volume` | no | `a:Volume<f32>`, `b:Volume<f32>` | `volume:Volume<f32>` | Apply self-consistent 3D Wiener filter from measured half-map FSC curve (`wedge::apply_self_wiener_vec`). |
| `seg.sheetness` | `whole_roi` | no | `volume:Volume<f32>` | `score:ScoreField<f32>` | Multi-scale 3D Hessian planar sheetness response field (`ScoreField<f32>` in [0..1]; NOT log-odds!). |
| `seg.score_to_logodds` | `whole_roi` | no | `score:ScoreField<f32>` | `log_odds:LogOdds<f32>` | Explicit calibrated conversion from `ScoreField<f32>` [0..1] to `LogOdds<f32>` `gain * logit(clamp(s)) - bias`. |
| `seg.edge_weights` | `whole_roi` | no | `volume:Volume<f32>` | `edges:EdgeCost<f32>` | Compute 3D gradient-driven boundary edge cost field `EdgeCost<f32>` for variational graph cut. |
| `seg.cut_unary` | `whole_roi` | no | `log_odds_fg:LogOdds<f32>`, `edges:EdgeCost<f32>` | `mask:Mask<bool>` | 3D total-variation / Chambolle-Pock binary segmentation requiring calibrated `LogOdds<f32>` (rejects raw ScoreField!). |
| `seg.sheets` | `whole_roi` | no | `volume:Volume<f32>` | `mask:Mask<bool>` | Pure-math multi-scale 3D Hessian membrane sheet detector (`autoseg::sheets::detect_hessian_sheets`). |
| `seg.rods` | `whole_roi` | no | `volume:Volume<f32>` | `labels:Labels<u16>` | 3D tubular filament/microtubule detector (`autoseg::rods::detect_rods`). |
| `seg.particles` | `whole_roi` | no | `volume:Volume<f32>` | `labels:Labels<u16>` | Multi-scale 3D DoG/Hessian macromolecular particle detector (`autoseg::particles::detect_particles`). |
| `seg.edt_nm` | `whole_roi` | no | `mask:Mask<bool>` | `volume:Volume<f32>` | Exact anisotropic 3D Euclidean distance transform in nanometers (`autoseg::eval::edt_3d_nm`). |
| `seg.components` | `whole_roi` | no | `mask:Mask<bool>` | `mask:Mask<bool>` | 26-connected component filtering removing dust below `threshold` voxels (`scale_space::clean_components_26`). |
| `seg.eval` | `whole_roi` | no | `pred:Labels<u16>`, `gt:Labels<u16>` | `report:Json` | Quantitative 3D segmentation evaluation: SurfaceDice@2nm, clDice, PQ@0.5, VI_split/merge, ARAND. |
| `surface.extract` | `whole_roi` | no | `volume:Volume<f32>` | `report:Json` | Extract Marching-Cubes 3D isosurface mesh (`.tmvm`/`.glb`/`.obj`) via `iso_pipeline`. |
| `fit.rigid` | `whole_roi` | no | - | `report:Json` | Bounded rigid-body PDB/mmCIF atomic map correlation fit (`fitmap`). |
| `fil.evidence` | `whole_roi` | no | `volume:Volume<f32>`, `excl:Mask<bool>` | `verify:VerifyField`, `score:ScoreField<f32>`, `axis:AxisField<u8>` | Compute canonical 3D block-quantile whitened DoG VerifyField, directional score, and compact AxisField<u8>. |
| `fil.pyramid_detect` | `whole_roi` | no | `volume:Volume<f32>`, `excl:Mask<bool>` | `tracks:TrackSet`, `verify:VerifyField`, `axis:AxisField<u8>` | Physical-scale adaptive `bin4->bin2` cascading inheritance filament detector returning immutable TrackSet + VerifyField + AxisField<u8>. |
| `fil.bridge` | `whole_roi` | no | `tracks:TrackSet`, `verify:VerifyField` | `graph:FilamentGraph`, `report:Json` | 1-DOF contrast-verified frozen-Hermite gap completion with K=64 same-compartment decoy null, exact Blossom matching, chain pruning & ambiguity backoff. |
| `fil.junctions` | `header` | no | `graph:FilamentGraph` | `graph:FilamentGraph` | Audit / export independent Arp2/3 tip-to-side 55-85 deg branch JunctionRecord[] without merging tracks. |
| `fil.rasterize` | `whole_roi` | no | `graph:FilamentGraph`, `selection:TrackSelection` | `mask:Mask<bool>` | Rasterize FilamentGraph (and optional TrackSelection) into Mask<bool> honoring `prov=detected_only\|all_verified\|bridges_only`. |
| `geom.region` | `whole_roi` | no | `mask:Mask<bool>` | `region:AnchorRegion` | Construct exact two-state AnchorRegion from any binary mask or ROI. |
| `geom.shell` | `whole_roi` | no | `mask:Mask<bool>` | `region:AnchorRegion` | Construct physical EDT distance shell AnchorRegion `[lo_nm, hi_nm]` around any membrane/surface mask. |
| `geom.tube_lumen` | `whole_roi` | no | `mask:Mask<bool>` | `region:AnchorRegion` | Missing-wedge & open-end-safe three-state tubular lumen extraction (2x zero-padded Hockney GWN + XY opposing-wall consistency + convex-cleft veto). |
| `fil.measure` | `header` | no | `graph:FilamentGraph`, `region:AnchorRegion` | `table:TrackTable` | Measure immutable Detected tracks against a three-state AnchorRegion (inside_nm, unknown_nm, either_end_in, local_nematic_order). |
| `fil.select` | `header` | no | `table:TrackTable` | `selection:TrackSelection` | Fixed-schema polarity-free TrackSelection (`passes_through\|either_end_in\|both_ends_in`, excluding Unknown & UnresolvedBundle). |
| `fil.reach` | `header` | no | `graph:FilamentGraph`, `table:TrackTable`, `seed:TrackSelection` | `selection:TrackSelection` | Bounded BFS graph propagation from seed TrackSelection strictly across `VerifiedGap` bridges (never jumps crossings/junctions). |
| `vol.expr` | `whole_roi` | no | `a:Volume<f32>`, `b:Volume<f32>`, `s:ScoreField<f32>`, `m:Mask<bool>` | `volume:Volume<f32>`, `mask:Mask<bool>` | Sandboxed physical-unit pointwise volume formula (Pratt parser + AST fusion + in-place reuse + streaming spill; tags output UserDerived). |
| `vol.as` | `whole_roi` | no | `volume:Volume<f32>` | `score:ScoreField<f32>`, `log_odds:LogOdds<f32>` | Explicit range-checked semantic cast from Volume<f32> to ScoreField<f32> ([0..1]) or LogOdds<f32> ([-20..20]). |
| `track.filter` | `header` | no | `table:TrackTable` | `selection:TrackSelection` | Sandboxed physical-unit boolean expression filter over TrackTable (`inside_nm >= 20nm && local_nematic_order >= 0.4`). |
| `expr.check` | `header` | no | - | `report:Json` | Zero-data static dry-run validator for `vol.expr` / `track.filter` formulas returning type, AST nodes, SHA-256, or E_UNIT_MISMATCH diagnostics. |
