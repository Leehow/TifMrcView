//! Frozen 19 historical tool schemas (`--profile legacy`) + golden snapshot support.
//! Ensures zero breaking changes for existing IDE/script integrations.

use serde_json::{json, Value};

pub const LEGACY_19_NAMES: [&str; 19] = [
    "tmv_info",
    "tmv_inspect",
    "tmv_denoise",
    "tmv_denoise_batch",
    "tmv_tomo",
    "tmv_membranes",
    "tmv_ctf",
    "tmv_sta",
    "tmv_spa",
    "tmv_run",
    "tmv_autoseg",
    "tmv_seg_learn",
    "tmv_seg_apply",
    "tmv_seg_eval",
    "tmv_ncc",
    "tmv_iso",
    "tmv_mol",
    "tmv_fitmap",
    "tmv_figure",
];

pub fn frozen_19_tool_definitions() -> Vec<Value> {
    let mut tools: Vec<Value> = serde_json::from_value(json!([
        {
            "name": "tmv_info",
            "description": "Report TifMrcView Pro (`tmv`) version, detected GPU backend/card (CUDA/Metal/Vulkan/CPU), CPU threads, supported denoising methods, native TmvSegNet-M / MemBrain models, and headless WebGL2 figure renderer status.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "capabilities": { "type": "boolean", "description": "Run a live headless WebGL2 context probe and return glRenderer/maxTex." }
                },
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        },
        {
            "name": "tmv_inspect",
            "description": "Inspect a cryo-EM / cryo-ET MRC or TIFF file: returns dimensions [w, h, nz], pixel size in Å, estimated noise sigma, neighbor noise correlation, whether tilt angles exist beside it, auto-discovered sibling `_even/_odd` half tomograms, and the recommended processing method.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to an MRC, TIFF, or stack file." }
                },
                "required": ["path"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        },
        {
            "name": "tmv_denoise",
            "description": "Denoise a 3D cryo-ET tomogram or 2D micrograph. Defaults to `icosym` (68k-param zero-phase 3D IcoSym-3D) for 3D volumes (nz >= 16) and `n2v` for 2D images. Supports true even/odd halves, Zero-Shot inference using `.icosym`, checkpoint export, 3.5σ RH-FSC spectral guard, and classical filters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to the input 3D tomogram or 2D image/stack." },
                    "method": { "type": "string", "enum": ["auto", "icosym", "n2v", "nad3d", "nlm", "diffusion", "gaussian", "median"], "description": "Denoising algorithm (default: `auto`)." },
                    "even": { "type": "string", "description": "Optional path to even-frame half tomogram." },
                    "odd": { "type": "string", "description": "Optional path to odd-frame half tomogram." },
                    "model": { "type": "string", "description": "Optional `.icosym` checkpoint for ~2s Zero-Shot inference." },
                    "save_model": { "type": "string", "description": "Optional output path to save `.icosym` checkpoint." },
                    "steps": { "type": "integer", "minimum": 10, "maximum": 20000, "description": "Training steps." },
                    "rh_guard": { "type": "boolean", "description": "Enable 3.5σ Rosenthal-Henderson raw-FSC spectral guard." },
                    "infer": { "type": "string", "enum": ["cross", "full", "avg"], "description": "IcoSym-3D inference mode." },
                    "recal": { "type": "boolean", "description": "Recalibrate 25-band RMS during Zero-Shot transfer (default: true)." },
                    "no_halves": { "type": "boolean", "description": "Disable automatic discovery of sibling `_even/_odd` half files." },
                    "strength": { "type": "number", "description": "Blend mix (0..1) or classical filter strength." },
                    "iterations": { "type": "integer", "minimum": 1, "maximum": 200, "description": "Iteration count for `nad3d` or `diffusion`." },
                    "out": { "type": "string", "description": "Optional guarded output `.mrc` file path." }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_denoise_batch",
            "description": "Batch Zero-Shot 3D `IcoSym-3D` denoising across multiple tomograms or a directory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "inputs": { "type": "array", "items": { "type": "string" }, "description": "Explicit list of tomogram file paths." },
                    "directory": { "type": "string", "description": "Directory to scan for tomogram files." },
                    "extension": { "type": "string", "description": "File extension to match (default: `mrc`)." },
                    "model": { "type": "string", "description": "Optional `.icosym` checkpoint for 0-step Zero-Shot batch processing." },
                    "save_model": { "type": "string", "description": "Optional path to export trained `.icosym` checkpoint." },
                    "steps": { "type": "integer", "minimum": 10, "maximum": 2000, "description": "Training steps if no `model` is given." },
                    "rh_guard": { "type": "boolean", "description": "Apply 3.5σ RH-FSC guard when halves exist." },
                    "recal": { "type": "boolean", "description": "Recalibrate 25-band RMS on each volume (default: true)." },
                    "no_halves": { "type": "boolean", "description": "Ignore sibling `_even/_odd` files." },
                    "strength": { "type": "number", "description": "Blend mix 0..1 (default: 1.0)." }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_tomo",
            "description": "One-click cryo-ET reconstruction from a tilt series, `.mdoc`, or session folder.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to tilt series, `.mdoc`, or session folder." },
                    "purpose": { "type": "string", "enum": ["display", "sta", "survey"], "description": "Pipeline preset (default: `display`)." },
                    "steps": { "type": "string", "description": "Comma-separated custom steps: `align`, `icosym`, `n2n`, `wedge`, `flat`, `bin1`..`bin16`, or `none`." },
                    "denoise": { "type": "string", "enum": ["icosym", "n2n"], "description": "Denoiser choice (`icosym` default or `n2n`)." },
                    "denoise_model": { "type": "string", "description": "Optional `.icosym` model for Zero-Shot denoising." },
                    "pixel": { "type": "number", "description": "Raw pixel size in Å." },
                    "fresh": { "type": "boolean", "description": "Redo alignment and CTF instead of reusing existing steps." },
                    "membranes": { "type": "boolean", "description": "Also run membrane segmentation into isolated `.labels.tif`." }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_membranes",
            "description": "Segment membranes, vesicles, and microtubules in a 3D tomogram using native TmvSegNet-M or MemBrain-seg (non-destructive to manual `.labels.tif`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to 3D tomogram `.mrc`." },
                    "model": { "type": "string", "description": "Optional `.safetensors` or `.ckpt` model path." }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_ctf",
            "description": "Estimate CTF defocus for every micrograph or movie in a folder.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "folder": { "type": "string", "description": "Folder of micrographs or movies." },
                    "pixel": { "type": "number", "description": "Pixel size in Å if missing." },
                    "kv": { "type": "number", "description": "Acceleration voltage in kV." },
                    "dose": { "type": "number", "description": "Total dose in e/Å² per movie." },
                    "gain": { "type": "string", "description": "Optional gain reference path." },
                    "fresh": { "type": "boolean", "description": "Recompute instead of reusing finished outputs." }
                },
                "required": ["folder"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_sta",
            "description": "Subtomogram averaging (STA). Without `pick`/`points`/`marks`/`template`/`auto`, builds class-average cards and returns `needsChoice: true`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "inputs": { "type": "array", "items": { "type": "string" }, "description": "One or more tilt-series or tomogram paths." },
                    "pick": { "type": "integer", "minimum": 0, "description": "Card ID chosen by the user." },
                    "points": { "type": "string", "description": "Path to workspace `marks.json` with point marks." },
                    "marks": { "type": "string", "description": "Path to workspace `marks.json`." },
                    "size": { "type": "string", "enum": ["small", "medium", "large"], "description": "Particle size preset." },
                    "template": { "type": "string", "description": "External density map template (`.mrc` or `.em`)." },
                    "auto": { "type": "boolean", "description": "Unattended batch mode (explicit user opt-in only)." },
                    "kinds": { "type": "boolean", "description": "Sort particles into structural classes." },
                    "keep": { "type": "string", "description": "Comma-separated kind IDs to keep." },
                    "only": { "type": "boolean", "description": "Average only circled examples." },
                    "out": { "type": "string", "description": "Output STA directory." },
                    "pixel": { "type": "number", "description": "Pixel size in Å." }
                },
                "required": ["inputs"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_spa",
            "description": "One-click single-particle cryo-EM reconstruction on a folder of micrographs or movies.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "folder": { "type": "string", "description": "Folder of micrographs or movies." },
                    "kind": { "type": "string", "description": "Selected particle class ID(s)." },
                    "symmetry": { "type": "string", "description": "Point-group symmetry, e.g. `C1`, `D7`." },
                    "pixel": { "type": "number", "description": "Pixel size in Å." },
                    "kv": { "type": "number", "description": "Voltage in kV." },
                    "dose": { "type": "number", "description": "Total dose in e/Å² per movie." },
                    "gain": { "type": "string", "description": "Optional gain reference path." },
                    "fresh": { "type": "boolean", "description": "Start over instead of reusing finished steps." }
                },
                "required": ["folder"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_run",
            "description": "Auto-detect input data type and run the matching non-destructive TifMrcView Pro pipeline.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Input file or folder path." },
                    "pixel": { "type": "number", "description": "Pixel size in Å." },
                    "kv": { "type": "number", "description": "Voltage in kV." },
                    "fresh": { "type": "boolean", "description": "Start over instead of reusing finished steps." }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        }
    ])).unwrap_or_default();

    tools.push(json!({
        "name": "tmv_autoseg",
        "description": "Zero-click 3D Cryo-ET & resin morphological segmentation combining native TmvSegNet-M / 3D Hessian Sheetness, RANSAC vesicles, microtubules/bundles, thin filaments, and DoG/Hessian particles into isolated `.labels.tif`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Path to 3D tomogram `.mrc` / `.tif`." },
                "out": { "type": "string", "description": "Guarded output `.labels.tif` path." },
                "profile": { "type": "string", "enum": ["auto", "cell", "complex", "resin"], "description": "Specimen profile." },
                "quality": { "type": "string", "enum": ["fast", "standard", "full"], "description": "Accuracy/speed budget." },
                "sam": { "type": "string", "enum": ["auto", "2.1", "3.1", "hybrid", "off"], "description": "Deprecated compatibility flag." },
                "classes": { "type": "string", "description": "Comma-separated classes: `membrane,vesicle,microtubule,bundle,filament,particle`." },
                "membrane_model": { "type": "string", "description": "Optional `.safetensors` or `.ckpt` path." },
                "no_membrain": { "type": "boolean", "description": "Force pure-math 3D Hessian sheetness." },
                "require": { "type": "string", "description": "Comma-separated required backends." },
                "rename": { "type": "string", "description": "Morphological-to-biological display renames." },
                "pixel": { "type": "number", "description": "Pixel size in Å." },
                "bright": { "type": "boolean", "description": "True if biological density is bright." },
                "budget_s": { "type": "number", "description": "Time budget in seconds." },
                "merge_into_labels": { "type": "boolean", "description": "Explicitly allow writing default `.labels.tif` path." },
                "pyramid_volumes": { "type": "array", "items": { "type": "string" }, "description": "Optional explicit multi-scale OctaWedge companion volumes (`<path>[@ox,oy,oz][:pixelA]`). Auto-discovered by default." },
                "no_auto_pyramid_volumes": { "type": "boolean", "description": "Disable automatic sibling OctaWedge pyramid volume discovery (single-file fallback)." },
                "require_pyramid_volumes": { "type": "boolean", "description": "Fail loudly if explicit/discovered companion volumes fail G1-G6 registration gates." }
            },
            "required": ["input"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_seg_learn",
        "description": "Train pure-CPU 37-channel physical-scale 3D Random Forest from sparse multi-class scribbles into `.tmvseg.json`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Path to 3D tomogram `.mrc` / `.tif`." },
                "scribbles": { "type": "string", "description": "Path to 16-bit sparse scribble `.tif` stack." },
                "out": { "type": "string", "description": "Guarded output `.tmvseg.json` model path." },
                "pixel": { "type": "number", "description": "Pixel size in Å." },
                "trees": { "type": "integer", "description": "Number of trees (default: 32)." }
            },
            "required": ["input", "scribbles", "out"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_seg_apply",
        "description": "Apply a trained physical-scale 3D Forest `.tmvseg.json` model across a 3D tomogram via tiled streaming into `.labels.tif`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Path to 3D tomogram `.mrc` / `.tif`." },
                "model": { "type": "string", "description": "Path to `.tmvseg.json` model." },
                "out": { "type": "string", "description": "Guarded output 16-bit `.labels.tif` path." },
                "pixel": { "type": "number", "description": "Pixel size in Å." },
                "min_conf": { "type": "number", "description": "Minimum confidence in [0, 1]." },
                "tile_xy": { "type": "integer", "description": "Streaming XY tile size (default: 256)." },
                "tile_z": { "type": "integer", "description": "Streaming Z tile size (default: 64)." }
            },
            "required": ["input", "model", "out"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_seg_eval",
        "description": "Quantitatively evaluate 3D `.labels.tif` against ground truth: SurfaceDice@2nm, 3D clDice, PQ@0.5, VI_split/merge, ARAND.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pred": { "type": "string", "description": "Predicted 16-bit `.labels.tif`." },
                "gt": { "type": "string", "description": "Ground-truth 16-bit `.labels.tif`." },
                "pixel": { "type": "number", "description": "Calibrated isotropic voxel size in Å." },
                "json": { "type": "string", "description": "Optional guarded JSON metrics output path." }
            },
            "required": ["pred", "gt"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_ncc",
        "description": "Streaming Z-slab double-precision 3D Gaussian-weighted local half-map NCC (`even` vs `odd`) into float32 `.mrc`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "even": { "type": "string", "description": "Even half-map `.mrc`." },
                "odd": { "type": "string", "description": "Odd half-map `.mrc`." },
                "out": { "type": "string", "description": "Guarded output local-NCC `.mrc`." },
                "window_a": { "type": "number", "description": "Gaussian window FWHM in Å." },
                "pixel": { "type": "number", "description": "Pixel size override in Å." }
            },
            "required": ["even", "odd", "out"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_iso",
        "description": "Extract Flying-Edges 3D isosurface mesh (`.tmvm`, `.glb`, `.obj`) with optional Label/PDB/Scalar Color-Zone coloring.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string" },
                "out": { "type": "string" },
                "from": { "type": "string" },
                "sigma": { "type": "number" },
                "level": { "type": "number" },
                "volume_frac": { "type": "number" },
                "bright": { "type": "boolean" },
                "smooth": { "type": "number" },
                "stride": { "type": "integer", "minimum": 1 },
                "cap": { "type": "boolean" },
                "roi": { "type": "string" },
                "bin": { "type": "integer", "minimum": 1 },
                "pixel": { "type": "number" },
                "dust_size": { "type": "number" },
                "labels": { "type": "string" },
                "pdb": { "type": "string" },
                "transform": { "type": "string" },
                "fitmap": { "type": "boolean" },
                "scalar": { "type": "string", "enum": ["height", "radial"] },
                "scalar_volume": { "type": "string" },
                "zone_radius": { "type": "number" },
                "colormap": { "type": "string", "enum": ["viridis", "magma", "turbo", "bwr", "locres"] },
                "range": { "type": "string" },
                "glb": { "type": "string" },
                "obj": { "type": "string" }
            },
            "required": ["input"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_mol",
        "description": "Generate atomic molecular mesh (`.tmvm`) in Cartoon, Surface, Tube, or Goodsell Spheres representation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string" },
                "out": { "type": "string" },
                "ref": { "type": "string" },
                "repr": { "type": "string", "enum": ["cartoon", "surface", "tube", "spheres", "goodsell"] },
                "res": { "type": "number" },
                "color": { "type": "string", "enum": ["chain", "ss", "bfactor", "goodsell", "element"] },
                "transform": { "type": "string" },
                "scale": { "type": "number" },
                "radius": { "type": "number" },
                "pixel": { "type": "number" }
            },
            "required": ["input"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_fitmap",
        "description": "Bounded local rigid-body correlation fitting of an atomic PDB/mmCIF model into a 3D density map.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "volume": { "type": "string" },
                "pdb": { "type": "string" },
                "start": { "type": "string" },
                "res": { "type": "number" },
                "smooth": { "type": "number" },
                "bright": { "type": "boolean" },
                "atoms": { "type": "boolean" },
                "max_shift": { "type": "number" },
                "max_angle": { "type": "number" },
                "pixel": { "type": "number" },
                "out": { "type": "string" },
                "out_pdb": { "type": "string" }
            },
            "required": ["volume", "pdb"],
            "additionalProperties": false
        }
    }));

    let mut fig_props = serde_json::Map::new();
    for (k, v) in [
        ("input", json!({ "type": "string" })),
        ("out", json!({ "type": "string" })),
        ("from", json!({ "type": "string" })),
        ("threshold", json!({ "type": "string", "enum": ["sigma", "volume", "level"] })),
        ("force_level", json!({ "type": "boolean" })),
        ("autoseg", json!({ "type": "boolean" })),
        ("profile", json!({ "type": "string", "enum": ["auto", "cell", "complex", "resin"] })),
        ("quality", json!({ "type": "string", "enum": ["fast", "standard", "full"] })),
        ("sam", json!({ "type": "string", "enum": ["auto", "2.1", "3.1", "hybrid", "off"] })),
        ("classes", json!({ "type": "string" })),
        ("no_membrain", json!({ "type": "boolean" })),
        ("rename", json!({ "type": "string" })),
        ("labels", json!({ "type": "string" })),
        ("scalar", json!({ "type": "string", "enum": ["height", "radial"] })),
        ("scalar_volume", json!({ "type": "string" })),
        ("scalar_label", json!({ "type": "string" })),
        ("scalar_unit", json!({ "type": "string" })),
        ("pdb", json!({ "type": "string" })),
        ("fitmap", json!({ "type": "boolean" })),
        ("transform", json!({ "type": "string" })),
        ("repr", json!({ "type": "string", "enum": ["cartoon", "surface", "tube", "spheres", "goodsell"] })),
        ("res", json!({ "type": "number" })),
        ("mol_color", json!({ "type": "string", "enum": ["chain", "ss", "bfactor", "goodsell", "element"] })),
        ("preset", json!({ "type": "string", "enum": ["soft", "goodsell", "studio", "glass", "classic"] })),
        ("view", json!({ "type": "string", "enum": ["front", "oblique", "side", "yz", "panorama"] })),
        ("panorama", json!({ "type": "boolean" })),
        ("yaw", json!({ "type": "number" })),
        ("pitch", json!({ "type": "number" })),
        ("sigma", json!({ "type": "number" })),
        ("level", json!({ "type": "number" })),
        ("volume_frac", json!({ "type": "number" })),
        ("bright", json!({ "type": "boolean" })),
        ("smooth", json!({ "type": "number" })),
        ("stride", json!({ "type": "integer", "minimum": 1 })),
        ("cap", json!({ "type": "boolean" })),
        ("roi", json!({ "type": "string" })),
        ("bin", json!({ "type": "integer", "minimum": 1 })),
        ("dust_size", json!({ "type": "number" })),
        ("glass", json!({ "type": "number" })),
        ("slice", json!({ "type": "number" })),
        ("colormap", json!({ "type": "string", "enum": ["viridis", "magma", "turbo", "bwr", "locres"] })),
        ("range", json!({ "type": "string" })),
        ("zone_radius", json!({ "type": "number" })),
        ("pixel", json!({ "type": "number" })),
        ("size", json!({ "type": "integer", "minimum": 256, "maximum": 8192 })),
        ("legend", json!({ "type": "boolean" })),
        ("scale_bar", json!({ "type": "boolean" })),
        ("transparent", json!({ "type": "boolean" })),
        ("glb", json!({ "type": "string" })),
        ("obj", json!({ "type": "string" })),
        ("bundle", json!({ "type": "string" })),
        ("render_bundle", json!({ "type": "string" })),
        ("dry_run", json!({ "type": "boolean" })),
    ] {
        fig_props.insert(k.to_string(), v);
    }
    tools.push(json!({
        "name": "tmv_figure",
        "description": "Headless WebGL2 publication 3D figure renderer (PNG + `.figure.json` v2, single or 3-panel Goodsell panorama, `dry_run`, and portable `bundle`/`render_bundle`).",
        "inputSchema": {
            "type": "object",
            "properties": Value::Object(fig_props),
            "additionalProperties": false
        }
    }));

    tools
}
