//! CLI driver for TifMrcView Pro's native Surface Nets + Taubin smoother (`surfaces::Surfaces`),
//! exporting smooth closed 3D meshes as both Wavefront `.obj/.mtl` and binary glTF 2.0 `.glb`.
//!
//! Usage:
//!   surfaces_mesh_export --labels <labels_u16.raw> --dims W,H,D --materials <mats.json> \
//!     --scale-nm 0.7214 --out-obj <out.obj> --out-glb <out.glb>

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use tifmrcview_lib::{
    labels::Labels,
    surfaces::{ExportMaterial, Surfaces},
};

fn main() -> Result<()> {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let labels_path = PathBuf::from(get("--labels").context("missing --labels")?);
    let dims_str = get("--dims").context("missing --dims W,H,D")?;
    let dims: Vec<usize> = dims_str.split(',').map(|s| s.trim().parse()).collect::<std::result::Result<_, _>>()?;
    if dims.len() != 3 {
        bail!("--dims expects W,H,D");
    }
    let (w, h, d) = (dims[0], dims[1], dims[2]);
    let mats_path = PathBuf::from(get("--materials").context("missing --materials")?);
    let scale_nm: f32 = get("--scale-nm").and_then(|s| s.parse().ok()).unwrap_or(0.7214);
    let out_obj = get("--out-obj").map(PathBuf::from);
    let out_glb = get("--out-glb").map(PathBuf::from);

    let mats: Vec<ExportMaterial> = serde_json::from_str(&std::fs::read_to_string(&mats_path)?)?;
    let raw = std::fs::read(&labels_path)?;
    let expected = w * h * d * 2;
    if raw.len() != expected {
        bail!("raw u16 byte length {} != expected {} ({w}x{h}x{d})", raw.len(), expected);
    }

    let mut labels = Labels::new(w, h, d);
    let plane = w * h;
    // Apply each distinct material label slice-by-slice
    for mat in &mats {
        let mut masks: Vec<(usize, Vec<bool>)> = Vec::new();
        for z in 0..d {
            let mut m = vec![false; plane];
            let mut any = false;
            let base = z * plane * 2;
            for i in 0..plane {
                let v = u16::from_le_bytes([raw[base + 2 * i], raw[base + 2 * i + 1]]);
                if v == mat.label {
                    m[i] = true;
                    any = true;
                }
            }
            if any {
                masks.push((z, m));
            }
        }
        let refs: Vec<(usize, &[bool])> = masks.iter().map(|(z, m)| (*z, m.as_slice())).collect();
        if !refs.is_empty() {
            labels.apply_masks(&refs, mat.label, 0, false);
        }
    }

    let surf = Surfaces::build(&labels);
    eprintln!(
        "Surfaces::build({w}x{h}x{d}): f={} fz={} objects={} verts={} tris={} in {:.2}s",
        surf.f,
        surf.fz,
        surf.objects.len(),
        surf.pos.len(),
        surf.tri.len(),
        t0.elapsed().as_secs_f64()
    );
    let scale = [scale_nm, scale_nm, scale_nm];
    if let Some(p) = out_obj {
        surf.write_obj(&p, &mats, &[], scale, "nm")?;
        eprintln!("Wrote OBJ -> {}", p.display());
    }
    if let Some(p) = out_glb {
        surf.write_glb(&p, &mats, &[], scale, "nm")?;
        eprintln!("Wrote GLB -> {}", p.display());
    }
    Ok(())
}
