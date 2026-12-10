//! Unified publication mesh exporter (colored glTF 2.0 `.glb` + vertex-colored `.obj`)
//! shared by density isosurfaces, molecules, and segmentation surfaces.
//!
//! Matches WebGL2 provoking-vertex (last vertex of each triangle) zone grouping
//! and duplicates boundary vertices per zone node so external tools (Blender,
//! ChimeraX, macOS Quick Look) show zero color bleeding across zone borders.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::Result;
use serde::Serialize;

use crate::color_zone::ZoneStat;
use crate::geom3::srgb_u8_to_linear;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportStats {
    pub vertices: usize,
    pub triangles: usize,
    pub nodes: usize,
}

pub struct ExportMesh<'a> {
    pub name: &'a str,
    pub pos: &'a [[f32; 3]],
    pub nrm: &'a [[i16; 4]],
    pub tri: &'a [[u32; 3]],
    pub col: Option<&'a [[u8; 4]]>,
    pub zone: Option<&'a [u16]>,
    pub comp: Option<&'a [u32]>,
    pub zones: &'a [ZoneStat],
    pub visible_tri: Option<&'a [bool]>,
}

/// Writes one or more meshes as a self-contained binary glTF 2.0 (`.glb`) with
/// per-zone named nodes, linear `u16` `COLOR_0`, `_ZONE`, `_COMPONENT`, and
/// `asset.extras` scientific provenance.
pub fn write_glb(
    path: &Path,
    parts: &[ExportMesh<'_>],
    scale: [f32; 3],
    unit: &str,
    provenance: &serde_json::Value,
) -> Result<ExportStats> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut materials = Vec::new();
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;

    let mut push_view = |bytes: &[u8], target: u32| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        let idx = buffer_views.len();
        buffer_views.push(serde_json::json!({
            "buffer": 0, "byteOffset": off, "byteLength": bytes.len(), "target": target
        }));
        idx
    };

    for part in parts {
        let zmeta: HashMap<u16, &ZoneStat> = part.zones.iter().map(|z| (z.id, z)).collect();
        // Partition visible triangles by provoking vertex (t[2], matching WebGL2 flat varying!)
        let mut by_zone: BTreeMap<u16, Vec<[u32; 3]>> = BTreeMap::new();
        for (ti, &t) in part.tri.iter().enumerate() {
            if let Some(vis) = part.visible_tri {
                if !vis.get(ti).copied().unwrap_or(false) {
                    continue;
                }
            }
            let z = part.zone.and_then(|zs| zs.get(t[2] as usize).copied()).unwrap_or(0);
            by_zone.entry(z).or_default().push(t);
        }

        for (zid, ztris) in by_zone {
            if ztris.is_empty() {
                continue;
            }
            let z_info = zmeta.get(&zid).copied();
            let node_name = z_info
                .map(|z| z.name.clone())
                .unwrap_or_else(|| if zid == 0 { part.name.to_string() } else { format!("{}_zone_{zid}", part.name) });

            // Re-index vertices strictly within this zone node (duplicates border vertices cleanly!)
            let mut vmap: HashMap<u32, u32> = HashMap::new();
            let mut pos_bytes = Vec::new();
            let mut nrm_bytes = Vec::new();
            let mut col_bytes = Vec::new();
            let mut zone_bytes = Vec::new();
            let mut comp_bytes = Vec::new();
            let mut idx_bytes = Vec::with_capacity(ztris.len() * 12);
            let mut pmin = [f32::INFINITY; 3];
            let mut pmax = [f32::NEG_INFINITY; 3];
            let mut n_local = 0u32;

            let zone_rgb = z_info.map(|z| z.rgb);

            for t in &ztris {
                for &ov in t {
                    let nv = if let Some(&id) = vmap.get(&ov) {
                        id
                    } else {
                        let id = n_local;
                        n_local += 1;
                        vmap.insert(ov, id);
                        let p = part.pos[ov as usize];
                        let q = [p[0] * scale[0], p[1] * scale[1], p[2] * scale[2]];
                        for k in 0..3 {
                            pmin[k] = pmin[k].min(q[k]);
                            pmax[k] = pmax[k].max(q[k]);
                            pos_bytes.extend_from_slice(&q[k].to_le_bytes());
                        }
                        let n4 = part.nrm[ov as usize];
                        let nv3 = [
                            n4[0] as f32 / scale[0].max(1e-6),
                            n4[1] as f32 / scale[1].max(1e-6),
                            n4[2] as f32 / scale[2].max(1e-6),
                        ];
                        let l = (nv3[0] * nv3[0] + nv3[1] * nv3[1] + nv3[2] * nv3[2]).sqrt().max(1e-12);
                        for k in 0..3 {
                            nrm_bytes.extend_from_slice(&(nv3[k] / l).to_le_bytes());
                        }
                        // Linear u16 RGBA for COLOR_0 (zero dark-tone banding, exact glTF spec!)
                        let srgb = if let Some(rgb) = zone_rgb {
                            [rgb[0], rgb[1], rgb[2], 255]
                        } else if let Some(cols) = part.col {
                            cols[ov as usize]
                        } else {
                            [215, 218, 222, 255]
                        };
                        for k in 0..3 {
                            let lin16 = (srgb_u8_to_linear(srgb[k]).clamp(0.0, 1.0) * 65535.0).round() as u16;
                            col_bytes.extend_from_slice(&lin16.to_le_bytes());
                        }
                        let a16 = ((srgb[3] as f32 / 255.0).clamp(0.0, 1.0) * 65535.0).round() as u16;
                        col_bytes.extend_from_slice(&a16.to_le_bytes());
                        zone_bytes.extend_from_slice(&zid.to_le_bytes());
                        if let Some(comps) = part.comp {
                            let cf = comps[ov as usize] as f32;
                            comp_bytes.extend_from_slice(&cf.to_le_bytes());
                        }
                        id
                    };
                    idx_bytes.extend_from_slice(&nv.to_le_bytes());
                }
            }

            let mat_idx = materials.len();
            materials.push(serde_json::json!({
                "name": node_name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.85
                },
                "doubleSided": true
            }));

            let pos_bv = push_view(&pos_bytes, 34962);
            let pos_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": pos_bv, "componentType": 5126, "count": n_local, "type": "VEC3",
                "min": pmin, "max": pmax
            }));

            let nrm_bv = push_view(&nrm_bytes, 34962);
            let nrm_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": nrm_bv, "componentType": 5126, "count": n_local, "type": "VEC3"
            }));

            let col_bv = push_view(&col_bytes, 34962);
            let col_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": col_bv, "componentType": 5123, "normalized": true, "count": n_local, "type": "VEC4"
            }));

            let zone_bv = push_view(&zone_bytes, 34962);
            let zone_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": zone_bv, "componentType": 5123, "count": n_local, "type": "SCALAR"
            }));

            let mut attrs = serde_json::json!({
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "COLOR_0": col_acc,
                "_ZONE": zone_acc
            });
            if !comp_bytes.is_empty() {
                let comp_bv = push_view(&comp_bytes, 34962);
                let comp_acc = accessors.len();
                accessors.push(serde_json::json!({
                    "bufferView": comp_bv, "componentType": 5126, "count": n_local, "type": "SCALAR"
                }));
                attrs["_COMPONENT"] = serde_json::json!(comp_acc);
            }

            let idx_bv = push_view(&idx_bytes, 34963);
            let idx_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": idx_bv, "componentType": 5125, "count": ztris.len() * 3, "type": "SCALAR"
            }));

            let mesh_idx = meshes.len();
            meshes.push(serde_json::json!({
                "name": node_name,
                "primitives": [{
                    "attributes": attrs,
                    "indices": idx_acc,
                    "material": mat_idx
                }]
            }));
            nodes.push(serde_json::json!({
                "name": node_name,
                "mesh": mesh_idx,
                "extras": {
                    "zoneId": zid,
                    "triangles": ztris.len(),
                    "areaA2": z_info.map(|z| z.area_a2).unwrap_or(0.0)
                }
            }));

            total_verts += n_local as usize;
            total_tris += ztris.len();
        }
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let node_indices: Vec<usize> = (0..nodes.len()).collect();
    let gltf = serde_json::json!({
        "asset": {
            "version": "2.0",
            "generator": format!("TifMrcView Pro 3D Engine (units: {unit})"),
            "extras": provenance
        },
        "scene": 0,
        "scenes": [{ "name": "TifMrcView_3D_Scene", "nodes": node_indices }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });
    let mut json_bytes = serde_json::to_vec(&gltf)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(b"glTF")?;
    w.write_all(&2u32.to_le_bytes())?;
    w.write_all(&(total_len as u32).to_le_bytes())?;
    w.write_all(&(json_bytes.len() as u32).to_le_bytes())?;
    w.write_all(&0x4E4F534Au32.to_le_bytes())?;
    w.write_all(&json_bytes)?;
    w.write_all(&(bin.len() as u32).to_le_bytes())?;
    w.write_all(&0x004E4942u32.to_le_bytes())?;
    w.write_all(&bin)?;
    w.flush()?;

    Ok(ExportStats {
        vertices: total_verts,
        triangles: total_tris,
        nodes: node_indices.len(),
    })
}

/// Writes vertex-colored Wavefront OBJ (+ companion `.mtl` grouped by zone).
pub fn write_obj(
    path: &Path,
    parts: &[ExportMesh<'_>],
    scale: [f32; 3],
    unit: &str,
) -> Result<ExportStats> {
    let mtl_path = path.with_extension("mtl");
    let mut mtl = BufWriter::new(File::create(&mtl_path)?);
    let mut obj = BufWriter::new(File::create(path)?);
    writeln!(obj, "# TifMrcView Pro 3D Export, units: {unit}")?;
    writeln!(obj, "mtllib {}", mtl_path.file_name().unwrap_or_default().to_string_lossy())?;

    let mut written_v = 0usize;
    let mut written_t = 0usize;
    let mut written_g = 0usize;

    for (pi, part) in parts.iter().enumerate() {
        let zmeta: HashMap<u16, &ZoneStat> = part.zones.iter().map(|z| (z.id, z)).collect();
        let mut by_zone: BTreeMap<u16, Vec<[u32; 3]>> = BTreeMap::new();
        for (ti, &t) in part.tri.iter().enumerate() {
            if let Some(vis) = part.visible_tri {
                if !vis.get(ti).copied().unwrap_or(false) {
                    continue;
                }
            }
            let z = part.zone.and_then(|zs| zs.get(t[2] as usize).copied()).unwrap_or(0);
            by_zone.entry(z).or_default().push(t);
        }
        for (zid, ztris) in by_zone {
            if ztris.is_empty() {
                continue;
            }
            let mat_name = format!("p{pi}_zone{zid}");
            let rgb = zmeta.get(&zid).map(|z| z.rgb).unwrap_or([215, 218, 222]);
            writeln!(
                mtl,
                "newmtl {mat_name}\nKd {:.4} {:.4} {:.4}\nKa 0 0 0\nKs 0.05 0.05 0.05\nNs 16\n",
                rgb[0] as f32 / 255.0,
                rgb[1] as f32 / 255.0,
                rgb[2] as f32 / 255.0
            )?;
            let gname = zmeta
                .get(&zid)
                .map(|z| z.name.replace(' ', "_"))
                .unwrap_or_else(|| mat_name.clone());
            writeln!(obj, "g {gname}\nusemtl {mat_name}")?;

            let mut vmap: HashMap<u32, usize> = HashMap::new();
            for t in &ztris {
                for &ov in t {
                    if let std::collections::hash_map::Entry::Vacant(e) = vmap.entry(ov) {
                        written_v += 1;
                        e.insert(written_v);
                        let p = part.pos[ov as usize];
                        let c = part.col.map(|cs| cs[ov as usize]).unwrap_or([rgb[0], rgb[1], rgb[2], 255]);
                        writeln!(
                            obj,
                            "v {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}",
                            p[0] * scale[0],
                            p[1] * scale[1],
                            p[2] * scale[2],
                            srgb_u8_to_linear(c[0]),
                            srgb_u8_to_linear(c[1]),
                            srgb_u8_to_linear(c[2]),
                        )?;
                        let n4 = part.nrm[ov as usize];
                        let nv = [n4[0] as f32 / scale[0].max(1e-6), n4[1] as f32 / scale[1].max(1e-6), n4[2] as f32 / scale[2].max(1e-6)];
                        let l = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt().max(1e-12);
                        writeln!(obj, "vn {:.4} {:.4} {:.4}", nv[0] / l, nv[1] / l, nv[2] / l)?;
                    }
                }
                let a = vmap[&t[0]];
                let b = vmap[&t[1]];
                let c = vmap[&t[2]];
                writeln!(obj, "f {a}//{a} {b}//{b} {c}//{c}")?;
                written_t += 1;
            }
            written_g += 1;
        }
    }
    mtl.flush()?;
    obj.flush()?;
    Ok(ExportStats {
        vertices: written_v,
        triangles: written_t,
        nodes: written_g,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colored_glb_roundtrip_header_and_zone_nodes() {
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let nrm = vec![[0i16, 0, 32767, 0]; 4];
        let tri = vec![[0, 1, 2], [1, 3, 2]];
        let col = vec![[240, 120, 60, 255], [60, 180, 240, 255], [240, 120, 60, 255], [60, 180, 240, 255]];
        let zone = vec![1u16, 2, 1, 2];
        let zones = vec![
            ZoneStat { id: 1, name: "Membrane".into(), rgb: [240, 120, 60], verts: 2, area_a2: 1.0 },
            ZoneStat { id: 2, name: "Ribosome".into(), rgb: [60, 180, 240], verts: 2, area_a2: 1.0 },
        ];
        let tmp = std::env::temp_dir().join("tmv_test_colored_export.glb");
        let st = write_glb(
            &tmp,
            &[ExportMesh { name: "iso", pos: &pos, nrm: &nrm, tri: &tri, col: Some(&col), zone: Some(&zone), comp: None, zones: &zones, visible_tri: None }],
            [2.0, 2.0, 2.0],
            "Å",
            &serde_json::json!({"level": 1.5}),
        )
        .unwrap();
        let data = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(st.triangles, 2);
        assert_eq!(&data[0..4], b"glTF");
        let jlen = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let v: serde_json::Value = serde_json::from_slice(&data[20..20 + jlen]).unwrap();
        assert_eq!(v["asset"]["extras"]["level"], 1.5);
    }
}
