use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tauri::ipc::Response;
use tauri::{AppHandle, Emitter, Manager, State, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

use formats::sequence::natural_cmp;
use image::{ImageInfo, OpenImage};

#[derive(Default)]
struct AppState {
    /// The file shown in each window, by window label.
    current: Mutex<HashMap<String, Arc<OpenImage>>>,
    #[cfg(feature = "pro")]
    documents: crate::documents::Documents,
    next_token: AtomicU64,
    opening: crate::open_requests::OpenRequests,
    #[cfg_attr(target_os = "android", allow(dead_code))]
    next_window: AtomicU64,
    /// Files the OS asked us to open that a window has not picked up yet.
    pending: Mutex<HashMap<String, Vec<String>>>,
    /// The XZ / YZ side view of each window's file, when one is shown.
    side: Mutex<HashMap<String, Arc<OpenImage>>>,
    /// The file each window shows or is loading, by window label.
    showing: Mutex<HashMap<String, String>>,
    thumbs: Mutex<HashMap<String, Arc<Vec<u8>>>>,
    save_paths: SavePaths,
    /// Pro label maps of the open images.
    labels: crate::labels::Store,
    /// Per-document raw-density isosurface & smoothed grid caches.
    density: Mutex<HashMap<u64, Arc<Mutex<DensityDocCache>>>>,
    /// Parsed PDB / mmCIF structure cache keyed by canonical path.
    structures: Mutex<HashMap<String, Arc<crate::pdb_mesh::Structure>>>,
    /// Monotonic mesh identifier for `TMVM` v2 payloads.
    iso_mesh_seq: AtomicU64,
}

#[derive(Default)]
struct DensityDocCache {
    grid: Option<Arc<crate::density_grid::DensityGrid>>,
    iso: Option<Arc<crate::iso_pipeline::CachedIsoMesh>>,
    cancel: Option<Arc<AtomicBool>>,
}

/// Paths the user chose (or quick-save picked) to write to; `save_file`
/// writes nowhere else.
#[derive(Default)]
struct SavePaths(Mutex<HashSet<PathBuf>>);

impl SavePaths {
    fn allow(&self, path: &str) {
        let mut set = self.0.lock().unwrap();
        if set.len() >= 1000 {
            set.clear();
        }
        set.insert(PathBuf::from(path));
    }

    fn allowed(&self, path: &str) -> bool {
        let set = self.0.lock().unwrap();
        if set.contains(Path::new(path)) {
            return true;
        }
        if let Some(base) = path.strip_suffix(".figure.json") {
            return set.contains(Path::new(base));
        }
        false
    }
}

type CmdResult<T> = Result<T, String>;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> anyhow::Result<T> + Send + 'static) -> CmdResult<T> {
    tauri::async_runtime::spawn_blocking(f).await.map_err(err)?.map_err(err)
}

async fn local_compute<T: Send + 'static>(app: AppHandle, id: Option<String>, f: impl FnOnce() -> anyhow::Result<T> + Send + 'static) -> CmdResult<T> {
    blocking(move || {
        #[cfg(feature = "pro")]
        {
            let sink = std::sync::Arc::new(move |mut placement: crate::compute::Placement| {
                if placement.backend != "CPU" && placement.worker.is_none() {
                    if let Some((dev, backend)) = crate::ctf_gpu::device() {
                        placement.backend = format!("{} · {backend}", if placement.backend.contains("CPU") { "GPU + CPU" } else { "GPU" });
                        placement.device = crate::ctf_gpu::guarded(|| dev.identity().map(|i| i.name)).ok().flatten();
                    }
                }
                let _ = app.emit("local-compute", serde_json::json!({ "id": id, "placement": placement }));
            });
            crate::compute::scoped(sink, f)
        }
        #[cfg(not(feature = "pro"))]
        { let _ = (app, id); f() }
    }).await
}
#[cfg(feature = "pro")]
#[tauri::command]
async fn local_compute_resources(output: Option<String>) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let mut value = serde_json::to_value(crate::resources::inspect(output.as_deref().map(std::path::Path::new)))?;
        #[cfg(target_os = "macos")]
        { value["metal"] = serde_json::to_value(crate::resources::metal_memory())?; }
        Ok(value)
    }).await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Opened {
    token: u64,
    info: ImageInfo,
}

#[tauri::command]
fn take_pending_open(window: WebviewWindow, state: State<'_, AppState>) -> Option<String> {
    #[cfg(target_os = "android")]
    if let Some(path) = android::take_opened(window.app_handle()) {
        state.pending.lock().unwrap().entry(window.label().to_string()).or_default().push(path);
    }
    let mut p = state.pending.lock().unwrap();
    let paths = p.get_mut(window.label())?;
    let path = if cfg!(feature = "pro") {
        if paths.is_empty() { return None; }
        paths.remove(0)
    } else {
        let path = paths.pop()?;
        paths.clear();
        path
    };
    if paths.is_empty() { p.remove(window.label()); }
    state.showing.lock().unwrap().insert(window.label().to_string(), path.clone());
    Some(path)
}

#[tauri::command]
async fn open_image(
    window: WebviewWindow,
    state: State<'_, AppState>,
    path: String,
    series: Option<usize>,
    request: u64,
) -> CmdResult<Opened> {
    let token = state.next_token.fetch_add(1, Ordering::Relaxed) + 1;
    // Order by the user's requests, not by which async command starts first.
    if !state.opening.begin(window.label(), request) {
        return Err("stale".into());
    }
    state.opening.commit(window.label(), request, || {
        state.showing.lock().unwrap().insert(window.label().to_string(), path.clone());
    }).map_err(err)?;
    // Each window gets an equal share of the page cache.
    #[cfg(not(feature = "pro"))]
    let others = state.current.lock().unwrap().keys().filter(|l| *l != window.label()).count();
    #[cfg(not(feature = "pro"))]
    let budget = mem::cache_budget() / (others + 1);
    #[cfg(feature = "pro")]
    let budget = mem::cache_budget() / (state.documents.all().len() + 1);
    let img = blocking(move || {
        let src = formats::open_series(Path::new(&path), series.unwrap_or(0))?;
        Ok(OpenImage::new(token, src, budget))
    })
    .await?;
    let info = img.info().clone();
    state.opening.commit(window.label(), request, || -> CmdResult<()> {
        let mut cur = state.current.lock().unwrap();
        // If the window closed while the file was opening, nothing would ever
        // cancel the prefetch below. Tauri unregisters a window before our
        // Destroyed handler takes this lock, so the check cannot race it.
        if window.app_handle().get_webview_window(window.label()).is_none() {
            return Err("window closed".into());
        }
        #[cfg(feature = "pro")]
        state.documents.keep(window.label(), img.clone());
        if let Some(old) = cur.insert(window.label().to_string(), img.clone()) {
            #[cfg(not(feature = "pro"))]
            old.cancel();
            #[cfg(feature = "pro")]
            let _ = old;
        }
        state.side.lock().unwrap().remove(window.label());
        Ok(())
    }).map_err(err)??;
    #[cfg(feature = "pro")]
    state.documents.rebalance(mem::cache_budget());
    let (center, _) = info.locate(0, info.size_z / 2, 0);
    img.prefetch(center);
    Ok(Opened { token, info })
}

/// Opens the XZ or YZ side view of the file shown under `token`.
#[tauri::command]
fn open_reslice(window: WebviewWindow, state: State<'_, AppState>, token: u64, axis: String) -> CmdResult<Opened> {
    let base = current(&state, token)?;
    let axis = match axis.as_str() {
        "xz" => reslice::Axis::Xz,
        "yz" => reslice::Axis::Yz,
        _ => return Err(format!("unknown view {axis}")),
    };
    let token = state.next_token.fetch_add(1, Ordering::Relaxed) + 1;
    let img = OpenImage::new(token, Box::new(reslice::Reslice::new(base, axis)), mem::cache_budget() / 8);
    let info = img.info().clone();
    state.side.lock().unwrap().insert(window.label().to_string(), img);
    Ok(Opened { token, info })
}

/// Pages of an image already in memory: (loaded, total, whole file fits).
#[tauri::command]
fn load_progress(state: State<'_, AppState>, token: u64) -> CmdResult<(usize, usize, bool)> {
    Ok(current(&state, token)?.load_progress())
}

fn current(state: &AppState, token: u64) -> CmdResult<Arc<OpenImage>> {
    state
        .current
        .lock()
        .unwrap()
        .values()
        .find(|i| i.token == token)
        .cloned()
        .or_else(|| state.side.lock().unwrap().values().find(|i| i.token == token).cloned())
        .or_else(|| {
            #[cfg(feature = "pro")]
            { state.documents.find(token) }
            #[cfg(not(feature = "pro"))]
            { None }
        })
        .ok_or_else(|| "stale".to_string())
}

/// The current stack as an 8-bit volume for the Pro 3D view.
#[tauri::command]
async fn volume_data(state: State<'_, AppState>, req: crate::volume::VolumeReq) -> CmdResult<Response> {
    let img = current(&state, req.token)?;
    let bytes = blocking(move || crate::volume::volume(&img, &req)).await?;
    Ok(Response::new(bytes))
}

// ---------- Pro label maps ----------

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct LabelsState {
    /// The label file next to the image.
    path: String,
    /// Voxels per label, indexed by label.
    counts: Vec<u64>,
    /// Main label of each slice (0 = none), for the marks on the Z slider.
    slices: Vec<u16>,
    /// Slices that changed.
    zs: Vec<usize>,
    materials: Vec<crate::labels::Material>,
}

#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
enum LabelOp {
    Stroke { z: usize, pts: Vec<[f32; 2]>, radius: f32, label: u16, guard: u16 },
    Wand { x: usize, y: usize, z: usize, c: usize, t: usize, tol: f32, label: u16, guard: u16, three_d: bool },
    Threshold { z0: usize, z1: usize, c: usize, t: usize, lo: f32, hi: f32, label: u16, guard: u16, split: bool, min_size: usize },
    Watershed { z0: usize, z1: usize, c: usize, t: usize },
    Polygon { z: usize, pts: Vec<[f32; 2]>, label: u16, guard: u16 },
    Interpolate { label: u16, guard: u16 },
    Delete { label: u16 },
    MoveRegion { x: usize, y: usize, z: usize, dx: i64, dy: i64, three_d: bool },
    DeleteRegion { x: usize, y: usize, z: usize, three_d: bool },
    RelabelRegion { x: usize, y: usize, z: usize, to: u16, three_d: bool },
    Merge { from: u16, to: u16 },
    Materials { materials: Vec<crate::labels::Material> },
    Undo,
    Redo,
}

/// Saves and drops the label maps of images no window shows any more.
fn prune_labels(state: &AppState) {
    let open: HashSet<u64> = state.current.lock().unwrap().values().map(|i| i.token).collect();
    #[cfg(feature = "pro")]
    let open: HashSet<u64> = open.into_iter().chain(state.documents.all().iter().map(|i| i.token)).collect();
    let gone: Vec<_> = {
        let mut store = state.labels.lock().unwrap();
        let tokens: Vec<u64> = store.keys().copied().filter(|t| !open.contains(t)).collect();
        tokens.into_iter().filter_map(|t| store.remove(&t)).collect()
    };
    for e in gone {
        let mut e = e.lock().unwrap();
        if e.labels.dirty {
            let path = PathBuf::from(&e.path);
            if let Err(err) = e.labels.save(&path) {
                eprintln!("saving {}: {err}", path.display());
            }
        }
    }
    let dropped_density: Vec<_> = {
        let mut dstore = state.density.lock().unwrap();
        let tokens: Vec<u64> = dstore.keys().copied().filter(|t| !open.contains(t)).collect();
        tokens.into_iter().filter_map(|t| dstore.remove(&t)).collect()
    };
    for d in dropped_density {
        if let Some(c) = d.lock().unwrap().cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
    }
}

fn labels_state(e: &crate::labels::Entry, zs: Vec<usize>) -> LabelsState {
    let l = &e.labels;
    LabelsState { path: e.path.clone(), counts: l.counts(), slices: l.slice_labels(), zs, materials: l.materials.clone() }
}

fn labels_entry(state: &AppState, token: u64) -> CmdResult<Arc<Mutex<crate::labels::Entry>>> {
    state.labels.lock().unwrap().get(&token).cloned().ok_or_else(|| "stale".to_string())
}

/// Loads (or starts) the label map of an open image.
#[tauri::command]
async fn labels_open(state: State<'_, AppState>, token: u64) -> CmdResult<LabelsState> {
    prune_labels(&state);
    if let Ok(e) = labels_entry(&state, token) {
        let e = e.lock().unwrap();
        return Ok(labels_state(&e, vec![]));
    }
    let img = current(&state, token)?;
    let entry = blocking(move || {
        let info = img.info();
        let path = crate::labels::labels_path(&info.path, info.series_index);
        let labels = if Path::new(&path).exists() {
            crate::labels::Labels::load(Path::new(&path), info.width, info.height, info.size_z)?
        } else {
            crate::labels::Labels::new(info.width, info.height, info.size_z)
        };
        Ok(crate::labels::Entry::new(labels, path))
    })
    .await?;
    let out = labels_state(&entry, vec![]);
    state.labels.lock().unwrap().entry(token).or_insert_with(|| Arc::new(Mutex::new(entry)));
    Ok(out)
}

/// Adds a mask made elsewhere (any volume the app reads, the image's size or
/// a whole-number fraction of it) to the open image's labels as new layers
/// (`label_import`); one undo step.
#[tauri::command]
async fn labels_import(state: State<'_, AppState>, token: u64, path: String) -> CmdResult<serde_json::Value> {
    let e = labels_entry(&state, token)?;
    blocking(move || {
        let mut e = e.lock().unwrap();
        let r = crate::label_import::import(&mut e.labels, Path::new(&path))?;
        let st = labels_state(&e, r.zs.clone());
        Ok(serde_json::json!({ "state": st, "imported": r }))
    })
    .await
}

/// One slice of the label map as little-endian u16.
#[tauri::command]
async fn labels_slice(state: State<'_, AppState>, token: u64, z: usize) -> CmdResult<Response> {
    let e = labels_entry(&state, token)?;
    let bytes = blocking(move || Ok(e.lock().unwrap().labels.slice_bytes(z))).await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn labels_edit(state: State<'_, AppState>, token: u64, op: LabelOp) -> CmdResult<LabelsState> {
    let e = labels_entry(&state, token)?;
    let img = current(&state, token)?;
    blocking(move || {
        use crate::labels::ChannelValues;
        let mut e = e.lock().unwrap();
        let values = |c, t| ChannelValues { img: img.clone(), c, t };
        let l = &mut e.labels;
        let zs = match op {
            LabelOp::Stroke { z, pts, radius, label, guard } => l.stroke(z, &pts, radius, label, guard),
            LabelOp::Wand { x, y, z, c, t, tol, label, guard, three_d } => l.wand(&values(c, t), x, y, z, tol, label, guard, three_d)?,
            LabelOp::Threshold { z0, z1, c, t, lo, hi, label, guard, split, min_size } => {
                l.threshold(&values(c, t), z0..z1, lo, hi, label, guard, split, min_size)?
            }
            LabelOp::Watershed { z0, z1, c, t } => l.watershed(&values(c, t), z0..z1)?,
            LabelOp::Polygon { z, pts, label, guard } => l.polygon(z, &pts, label, guard),
            LabelOp::Interpolate { label, guard } => l.interpolate(label, guard),
            LabelOp::Delete { label } => l.delete_label(label),
            LabelOp::MoveRegion { x, y, z, dx, dy, three_d } => l.move_region(x, y, z, dx, dy, three_d),
            LabelOp::DeleteRegion { x, y, z, three_d } => l.delete_region(x, y, z, three_d),
            LabelOp::RelabelRegion { x, y, z, to, three_d } => l.relabel_region(x, y, z, to, three_d),
            LabelOp::Merge { from, to } => l.merge_label(from, to),
            LabelOp::Materials { materials } => {
                l.set_materials(materials);
                vec![]
            }
            LabelOp::Undo => l.undo(),
            LabelOp::Redo => l.redo(),
        };
        Ok(labels_state(&e, zs))
    })
    .await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Refined {
    state: LabelsState,
    /// The refined objects (one per clear stretch); empty when the paint stayed.
    marks: Vec<crate::labels::Mark>,
    /// Why the rough paint was kept ("" when nothing to say).
    note: String,
}

/// Swaps the stroke just painted in label `from` for the structure the user
/// named (or keeps it rough), writing the result into label `to`, as one
/// undo step. The refined object is added to `to`'s marks.
#[tauri::command]
async fn labels_refine(state: State<'_, AppState>, token: u64, c: usize, t: usize, from: u16, to: u16, guard: u16, structure: String, strokes: Vec<crate::structure::Stroke>) -> CmdResult<Refined> {
    let e = labels_entry(&state, token)?;
    let img = current(&state, token)?;
    blocking(move || {
        let vals = crate::labels::ChannelValues { img: img.clone(), c, t };
        // The strokes of one object (the panel sends the last stroke and the
        // unrefined ones of its layer touching it): refined together.
        let Some(z) = strokes.first().map(|s| s.z) else { anyhow::bail!("没有笔画") };
        let (m, dims) = {
            let e = e.lock().unwrap();
            let l = &e.labels;
            let mut m = vec![false; l.w * l.h];
            for s in strokes.iter().filter(|s| s.z == z) {
                for (a, b) in m.iter_mut().zip(crate::structure::stroke_pixels(l, s, from)) {
                    *a |= b;
                }
            }
            // The whole layer was asked for: leave its refined objects alone.
            if strokes.iter().any(|s| s.tool == "region") {
                let mut done = crate::labels::Labels::new(l.w, l.h, 1);
                for mk in l.materials.iter().filter(|x| x.label == from).flat_map(|x| x.marks.iter()).filter(|mk| mk.z == z) {
                    done.stroke(0, &mk.path, mk.thickness / 2.0 + 1.5, 1, 0);
                }
                if let Some(d) = done.slice(0) {
                    m.iter_mut().zip(d).for_each(|(a, &b)| *a &= b == 0);
                }
            }
            (m, (l.w, l.h, l.d))
        };
        let gap = strokes.iter().map(|s| s.radius).fold(0f32, f32::max).max(4.0);
        if !m.iter().any(|&b| b) {
            let e = e.lock().unwrap();
            return Ok(Refined { state: labels_state(&e, vec![]), marks: vec![], note: String::new() });
        }
        let (outcome, note) = crate::structure::refine_all(&vals, dims, z, &m, gap, &structure)?;
        let mut e = e.lock().unwrap();
        let l = &mut e.labels;
        let (zs, marks) = match outcome {
            Some((add, marks)) => (l.replace(z, &m, &add, from, to, guard), marks),
            None => {
                let zs = if from != to { l.replace(z, &m, &m, from, to, guard) } else { vec![] };
                (zs, vec![])
            }
        };
        if !marks.is_empty() {
            let mut mats = l.materials.clone();
            match mats.iter_mut().find(|x| x.label == to) {
                Some(x) => x.marks.extend(marks.iter().cloned()),
                None => mats.push(crate::labels::Material { label: to, marks: marks.clone(), ..Default::default() }),
            }
            l.set_materials(mats);
        }
        Ok(Refined { state: labels_state(&e, zs), marks, note })
    })
    .await
}

/// Writes the label file when it changed; returns whether a file exists now.
#[tauri::command]
async fn labels_save(state: State<'_, AppState>, token: u64) -> CmdResult<bool> {
    let e = labels_entry(&state, token)?;
    blocking(move || {
        let mut e = e.lock().unwrap();
        let path = PathBuf::from(&e.path);
        if !e.labels.dirty {
            return Ok(path.exists());
        }
        e.labels.save(&path)
    })
    .await
}

/// The label map reduced like `volume_data` for the 3D view: u32 width,
/// height, depth, then one byte per voxel.
#[tauri::command]
async fn labels_volume(state: State<'_, AppState>, token: u64, max_voxels: usize) -> CmdResult<Response> {
    let e = labels_entry(&state, token)?;
    let bytes = blocking(move || {
        let e = e.lock().unwrap();
        let l = &e.labels;
        let (f, fz) = crate::volume::factors(l.w, l.h, l.d, max_voxels);
        let (w, h, d, v) = l.reduced(f, fz);
        let mut out = Vec::with_capacity(12 + v.len());
        for n in [w, h, d] {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        out.extend_from_slice(&v);
        Ok(out)
    })
    .await?;
    Ok(Response::new(bytes))
}

/// Smooth surfaces of every labelled object for the 3D view (see
/// surfaces.rs for the layout); kept for picking and export.
#[tauri::command]
async fn labels_surfaces(state: State<'_, AppState>, token: u64) -> CmdResult<Response> {
    let e = labels_entry(&state, token)?;
    let bytes = blocking(move || {
        let mut e = e.lock().unwrap();
        let s = Arc::new(crate::surfaces::Surfaces::build(&e.labels));
        e.surfaces = Some(s.clone());
        Ok(s.encode())
    })
    .await?;
    Ok(Response::new(bytes))
}

/// Gives object `object` of the last surfaces label `label` (0 deletes it).
#[tauri::command]
async fn labels_object_relabel(state: State<'_, AppState>, token: u64, object: usize, label: u16) -> CmdResult<LabelsState> {
    let e = labels_entry(&state, token)?;
    blocking(move || {
        let mut e = e.lock().unwrap();
        let s = e.surfaces.clone().ok_or_else(|| anyhow::anyhow!("3D 表面已过期，请刷新"))?;
        let o = s.objects.get(object).ok_or_else(|| anyhow::anyhow!("3D 表面已过期，请刷新"))?;
        let zs = e.labels.relabel_where(s.z_range(object), o.label, label, |x, y, z| s.in_object(object, x, y, z));
        Ok(labels_state(&e, zs))
    })
    .await
}

/// Writes the last surfaces as OBJ (+ .mtl) to a path from `pick_save_path`:
/// only objects of `materials`, without the `skip` ones, scaled to `unit`.
#[tauri::command]
async fn labels_surfaces_export(
    state: State<'_, AppState>,
    token: u64,
    path: String,
    materials: Vec<crate::surfaces::ExportMaterial>,
    skip: Vec<u32>,
    scale: [f32; 3],
    unit: String,
) -> CmdResult<()> {
    if !state.save_paths.allowed(&path) {
        return Err(format!("不允许写入：{path}"));
    }
    let e = labels_entry(&state, token)?;
    blocking(move || {
        let s = e.lock().unwrap().surfaces.clone().ok_or_else(|| anyhow::anyhow!("3D 表面已过期，请刷新"))?;
        let p = Path::new(&path);
        if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
            s.write_glb(p, &materials, &skip, scale, &unit)
        } else {
            s.write_obj(p, &materials, &skip, scale, &unit)
        }
    })
    .await
}

/// Where the figure flow saves by default: `5_figures` of the project the
/// image is in (made when missing), or nothing outside a project.
#[cfg(feature = "pro")]
#[tauri::command]
async fn figure_dir(path: String) -> CmdResult<Option<String>> {
    blocking(move || {
        let Some(dir) = crate::project_dirs::figures_dir(Path::new(&path)) else { return Ok(None) };
        std::fs::create_dir_all(&dir)?;
        Ok(Some(dir.to_string_lossy().into_owned()))
    })
    .await
}

/// Turntable movies of the Pro figure view (ui/pro/figure.js): RGBA frames
/// in, H.264 MP4 out, with the recorder plugin's encoder built in. Headers
/// `x-method` (begin / frame / finish / cancel) and `x-args` as for
/// `plugin_call`; the body of `frame` is the RGBA frame.
#[cfg(feature = "recorder")]
#[tauri::command]
async fn figure_movie(state: State<'_, AppState>, request: tauri::ipc::Request<'_>) -> CmdResult<serde_json::Value> {
    use crate::plugins::NativePlugin;
    static MOVIE: std::sync::OnceLock<Arc<crate::plugins::recorder::Recorder>> = std::sync::OnceLock::new();
    let header = |k: &str| request.headers().get(k).and_then(|v| v.to_str().ok()).map(crate::percent_decode);
    let method = header("x-method").ok_or("missing method")?;
    let args: serde_json::Value = match header("x-args") {
        Some(a) => serde_json::from_str(&a).map_err(|e| e.to_string())?,
        None => serde_json::Value::Null,
    };
    if method == "begin" {
        let path = args.get("path").and_then(|p| p.as_str()).unwrap_or_default();
        if !state.save_paths.allowed(path) {
            return Err(format!("不允许写入：{path}"));
        }
    }
    let body = match request.body() {
        tauri::ipc::InvokeBody::Raw(b) => b.clone(),
        tauri::ipc::InvokeBody::Json(_) => vec![],
    };
    let rec = MOVIE.get_or_init(Default::default).clone();
    tauri::async_runtime::spawn_blocking(move || rec.call(&method, args, &body))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

// ---------- Pro SAM segmentation ----------

#[tauri::command]
fn sam_status(sam: State<'_, crate::sam::Sam>) -> crate::sam::Status {
    sam.status()
}

/// Downloads the SAM model once, reporting `sam-download` {done, total}.
#[tauri::command]
async fn sam_download(app: AppHandle) -> CmdResult<()> {
    use std::sync::atomic::Ordering::SeqCst;
    let sam = app.state::<crate::sam::Sam>();
    if !crate::edition::PRO {
        return Err("SAM 分割只在 TifMrcView Pro 里有".into());
    }
    if sam.downloading.swap(true, SeqCst) {
        return Err("模型正在下载".into());
    }
    let result = async {
        let path = crate::sam::model_path().ok_or("找不到存放模型的文件夹")?;
        let urls: Vec<String> = crate::sam::MODEL_URLS.iter().map(|u| u.to_string()).collect();
        crate::fetch::to_file(&urls, &path, crate::sam::MODEL_SIZE, crate::sam::MODEL_SHA256, |done, total| {
            let _ = app.emit("sam-download", serde_json::json!({ "done": done, "total": total }));
        })
        .await
        .map_err(|e| format!("模型下载失败：{e}"))
    }
    .await;
    sam.downloading.store(false, SeqCst);
    result
}

/// Segments the object under the prompt on one slice. Reply: u32 width,
/// u32 height, f32 predicted IoU, then one byte per pixel (1 = inside).
#[tauri::command]
async fn sam_predict(app: AppHandle, req: crate::sam::PredictReq) -> CmdResult<Response> {
    let img = current(&app.state::<AppState>(), req.token)?;
    let app2 = app.clone();
    let bytes = blocking(move || {
        let sam = app2.state::<crate::sam::Sam>();
        let info = img.info();
        let (w, h) = (info.width, info.height);
        let vals = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t };
        let values = |z| {
            use crate::labels::Values;
            vals.slice(z)
        };
        let (mask, iou) = sam.predict(&req, (w, h, info.size_z), values)?;
        let mut out = Vec::with_capacity(12 + mask.len());
        out.extend_from_slice(&(w as u32).to_le_bytes());
        out.extend_from_slice(&(h as u32).to_le_bytes());
        out.extend_from_slice(&iou.to_le_bytes());
        out.extend_from_slice(&mask);
        Ok(out)
    })
    .await?;
    Ok(Response::new(bytes))
}

/// Paints the last SAM mask into the label map. With `replace` the step
/// before it is taken back first (another reading of the same click).
#[tauri::command]
async fn sam_apply(app: AppHandle, token: u64, z: usize, label: u16, guard: u16, trim: Option<bool>, replace: Option<bool>) -> CmdResult<LabelsState> {
    let e = labels_entry(&app.state::<AppState>(), token)?;
    let app2 = app.clone();
    blocking(move || {
        let sam = app2.state::<crate::sam::Sam>();
        let last = sam.last.lock().unwrap();
        let Some(m) = last.as_ref().filter(|m| m.token == token && m.z == z) else {
            anyhow::bail!("没有可以应用的分割结果");
        };
        let mut e = e.lock().unwrap();
        let mut zs = if replace.unwrap_or(false) { e.labels.undo() } else { vec![] };
        zs.extend(e.labels.apply_mask(z, &m.mask, label, guard, trim.unwrap_or(false)));
        zs.sort_unstable();
        zs.dedup();
        Ok(labels_state(&e, zs))
    })
    .await
}

/// Carries the last SAM mask along Z and paints every slice it reaches,
/// as one undo step; reports `sam-propagate` {done, total}.
#[tauri::command]
async fn sam_propagate(app: AppHandle, req: crate::sam::PropagateReq, label: u16, guard: u16) -> CmdResult<LabelsState> {
    let img = current(&app.state::<AppState>(), req.token)?;
    let e = labels_entry(&app.state::<AppState>(), req.token)?;
    let app2 = app.clone();
    blocking(move || {
        let sam = app2.state::<crate::sam::Sam>();
        let info = img.info();
        let d = e.lock().unwrap().labels.d;
        let vals = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t };
        let values = |z| {
            use crate::labels::Values;
            vals.slice(z)
        };
        let progress = |done, total| {
            let _ = app2.emit("sam-propagate", serde_json::json!({ "done": done, "total": total }));
        };
        let masks = sam.propagate(&req, (info.width, info.height, d), values, progress)?;
        let refs: Vec<(usize, &[bool])> = masks.iter().map(|(z, m)| (*z, m.as_slice())).collect();
        let mut e = e.lock().unwrap();
        let zs = e.labels.apply_masks(&refs, label, guard, false);
        Ok(labels_state(&e, zs))
    })
    .await
}

/// The object a click or a drawn stroke means (the smart selection tool);
/// kept as the last mask, so `sam_apply` paints it. Reply: u32 x, y, width,
/// height of the mask's box, u32 choices, u32 choice, f32 quality, u32
/// seed x, y, u32 waiting (the model is still loading or encoding, so a
/// better preview may follow), then one byte per pixel of the box.
#[tauri::command]
async fn sam_pick(app: AppHandle, req: crate::sam::PickReq) -> CmdResult<Response> {
    let img = current(&app.state::<AppState>(), req.token)?;
    let app2 = app.clone();
    let bytes = blocking(move || {
        let sam = app2.state::<crate::sam::Sam>();
        let info = img.info();
        let vals = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t };
        let values = |z| {
            use crate::labels::Values;
            vals.slice(z)
        };
        let p = sam.pick(&req, (info.width, info.height, info.size_z), values)?;
        let mut out = Vec::with_capacity(40 + p.mask.len());
        for v in p.rect.iter().chain([&p.choices, &p.choice]) {
            out.extend_from_slice(&(*v as u32).to_le_bytes());
        }
        out.extend_from_slice(&p.quality.to_le_bytes());
        for v in [p.seed[0], p.seed[1], p.waiting as usize] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        out.extend_from_slice(&p.mask);
        Ok(out)
    })
    .await?;
    Ok(Response::new(bytes))
}

/// Loads the SAM model ahead of the first click.
#[tauri::command]
async fn sam_warm(app: AppHandle) -> CmdResult<()> {
    blocking(move || app.state::<crate::sam::Sam>().warm()).await
}

/// Makes the labelled object at (x, y, z) the last mask, so it can be
/// carried along Z with `sam_propagate`.
#[tauri::command]
async fn sam_use_region(app: AppHandle, token: u64, x: usize, y: usize, z: usize) -> CmdResult<()> {
    let e = labels_entry(&app.state::<AppState>(), token)?;
    let app2 = app.clone();
    blocking(move || {
        let e = e.lock().unwrap();
        let l = &e.labels;
        let n = l.w * l.h;
        let label = if x < l.w && y < l.h && z < l.d { l.get(x, y, z) } else { 0 };
        let Some(s) = l.slice(z).filter(|_| label != 0) else { anyhow::bail!("先选中一个对象") };
        let mut mask = vec![false; n];
        let mut stack = vec![y * l.w + x];
        mask[stack[0]] = true;
        while let Some(i) = stack.pop() {
            let (px, py) = (i % l.w, i / l.w);
            for j in [(px > 0).then(|| i - 1), (px + 1 < l.w).then(|| i + 1), (py > 0).then(|| i - l.w), (py + 1 < l.h).then(|| i + l.w)].into_iter().flatten() {
                if !mask[j] && s[j] == label {
                    mask[j] = true;
                    stack.push(j);
                }
            }
        }
        *app2.state::<crate::sam::Sam>().last.lock().unwrap() = Some(crate::sam::LastMask { token, z, mask, iou: 0.9, low_res: vec![] });
        Ok(())
    })
    .await
}

/// Proposes the objects on a slice that look like the examples: the
/// object at `seed`, or every object of `label` on the slice. Reports
/// `sam-similar` {done, total}. Reply: u32 count, then per object u32 x, y,
/// width, height, f32 score and one byte per pixel of its box; best first.
#[tauri::command]
async fn sam_similar(app: AppHandle, req: crate::sam::SimilarReq, label: u16, seed: Option<[usize; 2]>) -> CmdResult<Response> {
    let img = current(&app.state::<AppState>(), req.token)?;
    let e = labels_entry(&app.state::<AppState>(), req.token)?;
    let app2 = app.clone();
    let bytes = blocking(move || {
        let sam = app2.state::<crate::sam::Sam>();
        let info = img.info();
        let (w, h) = (info.width, info.height);
        let (examples, taken) = {
            let e = e.lock().unwrap();
            let l = &e.labels;
            let slice = l.slice(req.z);
            let taken: Vec<bool> = slice.map_or_else(|| vec![false; w * h], |s| s.iter().map(|v| *v != 0).collect());
            let label = match seed {
                Some([x, y]) if x < w && y < h => l.get(x, y, req.z),
                _ => label,
            };
            let mut parts = if label == 0 { vec![] } else { l.components(req.z, label) };
            if let Some([x, y]) = seed {
                parts.retain(|p| p.contains(&(y * w + x)));
            }
            (parts, taken)
        };
        let vals = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t };
        let values = |z| {
            use crate::labels::Values;
            vals.slice(z)
        };
        let progress = |done, total| {
            let _ = app2.emit("sam-similar", serde_json::json!({ "done": done, "total": total }));
        };
        let found = sam.similar(&req, (w, h, info.size_z), values, &examples, &taken, progress)?;
        let mut out = (found.len() as u32).to_le_bytes().to_vec();
        for f in &found {
            for v in f.rect {
                out.extend_from_slice(&(v as u32).to_le_bytes());
            }
            out.extend_from_slice(&f.score.to_le_bytes());
            out.extend(f.mask.iter().map(|m| *m as u8));
        }
        Ok(out)
    })
    .await?;
    Ok(Response::new(bytes))
}

/// Paints the proposals of the last `sam_similar` numbered in `keep` as
/// one undo step.
#[tauri::command]
async fn sam_similar_apply(app: AppHandle, token: u64, z: usize, label: u16, guard: u16, keep: Vec<usize>) -> CmdResult<LabelsState> {
    let e = labels_entry(&app.state::<AppState>(), token)?;
    let app2 = app.clone();
    blocking(move || {
        let sam = app2.state::<crate::sam::Sam>();
        let found = sam.found.lock().unwrap();
        let Some(f) = found.as_ref().filter(|f| f.token == token && f.z == z) else {
            anyhow::bail!("没有可以加入的候选");
        };
        let mut e = e.lock().unwrap();
        let w = e.labels.w;
        let mut mask = vec![false; w * e.labels.h];
        for o in keep.iter().filter_map(|&k| f.found.get(k)) {
            let [x0, y0, bw, _] = o.rect;
            for (i, _) in o.mask.iter().enumerate().filter(|(_, m)| **m) {
                mask[(y0 + i / bw) * w + x0 + i % bw] = true;
            }
        }
        let zs = e.labels.apply_mask(z, &mask, label, guard, false);
        Ok(labels_state(&e, zs))
    })
    .await
}

/// Objects (4-connected parts) of each label on a slice, indexed by label.
#[tauri::command]
async fn labels_objects(state: State<'_, AppState>, token: u64, z: usize) -> CmdResult<Vec<u32>> {
    let e = labels_entry(&state, token)?;
    blocking(move || {
        let e = e.lock().unwrap();
        let l = &e.labels;
        let Some(s) = l.slice(z) else { return Ok(vec![]) };
        let w = l.w;
        // A pixel starts an object when neither its left nor its upper
        // neighbour joins it to one already met (union-find over runs).
        let mut parent: Vec<u32> = Vec::new();
        let mut of: Vec<u16> = Vec::new();
        fn root(p: &mut [u32], mut i: u32) -> u32 {
            while p[i as usize] != i {
                p[i as usize] = p[p[i as usize] as usize];
                i = p[i as usize];
            }
            i
        }
        let mut above = vec![u32::MAX; w];
        let mut row = vec![u32::MAX; w];
        for y in 0..l.h {
            for x in 0..w {
                let v = s[y * w + x];
                row[x] = u32::MAX;
                if v == 0 {
                    continue;
                }
                let left = (x > 0 && s[y * w + x - 1] == v).then(|| row[x - 1]);
                let up = (y > 0 && s[(y - 1) * w + x] == v).then(|| above[x]);
                row[x] = match (left, up) {
                    (Some(a), Some(b)) => {
                        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
                        parent[ra.max(rb) as usize] = ra.min(rb);
                        ra.min(rb)
                    }
                    (Some(a), None) | (None, Some(a)) => a,
                    (None, None) => {
                        parent.push(parent.len() as u32);
                        of.push(v);
                        parent.len() as u32 - 1
                    }
                };
            }
            std::mem::swap(&mut above, &mut row);
        }
        let mut counts = vec![0u32; of.iter().copied().max().map_or(0, |m| m as usize + 1)];
        for i in 0..parent.len() {
            if parent[i] == i as u32 {
                counts[of[i] as usize] += 1;
            }
        }
        Ok(counts)
    })
    .await
}

#[tauri::command]
fn sam_cancel(sam: State<'_, crate::sam::Sam>) {
    sam.cancel.store(true, std::sync::atomic::Ordering::SeqCst);
}

// ---------- Pro pixel classifier ----------

/// Which channel the classifier reads and the contrast it scales it with.
#[derive(serde::Deserialize, serde::Serialize, Clone, Copy)]
#[serde(rename_all = "camelCase")]
#[cfg_attr(not(feature = "pro"), allow(dead_code))]
struct ClassifyReq {
    token: u64,
    c: usize,
    t: usize,
    lo: f32,
    hi: f32,
}

#[cfg(feature = "pro")]
fn checkpoint_event(app: &AppHandle, token: u64, kind: &str, c: usize, t: usize, persistence: &crate::trained_models::Persistence) {
    let _ = app.emit("trained-model-persistence", serde_json::json!({ "token": token, "kind": kind, "channel": c, "time": t, "persistence": persistence }));
}

/// Restore an image's own model, never publish a delayed result to a new image.
#[tauri::command]
async fn trained_model_restore(window: WebviewWindow, app: AppHandle, token: u64, c: usize, t: usize, kind: String) -> CmdResult<Option<serde_json::Value>> {
    #[cfg(not(feature = "pro"))]
    { let _ = (window, app, token, c, t, kind); pro_only() }
    #[cfg(feature = "pro")]
    {
        let img = current(&app.state::<AppState>(), token)?;
        blocking(move || {
            let restored = crate::trained_models::restore(&img, &kind, c, t)?;
            let state = app.state::<AppState>();
            let images = state.current.lock().unwrap();
            if !images.get(window.label()).is_some_and(|i| i.token == token) { anyhow::bail!("stale"); }
            let Some((saved, model)) = restored else { return Ok(None) };
            match model {
                crate::trained_models::Model::Wedge(m) => *crate::wedge::MODEL.lock().unwrap() = Some(Arc::new(m)),
                crate::trained_models::Model::Denoise(m) => *crate::denoise_learn::MODEL.lock().unwrap() = Some(Arc::new(m)),
                crate::trained_models::Model::IcoSym(m) => {
                    *crate::denoise_icosym::MODEL.lock().unwrap() = Some(Arc::new(m));
                    *img.denoise_icosym.lock().unwrap() = None;
                }
                crate::trained_models::Model::Unet(m) => labels_entry(&state, token).map_err(anyhow::Error::msg)?.lock().unwrap().unet = Some(Arc::new(m)),
                crate::trained_models::Model::Classifier(m) => {
                    let entry = labels_entry(&state, token).map_err(anyhow::Error::msg)?;
                    let mut g = entry.lock().unwrap();
                    g.classifier = Some(Arc::new(m));
                    g.classifier3d = None;
                }
                crate::trained_models::Model::Classifier3d(m) => {
                    let entry = labels_entry(&state, token).map_err(anyhow::Error::msg)?;
                    let mut g = entry.lock().unwrap();
                    g.classifier3d = Some(Arc::new(m));
                    g.classifier = None;
                    if g.features3d_cache.is_none() {
                        g.features3d_cache = Some(Arc::new(Mutex::new(crate::autoseg::features3d::Feature3dCache::new(512 * 1024 * 1024))));
                    }
                }
            }
            Ok(Some(serde_json::to_value(saved)?))
        }).await
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ClassifierInfo {
    /// Labels it was trained on.
    labels: Vec<u16>,
    samples: usize,
    /// Out-of-bag accuracy, 0..1.
    accuracy: f32,
    backend: String,
    seconds: f32,
    #[cfg(feature = "pro")]
    persistence: crate::trained_models::Persistence,
}

#[cfg(not(feature = "pro"))]
fn pro_only<T>() -> CmdResult<T> {
    Err("仅 Pro 版提供".into())
}

/// Paints (label 0: erases) a classifier training stroke; returns the
/// scribble slice as little-endian u16.
#[tauri::command]
async fn classify_scribble(state: State<'_, AppState>, token: u64, z: usize, pts: Vec<[f32; 2]>, radius: f32, label: u16) -> CmdResult<Response> {
    let e = labels_entry(&state, token)?;
    let bytes = blocking(move || {
        let mut e = e.lock().unwrap();
        let s = e.scribbles();
        s.stroke(z, &pts, radius, label, 0);
        Ok(s.slice_bytes(z))
    })
    .await?;
    Ok(Response::new(bytes))
}

/// One scribble slice as little-endian u16 (zeros when there are none).
#[tauri::command]
async fn classify_scribbles(state: State<'_, AppState>, token: u64, z: usize) -> CmdResult<Response> {
    let e = labels_entry(&state, token)?;
    let bytes = blocking(move || {
        let e = e.lock().unwrap();
        Ok(match &e.scribbles {
            Some(s) => s.slice_bytes(z),
            None => vec![0; e.labels.w * e.labels.h * 2],
        })
    })
    .await?;
    Ok(Response::new(bytes))
}

/// Drops all scribbles and the trained classifier.
#[tauri::command]
async fn classify_clear(state: State<'_, AppState>, token: u64) -> CmdResult<()> {
    #[cfg(feature = "pro")]
    {
        let img = current(&state, token)?;
        crate::model_store::disable(img.as_ref(), "classifier").map_err(err)?;
        let _ = crate::model_store::disable(img.as_ref(), "classifier3d");
    }
    let e = labels_entry(&state, token)?;
    let mut e = e.lock().unwrap();
    e.scribbles = None;
    #[cfg(feature = "pro")]
    {
        e.classifier = None;
        e.classifier3d = None;
        e.features3d_cache = None;
    }
    Ok(())
}

#[cfg(feature = "pro")]
static NEXT_RAW3D_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Maximum volume voxels for resident 3D physical-scale forest caching (~1 GiB f32).
#[cfg(feature = "pro")]
const MAX_3D_CLASSIFY_VOXELS: usize = 256_000_000;

#[cfg(feature = "pro")]
fn load_or_cached_raw3d(
    e: &Arc<Mutex<crate::labels::Entry>>,
    img: &Arc<OpenImage>,
    c: usize,
    t: usize,
) -> anyhow::Result<Arc<crate::labels::RawVolumeCache>> {
    use crate::labels::Values;
    if let Some(cached) = e.lock().unwrap().raw3d_cache.clone() {
        if cached.c == c && cached.t == t {
            return Ok(cached);
        }
    }
    let info = img.info();
    let dims = [info.width, info.height, info.size_z];
    let plane = dims[0] * dims[1];
    let total = plane.saturating_mul(dims[2]);
    let mut raw = Vec::with_capacity(total);
    let vals = crate::labels::ChannelValues { img: img.clone(), c, t };
    for z in 0..dims[2] {
        raw.extend_from_slice(&vals.slice(z)?);
    }
    let apix_a = match crate::autoseg::grid::VolumeAffine::from_image(img, None) {
        Ok(aff) if aff.spacing_calibrated => aff.spacing_a,
        _ => [10.0, 10.0, 10.0],
    };
    let norm = crate::autoseg::features3d::RobustNorm::from_volume(&raw);
    let vol_gen = NEXT_RAW3D_GEN.fetch_add(1, Ordering::Relaxed);
    let cache = Arc::new(crate::labels::RawVolumeCache { c, t, dims, apix_a, norm, vol_gen, raw });
    e.lock().unwrap().raw3d_cache = Some(cache.clone());
    Ok(cache)
}

/// Trains a random forest on the scribbled pixels of every slice.
/// Uses the 37-channel physical-scale 3D pyramid forest (`Classifier3d`, pure CPU) on 3D stacks
/// (`size_z >= 4`, `<= 256M` voxels), and preserves legacy 2D `Classifier` for 2D images.
#[tauri::command]
async fn classify_train(state: State<'_, AppState>, req: ClassifyReq) -> CmdResult<ClassifierInfo> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (state, req);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let e = labels_entry(&state, req.token)?;
        let img = current(&state, req.token)?;
        blocking(move || {
            use crate::labels::Values;
            let started = std::time::Instant::now();
            let scrib: Vec<(usize, Vec<u16>)> = {
                let e = e.lock().unwrap();
                let Some(s) = &e.scribbles else { anyhow::bail!("先用画笔在图上标几笔，至少两种标签") };
                s.used_slices().into_iter().filter_map(|z| s.slice(z).map(|v| (z, v.to_vec()))).collect()
            };
            let info = img.info();
            let (w, h) = (info.width, info.height);
            let total_vox = w.saturating_mul(h).saturating_mul(info.size_z);
            if info.size_z >= 4 && total_vox <= MAX_3D_CLASSIFY_VOXELS {
                let rc = load_or_cached_raw3d(&e, &img, req.c, req.t)?;
                let scrib_refs: Vec<(usize, &[u16])> = scrib.iter().map(|(z, v)| (*z, v.as_slice())).collect();
                let cfg = crate::classify::Classifier3d::default_config();
                let session = crate::model_store::Session::start(
                    &img,
                    "classifier3d",
                    req.c,
                    req.t,
                    crate::trained_models::CLASSIFIER_3D,
                    serde_json::json!({
                        "requested": req,
                        "effective": {
                            "config": cfg,
                            "schema": crate::autoseg::features3d::SCHEMA_3D_V1,
                            "sigmasNm": crate::autoseg::features3d::SIGMAS_NM,
                            "apixA": rc.apix_a,
                            "maxSamplesPerClass": crate::classify::MAX_3D_PER_CLASS
                        },
                        "trainingSlices": scrib.iter().map(|(z, _)| *z).collect::<Vec<_>>(),
                        "trainingLabelsSha256": crate::model_store::training_labels_sha256(&scrib),
                        "normalization": {"median": rc.norm.median, "std": rc.norm.std}
                    }),
                )?;
                let c3d = crate::classify::Classifier3d::train_from_volume(&rc.raw, rc.dims, rc.apix_a, &scrib_refs, &cfg)?;
                let backend = "3D森林 (CPU, 37特征)";
                let persistence = crate::trained_models::Persistence::from_result(
                    crate::trained_models::save_classifier3d(&session, &c3d, backend),
                );
                let out = ClassifierInfo {
                    labels: c3d.labels.clone(),
                    samples: c3d.samples,
                    accuracy: c3d.forest.oob_accuracy,
                    backend: backend.to_string(),
                    seconds: started.elapsed().as_secs_f32(),
                    persistence,
                };
                eprintln!(
                    "classifier3d: {} samples, {} labels, oob {:.3}, apix={:?} Å, {} in {:.2} s",
                    out.samples, out.labels.len(), out.accuracy, rc.apix_a, out.backend, out.seconds
                );
                let mut g = e.lock().unwrap();
                g.classifier3d = Some(Arc::new(c3d));
                g.classifier = None;
                if g.features3d_cache.is_none() {
                    g.features3d_cache = Some(Arc::new(Mutex::new(crate::autoseg::features3d::Feature3dCache::new(512 * 1024 * 1024))));
                }
                return Ok(out);
            }

            let vals = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t };
            let mut slices = Vec::with_capacity(scrib.len());
            for (z, s) in &scrib {
                slices.push((vals.slice(*z)?, s.as_slice()));
            }
            let cfg = crate::classify::ForestConfig::default();
            let session = crate::model_store::Session::start(&img, "classifier", req.c, req.t, crate::trained_models::CLASSIFIER,
                serde_json::json!({"requested": req, "effective": {"config": cfg, "features": crate::classify::feature_names(), "sigmas": crate::classify::SIGMAS, "maxSamplesPerClass": crate::classify::MAX_PER_CLASS}, "trainingSlices": scrib.iter().map(|(z, _)| *z).collect::<Vec<_>>(), "trainingLabelsSha256": crate::model_store::training_labels_sha256(&scrib), "normalization": {"lo": req.lo, "hi": req.hi}}))?;
            let (c, backend) = crate::classify::on_device(|dev| crate::classify::train(dev, &slices, w, h, req.lo, req.hi, &cfg))?;
            let persistence = crate::trained_models::Persistence::from_result(crate::trained_models::save_classifier(&session, &c, backend));
            let out = ClassifierInfo {
                labels: c.labels.clone(),
                samples: c.samples,
                accuracy: c.forest.oob_accuracy,
                backend: backend.to_string(),
                seconds: started.elapsed().as_secs_f32(),
                persistence,
            };
            eprintln!("classifier: {} samples, {} labels, oob {:.3}, {} in {:.2} s", out.samples, out.labels.len(), out.accuracy, out.backend, out.seconds);
            let mut g = e.lock().unwrap();
            g.classifier = Some(Arc::new(c));
            g.classifier3d = None;
            Ok(out)
        })
        .await
    }
}

/// Classifies one slice. Reply: u32 width, u32 height, then u16 label per
/// pixel (little-endian), then one byte of confidence (0..255) per pixel.
#[tauri::command]
async fn classify_predict(state: State<'_, AppState>, req: ClassifyReq, z: usize) -> CmdResult<Response> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (state, req, z);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let e = labels_entry(&state, req.token)?;
        let img = current(&state, req.token)?;
        let bytes = blocking(move || {
            use crate::labels::Values;
            let (c3d_opt, fcache_opt, c2d_opt) = {
                let g = e.lock().unwrap();
                (g.classifier3d.clone(), g.features3d_cache.clone(), g.classifier.clone())
            };
            let info = img.info();
            let (w, h) = (info.width, info.height);
            let (labels, conf) = if let Some(c3d) = c3d_opt {
                let rc = load_or_cached_raw3d(&e, &img, req.c, req.t)?;
                if let Some(fcache) = fcache_opt {
                    let mut guard = fcache.lock().unwrap();
                    c3d.predict_roi(&rc.raw, rc.dims, rc.apix_a, Some(rc.norm), [0, 0, z], [w, h, 1], Some(&mut guard), rc.vol_gen)
                } else {
                    c3d.predict_roi(&rc.raw, rc.dims, rc.apix_a, Some(rc.norm), [0, 0, z], [w, h, 1], None, rc.vol_gen)
                }
            } else if let Some(c) = c2d_opt {
                let values = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t }.slice(z)?;
                let (res, _) = crate::classify::on_device(|dev| Ok(c.predict(dev, &values, w, h)))?;
                res
            } else {
                anyhow::bail!("还没有训练分类器");
            };
            let mut out = Vec::with_capacity(8 + labels.len() * 3);
            out.extend_from_slice(&(w as u32).to_le_bytes());
            out.extend_from_slice(&(h as u32).to_le_bytes());
            for v in &labels {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend(conf.iter().map(|p| (p.clamp(0.0, 1.0) * 255.0).round() as u8));
            Ok(out)
        })
        .await?;
        Ok(Response::new(bytes))
    }
}

/// Classifies slices `z0..z1` and writes the result into the label map as
/// one undo step, skipping pixels below `min_conf`; reports
/// `classify-apply` {done, total}.
#[tauri::command]
async fn classify_apply(app: AppHandle, req: ClassifyReq, z0: usize, z1: usize, guard: u16, min_conf: f32) -> CmdResult<LabelsState> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, req, z0, z1, guard, min_conf);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let state = app.state::<AppState>();
        let e = labels_entry(&state, req.token)?;
        let img = current(&state, req.token)?;
        let app2 = app.clone();
        crate::classify::CANCEL.store(false, Ordering::SeqCst);
        blocking(move || {
            use crate::labels::Values;
            let (c3d_opt, c2d_opt) = {
                let g = e.lock().unwrap();
                (g.classifier3d.clone(), g.classifier.clone())
            };
            let info = img.info();
            let (w, h) = (info.width, info.height);
            let z1 = z1.min(info.size_z);
            let total = z1.saturating_sub(z0);
            let mut out = Vec::with_capacity(total);

            if let Some(c3d) = c3d_opt {
                let rc = load_or_cached_raw3d(&e, &img, req.c, req.t)?;
                let plane = w * h;
                let slab_z = (2_500_000 / plane.max(1)).clamp(1, 16);
                let mut done = 0usize;
                let mut z = z0;
                while z < z1 {
                    if crate::classify::CANCEL.load(Ordering::SeqCst) {
                        anyhow::bail!("已取消");
                    }
                    let sz = slab_z.min(z1 - z);
                    let (mut labels, conf) = c3d.predict_roi(&rc.raw, rc.dims, rc.apix_a, Some(rc.norm), [0, 0, z], [w, h, sz], None, rc.vol_gen);
                    for (l, p) in labels.iter_mut().zip(&conf) {
                        if *p < min_conf {
                            *l = 0;
                        }
                    }
                    for dz in 0..sz {
                        let start = dz * plane;
                        out.push((z + dz, labels[start..start + plane].to_vec()));
                    }
                    done += sz;
                    let _ = app2.emit("classify-apply", serde_json::json!({ "done": done, "total": total }));
                    z += sz;
                }
            } else if let Some(c) = c2d_opt {
                let vals = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t };
                for (i, z) in (z0..z1).enumerate() {
                    if crate::classify::CANCEL.load(Ordering::SeqCst) {
                        anyhow::bail!("已取消");
                    }
                    let values = vals.slice(z)?;
                    let ((mut labels, conf), _) = crate::classify::on_device(|dev| Ok(c.predict(dev, &values, w, h)))?;
                    for (l, p) in labels.iter_mut().zip(&conf) {
                        if *p < min_conf {
                            *l = 0;
                        }
                    }
                    out.push((z, labels));
                    let _ = app2.emit("classify-apply", serde_json::json!({ "done": i + 1, "total": total }));
                }
            } else {
                anyhow::bail!("还没有训练分类器");
            }
            let mut e = e.lock().unwrap();
            let zs = e.labels.apply_classes(&out, guard);
            Ok(labels_state(&e, zs))
        })
        .await
    }
}

// ---------- Pro U-Net ----------

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct UnetInfo {
    labels: Vec<u16>,
    /// Labelled slices it was trained on.
    slices: usize,
    loss: f32,
    accuracy: f32,
    backend: String,
    seconds: f32,
    #[cfg(feature = "pro")]
    persistence: crate::trained_models::Persistence,
}

/// Trains a U-Net on the slices of the label map that hold labels;
/// reports `unet-train` {step, steps, loss}.
#[tauri::command]
async fn unet_train(app: AppHandle, req: ClassifyReq, steps: usize) -> CmdResult<UnetInfo> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, req, steps);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let state = app.state::<AppState>();
        let e = labels_entry(&state, req.token)?;
        let img = current(&state, req.token)?;
        let app2 = app.clone();
        crate::unet::CANCEL.store(false, Ordering::SeqCst);
        blocking(move || {
            use crate::labels::Values;
            let started = std::time::Instant::now();
            let labelled: Vec<(usize, Vec<u16>)> = {
                let e = e.lock().unwrap();
                e.labels.used_slices().into_iter().filter_map(|z| e.labels.slice(z).map(|v| (z, v.to_vec()))).collect()
            };
            if labelled.is_empty() {
                anyhow::bail!("先在几层上画出至少两种标签（比如物体和背景），再训练");
            }
            let info = img.info();
            let (w, h) = (info.width, info.height);
            let vals = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t };
            let mut slices = Vec::with_capacity(labelled.len());
            let training_zs: Vec<_> = labelled.iter().map(|(z, _)| *z).collect();
            let labels_digest = crate::model_store::training_labels_sha256(&labelled);
            for (z, l) in labelled {
                slices.push((vals.slice(z)?, l));
            }
            let cfg = crate::unet::TrainConfig { steps: steps.clamp(10, 20000), ..Default::default() };
            let session = crate::model_store::Session::start(&img, "unet", req.c, req.t, crate::trained_models::UNET,
                serde_json::json!({"requested": {"image": req, "steps": steps}, "effective": {"config": cfg, "patch": (cfg.patch.min(w).min(h) / crate::unet::ALIGN * crate::unet::ALIGN).max(crate::unet::ALIGN), "optimizer": "Adam", "learningRateSchedule": "cosine", "loss": "masked cross entropy"}, "trainingSlices": training_zs, "trainingLabelsSha256": labels_digest, "normalization": {"lo": req.lo, "hi": req.hi}}))?;
            let last_checkpoint = std::cell::Cell::new(None::<std::time::Instant>);
            // Every few seconds the network so far segments the preview
            // (`unet-live`); the earlier network comes back if it fails.
            let before = e.lock().unwrap().unet.clone();
            let trained = crate::classify::on_device(|dev| {
                crate::unet::train_live(
                    dev,
                    &slices,
                    w,
                    h,
                    req.lo,
                    req.hi,
                    &cfg,
                    |step, steps, loss| {
                        let _ = app2.emit("unet-train", serde_json::json!({ "step": step, "steps": steps, "loss": loss }));
                    },
                    &mut |t, step| {
                        if last_checkpoint.get().is_none_or(|at| at.elapsed().as_secs() >= 30) {
                            let p = crate::trained_models::Persistence::from_result(crate::trained_models::save_unet(&session, &t, false, serde_json::json!({"step": step, "totalSteps": cfg.steps}), &format!("{dev:?}")));
                            checkpoint_event(&app2, req.token, "unet", req.c, req.t, &p);
                            last_checkpoint.set(Some(std::time::Instant::now()));
                        }
                        e.lock().unwrap().unet = Some(Arc::new(t));
                        let _ = app2.emit("unet-live", ());
                    },
                )
            });
            let (t, backend) = match trained {
                Ok(r) => r,
                Err(err) => {
                    e.lock().unwrap().unet = before;
                    let _ = session.clear_partial();
                    return Err(err);
                }
            };
            let persistence = crate::trained_models::Persistence::from_result(crate::trained_models::save_unet(&session, &t, true, serde_json::json!({"step": cfg.steps, "totalSteps": cfg.steps}), backend));
            let out = UnetInfo {
                labels: t.labels.clone(),
                slices: slices.len(),
                loss: t.loss,
                accuracy: t.accuracy,
                backend: backend.to_string(),
                seconds: started.elapsed().as_secs_f32(),
                persistence,
            };
            eprintln!("unet: {} slices, {} labels, loss {:.3}, acc {:.3}, {} in {:.1} s", out.slices, out.labels.len(), out.loss, out.accuracy, out.backend, out.seconds);
            e.lock().unwrap().unet = Some(Arc::new(t));
            Ok(out)
        })
        .await
    }
}

/// Like `classify_predict`, with the trained U-Net.
#[tauri::command]
async fn unet_predict(state: State<'_, AppState>, req: ClassifyReq, z: usize) -> CmdResult<Response> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (state, req, z);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let e = labels_entry(&state, req.token)?;
        let img = current(&state, req.token)?;
        let bytes = blocking(move || {
            use crate::labels::Values;
            let Some(t) = e.lock().unwrap().unet.clone() else { anyhow::bail!("还没有训练 U-Net") };
            let info = img.info();
            let (w, h) = (info.width, info.height);
            let values = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t }.slice(z)?;
            let ((labels, conf), _) = crate::classify::on_device(|dev| Ok(t.predict(dev, &values, w, h)))?;
            let mut out = Vec::with_capacity(8 + labels.len() * 3);
            out.extend_from_slice(&(w as u32).to_le_bytes());
            out.extend_from_slice(&(h as u32).to_le_bytes());
            for v in &labels {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend(conf.iter().map(|p| (p.clamp(0.0, 1.0) * 255.0).round() as u8));
            Ok(out)
        })
        .await?;
        Ok(Response::new(bytes))
    }
}

/// Labels slices `z0..z1` with the U-Net as one undo step; with
/// `only_empty`, slices that already hold labels are left alone. Reports
/// `unet-apply` {done, total}.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn unet_apply(app: AppHandle, req: ClassifyReq, z0: usize, z1: usize, guard: u16, min_conf: f32, only_empty: bool) -> CmdResult<LabelsState> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, req, z0, z1, guard, min_conf, only_empty);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let state = app.state::<AppState>();
        let e = labels_entry(&state, req.token)?;
        let img = current(&state, req.token)?;
        let app2 = app.clone();
        crate::unet::CANCEL.store(false, Ordering::SeqCst);
        blocking(move || {
            use crate::labels::Values;
            let (t, skip) = {
                let e = e.lock().unwrap();
                let Some(t) = e.unet.clone() else { anyhow::bail!("还没有训练 U-Net") };
                let skip: HashSet<usize> = if only_empty { e.labels.used_slices().into_iter().collect() } else { HashSet::new() };
                (t, skip)
            };
            let info = img.info();
            let (w, h) = (info.width, info.height);
            let zs: Vec<usize> = (z0..z1.min(info.size_z)).filter(|z| !skip.contains(z)).collect();
            let vals = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t };
            let mut out = Vec::with_capacity(zs.len());
            for (i, &z) in zs.iter().enumerate() {
                if crate::unet::CANCEL.load(Ordering::SeqCst) {
                    anyhow::bail!("已取消");
                }
                let values = vals.slice(z)?;
                let ((mut labels, conf), _) = crate::classify::on_device(|dev| Ok(t.predict(dev, &values, w, h)))?;
                for (l, p) in labels.iter_mut().zip(&conf) {
                    if *p < min_conf {
                        *l = 0;
                    }
                }
                out.push((z, labels));
                let _ = app2.emit("unet-apply", serde_json::json!({ "done": i + 1, "total": zs.len() }));
            }
            let mut e = e.lock().unwrap();
            let zs = e.labels.apply_classes(&out, guard);
            Ok(labels_state(&e, zs))
        })
        .await
    }
}

#[tauri::command]
fn unet_cancel() {
    #[cfg(feature = "pro")]
    crate::unet::CANCEL.store(true, Ordering::SeqCst);
}

// ---------- Pro membrane segmentation (membrane/) ----------

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MembraneStatus {
    available: bool,
    /// The model file the user picked, while it is there.
    model: Option<String>,
    /// Where to download the MemBrain-seg models.
    page: &'static str,
}

#[tauri::command]
fn membrane_status() -> MembraneStatus {
    #[cfg(feature = "pro")]
    {
        MembraneStatus { available: true, model: crate::membrane::model_path().map(|p| p.to_string_lossy().into_owned()), page: crate::membrane::MODEL_PAGE }
    }
    #[cfg(not(feature = "pro"))]
    MembraneStatus { available: false, model: None, page: "" }
}

/// Asks for the MemBrain-seg checkpoint the user downloaded, checks that it
/// loads and remembers it. `None` when the user cancels.
#[tauri::command]
async fn membrane_choose(app: AppHandle) -> CmdResult<Option<String>> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = app;
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        use tauri_plugin_dialog::DialogExt;
        let picked = app.dialog().file().set_title("选择 MemBrain-seg 模型（.ckpt）").add_filter("MemBrain-seg 模型", &["ckpt", "safetensors"]).blocking_pick_file().and_then(|f| f.into_path().ok());
        let Some(path) = picked else { return Ok(None) };
        blocking(move || {
            crate::classify::on_device(|dev| crate::membrane::choose(&path, dev))?;
            Ok(Some(path.to_string_lossy().into_owned()))
        })
        .await
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MembraneResult {
    #[serde(flatten)]
    labels: LabelsState,
    label: u16,
    components: usize,
    voxels: usize,
    pixel_a: f64,
    copies: usize,
    backend: String,
    seconds: f32,
    /// Vesicles found among the membranes (written as "囊泡").
    #[cfg(feature = "pro")]
    vesicles: Vec<crate::membrane::vesicles::Vesicle>,
    /// Lengths of the microtubules found (written as "微管"), nm.
    microtubules: Vec<f32>,
}

/// Segments the membranes of the open tomogram (channel `c`, time `t`) and
/// writes them into its label map as the material "膜" (one undo step);
/// reports `membrane-progress` {stage, done, total}.
#[tauri::command]
async fn membrane_segment(app: AppHandle, token: u64, c: usize, t: usize, guard: u16) -> CmdResult<MembraneResult> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, token, c, t, guard);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let state = app.state::<AppState>();
        let e = labels_entry(&state, token)?;
        let img = current(&state, token)?;
        let app2 = app.clone();
        crate::membrane::CANCEL.store(false, Ordering::SeqCst);
        blocking(move || {
            use crate::labels::Values;
            let started = std::time::Instant::now();
            let path = crate::membrane::model_path().ok_or_else(|| anyhow::anyhow!("先选择 MemBrain-seg 模型文件"))?;
            let info = img.info();
            let n = [info.width, info.height, info.size_z];
            if n[2] < 8 {
                anyhow::bail!("膜分割需要三维断层（至少 8 层）");
            }
            let pixel_a = crate::tomo::output::pixel_a(&img);
            if (pixel_a - 1.0).abs() < 1e-6 {
                anyhow::bail!("文件里没有像素大小，无法换算到 10 Å 体素；请在图像信息里设好像素大小");
            }
            let emit = |stage: &str, done: usize, total: usize| {
                let _ = app2.emit("membrane-progress", serde_json::json!({ "stage": stage, "done": done, "total": total }));
            };
            let vals = crate::labels::ChannelValues { img: img.clone(), c, t };
            let mut v = Vec::with_capacity(n[0] * n[1] * n[2]);
            for z in 0..n[2] {
                if crate::membrane::CANCEL.load(Ordering::SeqCst) {
                    anyhow::bail!("已取消");
                }
                v.extend(vals.slice(z)?);
                if z % 16 == 0 {
                    emit("read", z, n[2]);
                }
            }
            // Drawn in the viewer while the network runs (`live_slice`).
            struct Live;
            impl Drop for Live {
                fn drop(&mut self) {
                    crate::live::stop();
                }
            }
            let _live = Live;
            let rgba = |c: [u8; 3]| [c[0], c[1], c[2], 255];
            crate::live::start(
                token,
                n,
                crate::membrane::grid_at(n, pixel_a as f32),
                vec![[0; 4], rgba(crate::membrane::COLOR), rgba(crate::membrane::VESICLE_COLOR), rgba(crate::membrane::TUBE_COLOR)],
            );
            let (seg, backend) = crate::classify::on_device(|dev| {
                let net = crate::membrane::load(&path, dev)?;
                crate::membrane::segment(dev, &net, &v, n, pixel_a as f32, crate::membrane::Pass::Official, &mut |p| emit("net", p.done, p.total))
            })?;
            emit("tubes", 0, 1);
            let fils = crate::filaments::find(&v, n, pixel_a as f32);
            let tubes = crate::filaments::mask(&fils, n, pixel_a as f32);
            crate::live::with(|m| {
                m.busy = None;
                m.paint_full(&tubes, 3);
            });
            emit("tubes", 1, 1);
            drop(v);
            let mut e = e.lock().unwrap();
            let (zs, label, vesicles) = crate::membrane::apply(&mut e.labels, &seg.mask, Some(&tubes), n, pixel_a as f32, guard);
            let voxels = seg.mask.iter().filter(|&&b| b).count();
            eprintln!("membrane: {} components, {voxels} voxels, {} copies, {backend}, {:.1} s", seg.components, seg.stats.copies, started.elapsed().as_secs_f32());
            if let Some(note) = &seg.stats.cut_short {
                eprintln!("membrane: {note}");
            }
            Ok(MembraneResult {
                labels: labels_state(&e, zs),
                label,
                components: seg.components,
                voxels,
                pixel_a,
                copies: seg.stats.copies,
                backend: backend.to_string(),
                seconds: started.elapsed().as_secs_f32(),
                vesicles,
                microtubules: fils.iter().map(|f| f.length).collect(),
            })
        })
        .await
    }
}

/// What the running Pro job has found so far on slice `z` of image
/// `token`, as `live::slice` lays it out (empty when nothing runs).
#[tauri::command]
fn live_slice(token: u64, z: usize) -> Response {
    #[cfg(feature = "pro")]
    let bytes = crate::live::slice(token, z).unwrap_or_default();
    #[cfg(not(feature = "pro"))]
    let bytes = {
        let _ = (token, z);
        Vec::new()
    };
    Response::new(bytes)
}

/// The picture the running cryo-ET step shows (`live::picture`; empty when
/// there is none).
#[tauri::command]
fn live_picture() -> Response {
    #[cfg(feature = "pro")]
    let bytes = crate::live::picture().unwrap_or_default();
    #[cfg(not(feature = "pro"))]
    let bytes = Vec::new();
    Response::new(bytes)
}

/// Forgets the picture of an earlier step.
#[tauri::command]
fn live_clear() {
    #[cfg(feature = "pro")]
    {
        *crate::live::PICTURE.lock().unwrap() = None;
    }
}

#[tauri::command]
fn membrane_cancel() {
    #[cfg(feature = "pro")]
    crate::membrane::CANCEL.store(true, Ordering::SeqCst);
}

#[tauri::command]
fn classify_cancel() {
    #[cfg(feature = "pro")]
    crate::classify::CANCEL.store(true, Ordering::SeqCst);
}

#[tauri::command]
async fn render_view(state: State<'_, AppState>, req: render::RenderReq) -> CmdResult<Response> {
    let img = current(&state, req.token)?;
    let plane = req.plane.clone();
    if plane == "xz" || plane == "yz" {
        let bytes = blocking(move || crate::ortho::render_plane(&img, &plane, &req)).await?;
        return Ok(Response::new(bytes));
    }
    img.set_focus(img.info().locate(0, req.z, req.t).0);
    let bytes = blocking(move || render::render(&img, &req)).await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn pixel_values(
    state: State<'_, AppState>,
    token: u64,
    z: usize,
    t: usize,
    x: usize,
    y: usize,
) -> CmdResult<Vec<f64>> {
    let img = current(&state, token)?;
    // Only answer from cache; never block the UI on a decode for a tooltip.
    let (page, _) = img.info().locate(0, z, t);
    if img.cached(page).is_none() {
        return Ok(vec![]);
    }
    blocking(move || render::pixel_values(&img, z, t, x, y)).await
}

#[derive(Serialize)]
struct FigureEntry {
    /// Path to the sibling `.figure.json` sidecar describing this render.
    spec: String,
    /// Style preset name when recorded (`goodsell`, `studio`, `glass`, `clean`, `flat`).
    #[serde(skip_serializing_if = "Option::is_none")]
    preset: Option<String>,
    /// Whether this figure is a 3-panel Goodsell orthogonal panorama.
    panorama: bool,
    /// Source volume path recorded in `.figure.json`, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
}

#[derive(Serialize)]
struct Folder {
    files: Vec<String>,
    sizes: Vec<u64>,
    index: Option<usize>,
    /// Z stacks an acquisition project file makes of this folder's slices.
    stacks: Vec<StackEntry>,
    /// Pro, inside a cryo-ET project: the step group of each file
    /// (`raw|motion|aligned|tomograms|clean|sta`), parallel to `files`.
    #[serde(skip_serializing_if = "Option::is_none")]
    steps: Option<Vec<String>>,
    /// The project folder `files` come from (set with `steps`).
    #[serde(skip_serializing_if = "Option::is_none")]
    root: Option<String>,
    /// The images inside files that hold several (a Leica LIF project, ND2
    /// positions…), so the side panel lists each one.
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    series: HashMap<String, Vec<SeriesEntry>>,
    /// Rendered 3D publication figures (`*.png` paired with `*.png.figure.json`)
    /// so the side panel promotes them into a dedicated preview list at the top.
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    figures: HashMap<String, FigureEntry>,
}

/// Detects rendered 3D figures in `files` by checking for a sibling `<path>.figure.json` sidecar.
fn folder_figures(files: &[String]) -> HashMap<String, FigureEntry> {
    let mut out = HashMap::new();
    for f in files {
        let ext = Path::new(f).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "tif" | "tiff") {
            continue;
        }
        let spec_path = format!("{f}.figure.json");
        let sp = Path::new(&spec_path);
        if !sp.is_file() {
            continue;
        }
        let mut preset = None;
        let mut panorama = f.to_ascii_lowercase().contains("panorama");
        let mut source = None;
        if let Ok(meta) = std::fs::metadata(sp) {
            if meta.len() <= 2 * 1024 * 1024 {
                if let Ok(text) = std::fs::read_to_string(sp) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                        preset = v.pointer("/style/preset").and_then(|x| x.as_str()).map(|s| s.to_string());
                        if let Some(m) = v.pointer("/layout/mode").and_then(|x| x.as_str()) {
                            panorama = m.eq_ignore_ascii_case("panorama");
                        } else if let Some(b) = v.get("panorama").and_then(|x| x.as_bool()) {
                            panorama = b;
                        }
                        source = v.pointer("/source/path").and_then(|x| x.as_str()).map(|s| s.to_string());
                    }
                }
            }
        }
        out.insert(f.clone(), FigureEntry { spec: spec_path, preset, panorama, source });
    }
    out
}

/// Files of the folder that hold several images, with their images. Only
/// files a plugin opens (vendor containers) are looked into, and at most a
/// few dozen, so listing a folder stays quick.
fn folder_series(files: &[String]) -> HashMap<String, Vec<SeriesEntry>> {
    use rayon::prelude::*;
    let reg = plugins::registry::Registry::global();
    let containers: Vec<&String> = files
        .iter()
        .filter(|f| {
            let ext = Path::new(f).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            !formats::CORE_EXTENSIONS.contains(&ext.as_str()) && reg.opens(&ext)
        })
        .take(64)
        .collect();
    containers
        .par_iter()
        .filter_map(|f| {
            let path = Path::new(f.as_str());
            let src = formats::open_pixels_with(path, 0, reg).ok()?.0;
            let s = src.info().series.clone();
            if s.len() < 2 {
                return None;
            }
            // Images whose data a cut-short container lacks open from the
            // TIFF exported from them, when the plugin knows it.
            let exports = match reg.stack(path, 0, None) {
                Some(Ok(plan)) if plan.series_files.len() == s.len() => plan.series_files,
                _ => vec![],
            };
            let entries = s
                .into_iter()
                .enumerate()
                .map(|(i, info)| {
                    let export = exports.get(i).filter(|e| e.len() == 1).and_then(|e| e.first());
                    // Image 0 opened above; the others are tried only when an export exists.
                    let fallback = export
                        .filter(|_| i > 0 && formats::open_pixels_with(path, i, reg).is_err())
                        .map(|p| p.to_string_lossy().into_owned());
                    SeriesEntry { name: info.name, detail: info.detail, fallback }
                })
                .collect();
            Some(((*f).clone(), entries))
        })
        .collect()
}

/// One image of a multi-image file, for the side panel.
#[derive(Serialize)]
struct SeriesEntry {
    name: String,
    detail: String,
    /// The TIFF exported from this image, opened instead when the file
    /// itself lacks the image's data (a project cut short).
    #[serde(skip_serializing_if = "Option::is_none")]
    fallback: Option<String>,
}

#[derive(Serialize)]
struct StackEntry {
    /// What to open: the project file, or this folder when the project
    /// file is in a folder above it.
    path: String,
    name: String,
    slices: usize,
}

/// The stack a plugin reads from a project file for the slices in `dir`.
fn folder_stacks(dir: &Path) -> Vec<StackEntry> {
    let reg = plugins::registry::Registry::global();
    // A container to open instead (a Leica LIF) is offered by
    // `folder_companion` rather than listed as a stack.
    let Some(plan) = formats::sequence::Sequence::plan_for_dir(dir, 0, reg).filter(|p| p.open.is_none()) else { return vec![] };
    let here = plan.config.parent() == Some(dir);
    let path = if here { plan.config.clone() } else { dir.to_path_buf() };
    let name = plan.format.clone().unwrap_or_else(|| "堆叠".into());
    vec![StackEntry { path: path.to_string_lossy().into_owned(), name, slices: plan.files.len() }]
}

/// The plugin a file that failed to open needs (install, update, switch
/// on), for the one-click install button.
#[tauri::command]
async fn plugin_for_file(path: String) -> CmdResult<Option<plugins::registry::Companion>> {
    blocking(move || Ok(plugins::registry::Registry::global().missing_plugin(Path::new(&path)))).await
}

/// What the folder of the opened image adds to it: the acquisition it
/// belongs to (a Leica project beside its exported TIFFs), or the plugin
/// that would read that acquisition. Run after the image is shown.
#[tauri::command]
async fn folder_companion(path: String) -> CmdResult<Option<plugins::registry::Companion>> {
    blocking(move || Ok(plugins::registry::Registry::global().companion(Path::new(&path)))).await
}

/// One level of the local project browser. Only metadata is read here.
#[cfg(feature = "pro")]
#[derive(Serialize)]
struct DirectoryEntry {
    name: String,
    path: String,
    directory: bool,
    supported: bool,
    size: u64,
}

#[cfg(feature = "pro")]
#[derive(Serialize)]
struct DirectoryListing {
    parent: Option<String>,
    entries: Vec<DirectoryEntry>,
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn list_directory(path: String) -> CmdResult<DirectoryListing> {
    blocking(move || {
        let dir = Path::new(&path);
        let parent = dir.parent().map(|p| p.to_string_lossy().into_owned());
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let path = entry.path();
            // Follow directory symlinks on an explicit visit. Ignore vanished
            // entries and broken links without losing the whole listing.
            let Ok(meta) = std::fs::metadata(&path) else { continue };
            if !meta.is_dir() && !meta.is_file() {
                continue;
            }
            entries.push(DirectoryEntry {
                name,
                directory: meta.is_dir(),
                supported: meta.is_file() && formats::is_supported(&path) && !crate::labels::is_labels_file(&path),
                size: if meta.is_file() { meta.len() } else { 0 },
                path: path.to_string_lossy().into_owned(),
            });
        }
        entries.sort_by(|a, b| b.directory.cmp(&a.directory).then_with(|| natural_cmp(&a.name, &b.name)));
        Ok(DirectoryListing { parent, entries })
    }).await
}

#[tauri::command]
async fn list_folder(path: String) -> CmdResult<Folder> {
    blocking(move || {
        let p = PathBuf::from(&path);
        let dir = if p.is_dir() { p.clone() } else { p.parent().map(Path::to_path_buf).unwrap_or_default() };
        #[cfg(feature = "pro")]
        if !p.is_dir() {
            if let Some(root) = crate::project_dirs::listing_root(&dir) {
                let listed = crate::project_dirs::list_project(
                    &root,
                    // Label maps are listed too, in a group of their own.
                    formats::is_supported,
                    natural_cmp,
                );
                let index = listed.iter().position(|(f, _)| Path::new(f) == p);
                let sizes = listed.iter().map(|(f, _)| std::fs::metadata(f).map(|m| m.len()).unwrap_or(0)).collect();
                let steps = listed.iter().map(|(_, g)| g.to_string()).collect();
                let files: Vec<String> = listed.into_iter().map(|(f, _)| f).collect();
                let figures = folder_figures(&files);
                let root: PathBuf = root.components().collect();
                return Ok(Folder { files, sizes, index, stacks: vec![], steps: Some(steps), root: Some(root.to_string_lossy().into_owned()), series: HashMap::new(), figures });
            }
        }
        let mut files: Vec<String> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_file() && formats::is_supported(p) && !crate::labels::is_labels_file(p))
            .filter(|p| !p.file_name().map(|n| n.to_string_lossy().starts_with("._")).unwrap_or(false))
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        files.sort_by(|a, b| natural_cmp(a, b));
        let index = files.iter().position(|f| Path::new(f) == p);
        let sizes = files.iter().map(|f| std::fs::metadata(f).map(|m| m.len()).unwrap_or(0)).collect();
        let dir: PathBuf = dir.components().collect();
        let series = folder_series(&files);
        let figures = folder_figures(&files);
        Ok(Folder { files, sizes, index, stacks: folder_stacks(&dir), steps: None, root: None, series, figures })
    })
    .await
}

#[tauri::command]
async fn thumbnail(state: State<'_, AppState>, path: String, size: usize, series: Option<usize>) -> CmdResult<Response> {
    let series = series.unwrap_or(0);
    let mtime = std::fs::metadata(&path)
        .and_then(|m| m.modified())
        .map(|t| format!("{t:?}"))
        .unwrap_or_default();
    let key = format!("{path}|{mtime}|{size}|{series}");
    if let Some(t) = state.thumbs.lock().unwrap().get(&key) {
        return Ok(Response::new(t.as_ref().clone()));
    }
    // Reuse the decoded pages when the thumbnail is for the open file.
    let open = state.current.lock().unwrap().values().find(|i| i.info().path == path && i.info().series_index == series).cloned();
    let bytes = blocking(move || {
        image::bg_pool().install(|| {
            let img = match open {
                Some(i) => i,
                None if series > 0 => {
                    OpenImage::new(0, formats::open_pixels_with(Path::new(&path), series, plugins::registry::Registry::global())?.0, usize::MAX)
                }
                None => OpenImage::new(0, formats::open_pixels(Path::new(&path))?, usize::MAX),
            };
            render::thumbnail(&img, size)
        })
    })
    .await?;
    let bytes = Arc::new(bytes);
    let mut thumbs = state.thumbs.lock().unwrap();
    if thumbs.len() > 2000 {
        thumbs.clear();
    }
    thumbs.insert(key, bytes.clone());
    Ok(Response::new(bytes.as_ref().clone()))
}

#[tauri::command]
async fn pick_file(app: AppHandle) -> Option<String> {
    // Android: the system picker hands out content:// links; the Kotlin side
    // turns them into paths the readers can open and map.
    #[cfg(target_os = "android")]
    {
        android::pick_file(&app)
    }
    #[cfg(not(target_os = "android"))]
    {
    use tauri_plugin_dialog::DialogExt;
    let mut exts = formats::extensions();
    if cfg!(feature = "pro") { exts.push("tmvmerge".into()); }
    let exts: Vec<&str> = exts.iter().map(String::as_str).collect();
    app.dialog()
        .file()
        .add_filter("TIFF / MRC", &exts)
        .blocking_pick_file()
        .and_then(|f| f.into_path().ok())
        .map(|p| p.to_string_lossy().into_owned())
    }
}

#[derive(Serialize)]
struct Histogram {
    bins: Vec<u32>,
    min: f32,
    max: f32,
}

#[tauri::command]
async fn histogram(state: State<'_, AppState>, token: u64, z: usize, t: usize, c: usize) -> CmdResult<Histogram> {
    let img = current(&state, token)?;
    blocking(move || {
        let (page, sample) = img.info().locate(c, z, t);
        let planes = img.page(page)?;
        let st = img.stats(page, sample, &planes);
        Ok(Histogram { bins: st.bins(256), min: st.min, max: st.max })
    })
    .await
}

/// Mean spectrum of a region; see `spectrum::values`.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn spectrum_values(
    state: State<'_, AppState>,
    token: u64,
    axis: String,
    c: usize,
    z: usize,
    t: usize,
    region: [f64; 4],
) -> CmdResult<Vec<f64>> {
    let img = current(&state, token)?;
    blocking(move || spectrum::values(&img, &axis, c, z, t, region)).await
}

/// Power spectrum of a region of one slice (or averaged across the Z stack
/// when `stack_avg` is true); see `fft::power_spectrum_stack`.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn power_spectrum(
    state: State<'_, AppState>,
    token: u64,
    z: usize,
    t: usize,
    c: usize,
    region: [f64; 4],
    n: usize,
    stack_avg: Option<bool>,
) -> CmdResult<Response> {
    let img = current(&state, token)?;
    let avg = stack_avg.unwrap_or(false);
    let bytes = blocking(move || fft::power_spectrum_stack(&img, c, z, t, region, n, avg)).await?;
    Ok(Response::new(bytes))
}

/// CTF fit (Pro) on the power spectrum of a region; see `ctf::fit_region`.
#[tauri::command]
async fn ctf_fit(app: AppHandle, state: State<'_, AppState>, req: crate::ctf::FitReq, compute_id: Option<String>) -> CmdResult<crate::ctf::Fit> {
    let img = current(&state, req.token)?;
    local_compute(app.clone(), compute_id, move || crate::ctf::fit_region(&img, &req)).await
}

/// CTF fit (Pro) on the same region of every slice (tilt series, stack);
/// reports `ctf-stack` {done, total}.
#[tauri::command]
async fn ctf_fit_stack(app: AppHandle, req: crate::ctf::StackReq, compute_id: Option<String>) -> CmdResult<crate::ctf::StackFit> {
    let img = current(&app.state::<AppState>(), req.token)?;
    local_compute(app.clone(), compute_id, move || {
        let progress = |done, total| {
            let _ = app.emit("ctf-stack", serde_json::json!({ "done": done, "total": total }));
        };
        crate::ctf::fit_stack(&img, &req, &progress)
    })
    .await
}

#[tauri::command]
fn ctf_cancel() {
    crate::ctf::CANCEL.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Drift / motion correction (Pro): shifts of every slice; reports
/// `align-progress` {done, total}.
#[tauri::command]
async fn align_estimate(app: AppHandle, req: crate::align::AlignReq, compute_id: Option<String>) -> CmdResult<crate::align::Aligned> {
    #[cfg(feature = "pro")] let job=MotionJob::begin(false)?;
    let img = current(&app.state::<AppState>(), req.token)?;
    local_compute(app.clone(), compute_id, move || {
        let progress = |done, total| {
            let _ = app.emit("align-progress", serde_json::json!({ "done": done, "total": total }));
        };
        #[cfg(feature = "pro")] let _job=job;
        crate::align::estimate(&img, &req, &progress)
    })
    .await
}

/// Beam-induced movie correction, sharing the global movie solver.
#[cfg(feature = "pro")]
#[tauri::command]
async fn motion_run(app: AppHandle, req: crate::motion::RunReq, compute_id: Option<String>) -> CmdResult<crate::motion::MotionResult> {
    let img = {
        let state=app.state::<AppState>();
        if !state.save_paths.allowed(&req.output) {return Err("输出路径必须由保存对话框选择".into());}
        req.token.map(|token|current(&state,token)).transpose()?
    };
    let job=MotionJob::begin(true)?;
    local_compute(app.clone(), compute_id, move || {let _job=job;crate::motion::run(&req,img,&|stage,done,total|{let _=app.emit("motion-progress",serde_json::json!({"stage":stage,"done":done,"total":total}));})}).await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn motion_series(app: AppHandle, req: crate::motion::series::SeriesReq, compute_id: Option<String>) -> CmdResult<crate::motion::series::SeriesResult> {
    if !app.state::<AppState>().save_paths.allowed(&req.output) {return Err("输出路径必须由保存对话框选择".into());}
    let job=MotionJob::begin(true)?;
    local_compute(app.clone(), compute_id, move || {let _job=job;crate::motion::series::run(&req,&|stage,done,total|{let _=app.emit("motion-progress",serde_json::json!({"stage":stage,"done":done,"total":total}));})}).await
}

#[cfg(feature = "pro")]
#[tauri::command]
fn motion_cancel() {if MOTION_RUNNING.load(Ordering::SeqCst){crate::motion::cancel();}}

#[cfg(feature = "pro")]
#[tauri::command]
async fn motion_pick(app:AppHandle,dir:String,kind:String)->Option<String> {
    use tauri_plugin_dialog::DialogExt;
    let exts=match kind.as_str(){"mdoc"=>vec!["mdoc"],"gain"=>vec!["mrc","mrcs","tif","tiff"],_=>vec!["eer","mrc","mrcs","tif","tiff"]};
    app.dialog().file().set_directory(dir).add_filter("Cryo-ET",&exts).blocking_pick_file().and_then(|f|f.into_path().ok()).map(|p|p.to_string_lossy().into_owned())
}

#[cfg(feature = "pro")]
static MOTION_ALIGN_BUSY:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "pro")]
static MOTION_RUNNING:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "pro")]
struct MotionJob;
#[cfg(feature = "pro")]
impl MotionJob {
    fn begin(motion:bool)->CmdResult<Self> {
        MOTION_ALIGN_BUSY.compare_exchange(false,true,Ordering::SeqCst,Ordering::SeqCst).map_err(|_|"电影/漂移校正正在运行".to_string())?;
        MOTION_RUNNING.store(motion,Ordering::SeqCst);
        if motion {crate::motion::begin();}Ok(Self)
    }
}
#[cfg(feature = "pro")]
impl Drop for MotionJob {fn drop(&mut self){MOTION_RUNNING.store(false,Ordering::SeqCst);MOTION_ALIGN_BUSY.store(false,Ordering::SeqCst);}}

/// Tomography commands exist only in Pro builds.

/// The Cryo-ET dataset of a tilt series (`tomo::dataset`): read from
/// beside the stack, or started from its metadata. The workspace keeps
/// working on it by path while other files (its tomograms) are open.
#[cfg(feature = "pro")]
fn tomo_open(stack: &str) -> anyhow::Result<(Arc<OpenImage>, crate::tomo::dataset::Dataset)> {
    let img = crate::tomo::pipeline::open(stack)?;
    let info = img.info();
    let px = info.pixel_size.is_some().then(|| crate::align::pixel_a(info));
    let d = crate::tomo::dataset::Dataset::open(&info.path, info.size_z, px)?;
    Ok((img, d))
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_dataset(stack: String) -> CmdResult<crate::tomo::dataset::Dataset> {
    blocking(move || Ok(tomo_open(&stack)?.1)).await
}

/// Saves edits made in the workspace (angles, optics).
#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_dataset_save(dataset: crate::tomo::dataset::Dataset) -> CmdResult<()> {
    blocking(move || {
        let (_, mut d) = tomo_open(&dataset.stack)?;
        if dataset.angles.len() != d.angles.len() && !d.angles.is_empty() {
            anyhow::bail!("倾转角数与叠层不一致");
        }
        d.angles = dataset.angles;
        d.optics = dataset.optics;
        d.axis_hint = dataset.axis_hint;
        d.save()
    }).await
}

#[cfg(feature = "pro")]
fn tomo_emit(app: &AppHandle) -> impl Fn(&str, usize, usize) + Sync + '_ {
    move |stage, done, total| { let _ = app.emit("tomo-progress", serde_json::json!({"stage":stage,"done":done,"total":total})); }
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_align(app: AppHandle, stack: String, req: crate::tomo::AlignReq, compute_id: Option<String>) -> CmdResult<crate::tomo::dataset::Dataset> {
    let _job = TomoJob::begin()?;
    local_compute(app.clone(), compute_id, move || {
        let _job = _job;
        let (img, mut d) = tomo_open(&stack)?;
        let emit = tomo_emit(&app);
        let mut req = req;
        if req.angles.is_empty() && req.start.is_none() {
            req.angles = d.angles.clone();
        }
        if req.axis.is_none() && req.previous.is_none() {
            req.axis = d.axis_hint;
        }
        // Tracking runs once per starting axis and patch configuration, each
        // counting views from the start: number the rounds.
        let round = std::sync::atomic::AtomicUsize::new(0);
        let last = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let mut a = crate::tomo::align(&img, &req, &|done, total| {
            use std::sync::atomic::Ordering::Relaxed;
            if done < last.swap(done, Relaxed) { round.fetch_add(1, Relaxed); }
            emit(&format!("倾转对齐 · 第 {} 轮跟踪", round.load(Relaxed)), done, total)
        })?;
        // When High-Precision 3D refinement is enabled (now default ON), run the same
        // 1D-LOO + BA 3D deformation + holdout-gated Tier-3A refinement as `tomo::auto::run`!
        if req.high_precision {
            let px = d.optics.pixel_a.unwrap_or_else(|| crate::tomo::output::pixel_a(&img));
            let info = img.info();
            let ref_bin = crate::tomo::auto::output_bin(info.width, info.height, px, 9.0).max(4);
            let ref_depth = 128usize;
            let ref_zoff = 0.0f64;
            let ctf_ref = d.ctf.as_ref().map(|c| (c, &d.optics, px));
            let mut refined_al = a.clone();
            if let Ok(r) = crate::tomo::refine::refine_with_ctf(
                &img,
                &mut refined_al,
                ctf_ref,
                &d.pre_exposure,
                ref_bin,
                ref_depth,
                ref_zoff,
                2,
                true,
                &|s, i, n| emit(&format!("高精对齐 · {s}"), i, n),
            ) {
                if !r.rounds.is_empty() || r.deform_accepted {
                    a = refined_al;
                }
            }
            if let Some((dev, _)) = crate::ctf_gpu::device() {
                let mut neural_al = a.clone();
                let ncfg = crate::tomo::neural::Config {
                    mode: crate::tomo::neural::Mode::DiffHalfNcc,
                    bin: ref_bin,
                    thickness: ref_depth,
                    z_offset: ref_zoff,
                    cube: 32,
                    patches: 16,
                    lbfgs_iters: 20,
                    fit_deform: true,
                    iterative_anchoring: false,
                    deform_reg: 0.002,
                    require_holdout_gate: true,
                    ..Default::default()
                };
                if let Ok(Ok(nr)) = crate::ctf_gpu::guarded(|| {
                    crate::tomo::neural::align_neural(
                        dev,
                        &img,
                        &mut neural_al,
                        ctf_ref,
                        &d.pre_exposure,
                        &ncfg,
                        &|s, i, n| emit(&format!("高精对齐 · {s}"), i, n),
                    )
                }) {
                    if nr.accepted {
                        if let Some((res, per_view)) = crate::tomo::deform::track_reprojection_residual(&neural_al) {
                            if res < neural_al.residual && per_view.len() == neural_al.views.len() {
                                neural_al.residual = res;
                                neural_al.quality = crate::tomo::quality(res).into();
                                for (v, r) in neural_al.views.iter_mut().zip(per_view) {
                                    if !v.excluded {
                                        v.residual = r;
                                    }
                                }
                            }
                        }
                        a = neural_al;
                    }
                }
            }
        }
        let mut angles = vec![0.0; a.views.len()];
        for v in &a.views { angles[v.file_index] = v.angle; }
        d.angles = angles;
        d.alignment = Some(a);
        d.save()?;
        Ok(d)
    }).await
}

#[cfg(feature = "pro")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct TomoStepReq<T> { stack: String, #[serde(flatten)] step: T }

/// Runs a step on a tilt series' dataset; returns its result and the dataset after it.
#[cfg(feature = "pro")]
async fn tomo_step<T: Send + 'static, R: Serialize + Send + 'static>(
    app: AppHandle,
    req: TomoStepReq<T>,
    compute_id: Option<String>,
    run: impl FnOnce(&mut crate::tomo::dataset::Dataset, &T, &(dyn Fn(&str, usize, usize) + Sync)) -> anyhow::Result<R> + Send + 'static,
) -> CmdResult<serde_json::Value> {
    let _job = TomoJob::begin()?;
    local_compute(app.clone(), compute_id, move || {
        let _job = _job;
        let (_, mut d) = tomo_open(&req.stack)?;
        let emit = tomo_emit(&app);
        let r = run(&mut d, &req.step, &emit)?;
        Ok(serde_json::json!({ "result": r, "dataset": d }))
    }).await
}

#[cfg(feature = "pro")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct TomoCtfStep { n: usize, params: crate::ctf::Params }

#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_ctf(app: AppHandle, req: TomoStepReq<TomoCtfStep>, compute_id: Option<String>) -> CmdResult<serde_json::Value> {
    tomo_step(app, req, compute_id, |d, s, p| crate::tomo::pipeline::ctf(d, &s.params, s.n, p)).await
}

#[cfg(feature = "pro")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct TomoExportStep { format: String, dir: String, #[serde(default = "one")] bin: usize }

#[cfg(feature = "pro")]
fn one() -> usize { 1 }

/// Writes the dataset for other software (`tomo::export`) into a folder the user picked.
#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_export(app: AppHandle, req: TomoStepReq<TomoExportStep>, compute_id: Option<String>) -> CmdResult<serde_json::Value> {
    tomo_step(app, req, compute_id, |d, s, p| crate::tomo::export::run(d, &s.format, &s.dir, s.bin, &|i, n| p("导出", i, n))).await
}

/// The GPU Pro computes on: backend name (Vulkan, CUDA, DX12, Metal or
/// CPU) and the card, for the UI's hint when there is no GPU.
#[cfg(feature = "pro")]
#[tauri::command]
async fn gpu_info() -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(|| match crate::ctf_gpu::device() {
        Some((dev, name)) => {
            let card = crate::ctf_gpu::guarded(|| dev.identity().map(|i| i.name)).ok().flatten();
            serde_json::json!({ "backend": name, "card": card })
        }
        None => serde_json::json!({ "backend": "CPU", "card": null }),
    })
    .await
    .unwrap_or_else(|_| serde_json::json!({ "backend": "CPU", "card": null }))
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_reconstruct(app: AppHandle, req: TomoStepReq<crate::tomo::pipeline::ReconStep>, compute_id: Option<String>) -> CmdResult<serde_json::Value> {
    tomo_step(app, req, compute_id, |d, s, p| crate::tomo::pipeline::reconstruct(d, s, p)).await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_denoise(app: AppHandle, req: TomoStepReq<crate::tomo::pipeline::DenoiseStep>, compute_id: Option<String>) -> CmdResult<serde_json::Value> {
    tomo_step(app, req, compute_id, |d, s, p| {
        let Some((dev, _)) = crate::ctf_gpu::device() else { anyhow::bail!("没有可用 GPU") };
        crate::ctf_gpu::guarded(|| crate::tomo::pipeline::denoise(dev, d, s, p))?
    }).await
}

/// One-button reconstruction (`tomo::auto`): alignment, CTF, reconstruction
/// and denoising with the choices made, the result opened by the UI.
#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_auto(app: AppHandle, req: TomoStepReq<crate::tomo::auto::AutoReq>, compute_id: Option<String>) -> CmdResult<serde_json::Value> {
    tomo_step(app, req, compute_id, |d, s, p| {
        let Some((dev, _)) = crate::ctf_gpu::device() else { anyhow::bail!("没有可用 GPU") };
        if let Some(pair) = crate::tomo::dual::detect_pair(std::path::Path::new(&d.stack)) {
            let a_str = pair.axis_a.to_string_lossy().into_owned();
            let b_str = pair.axis_b.to_string_lossy().into_owned();
            let (_, mut da) = tomo_open(&a_str)?;
            let (_, mut db) = tomo_open(&b_str)?;
            let r = crate::ctf_gpu::guarded(|| crate::tomo::dual::run_dual_auto(dev, &mut da, &mut db, s, p))??;
            *d = da;
            return Ok(serde_json::to_value(&r)?);
        }
        let r = crate::ctf_gpu::guarded(|| crate::tomo::auto::run(dev, d, s, p))??;
        Ok(serde_json::to_value(&r)?)
    }).await
}

/// 「重置」 on a series' card in the Cryo-ET panel: what the steps made of that
/// series is removed (`tomo::session::reset`); answers the files removed.
#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_session_reset(folder: String, name: String) -> CmdResult<Vec<String>> {
    blocking(move || crate::tomo::session::reset(&folder, &name)).await
}

/// The tilt series of a folder and how far each has come (`tomo::session`).
#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_session(folder: String) -> CmdResult<crate::tomo::session::Session> {
    blocking(move || crate::tomo::session::scan(&folder)).await
}

#[cfg(feature = "pro")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct TomoSessionRun {
    folder: String,
    /// None: the first pass (movies, a look at the views, alignment, a
    /// quick tomogram); else the tomograms for this purpose.
    purpose: Option<crate::tomo::auto::Purpose>,
    /// Only these series (by name); empty: all that are due.
    #[serde(default)]
    only: Vec<String>,
}

/// Runs a pass over the folder's series; `tomo-session` is emitted whenever
/// a series has come further, `tomo-progress` as for the single steps.
#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_session_run(app: AppHandle, req: TomoSessionRun, compute_id: Option<String>) -> CmdResult<crate::tomo::session::Session> {
    let _job = TomoJob::begin()?;
    let motion = MotionJob::begin(true)?;
    local_compute(app.clone(), compute_id, move || {
        let (_job, _motion) = (_job, motion);
        let Some((dev, _)) = crate::ctf_gpu::device() else { anyhow::bail!("没有可用 GPU") };
        let emit = tomo_emit(&app);
        let changed = || { let _ = app.emit("tomo-session", serde_json::json!({ "folder": req.folder })); };
        // The wall follows a long step too, not only its end.
        let told = std::sync::Mutex::new(std::time::Instant::now());
        let emit = |stage: &str, done: usize, total: usize| {
            emit(stage, done, total);
            let mut t = told.lock().unwrap_or_else(|e| e.into_inner());
            if t.elapsed().as_secs() >= 2 {
                *t = std::time::Instant::now();
                changed();
            }
        };
        match req.purpose {
            None => crate::tomo::session::prepare(dev, &req.folder, &req.only, &emit, &changed),
            Some(p) => crate::tomo::session::finish(dev, &req.folder, p, &req.only, &emit, &changed),
        }
    }).await
}

/// A section of an image of the project as a small picture (`session::view`).
#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_view(path: String, z: Option<usize>, max: usize) -> Result<Response, String> {
    blocking(move || crate::tomo::session::view(&path, z, max)).await.map(Response::new)
}

/// The user's choice for one view of a series (`keep` null: the program's again).
#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_pick(stack: String, z: usize, keep: Option<bool>) -> CmdResult<crate::tomo::dataset::Dataset> {
    blocking(move || crate::tomo::session::pick(&stack, z, keep)).await
}

/// The user's choice for a whole series (`take` null: the program's again).
#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_take(stack: String, take: Option<bool>) -> CmdResult<crate::tomo::dataset::Dataset> {
    blocking(move || crate::tomo::session::take(&stack, take)).await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_wedge(app: AppHandle, req: TomoStepReq<crate::tomo::pipeline::WedgeStep>, compute_id: Option<String>) -> CmdResult<serde_json::Value> {
    tomo_step(app, req, compute_id, |d, s, p| {
        // No GPU: the step says what to do instead (another computer, or SSH).
        let Some((dev, _)) = crate::ctf_gpu::device() else { return Err(crate::tomo::pipeline::NoGpu.into()) };
        crate::ctf_gpu::guarded(|| crate::tomo::pipeline::wedge(dev, d, s, p))?
    }).await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn tomo_save_aligned(app: AppHandle, req: crate::tomo::output::SaveReq, compute_id: Option<String>) -> CmdResult<()> {
    let img = {
        let state = app.state::<AppState>();
        if !state.save_paths.allowed(&req.path) { return Err("输出路径必须由保存对话框选择".into()); }
        current(&state, req.token)?
    };
    let _job = TomoJob::begin()?;
    local_compute(app.clone(), compute_id, move || {
        let _job = _job;
        crate::tomo::output::save(&img, &req, &|done, total| { let _ = app.emit("tomo-progress", serde_json::json!({"done":done,"total":total})); })
    }).await
}

#[cfg(feature = "pro")]
#[tauri::command]
fn tomo_cancel() {
    use std::sync::atomic::Ordering;
    crate::tomo::CANCEL.store(true, Ordering::SeqCst);
    crate::denoise_learn::CANCEL.store(true, Ordering::SeqCst);
    crate::denoise_icosym::cancel();
    crate::wedge::CANCEL.store(true, Ordering::SeqCst);
    crate::ctf::CANCEL.store(true, Ordering::SeqCst);
    // A pass over a folder also corrects movies.
    if MOTION_RUNNING.load(Ordering::SeqCst) { crate::motion::cancel(); }
}

#[cfg(feature = "pro")]
static TOMO_BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "pro")]
struct TomoJob {
    _gpu_turn: Option<crate::cli::GpuTurn>,
}
#[cfg(feature = "pro")]
impl TomoJob {
    fn begin() -> CmdResult<Self> {
        use std::sync::atomic::Ordering;
        TOMO_BUSY.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).map_err(|_| "断层任务正在运行".to_string())?;
        let gpu_turn = match crate::cli::try_acquire_gpu_turn_nonblocking("desktop:tomo") {
            Ok(t) => t,
            Err(e) => {
                TOMO_BUSY.store(false, Ordering::SeqCst);
                return Err(format!("GPU 正被其他进程占用（{e:#}）"));
            }
        };
        // Everything `tomo_cancel` raises: a stop of the last job must not stop this one.
        crate::jobs::clear_all_cancel();
        Ok(Self { _gpu_turn: gpu_turn })
    }
}
#[cfg(feature = "pro")]
impl Drop for TomoJob {
    fn drop(&mut self) { TOMO_BUSY.store(false, std::sync::atomic::Ordering::SeqCst); }
}

/// Single-particle analysis (Pro): a project folder next to the
/// micrographs (`spa::project`); each step runs on it by path.
#[cfg(feature = "pro")]
#[tauri::command]
async fn spa_open(source: String) -> CmdResult<crate::spa::project::Project> {
    blocking(move || crate::spa::project::Project::open(&source)).await
}

/// Settings edited in the workspace: particle diameter, pixel size, excluded micrographs.
#[cfg(feature = "pro")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct SpaSettings {
    dir: String,
    diameter_a: Option<f64>,
    pixel_a: Option<f64>,
    excluded: Option<Vec<usize>>,
    #[serde(default)]
    kv: Option<f64>,
    #[serde(default)]
    kv_from_user: bool,
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn spa_settings(req: SpaSettings) -> CmdResult<crate::spa::project::Project> {
    blocking(move || {
        let mut p = crate::spa::project::Project::load(&req.dir)?;
        if let Some(d) = req.diameter_a.filter(|d| *d > 0.0) { p.diameter_a = d; }
        if let Some(px) = req.pixel_a.filter(|v| *v > 0.0) {
            p.optics.pixel_a = px;
            p.optics_found.pixel = true;
        }
        if req.kv_from_user {
            if let Some(kv) = req.kv.filter(|v| *v > 0.0) {
                p.optics.kv = kv;
                p.optics_found.kv = true;
            }
        }
        if let Some(ex) = req.excluded {
            for (i, m) in p.mics.iter_mut().enumerate() { m.excluded = ex.contains(&i); }
        }
        p.save()?;
        Ok(p)
    }).await
}

#[cfg(feature = "pro")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct SpaStep {
    dir: String,
    step: String,
    #[serde(default)]
    params: serde_json::Value,
}

/// Runs one step; reports `spa-progress` {stage, done, total} and returns
/// {project, result}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn spa_run(app: AppHandle, req: SpaStep, compute_id: Option<String>) -> CmdResult<serde_json::Value> {
    use crate::spa::project as sp;
    let job = SpaJob::begin()?;
    local_compute(app.clone(), compute_id, move || {
        let _job = job;
        let emit = |stage: &str, done: usize, total: usize| { let _ = app.emit("spa-progress", serde_json::json!({"stage":stage,"done":done,"total":total})); };
        let mut p = sp::Project::load(&req.dir)?;
        let v = req.params;
        let result = match req.step.as_str() {
            "motion" => { let _m = MotionJob::begin(true).map_err(anyhow::Error::msg)?; sp::motion(&mut p, &serde_json::from_value(v)?, &emit)?; serde_json::Value::Null }
            "ctf" => {
                let n = v.get("n").and_then(|n| n.as_u64()).unwrap_or(512) as usize;
                crate::ctf::CANCEL.store(false, std::sync::atomic::Ordering::SeqCst);
                sp::ctf(&mut p, &serde_json::from_value(v["params"].clone())?, n, &emit)?;
                serde_json::Value::Null
            }
            "pick" => serde_json::json!(sp::pick_all(&mut p, &serde_json::from_value(v)?, &emit)?),
            "extract" => {
                let max_box = v.get("maxBox").and_then(|n| n.as_u64()).unwrap_or(256) as usize;
                let invert = v.get("invert").and_then(|n| n.as_bool()).unwrap_or(true);
                serde_json::to_value(sp::extract_all(&mut p, max_box, invert, &emit)?)?
            }
            "class2d" => serde_json::to_value(sp::class2d(&mut p, &serde_json::from_value(v)?, &emit)?)?,
            "select" => serde_json::json!(sp::select(&mut p, serde_json::from_value(v)?)?),
            "initial" => serde_json::to_value(sp::initial(&mut p, &serde_json::from_value(v)?, &emit)?)?,
            "flip" => { sp::flip_initial(&mut p)?; serde_json::Value::Null }
            "discover" => {
                // SAM outlines the blobs when its model is on this computer (no download here).
                let use_sam = v.get("sam").and_then(|b| b.as_bool()).unwrap_or(true);
                let sam = app.state::<crate::sam::Sam>();
                let outline = |img: &[f32], w: usize, h: usize, pts: &[[f32; 2]]| sam.outline(img, w, h, pts);
                let outliner: Option<crate::spa::discover::Outliner> = (use_sam && sam.status().downloaded).then_some(&outline);
                serde_json::to_value(sp::discover(&mut p, outliner, &emit)?)?
            }
            "choose" => serde_json::json!(sp::choose(&mut p, serde_json::from_value(v)?)?),
            "examples" | "examplesUse" => crate::spa::examples::step(&mut p, &req.step, &v, &emit)?,
            "auto" => {
                // SAM 2.1 drops picks that are clumps or fragments when its model is here.
                let use_sam = v.get("sam").and_then(|b| b.as_bool()).unwrap_or(false);
                let sam = app.state::<crate::sam::Sam>();
                let outline = |img: &[f32], w: usize, h: usize, pts: &[[f32; 2]]| sam.outline(img, w, h, pts);
                let outliner: Option<crate::spa::discover::Outliner> = (use_sam && sam.status().downloaded).then_some(&outline);
                serde_json::to_value(sp::auto(&mut p, &serde_json::from_value(v)?, outliner, &emit)?)?
            }
            "refine" => {
                let reference = v.get("reference").and_then(|r| r.as_str()).map(str::to_string);
                serde_json::to_value(sp::refine(&mut p, &serde_json::from_value(v["params"].clone())?, reference.as_deref(), &emit)?)?
            }
            other => anyhow::bail!("未知步骤 {other}"),
        };
        Ok(serde_json::json!({"project": p, "result": result}))
    }).await
}

/// A micrograph with picks circled: {png (base64), picks, scale}; with
/// `params` the picks are made now (preview), otherwise the saved ones.
#[cfg(feature = "pro")]
#[tauri::command]
async fn spa_preview(dir: String, mic: usize, params: Option<crate::spa::pick::PickParams>) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let p = crate::spa::project::Project::load(&dir)?;
        let picks = match params {
            Some(pp) => crate::spa::project::pick_one(&p, mic, &pp)?,
            None => p.picks()?.get(mic).cloned().unwrap_or_default(),
        };
        let m = p.mics.get(mic).ok_or_else(|| anyhow::anyhow!("没有这张显微图"))?;
        let (img, w, h) = crate::spa::project::read_mic(&m.path)?;
        let (png, scale) = crate::spa::render::mic_preview(&img, w, h, &picks, p.diameter_a / 2.0 / p.optics.pixel_a, 900)?;
        Ok(serde_json::json!({"png": base64(&png), "picks": picks.len(), "scale": scale}))
    }).await
}

/// The places found from the user's examples on one micrograph, for checking:
/// {png (base64, the micrograph binned to ≤ 900 px), scale (micrograph pixels
/// per PNG pixel), radius (micrograph pixels), cutoff, suggested, kept (all
/// micrographs), places: [{x, y, score, neg, user, kept}], examples: [{x, y, radius}]}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn spa_examples_view(dir: String, mic: usize) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let p = crate::spa::project::Project::load(&dir)?;
        let f = crate::spa::examples::load(&p)?;
        let m = p.mics.get(mic).ok_or_else(|| anyhow::anyhow!("没有这张显微图"))?;
        let (img, w, h) = crate::spa::project::read_mic(&m.path)?;
        let (png, scale) = crate::spa::render::mic_preview(&img, w, h, &[], 0.0, 900)?;
        let places: Vec<serde_json::Value> = f.mics.get(mic).map(|l| l.iter().map(|q| serde_json::json!({"x": q.x, "y": q.y, "score": q.score, "neg": q.neg, "user": q.user, "kept": q.kept(f.cutoff)})).collect()).unwrap_or_default();
        let examples: Vec<serde_json::Value> = f.examples.iter().filter(|e| e.mic == mic).map(|e| serde_json::json!({"x": e.x, "y": e.y, "radius": e.radius})).collect();
        Ok(serde_json::json!({"png": base64(&png), "scale": scale, "radius": f.radius_px(), "cutoff": f.cutoff, "suggested": f.suggested, "kept": f.kept(), "places": places, "examples": examples,
            "perMic": f.mics.iter().map(|l| l.iter().filter(|q| q.kept(f.cutoff)).count()).collect::<Vec<_>>()}))
    }).await
}

/// Changes the check of the places found: a new `cutoff`, and/or a click at
/// (x, y) micrograph pixels on micrograph `mic` (on a place: keep ⇄ drop;
/// elsewhere: a place added). Returns how many are kept in all.
#[cfg(feature = "pro")]
#[tauri::command]
async fn spa_examples_set(dir: String, cutoff: Option<f32>, mic: Option<usize>, at: Option<[f32; 2]>) -> CmdResult<usize> {
    blocking(move || {
        let p = crate::spa::project::Project::load(&dir)?;
        let mut f = crate::spa::examples::load(&p)?;
        if let Some(c) = cutoff {
            f.cutoff = c;
        }
        if let (Some(m), Some([x, y])) = (mic, at) {
            crate::spa::examples::click(&mut f, m, x, y)?;
        }
        crate::spa::examples::save(&p, &f)?;
        Ok(f.kept())
    }).await
}

/// The 2D class averages as one PNG grid: {png, cols, cell, counts, scores}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn spa_classes(dir: String) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let p = crate::spa::project::Project::load(&dir)?;
        let c = p.class2d.as_ref().ok_or_else(|| anyhow::anyhow!("还没有二维分类"))?;
        let (v, dims, _) = crate::spa::data::read_volume(&c.path)?;
        let b = dims[0];
        let avgs: Vec<Vec<f32>> = v.chunks(b * b).map(|a| a.to_vec()).collect();
        let cols = 8;
        let cell = 72;
        let png = crate::spa::render::gallery(&avgs, b, cols, cell)?;
        Ok(serde_json::json!({"png": base64(&png), "cols": cols, "cell": cell, "counts": c.counts, "scores": c.scores, "res": c.res, "selected": c.selected}))
    }).await
}

/// The particle kinds found by `discover`, each with its strip as base64 PNG.
#[cfg(feature = "pro")]
#[tauri::command]
async fn spa_kinds(dir: String) -> CmdResult<Vec<serde_json::Value>> {
    blocking(move || {
        let p = crate::spa::project::Project::load(&dir)?;
        let d = p.discovery.ok_or_else(|| anyhow::anyhow!("还没有寻找颗粒类型"))?;
        d.kinds.iter().map(|k| {
            let mut v = serde_json::to_value(k)?;
            v["png"] = serde_json::json!(base64(&std::fs::read(&k.png)?));
            Ok(v)
        }).collect()
    }).await
}

/// Writes the project for other software (`spa::export`: "relion" or
/// "table") into a folder the user picked; returns the files written.
#[cfg(feature = "pro")]
#[tauri::command]
async fn spa_export(app: AppHandle, dir: String, format: String, out: String) -> CmdResult<Vec<String>> {
    blocking(move || {
        let p = crate::spa::project::Project::load(&dir)?;
        crate::spa::export::run(&p, &format, &out, &|done, total| { let _ = app.emit("spa-progress", serde_json::json!({"stage":"导出","done":done,"total":total})); })
    }).await
}

#[cfg(feature = "pro")]
fn base64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() { s.push(T[(n >> (18 - 6 * i) & 63) as usize] as char); } else { s.push('='); }
        }
    }
    s
}

#[cfg(feature = "pro")]
#[tauri::command]
fn spa_cancel() {
    use std::sync::atomic::Ordering;
    crate::spa::CANCEL.store(true, Ordering::SeqCst);
    crate::ctf::CANCEL.store(true, Ordering::SeqCst);
    if SPA_BUSY.load(Ordering::SeqCst) && MOTION_RUNNING.load(Ordering::SeqCst) { crate::motion::cancel(); }
}

#[cfg(feature = "pro")]
static SPA_BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "pro")]
struct SpaJob;
#[cfg(feature = "pro")]
impl SpaJob {
    fn begin() -> CmdResult<Self> {
        use std::sync::atomic::Ordering;
        SPA_BUSY.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).map_err(|_| "单颗粒任务正在运行".to_string())?;
        crate::spa::CANCEL.store(false, Ordering::SeqCst);
        Ok(Self)
    }
}
#[cfg(feature = "pro")]
impl Drop for SpaJob {
    fn drop(&mut self) { SPA_BUSY.store(false, std::sync::atomic::Ordering::SeqCst); }
}

/// Subtomogram averaging (Pro): the whole of `sta::auto` for tomograms of a
/// cryo-ET dataset. Reports `sta-progress` {label, done, total}, `sta-live`
/// {png} (intermediate averages) and `sta-note` {kind, …}; returns
/// `sta::auto::outcome_value` ({needsChoice, report, result, cards, chosen, auto, out, trials}).
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_run(app: AppHandle, inputs: Vec<String>, pick: Option<usize>, out: Option<String>) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        sta_apply_pixel(out.as_deref(), &inputs);
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        let device = || match crate::ctf_gpu::device() {
            Some((dev, name)) => Ok((dev, *name)),
            None => Err(anyhow::anyhow!("没有可用 GPU")),
        };
        crate::sta::auto::run_inputs(&inputs, pick, out.as_deref(), &device, &emit, &base64)
    }).await
}

/// The cards saved in an output folder, each with its slices as base64 PNG,
/// size, members, trial and the `good` / `chosen` marks.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_cards(out: String) -> CmdResult<serde_json::Value> {
    blocking(move || crate::sta::auto::cards_value(std::path::Path::new(&out), &base64)).await
}

/// The average saved in an output folder (slices PNG, FSC, resolution, particles,
/// `used`: what it was made from), or null. With several (the automatic one
/// in `out`, `out/marked`, `out/drawn`) the newest, or the one `which` names
/// ("auto", "points", "drawn", "own"); `which` and `available` say which and what there is.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_result(out: String, which: Option<String>) -> CmdResult<Option<serde_json::Value>> {
    blocking(move || crate::sta::review::result_pick(std::path::Path::new(&out), which.as_deref(), &base64)).await
}

/// The default output folder for these tomograms: beside the first one
/// (beside its tomogram when that is a look companion).
#[cfg(feature = "pro")]
#[tauri::command]
fn sta_out(first: String) -> String {
    crate::sta::auto::out_of(&first).to_string_lossy().into_owned()
}

/// Gives the pixel size the user filled in for the project (`sta::pixel`) to
/// its tomograms: `out` is the output folder (default: beside the first input).
#[cfg(feature = "pro")]
fn sta_apply_pixel(out: Option<&str>, inputs: &[String]) {
    let out = out.map(std::path::PathBuf::from).or_else(|| inputs.first().map(|f| crate::sta::auto::out_of(f)));
    if let Some(out) = out {
        crate::sta::pixel::apply(&out, inputs);
    }
}

/// The tomograms among `files` whose pixel size is not known (the header has 0
/// or 1, no mdoc), after the one saved for the project `out` was given to them
/// (`sta::pixel`): the paths still to ask for.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pixel_needed(out: String, files: Vec<String>) -> Vec<String> {
    blocking(move || Ok(crate::sta::pixel::needed(std::path::Path::new(&out), &files))).await.unwrap_or_default()
}

/// Remembers the pixel size (Å) the user gave for `files` in the project
/// folder `out` (`<out>/pixel.json`) and uses it at once.
#[cfg(feature = "pro")]
#[tauri::command]
fn sta_pixel_set(out: String, files: Vec<String>, pixel_a: f64) -> CmdResult<()> {
    crate::sta::pixel::set(std::path::Path::new(&out), &files, pixel_a).map_err(|e| e.to_string())
}

/// Reads advanced per-project STA options (`<out>/options.json`): symmetry,
/// particle cap, custom shape size, and 2D tilt-image pose refinement toggle.
#[cfg(feature = "pro")]
#[tauri::command]
fn sta_options_get(out: String) -> crate::sta::options::Options {
    crate::sta::options::load(std::path::Path::new(&out))
}

/// Validates and saves per-project STA options (`<out>/options.json`).
#[cfg(feature = "pro")]
#[tauri::command]
fn sta_options_set(out: String, options: crate::sta::options::Options) -> CmdResult<crate::sta::options::Options> {
    crate::sta::options::save(std::path::Path::new(&out), &options).map_err(|e| e.to_string())
}

/// Exports the STA result's `particles.csv` to RELION 5 (`particles.star`)
/// and/or Dynamo (`particles.tbl` + `tomograms.vll`).
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_export_star(out: String, which: Option<String>, dir: String, format: String) -> CmdResult<Vec<String>> {
    blocking(move || {
        let base = std::path::Path::new(&out);
        let result_dir = match which.as_deref() {
            Some(w) => crate::sta::auto::results_of(base)
                .into_iter()
                .find(|(k, _)| *k == w)
                .map(|(_, p)| p)
                .unwrap_or_else(|| base.to_path_buf()),
            None => base.to_path_buf(),
        };
        crate::sta::export::export(&result_dir, std::path::Path::new(&dir), &format)
    })
    .await
}

/// The tomograms to average together with the open file (a tomogram or its
/// look companion): `sta::auto::siblings`, [{raw, look, lookScale, lookOffset, name, open}].
#[cfg(feature = "pro")]
#[tauri::command]
fn sta_siblings(path: String) -> Vec<crate::sta::auto::Sibling> {
    crate::sta::auto::siblings(&path)
}

/// The tomograms of the project of `path` (the open file, or a folder), as
/// tiles without thumbnails (`sta::gallery::tiles`): [{name, raw, look, stack,
/// status: "ready" | "noLook" | "notBuilt" | "unusable", reason, open}].
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_gallery(path: String) -> CmdResult<Vec<crate::sta::gallery::Tile>> {
    blocking(move || Ok(crate::sta::gallery::tiles(&path))).await
}

/// The thumbnail of a tomogram file (made once, then kept on disk by
/// `sta::gallery::thumbnail`): {dataUrl: "data:image/png;base64,…", section}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_thumbnail(file: String) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let (png, section) = crate::sta::gallery::thumbnail(&file)?;
        let bytes = std::fs::read(&png)?;
        Ok(serde_json::json!({"dataUrl": format!("data:image/png;base64,{}", base64(&bytes)), "section": section}))
    }).await
}

/// "Mark it yourself" (Pro): the marks made on the tomogram are completed to
/// shapes and averaged (`sta::marks`). Same events and result as `sta_run`;
/// the average goes to `<out>/drawn`. `only` with circled examples: nothing
/// is searched for, just what was circled is averaged (into `<out>/circled`).
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_run_drawn(app: AppHandle, inputs: Vec<String>, marks: Vec<crate::sta::marks::Mark>, out: Option<String>, size: Option<String>, only: Option<bool>) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        sta_apply_pixel(out.as_deref(), &inputs);
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        let device = || match crate::ctf_gpu::device() {
            Some((dev, name)) => Ok((dev, *name)),
            None => Err(anyhow::anyhow!("没有可用 GPU")),
        };
        crate::sta::marks::run_marks(&inputs, &marks, size.as_deref(), only.unwrap_or(false), out.as_deref(), &device, &emit, &base64)
    }).await
}

/// "Find them all" (Pro), the first half of the particle routes: the template
/// search runs alone and what it found is saved in `found.json` for the user
/// to check (`sta::review`). `pick` (a card of `out`) or else `marks` (the
/// clicked particles, 1 to 3 are examples) names the example, or `which`
/// "own" says the map brought with `sta_own_map` is (`pick` and `marks` are
/// then not read), or `which` "circled" that the examples circled in `marks`
/// (kind "example": the centre and a point of the circle) are, whatever they
/// show (`sta::circled`); `out` is the output folder. When shapes were marked for
/// `out` (`sta_shapes_review`) the places are also checked against them. Same events as `sta_run`; returns the review of the first
/// tomogram (see `sta_review`).
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_find(app: AppHandle, inputs: Vec<String>, pick: Option<usize>, marks: Option<Vec<crate::sta::marks::Mark>>, out: String, which: Option<String>) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        sta_apply_pixel(Some(&out), &inputs);
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        let device = || match crate::ctf_gpu::device() {
            Some((dev, name)) => Ok((dev, *name)),
            None => Err(anyhow::anyhow!("没有可用 GPU")),
        };
        if which.as_deref() == Some(crate::sta::review::OWN) {
            return crate::sta::review::find_own(&inputs, &out, &device, &emit, &base64);
        }
        if which.as_deref() == Some(crate::sta::review::CIRCLED) {
            return crate::sta::review::find_circled(&inputs, &marks.unwrap_or_default(), &out, &device, &emit, &base64);
        }
        match (pick, marks) {
            (Some(n), _) => crate::sta::review::find_card(&inputs, n, &out, &device, &emit, &base64),
            (None, Some(m)) => crate::sta::review::find_points(&inputs, &m, &out, &device, &emit, &base64),
            (None, None) => Err(anyhow::anyhow!("请先选一张卡片，或在颗粒上点几下")),
        }
    }).await
}

/// What was found in `out` (`which`: "card" for the cards' route, "marked" for
/// clicked particles, "circled" for circled examples, "own" for a map the user brought) as the review of the open file `tomogram` (a searched
/// tomogram or its look companion), or null when nothing was found there:
/// {total, keep, kept, sure, unsure, limit, removed, added, perTomogram:
/// [{name, path, kept}], scores, etaSeconds, places: [{i, pos, score, state}],
/// radius, open, route, card, stale, foundMs, averageMs, onShapes: {available,
/// on, near, standing, kinds}, again: {out, in, ran}}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_review(out: String, which: String, tomogram: String) -> CmdResult<Option<serde_json::Value>> {
    blocking(move || {
        let dir = crate::sta::review::dir_of(&out, &which)?;
        crate::sta::review::review(&dir, &tomogram)
    }).await
}

/// Changes the user's edits of a review and returns it (`sta_review`): `keep`
/// (the slider), `toggle` (a place's index: kept to removed and back, below to
/// added and back), `addAt` (a click, [x, y, z] in voxels of `tomogram`, where
/// no circle is: the nearest place within a radius is added, else an error),
/// `reset` (back to the program's suggestion), `onShapes` (only the places on
/// the shapes the user marked count, or all again), `undoAgain` (takes back
/// what `sta_review_again` did, nothing else), `group` ({like, size, on}: for
/// circled examples, ticks or unticks the places that are like example `like`
/// at size `size`; the review's `circled.groups` lists them).
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_review_set(out: String, which: String, tomogram: String, keep: Option<usize>, toggle: Option<usize>, add_at: Option<[f64; 3]>, reset: Option<bool>, on_shapes: Option<bool>, undo_again: Option<bool>, group: Option<crate::sta::review::GroupEdit>) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let dir = crate::sta::review::dir_of(&out, &which)?;
        let edit = crate::sta::review::Edit { keep, toggle, add_at, reset: reset.unwrap_or(false), on_shapes, undo_again: undo_again.unwrap_or(false), group };
        crate::sta::review::set_review(&dir, &tomogram, &edit)
    }).await
}

/// The picture of place `i` of a review (circled examples: the section the
/// user drew on, around the place; written when the places were found):
/// "data:image/png;base64,…".
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_review_tile(out: String, which: String, i: usize) -> CmdResult<String> {
    blocking(move || {
        let bytes = crate::sta::review::tile(&crate::sta::review::dir_of(&out, &which)?, i)?;
        Ok(format!("data:image/png;base64,{}", base64(&bytes)))
    }).await
}

/// "Find again" (Pro): the places the user did not click are judged again by
/// what the user kept and dropped (`sta::review::find_again`); needs two kept
/// and one dropped by hand, else the error 「先去掉几个不要的，再按这个」.
/// Same events as `sta_find`; returns the review of `tomogram` (default: the
/// first of the search), with `again: {out, in, ran}`.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_review_again(app: AppHandle, out: String, which: String, tomogram: Option<String>) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        sta_apply_pixel(Some(&out), &[]);
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        let dir = crate::sta::review::dir_of(&out, &which)?;
        let open = tomogram.or_else(|| crate::sta::review::load(&dir).and_then(|s| s.inputs.first().cloned())).unwrap_or_default();
        crate::sta::review::find_again(&dir, &open, &emit, &base64)
    }).await
}

/// "Use a map I already have" (Pro): the MRC or EM file `map` becomes a card
/// for the tomograms of `inputs` and is kept under `out` (a second map
/// replaces the first); `which: "own"` then goes through `sta_find`,
/// `sta_review`, `sta_review_set` and `sta_average_found` like the other
/// routes. Returns {card, png (the card's slices, as the cards have), name,
/// assumed (the map did not say its voxel size: the tomogram's was taken),
/// changed (the file is gone or changed since)}. Errors are Chinese sentences.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_own_map(map: String, inputs: Vec<String>, out: String) -> CmdResult<serde_json::Value> {
    blocking(move || crate::sta::review::own_map(&inputs, &map, &out, &base64)).await
}

/// The map kept by `sta_own_map` for `out` (same answer), or null.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_own_saved(out: String) -> CmdResult<Option<serde_json::Value>> {
    blocking(move || Ok(crate::sta::review::own_saved(&out, &base64))).await
}

/// The file dialog of 「用现成的密度图」: an MRC or EM map; its path, or null when the user cancels.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_map(app: AppHandle) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    app.dialog().file().set_title("选一张现成的密度图").add_filter("密度图（MRC 或 EM 格式）", &["mrc", "map", "rec", "em", "MRC", "MAP", "REC", "EM"]).blocking_pick_file().and_then(|f| f.into_path().ok()).map(|p| p.to_string_lossy().into_owned())
}

/// Averages what the review of `out`/`which` keeps (second half of the
/// particle routes). Same events and result as `sta_run` with a card (or as
/// `sta_run_drawn` for clicked particles).
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_average_found(app: AppHandle, out: String, which: String) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        sta_apply_pixel(Some(&out), &[]);
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        let device = || match crate::ctf_gpu::device() {
            Some((dev, name)) => Ok((dev, *name)),
            None => Err(anyhow::anyhow!("没有可用 GPU")),
        };
        let dir = crate::sta::review::dir_of(&out, &which)?;
        crate::sta::review::average_found(&dir, &device, &emit, &base64)
    }).await
}

/// "Find them all" for membranes and vesicles (Pro): the painted membranes or
/// marked spheres of `marks` are the examples; every membrane and vesicle like
/// them is found in the files of `inputs` (`sta::shapes`) and saved in
/// `<out>/drawn/shapes.json` for the user to check. Returns `{needSegment:
/// [files]}` when some file has no membrane segmentation (nothing was done:
/// run `sta_membrane_segment` on each and call again), else the review of the
/// first tomogram (see `sta_shapes_review`). Same events as `sta_run`.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_shapes_find(app: AppHandle, inputs: Vec<String>, marks: Vec<crate::sta::marks::Mark>, size: Option<String>, out: String) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        sta_apply_pixel(Some(&out), &inputs);
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        crate::sta::shapes::find_shapes(&inputs, &marks, size.as_deref(), &out, &emit, &base64)
    }).await
}

/// What `sta_shapes_find` found in `out` as the review of the open file
/// `tomogram` (a searched tomogram or its look companion), or null when
/// nothing was found: {total, kept, dropped, flipped, membranes, balls,
/// lines, unsure, seeds, perTomogram: [{name, path, membranes, balls}],
/// items: [{id, kind: "membrane"|"ball", example, state: "kept"|"dropped",
/// sideSure, flipped, centre, radius?, voxels?, arrows: [{pos, axis}]}],
/// open, etaSeconds, stale, needSegment: [], out, foundMs, averageMs}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_shapes_review(out: String, tomogram: String) -> CmdResult<Option<serde_json::Value>> {
    blocking(move || Ok(crate::sta::shapes::review(&crate::sta::shapes::dir_of(&out), &tomogram))).await
}

/// The voxels membrane item `id` takes on section `z` of the open file
/// `tomogram`, as runs [[y, x0, x1], …] (x1 excluded): the highlight. Empty
/// for vesicles.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_shapes_section(out: String, id: usize, tomogram: String, z: usize) -> CmdResult<Vec<[usize; 3]>> {
    blocking(move || {
        let dir = crate::sta::shapes::dir_of(&out);
        match crate::sta::shapes::load(&dir) {
            Some(s) => crate::sta::shapes::section_runs(&s, &dir, id, &tomogram, z),
            None => Ok(vec![]),
        }
    }).await
}

/// Changes the user's edits of the shapes review and returns it (`sta_shapes_review`):
/// `drop` (an item's id: dropped, or taken back), `flip` (an item's id: turned
/// to the other side), `flipAll`, `reset` (the program's suggestion), `only`
/// (ids: exactly these are kept).
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_shapes_set(out: String, tomogram: String, drop: Option<usize>, flip: Option<usize>, flip_all: Option<bool>, reset: Option<bool>, only: Option<Vec<usize>>) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let edit = crate::sta::shapes::Edit { drop, flip, flip_all: flip_all.unwrap_or(false), reset: reset.unwrap_or(false), only };
        crate::sta::shapes::set_review(&crate::sta::shapes::dir_of(&out), &tomogram, &edit)
    }).await
}

/// Averages what the shapes review of `out` keeps (second half). Same events
/// and result as `sta_run_drawn`.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_shapes_average(app: AppHandle, out: String) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        sta_apply_pixel(Some(&out), &[]);
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        crate::sta::shapes::average_shapes(&out, &emit, &base64)
    }).await
}

// --- Minimalist Desktop STA Selection & Review + `.tmvrecipe` Card Commands ---

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_session_open(
    out: String,
    inputs: Vec<String>,
    intent: Option<String>,
    label_source: Option<String>,
) -> CmdResult<serde_json::Value> {
    blocking(move || {
        crate::sta::selection::open_or_get_session(
            &out,
            &inputs,
            intent.as_deref().unwrap_or("membrane"),
            label_source.as_deref().unwrap_or("auto"),
        )
    })
    .await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_index_tomogram(app: AppHandle, session_id: String, tomo_idx: u16) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let progress = |label: &str, done: usize, total: usize| {
            let _ = app.emit("sta-progress", serde_json::json!({ "label": label, "done": done, "total": total }));
        };
        crate::sta::selection::index_tomogram_cmd(&session_id, tomo_idx, &progress)
    })
    .await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_summary(session_id: String) -> CmdResult<serde_json::Value> {
    blocking(move || crate::sta::selection::summary_cmd(&session_id)).await
}

/// Binary zero-IPC `TMVSCOR1` `ScoreTable` delivered directly via Tauri 2 `tauri::ipc::Response`.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_score_table(session_id: String) -> CmdResult<Response> {
    let bytes = blocking(move || crate::sta::selection::score_table_bytes_cmd(&session_id)).await?;
    Ok(Response::new(bytes))
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_overlay_chunk(session_id: String, tomo_idx: u16, z_chunk: usize) -> CmdResult<serde_json::Value> {
    blocking(move || crate::sta::selection::overlay_chunk_cmd(&session_id, tomo_idx, z_chunk)).await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_probe(
    session_id: String,
    tomo_idx: u16,
    pos_vox: [f32; 3],
    view_frame_id: Option<String>,
) -> CmdResult<Option<crate::sta::selection::ProbeHit>> {
    blocking(move || {
        crate::sta::selection::probe_cmd(
            &session_id,
            tomo_idx,
            pos_vox,
            view_frame_id.as_deref().unwrap_or("default"),
        )
    })
    .await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_add_example(
    session_id: String,
    op_id: String,
    hit_id: String,
    side_pos_vox: [f32; 3],
    is_negative: Option<bool>,
) -> CmdResult<serde_json::Value> {
    blocking(move || {
        crate::sta::selection::add_example_cmd(
            &session_id,
            op_id,
            &hit_id,
            side_pos_vox,
            is_negative.unwrap_or(false),
        )
    })
    .await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_decide(
    session_id: String,
    op_id: String,
    action: crate::sta::selection::JournalAction,
) -> CmdResult<serde_json::Value> {
    blocking(move || crate::sta::selection::decide_cmd(&session_id, op_id, action)).await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_undo(session_id: String, op_id: String) -> CmdResult<serde_json::Value> {
    blocking(move || crate::sta::selection::undo_cmd(&session_id, op_id)).await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_pick_freeze_and_run(
    app: AppHandle,
    session_id: String,
    op_id: String,
    selection_digest: String,
    t_q: u8,
    ready_mode: Option<String>,
    size_a: Option<f32>,
) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        crate::sta::selection::freeze_and_run_cmd(
            &session_id,
            op_id,
            &selection_digest,
            t_q,
            ready_mode.as_deref().unwrap_or("ready_only"),
            size_a,
            &emit,
            &base64,
        )
    })
    .await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_recipe_load(path: String) -> CmdResult<crate::sta::recipe::ValidatedRecipeCard> {
    blocking(move || crate::sta::recipe::load_recipe_card(std::path::Path::new(&path))).await
}

#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_recipe_run(
    card: crate::sta::recipe::ValidatedRecipeCard,
    named_inputs: std::collections::BTreeMap<String, String>,
    params: std::collections::BTreeMap<String, serde_json::Value>,
    journal: Option<Vec<serde_json::Value>>,
    out: String,
) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let (v, _) = crate::sta::recipe::run_recipe_card(
            &card,
            named_inputs,
            params,
            journal.unwrap_or_default(),
            std::path::Path::new(&out),
        )?;
        Ok(v)
    })
    .await
}

/// "Are there different kinds?" (Pro): the particles of the average `which`
/// ("auto", "points", "drawn", "own"; none: the newest) of `out` are sorted into
/// kinds (`sta::placed::run_kinds`). Events as `sta_run`. Returns {kinds: [{id
/// (from 1), count, share (0–1), map, png (base64, three sections)}], apart,
/// particles, voxelA, dir, fromTiltImages}; `kinds` is empty when the
/// particles are of one kind as far as can be told.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_kinds(app: AppHandle, inputs: Vec<String>, out: String, which: Option<String>) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        sta_apply_pixel(Some(&out), &inputs);
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        crate::sta::placed::run_kinds(&inputs, &out, which.as_deref(), &emit, &base64)
    }).await
}

/// The kinds saved for the average `which` of `out` (same answer as `sta_kinds`),
/// or null when there are none (or the average was made again since).
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_kinds_saved(out: String, which: Option<String>) -> CmdResult<Option<serde_json::Value>> {
    blocking(move || crate::sta::placed::kinds_saved(&out, which.as_deref(), &base64)).await
}

/// Averages only the kinds `keep` (ids of `sta_kinds`) at the poses they have;
/// the result is saved in `<dir>/kinds/kept`. Same events as `sta_run` and
/// `sta-live` pictures. Returns {report, result (as `sta_result`, of the kept
/// average), ids, fromTiltImages, dir}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_kinds_keep(app: AppHandle, inputs: Vec<String>, out: String, which: Option<String>, keep: Vec<usize>) -> CmdResult<serde_json::Value> {
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        sta_apply_pixel(Some(&out), &inputs);
        let emit = |name: &str, v: serde_json::Value| { let _ = app.emit(name, v); };
        crate::sta::placed::run_keep(&inputs, &out, which.as_deref(), &keep, &emit, &base64)
    }).await
}

/// Where the particles of the average `which` of `out` lie on the open file
/// `tomogram` (one of the average's tomograms or its clear companion), in that
/// file's voxels: {places: [{i, pos: [x, y, z], axis: [x, y, z] (where the
/// particle's Z axis points), kind (id or null), score}], radius, open, look,
/// perTomogram: [{name, path, look, n}], kinds: [{id, count}], particles}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_placed(inputs: Vec<String>, out: String, which: Option<String>, tomogram: String) -> CmdResult<serde_json::Value> {
    blocking(move || {
        sta_apply_pixel(Some(&out), &inputs);
        crate::sta::placed::placed(&out, which.as_deref(), &inputs, &tomogram)
    }).await
}

/// The marks saved in an output folder: {marks, size}.
#[cfg(feature = "pro")]
#[tauri::command]
fn sta_marks_load(out: String) -> crate::sta::marks::Saved {
    crate::sta::marks::load(std::path::Path::new(&out))
}

/// Where the seeds of the line, surface and sphere marks are and which way
/// they face, in voxels of the open file `tomogram` (at most 60 per mark):
/// [{mark, kind, voxels?, seeds: [{pos: [x, y, z], axis: [x, y, z]}]}]; `voxels`
/// (membranes only) is how many voxels of the segmentation the strokes take.
#[cfg(feature = "pro")]
#[tauri::command]
fn sta_mark_preview(marks: Vec<crate::sta::marks::Mark>, tomogram: String, size: Option<String>) -> CmdResult<serde_json::Value> {
    crate::sta::marks::preview_marks(&marks, &tomogram, size.as_deref()).map_err(|e| e.to_string())
}

/// Whether membranes can be painted on `tomogram`: {ready, model}. `ready`:
/// the label map beside it has the membrane material (it was segmented);
/// `model`: the segmentation model is set up.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_membrane_status(tomogram: String) -> CmdResult<serde_json::Value> {
    blocking(move || crate::sta::paint::status(&tomogram)).await
}

/// Segments the membranes of `tomogram` into the label map beside it (once;
/// the model must be set up). Reports `sta-progress` {label, done, total};
/// returns {ready, voxels, components, vesicles, seconds}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_membrane_segment(app: AppHandle, tomogram: String) -> CmdResult<serde_json::Value> {
    if crate::membrane::model_path().is_none() {
        return Err("还没有膜分割模型：请先在标签面板的「自动分割膜」里载入一次权重".into());
    }
    let job = StaJob::begin()?;
    blocking(move || {
        let _job = job;
        let progress = |label: &str, done: usize, total: usize| {
            let _ = app.emit("sta-progress", serde_json::json!({ "label": label, "done": done, "total": total }));
        };
        crate::sta::paint::segment(&tomogram, &progress)
    }).await
}

/// The voxels mark number `mark` of `marks` takes on section `z` of
/// `tomogram`, as runs [[y, x0, x1], …] (x1 excluded): the highlight.
/// Empty for other kinds of marks and for marks of another file. With `out`,
/// a painted example whose 三维选择 was made (`sta_paint_shape`) gives what
/// it reaches on that section.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_mark_section(marks: Vec<crate::sta::marks::Mark>, mark: usize, tomogram: String, z: usize, out: Option<String>) -> CmdResult<Vec<[usize; 3]>> {
    blocking(move || match marks.get(mark) {
        Some(m) => crate::sta::paint::section_runs_in(m, &tomogram, z, out.as_deref().filter(|o| !o.is_empty()).map(std::path::Path::new)),
        None => Ok(vec![]),
    }).await
}

/// Follows the painted example `mark` up and down through its file
/// (三维选择; cached under `out`). Reports `sta-paint-progress` {mark, done,
/// total}; a newer call cancels this one. Returns {z, used, voxels, sizeNm,
/// centre, radius, engine ("cut" | "flat"), estimated, ends, endText,
/// sidePng (data URL)}.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_paint_shape(app: AppHandle, out: String, marks: Vec<crate::sta::marks::Mark>, mark: usize, tomogram: String) -> CmdResult<serde_json::Value> {
    blocking(move || {
        let Some(m) = marks.get(mark) else { anyhow::bail!("没有这个例子") };
        if m.tomogram != tomogram {
            anyhow::bail!("这个例子不是涂在这张图上的");
        }
        let progress = |done: usize, total: usize| {
            let _ = app.emit("sta-paint-progress", serde_json::json!({ "done": done, "total": total, "mark": mark }));
        };
        let (sel, px) = crate::sta::deep::shape(std::path::Path::new(&out), m, mark, &progress)?;
        Ok(crate::sta::deep::summary(&sel, px, &base64))
    }).await
}

#[cfg(feature = "pro")]
#[tauri::command]
fn sta_marks_save(out: String, marks: Vec<crate::sta::marks::Mark>, size: Option<String>) -> CmdResult<()> {
    crate::sta::marks::save(std::path::Path::new(&out), &crate::sta::marks::Saved { marks, size }).map_err(|e| e.to_string())
}

/// The label layers of each of `images` (their `<image>.labels.tif`), made with
/// the viewer's label brush: [{image, label, name, structure, color, objects, sections, lines}].
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_label_layers(images: Vec<String>) -> CmdResult<Vec<crate::sta::layers::Layer>> {
    blocking(move || Ok(crate::sta::layers::layers_of(&images))).await
}

/// The marks of the ticked label layers ([[image, label]…]), `sta::layers::marks_of`.
#[cfg(feature = "pro")]
#[tauri::command]
async fn sta_layers_marks(ticked: Vec<(String, u16)>) -> CmdResult<Vec<crate::sta::marks::Mark>> {
    blocking(move || crate::sta::layers::marks_of(&ticked)).await
}

#[cfg(feature = "pro")]
#[tauri::command]
fn sta_cancel() {
    crate::sta::CANCEL.store(true, std::sync::atomic::Ordering::SeqCst);
    crate::membrane::CANCEL.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(feature = "pro")]
static STA_BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "pro")]
struct StaJob;
#[cfg(feature = "pro")]
impl StaJob {
    fn begin() -> CmdResult<Self> {
        use std::sync::atomic::Ordering;
        STA_BUSY.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).map_err(|_| "子断层平均正在运行".to_string())?;
        crate::sta::CANCEL.store(false, Ordering::SeqCst);
        Ok(Self)
    }
}
#[cfg(feature = "pro")]
impl Drop for StaJob {
    fn drop(&mut self) { STA_BUSY.store(false, std::sync::atomic::Ordering::SeqCst); }
}

/// 4D-STEM (Pro): virtual detectors, centre of mass, iDPC; see `stem4d::analyze`.
#[tauri::command]
async fn stem4d_analyze(app: AppHandle, req: crate::stem4d::Req) -> CmdResult<crate::stem4d::Result4d> {
    let img = current(&app.state::<AppState>(), req.token)?;
    blocking(move || crate::stem4d::analyze(&crate::stem4d::ImageFrames { img, c: req.c }, &req)).await
}

/// Finds and measures the particles of one image (Pro); see `particles`.
#[tauri::command]
async fn particles_analyze(app: AppHandle, req: crate::particles::Req) -> CmdResult<crate::particles::Result2> {
    let img = current(&app.state::<AppState>(), req.token)?;
    blocking(move || crate::particles::analyze(&img, &req)).await
}

/// EDS quantification (Pro) of a spectrum; see `spectro::eds`.
#[tauri::command]
async fn eds_quant(req: crate::spectro::EdsReq) -> CmdResult<crate::spectro::EdsResult> {
    blocking(move || crate::spectro::eds(&req)).await
}

/// EELS edge quantification (Pro) of a spectrum; see `spectro::eels`.
#[tauri::command]
async fn eels_quant(req: crate::spectro::EelsReq) -> CmdResult<crate::spectro::EelsResult> {
    blocking(move || crate::spectro::eels(&req)).await
}

/// Finds the spots, centre and 2D lattice of a diffraction pattern.
#[tauri::command]
async fn diffraction_find(app: AppHandle, req: crate::diffraction::FindReq) -> CmdResult<crate::diffraction::Pattern> {
    let img = current(&app.state::<AppState>(), req.token)?;
    blocking(move || crate::diffraction::find(&img, &req)).await
}

/// Zone axes of a unit cell whose spot pattern matches a measured lattice.
#[tauri::command]
async fn diffraction_zones(req: crate::diffraction::ZoneReq) -> CmdResult<Vec<crate::diffraction::Zone>> {
    blocking(move || crate::diffraction::zones(&req)).await
}

/// Writes the aligned stack or sum to a path from `pick_save_path`.
#[tauri::command]
async fn align_save(app: AppHandle, req: crate::align::SaveReq) -> CmdResult<()> {
    #[cfg(feature = "pro")] let job=MotionJob::begin(false)?;
    let img = {
        let state = app.state::<AppState>();
        if !state.save_paths.allowed(&req.path) {
            return Err(format!("不允许写入：{}", req.path));
        }
        current(&state, req.token)?
    };
    blocking(move || {
        let progress = |done, total| {
            let _ = app.emit("align-progress", serde_json::json!({ "done": done, "total": total }));
        };
        #[cfg(feature = "pro")] let _job=job;
        crate::align::save(&img, &req, &progress)
    })
    .await
}

#[tauri::command]
fn align_cancel() {
    #[cfg(feature = "pro")] if MOTION_RUNNING.load(Ordering::SeqCst) {return;}
    crate::align::CANCEL.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Denoising (Pro): the middle of the visible region of one slice, as
/// `denoise::Denoised::to_bytes`.
#[tauri::command]
async fn denoise_preview(app: AppHandle, state: State<'_, AppState>, req: crate::denoise::PreviewReq, compute_id: Option<String>) -> CmdResult<Response> {
    let img = current(&state, req.token)?;
    let d = local_compute(app.clone(), compute_id, move || crate::denoise::preview(&img, &req)).await?;
    Ok(Response::new(d.to_bytes()))
}

/// Writes the denoised slices to a path from `pick_save_path`; reports
/// `denoise-progress` {done, total} and returns the backend used.
#[tauri::command]
async fn denoise_save(app: AppHandle, req: crate::denoise::SaveReq, compute_id: Option<String>) -> CmdResult<String> {
    let img = {
        let state = app.state::<AppState>();
        if !state.save_paths.allowed(&req.path) {
            return Err(format!("不允许写入：{}", req.path));
        }
        current(&state, req.token)?
    };
    local_compute(app.clone(), compute_id, move || {
        let progress = |done, total| {
            let _ = app.emit("denoise-progress", serde_json::json!({ "done": done, "total": total }));
        };
        crate::denoise::save(&img, &req, &progress).map(String::from)
    })
    .await
}

#[tauri::command]
fn denoise_cancel() {
    crate::denoise_nad::cancel();
    crate::denoise::CANCEL.store(true, std::sync::atomic::Ordering::SeqCst);
    #[cfg(feature = "pro")]
    {
        crate::denoise_learn::CANCEL.store(true, std::sync::atomic::Ordering::SeqCst);
        crate::denoise_icosym::cancel();
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct DenoiseTrainReq {
    token: u64,
    c: usize,
    t: usize,
    /// "n2v", "frames" or "neighbours".
    mode: String,
    steps: usize,
    /// Slices averaged on each side first (n2v only).
    #[serde(default)]
    slab: usize,
    /// Pixels averaged in each direction first (1 = none).
    #[serde(default)]
    bin: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DenoiseTrained {
    mode: String,
    /// Images (or pairs) it was trained on.
    images: usize,
    loss: f32,
    backend: String,
    seconds: f32,
    /// Set when the data does not suit the method (correlated noise).
    warning: Option<String>,
    #[cfg(feature = "pro")]
    persistence: crate::trained_models::Persistence,
}

/// Trains the self-supervised denoiser (Pro) on the open image; reports
/// `denoise-train` {step, steps, loss}. The model then serves the
/// "learned" method of `denoise_preview` and `denoise_save`.
#[tauri::command]
async fn denoise_train(app: AppHandle, req: DenoiseTrainReq, compute_id: Option<String>) -> CmdResult<DenoiseTrained> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, req, compute_id);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        use crate::denoise_learn::{Mode, CANCEL, MODEL};
        let img = current(&app.state::<AppState>(), req.token)?;
        CANCEL.store(false, std::sync::atomic::Ordering::SeqCst);
        local_compute(app.clone(), compute_id, move || {
            let started = std::time::Instant::now();
            let info = img.info();
            let (w, h, nz) = (info.width, info.height, info.size_z);
            let mode = match req.mode.as_str() {
                "n2v" => Mode::N2v,
                "frames" => Mode::Frames,
                "neighbours" => Mode::Neighbours,
                m => anyhow::bail!("未知的训练方式 {m}"),
            };
            if mode != Mode::N2v && nz < 2 {
                anyhow::bail!("这种方式需要叠层（至少两层）");
            }
            // At most 16 slices and about 64 M pixels, spread over the stack.
            let most = (64_000_000 / (w * h).max(1)).clamp(1, 16);
            let spread = |n: usize| -> Vec<usize> { let k = n.min(most); (0..k).map(|i| i * n / k).collect() };
            let pairs: Vec<(Vec<f32>, Option<Vec<f32>>)> = match mode {
                Mode::N2v => spread(nz).into_iter().map(|z| Ok((crate::denoise::input(&img, req.c, z, req.t, req.slab)?, None))).collect::<anyhow::Result<_>>()?,
                Mode::Frames => {
                    let [a, b] = crate::denoise::frame_halves(&img, req.c, req.t)?;
                    vec![(a, Some(b))]
                }
                // Neighbouring slices, unaveraged so that their noise stays independent.
                Mode::Neighbours => spread(nz - 1)
                    .into_iter()
                    .map(|z| Ok((crate::denoise::input(&img, req.c, z, req.t, 0)?, Some(crate::denoise::input(&img, req.c, z + 1, req.t, 0)?))))
                    .collect::<anyhow::Result<_>>()?,
            };
            let k = req.bin.clamp(1, 8);
            let (bw, bh) = ((w / k).max(1), (h / k).max(1));
            let shrink = |v: Vec<f32>| crate::denoise_learn::bin(&v, w, h, k).0;
            let pairs: Vec<_> = pairs.into_iter().map(|(a, b)| (shrink(a), b.map(shrink))).collect();
            let cfg = crate::denoise_learn::TrainConfig { steps: req.steps.clamp(20, 20000), ..Default::default() };
            let training_zs: Vec<_> = match mode {
                Mode::N2v => spread(nz), Mode::Frames => (0..nz).collect(), Mode::Neighbours => spread(nz - 1),
            };
            let session = crate::model_store::Session::start(&img, "denoise", req.c, req.t, crate::trained_models::DENOISE,
                serde_json::json!({"requested": req, "effective": {"config": cfg, "mode": mode, "bin": k, "slab": if mode == Mode::N2v { req.slab } else { 0 }, "patch": (cfg.patch.min(bw).min(bh) / 4 * 4).max(4), "trainingWidth": bw, "trainingHeight": bh, "optimizer": "Adam", "learningRateSchedule": "cosine", "loss": "masked MSE"}, "trainingSlices": training_zs, "trainingImages": pairs.len()}))?;
            let last_checkpoint = std::cell::Cell::new(None::<std::time::Instant>);
            let app2 = app.clone();
            // The network so far serves the preview while it trains
            // (`denoise-live`); the earlier model comes back if it fails.
            let before = MODEL.lock().unwrap().clone();
            let source = info.name.clone();
            let trained = crate::classify::on_device(|dev| {
                crate::denoise_learn::train_live(
                    dev,
                    &pairs,
                    bw,
                    bh,
                    mode,
                    &cfg,
                    |step, steps, loss| {
                        let _ = app2.emit("denoise-train", serde_json::json!({ "step": step, "steps": steps, "loss": loss }));
                    },
                    &mut |net, mean, std, step, loss| {
                        let model = Arc::new(crate::denoise_learn::Learned { net, mode, mean, std, loss, source: source.clone(), bin: k });
                        if last_checkpoint.get().is_none_or(|at| at.elapsed().as_secs() >= 30) {
                            let p = crate::trained_models::Persistence::from_result(crate::trained_models::save_denoise(&session, &model, false, serde_json::json!({"step": step, "totalSteps": cfg.steps}), &format!("{dev:?}")));
                            checkpoint_event(&app2, req.token, "denoise", req.c, req.t, &p);
                            last_checkpoint.set(Some(std::time::Instant::now()));
                        }
                        *MODEL.lock().unwrap() = Some(model);
                        let _ = app2.emit("denoise-live", ());
                    },
                )
            });
            let ((net, mean, std, loss), backend) = match trained {
                Ok(r) => r,
                Err(e) => {
                    *MODEL.lock().unwrap() = before;
                    let _ = session.clear_partial();
                    return Err(e);
                }
            };
            let model = Arc::new(crate::denoise_learn::Learned { net, mode, mean, std, loss, source: info.name.clone(), bin: k });
            let persistence = crate::trained_models::Persistence::from_result(crate::trained_models::save_denoise(&session, &model, true, serde_json::json!({"step": cfg.steps, "totalSteps": cfg.steps}), backend));
            *MODEL.lock().unwrap() = Some(model);
            // Self-supervision assumes noise independent from pixel to pixel.
            let corr = crate::denoise::noise_correlation(&pairs[0].0, bw, bh);
            let warning = (corr.abs() > 0.15).then(|| format!("这份数据的噪声在相邻像素间相关（{corr:+.2}），可能已经滤过波或插值过；自监督降噪对这种数据效果有限"));
            let out = DenoiseTrained { mode: req.mode, images: pairs.len(), loss, backend: backend.to_string(), seconds: started.elapsed().as_secs_f32(), warning, persistence };
            eprintln!("denoise_train: {} on {} images, loss {:.4}, {} in {:.1} s", out.mode, out.images, out.loss, out.backend, out.seconds);
            crate::compute::report("自监督训练", backend, None);
            Ok(out)
        })
        .await
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct IcoSymTrainReq {
    token: u64,
    c: usize,
    t: usize,
    #[serde(default = "default_icosym_steps")]
    steps: usize,
    #[serde(default)]
    rh_guard: bool,
    #[serde(default)]
    even_path: Option<String>,
    #[serde(default)]
    odd_path: Option<String>,
}

fn default_icosym_steps() -> usize {
    150
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct IcoSymTrained {
    params: usize,
    steps: usize,
    loss: f32,
    has_halves: bool,
    rh_guard: bool,
    source: String,
    backend: String,
    seconds: f32,
    #[cfg(feature = "pro")]
    persistence: crate::trained_models::Persistence,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct IcoSymModelInfo {
    params: usize,
    steps: usize,
    source: String,
    has_halves: bool,
    rh_guard: bool,
    path: String,
}

/// Trains unified zero-phase `IcoSym-3D` (68k params) on the open 3D tomogram;
/// auto-discovers sibling `_even/_odd` halves when available, else uses exact
/// zero-phase Z-interleaved self-supervision.
#[tauri::command]
async fn denoise_icosym_train(app: AppHandle, req: IcoSymTrainReq, compute_id: Option<String>) -> CmdResult<IcoSymTrained> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, req, compute_id);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        use crate::denoise_icosym as ico;
        let img = current(&app.state::<AppState>(), req.token)?;
        ico::clear_cancel();
        local_compute(app.clone(), compute_id, move || {
            let started = std::time::Instant::now();
            let info = img.info().clone();
            if info.is_rgb || info.size_z < 16 {
                anyhow::bail!("IcoSym-3D 三维降噪需要至少 16 层的灰度三维体数据（当前 {} 层）", info.size_z);
            }
            let (vol, dims) = ico::read_open_volume(&img, req.c, req.t)?;
            let halves_paths = match (req.even_path.as_deref(), req.odd_path.as_deref()) {
                (Some(e), Some(o)) if !e.is_empty() && !o.is_empty() => Some((PathBuf::from(e), PathBuf::from(o))),
                _ => ico::discover_sibling_halves(Path::new(&info.path)),
            };
            let (ev, od, train_dims, has_halves) = if let Some((ep, op)) = halves_paths {
                let open_h = |p: &Path| -> anyhow::Result<Vec<f32>> {
                    let src = crate::formats::open(p)?;
                    let hi = src.info().clone();
                    if [hi.width, hi.height, hi.size_z] != dims {
                        anyhow::bail!("奇偶半断层尺寸与主断层不一致");
                    }
                    let h_img = crate::image::OpenImage::new(0, src, 0);
                    Ok(ico::read_open_volume(&h_img, 0, 0)?.0)
                };
                (open_h(&ep)?, open_h(&op)?, dims, true)
            } else {
                let (a, b, sdims) = ico::split_single_volume_for_self_supervised(&vol, dims)?;
                (a, b, sdims, false)
            };
            drop(vol);

            let cfg = ico::IcoSymConfig::for_dims(train_dims, req.steps.clamp(20, 2000), [-60.0, 60.0]);
            let session = crate::model_store::Session::start(
                &img,
                "icosym",
                req.c,
                req.t,
                crate::trained_models::ICOSYM,
                serde_json::json!({
                    "requested": req,
                    "effective": { "config": cfg, "hasHalves": has_halves, "rhGuard": req.rh_guard, "dims": dims, "trainDims": train_dims }
                }),
            )?;
            let app2 = app.clone();
            let (trained, backend) = crate::classify::on_device(|dev| {
                crate::ctf_gpu::guarded(|| {
                    ico::train_icosym_with_progress(dev, &[ev.as_slice(), od.as_slice()], train_dims, &cfg, &mut |step, steps, loss| {
                        let _ = app2.emit("denoise-train", serde_json::json!({ "step": step, "steps": steps, "loss": loss }));
                    })
                })?
            })?;
            let params = trained.report.param_count;
            let loss = trained.report.best_val_loss;
            let active = ico::set_active_model(trained, info.name.clone(), has_halves, req.rh_guard);
            *img.denoise_icosym.lock().unwrap() = None;
            let persistence = crate::trained_models::Persistence::from_result(crate::trained_models::save_icosym(
                &session,
                &active,
                true,
                serde_json::json!({ "step": cfg.steps, "totalSteps": cfg.steps }),
                backend,
            ));
            let out = IcoSymTrained {
                params,
                steps: cfg.steps,
                loss,
                has_halves,
                rh_guard: req.rh_guard,
                source: info.name.clone(),
                backend: backend.to_string(),
                seconds: started.elapsed().as_secs_f32(),
                persistence,
            };
            crate::compute::report("IcoSym-3D 三维训练", backend, None);
            Ok(out)
        })
        .await
    }
}

/// Loads a portable `0.27 MB` `.icosym` model (or `.tmv-models/.../model.json`) into
/// memory for instant ~2s Zero-Shot inference on any open 3D tomogram.
#[tauri::command]
async fn denoise_icosym_load(app: AppHandle, path: String, token: Option<u64>) -> CmdResult<IcoSymModelInfo> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, path, token);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        blocking(move || {
            let dev = burn::tensor::Device::flex();
            let loaded = crate::denoise_icosym::load_icosym_bundle(&dev, Path::new(&path))?;
            let info = IcoSymModelInfo {
                params: loaded.model.report.param_count,
                steps: loaded.model.cfg.steps,
                source: loaded.source.clone(),
                has_halves: loaded.has_halves,
                rh_guard: loaded.rh_guard,
                path: path.clone(),
            };
            let active = Arc::new(loaded);
            *crate::denoise_icosym::MODEL.lock().unwrap() = Some(active);
            if let Some(tok) = token {
                if let Ok(img) = current(&app.state::<AppState>(), tok) {
                    *img.denoise_icosym.lock().unwrap() = None;
                }
            }
            Ok(info)
        })
        .await
    }
}

/// Exports the active in-memory `IcoSym-3D` model to a portable single-file `.icosym` archive.
#[tauri::command]
async fn denoise_icosym_export(app: AppHandle, path: String) -> CmdResult<String> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, path);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        {
            let state = app.state::<AppState>();
            if !state.save_paths.allowed(&path) {
                return Err(format!("不允许写入：{path}"));
            }
        }
        blocking(move || {
            let Some(active) = crate::denoise_icosym::MODEL.lock().unwrap().clone() else {
                anyhow::bail!("当前没有可导出的 IcoSym-3D 模型，请先训练或加载模型");
            };
            crate::denoise_icosym::save_icosym_bundle(&active, Path::new(&path))?;
            Ok(path)
        })
        .await
    }
}

#[tauri::command]
async fn pick_icosym_model(app: AppHandle, dir: String) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    let mut dialog = app.dialog().file().add_filter("IcoSym-3D 模型", &["icosym", "json"]);
    if !dir.is_empty() {
        dialog = dialog.set_directory(dir);
    }
    dialog.blocking_pick_file().and_then(|f| f.into_path().ok()).map(|p| p.to_string_lossy().into_owned())
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
#[cfg_attr(not(feature = "pro"), allow(dead_code))]
struct WedgeReq {
    token: u64,
    c: usize,
    t: usize,
    bin: usize,
    #[cfg(feature = "pro")]
    #[serde(default)]
    geometry: Option<crate::wedge::Geometry>,
    #[cfg(feature = "pro")]
    #[serde(default)]
    config: Option<crate::wedge::TrainConfig>,
}

/// Missing-wedge correction (Pro): measures the beam axis, tilt axis and
/// tilt range from the open stack's power spectrum.
#[tauri::command]
async fn wedge_detect(app: AppHandle, req: WedgeReq) -> CmdResult<serde_json::Value> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, req);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let img = current(&app.state::<AppState>(), req.token)?;
        crate::wedge::CANCEL.store(false, std::sync::atomic::Ordering::SeqCst);
        blocking(move || {
            let (vol, _, _) = crate::wedge::volume(&img, req.c, req.t, req.bin)?;
            Ok(serde_json::to_value(crate::wedge::detect(&vol))?)
        })
        .await
    }
}

/// Trains the missing-wedge network on the open stack; reports
/// `wedge-train` (`wedge::Progress`). Then `wedge_preview` and `wedge_save`.
#[tauri::command]
async fn wedge_train(app: AppHandle, req: WedgeReq) -> CmdResult<serde_json::Value> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, req);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        use crate::wedge::{CANCEL, MODEL};
        let img = current(&app.state::<AppState>(), req.token)?;
        CANCEL.store(false, std::sync::atomic::Ordering::SeqCst);
        blocking(move || {
            let started = std::time::Instant::now();
            let Some(g) = req.geometry else { anyhow::bail!("缺少倾转几何") };
            let cfg = req.config.clone().unwrap_or_default();
            let (vol, mean, std) = crate::wedge::volume(&img, req.c, req.t, req.bin)?;
            let vol = if cfg.smooth > 0.0 { Arc::new(crate::wedge::smooth(&vol, cfg.smooth)) } else { vol };
            // Cubes no larger than the volume's thinnest side allows.
            let mut cfg = cfg;
            while cfg.cube > 16 && vol.n.iter().any(|&k| k < cfg.cube) {
                cfg.cube /= 2;
            }
            let session = crate::model_store::Session::start(&img, "wedge", req.c, req.t, crate::trained_models::WEDGE,
                serde_json::json!({"requested": req, "effective": {"config": cfg, "geometry": g, "bin": req.bin.max(1), "algorithm": "IsoNet-style single-volume", "optimizer": "Adam", "learningRateSchedule": "cosine with 0.1 floor", "loss": "interior L1"}, "trainingSliceRange": [0, img.info().size_z.saturating_sub(1)]}))?;
            let last_progress = std::cell::Cell::new((0usize, 0usize, 0f32));
            let app2 = app.clone();
            let pixel_a = crate::align::pixel_a(img.info());
            let before = MODEL.lock().unwrap().clone();
            let trained = crate::classify::on_device(|dev| {
                crate::wedge::train_live(dev, &vol, &g, &cfg, |p| {
                    last_progress.set((p.iteration, p.step, p.loss));
                    let _ = app2.emit("wedge-train", p);
                }, &mut |net| {
                    let (iteration, step, loss) = last_progress.get();
                    let model = Arc::new(crate::wedge::Trained { net, vol: vol.clone(), geometry: g, bin: req.bin.max(1), mean, std, loss, token: req.token, pixel_a, c: req.c, t: req.t });
                    let p = crate::trained_models::Persistence::from_result(crate::trained_models::save_wedge(&session, &model, false, serde_json::json!({"iteration": iteration, "iterations": cfg.iterations, "step": step, "stepsPerIteration": cfg.steps}), &format!("{dev:?}")));
                    checkpoint_event(&app2, req.token, "wedge", req.c, req.t, &p);
                    *MODEL.lock().unwrap() = Some(model);
                    let _ = app2.emit("wedge-live", ());
                })
            });
            let ((net, loss), backend) = match trained {
                Ok(r) => r,
                Err(e) => {
                    *MODEL.lock().unwrap() = before;
                    let _ = session.clear_partial();
                    return Err(e);
                }
            };
            let model = Arc::new(crate::wedge::Trained { net, vol: vol.clone(), geometry: g, bin: req.bin.max(1), mean, std, loss, token: req.token, pixel_a, c: req.c, t: req.t });
            let persistence = crate::trained_models::Persistence::from_result(crate::trained_models::save_wedge(&session, &model, true, serde_json::json!({"iteration": cfg.iterations, "iterations": cfg.iterations, "step": cfg.steps, "stepsPerIteration": cfg.steps}), backend));
            *MODEL.lock().unwrap() = Some(model);
            let seconds = started.elapsed().as_secs_f32();
            eprintln!("wedge_train: {:?} cube {} × {} {} it × {} steps, loss {loss:.4}, {backend} in {seconds:.1} s", vol.n, cfg.cube, cfg.count, cfg.iterations, cfg.steps);
            Ok(serde_json::json!({ "loss": loss, "backend": backend, "seconds": seconds, "dims": vol.n, "cube": cfg.cube, "persistence": persistence }))
        })
        .await
    }
}

/// A corrected slice of the trained stack, as `wedge::preview` lays it out.
#[tauri::command]
async fn wedge_preview(req: serde_json::Value) -> CmdResult<Response> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = req;
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let req: crate::wedge::PreviewReq = serde_json::from_value(req).map_err(err)?;
        let Some(m) = crate::wedge::MODEL.lock().unwrap().clone() else { return Err("还没有训练网络".into()) };
        let bytes = blocking(move || crate::wedge::preview(&m, &req)).await?;
        Ok(Response::new(bytes))
    }
}

/// Writes the whole corrected volume to a path from `pick_save_path`;
/// reports `wedge-progress` {done, total}; returns the backend.
#[tauri::command]
async fn wedge_save(window: WebviewWindow, app: AppHandle, token: u64, path: String) -> CmdResult<String> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (window, app, token, path);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        if !app.state::<AppState>().save_paths.allowed(&path) {
            return Err(format!("不允许写入：{path}"));
        }
        if !app.state::<AppState>().current.lock().unwrap().get(window.label()).is_some_and(|img| img.token == token) {
            return Err("图像已切换，请在当前图像上训练后保存".into());
        }
        let Some(m) = crate::wedge::MODEL.lock().unwrap().clone() else { return Err("还没有训练网络".into()) };
        blocking(move || {
            let progress = |done, total| {
                let _ = app.emit("wedge-progress", serde_json::json!({ "done": done, "total": total }));
            };
            crate::wedge::save(&m, token, &path, &progress).map(String::from)
        })
        .await
    }
}

#[tauri::command]
fn wedge_cancel() {
    #[cfg(feature = "pro")]
    crate::wedge::CANCEL.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[tauri::command]
async fn pick_save_path(
    app: AppHandle,
    state: State<'_, AppState>,
    dir: String,
    name: String,
    filter: Option<String>,
    exts: Option<Vec<String>>,
) -> CmdResult<Option<String>> {
    use tauri_plugin_dialog::DialogExt;
    let exts = exts.unwrap_or_else(|| vec!["png".into()]);
    let exts: Vec<&str> = exts.iter().map(String::as_str).collect();
    let path = app
        .dialog()
        .file()
        .add_filter(filter.as_deref().unwrap_or("PNG"), &exts)
        .set_directory(dir)
        .set_file_name(name)
        .blocking_save_file()
        .and_then(|f| f.into_path().ok())
        .map(|p| p.to_string_lossy().into_owned());
    if let Some(p) = &path {
        state.save_paths.allow(p);
    }
    Ok(path)
}

#[tauri::command]
async fn pick_folder(app: AppHandle, dir: String) -> Option<String> {
    // Android: the system tree picker; the Kotlin side turns it into a path.
    #[cfg(target_os = "android")]
    {
        let _ = dir;
        android::pick_folder(&app)
    }
    #[cfg(not(target_os = "android"))]
    {
        use tauri_plugin_dialog::DialogExt;
        tauri::async_runtime::spawn_blocking(move || {
            let dialog = app.dialog().file();
            let dialog = if dir.is_empty() { dialog } else { dialog.set_directory(dir) };
            dialog.blocking_pick_folder()
                .and_then(|f| f.into_path().ok())
                .map(|p| p.to_string_lossy().into_owned())
        }).await.ok().flatten()
    }
}

/// The folder button: an image or a folder of slices from one panel. Only the
/// macOS panel can choose both; elsewhere the UI asks first and this is the
/// plain file dialog.
#[tauri::command]
async fn pick_open(app: AppHandle, dir: String) -> Option<String> {
    #[cfg(target_os = "macos")]
    return pick_open_mac(&app, dir);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = dir;
        pick_file(app).await
    }
}

#[cfg(target_os = "macos")]
fn pick_open_mac(app: &AppHandle, dir: String) -> Option<String> {
    let mut exts = formats::extensions();
    if cfg!(feature = "pro") { exts.push("tmvmerge".into()); }
    let (tx, rx) = std::sync::mpsc::channel();
    app.run_on_main_thread(move || {
        use objc2::MainThreadMarker;
        use objc2_app_kit::{NSModalResponseOK, NSOpenPanel};
        use objc2_foundation::{NSArray, NSString, NSURL};
        let Some(mtm) = MainThreadMarker::new() else { return };
        let panel = NSOpenPanel::openPanel(mtm);
        panel.setCanChooseFiles(true);
        panel.setCanChooseDirectories(true);
        panel.setAllowsMultipleSelection(false);
        // Only image files are selectable; every folder stays selectable too.
        let types: Vec<_> = exts.iter().map(|e| NSString::from_str(e)).collect();
        #[allow(deprecated)]
        panel.setAllowedFileTypes(Some(&NSArray::from_retained_slice(&types)));
        if !dir.is_empty() {
            panel.setDirectoryURL(Some(&NSURL::fileURLWithPath(&NSString::from_str(&dir))));
        }
        let picked = if panel.runModal() == NSModalResponseOK { panel.URL() } else { None };
        let _ = tx.send(picked.and_then(|u| u.path()).map(|p| p.to_string()));
    })
    .ok()?;
    rx.recv().ok().flatten()
}

/// Opens a folder in Finder / Explorer / the file manager.
#[tauri::command]
fn open_folder(path: String) -> CmdResult<()> {
    use std::process::Command;
    #[cfg(target_os = "macos")]
    let mut cmd = Command::new("open");
    #[cfg(windows)]
    let mut cmd = Command::new("explorer");
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = Command::new("xdg-open");
    cmd.arg(&path).spawn().map(|_| ()).map_err(err)
}

/// First `<stem>.png`, `<stem>-2.png`, ... that does not exist yet.
#[tauri::command]
fn free_path(state: State<'_, AppState>, dir: String, stem: String) -> String {
    let dir = PathBuf::from(dir);
    let mut p = dir.join(format!("{stem}.png"));
    let mut i = 2;
    while p.exists() {
        p = dir.join(format!("{stem}-{i}.png"));
        i += 1;
    }
    let p = p.to_string_lossy().into_owned();
    state.save_paths.allow(&p);
    p
}

/// Annotations drawn on an image are kept next to it, e.g.
/// `cell.tif` → `cell.tif.annot.json`; the other images of a file that holds
/// several get their own file (`project.lif.series3.annot.json` for the third).
fn annot_path(image: &str, series: Option<usize>) -> PathBuf {
    match series {
        Some(s) if s > 0 => PathBuf::from(format!("{image}.series{}.annot.json", s + 1)),
        _ => PathBuf::from(format!("{image}.annot.json")),
    }
}

#[tauri::command]
fn read_annotations(image: String, series: Option<usize>) -> Option<String> {
    std::fs::read_to_string(annot_path(&image, series)).ok()
}

/// Writes the annotations file, or removes it when `json` is empty.
#[tauri::command]
fn write_annotations(window: WebviewWindow, state: State<'_, AppState>, image: String, series: Option<usize>, json: String) -> CmdResult<()> {
    let current = state.current.lock().unwrap();
    let info = current.get(window.label()).map(|img| img.info());
    let path = checked_annot_path(info.map(|i| (i.path.as_str(), i.series_index)), &image, series)?;
    write_annotations_at(&path, &json)
}

fn checked_annot_path(opened: Option<(&str, usize)>, image: &str, series: Option<usize>) -> CmdResult<PathBuf> {
    match opened {
        Some((path, index)) if path == image && index == series.unwrap_or(0) => Ok(annot_path(path, Some(index))),
        _ => Err("只能保存当前窗口已打开图像的标注".into()),
    }
}

fn write_annotations_at(path: &Path, json: &str) -> CmdResult<()> {
    if json.is_empty() {
        return match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(err(e)),
            _ => Ok(()),
        };
    }
    // Write to a temporary file first so a crash never leaves half a file.
    let tmp = path.with_extension("json.tmp");
    // Never follow a pre-existing temporary-file symlink.
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp).map_err(err)?;
    let result = file.write_all(json.as_bytes()).and_then(|_| {
        drop(file);
        std::fs::rename(&tmp, path)
    });
    if result.is_err() { let _ = std::fs::remove_file(&tmp); }
    result.map_err(err)
}

pub(crate) fn percent_decode(s: &str) -> String {
    fn hex(c: u8) -> Option<u8> {
        (c as char).to_digit(16).map(|d| d as u8)
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h << 4 | l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Writes the raw request body to the percent-encoded path in `x-path`,
/// which must come from `pick_save_path` or `free_path`.
#[tauri::command]
fn save_file(state: State<'_, AppState>, request: tauri::ipc::Request<'_>) -> CmdResult<()> {
    let tauri::ipc::InvokeBody::Raw(data) = request.body() else {
        return Err("expected binary body".into());
    };
    let path = request
        .headers()
        .get("x-path")
        .and_then(|v| v.to_str().ok())
        .map(percent_decode)
        .ok_or("missing path")?;
    if !state.save_paths.allowed(&path) {
        return Err(format!("不允许写入：{path}"));
    }
    std::fs::write(&path, data).map_err(err)
}

#[tauri::command]
async fn find_models(path: String) -> Vec<String> {
    imod::find_for(Path::new(&path))
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect()
}

#[tauri::command]
async fn load_model(path: String) -> CmdResult<imod::Model> {
    blocking(move || imod::load(Path::new(&path))).await
}

/// Loads a PDB / mmCIF atomic structure and meshes its protein (CA) / nucleic (P)
/// backbones as smooth 3D tubes registered to the open image's voxel grid.
#[tauri::command]
async fn pdb_overlay_mesh(
    state: State<'_, AppState>,
    token: u64,
    path: String,
    radius_a: Option<f32>,
    pixel_size_a: Option<[f32; 3]>,
) -> CmdResult<Response> {
    let img = current(&state, token)?;
    let info = img.info().clone();
    let bytes = blocking(move || {
        let dims = [info.width, info.height, info.size_z];
        let unit_scale = match info.unit.trim() {
            "nm" => 10.0f64,
            "µm" | "μm" | "um" => 10_000.0f64,
            _ => 1.0f64,
        };
        let apix_a = match pixel_size_a {
            Some(p) if p[0] > 0.0 && p[1] > 0.0 && p[2] > 0.0 => p,
            _ => match info.pixel_size {
                Some([x, y, z]) if x > 0.0 && y > 0.0 => [
                    (x * unit_scale) as f32,
                    (y * unit_scale) as f32,
                    ((if z > 0.0 { z } else { x }) * unit_scale) as f32,
                ],
                _ => [1.0, 1.0, 1.0],
            },
        };
        let origin_a = crate::formats::mrc::read_mrc_origin(Path::new(&info.path));
        let mesh = crate::pdb_mesh::load_and_mesh(
            Path::new(&path),
            dims,
            apix_a,
            origin_a,
            radius_a.unwrap_or(4.0),
        )?;
        mesh.encode()
    })
    .await?;
    Ok(Response::new(bytes))
}

fn density_cache_entry(state: &AppState, token: u64) -> Arc<Mutex<DensityDocCache>> {
    let mut map = state.density.lock().unwrap();
    map.entry(token)
        .or_insert_with(|| Arc::new(Mutex::new(DensityDocCache::default())))
        .clone()
}

/// Extracts a raw-density Flying-Edges isosurface (+ connected components & optional Color Zone)
/// from the open volume and returns a `TMVM` v2 binary payload. No label map required!
#[tauri::command]
async fn density_iso(
    state: State<'_, AppState>,
    req: crate::iso_pipeline::DensityIsoReq,
) -> CmdResult<Response> {
    let img = current(&state, req.token)?;
    let entry = density_cache_entry(&state, req.token);
    let cancel = Arc::new(AtomicBool::new(false));
    let cached_grid = {
        let mut guard = entry.lock().unwrap();
        if let Some(prev) = guard.cancel.replace(cancel.clone()) {
            prev.store(true, Ordering::Relaxed);
        }
        guard.grid.clone()
    };
    let labels_arc = state.labels.lock().unwrap().get(&req.token).cloned();
    let struct_cache_snap = if let Some(crate::iso_pipeline::IsoColorSpec::Pdb { ref path, .. }) = req.color {
        state.structures.lock().unwrap().get(path).cloned()
    } else {
        None
    };
    let mesh_id = (state.iso_mesh_seq.fetch_add(1, Ordering::Relaxed) + 1) as u32;

    let (grid, cached, bytes, parsed_struct) = blocking(move || {
        let info = img.info();
        let (w, h, d) = (info.width, info.height, info.size_z);
        let roi = match req.roi {
            Some([x0, y0, z0, x1, y1, z1]) => [
                x0.min(w.saturating_sub(2)),
                y0.min(h.saturating_sub(2)),
                z0.min(d.saturating_sub(2)),
                x1.clamp(x0.min(w.saturating_sub(2)) + 2, w),
                y1.clamp(y0.min(h.saturating_sub(2)) + 2, h),
                z1.clamp(z0.min(d.saturating_sub(2)) + 2, d),
            ],
            None => [0, 0, 0, w, h, d],
        };
        let (rw, rh, rd) = (roi[3] - roi[0], roi[4] - roi[1], roi[5] - roi[2]);
        let bin = match req.bin_override {
            Some([a, b]) if a >= 1 && b >= 1 => [a, b],
            _ => {
                let (f, fz) = crate::volume::factors(rw, rh, rd, crate::density_grid::MAX_ISO_VOXELS);
                [f, fz]
            }
        };
        let want_key = crate::density_grid::GridKey {
            token: req.token,
            c: req.c,
            t: req.t,
            roi,
            bin,
            smooth_milli: (req.smooth_sigma.max(0.0) * 1000.0).round() as u32,
        };
        let grid = match cached_grid {
            Some(g) if g.key == want_key => g,
            _ => Arc::new(crate::density_grid::DensityGrid::load(
                &img,
                req.token,
                req.c,
                req.t,
                req.roi,
                req.bin_override,
                req.smooth_sigma,
                req.apix_override,
                &cancel,
            )?),
        };

        let mut newly_parsed: Option<(String, Arc<crate::pdb_mesh::Structure>)> = None;
        let structure_opt: Option<Arc<crate::pdb_mesh::Structure>> =
            if let Some(crate::iso_pipeline::IsoColorSpec::Pdb { ref path, .. }) = req.color {
                if let Some(s) = struct_cache_snap {
                    Some(s)
                } else {
                    let s = Arc::new(crate::pdb_mesh::parse_structure(Path::new(path))?);
                    newly_parsed = Some((path.clone(), s.clone()));
                    Some(s)
                }
            } else {
                None
            };

        let aux_vol: Option<crate::density_grid::DensityGrid> =
            if let Some(crate::iso_pipeline::IsoColorSpec::Volume { ref path, .. }) = req.color {
                let aux_img = OpenImage::new(0, crate::formats::open(Path::new(path))?, 128 << 20);
                Some(crate::density_grid::DensityGrid::load(
                    &aux_img,
                    0,
                    0,
                    0,
                    None,
                    None,
                    0.0,
                    None,
                    &cancel,
                )?)
            } else {
                None
            };

        let labels_guard = labels_arc.as_ref().map(|a| a.lock().unwrap());
        let labels_ref = labels_guard.as_ref().map(|e| &e.labels);
        let (cached, bytes) = crate::iso_pipeline::build_density_iso(
            grid.clone(),
            mesh_id,
            &req,
            labels_ref,
            structure_opt.as_deref(),
            aux_vol.as_ref(),
            &cancel,
        )?;
        Ok((grid, Arc::new(cached), bytes, newly_parsed))
    })
    .await?;

    if let Some((path, st)) = parsed_struct {
        let mut smap = state.structures.lock().unwrap();
        if smap.len() >= 16 {
            smap.clear();
        }
        smap.insert(path, st);
    }
    {
        let mut guard = entry.lock().unwrap();
        guard.grid = Some(grid);
        guard.iso = Some(cached);
    }
    Ok(Response::new(bytes))
}

/// Recolors the cached raw-density isosurface (Uniform / Labels / PDB / Scalar / Volume)
/// without re-extracting triangles, returning an updated `TMVM` v2 payload.
#[tauri::command]
async fn density_iso_recolor(
    state: State<'_, AppState>,
    token: u64,
    color: crate::iso_pipeline::IsoColorSpec,
) -> CmdResult<Response> {
    let entry = density_cache_entry(&state, token);
    let prev = entry
        .lock()
        .unwrap()
        .iso
        .clone()
        .ok_or_else(|| "尚未提取等值面，请先生成密度等值面".to_string())?;
    let labels_arc = state.labels.lock().unwrap().get(&token).cloned();
    let struct_cache_snap = if let crate::iso_pipeline::IsoColorSpec::Pdb { ref path, .. } = color {
        state.structures.lock().unwrap().get(path).cloned()
    } else {
        None
    };

    let (updated, bytes, newly_parsed) = blocking(move || {
        let mut newly_parsed = None;
        let structure_opt = if let crate::iso_pipeline::IsoColorSpec::Pdb { ref path, .. } = color {
            if let Some(s) = struct_cache_snap {
                Some(s)
            } else {
                let s = Arc::new(crate::pdb_mesh::parse_structure(Path::new(path))?);
                newly_parsed = Some((path.clone(), s.clone()));
                Some(s)
            }
        } else {
            None
        };
        let cancel = AtomicBool::new(false);
        let aux_vol = if let crate::iso_pipeline::IsoColorSpec::Volume { ref path, .. } = color {
            let aux_img = OpenImage::new(0, crate::formats::open(Path::new(path))?, 128 << 20);
            Some(crate::density_grid::DensityGrid::load(
                &aux_img, 0, 0, 0, None, None, 0.0, None, &cancel,
            )?)
        } else {
            None
        };
        let labels_guard = labels_arc.as_ref().map(|a| a.lock().unwrap());
        let labels_ref = labels_guard.as_ref().map(|e| &e.labels);
        let (new_color, mode_name) = crate::iso_pipeline::apply_color_spec(
            &prev.pos,
            &prev.tri,
            &prev.grid,
            &color,
            labels_ref,
            structure_opt.as_deref(),
            aux_vol.as_ref(),
        )?;
        let other_rgb = match &color {
            crate::iso_pipeline::IsoColorSpec::Labels { other_rgb, .. }
            | crate::iso_pipeline::IsoColorSpec::Pdb { other_rgb, .. }
            | crate::iso_pipeline::IsoColorSpec::Scalar { other_rgb, .. }
            | crate::iso_pipeline::IsoColorSpec::Volume { other_rgb, .. } => *other_rgb,
            crate::iso_pipeline::IsoColorSpec::Uniform { .. } => prev.other_rgb,
        };
        let updated = crate::iso_pipeline::CachedIsoMesh {
            mesh_id: prev.mesh_id,
            grid: prev.grid.clone(),
            pos: prev.pos.clone(),
            nrm: prev.nrm.clone(),
            tri: prev.tri.clone(),
            comp: prev.comp.clone(),
            ctab: prev.ctab.clone(),
            color: new_color,
            color_mode: mode_name,
            other_rgb,
            requested_level: prev.requested_level,
            level: prev.level,
            sigma: prev.sigma,
            sign: prev.sign,
            volume_frac: prev.volume_frac,
            stride: prev.stride,
            cap: prev.cap,
            smooth_sigma: prev.smooth_sigma,
            dust_max_size: prev.dust_max_size,
            elapsed_ms: prev.elapsed_ms,
        };
        let bytes = updated.encode_tmvm()?;
        Ok((Arc::new(updated), bytes, newly_parsed))
    })
    .await?;

    if let Some((path, st)) = newly_parsed {
        let mut smap = state.structures.lock().unwrap();
        if smap.len() >= 16 {
            smap.clear();
        }
        smap.insert(path, st);
    }
    entry.lock().unwrap().iso = Some(updated);
    Ok(Response::new(bytes))
}

/// Exports the cached raw-density isosurface as a colored binary glTF 2.0 (`.glb`)
/// with per-zone named nodes or a vertex-colored `.obj`, honoring the active Hide-Dust filter.
#[tauri::command]
async fn density_iso_export(
    state: State<'_, AppState>,
    token: u64,
    path: String,
    filter: crate::mesh_components::DustFilter,
    scale: [f32; 3],
    unit: String,
) -> CmdResult<crate::mesh_export::ExportStats> {
    if !state.save_paths.allowed(&path) {
        return Err(format!("不允许写入：{path}"));
    }
    let entry = density_cache_entry(&state, token);
    let cached = entry
        .lock()
        .unwrap()
        .iso
        .clone()
        .ok_or_else(|| "尚未提取等值面，请先生成密度等值面".to_string())?;
    blocking(move || cached.export_mesh_file(Path::new(&path), &filter, scale, &unit)).await
}

/// Loads a PDB / mmCIF structure and returns a `TMVM` v2 payload (Cartoon Ribbons,
/// Tube, or Goodsell/vdW Spheres) in native Ångström coordinates with `molToPixel` metadata.
#[tauri::command]
async fn molecule_mesh(
    state: State<'_, AppState>,
    token: u64,
    path: String,
    repr: crate::pdb_mesh::MolRepresentation,
    color_mode: crate::pdb_mesh::MolColorMode,
    apix_override: Option<[f32; 3]>,
    transform: Option<crate::geom3::Mat4d>,
) -> CmdResult<Response> {
    let img = current(&state, token)?;
    let cached_st = state.structures.lock().unwrap().get(&path).cloned();
    let mesh_id = (state.iso_mesh_seq.fetch_add(1, Ordering::Relaxed) + 1) as u32;
    let path_clone = path.clone();

    let (bytes, newly_parsed) = blocking(move || {
        let info = img.info();
        let dims = [info.width as u32, info.height as u32, info.size_z as u32];
        let (apix_a, origin_a) = crate::iso_pipeline::image_physical_frame(&img, apix_override);
        let t = transform.unwrap_or(crate::geom3::MAT4_IDENTITY);
        let (st, newly) = match cached_st {
            Some(s) => (s, None),
            None => {
                let s = Arc::new(crate::pdb_mesh::parse_structure(Path::new(&path_clone))?);
                (s.clone(), Some(s))
            }
        };
        let bytes = crate::pdb_mesh::encode_structure_tmvm_in_frame(
            &st, dims, apix_a, origin_a, &t, mesh_id, &repr, color_mode,
        )?;
        Ok((bytes, newly))
    })
    .await?;

    if let Some(st) = newly_parsed {
        let mut smap = state.structures.lock().unwrap();
        if smap.len() >= 16 {
            smap.clear();
        }
        smap.insert(path, st);
    }
    Ok(Response::new(bytes))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MoleculeFitReply {
    fit: crate::fitmap::FitResult,
    mol_to_pixel: [f32; 16],
    mol_normal_mat: [f32; 9],
}

/// Runs bounded local rigid-body correlation fitting (`fitmap`) of an atomic model
/// into the open volume, returning the updated transform + GPU matrices (zero re-meshing!).
#[tauri::command]
async fn molecule_fit(
    state: State<'_, AppState>,
    token: u64,
    path: String,
    opts: crate::fitmap::FitOpts,
    c: Option<usize>,
    t: Option<usize>,
    smooth_sigma: Option<f32>,
    apix_override: Option<[f32; 3]>,
) -> CmdResult<MoleculeFitReply> {
    let img = current(&state, token)?;
    let entry = density_cache_entry(&state, token);
    let cached_grid = entry.lock().unwrap().grid.clone();
    let cached_st = state.structures.lock().unwrap().get(&path).cloned();
    let path_clone = path.clone();

    let (reply, newly_grid, newly_st) = blocking(move || {
        let cancel = AtomicBool::new(false);
        let (grid, ng) = match cached_grid {
            Some(g) => (g, None),
            None => {
                let g = Arc::new(crate::density_grid::DensityGrid::load(
                    &img,
                    token,
                    c.unwrap_or(0),
                    t.unwrap_or(0),
                    None,
                    None,
                    smooth_sigma.unwrap_or(0.0),
                    apix_override,
                    &cancel,
                )?);
                (g.clone(), Some(g))
            }
        };
        let (st, ns) = match cached_st {
            Some(s) => (s, None),
            None => {
                let s = Arc::new(crate::pdb_mesh::parse_structure(Path::new(&path_clone))?);
                (s.clone(), Some(s))
            }
        };
        let atom_xyz: Vec<[f32; 3]> = st.atoms.iter().map(|a| a.xyz).collect();
        let atom_z: Vec<u8> = st.atoms.iter().map(|a| a.atomic_num).collect();
        let pts = match opts.mode {
            crate::fitmap::FitMode::SimMap { resolution_a, mask_frac, .. } => {
                crate::fitmap::build_sim_map_points(&atom_xyz, &atom_z, resolution_a, mask_frac)
            }
            crate::fitmap::FitMode::Atoms => crate::fitmap::build_atom_points(&atom_xyz, 0.0),
        };
        let fit = crate::fitmap::fit_rigid(&pts, &grid, &opts, &cancel);
        let (apix_a, origin_a) = crate::iso_pipeline::image_physical_frame(&img, apix_override);
        let mol_to_pixel = crate::iso_pipeline::mol_to_pixel_mat4(apix_a, origin_a, &fit.transform);
        let mol_normal_mat = crate::iso_pipeline::mol_normal_mat3(apix_a, &fit.transform);
        Ok((MoleculeFitReply { fit, mol_to_pixel, mol_normal_mat }, ng, ns))
    })
    .await?;

    if let Some(g) = newly_grid {
        entry.lock().unwrap().grid = Some(g);
    }
    if let Some(s) = newly_st {
        let mut smap = state.structures.lock().unwrap();
        if smap.len() >= 16 {
            smap.clear();
        }
        smap.insert(path, s);
    }
    Ok(reply)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DockInstanceGpu {
    id: usize,
    mol_to_pixel: [f32; 16],
    mol_normal_mat: [f32; 9],
    score: f64,
    raw_cc: f64,
    decoy_delta: f64,
    status: String,
    pick_id: u32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MoleculeDockReply {
    outcome: String,
    summary: String,
    domain_kind: String,
    recommended_next: Option<String>,
    certification_locked_p0: bool,
    instances: Vec<DockInstanceGpu>,
}

/// Runs automated geometry-constrained molecular docking (`crate::dock::run`) on the open volume,
/// returning multi-instance GPU matrices & honest epistemic status without re-meshing.
#[tauri::command]
async fn molecule_dock(
    state: State<'_, AppState>,
    token: u64,
    path: String,
    target: Option<String>,
    labels_path: Option<String>,
    multiplicity: Option<String>,
    top_k: Option<usize>,
    apix_override: Option<[f32; 3]>,
) -> CmdResult<MoleculeDockReply> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (state, token, path, target, labels_path, multiplicity, top_k, apix_override);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        let img = current(&state, token)?;
        let vol_path = img.info().path.clone();
        let (apix_a, origin_a) = crate::iso_pipeline::image_physical_frame(&img, apix_override);
        let reply = blocking(move || {
            let mut req = crate::dock::DockRequest::default();
            req.input = vol_path;
            req.model = path;
            req.labels = labels_path;
            if let Some(t) = target {
                req.domain.kind = t;
            }
            if let Some(m) = multiplicity {
                req.multiplicity = m;
            }
            if let Some(k) = top_k {
                req.top_k = k.clamp(1, 64);
            }
            req.pixel_override = apix_override.map(|a| a[0] as f64);
            let manifest = crate::dock::run(&req, None)?;
            let instances = manifest
                .instances
                .iter()
                .enumerate()
                .map(|(i, inst)| {
                    let m4 = inst.pose.to_mat4();
                    DockInstanceGpu {
                        id: inst.id,
                        mol_to_pixel: crate::iso_pipeline::mol_to_pixel_mat4(apix_a, origin_a, &m4),
                        mol_normal_mat: crate::iso_pipeline::mol_normal_mat3(apix_a, &m4),
                        score: inst.score,
                        raw_cc: inst.raw_cc,
                        decoy_delta: inst.decoy_delta,
                        status: inst.status.clone(),
                        pick_id: (i as u32) + 1,
                    }
                })
                .collect();
            Ok(MoleculeDockReply {
                outcome: manifest.outcome,
                summary: manifest.summary,
                domain_kind: manifest.domain_kind,
                recommended_next: manifest.recommended_next,
                certification_locked_p0: manifest.certification_locked_p0,
                instances,
            })
        })
        .await?;
        Ok(reply)
    }
}

#[tauri::command]
async fn pick_pdb(app: AppHandle, dir: String) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    app.dialog()
        .file()
        .add_filter("分子结构 (PDB / mmCIF)", &["pdb", "cif", "mmcif", "ent", "gz"])
        .set_directory(dir)
        .blocking_pick_file()
        .and_then(|f| f.into_path().ok())
        .map(|p| p.to_string_lossy().into_owned())
}

#[tauri::command]
async fn pick_figure_json(app: AppHandle, dir: String) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    app.dialog()
        .file()
        .add_filter("3D 出图参数档 (.figure.json)", &["json"])
        .set_directory(dir)
        .blocking_pick_file()
        .and_then(|f| f.into_path().ok())
        .map(|p| p.to_string_lossy().into_owned())
}

#[tauri::command]
async fn pick_scalar_volume(app: AppHandle, dir: String) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    app.dialog()
        .file()
        .add_filter("3D 标量体数据 (MRC / MAP / TIFF)", &["mrc", "map", "rec", "tif", "tiff"])
        .set_directory(dir)
        .blocking_pick_file()
        .and_then(|f| f.into_path().ok())
        .map(|p| p.to_string_lossy().into_owned())
}

#[tauri::command]
fn read_text_file(path: String) -> CmdResult<String> {
    let meta = std::fs::metadata(&path).map_err(|e| format!("{e}"))?;
    if meta.len() > 8 * 1024 * 1024 {
        return Err("JSON 文件超过 8 MB 限制".into());
    }
    std::fs::read_to_string(&path).map_err(|e| format!("{e}"))
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct DesktopAutoSegReq {
    token: u64,
    #[serde(default)]
    c: usize,
    #[serde(default)]
    t: usize,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    quality: Option<String>,
    #[serde(default)]
    sam: Option<String>,
    #[serde(default)]
    pixel_a: Option<f32>,
    #[serde(default)]
    filament_bridge: Option<String>,
    #[serde(default)]
    filament_pyramid: Option<String>,
    #[serde(default)]
    filament_anchor: Option<String>,
    #[serde(default)]
    auto_discover_pyramid: Option<bool>,
    #[serde(default)]
    pyramid_volumes: Option<Vec<String>>,
}

#[tauri::command]
fn autoseg_cancel() {
    #[cfg(feature = "pro")]
    crate::autoseg::CANCEL.store(true, Ordering::SeqCst);
}

#[tauri::command]
async fn autoseg_run(app: AppHandle, req: DesktopAutoSegReq) -> CmdResult<serde_json::Value> {
    #[cfg(not(feature = "pro"))]
    {
        let _ = (app, req);
        pro_only()
    }
    #[cfg(feature = "pro")]
    {
        use crate::autoseg::{self, AutoSegOpts, AutoSegProfile, AutoSegQuality};
        use crate::autoseg::sam_auto::SamPolicy;
        use crate::labels::Values;

        let state = app.state::<AppState>();
        let e = labels_entry(&state, req.token)?;
        let img = current(&state, req.token)?;
        let app2 = app.clone();
        autoseg::CANCEL.store(false, Ordering::SeqCst);

        blocking(move || {
            let info = img.info();
            let n = [info.width, info.height, info.size_z];
            let (apix_file, _) = crate::iso_pipeline::image_physical_frame(&img, req.pixel_a.map(|p| [p; 3]));
            let vals = crate::labels::ChannelValues { img: img.clone(), c: req.c, t: req.t };
            let mut v = Vec::with_capacity(n[0] * n[1] * n[2]);
            for z in 0..n[2] {
                if autoseg::CANCEL.load(Ordering::SeqCst) {
                    anyhow::bail!("已取消");
                }
                v.extend(vals.slice(z)?);
            }
            let opts = AutoSegOpts {
                profile: match req.profile.as_deref().unwrap_or("auto") {
                    "cell" => AutoSegProfile::Cell,
                    "complex" => AutoSegProfile::Complex,
                    "resin" => AutoSegProfile::Resin,
                    _ => AutoSegProfile::Auto,
                },
                quality: match req.quality.as_deref().unwrap_or("standard") {
                    "fast" => AutoSegQuality::Fast,
                    "full" => AutoSegQuality::Full,
                    _ => AutoSegQuality::Standard,
                },
                sam: match req.sam.as_deref().unwrap_or("off") {
                    "auto" => SamPolicy::Auto,
                    "2.1" | "sam21" => SamPolicy::Sam21,
                    "3.1" | "sam31" => SamPolicy::Sam31,
                    "hybrid" => SamPolicy::Hybrid,
                    _ => SamPolicy::Off,
                },
                pixel_a_override: req.pixel_a,
                filament_bridge: match req.filament_bridge.as_deref().unwrap_or("auto") {
                    "off" => crate::autoseg::rods::BridgeMode::Off,
                    _ => crate::autoseg::rods::BridgeMode::Auto,
                },
                filament_pyramid: match req.filament_pyramid.as_deref().unwrap_or("auto") {
                    "off" | "none" | "false" => crate::autoseg::rods::PyramidMode::Off,
                    _ => crate::autoseg::rods::PyramidMode::Auto,
                },
                filament_anchor: req
                    .filament_anchor
                    .as_deref()
                    .and_then(|s| crate::autoseg::FilamentAnchorOpt::parse_spec(s).ok())
                    .unwrap_or(crate::autoseg::FilamentAnchorOpt::None),
                pyramid_volumes: crate::autoseg::scale_stack::PyramidVolumeOpts {
                    auto_discover: req.auto_discover_pyramid.unwrap_or(true),
                    explicit: req
                        .pyramid_volumes
                        .unwrap_or_default()
                        .into_iter()
                        .filter_map(|s| crate::autoseg::scale_stack::CompanionSpec::parse_spec(&s).ok())
                        .collect(),
                    require_external: false,
                },
                ..Default::default()
            };
            let emit = |stage: &str, done: usize, total: usize| {
                let _ = app2.emit("autoseg-progress", serde_json::json!({ "stage": stage, "done": done, "total": total }));
            };
            let (auto_labels, _ves, report) = autoseg::segment_in_memory_or_multiscale(
                &v, n, apix_file, &info.path, &opts, &autoseg::CANCEL, &emit,
            )?;
            drop(v);

            // Merge auto classes non-destructively into document labels:
            // never overwrite existing manual voxels (only write into empty voxels `cur == 0`),
            // and create dedicated materials tagged with `source`!
            let mut e = e.lock().unwrap();
            let mut remap: std::collections::HashMap<u16, u16> = std::collections::HashMap::new();
            for m in &auto_labels.materials {
                let rgb = m.color.unwrap_or([168, 200, 224]);
                let id = e.labels.material_label(&m.name, rgb);
                if let Some(dst_m) = e.labels.materials.iter_mut().find(|x| x.label == id) {
                    if dst_m.source.is_empty() {
                        dst_m.source = m.source.clone();
                    }
                }
                remap.insert(m.label, id);
            }
            let plane = n[0] * n[1];
            let mut changes: Vec<(usize, Vec<u16>)> = Vec::new();
            for z in 0..n[2] {
                if let Some(src_sl) = auto_labels.slice(z) {
                    let existing = e.labels.slice(z);
                    let mut merged = vec![0u16; plane];
                    let mut any = false;
                    for i in 0..plane {
                        let cur = existing.map(|s| s[i]).unwrap_or(0);
                        if cur != 0 {
                            merged[i] = cur;
                        } else if src_sl[i] != 0 {
                            merged[i] = *remap.get(&src_sl[i]).unwrap_or(&0);
                            if merged[i] != 0 { any = true; }
                        }
                    }
                    if any {
                        changes.push((z, merged));
                    }
                }
            }
            if !changes.is_empty() {
                e.labels.apply_classes(&changes, 0);
            }
            Ok(serde_json::to_value(&report)?)
        })
        .await
    }
}

#[tauri::command]
async fn pick_model(app: AppHandle, dir: String) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    app.dialog()
        .file()
        .add_filter("IMOD 模型", &["mod", "fid", "imod", "seed", "3dmod"])
        .set_directory(dir)
        .blocking_pick_file()
        .and_then(|f| f.into_path().ok())
        .map(|p| p.to_string_lossy().into_owned())
}

/// Shows `path` in Finder / Explorer, or opens its folder elsewhere.
#[tauri::command]
fn reveal_in_folder(path: String) -> CmdResult<()> {
    use std::process::Command;
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg("-R").arg(&path);
        c
    };
    #[cfg(windows)]
    let mut cmd = {
        let mut c = Command::new("explorer");
        c.arg(format!("/select,{path}"));
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(Path::new(&path).parent().unwrap_or(Path::new("/")));
        c
    };
    cmd.spawn().map(|_| ()).map_err(err)
}

#[tauri::command]
async fn set_default_app() -> CmdResult<String> {
    assoc::set_default()
}

/// Paths passed on the command line (Windows and Linux double-click). The
/// Linux launcher passes `file://` URIs (`%U`, so `tifmrcview://` links
/// reach us too).
fn paths_from_args(args: impl IntoIterator<Item = String>, cwd: Option<&Path>) -> Vec<String> {
    args.into_iter()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .map(|a| {
            let p = match a.starts_with("file://") {
                true => tauri::Url::parse(&a).ok().and_then(|u| u.to_file_path().ok()).unwrap_or_default(),
                false => PathBuf::from(&a),
            };
            match cwd {
                Some(c) if p.is_relative() => c.join(p),
                _ => p,
            }
        })
        .filter(|p| p.is_file() || p.is_dir())
        .map(|p| p.to_string_lossy().into_owned())
        .collect()
}

/// Opens files the OS handed us. A file goes to the window that already
/// shows it or another file from its folder, else to a window with nothing
/// open yet, else to a new window.
#[cfg_attr(target_os = "android", allow(dead_code))]
fn queue_open(app: &AppHandle, paths: Vec<String>) {
    for path in paths {
        let label = target_window(app, &path);
        let state = app.state::<AppState>();
        state.pending.lock().unwrap().entry(label.clone()).or_default().push(path);
        match app.get_webview_window(&label) {
            Some(w) => {
                let _ = app.emit_to(&label, "open-pending", ());
                #[cfg(not(target_os = "android"))]
                let _ = w.unminimize();
                let _ = w.set_focus();
            }
            // The main window is still being set up; it picks the file up when it loads.
            None if label == "main" => {}
            // The new window picks the file up when its page loads.
            None => {
                if let Err(e) = new_window(app, &label) {
                    eprintln!("could not open a window: {e}");
                }
            }
        }
    }
}

#[cfg_attr(target_os = "android", allow(dead_code))]
fn target_window(app: &AppHandle, path: &str) -> String {
    let state = app.state::<AppState>();
    let dir = Path::new(path).parent();
    let showing = state.showing.lock().unwrap();
    let pending = state.pending.lock().unwrap();
    let windows = app.webview_windows();
    // On a cold start macOS hands over the file before the main window
    // exists; it is about to be created, so give the file to it. Android
    // shows a single window.
    if windows.is_empty() || cfg!(target_os = "android") {
        return "main".into();
    }
    if cfg!(feature = "pro") {
        return windows.values().find(|w| w.is_focused().unwrap_or(false)).map(|w| w.label().to_string())
            .unwrap_or_else(|| if windows.contains_key("main") { "main".into() } else { windows.keys().min().unwrap().clone() });
    }
    let mut labels: Vec<&String> = windows.keys().collect();
    labels.sort();
    let shown = |l: &String| {
        pending.get(l).and_then(|p| p.last()).or_else(|| showing.get(l)).map(PathBuf::from)
    };
    if let Some(l) = labels.iter().find(|l| shown(l).is_some_and(|p| p.parent() == dir)) {
        return l.to_string();
    }
    if let Some(l) = labels.iter().find(|l| shown(l).is_none()) {
        return l.to_string();
    }
    format!("w{}", state.next_window.fetch_add(1, Ordering::Relaxed) + 2)
}

/// The newest `tifmrcview://install-plugin` link the UI has not picked up.
#[derive(Default)]
struct InstallRequest(Mutex<Option<plugins::market::InstallLink>>);

#[tauri::command]
fn take_install_request(state: State<'_, InstallRequest>) -> Option<plugins::market::InstallLink> {
    state.0.lock().unwrap().take()
}

/// Handles URLs the OS opened us with: an install link brings the main
/// window to the front, where the UI asks before installing anything.
/// Everything else (files on macOS, malformed links) is ignored here.
fn handle_links(app: &AppHandle, urls: impl IntoIterator<Item = String>) {
    let Some(link) = urls.into_iter().find_map(|u| plugins::market::parse_install_link(&u)) else {
        return;
    };
    *app.state::<InstallRequest>().0.lock().unwrap() = Some(link);
    let windows = app.webview_windows();
    let mut labels: Vec<&String> = windows.keys().collect();
    labels.sort_by_key(|l| (l.as_str() != "main", l.as_str()));
    // With no window yet, the main window picks the link up when it loads.
    if let Some(w) = labels.first().and_then(|l| windows.get(*l)) {
        let _ = app.emit_to(w.label(), "install-request", ());
        #[cfg(not(target_os = "android"))]
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

#[cfg(target_os = "android")]
#[allow(dead_code)]
fn new_window(app: &AppHandle, label: &str) -> tauri::Result<WebviewWindow> {
    WebviewWindowBuilder::new(app, label, WebviewUrl::App("index.html".into())).build()
}

#[cfg(not(target_os = "android"))]
fn new_window(app: &AppHandle, label: &str) -> tauri::Result<WebviewWindow> {
    // Cascade from the window in front so the new one doesn't hide it.
    let pos = app
        .webview_windows()
        .values()
        .find(|w| w.is_focused().unwrap_or(false))
        .and_then(|w| Some((w.outer_position().ok()?, w.scale_factor().ok()?)));
    let mut b = WebviewWindowBuilder::new(app, label, WebviewUrl::App("index.html".into()))
        .title(crate::edition::NAME)
        .inner_size(1280.0, 800.0)
        .min_inner_size(640.0, 480.0);
    b = match pos {
        Some((p, k)) => b.position(p.x as f64 / k + 28.0, p.y as f64 / k + 28.0),
        None => b.center(),
    };
    b.build()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let state = AppState::default();
    let args = paths_from_args(std::env::args(), std::env::current_dir().ok().as_deref());
    if !args.is_empty() {
        state.pending.lock().unwrap().insert("main".into(), args);
    }

    #[allow(unused_mut)]
    let mut builder = tauri::Builder::default();
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    {
        builder = builder.plugin(tauri_plugin_single_instance::init(|app, args, cwd| {
            let paths = paths_from_args(args, Some(Path::new(&cwd)));
            queue_open(app, paths);
        }));
    }
    #[cfg(not(target_os = "android"))]
    {
        builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    }
    builder = builder
        // After single-instance: it forwards a second instance's link here.
        .plugin(tauri_plugin_deep_link::init())
        .plugin(tauri_plugin_dialog::init());
    #[cfg(target_os = "android")]
    {
        builder = builder.plugin(android::init());
    }
    builder
        .manage(state)
        .manage(update::Pending::default())
        .manage(InstallRequest::default())
        .manage(plugins::MarketCache::default())
        .manage(crate::sam::Sam::default())
        .register_uri_scheme_protocol("tmvplugin", plugins::serve)
        .setup(|app| {
            let dir = plugins::user_dir(app.handle());
            plugins::registry::Registry::global().configure(dir.clone(), &app.package_info().version.to_string());
            app.manage(plugins::Plugins::new(dir));
            plugins::configure_ssh_engine(app.handle());
            {
                use tauri_plugin_deep_link::DeepLinkExt;
                // Windows / Linux: a link to a running app comes through the
                // single-instance plugin; macOS: through the open-URL event.
                let handle = app.handle().clone();
                app.deep_link().on_open_url(move |e| handle_links(&handle, e.urls().into_iter().map(String::from)));
                // Cold start: Windows / Linux pass the link as the only argument.
                if let Ok(Some(urls)) = app.deep_link().get_current() {
                    handle_links(app.handle(), urls.into_iter().map(String::from));
                }
                // Installers register the scheme (NSIS registry key, .deb/.rpm
                // desktop file, macOS Info.plist). Development builds and
                // AppImages are not installed, so register them at runtime.
                #[cfg(any(windows, target_os = "linux"))]
                {
                    #[cfg(target_os = "linux")]
                    let unpacked = cfg!(debug_assertions) || app.env().appimage.is_some();
                    #[cfg(windows)]
                    let unpacked = cfg!(debug_assertions);
                    if unpacked {
                        if let Err(e) = app.deep_link().register_all() {
                            eprintln!("could not register tifmrcview:// links: {e}");
                        }
                    }
                }
            }
            let dir = app.path().app_config_dir().ok();
            std::thread::spawn(move || {
                crate::plugin_assoc::sync_plugin_formats();
                assoc::first_run(dir);
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            take_pending_open,
            open_image,
            #[cfg(feature = "pro")] activate_document,
            #[cfg(feature = "pro")] close_pro_window,
            #[cfg(feature = "pro")] pick_merge_project,
            #[cfg(feature = "pro")] close_document,
            #[cfg(feature = "pro")] open_layer_source,
            #[cfg(feature = "pro")] read_merge_project,
            #[cfg(feature = "pro")] save_merge_project,
            #[cfg(feature = "pro")] create_merge_project,
            #[cfg(feature = "pro")] save_merged_image,
            open_reslice,
            load_progress,
            render_view,
            volume_data,
            labels_open,
            labels_import,
            labels_slice,
            labels_edit,
            labels_refine,
            labels_save,
            labels_volume,
            labels_surfaces,
            labels_object_relabel,
            labels_surfaces_export,
            #[cfg(feature = "recorder")] figure_movie,
            #[cfg(feature = "pro")] figure_dir,
            sam_status,
            sam_download,
            sam_predict,
            sam_apply,
            sam_propagate,
            sam_cancel,
            sam_pick,
            sam_warm,
            sam_use_region,
            sam_similar,
            sam_similar_apply,
            labels_objects,
            classify_scribble,
            classify_scribbles,
            classify_clear,
            classify_train,
            trained_model_restore,
            classify_predict,
            classify_apply,
            classify_cancel,
            unet_train,
            unet_predict,
            unet_apply,
            unet_cancel,
            membrane_status,
            membrane_choose,
            membrane_segment,
            membrane_cancel,
            live_slice,
            live_picture,
            live_clear,
            pixel_values,
            list_folder,
            #[cfg(feature = "pro")] list_directory,
            folder_companion,
            plugin_for_file,
            thumbnail,
            pick_file,
            set_default_app,
            reveal_in_folder,
            histogram,
            power_spectrum,
            ctf_fit,
            ctf_fit_stack,
            ctf_cancel,
            align_estimate,
            #[cfg(feature = "pro")] motion_run,
            #[cfg(feature = "pro")] motion_series,
            #[cfg(feature = "pro")] motion_cancel,
            #[cfg(feature = "pro")] motion_pick,
            #[cfg(feature = "pro")] tomo_dataset,
            #[cfg(feature = "pro")] tomo_dataset_save,
            #[cfg(feature = "pro")] tomo_ctf,
            #[cfg(feature = "pro")] tomo_denoise,
            #[cfg(feature = "pro")] tomo_wedge,
            #[cfg(feature = "pro")] gpu_info,
            #[cfg(feature = "pro")] local_compute_resources,
            #[cfg(feature = "pro")] tomo_export,
            #[cfg(feature = "pro")] tomo_auto,
            #[cfg(feature = "pro")] tomo_session,
            #[cfg(feature = "pro")] tomo_session_reset,
            #[cfg(feature = "pro")] tomo_session_run,
            #[cfg(feature = "pro")] tomo_pick,
            #[cfg(feature = "pro")] tomo_take,
            #[cfg(feature = "pro")] tomo_view,
            #[cfg(feature = "pro")] tomo_align,
            #[cfg(feature = "pro")] tomo_save_aligned,
            #[cfg(feature = "pro")] tomo_reconstruct,
            #[cfg(feature = "pro")] tomo_cancel,
            #[cfg(feature = "pro")] spa_open,
            #[cfg(feature = "pro")] spa_settings,
            #[cfg(feature = "pro")] spa_run,
            #[cfg(feature = "pro")] spa_preview,
            #[cfg(feature = "pro")] spa_classes,
            #[cfg(feature = "pro")] spa_export,
            #[cfg(feature = "pro")] spa_kinds,
            #[cfg(feature = "pro")] spa_cancel,
            #[cfg(feature = "pro")] sta_run,
            #[cfg(feature = "pro")] sta_cards,
            #[cfg(feature = "pro")] sta_result,
            #[cfg(feature = "pro")] sta_out,
            #[cfg(feature = "pro")] sta_pixel_needed,
            #[cfg(feature = "pro")] sta_pixel_set,
            #[cfg(feature = "pro")] sta_options_get,
            #[cfg(feature = "pro")] sta_options_set,
            #[cfg(feature = "pro")] sta_export_star,
            #[cfg(feature = "pro")] sta_siblings,
            #[cfg(feature = "pro")] sta_gallery,
            #[cfg(feature = "pro")] sta_thumbnail,
            #[cfg(feature = "pro")] sta_cancel,
            #[cfg(feature = "pro")] sta_run_drawn,
            #[cfg(feature = "pro")] sta_find,
            #[cfg(feature = "pro")] sta_review,
            #[cfg(feature = "pro")] sta_review_set,
            #[cfg(feature = "pro")] sta_average_found,
            #[cfg(feature = "pro")] sta_review_again,
            #[cfg(feature = "pro")] sta_own_map,
            #[cfg(feature = "pro")] sta_own_saved,
            #[cfg(feature = "pro")] sta_pick_map,
            #[cfg(feature = "pro")] sta_shapes_find,
            #[cfg(feature = "pro")] sta_shapes_review,
            #[cfg(feature = "pro")] sta_shapes_section,
            #[cfg(feature = "pro")] sta_shapes_set,
            #[cfg(feature = "pro")] sta_shapes_average,
            #[cfg(feature = "pro")] sta_pick_session_open,
            #[cfg(feature = "pro")] sta_pick_index_tomogram,
            #[cfg(feature = "pro")] sta_pick_summary,
            #[cfg(feature = "pro")] sta_pick_score_table,
            #[cfg(feature = "pro")] sta_pick_overlay_chunk,
            #[cfg(feature = "pro")] sta_pick_probe,
            #[cfg(feature = "pro")] sta_pick_add_example,
            #[cfg(feature = "pro")] sta_pick_decide,
            #[cfg(feature = "pro")] sta_pick_undo,
            #[cfg(feature = "pro")] sta_pick_freeze_and_run,
            #[cfg(feature = "pro")] sta_recipe_load,
            #[cfg(feature = "pro")] sta_recipe_run,
            #[cfg(feature = "pro")] sta_kinds,
            #[cfg(feature = "pro")] sta_kinds_saved,
            #[cfg(feature = "pro")] sta_kinds_keep,
            #[cfg(feature = "pro")] sta_placed,
            #[cfg(feature = "pro")] sta_review_tile,
            #[cfg(feature = "pro")] sta_marks_load,
            #[cfg(feature = "pro")] sta_marks_save,
            #[cfg(feature = "pro")] sta_label_layers,
            #[cfg(feature = "pro")] spa_examples_view,
            #[cfg(feature = "pro")] spa_examples_set,
            #[cfg(feature = "pro")] sta_layers_marks,
            #[cfg(feature = "pro")] sta_mark_preview,
            #[cfg(feature = "pro")] sta_membrane_status,
            #[cfg(feature = "pro")] sta_membrane_segment,
            #[cfg(feature = "pro")] sta_mark_section,
            #[cfg(feature = "pro")] sta_paint_shape,
            diffraction_find,
            diffraction_zones,
            eds_quant,
            stem4d_analyze,
            particles_analyze,
            eels_quant,
            align_save,
            align_cancel,
            denoise_preview,
            denoise_save,
            denoise_cancel,
            denoise_train,
            denoise_icosym_train,
            denoise_icosym_load,
            denoise_icosym_export,
            pick_icosym_model,
            wedge_detect,
            wedge_train,
            wedge_preview,
            wedge_save,
            wedge_cancel,
            spectrum_values,
            pick_save_path,
            pick_folder,
            pick_open,
            open_folder,
            free_path,
            save_file,
            read_annotations,
            write_annotations,
            plugins::plugin_scan,
            plugins::plugin_call,
            plugins::ssh_pick_key,
            plugins::open_plugin_dir,
            plugins::pick_plugin_package,
            plugins::plugin_install,
            plugins::plugin_inspect_package,
            plugins::plugin_uninstall,
            plugins::plugin_set_disabled,
            plugins::open_market,
            plugins::open_link,
            plugins::open_website,
            plugins::plugin_market_list,
            plugins::plugin_install_from_market,
            take_install_request,
            update::check_update,
            update::install_update,
            find_models,
            load_model,
            pick_model,
            pick_pdb,
            pick_figure_json,
            pick_scalar_volume,
            read_text_file,
            autoseg_run,
            autoseg_cancel,
            pdb_overlay_mesh,
            density_iso,
            density_iso_recolor,
            density_iso_export,
            molecule_mesh,
            molecule_fit,
            molecule_dock,
        ])
        .build(tauri::generate_context!())
        .expect("error while building TifMrcView")
        .run(|_app, _event| {
            // Free a window's file when it closes.
            if let tauri::RunEvent::WindowEvent { label, event: tauri::WindowEvent::Destroyed, .. } = &_event {
                let state = _app.state::<AppState>();
                state.opening.close(label);
                #[cfg(feature = "pro")]
                state.documents.close_window(label);
                if let Some(img) = state.current.lock().unwrap().remove(label) {
                    img.cancel();
                }
                state.pending.lock().unwrap().remove(label);
                state.showing.lock().unwrap().remove(label);
                state.side.lock().unwrap().remove(label);
                prune_labels(&state);
            }
            if let tauri::RunEvent::Exit = &_event {
                let state = _app.state::<AppState>();
                state.current.lock().unwrap().clear();
                state.density.lock().unwrap().clear();
                state.structures.lock().unwrap().clear();
                #[cfg(feature = "pro")]
                state.documents.close_all();
                prune_labels(&state);
            }
            // macOS delivers double-clicked files as an event, not as argv.
            // tifmrcview:// links arrive here too; the deep-link plugin
            // passes them to `handle_links`.
            #[cfg(target_os = "macos")]
            if let tauri::RunEvent::Opened { urls } = _event {
                let paths = urls
                    .into_iter()
                    .filter(|u| u.scheme() == "file")
                    .filter_map(|u| u.to_file_path().ok())
                    .filter(|p| p.is_file() || p.is_dir())
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect();
                queue_open(_app, paths);
            }
        });
}

#[cfg(test)]
mod save_path_tests {
    use super::*;

    #[test]
    fn annotations_only_for_current_image_and_series() {
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("cell.tif").to_string_lossy().into_owned();
        let other = dir.path().join("other.tif").to_string_lossy().into_owned();
        let current = Some((image.as_str(), 0));
        assert!(checked_annot_path(None, &image, None).is_err());
        assert!(checked_annot_path(current, &other, None).is_err());
        assert!(checked_annot_path(current, &format!("{image}/../other.tif"), None).is_err());
        assert!(checked_annot_path(current, &image, Some(1)).is_err());
        let path = checked_annot_path(current, &image, None).unwrap();
        assert_eq!(path, PathBuf::from(format!("{image}.annot.json")));
        write_annotations_at(&path, "{\"items\":[]}").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"items\":[]}");
        write_annotations_at(&path, "updated").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "updated");
        write_annotations_at(&path, "").unwrap();
        write_annotations_at(&path, "").unwrap();
        assert!(!path.exists());
        let series = checked_annot_path(Some((&image, 2)), &image, Some(2)).unwrap();
        assert_eq!(series, PathBuf::from(format!("{image}.series3.annot.json")));
        assert!(checked_annot_path(Some((&image, 2)), &image, None).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn annotations_do_not_follow_temporary_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("unrelated");
        std::fs::write(&target, "original").unwrap();
        let path = dir.path().join("cell.tif.annot.json");
        let tmp = path.with_extension("json.tmp");
        std::os::unix::fs::symlink(&target, &tmp).unwrap();
        assert!(write_annotations_at(&path, "changed").is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original");
    }

    #[test]
    fn save_paths_allow_only_handed_out_paths() {
        let s = SavePaths::default();
        assert!(!s.allowed("/tmp/a.png"));
        s.allow("/tmp/a.png");
        assert!(s.allowed("/tmp/a.png"));
        assert!(s.allowed("/tmp/a.png"));
        assert!(!s.allowed("/tmp/b.png"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;

    #[test]
    fn natural_cmp_numbers_compare_by_value() {
        assert_eq!(natural_cmp("img2", "img10"), Ordering::Less);
        assert_eq!(natural_cmp("img10", "img2"), Ordering::Greater);
        assert_eq!(natural_cmp("a1b20", "a1b3"), Ordering::Greater);
    }

    #[test]
    fn natural_cmp_leading_zeros() {
        assert_eq!(natural_cmp("img002", "img10"), Ordering::Less);
        // Leading zeros carry no weight: equal values compare equal.
        assert_eq!(natural_cmp("img02", "img2"), Ordering::Equal);
        assert_eq!(natural_cmp("img0", "img00"), Ordering::Equal);
        assert_eq!(natural_cmp("img007", "img7"), Ordering::Equal);
        assert_eq!(natural_cmp("img007", "img8"), Ordering::Less);
    }

    #[test]
    fn natural_cmp_ignores_ascii_case() {
        assert_eq!(natural_cmp("ABC", "abc"), Ordering::Equal);
        assert_eq!(natural_cmp("a.tif", "B.tif"), Ordering::Less);
    }

    #[test]
    fn natural_cmp_prefixes_and_equal() {
        assert_eq!(natural_cmp("", ""), Ordering::Equal);
        assert_eq!(natural_cmp("img", "img1"), Ordering::Less);
        assert_eq!(natural_cmp("img1", "img"), Ordering::Greater);
        assert_eq!(natural_cmp("img1.tif", "img1.tif"), Ordering::Equal);
        // Digits (0x31) sort before letters.
        assert_eq!(natural_cmp("a1", "ab"), Ordering::Less);
    }

    #[test]
    fn natural_cmp_sorts_a_list() {
        let mut v = vec!["f10", "f2", "F1", "f01x", "f1"];
        v.sort_by(|a, b| natural_cmp(a, b));
        // "F1" and "f1" compare equal, so the stable sort keeps input order.
        assert_eq!(v, ["F1", "f1", "f01x", "f2", "f10"]);
    }

    #[test]
    fn percent_decode_ascii_and_escapes() {
        assert_eq!(percent_decode("plain.tif"), "plain.tif");
        assert_eq!(percent_decode("a%20b%2Fc"), "a b/c");
        assert_eq!(percent_decode("%41%62"), "Ab");
        assert_eq!(percent_decode(""), "");
    }

    #[test]
    fn percent_decode_utf8_multibyte() {
        assert_eq!(percent_decode("%E4%B8%AD.tif"), "中.tif");
        assert_eq!(percent_decode("日本%E8%AA%9E"), "日本語");
    }

    #[test]
    fn percent_decode_lone_or_invalid_percent() {
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("a%4"), "a%4");
        assert_eq!(percent_decode("%zz1"), "%zz1");
        assert_eq!(percent_decode("%G1%41"), "%G1A");
    }

    #[test]
    fn percent_decode_multibyte_after_percent() {
        assert_eq!(percent_decode("%a€"), "%a€");
    }

    #[test]
    fn percent_decode_rejects_plus_sign() {
        assert_eq!(percent_decode("%+4x"), "%+4x");
    }

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn paths_from_args_filters_and_resolves() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.tif");
        let b = dir.path().join("b.mrc");
        std::fs::write(&a, b"x").unwrap();
        std::fs::write(&b, b"x").unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let abs_b = format!("file://{}", b.display());
        let got = paths_from_args(
            args(&["prog", "-x", "a.tif", &abs_b, "missing.tif", "--flag", "sub"]),
            Some(dir.path()),
        );
        // A folder opens as an image sequence (a Z stack of its slices).
        let sub = dir.path().join("sub");
        assert_eq!(got, vec![a.to_string_lossy(), b.to_string_lossy(), sub.to_string_lossy()]);
    }

    #[test]
    fn paths_from_args_skips_argv0_and_handles_missing_cwd() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.tif");
        std::fs::write(&a, b"x").unwrap();
        let abs = a.to_string_lossy().into_owned();
        // argv[0] is never treated as a file, even if it exists.
        assert!(paths_from_args(args(&[&abs]), None).is_empty());
        assert_eq!(paths_from_args(args(&["prog", &abs]), None), vec![abs.clone()]);
        assert!(paths_from_args(args(&["prog", "definitely-not-here.tif"]), None).is_empty());
    }
}
