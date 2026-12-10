#![cfg_attr(not(feature = "pro"), allow(dead_code))]
//! Pro: native Rust SAM 2.1 / SAM 3.1 click segmentation. The model file is downloaded once into
//! the app's data folder; the model is loaded on first use and the features
//! of the last segmented slice are kept, so further clicks only run the
//! small mask decoder. A mask can be carried along Z: each next slice is
//! prompted with the previous mask's box and its innermost point.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
#[cfg(feature = "pro")]
use std::sync::Arc;
use std::sync::Mutex;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub const MODEL_FILE: &str = "sam2.1_hiera_tiny.pt";
pub const MODEL_SIZE: u64 = 156_008_466;
pub const MODEL_SHA256: &str = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69";
/// Tried in order; the mirror helps where huggingface.co is blocked.
pub const MODEL_URLS: [&str; 2] = [
    "https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/main/sam2.1_hiera_tiny.pt",
    "https://hf-mirror.com/facebook/sam2.1-hiera-tiny/resolve/main/sam2.1_hiera_tiny.pt",
];

pub fn model_path() -> Option<PathBuf> {
    Some(crate::plugins::paths::user_dir()?.parent()?.join("models").join(MODEL_FILE))
}

/// Installing the official SAM 3.1 checkpoint beside SAM 2.1 opts into the
/// native interactive image backend. The existing downloader still installs
/// SAM 2.1; the gated SAM 3.1 model is supplied separately by its owner.
pub fn sam31_path() -> Option<PathBuf> {
    let path = model_path()?.with_file_name("sam3.1_multiplex.pt");
    path.metadata().is_ok_and(|m| m.is_file() && m.len() == 3_502_755_717).then_some(path)
}

/// Returns the installed SAM 2.1 Tiny checkpoint path when present on disk.
pub fn sam21_path() -> Option<PathBuf> {
    model_path().filter(|p| p.is_file())
}

/// Directly loads SAM 2.1 Tiny (`tmv_sam::Predictor`, with native video memory tracking)
/// independently of whether SAM 3.1 is also installed.
#[cfg(feature = "pro")]
pub fn load_sam21_direct() -> Result<(tmv_sam::Predictor, &'static str, PathBuf)> {
    let Some(path) = sam21_path() else { bail!("未找到 SAM 2.1 Tiny 模型文件 ({MODEL_FILE})") };
    let path = path.canonicalize()?;
    #[cfg(target_os = "linux")]
    use_bundled_libdevice();
    let (p, name) = tmv_sam::load_best(&path, &tmv_sam::Sam2Config::tiny(), std::time::Duration::from_secs(90))?;
    Ok((p, name, path))
}

/// Directly loads SAM 3.1 Multiplex (`tmv_sam::sam31::Predictor`) for bounded high-precision keyframes.
#[cfg(feature = "pro")]
pub fn load_sam31_direct() -> Result<(tmv_sam::sam31::Predictor, &'static str, PathBuf)> {
    let Some(path) = sam31_path() else { bail!("未找到 SAM 3.1 模型文件 (sam3.1_multiplex.pt)") };
    let path = path.canonicalize()?;
    #[cfg(target_os = "linux")]
    use_bundled_libdevice();
    let (device, name) = tmv_sam::pick_device();
    let p = tmv_sam::sam31::Predictor::load(&path, &device)?;
    Ok((p, name, path))
}

#[cfg(feature = "pro")]
enum NativePredictor {
    Sam21(Box<tmv_sam::Predictor>),
    Sam31(Box<tmv_sam::sam31::Predictor>),
}

#[cfg(feature = "pro")]
impl NativePredictor {
    fn encode_gray(&self, gray: &[u8], w: usize, h: usize) -> Result<tmv_sam::Encoded> {
        match self {
            Self::Sam21(p) => Ok(p.encode_gray(gray, w, h)),
            Self::Sam31(p) => p.encode_gray(gray, w, h),
        }
    }

    fn predict(&self, image: &tmv_sam::Encoded, points: &[tmv_sam::Point], bbox: Option<[f32; 4]>, mask: Option<burn::tensor::Tensor<4>>) -> Result<tmv_sam::Prediction> {
        match self {
            Self::Sam21(p) => Ok(p.predict(image, points, bbox, mask)),
            Self::Sam31(p) => p.predict(image, points, bbox, mask),
        }
    }

    fn predict_low_res_many(&self, image: &tmv_sam::Encoded, points: &[tmv_sam::Point]) -> Result<Vec<(Vec<f32>, f32)>> {
        match self {
            Self::Sam21(p) => Ok(p.predict_low_res_many(image, points)),
            Self::Sam31(p) => points.iter().map(|&point| {
                let result = p.predict(image, &[point], None, None)?;
                Ok((result.low_res_values(), result.iou))
            }).collect(),
        }
    }

    /// Every mask the model offers for a prompt, as low-resolution logits
    /// over the encoded image with the quality of each. SAM 2.1: the
    /// single-mask output, then part, object and whole; SAM 3.1: one.
    fn predict_multi(&self, image: &tmv_sam::Encoded, points: &[tmv_sam::Point], bbox: Option<[f32; 4]>) -> Result<Vec<(Vec<f32>, f32)>> {
        match self {
            Self::Sam21(p) => Ok(p.predict_multi(image, points, bbox)),
            Self::Sam31(p) => {
                let r = p.predict(image, points, bbox, None)?;
                Ok(vec![(r.low_res_values(), r.iou)])
            }
        }
    }

    /// `predict_multi` for many single clicks on one image.
    fn predict_multi_many(&self, image: &tmv_sam::Encoded, points: &[tmv_sam::Point]) -> Result<Vec<Vec<(Vec<f32>, f32)>>> {
        match self {
            Self::Sam21(p) => Ok(p.predict_multi_many(image, points)),
            Self::Sam31(_) => points.iter().map(|&q| self.predict_multi(image, &[q], None)).collect(),
        }
    }

    fn mask_prompt(&self, values: &[f32]) -> Result<burn::tensor::Tensor<4>> {
        match self {
            Self::Sam21(p) => Ok(p.mask_prompt(values)),
            Self::Sam31(p) => {
                use burn::tensor::{Tensor, TensorData};
                let n = tmv_sam::sam31::MASK_SIZE;
                if values.len() != n * n { bail!("SAM 3.1 mask prompt must be 288x288"); }
                Ok(Tensor::from_data(TensorData::new(values.to_vec(), [1, 1, n, n]), &p.device))
            }
        }
    }

    fn tracker(&self) -> Result<&tmv_sam::Predictor> {
        match self {
            Self::Sam21(p) => Ok(p),
            Self::Sam31(_) => bail!("SAM 3.1 当前只接入点选和框选；原生视频记忆传播尚未接入"),
        }
    }
}

#[derive(Deserialize, Clone, Copy, Debug)]
pub struct PromptPoint {
    pub x: f32,
    pub y: f32,
    pub positive: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PredictReq {
    pub token: u64,
    pub z: usize,
    pub c: usize,
    pub t: usize,
    /// Display range the slice is mapped to 0..255 with.
    pub lo: f32,
    pub hi: f32,
    pub points: Vec<PromptPoint>,
    pub bbox: Option<[f32; 4]>,
    #[serde(default)]
    pub denoise: Denoise,
}

/// Denoising before encoding: average `slab` slices on each side, then a
/// Gaussian blur of `sigma` pixels. On cryo-ET slices this makes SAM follow
/// whole membranes instead of short straight pieces.
#[derive(Deserialize, Default, Clone, Copy, PartialEq)]
#[serde(default)]
pub struct Denoise {
    pub slab: usize,
    pub sigma: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub available: bool,
    pub downloaded: bool,
    pub loaded: bool,
    pub backend: Option<String>,
    pub size: u64,
    pub model: &'static str,
    pub tracking: bool,
    /// SAM 2.1 tiny is downloaded: the smart selection tool answers at once.
    pub fast: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PropagateReq {
    pub token: u64,
    pub z: usize,
    pub c: usize,
    pub t: usize,
    pub lo: f32,
    pub hi: f32,
    pub up: bool,
    pub down: bool,
    /// Most slices to go in each direction.
    pub max: usize,
    #[serde(default)]
    pub denoise: Denoise,
    /// Prompt each slice from the mask on the one before (box and points)
    /// instead of tracking with SAM 2's memory.
    #[serde(default)]
    pub follow_prompts: bool,
}

/// A click or a stroke of the smart selection tool.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PickReq {
    pub token: u64,
    pub z: usize,
    pub c: usize,
    pub t: usize,
    pub lo: f32,
    pub hi: f32,
    #[serde(default)]
    pub denoise: Denoise,
    /// One point for a click, more for a stroke drawn on the image: a loop
    /// around the object or a line along it. Image pixels.
    pub path: Vec<[f32; 2]>,
    /// The part of the image on screen (x0, y0, x1, y1): an object is
    /// looked for at the scale it is looked at.
    pub view: [f32; 4],
    /// Which of the alternatives, smallest first; None: the likeliest.
    #[serde(default)]
    pub choice: Option<usize>,
    /// A preview under the pointer: skips the network where it would take long.
    #[serde(default)]
    pub preview: bool,
}

/// What a click or stroke selected.
pub struct Picked {
    /// Bounding box x0, y0, width, height and its mask, row-major.
    pub rect: [usize; 4],
    pub mask: Vec<u8>,
    /// How many alternatives there are and which one this is.
    pub choices: usize,
    pub choice: usize,
    /// 0..1, how sure the outline is.
    pub quality: f32,
    /// A pixel inside it.
    pub seed: [usize; 2],
    /// SAM was left out of a preview (not loaded, or slow on this machine).
    pub waiting: bool,
}

/// "Find the others like these": the examples are the parts of one label
/// on the slice.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimilarReq {
    pub token: u64,
    pub z: usize,
    pub c: usize,
    pub t: usize,
    pub lo: f32,
    pub hi: f32,
    #[serde(default)]
    pub denoise: Denoise,
    /// Search again, learning from the last search's candidates.
    #[serde(default)]
    pub again: Option<Again>,
}

/// What the user made of the last search: the numbers of the candidates
/// that were right and of those that were not.
#[derive(Deserialize, Default, Clone)]
pub struct Again {
    pub keep: Vec<usize>,
    pub drop: Vec<usize>,
}

/// The candidates of the last search, kept for `sam_similar_apply`, and
/// what earlier rounds of it taught: `right` are further examples, `wrong`
/// what the examples are not.
pub struct LastFound {
    pub token: u64,
    pub z: usize,
    pub found: Vec<crate::segpick::Found>,
    pub right: Vec<crate::segpick::Found>,
    pub wrong: Vec<crate::segpick::Found>,
}

/// The mask of the last prediction, kept for `sam_apply`.
pub struct LastMask {
    pub token: u64,
    pub z: usize,
    pub mask: Vec<bool>,
    /// The model's own quality estimate for it.
    pub iou: f32,
    /// The model's low-resolution logits, the mask prompt for the next slice.
    pub low_res: Vec<f32>,
}

#[derive(Default)]
pub struct Sam {
    pub downloading: AtomicBool,
    /// Set to stop a running propagation.
    pub cancel: AtomicBool,
    inner: Mutex<Inner>,
    pub last: Mutex<Option<LastMask>>,
    pub found: Mutex<Option<LastFound>>,
}

#[derive(Default)]
struct Inner {
    #[cfg(feature = "pro")]
    predictor: Option<Arc<NativePredictor>>,
    backend: Option<String>,
    /// The model the smart selection tool uses, and whether it answers
    /// quickly enough to preview under the pointer: SAM 2.1 tiny when it is
    /// downloaded, even with SAM 3.1 installed (seconds per view, where the
    /// small model takes a tenth of one).
    #[cfg(feature = "pro")]
    fast: Option<(Arc<NativePredictor>, bool)>,
    /// (token, z, c, t, lo, hi, slab, sigma) of `encoded`.
    #[cfg(feature = "pro")]
    key: Option<(u64, usize, usize, usize, u32, u32, usize, u32)>,
    #[cfg(feature = "pro")]
    encoded: Option<Arc<tmv_sam::Encoded>>,
    /// The slice the smart tool works on and the parts of it SAM has
    /// encoded, most recently used last.
    #[cfg(feature = "pro")]
    slice: Option<Arc<pick::SliceData>>,
    #[cfg(feature = "pro")]
    tiles: Vec<(pick::SliceKey, [usize; 4], Arc<tmv_sam::Encoded>)>,
}

#[cfg(feature = "pro")]
#[path = "sam_pick.rs"]
mod pick;

impl Sam {
    /// A Sam with an already loaded model (developer tools, tests).
    #[cfg(feature = "pro")]
    pub fn with_predictor(p: tmv_sam::Predictor) -> Self {
        let sam = Sam::default();
        sam.inner.lock().unwrap().predictor = Some(Arc::new(NativePredictor::Sam21(Box::new(p))));
        sam
    }

    pub fn status(&self) -> Status {
        let inner = self.inner.lock().unwrap();
        #[cfg(feature = "pro")]
        let loaded = inner.predictor.is_some();
        #[cfg(not(feature = "pro"))]
        let loaded = false;
        #[cfg(feature = "pro")]
        let sam31 = inner.predictor.as_ref().map(|p| matches!(p.as_ref(), NativePredictor::Sam31(_))).unwrap_or_else(|| sam31_path().is_some());
        #[cfg(not(feature = "pro"))]
        let sam31 = sam31_path().is_some();
        Status {
            available: cfg!(feature = "pro"),
            downloaded: sam31 || model_path().is_some_and(|p| p.metadata().is_ok_and(|m| m.len() == MODEL_SIZE)),
            loaded,
            backend: inner.backend.clone(),
            size: if sam31 { 3_502_755_717 } else { MODEL_SIZE },
            model: if sam31 { "SAM 3.1" } else { "SAM 2.1" },
            tracking: !sam31,
            fast: model_path().is_some_and(|p| p.metadata().is_ok_and(|m| m.len() == MODEL_SIZE)),
        }
    }

    #[cfg(feature = "pro")]
    fn predictor(inner: &mut Inner) -> Result<Arc<NativePredictor>> {
        if inner.predictor.is_none() {
            let sam31 = sam31_path();
            let Some(path) = sam31.clone().or_else(model_path).filter(|p| p.exists()) else { bail!("还没有下载 SAM 模型") };
            // Model links can target external storage; keep the native
            // checkpoint reader's temporary view beside the actual weights.
            let path = path.canonicalize()?;
            #[cfg(target_os = "linux")]
            use_bundled_libdevice();
            let t = std::time::Instant::now();
            let (p, name) = if sam31.is_some() {
                let (device, name) = tmv_sam::pick_device();
                (NativePredictor::Sam31(Box::new(tmv_sam::sam31::Predictor::load(&path, &device)?)), name)
            } else {
                let (p, name) = tmv_sam::load_best(&path, &tmv_sam::Sam2Config::tiny(), std::time::Duration::from_secs(90))?;
                (NativePredictor::Sam21(Box::new(p)), name)
            };
            eprintln!("SAM: model ready on {name} in {:.1?}", t.elapsed());
            inner.predictor = Some(Arc::new(p));
            inner.backend = Some(name.to_string());
        }
        Ok(inner.predictor.clone().unwrap())
    }

    /// Mask of the prompt on slice `req.z` as one byte per pixel (1 = inside),
    /// plus the predicted IoU. `values` reads a slice's raw values.
    #[cfg(feature = "pro")]
    pub fn predict(&self, req: &PredictReq, (w, h, d): (usize, usize, usize), values: impl Fn(usize) -> Result<Vec<f32>>) -> Result<(Vec<u8>, f32)> {
        let dn = req.denoise;
        let key = (req.token, req.z, req.c, req.t, req.lo.to_bits(), req.hi.to_bits(), dn.slab, dn.sigma.to_bits());
        let (predictor, encoded) = {
            let mut inner = self.inner.lock().unwrap();
            let p = Self::predictor(&mut inner)?;
            if inner.key != Some(key) {
                let t = std::time::Instant::now();
                let gray = slice_gray(&values, req.z, (w, h, d), (req.lo, req.hi), dn)?;
                inner.encoded = Some(Arc::new(p.encode_gray(&gray, w, h)?));
                eprintln!("SAM: encoded slice {} ({w}x{h}) in {:.1?}", req.z, t.elapsed());
                inner.key = Some(key);
            }
            (p, inner.encoded.clone().unwrap())
        };
        let points: Vec<tmv_sam::Point> = req.points.iter().map(|p| tmv_sam::Point { x: p.x, y: p.y, positive: p.positive }).collect();
        if points.is_empty() && req.bbox.is_none() {
            bail!("请先点一下要分割的物体");
        }
        let r = predictor.predict(&encoded, &points, req.bbox, None)?;
        let mask: Vec<bool> = r.logits.iter().map(|&v| v > 0.0).collect();
        let bytes = mask.iter().map(|&m| m as u8).collect();
        *self.last.lock().unwrap() = Some(LastMask { token: req.token, z: req.z, mask, iou: r.iou, low_res: r.low_res_values() });
        Ok((bytes, r.iou))
    }

    /// Outlines blobs on an image (single-particle discovery): one positive
    /// point on each, the mask's connected part around it; returns each
    /// outline's equivalent diameter in pixels (None when the point is not
    /// inside its mask or the mask covers a quarter of the image).
    #[cfg(feature = "pro")]
    pub fn outline(&self, img: &[f32], w: usize, h: usize, points: &[[f32; 2]]) -> Result<Vec<Option<f64>>> {
        let predictor = Self::predictor(&mut self.inner.lock().unwrap())?;
        let mut s: Vec<f32> = img.iter().step_by((img.len() / 100_000).max(1)).copied().collect();
        s.sort_by(f32::total_cmp);
        let (lo, hi) = (s[s.len() / 200], s[s.len() - 1 - s.len() / 200]);
        let enc = predictor.encode_gray(&to_gray(img, lo, hi), w, h)?;
        let mut out = vec![];
        let clicks: Vec<tmv_sam::Point> = points.iter().map(|p| tmv_sam::Point { x: p[0], y: p[1], positive: true }).collect();
        let lows = predictor.predict_low_res_many(&enc, &clicks)?;
        for (p, (low, _)) in points.iter().zip(lows) {
            // The low-resolution logits, sampled bilinearly at image pixels
            // as the fill needs them (the full-size mask cost ~0.1 s a click).
            let n = (low.len() as f64).sqrt() as usize;
            let logit = |i: usize| -> f32 {
                let u = ((i % w) as f32 + 0.5) * n as f32 / w as f32 - 0.5;
                let v = ((i / w) as f32 + 0.5) * n as f32 / h as f32 - 0.5;
                let (u, v) = (u.clamp(0.0, (n - 1) as f32), v.clamp(0.0, (n - 1) as f32));
                let (u0, v0) = (u.floor() as usize, v.floor() as usize);
                let (u1, v1) = ((u0 + 1).min(n - 1), (v0 + 1).min(n - 1));
                let (fu, fv) = (u - u0 as f32, v - v0 as f32);
                let at = |x: usize, y: usize| low[y * n + x];
                (at(u0, v0) * (1.0 - fu) + at(u1, v0) * fu) * (1.0 - fv) + (at(u0, v1) * (1.0 - fu) + at(u1, v1) * fu) * fv
            };
            let (cx, cy) = (p[0].round() as usize, p[1].round() as usize);
            if cx >= w || cy >= h || logit(cy * w + cx) <= 0.0 {
                out.push(None);
                continue;
            }
            // Flood fill from the point, giving up past a quarter of the image.
            let mut seen = vec![false; w * h];
            let mut stack = vec![cy * w + cx];
            seen[cy * w + cx] = true;
            let mut area = 0usize;
            while let Some(i) = stack.pop() {
                area += 1;
                if area > w * h / 4 {
                    break;
                }
                let (x, y) = (i % w, i / w);
                for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                    if nx < w && ny < h {
                        let j = ny * w + nx;
                        if !seen[j] && logit(j) > 0.0 {
                            seen[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
            out.push((area <= w * h / 4).then(|| 2.0 * (area as f64 / std::f64::consts::PI).sqrt()));
        }
        Ok(out)
    }

    /// Carries the last mask (on `req.z`) up and/or down the stack, one slice
    /// at a time, until the object is lost or `cancel` is set. Returns the
    /// masks by slice, the starting one first.
    #[cfg(feature = "pro")]
    pub fn propagate(
        &self,
        req: &PropagateReq,
        (w, h, d): (usize, usize, usize),
        values: impl Fn(usize) -> Result<Vec<f32>>,
        progress: impl Fn(usize, usize),
    ) -> Result<Vec<(usize, Vec<bool>)>> {
        use std::sync::atomic::Ordering::SeqCst;
        let (start, start_iou, start_low) = match self.last.lock().unwrap().as_ref() {
            Some(m) if m.token == req.token && m.z == req.z => (m.mask.clone(), m.iou, m.low_res.clone()),
            _ => bail!("先在这一层点出一个分割，再沿 Z 传播"),
        };
        if too_big(&start) {
            bail!("这个分割几乎盖满了整层，先用 Alt+点击去掉背景再传播");
        }
        let predictor = Self::predictor(&mut self.inner.lock().unwrap())?;
        // A mask that has grown to three times the starting one has leaked
        // into its surroundings a little at a time (seen with a cryo-ET
        // lumen spreading into the cytoplasm). Shrinking is normal towards
        // the ends of an object.
        let start_area = start.iter().filter(|m| **m).count() as f32;
        self.cancel.store(false, SeqCst);
        let mut dirs = vec![];
        if req.up {
            dirs.push((-1isize, req.z.min(req.max)));
        }
        if req.down {
            dirs.push((1, (d - 1 - req.z).min(req.max)));
        }
        let total: usize = dirs.iter().map(|d| d.1).sum();
        let (mut out, mut done) = (vec![(req.z, start.clone())], 0);
        if !req.follow_prompts {
            // SAM 2's video tracking: each slice attends to the memories of
            // the start slice and the slices since, so no prompt is needed.
            let predictor = predictor.tracker()?;
            let gray = |z: usize| slice_gray(&values, z, (w, h, d), (req.lo, req.hi), req.denoise);
            let first = predictor.track_start(&predictor.encode_gray(&gray(req.z)?, w, h), &start);
            for (dir, steps) in dirs {
                let (mut prev, mut prev_mask, base) = (Vec::new(), start.clone(), done);
                for k in 1..=steps {
                    if self.cancel.load(SeqCst) {
                        return Ok(out);
                    }
                    let z = (req.z as isize + dir * k as isize) as usize;
                    let t = predictor.track_next(&predictor.encode_gray(&gray(z)?, w, h), &first, &prev, k, d);
                    let mask: Vec<bool> = t.prediction.logits.iter().map(|&v| v > 0.0).collect();
                    let area = mask.iter().filter(|m| **m).count();
                    if std::env::var_os("TMV_SAM_TRACE").is_some() {
                        eprintln!("SAM: slice {z}: object score {:.2}, quality {:.2}, {area} px, {}", t.obj_score, t.prediction.iou, compare(&prev_mask, &mask, w, h, t.prediction.iou));
                    }
                    // The object score alone stays positive while a thin
                    // object frays or the mask slides onto a neighbour at
                    // the ends, so the slice-to-slice checks apply too.
                    if t.obj_score <= 0.0 || area == 0 || too_big(&mask) || !still_same(&prev_mask, &mask, w, h, t.prediction.iou, min_iou(start_iou)) {
                        eprintln!("SAM: tracking stops at slice {z}: object score {:.2}, {}", t.obj_score, compare(&prev_mask, &mask, w, h, t.prediction.iou));
                        break;
                    }
                    done += 1;
                    progress(done, total);
                    prev_mask = mask.clone();
                    out.push((z, mask));
                    prev.push(t.memory);
                    if prev.len() > tmv_sam::memory::MAX_OBJ_PTRS {
                        prev.remove(0);
                    }
                }
                done = base + steps;
                progress(done, total);
            }
            return Ok(out);
        }
        for (dir, steps) in dirs {
            let (mut prev, mut prev_low, base) = (start.clone(), start_low.clone(), done);
            for k in 1..=steps {
                if self.cancel.load(SeqCst) {
                    return Ok(out);
                }
                let z = (req.z as isize + dir * k as isize) as usize;
                let Some(prompt) = follow_prompt(&prev, w, h) else { break };
                let enc = predictor.encode_gray(&slice_gray(&values, z, (w, h, d), (req.lo, req.hi), req.denoise)?, w, h)?;
                let pts: Vec<tmv_sam::Point> = prompt.points.iter().map(|p| tmv_sam::Point { x: p.x, y: p.y, positive: true }).collect();
                // Encoding is the slow part; the decoder is cheap, so each
                // way of prompting is tried and the one that keeps closest
                // to the previous slice wins.
                let mut best: Option<(f32, Vec<bool>, Vec<f32>)> = None;
                let mut why = vec![];
                for (bbox, use_mask) in prompt.variants() {
                    // A mask from the smart tool has no logits to prompt with.
                    if use_mask && prev_low.is_empty() {
                        continue;
                    }
                    let mask = if use_mask { Some(predictor.mask_prompt(&prev_low)?) } else { None };
                    let r = predictor.predict(&enc, &pts, bbox, mask)?;
                    let mask: Vec<bool> = r.logits.iter().map(|&v| v > 0.0).collect();
                    let grown = mask.iter().filter(|m| **m).count() as f32 / start_area;
                    if grown > 3.0 || !still_same(&prev, &mask, w, h, r.iou, min_iou(start_iou)) {
                        why.push(format!("box {} mask {use_mask}: {}, grown {grown:.2}", bbox.is_some(), compare(&prev, &mask, w, h, r.iou)));
                        continue;
                    }
                    let score = likeness(&prev, &mask, w, h);
                    if best.as_ref().is_none_or(|b| score > b.0) {
                        best = Some((score, mask, r.low_res_values()));
                    }
                }
                let Some((_, mask, low)) = best else {
                    eprintln!("SAM: propagation stops at slice {z} (needs quality {:.2}): {}", min_iou(start_iou), why.join("; "));
                    break;
                };
                done += 1;
                progress(done, total);
                out.push((z, mask.clone()));
                prev = mask;
                prev_low = low;
            }
            // The slices left in this direction are skipped.
            done = base + steps;
            progress(done, total);
        }
        Ok(out)
    }

    #[cfg(not(feature = "pro"))]
    pub fn predict(&self, _: &PredictReq, _: (usize, usize, usize), _: impl Fn(usize) -> Result<Vec<f32>>) -> Result<(Vec<u8>, f32)> {
        bail!("SAM 分割只在 TifMrcView Pro 里有")
    }

    #[cfg(not(feature = "pro"))]
    pub fn pick(&self, _: &PickReq, _: (usize, usize, usize), _: impl Fn(usize) -> Result<Vec<f32>>) -> Result<Picked> {
        bail!("智能选取只在 TifMrcView Pro 里有")
    }

    #[cfg(not(feature = "pro"))]
    #[allow(clippy::too_many_arguments)]
    pub fn similar(&self, _: &SimilarReq, _: (usize, usize, usize), _: impl Fn(usize) -> Result<Vec<f32>>, _: &[Vec<usize>], _: &[bool], _: impl Fn(usize, usize)) -> Result<Vec<crate::segpick::Found>> {
        bail!("智能选取只在 TifMrcView Pro 里有")
    }

    #[cfg(not(feature = "pro"))]
    pub fn warm(&self) -> Result<()> {
        Ok(())
    }

    #[cfg(not(feature = "pro"))]
    pub fn propagate(
        &self,
        _: &PropagateReq,
        _: (usize, usize, usize),
        _: impl Fn(usize) -> Result<Vec<f32>>,
        _: impl Fn(usize, usize),
    ) -> Result<Vec<(usize, Vec<bool>)>> {
        bail!("SAM 分割只在 TifMrcView Pro 里有")
    }
}

/// The 8-bit image SAM encodes for slice `z`, denoised as asked.
fn slice_gray(values: &impl Fn(usize) -> Result<Vec<f32>>, z: usize, (w, h, d): (usize, usize, usize), (lo, hi): (f32, f32), dn: Denoise) -> Result<Vec<u8>> {
    if dn.slab == 0 && dn.sigma <= 0.0 {
        return Ok(to_gray(&values(z)?, lo, hi));
    }
    let slices = (z.saturating_sub(dn.slab)..=(z + dn.slab).min(d.max(1) - 1)).map(values).collect::<Result<Vec<_>>>()?;
    Ok(to_gray(&denoise(&slices, w, h, dn.sigma), lo, hi))
}

/// Raw values to 0..255 over the display range.
pub fn to_gray(v: &[f32], lo: f32, hi: f32) -> Vec<u8> {
    let span = (hi - lo).abs().max(f32::MIN_POSITIVE);
    let lo = lo.min(hi);
    v.iter().map(|&x| ((x - lo) / span * 255.0).clamp(0.0, 255.0) as u8).collect()
}

/// Denoising for noisy slices (cryo-ET): the mean of the given neighbouring
/// slices, then a 2D Gaussian blur of `sigma` pixels (0 = none).
pub fn denoise(slices: &[Vec<f32>], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let n = slices.len().max(1) as f32;
    let mut a = vec![0f32; w * h];
    for s in slices {
        for (o, v) in a.iter_mut().zip(s) {
            *o += v / n;
        }
    }
    if sigma <= 0.0 {
        return a;
    }
    let r = (sigma * 3.0).ceil() as isize;
    let k: Vec<f32> = (-r..=r).map(|i| (-((i * i) as f32) / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = k.iter().sum();
    let mut b = vec![0f32; w * h];
    // Rows, then columns: (samples per line, stride along it, lines, line step).
    for (len, stride, lines, step) in [(w, 1, h, w), (h, w, w, 1)] {
        for line in 0..lines {
            let base = line * step;
            for i in 0..len {
                let mut acc = 0.0;
                for (j, kv) in k.iter().enumerate() {
                    let p = (i as isize + j as isize - r).clamp(0, len as isize - 1) as usize;
                    acc += kv * a[base + p * stride];
                }
                b[base + i * stride] = acc / sum;
            }
        }
        std::mem::swap(&mut a, &mut b);
    }
    a
}

/// What carries a mask on to the next slice.
pub struct Prompt {
    pub bbox: Option<[f32; 4]>,
    pub points: Vec<PromptPoint>,
    /// Give the previous slice's mask as a mask prompt too.
    pub use_mask: bool,
}

impl Prompt {
    /// The (box, mask prompt) pairs worth trying: the preferred one first.
    /// A thin outline that is nearly closed looks open, and its box then
    /// asks for the whole cell, so thin objects also go without a box.
    /// Blobs keep to their box: the previous mask would hold back the
    /// shrinking towards their ends.
    pub fn variants(&self) -> Vec<(Option<[f32; 4]>, bool)> {
        let alt = if self.points.len() > 1 { vec![(None, true), (None, false), (self.bbox, true)] } else { vec![] };
        let mut v = vec![(self.bbox, self.use_mask)];
        for a in alt {
            if !v.iter().any(|b: &(Option<[f32; 4]>, bool)| (b.0.is_some(), b.1) == (a.0.is_some(), a.1)) {
                v.push(a);
            }
        }
        v
    }
}

/// The prompt for the next slice from the mask on this one: its box grown
/// by 10 % and the innermost pixel. A thin object (a membrane, a filament)
/// gets two more points spread along it. A thin object that closes on
/// itself (a cell outline) gets no box, which would ask for the whole cell,
/// but five points along it plus the previous mask as a mask prompt.
pub fn follow_prompt(mask: &[bool], w: usize, h: usize) -> Option<Prompt> {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for (i, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
        let (x, y) = (i % w, i / w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    }
    if x0 == usize::MAX {
        return None;
    }
    let outside: Vec<bool> = mask.iter().map(|m| !m).collect();
    let depth = crate::labels::edt(&outside, w, h);
    let (i, &deepest) = depth.iter().enumerate().filter(|(i, _)| mask[*i]).max_by(|a, b| a.1.total_cmp(b.1))?;
    let point = |i: usize| PromptPoint { x: (i % w) as f32 + 0.5, y: (i / w) as f32 + 0.5, positive: true };
    let (gx, gy) = ((x1 - x0 + 1) as f32 * 0.1, (y1 - y0 + 1) as f32 * 0.1);
    let bbox = [
        (x0 as f32 - gx).max(0.0),
        (y0 as f32 - gy).max(0.0),
        ((x1 + 1) as f32 + gx).min(w as f32),
        ((y1 + 1) as f32 + gy).min(h as f32),
    ];
    let span = (x1 - x0 + 1).max(y1 - y0 + 1) as f32;
    if span <= 8.0 * deepest {
        return Some(Prompt { bbox: Some(bbox), points: vec![point(i)], use_mask: false });
    }
    let closed = enclosed(mask, w, h) > 2 * mask.iter().filter(|m| **m).count();
    // Farthest-point picks among the pixels on the middle line.
    let mid: Vec<usize> = (0..mask.len()).filter(|&j| mask[j] && depth[j] >= 0.5 * deepest).collect();
    let mut pts = vec![i];
    for _ in 0..if closed { 4 } else { 2 } {
        let far = mid.iter().copied().max_by_key(|&j| {
            pts.iter().map(|&p| (j % w).abs_diff(p % w).pow(2) + (j / w).abs_diff(p / w).pow(2)).min().unwrap_or(0)
        });
        if let Some(f) = far.filter(|f| !pts.contains(f)) {
            pts.push(f);
        }
    }
    let points = pts.into_iter().map(point).collect();
    Some(if closed { Prompt { bbox: None, points, use_mask: true } } else { Prompt { bbox: Some(bbox), points, use_mask: false } })
}

/// Pixels outside `mask` that the image border cannot reach: the holes a
/// closed outline encloses.
fn enclosed(mask: &[bool], w: usize, h: usize) -> usize {
    let mut seen = mask.to_vec();
    let mut stack: Vec<usize> = (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1])).collect();
    while let Some(i) = stack.pop() {
        if seen[i] {
            continue;
        }
        seen[i] = true;
        let (x, y) = (i % w, i / w);
        if x > 0 { stack.push(i - 1); }
        if x + 1 < w { stack.push(i + 1); }
        if y > 0 { stack.push(i - w); }
        if y + 1 < h { stack.push(i + w); }
    }
    seen.iter().filter(|s| !**s).count()
}

/// Points the CUDA backend at the libdevice.10.bc that the Linux packages
/// carry (/usr/lib/tifmrcview-pro/cuda, also inside the AppImage), unless
/// CUDA_PATH already names a toolkit.
#[cfg(all(feature = "pro", target_os = "linux"))]
fn use_bundled_libdevice() {
    if std::env::var_os("CUDA_PATH").is_some() {
        return;
    }
    let lib = std::path::Path::new("usr/lib").join(crate::edition::BIN).join("cuda");
    let roots = [std::env::var_os("APPDIR").map(PathBuf::from), Some(PathBuf::from("/"))];
    let found = roots.into_iter().flatten().map(|r| r.join(&lib)).find(|d| d.join("nvvm/libdevice/libdevice.10.bc").is_file());
    if let Some(dir) = found {
        eprintln!("SAM: CUDA_PATH={}", dir.display());
        std::env::set_var("CUDA_PATH", dir);
    }
}

/// More than 60 % of the slice: background, not an object worth carrying on.
fn too_big(mask: &[bool]) -> bool {
    mask.iter().filter(|m| **m).count() * 10 > mask.len() * 6
}

/// The model's quality estimate a slice needs to go on: 0.5, or less when
/// the user accepted a lower one on the first slice (thin, faint objects
/// score low throughout), but never under 0.3.
pub fn min_iou(start: f32) -> f32 {
    (start * 0.8).clamp(0.3, 0.5)
}

/// Whether `next` still looks like the object of `prev` on the slice before:
/// confident, of similar size, and overlapping it. Thin objects shift by
/// about their own width from slice to slice, so pixels within 2 px of the
/// other mask also count as overlapping.
pub fn still_same(prev: &[bool], next: &[bool], w: usize, h: usize, iou_pred: f32, min_iou: f32) -> bool {
    let (a, b) = (prev.iter().filter(|m| **m).count(), next.iter().filter(|m| **m).count());
    let both = prev.iter().zip(next).filter(|(p, n)| **p && **n).count();
    if b == 0 || iou_pred < min_iou || too_big(next) {
        return false;
    }
    let ratio = b as f32 / a.max(1) as f32;
    if !(0.4..=2.5).contains(&ratio) {
        return false;
    }
    if both as f32 / (a + b - both) as f32 >= 0.3 {
        return true;
    }
    likeness(prev, next, w, h) >= 0.6
}

/// What `still_same` looks at, for the log.
fn compare(prev: &[bool], next: &[bool], w: usize, h: usize, iou_pred: f32) -> String {
    let (a, b) = (prev.iter().filter(|m| **m).count(), next.iter().filter(|m| **m).count());
    let both = prev.iter().zip(next).filter(|(p, n)| **p && **n).count();
    let iou = both as f32 / (a + b - both).max(1) as f32;
    format!("quality {iou_pred:.2}, {b} px (x{:.2}), IoU {iou:.2}, near {:.2}", b as f32 / a.max(1) as f32, likeness(prev, next, w, h))
}

/// The smaller of the shares of each mask lying within 2 px of the other.
pub fn likeness(prev: &[bool], next: &[bool], w: usize, h: usize) -> f32 {
    let near = |from: &[bool], to: &[bool]| {
        let n = from.iter().filter(|m| **m).count().max(1);
        let dist = crate::labels::edt(to, w, h);
        from.iter().zip(&dist).filter(|(m, d)| **m && **d <= 2.0).count() as f32 / n as f32
    };
    near(next, prev).min(near(prev, next))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disc(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Vec<bool> {
        (0..w * h).map(|i| ((i % w) as f32 + 0.5 - cx).hypot((i / w) as f32 + 0.5 - cy) < r).collect()
    }

    /// A 3 px thick wavy line across the image, shifted down by `dy`.
    fn band(w: usize, h: usize, dy: f32) -> Vec<bool> {
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                (y - (h as f32 / 2.0 + dy + 6.0 * (x / 10.0).sin())).abs() < 1.5
            })
            .collect()
    }

    #[test]
    fn prompt_follows_the_mask() {
        let m = disc(64, 48, 30.0, 20.0, 10.0);
        let Prompt { bbox, points: p, .. } = follow_prompt(&m, 64, 48).unwrap();
        let b = bbox.unwrap();
        assert_eq!(p.len(), 1);
        assert!((p[0].x - 30.0).abs() <= 1.0 && (p[0].y - 20.0).abs() <= 1.0);
        assert!(b[0] < 20.0 && b[0] > 16.0 && b[2] > 40.0 && b[2] < 44.0);
        assert!(follow_prompt(&vec![false; 64 * 48], 64, 48).is_none());
    }

    #[test]
    fn thin_objects_get_points_along_them() {
        let m = band(96, 48, 0.0);
        let Prompt { bbox, points: p, use_mask } = follow_prompt(&m, 96, 48).unwrap();
        assert!(bbox.is_some() && !use_mask);
        assert_eq!(p.len(), 3);
        let at = |q: &PromptPoint| m[q.y as usize * 96 + q.x as usize];
        assert!(p.iter().all(at), "{p:?}");
        let mut xs: Vec<f32> = p.iter().map(|q| q.x).collect();
        xs.sort_by(f32::total_cmp);
        assert!(xs.windows(2).all(|p| p[1] - p[0] > 20.0), "{xs:?}");
    }

    #[test]
    fn closed_outlines_go_on_by_points_and_mask() {
        let (w, h) = (96, 64);
        let ring: Vec<bool> = (0..w * h)
            .map(|i| ((i % w) as f32 + 0.5 - 48.0).hypot((i / w) as f32 + 0.5 - 32.0) - 24.0)
            .map(|r| r.abs() < 1.5)
            .collect();
        let Prompt { bbox, points, use_mask } = follow_prompt(&ring, w, h).unwrap();
        assert!(bbox.is_none() && use_mask);
        assert_eq!(points.len(), 5);
        assert!(points.iter().all(|q| ring[q.y as usize * w + q.x as usize]));
    }

    #[test]
    fn stops_when_the_object_is_lost() {
        let same = |a: &[bool], b: &[bool], iou: f32| still_same(a, b, 64, 48, iou, 0.5);
        let a = disc(64, 48, 30.0, 20.0, 10.0);
        assert!(same(&a, &disc(64, 48, 31.0, 20.0, 9.0), 0.9));
        assert!(!same(&a, &disc(64, 48, 31.0, 20.0, 9.0), 0.3));
        assert!(!same(&a, &disc(64, 48, 31.0, 20.0, 3.0), 0.9));
        assert!(!same(&a, &disc(64, 48, 55.0, 40.0, 10.0), 0.9));
        assert!(!same(&a, &vec![false; 64 * 48], 0.9));
        assert!(!same(&vec![true; 64 * 48], &vec![true; 64 * 48], 0.9));
    }

    #[test]
    fn thin_objects_may_shift_by_their_width() {
        let a = band(96, 48, 0.0);
        // Moved by its own width: no plain overlap left, but still the same membrane.
        assert!(still_same(&a, &band(96, 48, 2.5), 96, 48, 0.45, min_iou(0.48)));
        assert!(!still_same(&a, &band(96, 48, 10.0), 96, 48, 0.45, min_iou(0.48)));
        assert!(!still_same(&a, &band(96, 48, 2.5), 96, 48, 0.45, min_iou(0.9)));
        assert_eq!(min_iou(0.9), 0.5);
        assert_eq!(min_iou(0.2), 0.3);
    }

    #[test]
    fn denoise_averages_and_blurs() {
        let a = vec![vec![0.0, 0.0, 9.0, 0.0, 0.0], vec![0.0, 0.0, 3.0, 0.0, 0.0]];
        assert_eq!(denoise(&a, 5, 1, 0.0), vec![0.0, 0.0, 6.0, 0.0, 0.0]);
        let b = denoise(&a, 5, 1, 1.0);
        assert!(b[2] < 6.0 && b[1] > 0.0 && b[2] > b[1] && b[1] > b[0]);
    }

    /// A sphere in a 160x120x21 stack: one click on the middle slice, then
    /// propagation should reach the slices the sphere is on and stop.
    /// TMV_SAM_MODEL=sam2.1_hiera_tiny.pt cargo test --release --features pro sphere -- --ignored
    #[cfg(feature = "pro")]
    #[test]
    #[ignore]
    fn sphere_propagates_and_stops() {
        let path = std::env::var("TMV_SAM_MODEL").expect("TMV_SAM_MODEL");
        let (w, h, d) = (160, 120, 21);
        let r = 8.0f32 * 6.0;
        let slice = |z: usize| -> Vec<f32> {
            let dz = (z as f32 - 10.0) * 6.0;
            (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as f32 - 80.0, (i / w) as f32 - 60.0);
                    if x * x + y * y + dz * dz < r * r { 200.0 } else { 30.0 }
                })
                .collect()
        };
        let sam = Sam::default();
        let (p, backend) = tmv_sam::load_best(path.as_ref(), &tmv_sam::Sam2Config::tiny(), std::time::Duration::from_secs(90)).unwrap();
        println!("backend {backend}");
        sam.inner.lock().unwrap().predictor = Some(Arc::new(NativePredictor::Sam21(Box::new(p))));
        let req = PredictReq { token: 1, z: 10, c: 0, t: 0, lo: 0.0, hi: 255.0, points: vec![PromptPoint { x: 80.0, y: 60.0, positive: true }], bbox: None, denoise: Denoise::default() };
        sam.predict(&req, (w, h, d), |z| Ok(slice(z))).unwrap();
        let along = PropagateReq { token: 1, z: 10, c: 0, t: 0, lo: 0.0, hi: 255.0, up: true, down: true, max: 100, denoise: Denoise::default(), follow_prompts: false };
        let masks = sam.propagate(&along, (w, h, d), |z| Ok(slice(z)), |_, _| {}).unwrap();
        let mut zs: Vec<usize> = masks.iter().map(|m| m.0).collect();
        zs.sort();
        println!("slices {zs:?}");
        // The sphere covers z 3..=17; the outer slices are tiny caps.
        assert!(zs.contains(&5) && zs.contains(&15), "{zs:?}");
        assert!(!zs.contains(&0) && !zs.contains(&20), "{zs:?}");
        for (z, m) in &masks {
            let truth: Vec<bool> = slice(*z).iter().map(|&v| v > 100.0).collect();
            let both = truth.iter().zip(m).filter(|(a, b)| **a && **b).count();
            let any = truth.iter().zip(m).filter(|(a, b)| **a || **b).count();
            assert!(both as f32 / any as f32 > 0.8, "z {z}: IoU {}", both as f32 / any as f32);
        }
    }

    /// A dark, 3 px thick wavy membrane that drifts 1.5 px per slice, as a
    /// tilted membrane does in a tomogram, should be followed through the
    /// stack from one click.
    #[cfg(feature = "pro")]
    #[test]
    #[ignore]
    fn membrane_propagates() {
        let path = std::env::var("TMV_SAM_MODEL").expect("TMV_SAM_MODEL");
        let (w, h, d) = (192, 128, 21);
        let on = |z: usize, i: usize| {
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            (y - (50.0 + (z as f32 - 10.0) * 1.5 + 8.0 * (x / 20.0).sin())).abs() < 1.5
        };
        let slice = |z: usize| -> Vec<f32> { (0..w * h).map(|i| if on(z, i) { 40.0 } else { 160.0 }).collect() };
        let (p, _) = tmv_sam::load_best(path.as_ref(), &tmv_sam::Sam2Config::tiny(), std::time::Duration::from_secs(90)).unwrap();
        let sam = Sam::with_predictor(p);
        let x = 96.0f32;
        let y = 50.0 + 8.0 * (x / 20.0).sin();
        let req = PredictReq { token: 1, z: 10, c: 0, t: 0, lo: 0.0, hi: 255.0, points: vec![PromptPoint { x, y, positive: true }], bbox: None, denoise: Denoise::default() };
        let (_, iou) = sam.predict(&req, (w, h, d), |z| Ok(slice(z))).unwrap();
        let along = PropagateReq { token: 1, z: 10, c: 0, t: 0, lo: 0.0, hi: 255.0, up: true, down: true, max: 100, denoise: Denoise::default(), follow_prompts: false };
        let masks = sam.propagate(&along, (w, h, d), |z| Ok(slice(z)), |_, _| {}).unwrap();
        let mut zs: Vec<usize> = masks.iter().map(|m| m.0).collect();
        zs.sort();
        println!("start quality {iou:.2}, slices {zs:?}");
        for (z, m) in &masks {
            let n = m.iter().filter(|v| **v).count();
            let hit = m.iter().enumerate().filter(|(i, v)| **v && on(*z, *i)).count();
            println!("z {z}: {n} px, {:.0} % on the membrane", 100.0 * hit as f32 / n as f32);
        }
        assert!(zs.len() >= 15, "{zs:?}");
    }

    /// A closed, noisy membrane (a cell outline) that shrinks away from the
    /// middle slice, segmented with denoising as tomograms are: its box holds
    /// the whole cell, so it must be followed by points and mask alone.
    #[test]
    fn thin_objects_try_more_prompts() {
        let blob = Prompt { bbox: Some([0.0, 0.0, 9.0, 9.0]), points: vec![PromptPoint { x: 4.5, y: 4.5, positive: true }], use_mask: false };
        assert_eq!(blob.variants().len(), 1);
        let thin = Prompt { points: vec![PromptPoint { x: 4.5, y: 4.5, positive: true }; 3], ..blob };
        let v = thin.variants();
        assert_eq!(v.len(), 4);
        assert!(v[0].0.is_some() && !v[0].1 && v[1].0.is_none() && v[1].1);
    }

    #[cfg(feature = "pro")]
    #[test]
    #[ignore]
    fn closed_membrane_propagates() {
        outline_propagates(false);
    }

    /// A cell outline with a gap on its left: not closed, but its box would
    /// still ask for the whole cell.
    #[cfg(feature = "pro")]
    #[test]
    #[ignore]
    fn open_outline_propagates() {
        outline_propagates(true);
    }

    #[cfg(feature = "pro")]
    fn outline_propagates(gap: bool) {
        let path = std::env::var("TMV_SAM_MODEL").expect("TMV_SAM_MODEL");
        let (w, h, d) = (192, 128, 21);
        let ring = |z: usize, i: usize| {
            let s = 1.0 - (z as f32 - 10.0).abs() * 0.02;
            let (x, y) = (((i % w) as f32 + 0.5 - 96.0) / (60.0 * s), ((i / w) as f32 + 0.5 - 64.0) / (40.0 * s));
            ((x * x + y * y).sqrt() - 1.0).abs() * 40.0 * s < 1.5 && !(gap && x < -0.7)
        };
        let slice = |z: usize| -> Vec<f32> {
            let mut seed = 0x9e37_79b9u32.wrapping_mul(z as u32 + 1);
            (0..w * h)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let noise = (seed % 1000) as f32 / 1000.0 * 120.0 - 60.0;
                    (if ring(z, i) { 70.0 } else { 150.0 }) + noise
                })
                .collect()
        };
        let (p, _) = tmv_sam::load_best(path.as_ref(), &tmv_sam::Sam2Config::tiny(), std::time::Duration::from_secs(90)).unwrap();
        let sam = Sam::with_predictor(p);
        let denoise = Denoise { slab: 2, sigma: 1.5 };
        let req = PredictReq { token: 1, z: 10, c: 0, t: 0, lo: 0.0, hi: 255.0, points: vec![PromptPoint { x: 96.0, y: 24.5, positive: true }], bbox: None, denoise };
        let (start, iou) = sam.predict(&req, (w, h, d), |z| Ok(slice(z))).unwrap();
        let n = start.iter().filter(|v| **v != 0).count();
        println!("start quality {iou:.2}, {n} px");
        let along = PropagateReq { token: 1, z: 10, c: 0, t: 0, lo: 0.0, hi: 255.0, up: true, down: true, max: 100, denoise, follow_prompts: false };
        let masks = sam.propagate(&along, (w, h, d), |z| Ok(slice(z)), |_, _| {}).unwrap();
        let mut zs: Vec<usize> = masks.iter().map(|m| m.0).collect();
        zs.sort();
        println!("slices {zs:?}");
        for (z, m) in &masks {
            let n = m.iter().filter(|v| **v).count();
            let near = m.iter().enumerate().filter(|(i, v)| **v && (0..9).any(|k| ring(*z, (*i + w * 4 + k).saturating_sub(4 + w * 4).min(w * h - 1)))).count();
            println!("z {z}: {n} px, {:.0} % near the membrane", 100.0 * near as f32 / n as f32);
        }
        assert!(zs.len() >= 15, "{zs:?}");
    }
}
