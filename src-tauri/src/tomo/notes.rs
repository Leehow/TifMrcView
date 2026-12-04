//! What each step of `tomo::auto::run` found, in two forms, built from
//! numbers the code already has (`auto::report` for alignment and CTF):
//! - a `summary`: one plain sentence for a person (in the language of the
//!   progress lines), printed on stderr when the step ends and shown by the
//!   open window through the job record;
//! - `metrics`: numbers for an agent, named and with units in
//!   `params::METRICS`.
//! Both go into the job record's `steps[i]` (`jobs::note`) and the result
//! (`stepMetrics`, `summaries`). The builders take plain values, so they are
//! tested with fixed examples.

use super::select::Batch;
use serde::Serialize;
use serde_json::{json, Value};
use std::sync::Mutex;

/// One step's note as it goes into the result.
#[derive(Clone, Debug, Serialize)]
pub struct Note {
    /// "第 k/N 步": the step of the job record it belongs to.
    pub step: String,
    pub id: String,
    pub text: String,
}

/// The notes of one run: collected for the result, and handed to the job
/// record (and stderr) as they are made.
#[derive(Default)]
pub struct Notes {
    all: Mutex<Vec<(Note, Value)>>,
}

impl Notes {
    pub fn emit(&self, step: &str, id: &str, (text, metrics): (String, Value)) {
        crate::jobs::note(step, id, &text, &metrics);
        self.all.lock().unwrap().push((Note { step: step.into(), id: id.into(), text }, metrics));
    }
    /// `(summaries, stepMetrics)` for the result.
    pub fn finish(self) -> (Vec<Note>, Value) {
        let all = self.all.into_inner().unwrap();
        let mut m = serde_json::Map::new();
        for (n, v) in &all {
            m.insert(n.id.clone(), v.clone());
        }
        (all.into_iter().map(|x| x.0).collect(), Value::Object(m))
    }
}

fn num(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64)
}

fn angle(a: f64) -> String {
    format!("{a:+.0}°")
}

/// The label `select.rs` gives a view left out as a candidate ("leave out +50°").
pub const LEAVE_OUT: &str = "leave out";

/// Alignment: from `auto::report`'s `series` and `views`.
pub fn align(report: &Value) -> (String, Value) {
    let s = &report["series"];
    let views = report["views"].as_array().cloned().unwrap_or_default();
    let used: Vec<&Value> = views.iter().filter(|v| v["excluded"] != json!(true)).collect();
    let res: Vec<f64> = used.iter().filter_map(|v| num(v, "residual")).collect();
    let mean = num(s, "residual");
    let rms = (!res.is_empty()).then(|| (res.iter().map(|r| r * r).sum::<f64>() / res.len() as f64).sqrt());
    let max = res.iter().copied().reduce(f64::max);
    let excluded: Vec<Value> = views.iter().filter(|v| v["excluded"] == json!(true)).map(|v| json!({"z": v["z"], "angle": v["angle"], "why": v["why"]})).collect();
    let total = views.len();
    let metrics = json!({
        "axis": s["axis"], "patch": s["patch"], "residualMean": mean, "residualRms": rms, "residualMax": max,
        "views": {"used": used.len(), "total": total}, "tiltOffset": s["tiltOffset"], "alignBin": s["alignBin"],
        "perView": views.iter().map(|v| json!({"z": v["z"], "angle": v["angle"], "residual": v["residual"]})).collect::<Vec<_>>(),
        "excluded": excluded,
    });
    let mut t = match mean {
        Some(m) => format!("Alignment: {} of {total} views, mean residual {m:.2} px", used.len()),
        None => "Alignment: no result yet".to_string(),
    };
    if let Some(a) = num(s, "axis") {
        t += &format!(", tilt axis {a:.1}°");
    }
    if let Some(p) = s["patch"].as_object() {
        t += &format!(", patch layout {}x{}/{}", p["nx"], p["ny"], p["size"]);
    }
    if !excluded.is_empty() {
        let names: Vec<String> = excluded.iter().filter_map(|e| e["angle"].as_f64()).map(angle).collect();
        t += &format!(", {} view{} left out ({})", excluded.len(), if excluded.len() == 1 { "" } else { "s" }, names.join(", "));
    }
    (t, metrics)
}

/// CTF fit: from `auto::report`.
pub fn ctf(report: &Value) -> (String, Value) {
    let s = &report["series"];
    let views = report["views"].as_array().cloned().unwrap_or_default();
    let metrics = json!({
        "defocusUm": s["defocusUm"], "fitA": s["ctfFitA"], "gradient": s["ctfGradient"],
        "perView": views.iter().map(|v| json!({"z": v["z"], "angle": v["angle"], "defocusUm": v["defocusUm"], "astigmatismUm": v["astigmatismUm"],
            "astigmatismAngle": v["astigmatismAngle"], "fitA": v["ctfFitA"], "score": v["ctfScore"]})).collect::<Vec<_>>(),
    });
    let t = match (num(s, "defocusUm"), num(s, "ctfFitA")) {
        (Some(d), Some(f)) => format!("CTF: median defocus {d:.2} µm, fit reaches about {f:.1} Å"),
        (Some(d), None) => format!("CTF: median defocus {d:.2} µm (fit resolution unknown)"),
        _ => "CTF: no result yet".to_string(),
    };
    (t, metrics)
}

/// The held-out search of 精对齐: every candidate with its gain and error.
/// `sigma` is the bar; `final_patch`/`final_excluded` what the alignment has after it.
pub fn select(batches: &[Batch], sigma: f64, final_patch: Option<[usize; 3]>, final_excluded: &[usize]) -> (String, Value) {
    let mut cands = vec![];
    for (i, b) in batches.iter().enumerate() {
        for m in &b.moves {
            cands.push(json!({"batch": i, "move": m.0, "gain": m.1, "se": m.2, "kept": b.kept.as_deref() == Some(m.0.as_str())}));
        }
    }
    let kept: Vec<&str> = batches.iter().filter_map(|b| b.kept.as_deref()).collect();
    let metrics = json!({
        "baseFrc": batches.first().map(|b| b.base), "candidates": cands, "kept": kept, "sigma": sigma,
        "patchFinal": final_patch.map(|p| json!({"nx": p[0], "ny": p[1], "size": p[2]})), "excludedFinal": final_excluded,
    });
    let tried = cands.len();
    if tried == 0 {
        return ("Fine alignment: no candidates to compare".into(), metrics);
    }
    let mut t = format!("Fine alignment: compared {tried} candidates (bar: {sigma} standard errors)");
    let mut told = false;
    for b in batches {
        let Some(k) = b.kept.as_deref() else { continue };
        let m = b.moves.iter().find(|m| m.0 == k);
        let how = m.map_or(String::new(), |m| format!(", because its held-out tomogram was better by {:.4} ± {:.4}", m.1, m.2));
        t += &if k.starts_with(LEAVE_OUT) { format!("; {k}{how}") } else { format!("; patch layout {k} chosen{how}") };
        told = true;
    }
    if !told {
        t += "; none beat the current choice, so it stays";
    }
    (t, metrics)
}

/// Levelling and thickness (`level_as`).
pub fn level(thickness: usize, z_offset: f64, tilt_offset: f64, y_slope_deg: f64) -> (String, Value) {
    let metrics = json!({"thickness": thickness, "zOffset": z_offset, "tiltOffset": tilt_offset, "ySlopeDeg": y_slope_deg});
    (format!("Placement: thickness about {thickness} voxels, depth offset {z_offset:+.1}, levelled by {tilt_offset:+.1}° with a depth slope of {y_slope_deg:+.1}°"), metrics)
}

pub struct Recon<'a> {
    pub method: &'a str,
    pub iterations: usize,
    pub lambda: f32,
    pub bin: usize,
    pub voxel_a: f64,
    pub size: [usize; 3],
    pub views_used: usize,
    pub phase_flip: bool,
}

pub fn reconstruct(r: &Recon) -> (String, Value) {
    let metrics = json!({"method": r.method, "iterations": r.iterations, "lambda": r.lambda, "bin": r.bin, "voxelA": r.voxel_a,
        "size": r.size, "thickness": r.size[2], "viewsUsed": r.views_used, "phaseFlip": r.phase_flip});
    let how = if r.method == "wbp" { "wbp".to_string() } else { format!("{} {} rounds (lambda {})", r.method, r.iterations, r.lambda) };
    (format!("Reconstruction: {how}, {} views, bin {} ({:.1} Å per voxel), {}×{}×{}{}", r.views_used, r.bin, r.voxel_a, r.size[0], r.size[1], r.size[2], if r.phase_flip { ", phase flipped" } else { "" }), metrics)
}

pub fn n2n(steps: usize, loss: Option<f64>) -> (String, Value) {
    (format!("Noise2Noise: trained {steps} steps{}", loss.map_or(String::new(), |l| format!(", final loss {l:.4}"))), json!({"steps": steps, "lossFinal": loss}))
}

pub fn wedge(done: bool, denoised_too: bool, projected_hours: Option<f64>) -> (String, Value) {
    let t = match (done, projected_hours) {
        (true, _) => format!("Missing wedge: done{}", if denoised_too { " (denoised at the same time)" } else { "" }),
        (false, Some(h)) => format!("Missing wedge: skipped, projected {h:.1} hours"),
        _ => "Missing wedge: skipped".to_string(),
    };
    (t, json!({"done": done, "projectedHours": projected_hours, "denoisedToo": denoised_too}))
}

pub fn export(format: &str, views: usize, folder: &str) -> (String, Value) {
    (format!("Export: {format}, {views} views, in {folder}"), json!({"format": format, "views": views, "folder": folder}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example_report() -> Value {
        let views: Vec<Value> = (0..5)
            .map(|z| json!({"z": z, "angle": -40.0 + 20.0 * z as f64, "residual": 1.0 + z as f64 * 0.5, "excluded": z == 4,
                "why": if z == 4 { json!("large residual") } else { Value::Null }, "defocusUm": 3.0, "astigmatismUm": 0.1, "astigmatismAngle": 10.0, "ctfFitA": 20.0, "ctfScore": 0.3}))
            .collect();
        json!({"series": {"axis": -85.5, "patch": {"nx": 9, "ny": 9, "size": 80}, "residual": 1.8, "defocusUm": 3.0, "ctfFitA": 20.0, "ctfGradient": 0.01, "tiltOffset": 0.0, "alignBin": 4}, "views": views})
    }

    #[test]
    fn alignment_summary_and_metrics_from_a_report() {
        let (t, m) = align(&example_report());
        assert_eq!(t, "Alignment: 4 of 5 views, mean residual 1.80 px, tilt axis -85.5°, patch layout 9x9/80, 1 view left out (+40°)");
        assert_eq!(m["views"], json!({"used": 4, "total": 5}));
        assert_eq!(m["residualMax"], json!(2.5));
        assert!((m["residualRms"].as_f64().unwrap() - (3.375f64).sqrt()).abs() < 1e-9);
        assert_eq!(m["perView"].as_array().unwrap().len(), 5);
        assert_eq!(m["excluded"][0]["why"], json!("large residual"));
    }

    #[test]
    fn ctf_summary() {
        let (t, m) = ctf(&example_report());
        assert_eq!(t, "CTF: median defocus 3.00 µm, fit reaches about 20.0 Å");
        assert_eq!(m["perView"][0]["fitA"], json!(20.0));
    }

    #[test]
    fn selection_names_the_winner_and_its_evidence() {
        let b = vec![Batch { base: 0.31, moves: vec![("9x9/80".into(), 0.0014, 0.0006), ("5x5/400".into(), -0.001, 0.0005)], kept: Some("9x9/80".into()) }];
        let (t, m) = select(&b, 2.0, Some([9, 9, 80]), &[3]);
        assert!(t.contains("patch layout 9x9/80 chosen, because its held-out tomogram was better by 0.0014 ± 0.0006"), "{t}");
        assert_eq!(m["candidates"].as_array().unwrap().len(), 2);
        assert_eq!(m["candidates"][0]["kept"], json!(true));
        assert_eq!(m["candidates"][1]["kept"], json!(false));
        assert_eq!(m["excludedFinal"], json!([3]));
        let none = vec![Batch { base: 0.3, moves: vec![("leave out +50°".into(), 0.0, 0.1)], kept: None }];
        assert!(select(&none, 2.0, None, &[]).0.contains("it stays"));
        assert!(select(&[], 2.0, None, &[]).0.contains("no candidates"));
    }

    #[test]
    fn later_steps() {
        let (t, m) = reconstruct(&Recon { method: "sart", iterations: 3, lambda: 0.5, bin: 4, voxel_a: 9.0, size: [900, 960, 300], views_used: 41, phase_flip: true });
        assert!(t.contains("sart 3 rounds") && t.contains("41 views") && t.contains("900×960×300"), "{t}");
        assert_eq!(m["size"], json!([900, 960, 300]));
        assert_eq!(n2n(1000, None).0, "Noise2Noise: trained 1000 steps");
        assert!(wedge(false, false, Some(2.5)).0.contains("2.5 hours"));
        assert!(level(300, -12.0, 1.5, 0.0).0.contains("thickness about 300"));
        assert_eq!(export("relion5", 41, "/x").1["views"], json!(41));
    }

    #[test]
    fn every_metric_listed_in_the_table_is_produced() {
        let (_, a) = align(&example_report());
        let (_, c) = ctf(&example_report());
        let (_, s) = select(&[], 2.0, None, &[]);
        let (_, l) = level(1, 0.0, 0.0, 0.0);
        let (_, r) = reconstruct(&Recon { method: "sart", iterations: 1, lambda: 0.5, bin: 1, voxel_a: 1.0, size: [1, 1, 1], views_used: 1, phase_flip: false });
        let (_, n) = n2n(1, Some(0.1));
        let (_, w) = wedge(true, false, None);
        let (_, e) = export("relion5", 1, "/");
        for x in crate::params::METRICS {
            let v = match x.step {
                "align" => &a, "ctf" => &c, "select" => &s, "level" => &l, "reconstruct" => &r, "n2n" => &n, "wedge" => &w, "export" => &e,
                other => panic!("metric step {other}"),
            };
            assert!(v.get(x.name).is_some(), "{} {} is in params::METRICS but the builder does not make it", x.step, x.name);
        }
    }
}
