//! Shared scientific diagnostics (`diagnose() -> (Verdict, Vec<Flag>)`) used across
//! MCP, CLI, and Desktop Pro.
//!
//! Invariants:
//! - Every successful reconstruction/denoise/wedge run attaches a mandatory visual QC
//!   follow-up (`tmv_view { preset: "audit" }`).
//! - At most 2 `next` actions per flag and at most 4 total `next` actions per response.
//! - `adapt_flags_for_profile` guarantees EVERY emitted `next` action conforms strictly
//!   to the active MCP profile's listed schema (when on `l1` and L2/L3 is required,
//!   returns `need_profile` with `needs_user: true` instead of inventing an unlisted tool).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::qc::view::ViewMetrics;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    Warn,
    Fail,
    NeedsChoice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NextAction {
    pub tool: String,
    pub args: Value,
    pub why: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub needs_user: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub need_profile: Option<String>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Flag {
    pub code: String,
    pub severity: Severity,
    pub rule_version: String,
    pub evidence: Value,
    #[serde(default)]
    pub next: Vec<NextAction>,
}

const RULE_VER: &str = "diag-v1";

/// Diagnoses a `tmv_inspect` output.
pub fn diagnose_inspect(path: &str, val: &Value) -> (Verdict, Vec<Flag>) {
    let mut flags = Vec::new();
    let px = val.get("pixelA").and_then(Value::as_f64).unwrap_or(0.0);
    if !px.is_finite() || px <= 0.0 || (px - 1.0).abs() < 1e-6 {
        flags.push(Flag {
            code: "F_NO_PIXEL_SIZE".into(),
            severity: Severity::Warn,
            rule_version: RULE_VER.into(),
            evidence: json!({ "pixelA": px }),
            next: vec![NextAction {
                tool: "tmv_help".into(),
                args: json!({ "topic": "conventions" }),
                why: "Pass explicit `pixel` (Å/px) before running reconstruction, segmentation, or FSC".into(),
                needs_user: true,
                need_profile: None,
            }],
        });
    }
    let dims = val.get("dims").and_then(Value::as_array);
    let nz = dims
        .and_then(|a| a.get(2))
        .and_then(Value::as_u64)
        .unwrap_or(1);
    if nz >= 16 {
        flags.push(Flag {
            code: "F_VISUAL_QC_AVAILABLE".into(),
            severity: Severity::Info,
            rule_version: RULE_VER.into(),
            evidence: json!({ "nz": nz }),
            next: vec![NextAction {
                tool: "tmv_view".into(),
                args: json!({ "input": path, "preset": "audit" }),
                why: "Inspect orthogonal slices and 5-decade XZ FFT before heavy processing".into(),
                needs_user: false,
                need_profile: None,
            }],
        });
    }
    let verdict = if flags.iter().any(|f| f.severity == Severity::Warn) {
        Verdict::Warn
    } else {
        Verdict::Pass
    };
    (verdict, cap_flags(flags))
}

/// Diagnoses quantitative measurements from `tmv_view`.
pub fn diagnose_view(path: &str, m: &ViewMetrics) -> (Verdict, Vec<Flag>) {
    let mut flags = Vec::new();
    if !m.spacing_calibrated {
        flags.push(Flag {
            code: "F_NO_PIXEL_SIZE".into(),
            severity: Severity::Warn,
            rule_version: RULE_VER.into(),
            evidence: json!({ "pixelA": m.pixel_a }),
            next: vec![],
        });
    }
    if let Some(tilt) = m.plane_tilt_deg {
        if tilt >= 6.0 {
            flags.push(Flag {
                code: "F_LAMELLA_TILT".into(),
                severity: Severity::Warn,
                rule_version: RULE_VER.into(),
                evidence: json!({ "planeTiltDeg": tilt, "ySlopeEst": m.y_slope_est }),
                next: vec![NextAction {
                    tool: "tmv_op".into(),
                    args: json!({ "op": "geometry.plane", "args": { "input": path } }),
                    why: "Measure exact lamella plane tilt and adjust y_slope/z_offset or level volume".into(),
                    needs_user: false,
                    need_profile: Some("standard".into()),
                }],
            });
        }
    }
    if let Some(clip) = m.clipped_fraction {
        if clip >= 0.25 {
            flags.push(Flag {
                code: "F_Z_CLIPPED".into(),
                severity: Severity::Warn,
                rule_version: RULE_VER.into(),
                evidence: json!({ "specimenZExtent": m.specimen_z_extent, "dims": m.dims }),
                next: vec![NextAction {
                    tool: "tmv_tomo".into(),
                    args: json!({ "input": path, "purpose": "display", "dry_run": true }),
                    why: "Specimen approaches Z boundary; consider increasing thickness or shifting z_offset in L2".into(),
                    needs_user: false,
                    need_profile: Some("l2".into()),
                }],
            });
        }
    }
    let verdict = if flags.iter().any(|f| f.severity == Severity::Warn) {
        Verdict::Warn
    } else {
        Verdict::Pass
    };
    (verdict, cap_flags(flags))
}

/// Diagnoses `tmv_denoise` / `tmv_wedge` outputs and always attaches `tmv_view(audit)`.
pub fn diagnose_denoise(output_path: Option<&str>, val: &Value) -> (Verdict, Vec<Flag>) {
    let mut flags = Vec::new();
    let mut warn = false;
    if let Some(mode) = val.get("splitMode").or_else(|| val.get("halfOrigin")).and_then(Value::as_str) {
        if matches!(mode, "z_interleaved" | "adjacent_slice_shift" | "single" | "unavailable") {
            warn = true;
            flags.push(Flag {
                code: "F_PSEUDO_HALVES".into(),
                severity: Severity::Warn,
                rule_version: RULE_VER.into(),
                evidence: json!({ "halfOrigin": mode }),
                next: vec![],
            });
        }
    }
    if val.get("nonDefaultConfig").and_then(Value::as_bool) == Some(true) {
        warn = true;
        flags.push(Flag {
            code: "F_NON_DEFAULT_CONFIG".into(),
            severity: Severity::Warn,
            rule_version: RULE_VER.into(),
            evidence: json!({ "nonDefaultConfig": true }),
            next: vec![],
        });
    }
    if let Some(out) = output_path {
        flags.push(Flag {
            code: "F_VERIFY_VISUAL_QC".into(),
            severity: Severity::Info,
            rule_version: RULE_VER.into(),
            evidence: json!({ "output": out }),
            next: vec![NextAction {
                tool: "tmv_view".into(),
                args: json!({ "input": out, "preset": "audit" }),
                why: "Mandatory visual audit of XY/XZ/YZ slices and 5-decade XZ FFT".into(),
                needs_user: false,
                need_profile: None,
            }],
        });
    }
    (if warn { Verdict::Warn } else { Verdict::Pass }, cap_flags(flags))
}

/// Diagnoses `tmv_tomo` outputs and attaches `tmv_view(audit)`.
pub fn diagnose_tomo(output_path: Option<&str>, val: &Value) -> (Verdict, Vec<Flag>) {
    let mut flags = Vec::new();
    let mut warn = false;
    if val.get("dualUnmerged").and_then(Value::as_bool) == Some(true) {
        warn = true;
        flags.push(Flag {
            code: "F_DUAL_REG_WEAK".into(),
            severity: Severity::Warn,
            rule_version: RULE_VER.into(),
            evidence: json!({ "dualUnmerged": true }),
            next: vec![NextAction {
                tool: "tmv_ops".into(),
                args: json!({ "query": "dual" }),
                why: "Inspect individual A/B axes and run L3 dual.register / dual.combine with manual init".into(),
                needs_user: false,
                need_profile: Some("standard".into()),
            }],
        });
    }
    if let Some(out) = output_path {
        flags.push(Flag {
            code: "F_VERIFY_VISUAL_QC".into(),
            severity: Severity::Info,
            rule_version: RULE_VER.into(),
            evidence: json!({ "output": out }),
            next: vec![NextAction {
                tool: "tmv_view".into(),
                args: json!({ "input": out, "preset": "audit" }),
                why: "Mandatory visual audit of reconstructed tomogram slices & XZ missing-wedge FFT".into(),
                needs_user: false,
                need_profile: None,
            }],
        });
    }
    (if warn { Verdict::Warn } else { Verdict::Pass }, cap_flags(flags))
}

/// Diagnoses `tmv_autoseg` outputs (including out-of-domain membrane fallback -> `F_OOD_MEMBRANE`).
pub fn diagnose_autoseg(input: &str, labels_out: Option<&str>, val: &Value) -> (Verdict, Vec<Flag>) {
    let mut flags = Vec::new();
    let mut warn = false;
    let fallback = val
        .get("membraneFallback")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || val
            .get("membraneBackend")
            .and_then(Value::as_str)
            .is_some_and(|s| s.contains("hessian") && s.contains("fallback"));
    if fallback {
        warn = true;
        flags.push(Flag {
            code: "F_OOD_MEMBRANE".into(),
            severity: Severity::Warn,
            rule_version: RULE_VER.into(),
            evidence: json!({ "membraneBackend": val.get("membraneBackend") }),
            next: vec![
                NextAction {
                    tool: "tmv_autoseg".into(),
                    args: json!({ "input": input, "specimen_profile": "resin" }),
                    why: "Retry with explicit specimen_profile (e.g. resin) or train a 3D Forest via tmv_seg_learn".into(),
                    needs_user: false,
                    need_profile: Some("l2".into()),
                },
            ],
        });
    }
    if let Some(lbl) = labels_out {
        flags.push(Flag {
            code: "F_VERIFY_OVERLAY".into(),
            severity: Severity::Info,
            rule_version: RULE_VER.into(),
            evidence: json!({ "labels": lbl }),
            next: vec![NextAction {
                tool: "tmv_view".into(),
                args: json!({ "input": input, "preset": "overlay", "labels": lbl }),
                why: "Visually inspect segmentation mask overlay on raw slices".into(),
                needs_user: false,
                need_profile: None,
            }],
        });
    }
    (if warn { Verdict::Warn } else { Verdict::Pass }, cap_flags(flags))
}

fn cap_flags(mut flags: Vec<Flag>) -> Vec<Flag> {
    let mut total_next = 0usize;
    for f in &mut flags {
        f.next.truncate(2);
        let remaining = 4usize.saturating_sub(total_next);
        f.next.truncate(remaining);
        total_next += f.next.len();
    }
    flags
}

/// Ensures every `Flag.next` strictly references a tool listed in `visible_tools`.
/// If a suggested next action requires a higher profile (`standard` / `l2`), rewrites it
/// into a safe `need_profile` advisory with `needs_user: true` (never emitting an unlisted tool call!).
pub fn adapt_flags_for_profile(mut flags: Vec<Flag>, visible_tools: &[String]) -> Vec<Flag> {
    for f in &mut flags {
        for n in &mut f.next {
            if !visible_tools.iter().any(|t| t == &n.tool) {
                let req_prof = n.need_profile.clone().unwrap_or_else(|| "l2".into());
                n.needs_user = true;
                n.need_profile = Some(req_prof.clone());
                n.args = json!({
                    "topic": "profiles",
                    "requiredProfile": req_prof,
                    "restartCommand": format!("tmv mcp --profile {req_prof}"),
                });
                n.tool = if visible_tools.iter().any(|t| t == "tmv_help") {
                    "tmv_help".into()
                } else {
                    "need_profile".into()
                };
            }
        }
    }
    cap_flags(flags)
}
