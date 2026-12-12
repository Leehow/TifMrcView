//! Stable English domain error codes and structured agent-recovery payloads.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorCode {
    EInvalidArgs,
    EUnknownTool,
    EProfileRequired,
    EPathDenied,
    EOverwriteProtected,
    EPixelUncalibrated,
    EGpuBusy,
    EGpuLockError,
    EMemoryBudget,
    ETypeMismatch,
    EFrameMismatch,
    EPseudoHalves,
    EDualAxisUnmerged,
    EJobNotFound,
    ECancelled,
    ERendererUnavailable,
    EPipelineInvalid,
    EInternal,
}

impl ErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EInvalidArgs => "E_INVALID_ARGS",
            Self::EUnknownTool => "E_UNKNOWN_TOOL",
            Self::EProfileRequired => "E_PROFILE_REQUIRED",
            Self::EPathDenied => "E_PATH_DENIED",
            Self::EOverwriteProtected => "E_OVERWRITE_PROTECTED",
            Self::EPixelUncalibrated => "E_PIXEL_UNCALIBRATED",
            Self::EGpuBusy => "E_GPU_BUSY",
            Self::EGpuLockError => "E_GPU_LOCK_ERROR",
            Self::EMemoryBudget => "E_MEMORY_BUDGET",
            Self::ETypeMismatch => "E_TYPE_MISMATCH",
            Self::EFrameMismatch => "E_FRAME_MISMATCH",
            Self::EPseudoHalves => "E_PSEUDO_HALVES",
            Self::EDualAxisUnmerged => "E_DUAL_AXIS_UNMERGED",
            Self::EJobNotFound => "E_JOB_NOT_FOUND",
            Self::ECancelled => "E_CANCELLED",
            Self::ERendererUnavailable => "E_RENDERER_UNAVAILABLE",
            Self::EPipelineInvalid => "E_PIPELINE_INVALID",
            Self::EInternal => "E_INTERNAL",
        }
    }

    pub fn from_message(msg: &str) -> Self {
        let pairs: [(&str, Self); 17] = [
            ("E_INVALID_ARGS", Self::EInvalidArgs),
            ("E_UNKNOWN_TOOL", Self::EUnknownTool),
            ("E_PROFILE_REQUIRED", Self::EProfileRequired),
            ("E_PATH_DENIED", Self::EPathDenied),
            ("E_OVERWRITE_PROTECTED", Self::EOverwriteProtected),
            ("E_PIXEL_UNCALIBRATED", Self::EPixelUncalibrated),
            ("E_GPU_BUSY", Self::EGpuBusy),
            ("E_GPU_LOCK_ERROR", Self::EGpuLockError),
            ("E_MEMORY_BUDGET", Self::EMemoryBudget),
            ("E_TYPE_MISMATCH", Self::ETypeMismatch),
            ("E_FRAME_MISMATCH", Self::EFrameMismatch),
            ("E_PSEUDO_HALVES", Self::EPseudoHalves),
            ("E_DUAL_AXIS_UNMERGED", Self::EDualAxisUnmerged),
            ("E_JOB_NOT_FOUND", Self::EJobNotFound),
            ("E_CANCELLED", Self::ECancelled),
            ("RENDERER_UNAVAILABLE", Self::ERendererUnavailable),
            ("E_PIPELINE_INVALID", Self::EPipelineInvalid),
        ];
        for (needle, code) in pairs {
            if msg.contains(needle) {
                return code;
            }
        }
        if msg.contains("像素大小") || msg.contains("pixel size") || msg.contains("物理像素尺寸") {
            return Self::EPixelUncalibrated;
        }
        if msg.contains("refusing to overwrite") {
            return Self::EOverwriteProtected;
        }
        if msg.contains("missing required") || msg.contains("unknown argument") {
            return Self::EInvalidArgs;
        }
        Self::EInternal
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::EInvalidArgs => "Arguments failed schema, type, range, or required-key validation.",
            Self::EUnknownTool => "Requested tool is not exposed in the active MCP profile.",
            Self::EProfileRequired => "Operation requires starting `tmv mcp` with a higher profile (`standard` or `l2`).",
            Self::EPathDenied => "Target path lies outside configured `--root` / `--workspace` boundaries.",
            Self::EOverwriteProtected => "Refused to overwrite raw data, tilt metadata, or existing manual `.labels.tif`.",
            Self::EPixelUncalibrated => "Calibrated physical voxel spacing (Å/px) is missing; pass `pixel` explicitly.",
            Self::EGpuBusy => "Target GPU lock is currently held by another process.",
            Self::EGpuLockError => "Failed to open or acquire the cross-process GPU lock (fail-closed).",
            Self::EMemoryBudget => "Estimated peak RAM/VRAM exceeds safe unified/host memory budget.",
            Self::ETypeMismatch => "DAG edge connects incompatible L3 port types (e.g. ScoreField -> LogOdds).",
            Self::EFrameMismatch => "Volumes/labels do not share identical dimensions, spacing, origin, or ROI offset.",
            Self::EPseudoHalves => "Refused to compute FSC resolution on synthetic Z-interleaved or adjacent-shift halves.",
            Self::EDualAxisUnmerged => "Dual-axis registration correlation was weak; A/B single-axis volumes were preserved.",
            Self::EJobNotFound => "Background job ID was not found in the active workspace job store.",
            Self::ECancelled => "Operation was cancelled before completion.",
            Self::ERendererUnavailable => "Headless Chromium / WebGL2 renderer is unavailable; use `tmv_view` or export `--bundle`.",
            Self::EPipelineInvalid => "Pipeline DAG violated node/edge limits, acyclicity, or operator constraints.",
            Self::EInternal => "Internal processing error; inspect error details and job logs.",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecoveryHint {
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TmvError {
    pub ok: bool,
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_keys: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recovery: Vec<RecoveryHint>,
}

impl TmvError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        let msg = message.into();
        let recovery = default_recovery(code);
        Self {
            ok: false,
            code: code.as_str().into(),
            message: msg,
            valid_keys: None,
            recovery,
        }
    }

    pub fn from_anyhow(err: &anyhow::Error) -> Self {
        let msg = format!("{err:#}");
        let code = ErrorCode::from_message(&msg);
        Self::new(code, msg)
    }

    pub fn with_valid_keys(mut self, keys: Vec<String>) -> Self {
        self.valid_keys = Some(keys);
        self
    }

    pub fn with_recovery(mut self, hint: RecoveryHint) -> Self {
        self.recovery.push(hint);
        self
    }

    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| json!({ "ok": false, "code": self.code, "message": self.message }))
    }
}

fn default_recovery(code: ErrorCode) -> Vec<RecoveryHint> {
    match code {
        ErrorCode::EPixelUncalibrated => vec![RecoveryHint {
            action: "Pass explicit physical voxel spacing in Å/px via `pixel`.".into(),
            tool: None,
            args: None,
        }],
        ErrorCode::EOverwriteProtected => vec![RecoveryHint {
            action: "Specify a new isolated output path via `out` outside raw source / manual `.labels.tif`.".into(),
            tool: None,
            args: None,
        }],
        ErrorCode::EPathDenied => vec![RecoveryHint {
            action: "Write output inside the allowed `--workspace` / `--root` directory.".into(),
            tool: None,
            args: None,
        }],
        ErrorCode::ETypeMismatch => vec![RecoveryHint {
            action: "Insert explicit calibration converter (e.g. `seg.score_to_logodds` between `ScoreField` and `LogOdds`).".into(),
            tool: Some("tmv_ops".into()),
            args: Some(json!({ "query": "score_to_logodds" })),
        }],
        ErrorCode::EMemoryBudget => vec![RecoveryHint {
            action: "Crop a physical subvolume via `roi` or downsample via `vol.resample` (`bin: 2`).".into(),
            tool: Some("tmv_ops".into()),
            args: Some(json!({ "query": "vol." })),
        }],
        ErrorCode::EPseudoHalves => vec![RecoveryHint {
            action: "Supply genuine independent half tomograms (`even`/`odd` from split tilts or movie frames) for FSC.".into(),
            tool: None,
            args: None,
        }],
        ErrorCode::EGpuBusy => vec![RecoveryHint {
            action: "Check running jobs with `tmv_job(action=\"list\")` or wait before resubmitting.".into(),
            tool: Some("tmv_job".into()),
            args: Some(json!({ "action": "list" })),
        }],
        ErrorCode::ERendererUnavailable => vec![RecoveryHint {
            action: "Use pure-Rust `tmv_view` for slice/FFT QC, or export `--bundle` to render on a Chrome-equipped host.".into(),
            tool: Some("tmv_view".into()),
            args: None,
        }],
        _ => Vec::new(),
    }
}
