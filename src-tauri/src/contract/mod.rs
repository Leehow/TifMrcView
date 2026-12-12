//! Hand-written single source of truth for TifMrcView Pro's 3-tier Agent-First MCP contract.
//!
//! Generates:
//! - Strictly closed JSON Schemas (`additionalProperties: false`, zero untyped `object`,
//!   zero `oneOf`/`$ref`, zero `overrides_json` bypasses) for `legacy`, `l1`, `standard`, `l2`, `l3-native`.
//! - Typed domain error codes (`TmvError`) with recovery hints and `valid_keys`.
//! - L3 operator catalog (`OpSpec`) with port types, execution classes, and internal peak-memory formulas.
//! - Dual-entrypoint machine-first docs (`tmv_help` & `tmv://docs/*` resources & `docs/mcp.md`).

pub mod docs;
pub mod errors;
pub mod ops;
pub mod tools;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub use docs::{help_page, list_doc_resources, read_doc_resource, render_mcp_markdown};
pub use errors::{ErrorCode, RecoveryHint, TmvError};
pub use ops::{
    ExecClass, OpSpec, PortSpec, PortType, all_ops, find_op, ops_schema_native_tools, search_ops,
};
pub use tools::{
    profile_instructions, tool_definitions_for_profile, tool_names_for_profile, validate_tool_args,
    ToolExecClass, tool_exec_class,
};

/// Server startup profile controlling both tool exposure and parameter ceiling.
/// Constant per session (`tools.listChanged: false`) to protect LLM prompt KV-cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Profile {
    Legacy,
    L1,
    Standard,
    L2,
    L3Native,
}

impl Default for Profile {
    fn default() -> Self {
        Self::Standard
    }
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "legacy" => Ok(Self::Legacy),
            "l1" | "autopilot" | "minimal" => Ok(Self::L1),
            "standard" | "std" | "default" => Ok(Self::Standard),
            "l2" | "pro" | "expert" => Ok(Self::L2),
            "l3-native" | "l3" | "native" => Ok(Self::L3Native),
            other => bail!(
                "E_INVALID_ARGS: unknown MCP profile `{other}` (use legacy|l1|standard|l2|l3-native)"
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::L1 => "l1",
            Self::Standard => "standard",
            Self::L2 => "l2",
            Self::L3Native => "l3-native",
        }
    }

    /// Hard CI token ceiling for `tools/list` under this profile.
    pub fn token_ceiling(self) -> usize {
        match self {
            Self::L1 => 2_000,
            Self::Standard => 2_800,
            Self::Legacy => 9_500,
            Self::L2 => 12_500,
            Self::L3Native => 24_000,
        }
    }
}

/// Conservative dual-estimator token counter (byte-based cl100k approximation AND
/// whitespace/punctuation subword approximation, returning `max(est_a, est_b)` for CI safety).
pub fn estimate_tokens(text: &str) -> usize {
    let char_est = (text.len() as f64 / 3.6).ceil() as usize;
    let mut subwords = 0usize;
    let mut in_word = false;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            if !in_word {
                subwords += 1;
                in_word = true;
            }
        } else {
            in_word = false;
            if !ch.is_ascii_whitespace() {
                subwords += 1;
            }
        }
    }
    char_est.max((subwords as f64 * 0.65).ceil() as usize)
}
