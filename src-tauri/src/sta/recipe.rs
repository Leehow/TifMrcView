//! Zero-code `.tmvrecipe` (`format: "tmvrecipe/1"`) recipe card loader, validator,
//! shared `TMS-1` runner, and byte-reproducible `receipt.json` exporter.
//!
//! Hardened per Tri-Party Stage 4 `sta-desktop-selection-ux/tri-party/04_final_design.md` §3.5:
//! - Single UTF-8 JSON file embedding native `TMS-1` source + verified `tms1_sha256`.
//! - Exposes at most 3 plain-Chinese UI controls; extra params with defaults are locked to author
//!   defaults (only rejects when an extra param is required with no default).
//! - Writes `receipt.json` capturing `recipe_sha256 + inputs_sha256 + params + journal + engine_build + seed_sha256`
//!   so replaying on MCP reproduces a byte-identical `TMVSEED1`.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::artifacts::{atomic_write_json, now_utc_s, ReadPolicy, SandboxLevel, WritePolicy};
use crate::script::{check_recipe, execute_recipe, RecipeRunRequest};

pub const RECIPE_FORMAT: &str = "tmvrecipe/1";
pub const MAX_VISIBLE_CONTROLS: usize = 3;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecipeControl {
    pub param: String,
    pub label: String,
    /// `"slider" | "number" | "toggle" | "select"`
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default)]
    pub default: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecipeInputSlot {
    pub alias: String,
    pub label: String,
    /// `"volume" | "labels.class" | "anchor" | "example.pick"`
    pub bind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_name: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecipeCardMeta {
    pub title: String,
    pub summary: String,
    #[serde(default)]
    pub inputs: Vec<RecipeInputSlot>,
    #[serde(default)]
    pub controls: Vec<RecipeControl>,
    /// Optional column name enabling the instant strictness slider on recipe output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strictness_score_col: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TmvRecipeFile {
    pub format: String,
    pub tms1_source: String,
    pub tms1_sha256: String,
    pub card: RecipeCardMeta,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ValidatedRecipeCard {
    pub recipe_sha256: String,
    pub tms1_sha256: String,
    pub title: String,
    pub summary: String,
    pub inputs: Vec<RecipeInputSlot>,
    /// At most 3 controls rendered in the Desktop zero-code card.
    pub visible_controls: Vec<RecipeControl>,
    /// Extra controls beyond 3 locked to their author defaults (never shown as clutter).
    pub locked_defaults: BTreeMap<String, Value>,
    pub strictness_score_col: Option<String>,
    pub tms1_source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecipeReceipt {
    pub schema: String,
    pub recipe_sha256: String,
    pub tms1_sha256: String,
    pub params: BTreeMap<String, Value>,
    pub inputs_sha256: BTreeMap<String, String>,
    pub journal: Vec<Value>,
    pub engine_build: String,
    pub seed_sha256: Option<String>,
    pub result_id: Option<String>,
    pub created_utc_s: u64,
}

/// Loads and validates a `.tmvrecipe` file:
/// - Verifies `format == "tmvrecipe/1"`
/// - Verifies `tms1_sha256 == sha256(tms1_source)`
/// - Statically typechecks embedded `TMS-1` via pure read-only `check_recipe()`
/// - Caps visible UI controls at 3; locks extra controls with defaults; rejects extra required controls without defaults.
pub fn load_recipe_card(path: &Path) -> Result<ValidatedRecipeCard> {
    let raw = std::fs::read(path)
        .with_context(|| format!("无法读取配方卡片 `{}`", path.display()))?;
    parse_recipe_card_bytes(&raw)
}

pub fn parse_recipe_card_bytes(raw: &[u8]) -> Result<ValidatedRecipeCard> {
    let recipe_sha256 = format!("{:x}", Sha256::digest(raw));
    let parsed: TmvRecipeFile = serde_json::from_slice(raw)
        .context("E_RECIPE_FORMAT: `.tmvrecipe` 不是合法的 UTF-8 JSON")?;
    if parsed.format != RECIPE_FORMAT {
        bail!("E_RECIPE_FORMAT: 不支持的配方格式 `{}`（需要 `{RECIPE_FORMAT}`）", parsed.format);
    }
    let got_sha = format!("{:x}", Sha256::digest(parsed.tms1_source.as_bytes()));
    if !parsed.tms1_sha256.is_empty() && parsed.tms1_sha256 != got_sha {
        bail!(
            "E_RECIPE_TAMPERED: 内嵌 TMS-1 摘要不匹配（声明 {}，实算 {}）",
            parsed.tms1_sha256,
            got_sha
        );
    }

    // Pure read-only static type & unit check of embedded TMS-1!
    let _check = check_recipe(&parsed.tms1_source, None)
        .map_err(|d| anyhow!("E_RECIPE_INVALID_TMS1: {d}"))?;

    let mut visible = Vec::new();
    let mut locked = BTreeMap::new();
    for (idx, ctrl) in parsed.card.controls.into_iter().enumerate() {
        if idx < MAX_VISIBLE_CONTROLS {
            visible.push(ctrl);
        } else if !ctrl.default.is_null() {
            locked.insert(ctrl.param, ctrl.default);
        } else {
            bail!(
                "E_RECIPE_TOO_MANY_REQUIRED: 配方控件 `{}` 超出 3 个上限且没有默认值，拒绝载入",
                ctrl.param
            );
        }
    }

    Ok(ValidatedRecipeCard {
        recipe_sha256,
        tms1_sha256: got_sha,
        title: parsed.card.title,
        summary: parsed.card.summary,
        inputs: parsed.card.inputs,
        visible_controls: visible,
        locked_defaults: locked,
        strictness_score_col: parsed.card.strictness_score_col,
        tms1_source: parsed.tms1_source,
    })
}

/// Runs a validated `.tmvrecipe` card through the exact same `script::execute_recipe` engine
/// as MCP and writes a reproducible `receipt.json` alongside outputs!
pub fn run_recipe_card(
    card: &ValidatedRecipeCard,
    named_inputs: BTreeMap<String, String>,
    user_params: BTreeMap<String, Value>,
    journal: Vec<Value>,
    out_dir: &Path,
) -> Result<(Value, RecipeReceipt)> {
    let mut merged_params = card.locked_defaults.clone();
    for (k, v) in user_params {
        merged_params.insert(k, v);
    }
    let wp = WritePolicy::default();
    let rp = ReadPolicy::default();
    let req = RecipeRunRequest {
        recipe: Some(card.tms1_source.clone()),
        recipe_sha: None,
        named_inputs: named_inputs.clone(),
        wired_inputs: Default::default(),
        params: if merged_params.is_empty() {
            None
        } else {
            Some(Value::Object(merged_params.clone().into_iter().collect()))
        },
        out_dir: Some(out_dir.to_path_buf()),
        dry_run: false,
        sandbox_level: SandboxLevel::ProcessOnly,
    };
    let (res, _slots) = execute_recipe(&req, &wp, &rp)?;

    // Compute input file SHA-256 map & output seed SHA-256 for byte-exact MCP replay!
    let mut inputs_sha256 = BTreeMap::new();
    for (alias, path) in &named_inputs {
        if let Ok((sha, _)) = crate::artifacts::sha256_file(Path::new(path)) {
            inputs_sha256.insert(alias.clone(), sha);
        }
    }
    let seed_sha256 = res
        .emitted_files
        .get("seeds")
        .and_then(|p| crate::artifacts::sha256_file(Path::new(p)).ok())
        .map(|(s, _)| s);

    let receipt = RecipeReceipt {
        schema: "tmv-recipe-receipt-v1".into(),
        recipe_sha256: card.recipe_sha256.clone(),
        tms1_sha256: card.tms1_sha256.clone(),
        params: merged_params,
        inputs_sha256,
        journal,
        engine_build: crate::cli::VERSION.into(),
        seed_sha256,
        result_id: res.result_id.clone(),
        created_utc_s: now_utc_s(),
    };
    if let Some(ref rdir) = res.result_dir {
        let _ = atomic_write_json(&Path::new(rdir).join("receipt.json"), &receipt, true);
    }

    Ok((
        json!({
            "ok": true,
            "result": res,
            "receipt": receipt,
        }),
        receipt,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tms() -> &'static str {
        r#"
P = params(d_min=35nm, d_max=65nm, psi_min=0.85, max_gap=45nm)
ves_c = obj.cc(anchor.state(inp.anchor, "Inside"), conn=6, min_vol=1e4nm3)
vm = obj.measure(ves_c, features=["volume", "deq", "sphericity", "closed"])
ves_ok = tbl.filter(vm, vm.closed and vm.sphericity >= P.psi_min and vm.deq_nm >= P.d_min and vm.deq_nm <= P.d_max)
emit("vesicles", ves_ok)
"#
    }

    #[test]
    fn recipe_card_caps_controls_at_3_and_rejects_tampered_sha() {
        let src = sample_tms();
        let sha = format!("{:x}", Sha256::digest(src.as_bytes()));
        let card_json = json!({
            "format": "tmvrecipe/1",
            "tms1Source": src,
            "tms1Sha256": sha,
            "card": {
                "title": "突触囊泡筛选",
                "summary": "只挑接近突触活性区的完整囊泡",
                "inputs": [
                    { "alias": "anchor", "label": "膜内腔", "bind": "anchor" }
                ],
                "controls": [
                    { "param": "d_min", "label": "最小直径", "kind": "slider", "unit": "nm", "min": 20, "max": 80, "default": "35nm" },
                    { "param": "d_max", "label": "最大直径", "kind": "slider", "unit": "nm", "min": 30, "max": 120, "default": "65nm" },
                    { "param": "psi_min", "label": "圆度下限", "kind": "slider", "min": 0.5, "max": 1.0, "default": 0.85 },
                    { "param": "max_gap", "label": "最大距离（自动锁定）", "kind": "slider", "unit": "nm", "default": "45nm" }
                ]
            }
        });
        let val = parse_recipe_card_bytes(&serde_json::to_vec(&card_json).unwrap()).unwrap();
        assert_eq!(val.visible_controls.len(), 3);
        assert_eq!(val.locked_defaults.get("max_gap"), Some(&json!("45nm")));

        // Tampered sha rejected
        let mut bad = card_json.clone();
        bad["tms1Sha256"] = json!("0000000000000000000000000000000000000000000000000000000000000000");
        assert!(parse_recipe_card_bytes(&serde_json::to_vec(&bad).unwrap()).is_err());

        // 4th control with null default rejected
        let mut bad2 = card_json;
        bad2["card"]["controls"][3]["default"] = Value::Null;
        assert!(parse_recipe_card_bytes(&serde_json::to_vec(&bad2).unwrap()).is_err());
    }
}
