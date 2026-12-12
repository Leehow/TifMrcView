//! `TMS-1` static SSA physical-unit recipe language, single-source API registry,
//! pure read-only `check()`, 3D budget ledger, and atomic transactional execution
//! (`tmv_op(op: "script.run")` & `tmv_pipeline`).
//!
//! Hardened per Tri-Party Stage 4 `mcp-script-sandbox/tri-party/04_final_design.md`:
//! - Zero external language runtime crates (extends pure-Rust `pipeline_dag/expr.rs` philosophy).
//! - Pure SSA + compile-time literal `for` unrolling (`<= 16`) + `params`-only static `if`.
//! - Zero runtime `Forcing`, zero data-dependent loops, zero `def`, zero `batch`, zero path strings.
//! - Single-source `registry.rs` drives `check()`, `tmv_help(topic="script_api")`, and Golden CI.

pub mod compiler;
pub mod registry;
pub mod runtime;

pub use compiler::{check_recipe, compile_recipe, CheckReport, TmsDiagnostic, TmsPlan};
pub use registry::{render_script_api_docs, TmsOpSpec, TMS_API_REGISTRY};
pub use runtime::{execute_recipe, RecipeRunRequest, RecipeRunResult};
