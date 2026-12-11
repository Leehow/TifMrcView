//! Strongly-typed L3 operator execution & zero-I/O intra-call DAG pipeline engine.
//!
//! Enforces before allocating a single voxel:
//! - <= 32 nodes, <= 64 edges, acyclic (Kahn topological sort), zero shell/code execution.
//! - Strict `PortType` compatibility (`ScoreField<f32>` cannot connect to `LogOdds<f32>`!).
//! - Unified-memory peak budget estimation (`artifacts::memory::check_budget`).
//! - Consumer reference-counted intermediate buffer dropping & disk scratch spill.
//! - Runtime `VolumeFrame` & `HalfOrigin` validation on every multi-input operator.
//! - Full `.tmv-meta.json` DAG provenance recording for deterministic replay.

pub mod executor;
pub mod expr;
pub mod ops_exec;
pub mod types;

pub use executor::{
    exec_pipeline_json, exec_single_op_json, validate_pipeline, DagPlan, PipelineEdge,
    PipelineNode, PipelineSpec,
};
pub use types::SlotValue;
