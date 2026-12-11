//! Immutable artifact provenance, write-confinement safety, physical volume frame
//! verification, and unified-memory budget accounting shared across CLI, Desktop,
//! MCP, and the L3 DAG pipeline.

pub mod memory;
pub mod meta;
pub mod read_policy;
pub mod safety;

pub use memory::{MemoryBudget, MemoryReservation, SystemMemory};
pub use meta::{
    ArtifactMeta, ArtifactRole, HalfOrigin, ParentRef, VolumeFrame, meta_path_for,
    now_utc_s, read_meta, sha256_bytes, sha256_file, write_meta, META_SCHEMA,
};
pub use read_policy::{
    AllowedJsonSchema, ReadPolicy, SandboxLevel, apply_worker_sandbox_limits, open_nofollow,
    sha256_opened_file,
};
pub use safety::{
    WritePolicy, atomic_write_bytes, atomic_write_json, canonicalize_path_or_ancestor,
    guard_delete, guard_output, is_manual_labels_path, is_protected_raw_path, pid_temp_path,
};
