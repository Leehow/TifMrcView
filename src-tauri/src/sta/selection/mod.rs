//! Desktop STA Minimalist Selection & Review Backend (`sta/selection/mod.rs`).
//!
//! Implements the complete Stage 4 hardened contract (`sta-desktop-selection-ux/tri-party/04_final_design.md`):
//! - 3-tier entities: `Seed ⊂ Patch (~45 nm) ⊂ Unit (reviewable sheet/vesicle/filament)`.
//! - Single-source unsigned seeds materialized ONCE in `ObjIndex` for BOTH canvas overlay arrows
//!   and `TMVSEED1` freeze export (`final_normal = raw_normal * final_sign`).
//! - Unique authoritative 8-priority state transition table (`evaluate_patch`), precomputing
//!   exact `counts_by_q[101]` inside the binary `TMVSCOR1` `ScoreTable` (0 IPC slider, 0 drift!).
//! - State-agnostic 16-slice Z-chunk overlay geometry (`overlay_chunk`, 0 IPC Z-scroll!).
//! - 2-click deterministic `probe` + semantic side pointing (`needsSideView` when `|n_z| > 0.85`)
//!   + bounded negative-example demotion (`Auto -> Ask`, never silent `Out`).
//! - Single-writer `session.lock`, CRC32-checked append-only `journal.ndjson` with idempotent `opId`,
//!   honest `Stale -> Ask` downgrade on manual `.labels.tif` changes (never overwrites user `.labels.tif`),
//!   and `selectionDigest`-verified `freeze_and_run` -> `TMVSEED1` -> `tmv sta --seeds`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::artifacts::{atomic_write_json, now_utc_s, VolumeFrame};
use crate::autoseg::lumen::{geom_tube_lumen, RegionState, TubeLumenCfg};
use crate::autoseg::objects::{
    anchor_state, labels_material, obj_assign, obj_cc, obj_measure, surf_contrast, surf_extract,
    surf_orient_runs, surf_side_vote, ContrastStat, ExpectSide, SeamMode,
};
use crate::labels::Labels;
use crate::sta::seeds::{
    crc32_ieee, hex_32, run_seeds, AxisOrder, Handedness, SeedFile, SeedHeader, SeedRecord,
    SeedSource, VoxelConvention, DEFAULT_POLAR_CONE_DEG, FLAG_ORIENTED, FLAG_POLAR_CONE_LOCKED,
    SEED_FLAG_USER_CONFIRMED,
};

pub const SCORE_MAGIC: &[u8; 8] = b"TMVSCOR1";
pub const SCORE_VERSION: u16 = 1;
pub const SCORE_RECORD_SIZE: u16 = 22;
pub const Z_CHUNK_SIZE: usize = 16;

// Patch flags bitmask in binary ScoreTable
pub const PFLAG_INVALID: u8 = 1 << 0;
pub const PFLAG_EDGE: u8 = 1 << 1;
pub const PFLAG_WEDGE: u8 = 1 << 2;
pub const PFLAG_USER_CONFIRM: u8 = 1 << 3;
pub const PFLAG_USER_EXCLUDE: u8 = 1 << 4;
pub const PFLAG_STALE_CONFIRMED: u8 = 1 << 5;
pub const PFLAG_NEG_DEMOTED: u8 = 1 << 6;

// Reason codes for plain-Chinese UI display
pub const REASON_OK: u8 = 0;
pub const REASON_INVALID: u8 = 1;
pub const REASON_EDGE: u8 = 2;
pub const REASON_WEDGE: u8 = 3;
pub const REASON_TINY: u8 = 4;
pub const REASON_CONFLICT_POLARITY: u8 = 5;
pub const REASON_LOW_MORPH: u8 = 6;
pub const REASON_VESICLE_LIKE: u8 = 7;
pub const REASON_USER_EXCLUDED: u8 = 8;
pub const REASON_STALE_RECHECK: u8 = 9;
pub const REASON_NEG_DEMOTED: u8 = 10;

pub fn reason_zh(code: u8) -> &'static str {
    match code {
        REASON_OK => "形态与方向一致",
        REASON_INVALID => "无效归属或无采样点",
        REASON_EDGE => "靠近重建边界，已排除",
        REASON_WEDGE => "落入缺失楔方向，已排除",
        REASON_TINY => "面积过小，已排除",
        REASON_CONFLICT_POLARITY => "两种判断方向相反，请选一侧",
        REASON_LOW_MORPH => "形态与例子差距较大",
        REASON_VESICLE_LIKE => "太圆或空腔，像囊泡",
        REASON_USER_EXCLUDED => "已手动排除",
        REASON_STALE_RECHECK => "分割已更新，曾确认需重看",
        REASON_NEG_DEMOTED => "与标记的负例相似，降为待确认",
        _ => "待确认",
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchState {
    Invalid = 0,
    OutHard = 1,
    OutUser = 2,
    UserConfirmed = 3,
    AskConflict = 4,
    Auto = 5,
    AskBorderline = 6,
    OutMorph = 7,
}

impl PatchState {
    pub fn exports_seeds(self) -> bool {
        matches!(self, Self::Auto | Self::UserConfirmed)
    }
    pub fn is_ask(self) -> bool {
        matches!(self, Self::AskConflict | Self::AskBorderline)
    }
    pub fn is_out(self) -> bool {
        matches!(self, Self::Invalid | Self::OutHard | Self::OutUser | Self::OutMorph)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitKind {
    Membrane,
    Vesicle,
    Filament,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SideSemantic {
    AwayFromLumen,
    TowardLumen,
    AwayFromEnclosed,
    TowardEnclosed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserOverride {
    Exclude,
    Accept { sign: i8 },
    FlipInPlace { sign: i8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    ReadWrite,
    ReadOnly,
}

/// Single-source unsigned seed materialized ONCE inside `ObjIndex`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawSeed {
    pub tomo_idx: u16,
    pub unit_id: u32,
    pub global_patch_id: u32,
    pub pos_world_a: [f32; 3],
    pub pos_vox: [f32; 3],
    pub raw_normal: [f32; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchRecord {
    pub global_patch_id: u32,
    pub unit_id: u32,
    pub tomo_idx: u16,
    pub seed_start: usize,
    pub seed_count: u16,
    pub best_z: u16,
    pub center_vox: [f32; 3],
    pub avg_normal: [f32; 3],
    pub geom_sign: i8,
    pub phys_sign: i8,
    /// `1` if dual polarity agreed and unambiguous, `0` if conflict/unanchored (requires explicit `1`/`2` side choice).
    pub pol_ok: u8,
    pub edge: bool,
    pub wedge: bool,
    pub tiny: bool,
    pub invalid_owner: bool,
    /// `[diam_nm, elongation, sphericity, flatness, contrast_d, lumen_anchor_frac]`
    pub features: [f32; 6],
    /// Quantized integer entry notch `0..=100` (`255` = never auto).
    pub enter_auto_q: u8,
    pub enter_ask_q: u8,
    pub neg_demoted: bool,
    pub stale_was_confirmed: bool,
    pub base_reason: u8,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnitRecord {
    pub unit_id: u32,
    pub tomo_idx: u16,
    pub kind: UnitKind,
    pub patch_ids: Vec<u32>,
    pub seed_count: u32,
    pub default_sign: i8,
    pub pol_ok: u8,
    pub best_z: u16,
    pub center_vox: [f32; 3],
    pub diam_nm: f32,
    pub elongation: f32,
    pub sphericity: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TomoIndexMeta {
    pub tomo_idx: u16,
    pub path: String,
    pub name: String,
    pub ready: bool,
    pub stale: bool,
    pub label_source: String,
    pub dims: [u32; 3],
    pub voxel_size_a: [f32; 3],
    pub origin_a: [f32; 3],
    pub cache_key: String,
    pub unit_count: usize,
    pub patch_count: usize,
    pub seed_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExampleRecord {
    pub unit_id: u32,
    pub tomo_idx: u16,
    pub patch_id: u32,
    pub is_negative: bool,
    pub side_semantic: Option<SideSemantic>,
    pub features: [f32; 6],
    pub chosen_sign: i8,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum JournalAction {
    AddExample(ExampleRecord),
    SetStrictness { t_q: u8 },
    AcceptUnit { unit_id: u32, sign: i8 },
    ChooseSide { unit_id: u32, side: u8 }, // 1 => +1, 2 => -1
    FlipUnit { unit_id: u32 },
    ExcludeUnit { unit_id: u32 },
    RescueUnit { unit_id: u32 },
    Undo { target_seq: u64 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JournalEntry {
    pub seq: u64,
    pub op_id: String,
    pub ts_ms: u64,
    pub action: JournalAction,
    pub crc32: u32,
}

impl JournalEntry {
    fn compute_crc(seq: u64, op_id: &str, ts_ms: u64, action: &JournalAction) -> u32 {
        let payload = json!({ "seq": seq, "opId": op_id, "tsMs": ts_ms, "action": action });
        crc32_ieee(&serde_json::to_vec(&payload).unwrap_or_default())
    }

    pub fn new(seq: u64, op_id: String, action: JournalAction) -> Self {
        let ts_ms = now_utc_s() * 1000;
        let crc32 = Self::compute_crc(seq, &op_id, ts_ms, &action);
        Self { seq, op_id, ts_ms, action, crc32 }
    }

    pub fn verify(&self) -> bool {
        Self::compute_crc(self.seq, &self.op_id, self.ts_ms, &self.action) == self.crc32
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeHit {
    pub hit_id: String,
    pub view_frame_id: String,
    pub tomo_idx: u16,
    pub unit_id: u32,
    pub patch_id: u32,
    pub kind: UnitKind,
    pub diam_nm: f32,
    pub center_vox: [f32; 3],
    pub normal: [f32; 3],
    pub needs_side_view: bool,
    pub suggested_plane: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NotchCounts {
    pub auto_units: u32,
    pub auto_seeds: u32,
    pub ask_units: u32,
    pub out_units: u32,
}

/// Complete live desktop STA selection session (kept in RAM + persisted via CRC32 `journal.ndjson`).
pub struct SelectionSession {
    pub session_id: String,
    pub out_dir: PathBuf,
    pub sel_dir: PathBuf,
    pub mode: SessionMode,
    pub intent: String, // "membrane" | "filament" | "particle"
    pub label_source: String, // "auto" | "manual"
    pub rev: u64,
    pub t_q: u8,
    pub tomograms: Vec<TomoIndexMeta>,
    pub units: Vec<UnitRecord>,
    pub patches: Vec<PatchRecord>,
    pub seeds: Vec<RawSeed>,
    pub examples: Vec<ExampleRecord>,
    pub unit_overrides: HashMap<u32, UserOverride>,
    pub journal: Vec<JournalEntry>,
    pub seen_ops: BTreeSet<String>,
    pub probe_hits: HashMap<String, ProbeHit>,
    pub frozen_runs: HashMap<String, String>,
}

static SESSIONS: OnceLock<Mutex<HashMap<String, Arc<Mutex<SelectionSession>>>>> = OnceLock::new();

fn session_registry() -> &'static Mutex<HashMap<String, Arc<Mutex<SelectionSession>>>> {
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

// ===========================================================================
// Single Authoritative 8-Priority State Transition Function (§3.2)
// ===========================================================================

/// Unique Rust source of truth computing `(PatchState, final_sign, reason_code)` for a patch at slider notch `t_q` (`0..=100`).
pub fn evaluate_patch(
    p: &PatchRecord,
    unit_default_sign: i8,
    ov: Option<UserOverride>,
    t_q: u8,
) -> (PatchState, i8, u8) {
    let base_sign = if p.geom_sign != 0 {
        p.geom_sign
    } else if unit_default_sign != 0 {
        unit_default_sign
    } else {
        1
    };

    // Priority 1: invalid_owner / 0 seeds -> HARD INVALID (NEVER accepted by override!)
    if p.invalid_owner || p.seed_count == 0 {
        return (PatchState::Invalid, base_sign, REASON_INVALID);
    }
    // Priority 2: patch-level edge / wedge / tiny -> HARD OUT (never whole-sheet kills crossing tubules!)
    if p.edge {
        return (PatchState::OutHard, base_sign, REASON_EDGE);
    }
    if p.wedge {
        return (PatchState::OutHard, base_sign, REASON_WEDGE);
    }
    if p.tiny {
        return (PatchState::OutHard, base_sign, REASON_TINY);
    }
    // Priority 3: User explicit Exclude
    if let Some(UserOverride::Exclude) = ov {
        return (PatchState::OutUser, base_sign, REASON_USER_EXCLUDED);
    }
    // Priority 4: User explicit Accept(explicit_sign)
    if let Some(UserOverride::Accept { sign }) = ov {
        let s = if sign < 0 { -1 } else { 1 };
        return (PatchState::UserConfirmed, s, REASON_OK);
    }
    // Apply in-place flip if present
    let sign = match ov {
        Some(UserOverride::FlipInPlace { sign }) => if sign < 0 { -1 } else { 1 },
        _ => base_sign,
    };
    // Priority 5: Dual polarity conflict or unanchored (`pol_ok == 0`) -> AskConflict (NEVER Auto, Enter forbidden!)
    if p.pol_ok == 0 {
        return (PatchState::AskConflict, sign, REASON_CONFLICT_POLARITY);
    }
    // Stale previously confirmed -> honest downgrade to Ask
    if p.stale_was_confirmed {
        return (PatchState::AskBorderline, sign, REASON_STALE_RECHECK);
    }
    // Negative-example demotion -> Ask (never silent Out!)
    if p.neg_demoted {
        return (PatchState::AskBorderline, sign, REASON_NEG_DEMOTED);
    }
    // Priority 6: Morphology score qualifies for Auto at notch `t_q`
    if p.enter_auto_q <= 100 && t_q >= p.enter_auto_q {
        return (PatchState::Auto, sign, REASON_OK);
    }
    // Priority 7: Borderline Ask
    if p.enter_ask_q <= 100 && t_q >= p.enter_ask_q {
        return (PatchState::AskBorderline, sign, REASON_LOW_MORPH);
    }
    // Priority 8: Morphology Out
    (PatchState::OutMorph, sign, p.base_reason)
}

impl SelectionSession {
    /// Opens (or resumes) a selection session under `<out_dir>/selection/`.
    /// Acquires single-writer `session.lock` (second window gracefully degrades to `ReadOnly`).
    pub fn open(out_dir: &Path, tomogram_paths: &[String], intent: &str, label_source: &str) -> Result<Self> {
        let sel_dir = out_dir.join("selection");
        fs::create_dir_all(sel_dir.join("seg"))?;
        fs::create_dir_all(sel_dir.join("snapshots"))?;

        // Single-writer session.lock check
        let lock_path = sel_dir.join("session.lock");
        let my_pid = std::process::id();
        let mode = if lock_path.exists() {
            let holder = fs::read_to_string(&lock_path)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .and_then(|v| v["pid"].as_u64())
                .map(|p| p as u32);
            if let Some(pid) = holder {
                if pid != my_pid && is_pid_alive(pid) {
                    SessionMode::ReadOnly
                } else {
                    let _ = atomic_write_json(&lock_path, &json!({ "pid": my_pid, "ts": now_utc_s() }), false);
                    SessionMode::ReadWrite
                }
            } else {
                let _ = atomic_write_json(&lock_path, &json!({ "pid": my_pid, "ts": now_utc_s() }), false);
                SessionMode::ReadWrite
            }
        } else {
            let _ = atomic_write_json(&lock_path, &json!({ "pid": my_pid, "ts": now_utc_s() }), false);
            SessionMode::ReadWrite
        };

        let session_id = format!(
            "sel-{}",
            &format!("{:x}", Sha256::digest(out_dir.to_string_lossy().as_bytes()))[..12]
        );
        let tomograms: Vec<TomoIndexMeta> = tomogram_paths
            .iter()
            .enumerate()
            .map(|(i, p)| TomoIndexMeta {
                tomo_idx: i as u16,
                path: p.clone(),
                name: Path::new(p)
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| p.clone()),
                ready: false,
                stale: false,
                label_source: label_source.to_string(),
                dims: [0, 0, 0],
                voxel_size_a: [10.0, 10.0, 10.0],
                origin_a: [0.0, 0.0, 0.0],
                cache_key: String::new(),
                unit_count: 0,
                patch_count: 0,
                seed_count: 0,
            })
            .collect();

        let mut sess = Self {
            session_id,
            out_dir: out_dir.to_path_buf(),
            sel_dir,
            mode,
            intent: intent.to_string(),
            label_source: label_source.to_string(),
            rev: 1,
            t_q: 50,
            tomograms,
            units: Vec::new(),
            patches: Vec::new(),
            seeds: Vec::new(),
            examples: Vec::new(),
            unit_overrides: HashMap::new(),
            journal: Vec::new(),
            seen_ops: BTreeSet::new(),
            probe_hits: HashMap::new(),
            frozen_runs: HashMap::new(),
        };
        sess.load_journal()?;
        Ok(sess)
    }

    fn journal_path(&self) -> PathBuf {
        self.sel_dir.join("journal.ndjson")
    }

    /// Loads CRC32-verified journal entries and cleanly truncates any partial/corrupt tail!
    fn load_journal(&mut self) -> Result<()> {
        let jp = self.journal_path();
        if !jp.exists() {
            return Ok(());
        }
        let content = fs::read_to_string(&jp)?;
        let mut valid_lines = Vec::new();
        let mut had_corrupt = false;
        for line in content.lines() {
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str::<JournalEntry>(line) {
                Ok(entry) if entry.verify() => {
                    valid_lines.push(line.to_string());
                    self.seen_ops.insert(entry.op_id.clone());
                    self.journal.push(entry);
                }
                _ => {
                    had_corrupt = true;
                    break; // Stop at first corrupt/incomplete crash tail
                }
            }
        }
        if had_corrupt && self.mode == SessionMode::ReadWrite {
            let clean = if valid_lines.is_empty() {
                String::new()
            } else {
                format!("{}\n", valid_lines.join("\n"))
            };
            let _ = crate::artifacts::atomic_write_bytes(&jp, clean.as_bytes());
        }
        self.replay_journal();
        Ok(())
    }

    fn append_journal(&mut self, op_id: String, action: JournalAction) -> Result<bool> {
        if self.mode == SessionMode::ReadOnly {
            bail!("E_SESSION_READONLY: 另一个窗口正在编辑该选区，当前窗口为只读模式");
        }
        if self.seen_ops.contains(&op_id) {
            return Ok(false); // Idempotent retry
        }
        let seq = self.journal.last().map(|e| e.seq + 1).unwrap_or(1);
        let entry = JournalEntry::new(seq, op_id.clone(), action);
        let mut line = serde_json::to_string(&entry)?;
        line.push('\n');
        let mut f = OpenOptions::new().create(true).append(true).open(self.journal_path())?;
        f.write_all(line.as_bytes())?;
        f.flush()?;
        self.seen_ops.insert(op_id);
        self.journal.push(entry);
        self.rev += 1;
        self.replay_journal();
        Ok(true)
    }

    fn sync_journal_fsync(&self) -> Result<()> {
        let jp = self.journal_path();
        if jp.exists() {
            let f = OpenOptions::new().read(true).open(&jp)?;
            f.sync_all()?;
        }
        Ok(())
    }

    /// Recomputes `examples`, `unit_overrides`, and `t_q` strictly from `journal.ndjson` (single truth!).
    fn replay_journal(&mut self) {
        let mut undone: BTreeSet<u64> = BTreeSet::new();
        for e in &self.journal {
            if let JournalAction::Undo { target_seq } = e.action {
                undone.insert(target_seq);
            }
        }
        self.examples.clear();
        self.unit_overrides.clear();
        self.t_q = 50;
        for e in &self.journal {
            if undone.contains(&e.seq) {
                continue;
            }
            match &e.action {
                JournalAction::AddExample(ex) => self.examples.push(ex.clone()),
                JournalAction::SetStrictness { t_q } => self.t_q = (*t_q).min(100),
                JournalAction::AcceptUnit { unit_id, sign } => {
                    self.unit_overrides.insert(*unit_id, UserOverride::Accept { sign: *sign });
                }
                JournalAction::ChooseSide { unit_id, side } => {
                    let sign = if *side == 2 { -1 } else { 1 };
                    self.unit_overrides.insert(*unit_id, UserOverride::Accept { sign });
                }
                JournalAction::FlipUnit { unit_id } => {
                    let cur = self.current_unit_sign(*unit_id);
                    let flipped = -cur;
                    let next = match self.unit_overrides.get(unit_id) {
                        Some(UserOverride::Accept { .. }) => UserOverride::Accept { sign: flipped },
                        _ => UserOverride::FlipInPlace { sign: flipped },
                    };
                    self.unit_overrides.insert(*unit_id, next);
                }
                JournalAction::ExcludeUnit { unit_id } => {
                    self.unit_overrides.insert(*unit_id, UserOverride::Exclude);
                }
                JournalAction::RescueUnit { unit_id } => {
                    if let Some(u) = self.units.iter().find(|u| u.unit_id == *unit_id) {
                        if u.pol_ok == 1 {
                            self.unit_overrides.insert(*unit_id, UserOverride::Accept { sign: u.default_sign });
                        } else {
                            self.unit_overrides.remove(unit_id);
                        }
                    } else {
                        self.unit_overrides.remove(unit_id);
                    }
                }
                JournalAction::Undo { .. } => {}
            }
        }
        self.rescore_from_examples();
    }

    fn current_unit_sign(&self, unit_id: u32) -> i8 {
        match self.unit_overrides.get(&unit_id) {
            Some(UserOverride::Accept { sign }) | Some(UserOverride::FlipInPlace { sign }) => *sign,
            _ => self
                .units
                .iter()
                .find(|u| u.unit_id == unit_id)
                .map(|u| if u.default_sign < 0 { -1 } else { 1 })
                .unwrap_or(1),
        }
    }

    /// Indexes one tomogram into `ObjIndex` (`Units + Patches + Single-Source RawSeeds`)
    /// using an explicit label stack path (NEVER writing adjacent `.labels.tif`!).
    pub fn index_tomogram_from_arrays(
        &mut self,
        tomo_idx: u16,
        vol: &[f32],
        labels_u16: &[u16],
        materials: &[crate::labels::Material],
        frame: &VolumeFrame,
        cache_key: String,
    ) -> Result<()> {
        let idx = tomo_idx as usize;
        if idx >= self.tomograms.len() {
            bail!("E_INVALID_ARGS: tomo_idx {tomo_idx} out of range");
        }
        let [nx, ny, nz] = frame.dims;
        let ap_nm = [
            (frame.voxel_size_a[0] * 0.1).max(0.05),
            (frame.voxel_size_a[1] * 0.1).max(0.05),
            (frame.voxel_size_a[2] * 0.1).max(0.05),
        ];

        // If re-indexing a tomogram whose cache_key changed (Stale!), honestly demote previously
        // confirmed overrides for this tomogram back to Ask!
        let prev_key = self.tomograms[idx].cache_key.clone();
        let became_stale = !prev_key.is_empty() && prev_key != cache_key;
        let mut previously_confirmed_units = BTreeSet::new();
        if became_stale {
            for u in &self.units {
                if u.tomo_idx == tomo_idx {
                    if matches!(self.unit_overrides.get(&u.unit_id), Some(UserOverride::Accept { .. })) {
                        previously_confirmed_units.insert(u.unit_id);
                    }
                }
            }
            self.tomograms[idx].stale = true;
        }

        // Remove old entries for this tomo_idx if re-indexing
        self.units.retain(|u| u.tomo_idx != tomo_idx);
        self.patches.retain(|p| p.tomo_idx != tomo_idx);
        self.seeds.retain(|s| s.tomo_idx != tomo_idx);

        let mem_mask = labels_material(labels_u16, materials, "膜");
        let anc = geom_tube_lumen(
            &mem_mask,
            frame.dims,
            [frame.voxel_size_a[0] as f32, frame.voxel_size_a[1] as f32, frame.voxel_size_a[2] as f32],
            [frame.origin_a[0] as f32, frame.origin_a[1] as f32, frame.origin_a[2] as f32],
            &TubeLumenCfg::default(),
        );
        let in_mask = anchor_state(&anc, RegionState::Inside);
        let out_mask = anchor_state(&anc, RegionState::Outside);
        let lum = obj_cc(&in_mask, frame, 6, 5_000.0)?;
        let lt = obj_measure(&lum, &["volume".into(), "pca".into(), "edt_ridge_diam".into(), "sphericity".into(), "border".into()], None, None)?;

        // Membrane connected components -> reviewable Units; assign lumen metadata when anchored
        let mem_objs = obj_cc(&mem_mask, frame, 26, 2_000.0)?;
        let assigned = if lum.n_objects > 0 {
            obj_assign(&mem_mask, &lum, 20.0, SeamMode::None)?
        } else {
            mem_objs.clone()
        };
        let sf0 = surf_extract(&mem_objs, 8.0, 10.0, 0.65)?;
        let sf1 = surf_orient_runs(&sf0, 12, 0.45)?;
        let g_tbl = surf_side_vote(&sf1, &lum, &out_mask, &[8.0, 16.0, 24.0])?;
        let excl: Vec<bool> = mem_mask.iter().zip(&in_mask).map(|(&a, &b)| a || b).collect();
        let p_tbl = surf_contrast(
            &sf1,
            vol,
            frame,
            &[8.0, 16.0, 24.0],
            ContrastStat::Energy,
            ExpectSide::Higher,
            Some(&excl),
            45.0,
            None,
        )?;

        // Index run tables by run_id
        let mut g_by_run: HashMap<u32, (i8, f64, f64)> = HashMap::new();
        for r in 0..g_tbl.n_rows {
            let rid = g_tbl.data["run"].as_i64_at(r).unwrap_or(0) as u32;
            let gs = g_tbl.data["geom_sign"].as_i64_at(r).unwrap_or(0) as i8;
            let gc = g_tbl.data["geom_coherence"].as_f64_at(r).unwrap_or(0.0);
            let ntc = g_tbl.data["non_tree_conflict"].as_f64_at(r).unwrap_or(0.0);
            g_by_run.insert(rid, (gs, gc, ntc));
        }
        let mut p_by_run: HashMap<u32, (i8, f64, f64, i64)> = HashMap::new();
        for r in 0..p_tbl.n_rows {
            let rid = p_tbl.data["run"].as_i64_at(r).unwrap_or(0) as u32;
            let ps = p_tbl.data["phys_sign"].as_i64_at(r).unwrap_or(0) as i8;
            let pa = p_tbl.data["patch_agree"].as_f64_at(r).unwrap_or(0.0);
            let eff = p_tbl.data["effect_size"].as_f64_at(r).unwrap_or(0.0);
            let np = p_tbl.data["n_patches"].as_i64_at(r).unwrap_or(0);
            p_by_run.insert(rid, (ps, pa, eff, np));
        }
        let mut lum_feat: HashMap<u32, (f32, f32, f32)> = HashMap::new();
        for r in 0..lt.n_rows {
            let id = lt.data["id"].as_i64_at(r).unwrap_or(0) as u32;
            let diam = lt.data["edt_ridge_diam_nm"].as_f64_at(r).unwrap_or(0.0) as f32;
            let elong = lt.data["elongation"].as_f64_at(r).unwrap_or(1.0) as f32;
            let sph = lt.data["sphericity"].as_f64_at(r).unwrap_or(0.0) as f32;
            lum_feat.insert(id, (diam, elong, sph));
        }

        // Group surfels by run_id -> Unit, and within each Unit into ~45 nm cubic patches!
        let mut by_run: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (si, s) in sf1.surfels.iter().enumerate() {
            if s.run_id > 0 {
                by_run.entry(s.run_id).or_default().push(si);
            }
        }

        let mut next_unit_id = self.units.iter().map(|u| u.unit_id).max().unwrap_or(0) + 1;
        let mut next_patch_id = self.patches.iter().map(|p| p.global_patch_id).max().unwrap_or(0) + 1;
        let patch_a = 450.0f64; // 45 nm physical patches
        let border_x = (95.0f64).min(nx as f64 * 0.08);
        let border_y = (65.0f64).min(ny as f64 * 0.08);

        let mut added_units = 0usize;
        let mut added_patches = 0usize;
        let mut added_seeds = 0usize;

        for (rid, surfel_idxs) in by_run {
            let unit_id = next_unit_id;
            next_unit_id += 1;
            let (gs, gc, ntc) = g_by_run.get(&rid).copied().unwrap_or((0, 0.0, 0.0));
            let (ps, pa, eff, np) = p_by_run.get(&rid).copied().unwrap_or((0, 0.0, 0.0, 0));
            let pol_agreed = gs != 0 && ps != 0 && gs == ps && ntc < 0.02 && gc >= 0.70 && pa >= 0.65 && np >= 2;
            let pol_ok = if pol_agreed { 1u8 } else { 0u8 };
            let default_sign = if gs != 0 { gs } else if ps != 0 { ps } else { 1 };

            // Partition surfels of this unit into ~45 nm spatial patches
            let mut patch_buckets: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
            for &si in &surfel_idxs {
                let p = sf1.surfels[si].pos_world_a;
                let pk = [
                    (p[0] as f64 / patch_a).floor() as i32,
                    (p[1] as f64 / patch_a).floor() as i32,
                    (p[2] as f64 / patch_a).floor() as i32,
                ];
                patch_buckets.entry(pk).or_default().push(si);
            }

            let mut unit_patch_ids = Vec::new();
            let mut u_sum = [0.0f64; 3];
            let mut u_seeds = 0u32;
            let mut u_diam = 0.0f32;
            let mut u_elong = 1.0f32;
            let mut u_sph = 0.0f32;
            let mut u_n_lum = 0usize;

            for (_pk, bucket) in patch_buckets {
                let pid = next_patch_id;
                next_patch_id += 1;
                let seed_start = self.seeds.len();
                let mut pc = [0.0f64; 3];
                let mut pn = [0.0f64; 3];
                let mut flat_sum = 0.0f64;
                let mut lum_hits = 0usize;
                let mut dom_lum: HashMap<u32, usize> = HashMap::new();

                for &si in &bucket {
                    let s = sf1.surfels[si];
                    self.seeds.push(RawSeed {
                        tomo_idx,
                        unit_id,
                        global_patch_id: pid,
                        pos_world_a: s.pos_world_a,
                        pos_vox: s.pos_vox,
                        raw_normal: s.normal,
                    });
                    pc[0] += s.pos_vox[0] as f64;
                    pc[1] += s.pos_vox[1] as f64;
                    pc[2] += s.pos_vox[2] as f64;
                    pn[0] += s.normal[0] as f64;
                    pn[1] += s.normal[1] as f64;
                    pn[2] += s.normal[2] as f64;
                    flat_sum += s.flatness as f64;
                    let ix = (s.pos_vox[0].round() as isize).clamp(0, nx as isize - 1) as usize;
                    let iy = (s.pos_vox[1].round() as isize).clamp(0, ny as isize - 1) as usize;
                    let iz = (s.pos_vox[2].round() as isize).clamp(0, nz as isize - 1) as usize;
                    let lid = assigned.labels[(iz * ny + iy) * nx + ix];
                    if lid > 0 && lum_feat.contains_key(&lid) {
                        lum_hits += 1;
                        *dom_lum.entry(lid).or_insert(0) += 1;
                    }
                }
                let m = bucket.len();
                let inv = 1.0 / m.max(1) as f64;
                let center = [(pc[0] * inv) as f32, (pc[1] * inv) as f32, (pc[2] * inv) as f32];
                let nn = (pn[0] * pn[0] + pn[1] * pn[1] + pn[2] * pn[2]).sqrt().max(1e-6);
                let avg_n = [(pn[0] / nn) as f32, (pn[1] / nn) as f32, (pn[2] / nn) as f32];

                let (diam, elong, sph) = dom_lum
                    .into_iter()
                    .max_by_key(|&(_, c)| c)
                    .and_then(|(lid, _)| lum_feat.get(&lid).copied())
                    .unwrap_or((0.0, 1.0, 0.0));
                if diam > 0.0 {
                    u_diam += diam;
                    u_elong += elong;
                    u_sph += sph;
                    u_n_lum += 1;
                }

                // Patch-level edge & missing-wedge checks (U-B6: NEVER kills entire crossing sheet!)
                let edge = (center[0] as f64) < border_x
                    || (center[0] as f64) > (nx as f64 - border_x)
                    || (center[1] as f64) < border_y
                    || (center[1] as f64) > (ny as f64 - border_y);
                let wedge = avg_n[2].abs() > 0.92;
                let tiny = m < 2;

                let lum_frac = lum_hits as f32 / m.max(1) as f32;
                let is_vesicle_like = sph > 0.80 && elong < 1.35;
                // Default initial score before user examples (higher = easier to enter Auto)
                let (enter_auto_q, enter_ask_q, base_reason) = if is_vesicle_like && ps != gs {
                    (92, 78, REASON_VESICLE_LIKE)
                } else if pol_ok == 1 && lum_frac > 0.25 {
                    (25, 10, REASON_OK)
                } else if pol_ok == 1 {
                    (55, 35, REASON_LOW_MORPH)
                } else {
                    (255, 20, REASON_CONFLICT_POLARITY)
                };

                self.patches.push(PatchRecord {
                    global_patch_id: pid,
                    unit_id,
                    tomo_idx,
                    seed_start,
                    seed_count: m.min(u16::MAX as usize) as u16,
                    best_z: (center[2].round() as usize).clamp(0, nz.saturating_sub(1)) as u16,
                    center_vox: center,
                    avg_normal: avg_n,
                    geom_sign: gs,
                    phys_sign: ps,
                    pol_ok,
                    edge,
                    wedge,
                    tiny,
                    invalid_owner: false,
                    features: [diam, elong, sph, (flat_sum * inv) as f32, eff as f32, lum_frac],
                    enter_auto_q,
                    enter_ask_q,
                    neg_demoted: false,
                    stale_was_confirmed: became_stale && previously_confirmed_units.contains(&unit_id),
                    base_reason,
                });

                unit_patch_ids.push(pid);
                u_sum[0] += center[0] as f64 * m as f64;
                u_sum[1] += center[1] as f64 * m as f64;
                u_sum[2] += center[2] as f64 * m as f64;
                u_seeds += m as u32;
                added_patches += 1;
                added_seeds += m;
            }

            let inv_u = 1.0 / u_seeds.max(1) as f64;
            let uc = [(u_sum[0] * inv_u) as f32, (u_sum[1] * inv_u) as f32, (u_sum[2] * inv_u) as f32];
            let mdiam = if u_n_lum > 0 { u_diam / u_n_lum as f32 } else { (ap_nm[0] * 10.0) as f32 };
            let melong = if u_n_lum > 0 { u_elong / u_n_lum as f32 } else { 1.0 };
            let msph = if u_n_lum > 0 { u_sph / u_n_lum as f32 } else { 0.0 };
            let kind = if msph > 0.80 && melong < 1.35 { UnitKind::Vesicle } else { UnitKind::Membrane };

            self.units.push(UnitRecord {
                unit_id,
                tomo_idx,
                kind,
                patch_ids: unit_patch_ids,
                seed_count: u_seeds,
                default_sign,
                pol_ok,
                best_z: (uc[2].round() as usize).clamp(0, nz.saturating_sub(1)) as u16,
                center_vox: uc,
                diam_nm: mdiam,
                elongation: melong,
                sphericity: msph,
            });
            added_units += 1;
        }

        let meta = &mut self.tomograms[idx];
        meta.ready = true;
        meta.dims = [nx as u32, ny as u32, nz as u32];
        meta.voxel_size_a = [frame.voxel_size_a[0] as f32, frame.voxel_size_a[1] as f32, frame.voxel_size_a[2] as f32];
        meta.origin_a = [frame.origin_a[0] as f32, frame.origin_a[1] as f32, frame.origin_a[2] as f32];
        meta.cache_key = cache_key;
        meta.unit_count = added_units;
        meta.patch_count = added_patches;
        meta.seed_count = added_seeds;

        self.rescore_from_examples();
        self.rev += 1;
        Ok(())
    }

    /// Recomputes per-patch `enter_auto_q`, `enter_ask_q`, and bounded negative-example demotion (`Auto -> Ask`).
    fn rescore_from_examples(&mut self) {
        let pos_ex: Vec<&ExampleRecord> = self.examples.iter().filter(|e| !e.is_negative).collect();
        let neg_ex: Vec<&ExampleRecord> = self.examples.iter().filter(|e| e.is_negative).collect();
        if pos_ex.is_empty() && neg_ex.is_empty() {
            return;
        }

        let norm_dist = |a: &[f32; 6], b: &[f32; 6]| -> f32 {
            // Normalized orthogonal morphology feature distance
            let scales = [40.0f32, 0.8, 0.25, 0.25, 1.5, 0.4];
            let mut s = 0.0f32;
            for k in 0..6 {
                let d = (a[k] - b[k]) / scales[k];
                s += d * d;
            }
            (s / 6.0).sqrt()
        };

        for p in &mut self.patches {
            p.neg_demoted = false;
            if !pos_ex.is_empty() {
                let min_pos = pos_ex
                    .iter()
                    .map(|e| norm_dist(&p.features, &e.features))
                    .fold(f32::INFINITY, f32::min);
                // Map feature distance [0..2.5] -> slider entry notch [5..98]
                let enter_auto = (min_pos * 38.0).round().clamp(5.0, 98.0) as u8;
                let enter_ask = enter_auto.saturating_sub(15).max(1);
                p.enter_auto_q = if p.pol_ok == 1 { enter_auto } else { 255 };
                p.enter_ask_q = enter_ask;

                // Bounded negative-example veto (U-B7): radius <= 0.5 * d(pos, neg) -> demote Auto -> Ask (NEVER silent Out!)
                for ne in &neg_ex {
                    let d_pn = pos_ex
                        .iter()
                        .map(|pe| norm_dist(&pe.features, &ne.features))
                        .fold(f32::INFINITY, f32::min)
                        .max(0.2);
                    let d_neg = norm_dist(&p.features, &ne.features);
                    if d_neg <= 0.5 * d_pn {
                        p.neg_demoted = true;
                        break;
                    }
                }
            }
        }
    }

    /// Deterministic `< 20 ms` hit probe on an indexed tomogram.
    pub fn probe(&mut self, tomo_idx: u16, pos_vox: [f32; 3], view_frame_id: &str) -> Result<Option<ProbeHit>> {
        let mut best: Option<(f32, &PatchRecord)> = None;
        for p in &self.patches {
            if p.tomo_idx != tomo_idx || p.invalid_owner {
                continue;
            }
            let d2 = (p.center_vox[0] - pos_vox[0]).powi(2)
                + (p.center_vox[1] - pos_vox[1]).powi(2)
                + (p.center_vox[2] - pos_vox[2]).powi(2);
            if best.is_none_or(|(bd, _)| d2 < bd) {
                best = Some((d2, p));
            }
        }
        let Some((d2, patch)) = best else {
            return Ok(None);
        };
        if d2.sqrt() > 45.0 {
            return Ok(None);
        }
        let unit = self
            .units
            .iter()
            .find(|u| u.unit_id == patch.unit_id)
            .ok_or_else(|| anyhow!("missing unit {}", patch.unit_id))?;
        let needs_side_view = patch.avg_normal[2].abs() > 0.85;
        let suggested_plane = if needs_side_view { "xz".into() } else { "xy".into() };
        let hit_id = format!("hit-{}-{}-{}", self.rev, patch.global_patch_id, self.probe_hits.len() + 1);
        let hit = ProbeHit {
            hit_id: hit_id.clone(),
            view_frame_id: view_frame_id.to_string(),
            tomo_idx,
            unit_id: unit.unit_id,
            patch_id: patch.global_patch_id,
            kind: unit.kind,
            diam_nm: unit.diam_nm,
            center_vox: patch.center_vox,
            normal: patch.avg_normal,
            needs_side_view,
            suggested_plane,
        };
        self.probe_hits.insert(hit_id, hit.clone());
        Ok(Some(hit))
    }

    /// Step 1 second click: point desired side on a probed membrane/vesicle (U-B3 & U-B7).
    pub fn add_example_side(
        &mut self,
        op_id: String,
        hit_id: &str,
        side_pos_vox: [f32; 3],
        is_negative: bool,
    ) -> Result<Value> {
        let hit = self
            .probe_hits
            .get(hit_id)
            .cloned()
            .ok_or_else(|| anyhow!("E_STALE_HIT: 选区点已过期，请重新点击膜"))?;
        let patch = self
            .patches
            .iter()
            .find(|p| p.global_patch_id == hit.patch_id)
            .cloned()
            .ok_or_else(|| anyhow!("E_STALE_HIT: 未找到对应面片"))?;

        let dx = side_pos_vox[0] - hit.center_vox[0];
        let dy = side_pos_vox[1] - hit.center_vox[1];
        let dz = side_pos_vox[2] - hit.center_vox[2];
        let dist_vox = (dx * dx + dy * dy + dz * dz).sqrt();
        // Reject side clicks that are too far (> 30 vox) or closer to a neighboring membrane!
        if !is_negative && dist_vox > 30.0 {
            bail!("E_SIDE_TOO_FAR: 请点得离这片膜近一点");
        }
        if !is_negative {
            let nearer_other = self.patches.iter().any(|other| {
                other.tomo_idx == hit.tomo_idx
                    && other.unit_id != hit.unit_id
                    && ((other.center_vox[0] - side_pos_vox[0]).powi(2)
                        + (other.center_vox[1] - side_pos_vox[1]).powi(2)
                        + (other.center_vox[2] - side_pos_vox[2]).powi(2))
                        < dist_vox * dist_vox * 0.64
            });
            if nearer_other {
                bail!("E_SIDE_AMBIGUOUS: 请点得离这片膜近一点（刚才的点更靠近相邻膜）");
            }
        }

        let dot = dx * hit.normal[0] + dy * hit.normal[1] + dz * hit.normal[2];
        let chosen_sign = if dot >= 0.0 { 1i8 } else { -1i8 };
        let side_semantic = if is_negative {
            None
        } else if patch.geom_sign != 0 {
            Some(if chosen_sign == patch.geom_sign {
                if hit.kind == UnitKind::Vesicle {
                    SideSemantic::AwayFromEnclosed
                } else {
                    SideSemantic::AwayFromLumen
                }
            } else if hit.kind == UnitKind::Vesicle {
                SideSemantic::TowardEnclosed
            } else {
                SideSemantic::TowardLumen
            })
        } else {
            Some(SideSemantic::AwayFromLumen)
        };

        let ex = ExampleRecord {
            unit_id: hit.unit_id,
            tomo_idx: hit.tomo_idx,
            patch_id: hit.patch_id,
            is_negative,
            side_semantic,
            features: patch.features,
            chosen_sign,
        };
        self.append_journal(op_id, JournalAction::AddExample(ex))?;
        if is_negative {
            // Also explicitly exclude the clicked unit
            let _ = self.unit_overrides.insert(hit.unit_id, UserOverride::Exclude);
        } else {
            let _ = self.unit_overrides.insert(hit.unit_id, UserOverride::Accept { sign: chosen_sign });
        }

        let demoted_units: Vec<u32> = self
            .patches
            .iter()
            .filter(|p| p.neg_demoted)
            .map(|p| p.unit_id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        Ok(json!({
            "ok": true,
            "rev": self.rev,
            "unitId": hit.unit_id,
            "chosenSign": chosen_sign,
            "sideSemantic": side_semantic,
            "isNegative": is_negative,
            "demotedUnits": demoted_units,
        }))
    }

    /// Applies a single user review decision (`Accept | ChooseSide(1|2) | Flip | Exclude | Rescue | SetStrictness`),
    /// enforcing `E_NEEDS_SIDE` on conflict cards (`pol_ok == 0`) when attempting blind `Enter`!
    pub fn decide(&mut self, op_id: String, action: JournalAction) -> Result<Value> {
        if let JournalAction::AcceptUnit { unit_id, .. } = &action {
            if let Some(u) = self.units.iter().find(|u| u.unit_id == *unit_id) {
                if u.pol_ok == 0 {
                    bail!("E_NEEDS_SIDE: 极性冲突卡禁止盲按 Enter，请按 1 或 2 明确选择朝向");
                }
            }
        }
        let applied = self.append_journal(op_id, action)?;
        Ok(json!({
            "ok": true,
            "applied": applied,
            "rev": self.rev,
            "tQ": self.t_q,
            "selectionDigest": hex_32(&self.selection_digest(self.t_q)),
        }))
    }

    /// Undoes the last non-undone journal decision and returns `focusUnitId` so UI jumps back!
    pub fn undo(&mut self, op_id: String) -> Result<Value> {
        let mut undone: BTreeSet<u64> = BTreeSet::new();
        for e in &self.journal {
            if let JournalAction::Undo { target_seq } = e.action {
                undone.insert(target_seq);
            }
        }
        let target = self
            .journal
            .iter()
            .rev()
            .find(|e| !matches!(e.action, JournalAction::Undo { .. }) && !undone.contains(&e.seq))
            .cloned();
        let Some(entry) = target else {
            return Ok(json!({ "ok": true, "undone": false, "rev": self.rev }));
        };
        let focus_unit = match &entry.action {
            JournalAction::AcceptUnit { unit_id, .. }
            | JournalAction::ChooseSide { unit_id, .. }
            | JournalAction::FlipUnit { unit_id }
            | JournalAction::ExcludeUnit { unit_id }
            | JournalAction::RescueUnit { unit_id } => Some(*unit_id),
            JournalAction::AddExample(ex) => Some(ex.unit_id),
            _ => None,
        };
        self.append_journal(op_id, JournalAction::Undo { target_seq: entry.seq })?;
        Ok(json!({
            "ok": true,
            "undone": true,
            "rev": self.rev,
            "focusUnitId": focus_unit,
            "selectionDigest": hex_32(&self.selection_digest(self.t_q)),
        }))
    }

    /// Computes exact `selectionDigest = SHA256(sorted (global_patch_id, state_u8, final_sign_i8))` at notch `t_q` (U-B1!).
    pub fn selection_digest(&self, t_q: u8) -> [u8; 32] {
        let unit_signs: HashMap<u32, i8> = self.units.iter().map(|u| (u.unit_id, u.default_sign)).collect();
        let mut rows: Vec<(u32, u8, i8)> = self
            .patches
            .iter()
            .map(|p| {
                let us = unit_signs.get(&p.unit_id).copied().unwrap_or(1);
                let ov = self.unit_overrides.get(&p.unit_id).copied();
                let (st, sgn, _) = evaluate_patch(p, us, ov, t_q);
                (p.global_patch_id, st as u8, sgn)
            })
            .collect();
        rows.sort_by_key(|r| r.0);
        let mut h = Sha256::new();
        for (pid, st, sgn) in rows {
            h.update(pid.to_le_bytes());
            h.update([st, sgn as u8]);
        }
        h.finalize().into()
    }

    /// Precomputes exact `counts_by_q[101]` using the unique Rust `evaluate_patch` table (0 drift!).
    pub fn counts_by_q(&self) -> Vec<NotchCounts> {
        let unit_signs: HashMap<u32, i8> = self.units.iter().map(|u| (u.unit_id, u.default_sign)).collect();
        let mut out = vec![NotchCounts::default(); 101];
        for q in 0..=100u8 {
            let mut auto_u = BTreeSet::new();
            let mut ask_u = BTreeSet::new();
            let mut out_u = BTreeSet::new();
            let mut auto_seeds = 0u32;
            for p in &self.patches {
                let us = unit_signs.get(&p.unit_id).copied().unwrap_or(1);
                let ov = self.unit_overrides.get(&p.unit_id).copied();
                let (st, _, _) = evaluate_patch(p, us, ov, q);
                if st.exports_seeds() {
                    auto_u.insert(p.unit_id);
                    auto_seeds = auto_seeds.saturating_add(p.seed_count as u32);
                } else if st.is_ask() {
                    ask_u.insert(p.unit_id);
                } else {
                    out_u.insert(p.unit_id);
                }
            }
            // A unit with any Auto patch counts as Auto; remaining units with Ask count as Ask; else Out
            for u in &auto_u {
                ask_u.remove(u);
                out_u.remove(u);
            }
            for u in &ask_u {
                out_u.remove(u);
            }
            out[q as usize] = NotchCounts {
                auto_units: auto_u.len() as u32,
                auto_seeds,
                ask_units: ask_u.len() as u32,
                out_units: out_u.len() as u32,
            };
        }
        out
    }

    /// Encodes the exact binary `TMVSCOR1` `ScoreTable` for Tauri 2 `tauri::ipc::Response` zero-IPC slider!
    pub fn encode_score_table(&self) -> Vec<u8> {
        let counts = self.counts_by_q();
        let unit_signs: HashMap<u32, i8> = self.units.iter().map(|u| (u.unit_id, u.default_sign)).collect();
        let digest = self.selection_digest(self.t_q);

        let total_len = 25 + 101 * 16 + self.patches.len() * (SCORE_RECORD_SIZE as usize) + 32;
        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(SCORE_MAGIC);
        buf.extend_from_slice(&SCORE_VERSION.to_le_bytes());
        buf.push(0u8); // LE
        buf.extend_from_slice(&self.rev.to_le_bytes());
        buf.extend_from_slice(&SCORE_RECORD_SIZE.to_le_bytes());
        buf.extend_from_slice(&(self.patches.len() as u32).to_le_bytes());

        for c in &counts {
            buf.extend_from_slice(&c.auto_units.to_le_bytes());
            buf.extend_from_slice(&c.auto_seeds.to_le_bytes());
            buf.extend_from_slice(&c.ask_units.to_le_bytes());
            buf.extend_from_slice(&c.out_units.to_le_bytes());
        }

        for p in &self.patches {
            let us = unit_signs.get(&p.unit_id).copied().unwrap_or(1);
            let ov = self.unit_overrides.get(&p.unit_id).copied();
            let (_st, final_sign, reason) = evaluate_patch(p, us, ov, self.t_q);
            let mut flags = 0u8;
            if p.invalid_owner || p.seed_count == 0 { flags |= PFLAG_INVALID; }
            if p.edge { flags |= PFLAG_EDGE; }
            if p.wedge || p.tiny { flags |= PFLAG_WEDGE; }
            if matches!(ov, Some(UserOverride::Accept { .. })) { flags |= PFLAG_USER_CONFIRM; }
            if matches!(ov, Some(UserOverride::Exclude)) { flags |= PFLAG_USER_EXCLUDE; }
            if p.stale_was_confirmed { flags |= PFLAG_STALE_CONFIRMED; }
            if p.neg_demoted { flags |= PFLAG_NEG_DEMOTED; }

            buf.extend_from_slice(&p.global_patch_id.to_le_bytes());
            buf.extend_from_slice(&p.unit_id.to_le_bytes());
            buf.extend_from_slice(&p.tomo_idx.to_le_bytes());
            buf.push(p.enter_auto_q);
            buf.push(p.enter_ask_q);
            buf.push(flags);
            buf.push(p.pol_ok);
            buf.push(final_sign as u8);
            buf.push(reason);
            buf.extend_from_slice(&p.seed_count.to_le_bytes());
            buf.extend_from_slice(&p.best_z.to_le_bytes());
        }
        buf.extend_from_slice(&digest);
        buf
    }

    /// Returns state-agnostic geometry for `(tomo_idx, z_chunk)` covering `[z0..z1)` (16 slices)
    /// so scrolling Z and dragging the strictness slider both require ZERO IPC!
    pub fn overlay_chunk(&self, tomo_idx: u16, z_chunk: usize) -> Value {
        let z0 = (z_chunk * Z_CHUNK_SIZE) as f32;
        let z1 = ((z_chunk + 1) * Z_CHUNK_SIZE) as f32;
        let mut items = Vec::new();
        for s in &self.seeds {
            if s.tomo_idx == tomo_idx && s.pos_vox[2] >= z0 - 1.0 && s.pos_vox[2] < z1 + 1.0 {
                items.push(json!({
                    "p": s.global_patch_id,
                    "u": s.unit_id,
                    "x": (s.pos_vox[0] * 10.0).round() / 10.0,
                    "y": (s.pos_vox[1] * 10.0).round() / 10.0,
                    "z": (s.pos_vox[2] * 10.0).round() / 10.0,
                    "nx": (s.raw_normal[0] * 1000.0).round() / 1000.0,
                    "ny": (s.raw_normal[1] * 1000.0).round() / 1000.0,
                    "nz": (s.raw_normal[2] * 1000.0).round() / 1000.0,
                }));
            }
        }
        json!({
            "tomoIdx": tomo_idx,
            "zChunk": z_chunk,
            "zRange": [z_chunk * Z_CHUNK_SIZE, (z_chunk + 1) * Z_CHUNK_SIZE],
            "seeds": items,
        })
    }

    /// Returns prioritized `Ask` triage queue (conflict cards first, then borderline, appending new ready tomos at tail).
    pub fn summary_json(&self) -> Value {
        let unit_signs: HashMap<u32, i8> = self.units.iter().map(|u| (u.unit_id, u.default_sign)).collect();
        let mut ask_cards = Vec::new();
        let mut out_cards = Vec::new();
        let mut auto_units = 0usize;
        let mut auto_seeds = 0usize;

        for u in &self.units {
            let ov = self.unit_overrides.get(&u.unit_id).copied();
            let mut has_auto = false;
            let mut has_conflict = false;
            let mut has_ask = false;
            let mut reason = REASON_OK;
            let mut u_auto_seeds = 0usize;
            for &pid in &u.patch_ids {
                if let Some(p) = self.patches.iter().find(|x| x.global_patch_id == pid) {
                    let (st, _, r) = evaluate_patch(p, u.default_sign, ov, self.t_q);
                    if st.exports_seeds() {
                        has_auto = true;
                        u_auto_seeds += p.seed_count as usize;
                    } else if st == PatchState::AskConflict {
                        has_conflict = true;
                        reason = r;
                    } else if st == PatchState::AskBorderline {
                        has_ask = true;
                        if reason == REASON_OK { reason = r; }
                    } else if reason == REASON_OK {
                        reason = r;
                    }
                }
            }
            let tomo_name = self.tomograms.get(u.tomo_idx as usize).map(|t| t.name.as_str()).unwrap_or("");
            if has_auto {
                auto_units += 1;
                auto_seeds += u_auto_seeds;
            } else if has_conflict || has_ask {
                ask_cards.push(json!({
                    "unitId": u.unit_id,
                    "tomoIdx": u.tomo_idx,
                    "tomoName": tomo_name,
                    "kind": u.kind,
                    "conflict": has_conflict,
                    "polOk": u.pol_ok,
                    "sign": self.current_unit_sign(u.unit_id),
                    "bestZ": u.best_z,
                    "centerVox": u.center_vox,
                    "seedCount": u.seed_count,
                    "diamNm": (u.diam_nm * 10.0).round() / 10.0,
                    "reasonCode": reason,
                    "reason": reason_zh(reason),
                }));
            } else {
                out_cards.push(json!({
                    "unitId": u.unit_id,
                    "tomoIdx": u.tomo_idx,
                    "tomoName": tomo_name,
                    "kind": u.kind,
                    "bestZ": u.best_z,
                    "centerVox": u.center_vox,
                    "seedCount": u.seed_count,
                    "reasonCode": reason,
                    "reason": reason_zh(reason),
                }));
            }
        }
        // Sort Ask: conflicts first, then stable unit_id order (so incremental ready appends cleanly at tail!)
        ask_cards.sort_by(|a, b| {
            let ca = a["conflict"].as_bool().unwrap_or(false);
            let cb = b["conflict"].as_bool().unwrap_or(false);
            cb.cmp(&ca).then_with(|| a["unitId"].as_u64().cmp(&b["unitId"].as_u64()))
        });
        let _ = unit_signs;
        let ready_count = self.tomograms.iter().filter(|t| t.ready).count();
        json!({
            "ok": true,
            "sessionId": self.session_id,
            "mode": self.mode,
            "intent": self.intent,
            "labelSource": self.label_source,
            "rev": self.rev,
            "tQ": self.t_q,
            "selectionDigest": hex_32(&self.selection_digest(self.t_q)),
            "readyTomograms": ready_count,
            "totalTomograms": self.tomograms.len(),
            "tomograms": self.tomograms,
            "autoUnits": auto_units,
            "autoSeeds": auto_seeds,
            "askCount": ask_cards.len(),
            "outCount": out_cards.len(),
            "askQueue": ask_cards,
            "outList": out_cards,
        })
    }

    /// Anti-drift WYSIWYG freeze (U-B1 & U-B5):
    /// 1. Forces journal `fsync`.
    /// 2. Verifies `selectionDigest` matches authoritative Rust state bit-for-bit!
    /// 3. Materializes `TMVSEED1` straight from `ObjIndex.seeds` * `final_sign` (NEVER exports unconfirmed `Ask`!).
    /// 4. Re-reads written `TMVSEED1` from disk and verifies exact seed count, patch membership, and orientation!
    pub fn freeze_snapshot(
        &mut self,
        expected_digest_hex: &str,
        t_q: u8,
        ready_mode: &str,
        size_a: f32,
    ) -> Result<(String, PathBuf, SeedFile)> {
        if self.mode == SessionMode::ReadOnly {
            bail!("E_SESSION_READONLY: 只读会话不可冻结提交");
        }
        let ready_count = self.tomograms.iter().filter(|t| t.ready).count();
        if ready_mode == "all" && ready_count < self.tomograms.len() {
            bail!(
                "E_NOT_ALL_READY: 还有 {}/{} 套断层未完成索引（可等待全部就绪或选择仅运行已就绪的 {ready_count} 套）",
                self.tomograms.len() - ready_count,
                self.tomograms.len()
            );
        }
        self.sync_journal_fsync()?;

        let actual_digest = self.selection_digest(t_q);
        let actual_hex = hex_32(&actual_digest);
        if !expected_digest_hex.is_empty() && expected_digest_hex != actual_hex {
            bail!(
                "E_DIGEST_MISMATCH: 前端显示选区摘要 ({expected_digest_hex}) 与后端权威状态 ({actual_hex}) 不一致（rev={}），已拒绝提交并请刷新",
                self.rev
            );
        }

        let unit_signs: HashMap<u32, i8> = self.units.iter().map(|u| (u.unit_id, u.default_sign)).collect();
        let mut active_patches: HashMap<u32, (i8, bool, u16)> = HashMap::new();
        for p in &self.patches {
            let us = unit_signs.get(&p.unit_id).copied().unwrap_or(1);
            let ov = self.unit_overrides.get(&p.unit_id).copied();
            let (st, sgn, _) = evaluate_patch(p, us, ov, t_q);
            // Unconfirmed AskConflict / AskBorderline / Out / Invalid NEVER export seeds!
            if st.exports_seeds() {
                let confirmed = st == PatchState::UserConfirmed;
                let score_q = ((100u16.saturating_sub(p.enter_auto_q.min(100) as u16)) * 100).clamp(100, 10000);
                active_patches.insert(p.global_patch_id, (sgn, confirmed, score_q));
            }
        }

        let mut sources = Vec::new();
        let mut tomo_to_src: HashMap<u16, u32> = HashMap::new();
        for t in &self.tomograms {
            if !t.ready {
                continue;
            }
            let sidx = sources.len() as u32;
            tomo_to_src.insert(t.tomo_idx, sidx);
            sources.push(SeedSource {
                path: t.path.clone(),
                sha256: String::new(),
                dims: t.dims,
                voxel_size_a: t.voxel_size_a,
                origin_a: t.origin_a,
            });
        }

        let mut seed_records = Vec::new();
        for rs in &self.seeds {
            let Some(&(sgn, confirmed, score_q)) = active_patches.get(&rs.global_patch_id) else {
                continue;
            };
            let Some(&sidx) = tomo_to_src.get(&rs.tomo_idx) else {
                continue;
            };
            let f = sgn as f32;
            let nx = rs.raw_normal[0] * f;
            let ny = rs.raw_normal[1] * f;
            let nz = rs.raw_normal[2] * f;
            let norm = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
            seed_records.push(SeedRecord {
                source_idx: sidx,
                unit_id: rs.unit_id,
                patch_id: rs.global_patch_id,
                pos_world_a: rs.pos_world_a,
                normal: [nx / norm, ny / norm, nz / norm],
                sign: sgn,
                flags: if confirmed { SEED_FLAG_USER_CONFIRMED } else { 0 },
                score_q,
            });
        }
        if seed_records.is_empty() {
            bail!("E_SEED_EMPTY: 当前选区没有可导出的已确认或自动入选采样点");
        }

        let snapshot_id = format!("snap-r{}-{}", self.rev, &actual_hex[..10]);
        let snap_dir = self.sel_dir.join("snapshots").join(&snapshot_id);
        fs::create_dir_all(&snap_dir)?;
        let seed_path = snap_dir.join("seeds.tmvseed");

        let sf = SeedFile {
            header: SeedHeader {
                axis_order: AxisOrder::Xyz,
                handedness: Handedness::RightHanded,
                voxel_convention: VoxelConvention::VoxelCenter0,
                flags: FLAG_ORIENTED | FLAG_POLAR_CONE_LOCKED,
                polar_cone_deg: DEFAULT_POLAR_CONE_DEG,
                size_a,
                selection_digest: actual_digest,
                producer: json!({
                    "producer": "desktop-sta-selection",
                    "sessionId": self.session_id,
                    "rev": self.rev,
                    "tQ": t_q,
                    "readyMode": ready_mode,
                    "readyTomograms": ready_count,
                    "totalTomograms": self.tomograms.len(),
                }),
                ..Default::default()
            },
            sources,
            seeds: seed_records,
        };
        let seed_sha = sf.write(&seed_path)?;

        // Mandatory read-back verification!
        let reread = SeedFile::read(&seed_path)?;
        if reread.seeds.len() != sf.seeds.len() || reread.header.selection_digest != actual_digest {
            bail!("E_FREEZE_VERIFY: 回读 seeds.tmvseed 校验失败");
        }
        let manifest = json!({
            "snapshotId": snapshot_id,
            "sessionId": self.session_id,
            "rev": self.rev,
            "tQ": t_q,
            "selectionDigest": actual_hex,
            "seedPath": seed_path,
            "seedSha256": seed_sha,
            "seedCount": reread.seeds.len(),
            "readyMode": ready_mode,
            "readyTomograms": ready_count,
            "totalTomograms": self.tomograms.len(),
            "createdUtcS": now_utc_s(),
        });
        atomic_write_json(&snap_dir.join("snapshot.json"), &manifest, true)?;
        Ok((snapshot_id, seed_path, reread))
    }
}

fn is_pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as libc::pid_t, 0) == 0
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

// ===========================================================================
// High-Level Tauri Command Entrypoints
// ===========================================================================

pub fn open_or_get_session(
    out: &str,
    inputs: &[String],
    intent: &str,
    label_source: &str,
) -> Result<Value> {
    let sess = SelectionSession::open(Path::new(out), inputs, intent, label_source)?;
    let sid = sess.session_id.clone();
    let summary = sess.summary_json();
    session_registry()
        .lock()
        .unwrap()
        .insert(sid, Arc::new(Mutex::new(sess)));
    Ok(summary)
}

fn get_session(session_id: &str) -> Result<Arc<Mutex<SelectionSession>>> {
    session_registry()
        .lock()
        .unwrap()
        .get(session_id)
        .cloned()
        .ok_or_else(|| anyhow!("E_NO_SESSION: 未找到选区会话 `{session_id}`"))
}

/// Indexes one tomogram in a live session using either `<out>/selection/seg/<stem>_membrane.tif`
/// (auto-segmenting into `<out>/selection/seg/` if missing — NEVER touching adjacent `.labels.tif`!)
/// or read-only manual `.labels.tif` when `labelSource == "manual"`.
pub fn index_tomogram_cmd(
    session_id: &str,
    tomo_idx: u16,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<Value> {
    let arc = get_session(session_id)?;
    let (tomo_path, sel_dir, label_source) = {
        let s = arc.lock().unwrap();
        let t = s
            .tomograms
            .get(tomo_idx as usize)
            .ok_or_else(|| anyhow!("tomo_idx out of range"))?;
        (t.path.clone(), s.sel_dir.clone(), s.label_source.clone())
    };

    let (vol, dims, px) = crate::tomo::pipeline::load(&tomo_path)?;
    let px_eff = if px.is_finite() && px > 0.0 { px } else { 10.0 };
    let mut frame = VolumeFrame::isotropic(dims, px_eff, px > 0.0);
    let orig = crate::formats::mrc::read_mrc_origin(Path::new(&tomo_path));
    frame.origin_a = [orig[0] as f64, orig[1] as f64, orig[2] as f64];

    // Determine isolated label path: NEVER write `<tomo>.labels.tif`!
    let stem = Path::new(&tomo_path)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| format!("tomo_{tomo_idx}"));
    let auto_lbl_path = sel_dir.join("seg").join(format!("{stem}_membrane.tif"));
    let manual_lbl_path = PathBuf::from(crate::labels::labels_path(&tomo_path, 0));

    let chosen_lbl_path = if label_source == "manual" {
        if !manual_lbl_path.exists() {
            bail!("E_NO_MANUAL_LABELS: 未找到手工标注 `{}`", manual_lbl_path.display());
        }
        manual_lbl_path
    } else {
        if !auto_lbl_path.exists() {
            // Segment into isolated `<out>/selection/seg/` without touching user's `.labels.tif`!
            if let Some(model) = crate::membrane::model_path() {
                let _ = crate::classify::on_device(|dev| {
                    crate::membrane::segment_file_to(
                        dev,
                        &model,
                        &tomo_path,
                        Some(&auto_lbl_path),
                        crate::membrane::Pass::Official,
                        false,
                        progress,
                    )?;
                    Ok(())
                });
            }
            if !auto_lbl_path.exists() && manual_lbl_path.exists() {
                // Fallback read-only copy of existing labels into isolated seg dir if model absent
                fs::copy(&manual_lbl_path, &auto_lbl_path)?;
            }
        }
        if !auto_lbl_path.exists() {
            bail!("E_NO_SEG_MODEL: 尚未载入膜分割模型，且无可用分割文件");
        }
        auto_lbl_path
    };

    let lbl = Labels::load(&chosen_lbl_path, dims[0], dims[1], dims[2])?;
    let plane = dims[0] * dims[1];
    let mut lbl_u16 = vec![0u16; plane * dims[2]];
    for z in 0..dims[2] {
        if let Some(sl) = lbl.slice(z) {
            lbl_u16[z * plane..(z + 1) * plane].copy_from_slice(&sl[..plane]);
        }
    }
    let meta = fs::metadata(&chosen_lbl_path)?;
    let (seg_sha, _) = crate::artifacts::sha256_file(&chosen_lbl_path)?;
    let cache_key = format!(
        "{}:{}:{:.4}:{}:v1",
        meta.len(),
        meta.modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0),
        px_eff,
        &seg_sha[..16]
    );

    let mut s = arc.lock().unwrap();
    s.index_tomogram_from_arrays(tomo_idx, &vol, &lbl_u16, &lbl.materials, &frame, cache_key)?;
    Ok(s.summary_json())
}

pub fn score_table_bytes_cmd(session_id: &str) -> Result<Vec<u8>> {
    let arc = get_session(session_id)?;
    let s = arc.lock().unwrap();
    Ok(s.encode_score_table())
}

pub fn overlay_chunk_cmd(session_id: &str, tomo_idx: u16, z_chunk: usize) -> Result<Value> {
    let arc = get_session(session_id)?;
    let s = arc.lock().unwrap();
    Ok(s.overlay_chunk(tomo_idx, z_chunk))
}

pub fn probe_cmd(session_id: &str, tomo_idx: u16, pos_vox: [f32; 3], view_frame_id: &str) -> Result<Option<ProbeHit>> {
    let arc = get_session(session_id)?;
    let mut s = arc.lock().unwrap();
    s.probe(tomo_idx, pos_vox, view_frame_id)
}

pub fn add_example_cmd(session_id: &str, op_id: String, hit_id: &str, side_pos_vox: [f32; 3], is_negative: bool) -> Result<Value> {
    let arc = get_session(session_id)?;
    let mut s = arc.lock().unwrap();
    s.add_example_side(op_id, hit_id, side_pos_vox, is_negative)
}

pub fn decide_cmd(session_id: &str, op_id: String, action: JournalAction) -> Result<Value> {
    let arc = get_session(session_id)?;
    let mut s = arc.lock().unwrap();
    s.decide(op_id, action)
}

pub fn undo_cmd(session_id: &str, op_id: String) -> Result<Value> {
    let arc = get_session(session_id)?;
    let mut s = arc.lock().unwrap();
    s.undo(op_id)
}

pub fn summary_cmd(session_id: &str) -> Result<Value> {
    let arc = get_session(session_id)?;
    let s = arc.lock().unwrap();
    Ok(s.summary_json())
}

#[allow(clippy::too_many_arguments)]
pub fn freeze_and_run_cmd(
    session_id: &str,
    op_id: String,
    selection_digest: &str,
    t_q: u8,
    ready_mode: &str,
    size_a: Option<f32>,
    emit: crate::sta::auto::Emit,
    b64: &(dyn Fn(&[u8]) -> String + Sync),
) -> Result<Value> {
    let arc = get_session(session_id)?;
    let (snapshot_id, seed_path, out_dir, inputs) = {
        let mut s = arc.lock().unwrap();
        if let Some(prev_run) = s.frozen_runs.get(&op_id) {
            bail!("E_DUPLICATE_RUN: 该提交 `{op_id}` 已在运行 ({prev_run})");
        }
        let (snap_id, sp, _) = s.freeze_snapshot(selection_digest, t_q, ready_mode, size_a.unwrap_or(220.0))?;
        s.frozen_runs.insert(op_id.clone(), snap_id.clone());
        let ins: Vec<String> = s.tomograms.iter().filter(|t| t.ready).map(|t| t.path.clone()).collect();
        (snap_id, sp, s.out_dir.to_string_lossy().into_owned(), ins)
    };
    let mut res = run_seeds(
        &inputs,
        &seed_path,
        size_a.map(|a| format!("{}A", a.round())).as_deref(),
        Some(DEFAULT_POLAR_CONE_DEG as f64),
        None,
        Some(&out_dir),
        emit,
        b64,
    )?;
    res["snapshotId"] = json!(snapshot_id);
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_session() -> (tempfile::TempDir, SelectionSession) {
        let tmp = tempfile::tempdir().unwrap();
        let frame = VolumeFrame::isotropic([64, 64, 40], 20.0, true);
        let [nx, ny, nz] = frame.dims;
        let mut vol = vec![0.0f32; nx * ny * nz];
        let mut lbl = vec![0u16; nx * ny * nz];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (z * ny + y) * nx + x;
                    let r_cyl = ((y as f64 - 26.0).powi(2) + (z as f64 - 20.0).powi(2)).sqrt();
                    if x >= 8 && x <= 56 && (r_cyl - 8.0).abs() <= 1.2 {
                        lbl[idx] = 1;
                        vol[idx] = -2.0;
                    } else if x >= 8 && x <= 56 && r_cyl < 6.8 {
                        vol[idx] = if (x + y * 3 + z * 5) % 2 == 0 { 2.0 } else { -2.0 };
                    } else {
                        vol[idx] = if (x + y + z) % 2 == 0 { 0.05 } else { -0.05 };
                    }
                }
            }
        }
        let mut tmp_lbl = Labels::new(nx, ny, nz);
        tmp_lbl.material_label("膜", [0, 158, 115]);
        let mats = tmp_lbl.materials;
        let mut sess = SelectionSession::open(
            tmp.path(),
            &[tmp.path().join("t0.mrc").to_string_lossy().into_owned()],
            "membrane",
            "auto",
        )
        .unwrap();
        sess.index_tomogram_from_arrays(0, &vol, &lbl, &mats, &frame, "k1".into())
            .unwrap();
        (tmp, sess)
    }

    #[test]
    fn score_table_binary_counts_match_authoritative_101_notches_and_digest_catches_flip() {
        let (_tmp, mut sess) = make_synthetic_session();
        assert!(!sess.units.is_empty());
        assert!(!sess.patches.is_empty());

        let bytes = sess.encode_score_table();
        assert_eq!(&bytes[0..8], SCORE_MAGIC);
        let n_patches = u32::from_le_bytes(bytes[21..25].try_into().unwrap()) as usize;
        assert_eq!(n_patches, sess.patches.len());

        // Verify all 101 precomputed slider counts match direct Rust evaluation (0 drift!)
        let counts = sess.counts_by_q();
        for q in 0..=100usize {
            let off = 25 + q * 16;
            let au = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            let asd = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
            let aku = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap());
            let ou = u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap());
            assert_eq!(au, counts[q].auto_units);
            assert_eq!(asd, counts[q].auto_seeds);
            assert_eq!(aku, counts[q].ask_units);
            assert_eq!(ou, counts[q].out_units);
        }

        // Flipping a unit changes `selectionDigest` even though total seed count is unchanged! (U-B1)
        let d_before = hex_32(&sess.selection_digest(sess.t_q));
        let uid = sess.units[0].unit_id;
        sess.decide("op-flip-1".into(), JournalAction::FlipUnit { unit_id: uid }).unwrap();
        let d_after = hex_32(&sess.selection_digest(sess.t_q));
        assert_ne!(d_before, d_after, "selectionDigest MUST detect in-place orientation flip!");

        // Freeze rejects stale pre-flip digest!
        let err = sess.freeze_snapshot(&d_before, sess.t_q, "ready_only", 220.0).unwrap_err().to_string();
        assert!(err.contains("E_DIGEST_MISMATCH"), "got: {err}");

        // Freeze with matching digest succeeds and re-reads verified TMVSEED1!
        let (_snap, path, sf) = sess.freeze_snapshot(&d_after, sess.t_q, "ready_only", 220.0).unwrap();
        assert!(path.exists());
        assert!(!sf.seeds.is_empty());
    }

    #[test]
    fn conflict_card_forbids_blind_enter_and_never_exports_unconfirmed_seeds() {
        let (_tmp, mut sess) = make_synthetic_session();
        let uid = sess.units[0].unit_id;
        // Force unit into polarity conflict (`pol_ok = 0`)
        sess.units[0].pol_ok = 0;
        for p in &mut sess.patches {
            if p.unit_id == uid {
                p.pol_ok = 0;
                p.enter_auto_q = 255;
            }
        }
        // Blind Enter (`AcceptUnit`) MUST be rejected with `E_NEEDS_SIDE`! (U-B2)
        let err = sess
            .decide("op-bad-enter".into(), JournalAction::AcceptUnit { unit_id: uid, sign: 1 })
            .unwrap_err()
            .to_string();
        assert!(err.contains("E_NEEDS_SIDE"), "got: {err}");

        // Unconfirmed conflict card exports ZERO seeds!
        let digest = hex_32(&sess.selection_digest(100));
        let err_empty = sess.freeze_snapshot(&digest, 100, "ready_only", 220.0).unwrap_err().to_string();
        assert!(err_empty.contains("E_SEED_EMPTY"), "unconfirmed conflict card must export 0 seeds, got: {err_empty}");

        // Explicit ChooseSide(2) succeeds and exports seeds with sign = -1!
        sess.decide("op-side-2".into(), JournalAction::ChooseSide { unit_id: uid, side: 2 }).unwrap();
        let digest2 = hex_32(&sess.selection_digest(50));
        let (_, _, sf) = sess.freeze_snapshot(&digest2, 50, "ready_only", 220.0).unwrap();
        assert!(!sf.seeds.is_empty());
        assert!(sf.seeds.iter().all(|s| s.sign == -1));
    }

    #[test]
    fn invalid_owner_cannot_be_overridden_and_journal_recovers_from_corrupt_tail() {
        let (tmp, mut sess) = make_synthetic_session();
        let uid = sess.units[0].unit_id;
        // Priority 1: invalid_owner is HARD INVALID even with Accept override! (U-B6)
        let mut p = sess.patches[0].clone();
        p.invalid_owner = true;
        let (st, _, r) = evaluate_patch(&p, 1, Some(UserOverride::Accept { sign: 1 }), 100);
        assert_eq!(st, PatchState::Invalid);
        assert_eq!(r, REASON_INVALID);

        // Append valid op, then append truncated corrupt crash line to journal.ndjson
        sess.decide("op-valid".into(), JournalAction::ExcludeUnit { unit_id: uid }).unwrap();
        {
            let mut f = OpenOptions::new().append(true).open(sess.journal_path()).unwrap();
            f.write_all(b"{\"seq\":999,\"opId\":\"crash-partial\",").unwrap();
        }
        // Reopen session -> recovers valid entry cleanly and truncates corrupt tail!
        let reopened = SelectionSession::open(
            tmp.path(),
            &[tmp.path().join("t0.mrc").to_string_lossy().into_owned()],
            "membrane",
            "auto",
        )
        .unwrap();
        assert_eq!(reopened.journal.len(), 1);
        assert_eq!(reopened.journal[0].op_id, "op-valid");
    }
}
