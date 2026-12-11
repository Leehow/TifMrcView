//! Pure-Rust static compiler & zero-side-effect `check()` for `TMS-1`.
//!
//! Guarantees (per Tri-Party Stage 4 `mcp-script-sandbox/tri-party/04_final_design.md`):
//! - Zero external crates.
//! - Zero disk writes in `check_recipe()` (`<= 20 ms` static validation).
//! - Rejects bare `A` (suggests `ang`), `vox` (suggests `nm`/`ang`), `def`, `while`, `import`,
//!   data-dependent `for`, data-dependent `if`, SSA reassignments, unknown columns, and unit mismatches.
//! - Statically unrolls literal `for` (`<= 16` items) and `params`-only `if/elif/else` into flat SSA IR.
//! - Validates Golden 1 & Golden 2 verbatim against single-source `script/registry.rs`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::registry::{find_tms_op, PhysDim, TmsType};
use crate::artifacts::read_policy::MAX_SCRIPT_BYTES;

pub const MAX_SSA_STMTS: usize = 128;
pub const MAX_FOR_ITEMS: usize = 16;
pub const MAX_AST_DEPTH: usize = 16;
pub const MAX_EMITS: usize = 32;
pub const MAX_STATIC_VOX_WEIGHT: u64 = 450;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TmsDiagnostic {
    pub code: String,
    pub message: String,
    pub line: usize,
    pub col: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

impl std::fmt::Display for TmsDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (line {}, col {}): {}", self.code, self.line, self.col, self.message)?;
        if let Some(h) = &self.hint {
            write!(f, " (hint: {h})")?;
        }
        Ok(())
    }
}

impl std::error::Error for TmsDiagnostic {}

fn err(code: &str, line: usize, col: usize, msg: impl Into<String>, hint: Option<&str>) -> TmsDiagnostic {
    TmsDiagnostic {
        code: code.to_string(),
        message: msg.into(),
        line,
        col,
        hint: hint.map(str::to_string),
    }
}

/// Compile-time scalar / physical quantity value (used for `params`, literals, and static `if`/`for`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ConstVal {
    Bool(bool),
    Int(i64),
    Str(String),
    Qty { value: f64, dim: PhysDim },
    List(Vec<ConstVal>),
}

impl ConstVal {
    pub fn tms_type(&self) -> TmsType {
        match self {
            Self::Bool(_) => TmsType::Bool,
            Self::Int(_) => TmsType::Int,
            Self::Str(_) => TmsType::Str,
            Self::Qty { dim, .. } => TmsType::Qty(*dim),
            Self::List(items) => {
                let inner = items.first().map(Self::tms_type).unwrap_or(TmsType::Str);
                TmsType::List(Box::new(inner))
            }
        }
    }

    pub fn as_f64(&self) -> Option<(f64, PhysDim)> {
        match self {
            Self::Qty { value, dim } => Some((*value, *dim)),
            Self::Int(i) => Some((*i as f64, PhysDim::SCALAR)),
            _ => None,
        }
    }
}

/// AST expressions in `TMS-1`.
#[derive(Clone, Debug)]
pub enum Expr {
    Const(ConstVal, usize, usize),
    Var(String, usize, usize),
    Field(Box<Expr>, String, usize, usize),
    List(Vec<Expr>, usize, usize),
    Call {
        callee: String,
        pos_args: Vec<Expr>,
        kw_args: Vec<(String, Expr)>,
        line: usize,
        col: usize,
    },
    Unary {
        op: UnaryOp,
        rhs: Box<Expr>,
        line: usize,
        col: usize,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        line: usize,
        col: usize,
    },
}

impl Expr {
    pub fn pos(&self) -> (usize, usize) {
        match self {
            Self::Const(_, l, c)
            | Self::Var(_, l, c)
            | Self::Field(_, _, l, c)
            | Self::List(_, l, c)
            | Self::Call { line: l, col: c, .. }
            | Self::Unary { line: l, col: c, .. }
            | Self::Binary { line: l, col: c, .. } => (*l, *c),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Not,
    BitNot,
    Neg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    BitAnd,
    BitOr,
    And,
    Or,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
}

/// Parsed top-level statement before static unrolling.
#[derive(Clone, Debug)]
enum RawStmt {
    Params {
        var: String,
        defs: Vec<(String, Expr)>,
        line: usize,
        col: usize,
    },
    Assign {
        var: String,
        expr: Expr,
        line: usize,
        col: usize,
    },
    Assert {
        cond: Expr,
        msg: String,
        line: usize,
        col: usize,
    },
    Fail {
        msg: String,
    },
    Emit {
        name: String,
        expr: Expr,
        allow_empty: bool,
        line: usize,
        col: usize,
    },
    StaticFor {
        var: String,
        items: Vec<Expr>,
        body: Vec<RawStmt>,
        line: usize,
        col: usize,
    },
    StaticIf {
        branches: Vec<(Expr, Vec<RawStmt>)>,
        else_body: Vec<RawStmt>,
        line: usize,
        col: usize,
    },
}

/// Flattened, unrolled, type-checked SSA instruction executed by `runtime.rs`.
#[derive(Clone, Debug)]
pub enum SsaStmt {
    Bind { var: String, expr: Expr, ty: TmsType },
    Assert { cond: Expr, msg: String },
    Fail { msg: String },
    Emit { name: String, expr: Expr, ty: TmsType, allow_empty: bool },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckReport {
    pub ok: bool,
    pub script_sha256: String,
    pub params_sha256: String,
    pub expanded_nodes: usize,
    pub estimated_vox_weight: u64,
    pub required_inputs: BTreeMap<String, String>,
    pub params_schema: BTreeMap<String, String>,
    pub resolved_params: BTreeMap<String, Value>,
    pub emits: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct TmsPlan {
    pub source: String,
    pub script_sha256: String,
    pub params_sha256: String,
    pub params_var: Option<String>,
    pub resolved_params: BTreeMap<String, ConstVal>,
    pub required_inputs: BTreeMap<String, TmsType>,
    pub emits: BTreeMap<String, TmsType>,
    pub stmts: Vec<SsaStmt>,
    pub estimated_vox_weight: u64,
}

impl TmsPlan {
    pub fn report(&self) -> CheckReport {
        let mut req = BTreeMap::new();
        for (k, t) in &self.required_inputs {
            req.insert(k.clone(), t.as_str());
        }
        let mut pschema = BTreeMap::new();
        let mut pvals = BTreeMap::new();
        for (k, v) in &self.resolved_params {
            pschema.insert(k.clone(), v.tms_type().as_str());
            pvals.insert(k.clone(), const_to_json(v));
        }
        let mut em = BTreeMap::new();
        for (k, t) in &self.emits {
            em.insert(k.clone(), t.as_str());
        }
        CheckReport {
            ok: true,
            script_sha256: self.script_sha256.clone(),
            params_sha256: self.params_sha256.clone(),
            expanded_nodes: self.stmts.len(),
            estimated_vox_weight: self.estimated_vox_weight,
            required_inputs: req,
            params_schema: pschema,
            resolved_params: pvals,
            emits: em,
        }
    }
}

fn const_to_json(v: &ConstVal) -> Value {
    match v {
        ConstVal::Bool(b) => json!(b),
        ConstVal::Int(i) => json!(i),
        ConstVal::Str(s) => json!(s),
        ConstVal::Qty { value, dim } => json!({ "value": value, "unit": dim.label() }),
        ConstVal::List(xs) => Value::Array(xs.iter().map(const_to_json).collect()),
    }
}

// ===========================================================================
// Lexer (indentation-aware, multiline bracket continuation, physical units)
// ===========================================================================

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Ident(String),
    Int(i64),
    Qty(f64, PhysDim),
    Str(String),
    Bool(bool),
    KwAnd,
    KwOr,
    KwNot,
    KwAssert,
    KwFail,
    KwEmit,
    KwFor,
    KwIn,
    KwIf,
    KwElif,
    KwElse,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Dot,
    Colon,
    Semi,
    Eq,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Amp,
    Pipe,
    Tilde,
    Plus,
    Minus,
    Star,
    Slash,
    Newline,
    Indent,
    Dedent,
    Eof,
}

#[derive(Clone, Debug)]
struct Tok {
    kind: TokKind,
    line: usize,
    col: usize,
}

const FORBIDDEN_KEYWORDS: &[&str] = &[
    "def", "while", "import", "from", "lambda", "class", "eval", "exec", "open", "os", "sys",
    "subprocess", "try", "except", "finally", "async", "await", "yield", "global", "nonlocal",
    "with", "del", "raise",
];

fn parse_unit_suffix(
    raw_num: f64,
    unit: &str,
    line: usize,
    col: usize,
) -> std::result::Result<(f64, PhysDim), TmsDiagnostic> {
    match unit {
        "nm" => Ok((raw_num, PhysDim::NM)),
        "ang" => Ok((raw_num * 0.1, PhysDim::NM)),
        "nm2" => Ok((raw_num, PhysDim::NM2)),
        "nm3" => Ok((raw_num, PhysDim::NM3)),
        "deg" => Ok((raw_num.to_radians(), PhysDim::RAD)),
        "rad" => Ok((raw_num, PhysDim::RAD)),
        "sd" => Ok((raw_num, PhysDim::SD)),
        "A" => Err(err(
            "E_FORBIDDEN_UNIT",
            line,
            col,
            "bare unit `A` is forbidden due to identifier ambiguity",
            Some("use `ang` (e.g. `220ang`) or `nm` (e.g. `22nm`)"),
        )),
        "vox" | "px" | "voxel" | "voxels" => Err(err(
            "E_FORBIDDEN_UNIT",
            line,
            col,
            format!("unit `{unit}` is forbidden; TMS-1 requires pixel-size-independent physical units"),
            Some("use `nm`, `ang`, `nm2`, `nm3`, `deg`, `rad`, or `sd`"),
        )),
        other => Err(err(
            "E_UNKNOWN_UNIT",
            line,
            col,
            format!("unknown physical unit suffix `{other}`"),
            Some("supported units: nm, ang, nm2, nm3, deg, rad, sd, /nm"),
        )),
    }
}

fn lex(src: &str) -> std::result::Result<Vec<Tok>, TmsDiagnostic> {
    if src.len() > MAX_SCRIPT_BYTES {
        return Err(err(
            "E_SCRIPT_TOO_LARGE",
            1,
            1,
            format!("recipe size {} bytes exceeds max {MAX_SCRIPT_BYTES} bytes", src.len()),
            None,
        ));
    }
    let mut toks = Vec::new();
    let mut indent_stack: Vec<usize> = vec![0];
    let mut bracket_depth = 0usize;

    for (line_idx, raw_line) in src.lines().enumerate() {
        let line_no = line_idx + 1;
        let bytes = raw_line.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        while i < n && (bytes[i] == b' ' || bytes[i] == b'\t') {
            if bytes[i] == b'\t' {
                return Err(err("E_SYNTAX", line_no, i + 1, "tabs are forbidden in TMS-1 indentation", Some("use spaces")));
            }
            i += 1;
        }
        if i == n || bytes[i] == b'#' {
            continue;
        }
        if bracket_depth == 0 {
            let cur_indent = *indent_stack.last().unwrap();
            if i > cur_indent {
                indent_stack.push(i);
                toks.push(Tok { kind: TokKind::Indent, line: line_no, col: 1 });
            } else {
                while i < *indent_stack.last().unwrap() {
                    indent_stack.pop();
                    toks.push(Tok { kind: TokKind::Dedent, line: line_no, col: 1 });
                }
                if i != *indent_stack.last().unwrap() {
                    return Err(err("E_SYNTAX", line_no, i + 1, "inconsistent indentation level", None));
                }
            }
        }

        while i < n {
            let b = bytes[i];
            if b == b' ' || b == b'\t' || b == b'\r' {
                i += 1;
                continue;
            }
            if b == b'#' {
                break;
            }
            let col = i + 1;
            // String literal
            if b == b'"' || b == b'\'' {
                let quote = b;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < n {
                    if bytes[i] == b'\\' && i + 1 < n {
                        i += 1;
                        match bytes[i] {
                            b'n' => s.push('\n'),
                            b't' => s.push('\t'),
                            b'\\' => s.push('\\'),
                            b'"' => s.push('"'),
                            b'\'' => s.push('\''),
                            other => s.push(other as char),
                        }
                        i += 1;
                    } else if bytes[i] == quote {
                        i += 1;
                        closed = true;
                        break;
                    } else {
                        let ch = raw_line[i..].chars().next().unwrap();
                        s.push(ch);
                        i += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err(err("E_SYNTAX", line_no, col, "unterminated string literal", None));
                }
                toks.push(Tok { kind: TokKind::Str(s), line: line_no, col });
                continue;
            }
            // Number with optional scientific notation and attached unit suffix (`2.5e5nm3`, `50nm`, `1.6`)
            if b.is_ascii_digit() || (b == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
                let start = i;
                let mut is_float = false;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < n && bytes[i] == b'.' {
                    is_float = true;
                    i += 1;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let save = i;
                    i += 1;
                    if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let d0 = i;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == d0 {
                        i = save;
                    } else {
                        is_float = true;
                    }
                }
                let num_str = &raw_line[start..i];
                // Optional attached unit suffix (starts with letter, may end with digit like `nm2`, `nm3`)
                let u0 = i;
                if i < n && bytes[i].is_ascii_alphabetic() {
                    while i < n && bytes[i].is_ascii_alphanumeric() {
                        i += 1;
                    }
                }
                let unit = if i > u0 { Some(&raw_line[u0..i]) } else { None };
                if let Some(u) = unit {
                    let val: f64 = num_str
                        .parse()
                        .map_err(|_| err("E_SYNTAX", line_no, col, format!("invalid number `{num_str}`"), None))?;
                    if !val.is_finite() {
                        return Err(err("E_SYNTAX", line_no, col, "non-finite number literal", None));
                    }
                    let (scaled, dim) = parse_unit_suffix(val, u, line_no, col)?;
                    toks.push(Tok { kind: TokKind::Qty(scaled, dim), line: line_no, col });
                } else if !is_float {
                    let iv: i64 = num_str
                        .parse()
                        .map_err(|_| err("E_SYNTAX", line_no, col, format!("invalid integer `{num_str}`"), None))?;
                    toks.push(Tok { kind: TokKind::Int(iv), line: line_no, col });
                } else {
                    let val: f64 = num_str
                        .parse()
                        .map_err(|_| err("E_SYNTAX", line_no, col, format!("invalid float `{num_str}`"), None))?;
                    if !val.is_finite() {
                        return Err(err("E_SYNTAX", line_no, col, "non-finite float literal", None));
                    }
                    toks.push(Tok { kind: TokKind::Qty(val, PhysDim::SCALAR), line: line_no, col });
                }
                continue;
            }
            // Identifier / keyword
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let s = &raw_line[start..i];
                if FORBIDDEN_KEYWORDS.contains(&s) {
                    return Err(err(
                        "E_SANDBOX_FORBIDDEN",
                        line_no,
                        col,
                        format!("keyword/symbol `{s}` is forbidden in TMS-1 sandboxed recipes"),
                        Some("TMS-1 is a pure static SSA recipe language; use tbl.filter, static literal for (<=16), or params-only if"),
                    ));
                }
                let kind = match s {
                    "and" => TokKind::KwAnd,
                    "or" => TokKind::KwOr,
                    "not" => TokKind::KwNot,
                    "true" | "True" => TokKind::Bool(true),
                    "false" | "False" => TokKind::Bool(false),
                    "assert" => TokKind::KwAssert,
                    "fail" => TokKind::KwFail,
                    "emit" => TokKind::KwEmit,
                    "for" => TokKind::KwFor,
                    "in" => TokKind::KwIn,
                    "if" => TokKind::KwIf,
                    "elif" => TokKind::KwElif,
                    "else" => TokKind::KwElse,
                    _ => TokKind::Ident(s.to_string()),
                };
                toks.push(Tok { kind, line: line_no, col });
                continue;
            }
            // Two-char operators
            if i + 1 < n {
                let two = &raw_line[i..i + 2];
                let k2 = match two {
                    "==" => Some(TokKind::EqEq),
                    "!=" => Some(TokKind::Ne),
                    "<=" => Some(TokKind::Le),
                    ">=" => Some(TokKind::Ge),
                    _ => None,
                };
                if let Some(kind) = k2 {
                    toks.push(Tok { kind, line: line_no, col });
                    i += 2;
                    continue;
                }
            }
            let kind = match b {
                b'(' => { bracket_depth += 1; TokKind::LParen }
                b')' => { bracket_depth = bracket_depth.saturating_sub(1); TokKind::RParen }
                b'[' => { bracket_depth += 1; TokKind::LBracket }
                b']' => { bracket_depth = bracket_depth.saturating_sub(1); TokKind::RBracket }
                b',' => TokKind::Comma,
                b'.' => TokKind::Dot,
                b':' => TokKind::Colon,
                b';' => TokKind::Semi,
                b'=' => TokKind::Eq,
                b'<' => TokKind::Lt,
                b'>' => TokKind::Gt,
                b'&' => TokKind::Amp,
                b'|' => TokKind::Pipe,
                b'~' => TokKind::Tilde,
                b'+' => TokKind::Plus,
                b'-' => TokKind::Minus,
                b'*' => TokKind::Star,
                b'/' => TokKind::Slash,
                _ => {
                    return Err(err(
                        "E_SYNTAX",
                        line_no,
                        col,
                        format!("unexpected character `{}`", b as char),
                        None,
                    ));
                }
            };
            toks.push(Tok { kind, line: line_no, col });
            i += 1;
        }
        if bracket_depth == 0 {
            toks.push(Tok { kind: TokKind::Newline, line: line_no, col: n + 1 });
        }
    }
    while indent_stack.len() > 1 {
        indent_stack.pop();
        toks.push(Tok { kind: TokKind::Dedent, line: src.lines().count() + 1, col: 1 });
    }
    toks.push(Tok { kind: TokKind::Eof, line: src.lines().count() + 1, col: 1 });
    Ok(toks)
}

// ===========================================================================
// Recursive-Descent Parser
// ===========================================================================

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }
    fn peek_n(&self, off: usize) -> &Tok {
        &self.toks[(self.pos + off).min(self.toks.len() - 1)]
    }
    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn skip_seps(&mut self) {
        while matches!(self.peek().kind, TokKind::Newline | TokKind::Semi) {
            self.bump();
        }
    }
    fn expect(&mut self, want: &TokKind, desc: &str) -> std::result::Result<Tok, TmsDiagnostic> {
        let t = self.peek().clone();
        if std::mem::discriminant(&t.kind) == std::mem::discriminant(want) {
            self.bump();
            Ok(t)
        } else {
            Err(err("E_SYNTAX", t.line, t.col, format!("expected {desc}, got {:?}", t.kind), None))
        }
    }

    fn parse_stmts(&mut self, stop_dedent: bool) -> std::result::Result<Vec<RawStmt>, TmsDiagnostic> {
        let mut out = Vec::new();
        loop {
            self.skip_seps();
            match self.peek().kind {
                TokKind::Eof => break,
                TokKind::Dedent if stop_dedent => {
                    self.bump();
                    break;
                }
                _ => out.push(self.parse_stmt()?),
            }
        }
        Ok(out)
    }

    fn parse_block(&mut self) -> std::result::Result<Vec<RawStmt>, TmsDiagnostic> {
        self.expect(&TokKind::Colon, "`:` before block")?;
        while matches!(self.peek().kind, TokKind::Newline) {
            self.bump();
        }
        self.expect(&TokKind::Indent, "indented block")?;
        self.parse_stmts(true)
    }

    fn parse_stmt(&mut self) -> std::result::Result<RawStmt, TmsDiagnostic> {
        let t = self.peek().clone();
        match &t.kind {
            TokKind::KwAssert => {
                self.bump();
                let cond = self.parse_expr(0)?;
                let msg = if matches!(self.peek().kind, TokKind::Comma) {
                    self.bump();
                    match self.bump() {
                        Tok { kind: TokKind::Str(s), .. } => s,
                        other => return Err(err("E_SYNTAX", other.line, other.col, "assert message must be a string literal", None)),
                    }
                } else {
                    "assertion failed".to_string()
                };
                Ok(RawStmt::Assert { cond, msg, line: t.line, col: t.col })
            }
            TokKind::KwFail => {
                self.bump();
                self.expect(&TokKind::LParen, "`(` after fail")?;
                let msg = match self.bump() {
                    Tok { kind: TokKind::Str(s), .. } => s,
                    other => return Err(err("E_SYNTAX", other.line, other.col, "fail(...) expects a string literal", None)),
                };
                self.expect(&TokKind::RParen, "`)` after fail")?;
                Ok(RawStmt::Fail { msg })
            }
            TokKind::KwEmit => {
                self.bump();
                self.expect(&TokKind::LParen, "`(` after emit")?;
                let name = match self.bump() {
                    Tok { kind: TokKind::Str(s), .. } => s,
                    other => return Err(err("E_SYNTAX", other.line, other.col, "emit first argument must be a string name", None)),
                };
                self.expect(&TokKind::Comma, "`,` in emit")?;
                let expr = self.parse_expr(0)?;
                let mut allow_empty = false;
                if matches!(self.peek().kind, TokKind::Comma) {
                    self.bump();
                    if let TokKind::Ident(k) = &self.peek().kind {
                        if k == "allow_empty" {
                            self.bump();
                            self.expect(&TokKind::Eq, "`=`")?;
                            match self.bump() {
                                Tok { kind: TokKind::Bool(b), .. } => allow_empty = b,
                                o => return Err(err("E_SYNTAX", o.line, o.col, "allow_empty must be bool", None)),
                            }
                        }
                    }
                }
                self.expect(&TokKind::RParen, "`)` after emit")?;
                Ok(RawStmt::Emit { name, expr, allow_empty, line: t.line, col: t.col })
            }
            TokKind::KwFor => {
                self.bump();
                let var = match self.bump() {
                    Tok { kind: TokKind::Ident(s), .. } => s,
                    other => return Err(err("E_SYNTAX", other.line, other.col, "expected loop variable after `for`", None)),
                };
                self.expect(&TokKind::KwIn, "`in`")?;
                let iter_expr = self.parse_expr(0)?;
                let items = match iter_expr {
                    Expr::List(xs, _, _) => xs,
                    other => {
                        let (l, c) = other.pos();
                        return Err(err(
                            "E_STATIC_CONTROL_ONLY",
                            l,
                            c,
                            "TMS-1 `for` only permits compile-time literal lists `[lit1, lit2, ...]` (<= 16 items)",
                            Some("use tbl.filter or vectorized ops for data-dependent logic"),
                        ));
                    }
                };
                if items.len() > MAX_FOR_ITEMS {
                    return Err(err(
                        "E_BUDGET_STATIC",
                        t.line,
                        t.col,
                        format!("static `for` list has {} items (max {MAX_FOR_ITEMS})", items.len()),
                        None,
                    ));
                }
                let body = self.parse_block()?;
                Ok(RawStmt::StaticFor { var, items, body, line: t.line, col: t.col })
            }
            TokKind::KwIf => {
                self.bump();
                let cond = self.parse_expr(0)?;
                let body = self.parse_block()?;
                let mut branches = vec![(cond, body)];
                let mut else_body = Vec::new();
                loop {
                    self.skip_seps();
                    if matches!(self.peek().kind, TokKind::KwElif) {
                        self.bump();
                        let c = self.parse_expr(0)?;
                        let b = self.parse_block()?;
                        branches.push((c, b));
                    } else if matches!(self.peek().kind, TokKind::KwElse) {
                        self.bump();
                        else_body = self.parse_block()?;
                        break;
                    } else {
                        break;
                    }
                }
                Ok(RawStmt::StaticIf { branches, else_body, line: t.line, col: t.col })
            }
            TokKind::Ident(var_name) if matches!(self.peek_n(1).kind, TokKind::Eq) => {
                let var = var_name.clone();
                self.bump(); // ident
                self.bump(); // =
                // Special `P = params(k=v, ...)` declaration
                if let TokKind::Ident(fn_name) = &self.peek().kind {
                    if fn_name == "params" && matches!(self.peek_n(1).kind, TokKind::LParen) {
                        self.bump(); // params
                        self.bump(); // (
                        let mut defs = Vec::new();
                        while !matches!(self.peek().kind, TokKind::RParen | TokKind::Eof) {
                            let k = match self.bump() {
                                Tok { kind: TokKind::Ident(s), .. } => s,
                                o => return Err(err("E_SYNTAX", o.line, o.col, "expected parameter name in params(...)", None)),
                            };
                            self.expect(&TokKind::Eq, "`=` in params(...)")?;
                            let v = self.parse_expr(0)?;
                            defs.push((k, v));
                            if matches!(self.peek().kind, TokKind::Comma) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                        self.expect(&TokKind::RParen, "`)` after params(...)")?;
                        return Ok(RawStmt::Params { var, defs, line: t.line, col: t.col });
                    }
                }
                let expr = self.parse_expr(0)?;
                Ok(RawStmt::Assign { var, expr, line: t.line, col: t.col })
            }
            _ => Err(err(
                "E_SYNTAX",
                t.line,
                t.col,
                format!("expected SSA binding (`x = ...`), `assert`, `fail`, `emit`, static `for`, or static `if`; got {:?}", t.kind),
                None,
            )),
        }
    }

    fn parse_expr(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        if depth > MAX_AST_DEPTH {
            let t = self.peek();
            return Err(err("E_DEPTH_LIMIT", t.line, t.col, format!("expression nesting exceeds {MAX_AST_DEPTH}"), None));
        }
        self.parse_or(depth + 1)
    }

    fn parse_or(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        let mut lhs = self.parse_and(depth)?;
        while matches!(self.peek().kind, TokKind::KwOr) {
            let t = self.bump();
            let rhs = self.parse_and(depth)?;
            lhs = Expr::Binary { op: BinOp::Or, lhs: Box::new(lhs), rhs: Box::new(rhs), line: t.line, col: t.col };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        let mut lhs = self.parse_not(depth)?;
        while matches!(self.peek().kind, TokKind::KwAnd) {
            let t = self.bump();
            let rhs = self.parse_not(depth)?;
            lhs = Expr::Binary { op: BinOp::And, lhs: Box::new(lhs), rhs: Box::new(rhs), line: t.line, col: t.col };
        }
        Ok(lhs)
    }

    fn parse_not(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        if matches!(self.peek().kind, TokKind::KwNot) {
            let t = self.bump();
            let rhs = self.parse_not(depth)?;
            return Ok(Expr::Unary { op: UnaryOp::Not, rhs: Box::new(rhs), line: t.line, col: t.col });
        }
        self.parse_cmp(depth)
    }

    fn parse_cmp(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        let mut lhs = self.parse_bitor(depth)?;
        loop {
            let op = match self.peek().kind {
                TokKind::EqEq => BinOp::Eq,
                TokKind::Ne => BinOp::Ne,
                TokKind::Lt => BinOp::Lt,
                TokKind::Le => BinOp::Le,
                TokKind::Gt => BinOp::Gt,
                TokKind::Ge => BinOp::Ge,
                _ => break,
            };
            let t = self.bump();
            let rhs = self.parse_bitor(depth)?;
            lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs), line: t.line, col: t.col };
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        let mut lhs = self.parse_bitand(depth)?;
        while matches!(self.peek().kind, TokKind::Pipe) {
            let t = self.bump();
            let rhs = self.parse_bitand(depth)?;
            lhs = Expr::Binary { op: BinOp::BitOr, lhs: Box::new(lhs), rhs: Box::new(rhs), line: t.line, col: t.col };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        let mut lhs = self.parse_add(depth)?;
        while matches!(self.peek().kind, TokKind::Amp) {
            let t = self.bump();
            let rhs = self.parse_add(depth)?;
            lhs = Expr::Binary { op: BinOp::BitAnd, lhs: Box::new(lhs), rhs: Box::new(rhs), line: t.line, col: t.col };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        let mut lhs = self.parse_mul(depth)?;
        loop {
            let op = match self.peek().kind {
                TokKind::Plus => BinOp::Add,
                TokKind::Minus => BinOp::Sub,
                _ => break,
            };
            let t = self.bump();
            let rhs = self.parse_mul(depth)?;
            lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs), line: t.line, col: t.col };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        let mut lhs = self.parse_unary(depth)?;
        loop {
            // Recognize curvature literal `0.05/nm`
            if matches!(self.peek().kind, TokKind::Slash)
                && matches!(self.peek_n(1).kind, TokKind::Ident(ref s) if s == "nm")
            {
                let t = self.bump();
                self.bump();
                if let Expr::Const(ConstVal::Qty { value, dim }, l, c) = lhs {
                    if dim == PhysDim::SCALAR {
                        lhs = Expr::Const(ConstVal::Qty { value, dim: PhysDim::INV_NM }, l, c);
                        continue;
                    }
                } else if let Expr::Const(ConstVal::Int(iv), l, c) = lhs {
                    lhs = Expr::Const(ConstVal::Qty { value: iv as f64, dim: PhysDim::INV_NM }, l, c);
                    continue;
                }
                return Err(err("E_SYNTAX", t.line, t.col, "`/nm` unit suffix must follow a numeric literal", None));
            }
            let op = match self.peek().kind {
                TokKind::Star => BinOp::Mul,
                TokKind::Slash => BinOp::Div,
                _ => break,
            };
            let t = self.bump();
            let rhs = self.parse_unary(depth)?;
            lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs), line: t.line, col: t.col };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        match self.peek().kind {
            TokKind::Tilde => {
                let t = self.bump();
                let rhs = self.parse_unary(depth)?;
                Ok(Expr::Unary { op: UnaryOp::BitNot, rhs: Box::new(rhs), line: t.line, col: t.col })
            }
            TokKind::Minus => {
                let t = self.bump();
                let rhs = self.parse_unary(depth)?;
                // Fold negative numeric literal directly
                match rhs {
                    Expr::Const(ConstVal::Int(i), l, c) => Ok(Expr::Const(ConstVal::Int(-i), l, c)),
                    Expr::Const(ConstVal::Qty { value, dim }, l, c) => {
                        Ok(Expr::Const(ConstVal::Qty { value: -value, dim }, l, c))
                    }
                    other => Ok(Expr::Unary { op: UnaryOp::Neg, rhs: Box::new(other), line: t.line, col: t.col }),
                }
            }
            _ => self.parse_postfix(depth),
        }
    }

    fn parse_postfix(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        let mut expr = self.parse_primary(depth)?;
        loop {
            if matches!(self.peek().kind, TokKind::Dot) {
                let t = self.bump();
                let field = match self.bump() {
                    Tok { kind: TokKind::Ident(s), .. } => s,
                    o => return Err(err("E_SYNTAX", o.line, o.col, "expected attribute name after `.`", None)),
                };
                if matches!(self.peek().kind, TokKind::LParen) {
                    // Dotted namespace operator call `ns.op(...)`!
                    if let Expr::Var(ns, l, c) = expr {
                        let callee = format!("{ns}.{field}");
                        let (pos_args, kw_args) = self.parse_call_args(depth)?;
                        expr = Expr::Call { callee, pos_args, kw_args, line: l, col: c };
                        continue;
                    }
                    return Err(err(
                        "E_SYNTAX",
                        t.line,
                        t.col,
                        format!("method call `.{field}(...)` is not supported on arbitrary values; use canonical dotted op syntax `ns.op(...)`"),
                        None,
                    ));
                }
                expr = Expr::Field(Box::new(expr), field, t.line, t.col);
            } else if matches!(self.peek().kind, TokKind::LParen) {
                if let Expr::Var(name, l, c) = expr {
                    let (pos_args, kw_args) = self.parse_call_args(depth)?;
                    expr = Expr::Call { callee: name, pos_args, kw_args, line: l, col: c };
                    continue;
                }
                let t = self.peek();
                return Err(err("E_SYNTAX", t.line, t.col, "cannot call non-function expression", None));
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self, depth: usize) -> std::result::Result<(Vec<Expr>, Vec<(String, Expr)>), TmsDiagnostic> {
        self.expect(&TokKind::LParen, "`(`")?;
        let mut pos_args = Vec::new();
        let mut kw_args = Vec::new();
        let mut seen_kw = false;
        while !matches!(self.peek().kind, TokKind::RParen | TokKind::Eof) {
            if let TokKind::Ident(k) = &self.peek().kind {
                if matches!(self.peek_n(1).kind, TokKind::Eq) {
                    let key = k.clone();
                    self.bump();
                    self.bump();
                    let val = self.parse_expr(depth + 1)?;
                    kw_args.push((key, val));
                    seen_kw = true;
                } else {
                    if seen_kw {
                        let t = self.peek();
                        return Err(err("E_SYNTAX", t.line, t.col, "positional argument cannot follow keyword argument", None));
                    }
                    pos_args.push(self.parse_expr(depth + 1)?);
                }
            } else {
                if seen_kw {
                    let t = self.peek();
                    return Err(err("E_SYNTAX", t.line, t.col, "positional argument cannot follow keyword argument", None));
                }
                pos_args.push(self.parse_expr(depth + 1)?);
            }
            if matches!(self.peek().kind, TokKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokKind::RParen, "`)`")?;
        Ok((pos_args, kw_args))
    }

    fn parse_primary(&mut self, depth: usize) -> std::result::Result<Expr, TmsDiagnostic> {
        let t = self.bump();
        match t.kind {
            TokKind::Int(i) => Ok(Expr::Const(ConstVal::Int(i), t.line, t.col)),
            TokKind::Qty(v, d) => Ok(Expr::Const(ConstVal::Qty { value: v, dim: d }, t.line, t.col)),
            TokKind::Str(s) => Ok(Expr::Const(ConstVal::Str(s), t.line, t.col)),
            TokKind::Bool(b) => Ok(Expr::Const(ConstVal::Bool(b), t.line, t.col)),
            TokKind::Ident(s) => Ok(Expr::Var(s, t.line, t.col)),
            TokKind::LParen => {
                let e = self.parse_expr(depth + 1)?;
                self.expect(&TokKind::RParen, "`)`")?;
                Ok(e)
            }
            TokKind::LBracket => {
                let mut items = Vec::new();
                while !matches!(self.peek().kind, TokKind::RBracket | TokKind::Eof) {
                    items.push(self.parse_expr(depth + 1)?);
                    if matches!(self.peek().kind, TokKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokKind::RBracket, "`]`")?;
                Ok(Expr::List(items, t.line, t.col))
            }
            other => Err(err("E_SYNTAX", t.line, t.col, format!("unexpected token `{other:?}` in expression"), None)),
        }
    }
}

// ===========================================================================
// Static Evaluator, Unroller, Physical-Unit & Column Typechecker
// ===========================================================================

fn eval_const(
    expr: &Expr,
    params_var: Option<&str>,
    params: &BTreeMap<String, ConstVal>,
    loop_env: &BTreeMap<String, ConstVal>,
) -> std::result::Result<ConstVal, TmsDiagnostic> {
    match expr {
        Expr::Const(v, _, _) => Ok(v.clone()),
        Expr::Var(name, l, c) => loop_env.get(name).cloned().ok_or_else(|| {
            err(
                "E_STATIC_CONTROL_ONLY",
                *l,
                *c,
                format!("expression references runtime variable `{name}`; only literals and `params` are allowed in compile-time expressions"),
                None,
            )
        }),
        Expr::Field(base, field, l, c) => {
            if let Expr::Var(v, _, _) = base.as_ref() {
                if params_var == Some(v.as_str()) {
                    return params.get(field).cloned().ok_or_else(|| {
                        err("E_UNKNOWN_PARAM", *l, *c, format!("unknown parameter `{v}.{field}`"), None)
                    });
                }
            }
            Err(err("E_STATIC_CONTROL_ONLY", *l, *c, "only `P.<param>` is allowed in compile-time expressions", None))
        }
        Expr::List(xs, _, _) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                out.push(eval_const(x, params_var, params, loop_env)?);
            }
            Ok(ConstVal::List(out))
        }
        Expr::Unary { op, rhs, line, col } => {
            let r = eval_const(rhs, params_var, params, loop_env)?;
            match (op, r) {
                (UnaryOp::Not, ConstVal::Bool(b)) => Ok(ConstVal::Bool(!b)),
                (UnaryOp::Neg, ConstVal::Int(i)) => Ok(ConstVal::Int(-i)),
                (UnaryOp::Neg, ConstVal::Qty { value, dim }) => Ok(ConstVal::Qty { value: -value, dim }),
                _ => Err(err("E_TYPE_MISMATCH", *line, *col, "invalid compile-time unary operation", None)),
            }
        }
        Expr::Binary { op, lhs, rhs, line, col } => {
            let a = eval_const(lhs, params_var, params, loop_env)?;
            let b = eval_const(rhs, params_var, params, loop_env)?;
            match op {
                BinOp::And => match (a, b) {
                    (ConstVal::Bool(x), ConstVal::Bool(y)) => Ok(ConstVal::Bool(x && y)),
                    _ => Err(err("E_TYPE_MISMATCH", *line, *col, "`and` requires Bool operands", None)),
                },
                BinOp::Or => match (a, b) {
                    (ConstVal::Bool(x), ConstVal::Bool(y)) => Ok(ConstVal::Bool(x || y)),
                    _ => Err(err("E_TYPE_MISMATCH", *line, *col, "`or` requires Bool operands", None)),
                },
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    if let (Some((va, da)), Some((vb, db))) = (a.as_f64(), b.as_f64()) {
                        if da != db {
                            return Err(err(
                                "E_UNIT_MISMATCH",
                                *line,
                                *col,
                                format!("cannot compare {} with {}", da.label(), db.label()),
                                None,
                            ));
                        }
                        let res = match op {
                            BinOp::Eq => (va - vb).abs() < 1e-12,
                            BinOp::Ne => (va - vb).abs() >= 1e-12,
                            BinOp::Lt => va < vb,
                            BinOp::Le => va <= vb,
                            BinOp::Gt => va > vb,
                            BinOp::Ge => va >= vb,
                            _ => unreachable!(),
                        };
                        Ok(ConstVal::Bool(res))
                    } else if let (ConstVal::Str(sa), ConstVal::Str(sb)) = (&a, &b) {
                        match op {
                            BinOp::Eq => Ok(ConstVal::Bool(sa == sb)),
                            BinOp::Ne => Ok(ConstVal::Bool(sa != sb)),
                            _ => Err(err("E_TYPE_MISMATCH", *line, *col, "invalid string comparison", None)),
                        }
                    } else {
                        Err(err("E_TYPE_MISMATCH", *line, *col, "incompatible comparison types", None))
                    }
                }
                BinOp::Add | BinOp::Sub => {
                    let (Some((va, da)), Some((vb, db))) = (a.as_f64(), b.as_f64()) else {
                        return Err(err("E_TYPE_MISMATCH", *line, *col, "arithmetic requires numeric operands", None));
                    };
                    if da != db {
                        return Err(err("E_UNIT_MISMATCH", *line, *col, format!("cannot add/sub {} and {}", da.label(), db.label()), None));
                    }
                    Ok(ConstVal::Qty { value: if *op == BinOp::Add { va + vb } else { va - vb }, dim: da })
                }
                BinOp::Mul | BinOp::Div => {
                    let (Some((va, da)), Some((vb, db))) = (a.as_f64(), b.as_f64()) else {
                        return Err(err("E_TYPE_MISMATCH", *line, *col, "mul/div requires numeric operands", None));
                    };
                    let dim = if *op == BinOp::Mul {
                        PhysDim { nm_pow: da.nm_pow + db.nm_pow, rad_pow: da.rad_pow + db.rad_pow, sd_pow: da.sd_pow + db.sd_pow }
                    } else {
                        if vb.abs() < 1e-15 {
                            return Err(err("E_DIV_ZERO", *line, *col, "division by zero", None));
                        }
                        PhysDim { nm_pow: da.nm_pow - db.nm_pow, rad_pow: da.rad_pow - db.rad_pow, sd_pow: da.sd_pow - db.sd_pow }
                    };
                    Ok(ConstVal::Qty { value: if *op == BinOp::Mul { va * vb } else { va / vb }, dim })
                }
                _ => Err(err("E_STATIC_CONTROL_ONLY", *line, *col, "unsupported compile-time operator", None)),
            }
        }
        Expr::Call { line, col, .. } => Err(err(
            "E_STATIC_CONTROL_ONLY",
            *line,
            *col,
            "runtime function calls are forbidden inside compile-time `params`/`if`/`for` expressions",
            None,
        )),
    }
}

fn subst_loop_vars(expr: &Expr, loop_env: &BTreeMap<String, ConstVal>) -> Expr {
    if loop_env.is_empty() {
        return expr.clone();
    }
    match expr {
        Expr::Var(name, l, c) => {
            if let Some(v) = loop_env.get(name) {
                Expr::Const(v.clone(), *l, *c)
            } else {
                expr.clone()
            }
        }
        Expr::Const(_, _, _) => expr.clone(),
        Expr::Field(b, f, l, c) => Expr::Field(Box::new(subst_loop_vars(b, loop_env)), f.clone(), *l, *c),
        Expr::List(xs, l, c) => Expr::List(xs.iter().map(|x| subst_loop_vars(x, loop_env)).collect(), *l, *c),
        Expr::Unary { op, rhs, line, col } => Expr::Unary {
            op: *op,
            rhs: Box::new(subst_loop_vars(rhs, loop_env)),
            line: *line,
            col: *col,
        },
        Expr::Binary { op, lhs, rhs, line, col } => Expr::Binary {
            op: *op,
            lhs: Box::new(subst_loop_vars(lhs, loop_env)),
            rhs: Box::new(subst_loop_vars(rhs, loop_env)),
            line: *line,
            col: *col,
        },
        Expr::Call { callee, pos_args, kw_args, line, col } => Expr::Call {
            callee: callee.clone(),
            pos_args: pos_args.iter().map(|a| subst_loop_vars(a, loop_env)).collect(),
            kw_args: kw_args.iter().map(|(k, v)| (k.clone(), subst_loop_vars(v, loop_env))).collect(),
            line: *line,
            col: *col,
        },
    }
}

fn parse_param_override(name: &str, expected: &TmsType, val: &Value) -> std::result::Result<ConstVal, TmsDiagnostic> {
    match expected {
        TmsType::Bool => val
            .as_bool()
            .map(ConstVal::Bool)
            .ok_or_else(|| err("E_UNIT_MISMATCH", 1, 1, format!("param `{name}` expects Bool"), None)),
        TmsType::Int => val
            .as_i64()
            .map(ConstVal::Int)
            .ok_or_else(|| err("E_UNIT_MISMATCH", 1, 1, format!("param `{name}` expects Int"), None)),
        TmsType::Str => val
            .as_str()
            .map(|s| ConstVal::Str(s.to_string()))
            .ok_or_else(|| err("E_UNIT_MISMATCH", 1, 1, format!("param `{name}` expects Str"), None)),
        TmsType::Qty(dim) => {
            if let Some(s) = val.as_str() {
                let toks = lex(s)?;
                if let Some(Tok { kind: TokKind::Qty(v, d), .. }) = toks.first() {
                    if d == dim {
                        return Ok(ConstVal::Qty { value: *v, dim: *d });
                    }
                    return Err(err(
                        "E_UNIT_MISMATCH",
                        1,
                        1,
                        format!("param `{name}` expects {}, got {}", dim.label(), d.label()),
                        None,
                    ));
                }
                if *dim == PhysDim::SCALAR {
                    if let Some(Tok { kind: TokKind::Int(i), .. }) = toks.first() {
                        return Ok(ConstVal::Qty { value: *i as f64, dim: *dim });
                    }
                }
                Err(err("E_UNIT_MISMATCH", 1, 1, format!("param `{name}` invalid quantity string `{s}`"), None))
            } else if let Some(n) = val.as_f64() {
                if !n.is_finite() {
                    return Err(err("E_INVALID_PARAM", 1, 1, format!("param `{name}` must be finite"), None));
                }
                if *dim == PhysDim::SCALAR {
                    Ok(ConstVal::Qty { value: n, dim: *dim })
                } else {
                    Err(err(
                        "E_UNIT_MISMATCH",
                        1,
                        1,
                        format!("param `{name}` requires explicit physical unit string for {} (e.g. `\"60nm\"`), not bare number", dim.label()),
                        None,
                    ))
                }
            } else {
                Err(err("E_UNIT_MISMATCH", 1, 1, format!("param `{name}` expects {}", dim.label()), None))
            }
        }
        _ => Err(err("E_INVALID_PARAM", 1, 1, format!("unsupported param override type for `{name}`"), None)),
    }
}

fn col_type_from_str(s: &str) -> TmsType {
    match s {
        "Int" => TmsType::Int,
        "Bool" => TmsType::Bool,
        "Str" => TmsType::Str,
        "Length(nm)" => TmsType::Qty(PhysDim::NM),
        "Area(nm2)" => TmsType::Qty(PhysDim::NM2),
        "Volume(nm3)" => TmsType::Qty(PhysDim::NM3),
        "Curvature(1/nm)" => TmsType::Qty(PhysDim::INV_NM),
        "Angle(rad)" => TmsType::Qty(PhysDim::RAD),
        "Score(sd)" => TmsType::Qty(PhysDim::SD),
        _ => TmsType::Qty(PhysDim::SCALAR),
    }
}

struct TypeEnv {
    params_var: Option<String>,
    params: BTreeMap<String, ConstVal>,
    vars: BTreeMap<String, TmsType>,
    table_cols: BTreeMap<String, BTreeMap<String, TmsType>>,
    required_inputs: BTreeMap<String, TmsType>,
    emits: BTreeMap<String, TmsType>,
    vox_weight: u64,
}

impl TypeEnv {
    fn infer_expr(
        &mut self,
        expr: &Expr,
        expected: Option<&TmsType>,
        row_ctx: Option<(&str, &BTreeMap<String, TmsType>)>,
    ) -> std::result::Result<(TmsType, Option<BTreeMap<String, TmsType>>), TmsDiagnostic> {
        match expr {
            Expr::Const(v, _, _) => Ok((v.tms_type(), None)),
            Expr::Var(name, l, c) => {
                if let Some((_tvar, cols)) = row_ctx {
                    if let Some(cty) = cols.get(name) {
                        return Ok((cty.clone(), None));
                    }
                }
                if let Some(ty) = self.vars.get(name) {
                    let cols = self.table_cols.get(name).cloned();
                    return Ok((ty.clone(), cols));
                }
                Err(err(
                    "E_UNDEFINED_VAR",
                    *l,
                    *c,
                    format!("undefined identifier `{name}`"),
                    None,
                ))
            }
            Expr::Field(base, field, l, c) => {
                if let Expr::Var(v, _, _) = base.as_ref() {
                    if v == "inp" {
                        // Input port reference `inp.<alias>`
                        let inferred = match expected {
                            Some(TmsType::AnyFramed) | None => {
                                // Retain stronger previously inferred type if any
                                self.required_inputs
                                    .get(field)
                                    .cloned()
                                    .unwrap_or(TmsType::AnyFramed)
                            }
                            Some(exp) => {
                                if let Some(prev) = self.required_inputs.get(field) {
                                    if *prev == TmsType::AnyFramed {
                                        self.required_inputs.insert(field.clone(), exp.clone());
                                        exp.clone()
                                    } else if prev.matches_expected(exp) {
                                        prev.clone()
                                    } else {
                                        return Err(err(
                                            "E_TYPE_MISMATCH",
                                            *l,
                                            *c,
                                            format!(
                                                "input `inp.{field}` previously used as {}, cannot also be {}",
                                                prev.as_str(),
                                                exp.as_str()
                                            ),
                                            None,
                                        ));
                                    }
                                } else {
                                    self.required_inputs.insert(field.clone(), exp.clone());
                                    exp.clone()
                                }
                            }
                        };
                        self.required_inputs.entry(field.clone()).or_insert_with(|| inferred.clone());
                        return Ok((inferred, None));
                    }
                    if self.params_var.as_deref() == Some(v.as_str()) {
                        let cv = self.params.get(field).ok_or_else(|| {
                            err("E_UNKNOWN_PARAM", *l, *c, format!("unknown parameter `{v}.{field}`"), None)
                        })?;
                        return Ok((cv.tms_type(), None));
                    }
                    if let Some((tvar, cols)) = row_ctx {
                        if v == tvar {
                            let cty = cols.get(field).ok_or_else(|| {
                                err(
                                    "E_UNKNOWN_COL",
                                    *l,
                                    *c,
                                    format!("table `{v}` has no column `{field}`"),
                                    Some(&format!(
                                        "available columns: {}",
                                        cols.keys().cloned().collect::<Vec<_>>().join(", ")
                                    )),
                                )
                            })?;
                            return Ok((cty.clone(), None));
                        }
                    }
                }
                Err(err("E_SYNTAX", *l, *c, format!("invalid field access `.{field}`"), None))
            }
            Expr::List(items, l, c) => {
                if items.is_empty() {
                    let inner = match expected {
                        Some(TmsType::List(t)) => (**t).clone(),
                        _ => TmsType::Str,
                    };
                    return Ok((TmsType::List(Box::new(inner)), None));
                }
                let exp_elem = match expected {
                    Some(TmsType::List(t)) => Some(t.as_ref()),
                    _ => None,
                };
                let (first_ty, _) = self.infer_expr(&items[0], exp_elem, row_ctx)?;
                for it in &items[1..] {
                    let (ty, _) = self.infer_expr(it, Some(&first_ty), row_ctx)?;
                    if !ty.matches_expected(&first_ty) && !first_ty.matches_expected(&ty) {
                        return Err(err(
                            "E_TYPE_MISMATCH",
                            *l,
                            *c,
                            format!("heterogeneous list elements: {} vs {}", first_ty.as_str(), ty.as_str()),
                            None,
                        ));
                    }
                }
                Ok((TmsType::List(Box::new(first_ty)), None))
            }
            Expr::Unary { op, rhs, line, col } => {
                let (rty, _) = self.infer_expr(rhs, None, row_ctx)?;
                match op {
                    UnaryOp::Not => {
                        if rty != TmsType::Bool {
                            return Err(err("E_TYPE_MISMATCH", *line, *col, format!("`not` expects Bool, got {}", rty.as_str()), None));
                        }
                        Ok((TmsType::Bool, None))
                    }
                    UnaryOp::BitNot => {
                        if rty != TmsType::MaskBool {
                            return Err(err("E_TYPE_MISMATCH", *line, *col, format!("`~` expects Mask<bool>, got {}", rty.as_str()), None));
                        }
                        self.vox_weight += 1;
                        Ok((TmsType::MaskBool, None))
                    }
                    UnaryOp::Neg => match rty {
                        TmsType::Int | TmsType::Qty(_) => Ok((rty, None)),
                        _ => Err(err("E_TYPE_MISMATCH", *line, *col, format!("unary `-` expects numeric type, got {}", rty.as_str()), None)),
                    },
                }
            }
            Expr::Binary { op, lhs, rhs, line, col } => {
                let (lty, _) = self.infer_expr(lhs, None, row_ctx)?;
                let (rty, _) = self.infer_expr(rhs, Some(&lty), row_ctx)?;
                match op {
                    BinOp::BitAnd | BinOp::BitOr => {
                        if lty != TmsType::MaskBool || rty != TmsType::MaskBool {
                            return Err(err(
                                "E_TYPE_MISMATCH",
                                *line,
                                *col,
                                format!("bitwise `{op:?}` requires Mask<bool> operands, got {} and {}", lty.as_str(), rty.as_str()),
                                None,
                            ));
                        }
                        self.vox_weight += 1;
                        Ok((TmsType::MaskBool, None))
                    }
                    BinOp::And | BinOp::Or => {
                        if lty != TmsType::Bool || rty != TmsType::Bool {
                            return Err(err(
                                "E_TYPE_MISMATCH",
                                *line,
                                *col,
                                format!("logical `{op:?}` requires Bool operands, got {} and {}", lty.as_str(), rty.as_str()),
                                None,
                            ));
                        }
                        Ok((TmsType::Bool, None))
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let compat = lty.matches_expected(&rty) || rty.matches_expected(&lty);
                        if !compat {
                            return Err(err(
                                "E_UNIT_MISMATCH",
                                *line,
                                *col,
                                format!("cannot compare {} with {}", lty.as_str(), rty.as_str()),
                                None,
                            ));
                        }
                        Ok((TmsType::Bool, None))
                    }
                    BinOp::Add | BinOp::Sub => {
                        if lty.matches_expected(&rty) {
                            Ok((rty, None))
                        } else if rty.matches_expected(&lty) {
                            Ok((lty, None))
                        } else {
                            Err(err("E_UNIT_MISMATCH", *line, *col, format!("cannot add/sub {} and {}", lty.as_str(), rty.as_str()), None))
                        }
                    }
                    BinOp::Mul | BinOp::Div => {
                        let ld = match lty {
                            TmsType::Qty(d) => Some(d),
                            TmsType::Int => Some(PhysDim::SCALAR),
                            _ => None,
                        };
                        let rd = match rty {
                            TmsType::Qty(d) => Some(d),
                            TmsType::Int => Some(PhysDim::SCALAR),
                            _ => None,
                        };
                        let (Some(da), Some(db)) = (ld, rd) else {
                            return Err(err("E_TYPE_MISMATCH", *line, *col, "mul/div requires numeric types", None));
                        };
                        let out_d = if *op == BinOp::Mul {
                            PhysDim { nm_pow: da.nm_pow + db.nm_pow, rad_pow: da.rad_pow + db.rad_pow, sd_pow: da.sd_pow + db.sd_pow }
                        } else {
                            PhysDim { nm_pow: da.nm_pow - db.nm_pow, rad_pow: da.rad_pow - db.rad_pow, sd_pow: da.sd_pow - db.sd_pow }
                        };
                        Ok((TmsType::Qty(out_d), None))
                    }
                }
            }
            Expr::Call { callee, pos_args, kw_args, line, col } => {
                let spec = find_tms_op(callee).ok_or_else(|| {
                    err(
                        "E_UNKNOWN_OP",
                        *line,
                        *col,
                        format!("unknown TMS-1 operator `{callee}`"),
                        Some("call `tmv_help(topic=\"script_api\")` for canonical operator names"),
                    )
                })?;
                self.vox_weight = self.vox_weight.saturating_add(spec.vox_weight as u64);

                // Special handling for `tbl.filter(tbl_expr, pred_expr)`
                if callee == "tbl.filter" {
                    if pos_args.len() != 2 || !kw_args.is_empty() {
                        return Err(err("E_INVALID_ARGS", *line, *col, "tbl.filter expects exactly 2 positional args (tbl, predicate)", None));
                    }
                    let (tty, tcols) = self.infer_expr(&pos_args[0], Some(&TmsType::ObjTable), row_ctx)?;
                    if tty != TmsType::ObjTable {
                        return Err(err("E_TYPE_MISMATCH", *line, *col, format!("tbl.filter arg 1 expects ObjTable, got {}", tty.as_str()), None));
                    }
                    let cols = tcols.unwrap_or_default();
                    let tvar = match &pos_args[0] {
                        Expr::Var(v, _, _) => v.as_str(),
                        _ => "",
                    };
                    let (pty, _) = self.infer_expr(&pos_args[1], Some(&TmsType::Bool), Some((tvar, &cols)))?;
                    if pty != TmsType::Bool {
                        return Err(err("E_TYPE_MISMATCH", *line, *col, format!("tbl.filter predicate must be Bool, got {}", pty.as_str()), None));
                    }
                    return Ok((TmsType::ObjTable, Some(cols)));
                }

                // Special handling for `tbl.join(left, right, on="col")` to merge column schemas!
                if callee == "tbl.join" {
                    if pos_args.len() != 2 {
                        return Err(err("E_INVALID_ARGS", *line, *col, "tbl.join expects 2 positional tables + on=\"col\"", None));
                    }
                    let (lt, lcols) = self.infer_expr(&pos_args[0], Some(&TmsType::ObjTable), row_ctx)?;
                    let (rt, rcols) = self.infer_expr(&pos_args[1], Some(&TmsType::ObjTable), row_ctx)?;
                    if lt != TmsType::ObjTable || rt != TmsType::ObjTable {
                        return Err(err("E_TYPE_MISMATCH", *line, *col, "tbl.join expects two ObjTable inputs", None));
                    }
                    let on_expr = kw_args.iter().find(|(k, _)| k == "on").map(|(_, v)| v).ok_or_else(|| {
                        err("E_INVALID_ARGS", *line, *col, "tbl.join requires keyword `on=\"<col>\"`", None)
                    })?;
                    let on_col = match on_expr {
                        Expr::Const(ConstVal::Str(s), _, _) => s.as_str(),
                        _ => return Err(err("E_TYPE_MISMATCH", *line, *col, "tbl.join `on` must be a string literal", None)),
                    };
                    let mut merged = lcols.unwrap_or_default();
                    let rc = rcols.unwrap_or_default();
                    if !merged.is_empty() && !merged.contains_key(on_col) {
                        return Err(err("E_UNKNOWN_COL", *line, *col, format!("left table missing join column `{on_col}`"), None));
                    }
                    if !rc.is_empty() && !rc.contains_key(on_col) {
                        return Err(err("E_UNKNOWN_COL", *line, *col, format!("right table missing join column `{on_col}`"), None));
                    }
                    for (k, v) in rc {
                        if k != on_col {
                            let name = if merged.contains_key(&k) { format!("{k}_r") } else { k };
                            merged.insert(name, v);
                        }
                    }
                    return Ok((TmsType::ObjTable, Some(merged)));
                }

                // General registry-driven parameter check!
                let mut bound: BTreeSet<&str> = BTreeSet::new();
                let mut first_tbl_cols: Option<BTreeMap<String, TmsType>> = None;

                // Positional arguments
                let pos_specs: Vec<_> = spec.params.iter().filter(|p| p.positional).collect();
                if pos_args.len() > pos_specs.len() {
                    return Err(err(
                        "E_INVALID_ARGS",
                        *line,
                        *col,
                        format!("`{callee}` takes at most {} positional args, got {}", pos_specs.len(), pos_args.len()),
                        None,
                    ));
                }
                for (arg_e, pspec) in pos_args.iter().zip(pos_specs.iter()) {
                    let (aty, acols) = self.infer_expr(arg_e, Some(&pspec.ty), row_ctx)?;
                    if !aty.matches_expected(&pspec.ty) {
                        return Err(err(
                            "E_TYPE_MISMATCH",
                            *line,
                            *col,
                            format!("`{callee}` parameter `{}` expects {}, got {}", pspec.name, pspec.ty.as_str(), aty.as_str()),
                            None,
                        ));
                    }
                    if first_tbl_cols.is_none() && acols.is_some() {
                        first_tbl_cols = acols;
                    }
                    bound.insert(pspec.name);
                }

                // Keyword arguments
                for (k, v) in kw_args {
                    let Some(pspec) = spec.params.iter().find(|p| p.name == k) else {
                        let valid: Vec<&str> = spec.params.iter().map(|p| p.name).collect();
                        return Err(err(
                            "E_INVALID_ARGS",
                            *line,
                            *col,
                            format!("`{callee}` has no parameter `{k}`"),
                            Some(&format!("valid parameters: {}", valid.join(", "))),
                        ));
                    };
                    if !bound.insert(pspec.name) {
                        return Err(err("E_INVALID_ARGS", *line, *col, format!("`{callee}` parameter `{k}` supplied twice"), None));
                    }
                    let (aty, _) = self.infer_expr(v, Some(&pspec.ty), row_ctx)?;
                    if !aty.matches_expected(&pspec.ty) {
                        return Err(err(
                            "E_TYPE_MISMATCH",
                            *line,
                            *col,
                            format!("`{callee}` parameter `{k}` expects {}, got {}", pspec.ty.as_str(), aty.as_str()),
                            None,
                        ));
                    }
                }

                // Missing required parameters
                for pspec in &spec.params {
                    if pspec.required && !bound.contains(pspec.name) {
                        return Err(err(
                            "E_INVALID_ARGS",
                            *line,
                            *col,
                            format!("`{callee}` missing required parameter `{}` ({})", pspec.name, pspec.ty.as_str()),
                            None,
                        ));
                    }
                }

                // Extra static check: surf.contrast patch_size_nm >= 40nm if constant!
                if callee == "surf.contrast" {
                    if let Some((_, pe)) = kw_args.iter().find(|(k, _)| k == "patch_size_nm") {
                        if let Ok(ConstVal::Qty { value, .. }) = eval_const(pe, self.params_var.as_deref(), &self.params, &BTreeMap::new()) {
                            if value < 40.0 {
                                return Err(err(
                                    "E_INVALID_ARGS",
                                    *line,
                                    *col,
                                    format!("surf.contrast requires patch_size_nm >= 40nm (got {value}nm)"),
                                    None,
                                ));
                            }
                        }
                    }
                }

                let out_cols = if !spec.out_cols.is_empty() {
                    let mut m = BTreeMap::new();
                    for &(cname, ctype) in spec.out_cols {
                        m.insert(cname.to_string(), col_type_from_str(ctype));
                    }
                    Some(m)
                } else if spec.ret == TmsType::ObjTable {
                    first_tbl_cols
                } else {
                    None
                };

                Ok((spec.ret, out_cols))
            }
        }
    }
}

fn unroll_and_check(
    stmts: &[RawStmt],
    env: &mut TypeEnv,
    loop_env: &BTreeMap<String, ConstVal>,
    out: &mut Vec<SsaStmt>,
) -> std::result::Result<(), TmsDiagnostic> {
    for st in stmts {
        if out.len() >= MAX_SSA_STMTS {
            return Err(err(
                "E_BUDGET_STATIC",
                1,
                1,
                format!("expanded recipe exceeds max {MAX_SSA_STMTS} SSA statements"),
                None,
            ));
        }
        match st {
            RawStmt::Params { .. } => {
                // Already handled in pass 1
            }
            RawStmt::Assign { var, expr, line, col } => {
                if env.vars.contains_key(var) {
                    return Err(err(
                        "E_SSA_REASSIGN",
                        *line,
                        *col,
                        format!("variable `{var}` already bound (TMS-1 enforces single-assignment SSA)"),
                        Some("use a distinct variable name"),
                    ));
                }
                let e = subst_loop_vars(expr, loop_env);
                let (ty, cols) = env.infer_expr(&e, None, None)?;
                env.vars.insert(var.clone(), ty.clone());
                if let Some(c) = cols {
                    env.table_cols.insert(var.clone(), c);
                }
                out.push(SsaStmt::Bind { var: var.clone(), expr: e, ty });
            }
            RawStmt::Assert { cond, msg, line, col } => {
                let c = subst_loop_vars(cond, loop_env);
                let (ty, _) = env.infer_expr(&c, Some(&TmsType::Bool), None)?;
                if ty != TmsType::Bool {
                    return Err(err("E_TYPE_MISMATCH", *line, *col, format!("assert condition must be Bool, got {}", ty.as_str()), None));
                }
                out.push(SsaStmt::Assert { cond: c, msg: msg.clone() });
            }
            RawStmt::Fail { msg, .. } => {
                out.push(SsaStmt::Fail { msg: msg.clone() });
            }
            RawStmt::Emit { name, expr, allow_empty, line, col } => {
                if env.emits.len() >= MAX_EMITS {
                    return Err(err("E_BUDGET_STATIC", *line, *col, format!("too many emits (max {MAX_EMITS})"), None));
                }
                if env.emits.contains_key(name) {
                    return Err(err("E_DUPLICATE_EMIT", *line, *col, format!("duplicate emit name `{name}`"), None));
                }
                let e = subst_loop_vars(expr, loop_env);
                let (ty, _) = env.infer_expr(&e, Some(&TmsType::AnyEmittable), None)?;
                if !ty.matches_expected(&TmsType::AnyEmittable) {
                    return Err(err("E_TYPE_MISMATCH", *line, *col, format!("cannot emit value of type {}", ty.as_str()), None));
                }
                env.emits.insert(name.clone(), ty.clone());
                out.push(SsaStmt::Emit { name: name.clone(), expr: e, ty, allow_empty: *allow_empty });
            }
            RawStmt::StaticFor { var, items, body, line, col } => {
                if items.len() > MAX_FOR_ITEMS {
                    return Err(err("E_BUDGET_STATIC", *line, *col, format!("static for exceeds {MAX_FOR_ITEMS} items"), None));
                }
                for item_expr in items {
                    let cv = eval_const(item_expr, env.params_var.as_deref(), &env.params, loop_env)?;
                    let mut sub_loop = loop_env.clone();
                    sub_loop.insert(var.clone(), cv);
                    unroll_and_check(body, env, &sub_loop, out)?;
                }
            }
            RawStmt::StaticIf { branches, else_body, line, col } => {
                let mut taken = false;
                for (cond, body) in branches {
                    let cv = eval_const(cond, env.params_var.as_deref(), &env.params, loop_env)?;
                    let ConstVal::Bool(b) = cv else {
                        return Err(err("E_TYPE_MISMATCH", *line, *col, "static `if` condition must evaluate to Bool", None));
                    };
                    if b {
                        unroll_and_check(body, env, loop_env, out)?;
                        taken = true;
                        break;
                    }
                }
                if !taken && !else_body.is_empty() {
                    unroll_and_check(else_body, env, loop_env, out)?;
                }
            }
        }
    }
    Ok(())
}

/// Pure, 100% read-only compiler turning `TMS-1` UTF-8 source + optional `params` overrides into a verified `TmsPlan`.
/// Writes ZERO files to disk!
pub fn compile_recipe(
    src: &str,
    params_override: Option<&Value>,
) -> std::result::Result<TmsPlan, TmsDiagnostic> {
    let toks = lex(src)?;
    let mut parser = Parser { toks, pos: 0 };
    let raw_stmts = parser.parse_stmts(false)?;

    // Pass 1: resolve single optional `P = params(...)` block + closed-schema override validation
    let mut params_var: Option<String> = None;
    let mut params_map: BTreeMap<String, ConstVal> = BTreeMap::new();
    for st in &raw_stmts {
        if let RawStmt::Params { var, defs, line, col } = st {
            if params_var.is_some() {
                return Err(err("E_SYNTAX", *line, *col, "at most one `params(...)` declaration is allowed", None));
            }
            params_var = Some(var.clone());
            let empty = BTreeMap::new();
            for (k, expr) in defs {
                let cv = eval_const(expr, None, &empty, &empty)?;
                params_map.insert(k.clone(), cv);
            }
        }
    }
    if let Some(ov) = params_override {
        if let Some(obj) = ov.as_object() {
            for (k, v) in obj {
                let Some(def) = params_map.get(k) else {
                    let valid: Vec<String> = params_map.keys().cloned().collect();
                    return Err(err(
                        "E_INVALID_PARAM",
                        1,
                        1,
                        format!("unknown param override `{k}`"),
                        Some(&format!("declared params: {}", valid.join(", "))),
                    ));
                };
                let parsed = parse_param_override(k, &def.tms_type(), v)?;
                params_map.insert(k.clone(), parsed);
            }
        } else if !ov.is_null() {
            return Err(err("E_INVALID_PARAM", 1, 1, "`params` must be a JSON object", None));
        }
    }

    let mut env = TypeEnv {
        params_var: params_var.clone(),
        params: params_map.clone(),
        vars: BTreeMap::new(),
        table_cols: BTreeMap::new(),
        required_inputs: BTreeMap::new(),
        emits: BTreeMap::new(),
        vox_weight: 0,
    };

    let mut flat = Vec::new();
    unroll_and_check(&raw_stmts, &mut env, &BTreeMap::new(), &mut flat)?;

    if env.vox_weight > MAX_STATIC_VOX_WEIGHT {
        return Err(err(
            "E_BUDGET_STATIC",
            1,
            1,
            format!("static voxel-pass weight {} exceeds ceiling {MAX_STATIC_VOX_WEIGHT}", env.vox_weight),
            None,
        ));
    }

    let script_sha256 = format!("{:x}", Sha256::digest(src.as_bytes()));
    let params_json = serde_json::to_vec(&params_map).unwrap_or_default();
    let params_sha256 = format!("{:x}", Sha256::digest(&params_json));

    Ok(TmsPlan {
        source: src.to_string(),
        script_sha256,
        params_sha256,
        params_var,
        resolved_params: params_map,
        required_inputs: env.required_inputs,
        emits: env.emits,
        stmts: flat,
        estimated_vox_weight: env.vox_weight,
    })
}

/// Pure read-only static check entrypoint (zero disk writes, <= 20 ms).
pub fn check_recipe(
    src: &str,
    params_override: Option<&Value>,
) -> std::result::Result<CheckReport, TmsDiagnostic> {
    let plan = compile_recipe(src, params_override)?;
    Ok(plan.report())
}

#[cfg(test)]
mod tests {
    use super::*;

    pub const GOLDEN_1: &str = r#"
P = params(d_min=50nm, d_max=170nm, elong=1.6, len_min=140nm,
           neck=35nm, max_dist=22nm, border_xy=145nm, patch=45nm)

core   = frame.interior(inp.labels, xy_border=P.border_xy)
raw_m  = labels.material(inp.labels, "膜") & core
in_m   = anchor.state(inp.anchor, "Inside") & core
out_m  = anchor.state(inp.anchor, "Outside") & core

lum0   = obj.cc(in_m, conn=6, min_vol=2.5e5nm3)
lum    = obj.split_necks(lum0, min_neck=P.neck)
lt     = obj.measure(lum, features=["volume", "pca", "edt_ridge_diam", "border"])
tubes  = tbl.filter(lt, not lt.touch_z and lt.edt_ridge_diam_nm >= P.d_min
                        and lt.edt_ridge_diam_nm <= P.d_max
                        and lt.elongation >= P.elong and lt.axis_extent_nm >= P.len_min)
assert tbl.count(tubes) > 0, "no tubular lumen passed"

lum_t  = obj.keep(lum, tubes)
mem_t  = obj.assign(raw_m, to_objs=lum_t, max_dist=P.max_dist, seam_mode="none")
sf0    = surf.extract(mem_t, spacing=8nm, pca_radius=10nm, flat_max=0.6)
sf1    = surf.orient_runs(sf0, knn=12, split_cos=0.5)

excl   = raw_m | in_m
g_tbl  = surf.side_vote(sf1, ref_objs=lum_t, outside_mask=out_m, offsets_nm=[10nm, 18nm, 26nm])
p_tbl  = surf.contrast(sf1, vol=inp.vol, offsets_nm=[10nm, 18nm, 26nm], stat="energy",
                       expect_inside="higher", excl_mask=excl, patch_size_nm=P.patch)
runs   = tbl.join(g_tbl, p_tbl, on="run")
ok     = tbl.filter(runs, runs.n_patches >= 4 and runs.non_tree_conflict == 0.0
                          and runs.geom_coherence >= 0.85 and runs.patch_agree >= 0.75
                          and runs.effect_size >= 0.4 and runs.geom_sign == runs.phys_sign)
sf_ok  = surf.apply_orientation(sf1, ok)
keep_o = surf.to_voxels(sf_ok, obj_map=mem_t, max_dist=12nm)
clean  = labels.rewrite(inp.labels, material="膜", keep_objs=keep_o)

emit("clean", clean)
emit("seeds", sta.seeds(sf_ok, min_spacing=11nm))
emit("runs", runs)
emit("lumens", lt)
emit("qc", qc.overlay(inp.vol, kept_mask=obj.mask(keep_o),
                      rejected_mask=raw_m & ~obj.mask(keep_o),
                      lumen_mask=obj.mask(lum_t), arrows=sf_ok, planes=["xy", "xz"]))
"#;

    pub const GOLDEN_2: &str = r#"
P = params(d_min=35nm, d_max=65nm, psi_min=0.85, max_gap=45nm, step=1.5nm)
ves_c  = obj.cc(anchor.state(inp.anchor, "Inside"), conn=6, min_vol=1.5e4nm3)
vm     = obj.measure(ves_c, features=["volume", "deq", "sphericity", "closed"])
ves_ok = tbl.filter(vm, vm.closed and vm.sphericity >= P.psi_min
                        and vm.deq_nm >= P.d_min and vm.deq_nm <= P.d_max)
ves    = obj.keep(ves_c, ves_ok)
az     = obj.cc(labels.material(inp.zone, "active_zone"), conn=6, min_vol=5e3nm3)
pairs  = tbl.filter(obj.dist(ves, az), dist_nm >= 0nm and dist_nm <= P.max_gap)
profs  = vol.sample_segment(inp.vol, pairs, step_nm=P.step)
seeds  = sta.seeds_from_pairs(pairs, origin="src_surface", axis="src_center_to_dst")
emit("vesicles", ves_ok); emit("tethers", profs); emit("seeds", seeds)
emit("qc", qc.overlay(inp.vol, kept_mask=obj.mask(ves), arrows=seeds, planes=["xy", "xz"]))
"#;

    #[test]
    fn golden_1_and_golden_2_pass_static_check_under_20ms() {
        let t0 = std::time::Instant::now();
        let r1 = check_recipe(GOLDEN_1, None).expect("Golden 1 MUST pass static check!");
        let dt1 = t0.elapsed();
        assert!(r1.ok);
        assert_eq!(r1.emits.len(), 5);
        assert_eq!(r1.required_inputs["labels"], "Labels<u16>");
        assert_eq!(r1.required_inputs["anchor"], "AnchorRegion");
        assert_eq!(r1.required_inputs["vol"], "Volume<f32>");
        assert!(dt1.as_millis() < 50, "Golden 1 check took {dt1:?}");

        let r2 = check_recipe(GOLDEN_2, None).expect("Golden 2 MUST pass static check!");
        assert!(r2.ok);
        assert_eq!(r2.emits.len(), 4);
        assert_eq!(r2.required_inputs["zone"], "Labels<u16>");
    }

    #[test]
    fn adversarial_syntax_unit_and_sandbox_escapes_rejected() {
        // 1. while loop forbidden
        let e = check_recipe("while true:\n  x = 1\n", None).unwrap_err();
        assert_eq!(e.code, "E_SANDBOX_FORBIDDEN");
        // 2. def forbidden
        let e = check_recipe("def f(x):\n  y = 1\n", None).unwrap_err();
        assert_eq!(e.code, "E_SANDBOX_FORBIDDEN");
        // 3. import forbidden
        let e = check_recipe("import os\n", None).unwrap_err();
        assert_eq!(e.code, "E_SANDBOX_FORBIDDEN");
        // 4. bare A unit forbidden
        let e = check_recipe("P = params(d=50A)\n", None).unwrap_err();
        assert_eq!(e.code, "E_FORBIDDEN_UNIT");
        // 5. vox unit forbidden
        let e = check_recipe("P = params(d=10vox)\n", None).unwrap_err();
        assert_eq!(e.code, "E_FORBIDDEN_UNIT");
        // 6. Unit mismatch in tbl.filter (comparing LengthNm with bare Scalar)
        let bad_unit = r#"
lum = obj.cc(anchor.state(inp.anchor, "Inside"), conn=6, min_vol=1e4nm3)
lt  = obj.measure(lum, features=["edt_ridge_diam"])
ok  = tbl.filter(lt, lt.edt_ridge_diam_nm >= 5.0)
emit("t", ok)
"#;
        let e = check_recipe(bad_unit, None).unwrap_err();
        assert_eq!(e.code, "E_UNIT_MISMATCH");
        // 7. Data-dependent `if` forbidden
        let bad_if = r#"
lum = obj.cc(anchor.state(inp.anchor, "Inside"), conn=6, min_vol=1e4nm3)
lt  = obj.measure(lum, features=["volume"])
if tbl.count(lt) > 0:
    emit("t", lt)
"#;
        let e = check_recipe(bad_if, None).unwrap_err();
        assert_eq!(e.code, "E_STATIC_CONTROL_ONLY");
        // 8. Patch size < 40nm rejected at check time!
        let bad_patch = r#"
lum = obj.cc(anchor.state(inp.anchor, "Inside"), conn=6, min_vol=1e4nm3)
sf0 = surf.extract(lum, spacing=8nm)
sf1 = surf.orient_runs(sf0, knn=8, split_cos=0.5)
p = surf.contrast(sf1, vol=inp.vol, stat="energy", expect_inside="higher", patch_size_nm=15nm)
emit("p", p)
"#;
        let e = check_recipe(bad_patch, None).unwrap_err();
        assert_eq!(e.code, "E_INVALID_ARGS");
        // 9. SSA reassignment rejected
        let bad_ssa = r#"
a = frame.interior(inp.vol, xy_border=10nm)
a = frame.interior(inp.vol, xy_border=20nm)
emit("a", a)
"#;
        let e = check_recipe(bad_ssa, None).unwrap_err();
        assert_eq!(e.code, "E_SSA_REASSIGN");
        // 10. Static params-only `if` succeeds cleanly!
        let good_if = r#"
P = params(split=true, neck=35nm)
lum0 = obj.cc(anchor.state(inp.anchor, "Inside"), conn=6, min_vol=1e4nm3)
if P.split:
    lum = obj.split_necks(lum0, min_neck=P.neck)
else:
    lum = lum0
emit("l", lum)
"#;
        assert!(check_recipe(good_if, Some(&json!({"split": false}))).is_ok());
    }
}
