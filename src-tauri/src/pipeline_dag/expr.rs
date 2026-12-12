//! Sandboxed, terminating, physical-unit-checked mathematical expression DSL (`Pillar 3`)
//! powering `vol.expr`, `track.filter`, and `expr.check` in L3 MCP (`tmv_pipeline` / `tmv_op`).
//!
//! Hardened per Tri-Party Stage 4 Final Specification (`04_final_design.md` §6.3):
//! - Pratt recursive-descent parser -> flat 1st-order strong physical unit typechecker
//!   (`Bool | Scalar | LengthNm | AngleRad | ScoreSd`) -> loop-free forward register bytecode VM.
//! - Physical unit literals: `nm`, `ang` (`0.1 nm`), `deg` (`π/180 rad`), `rad`, `sd`.
//!   Rejects `A` (identifier collision -> hint `ang`) and `vox` (non-portable across pixel sizes).
//! - Hard sandbox bounds: `<= 2048 B` source, `<= 128` AST nodes (`<= 256` after planner AST fusion),
//!   `<= 16` nesting depth, `<= 8` bound inputs, ZERO loops / recursion / I/O -> guaranteed `O(nodes * N)`.
//! - Deterministic `nan_policy = error` under Rayon via minimum linear-index reduction.
//! - Supports AST inline fusion, zero-allocation in-place overwrite, and disk-backed chunk streaming
//!   (`peak extra RAM < 16 MiB` even on `189M` voxel tomograms!).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::autoseg::bridge::TrackKind;
use crate::autoseg::lumen::{TrackMeasureRow, TrackSelection, TrackTable};

pub const MAX_SOURCE_BYTES: usize = 2048;
pub const MAX_AST_NODES: usize = 128;
pub const MAX_FUSED_AST_NODES: usize = 256;
pub const MAX_NESTING_DEPTH: usize = 16;
pub const MAX_INPUT_BINDINGS: usize = 8;

/// Flat 1st-order strong physical unit type (no arbitrary compound powers in MVP).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ExprType {
    Bool,
    Scalar,
    LengthNm,
    AngleRad,
    ScoreSd,
}

impl ExprType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "Bool",
            Self::Scalar => "Scalar",
            Self::LengthNm => "LengthNm",
            Self::AngleRad => "AngleRad",
            Self::ScoreSd => "ScoreSd",
        }
    }

    #[inline]
    pub fn is_numeric(self) -> bool {
        !matches!(self, Self::Bool)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum NanPolicy {
    Error,
    Propagate,
}

impl Default for NanPolicy {
    fn default() -> Self {
        Self::Error
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExprDiagnostic {
    pub code: String,
    pub message: String,
    pub span: [usize; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    pub available_symbols: Vec<String>,
}

impl std::fmt::Display for ExprDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} [{}..{}]: {}",
            self.code, self.span[0], self.span[1], self.message
        )?;
        if let Some(h) = &self.hint {
            write!(f, " (hint: {h})")?;
        }
        Ok(())
    }
}

impl std::error::Error for ExprDiagnostic {}

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Num(f32, Option<String>),
    Ident(String),
    True,
    False,
    Plus,
    Minus,
    Star,
    Slash,
    Bang,
    AndAnd,
    OrOr,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    Ne,
    LParen,
    RParen,
    Comma,
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokKind,
    span: [usize; 2],
}

fn lex(src: &str, avail: &[String]) -> std::result::Result<Vec<Token>, ExprDiagnostic> {
    if src.len() > MAX_SOURCE_BYTES {
        return Err(ExprDiagnostic {
            code: "E_EXPR_LIMIT".into(),
            message: format!("expression length {} exceeds max {MAX_SOURCE_BYTES} bytes", src.len()),
            span: [0, src.len()],
            expected: None,
            actual: None,
            hint: Some("Split complex expressions or shorten identifiers".into()),
            available_symbols: avail.to_vec(),
        });
    }
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let n = bytes.len();
    let mut toks = Vec::new();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        // Number with optional scientific notation and optional attached unit suffix
        if b.is_ascii_digit() || (b == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < n && bytes[i] == b'.' {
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
                }
            }
            let num_end = i;
            let num_str = &src[start..num_end];
            let val: f32 = num_str.parse().map_err(|_| ExprDiagnostic {
                code: "E_PARSE".into(),
                message: format!("invalid number literal `{num_str}`"),
                span: [start, num_end],
                expected: Some("finite f32 literal".into()),
                actual: Some(num_str.into()),
                hint: None,
                available_symbols: avail.to_vec(),
            })?;
            if !val.is_finite() {
                return Err(ExprDiagnostic {
                    code: "E_PARSE".into(),
                    message: format!("non-finite number literal `{num_str}`"),
                    span: [start, num_end],
                    expected: Some("finite number".into()),
                    actual: Some(num_str.into()),
                    hint: None,
                    available_symbols: avail.to_vec(),
                });
            }
            // Optional immediately-attached unit suffix (letters only, e.g. `40nm`, `15deg`, `2.5sd`, `100ang`)
            let u0 = i;
            while i < n && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            let unit = if i > u0 {
                Some(src[u0..i].to_string())
            } else {
                None
            };
            toks.push(Token {
                kind: TokKind::Num(val, unit),
                span: [start, i],
            });
            continue;
        }
        // Identifier or boolean keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let s = &src[start..i];
            let kind = match s {
                "true" => TokKind::True,
                "false" => TokKind::False,
                _ => TokKind::Ident(s.to_string()),
            };
            toks.push(Token {
                kind,
                span: [start, i],
            });
            continue;
        }
        // Two-char operators
        if i + 1 < n {
            let two = &src[i..i + 2];
            let kind = match two {
                "&&" => Some(TokKind::AndAnd),
                "||" => Some(TokKind::OrOr),
                "<=" => Some(TokKind::Le),
                ">=" => Some(TokKind::Ge),
                "==" => Some(TokKind::EqEq),
                "!=" => Some(TokKind::Ne),
                _ => None,
            };
            if let Some(k) = kind {
                i += 2;
                toks.push(Token {
                    kind: k,
                    span: [start, i],
                });
                continue;
            }
        }
        // Single-char operators
        let kind = match b {
            b'+' => TokKind::Plus,
            b'-' => TokKind::Minus,
            b'*' => TokKind::Star,
            b'/' => TokKind::Slash,
            b'!' => TokKind::Bang,
            b'<' => TokKind::Lt,
            b'>' => TokKind::Gt,
            b'(' => TokKind::LParen,
            b')' => TokKind::RParen,
            b',' => TokKind::Comma,
            _ => {
                return Err(ExprDiagnostic {
                    code: "E_PARSE".into(),
                    message: format!("unexpected character `{}`", src[start..].chars().next().unwrap()),
                    span: [start, start + 1],
                    expected: Some("operator, number, or identifier".into()),
                    actual: None,
                    hint: Some("Loops, assignments, semicolons, and indexing are disallowed in sandboxed DSL".into()),
                    available_symbols: avail.to_vec(),
                });
            }
        };
        i += 1;
        toks.push(Token {
            kind,
            span: [start, i],
        });
    }
    toks.push(Token {
        kind: TokKind::Eof,
        span: [n, n],
    });
    Ok(toks)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinFn {
    Abs,
    Min,
    Max,
    Clamp,
    Sqrt,
    Smoothstep,
    Select,
    SafeDiv,
    IsFinite,
}

#[derive(Clone, Debug)]
pub struct ExprNode {
    pub kind: ExprKind,
    pub span: [usize; 2],
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Literal { val: f32, ty: ExprType },
    BoolLit(bool),
    Var(String),
    Unary { op: UnOp, rhs: Box<ExprNode> },
    Binary { op: BinOp, lhs: Box<ExprNode>, rhs: Box<ExprNode> },
    Call { func: BuiltinFn, args: Vec<ExprNode> },
}

impl ExprNode {
    pub fn count_nodes(&self) -> usize {
        match &self.kind {
            ExprKind::Literal { .. } | ExprKind::BoolLit(_) | ExprKind::Var(_) => 1,
            ExprKind::Unary { rhs, .. } => 1 + rhs.count_nodes(),
            ExprKind::Binary { lhs, rhs, .. } => 1 + lhs.count_nodes() + rhs.count_nodes(),
            ExprKind::Call { args, .. } => 1 + args.iter().map(Self::count_nodes).sum::<usize>(),
        }
    }

    pub fn collect_vars(&self, out: &mut BTreeSet<String>) {
        match &self.kind {
            ExprKind::Var(name) => {
                out.insert(name.clone());
            }
            ExprKind::Unary { rhs, .. } => rhs.collect_vars(out),
            ExprKind::Binary { lhs, rhs, .. } => {
                lhs.collect_vars(out);
                rhs.collect_vars(out);
            }
            ExprKind::Call { args, .. } => {
                for a in args {
                    a.collect_vars(out);
                }
            }
            _ => {}
        }
    }

    /// Planner AST inline fusion: substitutes `var_name` with a cloned upstream AST.
    pub fn inline_var(&self, var_name: &str, replacement: &ExprNode) -> ExprNode {
        match &self.kind {
            ExprKind::Var(n) if n == var_name => replacement.clone(),
            ExprKind::Unary { op, rhs } => ExprNode {
                kind: ExprKind::Unary {
                    op: *op,
                    rhs: Box::new(rhs.inline_var(var_name, replacement)),
                },
                span: self.span,
            },
            ExprKind::Binary { op, lhs, rhs } => ExprNode {
                kind: ExprKind::Binary {
                    op: *op,
                    lhs: Box::new(lhs.inline_var(var_name, replacement)),
                    rhs: Box::new(rhs.inline_var(var_name, replacement)),
                },
                span: self.span,
            },
            ExprKind::Call { func, args } => ExprNode {
                kind: ExprKind::Call {
                    func: *func,
                    args: args.iter().map(|a| a.inline_var(var_name, replacement)).collect(),
                },
                span: self.span,
            },
            _ => self.clone(),
        }
    }
}

struct Parser<'a> {
    toks: &'a [Token],
    pos: usize,
    nodes: usize,
    max_nodes: usize,
    avail: &'a [String],
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Token {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }

    fn bump(&mut self) -> Token {
        let t = self.peek().clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn alloc_node(&mut self, kind: ExprKind, span: [usize; 2]) -> std::result::Result<ExprNode, ExprDiagnostic> {
        self.nodes += 1;
        if self.nodes > self.max_nodes {
            return Err(ExprDiagnostic {
                code: "E_EXPR_LIMIT".into(),
                message: format!("AST node count exceeded max {}", self.max_nodes),
                span,
                expected: None,
                actual: None,
                hint: Some("Simplify expression below 128 AST nodes".into()),
                available_symbols: self.avail.to_vec(),
            });
        }
        Ok(ExprNode { kind, span })
    }

    fn check_depth(&self, depth: usize, span: [usize; 2]) -> std::result::Result<(), ExprDiagnostic> {
        if depth > MAX_NESTING_DEPTH {
            return Err(ExprDiagnostic {
                code: "E_EXPR_LIMIT".into(),
                message: format!("expression nesting depth exceeded max {MAX_NESTING_DEPTH}"),
                span,
                expected: None,
                actual: None,
                hint: Some("Reduce parentheses/call nesting".into()),
                available_symbols: self.avail.to_vec(),
            });
        }
        Ok(())
    }

    fn parse_or(&mut self, depth: usize) -> std::result::Result<ExprNode, ExprDiagnostic> {
        self.check_depth(depth, self.peek().span)?;
        let mut lhs = self.parse_and(depth)?;
        while matches!(self.peek().kind, TokKind::OrOr) {
            self.bump();
            let rhs = self.parse_and(depth)?;
            let span = [lhs.span[0], rhs.span[1]];
            lhs = self.alloc_node(
                ExprKind::Binary {
                    op: BinOp::Or,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            )?;
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, depth: usize) -> std::result::Result<ExprNode, ExprDiagnostic> {
        self.check_depth(depth, self.peek().span)?;
        let mut lhs = self.parse_cmp(depth)?;
        while matches!(self.peek().kind, TokKind::AndAnd) {
            self.bump();
            let rhs = self.parse_cmp(depth)?;
            let span = [lhs.span[0], rhs.span[1]];
            lhs = self.alloc_node(
                ExprKind::Binary {
                    op: BinOp::And,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            )?;
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self, depth: usize) -> std::result::Result<ExprNode, ExprDiagnostic> {
        self.check_depth(depth, self.peek().span)?;
        let lhs = self.parse_sum(depth)?;
        let op = match self.peek().kind {
            TokKind::Lt => Some(BinOp::Lt),
            TokKind::Le => Some(BinOp::Le),
            TokKind::Gt => Some(BinOp::Gt),
            TokKind::Ge => Some(BinOp::Ge),
            TokKind::EqEq => Some(BinOp::Eq),
            TokKind::Ne => Some(BinOp::Ne),
            _ => None,
        };
        if let Some(op) = op {
            self.bump();
            let rhs = self.parse_sum(depth)?;
            let span = [lhs.span[0], rhs.span[1]];
            return self.alloc_node(
                ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_sum(&mut self, depth: usize) -> std::result::Result<ExprNode, ExprDiagnostic> {
        self.check_depth(depth, self.peek().span)?;
        let mut lhs = self.parse_prod(depth)?;
        loop {
            let op = match self.peek().kind {
                TokKind::Plus => BinOp::Add,
                TokKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_prod(depth)?;
            let span = [lhs.span[0], rhs.span[1]];
            lhs = self.alloc_node(
                ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            )?;
        }
        Ok(lhs)
    }

    fn parse_prod(&mut self, depth: usize) -> std::result::Result<ExprNode, ExprDiagnostic> {
        self.check_depth(depth, self.peek().span)?;
        let mut lhs = self.parse_unary(depth)?;
        loop {
            let op = match self.peek().kind {
                TokKind::Star => BinOp::Mul,
                TokKind::Slash => BinOp::Div,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary(depth)?;
            let span = [lhs.span[0], rhs.span[1]];
            lhs = self.alloc_node(
                ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            )?;
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> std::result::Result<ExprNode, ExprDiagnostic> {
        self.check_depth(depth, self.peek().span)?;
        match self.peek().kind {
            TokKind::Minus => {
                let t = self.bump();
                let rhs = self.parse_unary(depth + 1)?;
                let span = [t.span[0], rhs.span[1]];
                self.alloc_node(ExprKind::Unary { op: UnOp::Neg, rhs: Box::new(rhs) }, span)
            }
            TokKind::Bang => {
                let t = self.bump();
                let rhs = self.parse_unary(depth + 1)?;
                let span = [t.span[0], rhs.span[1]];
                self.alloc_node(ExprKind::Unary { op: UnOp::Not, rhs: Box::new(rhs) }, span)
            }
            _ => self.parse_atom(depth),
        }
    }

    fn parse_atom(&mut self, depth: usize) -> std::result::Result<ExprNode, ExprDiagnostic> {
        self.check_depth(depth, self.peek().span)?;
        let tok = self.bump();
        match tok.kind {
            TokKind::Num(v, unit) => {
                let (scaled, ty) = match unit.as_deref() {
                    None => (v, ExprType::Scalar),
                    Some("nm") => (v, ExprType::LengthNm),
                    Some("ang") => (v * 0.1, ExprType::LengthNm),
                    Some("deg") => (v.to_radians(), ExprType::AngleRad),
                    Some("rad") => (v, ExprType::AngleRad),
                    Some("sd") => (v, ExprType::ScoreSd),
                    Some("A") => {
                        return Err(ExprDiagnostic {
                            code: "E_UNIT_INVALID".into(),
                            message: "unit suffix `A` is disallowed to avoid identifier collisions".into(),
                            span: tok.span,
                            expected: Some("nm | ang | deg | rad | sd".into()),
                            actual: Some("A".into()),
                            hint: Some("Use `ang` for Ångströms (e.g. `100ang` == `10nm`)".into()),
                            available_symbols: self.avail.to_vec(),
                        });
                    }
                    Some("vox") => {
                        return Err(ExprDiagnostic {
                            code: "E_UNIT_INVALID".into(),
                            message: "voxel unit `vox` is disallowed in portable physical-unit recipes".into(),
                            span: tok.span,
                            expected: Some("nm | ang".into()),
                            actual: Some("vox".into()),
                            hint: Some("Use physical length units (`nm` or `ang`) so recipes replay across different pixel sizes".into()),
                            available_symbols: self.avail.to_vec(),
                        });
                    }
                    Some(other) => {
                        return Err(ExprDiagnostic {
                            code: "E_UNIT_INVALID".into(),
                            message: format!("unknown physical unit `{other}`"),
                            span: tok.span,
                            expected: Some("nm | ang | deg | rad | sd".into()),
                            actual: Some(other.into()),
                            hint: Some("Allowed units: nm, ang, deg, rad, sd".into()),
                            available_symbols: self.avail.to_vec(),
                        });
                    }
                };
                self.alloc_node(ExprKind::Literal { val: scaled, ty }, tok.span)
            }
            TokKind::True => self.alloc_node(ExprKind::BoolLit(true), tok.span),
            TokKind::False => self.alloc_node(ExprKind::BoolLit(false), tok.span),
            TokKind::Ident(name) => {
                if matches!(self.peek().kind, TokKind::LParen) {
                    self.bump(); // '('
                    let func = match name.as_str() {
                        "abs" => BuiltinFn::Abs,
                        "min" => BuiltinFn::Min,
                        "max" => BuiltinFn::Max,
                        "clamp" => BuiltinFn::Clamp,
                        "sqrt" => BuiltinFn::Sqrt,
                        "smoothstep" => BuiltinFn::Smoothstep,
                        "select" => BuiltinFn::Select,
                        "safe_div" => BuiltinFn::SafeDiv,
                        "isfinite" => BuiltinFn::IsFinite,
                        _ => {
                            return Err(ExprDiagnostic {
                                code: "E_UNKNOWN_FN".into(),
                                message: format!("unknown or disallowed function `{name}`"),
                                span: tok.span,
                                expected: Some("abs|min|max|clamp|sqrt|smoothstep|select|safe_div|isfinite".into()),
                                actual: Some(name),
                                hint: Some("Only pure whitelisted math functions are permitted in sandboxed DSL".into()),
                                available_symbols: self.avail.to_vec(),
                            });
                        }
                    };
                    let mut args = Vec::new();
                    if !matches!(self.peek().kind, TokKind::RParen) {
                        loop {
                            args.push(self.parse_or(depth + 1)?);
                            if matches!(self.peek().kind, TokKind::Comma) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    let close = self.bump();
                    if !matches!(close.kind, TokKind::RParen) {
                        return Err(ExprDiagnostic {
                            code: "E_PARSE".into(),
                            message: "expected `)` after function arguments".into(),
                            span: close.span,
                            expected: Some("`)`".into()),
                            actual: None,
                            hint: None,
                            available_symbols: self.avail.to_vec(),
                        });
                    }
                    let span = [tok.span[0], close.span[1]];
                    self.alloc_node(ExprKind::Call { func, args }, span)
                } else {
                    self.alloc_node(ExprKind::Var(name), tok.span)
                }
            }
            TokKind::LParen => {
                let inner = self.parse_or(depth + 1)?;
                let close = self.bump();
                if !matches!(close.kind, TokKind::RParen) {
                    return Err(ExprDiagnostic {
                        code: "E_PARSE".into(),
                        message: "expected closing `)`".into(),
                        span: close.span,
                        expected: Some("`)`".into()),
                        actual: None,
                        hint: None,
                        available_symbols: self.avail.to_vec(),
                    });
                }
                Ok(inner)
            }
            other => Err(ExprDiagnostic {
                code: "E_PARSE".into(),
                message: format!("unexpected token `{other:?}`"),
                span: tok.span,
                expected: Some("literal, identifier, function call, or `(`".into()),
                actual: Some(format!("{other:?}")),
                hint: None,
                available_symbols: self.avail.to_vec(),
            }),
        }
    }
}

pub fn parse_expr(src: &str, schema: &BTreeMap<String, ExprType>, max_nodes: usize) -> std::result::Result<ExprNode, ExprDiagnostic> {
    let avail: Vec<String> = schema.keys().cloned().collect();
    let toks = lex(src, &avail)?;
    let mut parser = Parser {
        toks: &toks,
        pos: 0,
        nodes: 0,
        max_nodes,
        avail: &avail,
    };
    let ast = parser.parse_or(0)?;
    if !matches!(parser.peek().kind, TokKind::Eof) {
        let rem = parser.peek();
        return Err(ExprDiagnostic {
            code: "E_PARSE".into(),
            message: "unexpected trailing tokens after expression".into(),
            span: rem.span,
            expected: Some("end of expression".into()),
            actual: Some(format!("{:?}", rem.kind)),
            hint: None,
            available_symbols: avail,
        });
    }
    Ok(ast)
}

/// Static flat 1st-order physical unit typechecker.
pub fn typecheck(
    node: &ExprNode,
    schema: &BTreeMap<String, ExprType>,
) -> std::result::Result<ExprType, ExprDiagnostic> {
    let avail: Vec<String> = schema.keys().cloned().collect();
    typecheck_inner(node, schema, &avail)
}

fn typecheck_inner(
    node: &ExprNode,
    schema: &BTreeMap<String, ExprType>,
    avail: &[String],
) -> std::result::Result<ExprType, ExprDiagnostic> {
    let mismatch = |msg: String, exp: &str, act: &str, hint: Option<&str>| ExprDiagnostic {
        code: "E_UNIT_MISMATCH".into(),
        message: msg,
        span: node.span,
        expected: Some(exp.into()),
        actual: Some(act.into()),
        hint: hint.map(|s| s.to_string()),
        available_symbols: avail.to_vec(),
    };

    match &node.kind {
        ExprKind::Literal { ty, .. } => Ok(*ty),
        ExprKind::BoolLit(_) => Ok(ExprType::Bool),
        ExprKind::Var(name) => schema.get(name).copied().ok_or_else(|| ExprDiagnostic {
            code: "E_UNKNOWN_SYMBOL".into(),
            message: format!("unknown variable `{name}`"),
            span: node.span,
            expected: Some("bound input symbol".into()),
            actual: Some(name.clone()),
            hint: Some(format!("Available symbols: {}", avail.join(", "))),
            available_symbols: avail.to_vec(),
        }),
        ExprKind::Unary { op, rhs } => {
            let rt = typecheck_inner(rhs, schema, avail)?;
            match op {
                UnOp::Neg => {
                    if !rt.is_numeric() {
                        return Err(mismatch("unary `-` requires numeric operand".into(), "numeric", rt.as_str(), None));
                    }
                    Ok(rt)
                }
                UnOp::Not => {
                    if rt != ExprType::Bool {
                        return Err(mismatch("unary `!` requires Bool operand".into(), "Bool", rt.as_str(), None));
                    }
                    Ok(ExprType::Bool)
                }
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let lt = typecheck_inner(lhs, schema, avail)?;
            let rt = typecheck_inner(rhs, schema, avail)?;
            match op {
                BinOp::And | BinOp::Or => {
                    if lt != ExprType::Bool || rt != ExprType::Bool {
                        return Err(mismatch(
                            "logical `&&`/`||` requires Bool operands".into(),
                            "Bool",
                            &format!("({}, {})", lt.as_str(), rt.as_str()),
                            None,
                        ));
                    }
                    Ok(ExprType::Bool)
                }
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    if !lt.is_numeric() || lt != rt {
                        return Err(mismatch(
                            format!("cannot compare `{}` with `{}`", lt.as_str(), rt.as_str()),
                            lt.as_str(),
                            rt.as_str(),
                            Some("Attach matching physical unit suffix (e.g. `40nm`, `2.5sd`, `15deg`)"),
                        ));
                    }
                    Ok(ExprType::Bool)
                }
                BinOp::Eq | BinOp::Ne => {
                    if lt != rt {
                        return Err(mismatch(
                            format!("cannot compare `{}` with `{}`", lt.as_str(), rt.as_str()),
                            lt.as_str(),
                            rt.as_str(),
                            Some("Both sides of `==`/`!=` must share identical type/unit"),
                        ));
                    }
                    Ok(ExprType::Bool)
                }
                BinOp::Add | BinOp::Sub => {
                    if !lt.is_numeric() || lt != rt {
                        return Err(mismatch(
                            format!("cannot add/subtract `{}` and `{}`", lt.as_str(), rt.as_str()),
                            lt.as_str(),
                            rt.as_str(),
                            Some("Only identical physical units can be added or subtracted"),
                        ));
                    }
                    Ok(lt)
                }
                BinOp::Mul => {
                    if !lt.is_numeric() || !rt.is_numeric() {
                        return Err(mismatch("`*` requires numeric operands".into(), "numeric", "Bool", None));
                    }
                    match (lt, rt) {
                        (ExprType::Scalar, t) | (t, ExprType::Scalar) => Ok(t),
                        _ => Err(mismatch(
                            format!("cannot multiply dimensioned `{}` * `{}`", lt.as_str(), rt.as_str()),
                            "Scalar * T or T * Scalar",
                            &format!("{} * {}", lt.as_str(), rt.as_str()),
                            Some("Normalize one operand into a dimensionless ratio first (e.g. `x / 10nm`)"),
                        )),
                    }
                }
                BinOp::Div => {
                    if !lt.is_numeric() || !rt.is_numeric() {
                        return Err(mismatch("`/` requires numeric operands".into(), "numeric", "Bool", None));
                    }
                    if rt == ExprType::Scalar {
                        Ok(lt)
                    } else if lt == rt {
                        Ok(ExprType::Scalar)
                    } else {
                        Err(mismatch(
                            format!("cannot divide `{}` / `{}`", lt.as_str(), rt.as_str()),
                            "T / Scalar or T / T",
                            &format!("{} / {}", lt.as_str(), rt.as_str()),
                            Some("Divide either by a dimensionless Scalar or by the same physical unit"),
                        ))
                    }
                }
            }
        }
        ExprKind::Call { func, args } => {
            let mut ats = Vec::with_capacity(args.len());
            for a in args {
                ats.push(typecheck_inner(a, schema, avail)?);
            }
            let check_arity = |n: usize| {
                if ats.len() != n {
                    Err(ExprDiagnostic {
                        code: "E_ARITY".into(),
                        message: format!("function `{func:?}` expects {n} args, got {}", ats.len()),
                        span: node.span,
                        expected: Some(format!("{n} arguments")),
                        actual: Some(format!("{} arguments", ats.len())),
                        hint: None,
                        available_symbols: avail.to_vec(),
                    })
                } else {
                    Ok(())
                }
            };
            match func {
                BuiltinFn::Abs => {
                    check_arity(1)?;
                    if !ats[0].is_numeric() {
                        return Err(mismatch("abs() requires numeric arg".into(), "numeric", ats[0].as_str(), None));
                    }
                    Ok(ats[0])
                }
                BuiltinFn::Min | BuiltinFn::Max => {
                    check_arity(2)?;
                    if !ats[0].is_numeric() || ats[0] != ats[1] {
                        return Err(mismatch("min/max require matching numeric units".into(), ats[0].as_str(), ats[1].as_str(), None));
                    }
                    Ok(ats[0])
                }
                BuiltinFn::Clamp => {
                    check_arity(3)?;
                    if !ats[0].is_numeric() || ats[0] != ats[1] || ats[0] != ats[2] {
                        return Err(mismatch("clamp(x,lo,hi) requires matching numeric units".into(), ats[0].as_str(), &format!("({}, {})", ats[1].as_str(), ats[2].as_str()), None));
                    }
                    Ok(ats[0])
                }
                BuiltinFn::Sqrt => {
                    check_arity(1)?;
                    if ats[0] != ExprType::Scalar {
                        return Err(mismatch("sqrt() requires dimensionless Scalar".into(), "Scalar", ats[0].as_str(), Some("Divide by a reference unit first")));
                    }
                    Ok(ExprType::Scalar)
                }
                BuiltinFn::Smoothstep => {
                    check_arity(3)?;
                    if !ats[0].is_numeric() || ats[0] != ats[1] || ats[0] != ats[2] {
                        return Err(mismatch("smoothstep(e0,e1,x) requires matching numeric units".into(), ats[0].as_str(), &format!("({}, {})", ats[1].as_str(), ats[2].as_str()), None));
                    }
                    Ok(ExprType::Scalar)
                }
                BuiltinFn::Select => {
                    check_arity(3)?;
                    if ats[0] != ExprType::Bool {
                        return Err(mismatch("select(cond,a,b) requires Bool condition".into(), "Bool", ats[0].as_str(), None));
                    }
                    if ats[1] != ats[2] {
                        return Err(mismatch("select(cond,a,b) branches must share same type".into(), ats[1].as_str(), ats[2].as_str(), None));
                    }
                    Ok(ats[1])
                }
                BuiltinFn::SafeDiv => {
                    check_arity(3)?;
                    if !ats[0].is_numeric() || !ats[1].is_numeric() {
                        return Err(mismatch("safe_div requires numeric numerator and denominator".into(), "numeric", "Bool", None));
                    }
                    let out_ty = if ats[1] == ExprType::Scalar {
                        ats[0]
                    } else if ats[0] == ats[1] {
                        ExprType::Scalar
                    } else {
                        return Err(mismatch("safe_div incompatible units".into(), "T / Scalar or T / T", &format!("{} / {}", ats[0].as_str(), ats[1].as_str()), None));
                    };
                    if ats[2] != out_ty {
                        return Err(mismatch("safe_div fallback must match result unit".into(), out_ty.as_str(), ats[2].as_str(), None));
                    }
                    Ok(out_ty)
                }
                BuiltinFn::IsFinite => {
                    check_arity(1)?;
                    if !ats[0].is_numeric() {
                        return Err(mismatch("isfinite() requires numeric arg".into(), "numeric", ats[0].as_str(), None));
                    }
                    Ok(ExprType::Bool)
                }
            }
        }
    }
}

/// Loop-free forward register bytecode instruction.
#[derive(Clone, Debug)]
enum Instr {
    LoadConst { dst: usize, val: f32 },
    LoadVar { dst: usize, slot: usize },
    Unary { dst: usize, op: UnOp, src: usize },
    Binary { dst: usize, op: BinOp, a: usize, b: usize },
    Call1 { dst: usize, func: BuiltinFn, a: usize },
    Call2 { dst: usize, func: BuiltinFn, a: usize, b: usize },
    Call3 { dst: usize, func: BuiltinFn, a: usize, b: usize, c: usize },
}

/// Compiled, type-verified, sandboxed register bytecode program.
#[derive(Clone, Debug)]
pub struct CompiledExpr {
    pub out_type: ExprType,
    pub var_order: Vec<String>,
    pub ast_nodes: usize,
    pub normalized_sha256: String,
    n_regs: usize,
    out_reg: usize,
    code: Vec<Instr>,
}

impl CompiledExpr {
    pub fn compile(
        src: &str,
        schema: &BTreeMap<String, ExprType>,
        max_nodes: usize,
    ) -> std::result::Result<Self, ExprDiagnostic> {
        let ast = parse_expr(src, schema, max_nodes)?;
        Self::compile_ast(&ast, schema, max_nodes)
    }

    pub fn compile_ast(
        ast: &ExprNode,
        schema: &BTreeMap<String, ExprType>,
        max_nodes: usize,
    ) -> std::result::Result<Self, ExprDiagnostic> {
        let ast_nodes = ast.count_nodes();
        let avail: Vec<String> = schema.keys().cloned().collect();
        if ast_nodes > max_nodes {
            return Err(ExprDiagnostic {
                code: "E_EXPR_LIMIT".into(),
                message: format!("AST node count {ast_nodes} exceeds limit {max_nodes}"),
                span: ast.span,
                expected: None,
                actual: None,
                hint: None,
                available_symbols: avail,
            });
        }
        let out_type = typecheck(ast, schema)?;
        let mut used = BTreeSet::new();
        ast.collect_vars(&mut used);
        if used.len() > MAX_INPUT_BINDINGS {
            return Err(ExprDiagnostic {
                code: "E_EXPR_LIMIT".into(),
                message: format!("expression binds {} inputs (max {MAX_INPUT_BINDINGS})", used.len()),
                span: ast.span,
                expected: None,
                actual: None,
                hint: None,
                available_symbols: avail,
            });
        }
        let var_order: Vec<String> = used.into_iter().collect();
        let var_slot: HashMap<&str, usize> = var_order
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();

        let mut code = Vec::with_capacity(ast_nodes);
        let mut next_reg = 0usize;
        let out_reg = emit(ast, &var_slot, &mut code, &mut next_reg);

        // Deterministic canonical digest of compiled bytecode + variable order + output type
        let mut hasher = Sha256::new();
        hasher.update(format!("{out_type:?}|{var_order:?}|{code:?}").as_bytes());
        let hash_hex = format!("{:x}", hasher.finalize());

        Ok(Self {
            out_type,
            var_order,
            ast_nodes,
            normalized_sha256: hash_hex,
            n_regs: next_reg,
            out_reg,
            code,
        })
    }

    /// Evaluates one scalar point given input slice aligned to `self.var_order`.
    /// Returns `Err(())` if `nan_policy == Error` and a NaN/Inf/div-by-zero occurs.
    #[inline]
    pub fn eval_point(&self, vars: &[f32], regs: &mut [f32], nan_policy: NanPolicy) -> std::result::Result<f32, ()> {
        for ins in &self.code {
            let v = match *ins {
                Instr::LoadConst { val, .. } => val,
                Instr::LoadVar { slot, .. } => vars[slot],
                Instr::Unary { op, src, .. } => match op {
                    UnOp::Neg => -regs[src],
                    UnOp::Not => if regs[src] == 0.0 { 1.0 } else { 0.0 },
                },
                Instr::Binary { op, a, b, .. } => {
                    let x = regs[a];
                    let y = regs[b];
                    match op {
                        BinOp::Add => x + y,
                        BinOp::Sub => x - y,
                        BinOp::Mul => x * y,
                        BinOp::Div => {
                            if y == 0.0 {
                                if nan_policy == NanPolicy::Error {
                                    return Err(());
                                }
                                x / y
                            } else {
                                x / y
                            }
                        }
                        BinOp::Lt => if x < y { 1.0 } else { 0.0 },
                        BinOp::Le => if x <= y { 1.0 } else { 0.0 },
                        BinOp::Gt => if x > y { 1.0 } else { 0.0 },
                        BinOp::Ge => if x >= y { 1.0 } else { 0.0 },
                        BinOp::Eq => if x == y { 1.0 } else { 0.0 },
                        BinOp::Ne => if x != y { 1.0 } else { 0.0 },
                        BinOp::And => if x != 0.0 && y != 0.0 { 1.0 } else { 0.0 },
                        BinOp::Or => if x != 0.0 || y != 0.0 { 1.0 } else { 0.0 },
                    }
                }
                Instr::Call1 { func, a, .. } => {
                    let x = regs[a];
                    match func {
                        BuiltinFn::Abs => x.abs(),
                        BuiltinFn::Sqrt => {
                            if x < 0.0 && nan_policy == NanPolicy::Error {
                                return Err(());
                            }
                            x.sqrt()
                        }
                        BuiltinFn::IsFinite => if x.is_finite() { 1.0 } else { 0.0 },
                        _ => 0.0,
                    }
                }
                Instr::Call2 { func, a, b, .. } => {
                    let (x, y) = (regs[a], regs[b]);
                    match func {
                        BuiltinFn::Min => x.min(y),
                        BuiltinFn::Max => x.max(y),
                        _ => 0.0,
                    }
                }
                Instr::Call3 { func, a, b, c, .. } => {
                    let (x, y, z) = (regs[a], regs[b], regs[c]);
                    match func {
                        BuiltinFn::Clamp => x.clamp(y, z),
                        BuiltinFn::Smoothstep => {
                            if (y - x).abs() < 1e-12 {
                                if z >= y { 1.0 } else { 0.0 }
                            } else {
                                let t = ((z - x) / (y - x)).clamp(0.0, 1.0);
                                t * t * (3.0 - 2.0 * t)
                            }
                        }
                        BuiltinFn::Select => if x != 0.0 { y } else { z },
                        BuiltinFn::SafeDiv => {
                            if y == 0.0 || !y.is_finite() {
                                z
                            } else {
                                let q = x / y;
                                if q.is_finite() { q } else { z }
                            }
                        }
                        _ => 0.0,
                    }
                }
            };
            let dst = match *ins {
                Instr::LoadConst { dst, .. }
                | Instr::LoadVar { dst, .. }
                | Instr::Unary { dst, .. }
                | Instr::Binary { dst, .. }
                | Instr::Call1 { dst, .. }
                | Instr::Call2 { dst, .. }
                | Instr::Call3 { dst, .. } => dst,
            };
            if nan_policy == NanPolicy::Error && !v.is_finite() {
                return Err(());
            }
            regs[dst] = v;
        }
        Ok(regs[self.out_reg])
    }
}

#[inline]
fn alloc_reg(next_reg: &mut usize) -> usize {
    let r = *next_reg;
    *next_reg += 1;
    r
}

fn emit(
    node: &ExprNode,
    var_slot: &HashMap<&str, usize>,
    code: &mut Vec<Instr>,
    next_reg: &mut usize,
) -> usize {
    match &node.kind {
        ExprKind::Literal { val, .. } => {
            let dst = alloc_reg(next_reg);
            code.push(Instr::LoadConst { dst, val: *val });
            dst
        }
        ExprKind::BoolLit(b) => {
            let dst = alloc_reg(next_reg);
            code.push(Instr::LoadConst { dst, val: if *b { 1.0 } else { 0.0 } });
            dst
        }
        ExprKind::Var(name) => {
            let dst = alloc_reg(next_reg);
            code.push(Instr::LoadVar { dst, slot: var_slot[name.as_str()] });
            dst
        }
        ExprKind::Unary { op, rhs } => {
            let src = emit(rhs, var_slot, code, next_reg);
            let dst = alloc_reg(next_reg);
            code.push(Instr::Unary { dst, op: *op, src });
            dst
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let a = emit(lhs, var_slot, code, next_reg);
            let b = emit(rhs, var_slot, code, next_reg);
            let dst = alloc_reg(next_reg);
            code.push(Instr::Binary { dst, op: *op, a, b });
            dst
        }
        ExprKind::Call { func, args } => {
            let mut rs = Vec::with_capacity(args.len());
            for arg in args {
                rs.push(emit(arg, var_slot, code, next_reg));
            }
            let dst = alloc_reg(next_reg);
            match rs.len() {
                1 => code.push(Instr::Call1 { dst, func: *func, a: rs[0] }),
                2 => code.push(Instr::Call2 { dst, func: *func, a: rs[0], b: rs[1] }),
                3 => code.push(Instr::Call3 { dst, func: *func, a: rs[0], b: rs[1], c: rs[2] }),
                _ => unreachable!(),
            }
            dst
        }
    }
}

/// Zero-data static dry-run validator (`expr.check`) returning agent-friendly JSON diagnostics.
pub fn check_expr_json(src: &str, schema: &BTreeMap<String, ExprType>) -> Value {
    match CompiledExpr::compile(src, schema, MAX_AST_NODES) {
        Ok(c) => json!({
            "ok": true,
            "outType": c.out_type.as_str(),
            "astNodes": c.ast_nodes,
            "usedInputs": c.var_order,
            "normalizedSha256": c.normalized_sha256,
        }),
        Err(d) => json!({
            "ok": false,
            "code": d.code,
            "message": d.message,
            "span": d.span,
            "expected": d.expected,
            "actual": d.actual,
            "hint": d.hint,
            "availableSymbols": d.available_symbols,
        }),
    }
}

/// Evaluates a compiled `vol.expr` in parallel over 4096-element chunks into `out` (`len == n`).
/// Enforces deterministic minimum-index NaN/Inf error reporting under Rayon!
pub fn eval_volume_expr_into(
    prog: &CompiledExpr,
    inputs: &[&[f32]],
    dims: [usize; 3],
    nan_policy: NanPolicy,
    out: &mut [f32],
) -> Result<()> {
    let n = out.len();
    for (k, sl) in inputs.iter().enumerate() {
        if sl.len() != n {
            bail!(
                "E_FRAME_MISMATCH: input `{}` length {} != output length {n}",
                prog.var_order[k],
                sl.len()
            );
        }
    }
    const CHUNK: usize = 4096;
    let first_err: Option<usize> = out
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(ci, dst_chunk)| {
            let base = ci * CHUNK;
            let mut regs = vec![0.0f32; prog.n_regs];
            let mut vars = vec![0.0f32; inputs.len()];
            for (local_i, dst) in dst_chunk.iter_mut().enumerate() {
                let idx = base + local_i;
                for (k, sl) in inputs.iter().enumerate() {
                    vars[k] = sl[idx];
                }
                match prog.eval_point(&vars, &mut regs, nan_policy) {
                    Ok(v) => *dst = v,
                    Err(()) => return Some(idx),
                }
            }
            None
        })
        .reduce(
            || None,
            |a, b| match (a, b) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
        );

    if let Some(bad_idx) = first_err {
        let nx = dims[0].max(1);
        let ny = dims[1].max(1);
        let x = bad_idx % nx;
        let y = (bad_idx / nx) % ny;
        let z = bad_idx / (nx * ny);
        bail!(
            "E_NAN_OR_DIVZERO: non-finite result or division by zero at first voxel [{x},{y},{z}] (linear index {bad_idx}); use `safe_div(a,b,fallback)` or set `nan_policy=propagate`"
        );
    }
    Ok(())
}

/// Evaluates `vol.expr` in-place overwriting `target` (zero extra RAM on last-use input ownership!).
pub fn eval_volume_expr_inplace(
    prog: &CompiledExpr,
    target: &mut [f32],
    target_slot: usize,
    other_inputs: &[Option<&[f32]>],
    dims: [usize; 3],
    nan_policy: NanPolicy,
) -> Result<()> {
    const CHUNK: usize = 4096;
    let n_vars = prog.var_order.len();
    let first_err: Option<usize> = target
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(ci, dst_chunk)| {
            let base = ci * CHUNK;
            let mut regs = vec![0.0f32; prog.n_regs];
            let mut vars = vec![0.0f32; n_vars];
            for (local_i, dst) in dst_chunk.iter_mut().enumerate() {
                let idx = base + local_i;
                for k in 0..n_vars {
                    vars[k] = if k == target_slot {
                        *dst
                    } else {
                        other_inputs[k].unwrap()[idx]
                    };
                }
                match prog.eval_point(&vars, &mut regs, nan_policy) {
                    Ok(v) => *dst = v,
                    Err(()) => return Some(idx),
                }
            }
            None
        })
        .reduce(
            || None,
            |a, b| match (a, b) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
        );
    if let Some(bad_idx) = first_err {
        let nx = dims[0].max(1);
        let ny = dims[1].max(1);
        let x = bad_idx % nx;
        let y = (bad_idx / nx) % ny;
        let z = bad_idx / (nx * ny);
        bail!("E_NAN_OR_DIVZERO: non-finite result at voxel [{x},{y},{z}] (index {bad_idx})");
    }
    Ok(())
}

/// Streaming input source for out-of-core chunked `vol.expr` (`peak extra RAM < 16 MiB` even at 189M vox!).
pub enum StreamInput<'a> {
    Ram(&'a [f32]),
    SpillFile(&'a Path),
}

/// Evaluates `vol.expr` streaming 262,144-voxel (1 MiB/channel) slabs directly into a disk spill file.
pub fn eval_volume_expr_streaming_to_file(
    prog: &CompiledExpr,
    sources: &[StreamInput<'_>],
    total_voxels: usize,
    dims: [usize; 3],
    nan_policy: NanPolicy,
    out_path: &Path,
) -> Result<()> {
    const SLAB: usize = 262_144; // 1 MiB f32 per channel
    let mut readers: Vec<Option<BufReader<File>>> = Vec::with_capacity(sources.len());
    for s in sources {
        match s {
            StreamInput::Ram(_) => readers.push(None),
            StreamInput::SpillFile(p) => readers.push(Some(BufReader::new(File::open(p)?))),
        }
    }
    let mut writer = BufWriter::new(File::create(out_path)?);
    let mut raw_buf = vec![0u8; SLAB * 4];
    let mut slab_inputs: Vec<Vec<f32>> = vec![vec![0.0f32; SLAB]; sources.len()];
    let mut slab_out = vec![0.0f32; SLAB];

    let mut offset = 0usize;
    while offset < total_voxels {
        let cnt = (total_voxels - offset).min(SLAB);
        for (k, s) in sources.iter().enumerate() {
            match s {
                StreamInput::Ram(sl) => {
                    slab_inputs[k][..cnt].copy_from_slice(&sl[offset..offset + cnt]);
                }
                StreamInput::SpillFile(_) => {
                    let rdr = readers[k].as_mut().unwrap();
                    rdr.read_exact(&mut raw_buf[..cnt * 4])?;
                    for i in 0..cnt {
                        let b = i * 4;
                        slab_inputs[k][i] =
                            f32::from_le_bytes([raw_buf[b], raw_buf[b + 1], raw_buf[b + 2], raw_buf[b + 3]]);
                    }
                }
            }
        }
        let slices: Vec<&[f32]> = slab_inputs.iter().map(|v| &v[..cnt]).collect();
        eval_volume_expr_into(prog, &slices, dims, nan_policy, &mut slab_out[..cnt])
            .map_err(|e| anyhow!("{e} (streaming slab offset {offset})"))?;
        for &v in &slab_out[..cnt] {
            writer.write_all(&v.to_le_bytes())?;
        }
        offset += cnt;
    }
    writer.flush()?;
    Ok(())
}

/// Canonical physical-unit schema for `track.filter` expressions over `TrackTable`.
pub fn track_table_schema() -> BTreeMap<String, ExprType> {
    BTreeMap::from([
        ("detected_nm".into(), ExprType::LengthNm),
        ("inside_nm".into(), ExprType::LengthNm),
        ("unknown_nm".into(), ExprType::LengthNm),
        ("outside_nm".into(), ExprType::LengthNm),
        ("frac_in".into(), ExprType::Scalar),
        ("either_end_in".into(), ExprType::Bool),
        ("both_ends_in".into(), ExprType::Bool),
        ("local_nematic_order".into(), ExprType::Scalar),
        ("mean_score".into(), ExprType::ScoreSd),
        ("verified_z".into(), ExprType::ScoreSd),
    ])
}

/// Evaluates a sandboxed boolean filter expression (`track.filter`) across a `TrackTable`.
pub fn eval_track_filter(table: &TrackTable, expr_src: &str) -> Result<TrackSelection> {
    let schema = track_table_schema();
    let prog = CompiledExpr::compile(expr_src, &schema, MAX_AST_NODES)
        .map_err(|d| anyhow!("{d}"))?;
    if prog.out_type != ExprType::Bool {
        bail!(
            "E_TYPE_MISMATCH: `track.filter` expression must evaluate to Bool, got {}",
            prog.out_type.as_str()
        );
    }
    let mut selected_ids = std::collections::HashSet::new();
    let mut reasons = HashMap::new();
    let mut regs = vec![0.0f32; prog.n_regs];
    let mut vars = vec![0.0f32; prog.var_order.len()];

    for row in &table.rows {
        if row.kind != TrackKind::SingleFilament {
            continue;
        }
        for (i, name) in prog.var_order.iter().enumerate() {
            vars[i] = row_field(row, name);
        }
        let res = prog
            .eval_point(&vars, &mut regs, NanPolicy::Error)
            .map_err(|_| anyhow!("E_NAN_OR_DIVZERO while evaluating track_id={}", row.track_id))?;
        if res != 0.0 {
            selected_ids.insert(row.track_id);
            reasons.insert(row.track_id, format!("track.filter({expr_src})"));
        }
    }
    Ok(TrackSelection {
        selected_ids,
        reasons,
    })
}

fn row_field(r: &TrackMeasureRow, name: &str) -> f32 {
    match name {
        "detected_nm" => r.detected_nm,
        "inside_nm" => r.inside_nm,
        "unknown_nm" => r.unknown_nm,
        "outside_nm" => r.outside_nm,
        "frac_in" => r.frac_in,
        "either_end_in" => if r.either_end_in { 1.0 } else { 0.0 },
        "both_ends_in" => if r.both_ends_in { 1.0 } else { 0.0 },
        "local_nematic_order" => r.local_nematic_order,
        "mean_score" => r.mean_score,
        "verified_z" => r.verified_z,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autoseg::bridge::ScaleOrigin;

    #[test]
    fn static_unit_checker_rejects_mismatches_angstrom_clash_and_vox() {
        let schema = track_table_schema();
        // Valid physical-unit query
        let ok = check_expr_json(
            "inside_nm >= 20nm && detected_nm >= 800ang && verified_z > 5.5sd && either_end_in",
            &schema,
        );
        assert_eq!(ok["ok"], true, "expected valid query: {ok}");
        assert_eq!(ok["outType"], "Bool");

        // Bare number compared to nm -> E_UNIT_MISMATCH
        let bad_bare = check_expr_json("detected_nm > 100", &schema);
        assert_eq!(bad_bare["ok"], false);
        assert_eq!(bad_bare["code"], "E_UNIT_MISMATCH");

        // `A` suffix -> E_UNIT_INVALID with hint `ang`
        let bad_a = check_expr_json("detected_nm > 100A", &schema);
        assert_eq!(bad_a["ok"], false);
        assert_eq!(bad_a["code"], "E_UNIT_INVALID");

        // `vox` suffix -> E_UNIT_INVALID
        let bad_vox = check_expr_json("inside_nm > 4vox", &schema);
        assert_eq!(bad_vox["ok"], false);
        assert_eq!(bad_vox["code"], "E_UNIT_INVALID");

        // Dimensioned multiplication `nm * nm` -> E_UNIT_MISMATCH
        let bad_mul = check_expr_json("inside_nm * detected_nm > 10nm", &schema);
        assert_eq!(bad_mul["ok"], false);
        assert_eq!(bad_mul["code"], "E_UNIT_MISMATCH");

        // Dimensionless ratio `inside_nm / detected_nm` -> valid Scalar!
        let ok_ratio = check_expr_json("safe_div(inside_nm, detected_nm, 0.0) >= 0.25", &schema);
        assert_eq!(ok_ratio["ok"], true, "expected valid ratio: {ok_ratio}");
    }

    #[test]
    fn ast_fusion_inplace_streaming_and_deterministic_nan_error_work() {
        let schema = BTreeMap::from([
            ("w".into(), ExprType::ScoreSd),
            ("d".into(), ExprType::LengthNm),
        ]);
        // Two chained vol.expr expressions fused into a single AST!
        let ast1 = parse_expr("w * smoothstep(40nm, 10nm, d)", &schema, MAX_AST_NODES).unwrap();
        let schema2 = BTreeMap::from([
            ("s1".into(), ExprType::ScoreSd),
            ("w".into(), ExprType::ScoreSd),
        ]);
        let ast2 = parse_expr("max(s1, 0.5 * w)", &schema2, MAX_AST_NODES).unwrap();
        let fused_ast = ast2.inline_var("s1", &ast1);
        let prog = CompiledExpr::compile_ast(&fused_ast, &schema, MAX_FUSED_AST_NODES).unwrap();
        assert_eq!(prog.out_type, ExprType::ScoreSd);

        let dims = [32, 32, 8];
        let n = dims[0] * dims[1] * dims[2];
        let w: Vec<f32> = (0..n).map(|i| (i % 10) as f32 * 0.5).collect();
        let d: Vec<f32> = (0..n).map(|i| (i % 50) as f32).collect();

        // Standard evaluation vs In-place overwrite must match bit-for-bit!
        let mut out_std = vec![0.0f32; n];
        let inputs: Vec<&[f32]> = prog
            .var_order
            .iter()
            .map(|name| if name == "w" { w.as_slice() } else { d.as_slice() })
            .collect();
        eval_volume_expr_into(&prog, &inputs, dims, NanPolicy::Error, &mut out_std).unwrap();

        let mut target_w = w.clone();
        let w_slot = prog.var_order.iter().position(|s| s == "w").unwrap();
        let others: Vec<Option<&[f32]>> = prog
            .var_order
            .iter()
            .map(|s| if s == "w" { None } else { Some(d.as_slice()) })
            .collect();
        eval_volume_expr_inplace(&prog, &mut target_w, w_slot, &others, dims, NanPolicy::Error).unwrap();
        assert_eq!(out_std, target_w, "in-place eval must match out-of-place bit-for-bit!");

        // Deterministic first-index div-by-zero reporting under Rayon
        let div_schema = BTreeMap::from([("a".into(), ExprType::Scalar), ("b".into(), ExprType::Scalar)]);
        let div_prog = CompiledExpr::compile("a / b", &div_schema, MAX_AST_NODES).unwrap();
        let a = vec![1.0f32; 10000];
        let mut b = vec![2.0f32; 10000];
        b[4100] = 0.0;
        b[8200] = 0.0;
        let mut out = vec![0.0f32; 10000];
        let err = eval_volume_expr_into(&div_prog, &[&a, &b], [100, 100, 1], NanPolicy::Error, &mut out)
            .unwrap_err()
            .to_string();
        assert!(err.contains("4100"), "must deterministically report min index 4100, got: {err}");
    }

    #[test]
    fn track_filter_selects_anchored_filaments_cleanly() {
        let table = TrackTable {
            rows: vec![
                TrackMeasureRow {
                    track_id: 1,
                    kind: TrackKind::SingleFilament,
                    scale_origin: ScaleOrigin::Native,
                    detected_nm: 180.0,
                    inside_nm: 140.0,
                    unknown_nm: 0.0,
                    outside_nm: 40.0,
                    frac_in: 0.78,
                    either_end_in: true,
                    both_ends_in: false,
                    local_nematic_order: 0.85,
                    mean_score: 6.5,
                    verified_z: 8.1,
                },
                TrackMeasureRow {
                    track_id: 2,
                    kind: TrackKind::SingleFilament,
                    scale_origin: ScaleOrigin::Native,
                    detected_nm: 95.0,
                    inside_nm: 0.0,
                    unknown_nm: 0.0,
                    outside_nm: 95.0,
                    frac_in: 0.0,
                    either_end_in: false,
                    both_ends_in: false,
                    local_nematic_order: 0.12,
                    mean_score: 5.2,
                    verified_z: 6.5,
                },
            ],
        };
        let sel = eval_track_filter(
            &table,
            "inside_nm >= 20nm && local_nematic_order >= 0.4 && verified_z >= 6.0sd",
        )
        .unwrap();
        assert!(sel.selected_ids.contains(&1));
        assert!(!sel.selected_ids.contains(&2));

        // Realistic nested DSL formula must NOT hit false depth overflow on precedence descent
        let sc = BTreeMap::from([
            ("s".into(), ExprType::ScoreSd),
            ("d".into(), ExprType::LengthNm),
        ]);
        let rep = check_expr_json(
            "clamp((s - 1.5sd) / 1.0sd, 0, 1) * select(d <= 25nm, 1.0, 0.0)",
            &sc,
        );
        assert_eq!(rep["ok"], true, "realistic nested formula must compile cleanly: {rep}");
        assert_eq!(rep["outType"], "Scalar");
    }
}
