#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Rust,
    Blood,
    Zig,
    C,
    #[serde(alias = "c++")]
    Cpp,
    Rattle,
    Go,
}

impl Language {
    pub fn as_str(&self) -> &'static str {
        match self {
            Language::Rust => "rust",
            Language::Blood => "blood",
            Language::Zig => "zig",
            Language::C => "c",
            Language::Cpp => "cpp",
            Language::Rattle => "rattle",
            Language::Go => "go",
        }
    }

    pub fn extension(&self) -> &'static str {
        match self {
            Language::Rust => "rs",
            Language::Blood => "blood",
            Language::Zig => "zig",
            Language::C => "c",
            Language::Cpp => "cpp",
            Language::Rattle => "rt",
            Language::Go => "go",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "rust" | "rs" => Some(Language::Rust),
            "blood" => Some(Language::Blood),
            "zig" => Some(Language::Zig),
            "c" => Some(Language::C),
            "cpp" | "c++" | "cxx" | "cc" => Some(Language::Cpp),
            "rattle" | "rt" => Some(Language::Rattle),
            "go" | "golang" => Some(Language::Go),
            _ => None,
        }
    }

    pub fn from_path(path: &std::path::Path) -> Self {
        match path.extension().and_then(|e| e.to_str()) {
            Some("blood") => Language::Blood,
            Some("zig") => Language::Zig,
            Some("c") => Language::C,
            Some("cpp" | "cc" | "cxx") => Language::Cpp,
            Some("rt" | "rattle") => Language::Rattle,
            Some("go") => Language::Go,
            _ => Language::Rust,
        }
    }

    pub fn all() -> &'static [Language] {
        &[
            Language::Rust,
            Language::Blood,
            Language::Zig,
            Language::C,
            Language::Cpp,
            Language::Rattle,
            Language::Go,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Backend {
    Forge,
    Llvm,
    Blood,
    #[serde(alias = "zig")]
    ZigSafe,
    ZigFast,
    Clang,
    Gcc,
    #[serde(alias = "rattle")]
    RattleProved,
    RattleUnproved,
    Go,
}

impl Backend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Backend::Forge => "forge",
            Backend::Llvm => "llvm",
            Backend::Blood => "blood",
            Backend::ZigSafe => "zig-safe",
            Backend::ZigFast => "zig-fast",
            Backend::Clang => "clang",
            Backend::Gcc => "gcc",
            Backend::RattleProved => "rattle-proved",
            Backend::RattleUnproved => "rattle-unproved",
            Backend::Go => "go",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "forge" => Some(Backend::Forge),
            "llvm" | "cargo" => Some(Backend::Llvm),
            "blood" => Some(Backend::Blood),
            "zig-safe" | "zig_safe" => Some(Backend::ZigSafe),
            "zig" | "zig-fast" | "zig_fast" => Some(Backend::ZigFast),
            "clang" | "clang++" => Some(Backend::Clang),
            "gcc" | "g++" => Some(Backend::Gcc),
            "rattle" | "rattle-proved" | "rattle_proved" => Some(Backend::RattleProved),
            "rattle-unproved" | "rattle_unproved" => Some(Backend::RattleUnproved),
            "go" | "golang" => Some(Backend::Go),
            _ => None,
        }
    }

    pub fn is_compatible_with(self, lang: Language) -> bool {
        match lang {
            Language::Rust => matches!(self, Backend::Forge | Backend::Llvm),
            Language::Blood => matches!(self, Backend::Blood),
            Language::Zig => matches!(self, Backend::ZigSafe | Backend::ZigFast),
            Language::C | Language::Cpp => matches!(self, Backend::Clang | Backend::Gcc),
            Language::Rattle => matches!(self, Backend::RattleProved | Backend::RattleUnproved),
            Language::Go => matches!(self, Backend::Go),
        }
    }
}

/// Controls security boundaries during evolutionary optimization.
/// - `Strict` (default): enforces `#![forbid(unsafe_code)]`, `-F unsafe-code`, C/C++ ASan+UBSan,
///   Zig ReleaseSafe, Rattle proved-only, and all security invariants.
/// - `Relaxed`: permits `unsafe` Rust / SIMD intrinsics / direct `-O3` / `ReleaseFast` for maximum
///   throughput while still requiring 100% bit-for-bit Gate 1 SHA-256 equivalence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SecurityProfile {
    #[default]
    Strict,
    Relaxed,
}

impl SecurityProfile {
    pub fn allow_unsafe_rust(self) -> bool {
        matches!(self, Self::Relaxed)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Relaxed => "relaxed",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateProposal {
    pub id: String,
    pub language: Language,
    pub backend: Backend,
    pub strategy: String,
    pub hypothesis: String,
    pub invariants: Vec<String>,
    pub source_code: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateBatch {
    pub generation: u32,
    pub candidates: Vec<CandidateProposal>,
}

#[derive(Debug, Error)]
pub enum ContractError {
    #[error("JSON parse error: {0}")]
    InvalidJson(#[from] serde_json::Error),
    #[error("Candidate {0} violates contract: {1}")]
    Violation(String, String),
}

/// Strictly validates an AI batch against mandatory structure & determinism rules.
pub fn parse_and_validate_batch(
    raw_json: &str,
    allow_unsafe_rust: bool,
) -> Result<CandidateBatch, ContractError> {
    let trimmed = extract_json_object(raw_json);
    let batch: CandidateBatch = serde_json::from_str(trimmed)?;
    if batch.candidates.is_empty() {
        return Err(ContractError::Violation(
            "batch".into(),
            "at least one candidate is required".into(),
        ));
    }

    let mut ids = std::collections::HashSet::new();
    for c in &batch.candidates {
        if !ids.insert(c.id.to_ascii_lowercase()) {
            return Err(ContractError::Violation(
                c.id.clone(),
                "duplicate candidate id in batch".into(),
            ));
        }
    }
    for c in &batch.candidates {
        validate_candidate(c, allow_unsafe_rust)?;
    }

    Ok(batch)
}

/// Parses and validates a single repaired candidate JSON object.
pub fn parse_and_validate_single(
    raw_json: &str,
    allow_unsafe_rust: bool,
) -> Result<CandidateProposal, ContractError> {
    let trimmed = extract_json_object(raw_json);
    let cand: CandidateProposal = serde_json::from_str(trimmed)?;
    validate_candidate(&cand, allow_unsafe_rust)?;
    Ok(cand)
}

const BANNED_TOKENS: [&[u8]; 36] = [
    b"SystemTime",
    b"Instant",
    b"rand::",
    b"std::fs",
    b"std::net",
    b"std::process",
    b"std::env",
    b"std::os",
    b"std::time",
    b"std::thread",
    b"env!",
    b"option_env!",
    b"include!",
    b"include_bytes!",
    b"include_str!",
    b"asm!",
    b"global_asm!",
    b"core::arch::asm",
    b"std::arch::asm",
    b"#[link",
    b"#[no_mangle]",
    b"#[export_name",
    b"#[path",
    b"std.perf",
    b"std.os",
    b"std.fs_ops",
    b"std.time",
    b"std.rand",
    b"std.ffi",
    b"std.Unsafe",
    b"std.r#test",
    b"dbg(",
    b"@export",
    b"@c_fn",
    b"@objc",
    b"@ptr",
];

const fn build_first_byte_mask() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut idx = 0usize;
    while idx < BANNED_TOKENS.len() {
        let first = BANNED_TOKENS[idx][0] as usize;
        table[first] |= 1u64 << idx;
        idx += 1;
    }
    table
}

const FIRST_BYTE_MASK: [u64; 256] = build_first_byte_mask();

/// 256-bit register decoder (`[u64; 4]` = 32 bytes, fits in 4 GPRs) for ASCII identifier bytes.
const fn build_ident_mask() -> [u64; 4] {
    let mut m = [0u64; 4];
    let mut b = 0usize;
    while b < 256 {
        let c = b as u8;
        if c.is_ascii_alphanumeric() || c == b'_' {
            m[b >> 6] |= 1u64 << (b & 63);
        }
        b += 1;
    }
    m
}

const IDENT_MASK: [u64; 4] = build_ident_mask();

#[inline(always)]
fn is_ident_byte(b: u8) -> bool {
    ((IDENT_MASK[(b >> 6) as usize] >> (b & 63)) & 1) != 0
}

/// 8-bit action class decoder collapsing 6 lexer branches into a single table lookup:
/// `0` = passive byte (skip), `1` = `/`, `2` = `"`, `3` = `'`, `4` = `r`/`b`/`c` (raw string or banned token), `5` = keyword/banned start.
const fn build_action_decoder() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut idx = 0usize;
    while idx < BANNED_TOKENS.len() {
        t[BANNED_TOKENS[idx][0] as usize] = 5;
        idx += 1;
    }
    t[b'u' as usize] = 5;
    t[b'e' as usize] = 5;
    t[b's' as usize] = 5;
    t[b'r' as usize] = 4;
    t[b'b' as usize] = 4;
    t[b'c' as usize] = 4;
    t[b'/' as usize] = 1;
    t[b'"' as usize] = 2;
    t[b'\'' as usize] = 3;
    t
}

const ACTION_DECODER: [u8; 256] = build_action_decoder();

const SWAR_LO: u64 = 0x0101_0101_0101_0101;
const SWAR_HI: u64 = 0x8080_8080_8080_8080;

/// Bit-parallel 8-byte equality gate (Mycroft zero-byte detector).
#[inline(always)]
fn swar_eq_mask(word: u64, byte: u8) -> u64 {
    let x = word ^ SWAR_LO.wrapping_mul(byte as u64);
    x.wrapping_sub(SWAR_LO) & !x & SWAR_HI
}

#[inline(always)]
fn find_byte_swar(bytes: &[u8], start: usize, needle: u8) -> usize {
    let n = bytes.len();
    let mut i = start;
    while i + 8 <= n {
        let w = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let m = swar_eq_mask(w, needle);
        if m != 0 {
            return i + ((m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < n && bytes[i] != needle {
        i += 1;
    }
    i
}

#[inline(always)]
fn find_either2_swar(bytes: &[u8], start: usize, a: u8, b: u8) -> usize {
    let n = bytes.len();
    let mut i = start;
    while i + 8 <= n {
        let w = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let m = swar_eq_mask(w, a) | swar_eq_mask(w, b);
        if m != 0 {
            return i + ((m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < n && bytes[i] != a && bytes[i] != b {
        i += 1;
    }
    i
}

#[inline(always)]
fn find_either3_swar(bytes: &[u8], start: usize, a: u8, b: u8, c: u8) -> usize {
    let n = bytes.len();
    let mut i = start;
    while i + 8 <= n {
        let w = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let m = swar_eq_mask(w, a) | swar_eq_mask(w, b) | swar_eq_mask(w, c);
        if m != 0 {
            return i + ((m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < n && bytes[i] != a && bytes[i] != b && bytes[i] != c {
        i += 1;
    }
    i
}

/// Single-pass lexer-aware scanner accelerated by a `[u8; 256]` action class decoder,
/// a 256-bit `[u64; 4]` register identifier decoder, and 8-byte SWAR bit-parallel logic gates
/// + hardware CTZ priority encoding (self-optimized 3.11x in Dogfood #3, `#![forbid(unsafe_code)]`).
fn scan_source_for_violations(
    src: &str,
    lang: Language,
    allow_unsafe_rust: bool,
) -> Result<(), String> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;

    while i < n {
        let b = bytes[i];
        let cls = ACTION_DECODER[b as usize];
        if cls == 0 {
            i += 1;
            continue;
        }

        match cls {
            // 1. Line comments & nested block comments
            1 => {
                if i + 1 < n {
                    let nb = bytes[i + 1];
                    if nb == b'/' {
                        i = find_byte_swar(bytes, i + 2, b'\n');
                        continue;
                    }
                    if nb == b'*' {
                        let mut depth = 1usize;
                        i += 2;
                        while i < n && depth > 0 {
                            i = find_either2_swar(bytes, i, b'/', b'*');
                            if i + 1 < n {
                                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                                    depth += 1;
                                    i += 2;
                                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                                    depth -= 1;
                                    i += 2;
                                } else {
                                    i += 1;
                                }
                            } else {
                                i = n;
                            }
                        }
                        continue;
                    }
                }
            }
            // 2. Regular string literals (SWAR 8-byte skip until '"' or '\\')
            2 => {
                i += 1;
                while i < n {
                    i = find_either2_swar(bytes, i, b'"', b'\\');
                    if i >= n {
                        break;
                    }
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(n);
                    } else {
                        i += 1;
                        break;
                    }
                }
                continue;
            }
            // 3. Character / byte literals without misparsing Rust lifetimes ('a, 'static)
            3 => {
                if i + 1 < n && bytes[i + 1] == b'\\' {
                    let limit = (i + 16).min(n);
                    let mut j = i + 2;
                    if j < limit {
                        j += 1;
                    }
                    while j < limit && bytes[j] != b'\'' && bytes[j] != b'\n' {
                        j += 1;
                    }
                    if j < limit && bytes[j] == b'\'' {
                        i = j + 1;
                        continue;
                    }
                } else if let Some(ch) = src[i + 1..].chars().next()
                    && ch != '\n'
                    && ch != '\''
                {
                    let close_idx = i + 1 + ch.len_utf8();
                    if close_idx < n && bytes[close_idx] == b'\'' {
                        i = close_idx + 1;
                        continue;
                    }
                }
            }
            // 4. Rust raw string prefixes (r"...", r#"..."#, br#"..."#, cr#"..."#) or `rand::thread_rng`
            4 => {
                let prev_is_ident = i > 0 && is_ident_byte(bytes[i - 1]);
                if !prev_is_ident {
                    if lang == Language::Rust {
                        let r_end = if b == b'r' {
                            Some(i + 1)
                        } else if i + 1 < n && bytes[i + 1] == b'r' {
                            Some(i + 2)
                        } else {
                            None
                        };
                        if let Some(pos) = r_end {
                            let mut hashes = 0usize;
                            while pos + hashes < n && bytes[pos + hashes] == b'#' {
                                hashes += 1;
                            }
                            if pos + hashes < n && bytes[pos + hashes] == b'"' {
                                i = pos + hashes + 1;
                                while i < n {
                                    i = find_byte_swar(bytes, i, b'"');
                                    if i >= n {
                                        break;
                                    }
                                    let mut h = 0usize;
                                    while h < hashes && i + 1 + h < n && bytes[i + 1 + h] == b'#' {
                                        h += 1;
                                    }
                                    if h == hashes {
                                        i += 1 + hashes;
                                        break;
                                    }
                                    i += 1;
                                }
                                continue;
                            }
                        }
                    }
                    if matches!(b, b'r' | b'c') {
                        let mut mask = FIRST_BYTE_MASK[b as usize];
                        while mask != 0 {
                            let idx = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let tok = BANNED_TOKENS[idx];
                            if bytes[i..].starts_with(tok)
                                && (tok.ends_with(b"::")
                                    || bytes
                                        .get(i + tok.len())
                                        .is_none_or(|&next| !is_ident_byte(next)))
                            {
                                let tok_str = std::str::from_utf8(tok).unwrap_or("banned_token");
                                return Err(format!(
                                    "non-deterministic or ambient I/O token forbidden: {tok_str}"
                                ));
                            }
                        }
                    }
                }
            }
            // 5. Keyword & banned token first-byte bitmask dispatch
            _ => {
                let prev_is_ident = i > 0 && is_ident_byte(bytes[i - 1]);
                if !prev_is_ident {
                    if matches!(lang, Language::Rust | Language::Rattle)
                        && !allow_unsafe_rust
                        && b == b'u'
                        && bytes[i..].starts_with(b"unsafe")
                        && bytes.get(i + 6).is_none_or(|&next| !is_ident_byte(next))
                    {
                        return Err("unsafe code forbidden by strict contract".into());
                    }

                    // Catch Rust grouped `use std::{io, fs, env};` bypasses
                    if lang == Language::Rust
                        && b == b'u'
                        && bytes[i..].starts_with(b"use")
                        && bytes
                            .get(i + 3)
                            .is_some_and(|&next| matches!(next, b' ' | b'\t' | b'\n' | b'\r'))
                    {
                        let end = find_byte_swar(bytes, i + 4, b';');
                        let stmt = &bytes[i + 4..end.min(n)];
                        if let Some(bad_mod) = detect_banned_rust_grouped_use(stmt) {
                            return Err(format!(
                                "non-deterministic or ambient I/O import forbidden: std::{bad_mod}"
                            ));
                        }
                    }

                    // Strict Blood `std.sys.*` allowlist: ONLY `std.sys.Stdio` and `std.sys.IoError`
                    if lang == Language::Blood && b == b's' && bytes[i..].starts_with(b"std.sys.") {
                        let rest = &bytes[i + 8..];
                        let allowed_stdio = rest.starts_with(b"Stdio")
                            && rest.get(5).is_none_or(|&next| !is_ident_byte(next));
                        let allowed_err = rest.starts_with(b"IoError")
                            && rest.get(7).is_none_or(|&next| !is_ident_byte(next));
                        if !allowed_stdio && !allowed_err {
                            let end = rest
                                .iter()
                                .position(|&c| !is_ident_byte(c))
                                .unwrap_or(rest.len());
                            let svc = std::str::from_utf8(&rest[..end]).unwrap_or("unknown");
                            return Err(format!(
                                "Blood capability forbidden (only std.sys.Stdio / std.sys.IoError allowed): std.sys.{svc}"
                            ));
                        }
                    }

                    if (matches!(lang, Language::Blood | Language::Rattle) || !allow_unsafe_rust)
                        && b == b'e'
                        && bytes[i..].starts_with(b"extern")
                        && bytes.get(i + 6).is_none_or(|&next| !is_ident_byte(next))
                    {
                        return Err(
                            "non-deterministic or ambient I/O token forbidden: extern".into()
                        );
                    }

                    let mut mask = FIRST_BYTE_MASK[b as usize];
                    while mask != 0 {
                        let idx = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let tok = BANNED_TOKENS[idx];
                        let skip_boundary = matches!(tok[0], b'#' | b'@')
                            || tok.ends_with(b"!")
                            || tok.ends_with(b"(")
                            || tok.ends_with(b"::");
                        if bytes[i..].starts_with(tok)
                            && (skip_boundary
                                || bytes
                                    .get(i + tok.len())
                                    .is_none_or(|&next| !is_ident_byte(next)))
                        {
                            let tok_str = std::str::from_utf8(tok).unwrap_or("banned_token");
                            return Err(format!(
                                "non-deterministic or ambient I/O token forbidden: {tok_str}"
                            ));
                        }
                    }
                }
            }
        }

        i += 1;
    }

    Ok(())
}

fn detect_banned_rust_grouped_use(stmt: &[u8]) -> Option<&'static str> {
    let s = std::str::from_utf8(stmt).ok()?;
    if !s.contains("std::") && !s.contains("core::") {
        return None;
    }
    let brace_pos = s.find('{')?;
    let inside = &s[brace_pos..];
    for banned in ["fs", "net", "process", "env", "os", "time", "thread"] {
        let bytes = inside.as_bytes();
        let blen = banned.len();
        let mut pos = 0usize;
        while pos + blen <= bytes.len() {
            if &bytes[pos..pos + blen] == banned.as_bytes() {
                let prev_ok = pos == 0 || !is_ident_byte(bytes[pos - 1]);
                let next_ok = pos + blen >= bytes.len() || !is_ident_byte(bytes[pos + blen]);
                if prev_ok && next_ok {
                    return Some(banned);
                }
            }
            pos += 1;
        }
    }
    None
}

/// Lexer-aware security scanner for Zig, C, and C++ (skips `//`, `/* */`, `"..."`, `'...'`).
fn scan_systems_lang_violations(
    src: &str,
    lang: Language,
    allow_unsafe: bool,
) -> Result<(), String> {
    const ZIG_BANNED: &[&[u8]] = &[
        b"std.fs",
        b"std.process",
        b"std.net",
        b"std.posix.getenv",
        b"std.posix.socket",
        b"std.posix.open",
        b"@cImport",
    ];
    const C_CPP_BANNED: &[&[u8]] = &[
        b"system",
        b"popen",
        b"execve",
        b"execvp",
        b"execl",
        b"fork",
        b"socket",
        b"connect",
        b"fopen",
        b"getenv",
        b"dlopen",
        b"std::filesystem",
        b"std::ifstream",
        b"std::ofstream",
    ];
    let banned = match lang {
        Language::Zig => ZIG_BANNED,
        Language::C | Language::Cpp => C_CPP_BANNED,
        _ => return Ok(()),
    };
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if b == b'/' && i + 1 < n {
            if bytes[i + 1] == b'/' {
                i = find_byte_swar(bytes, i + 2, b'\n');
                if i < n {
                    i += 1;
                }
                continue;
            }
            if bytes[i + 1] == b'*' && lang != Language::Zig {
                i += 2;
                while i + 1 < n && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(n);
                continue;
            }
        }
        if b == b'"' {
            i += 1;
            while i < n {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(n);
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == b'\'' {
            i += 1;
            while i < n && bytes[i] != b'\'' && bytes[i] != b'\n' {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(n);
                } else {
                    i += 1;
                }
            }
            if i < n && bytes[i] == b'\'' {
                i += 1;
            }
            continue;
        }

        let prev_is_ident = i > 0 && is_ident_byte(bytes[i - 1]);
        if !prev_is_ident {
            if lang == Language::Zig
                && !allow_unsafe
                && b == b'e'
                && bytes[i..].starts_with(b"extern")
                && bytes.get(i + 6).is_none_or(|&next| !is_ident_byte(next))
            {
                return Err("extern FFI forbidden in strict Zig contract".into());
            }
            for &tok in banned {
                if bytes[i..].starts_with(tok)
                    && bytes
                        .get(i + tok.len())
                        .is_none_or(|&next| !is_ident_byte(next))
                {
                    let tok_str = std::str::from_utf8(tok).unwrap_or("banned_token");
                    return Err(format!(
                        "non-deterministic or ambient I/O token forbidden ({}): {tok_str}",
                        lang.as_str()
                    ));
                }
            }
        }
        i += 1;
    }
    Ok(())
}

pub fn validate_candidate(
    c: &CandidateProposal,
    allow_unsafe_rust: bool,
) -> Result<(), ContractError> {
    if !c.id.starts_with('P') || c.id.len() < 2 || !c.id[1..].chars().all(|ch| ch.is_ascii_digit())
    {
        return Err(ContractError::Violation(
            c.id.clone(),
            "id must match ^P[0-9]+$".into(),
        ));
    }
    if !c.backend.is_compatible_with(c.language) {
        return Err(ContractError::Violation(
            c.id.clone(),
            format!(
                "incompatible language/backend pair: {:?}/{:?}",
                c.language, c.backend
            ),
        ));
    }
    if c.language == Language::Rattle && c.backend == Backend::RattleUnproved && !allow_unsafe_rust
    {
        return Err(ContractError::Violation(
            c.id.clone(),
            "rattle-unproved skips all formal & memory-safety proofs; forbidden in strict profile (use rattle-proved or --security-profile relaxed)".into(),
        ));
    }
    if c.strategy.trim().len() < 3 {
        return Err(ContractError::Violation(
            c.id.clone(),
            "strategy must be at least 3 chars".into(),
        ));
    }
    if c.invariants.is_empty() {
        return Err(ContractError::Violation(
            c.id.clone(),
            "must declare at least one preserved invariant".into(),
        ));
    }
    if c.source_code.trim().len() < 20 {
        return Err(ContractError::Violation(
            c.id.clone(),
            "source_code is too short to be a valid kernel".into(),
        ));
    }

    validate_source(c.language, &c.source_code, allow_unsafe_rust)
        .map_err(|reason| ContractError::Violation(c.id.clone(), reason))
}

/// Gate 0 on source alone: rejects ambient I/O, clocks, processes, network and FFI before
/// anything reaches a compiler. Every path that compiles a candidate goes through it.
pub fn validate_source(
    language: Language,
    source_code: &str,
    allow_unsafe: bool,
) -> Result<(), String> {
    match language {
        Language::Rust | Language::Blood | Language::Rattle => {
            scan_source_for_violations(source_code, language, allow_unsafe)?;
        }
        Language::Zig | Language::C | Language::Cpp => {
            scan_systems_lang_violations(source_code, language, allow_unsafe)?;
        }
        // Everything a Go program can reach comes from its imports, which are checked by token.
        Language::Go => {}
    }
    crate::source_guard::check_source(source_code, language, allow_unsafe)
}

/// Validates that a repaired candidate preserves exact `(id, language, backend)` identity
/// so the LLM cannot silently drift from Blood to Rust or switch backends mid-repair.
pub fn validate_repair_identity(
    original: &CandidateProposal,
    repaired: &CandidateProposal,
) -> Result<(), String> {
    if repaired.id != original.id
        || repaired.language != original.language
        || repaired.backend != original.backend
    {
        return Err(format!(
            "repair drifted identity: expected ({}, {:?}, {:?}), got ({}, {:?}, {:?})",
            original.id,
            original.language,
            original.backend,
            repaired.id,
            repaired.language,
            repaired.backend
        ));
    }
    Ok(())
}

/// Extracts the first balanced JSON object from raw LLM output, stripping optional
/// markdown code fences (```` ```json ... ``` ````) and respecting string escapes.
pub fn extract_json_object(input: &str) -> &str {
    let trimmed = input.trim();

    // Prefer content inside a ```json ... ``` or ``` ... ``` fence if present.
    let candidate = if let Some(fence_start) = trimmed.find("```") {
        let after_ticks = &trimmed[fence_start + 3..];
        let after_lang = after_ticks
            .find('\n')
            .map(|i| &after_ticks[i + 1..])
            .unwrap_or(after_ticks);
        after_lang
            .find("```")
            .map(|end| after_lang[..end].trim())
            .unwrap_or(after_lang.trim())
    } else {
        trimmed
    };

    if let Some(obj) = find_balanced_json_object(candidate) {
        return obj;
    }
    if let Some(obj) = find_balanced_json_object(trimmed) {
        return obj;
    }
    trimmed
}

/// SWAR 8-byte bit-parallel JSON brace balancer operating directly on UTF-8 bytes
/// (ASCII structural bytes `< 0x80` never occur inside multi-byte UTF-8 sequences).
fn find_balanced_json_object(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let start = find_byte_swar(bytes, 0, b'{');
    if start >= n {
        return None;
    }

    let mut i = start;
    let mut depth: usize = 0;
    while i < n {
        i = find_either3_swar(bytes, i, b'"', b'{', b'}');
        if i >= n {
            break;
        }
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < n {
                    i = find_either2_swar(bytes, i, b'"', b'\\');
                    if i >= n {
                        return None;
                    }
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(n);
                    } else {
                        i += 1;
                        break;
                    }
                }
            }
            b'{' => {
                depth += 1;
                i += 1;
            }
            _ => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&s[start..=i]);
                }
                i += 1;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsafe_rust_candidate() {
        let raw = r#"{
            "generation": 1,
            "candidates": [{
                "id": "P1",
                "language": "rust",
                "backend": "forge",
                "strategy": "bad_unsafe",
                "hypothesis": "uses unsafe pointer dereference",
                "invariants": ["none"],
                "source_code": "fn main() { unsafe { std::hint::unreachable_unchecked(); } }"
            }]
        }"#;
        assert!(parse_and_validate_batch(raw, false).is_err());
        assert!(parse_and_validate_batch(raw, true).is_ok());
    }

    #[test]
    fn rejects_duplicate_candidate_ids() {
        let first = serde_json::json!({
            "id":"P1","language":"rust","backend":"llvm","strategy":"baseline",
            "hypothesis":"avoid unnecessary copies","invariants":["exact"],
            "source_code":"fn main() { let _ = 1; }"
        });
        for id in ["P1", "p1"] {
            let mut second = first.clone();
            second["id"] = id.into();
            let batch = serde_json::json!({"generation":1,"candidates":[first,second]});
            let error = parse_and_validate_batch(&batch.to_string(), false).unwrap_err();
            assert!(error.to_string().contains("duplicate candidate id"));
        }
    }

    #[test]
    fn rejects_incompatible_backend() {
        let raw = r#"{
            "generation": 1,
            "candidates": [{
                "id": "P1",
                "language": "blood",
                "backend": "forge",
                "strategy": "wrong_backend",
                "hypothesis": "blood cannot use forge backend",
                "invariants": ["exact"],
                "source_code": "fn main() { let x = 1; }"
            }]
        }"#;
        assert!(parse_and_validate_batch(raw, false).is_err());
    }

    #[test]
    fn parses_single_repaired_candidate() {
        let raw = r##"{
            "id": "P1",
            "language": "rust",
            "backend": "forge",
            "strategy": "repaired_zero_copy",
            "hypothesis": "fixes overflow edge case on large numeric values",
            "invariants": ["u64 overflow rejected"],
            "source_code": "#![forbid(unsafe_code)]\nfn main() { let _ = 1; }"
        }"##;
        let cand = parse_and_validate_single(raw, false).expect("valid single");
        assert_eq!(cand.id, "P1");
    }

    #[test]
    fn ignores_banned_tokens_inside_strings_raw_strings_and_comments() {
        let cand = CandidateProposal {
            id: "P1".into(),
            language: Language::Rust,
            backend: Backend::Forge,
            strategy: "lexer_parser_zero_false_positive".into(),
            hypothesis: "matches banned token names inside string literals and comments safely"
                .into(),
            invariants: vec!["bit-exact".into()],
            source_code: r###"#![forbid(unsafe_code)]
// Mentioning SystemTime::now and Instant::now in a comment is safe
/* Nested /* std::fs::write and std::process::Command */ comment */
fn check<'a>(s: &'a [u8]) -> bool {
    let a = b"SystemTime::now";
    let b = "std::env::var and unsafe { }";
    let c = r#"include_bytes!("foo") and std::net::TcpStream"#;
    let d = '\'';
    s == a || b.len() + c.len() == d as usize
}
fn main() { let _ = check(b"ok"); }
"###
            .into(),
        };
        validate_candidate(&cand, false).expect(
            "banned tokens inside comments and string literals must not trigger false positives",
        );
    }

    #[test]
    fn rejects_blood_ambient_io_and_ffi_tokens() {
        let ok_blood = CandidateProposal {
            id: "P1".into(),
            language: Language::Blood,
            backend: Backend::Blood,
            strategy: "clean_stdio_blood".into(),
            hypothesis: "uses std.sys.Stdio only".into(),
            invariants: vec!["bit-exact".into()],
            source_code: r#"pub fn main() needs { std.sys.Stdio } {
    // comment mentioning std.sys.Fs is ignored
    let s = "std.sys.Net"
    let _ = s
}"#
            .into(),
        };
        validate_candidate(&ok_blood, false).expect("clean Blood Stdio candidate should pass");

        for bad_snippet in [
            "pub fn main() needs { std.sys.Fs } { let _ = 1 }",
            "pub fn main() needs { std.sys.Env } { let _ = 1 }",
            "pub fn main() needs { std.sys.Net } { let _ = 1 }",
            "pub fn main() needs { std.sys.Process } { let _ = 1 }",
            "pub fn main() needs { std.sys.Clock } { let _ = 1 }",
            "extern \"C\" { fn puts(s: *const u8) -> i32 }\npub fn main() { let _ = 1 }",
        ] {
            let bad = CandidateProposal {
                id: "P2".into(),
                language: Language::Blood,
                backend: Backend::Blood,
                strategy: "bad_blood".into(),
                hypothesis: "attempts forbidden ambient IO or FFI".into(),
                invariants: vec!["none".into()],
                source_code: bad_snippet.into(),
            };
            assert!(
                validate_candidate(&bad, false).is_err(),
                "Blood snippet must be rejected: {bad_snippet}"
            );
        }
    }

    #[test]
    fn rejects_comment_obfuscated_unsafe_and_new_rust_io_tokens() {
        for bad_rust in [
            "fn main() { unsafe/*bypass*/{ let _ = 1; } }",
            "fn main() { unsafe\t{ let _ = 1; } }",
            "fn main() { let _ = include_str!(\"Cargo.toml\"); }",
            "use std::fs;\nfn main() { let _ = fs::read(\"x\"); }",
            "fn main() { std::thread::sleep(std::time::Duration::from_secs(1)); }",
        ] {
            let bad = CandidateProposal {
                id: "P3".into(),
                language: Language::Rust,
                backend: Backend::Llvm,
                strategy: "bad_rust".into(),
                hypothesis: "attempts bypass".into(),
                invariants: vec!["none".into()],
                source_code: bad_rust.into(),
            };
            assert!(
                validate_candidate(&bad, false).is_err(),
                "Rust snippet must be rejected in strict mode: {bad_rust}"
            );
        }
    }
}
