#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Rust,
    Blood,
}

impl Language {
    pub fn as_str(&self) -> &'static str {
        match self {
            Language::Rust => "rust",
            Language::Blood => "blood",
        }
    }

    pub fn extension(&self) -> &'static str {
        match self {
            Language::Rust => "rs",
            Language::Blood => "blood",
        }
    }

    pub fn from_path(path: &std::path::Path) -> Self {
        match path.extension().and_then(|e| e.to_str()) {
            Some("blood") => Language::Blood,
            _ => Language::Rust,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Forge,
    Llvm,
    Blood,
}

impl Backend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Backend::Forge => "forge",
            Backend::Llvm => "llvm",
            Backend::Blood => "blood",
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

const BANNED_TOKENS: [&[u8]; 16] = [
    b"SystemTime::now",
    b"Instant::now",
    b"rand::thread_rng",
    b"std::fs",
    b"std::net",
    b"std::process",
    b"std::env",
    b"std::os",
    b"std::thread::sleep",
    b"include_bytes!",
    b"include_str!",
    b"std.sys.Fs",
    b"std.sys.Env",
    b"std.sys.Net",
    b"std.sys.Process",
    b"std.sys.Clock",
];

const fn build_first_byte_mask() -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut idx = 0usize;
    while idx < BANNED_TOKENS.len() {
        let first = BANNED_TOKENS[idx][0] as usize;
        table[first] |= 1u16 << idx;
        idx += 1;
    }
    table
}

const FIRST_BYTE_MASK: [u16; 256] = build_first_byte_mask();

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Single-pass lexer-aware scanner that skips line comments, nested block comments,
/// raw/regular string literals, and character literals (without confusing Rust lifetimes),
/// then checks `unsafe`/`extern` keywords and all banned Rust/Blood tokens via a compile-time
/// `[u16; 256]` first-byte bitmask dispatch table.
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

        // 1. Line comment: // ... \n
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // 2. Nested block comment: /* ... */
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < n && depth > 0 {
                if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // 3. Rust raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
        if lang == Language::Rust && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let r_end = if b == b'r' {
                Some(i + 1)
            } else if (b == b'b' || b == b'c') && i + 1 < n && bytes[i + 1] == b'r' {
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
                        if bytes[i] == b'"' {
                            let mut h = 0usize;
                            while h < hashes && i + 1 + h < n && bytes[i + 1 + h] == b'#' {
                                h += 1;
                            }
                            if h == hashes {
                                i += 1 + hashes;
                                break;
                            }
                        }
                        i += 1;
                    }
                    continue;
                }
            }
        }

        // 4. Regular string literals: "..."
        if b == b'"' {
            i += 1;
            while i < n {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(n);
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // 5. Character / byte literals without misparsing Rust lifetimes ('a, 'static)
        if b == b'\'' {
            if i + 1 < n && bytes[i + 1] == b'\\' {
                let limit = (i + 16).min(n);
                let mut j = i + 2;
                if j < limit {
                    j += 1; // skip escaped char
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

        // 6. Keyword checks in active code (outside comments & literals)
        let prev_is_ident = i > 0 && is_ident_byte(bytes[i - 1]);
        if !prev_is_ident {
            if lang == Language::Rust
                && !allow_unsafe_rust
                && b == b'u'
                && bytes[i..].starts_with(b"unsafe")
                && bytes.get(i + 6).is_none_or(|&next| !is_ident_byte(next))
            {
                return Err("unsafe code forbidden by strict contract".into());
            }

            if (lang == Language::Blood || !allow_unsafe_rust)
                && b == b'e'
                && bytes[i..].starts_with(b"extern")
                && bytes.get(i + 6).is_none_or(|&next| !is_ident_byte(next))
            {
                return Err("non-deterministic or ambient I/O token forbidden: extern".into());
            }

            let mut mask = FIRST_BYTE_MASK[b as usize];
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let tok = BANNED_TOKENS[idx];
                if bytes[i..].starts_with(tok)
                    && bytes
                        .get(i + tok.len())
                        .is_none_or(|&next| !is_ident_byte(next))
                {
                    let tok_str = std::str::from_utf8(tok).unwrap_or("banned_token");
                    return Err(format!(
                        "non-deterministic or ambient I/O token forbidden: {tok_str}"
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
    match (c.language, c.backend) {
        (Language::Rust, Backend::Blood) | (Language::Blood, Backend::Forge | Backend::Llvm) => {
            return Err(ContractError::Violation(
                c.id.clone(),
                format!(
                    "incompatible language/backend pair: {:?}/{:?}",
                    c.language, c.backend
                ),
            ));
        }
        _ => {}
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

    if let Err(reason) = scan_source_for_violations(&c.source_code, c.language, allow_unsafe_rust) {
        return Err(ContractError::Violation(c.id.clone(), reason));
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

/// Raw UTF-8 byte brace balancer (ASCII structural bytes `< 0x80` never occur inside
/// multi-byte UTF-8 sequences, avoiding per-char decoding overhead).
fn find_balanced_json_object(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (rel_idx, &b) in bytes[start..].iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&s[start..=start + rel_idx]);
                }
            }
            _ => {}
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
