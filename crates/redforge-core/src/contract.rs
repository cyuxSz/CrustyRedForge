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
    if c.language == Language::Rust && !allow_unsafe_rust {
        let has_unsafe = c.source_code.contains("unsafe ")
            || c.source_code.contains("unsafe{")
            || c.source_code.contains("unsafe\n");
        if has_unsafe {
            return Err(ContractError::Violation(
                c.id.clone(),
                "unsafe code forbidden by strict contract".into(),
            ));
        }
    }

    let banned_tokens = [
        "SystemTime::now",
        "Instant::now",
        "rand::thread_rng",
        "std::fs::write",
        "std::fs::File",
        "std::net::",
        "std::process::Command",
        "std::env::",
        "include_bytes!",
    ];
    for tok in banned_tokens {
        if c.source_code.contains(tok) {
            return Err(ContractError::Violation(
                c.id.clone(),
                format!("non-deterministic or ambient I/O token forbidden: {tok}"),
            ));
        }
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

fn find_balanced_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (rel_idx, ch) in s[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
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
}
