#![forbid(unsafe_code)]

//! Where candidates come from when nobody hands them in, and what asking for them costs.
//!
//! The core never talks to a model. Whoever does implements [`Proposer`] and passes it in.

use crate::contract::{Backend, CandidateProposal, Language};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// A request to rewrite the baseline in one language.
pub struct Challenge<'a> {
    pub id: &'a str,
    pub language: Language,
    pub backend: Backend,
    pub baseline_language: Language,
    pub baseline_code: &'a str,
    pub allow_unsafe: bool,
}

/// A request to fix a candidate that did not compile or did not match the oracle.
pub struct Repair<'a> {
    pub failing: &'a CandidateProposal,
    pub attempt: u32,
    pub error_kind: &'a str,
    pub diagnostic: &'a str,
    pub counterexample_hex: Option<&'a str>,
    pub baseline_code: &'a str,
    pub allow_unsafe: bool,
}

/// Writes candidates on request and records in `tokens` what each one cost.
pub trait Proposer: Sync {
    fn rewrite(
        &self,
        challenge: &Challenge<'_>,
        tokens: &RunTokenTracker,
    ) -> Result<CandidateProposal, String>;

    fn repair(
        &self,
        repair: &Repair<'_>,
        tokens: &RunTokenTracker,
    ) -> Result<CandidateProposal, String>;
}

static TOTAL_PROMPT_TOKENS: AtomicU64 = AtomicU64::new(0);
static TOTAL_COMPLETION_TOKENS: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct LangTokenStats {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub repair_tokens: u64,
    pub calls: u32,
}

impl LangTokenStats {
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens.saturating_add(self.completion_tokens)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    #[serde(default)]
    pub repair_tokens: u64,
    #[serde(default)]
    pub per_language: BTreeMap<String, LangTokenStats>,
}

impl TokenUsage {
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens.saturating_add(self.completion_tokens)
    }
}

/// Thread-safe per-run token tracker isolated from other MCP / UI runs.
#[derive(Debug, Clone, Default)]
pub struct RunTokenTracker {
    inner: Arc<Mutex<TokenUsage>>,
}

impl RunTokenTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&self, lang_tag: &str, prompt: u64, completion: u64, is_repair: bool) {
        record_untracked(prompt, completion);
        if let Ok(mut guard) = self.inner.lock() {
            guard.prompt_tokens = guard.prompt_tokens.saturating_add(prompt);
            guard.completion_tokens = guard.completion_tokens.saturating_add(completion);
            if is_repair {
                guard.repair_tokens = guard
                    .repair_tokens
                    .saturating_add(prompt.saturating_add(completion));
            }
            let entry = guard.per_language.entry(lang_tag.to_string()).or_default();
            entry.prompt_tokens = entry.prompt_tokens.saturating_add(prompt);
            entry.completion_tokens = entry.completion_tokens.saturating_add(completion);
            if is_repair {
                entry.repair_tokens = entry
                    .repair_tokens
                    .saturating_add(prompt.saturating_add(completion));
            }
            entry.calls = entry.calls.saturating_add(1);
        }
    }

    pub fn snapshot(&self) -> TokenUsage {
        self.inner.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

/// Counts a call that belongs to no run in particular.
pub fn record_untracked(prompt: u64, completion: u64) {
    TOTAL_PROMPT_TOKENS.fetch_add(prompt, Ordering::Relaxed);
    TOTAL_COMPLETION_TOKENS.fetch_add(completion, Ordering::Relaxed);
}

/// Everything counted by this process, across runs.
pub fn session_token_usage() -> TokenUsage {
    TokenUsage {
        prompt_tokens: TOTAL_PROMPT_TOKENS.load(Ordering::Relaxed),
        completion_tokens: TOTAL_COMPLETION_TOKENS.load(Ordering::Relaxed),
        repair_tokens: 0,
        per_language: BTreeMap::new(),
    }
}
