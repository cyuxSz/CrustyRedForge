#![forbid(unsafe_code)]

use crate::contract::{
    Backend, CandidateBatch, CandidateProposal, Language, parse_and_validate_batch,
    parse_and_validate_single,
};
use crate::memory::{DeadEnd, LearnedRule};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

static TOTAL_PROMPT_TOKENS: AtomicU64 = AtomicU64::new(0);
static TOTAL_COMPLETION_TOKENS: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

pub fn session_token_usage() -> TokenUsage {
    TokenUsage {
        prompt_tokens: TOTAL_PROMPT_TOKENS.load(Ordering::Relaxed),
        completion_tokens: TOTAL_COMPLETION_TOKENS.load(Ordering::Relaxed),
    }
}

fn record_tokens(prompt: u64, completion: u64) {
    TOTAL_PROMPT_TOKENS.fetch_add(prompt, Ordering::Relaxed);
    TOTAL_COMPLETION_TOKENS.fetch_add(completion, Ordering::Relaxed);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiProvider {
    OpenAiCompatible,
    Gemini,
    Anthropic,
}

#[derive(Debug, Clone)]
pub struct AiConfig {
    pub provider: AiProvider,
    pub api_url: Option<String>,
    pub api_key: Option<String>,
    pub model: String,
    pub dry_run: bool,
    pub candidates_file: Option<PathBuf>,
}

impl AiConfig {
    pub fn from_env(dry_run: bool, candidates_file: Option<PathBuf>) -> Self {
        let provider = match std::env::var("REDFORGE_PROVIDER")
            .unwrap_or_else(|_| "openai".into())
            .to_lowercase()
            .as_str()
        {
            "gemini" => AiProvider::Gemini,
            "anthropic" => AiProvider::Anthropic,
            _ => AiProvider::OpenAiCompatible,
        };

        let default_model = match provider {
            AiProvider::Gemini => "gemini-2.5-pro",
            AiProvider::Anthropic => "claude-sonnet-4-5",
            AiProvider::OpenAiCompatible => "gpt-4o-mini",
        };

        Self {
            provider,
            api_url: std::env::var("REDFORGE_API_URL").ok(),
            api_key: std::env::var("REDFORGE_API_KEY").ok(),
            model: std::env::var("REDFORGE_MODEL").unwrap_or_else(|_| default_model.into()),
            dry_run,
            candidates_file,
        }
    }

    pub fn has_live_llm(&self) -> bool {
        !self.dry_run && self.candidates_file.is_none() && self.api_key.is_some()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn generate_candidates(
    cfg: &AiConfig,
    generation: u32,
    current_best_lang: Language,
    current_best_code: &str,
    secondary_parent: Option<(Language, &str, f64)>,
    telemetry_summary: &str,
    learned_rules: &[LearnedRule],
    dead_ends: &[DeadEnd],
    blood_available: bool,
    allow_unsafe_rust: bool,
) -> Result<CandidateBatch, String> {
    if let Some(path) = &cfg.candidates_file {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed reading candidates file {}: {e}", path.display()))?;
        return parse_and_validate_batch(&raw, allow_unsafe_rust).map_err(|e| e.to_string());
    }

    if cfg.dry_run || cfg.api_key.is_none() {
        return Ok(deterministic_dry_run_batch(generation, blood_available));
    }

    let rules_text = learned_rules
        .iter()
        .take(8)
        .map(|r| {
            format!(
                "- [+{:.1} pts] {} -> {} ({}): {}",
                r.score_delta, r.from_lang, r.to_lang, r.strategy, r.hypothesis
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let dead_text = dead_ends
        .iter()
        .take(8)
        .map(|d| {
            let hex_note = d
                .shrunk_hex
                .as_deref()
                .map(|h| format!(" | shrunk_input_hex={h}"))
                .unwrap_or_default();
            format!(
                "- [AVOID] {} ({}): {}{}",
                d.language, d.strategy, d.failure_reason, hex_note
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let secondary_section = secondary_parent
        .map(|(sec_lang, sec_code, sec_score)| {
            format!(
                "\n\nSecondary Beam Parent #2 (score={sec_score:+.1} pts, lang={}):\n```\n{sec_code}\n```",
                sec_lang.as_str()
            )
        })
        .unwrap_or_default();

    let system_prompt = include_str!("../../../AGENTS.md");
    let user_prompt = format!(
        "Generation: {generation}\n\
Current champion language: {lang}\n\
Hardware & Telemetry Digest:\n{telemetry_summary}\n\n\
Verified rules from SQLite memory:\n{rules_text}\n\n\
Known dead ends (DO NOT REPEAT):\n{dead_text}\n\n\
Blood v0.0.22 compiler available on host: {blood_available}\n\n\
Produce 2 to 4 distinct candidate rewrites (`P1`, `P2`, `P3`, optionally `P4`) in STRICT JSON matching contracts/target_contract.schema.json.\n\
Follow the iterative `Rust ⇄ Blood` ping-pong methodology:\n\
- Odd generations (Gen 1, 3, ...) when Blood is available: include at least one clean zero-alloc Blood `v0.0.22` architectural exploration (`P1`, flat `[u8]`/`[i32; N]` stack arrays, `@overflow(wrap)`, no lifetimes) alongside fast Rust `forge` native rewrites (`P2`, `P3`) to test bold algorithmic leaps.\n\
- Even generations (Gen 2, 4, ...): cross-pollinate the top-2 beam parents — port winning Blood layouts into Rust (`forge` native for fast iteration AND `llvm` backend for peak SIMD/LTO codegen) and optionally back-port winning Rust bitset/SoA optimizations back into Blood `v0.0.22`.\n\n\
Current champion source code (Beam #1):\n```\n{current_best_code}\n```{secondary_section}",
        lang = current_best_lang.as_str()
    );

    let raw_content = dispatch_llm(cfg, system_prompt, &user_prompt)?;
    parse_and_validate_batch(&raw_content, allow_unsafe_rust).map_err(|e| e.to_string())
}

/// Self-healing repair turn: feeds exact compiler stderr or shrunk Gate 1 counterexample back to the LLM.
#[allow(clippy::too_many_arguments)]
pub fn repair_candidate(
    cfg: &AiConfig,
    failing: &CandidateProposal,
    attempt: u32,
    error_kind: &str,
    diagnostic: &str,
    shrunk_hex: Option<&str>,
    baseline_code: &str,
    allow_unsafe_rust: bool,
) -> Result<CandidateProposal, String> {
    if !cfg.has_live_llm() {
        return Err("repair requires live LLM credentials".into());
    }

    let system_prompt = include_str!("../../../AGENTS.md");
    let shrunk_section = shrunk_hex
        .map(|h| format!("Minimal shrunk failing input frame (hex): {h}\n"))
        .unwrap_or_default();

    let user_prompt = format!(
        "REPAIR TURN #{attempt} for candidate `{id}` ({lang}/{backend}, strategy `{strat}`).\n\
Failure category: {error_kind}\n\
Exact error / diagnostic:\n```\n{diagnostic}\n```\n\
{shrunk_section}\n\
Return a SINGLE repaired candidate as STRICT JSON object (NOT a batch array) with keys:\n\
`id`, `language`, `backend`, `strategy`, `hypothesis`, `invariants`, `source_code`.\n\
Keep the same `id`, `language`, and `backend`. Fix the exact bug without dropping any invariant.\n\n\
Failing candidate source code:\n```\n{bad_code}\n```\n\n\
Reference baseline source code (for exact semantics):\n```\n{baseline_code}\n```",
        id = failing.id,
        lang = failing.language.as_str(),
        backend = failing.backend.as_str(),
        strat = failing.strategy,
        bad_code = failing.source_code
    );

    let raw_content = dispatch_llm(cfg, system_prompt, &user_prompt)?;
    parse_and_validate_single(&raw_content, allow_unsafe_rust).map_err(|e| e.to_string())
}

fn build_http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(120))
        .timeout_write(Duration::from_secs(30))
        .build()
}

fn send_json_with_retry<F>(
    provider_label: &str,
    make_req: F,
    body: &serde_json::Value,
) -> Result<serde_json::Value, String>
where
    F: Fn(&ureq::Agent) -> ureq::Request,
{
    let agent = build_http_agent();
    let max_retries = 3u32;
    for attempt in 0..=max_retries {
        match make_req(&agent).send_json(body.clone()) {
            Ok(resp) => {
                return resp
                    .into_json()
                    .map_err(|e| format!("{provider_label} response JSON decode failed: {e}"));
            }
            Err(ureq::Error::Status(code, resp))
                if (code == 429 || code == 503) && attempt < max_retries =>
            {
                let wait_secs = 1u64 << attempt;
                let _ = resp.into_string();
                thread::sleep(Duration::from_secs(wait_secs));
            }
            Err(ureq::Error::Status(code, resp)) => {
                let err_body = resp.into_string().unwrap_or_default();
                let snippet: String = err_body.chars().take(400).collect();
                return Err(format!("{provider_label} API HTTP {code}: {snippet}"));
            }
            Err(ureq::Error::Transport(t)) if attempt < max_retries => {
                let wait_secs = 1u64 << attempt;
                let _ = t;
                thread::sleep(Duration::from_secs(wait_secs));
            }
            Err(e) => {
                return Err(format!("{provider_label} request failed: {e}"));
            }
        }
    }
    Err(format!("{provider_label} request exhausted retries"))
}

fn dispatch_llm(cfg: &AiConfig, system_prompt: &str, user_prompt: &str) -> Result<String, String> {
    let key = cfg.api_key.as_deref().unwrap_or("");
    match cfg.provider {
        AiProvider::OpenAiCompatible => {
            call_openai_compatible(cfg, key, system_prompt, user_prompt)
        }
        AiProvider::Gemini => call_gemini(cfg, key, system_prompt, user_prompt),
        AiProvider::Anthropic => call_anthropic(cfg, key, system_prompt, user_prompt),
    }
}

fn call_openai_compatible(
    cfg: &AiConfig,
    key: &str,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, String> {
    let url = cfg
        .api_url
        .as_deref()
        .unwrap_or("https://api.openai.com/v1/chat/completions");

    let body = json!({
        "model": cfg.model,
        "temperature": 0.25,
        "response_format": { "type": "json_object" },
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ]
    });

    let payload = send_json_with_retry(
        "OpenAI-compatible",
        |agent| {
            agent
                .post(url)
                .set("Authorization", &format!("Bearer {key}"))
                .set("Content-Type", "application/json")
        },
        &body,
    )?;

    if let Some(usage) = payload.get("usage") {
        let p = usage["prompt_tokens"].as_u64().unwrap_or(0);
        let c = usage["completion_tokens"].as_u64().unwrap_or(0);
        record_tokens(p, c);
    }

    payload["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| "missing choices[0].message.content".into())
}

fn call_gemini(
    cfg: &AiConfig,
    key: &str,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, String> {
    // Pass Gemini API key exclusively via `x-goog-api-key` header (never in URL query string).
    let url = cfg.api_url.clone().unwrap_or_else(|| {
        format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            cfg.model
        )
    });

    let body = json!({
        "system_instruction": { "parts": [{ "text": system_prompt }] },
        "contents": [{ "role": "user", "parts": [{ "text": user_prompt }] }],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json"
        }
    });

    let payload = send_json_with_retry(
        "Gemini",
        |agent| {
            agent
                .post(&url)
                .set("x-goog-api-key", key)
                .set("Content-Type", "application/json")
        },
        &body,
    )?;

    if let Some(meta) = payload.get("usageMetadata") {
        let p = meta["promptTokenCount"].as_u64().unwrap_or(0);
        let c = meta["candidatesTokenCount"].as_u64().unwrap_or(0);
        record_tokens(p, c);
    }

    payload["candidates"][0]["content"]["parts"][0]["text"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| "missing candidates[0].content.parts[0].text".into())
}

fn call_anthropic(
    cfg: &AiConfig,
    key: &str,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, String> {
    let url = cfg
        .api_url
        .as_deref()
        .unwrap_or("https://api.anthropic.com/v1/messages");

    let body = json!({
        "model": cfg.model,
        "max_tokens": 8192,
        "temperature": 0.25,
        "system": system_prompt,
        "messages": [{ "role": "user", "content": user_prompt }]
    });

    let payload = send_json_with_retry(
        "Anthropic",
        |agent| {
            agent
                .post(url)
                .set("x-api-key", key)
                .set("anthropic-version", "2023-06-01")
                .set("Content-Type", "application/json")
        },
        &body,
    )?;

    if let Some(usage) = payload.get("usage") {
        let p = usage["input_tokens"].as_u64().unwrap_or(0);
        let c = usage["output_tokens"].as_u64().unwrap_or(0);
        record_tokens(p, c);
    }

    payload["content"][0]["text"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| "missing content[0].text".into())
}

/// Built-in offline batch so the full differential + benchmark + SQLite pipeline works out of the box.
fn deterministic_dry_run_batch(generation: u32, _blood_available: bool) -> CandidateBatch {
    let p1_rust_zero_copy = r##"#![forbid(unsafe_code)]
use std::io::{self, BufReader, BufWriter, Read, Write};

#[inline]
fn fnv1a_byte(mut h: u64, b: u8) -> u64 {
    h ^= b as u64;
    h.wrapping_mul(0x0000_0100_0000_01B3)
}

fn process_frame(frame: &[u8], out: &mut [u8; 24]) {
    let mut count: u64 = 0;
    let mut sum: u64 = 0;
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;

    for part in frame.split(|&b| b == b';' || b == b'\n') {
        if part.is_empty() {
            continue;
        }
        if let Some(eq) = part.iter().position(|&b| b == b'=') {
            let key = &part[..eq];
            let val = &part[eq + 1..];
            if !key.is_empty() {
                count += 1;
                for &b in key {
                    hash = fnv1a_byte(hash, b);
                }
                if !val.is_empty() && val.iter().all(|b| b.is_ascii_digit()) {
                    if let Ok(s) = std::str::from_utf8(val) {
                        if let Ok(v) = s.parse::<u64>() {
                            sum = sum.wrapping_add(v);
                        }
                    }
                }
            }
        }
    }

    out[0..8].copy_from_slice(&count.to_le_bytes());
    out[8..16].copy_from_slice(&sum.to_le_bytes());
    out[16..24].copy_from_slice(&hash.to_le_bytes());
}

fn main() -> io::Result<()> {
    let mut reader = BufReader::with_capacity(64 * 1024, io::stdin().lock());
    let mut writer = BufWriter::with_capacity(64 * 1024, io::stdout().lock());
    let mut len_buf = [0u8; 4];
    let mut frame = Vec::with_capacity(4096);
    let mut out = [0u8; 24];

    loop {
        match reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        frame.resize(len, 0);
        reader.read_exact(&mut frame)?;
        process_frame(&frame, &mut out);
        writer.write_all(&24u32.to_le_bytes())?;
        writer.write_all(&out)?;
    }
    writer.flush()
}
"##;

    let p2_rust_single_pass = r##"#![forbid(unsafe_code)]
use std::io::{self, BufReader, BufWriter, Read, Write};

fn parse_u64_strict(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(acc)
}

fn process_frame(frame: &[u8], out: &mut [u8; 24]) {
    let mut count: u64 = 0;
    let mut sum: u64 = 0;
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;

    let mut i = 0;
    let n = frame.len();
    while i < n {
        let start = i;
        while i < n && frame[i] != b';' && frame[i] != b'\n' {
            i += 1;
        }
        let part = &frame[start..i];
        i += 1;
        if part.is_empty() {
            continue;
        }
        if let Some(eq) = part.iter().position(|&b| b == b'=') {
            if eq > 0 {
                count += 1;
                for &b in &part[..eq] {
                    hash ^= b as u64;
                    hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                }
                if let Some(v) = parse_u64_strict(&part[eq + 1..]) {
                    sum = sum.wrapping_add(v);
                }
            }
        }
    }

    out[0..8].copy_from_slice(&count.to_le_bytes());
    out[8..16].copy_from_slice(&sum.to_le_bytes());
    out[16..24].copy_from_slice(&hash.to_le_bytes());
}

fn main() -> io::Result<()> {
    let mut reader = BufReader::with_capacity(128 * 1024, io::stdin().lock());
    let mut writer = BufWriter::with_capacity(128 * 1024, io::stdout().lock());
    let mut len_buf = [0u8; 4];
    let mut frame = Vec::with_capacity(8192);
    let mut out = [0u8; 24];

    loop {
        match reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        frame.resize(len, 0);
        reader.read_exact(&mut frame)?;
        process_frame(&frame, &mut out);
        writer.write_all(&24u32.to_le_bytes())?;
        writer.write_all(&out)?;
    }
    writer.flush()
}
"##;

    CandidateBatch {
        generation,
        candidates: vec![
            CandidateProposal {
                id: "P1".into(),
                language: Language::Rust,
                backend: Backend::Forge,
                strategy: "zero_copy_reusable_buffer_forge".into(),
                hypothesis: "Eliminates per-frame Vec/String allocations and clones; uses stack 24B output and 64KB buffered I/O compiled with Forge native backend.".into(),
                invariants: vec![
                    "Empty frames emit (0, 0, FNV_OFFSET)".into(),
                    "Overflowing numeric values match std parse::<u64>() rejection".into(),
                    "Arbitrary binary fuzz frames never panic".into(),
                ],
                source_code: p1_rust_zero_copy.into(),
            },
            CandidateProposal {
                id: "P2".into(),
                language: Language::Rust,
                backend: Backend::Llvm,
                strategy: "single_pass_checked_parse_llvm".into(),
                hypothesis: "Single-pass byte scanner with branch-minimal checked u64 parser and 128KB I/O buffers cross-checked on LLVM backend.".into(),
                invariants: vec![
                    "Exact ';' and '\\n' record boundaries".into(),
                    "Overflowing u64 digits skipped identically to baseline".into(),
                ],
                source_code: p2_rust_single_pass.into(),
            },
        ],
    }
}
