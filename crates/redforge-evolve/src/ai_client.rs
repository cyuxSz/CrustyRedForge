#![forbid(unsafe_code)]

use crate::memory::{DeadEnd, LearnedRule};
use redforge_core::adapters::adapter_for;
use redforge_core::contract::{
    Backend, CandidateBatch, CandidateProposal, Language, parse_and_validate_batch,
    parse_and_validate_single,
};
use redforge_core::proposer::{Challenge, Proposer, Repair, record_untracked};
pub use redforge_core::proposer::{
    LangTokenStats, RunTokenTracker, TokenUsage, session_token_usage,
};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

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

fn setting(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

impl AiConfig {
    pub fn from_env(dry_run: bool, candidates_file: Option<PathBuf>) -> Self {
        let provider = match setting("REDFORGE_PROVIDER")
            .unwrap_or_else(|| "openai".into())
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
            api_url: setting("REDFORGE_API_URL"),
            api_key: setting("REDFORGE_API_KEY"),
            model: setting("REDFORGE_MODEL").unwrap_or_else(|| default_model.into()),
            dry_run,
            candidates_file,
        }
    }

    pub fn has_live_llm(&self) -> bool {
        !self.dry_run
            && self.candidates_file.is_none()
            && self
                .api_key
                .as_ref()
                .is_some_and(|key| !key.trim().is_empty())
    }

    pub(crate) fn validate_generation(&self) -> Result<(), String> {
        if !self.dry_run && self.candidates_file.is_none() && !self.has_live_llm() {
            return Err(format!(
                "Missing REDFORGE_API_KEY for {:?}. Set it or request --dry-run (MCP: dry_run=true) for offline examples.",
                self.provider
            ));
        }
        Ok(())
    }
}

impl Proposer for AiConfig {
    fn rewrite(
        &self,
        ask: &Challenge<'_>,
        tokens: &RunTokenTracker,
    ) -> Result<CandidateProposal, String> {
        generate_single_for_language(
            self,
            ask.id,
            ask.language,
            ask.backend,
            ask.baseline_language,
            ask.baseline_code,
            ask.allow_unsafe,
            Some(tokens),
        )
    }

    fn repair(
        &self,
        ask: &Repair<'_>,
        tokens: &RunTokenTracker,
    ) -> Result<CandidateProposal, String> {
        repair_candidate_tracked(
            self,
            ask.failing,
            ask.attempt,
            ask.error_kind,
            ask.diagnostic,
            None,
            ask.baseline_code,
            ask.allow_unsafe,
            Some(tokens),
        )
    }
}

/// Computes adaptive exploration temperature: stays focused (`0.25`) while improving,
/// then escalates during stagnation to break local optima in `--persistent` runs.
pub fn adaptive_temperature(stagnant_gens: u32, persistent: bool) -> f64 {
    match stagnant_gens {
        0 => 0.25,
        1 => 0.42,
        2 => 0.58,
        _ => {
            if persistent {
                0.72
            } else {
                0.62
            }
        }
    }
}

fn system_prompt(languages: &[Language]) -> String {
    let mut prompt = String::from(
        "Optimize a deterministic kernel. Return STRICT JSON only. Each candidate needs id, language, backend, strategy, hypothesis (hardware bottleneck), invariants and source_code.\n\
Binary ABI: read [u32_le length][payload] from stdin until clean EOF. Write [u32_le length][output] to stdout per frame, flush and exit 0. Match the baseline byte for byte, including errors, overflow and Unicode edge cases.\n\
Security: pure computation only. No filesystem, network, processes, environment, clocks, randomness, FFI, debug output or offensive code. Check bounds and sizes, bound memory by actual input, reuse buffers and keep builds warning-free.\n\
Scoring: each compiler warning costs points, and peak memory above 2.5 times the baseline costs many.\n",
    );
    for &lang in languages {
        prompt.push_str(adapter_for(lang).prompt_rules());
        prompt.push('\n');
    }
    prompt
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
    stagnant_gens: u32,
    persistent: bool,
) -> Result<CandidateBatch, String> {
    let mut langs = vec![Language::Rust];
    if blood_available {
        langs.push(Language::Blood);
    }
    generate_candidates_tracked(
        cfg,
        generation,
        current_best_lang,
        current_best_code,
        secondary_parent,
        telemetry_summary,
        learned_rules,
        dead_ends,
        &langs,
        allow_unsafe_rust,
        stagnant_gens,
        persistent,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn generate_candidates_tracked(
    cfg: &AiConfig,
    generation: u32,
    current_best_lang: Language,
    current_best_code: &str,
    secondary_parent: Option<(Language, &str, f64)>,
    telemetry_summary: &str,
    learned_rules: &[LearnedRule],
    dead_ends: &[DeadEnd],
    explore_languages: &[Language],
    allow_unsafe_rust: bool,
    stagnant_gens: u32,
    persistent: bool,
    tracker: Option<&RunTokenTracker>,
) -> Result<CandidateBatch, String> {
    let blood_available = explore_languages.contains(&Language::Blood);
    cfg.validate_generation()?;
    if cfg.dry_run {
        return Ok(deterministic_dry_run_batch(generation, blood_available));
    }

    if let Some(path) = &cfg.candidates_file {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed reading candidates file {}: {e}", path.display()))?;
        return parse_and_validate_batch(&raw, allow_unsafe_rust).map_err(|e| e.to_string());
    }

    let rules_text = learned_rules
        .iter()
        .filter(|r| explore_languages.iter().any(|l| l.as_str() == r.to_lang))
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
        .filter(|d| explore_languages.iter().any(|l| l.as_str() == d.language))
        .take(8)
        .map(|d| {
            format!(
                "- [AVOID] {} ({}): {}",
                d.language,
                d.strategy,
                redforge_core::oracle::runtime_feedback(&d.failure_reason)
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

    let active_langs_csv = explore_languages
        .iter()
        .map(|l| l.as_str())
        .collect::<Vec<_>>()
        .join(", ");

    let temperature = adaptive_temperature(stagnant_gens, persistent);
    let profile = if allow_unsafe_rust {
        "RELAXED"
    } else {
        "STRICT"
    };
    let stagnation_note = if stagnant_gens > 0 {
        format!(
            "\nStagnant generations: {stagnant_gens}. Try a different layout or algorithm instead of minor tweaks."
        )
    } else {
        String::new()
    };

    let gate15_rules = crate::review_ingest::builtin_gate15_prompt_rules();
    let system_prompt = system_prompt(explore_languages);
    let user_prompt = format!(
        "Generation: {generation}\n\
Current champion language: {lang}\n\
Active exploration languages: [{active_langs_csv}]\n\
Security profile: {profile}\n\n\
Hardware & Telemetry Digest:\n{telemetry_summary}\n\n\
Verified rules from SQLite memory (target-prioritized):\n{rules_text}\n\n\
Known dead ends for this target (DO NOT REPEAT):\n{dead_text}\n\n\
{gate15_rules}\
- Consider bitmask decoders, branchless selection or SWAR to cut branch misses.{stagnation_note}\n\n\
Return an object with generation and candidates (2 to 4 distinct rewrites, ids P1 through P4) using only [{active_langs_csv}].\n\
Current champion source code (Beam #1):\n```\n{current_best_code}\n```{secondary_section}",
        lang = current_best_lang.as_str()
    );

    let (raw_content, p_tok, c_tok) = dispatch_llm(cfg, &system_prompt, &user_prompt, temperature)?;
    let batch =
        parse_and_validate_batch(&raw_content, allow_unsafe_rust).map_err(|e| e.to_string())?;
    if let Some(tr) = tracker {
        // Attribute generation tokens proportionally across generated candidate languages.
        let n = batch.candidates.len().max(1) as u64;
        for cand in &batch.candidates {
            tr.record(cand.language.as_str(), p_tok / n, c_tok / n, false);
        }
    } else {
        record_untracked(p_tok, c_tok);
    }
    Ok(batch)
}

/// Generates a single targeted rewrite in a specific `(Language, Backend)` for `redforge arena`.
#[allow(clippy::too_many_arguments)]
pub fn generate_single_for_language(
    cfg: &AiConfig,
    id: &str,
    target_lang: Language,
    target_backend: Backend,
    baseline_lang: Language,
    baseline_code: &str,
    allow_unsafe: bool,
    tracker: Option<&RunTokenTracker>,
) -> Result<CandidateProposal, String> {
    cfg.validate_generation()?;
    if !cfg.has_live_llm() {
        return Err("single-language arena generation requires live LLM credentials".into());
    }
    let system_prompt = system_prompt(&[target_lang]);
    let user_prompt = format!(
        "ARENA SINGLE-LANGUAGE CHALLENGE: rewrite the reference `{base_lang}` kernel into `{lang}` (backend `{backend}`) for maximum speed, minimal Peak RSS, minimal binary size, and 100% bit-for-bit framed ABI (`[u32_le len][payload]`) equivalence.\n\
Security profile: {}\n\
Return a SINGLE candidate as STRICT JSON object with keys:\n\
`id` (MUST be \"{id}\"), `language` (\"{lang}\"), `backend` (\"{backend}\"), `strategy`, `hypothesis`, `invariants`, `source_code`.\n\n\
Reference baseline (`{base_lang}`):\n```\n{baseline_code}\n```",
        if allow_unsafe {
            "RELAXED (unsafe/SIMD permitted)"
        } else {
            "STRICT (zero unsafe / sanitizer-clean / proved)"
        },
        base_lang = baseline_lang.as_str(),
        lang = target_lang.as_str(),
        backend = target_backend.as_str(),
    );
    let (raw_content, p_tok, c_tok) = dispatch_llm(cfg, &system_prompt, &user_prompt, 0.25)?;
    if let Some(tr) = tracker {
        tr.record(target_lang.as_str(), p_tok, c_tok, false);
    } else {
        record_untracked(p_tok, c_tok);
    }
    parse_and_validate_single(&raw_content, allow_unsafe).map_err(|e| e.to_string())
}

/// Counterexamples stay local even when a model repairs the candidate.
#[allow(clippy::too_many_arguments)]
pub fn repair_candidate(
    cfg: &AiConfig,
    failing: &CandidateProposal,
    attempt: u32,
    error_kind: &str,
    diagnostic: &str,
    _shrunk_hex: Option<&str>,
    baseline_code: &str,
    allow_unsafe_rust: bool,
) -> Result<CandidateProposal, String> {
    repair_candidate_tracked(
        cfg,
        failing,
        attempt,
        error_kind,
        diagnostic,
        None,
        baseline_code,
        allow_unsafe_rust,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn repair_candidate_tracked(
    cfg: &AiConfig,
    failing: &CandidateProposal,
    attempt: u32,
    error_kind: &str,
    diagnostic: &str,
    _shrunk_hex: Option<&str>,
    baseline_code: &str,
    allow_unsafe_rust: bool,
    tracker: Option<&RunTokenTracker>,
) -> Result<CandidateProposal, String> {
    if !cfg.has_live_llm() {
        return Err("repair requires live LLM credentials".into());
    }

    let system_prompt = system_prompt(&[failing.language]);
    let user_prompt = repair_prompt(failing, attempt, error_kind, diagnostic, baseline_code);
    let (raw_content, p_tok, c_tok) = dispatch_llm(cfg, &system_prompt, &user_prompt, 0.20)?;
    if let Some(tr) = tracker {
        tr.record(failing.language.as_str(), p_tok, c_tok, true);
    } else {
        record_untracked(p_tok, c_tok);
    }
    parse_and_validate_single(&raw_content, allow_unsafe_rust).map_err(|e| e.to_string())
}

fn repair_prompt(
    failing: &CandidateProposal,
    attempt: u32,
    error_kind: &str,
    diagnostic: &str,
    baseline_code: &str,
) -> String {
    let (error_kind, diagnostic) = if error_kind == "COMPILE_ERROR" {
        (
            "COMPILE_ERROR",
            redforge_core::compiler::compiler_feedback(diagnostic),
        )
    } else {
        (
            "GATE_1_FAILURE",
            redforge_core::oracle::runtime_feedback(diagnostic),
        )
    };

    format!(
        "REPAIR TURN #{attempt} for candidate `{id}` ({lang}/{backend}, strategy `{strat}`).\n\
Failure category: {error_kind}\n\
Diagnostic:\n```\n{diagnostic}\n```\n\
Return a SINGLE repaired candidate as STRICT JSON object (NOT a batch array) with keys:\n\
`id`, `language`, `backend`, `strategy`, `hypothesis`, `invariants`, `source_code`.\n\
Keep the same `id`, `language`, and `backend`. Fix the exact bug without dropping any invariant or introducing compiler warnings.\n\n\
Failing candidate source code:\n```\n{bad_code}\n```\n\n\
Reference baseline source code (for exact semantics):\n```\n{baseline_code}\n```",
        id = failing.id,
        lang = failing.language.as_str(),
        backend = failing.backend.as_str(),
        strat = failing.strategy,
        bad_code = failing.source_code
    )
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

fn dispatch_llm(
    cfg: &AiConfig,
    system_prompt: &str,
    user_prompt: &str,
    temperature: f64,
) -> Result<(String, u64, u64), String> {
    let key = cfg.api_key.as_deref().unwrap_or("");
    match cfg.provider {
        AiProvider::OpenAiCompatible => {
            call_openai_compatible(cfg, key, system_prompt, user_prompt, temperature)
        }
        AiProvider::Gemini => call_gemini(cfg, key, system_prompt, user_prompt, temperature),
        AiProvider::Anthropic => call_anthropic(cfg, key, system_prompt, user_prompt, temperature),
    }
}

fn call_openai_compatible(
    cfg: &AiConfig,
    key: &str,
    system_prompt: &str,
    user_prompt: &str,
    temperature: f64,
) -> Result<(String, u64, u64), String> {
    let url = cfg
        .api_url
        .as_deref()
        .unwrap_or("https://api.openai.com/v1/chat/completions");

    let body = json!({
        "model": cfg.model,
        "temperature": temperature,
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

    let (p, c) = payload
        .get("usage")
        .map(|u| {
            (
                u["prompt_tokens"].as_u64().unwrap_or(0),
                u["completion_tokens"].as_u64().unwrap_or(0),
            )
        })
        .unwrap_or((0, 0));

    let content = payload["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| "missing choices[0].message.content".to_string())?;
    Ok((content, p, c))
}

fn call_gemini(
    cfg: &AiConfig,
    key: &str,
    system_prompt: &str,
    user_prompt: &str,
    temperature: f64,
) -> Result<(String, u64, u64), String> {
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
            "temperature": temperature,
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

    let (p, c) = payload
        .get("usageMetadata")
        .map(|m| {
            (
                m["promptTokenCount"].as_u64().unwrap_or(0),
                m["candidatesTokenCount"].as_u64().unwrap_or(0),
            )
        })
        .unwrap_or((0, 0));

    let content = payload["candidates"][0]["content"]["parts"][0]["text"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| "missing candidates[0].content.parts[0].text".to_string())?;
    Ok((content, p, c))
}

fn call_anthropic(
    cfg: &AiConfig,
    key: &str,
    system_prompt: &str,
    user_prompt: &str,
    temperature: f64,
) -> Result<(String, u64, u64), String> {
    let url = cfg
        .api_url
        .as_deref()
        .unwrap_or("https://api.anthropic.com/v1/messages");

    let body = json!({
        "model": cfg.model,
        "max_tokens": 8192,
        "temperature": temperature,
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

    let (p, c) = payload
        .get("usage")
        .map(|u| {
            (
                u["input_tokens"].as_u64().unwrap_or(0),
                u["output_tokens"].as_u64().unwrap_or(0),
            )
        })
        .unwrap_or((0, 0));

    let content = payload["content"][0]["text"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| "missing content[0].text".to_string())?;
    Ok((content, p, c))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instructions_only_include_active_adapters() {
        for &lang in Language::all() {
            let single = system_prompt(&[lang]);
            let batch = system_prompt(&[lang, Language::Go])
                + &crate::review_ingest::builtin_gate15_prompt_rules();
            for common in ["STRICT JSON", "u32_le", "Security:", "clean EOF"] {
                assert!(single.contains(common) && batch.contains(common));
            }
            for &other in Language::all() {
                let rules = adapter_for(other).prompt_rules();
                assert_eq!(single.contains(rules), other == lang);
                assert_eq!(
                    batch.contains(rules),
                    other == lang || other == Language::Go
                );
            }
            if lang != Language::Blood {
                assert!(!batch.contains("std.SecureMap"));
            }
            if lang != Language::Zig {
                assert!(!batch.contains("ReleaseSafe"));
            }
        }
    }

    #[test]
    fn schema_matches_languages_and_backends() {
        use std::collections::BTreeSet;
        let schema: serde_json::Value = serde_json::from_str(include_str!(
            "../../../contracts/target_contract.schema.json"
        ))
        .unwrap();
        let fields = &schema["properties"]["candidates"]["items"]["properties"];
        let names = |key: &str| {
            fields[key]["enum"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect::<BTreeSet<_>>()
        };
        let languages = Language::all();
        assert_eq!(
            names("language"),
            languages.iter().map(|l| l.as_str()).collect()
        );
        assert_eq!(
            names("backend"),
            languages
                .iter()
                .flat_map(|&l| adapter_for(l).allowed_backends())
                .map(|b| b.as_str())
                .collect()
        );
    }

    #[test]
    fn repair_prompt_allows_only_metadata_or_redacted_compiler_errors() {
        let batch = deterministic_dry_run_batch(1, false);
        let candidate = &batch.candidates[0];
        let prompt = repair_prompt(
            candidate,
            1,
            "GATE_1_FAILURE",
            "non-zero exit: 9\nSECRET_PAYLOAD",
            "",
        );
        assert!(prompt.contains("non-zero exit: 9"));
        assert!(!prompt.contains("SECRET_PAYLOAD"));
        let prompt = repair_prompt(
            candidate,
            1,
            "COMPILE_ERROR",
            "error[E0308]: wrong type\n --> /private/file.rs",
            "",
        );
        assert!(prompt.contains("wrong type"));
        assert!(!prompt.contains("/private/file.rs"));
    }

    #[test]
    fn missing_or_blank_keys_require_explicit_dry_run() {
        let mut cfg = AiConfig::from_env(false, None);
        let generate = |cfg: &AiConfig| {
            generate_candidates(
                cfg,
                1,
                Language::Rust,
                "",
                None,
                "",
                &[],
                &[],
                false,
                false,
                0,
                false,
            )
        };
        for key in [None, Some(String::new()), Some("   ".into())] {
            cfg.api_key = key;
            assert!(!cfg.has_live_llm());
            let err = generate(&cfg).unwrap_err();
            assert!(err.contains("REDFORGE_API_KEY") && err.contains("--dry-run"));
        }
        cfg.dry_run = true;
        assert!(generate(&cfg).is_ok());
        cfg.candidates_file = Some("missing-batch.json".into());
        assert!(generate(&cfg).is_ok());
    }

    #[test]
    fn adaptive_temperature_escalates_on_stagnation() {
        assert!((adaptive_temperature(0, true) - 0.25).abs() < 1e-6);
        assert!(adaptive_temperature(1, true) > adaptive_temperature(0, true));
        assert!(adaptive_temperature(2, true) > adaptive_temperature(1, true));
        assert!(adaptive_temperature(4, true) > adaptive_temperature(4, false));
    }
}
