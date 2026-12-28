#![forbid(unsafe_code)]

//! Multi-language differential benchmark & token-economics arena (`koval arena`).
//!
//! Evaluates multiple languages (`rust`, `blood`, `zig`, `c`, `cpp`, `rattle`) against the
//! EXACT same immutable SHA-256 oracle, measuring latency, speedup, Peak RSS, binary size,
//! safety guarantee (`forbid(unsafe)`, `ASan+UBSan->O3`, `ReleaseSafe->Fast`, `rattle-PROVED`),
//! and AI token cost (`prompt`, `completion`, `repair`, `speedup / 1k tokens`).

use crate::adapters::adapter_for;
use crate::compiler::{ToolchainStatus, compile_candidate_with_toolchain};
use crate::contract::{
    Backend, CandidateProposal, Language, SecurityProfile, parse_and_validate_batch,
    validate_candidate, validate_repair_identity,
};
use crate::corpus::{Corpus, CorpusConfig};
use crate::duel::{Duel, DuelGround, MIN_RUNS_FOR_P95, Verdict, rss_differs};
use crate::oracle::{BaselineOracle, EvalReport, ScoreWeights, Telemetry};
use crate::proposer::{Challenge, Proposer, Repair, RunTokenTracker, TokenUsage};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaConfig {
    pub target_name: String,
    pub baseline_source: PathBuf,
    pub baseline_language: Language,
    pub languages: Vec<Language>,
    pub workspace_dir: PathBuf,
    pub security_profile: SecurityProfile,
    pub max_repair_attempts: u32,
    pub warmup_runs: usize,
    pub bench_runs: usize,
    pub bench_scale: usize,
    pub timeout_ms: u64,
    pub corpus: CorpusConfig,
    pub weights: ScoreWeights,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaEntry {
    pub id: String,
    pub language: Language,
    pub backend: Backend,
    pub compiler_used: String,
    pub safety_guarantee: String,
    pub strategy: String,
    pub gate1_passed: bool,
    pub repair_attempts: u32,
    pub compile_ms: f64,
    pub median_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub jitter_pct: Option<f64>,
    pub speedup: Option<f64>,
    pub peak_rss_kb: Option<u64>,
    pub binary_bytes: Option<u64>,
    pub warning_count: u32,
    pub score_delta: f64,
    /// Comparison in turns against the original, on inputs the search never saw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duel: Option<Duel>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub repair_tokens: u64,
    pub speedup_per_1k_tokens: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blood_profile_summary: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaReport {
    pub target_name: String,
    pub security_profile: SecurityProfile,
    pub corpus_profile: String,
    pub corpus_frames: usize,
    pub bench_scale: usize,
    pub baseline_language: Language,
    /// Of the answers of the original, not of its code.
    pub baseline_sha256: String,
    pub baseline_ms: f64,
    pub baseline_rss_kb: u64,
    pub baseline_bytes: u64,
    pub toolchain: ToolchainStatus,
    pub entries: Vec<ArenaEntry>,
    pub total_tokens: TokenUsage,
    /// Best verified entry that beats the original by more than the noise, if any does.
    pub winner_id: Option<String>,
    /// Best entry for each single goal, which may not be the winner.
    #[serde(default)]
    pub best_by_goal: BestByGoal,
}

/// Entries that improve one goal beyond the noise, whatever they do to the others.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BestByGoal {
    pub time: Option<String>,
    pub memory: Option<String>,
    pub size: Option<String>,
}

impl BestByGoal {
    fn among(entries: &[ArenaEntry], baseline: &Telemetry) -> Self {
        let verified = || entries.iter().filter(|e| e.gate1_passed);
        let id = |e: &ArenaEntry| e.id.clone();
        let lighter = |e: &&ArenaEntry| {
            e.peak_rss_kb.is_some_and(|rss| {
                rss > 0
                    && rss < baseline.hw.peak_rss_kb
                    && rss_differs(baseline.hw.peak_rss_kb, rss)
            })
        };
        Self {
            time: verified()
                .filter_map(|e| Some((e, e.duel.as_ref()?)))
                .filter(|(_, duel)| duel.verdict == Verdict::Faster)
                .max_by(|(_, a), (_, b)| a.speedup.median.total_cmp(&b.speedup.median))
                .map(|(e, _)| id(e)),
            memory: verified()
                .filter(lighter)
                .min_by_key(|e| e.peak_rss_kb)
                .map(id),
            size: verified()
                .filter(|e| e.binary_bytes.is_some_and(|b| b < baseline.binary_bytes))
                .min_by_key(|e| e.binary_bytes)
                .map(id),
        }
    }
}

impl ArenaReport {
    /// Entries that did not produce a verified result, with the reason. Empty when every
    /// language compiled, ran and matched the oracle.
    pub fn failures(&self) -> Vec<String> {
        if self.entries.is_empty() {
            return vec!["the arena had no entries to verify".into()];
        }
        self.entries
            .iter()
            .filter(|e| !e.gate1_passed)
            .map(|e| {
                format!(
                    "{} ({}/{}): {}",
                    e.id,
                    e.language.as_str(),
                    e.backend.as_str(),
                    e.error.as_deref().unwrap_or("failed without a reason")
                )
            })
            .collect()
    }

    /// Whether somebody was left without a final result because the arena was stopped.
    pub fn was_stopped(&self) -> bool {
        any_cancelled(&self.entries)
    }

    /// Renders a reproducible Markdown comparison table (latency, RSS, binary, tokens, safety).
    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!(
            "## KOVAL Arena — `{}` (`{}` · `{}` · {} frames × {})\n\n",
            self.target_name,
            self.security_profile.as_str(),
            self.corpus_profile,
            self.corpus_frames,
            self.bench_scale
        ));
        md.push_str(&format!(
            "- **Oracle SHA-256:** `{}`\n- **Baseline ({}):** `{:.3} ms` · `{}` RSS · `{} B`\n- **Sandbox:** `{}`\n\n",
            &self.baseline_sha256[..16.min(self.baseline_sha256.len())],
            self.baseline_language.as_str(),
            self.baseline_ms,
            if self.baseline_rss_kb == 0 { "unavailable".into() } else { format!("{} KB", self.baseline_rss_kb) },
            self.baseline_bytes,
            self.toolchain.sandbox
        ));
        md.push_str(
            "| ID | Lang | Backend | Safety | Gate 1 | Median | Speedup [95%] | Without startup | Peak RSS | Binary | Tokens (rep) | Score |\n",
        );
        md.push_str("| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n");
        for e in &self.entries {
            let gate = if e.gate1_passed {
                "BIT-EXACT ✓"
            } else {
                "FAIL ✗"
            };
            let med = e
                .median_ms
                .map(|m| format!("{m:.3} ms"))
                .unwrap_or_else(|| "—".into());
            let spd = e
                .duel
                .as_ref()
                .map_or_else(|| "—".into(), ToString::to_string);
            let compute = e
                .duel
                .as_ref()
                .and_then(|d| d.compute_speedup)
                .map_or_else(|| "—".into(), |s| format!("{s:.2}x"));
            let rss = e
                .peak_rss_kb
                .map(|r| format!("{r} KB"))
                .unwrap_or_else(|| "unavailable".into());
            let bin = e
                .binary_bytes
                .map(|b| format!("{b} B"))
                .unwrap_or_else(|| "—".into());
            let total_tok = e.prompt_tokens.saturating_add(e.completion_tokens);
            let tok_str = if total_tok > 0 {
                format!("{total_tok} ({})", e.repair_tokens)
            } else {
                "0 (local)".into()
            };
            md.push_str(&format!(
                "| `{}` | `{}` | `{}` | `{}` | {} | {} | **{}** | {} | {} | {} | {} | `{:+.1}` |\n",
                e.id,
                e.language.as_str(),
                e.compiler_used,
                e.safety_guarantee,
                gate,
                med,
                spd,
                compute,
                rss,
                bin,
                tok_str,
                e.score_delta
            ));
        }
        let nobody = if self.was_stopped() {
            "none, the arena was stopped"
        } else {
            "the original"
        };
        let name = |id: &Option<String>| id.as_deref().unwrap_or(nobody).to_string();
        md.push_str(&format!(
            "\n- **Winner:** `{}`\n- **Best by goal:** time `{}` · memory `{}` · size `{}`\n- Duels are decided by the time of the whole process, startup included.\n",
            name(&self.winner_id),
            name(&self.best_by_goal.time),
            name(&self.best_by_goal.memory),
            name(&self.best_by_goal.size)
        ));
        let over_a_limit = self
            .entries
            .iter()
            .filter(|e| e.gate1_passed)
            .filter_map(|e| Some(format!("{}: {}", e.id, e.error.as_ref()?)))
            .collect();
        for (title, reasons) in [
            ("Not verified", self.failures()),
            ("Correct, but cannot win", over_a_limit),
        ] {
            if reasons.is_empty() {
                continue;
            }
            md.push_str(&format!("\n{title}:\n\n"));
            for failure in reasons {
                // One line each: compiler output spans many lines and would break the list.
                let line = failure
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .replace('`', "'");
                let line: String = line.chars().take(400).collect();
                md.push_str(&format!("- {line}\n"));
            }
        }
        md
    }
}

/// What the arena is doing, for whoever shows it live.
#[derive(Debug, Clone)]
pub enum ArenaProgress {
    /// The original is measured; `total` entries will follow.
    Started { total: usize },
    /// An entry is being compiled, verified and measured.
    EntryStarted {
        id: String,
        language: Language,
        backend: Backend,
    },
    /// An entry has its final result; `done` of them do by now.
    EntryFinished {
        done: usize,
        total: usize,
        entry: Box<ArenaEntry>,
    },
}

fn any_cancelled(entries: &[ArenaEntry]) -> bool {
    entries
        .iter()
        .any(|e| e.error.as_deref() == Some(CANCELLED))
}

/// Why an entry has no result after the arena was stopped.
pub const CANCELLED: &str = "cancelled before its result was final";

fn failed_entry(id: String, language: Language, backend: Backend, reason: String) -> ArenaEntry {
    ArenaEntry {
        id,
        language,
        backend,
        compiler_used: "unavailable".into(),
        safety_guarantee: "unverified".into(),
        strategy: String::new(),
        gate1_passed: false,
        repair_attempts: 0,
        compile_ms: 0.0,
        median_ms: None,
        p95_ms: None,
        jitter_pct: None,
        speedup: None,
        peak_rss_kb: None,
        binary_bytes: None,
        warning_count: 0,
        score_delta: -100.0,
        duel: None,
        prompt_tokens: 0,
        completion_tokens: 0,
        repair_tokens: 0,
        speedup_per_1k_tokens: None,
        blood_profile_summary: None,
        error: Some(reason),
    }
}

/// Runs a multi-language empirical benchmark & tokenomics arena against a single immutable baseline oracle.
///
/// Candidates come from `source_files`, else from `candidates_file` (a JSON batch), else from
/// `proposer` (one request per language, so tokens can be attributed), else from the baseline
/// itself. `proposer` also gets the chance to repair what fails.
pub fn run_arena(
    cfg: &ArenaConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
    candidates_file: Option<&Path>,
    proposer: Option<&dyn Proposer>,
) -> Result<ArenaReport, String> {
    run_arena_with_policy(cfg, source_files, candidates_file, proposer, false)
}

/// [`run_arena`] that, when `allow_unsandboxed`, runs generated code in strict mode even if the
/// host cannot isolate it.
pub fn run_arena_with_policy(
    cfg: &ArenaConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
    candidates_file: Option<&Path>,
    proposer: Option<&dyn Proposer>,
    allow_unsandboxed: bool,
) -> Result<ArenaReport, String> {
    let never = AtomicBool::new(false);
    run_arena_live(
        cfg,
        source_files,
        candidates_file,
        proposer,
        allow_unsandboxed,
        &never,
        |_| {},
    )
}

/// [`run_arena`] that tells `on_progress` what it is doing and stops soon after `cancel` is set.
///
/// The step in progress is finished first. A stopped arena keeps what it measured, marks the rest
/// as [`CANCELLED`] and names no winner, because not everybody took part.
pub fn run_arena_cancellable(
    cfg: &ArenaConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
    candidates_file: Option<&Path>,
    proposer: Option<&dyn Proposer>,
    cancel: &AtomicBool,
    on_progress: impl Fn(ArenaProgress),
) -> Result<ArenaReport, String> {
    run_arena_live(
        cfg,
        source_files,
        candidates_file,
        proposer,
        false,
        cancel,
        on_progress,
    )
}

/// Everything [`run_arena_with_policy`] and [`run_arena_cancellable`] offer, together.
pub fn run_arena_live(
    cfg: &ArenaConfig,
    source_files: &[(Language, Option<Backend>, PathBuf)],
    candidates_file: Option<&Path>,
    proposer: Option<&dyn Proposer>,
    allow_unsandboxed: bool,
    cancel: &AtomicBool,
    on_progress: impl Fn(ArenaProgress),
) -> Result<ArenaReport, String> {
    let isolation = crate::sandbox::sandbox_status()
        .require_for_candidate(cfg.security_profile, allow_unsandboxed);
    // Explicit entries are trusted, but a replacement from a repair turn is model code.
    let proposer = if source_files.is_empty() {
        if candidates_file.is_some() || proposer.is_some() {
            isolation?;
        }
        proposer
    } else {
        proposer.filter(|_| isolation.is_ok())
    };
    let cancelled = || cancel.load(Ordering::Relaxed);
    let _lock = crate::compiler::lock_workspace(&cfg.workspace_dir)?;
    let corpus = Corpus::for_search(&cfg.corpus)?;
    let tc = ToolchainStatus::detect();
    let baseline_code = fs::read_to_string(&cfg.baseline_source).map_err(|e| {
        format!(
            "failed reading baseline {}: {e}",
            cfg.baseline_source.display()
        )
    })?;

    let allow_unsafe = cfg.security_profile.allow_unsafe_rust();
    let base_adapter = adapter_for(cfg.baseline_language);
    if !base_adapter.is_available(&tc) {
        return Err(format!(
            "baseline language `{}` compiler not installed on host",
            cfg.baseline_language.as_str()
        ));
    }

    if cancelled() {
        return Err(CANCELLED.into());
    }
    let base_dir = cfg.workspace_dir.join("baseline");
    let base_backend = base_adapter.default_backend(&tc);
    let base_art = compile_candidate_with_toolchain(
        &base_dir,
        "arena_baseline",
        cfg.baseline_language,
        base_backend,
        &baseline_code,
        &tc,
        allow_unsafe,
    )
    .map_err(|e| format!("arena baseline compile failed: {e}"))?;

    let oracle = BaselineOracle::establish_with_scale(
        &base_art.binary_path,
        Some(&base_art.work_dir),
        cfg.baseline_language,
        base_art.binary_bytes,
        &corpus,
        cfg.warmup_runs,
        cfg.bench_runs,
        cfg.timeout_ms,
        cfg.bench_scale,
    )?;

    let prepare_ground = || {
        DuelGround::prepare_scaled(
            &base_art.binary_path,
            cfg.baseline_language,
            &cfg.corpus,
            cfg.bench_runs,
            cfg.timeout_ms,
            cfg.bench_scale,
        )
    };
    let duel_ground = prepare_ground()?;
    // Ready before anything is spent on candidates, so a failure here cannot lose their results.
    let second_ground = prepare_ground()?;

    let tracker = RunTokenTracker::new();
    let mut entries = Vec::new();
    let mut finalists = Vec::new();
    // (proposal, initial_gen_prompt_tokens, initial_gen_completion_tokens)
    let mut proposals: Vec<(CandidateProposal, u64, u64)> = Vec::new();

    // 1. Explicit candidate source files (e.g. `--entry blood:path/main.blood --entry c:path/main.c`)
    for (idx, (lang, backend_opt, path)) in source_files.iter().enumerate() {
        let backend = backend_opt.unwrap_or_else(|| adapter_for(*lang).default_backend(&tc));
        let id = format!("P{}", idx + 1);
        let code = match fs::read_to_string(path) {
            Ok(code) => code,
            Err(e) => {
                entries.push(failed_entry(
                    id,
                    *lang,
                    backend,
                    format!("failed reading arena entry {}: {e}", path.display()),
                ));
                continue;
            }
        };
        let prop = CandidateProposal {
            id,
            language: *lang,
            backend,
            strategy: path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("entry")
                .to_string(),
            hypothesis: format!("Arena entry from {}", path.display()),
            invariants: vec!["Bit-exact framed ABI SHA-256 parity".into()],
            source_code: code,
        };
        proposals.push((prop, 0, 0));
    }

    // 2. Optional candidates JSON file
    if source_files.is_empty()
        && let Some(cfile) = candidates_file
    {
        let raw = fs::read_to_string(cfile)
            .map_err(|e| format!("failed reading candidates file {}: {e}", cfile.display()))?;
        let batch = parse_and_validate_batch(&raw, allow_unsafe).map_err(|e| e.to_string())?;
        proposals = batch.candidates.into_iter().map(|p| (p, 0, 0)).collect();
    }

    if source_files.is_empty() && candidates_file.is_none() {
        for (idx, &lang) in cfg.languages.iter().enumerate() {
            let ad = adapter_for(lang);
            let backend = ad.default_backend(&tc);
            let id = format!("P{}", idx + 1);
            if !ad.is_available(&tc) {
                entries.push(failed_entry(
                    id,
                    lang,
                    backend,
                    format!("{} compiler not installed on host", lang.as_str()),
                ));
                continue;
            }
            let Some(proposer) = proposer else {
                if lang == cfg.baseline_language {
                    proposals.push((
                        CandidateProposal {
                            id,
                            language: lang,
                            backend,
                            strategy: format!("baseline_{}", backend.as_str()),
                            hypothesis: "Baseline reference under target backend".into(),
                            invariants: vec!["Bit-exact framed ABI SHA-256 parity".into()],
                            source_code: baseline_code.clone(),
                        },
                        0,
                        0,
                    ));
                } else {
                    entries.push(failed_entry(id, lang, backend, "no offline candidate for this language; supply --entry or --candidates-file".into()));
                }
                continue;
            };
            if cancelled() {
                entries.push(failed_entry(id, lang, backend, CANCELLED.into()));
                continue;
            }
            let lang_key = lang.as_str().to_string();
            let before_gen = tracker
                .snapshot()
                .per_language
                .get(&lang_key)
                .cloned()
                .unwrap_or_default();
            let generated = proposer.rewrite(
                &Challenge {
                    id: &id,
                    language: lang,
                    backend,
                    baseline_language: cfg.baseline_language,
                    baseline_code: &baseline_code,
                    allow_unsafe,
                },
                &tracker,
            );
            let after_gen = tracker
                .snapshot()
                .per_language
                .get(&lang_key)
                .cloned()
                .unwrap_or_default();
            let gen_p = after_gen
                .prompt_tokens
                .saturating_sub(before_gen.prompt_tokens);
            let gen_c = after_gen
                .completion_tokens
                .saturating_sub(before_gen.completion_tokens);
            match generated {
                Ok(prop) if prop.id == id && prop.language == lang && prop.backend == backend => {
                    proposals.push((prop, gen_p, gen_c))
                }
                other => {
                    let reason = other.err().unwrap_or_else(|| {
                        "generator changed the requested id, language or backend".into()
                    });
                    entries.push(ArenaEntry {
                        prompt_tokens: gen_p,
                        completion_tokens: gen_c,
                        ..failed_entry(id, lang, backend, reason)
                    });
                }
            }
        }
    }

    let total = entries.len() + proposals.len();
    on_progress(ArenaProgress::Started { total });
    let mut told = 0;
    let mut tell_finished = |entries: &[ArenaEntry]| {
        for entry in &entries[told..] {
            told += 1;
            on_progress(ArenaProgress::EntryFinished {
                done: told,
                total,
                entry: Box::new(entry.clone()),
            });
        }
    };

    for (slot, (mut proposal, gen_prompt_tok, gen_comp_tok)) in proposals.into_iter().enumerate() {
        tell_finished(&entries);
        let ad = adapter_for(proposal.language);
        let lang_key = proposal.language.as_str().to_string();
        let before_tok = tracker
            .snapshot()
            .per_language
            .get(&lang_key)
            .cloned()
            .unwrap_or_default();

        let rejection = if cancelled() {
            Some(CANCELLED.into())
        } else if !ad.is_available(&tc) {
            Some(format!(
                "{} compiler not installed on host",
                proposal.language.as_str()
            ))
        } else {
            validate_candidate(&proposal, allow_unsafe)
                .err()
                .map(|e| e.to_string())
        };
        if let Some(reason) = rejection {
            entries.push(ArenaEntry {
                strategy: proposal.strategy,
                prompt_tokens: gen_prompt_tok,
                completion_tokens: gen_comp_tok,
                ..failed_entry(proposal.id, proposal.language, proposal.backend, reason)
            });
            continue;
        }

        on_progress(ArenaProgress::EntryStarted {
            id: proposal.id.clone(),
            language: proposal.language,
            backend: proposal.backend,
        });
        let repairer = |attempt: u32| proposer.filter(|_| attempt < cfg.max_repair_attempts);
        let mut attempt = 0u32;
        let eval_res = loop {
            if cancelled() {
                break Err((CANCELLED.to_string(), attempt));
            }
            let work_dir = cfg.workspace_dir.join(format!(
                "arena_{slot}_{}_{}_r{attempt}",
                proposal.id,
                proposal.language.as_str()
            ));
            let crate_name = format!(
                "rf_arena_{slot}_{}_{}_r{attempt}",
                proposal.id.to_ascii_lowercase(),
                proposal.language.as_str()
            );
            match compile_candidate_with_toolchain(
                &work_dir,
                &crate_name,
                proposal.language,
                proposal.backend,
                &proposal.source_code,
                &tc,
                allow_unsafe,
            ) {
                Ok(art) => {
                    let gate1 = oracle.verify_gate1_with_policy(
                        art.gate1_binary(),
                        &corpus,
                        proposal.language,
                        !allow_unsafe,
                    );
                    let Some(proposer) = repairer(attempt).filter(|_| !gate1.passed) else {
                        break Ok((art, gate1, attempt));
                    };
                    if cancelled() {
                        break Err((CANCELLED.to_string(), attempt));
                    }
                    let reason = crate::oracle::runtime_feedback(
                        gate1.failure_reason.as_deref().unwrap_or_default(),
                    );
                    attempt += 1;
                    match proposer.repair(
                        &Repair {
                            failing: &proposal,
                            attempt,
                            error_kind: "GATE_1_FAILURE",
                            diagnostic: &reason,
                            counterexample_hex: None,
                            baseline_code: &baseline_code,
                            allow_unsafe,
                        },
                        &tracker,
                    ) {
                        Ok(fixed) if validate_repair_identity(&proposal, &fixed).is_ok() => {
                            proposal = fixed;
                        }
                        _ => break Ok((art, gate1, attempt)),
                    }
                }
                Err(err) => {
                    let err_str = err.to_string();
                    let Some(proposer) = repairer(attempt) else {
                        break Err((err_str, attempt));
                    };
                    if cancelled() {
                        break Err((CANCELLED.to_string(), attempt));
                    }
                    attempt += 1;
                    match proposer.repair(
                        &Repair {
                            failing: &proposal,
                            attempt,
                            error_kind: "COMPILE_ERROR",
                            diagnostic: &crate::compiler::compiler_feedback(&err_str),
                            counterexample_hex: None,
                            baseline_code: &baseline_code,
                            allow_unsafe,
                        },
                        &tracker,
                    ) {
                        Ok(fixed) if validate_repair_identity(&proposal, &fixed).is_ok() => {
                            proposal = fixed;
                        }
                        _ => break Err((err_str, attempt)),
                    }
                }
            }
        };

        let after_tok = tracker
            .snapshot()
            .per_language
            .get(&lang_key)
            .cloned()
            .unwrap_or_default();
        let d_prompt = gen_prompt_tok.saturating_add(
            after_tok
                .prompt_tokens
                .saturating_sub(before_tok.prompt_tokens),
        );
        let d_comp = gen_comp_tok.saturating_add(
            after_tok
                .completion_tokens
                .saturating_sub(before_tok.completion_tokens),
        );
        let d_rep = after_tok
            .repair_tokens
            .saturating_sub(before_tok.repair_tokens);
        let entry_tok_total = d_prompt.saturating_add(d_comp);

        // Measuring is the longest step, so a stop that arrives while compiling skips it. An entry
        // that already failed had nothing left to measure and keeps its reason.
        let eval_res = match eval_res {
            Ok((_, gate1, repairs)) if cancelled() && gate1.passed => {
                Err((CANCELLED.to_string(), repairs))
            }
            other => other,
        };
        match eval_res {
            Ok((art, gate1, repairs)) => {
                let gate1_binary = art.gate1_binary().to_path_buf();
                let mut report = oracle.benchmark_gate2_with_quality(
                    &art.binary_path,
                    Some(&art.work_dir),
                    proposal.language,
                    art.binary_bytes,
                    &corpus,
                    cfg.warmup_runs,
                    cfg.bench_runs,
                    &cfg.weights,
                    gate1,
                    art.budget_warnings,
                    art.warning_count,
                );
                let settled = duel_ground.settle_with_details(
                    &mut report,
                    &gate1_binary,
                    &art.binary_path,
                    proposal.language,
                    !allow_unsafe,
                    &oracle.baseline_telemetry,
                    &cfg.weights,
                );
                let (duel, limit_broken) = settled.map(|(duel, d)| (duel, d.limit_broken)).unzip();
                let speedup = duel.as_ref().map(|d| d.speedup.median);
                let speedup_per_1k = speedup_per_1k(speedup, entry_tok_total);
                if report.score_delta > 0.0 {
                    finalists.push(Finalist {
                        id: proposal.id.clone(),
                        report: report.clone(),
                        checked_bin: gate1_binary,
                        release_bin: art.binary_path,
                    });
                }
                entries.push(ArenaEntry {
                    id: proposal.id,
                    language: proposal.language,
                    backend: proposal.backend,
                    compiler_used: art.compiler_used,
                    safety_guarantee: art.safety_guarantee,
                    strategy: proposal.strategy,
                    gate1_passed: report.gate1.passed,
                    repair_attempts: repairs,
                    compile_ms: art.compile_ms,
                    median_ms: report.telemetry.as_ref().map(|t| t.median_ms),
                    p95_ms: report
                        .telemetry
                        .as_ref()
                        .map(|t| t.p95_ms)
                        .filter(|_| cfg.bench_runs >= MIN_RUNS_FOR_P95),
                    jitter_pct: report.telemetry.as_ref().map(|t| t.jitter_pct),
                    speedup,
                    peak_rss_kb: report
                        .telemetry
                        .as_ref()
                        .map(|t| t.hw.peak_rss_kb)
                        .filter(|&rss| rss > 0),
                    binary_bytes: Some(art.binary_bytes),
                    warning_count: art.warning_count,
                    score_delta: report.score_delta,
                    duel,
                    prompt_tokens: d_prompt,
                    completion_tokens: d_comp,
                    repair_tokens: d_rep,
                    speedup_per_1k_tokens: speedup_per_1k,
                    blood_profile_summary: report
                        .telemetry
                        .as_ref()
                        .and_then(|t| t.hw.blood_profile_summary.clone()),
                    error: report.gate1.failure_reason.or(limit_broken.flatten()),
                });
            }
            Err((err_str, repairs)) => {
                entries.push(ArenaEntry {
                    compiler_used: if err_str == CANCELLED {
                        "unavailable".into()
                    } else {
                        "compile-failed".into()
                    },
                    safety_guarantee: ad.safety_label(proposal.backend, !allow_unsafe).into(),
                    strategy: proposal.strategy,
                    repair_attempts: repairs,
                    prompt_tokens: d_prompt,
                    completion_tokens: d_comp,
                    repair_tokens: d_rep,
                    ..failed_entry(proposal.id, proposal.language, proposal.backend, err_str)
                });
            }
        }
    }

    tell_finished(&entries);
    if !source_files.is_empty() || candidates_file.is_none() {
        entries.sort_by_key(|e| e.id.strip_prefix('P').and_then(|s| s.parse::<usize>().ok()));
    }
    let winner_id = if any_cancelled(&entries) {
        None
    } else {
        confirm_winner(
            cfg,
            &oracle,
            &second_ground,
            &mut entries,
            finalists,
            cancelled,
        )
    };

    let best_by_goal = if any_cancelled(&entries) {
        BestByGoal::default()
    } else {
        BestByGoal::among(&entries, &oracle.baseline_telemetry)
    };

    Ok(ArenaReport {
        target_name: cfg.target_name.clone(),
        security_profile: cfg.security_profile,
        corpus_profile: cfg.corpus.profile.as_str().into(),
        corpus_frames: corpus.frames.len(),
        bench_scale: cfg.bench_scale,
        baseline_language: cfg.baseline_language,
        baseline_sha256: oracle.expected_sha256,
        baseline_ms: oracle.baseline_telemetry.median_ms,
        baseline_rss_kb: oracle.baseline_telemetry.hw.peak_rss_kb,
        baseline_bytes: oracle.baseline_telemetry.binary_bytes,
        toolchain: tc,
        entries,
        total_tokens: tracker.snapshot(),
        winner_id,
        best_by_goal,
    })
}

fn speedup_per_1k(speedup: Option<f64>, tokens: u64) -> Option<f64> {
    speedup
        .filter(|_| tokens > 0)
        .map(|s| s / (tokens as f64 / 1000.0))
}

/// What a second duel needs from an entry that scored.
struct Finalist {
    id: String,
    report: EvalReport,
    checked_bin: PathBuf,
    release_bin: PathBuf,
}

/// The best score may be luck, so its entry duels again on other inputs and keeps that result.
/// Whoever leads after it does the same, until the leader is one that repeated its gain. A leader
/// that could not repeat it because the arena was stopped is marked as cancelled.
fn confirm_winner(
    cfg: &ArenaConfig,
    oracle: &BaselineOracle,
    ground: &DuelGround,
    entries: &mut [ArenaEntry],
    mut finalists: Vec<Finalist>,
    cancelled: impl Fn() -> bool,
) -> Option<String> {
    loop {
        let best = entries
            .iter_mut()
            .filter(|e| e.gate1_passed && e.score_delta > 0.0)
            .max_by(|a, b| a.score_delta.total_cmp(&b.score_delta))?;
        let Some(index) = finalists.iter().position(|f| f.id == best.id) else {
            return Some(best.id.clone());
        };
        if cancelled() {
            best.error = Some(CANCELLED.into());
            return None;
        }
        let mut finalist = finalists.swap_remove(index);
        let report = &mut finalist.report;
        let settled = ground.settle_with_details(
            report,
            &finalist.checked_bin,
            &finalist.release_bin,
            best.language,
            !cfg.security_profile.allow_unsafe_rust(),
            &oracle.baseline_telemetry,
            &cfg.weights,
        );
        let (duel, limit_broken) = settled.map(|(duel, d)| (duel, d.limit_broken)).unzip();
        best.duel = duel;
        best.gate1_passed = report.gate1.passed;
        best.error = report
            .gate1
            .failure_reason
            .clone()
            .or(limit_broken.flatten());
        best.score_delta = report.score_delta;
        best.speedup = best.duel.as_ref().map(|d| d.speedup.median);
        best.speedup_per_1k_tokens = speedup_per_1k(
            best.speedup,
            best.prompt_tokens.saturating_add(best.completion_tokens),
        );
    }
}

pub fn save_arena_json(report: &ArenaReport, path: &Path) -> Result<(), String> {
    let json = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
    fs::write(path, json).map_err(|e| e.to_string())
}

pub fn save_arena_markdown(report: &ArenaReport, path: &Path) -> Result<(), String> {
    fs::write(path, report.to_markdown()).map_err(|e| e.to_string())
}
