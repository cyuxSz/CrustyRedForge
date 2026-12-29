#![forbid(unsafe_code)]

use crate::ai_client::{
    AiConfig, RunTokenTracker, TokenUsage, generate_candidates_tracked, repair_candidate_tracked,
};
use crate::memory::EvolutionaryMemory;
use koval_core::adapters::adapter_for;
use koval_core::compiler::{
    CompileArtifact, ToolchainStatus, cleanup_losing_candidates, compile_candidate_with_toolchain,
    gc_stale_workspace_artifacts,
};
pub use koval_core::contract::SecurityProfile;
use koval_core::contract::{Backend, CandidateProposal, Language, validate_repair_identity};
use koval_core::corpus::{Corpus, CorpusConfig};
use koval_core::duel::{Duel, DuelDetails, DuelGround, Verdict, proven_score, with_duel_memory};
use koval_core::oracle::{
    BaselineOracle, EvalReport, Gate1Result, ScoreWeights, Telemetry, sha256_hex,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

fn default_bench_scale() -> usize {
    1
}

fn default_gc_keep_window() -> u32 {
    2
}

/// Controls the desired final output language after multi-language exploration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputLanguage {
    #[default]
    Auto,
    Rust,
    Blood,
    Zig,
    C,
    #[serde(alias = "c++")]
    Cpp,
    Rattle,
    Go,
}

impl OutputLanguage {
    pub fn target_lang(self) -> Option<Language> {
        match self {
            Self::Auto => None,
            Self::Rust => Some(Language::Rust),
            Self::Blood => Some(Language::Blood),
            Self::Zig => Some(Language::Zig),
            Self::C => Some(Language::C),
            Self::Cpp => Some(Language::Cpp),
            Self::Rattle => Some(Language::Rattle),
            Self::Go => Some(Language::Go),
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        if s.trim().eq_ignore_ascii_case("auto") {
            return Some(Self::Auto);
        }
        Some(match Language::from_str_opt(s)? {
            Language::Rust => Self::Rust,
            Language::Blood => Self::Blood,
            Language::Zig => Self::Zig,
            Language::C => Self::C,
            Language::Cpp => Self::Cpp,
            Language::Rattle => Self::Rattle,
            Language::Go => Self::Go,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Rust => "rust",
            Self::Blood => "blood",
            Self::Zig => "zig",
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::Rattle => "rattle",
            Self::Go => "go",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopConfig {
    pub target_name: String,
    pub baseline_source: PathBuf,
    pub baseline_language: Language,
    pub workspace_dir: PathBuf,
    pub memory_db: PathBuf,
    pub generations: u32,
    pub beam_width: usize,
    pub max_repair_attempts: u32,
    pub convergence_min_delta: f64,
    pub warmup_runs: usize,
    pub bench_runs: usize,
    #[serde(default = "default_bench_scale")]
    pub bench_scale: usize,
    #[serde(default)]
    pub persistent: bool,
    #[serde(default)]
    pub security_profile: SecurityProfile,
    #[serde(default)]
    pub output_language: OutputLanguage,
    /// Optional explicit set of languages to explore (defaults to `[Rust, Blood]` when empty).
    #[serde(default)]
    pub explore_languages: Vec<Language>,
    #[serde(default = "default_gc_keep_window")]
    pub gc_keep_window: u32,
    pub timeout_ms: u64,
    pub corpus: CorpusConfig,
    pub weights: ScoreWeights,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluatedCandidate {
    pub proposal: CandidateProposal,
    pub compile_ms: f64,
    pub compiler_used: String,
    #[serde(default)]
    pub safety_guarantee: String,
    pub repair_attempts: u32,
    pub report: EvalReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationSummary {
    pub generation: u32,
    pub candidates: Vec<EvaluatedCandidate>,
    pub winner_id: Option<String>,
    pub winner_score: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopStatus {
    #[default]
    Completed,
    NoImprovement,
    OutputLanguageNotMet,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopOutcome {
    #[serde(default)]
    pub status: LoopStatus,
    pub target_name: String,
    pub toolchain: ToolchainStatus,
    /// Of the answers of the original, not of its code.
    pub baseline_sha256: String,
    #[serde(default)]
    pub baseline_source_sha256: String,
    pub baseline_ms: f64,
    pub baseline_rss_kb: u64,
    pub baseline_bytes: u64,
    pub baseline_hw_digest: String,
    pub generations: Vec<GenerationSummary>,
    pub best_score: f64,
    /// How the champion did against the original in turns, on inputs the search never saw.
    /// Missing when there is no champion.
    #[serde(default)]
    pub confirmation: Option<Duel>,
    /// Times, memory and scale behind that confirmation.
    #[serde(default)]
    pub confirmation_details: Option<DuelDetails>,
    /// Finalists that did not hold up in their duel, and why.
    #[serde(default)]
    pub discarded_finalists: Vec<String>,
    /// Falls back to the baseline language when no source is available.
    pub best_language: Language,
    pub best_source_path: Option<PathBuf>,
    pub best_source_code: Option<String>,
    #[serde(default)]
    pub token_usage: TokenUsage,
    #[serde(default)]
    pub disk_reclaimed_bytes: u64,
}

/// Real-time progress events consumed by `koval-ui` or streaming CLI loggers.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ProgressEvent {
    BaselineEstablished {
        sha256: String,
        median_ms: f64,
        rss_kb: u64,
        binary_bytes: u64,
        hw_digest: String,
    },
    GenerationStarted {
        generation: u32,
        total_generations: u32,
    },
    CandidateRepairing {
        generation: u32,
        id: String,
        attempt: u32,
        reason: String,
    },
    CandidateCompiled {
        generation: u32,
        id: String,
        language: String,
        compiler_used: String,
        compile_ms: f64,
    },
    CandidateEvaluated {
        generation: u32,
        candidate: EvaluatedCandidate,
    },
    GenerationFinished {
        summary: GenerationSummary,
    },
    Completed(LoopOutcome),
    Failed(String),
}

#[derive(Debug, Clone)]
struct BeamEntry {
    lang: Language,
    fingerprint: String,
    code: String,
    score: f64,
    source_path: Option<PathBuf>,
    work_dir: Option<PathBuf>,
    hw_digest: String,
    /// What a duel needs; the original has none.
    build: Option<Build>,
}

#[derive(Debug, Clone)]
struct Build {
    from_lang: Language,
    strategy: String,
    hypothesis: String,
    checked_bin: PathBuf,
    release_bin: PathBuf,
    telemetry: Telemetry,
}

fn fingerprint(lang: Language, backend: Backend, compiler: &str, code: &str) -> String {
    format!(
        "{lang:?}/{backend:?}/{compiler}/{}",
        sha256_hex(code.as_bytes())
    )
}

fn retain_distinct(beam: &mut Vec<BeamEntry>) {
    let mut seen = HashSet::new();
    beam.retain(|entry| seen.insert(entry.fingerprint.clone()));
}

struct PreparedCandidate {
    proposal: CandidateProposal,
    artifact: CompileArtifact,
    src_file: PathBuf,
    gate1: Gate1Result,
    repair_attempts: u32,
    created_dirs: Vec<PathBuf>,
}

pub fn run_evolution_loop(cfg: &LoopConfig, ai_cfg: &AiConfig) -> Result<LoopOutcome, String> {
    run_evolution_loop_with_progress(cfg, ai_cfg, |_| {})
}

pub fn run_evolution_loop_with_progress<F>(
    cfg: &LoopConfig,
    ai_cfg: &AiConfig,
    on_event: F,
) -> Result<LoopOutcome, String>
where
    F: FnMut(ProgressEvent) + Send,
{
    run_evolution_loop_cancellable(cfg, ai_cfg, Arc::new(AtomicBool::new(false)), on_event)
}

pub fn run_evolution_loop_cancellable<F>(
    cfg: &LoopConfig,
    ai_cfg: &AiConfig,
    cancel_flag: Arc<AtomicBool>,
    on_event: F,
) -> Result<LoopOutcome, String>
where
    F: FnMut(ProgressEvent) + Send,
{
    run_evolution_with_policy(cfg, ai_cfg, cancel_flag, on_event, false)
}

pub fn run_evolution_with_policy<F>(
    cfg: &LoopConfig,
    ai_cfg: &AiConfig,
    cancel_flag: Arc<AtomicBool>,
    on_event: F,
    allow_unsandboxed: bool,
) -> Result<LoopOutcome, String>
where
    F: FnMut(ProgressEvent) + Send,
{
    let is_cancelled = || cancel_flag.load(Ordering::Relaxed);
    let emitter = Arc::new(Mutex::new(on_event));
    let emit = |ev: ProgressEvent| {
        if let Ok(mut cb) = emitter.lock() {
            cb(ev);
        }
    };
    let finish = |outcome: LoopOutcome| {
        emit(ProgressEvent::Completed(outcome.clone()));
        Ok(outcome)
    };
    let mut outcome = LoopOutcome::empty(cfg);

    if is_cancelled() {
        return finish(outcome);
    }

    if !ai_cfg.dry_run {
        koval_core::sandbox::sandbox_status()
            .require_for_candidate(cfg.security_profile, allow_unsandboxed)?;
    }
    ai_cfg.validate_generation()?;
    let _lock = koval_core::compiler::lock_workspace(&cfg.workspace_dir)?;
    let corpus = Corpus::for_search(&cfg.corpus)?;
    outcome.toolchain = ToolchainStatus::detect();
    if is_cancelled() {
        return finish(outcome);
    }
    let toolchain = &outcome.toolchain;

    let baseline_code = fs::read_to_string(&cfg.baseline_source).map_err(|e| {
        format!(
            "failed reading baseline {}: {e}",
            cfg.baseline_source.display()
        )
    })?;

    let base_dir = cfg.workspace_dir.join("baseline");
    let base_adapter = adapter_for(cfg.baseline_language);
    if !base_adapter.is_available(toolchain) {
        return Err(format!(
            "baseline language `{}` compiler is not installed on host",
            cfg.baseline_language.as_str()
        ));
    }
    let base_backend = base_adapter.default_backend(toolchain);

    let allow_unsafe = cfg.security_profile.allow_unsafe_rust();
    let base_art = compile_candidate_with_toolchain(
        &base_dir,
        "koval_baseline",
        cfg.baseline_language,
        base_backend,
        &baseline_code,
        toolchain,
        allow_unsafe,
    );
    if is_cancelled() {
        return finish(outcome);
    }
    let base_art = base_art.map_err(|e| format!("baseline compile failed: {e}"))?;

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
    );
    if is_cancelled() {
        return finish(outcome);
    }
    let oracle = oracle?;

    let memory = EvolutionaryMemory::open(&cfg.memory_db).map_err(|e| e.to_string())?;
    let run_id = memory
        .start_run(
            &cfg.target_name,
            &oracle.expected_sha256,
            oracle.baseline_telemetry.median_ms,
            oracle.baseline_telemetry.hw.peak_rss_kb,
            oracle.baseline_telemetry.binary_bytes,
        )
        .map_err(|e| e.to_string())?;

    let baseline_hw_digest = oracle.baseline_telemetry.hw.model_digest();
    emit(ProgressEvent::BaselineEstablished {
        sha256: oracle.expected_sha256.clone(),
        median_ms: oracle.baseline_telemetry.median_ms,
        rss_kb: oracle.baseline_telemetry.hw.peak_rss_kb,
        binary_bytes: oracle.baseline_telemetry.binary_bytes,
        hw_digest: baseline_hw_digest.clone(),
    });

    let mut beam = vec![BeamEntry {
        lang: cfg.baseline_language,
        fingerprint: fingerprint(
            cfg.baseline_language,
            base_backend,
            &base_art.compiler_used,
            &baseline_code,
        ),
        code: baseline_code.clone(),
        score: 0.0,
        source_path: Some(cfg.baseline_source.clone()),
        work_dir: Some(base_dir),
        hw_digest: baseline_hw_digest.clone(),
        build: None,
    }];
    let mut best_for_output_lang: Option<BeamEntry> = None;
    let collect_keep_dirs = |beam: &[BeamEntry], best_target: &Option<BeamEntry>| -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = beam.iter().filter_map(|b| b.work_dir.clone()).collect();
        if let Some(wd) = best_target.as_ref().and_then(|b| b.work_dir.clone())
            && !dirs.contains(&wd)
        {
            dirs.push(wd);
        }
        dirs
    };
    let mut explore_languages: Vec<Language> = if cfg.explore_languages.is_empty() {
        let mut defaults = vec![Language::Rust, Language::Blood];
        if !defaults.contains(&cfg.baseline_language) {
            defaults.push(cfg.baseline_language);
        }
        if let Some(out_req) = cfg.output_language.target_lang()
            && !defaults.contains(&out_req)
        {
            defaults.push(out_req);
        }
        defaults
    } else {
        cfg.explore_languages.clone()
    };
    explore_languages.retain(|&l| adapter_for(l).is_available(toolchain));

    let token_tracker = RunTokenTracker::new();
    let mut history = Vec::new();
    const CONVERGENCE_PATIENCE: u32 = 2;
    const PERSISTENT_PATIENCE: u32 = 8;
    let patience = if cfg.persistent {
        PERSISTENT_PATIENCE
    } else {
        CONVERGENCE_PATIENCE
    };
    let effective_min_delta = if cfg.persistent {
        cfg.convergence_min_delta.min(0.25)
    } else {
        cfg.convergence_min_delta
    };
    let total_generations = if cfg.persistent {
        cfg.generations.max(25)
    } else {
        cfg.generations.max(1)
    };
    let mut stagnant_gens: u32 = 0;
    let mut total_reclaimed_bytes: u64 = 0;

    type CandidatePrepErr = Box<(CandidateProposal, String, Vec<PathBuf>)>;

    for generation in 1..=total_generations {
        if is_cancelled() || explore_languages.is_empty() {
            break;
        }

        emit(ProgressEvent::GenerationStarted {
            generation,
            total_generations,
        });

        let learned = memory
            .top_rules_for_target(&cfg.target_name, 8)
            .unwrap_or_default();
        let dead_ends = memory
            .recent_dead_ends_for_target(&cfg.target_name, 8)
            .unwrap_or_default();
        let champion = &beam[0];

        // Select a diverse secondary parent from the active beam (if beam_width >= 2)
        let secondary_parent = beam
            .iter()
            .skip(1)
            .find(|b| b.code != champion.code)
            .map(|b| (b.lang, b.code.as_str(), b.score));

        let secondary_digest = beam
            .iter()
            .skip(1)
            .find(|b| b.code != champion.code)
            .map(|b| {
                format!(
                    "\nCurrent Beam #2: score={:+.1} pts ({}), hw=[{}]",
                    b.score,
                    b.lang.as_str(),
                    b.hw_digest
                )
            })
            .unwrap_or_default();

        let mode_note = match (cfg.persistent, cfg.security_profile) {
            (true, SecurityProfile::Relaxed) => {
                "Mode: PERSISTENT + RELAXED SECURITY (relentless max-perf optimization; unsafe/SIMD allowed; Gate 1 bit-exact SHA-256 still mandatory)"
            }
            (true, SecurityProfile::Strict) => {
                "Mode: PERSISTENT + STRICT SECURITY (relentless optimization while preserving #![forbid(unsafe_code)] and all security/bounds/Unicode invariants)"
            }
            (false, SecurityProfile::Relaxed) => {
                "Mode: STANDARD + RELAXED SECURITY (unsafe/SIMD allowed; Gate 1 bit-exact SHA-256 mandatory)"
            }
            (false, SecurityProfile::Strict) => {
                "Mode: STANDARD + STRICT SECURITY (#![forbid(unsafe_code)], preserve all security/bounds/Unicode invariants)"
            }
        };

        let out_lang_note = match cfg.output_language {
            OutputLanguage::Auto => {
                "Target output language: AUTO (best bit-exact champion across active exploration languages)"
            }
            OutputLanguage::Rust => {
                "Target output language: RUST (intermediate cross-language exploration allowed; final champion MUST be optimized Rust)"
            }
            OutputLanguage::Blood => {
                "Target output language: BLOOD (intermediate cross-language exploration allowed; final champion MUST be optimized Blood)"
            }
            OutputLanguage::Zig => {
                "Target output language: ZIG (intermediate cross-language exploration allowed; final champion MUST be optimized Zig)"
            }
            OutputLanguage::C => {
                "Target output language: C (intermediate cross-language exploration allowed; final champion MUST be optimized C passing ASan+UBSan)"
            }
            OutputLanguage::Cpp => {
                "Target output language: C++ (intermediate cross-language exploration allowed; final champion MUST be optimized C++ passing ASan+UBSan)"
            }
            OutputLanguage::Rattle => {
                "Target output language: RATTLE (intermediate cross-language exploration allowed; final champion MUST be optimized Rattle)"
            }
            OutputLanguage::Go => {
                "Target output language: GO (intermediate cross-language exploration allowed; final champion MUST be optimized Go)"
            }
        };

        let explore_names = explore_languages
            .iter()
            .map(|l| l.as_str())
            .collect::<Vec<_>>()
            .join(", ");

        let mut telemetry_summary = format!(
            "{mode_note}\n\
{out_lang_note}\n\
Active exploration languages: [{explore_names}]\n\
Corpus profile: {} ({} frames, bench_scale={})\n\
Baseline: median={:.3}ms (p95={:.3}ms, std={:.3}ms, jitter={:.1}%), bin={}B, hw=[{}]\n\
Current Beam #1: score={:+.1} pts ({}), hw=[{}]{secondary_digest}",
            cfg.corpus.profile.as_str(),
            corpus.frames.len(),
            cfg.bench_scale,
            oracle.baseline_telemetry.median_ms,
            oracle.baseline_telemetry.p95_ms,
            oracle.baseline_telemetry.stddev_ms,
            oracle.baseline_telemetry.jitter_pct,
            oracle.baseline_telemetry.binary_bytes,
            baseline_hw_digest,
            champion.score,
            champion.lang.as_str(),
            champion.hw_digest
        );
        if let Some(goal) = cfg.weights.describe() {
            telemetry_summary.push_str("\nGoal: ");
            telemetry_summary.push_str(&goal);
        }

        if is_cancelled() {
            break;
        }
        let batch = generate_candidates_tracked(
            ai_cfg,
            generation,
            champion.lang,
            &champion.code,
            secondary_parent,
            &telemetry_summary,
            &learned,
            &dead_ends,
            &explore_languages,
            allow_unsafe,
            stagnant_gens,
            cfg.persistent,
            Some(&token_tracker),
        );
        if is_cancelled() {
            break;
        }
        let mut batch = batch?;
        // File and model batches can both ignore the requested languages.
        if !cfg.explore_languages.is_empty() {
            batch
                .candidates
                .retain(|p| explore_languages.contains(&p.language));
        }

        // Phase A (Parallel): Compile + Gate 1 Bit-Exact (with ASan/UBSan/ReleaseSafe policy) + Self-Healing Repair Loop
        let mut compile_errors: Vec<(CandidateProposal, String, Vec<PathBuf>)> = Vec::new();
        let mut prepared: Vec<PreparedCandidate> = Vec::new();

        let results: Vec<Result<PreparedCandidate, CandidatePrepErr>> = thread::scope(|s| {
            let mut handles = Vec::new();
            for (slot, initial_proposal) in batch.candidates.into_iter().enumerate() {
                let ws = cfg.workspace_dir.clone();
                let tc_ref = toolchain;
                let max_repairs = cfg.max_repair_attempts;
                let oracle_ref = &oracle;
                let corpus_ref = &corpus;
                let ai_ref = ai_cfg;
                let base_code_ref = &baseline_code;
                let tracker_ref = &token_tracker;
                let emitter_clone = Arc::clone(&emitter);
                let cancel_clone = Arc::clone(&cancel_flag);
                let fallback_prop = initial_proposal.clone();

                let handle = s.spawn(move || {
                    let emit_local = |ev: ProgressEvent| {
                        if let Ok(mut cb) = emitter_clone.lock() {
                            cb(ev);
                        }
                    };

                    let mut proposal = initial_proposal;
                    let mut created_dirs = Vec::new();
                    if !adapter_for(proposal.language).is_available(tc_ref) {
                        return Err(Box::new((
                            proposal.clone(),
                            format!(
                                "{} compiler not installed on host",
                                proposal.language.as_str()
                            ),
                            created_dirs,
                        )));
                    }

                    let mut attempt: u32 = 0;
                    loop {
                        if cancel_clone.load(Ordering::Relaxed) {
                            return Err(Box::new((
                                proposal,
                                "cancelled by user".into(),
                                created_dirs,
                            )));
                        }

                        let cand_dir =
                            ws.join(format!("gen_{generation}_{slot}{}_r{attempt}", proposal.id));
                        created_dirs.push(cand_dir.clone());
                        let crate_name = format!(
                            "rf_g{}_{slot}{}_r{attempt}",
                            generation,
                            proposal.id.to_lowercase()
                        );
                        let src_file = cand_dir
                            .join("src")
                            .join(format!("main.{}", proposal.language.extension()));

                        match compile_candidate_with_toolchain(
                            &cand_dir,
                            &crate_name,
                            proposal.language,
                            proposal.backend,
                            &proposal.source_code,
                            tc_ref,
                            allow_unsafe,
                        ) {
                            Ok(artifact) => {
                                emit_local(ProgressEvent::CandidateCompiled {
                                    generation,
                                    id: proposal.id.clone(),
                                    language: proposal.language.as_str().into(),
                                    compiler_used: artifact.compiler_used.clone(),
                                    compile_ms: artifact.compile_ms,
                                });

                                let gate1 = oracle_ref.verify_gate1_with_policy(
                                    artifact.gate1_binary(),
                                    corpus_ref,
                                    proposal.language,
                                    !allow_unsafe,
                                );
                                if gate1.passed
                                    || attempt >= max_repairs
                                    || !ai_ref.has_live_llm()
                                    || cancel_clone.load(Ordering::Relaxed)
                                {
                                    return Ok(PreparedCandidate {
                                        proposal,
                                        artifact,
                                        src_file,
                                        gate1,
                                        repair_attempts: attempt,
                                        created_dirs,
                                    });
                                }

                                // Gate 1 failed and we have repair turns remaining
                                let reason = koval_core::oracle::runtime_feedback(
                                    gate1.failure_reason.as_deref().unwrap_or_default(),
                                );
                                attempt += 1;
                                emit_local(ProgressEvent::CandidateRepairing {
                                    generation,
                                    id: proposal.id.clone(),
                                    attempt,
                                    reason: reason.clone(),
                                });

                                match repair_candidate_tracked(
                                    ai_ref,
                                    &proposal,
                                    attempt,
                                    "GATE_1_FAILURE",
                                    &reason,
                                    None,
                                    base_code_ref,
                                    allow_unsafe,
                                    Some(tracker_ref),
                                ) {
                                    Ok(fixed) => {
                                        if validate_repair_identity(&proposal, &fixed).is_ok() {
                                            proposal = fixed;
                                        } else {
                                            return Ok(PreparedCandidate {
                                                proposal,
                                                artifact,
                                                src_file,
                                                gate1,
                                                repair_attempts: attempt,
                                                created_dirs,
                                            });
                                        }
                                    }
                                    Err(_) => {
                                        return Ok(PreparedCandidate {
                                            proposal,
                                            artifact,
                                            src_file,
                                            gate1,
                                            repair_attempts: attempt,
                                            created_dirs,
                                        });
                                    }
                                }
                            }
                            Err(err) => {
                                let err_str = err.to_string();
                                if attempt >= max_repairs
                                    || !ai_ref.has_live_llm()
                                    || cancel_clone.load(Ordering::Relaxed)
                                {
                                    return Err(Box::new((proposal, err_str, created_dirs)));
                                }
                                attempt += 1;
                                emit_local(ProgressEvent::CandidateRepairing {
                                    generation,
                                    id: proposal.id.clone(),
                                    attempt,
                                    reason: "compile error".into(),
                                });
                                match repair_candidate_tracked(
                                    ai_ref,
                                    &proposal,
                                    attempt,
                                    "COMPILE_ERROR",
                                    &err_str,
                                    None,
                                    base_code_ref,
                                    allow_unsafe,
                                    Some(tracker_ref),
                                ) {
                                    Ok(fixed) => {
                                        if validate_repair_identity(&proposal, &fixed).is_ok() {
                                            proposal = fixed;
                                        } else {
                                            return Err(Box::new((
                                                proposal,
                                                format!("{err_str} (repair drifted identity)"),
                                                created_dirs,
                                            )));
                                        }
                                    }
                                    Err(_) => {
                                        return Err(Box::new((proposal, err_str, created_dirs)));
                                    }
                                }
                            }
                        }
                    }
                });
                handles.push((fallback_prop, handle));
            }

            handles
                .into_iter()
                .map(|(fallback_prop, h)| match h.join() {
                    Ok(res) => res,
                    Err(_) => Err(Box::new((
                        fallback_prop,
                        "candidate worker thread panicked (isolated)".into(),
                        Vec::new(),
                    ))),
                })
                .collect()
        });

        let mut gen_created_dirs: Vec<PathBuf> = Vec::new();
        for res in results {
            match res {
                Ok(p) => {
                    gen_created_dirs.extend(p.created_dirs.iter().cloned());
                    prepared.push(p);
                }
                Err(boxed) => {
                    let (prop, msg, dirs) = *boxed;
                    gen_created_dirs.extend(dirs.iter().cloned());
                    compile_errors.push((prop, msg, dirs));
                }
            }
        }

        if is_cancelled() {
            let keep_dirs = collect_keep_dirs(&beam, &best_for_output_lang);
            cleanup_losing_candidates(&gen_created_dirs, &keep_dirs);
            break;
        }

        for (prop, msg, _) in compile_errors {
            let _ = memory.record_dead_end(
                &cfg.target_name,
                prop.language.as_str(),
                &prop.strategy,
                &msg,
                None,
            );
        }

        // Phase B (Strictly Sequential): Isolated Gate 2 Benchmarking so hardware metrics never contend
        let mut evaluated = Vec::with_capacity(prepared.len());
        let prev_best_score = beam[0].score;
        let prev_best_lang = beam[0].lang;
        let mut cancelled_in_gen = false;

        for prep in prepared {
            if is_cancelled() {
                cancelled_in_gen = true;
                break;
            }

            let report = oracle.benchmark_gate2_with_quality(
                &prep.artifact.binary_path,
                Some(&prep.artifact.work_dir),
                prep.proposal.language,
                prep.artifact.binary_bytes,
                &corpus,
                cfg.warmup_runs,
                cfg.bench_runs,
                &cfg.weights,
                prep.gate1,
                prep.artifact.budget_warnings.clone(),
                prep.artifact.warning_count,
            );
            // Stopping kills the running job, which says nothing about the candidate.
            if !report.gate1.passed && is_cancelled() {
                cancelled_in_gen = true;
                break;
            }

            let _ = memory.record_candidate(
                run_id,
                generation,
                &prep.proposal.id,
                prep.proposal.language.as_str(),
                prep.proposal.backend.as_str(),
                &prep.proposal.strategy,
                report.gate1.passed,
                report.score_delta,
                report.telemetry.as_ref().map(|t| t.median_ms),
                report.telemetry.as_ref().map(|t| t.hw.peak_rss_kb),
                report.telemetry.as_ref().map(|t| t.binary_bytes),
                &prep.proposal.source_code,
            );

            if !report.gate1.passed {
                let _ = memory.record_gate_failure(
                    &cfg.target_name,
                    prep.proposal.language.as_str(),
                    &prep.proposal.strategy,
                    &report.gate1,
                );
            } else if let Some(tel) = &report.telemetry {
                if report.score_delta > prev_best_score {
                    let lat_pct = if oracle.baseline_telemetry.median_ms > 0.0 {
                        (oracle.baseline_telemetry.median_ms - tel.median_ms)
                            / oracle.baseline_telemetry.median_ms
                            * 100.0
                    } else {
                        0.0
                    };
                    let rss_pct =
                        if oracle.baseline_telemetry.hw.peak_rss_kb > 0 && tel.hw.peak_rss_kb > 0 {
                            (oracle.baseline_telemetry.hw.peak_rss_kb as f64
                                - tel.hw.peak_rss_kb as f64)
                                / oracle.baseline_telemetry.hw.peak_rss_kb as f64
                                * 100.0
                        } else {
                            0.0
                        };
                    memory
                        .record_hint(
                            &cfg.target_name,
                            prev_best_lang.as_str(),
                            prep.proposal.language.as_str(),
                            &prep.proposal.strategy,
                            &prep.proposal.hypothesis,
                            report.score_delta,
                            lat_pct,
                            rss_pct,
                        )
                        .map_err(|e| e.to_string())?;
                }

                let mut digest = tel.hw.model_digest();
                if tel.warning_count > 0 {
                    digest.push_str(&format!(", warnings={}", tel.warning_count));
                }
                if let Some(rss_w) = &tel.rss_regression_warning {
                    digest.push_str(&format!(", rss_alert=[{rss_w}]"));
                }

                let entry = BeamEntry {
                    lang: prep.proposal.language,
                    fingerprint: fingerprint(
                        prep.proposal.language,
                        prep.proposal.backend,
                        &prep.artifact.compiler_used,
                        &prep.proposal.source_code,
                    ),
                    code: prep.proposal.source_code.clone(),
                    score: report.score_delta,
                    source_path: Some(prep.src_file.clone()),
                    work_dir: Some(prep.artifact.work_dir.clone()),
                    hw_digest: digest,
                    build: Some(Build {
                        from_lang: prev_best_lang,
                        strategy: prep.proposal.strategy.clone(),
                        hypothesis: prep.proposal.hypothesis.clone(),
                        checked_bin: prep.artifact.gate1_binary().to_path_buf(),
                        release_bin: prep.artifact.binary_path.clone(),
                        telemetry: tel.clone(),
                    }),
                };
                if let Some(req) = cfg.output_language.target_lang()
                    && entry.lang == req
                    && best_for_output_lang
                        .as_ref()
                        .is_none_or(|prev| entry.score > prev.score)
                {
                    best_for_output_lang = Some(entry.clone());
                }
                beam.push(entry);
            }

            let ev = EvaluatedCandidate {
                proposal: prep.proposal,
                compile_ms: prep.artifact.compile_ms,
                compiler_used: prep.artifact.compiler_used,
                safety_guarantee: prep.artifact.safety_guarantee,
                repair_attempts: prep.repair_attempts,
                report,
            };
            emit(ProgressEvent::CandidateEvaluated {
                generation,
                candidate: ev.clone(),
            });
            evaluated.push(ev);
        }

        // Keep top-K diverse beam sorted by score descending
        beam.sort_by(|a, b| b.score.total_cmp(&a.score));
        retain_distinct(&mut beam);
        beam.truncate(cfg.beam_width.max(1));

        // Clean up losing candidate directories from this generation, plus rolling GC of stale
        // generations & `.shared_target` artifacts older than `cfg.gc_keep_window` behind (never touching baseline).
        let keep_dirs = collect_keep_dirs(&beam, &best_for_output_lang);
        cleanup_losing_candidates(&gen_created_dirs, &keep_dirs);
        let gc_rep = gc_stale_workspace_artifacts(
            &cfg.workspace_dir,
            generation,
            cfg.gc_keep_window,
            &keep_dirs,
        );
        total_reclaimed_bytes = total_reclaimed_bytes.saturating_add(gc_rep.reclaimed_bytes);

        if !evaluated.is_empty() || !cancelled_in_gen {
            let gen_winner = evaluated
                .iter()
                .filter(|e| e.report.gate1.passed)
                .max_by(|a, b| a.report.score_delta.total_cmp(&b.report.score_delta));

            let winner_id = gen_winner.map(|w| w.proposal.id.clone());
            let winner_score = gen_winner
                .map(|w| w.report.score_delta)
                .unwrap_or(beam[0].score);

            let summary = GenerationSummary {
                generation,
                candidates: evaluated,
                winner_id,
                winner_score,
            };
            emit(ProgressEvent::GenerationFinished {
                summary: summary.clone(),
            });
            history.push(summary);
        }

        if cancelled_in_gen {
            break;
        }

        let improvement = beam[0].score - prev_best_score;
        if generation > 1 {
            if improvement < effective_min_delta {
                stagnant_gens += 1;
                if stagnant_gens >= patience {
                    break;
                }
            } else {
                stagnant_gens = 0;
            }
        }
    }

    let wanted = cfg.output_language.target_lang();
    let mut seen = HashSet::new();
    let finalists: Vec<_> = best_for_output_lang
        .iter()
        .chain(&beam)
        .filter(|b| wanted.is_none_or(|lang| b.lang == lang))
        .filter(|b| b.build.is_some() && seen.insert(&b.fingerprint))
        .collect();
    // Stopping a persistent search is a normal way to end it, so its finalists still get their
    // duel. Stopping after the search always stops.
    let search_was_stopped = cfg.persistent && is_cancelled();
    let stop_duels = || !search_was_stopped && is_cancelled();
    let results = duel_finalists(
        cfg,
        &oracle,
        &finalists,
        &memory,
        stop_duels,
        &mut outcome.discarded_finalists,
    )?;
    outcome.baseline_sha256 = oracle.expected_sha256;
    outcome.baseline_source_sha256 = sha256_hex(baseline_code.as_bytes());
    outcome.baseline_ms = oracle.baseline_telemetry.median_ms;
    outcome.baseline_rss_kb = oracle.baseline_telemetry.hw.peak_rss_kb;
    outcome.baseline_bytes = oracle.baseline_telemetry.binary_bytes;
    outcome.baseline_hw_digest = baseline_hw_digest;
    outcome.generations = history;
    outcome.token_usage = token_tracker.snapshot();
    outcome.disk_reclaimed_bytes = total_reclaimed_bytes;
    outcome.select(results, wanted, is_cancelled());
    finish(outcome)
}

struct Confirmed<'a> {
    entry: &'a BeamEntry,
    duel: Duel,
    details: Option<DuelDetails>,
    rank: f64,
    score: f64,
}

impl<'a> Confirmed<'a> {
    fn new(
        cfg: &LoopConfig,
        baseline: &Telemetry,
        entry: &'a BeamEntry,
        telemetry: &Telemetry,
        (duel, mut details): (Duel, DuelDetails),
    ) -> Self {
        let (base, measured) = with_duel_memory(baseline, telemetry, &details, &cfg.weights);
        details.limit_broken = cfg.weights.limits.broken(&base, &measured, &duel);
        Self {
            entry,
            score: proven_score(&base, &measured, &duel, &cfg.weights),
            rank: finalist_rank(&cfg.weights, &base, &measured, &duel),
            duel,
            details: Some(details),
        }
    }

    fn limit_broken(&self) -> Option<&str> {
        self.details.as_ref()?.limit_broken.as_deref()
    }
}

impl LoopOutcome {
    fn empty(cfg: &LoopConfig) -> Self {
        Self {
            status: LoopStatus::Cancelled,
            target_name: cfg.target_name.clone(),
            toolchain: ToolchainStatus::default(),
            baseline_sha256: String::new(),
            baseline_source_sha256: String::new(),
            baseline_ms: 0.0,
            baseline_rss_kb: 0,
            baseline_bytes: 0,
            baseline_hw_digest: String::new(),
            generations: Vec::new(),
            best_score: 0.0,
            confirmation: None,
            confirmation_details: None,
            discarded_finalists: Vec::new(),
            best_language: cfg.baseline_language,
            best_source_path: None,
            best_source_code: None,
            token_usage: TokenUsage::default(),
            disk_reclaimed_bytes: 0,
        }
    }

    fn select(&mut self, results: Vec<Confirmed<'_>>, wanted: Option<Language>, cancelled: bool) {
        // A completed translation can trade speed for language. A stop keeps only gains.
        let best = results
            .into_iter()
            .filter(|r| !cancelled || r.score > 0.0)
            .reduce(|best, next| if next.rank > best.rank { next } else { best });
        self.status = if cancelled {
            LoopStatus::Cancelled
        } else if best.is_some() {
            LoopStatus::Completed
        } else if wanted.is_some_and(|lang| lang != self.best_language) {
            LoopStatus::OutputLanguageNotMet
        } else {
            LoopStatus::NoImprovement
        };
        if let Some(best) = best {
            self.best_score = best.score;
            self.confirmation = Some(best.duel);
            self.confirmation_details = best.details;
            self.best_language = best.entry.lang;
            self.best_source_path = best.entry.source_path.clone();
            self.best_source_code = Some(best.entry.code.clone());
        }
    }
}

/// What a finalist is chosen by. A search for time alone counts only the gain the interval
/// guarantees, with the same penalties as any other score.
fn finalist_rank(
    weights: &ScoreWeights,
    baseline: &Telemetry,
    candidate: &Telemetry,
    duel: &Duel,
) -> f64 {
    let mut counted = duel.clone();
    if weights.latency > 0.0
        && weights.memory == 0.0
        && weights.binary_size == 0.0
        && weights.cpu_cycles == 0.0
    {
        counted.speedup.median = counted.speedup.low;
    }
    proven_score(baseline, candidate, &counted, weights)
}

fn duel_finalists<'a>(
    cfg: &LoopConfig,
    oracle: &BaselineOracle,
    finalists: &[&'a BeamEntry],
    memory: &EvolutionaryMemory,
    is_cancelled: impl Fn() -> bool,
    discarded: &mut Vec<String>,
) -> Result<Vec<Confirmed<'a>>, String> {
    let translation = cfg
        .output_language
        .target_lang()
        .is_some_and(|wanted| wanted != cfg.baseline_language);
    let mut ground = None;
    let mut fought = 0;
    let mut results = Vec::new();
    for &finalist in finalists {
        if is_cancelled() {
            break;
        }
        let Some(build) = &finalist.build else {
            continue;
        };
        let ground = match &mut ground {
            Some(ground) => ground,
            empty => match prepare_ground(cfg, oracle) {
                Ok(ready) => empty.insert(ready),
                Err(_) if is_cancelled() => break,
                Err(error) => return Err(error),
            },
        };
        if is_cancelled() {
            break;
        }
        let result = ground.duel_with_details(
            &build.checked_bin,
            &build.release_bin,
            finalist.lang,
            !cfg.security_profile.allow_unsafe_rust(),
        );
        let label = finalist.lang.as_str();
        match result {
            Ok(measured) => {
                fought += 1;
                let baseline = &oracle.baseline_telemetry;
                let result = Confirmed::new(cfg, baseline, finalist, &build.telemetry, measured);
                if let Some(reason) = result.limit_broken() {
                    discarded.push(format!("{label}: {reason}"));
                    continue;
                }
                if result.score <= 0.0 && !translation {
                    let duel = &result.duel;
                    discarded.push(format!("{label}: no gain beyond the noise ({duel})"));
                    continue;
                }
                results.push(result);
            }
            Err(_) if is_cancelled() => break,
            Err(reason) => {
                fought += 1;
                discarded.push(format!("{label}: {reason}"));
            }
        }
    }
    results.sort_by(|a, b| b.rank.total_cmp(&a.rank));
    if fought > 1 && !results.is_empty() && !is_cancelled() {
        confirm_best(
            cfg,
            oracle,
            &mut results,
            translation,
            &is_cancelled,
            discarded,
        )?;
    }
    for result in &results {
        record_rule(cfg, oracle, memory, result)?;
    }
    if let (Some(ground), Some(best)) = (&ground, results.first_mut())
        && !is_cancelled()
        && let (Some(build), Some(details)) = (&best.entry.build, &mut best.details)
    {
        details.heap_requests = ground.heap_requests(&build.release_bin, best.entry.lang);
    }
    Ok(results)
}

fn prepare_ground(cfg: &LoopConfig, oracle: &BaselineOracle) -> Result<DuelGround, String> {
    DuelGround::prepare_scaled(
        &oracle.binary_path,
        cfg.baseline_language,
        &cfg.corpus,
        cfg.bench_runs,
        cfg.timeout_ms,
        cfg.bench_scale,
    )
}

/// The best of several may have been lucky in its duel, so it repeats it on other inputs. When the
/// gain does not hold, the next one gets the chance.
fn confirm_best(
    cfg: &LoopConfig,
    oracle: &BaselineOracle,
    results: &mut Vec<Confirmed<'_>>,
    translation: bool,
    is_cancelled: impl Fn() -> bool,
    discarded: &mut Vec<String>,
) -> Result<(), String> {
    let ground = match prepare_ground(cfg, oracle) {
        Ok(ground) => ground,
        Err(_) if is_cancelled() => return Ok(()),
        Err(error) => return Err(error),
    };
    while let Some(best) = results.first_mut() {
        if is_cancelled() {
            return Ok(());
        }
        let Some(build) = &best.entry.build else {
            return Ok(());
        };
        let label = best.entry.lang.as_str();
        let again = ground.duel_with_details(
            &build.checked_bin,
            &build.release_bin,
            best.entry.lang,
            !cfg.security_profile.allow_unsafe_rust(),
        );
        let reason = match again {
            Err(_) if is_cancelled() => return Ok(()),
            Err(reason) => reason,
            Ok(measured) => {
                let baseline = &oracle.baseline_telemetry;
                let again = Confirmed::new(cfg, baseline, best.entry, &build.telemetry, measured);
                let limit = again.limit_broken().map(str::to_owned);
                if limit.is_none() && (again.score > 0.0 || translation) {
                    // Keeps its place: the others were not measured again.
                    *best = Confirmed {
                        rank: best.rank,
                        ..again
                    };
                    return Ok(());
                }
                limit.unwrap_or_else(|| {
                    format!("the gain did not repeat in a second duel ({})", again.duel)
                })
            }
        };
        discarded.push(format!("{label}: {reason}"));
        results.remove(0);
    }
    Ok(())
}

fn record_rule(
    cfg: &LoopConfig,
    oracle: &BaselineOracle,
    memory: &EvolutionaryMemory,
    result: &Confirmed<'_>,
) -> Result<(), String> {
    let Some(build) = &result.entry.build else {
        return Ok(());
    };
    if result.score <= 0.0 || result.duel.verdict != Verdict::Faster {
        return Ok(());
    }
    let baseline = &oracle.baseline_telemetry;
    let (base, rss) = result.details.as_ref().map_or(
        (baseline.hw.peak_rss_kb, build.telemetry.hw.peak_rss_kb),
        |details| {
            let (base, cand) = with_duel_memory(baseline, &build.telemetry, details, &cfg.weights);
            (base.hw.peak_rss_kb, cand.hw.peak_rss_kb)
        },
    );
    let rss_pct = if base > 0 && rss > 0 {
        100.0 * (1.0 - rss as f64 / base as f64)
    } else {
        0.0
    };
    memory
        .record_verified_rule(
            &cfg.target_name,
            build.from_lang.as_str(),
            result.entry.lang.as_str(),
            &build.strategy,
            &build.hypothesis,
            result.score,
            100.0 * (1.0 - 1.0 / result.duel.speedup.median),
            rss_pct,
        )
        .map_err(|e| e.to_string())
}

pub fn save_outcome_json(outcome: &LoopOutcome, out_path: &Path) -> Result<(), String> {
    let json = serde_json::to_string_pretty(outcome).map_err(|e| e.to_string())?;
    fs::write(out_path, json).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use koval_core::duel::Interval;

    #[test]
    fn an_outcome_says_how_it_ended_and_only_keeps_what_was_confirmed() {
        let slower = entry("slower", Backend::Llvm);
        let faster = entry("faster", Backend::Llvm);
        let confirmed = |entry, score| Confirmed {
            entry,
            duel: duel(1.1, 1.2),
            details: None,
            rank: score,
            score,
        };
        let end = |results, wanted, cancelled| {
            let mut out = LoopOutcome {
                status: LoopStatus::Completed,
                target_name: String::new(),
                toolchain: ToolchainStatus::default(),
                baseline_sha256: String::new(),
                baseline_source_sha256: String::new(),
                baseline_ms: 0.,
                baseline_rss_kb: 0,
                baseline_bytes: 0,
                baseline_hw_digest: String::new(),
                generations: Vec::new(),
                best_score: 0.,
                confirmation: None,
                confirmation_details: None,
                discarded_finalists: Vec::new(),
                best_language: Language::Rust,
                best_source_path: None,
                best_source_code: None,
                token_usage: TokenUsage::default(),
                disk_reclaimed_bytes: 0,
            };
            out.select(results, wanted, cancelled);
            (out.status, out.best_source_code)
        };
        let both = || vec![confirmed(&slower, -1.), confirmed(&faster, 5.)];
        assert_eq!(
            end(both(), None, false),
            (LoopStatus::Completed, Some("faster".into()))
        );
        assert_eq!(
            end(both(), None, true),
            (LoopStatus::Cancelled, Some("faster".into()))
        );
        assert_eq!(
            end(vec![confirmed(&slower, -1.)], None, true),
            (LoopStatus::Cancelled, None)
        );
        assert_eq!(end(vec![], None, false), (LoopStatus::NoImprovement, None));
        assert_eq!(
            end(vec![], Some(Language::Rust), false),
            (LoopStatus::NoImprovement, None)
        );
        assert_eq!(
            end(vec![], Some(Language::Zig), false),
            (LoopStatus::OutputLanguageNotMet, None)
        );
    }

    fn entry(code: &str, backend: Backend) -> BeamEntry {
        BeamEntry {
            lang: Language::Rust,
            fingerprint: fingerprint(Language::Rust, backend, "rust", code),
            code: code.into(),
            score: 0.,
            source_path: None,
            work_dir: None,
            hw_digest: String::new(),
            build: None,
        }
    }

    fn duel(low: f64, median: f64) -> Duel {
        Duel {
            seed: 1,
            rounds: 9,
            speedup: Interval {
                low,
                median,
                high: 2.,
            },
            verdict: Verdict::Faster,
            compute_speedup: None,
        }
    }

    #[test]
    fn beam_removes_nonadjacent_copies_but_keeps_other_compilers() {
        let mut beam = vec![
            entry("a", Backend::Llvm),
            entry("b", Backend::Llvm),
            entry("a", Backend::Llvm),
            entry("a", Backend::Forge),
        ];
        retain_distinct(&mut beam);
        assert_eq!(beam.len(), 3);
        assert_ne!(beam[0].fingerprint, beam[2].fingerprint);
    }

    #[test]
    fn finalists_rank_by_the_guaranteed_gain_and_keep_their_penalties() {
        let telemetry = |warning_count| Telemetry {
            min_ms: 100.,
            median_ms: 100.,
            p95_ms: 100.,
            stddev_ms: 0.,
            jitter_pct: 0.,
            binary_bytes: 1000,
            warning_count,
            rss_regression_warning: None,
            hw: Default::default(),
        };
        let time = ScoreWeights {
            latency: 100.,
            memory: 0.,
            cpu_cycles: 0.,
            binary_size: 0.,
            limits: Default::default(),
        };
        let rank = |weights: &ScoreWeights, warnings, low, median| {
            finalist_rank(
                weights,
                &telemetry(0),
                &telemetry(warnings),
                &duel(low, median),
            )
        };
        assert!(rank(&time, 0, 1.3, 1.4) > rank(&time, 0, 1.05, 1.8));
        let mixed = ScoreWeights::default();
        assert!(rank(&mixed, 0, 1.3, 1.4) < rank(&mixed, 0, 1.05, 1.8));
        assert!(rank(&time, 0, 1.10, 1.15) > rank(&time, 5, 1.12, 1.16));
    }
}
