#![forbid(unsafe_code)]

use clap::{Parser, Subcommand};
use redforge_core::ai_client::AiConfig;
use redforge_core::compiler::{ToolchainStatus, clean_workspace, compile_candidate_with_safety};
use redforge_core::contract::{Backend, Language};
use redforge_core::corpus::{Corpus, CorpusConfig, CorpusProfile};
use redforge_core::loop_engine::{
    LoopConfig, ProgressEvent, run_evolution_loop_cancellable, save_outcome_json,
};
use redforge_core::mcp::run_mcp_stdio_server;
use redforge_core::memory::EvolutionaryMemory;
use redforge_core::oracle::{BaselineOracle, ScoreWeights};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Parser)]
#[command(
    name = "redforge",
    version = env!("CARGO_PKG_VERSION"),
    about = "Evolutionary Rust <-> Blood superoptimization harness with bit-exact verification"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Detect Blood v0.0.22, Forge, Cargo, perf, GNU time, and Windows RSS support
    Doctor,
    /// Run the evolutionary Rust <-> Blood verification and optimization loop
    Evolve {
        #[arg(long)]
        target: PathBuf,
        #[arg(long, default_value = "kernel")]
        name: String,
        #[arg(long)]
        lang: Option<String>,
        #[arg(long, alias = "workspace", default_value = ".redforge_tmp")]
        workdir: PathBuf,
        #[arg(long, default_value = "redforge_memory.db")]
        db: PathBuf,
        #[arg(long, default_value_t = 3)]
        generations: u32,
        #[arg(long, default_value_t = 2)]
        beam_width: usize,
        #[arg(long, default_value_t = 2)]
        max_repairs: u32,
        #[arg(long, default_value_t = 7)]
        bench_runs: usize,
        #[arg(long, default_value_t = 1)]
        bench_scale: usize,
        /// Relentless optimization mode: raises patience (8), lowers convergence delta (0.25), and runs up to max(generations, 25) rounds until convergence or Ctrl+C
        #[arg(long)]
        persistent: bool,
        /// Security profile: `strict` (default, #![forbid(unsafe_code)] + all security invariants) or `relaxed` (permits unsafe/SIMD max-perf while keeping Gate 1 bit-exact SHA-256)
        #[arg(long, default_value = "strict")]
        security_profile: String,
        /// Target final output language after intermediate `Rust ⇄ Blood` exploration: `auto` (default), `rust`, or `blood`
        #[arg(long, default_value = "auto")]
        output_lang: String,
        /// Adversarial corpus profile: `standard` (default), `security` (Unicode/bidi/ANSI/paths/sparse-ID), or `stress` (adds 32 KiB streaming probe)
        #[arg(long, default_value = "standard")]
        corpus_profile: String,
        /// Rolling GC window: automatically reclaim candidate build artifacts older than N generations behind (default: 2; original baseline is never touched)
        #[arg(long, default_value_t = 2)]
        keep_gens: u32,
        #[arg(long, default_value_t = 15000)]
        timeout_ms: u64,
        #[arg(long)]
        corpus_dir: Option<PathBuf>,
        #[arg(long)]
        candidates_file: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        report_json: Option<PathBuf>,
        #[arg(long)]
        export_champion: Option<PathBuf>,
    },
    /// Evaluate a single candidate file bit-for-bit against a baseline file
    Evaluate {
        #[arg(long)]
        baseline: PathBuf,
        #[arg(long)]
        candidate: PathBuf,
        #[arg(long, default_value = "forge")]
        backend: String,
        #[arg(long, alias = "workspace", default_value = ".redforge_eval_tmp")]
        workdir: PathBuf,
        #[arg(long, default_value_t = 7)]
        bench_runs: usize,
        #[arg(long, default_value_t = 1)]
        bench_scale: usize,
        #[arg(long, default_value = "strict")]
        security_profile: String,
    },
    /// Safely clean temporary build directories & stale .shared_target artifacts without touching user source files or SQLite memory
    Clean {
        #[arg(long, alias = "workspace", default_value = ".redforge_tmp")]
        workdir: PathBuf,
        /// Keep compiled dependency cache inside .shared_target (only sweep ephemeral candidate binaries)
        #[arg(long)]
        keep_shared_cache: bool,
    },
    /// Inspect verified optimization rules and dead ends stored in SQLite memory
    Memory {
        #[arg(long, default_value = "redforge_memory.db")]
        db: PathBuf,
        #[arg(long, default_value_t = 15)]
        limit: usize,
    },
    /// Start MCP (Model Context Protocol) JSON-RPC stdio server for Antigravity / IDE agents
    Mcp {
        #[arg(long, default_value = "redforge_memory.db")]
        db: PathBuf,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Doctor => {
            let st = ToolchainStatus::detect();
            println!("{}", serde_json::to_string_pretty(&st).unwrap_or_default());
        }
        Commands::Clean {
            workdir,
            keep_shared_cache,
        } => {
            let rep = clean_workspace(&workdir, keep_shared_cache);
            let mb = (rep.reclaimed_bytes as f64) / (1024.0 * 1024.0);
            println!(
                "[CLEAN] {} -> removed {} dir(s), {} file(s), reclaimed {:.2} MiB ({} B)",
                workdir.display(),
                rep.removed_dirs,
                rep.removed_files,
                mb,
                rep.reclaimed_bytes
            );
        }
        Commands::Evolve {
            target,
            name,
            lang,
            workdir,
            db,
            generations,
            beam_width,
            max_repairs,
            bench_runs,
            bench_scale,
            persistent,
            security_profile,
            output_lang,
            corpus_profile,
            keep_gens,
            timeout_ms,
            corpus_dir,
            candidates_file,
            dry_run,
            report_json,
            export_champion,
        } => {
            let baseline_language = match lang.as_deref() {
                Some("blood") => Language::Blood,
                Some("rust") => Language::Rust,
                _ => Language::from_path(&target),
            };
            let sec_profile = match security_profile.to_ascii_lowercase().as_str() {
                "relaxed" | "unsafe" | "max-perf" => {
                    redforge_core::loop_engine::SecurityProfile::Relaxed
                }
                _ => redforge_core::loop_engine::SecurityProfile::Strict,
            };
            let out_lang = match output_lang.to_ascii_lowercase().as_str() {
                "rust" | "rs" => redforge_core::loop_engine::OutputLanguage::Rust,
                "blood" => redforge_core::loop_engine::OutputLanguage::Blood,
                _ => redforge_core::loop_engine::OutputLanguage::Auto,
            };
            let c_profile = match corpus_profile.to_ascii_lowercase().as_str() {
                "security" | "sec" => CorpusProfile::Security,
                "stress" | "dos" => CorpusProfile::Stress,
                _ => CorpusProfile::Standard,
            };
            let corpus_cfg = CorpusConfig {
                custom_corpus_dir: corpus_dir,
                profile: c_profile,
                ..Default::default()
            };

            let cfg = LoopConfig {
                target_name: name,
                baseline_source: target,
                baseline_language,
                workspace_dir: workdir,
                memory_db: db,
                generations,
                beam_width,
                max_repair_attempts: max_repairs,
                convergence_min_delta: 1.5,
                warmup_runs: 1,
                bench_runs,
                bench_scale: bench_scale.max(1),
                persistent,
                security_profile: sec_profile,
                output_language: out_lang,
                gc_keep_window: keep_gens,
                timeout_ms,
                corpus: corpus_cfg,
                weights: ScoreWeights::default(),
            };
            let ai_cfg = AiConfig::from_env(dry_run, candidates_file);
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let handler_flag = Arc::clone(&cancel_flag);
            let _ = ctrlc::set_handler(move || {
                if handler_flag.swap(true, Ordering::SeqCst) {
                    eprintln!("\n[REDFORGE] Second Ctrl+C — exiting immediately.");
                    std::process::exit(130);
                }
                eprintln!(
                    "\n[REDFORGE] Ctrl+C received — finishing current step to export best champion (press Ctrl+C again to force exit)..."
                );
            });
            let res = run_evolution_loop_cancellable(
                &cfg,
                &ai_cfg,
                Arc::clone(&cancel_flag),
                |ev| match ev {
                    ProgressEvent::BaselineEstablished {
                        sha256,
                        median_ms,
                        binary_bytes,
                        hw_digest,
                        ..
                    } => {
                        println!(
                            "[ORACLE] sha256={} | base={:.3}ms | bin={}B | hw=[{}]",
                            &sha256[..12],
                            median_ms,
                            binary_bytes,
                            hw_digest
                        );
                    }
                    ProgressEvent::GenerationStarted {
                        generation,
                        total_generations,
                    } => {
                        println!("=== Generation {generation}/{total_generations} ===");
                    }
                    ProgressEvent::CandidateRepairing {
                        id,
                        attempt,
                        reason,
                        ..
                    } => {
                        println!("  [REPAIR #{attempt}] {id} -> {reason}");
                    }
                    ProgressEvent::CandidateEvaluated { candidate: c, .. } => {
                        let gate = if c.report.gate1.passed {
                            "BIT-EXACT OK"
                        } else {
                            "REJECTED"
                        };
                        let ms = c
                            .report
                            .telemetry
                            .as_ref()
                            .map(|t| t.median_ms)
                            .unwrap_or(0.0);
                        let rss = c
                            .report
                            .telemetry
                            .as_ref()
                            .map(|t| t.hw.peak_rss_kb)
                            .unwrap_or(0);
                        let warns = c
                            .report
                            .telemetry
                            .as_ref()
                            .map(|t| t.warning_count)
                            .unwrap_or(0);
                        let warn_tag = if warns > 0 {
                            format!(" | WARN x{warns}")
                        } else {
                            String::new()
                        };
                        println!(
                            "  {} [{}/{}] {:<32} | {:<12} | repairs={} | score={:+.1} | {:.3}ms | {}KB RSS{}",
                            c.proposal.id,
                            c.proposal.language.as_str(),
                            c.compiler_used,
                            c.proposal.strategy,
                            gate,
                            c.repair_attempts,
                            c.report.score_delta,
                            ms,
                            rss,
                            warn_tag
                        );
                        if let Some(rss_warn) = c
                            .report
                            .telemetry
                            .as_ref()
                            .and_then(|t| t.rss_regression_warning.as_deref())
                        {
                            println!("    └─ [ANTI-DOS] {rss_warn}");
                        }
                        if let Some(hex) = &c.report.gate1.shrunk_counterexample_hex {
                            println!("    └─ shrunk counterexample hex: {hex}");
                        }
                    }
                    _ => {}
                },
            );

            match res {
                Ok(outcome) => {
                    if cancel_flag.load(Ordering::Relaxed) {
                        println!(
                            "[REDFORGE] Stopped cleanly after {} completed generation(s).",
                            outcome.generations.len()
                        );
                    }
                    if outcome.disk_reclaimed_bytes > 0 {
                        println!(
                            "[GC] Reclaimed {:.2} MiB of stale build artifacts (rolling keep={} gens)",
                            (outcome.disk_reclaimed_bytes as f64) / (1024.0 * 1024.0),
                            cfg.gc_keep_window
                        );
                    }
                    if let Some(best) = &outcome.best_source_path {
                        println!(
                            "CHAMPION ({}): {:+.1} pts -> {}",
                            outcome.best_language.as_str(),
                            outcome.best_score,
                            best.display()
                        );
                    }
                    if let (Some(out_file), Some(code)) =
                        (export_champion, outcome.best_source_code.as_deref())
                    {
                        if let Err(e) = std::fs::write(&out_file, code) {
                            eprintln!("failed exporting champion: {e}");
                        } else {
                            println!("EXPORTED CHAMPION -> {}", out_file.display());
                        }
                    }
                    if let Some(path) = report_json
                        && let Err(e) = save_outcome_json(&outcome, &path)
                    {
                        eprintln!("failed writing report JSON: {e}");
                    }
                }
                Err(err) => {
                    eprintln!("REDFORGE ERROR: {err}");
                    std::process::exit(1);
                }
            }
        }
        Commands::Evaluate {
            baseline,
            candidate,
            backend,
            workdir,
            bench_runs,
            bench_scale,
            security_profile,
        } => {
            let tc = ToolchainStatus::detect();
            let base_lang = Language::from_path(&baseline);
            let cand_lang = Language::from_path(&candidate);
            let cand_backend = match (cand_lang, backend.as_str()) {
                (Language::Blood, _) => Backend::Blood,
                (Language::Rust, "llvm") => Backend::Llvm,
                _ => Backend::Forge,
            };
            let base_backend = match base_lang {
                Language::Blood => Backend::Blood,
                Language::Rust => Backend::Forge,
            };
            let allow_unsafe = matches!(
                security_profile.to_ascii_lowercase().as_str(),
                "relaxed" | "unsafe" | "max-perf"
            );

            let base_code = std::fs::read_to_string(&baseline).unwrap_or_else(|e| {
                eprintln!("failed reading baseline: {e}");
                std::process::exit(1);
            });
            let cand_code = std::fs::read_to_string(&candidate).unwrap_or_else(|e| {
                eprintln!("failed reading candidate: {e}");
                std::process::exit(1);
            });

            let base_art = compile_candidate_with_safety(
                &workdir.join("baseline"),
                "eval_baseline",
                base_lang,
                base_backend,
                &base_code,
                tc.forge_available,
                allow_unsafe,
            )
            .unwrap_or_else(|e| {
                eprintln!("baseline compile failed: {e}");
                std::process::exit(1);
            });

            let corpus = Corpus::generate(&CorpusConfig::default());
            let oracle = BaselineOracle::establish_with_scale(
                &base_art.binary_path,
                Some(&base_art.work_dir),
                base_lang,
                base_art.binary_bytes,
                &corpus,
                1,
                bench_runs,
                15_000,
                bench_scale.max(1),
            )
            .unwrap_or_else(|e| {
                eprintln!("oracle setup failed: {e}");
                std::process::exit(1);
            });

            let cand_art = compile_candidate_with_safety(
                &workdir.join("candidate"),
                "eval_candidate",
                cand_lang,
                cand_backend,
                &cand_code,
                tc.forge_available,
                allow_unsafe,
            )
            .unwrap_or_else(|e| {
                eprintln!("candidate compile failed: {e}");
                std::process::exit(1);
            });

            let report = oracle.evaluate_candidate(
                &cand_art.binary_path,
                Some(&cand_art.work_dir),
                cand_lang,
                cand_art.binary_bytes,
                &corpus,
                1,
                bench_runs,
                &ScoreWeights::default(),
                cand_art.budget_warnings.clone(),
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_default()
            );
        }
        Commands::Memory { db, limit } => match EvolutionaryMemory::open(&db) {
            Ok(mem) => {
                let rules = mem.top_rules(limit).unwrap_or_default();
                println!("=== VERIFIED RULES ({}) ===", rules.len());
                for r in rules {
                    println!(
                        "[{:+.1}] {} ({} -> {}) | {} | lat={:+.1}% rss={:+.1}%",
                        r.score_delta,
                        r.target_name,
                        r.from_lang,
                        r.to_lang,
                        r.strategy,
                        r.latency_delta_pct,
                        r.rss_delta_pct
                    );
                }
                let dead = mem.recent_dead_ends(limit).unwrap_or_default();
                println!("=== DEAD ENDS ({}) ===", dead.len());
                for d in dead {
                    println!(
                        "[FAIL] {} ({}) {} -> {}",
                        d.target_name, d.language, d.strategy, d.failure_reason
                    );
                }
            }
            Err(e) => {
                eprintln!("failed opening memory DB: {e}");
                std::process::exit(1);
            }
        },
        Commands::Mcp { db } => {
            if let Err(e) = run_mcp_stdio_server(db) {
                eprintln!("MCP server error: {e}");
                std::process::exit(1);
            }
        }
    }
}
